"""Regression tests for StatefulCachedGraph, export isolation, and compile_htp."""

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper as h

NPU_DIR = Path(__file__).resolve().parents[1]
if str(NPU_DIR) not in sys.path:
    sys.path.insert(0, str(NPU_DIR))

import compile_htp  # noqa: E402
from cache_graph import (  # noqa: E402
    DEFAULT_CAPACITY, DSPARK_SHARD_TAP_LAYER, GDN_ROWS, TRACE_ROWS_PER_LAYER,
    WIDTH, StatefulCachedGraph, build, controls, export_shard_set, layout, main as cache_main,
)


class _FakeTensor:
    def __init__(self, arr):
        self.data, self.tensor_type = arr, 0


def _fake_lm_shard_weights(ffn_dim=64):
    shared = np.zeros((6144, 2048), dtype=np.float32)
    vec = np.zeros((6144,), dtype=np.float32)
    conv = np.zeros((6144, 1, 4, 1), dtype=np.float32)
    for arr in (shared, vec, conv):
        arr.setflags(write=False)
    w = {}
    for i in range(4):
        p = f"lm/model.language_model.layers.{i}."
        w.update({
            p + "input_layernorm.weight": _FakeTensor(vec[:2048]),
            p + "post_attention_layernorm.weight": _FakeTensor(vec[:2048]),
            p + "mlp.gate_proj.weight": _FakeTensor(shared[:ffn_dim, :2048]),
            p + "mlp.up_proj.weight": _FakeTensor(shared[:ffn_dim, :2048]),
            p + "mlp.down_proj.weight": _FakeTensor(shared[:2048, :ffn_dim]),
        })
        if i % 4 == 3:
            a = p + "self_attn."
            w.update({
                a + "q_proj.weight": _FakeTensor(shared[:4096, :2048]),
                a + "q_norm.weight": _FakeTensor(vec[:256]),
                a + "k_proj.weight": _FakeTensor(shared[:512, :2048]),
                a + "k_norm.weight": _FakeTensor(vec[:256]),
                a + "v_proj.weight": _FakeTensor(shared[:512, :2048]),
                a + "o_proj.weight": _FakeTensor(shared[:2048, :2048]),
            })
        else:
            a = p + "linear_attn."
            w.update({
                a + "in_proj_qkv.weight": _FakeTensor(shared[:6144, :2048]),
                a + "conv1d.weight": _FakeTensor(conv),
                a + "in_proj_b.weight": _FakeTensor(shared[:16, :2048]),
                a + "in_proj_a.weight": _FakeTensor(shared[:16, :2048]),
                a + "dt_bias": _FakeTensor(vec[:16]),
                a + "A_log": _FakeTensor(vec[:16]),
                a + "norm.weight": _FakeTensor(vec[:128]),
                a + "in_proj_z.weight": _FakeTensor(shared[:2048, :2048]),
                a + "out_proj.weight": _FakeTensor(shared[:2048, :2048]),
            })
    return w


def _io_spec(values):
    return {
        v.name: (v.type.tensor_type.elem_type, [d.dim_value for d in v.type.tensor_type.shape.dim])
        for v in values
    }


def _delta_session(n):
    heads = 2
    g = StatefulCachedGraph({}, n)
    g.nodes.clear()
    g.params.clear()
    shape = (heads, n, 128)
    names = ["q", "k", "v", "beta", "rate", "state"]
    dims = [shape, shape, shape, (heads, n, 1), (n, heads), (heads, 128, 128)]
    out, last = g.delta_block(*names, n, heads=heads)
    graph = h.make_graph(
        g.nodes, "test",
        [h.make_tensor_value_info(k, TensorProto.FLOAT, d) for k, d in zip(names, dims, strict=True)],
        [h.make_tensor_value_info(out, TensorProto.FLOAT, shape), h.make_tensor_value_info(last, TensorProto.FLOAT, dims[-1])],
        list(g.params.values()),
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=10).SerializeToString(), opts, providers=["CPUExecutionProvider"])


def test_delta_transition():
    rng = np.random.default_rng(829)
    state = rng.normal(size=(2, 128, 128)).astype("f")
    reference = state.astype(float)
    sessions = {n: _delta_session(n) for n in (1, 8)}
    for n in (8, 8, 1, 1, 1):
        q, k, v = (rng.normal(size=(2, n, 128)).astype("f") for _ in range(3))
        for a in (q, k):
            a /= np.linalg.norm(a, axis=2, keepdims=True)
        beta = rng.random((2, n, 1), dtype=np.float32)
        rate = -rng.random((n, 2), dtype=np.float32) * 0.5
        out, state = sessions[n].run(None, {"q": q, "k": k, "v": v, "beta": beta, "rate": rate, "state": state})
        for i in range(n):
            reference *= np.exp(rate[i, :, None, None])
            correction = beta[:, i] * (v[:, i] - np.einsum("hk,hkv->hv", k[:, i], reference))
            reference += k[:, i, :, None] * correction[:, None, :]
            np.testing.assert_allclose(out[:, i], np.einsum("hk,hkv->hv", q[:, i], reference) / np.sqrt(128.0), atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(state, reference, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize(
    ("start", "n", "capacity"),
    [(0, 16, DEFAULT_CAPACITY), (16, 8, DEFAULT_CAPACITY), (200, 1, DEFAULT_CAPACITY), (327, 1, DEFAULT_CAPACITY), (440, 8, 448), (684, 5, 1024)],
)
def test_controls_direct(start, n, capacity):
    ctrl_w, _ = layout(capacity, min_chunk=max(n, 16))
    c = controls(start, n, capacity)
    assert c.shape == (n, ctrl_w)
    for i in range(n):
        past, cur = c[i, 64 : 64 + capacity], c[i, 64 + capacity : 64 + capacity + n]
        assert (past[:start] == 0).all() and (past[start:] == -10000).all()
        assert (cur[: i + 1] == 0).all() and (cur[i + 1 :] == -10000).all()
        t = (start + i) * 1e7 ** (-np.arange(32) / 32)
        np.testing.assert_allclose(c[i, :32], np.cos(t), atol=1e-6)
        np.testing.assert_allclose(c[i, 32:64], np.sin(t), atol=1e-6)


def test_layout_and_bounds():
    assert GDN_ROWS == 6576
    assert layout(DEFAULT_CAPACITY) == (512, GDN_ROWS)
    assert layout(448) == (640, GDN_ROWS)
    assert layout(6144) == (6272, GDN_ROWS)
    for pos, n in [(321, 8), (328, 1), (-1, 8), (0, 0), (0, -2)]:
        with pytest.raises(ValueError):
            controls(pos, n)
    for kwargs, pat in [
        ({"n": 1, "layers": 8}, "layers=4"),
        ({"n": 9, "capacity": 8}, "capacity"),
        ({"n": 1, "emit_gdn_trace": True}, "emit_gdn_trace"),
    ]:
        with pytest.raises(ValueError, match=pat):
            StatefulCachedGraph({}, **kwargs)
    with pytest.raises(ValueError):
        layout(4)
    with pytest.raises(ValueError):
        layout(DEFAULT_CAPACITY, layers=3)


@pytest.mark.parametrize(("n", "capacity"), [(1, DEFAULT_CAPACITY), (8, 448), (16, 1024)])
def test_stateful_shard_matches_recurrent_spec(tmp_path, n, capacity):
    out_path = tmp_path / f"lm0_n{n}_c{capacity}.onnx"
    build(_fake_lm_shard_weights(), "lm0", out_path, n, capacity=capacity)
    model = onnx.load(out_path, load_external_data=False)
    ctrl_w, gdn_rows = layout(capacity, min_chunk=max(n, 16))
    assert _io_spec(model.graph.input) == {
        "hidden_in": (TensorProto.FLOAT, [n, 2048]),
        "ctrl_in": (TensorProto.FLOAT, [n, ctrl_w]),
        "gdn_in": (TensorProto.FLOAT16, [gdn_rows, WIDTH]),
        "k_in": (TensorProto.FLOAT16, [2, capacity, 256]),
        "v_in": (TensorProto.FLOAT16, [2, capacity, 256]),
    }
    assert _io_spec(model.graph.output) == {
        "hidden_out": (TensorProto.FLOAT, [n, 2048]),
        "gdn_out": (TensorProto.FLOAT16, [gdn_rows, WIDTH]),
        "k_new": (TensorProto.FLOAT16, [2, n, 256]),
        "v_new": (TensorProto.FLOAT16, [2, n, 256]),
    }


def test_export_shard_set_isolates_verify_outputs(tmp_path):
    w = _fake_lm_shard_weights()
    with pytest.raises(ValueError, match="verify-n"):
        export_shard_set(w, "music0", tmp_path, tap_layer=DSPARK_SHARD_TAP_LAYER[0])
    with pytest.raises(ValueError, match="verify-n"):
        export_shard_set(w, "music0", tmp_path, emit_gdn_trace=True)
    with pytest.raises(SystemExit):
        cache_main(["m.gguf", "music0", str(tmp_path), "--emit-gdn-trace"])
    with pytest.raises(SystemExit):
        cache_main(["m.gguf", "music0", str(tmp_path), "--tap-layer", "1"])

    export_shard_set(
        w, "music0", tmp_path, prefill=16, verify_n=8,
        tap_layer=DSPARK_SHARD_TAP_LAYER[0], emit_gdn_trace=True,
    )
    for fname in ("music0.onnx", "music0.pf16.onnx"):
        outs = _io_spec(onnx.load(tmp_path / fname, load_external_data=False).graph.output)
        assert set(outs) == {"hidden_out", "gdn_out", "k_new", "v_new"}
    v8_outs = _io_spec(onnx.load(tmp_path / "music0.v8.onnx", load_external_data=False).graph.output)
    assert v8_outs["tap_out"] == (TensorProto.FLOAT16, [8, 2048])
    assert v8_outs["gdn_trace"] == (TensorProto.FLOAT16, [3 * TRACE_ROWS_PER_LAYER, WIDTH])
    assert set(v8_outs) == {"hidden_out", "gdn_out", "k_new", "v_new", "tap_out", "gdn_trace"}


@pytest.mark.parametrize(
    ("target_name", "ort_ver", "expected_arch", "expected_soc_model"),
    [
        ("v73", "2.4.0", "73", "43"),
        ("v75", "2.4.0", "75", "57"),
        ("v79", "2.4.0", "79", "69"),
        ("v79", "2.5.0", "79", "69"),
        ("v81", "2.4.0", "81", "87"),
        ("v81", "2.5.0", "81", "87"),
        ("v81", "2.9.0", "81", "87"),
        ("v85", "2.4.0", "85", "113"),
        ("v85", "2.9.0", "85", "113"),
        ("v85", "2.10.0", "85", "113"),
    ],
)
def test_compile_htp_resolve_target(target_name, ort_ver, expected_arch, expected_soc_model):
    target = compile_htp.resolve_target(target_name, ort_ver)
    registry_target = compile_htp.htp.HEXAGON_TARGETS[target_name]
    assert target == registry_target
    assert (target.name, target.htp_arch, target.soc_model) == (
        target_name,
        expected_arch,
        expected_soc_model,
    )


@pytest.mark.parametrize(
    ("target_arch", "ort_ver"),
    [("0", "2.9.0"), ("0", "2.10.0"), ("-1", "2.9.0"), ("-1", None), ("", "2.9.0"), ("   ", "2.10.0")],
)
def test_compile_htp_resolve_ort_htp_arch_rejects_nonpositive_and_blank(target_arch, ort_ver):
    assert compile_htp.htp.resolve_ort_htp_arch(target_arch, ort_ver) is None


@pytest.mark.parametrize(
    ("target_name", "ort_qnn_ver", "sdk_ver", "expected_opt_arch", "expected_manifest_arch", "expected_soc_model"),
    [
        ("v85", "2.9.0", "2.53.0", None, "85", "113"),
        ("v79", "2.4.0", "2.48.0", None, "79", "69"),
        ("v81", "2.9.0", "2.53.0", "81", "81", "87"),
    ],
)
def test_compile_htp_execute_jobs_gates_only_ort_option(
    tmp_path, monkeypatch, target_name, ort_qnn_ver, sdk_ver, expected_opt_arch, expected_manifest_arch, expected_soc_model
):
    import json
    import types
    from pathlib import Path

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    primary = in_dir / "music0.onnx"
    pf16 = in_dir / "music0.pf16.onnx"
    primary.write_bytes(b"decode")
    # Minimal ONNX with 4D residual layout metadata required by validate_pf16_inputs()
    pf16_model = h.make_model(h.make_graph([], "pf16", [], []), ir_version=10)
    prop = pf16_model.metadata_props.add()
    prop.key = compile_htp.htp.layout.PF16_RESIDUAL_LAYOUT_KEY
    prop.value = compile_htp.htp.layout.PF16_RESIDUAL_LAYOUT_VALUE
    onnx.save(pf16_model, pf16)

    target = compile_htp.resolve_target(target_name, ort_qnn_ver)
    jobs = compile_htp.plan_ace_compile_jobs(primary, out_dir, target, [("pf16", pf16)])
    assert len(jobs) == 1 and jobs[0].kind == "lm_weight_shared"

    seen_opts = []

    class FakeOptions(dict):
        add_session_config_entry = dict.__setitem__

        def add_provider_for_devices(self, devices, opts):
            seen_opts.append(dict(opts))

    def _pb_varint(val: int) -> bytes:
        out = bytearray()
        while True:
            b = val & 0x7F
            val >>= 7
            out.append(b | (0x80 if val else 0))
            if not val:
                return bytes(out)

    pb_int = lambda f, v: _pb_varint((f << 3) | 0) + _pb_varint(v)
    pb_bytes = lambda f, b: _pb_varint((f << 3) | 2) + _pb_varint(len(b)) + b
    shared_bin = "music0.ctx_qnn.bin"
    ctx_bytes = pb_int(1, 10) + pb_bytes(
        7,
        pb_bytes(
            1,
            pb_bytes(4, b"EPContext")
            + pb_bytes(5, pb_bytes(1, b"embed_mode") + pb_int(3, 0))
            + pb_bytes(5, pb_bytes(1, b"ep_cache_context") + pb_bytes(4, shared_bin.encode("utf-8")))
            + pb_bytes(5, pb_bytes(1, b"ep_sdk_version") + pb_bytes(4, f"v{sdk_ver}.260702".encode("utf-8"))),
        ),
    )

    def fake_session(path, sess_options):
        out_ctx = Path(sess_options["ep.context_file_path"])
        out_ctx.write_bytes(ctx_bytes)
        (out_ctx.parent / shared_bin).write_bytes(b"shared")

    fake_ort = types.SimpleNamespace(
        __version__="test",
        SessionOptions=FakeOptions,
        InferenceSession=fake_session,
        register_execution_provider_library=lambda *_: None,
        get_ep_devices=lambda: [types.SimpleNamespace(ep_name="QNNExecutionProvider")],
    )
    monkeypatch.setitem(compile_htp.sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(compile_htp.sys.modules, "onnxruntime_qnn", types.SimpleNamespace(__file__=__file__))
    monkeypatch.setattr(compile_htp.htp, "_detect_qnn_versions", lambda: (ort_qnn_ver, sdk_ver))
    monkeypatch.setattr(compile_htp.htp, "cap_ir_version", lambda *_: False)
    monkeypatch.setattr(compile_htp.htp, "stamp_onnx_metadata", lambda *_: None)

    compile_htp.htp.execute_jobs(
        jobs, target, in_dir, out_dir, opt_mode="3", intra_threads=1, ir_version=10
    )
    assert len(seen_opts) == 2
    for opts in seen_opts:
        assert opts["soc_model"] == expected_soc_model
        assert opts.get("htp_arch") != "0"
        if expected_opt_arch is None:
            assert "htp_arch" not in opts
        else:
            assert opts["htp_arch"] == expected_opt_arch

    manifest = json.loads((out_dir / "htp_manifest.json").read_text(encoding="utf-8"))
    assert manifest["target_arch"] == target_name
    assert manifest["htp_arch"] == expected_manifest_arch
    assert manifest["htp_arch"] != "0"
    assert manifest["soc_model"] == expected_soc_model


def test_compile_htp_resolve_target_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown Hexagon target"):
        compile_htp.resolve_target("sm8750", "2.4.0")


def test_export_shard_set_preflight_no_writes(tmp_path, monkeypatch):
    import lm_graphs
    saves = []
    monkeypatch.setattr(onnx, "save", lambda *a, **kw: saves.append(a))
    w = _fake_lm_shard_weights()
    for name, kw in [
        ("inject", {"verify_n": 8, "tap_layer": 1, "emit_gdn_trace": True}),
        ("write", {"verify_n": 8, "emit_gdn_trace": True}),
        ("music0", {"verify_n": 16, "emit_gdn_trace": True}),
        ("music0", {"capacity": 8, "prefill": 16}),
        ("music0", {"verify_n": 8, "tap_layer": 4}),
    ]:
        with pytest.raises(ValueError):
            export_shard_set(w, name, tmp_path, **kw)
    assert saves == []
    tw = {"loop/initial_state": _FakeTensor(np.zeros((16, 2048), dtype=np.float32))}
    for pre, cap in [(0, 16), (17, 16), (8, 17)]:
        with pytest.raises(ValueError):
            lm_graphs.tables(tw, tmp_path, prefix_len=pre, capacity=cap)


def test_plan_ace_compile_jobs_order_and_validation(tmp_path):
    primary, pf16, v8, dst = tmp_path / "music0.onnx", tmp_path / "music0.pf16.onnx", tmp_path / "music0.v8.onnx", tmp_path / "out"
    primary.touch()
    pf16.touch()
    target = compile_htp.resolve_target("v79", "2.5.0")

    # Even with sibling music0.pf16.onnx on disk, pairs=[] must stay single standalone ace_static (is_lm=False).
    standalone = compile_htp.plan_ace_compile_jobs(primary, dst, target, [])
    assert len(standalone) == 1
    assert (standalone[0].kind, standalone[0].is_lm) == ("ace_static", False)
    assert standalone[0].inputs == (primary,) and standalone[0].outputs == (dst / "music0.ctx.onnx",)

    shared = compile_htp.plan_ace_compile_jobs(primary, dst, target, [("pf16", pf16), ("v8", v8)])
    assert len(shared) == 1 and shared[0].kind == "lm_weight_shared"
    assert shared[0].inputs == (pf16, v8, primary)
    assert shared[0].outputs == (dst / "music0.pf16.ctx.onnx", dst / "music0.v8.ctx.onnx", dst / "music0.ctx.onnx")

    for bad in [
        [("", pf16)], [("pf16", pf16), ("pf16", v8)], [("pf", pf16), ("pf16", v8)],
        [("a/b", pf16)], [("a\\b", pf16)], [("../escape", pf16)],
    ]:
        with pytest.raises(ValueError):
            compile_htp.plan_ace_compile_jobs(primary, dst, target, bad)


def test_stateful_lm_keeps_shift_conv_disabled(tmp_path):
    g = StatefulCachedGraph(_fake_lm_shard_weights(), 8, capacity=DEFAULT_CAPACITY)
    assert g.shift_conv is False
    g.shard(0, tmp_path / "music0.v8.onnx")
    model = onnx.load(tmp_path / "music0.v8.onnx", load_external_data=False)
    assert sum(1 for nd in model.graph.node if nd.op_type == "Conv") == 3


def test_compile_htp_cli_forwards_vtcm_mb_and_writes_audit(tmp_path, monkeypatch):
    import json

    src = tmp_path / "dit0.onnx"
    dst = tmp_path / "out"
    src.write_bytes(b"src")
    recorded = {}

    def fake_execute_jobs(jobs, target, in_dir, out_dir, **kwargs):
        recorded["vtcm_mb"] = kwargs.get("vtcm_mb")
        recorded["target"] = target.name
        ep = h.make_node("EPContext", [], [], embed_mode=1, ep_cache_context=b"embedded", ep_sdk_version=b"v2.48.40")
        model = h.make_model(h.make_graph([ep], "ctx", [], []), ir_version=10)
        onnx.save(model, jobs[0].outputs[0])
        return {}

    monkeypatch.setattr(compile_htp.htp, "execute_jobs", fake_execute_jobs)
    monkeypatch.setattr(compile_htp, "version", lambda pkg: "2.4.0")
    monkeypatch.setattr(sys, "argv", ["compile_htp.py", str(src), str(dst), "--target", "v79", "--vtcm-mb", "4"])
    compile_htp.main()

    assert recorded == {"vtcm_mb": 4, "target": "v79"}
    audit = json.loads((dst / "audit.json").read_text(encoding="utf-8"))
    assert audit["vtcm_mb"] == 4
