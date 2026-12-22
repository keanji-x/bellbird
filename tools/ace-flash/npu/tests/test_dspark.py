"""Unit tests for DSpark export, dynamic conditioning, calibration, and fail-fast bundle building."""

import json
import struct
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_fast_bundle as bfb
import cache_graph as cg
import calibrate_flash as cf
import condition as cond
import export_dspark as ed


def _synthetic_dspark_npz() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    w = {
        "fc.weight": (rng.standard_normal((2048, 10240)) * 0.02).astype(np.float16),
        "hidden_norm.weight": np.full(2048, 7.0, dtype=np.float32),
        "norm.weight": np.ones(2048, dtype=np.float32),
        "markov_head.markov_w1.weight": (rng.standard_normal((32801, 256)) * 0.02).astype(np.float16),
        "markov_head.markov_w2.weight": (rng.standard_normal((32801, 256)) * 0.02).astype(np.float16),
    }
    shapes = [
        ("self_attn.q_proj", (2048, 2048)), ("self_attn.k_proj", (512, 2048)),
        ("self_attn.v_proj", (512, 2048)), ("self_attn.o_proj", (2048, 2048)),
        ("mlp.gate_proj", (6144, 2048)), ("mlp.up_proj", (6144, 2048)), ("mlp.down_proj", (2048, 6144)),
    ]
    for i in range(ed.DSPARK_LAYERS):
        p = f"layers.{i}."
        w[p + "input_layernorm.weight"] = np.ones(2048, dtype=np.float32)
        w[p + "post_attention_layernorm.weight"] = np.ones(2048, dtype=np.float32)
        w[p + "self_attn.q_norm.weight"] = np.ones(256, dtype=np.float32)
        w[p + "self_attn.k_norm.weight"] = np.ones(256, dtype=np.float32)
        for name, sh in shapes:
            w[p + name + ".weight"] = (rng.standard_normal(sh) * 0.02).astype(np.float16)
    return w


def _write_ref_window(ref_dir: Path, prompt_len: int, lyrics_len: int, frames: int) -> None:
    ref_dir.mkdir(parents=True, exist_ok=True)
    np.zeros((prompt_len, 1024), dtype=np.float32).tofile(ref_dir / "prompt.f32")
    np.zeros((lyrics_len, 1024), dtype=np.float32).tofile(ref_dir / "lyrics.f32")
    np.zeros((frames, 128), dtype=np.float32).tofile(ref_dir / "in.0")
    np.zeros((frames, 128), dtype=np.float32).tofile(ref_dir / "source.f32")
    np.zeros((frames,), dtype=np.int32).tofile(ref_dir / "mask.i32")
    np.zeros((frames,), dtype=np.int32).tofile(ref_dir / "music.i32")


def _qdq_count(model: onnx.ModelProto) -> int:
    return sum(1 for n in model.graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear"))


def _stub_export_deps(monkeypatch, *, cond_fn=None):
    class _FakeGraph:
        def __init__(self, *_a, **_kw): self.prefix = ""
        def get(self, _k): return np.ones(4, dtype=np.float32)
        def layer(self, x, _i): return x
        def norm(self, x, _k, **_kw): return x
        def save(self, _s, _x, _i, _o, p): Path(p).write_bytes(b"onnx")
    monkeypatch.setattr(bfb, "tensors", lambda _p: {})
    monkeypatch.setattr(bfb, "Graph", _FakeGraph)
    monkeypatch.setattr(bfb, "export_shard_set", lambda _w, n, d, **_kw: [Path(d / f"{n}{s}.onnx").write_bytes(b"s") for s in ("", ".pf16")])
    monkeypatch.setattr(bfb, "export_lm_aux", lambda _w, _t, p, **_kw: Path(p).write_bytes(b"a"))
    if cond_fn is not None:
        monkeypatch.setattr(bfb, "export_cond", cond_fn)


def test_dspark_ctrl_bidirectional_block_mask():
    cap, ctx = 1104, 317
    ctrl = ed.dspark_draft_ctrl(ctx, cap, n=8)
    assert ctrl.shape == (8, 1408)
    np.testing.assert_allclose(ctrl[:, :128] ** 2 + ctrl[:, 128:256] ** 2, 1.0, atol=1e-5)
    assert np.all(ctrl[:, 256 : 256 + ctx] == 0.0)
    assert np.all(ctrl[:, 256 + ctx : 256 + cap] == -10000.0)
    assert np.all(ctrl[:, 256 + cap : 256 + cap + 8] == 0.0)
    with pytest.raises(ValueError):
        ed.dspark_draft_ctrl(cap + 1, cap)


def test_pack_markov_bin_header_and_mixed_layout_rejected(tmp_path):
    w = {"markov_head.markov_w1.weight": np.zeros((32801, 256), np.float16), "markov_head.markov_w2.weight": np.ones((32801, 256), np.float16)}
    out = tmp_path / "dspark_markov.bin"
    ed.pack_markov_bin(w, out)
    raw = out.read_bytes()
    assert raw[:8] == b"ACMK0001" and struct.unpack("<II", raw[8:16]) == (32768, 256)
    assert len(raw) == 16 + 2 * 32768 * 256 * 2
    for bad in (
        {"markov_head.markov_w1.weight": np.zeros((280845, 256), np.float16), "markov_head.markov_w2.weight": np.zeros((32801, 256), np.float16)},
        {"markov_head.markov_w1.weight": np.zeros((64, 16), np.float16), "markov_head.markov_w2.weight": np.zeros((64, 16), np.float16)},
    ):
        with pytest.raises(ValueError):
            ed.pack_markov_bin(bad, tmp_path / "bad.bin")


def test_controls_supports_v8_and_v9():
    for n in (1, 8, 9, 16):
        c = cg.controls(317, n, capacity=1104)
        assert c.shape == (n, 1280)
        assert np.all(c[:, 64 : 64 + 317] == 0.0) and np.all(c[:, 64 + 317 : 64 + 1104] == -10000.0)
        for i in range(n):
            assert np.all(c[i, 64 + 1104 : 64 + 1104 + i + 1] == 0.0)
            if i + 1 < n:
                assert np.all(c[i, 64 + 1104 + i + 1 : 64 + 1104 + n] == -10000.0)


def test_dspark_append_lossless_topology_and_dim_validation(tmp_path, monkeypatch):
    npz = _synthetic_dspark_npz()
    with pytest.raises(ValueError):
        ed.export_dspark_bundle(npz, tmp_path / "bad", capacity=24577)
    with pytest.raises(ValueError):
        ed.export_dspark_bundle(npz, tmp_path / "bad", capacity=4)
    with pytest.raises(ValueError, match="verify_n"):
        ed.export_dspark_bundle(npz, tmp_path / "bad", capacity=64, verify_n=5)

    ed.export_dspark_bundle(npz, tmp_path, capacity=64, prefill=16, verify_n=8, draft_quant=None)
    for fn, exp_n in (("dspark_append.pf16.onnx", 16), ("dspark_append.onnx", 8)):
        m = onnx.load(tmp_path / fn, load_external_data=False)
        assert _qdq_count(m) == 0
        assert {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in m.graph.input} == {"taps_in": [exp_n, 10240], "rope_in": [exp_n, 256]}
        assert {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in m.graph.output} == {"k_new": [5, 2, exp_n, 256], "v_new": [5, 2, exp_n, 256]}
        rms_muls = [n for n in m.graph.node if n.op_type == "Mul" and any(np.array_equal(onnx.numpy_helper.to_array(init), npz["hidden_norm.weight"]) for init in m.graph.initializer if init.name in n.input)]
        assert len(rms_muls) == 1
        assert [n.op_type for n in m.graph.node if rms_muls[0].output[0] in n.input].count("MatMul") == 2 * ed.DSPARK_LAYERS

    dm = onnx.load(tmp_path / "dspark_draft.onnx", load_external_data=False)
    assert [n.op_type for n in dm.graph.node if "hidden_in" in n.input] == ["Abs", "Div", "Add"]
    assert not any(np.array_equal(onnx.numpy_helper.to_array(init), npz["hidden_norm.weight"]) for init in dm.graph.initializer)
    assert sum(1 for n in dm.graph.node if n.op_type == "ReduceMean") == 4 * ed.DSPARK_LAYERS + 1

    seen = []
    class _SpyGraph:
        def __init__(self, _npz, quant=None, calib=None): self.quant, self.calib = quant, calib
        def build_append(self, n, _p): seen.append(("append", n, self.quant, self.calib))
        def build_draft(self, cap, _p, n=8): seen.append(("draft", cap, self.quant, self.calib))
    monkeypatch.setattr(ed, "DSparkGraph", _SpyGraph)
    ed.export_dspark_bundle(npz, tmp_path / "spy", capacity=64, prefill=16, verify_n=8, draft_quant="w4a16", calib={"k": [0, 1]})
    assert seen == [("append", 16, None, None), ("append", 8, None, None), ("draft", 64, "w4a16", {"k": [0, 1]})]


def test_condition_nan_and_id_bounds_validation(tmp_path, monkeypatch):
    short_ref, long_ref = tmp_path / "short", tmp_path / "long"
    _write_ref_window(short_ref, 122, 27, 128)
    _write_ref_window(long_ref, 147, 91, 768)
    assert cond.validate_condition_inputs(short_ref) == (122, 27, 128, 279)
    assert cond.validate_condition_inputs(long_ref) == (147, 91, 768, 1008)

    nan_ref = tmp_path / "nan_ref"
    _write_ref_window(nan_ref, 2, 2, 4)
    arr = np.zeros((4, 128), dtype=np.float32); arr[0, 0] = np.nan
    arr.tofile(nan_ref / "in.0")
    monkeypatch.setattr(cond, "tensors", lambda _g: {})
    with pytest.raises(ValueError, match="Non-finite"):
        cond.export("fake.gguf", nan_ref, tmp_path / "out", frames=4)

    (short_ref / "prompt.f32").write_bytes(b"\x00" * 100)
    with pytest.raises(ValueError, match="4096"):
        cond.validate_condition_inputs(short_ref, frames=128)
    fake_tbl = {"p.embeddings.m.weight": types.SimpleNamespace(data=np.zeros((16, 4), np.float32))}
    assert cond._lookup(fake_tbl, "p.", "m", np.array([0, 15])).shape == (2, 4)
    for bad_ids in (np.array([], np.int32), np.array([-1]), np.array([16])):
        with pytest.raises(ValueError):
            cond._lookup(fake_tbl, "p.", "m", bad_ids)

    emb_path, ids_path = tmp_path / "music.emb", tmp_path / "ids.txt"
    np.zeros((ed.DSPARK_MUSIC_VOCAB, ed.DSPARK_WIDTH), dtype=np.float32).tofile(emb_path)
    with pytest.raises(FileNotFoundError):
        ed.load_dspark_anchors(emb_path, ids_path)
    for txt in ("", "-1", str(ed.DSPARK_MUSIC_VOCAB)):
        ids_path.write_text(txt)
        with pytest.raises(ValueError):
            ed.load_dspark_anchors(emb_path, ids_path)


def test_calibrate_checks_and_lazy_decoder(tmp_path):
    rng = np.random.default_rng(7)
    state, update = rng.normal(size=(4, 16)).astype(np.float32), rng.normal(size=(4, 16)).astype(np.float32)
    out = cf.ortho_inject_np(state, update, np.full(16, 0.9, dtype=np.float32))
    np.testing.assert_allclose(np.sum((out - update) * update, axis=1), 0.0, atol=1e-4)
    for bad in (np.array([1.0, np.nan]), np.array([1.0, np.inf])):
        with pytest.raises(ValueError, match="Non-finite"):
            cf.update_range({}, "k", bad)
    missing_ids, bad_ids = tmp_path / "missing.ids", tmp_path / "bad.ids"
    with pytest.raises(FileNotFoundError):
        cf._load_checked_music_ids(missing_ids, 32)
    for txt in ("", "-1", "32"):
        bad_ids.write_text(txt)
        with pytest.raises(ValueError):
            cf._load_checked_music_ids(bad_ids, 32)
    with pytest.raises(RuntimeError, match="export_decoder"):
        cf.calibrate_decoder(tmp_path / "w.npz", tmp_path / "lat.f32", tmp_path)


def test_bundle_staging_recompile_and_partial_isolation(tmp_path, monkeypatch):
    onnx_dir, out_dir, ref_dir = tmp_path / "onnx", tmp_path / "compiled", tmp_path / "ref"
    _write_ref_window(ref_dir, 2, 2, 4)
    p_len, l_len, dit_seq = bfb.resolve_bundle_dims(ref_dir, frames=4, capacity=328, prefill=16, prompt_len=2, lyrics_len=2, verify_n=8)
    assert (p_len, l_len, dit_seq) == (2, 2, 10)
    with pytest.raises(ValueError, match="prompt_len"):
        bfb.resolve_bundle_dims(ref_dir, frames=4, capacity=328, prefill=16, prompt_len=3)
    with pytest.raises(ValueError, match="capacity"):
        bfb.resolve_bundle_dims(ref_dir, frames=4, capacity=30000, prefill=16)
    with pytest.raises(ValueError, match="verify_n"):
        bfb.resolve_bundle_dims(ref_dir, frames=4, capacity=328, prefill=16, verify_n=5)
    with pytest.raises(ValueError, match="at least one"):
        bfb.plan_bundle_compile_jobs(onnx_dir, only=[])

    # export_all_onnx always re-runs condition.export and rolls back staging on error.
    gguf, calib = tmp_path / "m.gguf", tmp_path / "calib.json"
    gguf.write_bytes(b"g"); calib.write_text("{}")
    cond_runs = []
    def _cond_ok(_g, r, d, out_ref=None, **_kw):
        cond_runs.append((r / "prompt.f32").read_bytes())
        (d / "front.onnx").write_bytes(b"f"); (d / "tail.onnx").write_bytes(b"t")
        ((out_ref or r) / "condition").write_bytes(b"cond")
    _stub_export_deps(monkeypatch, cond_fn=_cond_ok)
    kw = dict(capacity=328, frames=4, prefill=16, prompt_len=2, lyrics_len=2, dit_seq=10, lm_quant="w4a16", dit_quant="w4a16", dec_quant="mixed_b7u16")
    bfb.export_all_onnx(gguf, ref_dir, calib, onnx_dir, **kw)
    np.ones((2, 1024), dtype=np.float32).tofile(ref_dir / "prompt.f32")
    bfb.export_all_onnx(gguf, ref_dir, calib, onnx_dir, **kw)
    assert len(cond_runs) == 2 and cond_runs[0] != cond_runs[1]
    (onnx_dir / "sentinel.onnx").write_bytes(b"keep-me")
    def _cond_fail(*_a, **_kw): raise ValueError("negative id")
    _stub_export_deps(monkeypatch, cond_fn=_cond_fail)
    with pytest.raises(ValueError, match="negative id"):
        bfb.export_all_onnx(gguf, ref_dir, calib, onnx_dir, **kw)
    assert (onnx_dir / "sentinel.onnx").read_bytes() == b"keep-me"
    assert not onnx_dir.with_name(onnx_dir.name + ".staging").exists()

    # compile_one always wipes existing dst and recompiles (never returns stale "cached").
    sm0 = next(j for j in bfb.plan_bundle_compile_jobs(onnx_dir, prefill=8, verify_n=8) if j.tag == "music0")
    stale = out_dir / "music0" / "stale.bin"; stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"stale"); (out_dir / "music0" / "audit.json").write_text('{"bytes": 1}')
    ran = []
    def _fake_run(cmd, **_kw):
        ran.append(cmd); dst = Path(cmd[3]); dst.mkdir(parents=True, exist_ok=True)
        (dst / "audit.json").write_text('{"bytes": 100}')
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(bfb.subprocess, "run", _fake_run)
    tag, _dt, info = bfb.compile_one(sm0, out_dir, "v75", "3", {})
    assert tag == "music0" and len(ran) == 1 and info != "cached" and not stale.exists()
    assert "compile_htp.py" in " ".join(ran[0]) and "--target v75" in " ".join(ran[0])

    # --only rejects empty args, isolates to out_root/partial (incl. ref), leaves manifest & main compiled untouched.
    manifest_p = tmp_path / "bundle_manifest.json"; manifest_p.write_text('{"keep": true}\n')
    main_marker = out_dir / "keep.txt"; main_marker.write_text("ok")
    (ref_dir / "condition").write_bytes(b"orig-cond"); (ref_dir / "loop_decay").write_bytes(b"orig-decay")
    _stub_export_deps(monkeypatch, cond_fn=_cond_ok)
    monkeypatch.setitem(sys.modules, "onnxruntime_qnn", types.SimpleNamespace(__file__=str(tmp_path / "oq.py")))
    monkeypatch.setattr(sys, "argv", ["bfb", str(gguf), str(ref_dir), str(calib), str(tmp_path), "--frames", "4", "--capacity", "328", "--prefill", "16", "--only"])
    with pytest.raises(SystemExit):
        bfb.main()
    monkeypatch.setattr(sys, "argv", ["bfb", str(gguf), str(ref_dir), str(calib), str(tmp_path), "--frames", "4", "--capacity", "328", "--prefill", "16", "--only", "music0"])
    bfb.main()
    assert json.loads(manifest_p.read_text()) == {"keep": True} and main_marker.read_text() == "ok"
    assert (ref_dir / "condition").read_bytes() == b"orig-cond" and (ref_dir / "loop_decay").read_bytes() == b"orig-decay"
    assert (tmp_path / "partial" / "ref" / "condition").is_file() and (tmp_path / "partial" / "ref" / "loop_decay").is_file()
    assert (tmp_path / "partial" / "compiled" / "music0" / "audit.json").is_file()

    # Full build compile failure rolls back staging without touching compiled/ or bundle_manifest.json.
    def _fail_compile(cmd, **_kw):
        dst = Path(cmd[3]); dst.mkdir(parents=True, exist_ok=True)
        (dst / "audit.json").write_text('{"bytes": 100}')
        return types.SimpleNamespace(returncode=1 if dst.name == "head" else 0)
    monkeypatch.setattr(bfb.subprocess, "run", _fail_compile)
    monkeypatch.setattr(sys, "argv", ["bfb", str(gguf), str(ref_dir), str(calib), str(tmp_path), "--frames", "4", "--capacity", "328", "--prefill", "16"])
    with pytest.raises(RuntimeError, match="Compile failed"):
        bfb.main()
    assert main_marker.read_text() == "ok" and json.loads(manifest_p.read_text()) == {"keep": True}
    assert not out_dir.with_name(out_dir.name + ".staging").exists()
