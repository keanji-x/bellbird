import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_real_lm as lm


def _tiny_lm_fixture():
    h, heads, kv, hd, inter = 32, 4, 2, 8, 64
    cfg = {
        "lm_config": {
            "hidden_size": h,
            "num_attention_heads": heads,
            "num_key_value_heads": kv,
            "kv_channels": hd,
            "intermediate_size": inter,
            "rms_norm_eps": 1e-6,
        }
    }
    rng = np.random.default_rng(42)

    def w(shape, scale=0.05):
        return lm._NpTensorWrap(rng.normal(0.0, scale, shape).astype(np.float32))

    sd = {"base_lm.norm.weight": lm._NpTensorWrap(np.ones(h, np.float32))}
    trace = {"final_norm": (-4.0, 4.0)}
    trace_keys = (
        "in", "in_norm", "q", "k", "v", "q_rope", "k_rope",
        "scores", "scores_m", "attn", "o_proj", "r1",
        "post_norm", "gate", "up", "silu", "ffm", "down", "r2",
    )
    for l in range(2):
        p = f"base_lm.layers.{l}"
        sd[f"{p}.input_layernorm.weight"] = lm._NpTensorWrap(np.ones(h, np.float32))
        sd[f"{p}.post_attention_layernorm.weight"] = lm._NpTensorWrap(np.ones(h, np.float32))
        sd[f"{p}.self_attn.q_proj.weight"] = w((heads * hd, h))
        sd[f"{p}.self_attn.k_proj.weight"] = w((kv * hd, h))
        sd[f"{p}.self_attn.v_proj.weight"] = w((kv * hd, h))
        sd[f"{p}.self_attn.o_proj.weight"] = w((h, heads * hd))
        sd[f"{p}.mlp.gate_proj.weight"] = w((inter, h))
        sd[f"{p}.mlp.up_proj.weight"] = w((inter, h))
        sd[f"{p}.mlp.down_proj.weight"] = w((h, inter))
        for k in trace_keys:
            trace[f"l{l}.{k}"] = (lm.MASK_NEG, 4.0) if k == "scores_m" else (-4.0, 4.0)
    return cfg, sd, trace, rng


def test_export_lm_shard_4d_prefill_residual_layout(tmp_path):
    max_seq, seq_len = 32, 16
    cfg, sd, trace, rng = _tiny_lm_fixture()
    lm_cfg = cfg["lm_config"]
    h, kv, hd = lm_cfg["hidden_size"], lm_cfg["num_key_value_heads"], lm_cfg["kv_channels"]

    s1_path = tmp_path / "tiny.onnx"
    s16_path = tmp_path / "tiny.pf16.onnx"
    for seq, path in ((1, s1_path), (seq_len, s16_path)):
        lm.export_lm_shard_w4a16(
            sd, trace, "base_lm", 0, 2, has_rope=True, apply_final_norm=True,
            fp16_down_layers={1}, cfg=cfg, out_path=str(path), seq_len=seq, max_seq=max_seq,
        )

    m1 = onnx.load(str(s1_path))
    m16 = onnx.load(str(s16_path))
    onnx.checker.check_model(m1, full_check=True)
    onnx.checker.check_model(m16, full_check=True)

    meta1 = {p.key: p.value for p in m1.metadata_props}
    meta16 = {p.key: p.value for p in m16.metadata_props}
    assert lm.PF16_RESIDUAL_LAYOUT_KEY not in meta1
    assert meta16.get(lm.PF16_RESIDUAL_LAYOUT_KEY) == lm.PF16_RESIDUAL_LAYOUT_VALUE

    inits_1 = {t.name: t for t in m1.graph.initializer}
    inits_16 = {t.name: t for t in m16.graph.initializer}
    assert "shape_s_1_1_h" not in inits_1
    assert "shape_s_1_1_h" in inits_16
    assert onnx.numpy_helper.to_array(inits_16["shape_s_1_1_h"]).tolist() == [seq_len, 1, 1, h]

    # All non-shape initializers must be byte-identical across s=1 and s=16 for HTP weight sharing.
    non_shape_1 = {k: v.SerializeToString() for k, v in inits_1.items() if not k.startswith("shape_")}
    non_shape_16 = {k: v.SerializeToString() for k, v in inits_16.items() if not k.startswith("shape_")}
    assert non_shape_1 == non_shape_16

    by_out = {n.output[0]: n for n in m16.graph.node}
    for raw in ("l0_r1", "l0_r2", "l1_r1"):
        add = by_out[raw]
        assert add.op_type == "Add" and list(add.input) == [f"{raw}_lhs_4d", f"{raw}_rhs_4d"]
        for side in add.input:
            resh = by_out[side]
            assert resh.op_type == "Reshape" and resh.input[1] == "shape_s_1_1_h"
        dq_2d = by_out[f"{raw}_dq_2d"]
        assert dq_2d.op_type == "Reshape" and dq_2d.input[1] == "shape_1_h"
        dq = by_out[dq_2d.input[0]]
        q = by_out[dq.input[0]]
        assert dq.op_type == "DequantizeLinear" and q.op_type == "QuantizeLinear" and q.input[0] == raw

    fp16_r1_3 = by_out["l1_r1_3"]
    assert fp16_r1_3.op_type == "Reshape" and list(fp16_r1_3.input) == ["l1_r1", "shape_1_1_h"]
    assert "l1_r2_lhs_4d" not in by_out

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess1 = ort.InferenceSession(str(s1_path), sess_options=so, providers=["CPUExecutionProvider"])
    sess16 = ort.InferenceSession(str(s16_path), sess_options=so, providers=["CPUExecutionProvider"])

    x = rng.normal(0.0, 0.2, (1, seq_len, h)).astype(np.float32)
    angles = rng.uniform(-np.pi, np.pi, (1, 1, seq_len, hd)).astype(np.float32)
    cos_t, sin_t = np.cos(angles), np.sin(angles)
    kv_keys = [f"{kind}_in_{i}" for i in range(2) for kind in ("k", "v")]

    cache1 = {k: np.zeros((1, kv, max_seq, hd), np.float32) for k in kv_keys}
    xs1 = []
    for pos in range(seq_len):
        mask = np.full((1, 1, 1, max_seq + 1), lm.MASK_NEG, np.float32)
        mask[..., :pos] = 0.0
        mask[..., max_seq] = 0.0
        feed = dict(
            cache1,
            x_in=x[:, pos : pos + 1],
            attn_mask=mask,
            cos_t=cos_t[:, :, pos : pos + 1],
            sin_t=sin_t[:, :, pos : pos + 1],
        )
        out, *updates = sess1.run(None, feed)
        xs1.append(out)
        for key, upd in zip(kv_keys, updates, strict=True):
            cache1[key][:, :, pos : pos + 1] = upd
    ref_x = np.concatenate(xs1, axis=1)

    mask16 = np.full((1, 1, seq_len, max_seq + seq_len), lm.MASK_NEG, np.float32)
    mask16[..., max_seq:] = np.triu(mask16[..., max_seq:], k=1)
    feed16 = {k: np.zeros((1, kv, max_seq, hd), np.float32) for k in kv_keys}
    feed16.update(x_in=x, attn_mask=mask16, cos_t=cos_t, sin_t=sin_t)
    pf_x, *pf_updates = sess16.run(None, feed16)

    lm._check_prefill("tiny_x", ref_x, pf_x, limit=1e-2)
    for key, upd in zip(kv_keys, pf_updates, strict=True):
        lm._check_prefill(f"tiny_{key}", cache1[key][:, :, :seq_len], upd, limit=1e-2)


@pytest.mark.parametrize("fault", [None, "hidden", "kv", "decode", "nan", "missing", "short", "layout"])
def test_prefill_vs_decode(monkeypatch, tmp_path, fault):
    calls = []

    class Session:
        def __init__(self, path, **kwargs):
            self.name = Path(path).name
            self.prefill = ".pf16." in self.name
            if fault == "missing" and self.prefill:
                raise FileNotFoundError(path)

        def get_modelmeta(self):
            props = {}
            if self.prefill and fault != "layout":
                props[lm.PF16_RESIDUAL_LAYOUT_KEY] = lm.PF16_RESIDUAL_LAYOUT_VALUE
            return SimpleNamespace(custom_metadata_map=props)

        def run(self, names, feed):
            calls.append(self.name)
            x = feed["x_in"].copy()
            size = 16 if self.prefill else 1
            assert x.shape[1] == size
            pos = int(x[0, 0, 0]) - 1
            mask = feed["attn_mask"][0, 0]
            assert np.array_equal(mask[:, 64:] == 0, np.tri(size, dtype=bool))
            assert np.all(mask[:, :pos] == 0) and np.all(mask[:, pos:64] < 0)
            assert ("cos_t" in feed) == ("res_lm" not in self.name)
            assert np.all(feed["k_in_0"][:, :, :pos] == 1)
            kv = [np.ones((1, 2, size, 128), np.float32)
                  for key in feed if key.startswith(("k_in_", "v_in_"))]
            if self.prefill:
                if fault == "hidden":
                    x[:, 7] *= 2
                if fault == "kv":
                    kv[-1][:, 1, 5] = 0
                if fault == "nan":
                    kv[-1][0, 0, 0, 0] = np.nan
            elif pos == 16 and fault == "decode" and any(".pf16." in c for c in calls):
                x *= 2
            return [x, *kv]

    monkeypatch.setattr(ort, "InferenceSession", Session)
    steps = []
    for i in range(16 if fault == "short" else 17):
        x = np.full((1, 1, 4), i + 1, np.float32)
        steps.append(dict(pos=i, base_x_in=x, res_x_in=x))
    rope = np.ones((1, 1, 64, 128), np.float32)
    if fault:
        with pytest.raises(FileNotFoundError if fault == "missing" else ValueError):
            lm.verify_prefill(tmp_path, steps, rope, rope, 64, 16)
    else:
        lm.verify_prefill(tmp_path, steps, rope, rope, 64, 16)
        for shard in ("base_lm.p0", "base_lm.p1", "res_lm"):
            assert calls.count(f"voxcpm2.{shard}.onnx") == 18
            assert calls.count(f"voxcpm2.{shard}.pf16.onnx") == 1


@pytest.mark.parametrize(("name", "graph_width", "calib_width"), [
    ("xiaomi18-mixed-256", 256, 256),
    ("xiaomi18-mixed-512", 512, 256),
    ("voxcpm2-v3", 512, 512),
])
def test_recipe_cli_keeps_graph_and_calibration_widths_distinct(
    tmp_path, monkeypatch, name, graph_width, calib_width
):
    """Exercise the actual LM CLI and cache without loading a model or running inference."""
    from contextlib import nullcontext
    import json
    import model_recipe

    spec, _ = model_recipe.resolve(name)
    _, _, decode, prefill = model_recipe.export_commands(spec, tmp_path, tmp_path, tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"lm_config": {
        "kv_channels": 4, "rope_theta": 10000, "max_position_embeddings": 2048,
        "rope_scaling": {"original_max_position_embeddings": 2048, "short_factor": [1, 1]},
    }}))
    (tmp_path / "tokenizer.json").write_text('{"model":{"vocab":{}}}')
    (tmp_path / "_calib_v2_cache.npz").touch()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda _: None, from_numpy=np.asarray))
    monkeypatch.setitem(sys.modules, "safetensors", SimpleNamespace(safe_open=lambda *a, **k: nullcontext({})))
    monkeypatch.setattr(lm, "LazySafeTensorDict", lambda _: {})
    calls = []

    def collect(sd, cfg, vocab, cos, sin, *args, max_seq):
        assert cos.shape[2] == sin.shape[2] == max_seq == calib_width
        calls.append("calibrate")
        inputs = dict.fromkeys(("base_x_in", "base_out", "res_x_in", "res_out"), np.zeros((1, 1, 4)))
        return {}, {}, [dict(inputs, pos=0, is_audio=False)]

    def export(sd, trace, module, start, end, **kwargs):
        assert kwargs["max_seq"] == graph_width
        if name.startswith("xiaomi18-") and module == "base_lm":
            assert kwargs["w8_down_layers"] == {1, 26}
            assert kwargs["fp16_down_layers"] == {2, 27}.intersection(range(start, end))
        calls.append(kwargs["seq_len"])

    def verify(out, steps, cos, sin, max_seq, seq_len=1):
        assert cos.shape[2] == sin.shape[2] == max_seq == graph_width
        calls.append(f"verify{seq_len}")
        return {}

    monkeypatch.setattr(lm, "collect_lm_traces", collect)
    monkeypatch.setattr(lm, "export_lm_shard_w4a16", export)
    monkeypatch.setattr(lm, "verify_lm_shards", verify)
    monkeypatch.setattr(lm, "verify_prefill", verify)
    for command in (decode, prefill):
        monkeypatch.setattr(sys, "argv", command)
        lm.main()
    assert calls == ["calibrate", 1, 1, 1, "verify1", 16, 16, 16, "verify16"]

    cache = tmp_path / "_lm_calib_cache.npz"
    other_width = 512 if calib_width == 256 else 256
    with pytest.raises(ValueError, match="calib_max_seq"):
        lm.load_lm_calib_cache(cache, graph_width, calib_max_seq=other_width)
    with pytest.raises(ValueError, match="max_seq"):
        lm.load_lm_calib_cache(cache, 256 if graph_width == 512 else 512, calib_max_seq=calib_width)
