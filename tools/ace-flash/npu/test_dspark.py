"""Unit tests for ACE Music Flash DSpark drafter export and WY rollback metadata."""

from pathlib import Path
import struct
import sys

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cache_graph as cg
import export_dspark as ed


def _synthetic_dspark_npz() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    w = {
        "fc.weight": rng.standard_normal((2048, 10240), dtype=np.float32).astype(np.float16) * 0.02,
        "hidden_norm.weight": np.ones(2048, dtype=np.float32),
        "norm.weight": np.ones(2048, dtype=np.float32),
        "markov_head.markov_w1.weight": rng.standard_normal((32801, 256), dtype=np.float32).astype(np.float16) * 0.02,
        "markov_head.markov_w2.weight": rng.standard_normal((32801, 256), dtype=np.float32).astype(np.float16) * 0.02,
    }
    for i in range(ed.DSPARK_LAYERS):
        p = f"layers.{i}."
        w[p + "input_layernorm.weight"] = np.ones(2048, dtype=np.float32)
        w[p + "post_attention_layernorm.weight"] = np.ones(2048, dtype=np.float32)
        w[p + "self_attn.q_norm.weight"] = np.ones(256, dtype=np.float32)
        w[p + "self_attn.k_norm.weight"] = np.ones(256, dtype=np.float32)
        for name, sh in [
            ("self_attn.q_proj", (2048, 2048)),
            ("self_attn.k_proj", (512, 2048)),
            ("self_attn.v_proj", (512, 2048)),
            ("self_attn.o_proj", (2048, 2048)),
            ("mlp.gate_proj", (6144, 2048)),
            ("mlp.up_proj", (6144, 2048)),
            ("mlp.down_proj", (2048, 6144)),
        ]:
            w[p + name + ".weight"] = (rng.standard_normal(sh) * 0.02).astype(np.float16)
    return w


def test_dspark_ctrl_bidirectional_block_mask():
    cap = 1104
    ctx = 317
    ctrl = ed.dspark_draft_ctrl(ctx, cap, n=8)
    assert ctrl.shape == (8, 1408)
    # RoPE unit norm check across full 128 frequency pairs
    c, s = ctrl[:, :128], ctrl[:, 128:256]
    np.testing.assert_allclose(c * c + s * s, 1.0, atol=1e-5)
    # Context [0..ctx) and full bidirectional block [cap..cap+8) must be unmasked (0.0)
    assert np.all(ctrl[:, 256 : 256 + ctx] == 0.0)
    assert np.all(ctrl[:, 256 + ctx : 256 + cap] == -10000.0)
    assert np.all(ctrl[:, 256 + cap : 256 + cap + 8] == 0.0)


def test_pack_markov_bin_header_and_size(tmp_path):
    w = {
        "markov_head.markov_w1.weight": np.zeros((32801, 256), dtype=np.float16),
        "markov_head.markov_w2.weight": np.ones((32801, 256), dtype=np.float16),
    }
    out = tmp_path / "dspark_markov.bin"
    ed.pack_markov_bin(w, out)
    raw = out.read_bytes()
    assert raw[:8] == b"ACMK0001"
    vocab, rank = struct.unpack("<II", raw[8:16])
    assert (vocab, rank) == (32768, 256)
    expected_bytes = 16 + 2 * 32768 * 256 * 2
    assert len(raw) == expected_bytes


def test_controls_direct_supports_v8_and_v9():
    for n in (1, 8, 9, 16):
        c = cg.controls_direct(317, n, capacity=1104)
        assert c.shape == (n, 1280)
        assert np.all(c[:, 64 : 64 + 317] == 0.0)
        assert np.all(c[:, 64 + 317 : 64 + 1104] == -10000.0)
        for i in range(n):
            assert np.all(c[i, 64 + 1104 : 64 + 1104 + i + 1] == 0.0)
            if i + 1 < n:
                assert np.all(c[i, 64 + 1104 + i + 1 : 64 + 1104 + n] == -10000.0)


def test_dspark_append_no_input_layernorm_and_shapes(tmp_path):
    npz = _synthetic_dspark_npz()
    out = tmp_path / "dspark_append.onnx"
    ed.DSparkGraph(npz, quant=None).build_append(8, out)
    m = onnx.load(out, load_external_data=False)
    ins = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in m.graph.input}
    outs = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in m.graph.output}
    assert ins == {"taps_in": [8, 10240], "rope_in": [8, 256]}
    assert outs == {"k_new": [5, 2, 8, 256], "v_new": [5, 2, 8, 256]}
