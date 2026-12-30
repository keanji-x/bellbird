"""Linux-runnable unit tests for the Apple Silicon 16-slot CoreML toolchain.

Zero dependency on `coremltools`, `torch`, or `gguf`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ACE_FLASH_DIR = HERE.parent
REPO_ROOT = ACE_FLASH_DIR.parents[1]
for _p in (str(ACE_FLASH_DIR), str(ACE_FLASH_DIR / "npu"), str(REPO_ROOT / "tools" / "qtts-packer")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from coreml import ane_layers  # noqa: E402
from coreml import compat_gate  # noqa: E402
from coreml import export_16slot_bundle as exp16  # noqa: E402
from coreml import manifest_gen as mg  # noqa: E402
from coreml import pack_cpu_stages as pcs  # noqa: E402
from coreml import quant_rules as qr  # noqa: E402
from qtts_packer.format import QuantDType, inspect_qtts_container  # noqa: E402
from qtts_packer.header import read_qtts_header  # noqa: E402
from qtts_packer.quant import dequantize_q4_0_g32  # noqa: E402


def _import_pack_ace_qtts():
    """Import `pack_ace_qtts` cleanly without leaking stub modules into pytest."""
    injected: list[str] = []
    try:
        if "gguf" not in sys.modules:
            try:
                import gguf  # noqa: F401
            except ModuleNotFoundError:
                g = types.ModuleType("gguf")
                g.GGUFReader = object
                g.GGUFValueType = types.SimpleNamespace(ARRAY=9, UINT8=0)
                sys.modules["gguf"] = g
                injected.append("gguf")
        if "onnx" not in sys.modules:
            try:
                import onnx  # noqa: F401
            except ModuleNotFoundError:
                o = types.ModuleType("onnx")
                o.TensorProto = object
                o.numpy_helper = types.ModuleType("onnx.numpy_helper")
                o.helper = types.ModuleType("onnx.helper")
                sys.modules["onnx"] = o
                injected.append("onnx")
        import pack_ace_qtts as mod  # noqa: E402

        return mod
    finally:
        for name in injected:
            sys.modules.pop(name, None)


paq = _import_pack_ace_qtts()

COMPACT_TEXT_DIMS = pcs.TextTowerDims(
    hidden=128,
    ffn=256,
    out_dim=2048,
    total_layers=4,
    gdn_heads=2,
    gdn_head_dim=64,
    q_heads=2,
    kv_heads=2,
    head_dim=64,
)


def _make_synthetic_cpu_weights(
    dims: pcs.TextTowerDims = COMPACT_TEXT_DIMS,
    *,
    include_target_bias: bool = True,
    seed: int = 123,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w: dict[str, np.ndarray] = {}

    def r2(shape: tuple[int, ...], scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    # Helpers (exact production dims matching weights.rs)
    w["loop/projection.weight"] = r2((2048, 2048), 0.02)
    w["loop/projection.bias"] = r2((2048,), 0.01)
    w["loop/scale"] = np.full((2048,), 0.5, dtype=np.float32)

    w["dit/model.src_proj.weight"] = r2((2048, 128), 0.05)
    w["dit/model.src_proj.bias"] = r2((2048,), 0.01)
    w["dit/model.proj_in.weight"] = r2((2048, 8192), 0.01)
    w["dit/model.proj_in.bias"] = r2((2048,), 0.01)
    w["dit/model.embeddings.ace_music_token_proj.weight"] = r2((2048, 512), 0.02)
    w["dit/model.target_proj.weight"] = r2((2048, 128), 0.03)
    if include_target_bias:
        w["dit/model.target_proj.bias"] = r2((2048,), 0.01)
    w["dit/model.t_embed.mlp.0.weight"] = r2((2048, 256), 0.03)
    w["dit/model.t_embed.mlp.0.bias"] = r2((2048,), 0.01)
    w["dit/model.t_embed.mlp.2.weight"] = r2((2048, 2048), 0.02)
    w["dit/model.t_embed.mlp.2.bias"] = r2((2048,), 0.01)

    w["dit/model.final_norm.weight"] = r2((2048,), 0.05)
    w["dit/model.proj_out.weight"] = r2((2048, 2048), 0.02)
    w["dit/model.proj_out.bias"] = r2((2048,), 0.01)
    w["dit/model.flow_head.weight"] = r2((128, 2048), 0.02)
    w["dit/model.flow_head.bias"] = r2((128,), 0.01)

    gdn_inner = dims.gdn_heads * dims.gdn_head_dim
    qkv_dim = gdn_inner * 3
    attn_q_dim = dims.q_heads * dims.head_dim * 2
    attn_inner = dims.q_heads * dims.head_dim
    kv_dim = dims.kv_heads * dims.head_dim

    for tower, proj_name in (("prompt", "prompt_proj"), ("lyrics", "lyric_proj")):
        for i in range(dims.total_layers):
            p = f"dit/{tower}_encoder.layers.{i}"
            w[f"{p}.input_layernorm.weight"] = r2((dims.hidden,), 0.05)
            w[f"{p}.post_attention_layernorm.weight"] = r2((dims.hidden,), 0.05)
            if i % 4 == 3:
                w[f"{p}.self_attn.q_proj.weight"] = r2((attn_q_dim, dims.hidden))
                w[f"{p}.self_attn.k_proj.weight"] = r2((kv_dim, dims.hidden))
                w[f"{p}.self_attn.v_proj.weight"] = r2((kv_dim, dims.hidden))
                w[f"{p}.self_attn.o_proj.weight"] = r2((dims.hidden, attn_inner))
                w[f"{p}.self_attn.q_norm.weight"] = r2((dims.head_dim,))
                w[f"{p}.self_attn.k_norm.weight"] = r2((dims.head_dim,))
            else:
                w[f"{p}.linear_attn.in_proj_qkv.weight"] = r2((qkv_dim, dims.hidden))
                w[f"{p}.linear_attn.in_proj_b.weight"] = r2((dims.gdn_heads, dims.hidden))
                w[f"{p}.linear_attn.in_proj_a.weight"] = r2((dims.gdn_heads, dims.hidden))
                w[f"{p}.linear_attn.in_proj_z.weight"] = r2((gdn_inner, dims.hidden))
                w[f"{p}.linear_attn.out_proj.weight"] = r2((dims.hidden, gdn_inner))
                # Store as GGUF-style [qkv_dim, 1, 4] to exercise reshaping to [qkv_dim, 4].
                w[f"{p}.linear_attn.conv1d.weight"] = r2((qkv_dim, 1, 4))
                w[f"{p}.linear_attn.dt_bias"] = r2((dims.gdn_heads,))
                w[f"{p}.linear_attn.A_log"] = r2((dims.gdn_heads,))
                w[f"{p}.linear_attn.norm.weight"] = r2((dims.gdn_head_dim,))
            w[f"{p}.mlp.gate_proj.weight"] = r2((dims.ffn, dims.hidden))
            w[f"{p}.mlp.up_proj.weight"] = r2((dims.ffn, dims.hidden))
            down_w = r2((dims.hidden, dims.ffn))
            if tower == "lyrics" and i == dims.total_layers - 1:
                down_w[:] = 1.0  # sentinel proving we do NOT divide by 32 on CPU FP32 path
            w[f"{p}.mlp.down_proj.weight"] = down_w

        w[f"dit/{tower}_encoder.norm.weight"] = r2((dims.hidden,))
        w[f"dit/model.{proj_name}.weight"] = r2((dims.out_dim, dims.hidden))
        w[f"dit/model.{proj_name}.bias"] = r2((dims.out_dim,))

    return w


def _minimal_tok_bytes() -> bytes:
    return json.dumps(
        {
            "version": "1.0",
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": ["a b"]},
        }
    ).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. pack_cpu_stages.py tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text_quant", "expected_dtype", "expected_gs"),
    [
        ("q4_0_g32", QuantDType.Q4_0G32, 32),
        ("q8_0_g32", QuantDType.Q8_0G32, 32),
        ("f16", QuantDType.F16, 0),
    ],
)
def test_pack_cpu_stages_all_text_quants_and_contract(
    tmp_path: Path,
    text_quant: str,
    expected_dtype: QuantDType,
    expected_gs: int,
):
    fp_hex = "0123456789abcdef0123456789abcdef"
    weights = _make_synthetic_cpu_weights()
    out_path = tmp_path / f"cpu_stages_{text_quant}.qtts"

    fp_bytes, nbytes = pcs.pack_cpu_stages_from_weights(
        weights,
        out_path,
        model_fp_hex=fp_hex,
        text_quant=text_quant,
        text_dims=COMPACT_TEXT_DIMS,
    )
    assert fp_bytes == bytes.fromhex(fp_hex)
    assert nbytes == out_path.stat().st_size

    hdr = read_qtts_header(out_path, verify_crc=True)
    assert hdr["model_fp_hex"] == fp_hex
    assert hdr["metadata"]["model_config"]["model_fp"] == fp_hex
    assert hdr["metadata"]["model_config"]["text_quant"] == text_quant
    assert hdr["version"] == 1

    with out_path.open("rb") as f:
        assert f.read(8) == b"QTTS0001"

    rb = inspect_qtts_container(out_path)
    t = rb.tensors

    # Helper contracts
    assert t["cpu.write.projection.weight"]["dtype"] == QuantDType.F16
    assert t["cpu.write.projection.weight"]["shape"] == (2048, 2048)
    assert t["cpu.write.projection.bias"]["dtype"] == QuantDType.F32
    assert t["cpu.write.scale"]["dtype"] == QuantDType.F32
    assert t["cpu.write.scale"]["shape"] == (2048,)

    assert t["cpu.front.src_proj.weight"]["shape"] == (2048, 128)
    assert t["cpu.front.proj_in.weight"]["shape"] == (2048, 8192)
    assert t["cpu.front.music_proj.weight"]["shape"] == (2048, 512)
    assert t["cpu.front.target_proj.bias"]["shape"] == (2048,)
    assert t["cpu.front.step_target_proj.weight"]["shape"] == (2048, 128)
    assert t["cpu.front.step_target_proj.weight"]["dtype"] == QuantDType.F16
    # Strictly forbidden bias tensor!
    assert "cpu.front.step_target_proj.bias" not in t

    # Verify exact pre-multiplied step_target_proj = proj_in[:, :2048] @ target_proj
    expected_step = (
        weights["dit/model.proj_in.weight"][:, :2048] @ weights["dit/model.target_proj.weight"]
    ).astype(np.float16)
    e_step = t["cpu.front.step_target_proj.weight"]
    with out_path.open("rb") as f:
        f.seek(e_step["data_offset"])
        got_step = np.frombuffer(f.read(e_step["data_len"]), dtype="<f2").reshape(2048, 128)
    np.testing.assert_array_equal(got_step, expected_step)

    assert t["cpu.front.t_embed.mlp.0.weight"]["shape"] == (2048, 256)
    assert t["cpu.front.t_embed.mlp.2.weight"]["shape"] == (2048, 2048)
    assert t["cpu.tail.final_norm.weight"]["dtype"] == QuantDType.F32
    assert t["cpu.tail.proj_out.weight"]["shape"] == (2048, 2048)
    assert t["cpu.tail.flow_head.weight"]["shape"] == (128, 2048)

    # Text tower contracts + lyrics last down_proj NOT scaled by 1/32
    for tower in ("prompt", "lyrics"):
        assert t[f"cpu.{tower}.norm.weight"]["dtype"] == QuantDType.F32
        assert t[f"cpu.{tower}.dit_proj.weight"]["dtype"] == expected_dtype
        assert t[f"cpu.{tower}.dit_proj.weight"]["group_size"] == expected_gs
        assert t[f"cpu.{tower}.dit_proj.weight"]["shape"] == (2048, COMPACT_TEXT_DIMS.hidden)
        assert t[f"cpu.{tower}.dit_proj.bias"]["dtype"] == QuantDType.F32
        for i in range(COMPACT_TEXT_DIMS.total_layers):
            lp = f"cpu.{tower}.layers.{i}"
            assert t[f"{lp}.input_layernorm.weight"]["dtype"] == QuantDType.F32
            assert t[f"{lp}.post_attention_layernorm.weight"]["dtype"] == QuantDType.F32
            assert t[f"{lp}.mlp.gate_proj.weight"]["dtype"] == expected_dtype
            assert t[f"{lp}.mlp.down_proj.weight"]["dtype"] == expected_dtype
            if i % 4 == 3:
                assert t[f"{lp}.self_attn.q_proj.weight"]["dtype"] == expected_dtype
                assert t[f"{lp}.self_attn.q_norm.weight"]["dtype"] == QuantDType.F32
            else:
                conv_entry = t[f"{lp}.linear_attn.conv1d.weight"]
                assert conv_entry["dtype"] == QuantDType.F32
                assert conv_entry["shape"] == (COMPACT_TEXT_DIMS.gdn_heads * COMPACT_TEXT_DIMS.gdn_head_dim * 3, 4)
                # Tiny projections stay F16 for precision
                assert t[f"{lp}.linear_attn.in_proj_a.weight"]["dtype"] == QuantDType.F16
                assert t[f"{lp}.linear_attn.in_proj_b.weight"]["dtype"] == QuantDType.F16
                assert t[f"{lp}.linear_attn.dt_bias"]["dtype"] == QuantDType.F32
                assert t[f"{lp}.linear_attn.A_log"]["dtype"] == QuantDType.F32
                assert t[f"{lp}.linear_attn.norm.weight"]["dtype"] == QuantDType.F32

    # Verify lyrics last-layer down_proj sentinel remained ~1.0 (not 1/32 = 0.03125).
    last_down = t[f"cpu.lyrics.layers.{COMPACT_TEXT_DIMS.total_layers - 1}.mlp.down_proj.weight"]
    with out_path.open("rb") as f:
        f.seek(last_down["data_offset"])
        raw = f.read(last_down["data_len"])
    if text_quant == "q4_0_g32":
        vals = dequantize_q4_0_g32(raw, COMPACT_TEXT_DIMS.hidden, COMPACT_TEXT_DIMS.ffn, 32)
        assert float(np.mean(vals)) == pytest.approx(1.0, abs=0.05)
    elif text_quant == "f16":
        vals = np.frombuffer(raw, dtype="<f2")
        assert float(np.mean(vals)) == pytest.approx(1.0, abs=1e-3)


def test_pack_cpu_stages_rejects_bad_fp_and_optional_bias_absent(tmp_path: Path):
    weights = _make_synthetic_cpu_weights(include_target_bias=False)
    with pytest.raises(ValueError, match="model_fp"):
        pcs.pack_cpu_stages_from_weights(
            weights, tmp_path / "bad.qtts", model_fp_hex="NOT_HEX", text_dims=COMPACT_TEXT_DIMS
        )
    out = tmp_path / "no_tbias.qtts"
    pcs.pack_cpu_stages_from_weights(
        weights, out, model_fp_hex="a" * 32, text_quant="f16", text_dims=COMPACT_TEXT_DIMS
    )
    rb = inspect_qtts_container(out)
    assert "cpu.front.target_proj.bias" not in rb.tensors
    assert "cpu.front.step_target_proj.bias" not in rb.tensors

    # Parent .qtts fingerprint & 5-dim + embedded Markov validation round-trip via pack_ace_qtts.
    import struct

    markov = b"ACMK0001" + struct.pack("<II", 2, 2) + np.full((2, 2, 2), 0.25, dtype="<f2").tobytes()
    parent_no_mk = tmp_path / "ace_flash_no_mk.qtts"
    paq.build_ace_qtts(
        parent_no_mk,
        prompt_emb=np.zeros((2, 32), np.float32),
        lyrics_emb=np.zeros((2, 32), np.float32),
        lm_text_emb=np.zeros((2, 32), np.float32),
        lm_music_emb=np.zeros((2, 32), np.float32),
        lm_norm_w=np.zeros((32,), np.float32),
        loop_initial=np.zeros((64, 32), np.float32),
        loop_decay=np.ones((32,), np.float32),
        dit_music_emb=np.zeros((2, 16), np.float32),
        dit_mask_emb=np.zeros((2, 32), np.float32),
        dit_time_emb=np.zeros((4, 32), np.float32),
        dit_null_token=np.zeros((32,), np.float32),
        dit_silence_latents=np.zeros((4, 128), np.float32),
        vk_blob=None,
        tokenizer_bytes=_minimal_tok_bytes(),
        capacity=64,
        frames=4,
        prompt_max=4,
        lyrics_max=4,
        text_budget=8,
        omit_vk_blob=True,
    )
    with pytest.raises(ValueError, match="markov_blob"):
        pcs.validate_parent_qtts(
            parent_no_mk, capacity=64, frames=4, prompt_max=4, lyrics_max=4, text_budget=8
        )

    parent = tmp_path / "ace_flash.qtts"
    parent_fp, _ = paq.build_ace_qtts(
        parent,
        prompt_emb=np.zeros((2, 32), np.float32),
        lyrics_emb=np.zeros((2, 32), np.float32),
        lm_text_emb=np.zeros((2, 32), np.float32),
        lm_music_emb=np.zeros((2, 32), np.float32),
        lm_norm_w=np.zeros((32,), np.float32),
        loop_initial=np.zeros((64, 32), np.float32),
        loop_decay=np.ones((32,), np.float32),
        dit_music_emb=np.zeros((2, 16), np.float32),
        dit_mask_emb=np.zeros((2, 32), np.float32),
        dit_time_emb=np.zeros((4, 32), np.float32),
        dit_null_token=np.zeros((32,), np.float32),
        dit_silence_latents=np.zeros((4, 128), np.float32),
        vk_blob=None,
        tokenizer_bytes=_minimal_tok_bytes(),
        dspark_markov_blob=markov,
        capacity=64,
        frames=4,
        prompt_max=4,
        lyrics_max=4,
        text_budget=8,
        omit_vk_blob=True,
    )
    assert pcs.read_parent_qtts_model_fp(parent) == parent_fp.hex()
    assert (
        pcs.validate_parent_qtts(
            parent, capacity=64, frames=4, prompt_max=4, lyrics_max=4, text_budget=8
        )
        == parent_fp.hex()
    )
    with pytest.raises(ValueError, match="frames"):
        pcs.validate_parent_qtts(
            parent, capacity=64, frames=8, prompt_max=4, lyrics_max=4, text_budget=8
        )


# ---------------------------------------------------------------------------
# 2. quant_rules.py tests
# ---------------------------------------------------------------------------
def test_quant_rules_dead_zero_envelope_and_linter():
    # fix_dead_zero_rows
    w = np.array([[0.0, 0.0, 0.0], [1.0, -2.0, 3.0]], dtype=np.float32)
    fixed = qr.fix_dead_zero_rows(w)
    assert fixed[0, 0] == pytest.approx(1e-4)
    np.testing.assert_array_equal(fixed[1], w[1])
    assert w[0, 0] == 0.0  # non-mutating

    # 16-slot inventory
    assert len(qr.SLOT16_CORE_ANE_SUBGRAPHS) == 16
    assert qr.quant_recipe_for("music0") == "LUT6_g32"
    assert qr.quant_recipe_for("dspark_draft") == "LUT6_g32"
    assert qr.quant_recipe_for("dspark_append") == "FP16"
    assert qr.quant_recipe_for("head_raw") == "W8"
    assert qr.quant_recipe_for("dit2_b") == "INT8_ch"
    assert qr.quant_recipe_for("vocoder_256") == "FP16"

    # Safe envelope positive & negative
    assert qr.validate_safe_envelope("dit0_a", 4, 3200, 110 * 1024 * 1024) == []
    assert qr.validate_safe_envelope("prompt0_a", 6, 3600, 180 * 1024 * 1024) == []
    assert qr.validate_safe_envelope("dit2_b", 4, 4100, 120 * 1024 * 1024, has_cross_attn=True) == []
    assert qr.validate_safe_envelope("prompt0", 12, 7099, 240 * 1024 * 1024)
    assert qr.validate_safe_envelope("dit2", 8, 5000, 220 * 1024 * 1024, has_cross_attn=True)
    assert qr.validate_safe_envelope("big_ops", 4, 6000, 100 * 1024 * 1024)
    assert qr.validate_safe_envelope("big_w", 4, 1000, 260 * 1024 * 1024)

    # MIL linter positive & negative
    assert qr.lint_mil_ops(["conv", "mul", "add", {"op_type": "clip", "alpha": -14.0, "beta": 0.0}]) == []
    assert qr.lint_mil_ops([{"op_type": "reverse", "rank": 4}])
    assert qr.lint_mil_ops(["conv2d", "add", "abs"])
    assert qr.lint_mil_ops([{"op_type": "clip", "alpha": -14.0, "beta": float("inf")}])
    assert qr.lint_mil_ops([{"op_type": "clip", "alpha": -14.0}])
    assert qr.lint_mil_ops([{"op_type": "silu", "strict_activation": True}])


# ---------------------------------------------------------------------------
# 3. manifest_gen.py tests
# ---------------------------------------------------------------------------
def test_manifest_gen_matches_rust_contracts(tmp_path: Path):
    # Golden vectors from crates/voice-ace/src/flash/config_tests.rs
    assert mg.lm_ctrl_width(328, 16) == 512
    assert mg.lm_ctrl_width(1104, 16) == 1280
    assert mg.lm_ctrl_width(8, 8) == 128
    assert mg.dspark_ctrl_width(1104, 8) == 1408

    fp_hex = "b" * 32
    man, audits = mg.write_coreml_manifest_and_audits(tmp_path, model_fp=fp_hex)
    assert man["schema_version"] == 1
    assert man["backend_id"] == "coreml"
    assert man["target_tag"] == "coreml:ane"
    assert man["model_fp"] == fp_hex
    assert "compile_options" not in man
    assert man["ace_bundle"]["varlen"] is True
    assert man["ace_bundle"]["dit_seq"] == 510 + 2 + 256
    assert man["ace_bundle"]["dspark"]["append_seqs"] == [1, 4, 16]
    assert len(man["subgraphs"]) == 20
    assert len(audits) == 20

    # music0..5 verify_8 & tap_out presence matches DSPARK_SHARD_TAP_LAYER
    for i in range(6):
        a = json.loads((tmp_path / f"music{i}.audit.json").read_text(encoding="utf-8"))
        assert "v8_inputs" in a and "v8_outputs" in a
        assert a["v8_outputs"]["gdn_trace"] == [1947, 128]
        if i in (0, 1, 4, 5):
            assert a["v8_outputs"]["tap_out"] == [8, 2048]
        else:
            assert "tap_out" not in a["v8_outputs"]

    ds = json.loads((tmp_path / "dspark_draft.audit.json").read_text(encoding="utf-8"))
    assert ds["append_inputs"] == {"taps_in": [1, 10240], "rope_in": [1, 256]}
    assert ds["append_outputs"] == {"k_new": [5, 2, 1, 256], "v_new": [5, 2, 1, 256]}
    assert ds["append_seqs"] == [1, 4, 16]
    assert ds["max_append_seq"] == 16

    for sg in ("dit0", "dit1", "dit2", "tail"):
        a = json.loads((tmp_path / f"{sg}.audit.json").read_text(encoding="utf-8"))
        assert a["inputs"]["valid_mask"] == [768, 1]

    # P2-3: write.audit.json exposes v8 and pf16 shapes for batched DSpark verify/prefill.
    wa = json.loads((tmp_path / "write.audit.json").read_text(encoding="utf-8"))
    assert wa["v8_inputs"] == {"x": [8, 2048]}
    assert wa["v8_outputs"] == {"y": [8, 2048]}
    assert wa["pf_inputs"] == {"x": [16, 2048]}
    assert wa["pf_outputs"] == {"y": [16, 2048]}

    wa_pf8 = mg.build_coreml_audits(prefill=8)["write"]
    assert wa_pf8["v8_inputs"] == {"x": [8, 2048]}
    assert "pf_inputs" not in wa_pf8

    # P1-2 / P2-2: strict prefill in (8, 16), MAX_TENSOR_LEN, append_seqs, and dit_seq % 64 == 0.
    with pytest.raises(ValueError, match="prefill"):
        mg.build_coreml_manifest(model_fp=fp_hex, prefill=1)
    with pytest.raises(ValueError, match="prefill"):
        mg.build_coreml_manifest(model_fp=fp_hex, prefill=4)
    with pytest.raises(ValueError, match="MAX_TENSOR_LEN"):
        mg.validate_bundle_dims(
            capacity=1152, frames=256, prefill=16, prompt_max=8193, lyrics_max=384, text_budget=510
        )
    with pytest.raises(ValueError, match="multiple of 64"):
        mg.build_coreml_manifest(model_fp=fp_hex, text_budget=511)
    with pytest.raises(ValueError, match="ascending"):
        mg.build_coreml_manifest(model_fp=fp_hex, append_seqs=[16, 4, 1])
    with pytest.raises(ValueError, match="duplicates"):
        mg.build_coreml_manifest(model_fp=fp_hex, append_seqs=[1, 4, 4])
    with pytest.raises(ValueError, match="non-empty"):
        mg.build_coreml_manifest(model_fp=fp_hex, append_seqs=[])
    with pytest.raises(ValueError, match="contain 1"):
        mg.build_coreml_manifest(model_fp=fp_hex, append_seqs=[4, 16])
    with pytest.raises(ValueError, match="dit_seq"):
        mg.build_coreml_manifest(model_fp=fp_hex, dit_seq=999)
    # Capacities > 4096 up to physical weight ceiling (24576) validate cleanly; above 24576 fails.
    man_6144 = mg.build_coreml_manifest(model_fp=fp_hex, capacity=6144)
    assert man_6144["ace_bundle"]["capacity"] == 6144
    assert "compile_options" not in man_6144
    with pytest.raises(ValueError, match="24576"):
        mg.build_coreml_manifest(model_fp=fp_hex, capacity=24577)


def test_manifest_gen_optional_align_attn():
    fp_hex = "a" * 32
    man_off = mg.build_coreml_manifest(model_fp=fp_hex)
    aud_off = mg.build_coreml_audits()
    assert "align_attn" not in man_off["ace_bundle"]
    for i in range(6):
        assert "align_attn" not in aud_off[f"music{i}"]["outputs"]
        assert "align_attn" not in aud_off[f"music{i}"]["pf_outputs"]
        assert "align_attn" not in aud_off[f"music{i}"]["v8_outputs"]

    man_on = mg.build_coreml_manifest(model_fp=fp_hex, align_prefix_cap=512)
    aud_on = mg.build_coreml_audits(align_prefix_cap=512)
    assert man_on["ace_bundle"]["align_attn"] == {
        "shard": "music4",
        "prefix_cap": 512,
        "lookahead_ms": 700,
        "blank_prob": 0.20,
    }
    for i in range(6):
        a = aud_on[f"music{i}"]
        if i == 4:
            assert a["outputs"]["align_attn"] == [1, 512]
            assert a["pf_outputs"]["align_attn"] == [16, 512]
            assert a["v8_outputs"]["align_attn"] == [8, 512]
        else:
            assert "align_attn" not in a["outputs"]
            assert "align_attn" not in a["pf_outputs"]
            assert "align_attn" not in a["v8_outputs"]

    # Positive f32 subnormal stays strictly > 0.0 and < 1.0 in f32.
    assert mg.build_coreml_manifest(model_fp=fp_hex, align_prefix_cap=256, align_blank_prob=1e-45)[
        "ace_bundle"
    ]["align_attn"]["blank_prob"] == 1e-45

    for kwargs, match in (
        ({"align_prefix_cap": 0}, "align_prefix_cap"),
        ({"align_prefix_cap": mg.DEFAULT_CAPACITY + 1}, "align_prefix_cap"),
        ({"align_prefix_cap": 256, "align_shard": "dit0"}, "align_shard"),
        ({"align_prefix_cap": 256, "align_lookahead_ms": 5001}, "align_lookahead_ms"),
        ({"align_prefix_cap": 256, "align_blank_prob": 0.0}, "align_blank_prob"),
        ({"align_prefix_cap": 256, "align_blank_prob": -0.0}, "align_blank_prob"),
        ({"align_prefix_cap": 256, "align_blank_prob": 1e-46}, "align_blank_prob"),
        ({"align_prefix_cap": 256, "align_blank_prob": 0.99999999}, "align_blank_prob"),
        ({"align_prefix_cap": 256, "align_blank_prob": 1.0}, "align_blank_prob"),
        ({"align_prefix_cap": 256, "align_blank_prob": -0.1}, "align_blank_prob"),
        ({"align_prefix_cap": 256, "align_blank_prob": float("nan")}, "align_blank_prob"),
    ):
        with pytest.raises(ValueError, match=match):
            mg.build_coreml_manifest(model_fp=fp_hex, **kwargs)
        with pytest.raises(ValueError, match=match):
            mg.build_coreml_audits(**kwargs)


def test_export_reuse_align_attn_and_prefill_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fp_old, fp_new = "1" * 32, "2" * 32
    gguf_dummy = tmp_path / "dummy.gguf"
    gguf_dummy.write_bytes(b"GGUF")

    def _fake_pack(_gguf: Path, out_qtts: Path, *, model_fp_hex: str, text_quant: str):
        pcs.pack_cpu_stages_from_weights(
            _make_synthetic_cpu_weights(),
            out_qtts,
            model_fp_hex=model_fp_hex,
            text_quant="f16",
            text_dims=COMPACT_TEXT_DIMS,
        )
        return bytes.fromhex(model_fp_hex), out_qtts.stat().st_size

    monkeypatch.setattr(exp16, "pack_cpu_stages_from_gguf", _fake_pack)

    src_off = tmp_path / "src_off"
    _build_fake_16slot_bundle(src_off, fp_old)

    # 1. Combining --reuse-coreml-dir with --align-prefix-cap is mutually exclusive -> fail-fast.
    with pytest.raises(ValueError, match="cannot be combined"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy,
            out_dir=tmp_path / "out_conflict",
            model_fp=fp_new,
            reuse_coreml_dir=src_off,
            align_prefix_cap=512,
        )

    # 2. Reuse inherits align_attn absence or presence directly from source manifest.
    out_off = tmp_path / "out_off"
    exp16.assemble_16slot_bundle(
        gguf_path=gguf_dummy, out_dir=out_off, model_fp=fp_new, reuse_coreml_dir=src_off
    )
    assert "align_attn" not in json.loads((out_off / "accel_bundle_manifest.json").read_text())["ace_bundle"]

    src_on = tmp_path / "src_on"
    _build_fake_16slot_bundle(src_on, fp_old)
    mg.write_coreml_manifest_and_audits(src_on, model_fp=fp_old, align_prefix_cap=512)
    out_on = tmp_path / "out_on"
    exp16.assemble_16slot_bundle(
        gguf_path=gguf_dummy, out_dir=out_on, model_fp=fp_new, reuse_coreml_dir=src_on
    )
    assert json.loads((out_on / "accel_bundle_manifest.json").read_text())["ace_bundle"]["align_attn"] == {
        "shard": "music4",
        "prefix_cap": 512,
        "lookahead_ms": 700,
        "blank_prob": 0.20,
    }
    assert json.loads((out_on / "music4.audit.json").read_text())["outputs"]["align_attn"] == [1, 512]

    # 3. Fixed prefill=16 enforced on both requested prefill and reused source manifest.
    with pytest.raises(ValueError, match="prefill=16"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy, out_dir=tmp_path / "out_pf8", model_fp=fp_new, reuse_coreml_dir=src_off, prefill=8
        )
    src_pf8 = tmp_path / "src_pf8"
    _build_fake_16slot_bundle(src_pf8, fp_old)
    mg.write_coreml_manifest_and_audits(src_pf8, model_fp=fp_old, prefill=8)
    with pytest.raises(ValueError, match="prefill"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy, out_dir=tmp_path / "bad_src_pf8", model_fp=fp_new, reuse_coreml_dir=src_pf8
        )

    # 4. Malformed reused align_attn (missing shard, extra key, explicit null) rejected fail-fast.
    for bad_align in (
        {"prefix_cap": 512},
        {"shard": "music4", "prefix_cap": 512, "extra": 1},
        {"shard": "music4", "prefix_cap": 512, "lookahead_ms": None},
    ):
        src_bad = tmp_path / f"src_bad_{len(bad_align)}_{'extra' in bad_align}"
        _build_fake_16slot_bundle(src_bad, fp_old)
        man_p = src_bad / "accel_bundle_manifest.json"
        doc = json.loads(man_p.read_text())
        doc["ace_bundle"]["align_attn"] = bad_align
        man_p.write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            exp16.assemble_16slot_bundle(
                gguf_path=gguf_dummy, out_dir=tmp_path / f"out_bad_{src_bad.name}", model_fp=fp_new, reuse_coreml_dir=src_bad
            )


# ---------------------------------------------------------------------------
# 4. compat_gate.py + export CLI tests
# ---------------------------------------------------------------------------
def _write_fake_mlc(path: Path) -> None:
    (path / "weights").mkdir(parents=True, exist_ok=True)
    (path / "metadata.json").write_text('{"ok":true}\n', encoding="utf-8")
    (path / "weights" / "weight.bin").write_bytes(b"abcd")


def _build_fake_16slot_bundle(bundle_dir: Path, fp_hex: str) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for name in qr.SLOT16_CORE_ANE_SUBGRAPHS:
        _write_fake_mlc(bundle_dir / f"{name}.mlmodelc")
    _write_fake_mlc(bundle_dir / "head.mlmodelc")
    (bundle_dir / "dspark_markov.bin").write_bytes(b"ACMK0001dummy")
    pcs.pack_cpu_stages_from_weights(
        _make_synthetic_cpu_weights(),
        bundle_dir / pcs.CPU_STAGES_FILENAME,
        model_fp_hex=fp_hex,
        text_quant="f16",
        text_dims=COMPACT_TEXT_DIMS,
    )
    mg.write_coreml_manifest_and_audits(bundle_dir, model_fp=fp_hex, vocoder_mode="monolithic")


def test_compat_gate_static_accepts_valid_and_rejects_bad(tmp_path: Path):
    fp = "c" * 32
    good = tmp_path / "good"
    _build_fake_16slot_bundle(good, fp)
    assert compat_gate.validate_16slot_bundle_static(good) == []

    # Reject vocoder_128 coexistence
    bad_v128 = tmp_path / "bad_v128"
    _build_fake_16slot_bundle(bad_v128, fp)
    _write_fake_mlc(bad_v128 / "vocoder_128.mlmodelc")
    assert any("vocoder_128" in e for e in compat_gate.validate_16slot_bundle_static(bad_v128))

    # Reject missing cpu_stages.qtts
    no_cpu = tmp_path / "no_cpu"
    _build_fake_16slot_bundle(no_cpu, fp)
    (no_cpu / pcs.CPU_STAGES_FILENAME).unlink()
    assert any("cpu_stages.qtts" in e for e in compat_gate.validate_16slot_bundle_static(no_cpu))

    # Reject mismatched fingerprint in cpu_stages.qtts
    bad_fp = tmp_path / "bad_fp"
    _build_fake_16slot_bundle(bad_fp, fp)
    pcs.pack_cpu_stages_from_weights(
        _make_synthetic_cpu_weights(),
        bad_fp / pcs.CPU_STAGES_FILENAME,
        model_fp_hex="d" * 32,
        text_quant="f16",
        text_dims=COMPACT_TEXT_DIMS,
    )
    assert any("fingerprint" in e for e in compat_gate.validate_16slot_bundle_static(bad_fp))

    # Reject single-shard dit0.mlmodelc
    single_dit = tmp_path / "single_dit"
    _build_fake_16slot_bundle(single_dit, fp)
    _write_fake_mlc(single_dit / "dit0.mlmodelc")
    assert any("dit0.mlmodelc" in e for e in compat_gate.validate_16slot_bundle_static(single_dit))

    # Reject CPU-hosted .mlmodelc (e.g. write.mlmodelc)
    cpu_mlc = tmp_path / "cpu_mlc"
    _build_fake_16slot_bundle(cpu_mlc, fp)
    _write_fake_mlc(cpu_mlc / "write.mlmodelc")
    assert any("write.mlmodelc" in e for e in compat_gate.validate_16slot_bundle_static(cpu_mlc))

    # P1-2: Reject missing head.mlmodelc
    no_head = tmp_path / "no_head"
    _build_fake_16slot_bundle(no_head, fp)
    shutil.rmtree(no_head / "head.mlmodelc")
    assert any("head.mlmodelc" in e for e in compat_gate.validate_16slot_bundle_static(no_head))

    # P1-2: Reject symlink inside .mlmodelc, zero-byte file, empty dir, depth > 8, entries > 2048, illegal _c
    sym_dir = tmp_path / "sym_dir"
    _build_fake_16slot_bundle(sym_dir, fp)
    target = tmp_path / "ext_target.bin"
    target.write_bytes(b"1234")
    (sym_dir / "music0.mlmodelc" / "linked.bin").symlink_to(target)
    assert any("symlink" in e for e in compat_gate.validate_16slot_bundle_static(sym_dir))

    zero_dir = tmp_path / "zero_dir"
    _build_fake_16slot_bundle(zero_dir, fp)
    (zero_dir / "music0.mlmodelc" / "empty.bin").write_bytes(b"")
    assert any("zero-byte" in e for e in compat_gate.validate_16slot_bundle_static(zero_dir))

    empty_mlc = tmp_path / "empty_mlc"
    _build_fake_16slot_bundle(empty_mlc, fp)
    shutil.rmtree(empty_mlc / "vocoder_256.mlmodelc")
    (empty_mlc / "vocoder_256.mlmodelc").mkdir()
    assert any("empty" in e for e in compat_gate.validate_16slot_bundle_static(empty_mlc))

    deep_mlc = tmp_path / "deep_mlc"
    _build_fake_16slot_bundle(deep_mlc, fp)
    cur = deep_mlc / "music1.mlmodelc"
    for i in range(compat_gate.MAX_MLMODELC_DEPTH + 1):
        cur = cur / f"d{i}"
    cur.mkdir(parents=True)
    (cur / "leaf.bin").write_bytes(b"x")
    assert any("max depth" in e for e in compat_gate.validate_16slot_bundle_static(deep_mlc))

    wide_mlc = tmp_path / "wide_mlc"
    _build_fake_16slot_bundle(wide_mlc, fp)
    for i in range(compat_gate.MAX_MLMODELC_ENTRIES + 1):
        (wide_mlc / "music2.mlmodelc" / f"f{i}.bin").write_bytes(b"x")
    assert any("entry count" in e for e in compat_gate.validate_16slot_bundle_static(wide_mlc))

    illegal_c = tmp_path / "illegal_c"
    _build_fake_16slot_bundle(illegal_c, fp)
    _write_fake_mlc(illegal_c / "dit0_c.mlmodelc")
    assert any("_c" in e for e in compat_gate.validate_16slot_bundle_static(illegal_c))

    illegal_music = tmp_path / "illegal_music"
    _build_fake_16slot_bundle(illegal_music, fp)
    _write_fake_mlc(illegal_music / "music0_a.mlmodelc")
    assert any("disallowed" in e for e in compat_gate.validate_16slot_bundle_static(illegal_music))

    # P2-2 (polish): Missing or null required ace_bundle integer field (e.g. dit_seq) must fail.
    null_dit_seq = tmp_path / "null_dit_seq"
    _build_fake_16slot_bundle(null_dit_seq, fp)
    man_path = null_dit_seq / "accel_bundle_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["ace_bundle"]["dit_seq"] = None
    man_path.write_text(json.dumps(man), encoding="utf-8")
    assert any("dit_seq" in e for e in compat_gate.validate_16slot_bundle_static(null_dit_seq))

    missing_dit_seq = tmp_path / "missing_dit_seq"
    _build_fake_16slot_bundle(missing_dit_seq, fp)
    man_path2 = missing_dit_seq / "accel_bundle_manifest.json"
    man2 = json.loads(man_path2.read_text(encoding="utf-8"))
    del man2["ace_bundle"]["dit_seq"]
    man_path2.write_text(json.dumps(man2), encoding="utf-8")
    assert any("dit_seq" in e for e in compat_gate.validate_16slot_bundle_static(missing_dit_seq))


def test_export_safe_staging_overlap_symlink_head_and_stale_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src = tmp_path / "src_clean"
    out = tmp_path / "dst_16slot"
    fp_old = "1" * 32
    fp_new = "2" * 32
    _build_fake_16slot_bundle(src, fp_old)
    _write_fake_mlc(src / "vocoder_128.mlmodelc")
    _write_fake_mlc(src / "prompt0.mlmodelc")

    # Stub GGUF packer so we test assemble_16slot_bundle without needing a 3 GB GGUF file.
    gguf_dummy = tmp_path / "dummy.gguf"
    gguf_dummy.write_bytes(b"GGUF")

    def _fake_pack(_gguf: Path, out_qtts: Path, *, model_fp_hex: str, text_quant: str):
        pcs.pack_cpu_stages_from_weights(
            _make_synthetic_cpu_weights(),
            out_qtts,
            model_fp_hex=model_fp_hex,
            text_quant="f16",
            text_dims=COMPACT_TEXT_DIMS,
        )
        return bytes.fromhex(model_fp_hex), out_qtts.stat().st_size

    monkeypatch.setattr(exp16, "pack_cpu_stages_from_gguf", _fake_pack)

    # P1-1: Refuse same or overlapping out_dir / reuse_coreml_dir / qtts.
    with pytest.raises(ValueError, match="overlaps"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy, out_dir=src, model_fp=fp_new, reuse_coreml_dir=src
        )
    with pytest.raises(ValueError, match="overlaps"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy, out_dir=src / "nested", model_fp=fp_new, reuse_coreml_dir=src
        )
    out_with_qtts = tmp_path / "out_has_qtts"
    out_with_qtts.mkdir()
    nested_qtts = out_with_qtts / "ace_flash.qtts"
    nested_qtts.write_bytes(b"QTTS0001")
    with pytest.raises(ValueError, match="overlaps"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy,
            out_dir=out_with_qtts,
            qtts_path=nested_qtts,
            model_fp=fp_new,
            reuse_coreml_dir=src,
        )
    assert nested_qtts.exists()

    # P1-1: Refuse overwriting a non-empty unmanaged directory unless opted in.
    unmanaged = tmp_path / "unmanaged_dir"
    unmanaged.mkdir()
    (unmanaged / "notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy, out_dir=unmanaged, model_fp=fp_new, reuse_coreml_dir=src
        )
    assert (unmanaged / "notes.txt").exists()

    # P1-2: Invalid prefill=1 and prompt_max=8193 fail fast BEFORE staging.
    with pytest.raises(ValueError, match="prefill"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy, out_dir=out, model_fp=fp_new, reuse_coreml_dir=src, prefill=1
        )
    with pytest.raises(ValueError, match="MAX_TENSOR_LEN"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy, out_dir=out, model_fp=fp_new, reuse_coreml_dir=src, prompt_max=8193
        )

    # P1-3: Reuse manifest dim mismatch rejected, while different model_fp IS allowed.
    with pytest.raises(ValueError, match="frames"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy,
            out_dir=out,
            model_fp=fp_new,
            reuse_coreml_dir=src,
            frames=128,
        )

    # P1 (polish): Refuse overwriting non-empty qnn:v79 or empty-JSON `{}` manifest dir without opt-in.
    qnn_dir = tmp_path / "android_qnn_dir"
    qnn_dir.mkdir()
    (qnn_dir / "accel_bundle_manifest.json").write_text(
        json.dumps({"backend_id": "qnn", "target_tag": "qnn:v79"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="non-empty"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy, out_dir=qnn_dir, model_fp=fp_new, reuse_coreml_dir=src
        )
    assert json.loads((qnn_dir / "accel_bundle_manifest.json").read_text())["backend_id"] == "qnn"

    empty_json_dir = tmp_path / "empty_json_dir"
    empty_json_dir.mkdir()
    (empty_json_dir / "accel_bundle_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy, out_dir=empty_json_dir, model_fp=fp_new, reuse_coreml_dir=src
        )

    # P1-1: Pre-populate managed coreml:ane out_dir with stale forbidden files and ensure backup-replace clears them.
    out.mkdir()
    (out / "accel_bundle_manifest.json").write_text(
        json.dumps({"backend_id": "coreml", "target_tag": "coreml:ane"}), encoding="utf-8"
    )
    _write_fake_mlc(out / "vocoder_128.mlmodelc")
    _write_fake_mlc(out / "dit0.mlmodelc")
    (out / "stale.audit.json").write_text("{}", encoding="utf-8")

    exp16.assemble_16slot_bundle(
        gguf_path=gguf_dummy, out_dir=out, model_fp=fp_new, reuse_coreml_dir=src
    )
    assert compat_gate.validate_16slot_bundle_static(out) == []
    assert not (out / "vocoder_128.mlmodelc").exists()
    assert not (out / "dit0.mlmodelc").exists()
    assert not (out / "stale.audit.json").exists()
    assert read_qtts_header(out / pcs.CPU_STAGES_FILENAME)["model_fp_hex"] == fp_new

    # P1-1: Nested symlink in source model rejected and existing `out` left untouched.
    bad_src = tmp_path / "bad_src_sym"
    _build_fake_16slot_bundle(bad_src, fp_old)
    ext = tmp_path / "ext.bin"
    ext.write_bytes(b"z")
    (bad_src / "dit0_a.mlmodelc" / "sym.bin").symlink_to(ext)
    with pytest.raises(ValueError, match="symlink"):
        exp16.assemble_16slot_bundle(
            gguf_path=gguf_dummy, out_dir=out, model_fp="3" * 32, reuse_coreml_dir=bad_src
        )
    assert read_qtts_header(out / pcs.CPU_STAGES_FILENAME)["model_fp_hex"] == fp_new

    # P1-2: Missing head.mlmodelc rejected in reuse staging.
    no_head_src = tmp_path / "no_head_src"
    _build_fake_16slot_bundle(no_head_src, fp_old)
    shutil.rmtree(no_head_src / "head.mlmodelc")
    with pytest.raises(FileNotFoundError, match="head.mlmodelc"):
        exp16._stage_reused_coreml_models(no_head_src, tmp_path / "unused_stage")


def test_compat_gate_runtime_mock_functions_finite_cos_and_eviction(tmp_path: Path):
    bundle = tmp_path / "b16"
    _build_fake_16slot_bundle(bundle, "e" * 32)
    cache_dir = tmp_path / "e5rt_cache"
    cache_dir.mkdir()
    (cache_dir / "preexisting.bundle").mkdir()

    def _write_mock_audit(path: Path, mode: str) -> None:
        script = f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path

args = sys.argv[1:]
mlc = Path(args[1])
name = mlc.stem
cu = args[args.index("--compute-units") + 1]
fn = args[args.index("--function") + 1] if "--function" in args else None
cache = Path({str(cache_dir)!r})
state = cache / ".calls"
n = int(state.read_text()) if state.exists() else 0
state.write_text(str(n + 1))

if {mode!r} == "ok":
    (cache / f"{{name}}_a.bundle").mkdir(exist_ok=True)
    (cache / f"{{name}}_b.bundle").mkdir(exist_ok=True)
    row = {{"function": fn or "main", "compute_units": cu, "ane_pct": 99.0, "warm_load_ms": 50.0, "warm_mem_mib": 40.0, "cos": 0.998}}
elif {mode!r} == "wrong_fn":
    row = {{"function": "decode_1", "compute_units": cu, "ane_pct": 99.0, "warm_load_ms": 50.0, "warm_mem_mib": 40.0}}
elif {mode!r} == "nan":
    row = {{"function": fn or "main", "compute_units": cu, "ane_pct": float("nan"), "warm_load_ms": 50.0, "warm_mem_mib": 40.0}}
elif {mode!r} == "bad_cos":
    row = {{"function": fn or "main", "compute_units": cu, "ane_pct": 99.0, "warm_load_ms": 50.0, "warm_mem_mib": 40.0, "cos": 0.2}}
elif {mode!r} == "evict":
    if n < 16:
        (cache / f"{{name}}.bundle").mkdir(exist_ok=True)
    elif name == "music0":
        old = cache / "music0.bundle"
        if old.exists():
            old.rmdir()
        (cache / "music0_new.bundle").mkdir(exist_ok=True)
    row = {{"function": fn or "main", "compute_units": cu, "ane_pct": 99.0, "warm_load_ms": 50.0, "warm_mem_mib": 40.0}}
else:
    raise RuntimeError("unknown mode")
print(json.dumps(row))
"""
        path.write_text(script, encoding="utf-8")
        path.chmod(0o755)

    def _reset_cache() -> None:
        import shutil

        shutil.rmtree(cache_dir)
        cache_dir.mkdir()
        (cache_dir / "preexisting.bundle").mkdir()

    # 1. Passing run (32 new bundles = 16 * 2, zero eviction, finite metrics, cos >= 0.995)
    mock_ok = tmp_path / "mock_ok.py"
    _write_mock_audit(mock_ok, "ok")
    res_ok = compat_gate.run_runtime_audit(bundle, mock_ok, e5rt_cache_dir=cache_dir)
    assert res_ok["failures"] == []
    assert res_ok["e5rt_bundle_delta"] == 32
    assert res_ok["e5rt_evicted"] == []
    assert res_ok["parity_verified"] is True

    # P1-3: Missing --cache-dir fails closed.
    res_nocache = compat_gate.run_runtime_audit(bundle, mock_ok, e5rt_cache_dir=tmp_path / "missing_cache")
    assert any("does not exist" in f for f in res_nocache["failures"])

    # P2-1 (polish): Orphan --cache-dir / --e5rt-cache-dir without --audit-bin must fail.
    for flag in ("--cache-dir", "--e5rt-cache-dir"):
        with pytest.raises(SystemExit) as exc_info:
            compat_gate.main([str(bundle), flag, str(cache_dir)])
        assert exc_info.value.code == 2

    # P1-3: Standalone --parity-json (WITHOUT --audit-bin) fails on low cos or missing targets.
    full_parity = {name: {"cos": 0.998} for name in qr.SLOT16_CORE_ANE_SUBGRAPHS}
    p_good = tmp_path / "p_good.json"
    p_good.write_text(json.dumps(full_parity), encoding="utf-8")
    assert compat_gate.main([str(bundle), "--parity-json", str(p_good)]) == 0

    p_low = tmp_path / "p_low.json"
    p_low.write_text(json.dumps({**full_parity, "dit0_a": {"cos": 0.5}}), encoding="utf-8")
    assert compat_gate.main([str(bundle), "--parity-json", str(p_low)]) == 1

    p_missing = tmp_path / "p_missing.json"
    p_missing.write_text(json.dumps({"dit0_a": {"cos": 0.999}}), encoding="utf-8")
    assert compat_gate.main([str(bundle), "--parity-json", str(p_missing)]) == 1

    # P1-3: --audit-bin without cos reports parity_verified=False and fails when --require-parity.
    mock_wfn_check = tmp_path / "mock_nocos.py"
    _write_mock_audit(mock_wfn_check, "wrong_fn")
    _reset_cache()
    res_nocos = compat_gate.run_runtime_audit(
        bundle, mock_wfn_check, e5rt_cache_dir=cache_dir, require_parity=True
    )
    assert res_nocos["parity_verified"] is False
    assert any("parity verification required" in f for f in res_nocos["failures"])

    # Parity JSON low cosine fails alongside --audit-bin
    bad_parity = tmp_path / "bad_parity.json"
    bad_parity.write_text(json.dumps({**full_parity, "dit0_a": {"cos": 0.5}}), encoding="utf-8")
    _reset_cache()
    res_par = compat_gate.run_runtime_audit(
        bundle, mock_ok, e5rt_cache_dir=cache_dir, parity_json=bad_parity
    )
    assert any("parity[dit0_a]" in f for f in res_par["failures"])

    # 2. Wrong function fails
    _reset_cache()
    mock_wfn = tmp_path / "mock_wfn.py"
    _write_mock_audit(mock_wfn, "wrong_fn")
    res_wfn = compat_gate.run_runtime_audit(bundle, mock_wfn, e5rt_cache_dir=cache_dir)
    assert any("function=" in f for f in res_wfn["failures"])

    # 3. NaN metric fails
    _reset_cache()
    mock_nan = tmp_path / "mock_nan.py"
    _write_mock_audit(mock_nan, "nan")
    res_nan = compat_gate.run_runtime_audit(bundle, mock_nan, e5rt_cache_dir=cache_dir)
    assert any("non-finite" in f for f in res_nan["failures"])

    # 4. Low inline cos=0.2 fails
    _reset_cache()
    mock_cos = tmp_path / "mock_cos.py"
    _write_mock_audit(mock_cos, "bad_cos")
    res_cos = compat_gate.run_runtime_audit(bundle, mock_cos, e5rt_cache_dir=cache_dir)
    assert any("cos=0.200000" in f for f in res_cos["failures"])

    # 5. LRU eviction/replacement between round 1 and round 2 fails
    _reset_cache()
    mock_ev = tmp_path / "mock_ev.py"
    _write_mock_audit(mock_ev, "evict")
    res_ev = compat_gate.run_runtime_audit(bundle, mock_ev, e5rt_cache_dir=cache_dir)
    assert any("LRU eviction" in f for f in res_ev["failures"])
    assert "music0.bundle" in res_ev["e5rt_evicted"]


def test_mil_program_lint_and_op_count_gate():
    class _Op:
        def __init__(self, op_type: str, name: str = "op", rank: int = 4, inputs=None):
            self.op_type = op_type
            self.name = name
            self.inputs = inputs or {}
            self.outputs = [types.SimpleNamespace(shape=(1,) * rank)]

    class _Fn:
        def __init__(self, ops):
            self.operations = ops

    class _Prog:
        def __init__(self, ops):
            self.functions = {"main": _Fn(ops)}

    good_prog = _Prog([_Op("conv"), _Op("mul"), _Op("add")])
    count, errs = qr.validate_mil_program("dit0_a", good_prog, num_layers=4, weight_bytes=1024)
    assert count == 3 and errs == []
    assert ane_layers._check_mil_before_compile("dit0_a", types.SimpleNamespace(_mil_program=good_prog), num_layers=4) == 3

    # Missing _mil_program fails closed (no op_count=0 placeholder).
    with pytest.raises(ValueError, match="_mil_program"):
        ane_layers._check_mil_before_compile("dit0_a", types.SimpleNamespace(), num_layers=4)

    # Exceeding 5500 ops intercepted.
    too_big = _Prog([_Op("add") for _ in range(qr.MAX_MIL_OPS_PER_SHARD + 1)])
    with pytest.raises(ValueError, match="op_count"):
        ane_layers._check_mil_before_compile("dit0_a", types.SimpleNamespace(_mil_program=too_big), num_layers=4)

    # 4D reverse op intercepted.
    bad_rev = _Prog([_Op("conv"), _Op("reverse", rank=4)])
    with pytest.raises(ValueError, match="reverse"):
        ane_layers._check_mil_before_compile("dit0_a", types.SimpleNamespace(_mil_program=bad_rev), num_layers=4)

    # P2-1: Non-dict MIL Operation objects with builtin sigmoid/silu blocked when strict_activation=True.
    for op_name in ("sigmoid", "silu"):
        bad_act = _Prog([_Op("conv"), _Op(op_name)])
        with pytest.raises(ValueError, match=op_name):
            ane_layers._check_mil_before_compile(
                "dit0_a",
                types.SimpleNamespace(_mil_program=bad_act),
                num_layers=4,
                strict_activation=True,
            )
        assert (
            ane_layers._check_mil_before_compile(
                "head",
                types.SimpleNamespace(_mil_program=bad_act),
                num_layers=0,
                strict_activation=False,
            )
            == 2
        )


def test_export_cli_help_and_reuse_staging_without_coremltools(tmp_path: Path):
    # ane_layers and export_16slot_bundle import cleanly without coremltools/torch.
    assert ane_layers.LM_VOCAB == 32768
    proc = subprocess.run(
        [sys.executable, str(HERE / "export_16slot_bundle.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--reuse-coreml-dir" in proc.stdout

    # Reuse staging copies ONLY the 16 core + lazy head + markov, ignoring vocoder_128 & CPU subgraphs.
    src = tmp_path / "src_clean"
    dst = tmp_path / "dst_16slot"
    src.mkdir()
    dst.mkdir()
    for name in qr.SLOT16_CORE_ANE_SUBGRAPHS:
        _write_fake_mlc(src / f"{name}.mlmodelc")
    _write_fake_mlc(src / "head.mlmodelc")
    _write_fake_mlc(src / "vocoder_128.mlmodelc")
    _write_fake_mlc(src / "prompt0.mlmodelc")
    (src / "dspark_markov.bin").write_bytes(b"ACMK0001dummy")

    exp16._stage_reused_coreml_models(src, dst)
    assert (dst / "vocoder_256.mlmodelc").is_dir()
    assert (dst / "head.mlmodelc").is_dir()
    assert not (dst / "vocoder_128.mlmodelc").exists()
    assert not (dst / "prompt0.mlmodelc").exists()


# ---------------------------------------------------------------------------
# 5. pack_ace_qtts.py --omit-vk-blob tests
# ---------------------------------------------------------------------------
def _build_ace_qtts(tmp_path: Path, name: str, *, omit_vk_blob: bool, vk_blob: bytes | None) -> Path:
    out = tmp_path / name
    paq.build_ace_qtts(
        out,
        prompt_emb=np.zeros((2, 32), dtype=np.float32),
        lyrics_emb=np.zeros((2, 32), dtype=np.float32),
        lm_text_emb=np.zeros((2, 32), dtype=np.float32),
        lm_music_emb=np.zeros((2, 32), dtype=np.float32),
        lm_norm_w=np.zeros((32,), dtype=np.float32),
        loop_initial=np.zeros((64, 32), dtype=np.float32),
        loop_decay=np.ones((32,), dtype=np.float32),
        dit_music_emb=np.zeros((2, 16), dtype=np.float32),
        dit_mask_emb=np.zeros((2, 32), dtype=np.float32),
        dit_time_emb=np.zeros((4, 32), dtype=np.float32),
        dit_null_token=np.zeros((32,), dtype=np.float32),
        dit_silence_latents=np.zeros((4, 128), dtype=np.float32),
        vk_blob=vk_blob,
        tokenizer_bytes=_minimal_tok_bytes(),
        capacity=64,
        frames=4,
        prompt_max=4,
        lyrics_max=4,
        text_budget=8,
        omit_vk_blob=omit_vk_blob,
    )
    return out


def test_pack_ace_qtts_omit_vk_blob(tmp_path: Path):
    vk = b"ACEDEC01" + b"\x00" * (256 - 8)
    with_vk = _build_ace_qtts(tmp_path, "with_vk.qtts", omit_vk_blob=False, vk_blob=vk)
    rb_with = inspect_qtts_container(with_vk)
    assert "ace.decoder.vk_blob" in rb_with.tensors

    without_vk = _build_ace_qtts(tmp_path, "without_vk.qtts", omit_vk_blob=True, vk_blob=None)
    rb_without = inspect_qtts_container(without_vk)
    assert "ace.decoder.vk_blob" not in rb_without.tensors
    assert "ace.prompt.embed_tokens" in rb_without.tensors
    assert without_vk.stat().st_size < with_vk.stat().st_size

    with pytest.raises(ValueError, match="vk_blob"):
        _build_ace_qtts(tmp_path, "bad.qtts", omit_vk_blob=False, vk_blob=None)


# ---------------------------------------------------------------------------
# 6. Split-GQA parity, subnormal row guard, and BF16 DiT overlay tests
# ---------------------------------------------------------------------------
def test_fix_dead_zero_rows_guards_bf16_subnormals():
    w = np.array(
        [
            [0.0, 0.0, 0.0],
            [5.91e-38, -1.2e-38, 0.0],  # BF16 subnormal row that flushes to 0 in FP16
            [-9e-5, 0.0, 0.0],          # Small valid FP16-representable negative row (must stay untouched!)
            [0.02, -0.05, 0.01],
        ],
        dtype=np.float32,
    )
    fixed = qr.fix_dead_zero_rows(w)
    assert fixed[0, 0] == pytest.approx(qr.DEAD_ZERO_ROW_EPS)
    assert fixed[1, 0] == pytest.approx(qr.DEAD_ZERO_ROW_EPS)
    assert np.allclose(fixed[2], w[2])
    assert fixed[2, 0] == pytest.approx(-9e-5)
    assert np.allclose(fixed[3], w[3])
    # Input array is not mutated in place.
    assert w[1, 0] == pytest.approx(5.91e-38)


def test_split_gqa_math_and_align_attn_parity():
    """Verify Split-GQA `[2, 4*seq_n, 256]` + `align_attn` head slicing matches cat+repeat_interleave(4)."""
    rng = np.random.default_rng(7)
    cap = 64
    prefix_cap = 16
    scale = 256.0**-0.5

    def _softmax(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1, keepdims=True)
        e = np.exp(x - m)
        return e / np.sum(e, axis=-1, keepdims=True)

    for seq_n in (1, 8, 16):
        q = rng.standard_normal((8, seq_n, 256)).astype(np.float32)
        k_in = rng.standard_normal((2, cap, 256)).astype(np.float32)
        v_in = rng.standard_normal((2, cap, 256)).astype(np.float32)
        k = rng.standard_normal((2, seq_n, 256)).astype(np.float32)
        v = rng.standard_normal((2, seq_n, 256)).astype(np.float32)
        mask = np.zeros((1, seq_n, cap + seq_n), dtype=np.float32)
        mask[:, :, cap - 10 : cap] = -1e4

        # Reference: cat + repeat_interleave(4)
        ka = np.repeat(np.concatenate([k_in, k], axis=1), 4, axis=0)
        va = np.repeat(np.concatenate([v_in, v], axis=1), 4, axis=0)
        ref_logits = (q @ np.swapaxes(ka, 1, 2)) * scale + mask
        ref_probs = _softmax(ref_logits)
        ref_att = ref_probs @ va

        # Split-GQA (matching ane_layers.py)
        q_gqa = q.reshape(2, 4 * seq_n, 256)
        logits_past = q_gqa @ np.swapaxes(k_in, 1, 2)
        logits_cur = q_gqa @ np.swapaxes(k, 1, 2)
        logits = (np.concatenate([logits_past, logits_cur], axis=-1) * scale).reshape(
            2, 4, seq_n, -1
        ) + mask[None, ...]
        probs_4d = _softmax(logits)
        probs = probs_4d.reshape(2, 4 * seq_n, -1)
        got_att = (probs[:, :, :cap] @ v_in + probs[:, :, cap:] @ v).reshape(8, seq_n, 256)

        assert np.max(np.abs(ref_att - got_att)) < 1e-5
        for h in range(8):
            ref_align = ref_probs[h : h + 1, :, :prefix_cap][None, ...]
            got_align = probs_4d[h // 4 : h // 4 + 1, h % 4 : h % 4 + 1, :, :prefix_cap]
            assert np.max(np.abs(ref_align - got_align)) < 1e-6


def test_open_dit_bf16_overlay_mapping_transpose_parity_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import types

    rng = np.random.default_rng(123)
    proj_in_2d = rng.standard_normal((16, 8)).astype(np.float32)
    proj_out_gguf = rng.standard_normal((8, 16)).astype(np.float32)
    prompt_w = rng.standard_normal((4, 4)).astype(np.float32)
    lyrics_w = rng.standard_normal((4, 4)).astype(np.float32)
    null_tok = rng.standard_normal((1, 1, pcs.DIT_HIDDEN_DIM)).astype(np.float32)
    silence = rng.standard_normal((1, 4, 128)).astype(np.float32)
    lm_w = rng.standard_normal((4, 4)).astype(np.float32)

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def float(self) -> "_FakeTensor":
            return self

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        @property
        def T(self) -> "_FakeTensor":
            return _FakeTensor(self._arr.T)

        def squeeze(self, dim: int) -> "_FakeTensor":
            return _FakeTensor(np.squeeze(self._arr, axis=dim))

        def reshape(self, *shape: int) -> "_FakeTensor":
            return _FakeTensor(self._arr.reshape(*shape))

        def numpy(self) -> np.ndarray:
            return self._arr

    closed_flags: list[bool] = []

    def _install_fake_safetensors(tensors: dict[str, np.ndarray]) -> None:
        class _FakeSf:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                closed_flags.append(True)

            def keys(self):
                return tensors.keys()

            def get_tensor(self, k: str):
                return _FakeTensor(tensors[k])

        fake_mod = types.SimpleNamespace(safe_open=lambda *_a, **_kw: _FakeSf())
        monkeypatch.setitem(sys.modules, "safetensors", fake_mod)

    sf_file = tmp_path / "dit_bf16.safetensors"
    sf_file.write_bytes(b"fake")

    gguf_weights = {
        "dit/model.proj_in.weight": proj_in_2d * 0.5,
        "dit/model.proj_out.weight": proj_out_gguf + 0.01 * rng.standard_normal(proj_out_gguf.shape).astype(np.float32),
        "dit/prompt_encoder.layers.0.self_attn.q_proj.weight": np.zeros((4, 4), dtype=np.float32),
        "dit/lyrics_encoder.layers.0.self_attn.q_proj.weight": np.zeros((4, 4), dtype=np.float32),
        "dit/model.vocal_ref_encoder.null_token": np.zeros((pcs.DIT_HIDDEN_DIM,), dtype=np.float32),
        "dit/silence_latents": np.zeros((4, 128), dtype=np.float32),
        "lm/model.layers.0.weight": lm_w,
    }
    good_sf = {
        "model.proj_in.weight": proj_in_2d[:, :, None],
        # HuggingFace ConvTranspose1d stores [in_c, out_c, 1] == gguf.T[:, :, None]
        "model.proj_out.weight": proj_out_gguf.T[:, :, None],
        "prompt_encoder.transformer.layers.0.self_attn.q_proj.weight": prompt_w,
        "lyrics_encoder.transformer.layers.0.self_attn.q_proj.weight": lyrics_w,
        "model.vocal_ref_encoder.null_token": null_tok,
        "silence_latents": silence,
    }
    _install_fake_safetensors(good_sf)
    with pcs.open_dit_bf16_overlay(gguf_weights, sf_file) as ov:
        assert np.allclose(ov["dit/model.proj_in.weight"], proj_in_2d)
        assert np.allclose(ov["dit/model.proj_out.weight"], proj_out_gguf)
        assert np.allclose(ov["dit/prompt_encoder.layers.0.self_attn.q_proj.weight"], prompt_w)
        assert np.allclose(ov["dit/lyrics_encoder.layers.0.self_attn.q_proj.weight"], lyrics_w)
        assert ov["dit/model.vocal_ref_encoder.null_token"].shape == (pcs.DIT_HIDDEN_DIM,)
        assert ov["dit/silence_latents"].shape == (4, 128)
        assert np.allclose(ov["lm/model.layers.0.weight"], lm_w)
    assert len(closed_flags) == 1

    # Fail-fast on corrupted/untransposed proj_out parity (and closes safetensors handle).
    bad_sf = dict(good_sf)
    bad_sf["model.proj_out.weight"] = -proj_out_gguf.T[:, :, None]
    _install_fake_safetensors(bad_sf)
    with pytest.raises(ValueError, match="parity"):
        pcs.open_dit_bf16_overlay(gguf_weights, sf_file)
    assert len(closed_flags) == 2

    # Fail-fast on equal-element-count shape mismatch (e.g. (16, 8) vs (8, 16) with identical flat values).
    bad_shape_sf = dict(good_sf)
    bad_shape_sf["model.proj_out.weight"] = proj_out_gguf.reshape(16, 8)
    _install_fake_safetensors(bad_shape_sf)
    with pytest.raises(ValueError, match="shape"):
        pcs.open_dit_bf16_overlay(gguf_weights, sf_file)
    assert len(closed_flags) == 3

    # Fail-fast on partial overlay missing any dit/* tensor (refuses silent mixed-precision fallback).
    partial_sf = dict(good_sf)
    del partial_sf["model.proj_out.weight"]
    _install_fake_safetensors(partial_sf)
    with pytest.raises(ValueError, match="missing"):
        pcs.open_dit_bf16_overlay(gguf_weights, sf_file)
    assert len(closed_flags) == 4

    # Fail-fast when safetensors contains zero matching dit/* keys.
    _install_fake_safetensors({"unrelated.weight": np.ones((2, 2), dtype=np.float32)})
    with pytest.raises(ValueError, match="missing"):
        pcs.open_dit_bf16_overlay(gguf_weights, sf_file)
    assert len(closed_flags) == 5


# ---------------------------------------------------------------------------
# 7. Two-shard pure-FP16 vocoder_256_a/b, Bug #9 lint, and warmup manifest
# ---------------------------------------------------------------------------
def test_bug9_depth_to_space_and_5d_tile_mil_lint():
    # Dict-style lint
    assert qr.lint_mil_ops([{"op_type": "depth_to_space", "name": "ps"}])
    assert qr.lint_mil_ops([{"op_type": "tile", "rank": 5, "name": "bad_tile"}])
    assert qr.lint_mil_ops([{"op_type": "repeat_interleave", "rank": 5, "name": "bad_ri"}])
    assert qr.lint_mil_ops([{"op_type": "tile", "rank": 4, "name": "ok_tile"}]) == []
    assert qr.lint_mil_ops([{"op_type": "repeat_interleave", "rank": 4, "name": "ok_ri"}]) == []

    # Non-dict real-MIL-style op where 5D rank is on an input (output is 4D) must still be caught!
    class _Op:
        def __init__(self, op_type: str, in_rank: int, out_rank: int) -> None:
            self.op_type = op_type
            self.name = f"{op_type}_op"
            self.inputs = {"x": types.SimpleNamespace(shape=(1,) * in_rank)}
            self.outputs = [types.SimpleNamespace(shape=(1,) * out_rank)]

    class _Prog:
        def __init__(self, ops):
            self.functions = {"main": types.SimpleNamespace(operations=ops)}

    _, errs_d2s = qr.validate_mil_program("vocoder_256_b", _Prog([_Op("depth_to_space", 4, 4)]), num_layers=0)
    assert any("depth_to_space" in e for e in errs_d2s)

    _, errs_5d = qr.validate_mil_program("vocoder_256_b", _Prog([_Op("tile", 5, 4)]), num_layers=0)
    assert any("rank-5" in e and "tile" in e for e in errs_5d)

    # Dict-style MIL Program op without explicit "rank" must still infer rank from inputs/outputs!
    dict_prog_in = {
        "functions": {
            "main": {
                "operations": [
                    {"op_type": "tile", "name": "in5d", "inputs": {"x": {"shape": [1, 2, 3, 4, 5]}}, "outputs": [{"shape": [1, 2, 3, 4]}]}
                ]
            }
        }
    }
    _, errs_dict_in = qr.validate_mil_program("vocoder_256_b", dict_prog_in, num_layers=0)
    assert any("rank-5" in e and "tile" in e for e in errs_dict_in)

    dict_prog_out = {
        "functions": {
            "main": {
                "operations": [
                    {"op_type": "repeat_interleave", "name": "out5d", "outputs": [{"shape": (1, 2, 3, 4, 5)}]}
                ]
            }
        }
    }
    _, errs_dict_out = qr.validate_mil_program("vocoder_256_b", dict_prog_out, num_layers=0)
    assert any("rank-5" in e and "repeat_interleave" in e for e in errs_dict_out)

    # Nested control-flow blocks (cond / while_loop) must be traversed recursively & counted.
    nested_prog = {
        "functions": {
            "main": {
                "operations": [
                    {
                        "op_type": "cond",
                        "name": "branch",
                        "blocks": [
                            {"operations": [{"op_type": "add", "name": "ok_add"}]},
                            {"operations": [{"op_type": "depth_to_space", "name": "hidden_d2s"}]},
                        ],
                    }
                ]
            }
        }
    }
    nested_ops, errs_nested = qr.validate_mil_program("vocoder_256_b", nested_prog, num_layers=0)
    assert nested_ops == 3
    assert any("depth_to_space" in e and "hidden_d2s" in e for e in errs_nested)

    # Custom max_weight_bytes allows 329.4 MiB vocoder_256_a under 350 MiB ceiling.
    assert qr.validate_safe_envelope(
        "vocoder_256_a", 0, 500, int(329.4 * 1024 * 1024), max_weight_bytes=qr.VOCODER_FRONT_MAX_WEIGHT_BYTES
    ) == []
    assert qr.validate_safe_envelope("vocoder_256_a", 0, 500, int(329.4 * 1024 * 1024))
    assert qr.quant_recipe_for("vocoder_256_a") == "FP16"
    assert qr.quant_recipe_for("vocoder_256_b") == "FP16"


def test_vocoder_strip_plan_and_manifest_warmup(tmp_path: Path):
    from coreml import export_vocoder_256_ab as ev

    for strip_steps, halo in ((160, 16), (288, 16), (96, 13), (40, 16), (1024, 16)):
        strips = ev.build_vocoder_strip_plan(strip_steps=strip_steps, strip_halo=halo, total_steps=1024)
        covered = 0
        for s in strips:
            assert s["src_end"] - s["src_start"] == strip_steps
            assert s["dst_start"] == covered
            if s["src_start"] > 0:
                assert s["crop_start"] >= halo
            if s["src_end"] < 1024:
                assert strip_steps - s["crop_end"] >= halo
            covered += s["crop_end"] - s["crop_start"]
        assert covered == 1024

    assert len(ev.build_vocoder_strip_plan(160, 16, 1024)) == 8
    with pytest.raises(ValueError, match="strip_halo"):
        ev.build_vocoder_strip_plan(160, 12, 1024)
    with pytest.raises(ValueError, match="2 \\* strip_halo"):
        ev.build_vocoder_strip_plan(32, 16, 1024)

    # Manifest emits coreml_vocoder_256 + coreml_warmup_models for both modes (no head.mlmodelc).
    fp = "e" * 32
    man_2s = mg.build_coreml_manifest(model_fp=fp, vocoder_mode="two_shard", vocoder_strip_steps=160, vocoder_strip_halo=16)
    assert man_2s["coreml_vocoder_256"] == {
        "mode": "two_shard",
        "front": "vocoder_256_a.mlmodelc",
        "tail": "vocoder_256_b.mlmodelc",
        "strip_steps": 160,
        "strip_halo": 16,
    }
    assert len(man_2s["coreml_warmup_models"]) == 17
    assert all(e["model"] != "head.mlmodelc" for e in man_2s["coreml_warmup_models"])

    man_mono = mg.build_coreml_manifest(model_fp=fp, vocoder_mode="monolithic")
    assert man_mono["coreml_vocoder_256"] == {"mode": "monolithic", "model": "vocoder_256.mlmodelc"}
    assert len(man_mono["coreml_warmup_models"]) == 16


def test_vocoder_extract_c99_hex_floats_names_confinement_and_staging(tmp_path: Path):
    from coreml import export_vocoder_256_ab as ev

    # C99 hex floats must parse cleanly (never int(..., 16)).
    assert ev._parse_inline_float_token("0x1.098p-7") == pytest.approx(float.fromhex("0x1.098p-7"))
    assert ev._parse_inline_float_token("-0x1.fp+1") == pytest.approx(-3.875)
    assert ev._parse_inline_float_token("0x0p+0") == 0.0

    # Explicit MIL name mapping preserves inverse_beta without mangling.
    assert ev._normalize_mil_var_name("blocks_0_inv_beta_to_fp16") == "block.0.inverse_beta"
    assert ev._normalize_mil_var_name("bn_ib2_to_fp16") == "bottleneck.act2.inverse_beta"
    assert ev._normalize_mil_var_name("out_conv_weight_to_fp16") == "output.weight"
    assert ev._normalize_mil_var_name("block.3.inverse_beta") == "block.3.inverse_beta"
    assert ev._normalize_mil_var_name("unknown_random_tensor") is None

    # Exact shape enforcement: singleton wrappers allowed only for 1D, never axis swap on 2D/4D.
    assert ev._coerce_extracted_shape("block.0.alpha", np.zeros((1, 1, 1, 8), dtype=np.float32)).shape == (8,)
    with pytest.raises(ValueError, match="expected"):
        ev._coerce_extracted_shape("block.0.shortcut.weight", np.zeros((1024, 2048, 1, 1), dtype=np.float32))

    # Full BLOBFILE + C99 hex-float round-trip extraction with confinement checks.
    mlc = tmp_path / "legacy_voc.mlmodelc"
    (mlc / "weights").mkdir(parents=True)
    blob_parts: list[bytes] = []
    blob_off = 0
    mil_lines: list[str] = []
    for idx, key in enumerate(ev.REQUIRED_NAMES):
        shape = ev.EXPECTED_SHAPES[key]
        arr = np.full(shape, (idx + 1) * 0.001, dtype=np.float16)
        # Emit MIL names matching exported vocoder_256.mlmodelc (including _inv_beta & _to_fp16).
        if key == "bottleneck.act.alpha":
            mil_name = "bn_a1_to_fp16"
        elif key == "bottleneck.act.inverse_beta":
            mil_name = "bn_ib1_to_fp16"
        elif key == "bottleneck.act2.alpha":
            mil_name = "bn_a2_to_fp16"
        elif key == "bottleneck.act2.inverse_beta":
            mil_name = "bn_ib2_to_fp16"
        elif key.startswith("bottleneck."):
            mil_name = key.replace("bottleneck.shortcut.", "bn_sc_").replace("bottleneck.conv1.", "bn_c1_").replace("bottleneck.conv2.", "bn_c2_") + "_to_fp16"
        elif key.startswith("block."):
            parts = key.split(".")
            bi = parts[1]
            rest = "_".join(parts[2:]).replace("inverse_beta", "inv_beta")
            mil_name = f"blocks_{bi}_{rest}_to_fp16"
        else:
            mil_name = key.replace("output.", "out_conv_") + "_to_fp16"

        if key == "output.bias":
            mil_lines.append(
                f"tensor<fp16, [2]> {mil_name} = const()[name = string(\"{mil_name}\"), val = tensor<fp16, [2]>([0x1.098p-7, -0x1.fp+1])];"
            )
        elif key == "block.0.alpha":
            hex_vals = ", ".join(["0x1.8d8p-3", "0x1.aap+0", "-0x1.fp+1", "0x1.098p-7", "0x0p+0", "0x1p+0", "-0x1p-2", "0x1.5p-1"])
            mil_lines.append(
                f"tensor<fp16, [1, 1, 1, 8]> {mil_name} = const()[name = string(\"{mil_name}\"), val = tensor<fp16, [1, 1, 1, 8]>([[[[{hex_vals}]]]])];"
            )
        elif key == "block.0.inverse_beta":
            hex_vals = ", ".join(["0x1.0p+0"] * 8)
            mil_lines.append(
                f"tensor<fp16, [1, 1, 1, 8]> {mil_name} = const()[name = string(\"{mil_name}\"), val = tensor<fp16, [1, 1, 1, 8]>([[[[{hex_vals}]]]])];"
            )
        else:
            blob_parts.append(b"\x00" * 64 + arr.tobytes())
            sh_s = ", ".join(str(d) for d in shape)
            mil_lines.append(
                f"tensor<fp16, [{sh_s}]> {mil_name} = const()[name = string(\"{mil_name}\"), val = tensor<fp16, [{sh_s}]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({blob_off})))];"
            )
            blob_off += 64 + arr.nbytes

    (mlc / "weights" / "weight.bin").write_bytes(b"".join(blob_parts))
    (mlc / "model.mil").write_text("\n".join(mil_lines), encoding="utf-8")
    extracted = ev.extract_weights_from_mlmodelc(mlc)
    assert len(extracted) == 68
    assert extracted["output.bias"][0] == pytest.approx(float(np.float16(float.fromhex("0x1.098p-7"))))
    assert extracted["output.bias"][1] == pytest.approx(-3.875)
    assert extracted["block.0.alpha"].shape == (8,)
    assert extracted["block.0.alpha"][0] == pytest.approx(float(np.float16(float.fromhex("0x1.8d8p-3"))))
    assert extracted["block.0.alpha"][1] == pytest.approx(float(np.float16(float.fromhex("0x1.aap+0"))))
    assert extracted["block.0.inverse_beta"].shape == (8,)
    assert np.allclose(extracted["block.0.inverse_beta"], 1.0)

    # Reject malformed/non-numeric tokens, unbalanced brackets, and length mismatch in 4D literals.
    for bad_inline in (
        'tensor<fp16, [1, 1, 1, 8]> blocks_0_alpha_to_fp16 = const()[val = tensor<fp16, [1, 1, 1, 8]>([[[[0x1.8d8p-3, not_a_num, 0, 0, 0, 0, 0, 0]]]])];',
        'tensor<fp16, [1, 1, 1, 8]> blocks_0_alpha_to_fp16 = const()[val = tensor<fp16, [1, 1, 1, 8]>([[[[0x1.8d8p-3, 0.0]]]])];',
        'tensor<fp16, [1, 1, 1, 8]> blocks_0_alpha_to_fp16 = const()[val = tensor<fp16, [1, 1, 1, 8]>([[[[0x1.8d8p-3, 0, 0, 0, 0, 0, 0, 0]]])];',
    ):
        (mlc / "model.mil").write_text(bad_inline, encoding="utf-8")
        with pytest.raises(ValueError):
            ev.extract_weights_from_mlmodelc(mlc)

    # Reject out-of-bounds BLOBFILE offset via bounded seek/read without loading whole file.
    oob_mlc = tmp_path / "oob_voc.mlmodelc"
    (oob_mlc / "weights").mkdir(parents=True)
    (oob_mlc / "weights" / "weight.bin").write_bytes(b"\x00" * 32)
    (oob_mlc / "model.mil").write_text(
        'tensor<fp16, [2]> output.bias = const()[val = tensor<fp16, [2]>(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(4096)))];',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="out of bounds"):
        ev.extract_weights_from_mlmodelc(oob_mlc)

    # Reject duplicate normalized key.
    (mlc / "model.mil").write_text(
        "\n".join(mil_lines) + "\ntensor<fp16, [2]> output.bias = const()[val = tensor<fp16, [2]>([0.0, 0.0])];",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        ev.extract_weights_from_mlmodelc(mlc)

    # Reject traversal / absolute path / symlink in BLOBFILE path.
    for bad_path in ("@model_path/../escape.bin", "/etc/passwd", "@model_path/weights/link.bin"):
        if bad_path.endswith("link.bin"):
            ext = tmp_path / "ext.bin"
            ext.write_bytes(b"\x00" * 128)
            (mlc / "weights" / "link.bin").symlink_to(ext)
        (mlc / "model.mil").write_text(
            f'tensor<fp16, [2]> output.bias = const()[val = tensor<fp16, [2]>(BLOBFILE(path = string("{bad_path}"), offset = uint64(0)))];',
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            ev.extract_weights_from_mlmodelc(mlc)

    # Verify Snake frequency-axis broadcasting matches [1, 1, 1, F] (block) vs [1, C] (bottleneck) in source.
    src_text = (HERE / "export_vocoder_256_ab.py").read_text(encoding="utf-8")
    assert ".view(1, 1, 1, -1)" in src_text
    assert ".view(1, -1)" in src_text
    assert "skip_model_load=True" in src_text

    # Two-shard publish helper restores backup cleanly when second replace fails.
    pub_dir = tmp_path / "pub"
    pub_dir.mkdir()
    _write_fake_mlc(pub_dir / "vocoder_256_a.mlmodelc")
    _write_fake_mlc(pub_dir / "vocoder_256_b.mlmodelc")
    (pub_dir / "vocoder_256_a.mlmodelc" / "sentinel.txt").write_text("old_a", encoding="utf-8")
    sa = tmp_path / "sa" / "vocoder_256_a.mlmodelc"
    sb = tmp_path / "sb" / "vocoder_256_b.mlmodelc"
    _write_fake_mlc(sa)
    _write_fake_mlc(sb)
    (sa / "sentinel.txt").write_text("new_a", encoding="utf-8")
    real_replace = ev.os.replace
    calls = {"n": 0}

    def _flaky_replace(src, dst):
        calls["n"] += 1
        # Fail on second new-shard replace (after 2 backup moves + 1 new move).
        if calls["n"] == 4:
            raise OSError("simulated replace failure")
        return real_replace(src, dst)

    ev.os.replace = _flaky_replace
    try:
        with pytest.raises(OSError, match="simulated"):
            ev._publish_two_shards(sa, sb, pub_dir / "vocoder_256_a.mlmodelc", pub_dir / "vocoder_256_b.mlmodelc")
    finally:
        ev.os.replace = real_replace
    assert (pub_dir / "vocoder_256_a.mlmodelc" / "sentinel.txt").read_text(encoding="utf-8") == "old_a"
    assert (pub_dir / "vocoder_256_b.mlmodelc").is_dir()


def test_compat_gate_and_reuse_upgrade_for_two_shard_vocoder(tmp_path: Path):
    fp = "f" * 32

    def _make_two_shard(bundle_dir: Path, strip_steps: int = 160, strip_halo: int = 16, mil_steps: int | None = 160, write_voc_meta: bool = True) -> None:
        _build_fake_16slot_bundle(bundle_dir, fp)
        shutil.rmtree(bundle_dir / "vocoder_256.mlmodelc")
        _write_fake_mlc(bundle_dir / "vocoder_256_a.mlmodelc")
        _write_fake_mlc(bundle_dir / "vocoder_256_b.mlmodelc")
        if mil_steps is not None:
            (bundle_dir / "vocoder_256_b.mlmodelc" / "model.mil").write_text(
                f"func main<ios18>(tensor<fp16, [1, 512, {mil_steps}, 32]> feat) {{ }} -> (feat);\n",
                encoding="utf-8",
            )
        mg.write_coreml_manifest_and_audits(
            bundle_dir,
            model_fp=fp,
            vocoder_mode="two_shard",
            vocoder_strip_steps=strip_steps,
            vocoder_strip_halo=strip_halo,
        )
        if not write_voc_meta:
            mp = bundle_dir / "accel_bundle_manifest.json"
            doc = json.loads(mp.read_text(encoding="utf-8"))
            doc.pop("coreml_vocoder_256", None)
            mp.write_text(json.dumps(doc), encoding="utf-8")

    good_2s = tmp_path / "good_2s"
    _make_two_shard(good_2s)
    assert compat_gate.validate_16slot_bundle_static(good_2s) == []

    # Dynamic active subgraph list switches cleanly to 17 models / 34 E5RT bundles.
    models_2s, max_delta_2s = compat_gate.active_core_ane_subgraphs(good_2s)
    assert len(models_2s) == 17 and max_delta_2s == 34
    assert "vocoder_256_a" in models_2s and "vocoder_256_b" in models_2s

    # Legacy monolithic bundle stays valid with monolithic manifest.
    legacy = tmp_path / "legacy_mono"
    _build_fake_16slot_bundle(legacy, fp)
    mg.write_coreml_manifest_and_audits(legacy, model_fp=fp, vocoder_mode="monolithic")
    assert compat_gate.validate_16slot_bundle_static(legacy) == []

    # Ambiguous coexistence rejected.
    ambig = tmp_path / "ambig_2s"
    _make_two_shard(ambig)
    _write_fake_mlc(ambig / "vocoder_256.mlmodelc")
    assert any("ambiguous" in e for e in compat_gate.validate_16slot_bundle_static(ambig))

    # Lone _a rejected.
    lone = tmp_path / "lone_a"
    _make_two_shard(lone)
    shutil.rmtree(lone / "vocoder_256_b.mlmodelc")
    assert any("incomplete" in e for e in compat_gate.validate_16slot_bundle_static(lone))

    # Manifest vs model.mil strip_steps mismatch rejected.
    mismatch = tmp_path / "mismatch_2s"
    _make_two_shard(mismatch, strip_steps=160, mil_steps=224)
    assert any("mismatch" in e for e in compat_gate.validate_16slot_bundle_static(mismatch))

    # MIL-only invalid strip widths (1, 32, 1025) and missing both manifest+MIL must fail closed.
    for bad_t in (1, 32, 1025):
        bad_mil_t = tmp_path / f"bad_mil_t_{bad_t}"
        _make_two_shard(bad_mil_t, mil_steps=bad_t, write_voc_meta=False)
        assert any("strip geometry" in e for e in compat_gate.validate_16slot_bundle_static(bad_mil_t))

    no_strip_src = tmp_path / "no_strip_src"
    _make_two_shard(no_strip_src, mil_steps=None, write_voc_meta=False)
    assert any("requires strip_steps" in e for e in compat_gate.validate_16slot_bundle_static(no_strip_src))

    # Strict warmup checks in Python: bogus name, duplicate, inactive head, bad function, >64 len, explicit null.
    for bad_warm in (
        [{"model": "bogus.mlmodelc"}],
        [{"model": "head.mlmodelc"}],
        [{"model": "music0.mlmodelc", "function": "does_not_exist"}],
        [{"model": "vocoder_256_a.mlmodelc", "function": "verify_8"}],
        [{"model": "music0.mlmodelc", "function": "a" * 65}],
        [{"model": "music0.mlmodelc", "function": "verify_8"}, {"model": "music0.mlmodelc", "function": "verify_8"}],
        None,
    ):
        bw = tmp_path / f"bw_{abs(hash(str(bad_warm))) % 100000}"
        _make_two_shard(bw)
        mp = bw / "accel_bundle_manifest.json"
        doc = json.loads(mp.read_text(encoding="utf-8"))
        doc["coreml_warmup_models"] = bad_warm
        mp.write_text(json.dumps(doc), encoding="utf-8")
        assert compat_gate.validate_16slot_bundle_static(bw), f"expected failure for {bad_warm!r}"

    # Explicit null top-level coreml_vocoder_256 must fail closed.
    null_voc = tmp_path / "null_voc"
    _make_two_shard(null_voc)
    mp = null_voc / "accel_bundle_manifest.json"
    doc = json.loads(mp.read_text(encoding="utf-8"))
    doc["coreml_vocoder_256"] = None
    mp.write_text(json.dumps(doc), encoding="utf-8")
    assert any("coreml_vocoder_256" in e for e in compat_gate.validate_16slot_bundle_static(null_voc))

    # Renamed tail input parameter (not `feat`) must fail closed.
    bad_param = tmp_path / "bad_param_2s"
    _make_two_shard(bad_param)
    (bad_param / "vocoder_256_b.mlmodelc" / "model.mil").write_text(
        "func main<ios18>(tensor<fp16, [1, 512, 160, 32]> x) { } -> (x);\n",
        encoding="utf-8",
    )
    assert any("feat" in e for e in compat_gate.validate_16slot_bundle_static(bad_param))

    # Regular file at reserved vocoder path rejected.
    bad_file = tmp_path / "bad_file_voc"
    _make_two_shard(bad_file)
    (bad_file / "vocoder_128.mlmodelc").write_bytes(b"oops")
    assert any("must be a directory" in e for e in compat_gate.validate_16slot_bundle_static(bad_file))

    # Bug #9 depth_to_space and 5D tensor in model.mil rejected.
    bad_d2s = tmp_path / "bad_d2s"
    _make_two_shard(bad_d2s)
    (bad_d2s / "vocoder_256_a.mlmodelc" / "model.mil").write_text(
        "depth_to_space(x=x, block_size=2)\n", encoding="utf-8"
    )
    assert any("depth_to_space" in e for e in compat_gate.validate_16slot_bundle_static(bad_d2s))

    bad_5d = tmp_path / "bad_5d"
    _make_two_shard(bad_5d)
    (bad_5d / "vocoder_256_a.mlmodelc" / "model.mil").write_text(
        "tensor<fp16, [1, 2, 3, 4, 5]> tmp = const();\n", encoding="utf-8"
    )
    assert any("rank-5" in e for e in compat_gate.validate_16slot_bundle_static(bad_5d))

    # Reuse preserves source manifest non-default (strip_steps=224, strip_halo=20).
    custom_2s = tmp_path / "custom_2s"
    _make_two_shard(custom_2s, strip_steps=224, strip_halo=20, mil_steps=224)
    src_voc = exp16._read_reuse_vocoder_spec(custom_2s)
    assert src_voc is not None and src_voc["strip_steps"] == 224 and src_voc["strip_halo"] == 20

    # End-to-end reuse of MIL-only T=224 two-shard bundle writes strip_steps=224 and passes gate.
    mil_only_2s = tmp_path / "mil_only_2s"
    _make_two_shard(mil_only_2s, strip_steps=224, strip_halo=16, mil_steps=224, write_voc_meta=False)
    fake_gguf = tmp_path / "fake.gguf"
    fake_gguf.write_bytes(b"GGUF")
    out_mil_reuse = tmp_path / "out_mil_reuse"
    orig_pack = exp16.pack_cpu_stages_from_gguf

    def _fake_pack(_gguf, dst_qtts, model_fp_hex, **_kw):
        pcs.pack_cpu_stages_from_weights(
            _make_synthetic_cpu_weights(),
            dst_qtts,
            model_fp_hex=model_fp_hex,
            text_quant="f16",
            text_dims=COMPACT_TEXT_DIMS,
        )

    exp16.pack_cpu_stages_from_gguf = _fake_pack
    try:
        exp16.assemble_16slot_bundle(
            gguf_path=fake_gguf,
            out_dir=out_mil_reuse,
            model_fp=fp,
            reuse_coreml_dir=mil_only_2s,
        )
    finally:
        exp16.pack_cpu_stages_from_gguf = orig_pack
    reused_man = json.loads((out_mil_reuse / "accel_bundle_manifest.json").read_text(encoding="utf-8"))
    assert reused_man["coreml_vocoder_256"]["strip_steps"] == 224
    assert compat_gate.validate_16slot_bundle_static(out_mil_reuse) == []

    # Reusing a two-shard bundle with NEITHER manifest spec NOR model.mil (and no CLI override) fails closed.
    no_strip_reuse = tmp_path / "no_strip_reuse"
    _make_two_shard(no_strip_reuse, mil_steps=None, write_voc_meta=False)
    exp16.pack_cpu_stages_from_gguf = _fake_pack
    try:
        with pytest.raises(ValueError, match="requires --vocoder-strip-steps"):
            exp16.assemble_16slot_bundle(
                gguf_path=fake_gguf,
                out_dir=tmp_path / "out_no_strip_fail",
                model_fp=fp,
                reuse_coreml_dir=no_strip_reuse,
            )
    finally:
        exp16.pack_cpu_stages_from_gguf = orig_pack

    # export_16slot_bundle reuse upgrade replaces monolithic vocoder_256 with _a + _b.
    va = tmp_path / "src_a" / "vocoder_256_a.mlmodelc"
    vb = tmp_path / "src_b" / "vocoder_256_b.mlmodelc"
    _write_fake_mlc(va)
    _write_fake_mlc(vb)
    upgraded = tmp_path / "upgraded"
    upgraded.mkdir()
    mode = exp16._stage_reused_coreml_models(
        legacy, upgraded, vocoder_256_a_path=va, vocoder_256_b_path=vb
    )
    assert mode == "two_shard"
    assert (upgraded / "vocoder_256_a.mlmodelc").is_dir()
    assert (upgraded / "vocoder_256_b.mlmodelc").is_dir()
    assert not (upgraded / "vocoder_256.mlmodelc").exists()

    # Invalid CLI combinations fail closed.
    with pytest.raises(ValueError, match="BOTH"):
        exp16._validate_vocoder_cli_paths(vocoder_256_path=None, vocoder_256_a_path=va, vocoder_256_b_path=None)
    with pytest.raises(ValueError, match="Cannot combine"):
        exp16._validate_vocoder_cli_paths(
            vocoder_256_path=legacy / "vocoder_256.mlmodelc",
            vocoder_256_a_path=va,
            vocoder_256_b_path=vb,
        )


def _bug10_make_var(shape=None, val=None):
    return types.SimpleNamespace(shape=shape, val=val)


def _bug10_make_transpose_op(name: str, shape: tuple[int, ...], perm: tuple[int, ...] | list[int]):
    return types.SimpleNamespace(
        op_type="transpose",
        name=name,
        inputs={
            "x": _bug10_make_var(shape=shape),
            "perm": _bug10_make_var(shape=(len(perm),), val=np.array(perm, dtype=np.int32)),
        },
        outputs=[_bug10_make_var(shape=shape)],
        blocks=(),
    )


@pytest.mark.parametrize(
    "perm",
    [
        [1, 0, 2],
        [1, -3, -1],
        [-2, 0, 2],
        [-2, -3, -1],
    ],
)
def test_bug10_lint_mil_ops_and_validate_program_reject_equal_dim_transpose(perm: list[int]):
    issues = qr.lint_mil_ops([{"op_type": "transpose", "name": "q_t", "shape": [8, 8, 256], "perm": perm}])
    assert any("Bug #10" in msg for msg in issues), f"expected Bug #10 rejection for perm={perm}, got {issues}"

    prog = types.SimpleNamespace(
        functions={"verify_8": types.SimpleNamespace(operations=[_bug10_make_transpose_op("q_t", (8, 8, 256), perm)])}
    )
    op_count, errs = qr.validate_mil_program("music0", prog, num_layers=4)
    assert op_count == 1
    assert any("Bug #10" in msg for msg in errs), f"expected Bug #10 rejection for perm={perm}, got {errs}"

    nested_dict_prog = {
        "functions": {
            "prefill_16": {
                "operations": [
                    {
                        "op_type": "cond",
                        "name": "c0",
                        "blocks": [
                            {
                                "operations": [
                                    {
                                        "op_type": "transpose",
                                        "name": "gdn_q_t",
                                        "outputs": [{"shape": [16, 16, 128]}],
                                        "inputs": {"perm": {"val": perm}},
                                    }
                                ]
                            }
                        ],
                    }
                ]
            }
        }
    }
    n_ops, nested_errs = qr.validate_mil_program("music0", nested_dict_prog, num_layers=4)
    assert n_ops == 2
    assert any("Bug #10" in msg for msg in nested_errs), f"expected nested Bug #10 rejection for perm={perm}"

    nested_obj_prog = types.SimpleNamespace(
        functions={
            "prefill_16": types.SimpleNamespace(
                operations=[
                    types.SimpleNamespace(
                        op_type="while_loop",
                        name="loop0",
                        inputs={},
                        outputs=[],
                        blocks=[types.SimpleNamespace(operations=[_bug10_make_transpose_op("q0_t", (16, 16, 128), perm)])],
                    )
                ]
            )
        }
    )
    n_ops_obj, nested_obj_errs = qr.validate_mil_program("music0", nested_obj_prog, num_layers=4)
    assert n_ops_obj == 2
    assert any("Bug #10" in msg for msg in nested_obj_errs)


@pytest.mark.parametrize(
    ("shape", "perm"),
    [
        ([8, 8, 256], [0, 2, 1]),
        ([2, 8, 256], [1, 0, 2]),
        ([2, 8, 256], [1, -3, -1]),
        ([1, 1, 256], [1, 0, 2]),
        ([1, 8, 256], [1, 0, 2]),
        ([8, 16, 128], [1, 0, 2]),
        ([8, 8, 256], [4, 0, 2]),  # out-of-range axis must not wrap
    ],
)
def test_bug10_lint_mil_ops_and_validate_program_accept_safe_transposes(shape: list[int], perm: list[int]):
    assert qr.lint_mil_ops([{"op_type": "transpose", "name": "ok_t", "shape": shape, "perm": perm}]) == []
    prog = types.SimpleNamespace(
        functions={"main": types.SimpleNamespace(operations=[_bug10_make_transpose_op("ok_t", tuple(shape), perm)])}
    )
    op_count, errs = qr.validate_mil_program("music0", prog, num_layers=4)
    assert op_count == 1
    assert errs == []


def test_compat_gate_lint_mlmodelc_mil_bug10_per_function_scope(tmp_path: Path):
    def _write_mlc(name: str, mil_text: str) -> Path:
        mlc = tmp_path / f"{name}.mlmodelc"
        mlc.mkdir()
        (mlc / "model.mil").write_text(mil_text, encoding="utf-8")
        return mlc

    # Reject Bug #10 with positive and negative perm consts.
    bad_pos = _write_mlc(
        "bad_pos",
        """program(1.3) {
            func verify_8<ios18>(tensor<fp16, [1, 4096, 1, 8]> x) {
                block b0() {
                    tensor<int32, [3]> p0 = const()[name = string("p0"), val = tensor<int32, [3]>([1, 0, 2])];
                    tensor<fp16, [8, 8, 256]> q_t = transpose(perm = p0, x = q_raw)[name = string("q_t")];
                } -> (q_t);
            }
        }
        """,
    )
    errs_pos = compat_gate._lint_mlmodelc_mil(bad_pos)
    assert len(errs_pos) == 1
    assert "Bug #10" in errs_pos[0] and "verify_8" in errs_pos[0] and "q_t" in errs_pos[0]

    bad_neg = _write_mlc(
        "bad_neg",
        """program(1.3) {
            func prefill_16<ios18>(tensor<fp16, [1, 6144, 1, 16]> x) {
                block b0() {
                    tensor<int32, [3]> p_neg = const()[name = string("p_neg"), val = tensor<int32, [3]>([1, -3, -1])];
                    tensor<fp16, [16, 16, 128]> k0 = transpose(x = k_raw, perm = p_neg)[name = string("k0")];
                } -> (k0);
            }
        }
        """,
    )
    errs_neg = compat_gate._lint_mlmodelc_mil(bad_neg)
    assert len(errs_neg) == 1
    assert "Bug #10" in errs_neg[0] and "prefill_16" in errs_neg[0]

    # Reject inline perm tensor literals with balanced nested parens (positive & negative).
    inline_pos = _write_mlc(
        "inline_pos",
        """program(1.3) { func main<ios18>(tensor<fp16, [8, 8, 256]> x) { block b0() { tensor<fp16, [8, 8, 256]> q_in = transpose(x = x, perm = tensor<int32, [3]>([1, 0, 2]))[name = string("q_in")]; } -> (q_in); } }""",
    )
    errs_in_pos = compat_gate._lint_mlmodelc_mil(inline_pos)
    assert len(errs_in_pos) == 1
    assert "Bug #10" in errs_in_pos[0] and "main" in errs_in_pos[0] and "q_in" in errs_in_pos[0]

    inline_neg = _write_mlc(
        "inline_neg",
        """program(1.3) { func main<ios18>(tensor<fp16, [8, 8, 256]> x) { block b0() { tensor<fp16, [8, 8, 256]> q_neg = transpose(perm = tensor<int32, [3]>([-2, -3, -1]), x = x)[name = string("q_neg)")]; } -> (q_neg); } }""",
    )
    errs_in_neg = compat_gate._lint_mlmodelc_mil(inline_neg)
    assert len(errs_in_neg) == 1
    assert "Bug #10" in errs_in_neg[0] and "main" in errs_in_neg[0] and "q_neg" in errs_in_neg[0]

    # Safe inline perm on equal-dim tensor is accepted.
    inline_safe = _write_mlc(
        "inline_safe",
        """program(1.3) { func main<ios18>(tensor<fp16, [8, 8, 256]> x) { block b0() { tensor<fp16, [8, 8, 256]> q_ok = transpose(perm = tensor<int32, [3]>([0, 2, 1]), x = x)[name = string("q_ok")]; } -> (q_ok); } }""",
    )
    assert compat_gate._lint_mlmodelc_mil(inline_safe) == []

    # Same-line consecutive functions: const in fn_a MUST NOT leak into fn_b.
    scoped_sameline = _write_mlc(
        "scoped_sameline",
        """program(1.3) { func fn_a<ios18>(tensor<fp16, [2, 8, 256]> x) { block b0() { tensor<int32, [3]> shared_p = const()[name = string("shared_p"), val = tensor<int32, [3]>([1, 0, 2])]; tensor<fp16, [2, 8, 256]> ok_a = transpose(perm = shared_p, x = x)[name = string("ok_a")]; } -> (ok_a); } func fn_b<ios18>(tensor<fp16, [8, 8, 256]> y) { block b0() { tensor<fp16, [8, 8, 256]> no_leak = transpose(perm = shared_p, x = y)[name = string("no_leak")]; } -> (no_leak); } }""",
    )
    assert compat_gate._lint_mlmodelc_mil(scoped_sameline) == []

    # Per-function scoping across lines with string containing fake func declaration.
    scoped_with_str = _write_mlc(
        "scoped_with_str",
        """program(1.3)
        [buildInfo = dict<string, string>({{"note", "func fake<ios18>(x) { bad }"}})]
        {
            func fn_a<ios18>(tensor<fp16, [2, 8, 256]> x) {
                block b0() {
                    tensor<int32, [3]> p = const()[name = string("p"), val = tensor<int32, [3]>([1, -3, -1])];
                    tensor<fp16, [2, 8, 256]> ok_1 = transpose(perm = p, x = x)[name = string("ok_1")];
                } -> (ok_1);
            } func fn_b<ios18>(tensor<fp16, [8, 8, 256]> y) {
                block b0() {
                    tensor<int32, [3]> p = const()[name = string("p"), val = tensor<int32, [3]>([0, 2, 1])];
                    tensor<fp16, [8, 8, 256]> ok_2 = transpose(perm = p, x = y)[name = string("ok_2")];
                } -> (ok_2);
            }
        }
        """,
    )
    assert compat_gate._lint_mlmodelc_mil(scoped_with_str) == []

    # Single-dim [1, 1, 256] with [1, 0, 2] is accepted.
    dim1 = _write_mlc(
        "dim1",
        """program(1.3) {
            func decode_1<ios18>(tensor<fp16, [1, 1, 256]> x) {
                block b0() {
                    tensor<int32, [3]> p = const()[name = string("p"), val = tensor<int32, [3]>([1, 0, 2])];
                    tensor<fp16, [1, 1, 256]> ok_d1 = transpose(perm = p, x = x)[name = string("ok_d1")];
                } -> (ok_d1);
            }
        }
        """,
    )
    assert compat_gate._lint_mlmodelc_mil(dim1) == []

    # Bug #10 inside the second same-line function only reports the second function.
    second_only = _write_mlc(
        "second_only",
        """program(1.3) { func fn_ok<ios18>(tensor<fp16, [2, 8, 256]> x) { block b0() { tensor<int32, [3]> p = const()[name = string("p"), val = tensor<int32, [3]>([0, 2, 1])]; tensor<fp16, [8, 8, 256]> ok = transpose(perm = p, x = x)[name = string("ok")]; } -> (ok); } func fn_bad<ios18>(tensor<fp16, [8, 8, 256]> y) { block b0() { tensor<int32, [3]> p = const()[name = string("p"), val = tensor<int32, [3]>([-2, 0, 2])]; tensor<fp16, [8, 8, 256]> bad = transpose(perm = p, x = y)[name = string("bad")]; } -> (bad); } }""",
    )
    errs_second = compat_gate._lint_mlmodelc_mil(second_only)
    assert len(errs_second) == 1
    assert "fn_bad" in errs_second[0] and "fn_ok" not in errs_second[0]


def _sigmoid_fast_np(x: np.ndarray) -> np.ndarray:
    ax = np.maximum(x, -x)
    e_neg = np.exp(np.clip(-ax, -14.0, 0.0))
    num = np.exp(np.clip(x, -14.0, 0.0))
    return num / (1.0 + e_neg)


@pytest.mark.parametrize("seq_n", [1, 8, 16])
def test_bug10_pure4d_numpy_bit_equivalence(seq_n: int):
    rng = np.random.default_rng(2026 + seq_n)

    # 1. _LmShard4 Layer 3: q, gate_4d, att_4d and gated output
    q_proj_out = rng.standard_normal((1, 4096, 1, seq_n)).astype(np.float32)
    att_raw = rng.standard_normal((2, 4 * seq_n, 256)).astype(np.float32)

    qg_old = q_proj_out.squeeze(0).squeeze(1).transpose(1, 0).reshape(seq_n, 8, 512)
    q_old = qg_old[:, :, :256].transpose(1, 0, 2)
    gate_old = qg_old[:, :, 256:].transpose(1, 0, 2)
    att_old = att_raw.reshape(8, seq_n, 256)
    gated_old = (att_old * _sigmoid_fast_np(gate_old)).transpose(0, 2, 1).reshape(1, 2048, 1, seq_n)

    qg_split = q_proj_out.reshape(1, 8, 512, seq_n)
    q_new = qg_split[:, :, :256, :].squeeze(0).transpose(0, 2, 1)
    gate_4d = qg_split[:, :, 256:, :].reshape(1, 2048, 1, seq_n)
    att_4d = att_raw.reshape(1, 8, seq_n, 256).transpose(0, 1, 3, 2).reshape(1, 2048, 1, seq_n)
    gated_new = att_4d * _sigmoid_fast_np(gate_4d)

    assert np.array_equal(q_new, q_old)
    assert np.array_equal(gate_4d, gate_old.transpose(0, 2, 1).reshape(1, 2048, 1, seq_n))
    assert np.array_equal(att_4d, att_old.transpose(0, 2, 1).reshape(1, 2048, 1, seq_n))
    assert np.array_equal(gated_new, gated_old)

    # 2. _LmShard4 GDN: q0, k0, v
    mixed = rng.standard_normal((1, 6144, 1, seq_n)).astype(np.float32)
    m_seq = mixed.squeeze(0).squeeze(1).transpose(1, 0)
    q0_old = m_seq[:, 0:2048].reshape(seq_n, 16, 128).transpose(1, 0, 2)
    k0_old = m_seq[:, 2048:4096].reshape(seq_n, 16, 128).transpose(1, 0, 2)
    v_old = m_seq[:, 4096:6144].reshape(seq_n, 16, 128).transpose(1, 0, 2)

    q0_new = mixed[:, 0:2048, 0, :].reshape(16, 128, seq_n).transpose(0, 2, 1)
    k0_new = mixed[:, 2048:4096, 0, :].reshape(16, 128, seq_n).transpose(0, 2, 1)
    v_new = mixed[:, 4096:6144, 0, :].reshape(16, 128, seq_n).transpose(0, 2, 1)

    assert np.array_equal(q0_new, q0_old)
    assert np.array_equal(k0_new, k0_old)
    assert np.array_equal(v_new, v_old)

    # 3. DsparkDraft: q
    dq_out = rng.standard_normal((1, 2048, 1, seq_n)).astype(np.float32)
    dq_old = dq_out.squeeze(0).squeeze(1).transpose(1, 0).reshape(seq_n, 8, 256).transpose(1, 0, 2)
    dq_new = dq_out.reshape(1, 8, 256, seq_n).squeeze(0).transpose(0, 2, 1)
    assert np.array_equal(dq_new, dq_old)


def test_compat_gate_masks_mil_string_literals_bidirectionally(tmp_path: Path):
    def _write_mlc(name: str, mil_text: str) -> Path:
        mlc = tmp_path / f"{name}.mlmodelc"
        mlc.mkdir()
        (mlc / "model.mil").write_text(mil_text, encoding="utf-8")
        return mlc

    # (a) False-negative guard: fake const inside string literal must NOT overwrite real p0 = [1, 0, 2].
    fn_guard = _write_mlc(
        "fn_guard",
        """program(1.3) {
            func verify_8<ios18>(tensor<fp16, [8, 8, 256]> x) {
                block b0() {
                    tensor<int32, [3]> p0 = const()[name = string("p0"), val = tensor<int32, [3]>([1, 0, 2])];
                    tensor<fp16, [8, 8, 256]> mid = relu(x = x)[name = string("tensor<int32, [3]> p0 = const()[val = tensor<int32, [3]>([0, 2, 1])]")];
                    tensor<fp16, [8, 8, 256]> q_t = transpose(perm = p0, x = mid)[name = string("q_t")];
                } -> (q_t);
            }
        }
        """,
    )
    errs_fn = compat_gate._lint_mlmodelc_mil(fn_guard)
    assert len(errs_fn) == 1
    assert "Bug #10" in errs_fn[0] and "q_t" in errs_fn[0]

    # Same fake const embedded in the name attribute of the real const itself (and with escaped backslash before quote).
    fn_guard_same_stmt = _write_mlc(
        "fn_guard_same_stmt",
        r"""program(1.3) {
            func verify_8<ios18>(tensor<fp16, [8, 8, 256]> x) {
                block b0() {
                    tensor<int32, [3]> p0 = const()[name = string("p0 = const()[val = tensor<int32, [3]>([0, 2, 1])]\\"), val = tensor<int32, [3]>([1, 0, 2])];
                    tensor<fp16, [8, 8, 256]> q_t = transpose(perm = p0, x = x)[name = string("q_t")];
                } -> (q_t);
            }
        }
        """,
    )
    errs_fn_same = compat_gate._lint_mlmodelc_mil(fn_guard_same_stmt)
    assert len(errs_fn_same) == 1
    assert "Bug #10" in errs_fn_same[0] and "q_t" in errs_fn_same[0]

    # (b) False-positive guard: fake transpose, depth_to_space, rank-5 tensor, and fake func inside
    # double-quoted string literals (including escaped quotes \") must NOT trigger any lint error.
    fp_guard = _write_mlc(
        "fp_guard",
        r"""program(1.3) {
            func main<ios18>(tensor<fp16, [8, 8, 256]> x) {
                block b0() {
                    tensor<fp16, [8, 8, 256]> y = relu(x = x)[name = string("prefix \" tensor<fp16, [8, 8, 256]> y = transpose(perm = tensor<int32, [3]>([1, 0, 2]), x = a) depth_to_space(x) tensor<fp16, [1, 2, 3, 4, 5]> func fake<ios18>(x) { } \" suffix")];
                    tensor<fp16, [8, 8, 256]> z = add(x = y, y = x)[BLOBFILE(path = string("depth_to_space(z) tensor<fp16, [1, 1, 2, 3, 4]>"))];
                } -> (z);
            }
        }
        """,
    )
    assert compat_gate._lint_mlmodelc_mil(fp_guard, check_rank5=True) == []


@pytest.mark.parametrize(
    ("shape", "perm", "expected"),
    [
        ([8, 8, 256], [1, 0, 2], True),
        ([16, 16, 128], [1, -3, -1], True),
        ([8, 8, 256], [-2, 0, 2], True),
        ([8, 8, 256], [-2, -3, -1], True),
        ([8, 8, 256], [0, 2, 1], False),
        ([2, 8, 256], [1, 0, 2], False),
        ([2, 8, 256], [1, -3, -1], False),
        ([1, 1, 256], [1, 0, 2], False),
        ([8, 8, 256], [4, 0, 2], False),  # out-of-range axis
        ([8, 8, 256], [-4, 0, 2], False),  # negative out-of-range axis
        ([8, 8, 256], [1, 1, 2], False),  # duplicate axis
        ([8, 8, 256], [1, -2, 2], False),  # duplicate axis after mod-3 normalization
        ([8, 8, 256], [0, 1, 2], False),  # identity perm
    ],
)
def test_bug10_ssot_boundary_matrix(tmp_path: Path, shape: list[int], perm: list[int], expected: bool):
    # 1. SSOT predicate
    assert qr.is_bug10_equal_dim_3d_transpose(shape, perm) is expected

    # 2. quant_rules.lint_mil_ops
    issues = qr.lint_mil_ops([{"op_type": "transpose", "name": "t0", "shape": shape, "perm": perm}])
    assert any("Bug #10" in m for m in issues) is expected

    # 3. compat_gate._lint_mlmodelc_mil (inline perm & const perm)
    shape_s = ", ".join(str(d) for d in shape)
    perm_s = ", ".join(str(p) for p in perm)
    mlc = tmp_path / "matrix.mlmodelc"
    mlc.mkdir()
    (mlc / "model.mil").write_text(
        f"""program(1.3) {{
            func main<ios18>(tensor<fp16, [{shape_s}]> x) {{
                block b0() {{
                    tensor<int32, [3]> p = const()[name = string("p"), val = tensor<int32, [3]>([{perm_s}])];
                    tensor<fp16, [{shape_s}]> y = transpose(perm = p, x = x)[name = string("y")];
                }} -> (y);
            }}
        }}
        """,
        encoding="utf-8",
    )
    errs_const = compat_gate._lint_mlmodelc_mil(mlc)
    assert any("Bug #10" in e for e in errs_const) is expected

    (mlc / "model.mil").write_text(
        f"""program(1.3) {{
            func main<ios18>(tensor<fp16, [{shape_s}]> x) {{
                block b0() {{
                    tensor<fp16, [{shape_s}]> y = transpose(x = x, perm = tensor<int32, [3]>([{perm_s}]))[name = string("y")];
                }} -> (y);
            }}
        }}
        """,
        encoding="utf-8",
    )
    errs_inline = compat_gate._lint_mlmodelc_mil(mlc)
    assert any("Bug #10" in e for e in errs_inline) is expected


def test_slim_v2_omit_head_markov_and_dit_lut6_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fp = "0123456789abcdef0123456789abcdef"

    # 1. quant_recipe_for supports INT8_ch (default) and LUT6_g32 for DiT shards and rejects others.
    assert qr.quant_recipe_for("dit0_a") == "INT8_ch"
    assert qr.quant_recipe_for("dit2_b", dit_quant="LUT6_g32") == "LUT6_g32"
    assert qr.quant_recipe_for("music0", dit_quant="LUT6_g32") == "LUT6_g32"
    with pytest.raises(ValueError, match="Unsupported dit_quant"):
        qr.quant_recipe_for("dit0_a", dit_quant="LUT4_g32")

    # 2. write_coreml_manifest_and_audits supports include_head=False and markov_asset=None.
    man_dir = tmp_path / "slim_man"
    manifest, audits = mg.write_coreml_manifest_and_audits(
        man_dir,
        model_fp=fp,
        include_head=False,
        markov_asset=None,
        vocoder_mode="two_shard",
        vocoder_strip_steps=160,
        vocoder_strip_halo=16,
    )
    assert "head" not in manifest["subgraphs"]
    assert "head" not in audits
    assert not (man_dir / "head.audit.json").exists()
    assert "markov_asset" not in manifest["ace_bundle"]["dspark"]

    # 3. End-to-end slim v2 assembly from reuse dir with --omit-head --omit-markov-file + static gate.
    src_dir = tmp_path / "src_reuse"
    _build_fake_16slot_bundle(src_dir, fp)
    shutil.rmtree(src_dir / "vocoder_256.mlmodelc")
    _write_fake_mlc(src_dir / "vocoder_256_a.mlmodelc")
    _write_fake_mlc(src_dir / "vocoder_256_b.mlmodelc")
    (src_dir / "vocoder_256_b.mlmodelc" / "model.mil").write_text(
        "func main<ios18>(tensor<fp16, [1, 512, 160, 32]> feat) { } -> (feat);\n",
        encoding="utf-8",
    )
    mg.write_coreml_manifest_and_audits(
        src_dir,
        model_fp=fp,
        vocoder_mode="two_shard",
        vocoder_strip_steps=160,
        vocoder_strip_halo=16,
    )

    fake_gguf = tmp_path / "fake.gguf"
    fake_gguf.write_bytes(b"GGUF")

    def _fake_pack(_gguf, dst_qtts, model_fp_hex, **_kw):
        pcs.pack_cpu_stages_from_weights(
            _make_synthetic_cpu_weights(),
            dst_qtts,
            model_fp_hex=model_fp_hex,
            text_quant="f16",
            text_dims=COMPACT_TEXT_DIMS,
        )

    monkeypatch.setattr(exp16, "pack_cpu_stages_from_gguf", _fake_pack)

    out_v2 = tmp_path / "out_v2"
    exp16.assemble_16slot_bundle(
        gguf_path=fake_gguf,
        out_dir=out_v2,
        model_fp=fp,
        reuse_coreml_dir=src_dir,
        omit_head=True,
        omit_markov_file=True,
    )
    assert not (out_v2 / "head.mlmodelc").exists()
    assert not (out_v2 / "head.audit.json").exists()
    assert not (out_v2 / "dspark_markov.bin").exists()
    assert compat_gate.validate_16slot_bundle_static(out_v2) == []

    # Stray head.mlmodelc, head_a.mlmodelc, or head.audit.json when `head` is omitted must fail compat_gate.
    _write_fake_mlc(out_v2 / "head.mlmodelc")
    assert any("head.mlmodelc" in e for e in compat_gate.validate_16slot_bundle_static(out_v2))
    shutil.rmtree(out_v2 / "head.mlmodelc")

    _write_fake_mlc(out_v2 / "head_a.mlmodelc")
    assert any("head_a.mlmodelc" in e for e in compat_gate.validate_16slot_bundle_static(out_v2))
    shutil.rmtree(out_v2 / "head_a.mlmodelc")

    (out_v2 / "head.audit.json").write_text('{"inputs":{},"outputs":{}}', encoding="utf-8")
    assert any("head.audit.json" in e for e in compat_gate.validate_16slot_bundle_static(out_v2))
    (out_v2 / "head.audit.json").unlink()

    (out_v2 / "Head.audit.json").write_text('{"inputs":{},"outputs":{}}', encoding="utf-8")
    assert any("Head.audit.json" in e for e in compat_gate.validate_16slot_bundle_static(out_v2))
    (out_v2 / "Head.audit.json").unlink()

    # Path-traversal, whitespace, >128-char markov_asset, and coexisting stray .bin files rejected;
    # uppercase .BIN extension matches bbpack parity and is accepted when present.
    mp = out_v2 / "accel_bundle_manifest.json"
    orig_doc_text = mp.read_text(encoding="utf-8")
    for bad_mk in ("../escape.bin", "my markov.bin", "a" * 125 + ".bin"):
        doc = json.loads(orig_doc_text)
        doc["ace_bundle"]["dspark"]["markov_asset"] = bad_mk
        mp.write_text(json.dumps(doc), encoding="utf-8")
        assert any("markov_asset" in e for e in compat_gate.validate_16slot_bundle_static(out_v2)), bad_mk
    doc = json.loads(orig_doc_text)
    doc["ace_bundle"]["dspark"]["markov_asset"] = "CUSTOM_MARKOV.BIN"
    mp.write_text(json.dumps(doc), encoding="utf-8")
    (out_v2 / "CUSTOM_MARKOV.BIN").write_bytes(b"ACMK0001")
    assert compat_gate.validate_16slot_bundle_static(out_v2) == []
    (out_v2 / "dspark_markov.bin").write_bytes(b"ACMK0001")
    assert any("stray .bin" in e for e in compat_gate.validate_16slot_bundle_static(out_v2))
    (out_v2 / "CUSTOM_MARKOV.BIN").unlink()
    (out_v2 / "dspark_markov.bin").unlink()
    mp.write_text(orig_doc_text, encoding="utf-8")

    # Undeclared dspark_markov.bin when markov_asset is omitted must fail compat_gate.
    (out_v2 / "dspark_markov.bin").write_bytes(b"ACMK0001")
    assert any("stray .bin" in e for e in compat_gate.validate_16slot_bundle_static(out_v2))
    (out_v2 / "dspark_markov.bin").unlink()

    # 4. Contradictory flags & invalid dit_quant rejected.
    with pytest.raises(ValueError, match="Cannot combine --omit-markov-file"):
        exp16.assemble_16slot_bundle(
            gguf_path=fake_gguf,
            out_dir=tmp_path / "bad_mk",
            model_fp=fp,
            reuse_coreml_dir=src_dir,
            markov_path=src_dir / "dspark_markov.bin",
            omit_markov_file=True,
        )
    with pytest.raises(ValueError, match="Unsupported --dit-quant"):
        exp16.assemble_16slot_bundle(
            gguf_path=fake_gguf,
            out_dir=tmp_path / "bad_dq",
            model_fp=fp,
            reuse_coreml_dir=src_dir,
            dit_quant="LUT4_g32",
        )

    # 5. Reuse mode with dit_quant="LUT6_g32" triggers DiT re-export and records dit_lut6 label.
    reexport_calls: list[dict] = []

    def _fake_export_dit(**kw):
        reexport_calls.append(kw)
        for idx in range(3):
            for suf in ("a", "b"):
                _write_fake_mlc(kw["stage_dir"] / f"dit{idx}_{suf}.mlmodelc")

    monkeypatch.setattr(exp16, "_export_dit_shards_only", _fake_export_dit)
    # Remove dit* from a copy of src_dir to prove reuse mode with dit_quant skips copying stale dit*.
    src_nodit = tmp_path / "src_nodit"
    shutil.copytree(src_dir, src_nodit)
    for idx in range(3):
        for suf in ("a", "b"):
            shutil.rmtree(src_nodit / f"dit{idx}_{suf}.mlmodelc")

    out_lut6 = tmp_path / "out_lut6"
    exp16.assemble_16slot_bundle(
        gguf_path=fake_gguf,
        out_dir=out_lut6,
        model_fp=fp,
        reuse_coreml_dir=src_nodit,
        dit_quant="LUT6_g32",
        omit_head=True,
        omit_markov_file=True,
    )
    assert len(reexport_calls) == 1 and reexport_calls[0]["dit_quant"] == "LUT6_g32"
    lut6_man = json.loads((out_lut6 / "accel_bundle_manifest.json").read_text(encoding="utf-8"))
    assert "dit_lut6" in lut6_man["quant"]
    assert compat_gate.validate_16slot_bundle_static(out_lut6) == []

    # 6. Reusing an already-LUT6 bundle without --dit-quant preserves `dit_lut6` in manifest quant.
    out_lut6_reused = tmp_path / "out_lut6_reused"
    exp16.assemble_16slot_bundle(
        gguf_path=fake_gguf,
        out_dir=out_lut6_reused,
        model_fp=fp,
        reuse_coreml_dir=out_lut6,
        omit_head=True,
        omit_markov_file=True,
    )
    assert len(reexport_calls) == 1  # did NOT re-export DiT
    reused_lut6_man = json.loads((out_lut6_reused / "accel_bundle_manifest.json").read_text(encoding="utf-8"))
    assert "dit_lut6" in reused_lut6_man["quant"]
    assert compat_gate.validate_16slot_bundle_static(out_lut6_reused) == []

    # 7. Reuse without --dit-quant fails closed if source manifest lacks, has unknown, truncated, substring-ambiguous, or duplicate DiT quant tag;
    # and round-trips every valid `_format_quant_label` combination cleanly.
    rt_dir = tmp_path / "src_quant_rt"
    rt_dir.mkdir()
    for dit_tag in ("dit_int8", "dit_lut6", "dit_bf16_int8", "dit_bf16_lut6"):
        for voc_tag in ("voc256", "voc256ab"):
            for cpu_tag in ("q4_0_g32", "q8_0_g32", "f16", "bf16_q4_0_g32", "bf16_q8_0_g32", "bf16_f16"):
                lbl = exp16._format_quant_label(dit_tag=dit_tag, voc_tag=voc_tag, cpu_tag=cpu_tag)
                (rt_dir / "accel_bundle_manifest.json").write_text(json.dumps({"quant": lbl}), encoding="utf-8")
                assert exp16._read_reuse_dit_tag(rt_dir) == dit_tag

    for bad_label, bad_quant in (
        ("missing_quant", None),
        ("unknown_quant", "custom_mystery_quant"),
        ("truncated_prefix_only", "p3_16slot_lm_dspark_lut6_dit_int8"),
        ("truncated_suffix_only", "dit_int8_ane_voc256_cpu_stages_q4"),
        ("bare_tag", "dit_int8"),
        ("suffix_int80", "p3_16slot_lm_dspark_lut6_dit_int80_ane_voc256_cpu_stages_q4"),
        ("suffix_lut64", "p3_16slot_lm_dspark_lut6_dit_lut64_ane_voc256_cpu_stages_q4"),
        ("prefix_credit", "credit_lut6"),
        ("duplicate_dit", "p3_16slot_lm_dspark_lut6_dit_int8_dit_lut6_ane_voc256_cpu_stages_q4"),
    ):
        bad_src = tmp_path / f"src_{bad_label}"
        shutil.copytree(out_lut6, bad_src)
        bmp = bad_src / "accel_bundle_manifest.json"
        bdoc = json.loads(bmp.read_text(encoding="utf-8"))
        if bad_quant is None:
            bdoc.pop("quant", None)
        else:
            bdoc["quant"] = bad_quant
        bmp.write_text(json.dumps(bdoc), encoding="utf-8")
        with pytest.raises(ValueError, match="quant"):
            exp16.assemble_16slot_bundle(
                gguf_path=fake_gguf,
                out_dir=tmp_path / f"out_{bad_label}",
                model_fp=fp,
                reuse_coreml_dir=bad_src,
                omit_head=True,
                omit_markov_file=True,
            )

    # 8. manifest_gen.build_coreml_manifest shares the same strict markov_asset SSOT validation.
    for bad_mk in ("../escape.bin", "my markov.bin", "markov.dat", "a" * 125 + ".bin"):
        with pytest.raises(ValueError, match="markov_asset"):
            mg.build_coreml_manifest(model_fp=fp, markov_asset=bad_mk)

