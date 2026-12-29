#!/usr/bin/env python3
"""Lossless FP32 weight extractor for Ming 3.0 TTS 0.5B LiteRT (`.tflite`) subgraphs.

Extracts all 20 canonical Ming subgraphs into `.npz` archives:
  - `dec0.npz` .. `dec5.npz`
  - `prefill0.npz` .. `prefill5.npz` (with `rope_cos`, `rope_sin`, `causal_mask`)
  - `dit.npz`
  - `feedback.npz`
  - `wave0.npz` .. `wave5.npz` (`wave5.npz` includes the final STFT head)

Strictly lazy-imports `ai_edge_litert` so this module imports cleanly on pure-Linux CI
hosts without LiteRT installed. Fails closed on missing files, symlinks, unexpected
FC/Norm/constant counts, non-finite weights, or `dec{i}` vs `prefill{i}` mismatches.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    import importlib.util

    _PKG_NAME = "bellbird_ming_coreml"
    _PKG_DIR = Path(__file__).resolve().parent
    if _PKG_NAME not in sys.modules:
        _spec = importlib.util.spec_from_file_location(
            _PKG_NAME,
            _PKG_DIR / "__init__.py",
            submodule_search_locations=[str(_PKG_DIR)],
        )
        assert _spec is not None and _spec.loader is not None
        _pkg = importlib.util.module_from_spec(_spec)
        sys.modules[_PKG_NAME] = _pkg
        _spec.loader.exec_module(_pkg)
    from bellbird_ming_coreml.ane_layers import (  # type: ignore[no-redef]
        MING_LM_SHARDS,
        MING_PREFILL_PREFIX,
        MING_PREFILL_WINDOW,
        MING_WAVE_BINS,
        MING_WAVE_HOPS,
        MING_WAVE_SHARDS,
    )
else:
    from .ane_layers import (
        MING_LM_SHARDS,
        MING_PREFILL_PREFIX,
        MING_PREFILL_WINDOW,
        MING_WAVE_BINS,
        MING_WAVE_HOPS,
        MING_WAVE_SHARDS,
    )

QWEN_HIDDEN = 896
QWEN_HEAD_DIM = 64
QWEN_LAYERS_PER_SHARD = 4
QWEN_FCS_PER_LAYER = 7
QWEN_NORMS_PER_LAYER = 2

DIT_FB_HIDDEN = 1024
DIT_FB_LAYERS = 8
DIT_FB_FCS_PER_LAYER = 6
DIT_FB_NORMS_PER_LAYER = 2
DIT_PREFIX_FCS = 5
FB_PREFIX_FCS = 1

MING_DIT_TIME_FREQS_METADATA_KEY = "bellbird.ming.dit.time_freqs"
MING_DIT_TIME_EMBED_DIM = 256
MING_DIT_TIME_LUT_STEPS = 80

WEIGHT_MATCH_RTOL = 1e-5
WEIGHT_MATCH_ATOL = 1e-6


def _require_litert_schema():
    from ai_edge_litert import schema_py_generated as tfl

    return tfl


def _build_op_names(tfl: Any) -> dict[int, str]:
    return {
        getattr(tfl.BuiltinOperator, name): name
        for name in dir(tfl.BuiltinOperator)
        if name.isupper() and isinstance(getattr(tfl.BuiltinOperator, name), int)
    }


def _build_tensor_dtypes(tfl: Any) -> dict[int, Any]:
    return {
        tfl.TensorType.FLOAT32: np.float32,
        tfl.TensorType.FLOAT16: np.float16,
        tfl.TensorType.INT32: np.int32,
        tfl.TensorType.INT64: np.int64,
    }


def _find_tflite_file(litert_dir: Path, filename: str) -> Path:
    if litert_dir.is_symlink() or not litert_dir.is_dir():
        raise ValueError(f"litert_dir must be a real non-symlink directory: {litert_dir}")
    direct = litert_dir / filename
    if direct.exists() or direct.is_symlink():
        if direct.is_symlink() or not direct.is_file():
            raise ValueError(f"Expected regular non-symlink file: {direct}")
        return direct
    matches = sorted(litert_dir.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Missing required LiteRT file {filename!r} under {litert_dir}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous LiteRT file {filename!r} under {litert_dir}: {matches}")
    target = matches[0]
    if target.is_symlink() or not target.is_file():
        raise ValueError(f"Expected regular non-symlink file: {target}")
    return target


def _load_tflite_subgraph(path: Path) -> tuple[Any, Any, list[str], Any]:
    tfl = _require_litert_schema()
    op_names = _build_op_names(tfl)
    buf = path.read_bytes()
    model = tfl.Model.GetRootAs(buf, 0)
    if model.SubgraphsLength() < 1:
        raise ValueError(f"{path.name}: TFLite model contains no subgraphs")
    sg = model.Subgraphs(0)
    opcodes = []
    for i in range(model.OperatorCodesLength()):
        code = model.OperatorCodes(i).BuiltinCode()
        if code not in op_names:
            raise ValueError(f"{path.name}: unknown TFLite opcode {code}")
        opcodes.append(op_names[code])
    return model, sg, opcodes, tfl


def _get_const_map(model: Any, sg: Any, opcodes: list[str], tfl: Any) -> dict[int, np.ndarray]:
    t_dtypes = _build_tensor_dtypes(tfl)
    raw: dict[int, np.ndarray] = {}
    for i in range(sg.TensorsLength()):
        tensor = sg.Tensors(i)
        buf = model.Buffers(tensor.Buffer())
        if buf.DataLength() <= 0:
            continue
        t_type = tensor.Type()
        if t_type not in t_dtypes:
            raise ValueError(f"Unsupported constant tensor type {t_type} at tensor index {i}")
        dt = t_dtypes[t_type]
        shape = tuple(int(s) for s in tensor.ShapeAsNumpy()) if tensor.ShapeLength() > 0 else ()
        arr = np.frombuffer(buf.DataAsNumpy().tobytes(), dtype=dt).reshape(shape)
        raw[i] = arr.astype(np.float32) if dt == np.float16 else arr.copy()

    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        if opcodes[op.OpcodeIndex()] == "DEQUANTIZE":
            src = int(op.Inputs(0))
            dst = int(op.Outputs(0))
            if src in raw:
                raw[dst] = raw[src].astype(np.float32)
    return raw


def _read_model_metadata_f32(
    model: Any,
    key: str,
    shape: tuple[int, ...],
    path_name: str,
) -> np.ndarray | None:
    found_buf_idx: int | None = None
    for i in range(model.MetadataLength()):
        md = model.Metadata(i)
        name_raw = md.Name()
        if not name_raw:
            continue
        if name_raw.decode("utf-8") == key:
            if found_buf_idx is not None:
                raise ValueError(f"{path_name}: duplicate metadata key {key!r}")
            found_buf_idx = int(md.Buffer())
    if found_buf_idx is None:
        return None
    if not (0 <= found_buf_idx < model.BuffersLength()):
        raise ValueError(
            f"{path_name}: metadata {key!r} buffer index {found_buf_idx} out of range "
            f"[0, {model.BuffersLength()})"
        )
    buf = model.Buffers(found_buf_idx)
    raw = buf.DataAsNumpy().tobytes() if buf.DataLength() > 0 else b""
    expected_bytes = int(np.prod(shape)) * 4
    if len(raw) != expected_bytes:
        raise ValueError(
            f"{path_name}: metadata {key!r} expected {expected_bytes} bytes for shape {shape}, "
            f"got {len(raw)}"
        )
    arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if not np.isfinite(arr).all():
        raise ValueError(f"{path_name}: metadata {key!r} contains non-finite values")
    return np.asarray(arr, dtype=np.float32)


def _validate_finite_dict(name: str, weights: dict[str, np.ndarray]) -> None:
    for key, arr in weights.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ValueError(f"{name}: non-finite value detected in extracted tensor {key!r}")


def _validate_qwen_layer_shapes(
    name: str,
    weights: dict[str, np.ndarray],
    *,
    has_final_head: bool,
) -> None:
    for layer_idx in range(QWEN_LAYERS_PER_SHARD):
        for norm_key in (f"l{layer_idx}.norm_in", f"l{layer_idx}.norm_post"):
            arr = weights[norm_key]
            if arr.shape != (QWEN_HIDDEN,):
                raise ValueError(f"{name}: {norm_key} expected ({QWEN_HIDDEN},), got {arr.shape}")
        expected_fc_shapes = {
            "q": (QWEN_HIDDEN, QWEN_HIDDEN),
            "k": (128, QWEN_HIDDEN),
            "v": (128, QWEN_HIDDEN),
            "o": (QWEN_HIDDEN, QWEN_HIDDEN),
            "gate": (4864, QWEN_HIDDEN),
            "up": (4864, QWEN_HIDDEN),
            "down": (QWEN_HIDDEN, 4864),
        }
        for fc_name, exp_shape in expected_fc_shapes.items():
            w_key = f"l{layer_idx}.{fc_name}.w"
            arr = weights[w_key]
            if arr.shape != exp_shape:
                raise ValueError(f"{name}: {w_key} expected {exp_shape}, got {arr.shape}")
            b_key = f"l{layer_idx}.{fc_name}.b"
            if b_key in weights and weights[b_key].shape != (exp_shape[0],):
                raise ValueError(
                    f"{name}: {b_key} expected ({exp_shape[0]},), got {weights[b_key].shape}"
                )
    if has_final_head:
        if weights["final.norm"].shape != (QWEN_HIDDEN,):
            raise ValueError(
                f"{name}: final.norm expected ({QWEN_HIDDEN},), got {weights['final.norm'].shape}"
            )
        if weights["final.w"].shape != (MING_WAVE_BINS, QWEN_HIDDEN):
            raise ValueError(
                f"{name}: final.w expected ({MING_WAVE_BINS}, {QWEN_HIDDEN}), got {weights['final.w'].shape}"
            )
        if weights["final.b"].shape != (MING_WAVE_BINS,):
            raise ValueError(
                f"{name}: final.b expected ({MING_WAVE_BINS},), got {weights['final.b'].shape}"
            )


def extract_qwen4l(
    path: Path,
    *,
    kind: str,
    has_final_head: bool = False,
) -> dict[str, np.ndarray]:
    """Extract a 4-layer Qwen2-0.5B shard (`dec`, `prefill`, or `wave`) by op order."""
    if kind not in ("dec", "prefill", "wave"):
        raise ValueError(f"Unsupported Qwen4L shard kind: {kind!r}")
    model, sg, opcodes, tfl = _load_tflite_subgraph(path)
    cmap = _get_const_map(model, sg, opcodes, tfl)

    fcs: list[tuple[np.ndarray, np.ndarray | None]] = []
    norms: list[np.ndarray] = []
    rope_cos: np.ndarray | None = None
    rope_sin: np.ndarray | None = None
    causal_mask: np.ndarray | None = None
    rot_mat: np.ndarray | None = None

    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        oname = opcodes[op.OpcodeIndex()]
        ins = [int(x) for x in op.InputsAsNumpy()]
        if oname == "FULLY_CONNECTED":
            if len(ins) < 2 or ins[1] not in cmap:
                raise ValueError(f"{path.name}: FULLY_CONNECTED op {i} missing constant weight")
            w = cmap[ins[1]]
            b = cmap[ins[2]] if len(ins) > 2 and ins[2] >= 0 and ins[2] in cmap else None
            if w.shape == (QWEN_HEAD_DIM, QWEN_HEAD_DIM):
                rot_mat = w
                continue
            fcs.append((w, b))
        elif oname == "MUL":
            for idx in ins:
                if idx not in cmap:
                    continue
                arr = cmap[idx]
                if arr.shape == (QWEN_HIDDEN,):
                    norms.append(arr)
                elif arr.ndim == 2 and arr.shape[1] == QWEN_HEAD_DIM:
                    if rope_cos is None:
                        rope_cos = arr
                    elif rope_sin is None:
                        rope_sin = arr
        elif oname == "ADD":
            for idx in ins:
                if idx in cmap and cmap[idx].ndim == 2 and cmap[idx].shape[0] in (
                    MING_PREFILL_WINDOW,
                    MING_WAVE_HOPS,
                ):
                    causal_mask = cmap[idx]

    expected_fcs = QWEN_LAYERS_PER_SHARD * QWEN_FCS_PER_LAYER + (1 if has_final_head else 0)
    expected_norms = QWEN_LAYERS_PER_SHARD * QWEN_NORMS_PER_LAYER + (1 if has_final_head else 0)
    if len(fcs) != expected_fcs:
        raise ValueError(f"{path.name}: got {len(fcs)} FCs != expected {expected_fcs}")
    if len(norms) != expected_norms:
        raise ValueError(f"{path.name}: got {len(norms)} norms != expected {expected_norms}")
    if rot_mat is None or rot_mat.shape != (QWEN_HEAD_DIM, QWEN_HEAD_DIM):
        raise ValueError(f"{path.name}: missing or invalid ({QWEN_HEAD_DIM},{QWEN_HEAD_DIM}) rot_mat")

    out: dict[str, np.ndarray] = {"rot_mat": rot_mat}
    if kind in ("prefill", "wave"):
        exp_seq = MING_PREFILL_WINDOW if kind == "prefill" else MING_WAVE_HOPS
        exp_mask_w = (
            MING_PREFILL_PREFIX + MING_PREFILL_WINDOW if kind == "prefill" else MING_WAVE_HOPS
        )
        if rope_cos is None or rope_cos.shape != (exp_seq, QWEN_HEAD_DIM):
            raise ValueError(f"{path.name}: missing or invalid rope_cos for {kind}")
        if rope_sin is None or rope_sin.shape != (exp_seq, QWEN_HEAD_DIM):
            raise ValueError(f"{path.name}: missing or invalid rope_sin for {kind}")
        if causal_mask is None or causal_mask.shape != (exp_seq, exp_mask_w):
            raise ValueError(
                f"{path.name}: missing or invalid causal_mask (expected {(exp_seq, exp_mask_w)})"
            )
        out["rope_cos"] = rope_cos
        out["rope_sin"] = rope_sin
        out["causal_mask"] = causal_mask

    for layer_idx in range(QWEN_LAYERS_PER_SHARD):
        out[f"l{layer_idx}.norm_in"] = norms[2 * layer_idx]
        out[f"l{layer_idx}.norm_post"] = norms[2 * layer_idx + 1]
        base = QWEN_FCS_PER_LAYER * layer_idx
        for offset, fc_name in enumerate(("q", "k", "v", "o", "gate", "up", "down")):
            w, b = fcs[base + offset]
            out[f"l{layer_idx}.{fc_name}.w"] = w
            if b is not None:
                out[f"l{layer_idx}.{fc_name}.b"] = b

    if has_final_head:
        out["final.norm"] = norms[-1]
        fw, fb = fcs[-1]
        if fb is None:
            raise ValueError(f"{path.name}: final STFT head missing bias tensor")
        out["final.w"] = fw
        out["final.b"] = fb

    _validate_qwen_layer_shapes(path.name, out, has_final_head=has_final_head)
    _validate_finite_dict(path.name, out)
    return out


def extract_dit_or_fb(path: Path, *, is_dit: bool) -> dict[str, np.ndarray]:
    """Extract 8-layer Ming DiT or Feedback Transformer weights by op order."""
    model, sg, opcodes, tfl = _load_tflite_subgraph(path)
    cmap = _get_const_map(model, sg, opcodes, tfl)

    fcs: list[tuple[np.ndarray, np.ndarray | None]] = []
    norms: list[np.ndarray] = []
    rot_mat: np.ndarray | None = None
    rope_cos: np.ndarray | None = None
    rope_sin: np.ndarray | None = None
    extra: dict[str, np.ndarray] = {}
    skipped_time_lut_fc = False

    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        oname = opcodes[op.OpcodeIndex()]
        ins = [int(x) for x in op.InputsAsNumpy()]
        if oname == "CONCATENATION" and is_dit and "uncond_c" not in extra:
            for idx in ins:
                if idx in cmap and cmap[idx].shape == (1, 1, QWEN_HIDDEN):
                    extra["uncond_c"] = cmap[idx]
        if oname == "CONCATENATION" and (not is_dit) and "cls_tok" not in extra:
            for idx in ins:
                if idx in cmap and cmap[idx].shape == (1, 1, DIT_FB_HIDDEN):
                    extra["cls_tok"] = cmap[idx]
        if oname == "FULLY_CONNECTED":
            if len(ins) < 2 or ins[1] not in cmap:
                raise ValueError(f"{path.name}: FULLY_CONNECTED op {i} missing constant weight")
            w = cmap[ins[1]]
            b = cmap[ins[2]] if len(ins) > 2 and ins[2] >= 0 and ins[2] in cmap else None
            if w.shape == (QWEN_HEAD_DIM, QWEN_HEAD_DIM):
                rot_mat = w
                continue
            if is_dit and w.shape == (MING_DIT_TIME_EMBED_DIM, MING_DIT_TIME_LUT_STEPS):
                if skipped_time_lut_fc:
                    raise ValueError(
                        f"{path.name}: duplicate folded time-LUT FULLY_CONNECTED op {i}"
                    )
                w_name_raw = sg.Tensors(ins[1]).Name()
                wname = w_name_raw.decode("utf-8", errors="strict") if w_name_raw else ""
                if wname != "time_table":
                    raise ValueError(
                        f"{path.name}: unexpected (256, 80) FULLY_CONNECTED tensor {wname!r} at op {i}"
                    )
                if not (
                    b is not None
                    and b.shape == (MING_DIT_TIME_EMBED_DIM,)
                    and np.all(b == 0.0)
                ):
                    raise ValueError(
                        f"{path.name}: invalid bias on folded time-LUT FULLY_CONNECTED op {i}"
                    )
                skipped_time_lut_fc = True
                continue
            fcs.append((w, b))
        elif oname == "MUL":
            for idx in ins:
                if idx not in cmap:
                    continue
                arr = cmap[idx]
                if arr.shape == (DIT_FB_HIDDEN,):
                    norms.append(arr)
                elif arr.shape == (1, 128) and is_dit and "time_freqs" not in extra:
                    extra["time_freqs"] = arr
                elif arr.ndim == 4 and arr.shape[3] == QWEN_HEAD_DIM:
                    if rope_cos is None:
                        rope_cos = arr
                    elif rope_sin is None:
                        rope_sin = arr

    if is_dit and skipped_time_lut_fc:
        if "time_freqs" in extra:
            raise ValueError(
                f"{path.name}: DiT graph unexpectedly contains both folded time_table FC "
                "and time_freqs MUL constant"
            )
        meta_freqs = _read_model_metadata_f32(
            model,
            MING_DIT_TIME_FREQS_METADATA_KEY,
            (1, 128),
            path.name,
        )
        if meta_freqs is None:
            raise ValueError(
                f"{path.name}: folded time_table FC requires metadata "
                f"{MING_DIT_TIME_FREQS_METADATA_KEY!r}"
            )
        extra["time_freqs"] = meta_freqs

    prefix_cnt = DIT_PREFIX_FCS if is_dit else FB_PREFIX_FCS
    expected_fcs = prefix_cnt + DIT_FB_LAYERS * DIT_FB_FCS_PER_LAYER + 1
    expected_norms = DIT_FB_LAYERS * DIT_FB_NORMS_PER_LAYER + 1
    if len(fcs) != expected_fcs:
        raise ValueError(f"{path.name}: got {len(fcs)} FCs != expected {expected_fcs}")
    if len(norms) != expected_norms:
        raise ValueError(f"{path.name}: got {len(norms)} norms != expected {expected_norms}")
    if rot_mat is None or rot_mat.shape != (QWEN_HEAD_DIM, QWEN_HEAD_DIM):
        raise ValueError(f"{path.name}: missing or invalid rot_mat")
    exp_seq = 3 if is_dit else 2
    if rope_cos is None or rope_cos.ndim != 4 or rope_cos.shape[-2:] != (exp_seq, QWEN_HEAD_DIM):
        raise ValueError(f"{path.name}: missing or invalid rope_cos")
    if rope_sin is None or rope_sin.ndim != 4 or rope_sin.shape[-2:] != (exp_seq, QWEN_HEAD_DIM):
        raise ValueError(f"{path.name}: missing or invalid rope_sin")
    if is_dit and ("uncond_c" not in extra or "time_freqs" not in extra):
        raise ValueError(f"{path.name}: DiT missing required uncond_c or time_freqs constant")
    if (not is_dit) and "cls_tok" not in extra:
        raise ValueError(f"{path.name}: Feedback missing required cls_tok constant")

    out: dict[str, np.ndarray] = {
        "rot_mat": rot_mat,
        "rope_cos": rope_cos,
        "rope_sin": rope_sin,
        **extra,
    }
    if is_dit:
        prefix_names = ("time0", "time2", "x_emb", "prev_emb", "c_emb")
    else:
        prefix_names = ("x_emb",)
    for idx, pname in enumerate(prefix_names):
        w, b = fcs[idx]
        if b is None:
            raise ValueError(f"{path.name}: {pname} missing bias tensor")
        out[f"{pname}.w"] = w
        out[f"{pname}.b"] = b

    for layer_idx in range(DIT_FB_LAYERS):
        out[f"l{layer_idx}.norm1"] = norms[2 * layer_idx]
        out[f"l{layer_idx}.norm2"] = norms[2 * layer_idx + 1]
        base = prefix_cnt + DIT_FB_FCS_PER_LAYER * layer_idx
        for offset, fc_name in enumerate(("q", "k", "v", "o", "fc1", "fc2")):
            w, b = fcs[base + offset]
            if b is None:
                raise ValueError(f"{path.name}: l{layer_idx}.{fc_name} missing bias tensor")
            out[f"l{layer_idx}.{fc_name}.w"] = w
            out[f"l{layer_idx}.{fc_name}.b"] = b

    out["final.norm"] = norms[-1]
    fw, fb = fcs[-1]
    if fb is None:
        raise ValueError(f"{path.name}: final projection missing bias tensor")
    out["final.w"] = fw
    out["final.b"] = fb

    _validate_finite_dict(path.name, out)
    return out


def verify_lm_shard_weight_parity(
    shard_idx: int,
    dec_weights: dict[str, np.ndarray],
    prefill_weights: dict[str, np.ndarray],
    *,
    rtol: float = WEIGHT_MATCH_RTOL,
    atol: float = WEIGHT_MATCH_ATOL,
) -> None:
    """Verify `dec{i}` and `prefill{i}` share identical 4-layer weights for safe MultiFn packing."""
    dec_keys = {k for k in dec_weights if k == "rot_mat" or k.startswith("l")}
    pf_keys = {k for k in prefill_weights if k == "rot_mat" or k.startswith("l")}
    if dec_keys != pf_keys:
        missing_in_pf = sorted(dec_keys - pf_keys)
        extra_in_pf = sorted(pf_keys - dec_keys)
        raise ValueError(
            f"LM shard {shard_idx}: weight key mismatch between dec{shard_idx} and prefill{shard_idx} "
            f"(missing_in_prefill={missing_in_pf}, extra_in_prefill={extra_in_pf})"
        )
    for key in sorted(dec_keys):
        a = dec_weights[key]
        b = prefill_weights[key]
        if a.shape != b.shape:
            raise ValueError(
                f"LM shard {shard_idx}: tensor {key!r} shape mismatch dec={a.shape} vs prefill={b.shape}"
            )
        if not np.allclose(a, b, rtol=rtol, atol=atol):
            max_abs = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            raise ValueError(
                f"LM shard {shard_idx}: tensor {key!r} value mismatch between dec{shard_idx} and "
                f"prefill{shard_idx} (max_abs={max_abs:.3e})"
            )


def _atomic_save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npz", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def extract_all_weights(litert_dir: Path, out_dir: Path) -> dict[str, Path]:
    """Extract all 20 canonical Ming LiteRT subgraphs to `.npz` files under `out_dir`."""
    if out_dir.is_symlink():
        raise ValueError(f"out_dir must not be a symlink: {out_dir}")
    litert_resolved = litert_dir.resolve()
    out_resolved = out_dir.resolve()
    if litert_resolved == out_resolved or litert_resolved in out_resolved.parents or out_resolved in litert_resolved.parents:
        raise ValueError(
            f"out_dir ({out_resolved}) overlaps litert_dir ({litert_resolved}); refusing to mix input and output"
        )
    out_resolved.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}

    for i in range(MING_LM_SHARDS):
        dec_path = _find_tflite_file(litert_dir, f"ming.dec{i}.tflite")
        pf_path = _find_tflite_file(litert_dir, f"ming.prefill{i}.tflite")
        dec_w = extract_qwen4l(dec_path, kind="dec", has_final_head=False)
        pf_w = extract_qwen4l(pf_path, kind="prefill", has_final_head=False)
        verify_lm_shard_weight_parity(i, dec_w, pf_w)
        dec_out = out_resolved / f"dec{i}.npz"
        pf_out = out_resolved / f"prefill{i}.npz"
        _atomic_save_npz(dec_out, dec_w)
        _atomic_save_npz(pf_out, pf_w)
        outputs[f"dec{i}"] = dec_out
        outputs[f"prefill{i}"] = pf_out

    dit_path = _find_tflite_file(litert_dir, "ming.dit.tflite")
    dit_w = extract_dit_or_fb(dit_path, is_dit=True)
    dit_out = out_resolved / "dit.npz"
    _atomic_save_npz(dit_out, dit_w)
    outputs["dit"] = dit_out

    fb_path = _find_tflite_file(litert_dir, "ming.feedback.tflite")
    fb_w = extract_dit_or_fb(fb_path, is_dit=False)
    fb_out = out_resolved / "feedback.npz"
    _atomic_save_npz(fb_out, fb_w)
    outputs["feedback"] = fb_out

    for i in range(MING_WAVE_SHARDS):
        has_head = i == (MING_WAVE_SHARDS - 1)
        wave_path = _find_tflite_file(litert_dir, f"ming.wave{i}.tflite")
        wave_w = extract_qwen4l(wave_path, kind="wave", has_final_head=has_head)
        wave_out = out_resolved / f"wave{i}.npz"
        _atomic_save_npz(wave_out, wave_w)
        outputs[f"wave{i}"] = wave_out

    return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--litert-dir",
        type=Path,
        required=True,
        help="Directory containing all 20 official ming.*.tflite files",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for extracted dec0..5, prefill0..5, dit, feedback, wave0..5 .npz files",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    outputs = extract_all_weights(args.litert_dir, args.out_dir)
    print(f"Extracted {len(outputs)} Ming weight archives to {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
