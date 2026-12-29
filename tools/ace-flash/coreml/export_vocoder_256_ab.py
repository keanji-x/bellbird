#!/usr/bin/env python3
"""Pure-FP16 two-shard exporter for 8GB-safe Apple Silicon ANE `vocoder_256_a` + `vocoder_256_b`.

Splits the ACE Music 256-frame STFT vocoder across the exact boundary after `block.2`:
  - `vocoder_256_a.mlmodelc`: `bottleneck` + `block.0..2` (`[256, 128] FP16 -> [2, 512, 1024, 32] FP16`, ~329.4 MiB)
  - `vocoder_256_b.mlmodelc`: `block.3..7` + `output` strip (`[1, 512, T, 32] FP16 -> [1, 2, T, 2048] FP16`, ~32.85 MiB)

Enforces pure 4D tensors throughout (ZERO `F.pixel_shuffle` / `depth_to_space` Bug #9 and ZERO
5D `tile` / `repeat_interleave` activations). All `torch` / `coremltools` imports are strictly
lazy so Linux CI imports and tests pure-Python helpers directly.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for _p in (str(REPO_ROOT / "tools" / "ace-flash"), str(REPO_ROOT / "tools" / "ace-flash" / "npu")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from coreml.manifest_gen import (  # noqa: E402
    DEFAULT_VOCODER_STRIP_HALO,
    DEFAULT_VOCODER_STRIP_STEPS,
    MIN_VOCODER_STRIP_HALO,
    VOCODER_TOTAL_STEPS_256,
    build_vocoder_strip_plan,
)
from coreml.quant_rules import (  # noqa: E402
    MAX_WEIGHT_BYTES_PER_SHARD,
    VOCODER_FRONT_MAX_WEIGHT_BYTES,
    validate_mil_program,
)
from pack_decoder_vk import (  # noqa: E402
    BLOCK_SPECS,
    EXPECTED_SHAPES,
    REQUIRED_NAMES,
)

VOCODER_LATENT_FRAMES_256 = 256
VOCODER_LATENT_DIM = 128
VOCODER_FEAT_CHANNELS = 512
VOCODER_FEAT_FREQ = 32
VOCODER_STFT_BINS = 2048

MAX_LEGACY_VOCODER_MIL_BYTES = 16 * 1024 * 1024  # 16 MiB
COREML_BLOB_HEADER_BYTES = 64

# Explicit MIL variable name -> canonical `pack_decoder_vk.py` name mapping (never mangles `inverse_beta`).
_MIL_BASE_NAME_TO_CANONICAL: dict[str, str] = {
    "bn_sc_weight": "bottleneck.shortcut.weight",
    "bn_sc_bias": "bottleneck.shortcut.bias",
    "bn_c1_weight": "bottleneck.conv1.weight",
    "bn_c1_bias": "bottleneck.conv1.bias",
    "bn_c2_weight": "bottleneck.conv2.weight",
    "bn_c2_bias": "bottleneck.conv2.bias",
    "bn_a1": "bottleneck.act.alpha",
    "bn_ib1": "bottleneck.act.inverse_beta",
    "bn_a2": "bottleneck.act2.alpha",
    "bn_ib2": "bottleneck.act2.inverse_beta",
    "out_conv_weight": "output.weight",
    "out_conv_bias": "output.bias",
}
for _i in range(len(BLOCK_SPECS)):
    _MIL_BASE_NAME_TO_CANONICAL.update(
        {
            f"blocks_{_i}_shortcut_weight": f"block.{_i}.shortcut.weight",
            f"blocks_{_i}_conv1_weight": f"block.{_i}.conv1.weight",
            f"blocks_{_i}_conv1_bias": f"block.{_i}.conv1.bias",
            f"blocks_{_i}_upsample_weight": f"block.{_i}.upsample.weight",
            f"blocks_{_i}_alpha": f"block.{_i}.alpha",
            f"blocks_{_i}_inv_beta": f"block.{_i}.inverse_beta",
            f"blocks_{_i}_bias": f"block.{_i}.bias",
        }
    )

_MIL_NAME_TO_CANONICAL: dict[str, str] = {name: name for name in REQUIRED_NAMES}
for _base, _canon in _MIL_BASE_NAME_TO_CANONICAL.items():
    _MIL_NAME_TO_CANONICAL[_base] = _canon
    _MIL_NAME_TO_CANONICAL[f"{_base}_to_fp16"] = _canon

_MIL_CONST_BLOB_RE = re.compile(
    r"tensor<\s*(fp16|fp32)\s*,\s*\[([^\]]*)\]\s*>\s+([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*const\s*\(\s*\)\s*"
    r"\[[^\]]*val\s*=\s*tensor<\s*(?:fp16|fp32)\s*,\s*\[[^\]]*\]\s*>\s*\(\s*"
    r"BLOBFILE\s*\(\s*path\s*=\s*string\(\s*\"([^\"]+)\"\s*\)\s*,\s*"
    r"offset\s*=\s*uint64\(\s*(\d+)\s*\)\s*\)\s*\)",
    re.MULTILINE,
)

_MIL_CONST_INLINE_RE = re.compile(
    r"tensor<\s*(fp16|fp32)\s*,\s*\[([^\]]*)\]\s*>\s+([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*const\s*\(\s*\)\s*"
    r"\[[^\]]*val\s*=\s*tensor<\s*(?:fp16|fp32)\s*,\s*\[[^\]]*\]\s*>\s*\(\s*(?=\[)",
    re.MULTILINE,
)


def _canonicalize_weight_dict(raw: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    missing = [k for k in REQUIRED_NAMES if k not in raw]
    if missing:
        raise ValueError(f"Missing {len(missing)} required vocoder weight(s): {missing[:8]}")
    out: dict[str, np.ndarray] = {}
    for k in REQUIRED_NAMES:
        arr = np.asarray(raw[k], dtype=np.float32)
        exp = EXPECTED_SHAPES[k]
        if arr.shape != exp:
            raise ValueError(f"Vocoder weight {k!r}: expected exact shape {exp}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Vocoder weight {k!r} contains non-finite values")
        out[k] = arr
    return out


def _coerce_extracted_shape(key: str, arr: np.ndarray) -> np.ndarray:
    """Allow singleton broadcast wrapper dims ONLY for 1D vectors; require exact shape for 2D/4D."""
    exp = EXPECTED_SHAPES[key]
    if arr.shape == exp:
        return arr
    if len(exp) == 1 and arr.ndim <= 4 and arr.size == exp[0]:
        non_unit = [d for d in arr.shape if d != 1]
        if len(non_unit) == 1 and non_unit[0] == exp[0]:
            return arr.reshape(exp)
    raise ValueError(
        f"Vocoder weight {key!r}: extracted shape {arr.shape} does not match expected {exp}"
    )


def load_weights_from_npz(npz_path: Path) -> dict[str, np.ndarray]:
    """Load and validate all 68 canonical ACE decoder weights from an `.npz` archive."""
    if npz_path.is_symlink() or not npz_path.is_file():
        raise FileNotFoundError(f"Invalid weights npz path: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        raw = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    return _canonicalize_weight_dict(raw)


def _parse_shape(shape_str: str) -> tuple[int, ...]:
    s = shape_str.strip()
    if not s:
        return ()
    return tuple(int(tok.strip()) for tok in s.split(",") if tok.strip())


def _normalize_mil_var_name(name: str) -> str | None:
    """Explicitly map a MIL variable name to its canonical `pack_decoder_vk` key (or `None`)."""
    return _MIL_NAME_TO_CANONICAL.get(name)


def _resolve_confined_blob_path(mlc_dir: Path, mlc_resolved: Path, raw_path: str) -> Path:
    """Resolve `@model_path/<rel>` strictly inside `mlc_dir`, rejecting symlinks/traversal/abs paths."""
    prefix = "@model_path/"
    if not raw_path.startswith(prefix):
        raise ValueError(f"BLOBFILE path must start with {prefix!r}, got {raw_path!r}")
    rel_str = raw_path[len(prefix) :]
    if (
        not rel_str
        or rel_str.startswith("/")
        or "\\" in rel_str
        or "\x00" in rel_str
    ):
        raise ValueError(f"Unsafe BLOBFILE relative path: {raw_path!r}")
    parts = rel_str.split("/")
    for part in parts:
        if not part or part in (".", ".."):
            raise ValueError(f"Traversal or empty segment in BLOBFILE path: {raw_path!r}")

    cur = mlc_dir
    for part in parts:
        cur = cur / part
        try:
            st = cur.lstat()
        except OSError as exc:
            raise FileNotFoundError(f"Missing BLOBFILE target {raw_path!r}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Symlink rejected in BLOBFILE path: {raw_path!r}")

    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"BLOBFILE target must be a regular file: {raw_path!r}")
    resolved = cur.resolve()
    try:
        resolved.relative_to(mlc_resolved)
    except ValueError as exc:
        raise ValueError(f"BLOBFILE target escapes {mlc_dir}: {raw_path!r}") from exc
    return resolved


def _extract_balanced_brackets(text: str, start: int) -> tuple[str, int]:
    """Return `(literal_with_brackets, end_idx)` for a balanced `[...]` literal starting at `start`."""
    if start >= len(text) or text[start] != "[":
        raise ValueError("Expected `[` at start of inline MIL tensor literal")
    depth = 0
    max_depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "[":
            depth += 1
            if depth > max_depth:
                max_depth = depth
            if max_depth > 4:
                raise ValueError(f"Inline MIL tensor literal nesting depth {max_depth} exceeds 4D")
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1], idx + 1
    raise ValueError("Unclosed `[` in inline MIL tensor literal")


def _parse_inline_nested_floats(literal: str) -> list[float]:
    """Parse a 1D..4D nested MIL numeric array literal (e.g. `[[[[0x1.8d8p-3, ...]]]]`)."""
    vals: list[float] = []
    depth = 0
    tok_chars: list[str] = []
    expect_item = True

    def _flush_token() -> None:
        nonlocal expect_item
        raw = "".join(tok_chars).strip()
        tok_chars.clear()
        if not raw:
            return
        if not expect_item:
            raise ValueError(f"Malformed inline MIL tensor literal near {raw!r}")
        vals.append(_parse_inline_float_token(raw))
        expect_item = False

    for ch in literal:
        if ch == "[":
            if tok_chars and "".join(tok_chars).strip():
                raise ValueError(f"Unexpected token before `[` in inline MIL literal: {literal!r}")
            tok_chars.clear()
            if not expect_item:
                raise ValueError(f"Missing comma before `[` in inline MIL literal: {literal!r}")
            depth += 1
            if depth > 4:
                raise ValueError(f"Inline MIL tensor literal nesting depth {depth} exceeds 4D")
            expect_item = True
        elif ch == "]":
            _flush_token()
            if depth <= 0 or expect_item:
                raise ValueError(f"Malformed `]` or empty/trailing-comma group in inline MIL literal: {literal!r}")
            depth -= 1
            expect_item = False
        elif ch == ",":
            _flush_token()
            if depth <= 0 or expect_item:
                raise ValueError(f"Malformed `,` in inline MIL literal: {literal!r}")
            expect_item = True
        elif ch.isspace():
            if tok_chars:
                tok_chars.append(ch)
        else:
            if depth <= 0:
                raise ValueError(f"Unexpected character {ch!r} outside brackets in inline MIL literal")
            tok_chars.append(ch)

    if depth != 0 or tok_chars:
        raise ValueError(f"Unbalanced inline MIL tensor literal: {literal!r}")
    if not vals:
        raise ValueError("Empty inline MIL tensor literal")
    return vals


def _parse_inline_float_token(tok: str) -> float:
    """Parse CoreML MIL inline float tokens including C99 hex floats (e.g. `0x1.098p-7`, `-0x1.fp+1`)."""
    t = tok.strip()
    if not t:
        raise ValueError("Empty inline float token in model.mil")
    low = t.lower()
    if "0x" in low:
        return float.fromhex(t)
    return float(t)


def extract_weights_from_mlmodelc(mlc_dir: Path) -> dict[str, np.ndarray]:
    """Losslessly extract all 68 decoder weights from a legacy `vocoder_256.mlmodelc` directory.

    Confines all reads inside `mlc_dir` (rejecting symlinks, absolute paths, and `..` traversal),
    bounds `model.mil` (`<= 16 MiB`) and blob slice ranges, supports C99 hex-float inline constants
    via `float.fromhex`, rejects duplicate normalized keys, and validates exact shapes.
    """
    if mlc_dir.is_symlink() or not mlc_dir.is_dir():
        raise FileNotFoundError(f"Invalid legacy vocoder .mlmodelc directory: {mlc_dir}")
    mlc_resolved = mlc_dir.resolve()
    mil_path = mlc_dir / "model.mil"
    if mil_path.is_symlink() or not mil_path.is_file():
        raise FileNotFoundError(f"Missing or symlinked model.mil in {mlc_dir}")
    mil_size = mil_path.stat().st_size
    if mil_size == 0 or mil_size > MAX_LEGACY_VOCODER_MIL_BYTES:
        raise ValueError(
            f"model.mil size {mil_size} out of bounds (1..={MAX_LEGACY_VOCODER_MIL_BYTES}): {mil_path}"
        )

    mil_text = mil_path.read_text(encoding="utf-8")
    raw_extracted: dict[str, np.ndarray] = {}
    blob_handles: dict[Path, tuple[Any, int]] = {}

    def _store(key: str, var_name: str, arr_f32: np.ndarray) -> None:
        if key in raw_extracted:
            raise ValueError(f"Duplicate vocoder weight for {key!r} (from MIL var {var_name!r})")
        raw_extracted[key] = _coerce_extracted_shape(key, arr_f32)

    try:
        for match in _MIL_CONST_BLOB_RE.finditer(mil_text):
            dtype_s, shape_s, var_name, raw_blob_path, off_s = match.groups()
            key = _normalize_mil_var_name(var_name)
            if key is None:
                continue
            shape = _parse_shape(shape_s)
            exp = EXPECTED_SHAPES[key]
            # Validate shape against canonical spec BEFORE reading any bytes from disk.
            if shape != exp:
                if not (
                    len(exp) == 1
                    and len(shape) <= 4
                    and int(np.prod(shape)) == exp[0]
                    and len([d for d in shape if d != 1]) == 1
                ):
                    raise ValueError(
                        f"Vocoder weight {key!r}: BLOBFILE shape {shape} does not match expected {exp}"
                    )
            offset = int(off_s)
            if offset < 0:
                raise ValueError(f"Negative BLOBFILE offset for {var_name!r}: {offset}")
            bp = _resolve_confined_blob_path(mlc_dir, mlc_resolved, raw_blob_path)
            if bp not in blob_handles:
                fh = bp.open("rb")
                file_size = os.fstat(fh.fileno()).st_size
                blob_handles[bp] = (fh, file_size)
            fh, file_size = blob_handles[bp]
            np_dt = np.float16 if dtype_s == "fp16" else np.float32
            count = int(np.prod(shape)) if shape else 1
            if count <= 0:
                raise ValueError(f"Invalid empty shape {shape} for {var_name!r}")
            nbytes = count * np.dtype(np_dt).itemsize
            data_start = offset + COREML_BLOB_HEADER_BYTES
            data_end = data_start + nbytes
            if data_start > file_size or data_end > file_size:
                raise ValueError(
                    f"Blob slice out of bounds for {var_name!r}: [{data_start}:{data_end}] > {file_size}"
                )
            fh.seek(data_start)
            chunk = fh.read(nbytes)
            if len(chunk) != nbytes:
                raise ValueError(
                    f"Short blob read for {var_name!r}: got {len(chunk)} bytes, expected {nbytes}"
                )
            arr = np.frombuffer(chunk, dtype=np_dt).copy().reshape(shape)
            _store(key, var_name, arr.astype(np.float32))
    finally:
        for fh, _ in blob_handles.values():
            fh.close()

    for match in _MIL_CONST_INLINE_RE.finditer(mil_text):
        dtype_s, shape_s, var_name = match.groups()
        key = _normalize_mil_var_name(var_name)
        if key is None:
            continue
        shape = _parse_shape(shape_s)
        count = int(np.prod(shape)) if shape else 1
        if count <= 0:
            raise ValueError(f"Invalid empty shape {shape} for {var_name!r}")
        literal, lit_end = _extract_balanced_brackets(mil_text, match.end())
        rest = mil_text[lit_end:].lstrip()
        if not rest.startswith(")"):
            raise ValueError(f"Malformed inline MIL constant closing parenthesis for {var_name!r}")
        vals = _parse_inline_nested_floats(literal)
        if len(vals) != count:
            raise ValueError(
                f"Inline MIL constant {var_name!r}: element count {len(vals)} != expected {count} for shape {shape}"
            )
        np_dt = np.float16 if dtype_s == "fp16" else np.float32
        arr_f32 = np.asarray(vals, dtype=np_dt).astype(np.float32).reshape(shape)
        _store(key, var_name, arr_f32)

    return _canonicalize_weight_dict(raw_extracted)


def _compute_fp16_weight_bytes(mod: Any, mil_prog: Any) -> int:
    """Compute actual serialized FP16 weight bytes before saving/compiling."""
    mil_bytes = 0
    functions = getattr(mil_prog, "functions", None)
    if isinstance(functions, Mapping):
        for fn in functions.values():
            for op in getattr(fn, "operations", ()) or ():
                if str(getattr(op, "op_type", "")).lower() != "const":
                    continue
                attrs = getattr(op, "attrs", None) or {}
                val_var = attrs.get("val") if isinstance(attrs, Mapping) else None
                val = getattr(val_var, "val", None)
                if isinstance(val, np.ndarray):
                    mil_bytes += int(val.nbytes)
    if mil_bytes > 0:
        return mil_bytes
    return sum(int(t.numel()) * 2 for t in mod.state_dict().values())


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _publish_two_shards(stage_a: Path, stage_b: Path, dst_a: Path, dst_b: Path) -> None:
    """Publish both compiled shards into `out_dir`, restoring backups if the second replace fails."""
    pairs = [(stage_a, dst_a), (stage_b, dst_b)]
    backups: list[tuple[Path, Path]] = []
    replaced: list[tuple[Path, Path | None]] = []
    try:
        for _src, dst in pairs:
            if dst.exists() or dst.is_symlink():
                bak = Path(tempfile.mkdtemp(prefix=f".{dst.name}.bak-", dir=dst.parent))
                bak.rmdir()
                os.replace(dst, bak)
                backups.append((dst, bak))
        bak_map = dict(backups)
        for src, dst in pairs:
            os.replace(src, dst)
            replaced.append((dst, bak_map.get(dst)))
    except BaseException:
        for dst, bak in reversed(replaced):
            if dst.exists() or dst.is_symlink():
                if dst.is_dir() and not dst.is_symlink():
                    shutil.rmtree(dst, ignore_errors=True)
                else:
                    dst.unlink(missing_ok=True)
            if bak is not None and bak.exists():
                os.replace(bak, dst)
        for dst, bak in backups:
            if bak.exists() and not dst.exists():
                os.replace(bak, dst)
        raise
    for _dst, bak in backups:
        if bak.exists():
            shutil.rmtree(bak, ignore_errors=True)


def export_vocoder_256_ab(
    weights: Mapping[str, np.ndarray],
    out_dir: Path,
    *,
    strip_steps: int = DEFAULT_VOCODER_STRIP_STEPS,
    strip_halo: int = DEFAULT_VOCODER_STRIP_HALO,
    compile_bin: Path | None = None,
    work_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Trace, MIL-lint (Bug #9 + 5D ban + weight budget), stage, and compile pure-FP16 `vocoder_256_a/b`."""
    import coremltools as ct
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from coreml.ane_layers import compile_mlpackage

    canon = _canonicalize_weight_dict(weights)
    _ = build_vocoder_strip_plan(
        strip_steps=strip_steps, strip_halo=strip_halo, total_steps=VOCODER_TOTAL_STEPS_256
    )

    class _SnakeLinear(nn.Module):
        """Bottleneck Snake activation over `[N, C]` (broadcast shape `[1, C]`)."""

        def __init__(self, alpha: np.ndarray, inv_beta: np.ndarray) -> None:
            super().__init__()
            self.register_buffer("alpha", torch.from_numpy(alpha).view(1, -1))
            self.register_buffer("inv_beta", torch.from_numpy(inv_beta).view(1, -1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = torch.sin(x * self.alpha)
            return x + (s * s) * self.inv_beta

    class _SnakeFreq4D(nn.Module):
        """Block Snake activation over `[B, C, H, F]` (broadcast along width axis `[1, 1, 1, F]`)."""

        def __init__(self, alpha: np.ndarray, inv_beta: np.ndarray) -> None:
            super().__init__()
            self.register_buffer("alpha", torch.from_numpy(alpha).view(1, 1, 1, -1))
            self.register_buffer("inv_beta", torch.from_numpy(inv_beta).view(1, 1, 1, -1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = torch.sin(x * self.alpha)
            return x + (s * s) * self.inv_beta

    class _VocBlockPure4D(nn.Module):
        """Pure-4D residual upsampling block: zero `depth_to_space` / 5D ops."""

        def __init__(self, idx: int, batch_size: int, h_in: int, w_in: int) -> None:
            super().__init__()
            ci, co, st, sf, ukh, ukw, f_in = BLOCK_SPECS[idx]
            p = f"block.{idx}"
            self.batch_size = int(batch_size)
            self.co = int(co)
            self.st = int(st)
            self.sf = int(sf)
            self.h_in = int(h_in)
            self.w_in = int(w_in)
            self.h_out = int(h_in * st)
            self.w_out = int(w_in * sf)
            if w_in != f_in:
                raise ValueError(f"block.{idx}: w_in={w_in} != expected f_in={f_in}")

            # Block Snake parameters are frequency-sized `(F,)`, broadcast on width axis `[1, 1, 1, F]`.
            self.snake1 = _SnakeFreq4D(canon[f"{p}.alpha"], canon[f"{p}.inverse_beta"])
            self.snake2 = _SnakeFreq4D(canon[f"{p}.alpha"], canon[f"{p}.inverse_beta"])
            self.shortcut = nn.Conv2d(ci, co, kernel_size=1, bias=False)
            self.conv1 = nn.Conv2d(ci, co, kernel_size=3, padding=1, bias=True)
            self.upsample = nn.Conv2d(co, co * st * sf, kernel_size=(ukh, ukw), padding=0, bias=False)
            self.register_buffer("bias", torch.from_numpy(canon[f"{p}.bias"]).view(1, co, 1, 1))
            with torch.no_grad():
                self.shortcut.weight.copy_(torch.from_numpy(canon[f"{p}.shortcut.weight"]))
                self.conv1.weight.copy_(torch.from_numpy(canon[f"{p}.conv1.weight"]))
                self.conv1.bias.copy_(torch.from_numpy(canon[f"{p}.conv1.bias"]))
                self.upsample.weight.copy_(torch.from_numpy(canon[f"{p}.upsample.weight"]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            sc = self.shortcut(x)
            if self.st != 1 or self.sf != 1:
                sc = F.interpolate(sc, scale_factor=(self.st, self.sf), mode="nearest")
            h = self.conv1(self.snake1(x))
            h = self.snake2(h)
            up = self.upsample(F.pad(h, (1, 1, 1, 1)))
            if self.st == 1 and self.sf == 1:
                shuffled = up
            elif self.st == 1:
                b, co, sf, hi, w_up = self.batch_size, self.co, self.sf, self.h_in, self.w_in + 1
                hw = hi * w_up
                shuffled = (
                    up.reshape(b, co, sf, hw)
                    .permute(0, 1, 3, 2)
                    .reshape(b, co, hi, w_up * sf)
                )
                crop_l = sf // 2
                shuffled = shuffled[:, :, :, crop_l : crop_l + self.w_out]
            else:
                b, co, st, sf = self.batch_size, self.co, self.st, self.sf
                h_up, w_up = self.h_in + 1, self.w_in + 1
                w_out, h_out = self.w_out, self.h_out
                # Pure-4D two-step shuffle (freq first, then time) — avoids depth_to_space & 5D tensors.
                xw = (
                    up.reshape(b, co * st, sf, h_up * w_up)
                    .permute(0, 1, 3, 2)
                    .reshape(b, co * st, h_up, w_up * sf)
                )
                xw = xw[:, :, :, 1 : 1 + w_out]
                shuffled = (
                    xw.permute(0, 3, 1, 2)
                    .reshape(b, w_out * co, st, h_up)
                    .permute(0, 1, 3, 2)
                    .reshape(b, w_out, co, h_up * st)
                    .permute(0, 2, 3, 1)
                )
                shuffled = shuffled[:, :, 1 : 1 + h_out, :]
            return shuffled + sc + self.bias

    class _Vocoder256Front(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn_act1 = _SnakeLinear(canon["bottleneck.act.alpha"], canon["bottleneck.act.inverse_beta"])
            self.bn_act2 = _SnakeLinear(canon["bottleneck.act2.alpha"], canon["bottleneck.act2.inverse_beta"])
            self.bn_sc = nn.Linear(128, 8192, bias=True)
            self.bn_c1 = nn.Linear(128, 8192, bias=True)
            self.bn_c2 = nn.Linear(8192, 8192, bias=True)
            with torch.no_grad():
                self.bn_sc.weight.copy_(torch.from_numpy(canon["bottleneck.shortcut.weight"]))
                self.bn_sc.bias.copy_(torch.from_numpy(canon["bottleneck.shortcut.bias"]))
                self.bn_c1.weight.copy_(torch.from_numpy(canon["bottleneck.conv1.weight"]))
                self.bn_c1.bias.copy_(torch.from_numpy(canon["bottleneck.conv1.bias"]))
                self.bn_c2.weight.copy_(torch.from_numpy(canon["bottleneck.conv2.weight"]))
                self.bn_c2.bias.copy_(torch.from_numpy(canon["bottleneck.conv2.bias"]))
            self.b0 = _VocBlockPure4D(0, 1, VOCODER_LATENT_FRAMES_256, 8)
            self.b1 = _VocBlockPure4D(1, 2, VOCODER_LATENT_FRAMES_256, 8)
            self.b2 = _VocBlockPure4D(2, 2, VOCODER_LATENT_FRAMES_256 * 2, 16)

        def forward(self, latents: torch.Tensor) -> torch.Tensor:
            # latents: [256, 128] FP16
            sc = self.bn_sc(latents)
            h = self.bn_c1(self.bn_act1(latents))
            bn = self.bn_c2(self.bn_act2(h)) + sc
            # [256, 8192] -> [1, 1024, 256, 8]
            f0 = bn.transpose(0, 1).reshape(1, 1024, 8, VOCODER_LATENT_FRAMES_256).permute(0, 1, 3, 2)
            y0 = self.b0(f0)  # [1, 2048, 256, 8]
            stereo = y0.reshape(2, 1024, VOCODER_LATENT_FRAMES_256, 8)
            return self.b2(self.b1(stereo))  # [2, 512, 1024, 32]

    class _Vocoder256TailStrip(nn.Module):
        def __init__(self, t_steps: int) -> None:
            super().__init__()
            self.b3 = _VocBlockPure4D(3, 1, t_steps, 32)
            self.b4 = _VocBlockPure4D(4, 1, t_steps, 64)
            self.b5 = _VocBlockPure4D(5, 1, t_steps, 128)
            self.b6 = _VocBlockPure4D(6, 1, t_steps, 512)
            self.b7 = _VocBlockPure4D(7, 1, t_steps, 1024)
            self.out_conv = nn.Conv2d(128, 2, kernel_size=7, padding=3, bias=True)
            with torch.no_grad():
                self.out_conv.weight.copy_(torch.from_numpy(canon["output.weight"]))
                self.out_conv.bias.copy_(torch.from_numpy(canon["output.bias"]))

        def forward(self, feat: torch.Tensor) -> torch.Tensor:
            h = self.b7(self.b6(self.b5(self.b4(self.b3(feat)))))
            return self.out_conv(h)

    out_resolved = out_dir.resolve()
    out_resolved.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".voc256_ab.staging-{os.getpid()}-", dir=out_resolved.parent)
    )
    own_work = work_dir is None
    eff_work = (
        Path(tempfile.mkdtemp(prefix=f".voc256_ab.pkgs-{os.getpid()}-", dir=out_resolved.parent))
        if own_work
        else work_dir.resolve()
    )
    eff_work.mkdir(parents=True, exist_ok=True)
    try:
        front_mod = _Vocoder256Front().eval()
        tail_mod = _Vocoder256TailStrip(strip_steps).eval()

        specs = [
            (
                "vocoder_256_a",
                front_mod,
                (torch.randn(VOCODER_LATENT_FRAMES_256, VOCODER_LATENT_DIM),),
                [ct.TensorType("latents", (VOCODER_LATENT_FRAMES_256, VOCODER_LATENT_DIM), np.float16)],
                [ct.TensorType("feat", dtype=np.float16)],
                VOCODER_FRONT_MAX_WEIGHT_BYTES,
            ),
            (
                "vocoder_256_b",
                tail_mod,
                (torch.randn(1, VOCODER_FEAT_CHANNELS, strip_steps, VOCODER_FEAT_FREQ),),
                [ct.TensorType("feat", (1, VOCODER_FEAT_CHANNELS, strip_steps, VOCODER_FEAT_FREQ), np.float16)],
                [ct.TensorType("spec_strip", dtype=np.float16)],
                MAX_WEIGHT_BYTES_PER_SHARD,
            ),
        ]
        staged_paths: list[Path] = []
        for name, mod, ex_in, in_spec, out_spec, max_w in specs:
            with torch.no_grad():
                traced = torch.jit.trace(mod, ex_in, check_trace=False)
            ml = ct.convert(
                traced,
                inputs=in_spec,
                outputs=out_spec,
                minimum_deployment_target=ct.target.iOS18,
                compute_precision=ct.precision.FLOAT16,
                skip_model_load=True,
            )
            mil_prog = getattr(ml, "_mil_program", None)
            if mil_prog is None:
                raise ValueError(f"{name}: missing _mil_program; cannot run Bug #9 / 5D lint")
            est_weight_bytes = _compute_fp16_weight_bytes(mod, mil_prog)
            op_count, violations = validate_mil_program(
                name,
                mil_prog,
                num_layers=0,
                weight_bytes=est_weight_bytes,
                max_weight_bytes=max_w,
            )
            if violations:
                raise ValueError(f"MIL gate failed for {name} (ops={op_count}): {violations}")
            pkg = eff_work / f"{name}.mlpackage"
            mlc = stage_dir / f"{name}.mlmodelc"
            if pkg.exists():
                shutil.rmtree(pkg)
            ml.save(str(pkg))
            compile_mlpackage(pkg, mlc, compile_bin=compile_bin)
            shutil.rmtree(pkg)
            size_b = _dir_size_bytes(mlc)
            if size_b > max_w:
                raise ValueError(
                    f"{name}: compiled size {size_b / (1024 * 1024):.1f} MiB exceeds {max_w / (1024 * 1024):.1f} MiB"
                )
            staged_paths.append(mlc)

        dst_a = out_resolved / "vocoder_256_a.mlmodelc"
        dst_b = out_resolved / "vocoder_256_b.mlmodelc"
        _publish_two_shards(staged_paths[0], staged_paths[1], dst_a, dst_b)
        return dst_a, dst_b
    finally:
        if own_work and eff_work.exists():
            shutil.rmtree(eff_work, ignore_errors=True)
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-mlmodelc", type=Path, help="Legacy monolithic vocoder_256.mlmodelc")
    src.add_argument("--from-npz", type=Path, help="Canonical 68-tensor ACE decoder weights .npz")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for vocoder_256_a/b.mlmodelc")
    ap.add_argument("--strip-steps", type=int, default=DEFAULT_VOCODER_STRIP_STEPS)
    ap.add_argument("--strip-halo", type=int, default=DEFAULT_VOCODER_STRIP_HALO)
    ap.add_argument("--compile-bin", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    weights = (
        extract_weights_from_mlmodelc(args.from_mlmodelc)
        if args.from_mlmodelc is not None
        else load_weights_from_npz(args.from_npz)
    )
    pa, pb = export_vocoder_256_ab(
        weights,
        args.out_dir,
        strip_steps=args.strip_steps,
        strip_halo=args.strip_halo,
        compile_bin=args.compile_bin,
        work_dir=args.work_dir,
    )
    print(f"Exported two-shard vocoder: {pa}, {pb}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
