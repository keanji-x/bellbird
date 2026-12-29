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
import re
import shutil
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

from coreml.quant_rules import (  # noqa: E402
    DEFAULT_VOCODER_STRIP_HALO,
    DEFAULT_VOCODER_STRIP_STEPS,
    MAX_WEIGHT_BYTES_PER_SHARD,
    MIN_VOCODER_STRIP_HALO,
    VOCODER_FRONT_MAX_WEIGHT_BYTES,
    validate_mil_program,
)
from pack_decoder_vk import (  # noqa: E402
    BLOCK_SPECS,
    EXPECTED_SHAPES,
    REQUIRED_NAMES,
)

VOCODER_TOTAL_STEPS_256 = 1024
VOCODER_LATENT_FRAMES_256 = 256
VOCODER_LATENT_DIM = 128
VOCODER_FEAT_CHANNELS = 512
VOCODER_FEAT_FREQ = 32
VOCODER_STFT_BINS = 2048

_MIL_CONST_BLOB_RE = re.compile(
    r"tensor<\s*(fp16|fp32)\s*,\s*\[([^\]]*)\]\s*>\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*const\s*\(\s*\)\s*"
    r"\[[^\]]*val\s*=\s*tensor<\s*(?:fp16|fp32)\s*,\s*\[[^\]]*\]\s*>\s*\(\s*"
    r"BLOBFILE\s*\(\s*path\s*=\s*string\(\s*\"@model_path/weights/([^\"]+)\"\s*\)\s*,\s*"
    r"offset\s*=\s*uint64\(\s*(\d+)\s*\)\s*\)\s*\)",
    re.MULTILINE,
)

_MIL_CONST_HEX_RE = re.compile(
    r"tensor<\s*(fp16|fp32)\s*,\s*\[([^\]]*)\]\s*>\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*const\s*\(\s*\)\s*"
    r"\[[^\]]*val\s*=\s*tensor<\s*(?:fp16|fp32)\s*,\s*\[[^\]]*\]\s*>\s*\(\s*\[([^\]]*)\]\s*\)",
    re.MULTILINE,
)


def build_vocoder_strip_plan(
    strip_steps: int = DEFAULT_VOCODER_STRIP_STEPS,
    strip_halo: int = DEFAULT_VOCODER_STRIP_HALO,
    total_steps: int = VOCODER_TOTAL_STEPS_256,
) -> list[dict[str, int]]:
    """Compute exact overlapping strip plan covering `0..total_steps` (matches Rust `bundle.rs` 1:1)."""
    if (
        isinstance(total_steps, bool)
        or not isinstance(total_steps, int)
        or isinstance(strip_steps, bool)
        or not isinstance(strip_steps, int)
        or isinstance(strip_halo, bool)
        or not isinstance(strip_halo, int)
    ):
        raise ValueError("total_steps, strip_steps, and strip_halo must be strict ints")
    if total_steps <= 0:
        raise ValueError(f"total_steps must be > 0, got {total_steps}")
    if strip_halo < MIN_VOCODER_STRIP_HALO:
        raise ValueError(f"strip_halo={strip_halo} must be >= {MIN_VOCODER_STRIP_HALO}")
    if strip_steps <= 2 * strip_halo:
        raise ValueError(f"strip_steps={strip_steps} must be > 2 * strip_halo ({2 * strip_halo})")
    if strip_steps > total_steps:
        raise ValueError(f"strip_steps={strip_steps} must be <= total_steps={total_steps}")

    valid = strip_steps - 2 * strip_halo
    strips: list[dict[str, int]] = []
    pos = 0
    while pos < total_steps:
        if pos == 0:
            take = min(valid, total_steps)
            plan = {
                "src_start": 0,
                "src_end": strip_steps,
                "crop_start": 0,
                "crop_end": take,
                "dst_start": 0,
            }
        elif total_steps - pos <= valid:
            take = total_steps - pos
            plan = {
                "src_start": total_steps - strip_steps,
                "src_end": total_steps,
                "crop_start": strip_steps - take,
                "crop_end": strip_steps,
                "dst_start": pos,
            }
        else:
            src_start = min(max(0, pos - strip_halo), total_steps - strip_steps)
            crop_start = pos - src_start
            plan = {
                "src_start": src_start,
                "src_end": src_start + strip_steps,
                "crop_start": crop_start,
                "crop_end": crop_start + valid,
                "dst_start": pos,
            }
        take = plan["crop_end"] - plan["crop_start"]
        if (plan["src_start"] > 0 and plan["crop_start"] < strip_halo) or (
            plan["src_end"] < total_steps and strip_steps - plan["crop_end"] < strip_halo
        ):
            raise ValueError(f"strip plan lacks halo={strip_halo} on inner seam: {plan}")
        pos = plan["dst_start"] + take
        strips.append(plan)

    covered = 0
    for s in strips:
        if s["dst_start"] != covered:
            raise ValueError(f"strip plan gap/overlap at dst={s['dst_start']} (expected {covered})")
        covered += s["crop_end"] - s["crop_start"]
    if covered != total_steps:
        raise ValueError(f"strip plan covered {covered} != total_steps={total_steps}")
    return strips


def _canonicalize_weight_dict(raw: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    missing = [k for k in REQUIRED_NAMES if k not in raw]
    if missing:
        raise ValueError(f"Missing {len(missing)} required vocoder weight(s): {missing[:8]}")
    out: dict[str, np.ndarray] = {}
    for k in REQUIRED_NAMES:
        arr = np.asarray(raw[k], dtype=np.float32)
        exp = EXPECTED_SHAPES[k]
        if arr.shape != exp:
            raise ValueError(f"Vocoder weight {k!r}: expected shape {exp}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Vocoder weight {k!r} contains non-finite values")
        out[k] = arr
    return out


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


def _normalize_mil_var_name(name: str) -> str:
    """Normalize common CoreML MIL exported variable names to canonical `pack_decoder_vk` names."""
    if name in EXPECTED_SHAPES:
        return name
    n = name.replace("_", ".")
    if n in EXPECTED_SHAPES:
        return n
    for suf in (".to.fp16", ".cast.0", ".weight.0", ".bias.0"):
        if name.endswith(suf):
            cand = name[: -len(suf)]
            if cand in EXPECTED_SHAPES:
                return cand
    return name


def extract_weights_from_mlmodelc(mlc_dir: Path) -> dict[str, np.ndarray]:
    """Losslessly extract all 68 decoder weights from a legacy `vocoder_256.mlmodelc` directory.

    Supports both `BLOBFILE(..., offset=uint64(off))` (with CoreML's 64-byte blob header) and
    inline FP16/FP32 constant arrays in `model.mil`. Rejects symlinks and incomplete weight sets.
    """
    if mlc_dir.is_symlink() or not mlc_dir.is_dir():
        raise FileNotFoundError(f"Invalid legacy vocoder .mlmodelc directory: {mlc_dir}")
    mil_path = mlc_dir / "model.mil"
    if mil_path.is_symlink() or not mil_path.is_file():
        raise FileNotFoundError(f"Missing or symlinked model.mil in {mlc_dir}")

    mil_text = mil_path.read_text(encoding="utf-8")
    raw_extracted: dict[str, np.ndarray] = {}
    blob_cache: dict[str, bytes] = {}

    for match in _MIL_CONST_BLOB_RE.finditer(mil_text):
        dtype_s, shape_s, var_name, rel_blob, off_s = match.groups()
        key = _normalize_mil_var_name(var_name)
        shape = _parse_shape(shape_s)
        offset = int(off_s)
        if rel_blob not in blob_cache:
            bp = mlc_dir / "weights" / rel_blob
            if bp.is_symlink() or not bp.is_file():
                raise FileNotFoundError(f"Missing or symlinked weight blob: {bp}")
            blob_cache[rel_blob] = bp.read_bytes()
        blob = blob_cache[rel_blob]
        np_dt = np.float16 if dtype_s == "fp16" else np.float32
        count = int(np.prod(shape)) if shape else 1
        data_start = offset + 64
        data_end = data_start + count * np.dtype(np_dt).itemsize
        if data_end > len(blob):
            raise ValueError(
                f"Blob slice out of bounds for {var_name!r}: [{data_start}:{data_end}] > {len(blob)}"
            )
        arr = np.frombuffer(blob[data_start:data_end], dtype=np_dt).copy().reshape(shape)
        arr_f32 = arr.astype(np.float32)
        if key in EXPECTED_SHAPES:
            exp = EXPECTED_SHAPES[key]
            if arr_f32.shape != exp and arr_f32.size == int(np.prod(exp)):
                arr_f32 = arr_f32.reshape(exp)
        raw_extracted[key] = arr_f32

    for match in _MIL_CONST_HEX_RE.finditer(mil_text):
        dtype_s, shape_s, var_name, vals_s = match.groups()
        key = _normalize_mil_var_name(var_name)
        if key in raw_extracted:
            continue
        shape = _parse_shape(shape_s)
        tokens = [t.strip() for t in vals_s.split(",") if t.strip()]
        vals: list[float] = []
        for tok in tokens:
            if tok.lower().startswith("0x") and dtype_s == "fp16":
                vals.append(float(np.uint16(int(tok, 16)).view(np.float16)))
            else:
                vals.append(float(tok))
        arr_f32 = np.asarray(vals, dtype=np.float32).reshape(shape)
        if key in EXPECTED_SHAPES:
            exp = EXPECTED_SHAPES[key]
            if arr_f32.shape != exp and arr_f32.size == int(np.prod(exp)):
                arr_f32 = arr_f32.reshape(exp)
        raw_extracted[key] = arr_f32

    return _canonicalize_weight_dict(raw_extracted)


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def export_vocoder_256_ab(
    weights: Mapping[str, np.ndarray],
    out_dir: Path,
    *,
    strip_steps: int = DEFAULT_VOCODER_STRIP_STEPS,
    strip_halo: int = DEFAULT_VOCODER_STRIP_HALO,
    compile_bin: Path | None = None,
    work_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Trace, MIL-lint (Bug #9 + 5D ban), and compile pure-FP16 `vocoder_256_a/b.mlmodelc`."""
    import coremltools as ct
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from coreml.ane_layers import compile_mlpackage

    canon = _canonicalize_weight_dict(weights)
    _ = build_vocoder_strip_plan(strip_steps=strip_steps, strip_halo=strip_halo)

    class _Snake4D(nn.Module):
        def __init__(self, alpha: np.ndarray, inv_beta: np.ndarray) -> None:
            super().__init__()
            self.register_buffer("alpha", torch.from_numpy(alpha).view(1, -1, 1, 1))
            self.register_buffer("inv_beta", torch.from_numpy(inv_beta).view(1, -1, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = torch.sin(x * self.alpha)
            return x + (s * s) * self.inv_beta

    class _VocBlockPure4D(nn.Module):
        """Pure-4D residual upsampling block: zero `depth_to_space` / 5D ops."""

        def __init__(self, idx: int, batch_size: int, h_in: int, w_in: int) -> None:
            super().__init__()
            ci, co, st, sf, ukh, ukw, _f_in = BLOCK_SPECS[idx]
            p = f"block.{idx}"
            self.batch_size = int(batch_size)
            self.co = int(co)
            self.st = int(st)
            self.sf = int(sf)
            self.h_in = int(h_in)
            self.w_in = int(w_in)
            self.h_out = int(h_in * st)
            self.w_out = int(w_in * sf)

            self.snake1 = _Snake4D(canon[f"{p}.alpha"], canon[f"{p}.inverse_beta"])
            self.snake2 = _Snake4D(canon[f"{p}.alpha"], canon[f"{p}.inverse_beta"])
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
            self.bn_act1 = _Snake4D(canon["bottleneck.act.alpha"], canon["bottleneck.act.inverse_beta"])
            self.bn_act2 = _Snake4D(canon["bottleneck.act2.alpha"], canon["bottleneck.act2.inverse_beta"])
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
            x4 = latents.transpose(0, 1).reshape(1, 128, 1, VOCODER_LATENT_FRAMES_256)
            h = self.bn_act1(x4).reshape(128, VOCODER_LATENT_FRAMES_256).transpose(0, 1)
            h = self.bn_c1(h).transpose(0, 1).reshape(1, 8192, 1, VOCODER_LATENT_FRAMES_256)
            h = self.bn_act2(h).reshape(8192, VOCODER_LATENT_FRAMES_256).transpose(0, 1)
            bn = self.bn_c2(h) + sc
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

    out_dir.mkdir(parents=True, exist_ok=True)
    own_work = work_dir is None
    eff_work = Path(tempfile.mkdtemp(prefix="voc256_ab_")) if own_work else work_dir
    assert eff_work is not None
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
        paths: list[Path] = []
        for name, mod, ex_in, in_spec, out_spec, max_w in specs:
            with torch.no_grad():
                traced = torch.jit.trace(mod, ex_in, check_trace=False)
            ml = ct.convert(
                traced,
                inputs=in_spec,
                outputs=out_spec,
                minimum_deployment_target=ct.target.iOS18,
                compute_precision=ct.precision.FLOAT16,
            )
            mil_prog = getattr(ml, "_mil_program", None)
            if mil_prog is None:
                raise ValueError(f"{name}: missing _mil_program; cannot run Bug #9 / 5D lint")
            op_count, violations = validate_mil_program(
                name,
                mil_prog,
                num_layers=0,
                weight_bytes=0,
                max_weight_bytes=max_w,
            )
            if violations:
                raise ValueError(f"MIL gate failed for {name} (ops={op_count}): {violations}")
            pkg = eff_work / f"{name}.mlpackage"
            mlc = out_dir / f"{name}.mlmodelc"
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
            paths.append(mlc)
        return paths[0], paths[1]
    finally:
        if own_work and eff_work.exists():
            shutil.rmtree(eff_work, ignore_errors=True)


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
