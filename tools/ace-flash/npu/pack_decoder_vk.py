#!/usr/bin/env python3
"""Pack ACE Music Flash decoder FP16 weights into a 256-byte-aligned ACEDEC01 binary.

Layout: [0..8] "ACEDEC01", [8..12] uint32 count, count * (u32 nlen, u64 off, u64 nbytes, name),
zero-padding to 256B, then 256B-aligned tensor payloads. Conv weights are repacked from
`[OC, CI, kH, kW]` to `[kH, kW, CI/4, 4_ci, OC/4, 4_oc]` FP16 for coalesced `f16vec4` loads.
"""

import argparse
import struct
from collections.abc import Mapping
from pathlib import Path

import numpy as np

MAGIC = b"ACEDEC01"
ALIGN = 256
# (c_in, c_out, st, sf, up_kh, up_kw, f_in) — must match vk_caps.h kAcedecBlocks[8].
BLOCK_SPECS = (
    (1024, 2048, 1, 1, 3, 3, 8), (1024, 1024, 2, 2, 2, 2, 8),
    (1024, 512, 2, 2, 2, 2, 16), (512, 512, 1, 2, 3, 2, 32),
    (512, 512, 1, 2, 3, 2, 64), (512, 256, 1, 4, 3, 2, 128),
    (256, 256, 1, 2, 3, 2, 512), (256, 128, 1, 2, 3, 2, 1024),
)
BN_F32_NAMES = (
    "bottleneck.act.alpha", "bottleneck.act.inverse_beta",
    "bottleneck.act2.alpha", "bottleneck.act2.inverse_beta",
    "bottleneck.conv1.bias", "bottleneck.conv2.bias", "bottleneck.shortcut.bias",
)
BN_LINEAR_NAMES = ("bottleneck.conv1.weight", "bottleneck.conv2.weight", "bottleneck.shortcut.weight")
BLOCK_F32_SUF = ("alpha", "inverse_beta", "conv1.bias", "bias")
BLOCK_CONV_SUF = ("shortcut.weight", "conv1.weight", "upsample.weight")

EXPECTED_SHAPES: dict[str, tuple[int, ...]] = {
    "bottleneck.act.alpha": (128,), "bottleneck.act.inverse_beta": (128,),
    "bottleneck.act2.alpha": (8192,), "bottleneck.act2.inverse_beta": (8192,),
    "bottleneck.conv1.bias": (8192,), "bottleneck.conv2.bias": (8192,), "bottleneck.shortcut.bias": (8192,),
    "bottleneck.conv1.weight": (8192, 128), "bottleneck.conv2.weight": (8192, 8192), "bottleneck.shortcut.weight": (8192, 128),
    "output.weight": (2, 128, 7, 7), "output.bias": (2,),
}
for _i, (_ci, _co, _st, _sf, _kh, _kw, _fi) in enumerate(BLOCK_SPECS):
    EXPECTED_SHAPES.update({
        f"block.{_i}.alpha": (_fi,), f"block.{_i}.inverse_beta": (_fi,),
        f"block.{_i}.conv1.bias": (_co,), f"block.{_i}.bias": (_co,),
        f"block.{_i}.shortcut.weight": (_co, _ci, 1, 1),
        f"block.{_i}.conv1.weight": (_co, _ci, 3, 3),
        f"block.{_i}.upsample.weight": (_co * _st * _sf, _co, _kh, _kw),
    })
REQUIRED_NAMES = (
    *BN_F32_NAMES, *BN_LINEAR_NAMES,
    *(f"block.{i}.{s}" for i in range(len(BLOCK_SPECS)) for s in (*BLOCK_F32_SUF, *BLOCK_CONV_SUF)),
    "output.weight", "output.bias",
)


def _req_finite(name: str, arr: np.ndarray, ndim: int) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != ndim:
        raise ValueError(f"{name}: expected {ndim}D array, got shape {a.shape}")
    if not np.issubdtype(a.dtype, np.floating):
        raise ValueError(f"{name}: expected float dtype, got {a.dtype}")
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: must be non-empty and finite")
    return a


def _to_fp16(name: str, arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float16, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name}: FP16 conversion overflowed to non-finite value")
    return out


def pack_conv_weight(w: np.ndarray, name: str = "conv.weight") -> np.ndarray:
    """Repack `[OC, CI, kH, kW]` -> `[kH, kW, CI/4, 4, OC/4, 4]` FP16."""
    arr = _req_finite(name, w, 4)
    oc, ci, kh, kw = arr.shape
    if oc <= 0 or ci <= 0 or kh <= 0 or kw <= 0:
        raise ValueError(f"{name}: invalid conv shape {arr.shape}")
    if oc % 8 != 0 or ci % 4 != 0:
        raise ValueError(f"{name}: unaligned conv shape {arr.shape}; need OC%8==0 and CI%4==0")
    return np.ascontiguousarray(_to_fp16(name, arr).reshape(oc // 4, 4, ci // 4, 4, kh, kw).transpose(4, 5, 2, 3, 0, 1))


def pack_linear_weight(w: np.ndarray, name: str = "linear.weight") -> np.ndarray:
    """Repack `[OC, CI]` -> `[CI, OC/4, 4]` FP16 (equivalent to 1x1 conv)."""
    arr = _req_finite(name, w, 2)
    return pack_conv_weight(arr[:, :, None, None], name=name).reshape(arr.shape[1], arr.shape[0] // 4, 4)


def _validate(weights: Mapping[str, np.ndarray]) -> None:
    missing = [k for k in REQUIRED_NAMES if k not in weights]
    if missing:
        raise ValueError(f"Missing {len(missing)} required decoder tensor(s): {', '.join(missing[:8])}")
    for name, exp_shape in EXPECTED_SHAPES.items():
        arr = _req_finite(name, weights[name], len(exp_shape))
        if arr.shape != exp_shape:
            raise ValueError(f"{name}: expected exact shape {exp_shape}, got {arr.shape}")


def pack_weights_dict(weights: Mapping[str, np.ndarray]) -> bytes:
    """Validate exact shapes of all 68 decoder arrays and pack into `ACEDEC01` bytes."""
    _validate(weights)
    blobs: list[tuple[bytes, bytes]] = []
    add = lambda name, arr: blobs.append((name.encode("utf-8"), np.ascontiguousarray(arr).tobytes()))
    for k in BN_F32_NAMES:
        add(k, weights[k].astype(np.float32))
    for k in BN_LINEAR_NAMES:
        add(k, pack_linear_weight(weights[k], name=k))
    for i in range(len(BLOCK_SPECS)):
        for s in BLOCK_F32_SUF:
            k = f"block.{i}.{s}"
            add(k, weights[k].astype(np.float32))
        for s in BLOCK_CONV_SUF:
            k = f"block.{i}.{s}"
            add(k, pack_conv_weight(weights[k], name=k))
    add("output.weight", _to_fp16("output.weight", weights["output.weight"]).transpose(0, 2, 3, 1))
    add("output.bias", weights["output.bias"].astype(np.float32))

    toc_size = 12 + sum(20 + len(nb) for nb, _ in blobs)
    cur = (toc_size + ALIGN - 1) & ~(ALIGN - 1)
    chunks = [MAGIC, struct.pack("<I", len(blobs))]
    for nb, raw in blobs:
        chunks.extend((struct.pack("<IQQ", len(nb), cur, len(raw)), nb))
        cur = (cur + len(raw) + ALIGN - 1) & ~(ALIGN - 1)
    if (toc_pad := ((toc_size + ALIGN - 1) & ~(ALIGN - 1)) - toc_size):
        chunks.append(b"\x00" * toc_pad)
    for _, raw in blobs:
        chunks.append(raw)
        if (pad := ((len(raw) + ALIGN - 1) & ~(ALIGN - 1)) - len(raw)):
            chunks.append(b"\x00" * pad)
    return b"".join(chunks)


def read_toc(blob: bytes) -> dict[str, tuple[int, int]]:
    """Parse and validate an `ACEDEC01` TOC into `{name: (offset, nbytes)}`."""
    total = len(blob)
    if total < 12 or blob[:8] != MAGIC:
        raise ValueError("Invalid ACEDEC01 header")
    (count,) = struct.unpack_from("<I", blob, 8)
    pos, toc = 12, {}
    for _ in range(count):
        if pos + 20 > total:
            raise ValueError("Truncated ACEDEC01 TOC entry")
        nlen, off, nbytes = struct.unpack_from("<IQQ", blob, pos)
        pos += 20
        if nlen == 0 or pos + nlen > total:
            raise ValueError("Invalid ACEDEC01 entry name length")
        name = blob[pos : pos + nlen].decode("utf-8")
        pos += nlen
        if name in toc:
            raise ValueError(f"Duplicate ACEDEC01 tensor entry: {name}")
        if off % ALIGN != 0 or nbytes == 0 or off > total or nbytes > total - off:
            raise ValueError(f"Invalid ACEDEC01 bounds for {name}: offset={off} bytes={nbytes} total={total}")
        toc[name] = (off, nbytes)
    return toc


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack ACE Flash decoder FP16 weights for Vulkan 1.2")
    ap.add_argument("weights_npz", type=Path, help="Extracted decoder weights .npz (68 tensors)")
    ap.add_argument("output_bin", type=Path, help="Output ACEDEC01 .bin path")
    args = ap.parse_args()
    with np.load(args.weights_npz, allow_pickle=False) as w:
        blob = pack_weights_dict(w)
    args.output_bin.parent.mkdir(parents=True, exist_ok=True)
    args.output_bin.write_bytes(blob)
    print(f"Packed {len(read_toc(blob))} tensors -> {args.output_bin} ({len(blob) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
