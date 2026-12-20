#!/usr/bin/env python3
"""Pack ACE Music Flash decoder FP16 weights into a single 256-byte-aligned binary
for the standalone Vulkan 1.2 compute decoder (`tools/ace-flash/npu/vk_decoder/`).

Format (`ACEDEC01`):
  [0..8]   magic "ACEDEC01"
  [8..12]  uint32 entry_count
  entries: repeated (uint32 name_len, uint64 offset, uint64 nbytes, name_utf8)
  padding to 256-byte boundary
  payload: each tensor payload aligned to 256 bytes (Vulkan SSBO offset alignment)

Convolution weights are packed from PyTorch/ONNX `[OC, CI, kH, kW]` into
`[kH, kW, CI, OC/4, 4_co]` FP16 for coalesced `f16vec4` GPU loads along `OC`.
"""

import argparse
import struct
from pathlib import Path

import numpy as np

MAGIC = b"ACEDEC01"
ALIGN = 256


def pack_conv_weight(w: np.ndarray) -> np.ndarray:
    """Repack `[OC, CI, kH, kW]` -> `[kH, kW, CI, OC/4, 4]` FP16."""
    oc, ci, kh, kw = w.shape
    if oc % 8 != 0 or ci % 4 != 0:
        raise ValueError(f"Unaligned conv weight shape {w.shape}; need OC%8==0 and CI%4==0")
    t = w.astype(np.float16).reshape(oc // 4, 4, ci // 4, 4, kh, kw)
    return np.ascontiguousarray(t.transpose(4, 5, 2, 3, 0, 1))


def pack_linear_weight(w: np.ndarray) -> np.ndarray:
    """Repack `[OC, CI]` -> `[CI, OC/4, 4]` FP16 (equivalent to 1x1 conv)."""
    return pack_conv_weight(w[:, :, None, None]).reshape(w.shape[1], w.shape[0] // 4, 4)


def pack_weights_dict(weights) -> bytes:
    """Pack a mapping of decoder numpy arrays into `ACEDEC01` binary bytes."""
    blobs: list[tuple[bytes, bytes]] = []

    def add(name: str, arr: np.ndarray) -> None:
        blobs.append((name.encode("utf-8"), np.ascontiguousarray(arr).tobytes()))

    for k in (
        "bottleneck.act.alpha",
        "bottleneck.act.inverse_beta",
        "bottleneck.act2.alpha",
        "bottleneck.act2.inverse_beta",
        "bottleneck.conv1.bias",
        "bottleneck.conv2.bias",
        "bottleneck.shortcut.bias",
    ):
        add(k, weights[k].astype(np.float32))

    for k in (
        "bottleneck.conv1.weight",
        "bottleneck.conv2.weight",
        "bottleneck.shortcut.weight",
    ):
        add(k, pack_linear_weight(weights[k]))

    for i in range(8):
        p = f"block.{i}"
        for k in (f"{p}.alpha", f"{p}.inverse_beta", f"{p}.conv1.bias", f"{p}.bias"):
            add(k, weights[k].astype(np.float32))
        for k in (f"{p}.shortcut.weight", f"{p}.conv1.weight", f"{p}.upsample.weight"):
            add(k, pack_conv_weight(weights[k]))

    # Final 7x7 output conv: `[2, 128, 7, 7]` -> `[2, 7, 7, 128]` FP16
    add("output.weight", weights["output.weight"].astype(np.float16).transpose(0, 2, 3, 1))
    add("output.bias", weights["output.bias"].astype(np.float32))

    toc_size = 12 + sum(4 + 8 + 8 + len(nb) for nb, _ in blobs)
    data_offset = (toc_size + ALIGN - 1) & ~(ALIGN - 1)

    chunks = [MAGIC, struct.pack("<I", len(blobs))]
    cur = data_offset
    for nb, raw in blobs:
        chunks.append(struct.pack("<IQQ", len(nb), cur, len(raw)))
        chunks.append(nb)
        cur = (cur + len(raw) + ALIGN - 1) & ~(ALIGN - 1)
    if data_offset > toc_size:
        chunks.append(b"\x00" * (data_offset - toc_size))
    for _, raw in blobs:
        chunks.append(raw)
        pad = ((len(raw) + ALIGN - 1) & ~(ALIGN - 1)) - len(raw)
        if pad:
            chunks.append(b"\x00" * pad)
    return b"".join(chunks)


def read_toc(blob: bytes) -> dict[str, tuple[int, int]]:
    """Parse an `ACEDEC01` TOC into `{name: (offset, nbytes)}`."""
    if len(blob) < 12 or blob[:8] != MAGIC:
        raise ValueError("Invalid ACEDEC01 header")
    (count,) = struct.unpack_from("<I", blob, 8)
    pos = 12
    toc: dict[str, tuple[int, int]] = {}
    for _ in range(count):
        nlen, off, nbytes = struct.unpack_from("<IQQ", blob, pos)
        pos += 20
        name = blob[pos : pos + nlen].decode("utf-8")
        pos += nlen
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
    toc = read_toc(blob)
    print(f"Packed {len(toc)} tensors -> {args.output_bin} ({len(blob) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
