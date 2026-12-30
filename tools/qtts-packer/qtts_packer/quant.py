"""Device-independent canonical quantization primitives matching `crates/voice-hal/src/quant.rs`."""

from __future__ import annotations

import numpy as np


def align_up(value: int, align: int = 64) -> int:
    return (value + align - 1) & ~(align - 1)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 array to IEEE bfloat16 uint16 (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32)
    is_nan = np.isnan(f32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    out = (rounded >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        out = np.where(is_nan, ((bits >> np.uint32(16)).astype(np.uint16) | np.uint16(0x0040)), out)
    return out


def bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Convert bfloat16 uint16 array back to float32."""
    u32 = arr_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def quantize_q4_0_g32_parts(weight_nxk: np.ndarray, group_size: int = 32) -> tuple[bytes, bytes]:
    """Quantize a 2D [N, K] float32 matrix into `(scales_bf16_bytes, quants_qsu4_bytes)`."""
    w = np.ascontiguousarray(weight_nxk, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Q4_0_G32 requires 2D [N, K] matrix, got shape {w.shape}")
    n, k = w.shape
    if group_size < 32 or (group_size % 32) != 0:
        raise ValueError(f"group_size must be a multiple of 32, got {group_size}")
    if (k % group_size) != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size}")

    blocks = w.reshape(n, k // group_size, group_size)
    # KleidiAI / GGML symmetric Q4 convention: scale = signed_argmax / -8.0
    max_idx = np.argmax(np.abs(blocks), axis=-1, keepdims=True)
    max_signed = np.take_along_axis(blocks, max_idx, axis=-1).squeeze(-1)
    scales_f32 = max_signed / np.float32(-8.0)
    scales_bf16 = f32_to_bf16_u16(scales_f32)
    scales_eff = bf16_u16_to_f32(scales_bf16)[..., None]

    inv_scales = np.divide(
        np.float32(1.0), scales_eff, out=np.zeros_like(scales_eff), where=scales_eff != 0.0
    )
    q_s4 = np.clip(np.rint(blocks * inv_scales), -8, 7).astype(np.int16)
    u4 = (q_s4 + 8).astype(np.uint8).reshape(n, k)

    # Pack pairs (K+0 in low nibble, K+1 in high nibble)
    packed = (u4[:, 0::2] | (u4[:, 1::2] << np.uint8(4))).astype(np.uint8)
    return scales_bf16.astype("<u2").tobytes(), packed.tobytes()


def quantize_q4_0_g32(weight_nxk: np.ndarray, group_size: int = 32) -> bytes:
    """Quantize a 2D [N, K] float32 matrix into canonical Q4_0_G32 payload bytes.

    Layout (matches `voice-hal::CanonicalQ4G32` and KleidiAI `qsu4c32s1s0`):
      - `[scales_bf16: N * (K / group_size) * 2 bytes]`
      - zero padding to 64-byte boundary
      - `[quants_qsu4: N * (K / 2) bytes]` where low nibble = K+0, high nibble = K+1,
        stored as unsigned `u = clamp(round(w / scale), -8, 7) + 8`.
    """
    scales_bytes, quants_bytes = quantize_q4_0_g32_parts(weight_nxk, group_size=group_size)
    pad_len = align_up(len(scales_bytes), 64) - len(scales_bytes)
    return scales_bytes + (b"\x00" * pad_len) + quants_bytes


def dequantize_q4_0_g32(payload: bytes, n: int, k: int, group_size: int = 32) -> np.ndarray:
    """Dequantize canonical Q4_0_G32 payload back to [N, K] float32."""
    blocks_per_row = k // group_size
    scales_bytes_len = n * blocks_per_row * 2
    quants_off = align_up(scales_bytes_len, 64)
    quants_len = n * (k // 2)

    scales_bf16 = np.frombuffer(payload[:scales_bytes_len], dtype="<u2").reshape(n, blocks_per_row)
    scales_f32 = bf16_u16_to_f32(scales_bf16)[..., None]

    packed = np.frombuffer(payload[quants_off : quants_off + quants_len], dtype=np.uint8).reshape(
        n, k // 2
    )
    lo = (packed & np.uint8(0x0F)).astype(np.int16) - 8
    hi = (packed >> np.uint8(4)).astype(np.int16) - 8
    unpacked = np.empty((n, k), dtype=np.float32)
    unpacked[:, 0::2] = lo
    unpacked[:, 1::2] = hi
    return (unpacked.reshape(n, blocks_per_row, group_size) * scales_f32).reshape(n, k)


def quantize_q8_0_g32_parts(weight_nxk: np.ndarray, group_size: int = 32) -> tuple[bytes, bytes]:
    """Quantize a 2D [N, K] float32 matrix into `(scales_bf16_bytes, quants_i8_bytes)`."""
    w = np.ascontiguousarray(weight_nxk, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Q8_0_G32 requires 2D [N, K] matrix, got shape {w.shape}")
    n, k = w.shape
    if (k % group_size) != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size}")

    blocks = w.reshape(n, k // group_size, group_size)
    amax = np.max(np.abs(blocks), axis=-1)
    scales_bf16 = f32_to_bf16_u16(amax / np.float32(127.0))
    scales_eff = bf16_u16_to_f32(scales_bf16)[..., None]

    inv_scales = np.divide(
        np.float32(1.0), scales_eff, out=np.zeros_like(scales_eff), where=scales_eff != 0.0
    )
    q_i8 = np.clip(np.rint(blocks * inv_scales), -127, 127).astype(np.int8).reshape(n, k)
    return scales_bf16.astype("<u2").tobytes(), q_i8.tobytes()


def quantize_q8_0_g32(weight_nxk: np.ndarray, group_size: int = 32) -> bytes:
    """Quantize a 2D [N, K] float32 matrix into canonical Q8_0_G32 payload bytes.

    Layout:
      - `[scales_bf16: N * (K / group_size) * 2 bytes]`
      - zero padding to 64-byte boundary
      - `[quants_i8: N * K bytes]`
    """
    scales_bytes, quants_bytes = quantize_q8_0_g32_parts(weight_nxk, group_size=group_size)
    pad_len = align_up(len(scales_bytes), 64) - len(scales_bytes)
    return scales_bytes + (b"\x00" * pad_len) + quants_bytes


def dequantize_q8_0_g32(payload: bytes, n: int, k: int, group_size: int = 32) -> np.ndarray:
    """Dequantize canonical Q8_0_G32 payload back to [N, K] float32."""
    blocks_per_row = k // group_size
    scales_bytes_len = n * blocks_per_row * 2
    quants_off = align_up(scales_bytes_len, 64)

    scales_bf16 = np.frombuffer(payload[:scales_bytes_len], dtype="<u2").reshape(n, blocks_per_row)
    scales_f32 = bf16_u16_to_f32(scales_bf16)[..., None]
    q_i8 = np.frombuffer(payload[quants_off : quants_off + n * k], dtype=np.int8).reshape(
        n, blocks_per_row, group_size
    )
    return (q_i8.astype(np.float32) * scales_f32).reshape(n, k)
