// Shared byte-safe IEEE-754 float32 finiteness validation and fused copy+check kernels
// for Bellbird ABI v3 accelerator plugins (QNN, LiteRT, etc.). Pure C++17 inline header
// with zero external link dependency so host unit tests execute cleanly.
#pragma once

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace voice_f32 {

// IEEE-754 float32: exponent bits 23..30 are all-ones iff the value is NaN or +/-Inf.
inline constexpr uint32_t kF32ExpMask = 0x7F800000u;

inline constexpr bool is_f32_bits_finite(uint32_t bits) noexcept {
    return (bits & kF32ExpMask) != kF32ExpMask;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
inline uint32x4_t block16_f32_nonfinite_mask_neon(
    uint32x4_t r0,
    uint32x4_t r1,
    uint32x4_t r2,
    uint32x4_t r3,
    uint32x4_t exp_mask
) noexcept {
    const uint32x4_t v0 = vceqq_u32(vandq_u32(r0, exp_mask), exp_mask);
    const uint32x4_t v1 = vceqq_u32(vandq_u32(r1, exp_mask), exp_mask);
    const uint32x4_t v2 = vceqq_u32(vandq_u32(r2, exp_mask), exp_mask);
    const uint32x4_t v3 = vceqq_u32(vandq_u32(r3, exp_mask), exp_mask);
    return vorrq_u32(vorrq_u32(v0, v1), vorrq_u32(v2, v3));
}

inline bool block16_f32_finite_neon(
    uint32x4_t r0,
    uint32x4_t r1,
    uint32x4_t r2,
    uint32x4_t r3,
    uint32x4_t exp_mask
) noexcept {
    return vmaxvq_u32(block16_f32_nonfinite_mask_neon(r0, r1, r2, r3, exp_mask)) == 0u;
}
#endif

inline bool block16_f32_bits_finite(const uint32_t (&blk)[16]) noexcept {
    uint32_t bad = 0u;
    for (size_t k = 0u; k < 16u; ++k) {
        bad |= is_f32_bits_finite(blk[k]) ? 0u : 1u;
    }
    return bad == 0u;
}

enum class SparseBlock16Result : uint8_t {
    Unchanged = 0u,
    Updated = 1u,
    NonFinite = 2u,
    LockFailed = 3u,
};

// Compare a 16-float (64-byte) block at `src_blk_u8` against `shadow_blk[16]`.
//   - If bit-identical: returns `Unchanged` without invoking `ensure_locked_fn`.
//   - If any bit differs and any float in the block is NaN/Inf: returns `NonFinite`
//     without invoking `ensure_locked_fn`.
//   - Otherwise invokes `ensure_locked_fn(&mapped_blk_u8)` (returning `LockFailed` on
//     failure) and writes the 16 floats to both `mapped_blk_u8` and `shadow_blk`.
// Encapsulates ARM64 NEON 16-wide vector ops inside `crates/voice-hal/include/`.
template <typename EnsureLockedFn>
inline SparseBlock16Result sync_sparse_block16_f32(
    const uint8_t*   src_blk_u8,
    uint32_t*        shadow_blk,
    EnsureLockedFn&& ensure_locked_fn
) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t exp_mask = vdupq_n_u32(kF32ExpMask);
    const uint32x4_t s0 = vreinterpretq_u32_u8(vld1q_u8(src_blk_u8));
    const uint32x4_t s1 = vreinterpretq_u32_u8(vld1q_u8(src_blk_u8 + 16u));
    const uint32x4_t s2 = vreinterpretq_u32_u8(vld1q_u8(src_blk_u8 + 32u));
    const uint32x4_t s3 = vreinterpretq_u32_u8(vld1q_u8(src_blk_u8 + 48u));
    const uint32x4_t d0 = vld1q_u32(shadow_blk);
    const uint32x4_t d1 = vld1q_u32(shadow_blk + 4u);
    const uint32x4_t d2 = vld1q_u32(shadow_blk + 8u);
    const uint32x4_t d3 = vld1q_u32(shadow_blk + 12u);
    const uint32x4_t diff = vorrq_u32(
        vorrq_u32(veorq_u32(s0, d0), veorq_u32(s1, d1)),
        vorrq_u32(veorq_u32(s2, d2), veorq_u32(s3, d3)));
    if (vmaxvq_u32(diff) == 0u) {
        return SparseBlock16Result::Unchanged;
    }
    if (!block16_f32_finite_neon(s0, s1, s2, s3, exp_mask)) {
        return SparseBlock16Result::NonFinite;
    }
    uint8_t* mapped_blk_u8 = nullptr;
    if (!ensure_locked_fn(&mapped_blk_u8)) {
        return SparseBlock16Result::LockFailed;
    }
    vst1q_u8(mapped_blk_u8, vreinterpretq_u8_u32(s0));
    vst1q_u8(mapped_blk_u8 + 16u, vreinterpretq_u8_u32(s1));
    vst1q_u8(mapped_blk_u8 + 32u, vreinterpretq_u8_u32(s2));
    vst1q_u8(mapped_blk_u8 + 48u, vreinterpretq_u8_u32(s3));
    vst1q_u32(shadow_blk, s0);
    vst1q_u32(shadow_blk + 4u, s1);
    vst1q_u32(shadow_blk + 8u, s2);
    vst1q_u32(shadow_blk + 12u, s3);
    return SparseBlock16Result::Updated;
#else
    uint32_t blk[16];
    std::memcpy(blk, src_blk_u8, sizeof(blk));
    uint32_t diff = 0u;
    for (size_t k = 0u; k < 16u; ++k) {
        diff |= (blk[k] ^ shadow_blk[k]);
    }
    if (diff == 0u) {
        return SparseBlock16Result::Unchanged;
    }
    if (!block16_f32_bits_finite(blk)) {
        return SparseBlock16Result::NonFinite;
    }
    uint8_t* mapped_blk_u8 = nullptr;
    if (!ensure_locked_fn(&mapped_blk_u8)) {
        return SparseBlock16Result::LockFailed;
    }
    std::memcpy(mapped_blk_u8, blk, sizeof(blk));
    std::memcpy(shadow_blk, blk, sizeof(blk));
    return SparseBlock16Result::Updated;
#endif
}

// Byte-safe IEEE-754 finiteness check over `count` float32 elements (no alignment UB).
inline bool all_finite_f32_bytes(const void* data, size_t count) noexcept {
    if (count == 0u) return true;
    if (data == nullptr) return false;
    const auto* bytes = static_cast<const uint8_t*>(data);
    size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t exp_mask = vdupq_n_u32(kF32ExpMask);
    uint32x4_t acc = vdupq_n_u32(0u);
    for (; i + 16u <= count; i += 16u) {
        const size_t off = i * sizeof(uint32_t);
        const uint32x4_t r0 = vreinterpretq_u32_u8(vld1q_u8(bytes + off));
        const uint32x4_t r1 = vreinterpretq_u32_u8(vld1q_u8(bytes + off + 16u));
        const uint32x4_t r2 = vreinterpretq_u32_u8(vld1q_u8(bytes + off + 32u));
        const uint32x4_t r3 = vreinterpretq_u32_u8(vld1q_u8(bytes + off + 48u));
        acc = vorrq_u32(acc, block16_f32_nonfinite_mask_neon(r0, r1, r2, r3, exp_mask));
    }
    if (vmaxvq_u32(acc) != 0u) return false;
#endif
    uint32_t bad = 0u;
    for (; i < count; ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, bytes + i * sizeof(uint32_t), sizeof(bits));
        bad |= is_f32_bits_finite(bits) ? 0u : 1u;
    }
    return bad == 0u;
}

// Single-pass byte-safe copy + IEEE-754 finiteness check (for plugin-owned buffers).
// Returns false iff any float is NaN/Inf (or a required pointer is NULL).
inline bool copy_and_check_finite_f32(void* dst, const float* src, size_t count) noexcept {
    if (count == 0u) return true;
    if (dst == nullptr || src == nullptr) return false;
    auto* dst_u8 = static_cast<uint8_t*>(dst);
    const auto* src_u8 = reinterpret_cast<const uint8_t*>(src);
    size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t exp_mask = vdupq_n_u32(kF32ExpMask);
    uint32x4_t acc = vdupq_n_u32(0u);
    for (; i + 16u <= count; i += 16u) {
        const size_t off = i * sizeof(uint32_t);
        const uint32x4_t r0 = vreinterpretq_u32_u8(vld1q_u8(src_u8 + off));
        const uint32x4_t r1 = vreinterpretq_u32_u8(vld1q_u8(src_u8 + off + 16u));
        const uint32x4_t r2 = vreinterpretq_u32_u8(vld1q_u8(src_u8 + off + 32u));
        const uint32x4_t r3 = vreinterpretq_u32_u8(vld1q_u8(src_u8 + off + 48u));
        acc = vorrq_u32(acc, block16_f32_nonfinite_mask_neon(r0, r1, r2, r3, exp_mask));
        vst1q_u8(dst_u8 + off, vreinterpretq_u8_u32(r0));
        vst1q_u8(dst_u8 + off + 16u, vreinterpretq_u8_u32(r1));
        vst1q_u8(dst_u8 + off + 32u, vreinterpretq_u8_u32(r2));
        vst1q_u8(dst_u8 + off + 48u, vreinterpretq_u8_u32(r3));
    }
    if (vmaxvq_u32(acc) != 0u) return false;
#endif
    uint32_t bad = 0u;
    for (; i < count; ++i) {
        uint32_t bits = 0u;
        const size_t off = i * sizeof(uint32_t);
        std::memcpy(&bits, src_u8 + off, sizeof(bits));
        bad |= is_f32_bits_finite(bits) ? 0u : 1u;
        std::memcpy(dst_u8 + off, &bits, sizeof(bits));
    }
    return bad == 0u;
}

}  // namespace voice_f32
