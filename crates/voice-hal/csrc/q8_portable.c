#include "kleidiai_bridge.h"
#include "kleidiai_internal.h"

#include <math.h>

/* ============================================================================
 * Q8_0_G32 Dynamic Symmetric LHS Quantization + MatMul Microkernel
 * (ARM64 NEON vdotq_s32 4-col parallel with 4x4/2x4/1x4 tiles, portable fallback)
 * ============================================================================ */

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

int32_t voice_kai_quantize_lhs_q8_g32(
    size_t m,
    size_t k,
    size_t bl,
    const float* lhs_f32,
    int8_t* lhs_q8_out,
    float* lhs_scales_out
) {
    if (bl == 0 || (bl % 32) != 0 || (k % bl) != 0) {
        return -1;
    }
    if (m == 0 || k == 0) {
        return 0;
    }
    if (!voice_valid_matrix(m, k, k) || !lhs_f32 || !lhs_q8_out || !lhs_scales_out) {
        return -1;
    }

    const size_t blocks_per_row = k / bl;
    const int8x16_t vmin_s8 = vdupq_n_s8(-127);

    for (size_t row = 0; row < m; ++row) {
        const float* x_row = lhs_f32 + row * k;
        int8_t* q_row = lhs_q8_out + row * k;
        float* s_row = lhs_scales_out + row * blocks_per_row;

        for (size_t b = 0; b < blocks_per_row; ++b) {
            const float* xb = x_row + b * bl;
            int8_t* qb = q_row + b * bl;

            float32x4_t vmax0 = vdupq_n_f32(0.0f);
            float32x4_t vmax1 = vdupq_n_f32(0.0f);
            for (size_t i = 0; i < bl; i += 16) {
                float32x4_t a0 = vabsq_f32(vld1q_f32(xb + i + 0));
                float32x4_t a1 = vabsq_f32(vld1q_f32(xb + i + 4));
                float32x4_t a2 = vabsq_f32(vld1q_f32(xb + i + 8));
                float32x4_t a3 = vabsq_f32(vld1q_f32(xb + i + 12));
                vmax0 = vmaxq_f32(vmax0, vmaxq_f32(a0, a1));
                vmax1 = vmaxq_f32(vmax1, vmaxq_f32(a2, a3));
            }
            const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
            const float scale = amax * (1.0f / 127.0f);
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_row[b] = scale;

            const float32x4_t vinv = vdupq_n_f32(inv_scale);
            for (size_t i = 0; i < bl; i += 16) {
                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 0), vinv));
                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 4), vinv));
                int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 8), vinv));
                int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vinv));
                int16x8_t s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                int8x16_t packed = vmaxq_s8(vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)), vmin_s8);
                vst1q_s8(qb + i, packed);
            }
        }
    }
    return 0;
}

#else /* Portable C fallback for Q8_0_G32 on non-AArch64 hosts */

int32_t voice_kai_quantize_lhs_q8_g32(
    size_t m,
    size_t k,
    size_t bl,
    const float* lhs_f32,
    int8_t* lhs_q8_out,
    float* lhs_scales_out
) {
    if (bl == 0 || (bl % 32) != 0 || (k % bl) != 0) {
        return -1;
    }
    if (m == 0 || k == 0) {
        return 0;
    }
    if (!voice_valid_matrix(m, k, k) || !lhs_f32 || !lhs_q8_out || !lhs_scales_out) {
        return -1;
    }

    const size_t blocks_per_row = k / bl;
    for (size_t row = 0; row < m; ++row) {
        const float* x_row = lhs_f32 + row * k;
        int8_t* q_row = lhs_q8_out + row * k;
        float* s_row = lhs_scales_out + row * blocks_per_row;

        for (size_t b = 0; b < blocks_per_row; ++b) {
            const float* xb = x_row + b * bl;
            int8_t* qb = q_row + b * bl;

            float amax = 0.0f;
            for (size_t i = 0; i < bl; ++i) {
                float av = fabsf(xb[i]);
                if (av > amax) {
                    amax = av;
                }
            }
            const float scale = amax * (1.0f / 127.0f);
            const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_row[b] = scale;

            for (size_t i = 0; i < bl; ++i) {
                int32_t q = (int32_t)lrintf(xb[i] * inv_scale);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                qb[i] = (int8_t)q;
            }
        }
    }
    return 0;
}

#endif

int32_t voice_kai_matmul_q8_g32_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    size_t bl,
    const int8_t* lhs_q8,
    const float* lhs_scales,
    const int8_t* rhs_q8_nxk,
    const uint16_t* rhs_scales_bf16,
    float* dst_f32,
    size_t dst_stride_elems
) {
    if (bl == 0 || (bl % 32) != 0 || (k % bl) != 0) {
        return -1;
    }
    if (m == 0 || n_count == 0) {
        return 0;
    }
    if (!voice_valid_q8(m, n_start, n_count, k, bl, dst_stride_elems) ||
        !lhs_q8 || !lhs_scales || !rhs_q8_nxk || !rhs_scales_bf16 || !dst_f32) {
        return -1;
    }

    const size_t blocks_per_row = k / bl;
    const size_t n_end = n_start + n_count;

    for (size_t row = 0; row < m; ++row) {
        const int8_t* lx = lhs_q8 + row * k;
        const float* ls = lhs_scales + row * blocks_per_row;
        float* dst_row = dst_f32 + row * dst_stride_elems;

        for (size_t col = n_start; col < n_end; ++col) {
            const int8_t* w = rhs_q8_nxk + col * k;
            const uint16_t* ws = rhs_scales_bf16 + col * blocks_per_row;
            float acc = 0.0f;
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const size_t base = b * bl;
                int32_t dot = 0;
                for (size_t i = 0; i < bl; ++i) {
                    dot += (int32_t)lx[base + i] * (int32_t)w[base + i];
                }
                acc += (float)dot * (ls[b] * voice_bf16_to_f32(ws[b]));
            }
            dst_row[col] = acc;
        }
    }
    return 0;
}
