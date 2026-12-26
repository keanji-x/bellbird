#include "kleidiai_bridge.h"
#include "kleidiai_internal.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Portable Q4_0_G32 + dynamic per-row INT8 LHS reference kernel (x86_64 / fallback)
 * ============================================================================ */

typedef struct PortableLhsRowHeader {
    float scale;
    int32_t zero_point;
} PortableLhsRowHeader;

static int valid_q4(size_t rows, size_t k, size_t bl) {
    // Conservative upper bound including maximum SME row padding + metadata.
    return rows && k && bl && bl % 32 == 0 && k % bl == 0 && bl <= 65536 &&
           rows <= PTRDIFF_MAX - 256 && k <= PTRDIFF_MAX - 256 &&
           rows + 256 <= PTRDIFF_MAX / (k + 256);
}

static int valid_q4_slice(uint32_t tag, size_t m, size_t start, size_t count,
                          size_t k, size_t bl, size_t lhs_bytes, size_t rhs_bytes,
                          size_t nr, size_t n) {
    if (!voice_valid_sgemm(m, start, count, k, k, k, n) || !nr || start % nr) return 0;
    // SME streaming vector length is per-thread. Recheck nr even when two
    // different vector lengths happen to produce the same padded byte count.
    VoiceKaiLayoutInfo local;
    return voice_kai_layout_info(tag, n, k, bl, &local) == 0 &&
           local.nr == nr && local.packed_bytes == rhs_bytes &&
           lhs_bytes && voice_kai_lhs_packed_size(tag, m, k) == lhs_bytes;
}

static size_t portable_rhs_packed_size(size_t n, size_t k, size_t bl) {
    size_t blocks_per_row = k / bl;
    size_t scales_bytes = voice_align_up(n * blocks_per_row * sizeof(uint16_t), 64);
    size_t quants_bytes = voice_align_up(n * (k / 2), 64);
    size_t bias_bytes = voice_align_up(n * sizeof(float), 64);
    return 64 + scales_bytes + quants_bytes + bias_bytes;
}

int32_t voice_kai_validate_portable_q4(size_t n, size_t k, size_t bl,
        const void* rhs, size_t bytes, int32_t expected_bias) {
    if (!rhs || !valid_q4(n, k, bl) || bytes != portable_rhs_packed_size(n, k, bl)) return -1;
    uint64_t hdr[8];
    memcpy(hdr, rhs, sizeof(hdr));
    size_t quants = 64 + voice_align_up(n * (k / bl) * sizeof(uint16_t), 64);
    size_t bias = quants + voice_align_up(n * (k / 2), 64);
    if (hdr[0] != n || hdr[1] != k || hdr[2] != bl || hdr[3] > 1 ||
        (expected_bias >= 0 && hdr[3] != (uint64_t)expected_bias) ||
        hdr[4] != 64 || hdr[5] != quants || hdr[6] != bias || hdr[7] != 0) return -2;
    return 0;
}

static size_t portable_lhs_packed_size(size_t m, size_t k) {
    size_t row_bytes = voice_align_up(sizeof(PortableLhsRowHeader) + k, 64);
    return m * row_bytes;
}

static int32_t portable_repack_q4_g32(
    size_t n,
    size_t k,
    size_t bl,
    const uint8_t* rhs_qsu4_nxk,
    const uint16_t* scales_bf16,
    const float* bias_opt,
    void* rhs_packed_out,
    size_t rhs_packed_capacity
) {
    if (!valid_q4(n, k, bl) || !rhs_qsu4_nxk || !scales_bf16 || !rhs_packed_out ||
        (uintptr_t)rhs_packed_out % 8 != 0) return -1;
    size_t needed = portable_rhs_packed_size(n, k, bl);
    if (rhs_packed_capacity < needed) {
        return -1;
    }
    uint8_t* base = (uint8_t*)rhs_packed_out;
    memset(base, 0, needed);

    /* 64-byte header storing [n, k, bl, has_bias, scales_off, quants_off, bias_off] */
    uint64_t* hdr = (uint64_t*)base;
    size_t blocks_per_row = k / bl;
    size_t scales_bytes = voice_align_up(n * blocks_per_row * sizeof(uint16_t), 64);
    size_t quants_bytes = voice_align_up(n * (k / 2), 64);
    size_t scales_off = 64;
    size_t quants_off = scales_off + scales_bytes;
    size_t bias_off = quants_off + quants_bytes;

    hdr[0] = (uint64_t)n;
    hdr[1] = (uint64_t)k;
    hdr[2] = (uint64_t)bl;
    hdr[3] = bias_opt ? 1ULL : 0ULL;
    hdr[4] = (uint64_t)scales_off;
    hdr[5] = (uint64_t)quants_off;
    hdr[6] = (uint64_t)bias_off;

    memcpy(base + scales_off, scales_bf16, n * blocks_per_row * sizeof(uint16_t));
    memcpy(base + quants_off, rhs_qsu4_nxk, n * (k / 2));
    if (bias_opt) {
        memcpy(base + bias_off, bias_opt, n * sizeof(float));
    }
    return 0;
}

static int32_t portable_pack_lhs_f32(
    size_t m,
    size_t k,
    const float* lhs_f32,
    void* lhs_packed_out,
    size_t lhs_packed_capacity
) {
    if (!valid_q4(m, k, 32) || !lhs_f32 || !lhs_packed_out) return -1;
    size_t row_bytes = voice_align_up(sizeof(PortableLhsRowHeader) + k, 64);
    if (lhs_packed_capacity < m * row_bytes) {
        return -1;
    }
    uint8_t* dst_base = (uint8_t*)lhs_packed_out;
    for (size_t row = 0; row < m; ++row) {
        const float* src = lhs_f32 + row * k;
        float min_v = FLT_MAX;
        float max_v = -FLT_MAX;
        for (size_t col = 0; col < k; ++col) {
            float v = src[col];
            if (!isfinite(v)) return -2;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        if (min_v > 0.0f) min_v = 0.0f;
        if (max_v < 0.0f) max_v = 0.0f;

        float range = max_v - min_v;
        float scale = (range > 0.0f) ? (range / 255.0f) : 1.0f;
        float inv_scale = (range > 0.0f) ? (1.0f / scale) : 0.0f;
        if (!isfinite(inv_scale) || !isfinite(range)) return -2;
        int32_t zp = (range > 0.0f) ? (int32_t)lrintf(-min_v * inv_scale) - 128 : 0;
        if (zp < -128) zp = -128;
        if (zp > 127) zp = 127;

        uint8_t* row_ptr = dst_base + row * row_bytes;
        PortableLhsRowHeader* rh = (PortableLhsRowHeader*)row_ptr;
        rh->scale = scale;
        rh->zero_point = zp;

        int8_t* q_out = (int8_t*)(row_ptr + sizeof(PortableLhsRowHeader));
        for (size_t col = 0; col < k; ++col) {
            int32_t q = (int32_t)lrintf(src[col] * inv_scale) + zp;
            if (q < -128) q = -128;
            if (q > 127) q = 127;
            q_out[col] = (int8_t)q;
        }
    }
    return 0;
}

static int32_t portable_matmul_q4_g32_slice(
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    size_t bl,
    const void* lhs_packed,
    const void* rhs_packed,
    float* dst_f32,
    size_t dst_stride_elems
) {
    const uint8_t* rhs_base = (const uint8_t*)rhs_packed;
    uint64_t hdr[8];
    memcpy(hdr, rhs_base, sizeof(hdr));
    if (voice_kai_validate_portable_q4(dst_stride_elems, k, bl, rhs_packed,
            portable_rhs_packed_size(dst_stride_elems, k, bl), -1)) return -2;
    const size_t blocks_per_row = k / bl;
    const uint16_t* scales = (const uint16_t*)(rhs_base + (size_t)hdr[4]);
    const uint8_t* quants = rhs_base + (size_t)hdr[5];
    const float* bias = hdr[3] ? (const float*)(rhs_base + (size_t)hdr[6]) : NULL;

    const size_t lhs_row_bytes = voice_align_up(sizeof(PortableLhsRowHeader) + k, 64);
    const uint8_t* lhs_base = (const uint8_t*)lhs_packed;
    const size_t half_k = k / 2;

    for (size_t row = 0; row < m; ++row) {
        const uint8_t* lhs_row = lhs_base + row * lhs_row_bytes;
        const PortableLhsRowHeader* lh = (const PortableLhsRowHeader*)lhs_row;
        const int8_t* lhs_q = (const int8_t*)(lhs_row + sizeof(PortableLhsRowHeader));
        const float lhs_scale = lh->scale;
        const int32_t lhs_zp = lh->zero_point;
        float* dst_row = dst_f32 + row * dst_stride_elems;

        for (size_t col = n_start; col < n_start + n_count; ++col) {
            const uint16_t* w_scales = scales + col * blocks_per_row;
            const uint8_t* w_bytes = quants + col * half_k;
            float acc = bias ? bias[col] : 0.0f;

            for (size_t b = 0; b < blocks_per_row; ++b) {
                const float w_scale = voice_bf16_to_f32(w_scales[b]);
                const uint8_t* wb = w_bytes + b * (bl / 2);
                const int8_t* lb = lhs_q + b * bl;
                int32_t block_dot = 0;
                for (size_t i = 0; i < bl; i += 2) {
                    uint8_t packed = wb[i >> 1];
                    int32_t w0 = (int32_t)(packed & 0x0Fu) - 8;
                    int32_t w1 = (int32_t)(packed >> 4) - 8;
                    int32_t l0 = (int32_t)lb[i] - lhs_zp;
                    int32_t l1 = (int32_t)lb[i + 1] - lhs_zp;
                    block_dot += l0 * w0 + l1 * w1;
                }
                acc += (float)block_dot * (lhs_scale * w_scale);
            }
            dst_row[col] = acc;
        }
    }
    return 0;
}

/* ============================================================================
 * Real Arm KleidiAI v1.34.0 AArch64 Bridge (DotProd / i8mm / SME2)
 * ============================================================================ */
#if defined(VOICE_HAL_ENABLE_KLEIDIAI) && (defined(__aarch64__) || defined(_M_ARM64))

#include "kai/kai_common.h"
#include "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm.h"
#if !defined(VOICE_HAL_DISABLE_SME2)
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa.h"
#endif

uint32_t voice_kai_has_arm_kernels(void) {
    return 1u;
}

int32_t voice_kai_layout_info(
    uint32_t isa_tag,
    size_t n,
    size_t k,
    size_t bl,
    VoiceKaiLayoutInfo* out_info
) {
    if (!out_info || !valid_q4(n, k, bl) || isa_tag > VOICE_KAI_ISA_ARM_SME2) {
        return -1;
    }

    if (isa_tag == VOICE_KAI_ISA_ARM_SME2) {
#if !defined(VOICE_HAL_DISABLE_SME2)
        size_t nr = kai_get_nr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        size_t n_step = kai_get_n_step_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        out_info->nr = nr;
        out_info->kr = kr;
        out_info->sr = sr;
        out_info->n_step = n_step;
        out_info->rhs_packed_stride = kai_get_rhs_packed_stride_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon(
            k, nr, kr, sr, bl, kai_dt_bf16
        );
        out_info->packed_bytes = kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon(
            n, k, nr, kr, sr, bl, kai_dt_bf16
        );
        return 0;
#else
        return -1;
#endif
    }

    if (isa_tag == VOICE_KAI_ISA_ARM_I8MM || isa_tag == VOICE_KAI_ISA_ARM_DOTPROD) {
        /* Both dotprod (1x8 -> 4x8) and i8mm (4x8 -> 4x8) share identical nr=4, kr=16, sr=2 RHS layout! */
        size_t nr = kai_get_nr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        size_t n_step = kai_get_n_step_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        out_info->nr = nr;
        out_info->kr = kr;
        out_info->sr = sr;
        out_info->n_step = n_step;
        out_info->rhs_packed_stride = kai_get_rhs_packed_stride_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
            k, nr, kr, sr, bl, kai_dt_bf16
        );
        out_info->packed_bytes = kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
            n, k, nr, kr, sr, bl, kai_dt_bf16
        );
        return 0;
    }

    out_info->nr = 4;
    out_info->kr = 32;
    out_info->sr = 1;
    out_info->n_step = 4;
    out_info->rhs_packed_stride = k / 2;
    out_info->packed_bytes = portable_rhs_packed_size(n, k, bl);
    return 0;
}

int32_t voice_kai_repack_q4_g32(
    uint32_t isa_tag,
    size_t n,
    size_t k,
    size_t bl,
    const uint8_t* rhs_qsu4_nxk,
    const uint16_t* scales_bf16,
    const float* bias_opt,
    void* rhs_packed_out,
    size_t rhs_packed_capacity
) {
    VoiceKaiLayoutInfo info;
    if (voice_kai_layout_info(isa_tag, n, k, bl, &info) != 0) {
        return -1;
    }
    if (!rhs_qsu4_nxk || !scales_bf16 || !rhs_packed_out || (uintptr_t)rhs_packed_out % 8 ||
        rhs_packed_capacity < info.packed_bytes) {
        return -2;
    }

    if (isa_tag == VOICE_KAI_ISA_PORTABLE) {
        return portable_repack_q4_g32(
            n, k, bl, rhs_qsu4_nxk, scales_bf16, bias_opt, rhs_packed_out, rhs_packed_capacity
        );
    }

    struct kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0_params params;
    params.lhs_zero_point = 1;
    params.rhs_zero_point = 8;
    params.scale_dt = kai_dt_bf16;

    const size_t rhs_stride = k / 2;
    const size_t scale_stride = (k / bl) * sizeof(uint16_t);

    if (isa_tag == VOICE_KAI_ISA_ARM_SME2) {
#if !defined(VOICE_HAL_DISABLE_SME2)
        kai_run_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon(
            1, n, k, info.nr, info.kr, info.sr, bl,
            rhs_qsu4_nxk, rhs_stride, bias_opt, scales_bf16, scale_stride,
            rhs_packed_out, 0, &params
        );
        return 0;
#else
        return -1;
#endif
    }

    kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
        1, n, k, info.nr, info.kr, info.sr, bl,
        rhs_qsu4_nxk, rhs_stride, bias_opt, scales_bf16, scale_stride,
        rhs_packed_out, 0, &params
    );
    return 0;
}

size_t voice_kai_lhs_packed_size(uint32_t isa_tag, size_t m, size_t k) {
    if (!valid_q4(m, k, 32)) return 0;
    if (isa_tag == VOICE_KAI_ISA_ARM_SME2) {
#if !defined(VOICE_HAL_DISABLE_SME2)
        size_t mr = (m == 1)
            ? kai_get_mr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot()
            : kai_get_mr_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa();
        size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        return kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m, k, mr, kr, sr);
#else
        return 0;
#endif
    }
    if (isa_tag == VOICE_KAI_ISA_ARM_I8MM && m >= 2) {
        size_t mr = kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
        size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
        size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
        return kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m, k, mr, kr, sr);
    }
    if (isa_tag == VOICE_KAI_ISA_ARM_I8MM || isa_tag == VOICE_KAI_ISA_ARM_DOTPROD) {
        size_t mr = kai_get_mr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        return kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m, k, mr, kr, sr);
    }
    return portable_lhs_packed_size(m, k);
}

int32_t voice_kai_pack_lhs_f32(
    uint32_t isa_tag,
    size_t m,
    size_t k,
    const float* lhs_f32,
    void* lhs_packed_out,
    size_t lhs_packed_capacity
) {
    size_t needed = voice_kai_lhs_packed_size(isa_tag, m, k);
    if (!needed || !lhs_f32 || !lhs_packed_out || lhs_packed_capacity < needed) {
        return -1;
    }
    if (isa_tag == VOICE_KAI_ISA_PORTABLE) {
        return portable_pack_lhs_f32(m, k, lhs_f32, lhs_packed_out, lhs_packed_capacity);
    }
    size_t mr = 1, kr = 16, sr = 2;
    if (isa_tag == VOICE_KAI_ISA_ARM_SME2) {
#if !defined(VOICE_HAL_DISABLE_SME2)
        mr = (m == 1)
            ? kai_get_mr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot()
            : kai_get_mr_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa();
        kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
        sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot();
#else
        return -1;
#endif
    } else if (isa_tag == VOICE_KAI_ISA_ARM_I8MM && m >= 2) {
        mr = kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
        kr = kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
        sr = kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm();
    } else {
        mr = kai_get_mr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
        sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod();
    }
    kai_run_lhs_quant_pack_qai8dxp_f32(m, k, mr, kr, sr, 0, lhs_f32, k * sizeof(float), lhs_packed_out);
    return 0;
}

int32_t voice_kai_matmul_q4_g32_slice(
    uint32_t isa_tag,
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    size_t bl,
    const void* lhs_packed,
    const void* rhs_packed,
    size_t lhs_bytes,
    size_t rhs_bytes,
    size_t nr,
    float* dst_f32,
    size_t dst_stride_elems
) {
    if (!lhs_packed || !rhs_packed || !dst_f32 ||
        !valid_q4_slice(isa_tag, m, n_start, n_count, k, bl,
                        lhs_bytes, rhs_bytes, nr, dst_stride_elems)) return -1;
    if (isa_tag == VOICE_KAI_ISA_PORTABLE) {
        return portable_matmul_q4_g32_slice(
            m, n_start, n_count, k, bl, lhs_packed, rhs_packed, dst_f32, dst_stride_elems
        );
    }

    const size_t dst_stride_row = dst_stride_elems * sizeof(float);
    const size_t dst_stride_col = sizeof(float);
    const uint8_t* rhs_base = (const uint8_t*)rhs_packed;
    float* dst_slice = dst_f32 + n_start;

    if (isa_tag == VOICE_KAI_ISA_ARM_SME2) {
#if !defined(VOICE_HAL_DISABLE_SME2)
        if (m == 1) {
            size_t rhs_off = kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot(
                n_start, k, bl
            );
            kai_run_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot(
                m, n_count, k, bl, lhs_packed, rhs_base + rhs_off,
                dst_slice, dst_stride_row, dst_stride_col, -FLT_MAX, FLT_MAX
            );
        } else {
            size_t rhs_off = kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa(
                n_start, k, bl
            );
            kai_run_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa(
                m, n_count, k, bl, lhs_packed, rhs_base + rhs_off,
                dst_slice, dst_stride_row, dst_stride_col, -FLT_MAX, FLT_MAX
            );
        }
        return 0;
#else
        return -1;
#endif
    }

    if (isa_tag == VOICE_KAI_ISA_ARM_I8MM && m >= 2) {
        size_t rhs_off = kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm(
            n_start, k, bl
        );
        kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm(
            m, n_count, k, bl, lhs_packed, rhs_base + rhs_off,
            dst_slice, dst_stride_row, dst_stride_col, -FLT_MAX, FLT_MAX
        );
        return 0;
    }

    /* DotProd path (also used for M=1 on i8mm devices since both share qsi4c32p4x8 RHS layout!) */
    size_t rhs_off = kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod(
        n_start, k, bl
    );
    kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod(
        m, n_count, k, bl, lhs_packed, rhs_base + rhs_off,
        dst_slice, dst_stride_row, dst_stride_col, -FLT_MAX, FLT_MAX
    );
    return 0;
}

#else /* Non-AArch64 host (x86_64 Linux / macOS / etc.) */

uint32_t voice_kai_has_arm_kernels(void) {
    return 0u;
}

int32_t voice_kai_layout_info(
    uint32_t isa_tag,
    size_t n,
    size_t k,
    size_t bl,
    VoiceKaiLayoutInfo* out_info
) {
    (void)isa_tag;
    if (!out_info || !valid_q4(n, k, bl) || isa_tag > VOICE_KAI_ISA_ARM_SME2) {
        return -1;
    }
    out_info->nr = 4;
    out_info->kr = 32;
    out_info->sr = 1;
    out_info->n_step = 4;
    out_info->rhs_packed_stride = k / 2;
    out_info->packed_bytes = portable_rhs_packed_size(n, k, bl);
    return 0;
}

int32_t voice_kai_repack_q4_g32(
    uint32_t isa_tag,
    size_t n,
    size_t k,
    size_t bl,
    const uint8_t* rhs_qsu4_nxk,
    const uint16_t* scales_bf16,
    const float* bias_opt,
    void* rhs_packed_out,
    size_t rhs_packed_capacity
) {
    (void)isa_tag;
    return portable_repack_q4_g32(
        n, k, bl, rhs_qsu4_nxk, scales_bf16, bias_opt, rhs_packed_out, rhs_packed_capacity
    );
}

size_t voice_kai_lhs_packed_size(uint32_t isa_tag, size_t m, size_t k) {
    if (!valid_q4(m, k, 32)) return 0;
    (void)isa_tag;
    return portable_lhs_packed_size(m, k);
}

int32_t voice_kai_pack_lhs_f32(
    uint32_t isa_tag,
    size_t m,
    size_t k,
    const float* lhs_f32,
    void* lhs_packed_out,
    size_t lhs_packed_capacity
) {
    (void)isa_tag;
    return portable_pack_lhs_f32(m, k, lhs_f32, lhs_packed_out, lhs_packed_capacity);
}

int32_t voice_kai_matmul_q4_g32_slice(
    uint32_t isa_tag,
    size_t m,
    size_t n_start,
    size_t n_count,
    size_t k,
    size_t bl,
    const void* lhs_packed,
    const void* rhs_packed,
    size_t lhs_bytes,
    size_t rhs_bytes,
    size_t nr,
    float* dst_f32,
    size_t dst_stride_elems
) {
    if (!lhs_packed || !rhs_packed || !dst_f32 ||
        !valid_q4_slice(isa_tag, m, n_start, n_count, k, bl,
                        lhs_bytes, rhs_bytes, nr, dst_stride_elems)) return -1;
    (void)isa_tag;
    return portable_matmul_q4_g32_slice(
        m, n_start, n_count, k, bl, lhs_packed, rhs_packed, dst_f32, dst_stride_elems
    );
}

#endif
