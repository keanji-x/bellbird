#include "kleidiai_bridge.h"

#include <math.h>

#if (defined(__aarch64__) || defined(_M_ARM64))
#include <arm_neon.h>

/* Vectorized NEON SnakeBeta: dst = src + inv_beta * sin^2(src * alpha_exp).
 * Uses Cody-Waite 3-term reduction mod pi/2 + degree-7/8 minimax polynomials (< 2e-7 err).
 */
int32_t voice_kai_snake_beta_f32(
    const float* src,
    float* dst,
    size_t frames,
    size_t channels,
    const float* alpha_exp,
    const float* inv_beta
) {
    if (frames == 0 || channels == 0) {
        return 0;
    }
    if (!voice_valid_matrix(frames, channels, channels) || !src || !dst || !alpha_exp || !inv_beta) {
        return -1;
    }

    const float32x4_t v_inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t v_dp1 = vdupq_n_f32(1.5703125f);
    const float32x4_t v_dp2 = vdupq_n_f32(4.837512969970703125e-4f);
    const float32x4_t v_dp3 = vdupq_n_f32(7.549789948768648e-8f);
    const float32x4_t v_s4 = vdupq_n_f32(2.755731922e-6f);
    const float32x4_t v_s3 = vdupq_n_f32(-1.984126984e-4f);
    const float32x4_t v_s2 = vdupq_n_f32(8.333333333e-3f);
    const float32x4_t v_s1 = vdupq_n_f32(-1.666666667e-1f);
    const float32x4_t v_c4 = vdupq_n_f32(2.480158730e-5f);
    const float32x4_t v_c3 = vdupq_n_f32(-1.388888889e-3f);
    const float32x4_t v_c2 = vdupq_n_f32(4.166666667e-2f);
    const float32x4_t v_c1 = vdupq_n_f32(-0.5f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_limit = vdupq_n_f32(10000.0f);
    const uint32x4_t v_uone = vdupq_n_u32(1u);

    for (size_t t = 0; t < frames; ++t) {
        const float* s_row = src + t * channels;
        float* d_row = dst + t * channels;
        size_t ch = 0;
        for (; ch + 4 <= channels; ch += 4) {
            float32x4_t vx = vld1q_f32(s_row + ch);
            float32x4_t va = vld1q_f32(alpha_exp + ch);
            float32x4_t vib = vld1q_f32(inv_beta + ch);
            float32x4_t ax = vabsq_f32(vmulq_f32(vx, va));

            if (__builtin_expect(vmaxvq_u32(vcgtq_f32(ax, v_limit)) != 0u, 0)) {
                for (size_t j = 0; j < 4; ++j) {
                    float x = s_row[ch + j];
                    float s = sinf(x * alpha_exp[ch + j]);
                    d_row[ch + j] = x + inv_beta[ch + j] * (s * s);
                }
                continue;
            }

            float32x4_t qf = vrndaq_f32(vmulq_f32(ax, v_inv_pio2));
            int32x4_t qi = vcvtq_s32_f32(qf);
            float32x4_t r = vfmsq_f32(ax, qf, v_dp1);
            r = vfmsq_f32(r, qf, v_dp2);
            r = vfmsq_f32(r, qf, v_dp3);
            float32x4_t r2 = vmulq_f32(r, r);

            float32x4_t sp = vfmaq_f32(v_s3, v_s4, r2);
            sp = vfmaq_f32(v_s2, sp, r2);
            sp = vfmaq_f32(v_s1, sp, r2);
            float32x4_t sv = vfmaq_f32(r, vmulq_f32(r, r2), sp);

            float32x4_t cp = vfmaq_f32(v_c3, v_c4, r2);
            cp = vfmaq_f32(v_c2, cp, r2);
            cp = vfmaq_f32(v_c1, cp, r2);
            float32x4_t cv = vfmaq_f32(v_one, r2, cp);

            uint32x4_t odd = vtstq_u32(vreinterpretq_u32_s32(qi), v_uone);
            float32x4_t val = vbslq_f32(odd, cv, sv);
            float32x4_t s2 = vmulq_f32(val, val);
            vst1q_f32(d_row + ch, vfmaq_f32(vx, vib, s2));
        }
        for (; ch < channels; ++ch) {
            float x = s_row[ch];
            float s = sinf(x * alpha_exp[ch]);
            d_row[ch] = x + inv_beta[ch] * (s * s);
        }
    }
    return 0;
}

#else /* Portable C fallback for non-AArch64 hosts (x86_64) */

int32_t voice_kai_snake_beta_f32(
    const float* src,
    float* dst,
    size_t frames,
    size_t channels,
    const float* alpha_exp,
    const float* inv_beta
) {
    if (frames == 0 || channels == 0) {
        return 0;
    }
    if (!voice_valid_matrix(frames, channels, channels) || !src || !dst || !alpha_exp || !inv_beta) {
        return -1;
    }
    for (size_t t = 0; t < frames; ++t) {
        const float* s_row = src + t * channels;
        float* d_row = dst + t * channels;
        for (size_t ch = 0; ch < channels; ++ch) {
            float x = s_row[ch];
            float s = sinf(x * alpha_exp[ch]);
            d_row[ch] = x + inv_beta[ch] * (s * s);
        }
    }
    return 0;
}

#endif
