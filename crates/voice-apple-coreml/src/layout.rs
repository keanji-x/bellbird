//! Pure FP32 <-> FP16 layout conversion helpers between Bellbird `voice-ace` 2D tensors
//! and Apple ANE 4D `[1, C, 1, N]` tensors.
//!
//! All SIMD intrinsics live strictly in `voice-hal::quant` (R2 compliance).
//! Every entry point validates dimensions and slice lengths before delegating so malformed inputs
//! return `Err(...)` instead of panicking inside `voice-hal`.

use voice_contract::TtsError;
pub use voice_hal::quant::{f16_slice_to_f32, f32_slice_to_f16};
use voice_hal::quant::{pack_2d_f32_to_transposed_f16, unpack_transposed_f16_to_2d_f32};

pub const LM_GDN_LAYERS: usize = 3;
pub const LM_CONV_TAPS: usize = 3;
pub const LM_CONV_WIDTH: usize = 6144;
pub const LM_CONV_ELEMS: usize = LM_CONV_TAPS * LM_CONV_WIDTH;
pub const LM_GDN_STATE_ELEMS: usize = 16 * 128 * 128;
pub const LM_GDN_LAYER_ELEMS: usize = LM_CONV_ELEMS + LM_GDN_STATE_ELEMS;
pub const LM_GDN_SHARD_ELEMS: usize = LM_GDN_LAYERS * LM_GDN_LAYER_ELEMS;

fn check_2d_lengths(label: &str, src_len: usize, dst_len: usize, n: usize, c: usize) -> Result<(), String> {
    if n == 0 || c == 0 {
        return Err(format!("{label}: zero dimension ({n}x{c})"));
    }
    let total = n
        .checked_mul(c)
        .ok_or_else(|| format!("{label}: dimension overflow ({n}x{c})"))?;
    if src_len != total || dst_len != total {
        return Err(format!(
            "{label}: length mismatch (src={src_len}, dst={dst_len}, expected {total})"
        ));
    }
    Ok(())
}

/// Reject IEEE-754 FP16 `±Inf` and `NaN` values (`(bits & 0x7C00) == 0x7C00`) before committing
/// model outputs into persistent recurrent state or KV caches.
#[cfg_attr(not(any(feature = "ace", feature = "ming")), allow(dead_code))]
pub(crate) fn check_f16_slice_finite(label: &str, slice: &[u16]) -> Result<(), TtsError> {
    if let Some((idx, &bits)) = slice
        .iter()
        .enumerate()
        .find(|(_, &b)| (b & 0x7C00) == 0x7C00)
    {
        return Err(TtsError::Internal(format!(
            "{label}: non-finite FP16 value 0x{bits:04X} at index {idx}"
        )));
    }
    Ok(())
}

/// Verify only the valid prefix rows `0..take` in each of the `5 * 2 = 10` `[batch_n, 256]`
/// DSpark KV planes, ignoring unused padding rows `take..batch_n`.
#[cfg(any(feature = "ace", test))]
pub(crate) fn check_dspark_kv_valid_rows_finite(
    label: &str,
    kv_new: &[u16],
    take: usize,
    batch_n: usize,
) -> Result<(), TtsError> {
    const PLANES: usize = 5 * 2;
    const HD: usize = 256;
    if take > batch_n {
        return Err(TtsError::Internal(format!(
            "{label}: valid row count take={take} exceeds batch_n={batch_n}"
        )));
    }
    let expected = PLANES
        .checked_mul(batch_n)
        .and_then(|v| v.checked_mul(HD))
        .ok_or_else(|| TtsError::Internal(format!("{label}: shape overflow")))?;
    if kv_new.len() < expected {
        return Err(TtsError::Internal(format!(
            "{label}: buffer len {} < expected {expected}",
            kv_new.len()
        )));
    }
    let valid_elems = take * HD;
    for p in 0..PLANES {
        let start = p * batch_n * HD;
        check_f16_slice_finite(label, &kv_new[start..start + valid_elems])?;
    }
    Ok(())
}

/// Convert row-major FP32 `[N, C]` into ANE 4D FP16 `[1, C, 1, N]` (transposed `[C, N]`).
#[inline]
pub fn pack_2d_f32_to_4d_f16(src: &[f32], n: usize, c: usize, dst: &mut [u16]) -> Result<(), String> {
    check_2d_lengths("pack_2d_f32_to_4d_f16", src.len(), dst.len(), n, c)?;
    pack_2d_f32_to_transposed_f16(src, n, c, dst);
    Ok(())
}

/// Convert ANE 4D FP16 `[1, C, 1, N]` (stored `[C, N]`) back into row-major FP32 `[N, C]`.
#[inline]
pub fn unpack_4d_f16_to_2d_f32(src: &[u16], n: usize, c: usize, dst: &mut [f32]) -> Result<(), String> {
    check_2d_lengths("unpack_4d_f16_to_2d_f32", src.len(), dst.len(), n, c)?;
    unpack_transposed_f16_to_2d_f32(src, n, c, dst);
    Ok(())
}

/// Checked wrapper around `f32_slice_to_f16`.
#[inline]
pub fn checked_f32_to_f16(src: &[f32], dst: &mut [u16]) -> Result<(), String> {
    if src.len() != dst.len() {
        return Err(format!(
            "f32_to_f16: length mismatch (src={}, dst={})",
            src.len(),
            dst.len()
        ));
    }
    f32_slice_to_f16(src, dst);
    Ok(())
}

/// Checked wrapper around `f16_slice_to_f32`.
#[inline]
pub fn checked_f16_to_f32(src: &[u16], dst: &mut [f32]) -> Result<(), String> {
    if src.len() != dst.len() {
        return Err(format!(
            "f16_to_f32: length mismatch (src={}, dst={})",
            src.len(),
            dst.len()
        ));
    }
    f16_slice_to_f32(src, dst);
    Ok(())
}

/// Unpack `voice-ace` `ctrl_in` `[N, ctrl_w]` into LM ANE `rope_cos [1, N, 32]`,
/// `rope_sin [1, N, 32]`, and `attn_mask [1, N, cap + N]`.
pub fn unpack_lm_ctrl_to_f16(
    ctrl: &[f32],
    n: usize,
    ctrl_w: usize,
    capacity: usize,
    rope_cos: &mut [u16],
    rope_sin: &mut [u16],
    attn_mask: &mut [u16],
) -> Result<(), String> {
    let mask_w = capacity
        .checked_add(n)
        .ok_or_else(|| "unpack_lm_ctrl_to_f16: mask width overflow".to_string())?;
    let min_cw = 64usize
        .checked_add(mask_w)
        .ok_or_else(|| "unpack_lm_ctrl_to_f16: ctrl width overflow".to_string())?;
    if n == 0 || ctrl_w < min_cw {
        return Err(format!(
            "unpack_lm_ctrl_to_f16: invalid n={n} ctrl_w={ctrl_w} (min {min_cw})"
        ));
    }
    let exp_ctrl = n
        .checked_mul(ctrl_w)
        .ok_or_else(|| "unpack_lm_ctrl_to_f16: ctrl len overflow".to_string())?;
    if ctrl.len() != exp_ctrl
        || rope_cos.len() != n * 32
        || rope_sin.len() != n * 32
        || attn_mask.len() != n * mask_w
    {
        return Err("unpack_lm_ctrl_to_f16: buffer length mismatch".into());
    }
    for r in 0..n {
        let row = &ctrl[r * ctrl_w..(r + 1) * ctrl_w];
        f32_slice_to_f16(&row[0..32], &mut rope_cos[r * 32..(r + 1) * 32]);
        f32_slice_to_f16(&row[32..64], &mut rope_sin[r * 32..(r + 1) * 32]);
        f32_slice_to_f16(
            &row[64..64 + mask_w],
            &mut attn_mask[r * mask_w..(r + 1) * mask_w],
        );
    }
    Ok(())
}

/// Unpack a chunk of length `step` starting at row `off` from a larger `ctrl_in [total_n, ctrl_w]`
/// (used when splitting `n=16` prefill into two `verify_8` passes).
///
/// Past KV already holds `pos..pos+off` after earlier chunks, so those columns are unmasked
/// (`+0.0` FP16 bit pattern `0u16`) while the intra-chunk block slices `[cap+off..cap+off+step]`.
#[allow(clippy::too_many_arguments)]
pub fn unpack_lm_ctrl_chunk_to_f16(
    ctrl: &[f32],
    ctrl_w: usize,
    capacity: usize,
    pos: usize,
    off: usize,
    step: usize,
    rope_cos: &mut [u16],
    rope_sin: &mut [u16],
    attn_mask: &mut [u16],
) -> Result<(), String> {
    const ZERO_F16: u16 = 0;
    let mask_w = capacity
        .checked_add(step)
        .ok_or_else(|| "unpack_lm_ctrl_chunk_to_f16: mask width overflow".to_string())?;
    let end_row = off
        .checked_add(step)
        .ok_or_else(|| "unpack_lm_ctrl_chunk_to_f16: row overflow".to_string())?;
    let end_pos = pos
        .checked_add(off)
        .ok_or_else(|| "unpack_lm_ctrl_chunk_to_f16: pos overflow".to_string())?;
    let min_cw = 64usize
        .checked_add(capacity)
        .and_then(|v| v.checked_add(end_row))
        .ok_or_else(|| "unpack_lm_ctrl_chunk_to_f16: ctrl width overflow".to_string())?;
    if step == 0 || ctrl_w < min_cw || end_pos > capacity {
        return Err("unpack_lm_ctrl_chunk_to_f16: invalid chunk dimensions".into());
    }
    if ctrl.len() < end_row * ctrl_w
        || rope_cos.len() != step * 32
        || rope_sin.len() != step * 32
        || attn_mask.len() != step * mask_w
    {
        return Err("unpack_lm_ctrl_chunk_to_f16: buffer length mismatch".into());
    }
    for r in 0..step {
        let row = &ctrl[(off + r) * ctrl_w..(off + r + 1) * ctrl_w];
        f32_slice_to_f16(&row[0..32], &mut rope_cos[r * 32..(r + 1) * 32]);
        f32_slice_to_f16(&row[32..64], &mut rope_sin[r * 32..(r + 1) * 32]);
        let m_dst = &mut attn_mask[r * mask_w..(r + 1) * mask_w];
        f32_slice_to_f16(&row[64..64 + capacity], &mut m_dst[..capacity]);
        if off > 0 {
            m_dst[pos..end_pos].fill(ZERO_F16);
        }
        f32_slice_to_f16(
            &row[64 + capacity + off..64 + capacity + off + step],
            &mut m_dst[capacity..capacity + step],
        );
    }
    Ok(())
}

/// Unpack `voice-ace` DSpark `ctrl_in` `[N, ctrl_w]` into `rope_cos [1, N, 128]`,
/// `rope_sin [1, N, 128]`, and `attn_mask [1, N, cap + N]`.
pub fn unpack_dspark_ctrl_to_f16(
    ctrl: &[f32],
    n: usize,
    ctrl_w: usize,
    capacity: usize,
    rope_cos: &mut [u16],
    rope_sin: &mut [u16],
    attn_mask: &mut [u16],
) -> Result<(), String> {
    let mask_w = capacity
        .checked_add(n)
        .ok_or_else(|| "unpack_dspark_ctrl_to_f16: mask width overflow".to_string())?;
    let min_cw = 256usize
        .checked_add(mask_w)
        .ok_or_else(|| "unpack_dspark_ctrl_to_f16: ctrl width overflow".to_string())?;
    if n == 0 || ctrl_w < min_cw {
        return Err(format!(
            "unpack_dspark_ctrl_to_f16: invalid n={n} ctrl_w={ctrl_w} (min {min_cw})"
        ));
    }
    if ctrl.len() != n * ctrl_w
        || rope_cos.len() != n * 128
        || rope_sin.len() != n * 128
        || attn_mask.len() != n * mask_w
    {
        return Err("unpack_dspark_ctrl_to_f16: buffer length mismatch".into());
    }
    for r in 0..n {
        let row = &ctrl[r * ctrl_w..(r + 1) * ctrl_w];
        f32_slice_to_f16(&row[0..128], &mut rope_cos[r * 128..(r + 1) * 128]);
        f32_slice_to_f16(&row[128..256], &mut rope_sin[r * 128..(r + 1) * 128]);
        f32_slice_to_f16(
            &row[256..256 + mask_w],
            &mut attn_mask[r * mask_w..(r + 1) * mask_w],
        );
    }
    Ok(())
}

/// Unpack `voice-ace` `gdn_in` (`[3 * (3*6144 + 16*128*128)]` FP32) into 3 ANE
/// conv buffers `[1, 6144, 1, 3]` (transposed) and 3 GDN state buffers `[16, 128, 128]`.
pub fn unpack_gdn_override_to_ane_f16(
    gdn_in: &[f32],
    c_bufs: &mut [Vec<u16>; LM_GDN_LAYERS],
    g_bufs: &mut [Vec<u16>; LM_GDN_LAYERS],
) -> Result<(), String> {
    if gdn_in.len() != LM_GDN_SHARD_ELEMS {
        return Err(format!(
            "unpack_gdn_override_to_ane_f16: len {} != {LM_GDN_SHARD_ELEMS}",
            gdn_in.len()
        ));
    }
    for l in 0..LM_GDN_LAYERS {
        let base = l * LM_GDN_LAYER_ELEMS;
        let conv_src = &gdn_in[base..base + LM_CONV_ELEMS];
        let state_src = &gdn_in[base + LM_CONV_ELEMS..base + LM_GDN_LAYER_ELEMS];
        pack_2d_f32_to_4d_f16(conv_src, LM_CONV_TAPS, LM_CONV_WIDTH, &mut c_bufs[l])?;
        checked_f32_to_f16(state_src, &mut g_bufs[l])?;
    }
    Ok(())
}

/// Pack 3 ANE conv buffers `[1, 6144, 1, 3]` + 3 GDN state buffers `[16, 128, 128]` FP16
/// back into `voice-ace` `gdn_out` (`[3 * (3*6144 + 16*128*128)]` FP32).
pub fn pack_ane_f16_to_gdn_out(
    c_bufs: &[Vec<u16>; LM_GDN_LAYERS],
    g_bufs: &[Vec<u16>; LM_GDN_LAYERS],
    gdn_out: &mut [f32],
) -> Result<(), String> {
    if gdn_out.len() != LM_GDN_SHARD_ELEMS {
        return Err(format!(
            "pack_ane_f16_to_gdn_out: len {} != {LM_GDN_SHARD_ELEMS}",
            gdn_out.len()
        ));
    }
    for l in 0..LM_GDN_LAYERS {
        let base = l * LM_GDN_LAYER_ELEMS;
        let (conv_dst, state_dst) =
            gdn_out[base..base + LM_GDN_LAYER_ELEMS].split_at_mut(LM_CONV_ELEMS);
        unpack_4d_f16_to_2d_f32(&c_bufs[l], LM_CONV_TAPS, LM_CONV_WIDTH, conv_dst)?;
        checked_f16_to_f32(&g_bufs[l], state_dst)?;
    }
    Ok(())
}

/// Scatter newly computed LM KV (`[2, N, 256]` FP16) into KV ring (`[2, cap, 256]` FP16) at `pos..pos+n`.
pub fn scatter_lm_kv_f16(
    k_new: &[u16],
    v_new: &[u16],
    k_buf: &mut [u16],
    v_buf: &mut [u16],
    capacity: usize,
    pos: usize,
    n: usize,
) -> Result<(), String> {
    const HEADS: usize = 2;
    const HD: usize = 256;
    if pos.checked_add(n).is_none_or(|end| end > capacity) {
        return Err("scatter_lm_kv_f16: KV position out of bounds".into());
    }
    if k_new.len() < HEADS * n * HD
        || v_new.len() < HEADS * n * HD
        || k_buf.len() < HEADS * capacity * HD
        || v_buf.len() < HEADS * capacity * HD
    {
        return Err("scatter_lm_kv_f16: buffer length mismatch".into());
    }
    for h in 0..HEADS {
        let src_off = h * n * HD;
        let dst_off = (h * capacity + pos) * HD;
        k_buf[dst_off..dst_off + n * HD].copy_from_slice(&k_new[src_off..src_off + n * HD]);
        v_buf[dst_off..dst_off + n * HD].copy_from_slice(&v_new[src_off..src_off + n * HD]);
    }
    Ok(())
}

/// Scatter `take` valid rows from a `chunk_n`-wide DSpark KV output (`[5, 2, chunk_n, 256]` FP16)
/// into KV bank (`[5, 2, cap, 256]` FP16) at `pos..pos+take`.
#[allow(clippy::too_many_arguments)]
pub fn scatter_dspark_kv_f16(
    k_new: &[u16],
    v_new: &[u16],
    k_buf: &mut [u16],
    v_buf: &mut [u16],
    capacity: usize,
    pos: usize,
    chunk_n: usize,
    take: usize,
) -> Result<(), String> {
    const PLANES: usize = 5 * 2;
    const HD: usize = 256;
    if take > chunk_n || pos.checked_add(take).is_none_or(|end| end > capacity) {
        return Err("scatter_dspark_kv_f16: KV position out of bounds".into());
    }
    if k_new.len() < PLANES * chunk_n * HD
        || v_new.len() < PLANES * chunk_n * HD
        || k_buf.len() < PLANES * capacity * HD
        || v_buf.len() < PLANES * capacity * HD
    {
        return Err("scatter_dspark_kv_f16: buffer length mismatch".into());
    }
    let count = take * HD;
    for p in 0..PLANES {
        let src_off = p * chunk_n * HD;
        let dst_off = (p * capacity + pos) * HD;
        k_buf[dst_off..dst_off + count].copy_from_slice(&k_new[src_off..src_off + count]);
        v_buf[dst_off..dst_off + count].copy_from_slice(&v_new[src_off..src_off + count]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_hal::quant::f16_to_f32;

    #[test]
    fn pack_unpack_4d_f16_roundtrips_cleanly() {
        for &(n, c) in &[(1, 16), (4, 6), (8, 32), (9, 19)] {
            let src: Vec<f32> = (0..n * c)
                .map(|i| ((i % 41) as f32 - 20.0) * 0.25)
                .collect();
            let mut f16_buf = vec![0u16; n * c];
            let mut dst = vec![0.0f32; n * c];
            pack_2d_f32_to_4d_f16(&src, n, c, &mut f16_buf).unwrap();
            for r in 0..n {
                for ch in 0..c {
                    assert_eq!(f16_to_f32(f16_buf[ch * n + r]), src[r * c + ch]);
                }
            }
            unpack_4d_f16_to_2d_f32(&f16_buf, n, c, &mut dst).unwrap();
            assert_eq!(src, dst);
        }
    }

    #[test]
    fn layout_helpers_return_err_instead_of_panicking() {
        let src = [1.0f32; 4];
        let mut dst = [0u16; 4];
        assert!(pack_2d_f32_to_4d_f16(&src, 0, 4, &mut dst).is_err());
        assert!(pack_2d_f32_to_4d_f16(&src, 2, 3, &mut dst).is_err());
        assert!(checked_f32_to_f16(&src, &mut [0u16; 2]).is_err());
        assert!(unpack_4d_f16_to_2d_f32(&dst, 4, 0, &mut [0.0f32; 4]).is_err());
        assert!(unpack_gdn_override_to_ane_f16(
            &[0.0f32; 8],
            &mut std::array::from_fn(|_| vec![0u16; 1]),
            &mut std::array::from_fn(|_| vec![0u16; 1])
        )
        .is_err());
        assert!(scatter_lm_kv_f16(&[], &[], &mut [], &mut [], 4, 3, 2).is_err());
    }

    #[test]
    fn gdn_override_pack_unpack_roundtrips_conv_transpose_and_state() {
        let mut gdn_in = vec![0.0f32; LM_GDN_SHARD_ELEMS];
        for (i, v) in gdn_in.iter_mut().enumerate() {
            *v = ((i % 97) as f32 - 48.0) * 0.125;
        }
        let mut c_bufs = std::array::from_fn(|_| vec![0u16; LM_CONV_ELEMS]);
        let mut g_bufs = std::array::from_fn(|_| vec![0u16; LM_GDN_STATE_ELEMS]);
        unpack_gdn_override_to_ane_f16(&gdn_in, &mut c_bufs, &mut g_bufs).unwrap();
        let mut gdn_out = vec![0.0f32; LM_GDN_SHARD_ELEMS];
        pack_ane_f16_to_gdn_out(&c_bufs, &g_bufs, &mut gdn_out).unwrap();
        assert_eq!(gdn_in, gdn_out);
    }

    #[test]
    fn unpack_lm_ctrl_chunk_unmasks_previous_chunk_positions() {
        let cap = 32;
        let ctrl_w = 64 + cap + 16;
        let mut ctrl = vec![-1000.0f32; 16 * ctrl_w];
        for r in 0..16 {
            let row = &mut ctrl[r * ctrl_w..(r + 1) * ctrl_w];
            for i in 0..32 {
                row[i] = 0.5;
                row[32 + i] = -0.25;
            }
            row[64 + cap + r] = 0.0;
        }
        let mut rcos = vec![0u16; 8 * 32];
        let mut rsin = vec![0u16; 8 * 32];
        let mut mask = vec![0u16; 8 * (cap + 8)];
        let pos = 4;
        unpack_lm_ctrl_chunk_to_f16(&ctrl, ctrl_w, cap, pos, 8, 8, &mut rcos, &mut rsin, &mut mask)
            .unwrap();
        assert_eq!(f16_to_f32(rcos[0]), 0.5);
        assert_eq!(f16_to_f32(rsin[0]), -0.25);
        for &val in &mask[pos..pos + 8] {
            assert_eq!(val, 0);
        }
        for r in 0..8 {
            assert_eq!(mask[r * (cap + 8) + cap + r], 0);
        }
    }

    #[test]
    fn check_f16_slice_finite_accepts_normals_and_rejects_inf_nan() {
        let valid = [0x0000u16, 0x8000, 0x0001, 0x3C00, 0x7BFF, 0xFBFF];
        assert!(check_f16_slice_finite("ok", &valid).is_ok());

        for &(label, bad) in &[
            ("pos_inf", [0x3C00u16, 0x7C00]),
            ("neg_inf", [0x3C00u16, 0xFC00]),
            ("qnan", [0x3C00u16, 0x7E00]),
            ("snan", [0x3C00u16, 0x7C01]),
        ] {
            let err = check_f16_slice_finite(label, &bad).expect_err("must reject non-finite FP16");
            assert!(matches!(err, TtsError::Internal(_)));
            assert!(err.to_string().contains(label));
        }
    }

    #[test]
    fn check_dspark_kv_valid_rows_ignores_padding_and_catches_first_and_last_plane() {
        const PLANES: usize = 10;
        const BATCH_N: usize = 4;
        const HD: usize = 256;

        for take in 1..=BATCH_N {
            let mut kv = vec![0x3C00u16; PLANES * BATCH_N * HD];
            // Poison all padding rows `take..BATCH_N` across every plane.
            for p in 0..PLANES {
                for row in take..BATCH_N {
                    let off = (p * BATCH_N + row) * HD;
                    kv[off] = 0x7E00; // NaN
                    kv[off + 1] = 0x7C00; // +Inf
                    kv[off + 2] = 0xFC00; // -Inf
                }
            }
            assert!(
                check_dspark_kv_valid_rows_finite("kv_pad_ok", &kv, take, BATCH_N).is_ok(),
                "padding rows must be ignored for take={take}"
            );

            // Corrupt first plane valid row -> must fail.
            let mut bad_first = kv.clone();
            bad_first[(take - 1) * HD + 7] = 0x7E00;
            assert!(check_dspark_kv_valid_rows_finite("kv_first", &bad_first, take, BATCH_N).is_err());

            // Corrupt last plane valid row -> must fail.
            let mut bad_last = kv;
            bad_last[((PLANES - 1) * BATCH_N + (take - 1)) * HD + HD - 1] = 0xFC00;
            assert!(check_dspark_kv_valid_rows_finite("kv_last", &bad_last, take, BATCH_N).is_err());
        }
        assert!(check_dspark_kv_valid_rows_finite("kv_bad_take", &[0u16; 10240], 5, 4).is_err());
    }

    #[test]
    fn scatter_kv_helpers_copy_exact_valid_rows() {
        let cap = 16;
        let mut k_buf = vec![0u16; 2 * cap * 256];
        let mut v_buf = vec![0u16; 2 * cap * 256];
        let k_new: Vec<u16> = (0..2 * 2 * 256).map(|i| (i + 1) as u16).collect();
        let v_new: Vec<u16> = (0..2 * 2 * 256).map(|i| (i + 5000) as u16).collect();
        scatter_lm_kv_f16(&k_new, &v_new, &mut k_buf, &mut v_buf, cap, 3, 2).unwrap();
        assert_eq!(k_buf[3 * 256], k_new[0]);
        assert_eq!(k_buf[(cap + 3) * 256], k_new[2 * 256]);
        assert_eq!(v_buf[(cap + 4) * 256 + 255], v_new[4 * 256 - 1]);

        let mut dk_buf = vec![0u16; 10 * cap * 256];
        let mut dv_buf = vec![0u16; 10 * cap * 256];
        let dk_new: Vec<u16> = (0..10 * 4 * 256).map(|i| (i % 60000 + 1) as u16).collect();
        let dv_new: Vec<u16> = (0..10 * 4 * 256).map(|i| (i % 60000 + 7) as u16).collect();
        scatter_dspark_kv_f16(&dk_new, &dv_new, &mut dk_buf, &mut dv_buf, cap, 5, 4, 2).unwrap();
        assert_eq!(dk_buf[5 * 256], dk_new[0]);
        assert_eq!(dk_buf[6 * 256], dk_new[256]);
        assert_eq!(dk_buf[7 * 256], 0);
        assert_eq!(dk_buf[(9 * cap + 5) * 256], dk_new[9 * 4 * 256]);
    }
}
