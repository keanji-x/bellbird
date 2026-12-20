//! Rotary positional embedding tables (`RopeTable` and `LongRopeTable`).

pub use voice_hal::ops::RopeTable;

/// Precomputed LongRoPE cos/sin table (`MiniCPMLongRoPE`) with frequency extension factors and
/// scaling factor for long-context rotary embeddings.
#[derive(Debug, Clone)]
pub struct LongRopeTable {
    pub head_dim: usize,
    pub max_seq: usize,
    pub cos: Vec<f32>, // [max_seq, head_dim / 2]
    pub sin: Vec<f32>, // [max_seq, head_dim / 2]
}

impl LongRopeTable {
    pub fn new(
        head_dim: usize,
        max_seq: usize,
        theta: f32,
        max_position_embeddings: usize,
        original_max_position_embeddings: usize,
        short_factor: &[f32],
    ) -> Self {
        let half = head_dim / 2;
        let scale = (max_position_embeddings as f64)
            / (original_max_position_embeddings.max(2) as f64);
        let scaling_factor = (1.0
            + scale.ln() / (original_max_position_embeddings.max(2) as f64).ln())
        .sqrt() as f32;

        let mut inv_freq = vec![0.0f32; half];
        for (i, slot) in inv_freq.iter_mut().enumerate() {
            let ext = short_factor.get(i).copied().unwrap_or(1.0);
            let base_inv = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
            *slot = base_inv / ext;
        }

        let mut cos = vec![0.0f32; max_seq * half];
        let mut sin = vec![0.0f32; max_seq * half];
        for pos in 0..max_seq {
            let p = pos as f32;
            let row = pos * half;
            for i in 0..half {
                let angle = p * inv_freq[i];
                cos[row + i] = angle.cos() * scaling_factor;
                sin[row + i] = angle.sin() * scaling_factor;
            }
        }
        Self {
            head_dim,
            max_seq,
            cos,
            sin,
        }
    }

    /// Fill full-width `[cos_half, cos_half]` and `[sin_half, sin_half]` (`head_dim` elements)
    /// at sequence position `pos` for external split-half RoPE accelerators (e.g. QNN HTP LM shards).
    #[inline]
    pub fn fill_cos_sin_full(&self, pos: usize, cos_out: &mut [f32], sin_out: &mut [f32]) {
        let half = self.head_dim / 2;
        debug_assert!(pos < self.max_seq);
        debug_assert_eq!(cos_out.len(), self.head_dim);
        debug_assert_eq!(sin_out.len(), self.head_dim);
        let base = pos * half;
        cos_out[..half].copy_from_slice(&self.cos[base..base + half]);
        cos_out[half..self.head_dim].copy_from_slice(&self.cos[base..base + half]);
        sin_out[..half].copy_from_slice(&self.sin[base..base + half]);
        sin_out[half..self.head_dim].copy_from_slice(&self.sin[base..base + half]);
    }

    /// Apply split-half LongRoPE in-place to `num_heads` contiguous heads at `pos`.
    #[inline]
    pub fn apply_inplace(&self, vec: &mut [f32], num_heads: usize, pos: usize) {
        let half = self.head_dim / 2;
        debug_assert!(pos < self.max_seq);
        debug_assert_eq!(vec.len(), num_heads * self.head_dim);
        let c = &self.cos[pos * half..(pos + 1) * half];
        let s = &self.sin[pos * half..(pos + 1) * half];
        for h in 0..num_heads {
            let head = &mut vec[h * self.head_dim..(h + 1) * self.head_dim];
            for i in 0..half {
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * c[i] - x1 * s[i];
                head[i + half] = x1 * c[i] + x0 * s[i];
            }
        }
    }
}
