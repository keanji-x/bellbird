//! Zero-copy token embedding table primitive supporting `F16` and `Q8_0_G32` rows.

use voice_contract::TtsError;
use voice_hal::quant::{f16_to_f32, CanonicalQ8G32View};

/// Zero-copy embedding table supporting `F16` and `Q8_0_G32` rows.
#[derive(Clone, Copy)]
pub enum EmbeddingTable<'a> {
    F16 {
        rows: usize,
        dim: usize,
        bytes: &'a [u8],
    },
    Q8(CanonicalQ8G32View<'a>),
}

impl<'a> EmbeddingTable<'a> {
    /// Construct and validate an `F16` embedding table from raw row-major bytes.
    pub fn from_f16_bytes(
        name: &str,
        rows: usize,
        dim: usize,
        bytes: &'a [u8],
    ) -> Result<Self, TtsError> {
        if rows == 0 || dim == 0 {
            return Err(TtsError::InvalidModel(format!(
                "embedding {name} has empty shape [{rows}, {dim}]"
            )));
        }
        if rows.checked_mul(dim).and_then(|n| n.checked_mul(2)) != Some(bytes.len()) {
            return Err(TtsError::InvalidModel(format!(
                "truncated F16 embedding {name}"
            )));
        }
        Ok(Self::F16 { rows, dim, bytes })
    }

    /// Construct a `Q8_0_G32` embedding table from a validated canonical view.
    #[inline]
    pub fn from_q8(view: CanonicalQ8G32View<'a>) -> Self {
        Self::Q8(view)
    }

    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::F16 { rows, .. } => *rows,
            Self::Q8(v) => v.n,
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        match self {
            Self::F16 { dim, .. } => *dim,
            Self::Q8(v) => v.k,
        }
    }

    /// Strict bounds-checked embedding lookup (`idx < rows` and `dst.len() == dim`), failing fast
    /// with [`TtsError::InvalidArgument`] on any out-of-range token ID or dimension mismatch.
    #[inline]
    pub fn lookup(&self, idx: usize, dst: &mut [f32]) -> Result<(), TtsError> {
        let rows = self.rows();
        let dim = self.dim();
        if idx >= rows {
            return Err(TtsError::InvalidArgument(format!(
                "token id {idx} out of range (rows={rows})"
            )));
        }
        if dst.len() != dim {
            return Err(TtsError::InvalidArgument(format!(
                "embedding destination length {} != dim {dim}",
                dst.len()
            )));
        }
        match *self {
            Self::F16 { bytes, .. } => {
                let start = idx * dim * 2;
                let row = &bytes[start..start + dim * 2];
                for (d, &ch) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
                    *d = f16_to_f32(u16::from_le_bytes(ch));
                }
            }
            Self::Q8(v) => v.dequantize_row(idx, dst),
        }
        Ok(())
    }

    /// Clamped & scaled lookup (`id = idx.min(rows - 1)`, `dst *= scale`) matching VoxCPM semantics.
    #[inline]
    pub fn lookup_clamped_scaled(&self, idx: usize, scale: f32, dst: &mut [f32]) {
        assert!(self.rows() > 0, "cannot lookup into empty embedding table");
        let id = idx.min(self.rows() - 1);
        assert_eq!(dst.len(), self.dim(), "embedding destination length mismatch");
        match *self {
            Self::F16 { dim, bytes, .. } => {
                let start = id * dim * 2;
                let row = &bytes[start..start + dim * 2];
                for (d, &ch) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
                    *d = f16_to_f32(u16::from_le_bytes(ch)) * scale;
                }
            }
            Self::Q8(v) => {
                v.dequantize_row(id, dst);
                for x in dst.iter_mut() {
                    *x *= scale;
                }
            }
        }
    }
}
