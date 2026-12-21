//! Quantized linear weight and biased linear projection primitives.

use voice_contract::TtsError;
use voice_hal::kleidiai::RepackedQ4View;
use voice_hal::quant::CanonicalQ8G32View;

use crate::backend::Q4ComputeBackend;

/// Zero-copy linear weight dispatch (`Q4_0_G32` repacked or `Q8_0_G32` canonical).
#[derive(Clone, Copy)]
pub enum LinearWeight<'a> {
    Q4(RepackedQ4View<'a>),
    Q8(CanonicalQ8G32View<'a>),
}

impl<'a> LinearWeight<'a> {
    #[inline]
    pub fn n(&self) -> usize {
        match self {
            Self::Q4(v) => v.n(),
            Self::Q8(v) => v.n,
        }
    }

    #[inline]
    pub fn k(&self) -> usize {
        match self {
            Self::Q4(v) => v.k(),
            Self::Q8(v) => v.k,
        }
    }

    #[inline]
    pub fn matches(&self, rows: usize, cols: usize) -> bool {
        self.n() == rows && self.k() == cols && rows > 0 && cols > 0
    }

    #[inline]
    pub fn matmul<B: Q4ComputeBackend + ?Sized>(
        &self,
        backend: &B,
        m: usize,
        lhs: &[f32],
        dst: &mut [f32],
    ) {
        match *self {
            Self::Q4(v) => backend.matmul_q4_g32(m, lhs, v, dst),
            Self::Q8(v) => backend.matmul_q8_g32(m, lhs, v, dst),
        }
    }
}

/// Quantized linear projection with an additive FP32 bias vector of length `weight.n()`.
pub struct BiasedLinear<'a> {
    pub weight: LinearWeight<'a>,
    pub bias: Vec<f32>,
}

impl<'a> BiasedLinear<'a> {
    pub fn new(name: &str, weight: LinearWeight<'a>, bias: Vec<f32>) -> Result<Self, TtsError> {
        if bias.len() != weight.n() {
            return Err(TtsError::InvalidModel(format!(
                "{name} bias len {} != weight n {}",
                bias.len(),
                weight.n()
            )));
        }
        Ok(Self { weight, bias })
    }

    #[inline]
    pub fn forward<B: Q4ComputeBackend + ?Sized>(
        &self,
        backend: &B,
        m: usize,
        lhs: &[f32],
        dst: &mut [f32],
    ) {
        let n = self.weight.n();
        self.weight.matmul(backend, m, lhs, dst);
        for row in 0..m {
            let r = &mut dst[row * n..(row + 1) * n];
            for j in 0..n {
                r[j] += self.bias[j];
            }
        }
    }
}
