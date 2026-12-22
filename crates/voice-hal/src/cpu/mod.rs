//! Layer-0 CPU compute kernels, quantization formats, and repack cache.

pub mod f16_kernels;
pub mod kleidiai;
pub mod neon_attn;
pub mod ops;
pub mod quant;
pub mod repack;
pub mod row_q8;
