//! Deterministic SplitMix64 PRNG primitive shared across sampling and diffusion noise.

pub const SPLITMIX64_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic SplitMix64 PRNG shared across sampling and Gaussian noise generation.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    pub state: u64,
}

impl SplitMix64 {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(SPLITMIX64_GAMMA),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        self.state = self.state.wrapping_add(SPLITMIX64_GAMMA);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_uniform_open(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    /// Draw a Box-Muller pair `[z0, z1]` of standard normal `N(0, 1)` samples as `(cos, sin)`.
    #[inline]
    pub fn next_normal_pair_f32(&mut self) -> [f32; 2] {
        let u1 = self.next_uniform_open();
        let u2 = self.next_uniform_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (std::f64::consts::TAU * u2).sin_cos();
        [(r * c) as f32, (r * s) as f32]
    }

    /// Fill `dst` with Box-Muller standard normal `N(0, 1)` samples drawn in `[cos, sin]` pairs.
    #[inline]
    pub fn fill_normal_f32(&mut self, dst: &mut [f32]) {
        let (pairs, rem) = dst.as_chunks_mut::<2>();
        for pair in pairs {
            *pair = self.next_normal_pair_f32();
        }
        if let Some(last) = rem.first_mut() {
            *last = self.next_normal_pair_f32()[0];
        }
    }
}
