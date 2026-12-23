//! Threefry Gaussian noise, varlen masked DiT packing, and multi-window AB3 flow renderer.

use serde::{Deserialize, Serialize};
use voice_contract::{CancelToken, TtsError};
use crate::{
    assets::AceAssets,
    config::{AceConfig, ShortDitMeta, DIT_HIDDEN_DIM, LATENT_DIM, MAX_TENSOR_LEN, MUSIC_EMB_DIM, TIME_ROWS},
    invalid, Flash,
};

pub const VARLEN_AUDIO_ROW_MULT: usize = 37;
const BASE_FLOW_SHARDS: [&str; 6] = ["front_cond", "front_step", "dit0", "dit1", "dit2", "tail"];
const THREEFRY_PARITY: u32 = 0x1BD1_1BDA;

/// Subgraph IDs for one DiT flow window group (long default or `*_s<frames>` short window).
#[derive(Debug, Clone)]
pub(crate) struct FlowShards {
    names: [String; 6],
}

impl FlowShards {
    pub(crate) fn long() -> Self {
        Self { names: BASE_FLOW_SHARDS.map(str::to_string) }
    }
    pub(crate) fn short_for(cfg: &AceConfig, sd: &ShortDitMeta) -> Self {
        if sd.frames == cfg.frames {
            // ace-v3 dual-text mode shares primary front_cond / front_step to save 46 MB & CDSP VA.
            Self {
                names: [
                    "front_cond".to_string(),
                    "front_step".to_string(),
                    format!("dit0_s{}", sd.frames),
                    format!("dit1_s{}", sd.frames),
                    format!("dit2_s{}", sd.frames),
                    format!("tail_s{}", sd.frames),
                ],
            }
        } else {
            Self { names: BASE_FLOW_SHARDS.map(|id| format!("{id}_s{}", sd.frames)) }
        }
    }
    pub(crate) fn as_refs(&self) -> [&str; 6] {
        std::array::from_fn(|i| self.names[i].as_str())
    }
    fn front_cond(&self) -> &str { &self.names[0] }
    fn front_step(&self) -> &str { &self.names[1] }
    fn dit0(&self) -> &str { &self.names[2] }
    fn dit1(&self) -> &str { &self.names[3] }
    fn dit2(&self) -> &str { &self.names[4] }
    fn tail(&self) -> &str { &self.names[5] }
}

/// Multi-window latent overlap in frames (`32` for `frames <= 256` -> 16 locked + 16 redo blend).
pub(crate) fn window_overlap(frames: usize) -> usize {
    if frames <= 256 {
        32.min(frames / 2)
    } else {
        (frames / 2).min(256)
    }
}
const THREEFRY_ROTS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];

extern "C" {
    fn erf(x: f64) -> f64;
}

fn checked_buf(a: usize, b: usize) -> Result<usize, TtsError> {
    a.checked_mul(b).filter(|&n| n <= MAX_TENSOR_LEN).ok_or_else(|| invalid("flow buffer size overflow"))
}

/// Exact inverse error function matching upstream `render.cpp:inverse_erf` (Newton-refined via libm `erf`).
pub fn inverse_erf(input: f32) -> f32 {
    let x = input as f64;
    let log1 = (-(x * x)).ln_1p();
    let first = 2.0 / (std::f64::consts::PI * 0.147) + log1 * 0.5;
    let mut val = ((first * first - log1 / 0.147).sqrt() - first).max(0.0).sqrt().copysign(x);
    for _ in 0..6 {
        let deriv = std::f64::consts::FRAC_2_SQRT_PI * (-(val * val)).exp();
        if deriv > 0.0 { val -= (unsafe { erf(val) } - x) / deriv; }
    }
    val as f32
}

/// Deterministic ACE Threefry Gaussian noise matching upstream `render.cpp:noise`.
pub fn threefry_noise(frames: usize, seed: u64) -> Result<Vec<f32>, TtsError> {
    if frames == 0 { return Err(invalid("frames must be > 0")); }
    let (half, high, low) = (checked_buf(frames, LATENT_DIM)? / 2, (seed >> 32) as u32, seed as u32);
    let keys = [high, low, high ^ low ^ THREEFRY_PARITY];
    let (upper, inv_2_32, sqrt2) = (f32::from_bits(1.0_f32.to_bits() - 1), 2.0_f32.powi(-32), std::f32::consts::SQRT_2);
    let mut out = vec![0.0f32; 2 * half];
    for i in 0..half {
        let (mut left, mut right) = ((i as u32).wrapping_add(high), ((i + half) as u32).wrapping_add(low));
        for block in 0..5 {
            for &shift in &THREEFRY_ROTS[block % 2] { left = left.wrapping_add(right); right = left ^ right.rotate_left(shift); }
            left = left.wrapping_add(keys[(block + 1) % 3]);
            right = right.wrapping_add(keys[(block + 2) % 3]).wrapping_add((block + 1) as u32);
        }
        for (side, word) in [left, right].into_iter().enumerate() {
            let u = ((word as f32) * inv_2_32).min(upper) * 2.0 - upper;
            out[i + side * half] = inverse_erf(u) * sqrt2;
        }
    }
    Ok(out)
}

/// Build `[dit_seq]` mask: `1.0` on `[pad_left .. dit_seq - pad_right)`, `0.0` outside.
pub fn build_valid_mask(dit_seq: usize, pad_left: usize, pad_right: usize) -> Result<Vec<f32>, TtsError> {
    if dit_seq == 0 || dit_seq > MAX_TENSOR_LEN { return Err(invalid("dit_seq out of bounds")); }
    let pads = pad_left.checked_add(pad_right).ok_or_else(|| invalid("padding overflow"))?;
    let end = dit_seq.checked_sub(pad_right).filter(|_| pads <= dit_seq).ok_or_else(|| invalid("padding exceeds dit_seq"))?;
    let mut mask = vec![0.0f32; dit_seq];
    mask[pad_left..end].fill(1.0);
    Ok(mask)
}

/// Fill `[TIME_ROWS, LATENT_DIM]` sinusoidal timestep embedding (`[cos; sin]`) for scalar `t`.
pub fn fill_time_embed(dst: &mut [f32], t: f32) -> Result<(), TtsError> {
    let expected = TIME_ROWS * LATENT_DIM;
    if dst.len() != expected {
        return Err(invalid(format!(
            "fill_time_embed expected {expected} floats, got {}",
            dst.len()
        )));
    }
    let base = -(10000.0_f32.ln()) / (LATENT_DIM as f32);
    for i in 0..LATENT_DIM {
        let theta = t * (base * i as f32).exp();
        (dst[i], dst[LATENT_DIM + i]) = (theta.cos(), theta.sin());
    }
    Ok(())
}

/// Maximum permitted DiT diffusion steps per window (matches `voice-service`).
pub const MAX_DIT_STEPS: usize = 64;
/// DiT cache mode: legacy uniform AB3+RK2 (`0..=2`), low-`t` power grid without RK2 (`3`),
/// or low-`t` power grid without RK2 plus damped 1st-order TaylorSeer on `(dit0, dit1)` (`4`).
pub const DIT_CACHE_POWER_GRID_NO_CACHE: u32 = 3;
pub const DIT_CACHE_POWER_GRID_TAYLOR_SEER: u32 = 4;
const TAYLOR_DAMP_D0: f32 = 0.75;
const TAYLOR_DAMP_D1: f32 = 0.65;
const MIN_TAYLOR_DT: f64 = 1e-7;

/// Semantic rendering quality tier requested by UI/CLI and mapped by manifest `render_profiles`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityProfile {
    Fast,
    Balanced,
    Studio,
}

impl QualityProfile {
    pub fn parse_str(raw: &str) -> Result<Self, TtsError> {
        match raw {
            "fast" => Ok(Self::Fast),
            "balanced" => Ok(Self::Balanced),
            "studio" => Ok(Self::Studio),
            other => Err(invalid(format!(
                "unknown quality_profile {other:?} (expected fast, balanced, or studio)"
            ))),
        }
    }

    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Balanced => "balanced",
            Self::Studio => "studio",
        }
    }
}

/// Time discretization grid for the DiT flow ODE solver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum TimeGrid {
    Uniform {},
    Power { gamma: f64 },
    Explicit { timesteps: Vec<f32> },
}

/// Orthogonal DiT residual caching strategy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum FlowCachePolicy {
    None {},
    ReuseDit1Odd {},
    ReuseDit1Interior {},
    TaylorSeerDit01 {
        min_steps: usize,
        skip_steps: Vec<usize>,
        damp_d0: f32,
        damp_d1: f32,
    },
}

/// Orthogonal solver specification replacing overloaded `dit_cache: u32` inside the solver core.
#[derive(Debug, Clone, PartialEq)]
pub struct FlowSolverSpec {
    pub steps: usize,
    pub grid: TimeGrid,
    pub use_rk2: bool,
    pub cache: FlowCachePolicy,
}

impl FlowSolverSpec {
    /// Runtime validation allowing reduced `steps` overrides (e.g., `Fast` profile with `dit_steps=3`).
    pub fn validate(&self) -> Result<(), TtsError> {
        self.build_time_grid()?;
        if let FlowCachePolicy::TaylorSeerDit01 {
            min_steps,
            skip_steps,
            damp_d0,
            damp_d1,
        } = &self.cache
        {
            if *min_steps < 3 || *min_steps > MAX_DIT_STEPS {
                return Err(invalid(format!(
                    "taylor_seer min_steps {min_steps} must be within 3..={MAX_DIT_STEPS}"
                )));
            }
            if skip_steps.is_empty() || skip_steps.len() > MAX_DIT_STEPS {
                return Err(invalid(format!(
                    "taylor_seer skip_steps len {} must be within 1..={MAX_DIT_STEPS}",
                    skip_steps.len()
                )));
            }
            for (idx, &s) in skip_steps.iter().enumerate() {
                if !(2..MAX_DIT_STEPS).contains(&s) {
                    return Err(invalid(format!(
                        "taylor_seer skip step {s} must be within 2..{}",
                        MAX_DIT_STEPS
                    )));
                }
                if skip_steps[..idx].contains(&s) {
                    return Err(invalid(format!(
                        "taylor_seer skip_steps contains duplicate step {s}"
                    )));
                }
            }
            if !damp_d0.is_finite() || !(0.0..=2.0).contains(damp_d0) {
                return Err(invalid(format!(
                    "taylor_seer damp_d0 {damp_d0} must be finite and within 0.0..=2.0"
                )));
            }
            if !damp_d1.is_finite() || !(0.0..=2.0).contains(damp_d1) {
                return Err(invalid(format!(
                    "taylor_seer damp_d1 {damp_d1} must be finite and within 0.0..=2.0"
                )));
            }
        }
        Ok(())
    }

    /// Strict validation for manifest-declared profiles: rejects unreachable `skip_steps` and
    /// `min_steps > steps` so dead cache configurations fail fast at load time.
    pub fn validate_declared_profile(&self) -> Result<(), TtsError> {
        self.validate()?;
        if let FlowCachePolicy::TaylorSeerDit01 {
            min_steps,
            skip_steps,
            ..
        } = &self.cache
        {
            if *min_steps > self.steps {
                return Err(invalid(format!(
                    "taylor_seer min_steps {min_steps} exceeds declared steps {}",
                    self.steps
                )));
            }
            for &s in skip_steps {
                if s >= self.steps {
                    return Err(invalid(format!(
                        "taylor_seer skip step {s} is unreachable for declared steps {}",
                        self.steps
                    )));
                }
            }
        }
        Ok(())
    }

    /// Build strictly descending finite time grid `t_0 = 1.0 > ... > t_N = 0.0` for this spec.
    pub fn build_time_grid(&self) -> Result<Vec<f32>, TtsError> {
        let steps = self.steps;
        if steps == 0 || steps > MAX_DIT_STEPS {
            return Err(invalid(format!(
                "steps {steps} must be within 1..={MAX_DIT_STEPS}"
            )));
        }
        let grid: Vec<f32> = match &self.grid {
            TimeGrid::Explicit { timesteps } => {
                if timesteps.len() != steps + 1 {
                    return Err(invalid(format!(
                        "explicit time grid length {} must equal steps + 1 ({})",
                        timesteps.len(),
                        steps + 1
                    )));
                }
                timesteps.clone()
            }
            TimeGrid::Uniform {} | TimeGrid::Power { .. } => {
                let gamma = if let TimeGrid::Power { gamma } = &self.grid {
                    if !gamma.is_finite() || !(0.1..=8.0).contains(gamma) {
                        return Err(invalid(format!(
                            "power grid gamma {gamma} must be finite and within 0.1..=8.0"
                        )));
                    }
                    Some(*gamma)
                } else {
                    None
                };
                (0..=steps)
                    .map(|k| {
                        if k == 0 {
                            1.0
                        } else if k == steps {
                            0.0
                        } else {
                            let u = 1.0 - k as f64 / steps as f64;
                            gamma.map_or(u, |g| u.powf(g)) as f32
                        }
                    })
                    .collect()
            }
        };
        if grid.first().copied() != Some(1.0)
            || grid.last().copied() != Some(0.0)
            || !grid.iter().all(|v| v.is_finite())
            || !grid.windows(2).all(|w| w[0] > w[1])
        {
            return Err(invalid(
                "time grid must be finite and strictly descending from 1.0 to 0.0",
            ));
        }
        Ok(grid)
    }

    pub fn nfe_per_window(&self) -> Result<usize, TtsError> {
        if self.use_rk2 {
            self.steps
                .checked_add(1)
                .ok_or_else(|| invalid("dit_steps overflow"))
        } else {
            Ok(self.steps)
        }
    }

    pub fn should_reuse_at(&self, step: usize) -> bool {
        match &self.cache {
            FlowCachePolicy::None {} => false,
            FlowCachePolicy::ReuseDit1Odd {} => {
                step >= 2 && step % 2 == 1 && step + 1 < self.steps
            }
            FlowCachePolicy::ReuseDit1Interior {} => step >= 2 && step + 1 < self.steps,
            FlowCachePolicy::TaylorSeerDit01 {
                min_steps,
                skip_steps,
                ..
            } => self.steps >= *min_steps && skip_steps.contains(&step),
        }
    }

    pub fn will_reuse_after(&self, step: usize) -> bool {
        ((step + 1)..self.steps).any(|s| self.should_reuse_at(s))
    }

    /// Map legacy `(steps, dit_cache)` (`0..=4`) bit-exactly into an orthogonal [`FlowSolverSpec`].
    pub fn from_legacy(steps: usize, cache_mode: u32) -> Result<Self, TtsError> {
        let spec = match cache_mode {
            0 => Self {
                steps,
                grid: TimeGrid::Uniform {},
                use_rk2: true,
                cache: FlowCachePolicy::None {},
            },
            1 => Self {
                steps,
                grid: TimeGrid::Uniform {},
                use_rk2: true,
                cache: FlowCachePolicy::ReuseDit1Odd {},
            },
            2 => Self {
                steps,
                grid: TimeGrid::Uniform {},
                use_rk2: true,
                cache: FlowCachePolicy::ReuseDit1Interior {},
            },
            DIT_CACHE_POWER_GRID_NO_CACHE => Self {
                steps,
                grid: TimeGrid::Power {
                    gamma: power_grid_gamma(steps),
                },
                use_rk2: false,
                cache: FlowCachePolicy::None {},
            },
            DIT_CACHE_POWER_GRID_TAYLOR_SEER => Self {
                steps,
                grid: TimeGrid::Power {
                    gamma: power_grid_gamma(steps),
                },
                use_rk2: false,
                cache: FlowCachePolicy::TaylorSeerDit01 {
                    min_steps: 4,
                    skip_steps: vec![2],
                    damp_d0: TAYLOR_DAMP_D0,
                    damp_d1: TAYLOR_DAMP_D1,
                },
            },
            other => {
                return Err(invalid(format!(
                    "unsupported dit_cache mode {other} (expected 0..=4)"
                )));
            }
        };
        spec.validate()?;
        Ok(spec)
    }
}

/// Power-grid exponent concentrating evaluations near `t -> 0` where flow curvature peaks.
pub fn power_grid_gamma(steps: usize) -> f64 {
    if steps >= 6 { 1.5 } else { 1.4 }
}

struct ResidualSlot {
    t: f32,
    data: Vec<f32>,
}

/// Two-slot residual history `(prev, curr)` for damped 1st-order TaylorSeer extrapolation.
struct TwoSlotResidualHistory {
    prev: Option<ResidualSlot>,
    curr: Option<ResidualSlot>,
}

impl TwoSlotResidualHistory {
    fn new() -> Self {
        Self { prev: None, curr: None }
    }

    fn clear(&mut self) {
        self.prev = None;
        self.curr = None;
    }

    fn is_empty(&self) -> bool {
        self.prev.is_none() && self.curr.is_none()
    }

    fn record_diff(&mut self, t: f32, out: &[f32], base: &[f32]) {
        let mut data = match self.prev.take() {
            Some(mut slot) if slot.data.len() == out.len() => {
                slot.data.clear();
                slot.data
            }
            _ => Vec::with_capacity(out.len()),
        };
        data.extend(out.iter().zip(base).map(|(a, b)| a - b));
        self.prev = self.curr.take();
        self.curr = Some(ResidualSlot { t, data });
    }

    fn extrapolate_ratio(&self, t: f32) -> Option<f32> {
        let (prev, curr) = (self.prev.as_ref()?, self.curr.as_ref()?);
        let denom = curr.t as f64 - prev.t as f64;
        if !denom.is_finite() || denom.abs() < MIN_TAYLOR_DT {
            return None;
        }
        let ratio = ((t as f64 - curr.t as f64) / denom) as f32;
        ratio.is_finite().then_some(ratio)
    }

    fn extrapolate_add(&self, base: &[f32], ratio: f32, alpha: f32) -> Option<Vec<f32>> {
        let (prev, curr) = (self.prev.as_ref()?, self.curr.as_ref()?);
        if prev.data.len() != base.len() || curr.data.len() != base.len() {
            return None;
        }
        let scale = alpha * ratio;
        if !scale.is_finite() {
            return None;
        }
        let mut all_finite = true;
        let out: Vec<f32> = base
            .iter()
            .zip(curr.data.iter().zip(&prev.data))
            .map(|(&b, (&c, &p))| {
                let v = b + c + scale * (c - p);
                if !v.is_finite() {
                    all_finite = false;
                }
                v
            })
            .collect();
        all_finite.then_some(out)
    }
}

enum FlowResidualState {
    None,
    LegacyDit1(Option<Vec<f32>>),
    TaylorSeer {
        d0: TwoSlotResidualHistory,
        d1: TwoSlotResidualHistory,
        damp_d0: f32,
        damp_d1: f32,
    },
}

/// Unified `(dit0, dit1)` residual cache shared by the streaming pipeline and standalone CLI.
///
/// Releases residual history buffers immediately once no future step in `spec` will reuse them,
/// and leaves history untouched on off-grid RK2 midpoint evaluations (`step == None`).
pub struct FlowResidualCache {
    state: FlowResidualState,
}

impl FlowResidualCache {
    pub fn new(policy: &FlowCachePolicy) -> Self {
        let state = match policy {
            FlowCachePolicy::None {} => FlowResidualState::None,
            FlowCachePolicy::ReuseDit1Odd {} | FlowCachePolicy::ReuseDit1Interior {} => {
                FlowResidualState::LegacyDit1(None)
            }
            FlowCachePolicy::TaylorSeerDit01 {
                damp_d0, damp_d1, ..
            } => FlowResidualState::TaylorSeer {
                d0: TwoSlotResidualHistory::new(),
                d1: TwoSlotResidualHistory::new(),
                damp_d0: *damp_d0,
                damp_d1: *damp_d1,
            },
        };
        Self { state }
    }

    pub fn is_empty(&self) -> bool {
        match &self.state {
            FlowResidualState::None => true,
            FlowResidualState::LegacyDit1(mid) => mid.is_none(),
            FlowResidualState::TaylorSeer { d0, d1, .. } => d0.is_empty() && d1.is_empty(),
        }
    }

    pub fn clear(&mut self) {
        match &mut self.state {
            FlowResidualState::None => {}
            FlowResidualState::LegacyDit1(mid) => *mid = None,
            FlowResidualState::TaylorSeer { d0, d1, .. } => {
                d0.clear();
                d1.clear();
            }
        }
    }

    /// Evaluate `(dit0, dit1)` returning `(h1, reused_cache)`.
    ///
    /// - `step == None` (off-grid RK2 midpoint): run fresh `dit0`/`dit1` without reading,
    ///   recording, or clearing history.
    /// - `step == Some(k)`: reuse when `spec.should_reuse_at(k)` and history is valid; retain
    ///   history iff `spec.will_reuse_after(k)`, clearing immediately otherwise.
    pub fn eval_dit01(
        &mut self,
        spec: &FlowSolverSpec,
        dit_in: &[f32],
        t: f32,
        step: Option<usize>,
        mut run_dit0: impl FnMut(&[f32]) -> Result<Vec<f32>, TtsError>,
        mut run_dit1: impl FnMut(&[f32]) -> Result<Vec<f32>, TtsError>,
    ) -> Result<(Vec<f32>, bool), TtsError> {
        let (allow_cache, keep_after, clear_after) = match step {
            None => (false, false, false),
            Some(k) => {
                let keep = spec.will_reuse_after(k);
                (spec.should_reuse_at(k), keep, !keep)
            }
        };
        match &mut self.state {
            FlowResidualState::None => {
                let h0 = run_dit0(dit_in)?;
                if h0.len() != dit_in.len() {
                    return Err(invalid("dit0 residual shape mismatch"));
                }
                let h1 = run_dit1(&h0)?;
                if h1.len() != h0.len() {
                    return Err(invalid("dit1 residual shape mismatch"));
                }
                Ok((h1, false))
            }
            FlowResidualState::LegacyDit1(cached_mid) => {
                let h0 = run_dit0(dit_in)?;
                if h0.len() != dit_in.len() {
                    return Err(invalid("dit0 residual shape mismatch"));
                }
                if allow_cache {
                    if let Some(d) = cached_mid.as_ref().filter(|d| d.len() == h0.len()) {
                        let mut all_finite = true;
                        let h1: Vec<f32> = h0
                            .iter()
                            .zip(d)
                            .map(|(&a, &b)| {
                                let v = a + b;
                                if !v.is_finite() {
                                    all_finite = false;
                                }
                                v
                            })
                            .collect();
                        if all_finite {
                            if clear_after {
                                *cached_mid = None;
                            }
                            return Ok((h1, true));
                        }
                    }
                }
                let h1 = run_dit1(&h0)?;
                if h1.len() != h0.len() {
                    return Err(invalid("dit1 residual shape mismatch"));
                }
                if keep_after {
                    *cached_mid = Some(h1.iter().zip(&h0).map(|(a, b)| a - b).collect());
                } else if clear_after {
                    *cached_mid = None;
                }
                Ok((h1, false))
            }
            FlowResidualState::TaylorSeer {
                d0,
                d1,
                damp_d0,
                damp_d1,
            } => {
                if allow_cache {
                    let extrapolated = d0.extrapolate_ratio(t).and_then(|ratio| {
                        let h0 = d0.extrapolate_add(dit_in, ratio, *damp_d0)?;
                        let h1 = d1.extrapolate_add(&h0, ratio, *damp_d1)?;
                        Some((h0, h1))
                    });
                    if let Some((_h0, h1)) = extrapolated {
                        if clear_after {
                            d0.clear();
                            d1.clear();
                        }
                        return Ok((h1, true));
                    }
                }
                let h0 = run_dit0(dit_in)?;
                if h0.len() != dit_in.len() {
                    return Err(invalid("dit0 residual shape mismatch"));
                }
                let h1 = run_dit1(&h0)?;
                if h1.len() != h0.len() {
                    return Err(invalid("dit1 residual shape mismatch"));
                }
                if keep_after {
                    d0.record_diff(t, &h0, dit_in);
                    d1.record_diff(t, &h1, &h0);
                } else if clear_after {
                    d0.clear();
                    d1.clear();
                }
                Ok((h1, false))
            }
        }
    }
}

/// Pack varlen audio-only conditioning tensor `[window_frames * 37, 128]` matching `condition.py`.
fn pack_varlen_audio_cond(assets: &AceAssets, codes: &[usize], source_latents: &[f32], valid_frames: usize, window_frames: usize) -> Result<Vec<f32>, TtsError> {
    let src_len = checked_buf(window_frames, LATENT_DIM)?;
    if codes.len() != window_frames || source_latents.len() != src_len || valid_frames > window_frames {
        return Err(invalid("invalid pack_varlen_audio_cond dimensions"));
    }
    let (mask_off, mark_off, mus_off) = (
        src_len, checked_buf(window_frames, LATENT_DIM + DIT_HIDDEN_DIM)?,
        checked_buf(window_frames, LATENT_DIM + 2 * DIT_HIDDEN_DIM)?,
    );
    let mut out = vec![0.0f32; checked_buf(window_frames, VARLEN_AUDIO_ROW_MULT * LATENT_DIM)?];
    out[..src_len].copy_from_slice(source_latents);
    let (mut mask0, mut mask1) = (vec![0.0f32; DIT_HIDDEN_DIM], vec![0.0f32; DIT_HIDDEN_DIM]);
    assets.dit_mask_embed(0, &mut mask0)?;
    assets.dit_mask_embed(1, &mut mask1)?;
    for f in 0..window_frames {
        out[mask_off + f * DIT_HIDDEN_DIM..mask_off + (f + 1) * DIT_HIDDEN_DIM].copy_from_slice(if f < valid_frames { &mask1 } else { &mask0 });
        assets.dit_time_embed(if f % 5 == 0 { f / 5 + 1 } else { 0 }, &mut out[mark_off + f * DIT_HIDDEN_DIM..mark_off + (f + 1) * DIT_HIDDEN_DIM])?;
        assets.embed_dit_music(codes[f], &mut out[mus_off + f * MUSIC_EMB_DIM..mus_off + (f + 1) * MUSIC_EMB_DIM])?;
    }
    Ok(out)
}

/// Pack varlen DiT input: `[zeros(pad_left), prompt_proj, lyrics_proj, null_token, t_row, audio_base + dx]`.
#[allow(clippy::too_many_arguments)]
pub fn pack_varlen_dit_in(
    dst: &mut [f32], dit_seq: usize, pad_left: usize, prompt_proj: &[f32], lyrics_proj: &[f32],
    null_token: &[f32], t_row: &[f32], audio_base: &[f32], audio_dx: &[f32], valid_frames: usize, window_frames: usize,
) -> Result<(), TtsError> {
    let h = DIT_HIDDEN_DIM;
    let prefix = dit_seq.checked_sub(window_frames).ok_or_else(|| invalid("dit_seq < window_frames"))?;
    let (dit_len, win_len) = (checked_buf(dit_seq, h)?, checked_buf(window_frames, h)?);
    if dst.len() != dit_len || !prompt_proj.len().is_multiple_of(h) || !lyrics_proj.len().is_multiple_of(h)
        || null_token.len() != h || t_row.len() != h || audio_base.len() != win_len || audio_dx.len() != win_len || valid_frames > window_frames
    { return Err(invalid("pack_varlen_dit_in dimension mismatch")); }
    let used = pad_left.checked_add(prompt_proj.len() / h).and_then(|v| v.checked_add(lyrics_proj.len() / h)).and_then(|v| v.checked_add(2));
    if used != Some(prefix) { return Err(invalid("pack_varlen_dit_in prefix mismatch")); }
    let p_off = checked_buf(pad_left, h)?;
    let l_off = p_off.checked_add(prompt_proj.len()).ok_or_else(|| invalid("l_off overflow"))?;
    let n_off = l_off.checked_add(lyrics_proj.len()).ok_or_else(|| invalid("n_off overflow"))?;
    let t_off = n_off.checked_add(h).ok_or_else(|| invalid("t_off overflow"))?;
    let a_off = checked_buf(prefix, h)?;
    let a_end = a_off.checked_add(checked_buf(valid_frames, h)?).filter(|&e| e <= dit_len).ok_or_else(|| invalid("audio span overflow"))?;
    dst[..p_off].fill(0.0); dst[p_off..l_off].copy_from_slice(prompt_proj); dst[l_off..n_off].copy_from_slice(lyrics_proj);
    dst[n_off..t_off].copy_from_slice(null_token); dst[t_off..a_off].copy_from_slice(t_row);
    for (d, (&b, &dx)) in dst[a_off..a_end].iter_mut().zip(audio_base.iter().zip(audio_dx)) { *d = b + dx; }
    dst[a_end..].fill(0.0); Ok(())
}

/// 2-point Gauss-Legendre Adams-Bashforth weights matching upstream `render.cpp:adams_weights`.
pub fn adams_weights(nodes: &[f32], start: f32, end: f32) -> Vec<f32> {
    let (mid, off) = ((start as f64 + end as f64) * 0.5, (start as f64 - end as f64) * 0.5 / 3.0_f64.sqrt());
    (0..nodes.len()).map(|i| {
        let sum: f64 = [mid - off, mid + off].into_iter().map(|pt| {
            nodes.iter().enumerate().filter(|&(j, _)| j != i).fold(1.0f64, |acc, (_, &nj)| acc * (pt - nj as f64) / (nodes[i] as f64 - nj as f64))
        }).sum();
        (sum * 0.5) as f32
    }).collect()
}

/// Solve one window with AB3 + optional RK2 midpoint driven by an orthogonal [`FlowSolverSpec`].
/// Shared by both the streaming pipeline and standalone CLI.
///
/// Passes `(x_cur, t, step)` to `predict`: `Some(step)` for grid step `0..spec.steps`, and `None`
/// for the off-grid step-0 RK2 midpoint so residual cache history is preserved untouched.
#[allow(clippy::too_many_arguments)]
pub fn solve_window_ab3(
    random: &[f32],
    source: &[f32],
    reference: &[f32],
    valid_frames: usize,
    window_frames: usize,
    redo: usize,
    spec: &FlowSolverSpec,
    mut predict: impl FnMut(&[f32], f32, Option<usize>) -> Result<Vec<f32>, TtsError>,
) -> Result<Vec<f32>, TtsError> {
    spec.validate()?;
    let steps = spec.steps;
    if window_frames == 0 || valid_frames == 0 || valid_frames > window_frames {
        return Err(invalid("invalid solve_window_ab3 frame/step bounds"));
    }
    let (n, ref_frames) = (checked_buf(window_frames, LATENT_DIM)?, reference.len() / LATENT_DIM);
    if random.len() != n
        || source.len() != n
        || !reference.len().is_multiple_of(LATENT_DIM)
        || redo > ref_frames
        || ref_frames > valid_frames
    {
        return Err(invalid("invalid solve_window_ab3 arguments"));
    }
    let (locked, valid_elems) = ((ref_frames - redo) * LATENT_DIM, valid_frames * LATENT_DIM);
    let (mut x0, mut eps) = (vec![0.0f32; n], random.to_vec());
    let (mut history, mut nodes): (Vec<Vec<f32>>, Vec<f32>) =
        (Vec::with_capacity(3), Vec::with_capacity(3));
    let (mut state, mut buf, mut mid_x0, mut mid_eps) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut eval = |a: &[f32], b: &[f32], t: f32, step: Option<usize>, dst: &mut [f32]| {
        for i in 0..valid_elems {
            dst[i] = if i < locked {
                (1.0 - t) * reference[i] + t * random[i]
            } else {
                (1.0 - t) * a[i] + t * b[i]
            };
        }
        dst[valid_elems..].copy_from_slice(&source[valid_elems..]);
        predict(dst, t, step)
    };
    let grid = spec.build_time_grid()?;
    for step in 0..steps {
        let (t, next) = (grid[step], grid[step + 1]);
        for i in 0..n {
            state[i] = (1.0 - t) * x0[i] + t * eps[i];
        }
        let v = eval(&x0, &eps, t, Some(step), &mut buf)?;
        if v.len() != n {
            return Err(invalid("velocity length mismatch"));
        }
        history.insert(0, v);
        nodes.insert(0, t);
        if history.len() > 3 {
            history.pop();
            nodes.pop();
        }
        let slope = if step == 0 && spec.use_rk2 {
            for i in 0..n {
                mid_x0[i] = state[i] - t * history[0][i];
                mid_eps[i] = state[i] + (1.0 - t) * history[0][i];
            }
            let mv = eval(
                &mid_x0,
                &mid_eps,
                t - (t - next) * 0.5,
                None,
                &mut buf,
            )?;
            if mv.len() != n {
                return Err(invalid("midpoint velocity length mismatch"));
            }
            mv
        } else {
            let mut acc = vec![0.0f32; n];
            for (w, h) in adams_weights(&nodes, t, next).iter().zip(&history) {
                for (a, &hv) in acc.iter_mut().zip(h) {
                    *a += w * hv;
                }
            }
            acc
        };
        for i in 0..n {
            x0[i] = state[i] - t * slope[i];
            eps[i] = state[i] + (1.0 - t) * slope[i];
        }
    }
    x0.truncate(valid_elems);
    x0[..locked].copy_from_slice(&reference[..locked]);
    for row in 0..redo {
        let blend = if redo == 1 {
            0.0
        } else {
            row as f32 / (redo - 1) as f32
        };
        for c in 0..LATENT_DIM {
            let i = locked + row * LATENT_DIM + c;
            x0[i] = reference[i] + blend * (x0[i] - reference[i]);
        }
    }
    if x0.iter().any(|v| !v.is_finite()) {
        return Err(invalid("flow solver produced non-finite latents"));
    }
    Ok(x0)
}

fn fill_window_silence(assets: &AceAssets, frames: usize) -> Result<Vec<f32>, TtsError> {
    let mut source = vec![0.0f32; checked_buf(frames, LATENT_DIM)?];
    for f in 0..frames {
        assets.silence_latent_row(f, &mut source[f * LATENT_DIM..(f + 1) * LATENT_DIM])?;
    }
    Ok(source)
}

/// Multi-window overlapping varlen masked DiT flow renderer (`768` frames / `256` overlap / `16` redo).
#[allow(clippy::too_many_arguments)]
pub fn render_multi_window_latents(
    model: &Flash, assets: &AceAssets, cfg: &AceConfig, prompt_proj: &[f32], lyrics_proj: &[f32],
    music_tokens: &[usize], seed: u64, on_progress: Option<&mut dyn FnMut(usize, usize)>, cancel: &CancelToken,
) -> Result<Vec<f32>, TtsError> {
    render_multi_window_latents_streaming(
        model, assets, cfg, prompt_proj, lyrics_proj, music_tokens, seed,
        None, on_progress, &mut |_, _, _| Ok(()), cancel,
    )
}

/// Callback invoked after each DiT window with the immutable finalized latent prefix.
pub type WindowFinalizedCallback<'a> = &'a mut dyn FnMut(&[f32], usize, bool) -> Result<(), TtsError>;

/// Streaming variant of [`render_multi_window_latents`] with optional `initial_reference`
/// (for Rolling Latent continuation) and per-window finalized latent callback.
///
/// After each non-final window ending at `end`, frames `[0 .. end - 16)` are immutable and
/// passed to `on_window_finalized`; the final window commits all `total_frames`.
#[allow(clippy::too_many_arguments)]
pub fn render_multi_window_latents_streaming(
    model: &Flash, assets: &AceAssets, cfg: &AceConfig, prompt_proj: &[f32], lyrics_proj: &[f32],
    music_tokens: &[usize], seed: u64, initial_reference: Option<&[f32]>,
    on_progress: Option<&mut dyn FnMut(usize, usize)>,
    on_window_finalized: WindowFinalizedCallback<'_>,
    cancel: &CancelToken,
) -> Result<Vec<f32>, TtsError> {
    let shards = FlowShards::long();
    let target = FlowRenderTarget {
        model,
        assets,
        cfg,
        prompt_proj,
        lyrics_proj,
        use_short_dit: false,
        shards: &shards,
    };
    let mut callbacks = FlowCallbacks { on_progress, on_step: None };
    render_multi_window_latents_streaming_with_shards(
        &target, music_tokens, seed, initial_reference, &mut callbacks, on_window_finalized, cancel,
    )
}

/// Reusable per-window input buffers and NFE step counter for [`render_flow_window`].
pub(crate) struct FlowScratch<'a> {
    pub(crate) step_in: &'a mut [f32],
    pub(crate) dit_in: &'a mut [f32],
    pub(crate) done_nfe_steps: &'a mut usize,
}

/// Optional progress and per-step callbacks invoked during flow rendering.
pub(crate) struct FlowCallbacks<'p, 's> {
    pub(crate) on_progress: Option<&'p mut dyn FnMut(usize, usize)>,
    pub(crate) on_step: Option<&'s mut dyn FnMut() -> Result<(), TtsError>>,
}

/// Model, assets, config, and projected conditioning shared across all DiT flow windows.
pub(crate) struct FlowRenderTarget<'a> {
    pub(crate) model: &'a Flash,
    pub(crate) assets: &'a AceAssets,
    pub(crate) cfg: &'a AceConfig,
    pub(crate) prompt_proj: &'a [f32],
    pub(crate) lyrics_proj: &'a [f32],
    pub(crate) use_short_dit: bool,
    pub(crate) shards: &'a FlowShards,
}

/// Shared immutable context for rendering one DiT flow window via [`render_flow_window`].
pub(crate) struct FlowWindowCtx<'a> {
    pub(crate) model: &'a Flash,
    pub(crate) assets: &'a AceAssets,
    pub(crate) cfg: &'a AceConfig,
    pub(crate) shards: &'a FlowShards,
    pub(crate) prompt_proj: &'a [f32],
    pub(crate) lyrics_proj: &'a [f32],
    pub(crate) frames: usize,
    pub(crate) dit_seq: usize,
    pub(crate) pad_left: usize,
    pub(crate) seed: u64,
    pub(crate) total_nfe_steps: usize,
}

/// Render a single varlen masked DiT flow window using AB3 + RK2 midpoint.
pub(crate) fn render_flow_window(
    ctx: &FlowWindowCtx<'_>,
    window_tokens: &[usize],
    reference: &[f32],
    redo: usize,
    scratch: &mut FlowScratch<'_>,
    callbacks: &mut FlowCallbacks<'_, '_>,
    cancel: &CancelToken,
) -> Result<Vec<f32>, TtsError> {
    if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
    let (h, frames, dit_seq, pad_left) = (DIT_HIDDEN_DIM, ctx.frames, ctx.dit_seq, ctx.pad_left);
    let audio_len = window_tokens.len();
    if audio_len == 0 || audio_len > frames {
        return Err(invalid("render_flow_window audio_len out of bounds"));
    }
    let pad_right = frames - audio_len;
    let valid_mask = build_valid_mask(dit_seq, pad_left, pad_right)?;
    let source = fill_window_silence(ctx.assets, frames)?;
    let mut codes: Vec<usize> = window_tokens.to_vec();
    codes.resize(frames, *codes.last().unwrap_or(&0));
    let audio_base = ctx.model.run(
        ctx.shards.front_cond(),
        &pack_varlen_audio_cond(ctx.assets, &codes, &source, audio_len, frames)?,
        cancel,
    )?;
    if audio_base.len() != frames * h { return Err(invalid("front_cond output size mismatch")); }
    let mut random = threefry_noise(frames, ctx.seed)?;
    if audio_len < frames {
        random[audio_len * LATENT_DIM..].copy_from_slice(&source[audio_len * LATENT_DIM..]);
    }
    let null_tok = ctx.assets.dit_null_token();
    let solver = ctx.cfg.effective_solver()?;
    let mut residual_cache = FlowResidualCache::new(&solver.cache);
    solve_window_ab3(
        &random,
        &source,
        reference,
        audio_len,
        frames,
        redo,
        &solver,
        |x_cur, t, step| {
            if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
            scratch.step_in[..frames * LATENT_DIM].copy_from_slice(x_cur);
            fill_time_embed(&mut scratch.step_in[frames * LATENT_DIM..], t)?;
            let delta = ctx.model.run(ctx.shards.front_step(), scratch.step_in, cancel)?;
            if delta.len() != (1 + frames) * h { return Err(invalid("front_step output size mismatch")); }
            pack_varlen_dit_in(
                scratch.dit_in, dit_seq, pad_left, ctx.prompt_proj, ctx.lyrics_proj,
                null_tok, &delta[..h], &audio_base, &delta[h..], audio_len, frames,
            )?;
            let (h1, _reused) = residual_cache.eval_dit01(
                &solver,
                scratch.dit_in,
                t,
                step,
                |inp| ctx.model.run_multi(ctx.shards.dit0(), &[("x", inp), ("valid_mask", &valid_mask)], cancel),
                |inp| ctx.model.run_multi(ctx.shards.dit1(), &[("x", inp), ("valid_mask", &valid_mask)], cancel),
            )?;
            let h2 = ctx.model.run_multi(ctx.shards.dit2(), &[("x", &h1), ("valid_mask", &valid_mask)], cancel)?;
            let v = ctx.model.run_multi(ctx.shards.tail(), &[("x", &h2), ("valid_mask", &valid_mask)], cancel)?;
            if v.len() != frames * LATENT_DIM { return Err(invalid("tail velocity size mismatch")); }
            *scratch.done_nfe_steps += 1;
            if let Some(cb) = callbacks.on_progress.as_deref_mut() { cb(*scratch.done_nfe_steps, ctx.total_nfe_steps); }
            if let Some(cb) = callbacks.on_step.as_deref_mut() { cb()?; }
            Ok(v)
        },
    )
}

/// Internal streaming variant allowing an explicit `short_dit` shard group without weakening `verify_bound_assets`.
pub(crate) fn render_multi_window_latents_streaming_with_shards(
    target: &FlowRenderTarget<'_>,
    music_tokens: &[usize],
    seed: u64,
    initial_reference: Option<&[f32]>,
    callbacks: &mut FlowCallbacks<'_, '_>,
    on_window_finalized: WindowFinalizedCallback<'_>,
    cancel: &CancelToken,
) -> Result<Vec<f32>, TtsError> {
    let (model, assets, cfg) = (target.model, target.assets, target.cfg);
    let (prompt_proj, lyrics_proj) = (target.prompt_proj, target.lyrics_proj);
    model.verify_bound_assets(cfg, assets)?;
    if !cfg.varlen { return Err(invalid("render_multi_window_latents requires varlen AceConfig")); }
    let (frames, dit_seq, eff_text_budget) = if target.use_short_dit {
        let sd = cfg.short_dit.as_ref().ok_or_else(|| invalid("short_dit requested but missing in AceConfig"))?;
        sd.validate(cfg)?;
        (sd.frames, sd.dit_seq, sd.effective_text_budget(cfg))
    } else {
        (cfg.frames, cfg.dit_seq, cfg.text_budget)
    };
    let (h, total_frames) = (DIT_HIDDEN_DIM, music_tokens.len());
    if total_frames < 2 || frames < 4 { return Err(invalid("need >= 2 music tokens and window frames >= 4")); }
    let (p_len, l_len) = (prompt_proj.len() / h, lyrics_proj.len() / h);
    if !prompt_proj.len().is_multiple_of(h) || !lyrics_proj.len().is_multiple_of(h) || p_len.checked_add(l_len).is_none_or(|s| s > eff_text_budget) {
        return Err(invalid("projected prompt/lyrics exceed text_budget or misaligned"));
    }
    let (mut retained, mut rendered) = match initial_reference {
        Some(ref_lat) => {
            if !ref_lat.len().is_multiple_of(LATENT_DIM) || ref_lat.iter().any(|v| !v.is_finite()) {
                return Err(invalid("initial_reference must be finite and aligned to LATENT_DIM"));
            }
            let ref_frames = ref_lat.len() / LATENT_DIM;
            if ref_frames >= total_frames {
                return Err(invalid(format!("initial_reference frames ({ref_frames}) must be < total_frames ({total_frames})")));
            }
            let mut v = Vec::with_capacity(checked_buf(total_frames, LATENT_DIM)?);
            v.extend_from_slice(ref_lat);
            (v, ref_frames)
        }
        None => (Vec::with_capacity(checked_buf(total_frames, LATENT_DIM)?), 0usize),
    };
    let (pad_left, max_overlap) = (eff_text_budget - (p_len + l_len), window_overlap(frames));
    let (mut r, mut total_windows) = (rendered, 0usize);
    while r < total_frames { r = (r - r.min(max_overlap) + frames).min(total_frames); total_windows += 1; }
    let nfe_per_window = cfg.effective_solver()?.nfe_per_window()?;
    let total_nfe_steps = total_windows.checked_mul(nfe_per_window).ok_or_else(|| invalid("total_nfe_steps overflow"))?;
    let mut done_nfe_steps = 0usize;
    if let Some(cb) = callbacks.on_progress.as_deref_mut() { cb(0, total_nfe_steps); }
    let ctx = FlowWindowCtx {
        model, assets, cfg, shards: target.shards, prompt_proj, lyrics_proj,
        frames, dit_seq, pad_left, seed, total_nfe_steps,
    };
    let (mut step_in, mut dit_in) = (vec![0.0f32; checked_buf(frames + TIME_ROWS, LATENT_DIM)?], vec![0.0f32; checked_buf(dit_seq, h)?]);
    while rendered < total_frames {
        if cancel.is_cancelled() { return Err(TtsError::Cancelled); }
        let overlap = rendered.min(max_overlap);
        let (start, end) = (rendered - overlap, (rendered - overlap + frames).min(total_frames));
        let redo = overlap.min(16);
        let mut scratch = FlowScratch {
            step_in: &mut step_in,
            dit_in: &mut dit_in,
            done_nfe_steps: &mut done_nfe_steps,
        };
        let win_latents = render_flow_window(
            &ctx,
            &music_tokens[start..end],
            &retained[start * LATENT_DIM..],
            redo,
            &mut scratch,
            callbacks,
            cancel,
        )?;
        retained.truncate(start * LATENT_DIM); retained.extend_from_slice(&win_latents);
        rendered = end;
        let is_final = end == total_frames;
        let finalized_frames = if is_final { total_frames } else { end.saturating_sub(16) };
        if is_final || finalized_frames > 0 {
            on_window_finalized(&retained[..finalized_frames * LATENT_DIM], finalized_frames, is_final)?;
        }
    }
    retained.truncate(total_frames * LATENT_DIM);
    Ok(retained)
}

#[cfg(test)]
#[path = "flow_tests.rs"]
mod tests;
