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
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TimeGrid {
    Uniform,
    Power { gamma: f64 },
}

/// Orthogonal DiT residual caching strategy.
#[derive(Debug, Clone, PartialEq)]
pub enum FlowCachePolicy {
    None,
    ReuseDit1Odd,
    ReuseDit1Interior,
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

/// Explicit per-evaluation residual cache action replacing ambiguous `(allow, record)` booleans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheStepAction {
    /// Run fresh `(dit0, dit1)` and record residuals for future reuse.
    Record,
    /// Run fresh `(dit0, dit1)` without reading, recording, or clearing history (e.g., RK2 midpoint).
    Bypass,
    /// Reuse/extrapolate if valid while retaining history; on fallback, run fresh and record.
    ReuseKeep,
    /// Reuse/extrapolate if valid then immediately drop history; on fallback, run fresh and drop.
    ReuseAndRelease,
    /// Run fresh `(dit0, dit1)` without recording and immediately drop history.
    Release,
}

impl FlowSolverSpec {
    /// Runtime validation allowing reduced `steps` overrides (e.g., `Fast` profile with `dit_steps=3`).
    pub fn validate(&self) -> Result<(), TtsError> {
        if self.steps == 0 || self.steps > MAX_DIT_STEPS {
            return Err(invalid(format!(
                "steps {} must be within 1..={MAX_DIT_STEPS}",
                self.steps
            )));
        }
        if let TimeGrid::Power { gamma } = self.grid {
            if !gamma.is_finite() || !(0.1..=8.0).contains(&gamma) {
                return Err(invalid(format!(
                    "power grid gamma {gamma} must be finite and within 0.1..=8.0"
                )));
            }
        }
        build_time_grid_for_spec(self)?;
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
            FlowCachePolicy::None => false,
            FlowCachePolicy::ReuseDit1Odd => {
                step >= 2 && step % 2 == 1 && step + 1 < self.steps
            }
            FlowCachePolicy::ReuseDit1Interior => step >= 2 && step + 1 < self.steps,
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

    pub fn cache_action_at(&self, step: usize) -> CacheStepAction {
        let reuse = self.should_reuse_at(step);
        let keep = self.will_reuse_after(step);
        match (reuse, keep) {
            (true, true) => CacheStepAction::ReuseKeep,
            (true, false) => CacheStepAction::ReuseAndRelease,
            (false, true) => CacheStepAction::Record,
            (false, false) => CacheStepAction::Release,
        }
    }

    /// Map legacy `(steps, dit_cache)` (`0..=4`) bit-exactly into an orthogonal [`FlowSolverSpec`].
    pub fn from_legacy(steps: usize, cache_mode: u32) -> Result<Self, TtsError> {
        let spec = match cache_mode {
            0 => Self {
                steps,
                grid: TimeGrid::Uniform,
                use_rk2: true,
                cache: FlowCachePolicy::None,
            },
            1 => Self {
                steps,
                grid: TimeGrid::Uniform,
                use_rk2: true,
                cache: FlowCachePolicy::ReuseDit1Odd,
            },
            2 => Self {
                steps,
                grid: TimeGrid::Uniform,
                use_rk2: true,
                cache: FlowCachePolicy::ReuseDit1Interior,
            },
            DIT_CACHE_POWER_GRID_NO_CACHE => Self {
                steps,
                grid: TimeGrid::Power {
                    gamma: power_grid_gamma(steps),
                },
                use_rk2: false,
                cache: FlowCachePolicy::None,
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

/// Build strictly descending finite time grid `t_0 = 1.0 > ... > t_N = 0.0` for `spec`.
pub fn build_time_grid_for_spec(spec: &FlowSolverSpec) -> Result<Vec<f32>, TtsError> {
    let steps = spec.steps;
    if steps == 0 || steps > MAX_DIT_STEPS {
        return Err(invalid(format!(
            "steps {steps} must be within 1..={MAX_DIT_STEPS}"
        )));
    }
    let gamma = match spec.grid {
        TimeGrid::Uniform => None,
        TimeGrid::Power { gamma } => {
            if !gamma.is_finite() || !(0.1..=8.0).contains(&gamma) {
                return Err(invalid(format!(
                    "power grid gamma {gamma} must be finite and within 0.1..=8.0"
                )));
            }
            Some(gamma)
        }
    };
    let mut grid = Vec::with_capacity(steps + 1);
    for k in 0..=steps {
        let t = if k == 0 {
            1.0
        } else if k == steps {
            0.0
        } else {
            let u = 1.0 - k as f64 / steps as f64;
            match gamma {
                Some(g) => u.powf(g) as f32,
                None => u as f32,
            }
        };
        grid.push(t);
    }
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

/// Exact number of velocity evaluations (NFEs) per DiT flow window for `(dit_steps, dit_cache)`.
pub fn nfe_per_window(dit_steps: usize, dit_cache: u32) -> Result<usize, TtsError> {
    if dit_cache >= DIT_CACHE_POWER_GRID_NO_CACHE {
        Ok(dit_steps)
    } else {
        dit_steps.checked_add(1).ok_or_else(|| invalid("dit_steps overflow"))
    }
}

/// Power-grid exponent concentrating evaluations near `t -> 0` where flow curvature peaks.
pub fn power_grid_gamma(steps: usize) -> f64 {
    if steps >= 6 { 1.5 } else { 1.4 }
}

/// Build strictly descending time grid `t_0 = 1.0 > ... > t_N = 0.0` of length `steps + 1`.
pub fn build_time_grid(steps: usize, cache_mode: u32) -> Result<Vec<f32>, TtsError> {
    let spec = FlowSolverSpec::from_legacy(steps, cache_mode)?;
    build_time_grid_for_spec(&spec)
}

/// Whether cached residual reuse is permitted at solver `step` for `cache_mode`.
/// - `0`: no caching (legacy uniform AB3 + step-0 RK2).
/// - `1`: legacy 0-order `dit1` caching on odd interior steps.
/// - `2`: legacy 0-order `dit1` caching on all interior steps `>= 2`.
/// - `3`: low-`t` power grid without RK2, no caching.
/// - `4`: low-`t` power grid without RK2, damped 1st-order TaylorSeer skipping `(dit0, dit1)` at `step == 2` when `steps >= 4`.
pub fn should_reuse_cached_mid(cache_mode: u32, step: usize, steps: usize) -> bool {
    FlowSolverSpec::from_legacy(steps, cache_mode).is_ok_and(|spec| spec.should_reuse_at(step))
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
/// Releases residual history buffers immediately once `record_after == false` so memory is freed
/// right after the last cache-reuse step instead of lingering for the remainder of the window.
pub struct FlowResidualCache {
    state: FlowResidualState,
}

impl FlowResidualCache {
    pub fn new(policy: &FlowCachePolicy) -> Self {
        let state = match policy {
            FlowCachePolicy::None => FlowResidualState::None,
            FlowCachePolicy::ReuseDit1Odd | FlowCachePolicy::ReuseDit1Interior => {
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

    /// Evaluate `(dit0, dit1)` returning `(h1, reused_cache)` according to [`CacheStepAction`].
    ///
    /// - `Record`: fresh eval + record residual history.
    /// - `Bypass`: fresh eval without reading, recording, or clearing history (for RK2 midpoints).
    /// - `ReuseKeep`: reuse/extrapolate if valid keeping history; on fallback, fresh eval + record.
    /// - `ReuseAndRelease`: reuse/extrapolate if valid then drop history; on fallback, fresh eval + drop.
    /// - `Release`: fresh eval without recording and immediately drop history.
    pub fn eval_dit01(
        &mut self,
        dit_in: &[f32],
        t: f32,
        action: CacheStepAction,
        mut run_dit0: impl FnMut(&[f32]) -> Result<Vec<f32>, TtsError>,
        mut run_dit1: impl FnMut(&[f32]) -> Result<Vec<f32>, TtsError>,
    ) -> Result<(Vec<f32>, bool), TtsError> {
        let allow_cache = matches!(action, CacheStepAction::ReuseKeep | CacheStepAction::ReuseAndRelease);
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
                            if action == CacheStepAction::ReuseAndRelease {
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
                match action {
                    CacheStepAction::Record | CacheStepAction::ReuseKeep => {
                        *cached_mid = Some(h1.iter().zip(&h0).map(|(a, b)| a - b).collect());
                    }
                    CacheStepAction::ReuseAndRelease | CacheStepAction::Release => {
                        *cached_mid = None;
                    }
                    CacheStepAction::Bypass => {}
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
                        if action == CacheStepAction::ReuseAndRelease {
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
                match action {
                    CacheStepAction::Record | CacheStepAction::ReuseKeep => {
                        d0.record_diff(t, &h0, dit_in);
                        d1.record_diff(t, &h1, &h0);
                    }
                    CacheStepAction::ReuseAndRelease | CacheStepAction::Release => {
                        d0.clear();
                        d1.clear();
                    }
                    CacheStepAction::Bypass => {}
                }
                Ok((h1, false))
            }
        }
    }
}

/// Two-slot damped 1st-order TaylorSeer residual cache for `(dit0, dit1)` (`dit_cache == 4`).
pub struct TaylorSeerCache {
    d0: TwoSlotResidualHistory,
    d1: TwoSlotResidualHistory,
}

impl Default for TaylorSeerCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TaylorSeerCache {
    pub fn new() -> Self {
        Self {
            d0: TwoSlotResidualHistory::new(),
            d1: TwoSlotResidualHistory::new(),
        }
    }

    /// Evaluate `(dit0, dit1)` reusing damped Taylor-1 residuals when `allow_cache` is true
    /// and history is valid, falling back to fresh evaluations on missing/tiny-dt/non-finite state.
    pub fn eval_dit01(
        &mut self,
        dit_in: &[f32],
        t: f32,
        allow_cache: bool,
        run_dit0: impl FnMut(&[f32]) -> Result<Vec<f32>, TtsError>,
        run_dit1: impl FnMut(&[f32]) -> Result<Vec<f32>, TtsError>,
    ) -> Result<(Vec<f32>, Vec<f32>), TtsError> {
        eval_dit01_with_taylor(dit_in, t, allow_cache, &mut self.d0, &mut self.d1, run_dit0, run_dit1)
    }
}

/// Evaluate `(dit0, dit1)` with optional damped 1st-order TaylorSeer extrapolation (`dit_cache == 4`).
fn eval_dit01_with_taylor(
    dit_in: &[f32],
    t: f32,
    allow_cache: bool,
    taylor_d0: &mut TwoSlotResidualHistory,
    taylor_d1: &mut TwoSlotResidualHistory,
    mut run_dit0: impl FnMut(&[f32]) -> Result<Vec<f32>, TtsError>,
    mut run_dit1: impl FnMut(&[f32]) -> Result<Vec<f32>, TtsError>,
) -> Result<(Vec<f32>, Vec<f32>), TtsError> {
    if allow_cache {
        let extrapolated = taylor_d0.extrapolate_ratio(t).and_then(|ratio| {
            let h0 = taylor_d0.extrapolate_add(dit_in, ratio, TAYLOR_DAMP_D0)?;
            let h1 = taylor_d1.extrapolate_add(&h0, ratio, TAYLOR_DAMP_D1)?;
            Some((h0, h1))
        });
        if let Some(pair) = extrapolated {
            return Ok(pair);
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
    taylor_d0.record_diff(t, &h0, dit_in);
    taylor_d1.record_diff(t, &h1, &h0);
    Ok((h0, h1))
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
/// Passes `(x_cur, t, cache_action)` to `predict`; on step-0 RK2 midpoint passes
/// [`CacheStepAction::Bypass`] so step-0 residual history is preserved.
#[allow(clippy::too_many_arguments)]
pub fn solve_window_ab3_spec(
    random: &[f32],
    source: &[f32],
    reference: &[f32],
    valid_frames: usize,
    window_frames: usize,
    redo: usize,
    spec: &FlowSolverSpec,
    mut predict: impl FnMut(&[f32], f32, CacheStepAction) -> Result<Vec<f32>, TtsError>,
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
    let mut eval = |a: &[f32], b: &[f32], t: f32, action: CacheStepAction, dst: &mut [f32]| {
        for i in 0..valid_elems {
            dst[i] = if i < locked {
                (1.0 - t) * reference[i] + t * random[i]
            } else {
                (1.0 - t) * a[i] + t * b[i]
            };
        }
        dst[valid_elems..].copy_from_slice(&source[valid_elems..]);
        predict(dst, t, action)
    };
    let grid = build_time_grid_for_spec(spec)?;
    for step in 0..steps {
        let (t, next) = (grid[step], grid[step + 1]);
        for i in 0..n {
            state[i] = (1.0 - t) * x0[i] + t * eps[i];
        }
        let action = spec.cache_action_at(step);
        let v = eval(&x0, &eps, t, action, &mut buf)?;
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
                CacheStepAction::Bypass,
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

/// Standalone single-window AB3 solver shared with `voice-ace` CLI (`main.rs`).
/// Preserves bit-exact uniform `dt = 1/N` AB3 + step-0 RK2 math for `TimeGrid::Uniform` with
/// `use_rk2 == true`, and uses [`build_time_grid_for_spec`] + [`adams_weights`] otherwise.
/// Passes `(x_cur, t, cache_action)` to `predict` (with [`CacheStepAction::Bypass`] on RK2 midpoint).
pub fn solve_standalone_ab3_spec(
    mut x: Vec<f32>,
    spec: &FlowSolverSpec,
    mut predict: impl FnMut(&[f32], f32, CacheStepAction) -> Result<Vec<f32>, TtsError>,
) -> Result<Vec<f32>, TtsError> {
    spec.validate()?;
    let steps = spec.steps;
    if spec.grid == TimeGrid::Uniform && spec.use_rk2 {
        let (mut last, mut older, dt) = (Vec::new(), Vec::new(), 1.0 / (steps as f32));
        for step in 0..steps {
            let t = 1.0 - (step as f32) * dt;
            let action = spec.cache_action_at(step);
            let v = predict(&x, t, action)?;
            if v.len() != x.len() {
                return Err(invalid("velocity length mismatch"));
            }
            if step == 0 {
                let mid: Vec<_> = x.iter().zip(&v).map(|(a, b)| a - b * (dt * 0.5)).collect();
                let slope = predict(&mid, t - dt * 0.5, CacheStepAction::Bypass)?;
                if slope.len() != x.len() {
                    return Err(invalid("midpoint slope length mismatch"));
                }
                for (a, s) in x.iter_mut().zip(slope) {
                    *a -= s * dt;
                }
            } else {
                for j in 0..x.len() {
                    let s = if step == 1 {
                        (3.0 * v[j] - last[j]) / 2.0
                    } else {
                        (23.0 * v[j] - 16.0 * last[j] + 5.0 * older[j]) / 12.0
                    };
                    x[j] -= s * dt;
                }
            }
            older = last;
            last = v;
        }
    } else {
        let grid = build_time_grid_for_spec(spec)?;
        let (mut history, mut nodes): (Vec<Vec<f32>>, Vec<f32>) =
            (Vec::with_capacity(3), Vec::with_capacity(3));
        for step in 0..steps {
            let (t, next) = (grid[step], grid[step + 1]);
            let action = spec.cache_action_at(step);
            let v = predict(&x, t, action)?;
            if v.len() != x.len() {
                return Err(invalid("velocity length mismatch"));
            }
            history.insert(0, v);
            nodes.insert(0, t);
            if history.len() > 3 {
                history.pop();
                nodes.pop();
            }
            let dt = t - next;
            if step == 0 && spec.use_rk2 {
                let mid: Vec<_> = x
                    .iter()
                    .zip(&history[0])
                    .map(|(a, b)| a - b * (dt * 0.5))
                    .collect();
                let slope = predict(&mid, t - dt * 0.5, CacheStepAction::Bypass)?;
                if slope.len() != x.len() {
                    return Err(invalid("midpoint slope length mismatch"));
                }
                for (a, s) in x.iter_mut().zip(slope) {
                    *a -= s * dt;
                }
            } else {
                let mut slope = vec![0.0f32; x.len()];
                for (w, h) in adams_weights(&nodes, t, next).iter().zip(&history) {
                    for (s, &hv) in slope.iter_mut().zip(h) {
                        *s += w * hv;
                    }
                }
                for (a, s) in x.iter_mut().zip(slope) {
                    *a -= s * dt;
                }
            }
        }
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(invalid("flow solver produced non-finite latents"));
    }
    Ok(x)
}

/// Solve one window with AB3 + RK2 midpoint, reference locking, right-padding, and redo crossfade.
#[allow(clippy::too_many_arguments)]
pub fn solve_window_ab3(
    random: &[f32], source: &[f32], reference: &[f32], valid_frames: usize, window_frames: usize,
    redo: usize, steps: usize, cache_mode: u32, mut predict: impl FnMut(&[f32], f32, bool) -> Result<Vec<f32>, TtsError>,
) -> Result<Vec<f32>, TtsError> {
    let spec = FlowSolverSpec::from_legacy(steps, cache_mode)?;
    solve_window_ab3_spec(
        random,
        source,
        reference,
        valid_frames,
        window_frames,
        redo,
        &spec,
        |x_cur, t, action| {
            let allow = matches!(action, CacheStepAction::ReuseKeep | CacheStepAction::ReuseAndRelease);
            predict(x_cur, t, allow)
        },
    )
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
    solve_window_ab3_spec(
        &random,
        &source,
        reference,
        audio_len,
        frames,
        redo,
        &solver,
        |x_cur, t, cache_action| {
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
                scratch.dit_in,
                t,
                cache_action,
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
mod tests {
    use super::*;

    #[test]
    fn threefry_noise_is_deterministic_and_gaussian() {
        let (a, b, c) = (threefry_noise(16, 42).unwrap(), threefry_noise(16, 42).unwrap(), threefry_noise(16, 43).unwrap());
        assert!(a == b && a != c && a.iter().all(|v| v.is_finite()));
        let mean = a.iter().map(|&v| v as f64).sum::<f64>() / a.len() as f64;
        let var = a.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / a.len() as f64;
        assert!(mean.abs() < 0.1 && (var - 1.0).abs() < 0.15, "mean={mean} var={var}");
        assert!((threefry_noise(768, 42).unwrap()[64822] - (-5.035_406_f32)).abs() < 1e-5);
        for bad in [0, usize::MAX, 1usize << 57] { assert!(threefry_noise(bad, 42).is_err()); }
    }

    #[test]
    fn window_silence_indexing_and_rk2_misaligned_guards() {
        let tmp = crate::TempTestDir::new("flow");
        let assets = crate::assets::tests::open_synth_assets(&tmp.0.join("s.qtts"), 8, 4, 16, 16, 24, [0x11; 16]);
        let sil = fill_window_silence(&assets, 4).unwrap();
        for f in 0..4 { assert_eq!(sil[f * LATENT_DIM], f as f32); }
        let h = DIT_HIDDEN_DIM;
        let mut dst = vec![0.0f32; 10 * h];
        assert!(pack_varlen_dit_in(&mut dst, 10, 1, &vec![1.0; 2 * h + 1], &vec![2.0; h], &vec![3.0; h], &vec![4.0; h], &vec![5.0; 4 * h], &vec![0.5; 4 * h], 3, 4).is_err());
        let mut calls = 0;
        assert!(solve_window_ab3(&vec![0.0; 4 * LATENT_DIM], &vec![0.0; 4 * LATENT_DIM], &[], 4, 4, 0, 2, 0, |_, _, _| {
            calls += 1;
            Ok(vec![0.0; if calls == 2 { LATENT_DIM } else { 4 * LATENT_DIM }])
        }).is_err());
        assert!(build_valid_mask(0, 0, 0).is_err() && build_valid_mask(MAX_TENSOR_LEN + 1, 0, 0).is_err() && build_valid_mask(10, usize::MAX, 1).is_err());
        assert!(pack_varlen_dit_in(&mut dst, 10, usize::MAX, &[], &[], &vec![0.0; h], &vec![0.0; h], &vec![0.0; 4 * h], &vec![0.0; 4 * h], 3, 4).is_err());
        for (vf, wf) in [(0, 0), (1, 1usize << 57), (1, usize::MAX)] { assert!(solve_window_ab3(&[], &[], &[], vf, wf, 0, 1, 0, |_, _, _| Ok(vec![])).is_err()); }
    }

    #[test]
    fn valid_mask_and_varlen_packing_layout() {
        assert_eq!(build_valid_mask(10, 2, 3).unwrap(), vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
        assert!(build_valid_mask(5, 3, 3).is_err() && build_valid_mask(5, 0, 6).is_err());
        let (h, frames, dit_seq, pad_left, valid) = (DIT_HIDDEN_DIM, 4, 10, 1, 3);
        let mut dst = vec![9.0f32; dit_seq * h];
        pack_varlen_dit_in(&mut dst, dit_seq, pad_left, &vec![1.0; 2 * h], &vec![2.0; h], &vec![3.0; h], &vec![4.0; h], &vec![5.0; frames * h], &vec![0.5; frames * h], valid, frames).unwrap();
        assert_eq!((dst[0], dst[h], dst[3 * h], dst[4 * h], dst[5 * h], dst[6 * h], dst[9 * h]), (0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 0.0));
    }

    #[test]
    fn solve_window_ab3_locks_reference_blends_redo_and_pads_tail() {
        let (frames, valid, redo) = (8, 6, 2);
        let (random, source) = (vec![1.0f32; frames * LATENT_DIM], vec![-7.0f32; frames * LATENT_DIM]);
        let mut reference = vec![10.0f32; 4 * LATENT_DIM];
        reference[2 * LATENT_DIM..].fill(20.0);
        let mut seen_pad = true;
        let out = solve_window_ab3(&random, &source, &reference, valid, frames, redo, 4, 1, |x, _, _| {
            seen_pad &= x[valid * LATENT_DIM..].iter().all(|&v| v == -7.0);
            Ok(vec![0.5f32; frames * LATENT_DIM])
        }).unwrap();
        assert!(seen_pad && out.len() == valid * LATENT_DIM);
        assert!(out[..2 * LATENT_DIM].iter().all(|&v| v == 10.0));
        assert!(out[2 * LATENT_DIM..3 * LATENT_DIM].iter().all(|&v| v == 20.0));
        assert!(out[3 * LATENT_DIM..].iter().all(|&v| (v - 0.5).abs() < 1e-4));
    }

    #[test]
    fn fill_time_embed_validates_length_and_populates_cos_sin() {
        assert!(fill_time_embed(&mut [], 0.5).is_err());
        assert!(fill_time_embed(&mut vec![0.0; TIME_ROWS * LATENT_DIM - 1], 0.5).is_err());
        assert!(fill_time_embed(&mut vec![0.0; TIME_ROWS * LATENT_DIM + 1], 0.5).is_err());

        let mut buf = vec![0.0f32; TIME_ROWS * LATENT_DIM];
        fill_time_embed(&mut buf, 0.0).unwrap();
        assert!(buf[..LATENT_DIM].iter().all(|&v| v == 1.0));
        assert!(buf[LATENT_DIM..].iter().all(|&v| v == 0.0));

        fill_time_embed(&mut buf, 0.75).unwrap();
        assert!((buf[0] - 0.75_f32.cos()).abs() < 1e-6);
        assert!((buf[LATENT_DIM] - 0.75_f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn power_grid_monotonicity_and_exact_values() {
        for mode in 0..=4 {
            assert!(build_time_grid(0, mode).is_err(), "mode={mode} steps=0");
            assert!(build_time_grid(MAX_DIT_STEPS + 1, mode).is_err(), "mode={mode} steps=MAX+1");
            assert!(build_time_grid(usize::MAX, mode).is_err(), "mode={mode} steps=usize::MAX");
            let max_grid = build_time_grid(MAX_DIT_STEPS, mode).unwrap();
            assert_eq!(max_grid.len(), MAX_DIT_STEPS + 1);
            assert_eq!((max_grid[0], max_grid[MAX_DIT_STEPS]), (1.0, 0.0));
            assert!(max_grid.windows(2).all(|w| w[0] > w[1]));
            assert!(solve_window_ab3(&vec![0.0; 4 * LATENT_DIM], &vec![0.0; 4 * LATENT_DIM], &[], 4, 4, 0, MAX_DIT_STEPS + 1, mode, |_, _, _| Ok(vec![])).is_err());
            assert!(solve_window_ab3(&vec![0.0; 4 * LATENT_DIM], &vec![0.0; 4 * LATENT_DIM], &[], 4, 4, 0, usize::MAX, mode, |_, _, _| Ok(vec![])).is_err());
        }
        assert_eq!(nfe_per_window(5, 0).unwrap(), 6);
        assert_eq!(nfe_per_window(5, 1).unwrap(), 6);
        assert_eq!(nfe_per_window(5, 2).unwrap(), 6);
        assert_eq!(nfe_per_window(5, 3).unwrap(), 5);
        assert_eq!(nfe_per_window(5, 4).unwrap(), 5);
        assert!(nfe_per_window(usize::MAX, 0).is_err());
        assert_eq!(nfe_per_window(usize::MAX, 3).unwrap(), usize::MAX);

        for (steps, mode, expected_gamma) in [(4, 3, 1.4_f64), (5, 4, 1.4_f64), (6, 3, 1.5_f64)] {
            assert_eq!(power_grid_gamma(steps), expected_gamma);
            let grid = build_time_grid(steps, mode).unwrap();
            assert_eq!(grid.len(), steps + 1);
            assert_eq!(grid[0], 1.0);
            assert_eq!(grid[steps], 0.0);
            for w in grid.windows(2) {
                assert!(w[0] > w[1], "grid not strictly descending: {grid:?}");
            }
            for (k, &t) in grid.iter().enumerate().take(steps).skip(1) {
                let want = (1.0 - k as f64 / steps as f64).powf(expected_gamma) as f32;
                assert!((t - want).abs() < 1e-6, "k={k} got={t} want={want}");
            }
        }
        // Spot-check exact (1 - k/N)^gamma nodes.
        let g4 = build_time_grid(4, 3).unwrap();
        assert!((g4[1] - 0.668476).abs() < 1e-5 && (g4[2] - 0.378929).abs() < 1e-5 && (g4[3] - 0.143587).abs() < 1e-5);
        let g5 = build_time_grid(5, 4).unwrap();
        assert!((g5[1] - 0.731688).abs() < 1e-5 && (g5[2] - 0.489116).abs() < 1e-5 && (g5[3] - 0.277258).abs() < 1e-5 && (g5[4] - 0.105061).abs() < 1e-5);
        let g6 = build_time_grid(6, 3).unwrap();
        assert!((g6[1] - 0.760726).abs() < 1e-5 && (g6[2] - 0.544331).abs() < 1e-5 && (g6[3] - 0.353553).abs() < 1e-5 && (g6[4] - 0.192450).abs() < 1e-5 && (g6[5] - 0.068041).abs() < 1e-5);
    }

    #[test]
    fn should_reuse_cached_mid_covers_all_modes() {
        let flags = |mode, steps| (0..steps).map(|s| should_reuse_cached_mid(mode, s, steps)).collect::<Vec<_>>();
        assert_eq!(flags(0, 6), vec![false; 6]);
        assert_eq!(flags(1, 6), vec![false, false, false, true, false, false]);
        assert_eq!(flags(2, 6), vec![false, false, true, true, true, false]);
        assert_eq!(flags(3, 5), vec![false; 5]);
        assert_eq!(flags(4, 3), vec![false, false, false]);
        assert_eq!(flags(4, 4), vec![false, false, true, false]);
        assert_eq!(flags(4, 5), vec![false, false, true, false, false]);
        assert_eq!(flags(4, 6), vec![false, false, true, false, false, false]);
    }

    #[test]
    fn solve_window_ab3_power_grid_no_rk2_calls_exact_steps_and_integrates() {
        let (frames, n) = (4, 4 * LATENT_DIM);
        let (random, source) = (vec![1.0f32; n], vec![0.0f32; n]);
        // Constant velocity v(t) = 0.25 over [1, 0] -> exact x0 = 1.0 - 0.25 = 0.75.
        let mut seen = Vec::new();
        let out_const = solve_window_ab3(&random, &source, &[], frames, frames, 0, 5, DIT_CACHE_POWER_GRID_NO_CACHE, |_, t, allow| {
            seen.push((t, allow));
            Ok(vec![0.25f32; n])
        }).unwrap();
        assert_eq!(seen.len(), 5, "no RK2 midpoint for dit_cache=3");
        assert!(seen.iter().all(|&(_, allow)| !allow));
        assert!(out_const.iter().all(|&v| (v - 0.75).abs() < 1e-4));

        // Linear velocity v(t) = 2.0 * (1.0 - t): exact integral over [0, 1] is 1.0 -> x0 = 0.0.
        let mut seen_lin = 0usize;
        let out_lin = solve_window_ab3(&random, &source, &[], frames, frames, 0, 6, DIT_CACHE_POWER_GRID_NO_CACHE, |_, t, _| {
            seen_lin += 1;
            Ok(vec![2.0 * (1.0 - t); n])
        }).unwrap();
        assert_eq!(seen_lin, 6);
        assert!(out_lin.iter().all(|&v| v.abs() < 0.08), "max err {}", out_lin[0]);

        // Mode 4 calls predict exactly dit_steps times and marks allow_cache only on step 2 when steps >= 4.
        let mut flags = Vec::new();
        solve_window_ab3(&random, &source, &[], frames, frames, 0, 5, DIT_CACHE_POWER_GRID_TAYLOR_SEER, |_, _, allow| {
            flags.push(allow);
            Ok(vec![0.1f32; n])
        }).unwrap();
        assert_eq!(flags, vec![false, false, true, false, false]);
    }

    #[test]
    fn taylorseer_extrapolation_matches_formula_and_safely_falls_back() {
        let grid = build_time_grid(5, DIT_CACHE_POWER_GRID_TAYLOR_SEER).unwrap();
        let (mut d0_hist, mut d1_hist) = (TwoSlotResidualHistory::new(), TwoSlotResidualHistory::new());
        let (mut c0, mut c1) = (0usize, 0usize);
        // Linear residual drift: d0(t) = a0 + b0 * t, d1(t) = a1 + b1 * t.
        let (a0, b0, a1, b1) = (1.5f32, -2.0f32, -0.5f32, 3.0f32);
        let mut seen_step2 = None;
        for (step, &t) in grid.iter().take(5).enumerate() {
            let x_in = vec![0.25f32, -0.75f32, 2.0f32, 0.0f32];
            let allow = should_reuse_cached_mid(DIT_CACHE_POWER_GRID_TAYLOR_SEER, step, 5);
            let (h0, h1) = eval_dit01_with_taylor(
                &x_in, t, allow, &mut d0_hist, &mut d1_hist,
                |inp| { c0 += 1; Ok(inp.iter().map(|&v| v + a0 + b0 * t).collect()) },
                |inp| { c1 += 1; Ok(inp.iter().map(|&v| v + a1 + b1 * t).collect()) },
            ).unwrap();
            if step == 2 {
                seen_step2 = Some((x_in, h0, h1));
            }
        }
        assert_eq!((c0, c1), (4, 4), "dit0 and dit1 must skip step 2");
        let (x_in, h0, h1) = seen_step2.unwrap();
        let (t_prev, t_curr, t_now) = (grid[0], grid[1], grid[2]);
        let ratio = ((t_now as f64 - t_curr as f64) / (t_curr as f64 - t_prev as f64)) as f32;
        let d0_prev = a0 + b0 * t_prev;
        let d0_curr = a0 + b0 * t_curr;
        let d1_prev = a1 + b1 * t_prev;
        let d1_curr = a1 + b1 * t_curr;
        for (i, &xi) in x_in.iter().enumerate() {
            let want_h0 = xi + d0_curr + 0.75 * ratio * (d0_curr - d0_prev);
            let want_h1 = want_h0 + d1_curr + 0.65 * ratio * (d1_curr - d1_prev);
            assert!((h0[i] - want_h0).abs() < 1e-5, "h0[{i}] {} vs {want_h0}", h0[i]);
            assert!((h1[i] - want_h1).abs() < 1e-5, "h1[{i}] {} vs {want_h1}", h1[i]);
        }

        // Missing history falls back to fresh evaluation.
        let (mut empty0, mut empty1) = (TwoSlotResidualHistory::new(), TwoSlotResidualHistory::new());
        let (mut fc0, mut fc1) = (0usize, 0usize);
        let (fh0, fh1) = eval_dit01_with_taylor(
            &[1.0, 2.0], 0.5, true, &mut empty0, &mut empty1,
            |inp| { fc0 += 1; Ok(inp.iter().map(|&v| v + 1.0).collect()) },
            |inp| { fc1 += 1; Ok(inp.iter().map(|&v| v + 2.0).collect()) },
        ).unwrap();
        assert_eq!((fc0, fc1), (1, 1));
        assert_eq!((fh0, fh1), (vec![2.0, 3.0], vec![4.0, 5.0]));

        // Tiny dt (< 1e-7) falls back to fresh evaluation (no div-by-zero).
        let (mut dt0, mut dt1) = (TwoSlotResidualHistory::new(), TwoSlotResidualHistory::new());
        dt0.record_diff(0.5, &[2.0], &[1.0]);
        dt1.record_diff(0.5, &[4.0], &[2.0]);
        dt0.record_diff(0.5 - 1e-8, &[2.0], &[1.0]);
        dt1.record_diff(0.5 - 1e-8, &[4.0], &[2.0]);
        let (mut dc0, mut dc1) = (0usize, 0usize);
        eval_dit01_with_taylor(
            &[1.0], 0.4, true, &mut dt0, &mut dt1,
            |inp| { dc0 += 1; Ok(inp.iter().map(|&v| v + 1.0).collect()) },
            |inp| { dc1 += 1; Ok(inp.iter().map(|&v| v + 2.0).collect()) },
        ).unwrap();
        assert_eq!((dc0, dc1), (1, 1));

        // Non-finite extrapolated activation falls back cleanly to fresh evaluation.
        let (mut nf0, mut nf1) = (TwoSlotResidualHistory::new(), TwoSlotResidualHistory::new());
        nf0.record_diff(1.0, &[f32::MAX], &[0.0]);
        nf1.record_diff(1.0, &[1.0], &[0.0]);
        nf0.record_diff(0.7, &[-f32::MAX], &[0.0]);
        nf1.record_diff(0.7, &[1.0], &[0.0]);
        let (mut nc0, mut nc1) = (0usize, 0usize);
        let (nh0, nh1) = eval_dit01_with_taylor(
            &[0.0], 0.4, true, &mut nf0, &mut nf1,
            |inp| { nc0 += 1; Ok(vec![inp[0] + 0.5]) },
            |inp| { nc1 += 1; Ok(vec![inp[0] + 0.25]) },
        ).unwrap();
        assert_eq!((nc0, nc1), (1, 1));
        assert_eq!((nh0, nh1), (vec![0.5], vec![0.75]));
    }

    #[test]
    fn flow_residual_cache_releases_early_supports_multi_skip_and_handles_non_finite() {
        // 1. Single skip [2] on 5 steps: buffers cleared immediately at step 2, zero wasted recording on steps 3-4.
        let spec_single = FlowSolverSpec {
            steps: 5,
            grid: TimeGrid::Power { gamma: 1.4 },
            use_rk2: false,
            cache: FlowCachePolicy::TaylorSeerDit01 {
                min_steps: 4,
                skip_steps: vec![2],
                damp_d0: 0.75,
                damp_d1: 0.65,
            },
        };
        assert_eq!(
            (0..5).map(|s| spec_single.cache_action_at(s)).collect::<Vec<_>>(),
            vec![
                CacheStepAction::Record,
                CacheStepAction::Record,
                CacheStepAction::ReuseAndRelease,
                CacheStepAction::Release,
                CacheStepAction::Release,
            ]
        );
        let grid5 = build_time_grid_for_spec(&spec_single).unwrap();
        let mut cache = FlowResidualCache::new(&spec_single.cache);
        let (mut d0_calls, mut d1_calls, mut reused_steps) = (0usize, 0usize, Vec::new());
        for (step, &t) in grid5.iter().take(5).enumerate() {
            let action = spec_single.cache_action_at(step);
            let (h1, reused) = cache
                .eval_dit01(
                    &[1.0, 2.0],
                    t,
                    action,
                    |inp| { d0_calls += 1; Ok(inp.iter().map(|&v| v + 0.5 * t).collect()) },
                    |inp| { d1_calls += 1; Ok(inp.iter().map(|&v| v + 0.25 * t).collect()) },
                )
                .unwrap();
            assert_eq!(h1.len(), 2);
            if reused {
                reused_steps.push(step);
            }
            if step <= 1 {
                assert!(!cache.is_empty(), "must retain history before step 2");
            } else {
                assert!(cache.is_empty(), "must release buffers at step {step} after last skip");
            }
        }
        assert_eq!(reused_steps, vec![2]);
        assert_eq!((d0_calls, d1_calls), (4, 4));

        // 2. Multi-skip [2, 4] on 6 steps keeps history until step 4, then releases immediately.
        let spec_multi = FlowSolverSpec {
            steps: 6,
            grid: TimeGrid::Power { gamma: 1.5 },
            use_rk2: false,
            cache: FlowCachePolicy::TaylorSeerDit01 {
                min_steps: 5,
                skip_steps: vec![2, 4],
                damp_d0: 0.75,
                damp_d1: 0.65,
            },
        };
        let grid6 = build_time_grid_for_spec(&spec_multi).unwrap();
        let mut cache_multi = FlowResidualCache::new(&spec_multi.cache);
        let (mut m0, mut m1, mut m_reused) = (0usize, 0usize, Vec::new());
        for (step, &t) in grid6.iter().take(6).enumerate() {
            let action = spec_multi.cache_action_at(step);
            let (_h1, reused) = cache_multi
                .eval_dit01(
                    &[0.5, -0.5],
                    t,
                    action,
                    |inp| { m0 += 1; Ok(inp.iter().map(|&v| v + 0.1 * t).collect()) },
                    |inp| { m1 += 1; Ok(inp.iter().map(|&v| v + 0.2 * t).collect()) },
                )
                .unwrap();
            if reused {
                m_reused.push(step);
            }
            if step < 4 {
                assert!(!cache_multi.is_empty(), "must keep history until step 4 (at step {step})");
            } else {
                assert!(cache_multi.is_empty(), "must clear buffers at step {step}");
            }
        }
        assert_eq!(m_reused, vec![2, 4]);
        assert_eq!((m0, m1), (4, 4));

        // 3. Non-finite extrapolation falls back cleanly and clears when action=ReuseAndRelease.
        let mut nf_cache = FlowResidualCache::new(&spec_single.cache);
        nf_cache
            .eval_dit01(&[0.0], 1.0, CacheStepAction::Record, |_| Ok(vec![f32::MAX]), |h| Ok(vec![h[0]]))
            .unwrap();
        nf_cache
            .eval_dit01(&[0.0], 0.7, CacheStepAction::Record, |_| Ok(vec![-f32::MAX]), |h| Ok(vec![h[0]]))
            .unwrap();
        let (mut fc0, mut fc1) = (0usize, 0usize);
        let (h1, reused) = nf_cache
            .eval_dit01(
                &[0.0],
                0.4,
                CacheStepAction::ReuseAndRelease,
                |_| { fc0 += 1; Ok(vec![0.5]) },
                |h| { fc1 += 1; Ok(vec![h[0] + 0.25]) },
            )
            .unwrap();
        assert!(!reused);
        assert_eq!((fc0, fc1), (1, 1));
        assert_eq!(h1, vec![0.75]);
        assert!(nf_cache.is_empty());

        // 4. LegacyDit1 releases cached residual right after the final odd reuse step.
        let spec_odd = FlowSolverSpec::from_legacy(5, 1).unwrap();
        let mut odd_cache = FlowResidualCache::new(&spec_odd.cache);
        let mut odd_reused = Vec::new();
        for step in 0..5 {
            let action = spec_odd.cache_action_at(step);
            let (_h1, reused) = odd_cache
                .eval_dit01(&[1.0], 1.0 - step as f32 * 0.2, action, |x| Ok(x.to_vec()), |x| Ok(vec![x[0] + 0.5]))
                .unwrap();
            if reused {
                odd_reused.push(step);
            }
            if step >= 3 {
                assert!(odd_cache.is_empty(), "LegacyDit1 must clear after last reuse step 3");
            }
        }
        assert_eq!(odd_reused, vec![3]);
    }

    #[test]
    fn rk2_midpoint_bypasses_and_preserves_taylorseer_history_in_both_solvers() {
        let spec = FlowSolverSpec {
            steps: 5,
            grid: TimeGrid::Uniform,
            use_rk2: true,
            cache: FlowCachePolicy::TaylorSeerDit01 {
                min_steps: 4,
                skip_steps: vec![2],
                damp_d0: 0.75,
                damp_d1: 0.65,
            },
        };
        let expected_actions = vec![
            CacheStepAction::Record,          // step 0
            CacheStepAction::Bypass,          // step 0 RK2 midpoint (MUST NOT clear step-0 history)
            CacheStepAction::Record,          // step 1
            CacheStepAction::ReuseAndRelease, // step 2 (extrapolates from step 0 & step 1, then drops)
            CacheStepAction::Release,         // step 3
            CacheStepAction::Release,         // step 4
        ];

        // 1. solve_window_ab3_spec
        let (frames, n) = (4, 4 * LATENT_DIM);
        let (random, source) = (vec![1.0f32; n], vec![0.0f32; n]);
        let mut win_cache = FlowResidualCache::new(&spec.cache);
        let (mut win_actions, mut win_reused, mut win_d0, mut win_d1) = (Vec::new(), Vec::new(), 0usize, 0usize);
        let mut win_idx = 0usize;
        let _ = solve_window_ab3_spec(&random, &source, &[], frames, frames, 0, &spec, |inp, t, action| {
            win_actions.push(action);
            let (h1, reused) = win_cache.eval_dit01(
                inp,
                t,
                action,
                |x| { win_d0 += 1; Ok(x.iter().map(|&v| v + 0.1 * t).collect()) },
                |x| { win_d1 += 1; Ok(x.iter().map(|&v| v + 0.2 * t).collect()) },
            )?;
            if reused {
                win_reused.push(win_idx);
            }
            if action == CacheStepAction::Bypass {
                assert!(!win_cache.is_empty(), "RK2 midpoint must preserve step-0 TaylorSeer history");
            }
            if win_idx >= 3 {
                assert!(win_cache.is_empty(), "cache must be empty immediately after step 2");
            }
            win_idx += 1;
            Ok(vec![h1[0] * 0.0 + 0.25; n])
        })
        .unwrap();
        assert_eq!(win_actions, expected_actions);
        assert_eq!(win_reused, vec![3], "eval index 3 is solver step 2");
        assert_eq!((win_d0, win_d1), (5, 5), "6 total NFEs minus 1 skipped step 2");
        assert!(win_cache.is_empty());

        // 2. solve_standalone_ab3_spec
        let mut cli_cache = FlowResidualCache::new(&spec.cache);
        let (mut cli_actions, mut cli_reused, mut cli_d0, mut cli_d1) = (Vec::new(), Vec::new(), 0usize, 0usize);
        let mut cli_idx = 0usize;
        let _ = solve_standalone_ab3_spec(vec![1.0, 2.0], &spec, |inp, t, action| {
            cli_actions.push(action);
            let (h1, reused) = cli_cache.eval_dit01(
                inp,
                t,
                action,
                |x| { cli_d0 += 1; Ok(x.iter().map(|&v| v + 0.1 * t).collect()) },
                |x| { cli_d1 += 1; Ok(x.iter().map(|&v| v + 0.2 * t).collect()) },
            )?;
            if reused {
                cli_reused.push(cli_idx);
            }
            if action == CacheStepAction::Bypass {
                assert!(!cli_cache.is_empty(), "RK2 midpoint must preserve step-0 TaylorSeer history");
            }
            if cli_idx >= 3 {
                assert!(cli_cache.is_empty(), "cache must be empty immediately after step 2");
            }
            cli_idx += 1;
            Ok(vec![h1[0] * 0.0 + 0.25, h1[1] * 0.0 - 0.5])
        })
        .unwrap();
        assert_eq!(cli_actions, expected_actions);
        assert_eq!(cli_reused, vec![3]);
        assert_eq!((cli_d0, cli_d1), (5, 5));
        assert!(cli_cache.is_empty());

        // 3. Also verify Power grid + rk2=true path inside solve_standalone_ab3_spec.
        let power_rk2 = FlowSolverSpec {
            grid: TimeGrid::Power { gamma: 1.4 },
            ..spec
        };
        let mut p_cache = FlowResidualCache::new(&power_rk2.cache);
        let (mut p_actions, mut p_reused) = (Vec::new(), 0usize);
        let _ = solve_standalone_ab3_spec(vec![1.0, 2.0], &power_rk2, |inp, t, action| {
            p_actions.push(action);
            let (h1, reused) = p_cache.eval_dit01(
                inp,
                t,
                action,
                |x| Ok(x.iter().map(|&v| v + 0.1 * t).collect()),
                |x| Ok(x.iter().map(|&v| v + 0.2 * t).collect()),
            )?;
            if reused {
                p_reused += 1;
            }
            Ok(vec![h1[0] * 0.0 + 0.25, h1[1] * 0.0 - 0.5])
        })
        .unwrap();
        assert_eq!(p_actions, expected_actions);
        assert_eq!(p_reused, 1);
        assert!(p_cache.is_empty());
    }
}
