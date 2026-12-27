//! Optional word alignment from the single reader's native-rate mono PCM16.
//! Positions are item-local samples, never synthesized milliseconds.

use std::time::{Duration, Instant};

pub const MAX_TOKENS: usize = 384;
pub const MAX_TOKEN_INTS: usize = 3 * MAX_TOKENS;
const REFERENCE_HZ: u32 = 24_000;
const MAX_HOPS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AlignmentMode {
    Off = 0,
    WordDsp = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignmentToken {
    pub span16_start: u16,
    pub span16_end: u16,
    pub start_frame: i32,
    pub end_frame: i32,
}

impl AlignmentToken {
    pub fn packed(self) -> [i32; 3] {
        let span = (u32::from(self.span16_start) << 16) | u32::from(self.span16_end);
        [span as i32, self.start_frame, self.end_frame]
    }
}

/// A number expansion or an English word occupies one source span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Atom {
    pub start: u16,
    pub end: u16,
    pub syllables: u16,
    pub clause_start: bool,
}

/// The frontend drops all text and origin maps before returning this compact plan.
#[derive(Debug, Default)]
pub struct AlignmentPlan {
    atoms: Vec<Atom>,
    pub reliable: bool,
}

impl AlignmentPlan {
    pub fn new() -> Self {
        Self {
            atoms: Vec::with_capacity(MAX_TOKENS),
            reliable: true,
        }
    }

    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    pub fn push(&mut self, atom: Atom) {
        if !self.reliable
            || self.atoms.len() == MAX_TOKENS
            || atom.start >= atom.end
            || atom.syllables == 0
            || self.atoms.last().is_some_and(|prev| prev.end > atom.start)
        {
            self.reliable = false;
            return;
        }
        self.atoms.push(atom);
    }
}

/// Three nested one-pole low passes give four bands split near 300, 1200 and
/// 3400 Hz at 24 kHz. Carry filter and hop state across arbitrary read sizes.
#[derive(Default)]
struct Onset {
    low: [f32; 3],
    energy: [f32; 4],
    previous: [f32; 4],
    has_signal: bool,
}

impl Onset {
    fn sample(&mut self, x: f32, coeff: [f32; 3]) {
        let mut prev = 0.;
        for ((state, energy), alpha) in self.low.iter_mut().zip(&mut self.energy).zip(coeff) {
            *state += alpha * (x - *state);
            let band = *state - prev;
            *energy += band * band;
            prev = *state;
        }
        self.energy[3] += (x - prev) * (x - prev);
    }

    fn flush(&mut self, hop: usize) -> f32 {
        // Require one hop above the noise floor. Reuse the four band energies
        // before resetting them, including the final zero-padded partial hop.
        if !self.has_signal && self.energy.iter().sum::<f32>() >= hop as f32 * 1e-4 {
            self.has_signal = true;
        }
        let mut flux = 0.;
        for (energy, prev) in self.energy.iter_mut().zip(&mut self.previous) {
            // Floor near -50 dBFS keeps quantization noise from creating onsets.
            let log = (*energy / (hop as f32 * 1e-5)).ln_1p();
            flux += (log - *prev).max(0.);
            *prev = log;
            *energy = 0.;
        }
        (flux / 16.).min(1.)
    }
}

pub struct ItemAlignmentCollector {
    atoms: Box<[Atom]>,
    onset: Onset,
    hop: usize,
    coeff: [f32; 3],
    odf: Vec<f32>,
    samples: usize,
    valid: bool,
}

impl ItemAlignmentCollector {
    /// Use the final PCM rate. Decline fractional 10 ms hops to avoid timing drift.
    pub fn new(plan: AlignmentPlan, rate: u32) -> Option<Self> {
        if !(8_000..=192_000).contains(&rate) || !rate.is_multiple_of(100) {
            return None;
        }
        // Preserve the 24 kHz filter poles over equal wall-clock intervals.
        let coeff = [0.0755f32, 0.2696, 0.5894].map(|alpha| {
            if rate == REFERENCE_HZ {
                alpha
            } else {
                1. - (1. - alpha).powf(REFERENCE_HZ as f32 / rate as f32)
            }
        });
        (plan.reliable && !plan.atoms.is_empty()).then(|| Self {
            atoms: plan.atoms.into_boxed_slice(),
            onset: Onset::default(),
            hop: rate as usize / 100,
            coeff,
            odf: Vec::with_capacity(MAX_HOPS),
            samples: 0,
            valid: true,
        })
    }

    /// PCM reads must contain whole samples. Invalid reads disable this item.
    pub fn feed_pcm16_le(&mut self, bytes: &[u8]) {
        if !self.valid
            || !bytes.len().is_multiple_of(2)
            || bytes.len() / 2 > MAX_HOPS * self.hop - self.samples
        {
            self.valid = false;
            return;
        }
        for &pair in bytes.as_chunks::<2>().0 {
            self.onset
                .sample(i16::from_le_bytes(pair) as f32 / 32768., self.coeff);
            self.samples += 1;
            if self.samples.is_multiple_of(self.hop) {
                self.odf.push(self.onset.flush(self.hop));
            }
        }
    }

    pub fn finish(mut self, mut cancelled: impl FnMut() -> bool) -> Vec<AlignmentToken> {
        if !self.valid || self.samples == 0 || cancelled() {
            return Vec::new();
        }
        if !self.samples.is_multiple_of(self.hop) {
            self.odf.push(self.onset.flush(self.hop));
        }
        // Without acoustic evidence the duration prior alone fabricates tokens.
        if !self.onset.has_signal {
            return Vec::new();
        }
        let start = Instant::now();
        let mut stop = || cancelled() || start.elapsed() > Duration::from_millis(15);
        let Some(boundaries) = self.boundaries(&mut stop) else {
            return Vec::new();
        };
        let mut tokens = Vec::with_capacity(self.atoms.len());
        let (mut last_end, mut last_frame) = (0, 0);
        for (atom, pair) in self.atoms.iter().zip(boundaries.windows(2)) {
            let (lo, hi) = (pair[0], pair[1]);
            if atom.start < last_end
                || atom.end <= atom.start
                || lo < last_frame
                || lo >= hi
                || hi > self.samples
            {
                return Vec::new();
            }
            tokens.push(AlignmentToken {
                span16_start: atom.start,
                span16_end: atom.end,
                start_frame: lo as i32,
                end_frame: hi as i32,
            });
            (last_end, last_frame) = (atom.end, hi);
        }
        if stop() {
            Vec::new()
        } else {
            tokens
        }
    }

    // Viterbi over boundaries, with a narrow window around the cumulative
    // syllable prior. Only two cost rows and byte-sized backpointers survive.
    fn boundaries(&self, stop: &mut impl FnMut() -> bool) -> Option<Vec<usize>> {
        const WIDTH: usize = 33;
        let n = self.atoms.len();
        let hops = self.odf.len();
        if hops < n {
            return None;
        }
        let weight = |i: usize| {
            self.atoms[i].syllables as f32
                + if self.atoms.get(i + 1).is_some_and(|a| a.clause_start) {
                    0.8
                } else {
                    0.
                }
        };
        let first = self
            .odf
            .iter()
            .position(|&x| x > 0.08)
            .unwrap_or(0)
            .min(hops - n);
        let unit = (hops - first) as f32 / (0..n).map(weight).sum::<f32>();
        let mut origins = vec![first; n + 1];
        let mut parents = vec![[0u8; WIDTH]; n + 1];
        let mut costs = [f32::INFINITY; WIDTH];
        costs[0] = 0.;
        let mut expected = first as f32;
        for row in 1..=n {
            if stop() {
                return None;
            }
            let duration = weight(row - 1) * unit;
            expected += duration;
            let base = if row == n {
                hops
            } else {
                (expected.round() as usize)
                    .saturating_sub(WIDTH / 2)
                    .max(first + row)
            };
            origins[row] = base;
            let mut next = [f32::INFINITY; WIDTH];
            for (col, best) in next.iter_mut().enumerate() {
                let t = base + col;
                if t > hops - (n - row) {
                    break;
                }
                let onset = if row == n {
                    0.
                } else if self.atoms[row].clause_start {
                    2. * self.odf[t]
                } else {
                    self.odf[t]
                };
                let prior = ((t as f32 - expected) / unit.max(4.)).powi(2) * 0.25 - onset;
                for (k, &cost) in costs.iter().enumerate() {
                    let prev = origins[row - 1] + k;
                    if prev >= t {
                        break;
                    }
                    let error = ((t - prev) as f32 - duration) / duration.max(2.);
                    let candidate = cost + error * error + prior;
                    if candidate < *best {
                        *best = candidate;
                        parents[row][col] = k as u8;
                    }
                }
            }
            costs = next;
        }
        if !costs[0].is_finite() {
            return None;
        }
        let mut col = 0;
        origins[n] = self.samples;
        for row in (1..=n).rev() {
            col = parents[row][col] as usize;
            origins[row - 1] = (origins[row - 1] + col) * self.hop;
        }
        Some(origins)
    }
}

#[forbid(unsafe_code)]
pub mod lyric_align;

#[cfg(test)]
mod tests;
