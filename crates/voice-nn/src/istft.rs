//! Center-cropped inverse real STFT with a periodic Hann window.
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::sync::Arc;

pub struct InverseStft {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    hop: usize,
}

impl InverseStft {
    pub fn new(n: usize, hop: usize) -> Self {
        assert!(hop > 0 && hop < n && n.is_multiple_of(2));
        Self {
            fft: FftPlanner::new().plan_fft_inverse(n),
            hop,
            window: (0..n)
                .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos())
                .collect(),
        }
    }
    /// Rows contain log magnitudes followed by phases. Return exactly hop samples per row.
    pub fn decode(&self, rows: &[f32], magnitude_cap: f32) -> Option<Vec<f32>> {
        let n = self.fft.len();
        if rows.is_empty()
            || !rows.len().is_multiple_of(n + 2)
            || !rows.iter().all(|v| v.is_finite())
            || !magnitude_cap.is_finite()
            || magnitude_cap <= 0.
        {
            return None;
        }
        let pad = (n - self.hop) / 2;
        let mut pcm = vec![0.; rows.len() / (n + 2) * self.hop];
        let mut denom = vec![0.; pcm.len()];
        let mut scratch = vec![Complex::default(); self.fft.get_inplace_scratch_len()];
        let mut spectrum = vec![Complex::default(); n];
        for (i, row) in rows.chunks_exact(n + 2).enumerate() {
            let (log, phase) = row.split_at(n / 2 + 1);
            for k in 0..=n / 2 {
                spectrum[k] = Complex::from_polar(log[k].exp().min(magnitude_cap), phase[k]);
                if k > 0 && k < n / 2 {
                    spectrum[n - k] = spectrum[k].conj();
                }
            }
            self.fft.process_with_scratch(&mut spectrum, &mut scratch);
            for (j, (sample, w)) in spectrum.iter().zip(&self.window).enumerate() {
                let Some(pos) = (i * self.hop + j).checked_sub(pad) else {
                    continue;
                };
                if pos >= pcm.len() {
                    break;
                }
                pcm[pos] += sample.re * w;
                denom[pos] += w * w;
            }
        }
        for (v, d) in pcm.iter_mut().zip(denom) {
            *v /= n as f32 * d;
        }
        pcm.iter().all(|v| v.is_finite()).then_some(pcm)
    }
}

#[test]
fn centered_impulse() {
    let fft = InverseStft::new(8, 2);
    let v = fft
        .decode(
            &[
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                std::f32::consts::PI,
                0.,
                std::f32::consts::PI,
                0.,
            ],
            100.,
        )
        .unwrap();
    assert!(v[0].abs() < 1e-5 && (v[1] - 1.).abs() < 1e-5);
    assert!(fft.decode(&[0.; 9], 100.).is_none());
}
