//! Shared PCM16 mono WAV writer and basic PCM quality metrics for `voice-cli`.

use std::fs::File;
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::Path;

fn write_wav_header(
    w: &mut impl Write,
    sample_rate: u32,
    sample_count: usize,
) -> io::Result<()> {
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let bytes_per_sample: u32 = u32::from(bits_per_sample / 8);
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate
        .checked_mul(u32::from(num_channels))
        .and_then(|v| v.checked_mul(bytes_per_sample))
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "WAV byte_rate overflow"))?;
    let data_bytes: u32 = sample_count
        .checked_mul(bytes_per_sample as usize)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "WAV data size exceeds u32::MAX"))?;
    let riff_size: u32 = data_bytes
        .checked_add(36)
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "WAV RIFF size exceeds u32::MAX"))?;

    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    w.write_all(&1u16.to_le_bytes())?; // AudioFormat = 1 (PCM)
    w.write_all(&num_channels.to_le_bytes())?;
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&bits_per_sample.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())
}

/// Write mono 16-bit PCM standard RIFF WAV file from `i16` samples in O(1) memory.
pub(crate) fn write_wav_i16(path: &Path, sample_rate: u32, pcm: &[i16]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    write_wav_header(&mut w, sample_rate, pcm.len())?;
    for &sample in pcm {
        w.write_all(&sample.to_le_bytes())?;
    }
    w.flush()
}

/// Write mono 16-bit PCM standard RIFF WAV file from normalized `f32` samples in O(1) memory.
pub(crate) fn write_wav_pcm16_mono(
    path: &Path,
    sample_rate: u32,
    samples: &[f32],
) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    write_wav_header(&mut w, sample_rate, samples.len())?;
    for &s in samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let sample = (clamped * i16::MAX as f32).round() as i16;
        w.write_all(&sample.to_le_bytes())?;
    }
    w.flush()
}

/// Compute `(rms_db, peak_abs, non_finite_count)` for an `f32` PCM buffer.
pub(crate) fn compute_pcm_quality(pcm: &[f32]) -> (f64, f32, usize) {
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    let mut non_finite = 0usize;
    for &s in pcm {
        if !s.is_finite() {
            non_finite += 1;
        } else {
            sum_sq += (s as f64) * (s as f64);
            let a = s.abs();
            if a > peak {
                peak = a;
            }
        }
    }
    let rms = if !pcm.is_empty() {
        (sum_sq / pcm.len() as f64).sqrt()
    } else {
        0.0
    };
    let rms_db = 20.0 * rms.max(1e-12).log10();
    (rms_db, peak, non_finite)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_i16_and_f32_emit_identical_header_and_pcm16_payload() {
        let sr = 48_000u32;
        let samples_f32 = [
            0.0f32,
            1.0,
            -1.0,
            1.75,
            -1.75,
            0.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let expected_i16 = [
            0i16,
            i16::MAX,
            -i16::MAX,
            i16::MAX,
            -i16::MAX,
            (0.5f32 * i16::MAX as f32).round() as i16,
            0,
            0,
            0,
        ];

        let dir = std::env::temp_dir().join(format!("voice_cli_wav_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        let path_i16 = dir.join("i16.wav");
        let path_f32 = dir.join("f32.wav");

        write_wav_i16(&path_i16, sr, &expected_i16).expect("write i16 wav");
        write_wav_pcm16_mono(&path_f32, sr, &samples_f32).expect("write f32 wav");

        let bytes_i16 = std::fs::read(&path_i16).expect("read i16 wav");
        let bytes_f32 = std::fs::read(&path_f32).expect("read f32 wav");
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(bytes_i16, bytes_f32);

        let data_bytes = (expected_i16.len() * 2) as u32;
        let mut expected_hdr = Vec::with_capacity(44);
        expected_hdr.extend_from_slice(b"RIFF");
        expected_hdr.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
        expected_hdr.extend_from_slice(b"WAVE");
        expected_hdr.extend_from_slice(b"fmt ");
        expected_hdr.extend_from_slice(&16u32.to_le_bytes());
        expected_hdr.extend_from_slice(&1u16.to_le_bytes());
        expected_hdr.extend_from_slice(&1u16.to_le_bytes());
        expected_hdr.extend_from_slice(&sr.to_le_bytes());
        expected_hdr.extend_from_slice(&(sr * 2).to_le_bytes());
        expected_hdr.extend_from_slice(&2u16.to_le_bytes());
        expected_hdr.extend_from_slice(&16u16.to_le_bytes());
        expected_hdr.extend_from_slice(b"data");
        expected_hdr.extend_from_slice(&data_bytes.to_le_bytes());

        assert_eq!(&bytes_i16[..44], expected_hdr.as_slice());
        assert_eq!(bytes_i16.len(), 44 + data_bytes as usize);
        for (chunk, &exp) in bytes_i16[44..].as_chunks::<2>().0.iter().zip(&expected_i16) {
            assert_eq!(i16::from_le_bytes(*chunk), exp);
        }
    }

    #[test]
    fn write_wav_header_rejects_u32_overflow() {
        let mut sink = Vec::new();
        let err = write_wav_header(&mut sink, 48_000, (u32::MAX as usize) / 2).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        let err_rate = write_wav_header(&mut sink, u32::MAX, 0).unwrap_err();
        assert_eq!(err_rate.kind(), ErrorKind::InvalidInput);
        assert!(sink.is_empty());
    }
}
