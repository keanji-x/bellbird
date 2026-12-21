//! Shared PCM16 WAV writers (mono & streaming mono/stereo) and PCM quality metrics for `voice-cli`.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, ErrorKind, Seek, SeekFrom, Write};
use std::path::Path;

fn validate_wav_format(sample_rate: u32, channels: u16) -> io::Result<(u16, u32)> {
    if sample_rate == 0 {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "WAV sample_rate must be > 0",
        ));
    }
    if channels != 1 && channels != 2 {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("WAV channels must be 1 or 2, got {channels}"),
        ));
    }
    let bytes_per_sample: u16 = 2;
    let block_align: u16 = channels
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "WAV block_align overflow"))?;
    let byte_rate: u32 = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "WAV byte_rate overflow"))?;
    Ok((block_align, byte_rate))
}

fn write_wav_header_with_channels(
    w: &mut impl Write,
    sample_rate: u32,
    channels: u16,
    data_bytes: u32,
) -> io::Result<()> {
    let bits_per_sample: u16 = 16;
    let (block_align, byte_rate) = validate_wav_format(sample_rate, channels)?;
    let riff_size: u32 = data_bytes
        .checked_add(36)
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "WAV RIFF size exceeds u32::MAX"))?;

    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    w.write_all(&1u16.to_le_bytes())?; // AudioFormat = 1 (PCM)
    w.write_all(&channels.to_le_bytes())?;
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&bits_per_sample.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())
}

fn write_wav_header(
    w: &mut impl Write,
    sample_rate: u32,
    sample_count: usize,
) -> io::Result<()> {
    let data_bytes: u32 = sample_count
        .checked_mul(2)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "WAV data size exceeds u32::MAX"))?;
    write_wav_header_with_channels(w, sample_rate, 1, data_bytes)
}

fn checked_chunk_append(
    current_data_bytes: u32,
    chunk_len: usize,
    block_align: u16,
) -> io::Result<u32> {
    let align = usize::from(block_align);
    if !chunk_len.is_multiple_of(align) {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("PCM chunk length {chunk_len} is not a multiple of block_align {align}"),
        ));
    }
    let add = u32::try_from(chunk_len)
        .map_err(|_| io::Error::new(ErrorKind::InvalidInput, "WAV chunk size exceeds u32::MAX"))?;
    let next = current_data_bytes
        .checked_add(add)
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "WAV data size exceeds u32::MAX"))?;
    let _riff_size = next
        .checked_add(36)
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "WAV RIFF size exceeds u32::MAX"))?;
    Ok(next)
}

/// O(1)-memory streaming PCM16 RIFF WAV writer supporting mono (`channels = 1`) and
/// interleaved stereo (`channels = 2`).
///
/// Writes a 44-byte placeholder header on [`create`](Self::create), streams raw PCM16 LE chunks
/// with frame-alignment and `u32` RIFF overflow checks, and seeks back to patch the final header
/// in [`finish`](Self::finish).
pub(crate) struct StreamingWavWriter {
    writer: BufWriter<File>,
    sample_rate: u32,
    channels: u16,
    block_align: u16,
    data_bytes: u32,
}

impl StreamingWavWriter {
    /// Create a new WAV file exclusively (`O_CREAT | O_EXCL`), refusing to overwrite any existing file.
    pub(crate) fn create_exclusive(path: &Path, sample_rate: u32, channels: u16) -> io::Result<Self> {
        let (block_align, _) = validate_wav_format(sample_rate, channels)?;
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        let mut writer = BufWriter::new(file);
        write_wav_header_with_channels(&mut writer, sample_rate, channels, 0)?;
        Ok(Self {
            writer,
            sample_rate,
            channels,
            block_align,
            data_bytes: 0,
        })
    }

    pub(crate) fn write_pcm16_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        let next = checked_chunk_append(self.data_bytes, bytes.len(), self.block_align)?;
        self.writer.write_all(bytes)?;
        self.data_bytes = next;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> io::Result<u32> {
        self.writer.flush()?;
        self.writer.seek(SeekFrom::Start(0))?;
        write_wav_header_with_channels(
            &mut self.writer,
            self.sample_rate,
            self.channels,
            self.data_bytes,
        )?;
        self.writer.flush()?;
        Ok(self.data_bytes)
    }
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

    #[test]
    fn streaming_wav_writer_supports_mono_and_stereo_chunked_writes() {
        let dir = std::env::temp_dir().join(format!("voice_cli_stream_wav_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");

        // Mono chunked write
        let mono_path = dir.join("mono.wav");
        let mut mono = StreamingWavWriter::create_exclusive(&mono_path, 24_000, 1).unwrap();
        let c1 = [1i16.to_le_bytes(), (-2i16).to_le_bytes()].concat();
        let c2 = [32767i16.to_le_bytes()].concat();
        mono.write_pcm16_bytes(&c1).unwrap();
        assert_eq!(mono.write_pcm16_bytes(&[0u8; 1]).unwrap_err().kind(), ErrorKind::InvalidInput);
        mono.write_pcm16_bytes(&c2).unwrap();
        assert_eq!(mono.finish().unwrap(), 6);
        let mb = std::fs::read(&mono_path).unwrap();
        assert_eq!(mb.len(), 50);
        assert_eq!(&mb[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(mb[4..8].try_into().unwrap()), 42);
        assert_eq!(u16::from_le_bytes(mb[22..24].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(mb[24..28].try_into().unwrap()), 24_000);
        assert_eq!(u32::from_le_bytes(mb[28..32].try_into().unwrap()), 48_000);
        assert_eq!(u16::from_le_bytes(mb[32..34].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(mb[40..44].try_into().unwrap()), 6);
        assert_eq!(&mb[44..48], &c1);
        assert_eq!(&mb[48..50], &c2);

        // Stereo chunked write (48 kHz, num_channels=2, block_align=4, byte_rate=192000)
        let stereo_path = dir.join("stereo.wav");
        let mut stereo = StreamingWavWriter::create_exclusive(&stereo_path, 48_000, 2).unwrap();
        let s1 = [100i16, -100, 200, -200].into_iter().flat_map(i16::to_le_bytes).collect::<Vec<_>>();
        let s2 = [300i16, -300].into_iter().flat_map(i16::to_le_bytes).collect::<Vec<_>>();
        stereo.write_pcm16_bytes(&s1).unwrap();
        assert_eq!(stereo.write_pcm16_bytes(&[0u8; 2]).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(stereo.write_pcm16_bytes(&[0u8; 3]).unwrap_err().kind(), ErrorKind::InvalidInput);
        stereo.write_pcm16_bytes(&s2).unwrap();
        assert_eq!(stereo.finish().unwrap(), 12);
        let sb = std::fs::read(&stereo_path).unwrap();
        assert_eq!(sb.len(), 56);
        assert_eq!(&sb[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(sb[4..8].try_into().unwrap()), 48);
        assert_eq!(&sb[8..12], b"WAVE");
        assert_eq!(u16::from_le_bytes(sb[22..24].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(sb[24..28].try_into().unwrap()), 48_000);
        assert_eq!(u32::from_le_bytes(sb[28..32].try_into().unwrap()), 192_000);
        assert_eq!(u16::from_le_bytes(sb[32..34].try_into().unwrap()), 4);
        assert_eq!(u16::from_le_bytes(sb[34..36].try_into().unwrap()), 16);
        assert_eq!(&sb[36..40], b"data");
        assert_eq!(u32::from_le_bytes(sb[40..44].try_into().unwrap()), 12);
        assert_eq!(&sb[44..52], &s1);
        assert_eq!(&sb[52..56], &s2);

        // Invalid formats rejected
        assert_eq!(StreamingWavWriter::create_exclusive(&dir.join("bad0.wav"), 48_000, 0).err().unwrap().kind(), ErrorKind::InvalidInput);
        assert_eq!(StreamingWavWriter::create_exclusive(&dir.join("bad3.wav"), 48_000, 3).err().unwrap().kind(), ErrorKind::InvalidInput);
        assert_eq!(StreamingWavWriter::create_exclusive(&dir.join("bad_sr.wav"), 0, 2).err().unwrap().kind(), ErrorKind::InvalidInput);

        // RIFF u32 overflow protection on append
        assert_eq!(checked_chunk_append(u32::MAX - 36, 0, 4).unwrap(), u32::MAX - 36);
        assert_eq!(checked_chunk_append(u32::MAX - 36, 4, 4).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(checked_chunk_append(u32::MAX - 40, 8, 4).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(checked_chunk_append(0, 4096, 4).unwrap(), 4096);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
