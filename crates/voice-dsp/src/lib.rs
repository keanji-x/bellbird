//! Pure-Rust audio DSP primitives (`voice-dsp`): pitch-synchronous WSOLA/Sonic time-scale
//! modification, silence trimming, pause scaling, PCM16 encoding, windowed-sinc resampling,
//! and center-cropped inverse STFT.

pub mod istft;
pub mod loudness;
pub mod music_dsp;
pub mod resample;
pub mod sonic;

pub use istft::{InverseStft, StereoIstft, StreamingIstft, StreamingStereoIstft};
pub use loudness::{
    BoundedLoudnessLeveler, AUDIOBOOK_ACTIVE_GATE_RMS, AUDIOBOOK_EMA_ALPHA,
    AUDIOBOOK_MAX_GAIN_DB, AUDIOBOOK_SLEW_DB_PER_FRAME, AUDIOBOOK_TARGET_RMS_DBFS,
    AUDIOBOOK_WARMUP_ACTIVE_FRAMES,
};
pub use music_dsp::{
    apply_cosine_fade_in_stereo_pcm16_in_place, apply_cosine_fade_out_stereo_pcm16_in_place,
    check_stereo_pcm16_health, encode_stereo_wav_header, equal_power_crossfade_stereo_pcm16,
    equal_power_crossfade_stereo_pcm16_into, has_non_finite_f32, parse_stereo_wav_header,
    validate_atomic_wav_target, write_stereo_wav_atomic, AtomicWavTemp, MusicDspError,
    StereoPcmHealth, StereoPcmHealthMeter, StereoWavInfo, ALBUM_GAP_FRAMES,
    ALBUM_HEAD_FADE_FRAMES, ALBUM_TAIL_FADE_FRAMES, HARMONIC_SOFT_BLEND_FRAMES,
    MANUAL_SKIP_FADE_FRAMES, MUSIC_CHANNELS, MUSIC_FRAME_BYTES, MUSIC_SAMPLE_RATE,
    WAV_HEADER_BYTES,
};
pub use resample::StreamingResampler;
pub use sonic::{
    f32_to_pcm16_le, f32_to_pcm16_le_with_gain_limit, is_low_energy_silence, scale_pause_ms,
    SonicStreamScaler, SonicTimeScaler, StreamingSilenceTrimmer,
};
