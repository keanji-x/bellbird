//! Pure-Rust audio DSP primitives (`voice-dsp`): pitch-synchronous WSOLA/Sonic time-scale
//! modification, silence trimming, pause scaling, PCM16 encoding, windowed-sinc resampling,
//! and center-cropped inverse STFT.

pub mod istft;
pub mod resample;
pub mod sonic;

pub use istft::{InverseStft, StereoIstft, StreamingIstft, StreamingStereoIstft};
pub use resample::StreamingResampler;
pub use sonic::{
    f32_to_pcm16_le, f32_to_pcm16_le_with_gain_limit, is_low_energy_silence, scale_pause_ms,
    SonicStreamScaler, SonicTimeScaler, StreamingSilenceTrimmer,
};
