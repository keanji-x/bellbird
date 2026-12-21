//! Pull-mode 48 kHz stereo music generation stream and progress state for `voice-service`.

use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use serde::Deserialize;
use voice_contract::{CancelToken, ChunkMeta, TtsError};
use voice_runtime::NpuLeaseGuard;

pub const MUSIC_SAMPLE_RATE: u32 = 48_000;
pub const MUSIC_CHANNELS: u16 = 2;
pub const MUSIC_FRAME_BYTES: usize = 4; // 2 channels * 2 bytes (PCM16 LE)
pub const MAX_MUSIC_REQUEST_JSON_BYTES: usize = 64 * 1024;
pub const MAX_DIT_STEPS: usize = 64;
pub const MUSIC_CHANNEL_DEPTH: usize = 8;
pub const SELF_CHECK_CAPTION: &str =
    "warm ambient lofi piano, soft vinyl crackle, relaxing study beat";

pub const MUSIC_STAGE_ENCODING_TEXT: u8 = 0;
pub const MUSIC_STAGE_COMPOSING_LM: u8 = 1;
pub const MUSIC_STAGE_RENDERING_FLOW: u8 = 2;
pub const MUSIC_STAGE_DECODING_AUDIO: u8 = 3;
pub const MUSIC_STAGE_DONE: u8 = 4;

/// C-ABI compatible snapshot of background music generation progress (pull-only, zero JNI callbacks).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BellbirdMusicProgress {
    pub stage: u8,
    pub _pad: [u8; 3],
    pub current: u32,
    pub total: u32,
    pub _pad2: u32,
    pub emitted_samples: u64,
}

/// Strictly validated parameters parsed from `bellbird_music_open_stream` JSON.
#[derive(Debug, Clone, Deserialize)]
pub struct MusicRequestParams {
    pub caption: String,
    #[serde(default)]
    pub lyrics: String,
    pub duration_secs: f32,
    #[serde(default)]
    pub bpm: Option<u16>,
    #[serde(default)]
    pub keyscale: Option<String>,
    #[serde(default)]
    pub timesignature: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub rep_penalty: Option<f32>,
    #[serde(default)]
    pub dit_steps: Option<usize>,
    #[serde(default)]
    pub dit_cache: Option<u32>,
    #[serde(default)]
    pub loop_depth: Option<usize>,
}

impl MusicRequestParams {
    pub fn validate(&self) -> Result<(), TtsError> {
        if self.caption.trim().is_empty() {
            return Err(TtsError::InvalidArgument("caption must not be empty".into()));
        }
        if !self.duration_secs.is_finite() || !(2.0..=120.0).contains(&self.duration_secs) {
            return Err(TtsError::InvalidArgument(format!(
                "duration_secs {} must be finite and within [2.0, 120.0]",
                self.duration_secs
            )));
        }
        if let Some(t) = self.temperature {
            if !t.is_finite() || t < 0.0 {
                return Err(TtsError::InvalidArgument("invalid temperature".into()));
            }
        }
        if let Some(p) = self.top_p {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) || p == 0.0 {
                return Err(TtsError::InvalidArgument("invalid top_p".into()));
            }
        }
        if let Some(r) = self.rep_penalty {
            if !r.is_finite() || r <= 0.0 {
                return Err(TtsError::InvalidArgument("invalid rep_penalty".into()));
            }
        }
        if let Some(steps) = self.dit_steps {
            if !(1..=MAX_DIT_STEPS).contains(&steps) {
                return Err(TtsError::InvalidArgument(format!(
                    "dit_steps {steps} must be within 1..={MAX_DIT_STEPS}"
                )));
            }
        }
        if self.dit_cache.is_some_and(|c| c > 2) {
            return Err(TtsError::InvalidArgument("dit_cache must be 0..=2".into()));
        }
        if let Some(d) = self.loop_depth {
            if d != 1 && d != 2 {
                return Err(TtsError::InvalidArgument("loop_depth must be 1 or 2".into()));
            }
        }
        Ok(())
    }

    pub fn self_check() -> Self {
        Self {
            caption: SELF_CHECK_CAPTION.to_string(),
            lyrics: String::new(),
            duration_secs: 10.0,
            bpm: Some(86),
            keyscale: None,
            timesignature: None,
            language: None,
            seed: 42,
            temperature: None,
            top_k: None,
            top_p: None,
            rep_penalty: None,
            dit_steps: None,
            dit_cache: None,
            loop_depth: None,
        }
    }
}

pub fn parse_music_request_json(json: &str) -> Result<MusicRequestParams, TtsError> {
    if json.len() > MAX_MUSIC_REQUEST_JSON_BYTES {
        return Err(TtsError::InvalidArgument(format!(
            "request_json exceeds {MAX_MUSIC_REQUEST_JSON_BYTES} bytes"
        )));
    }
    let params: MusicRequestParams = serde_json::from_str(json)
        .map_err(|e| TtsError::InvalidArgument(format!("invalid music request json: {e}")))?;
    params.validate()?;
    Ok(params)
}

/// Convert interleaved stereo `f32` samples to little-endian `i16` stereo PCM bytes.
/// Drops a dangling odd sample so byte count is always a multiple of [`MUSIC_FRAME_BYTES`].
pub fn f32_stereo_to_pcm16_le(samples: &[f32], out: &mut Vec<u8>) {
    let aligned = samples.len() - (samples.len() % 2);
    out.reserve(aligned * 2);
    for &s in &samples[..aligned] {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
}

/// Internal runner trait decoupled from `voice-ace` so `mock-backend` builds cleanly.
pub(crate) trait MusicRunner: Send + Sync {
    fn run_streaming(
        &self,
        params: &MusicRequestParams,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError>;
}

#[cfg(any(feature = "ace", test))]
pub(crate) struct AceRunnerAdapter(pub(crate) Arc<dyn voice_ace::AceMusicRunner>);

#[cfg(any(feature = "ace", test))]
impl MusicRunner for AceRunnerAdapter {
    fn run_streaming(
        &self,
        params: &MusicRequestParams,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        let mut sample_params = voice_ace::music::SampleParams::default();
        if let Some(t) = params.temperature {
            sample_params.temperature = t;
        }
        if let Some(k) = params.top_k {
            sample_params.top_k = k;
        }
        if let Some(p) = params.top_p {
            sample_params.top_p = p;
        }
        if let Some(r) = params.rep_penalty {
            sample_params.rep_penalty = r;
        }
        let req = voice_ace::MusicRequest {
            prompt: voice_ace::frontend::SongPrompt {
                caption: params.caption.clone(),
                lyrics: params.lyrics.clone(),
                duration_secs: params.duration_secs,
                bpm: params.bpm,
                keyscale: params.keyscale.clone(),
                timesignature: params.timesignature.clone(),
                language: params.language.clone(),
            },
            seed: params.seed,
            sample_params,
            dit_steps: params.dit_steps,
            dit_cache: params.dit_cache,
            loop_depth: params.loop_depth,
            initial_reference_latents: None,
        };
        let mut prog_cb = |p: voice_ace::MusicProgress| {
            let code = match p.stage {
                voice_ace::MusicStage::EncodingText => MUSIC_STAGE_ENCODING_TEXT,
                voice_ace::MusicStage::ComposingLm => MUSIC_STAGE_COMPOSING_LM,
                voice_ace::MusicStage::RenderingFlow => MUSIC_STAGE_RENDERING_FLOW,
                voice_ace::MusicStage::DecodingAudio => MUSIC_STAGE_DECODING_AUDIO,
            };
            on_progress(
                code,
                u32::try_from(p.current).unwrap_or(u32::MAX),
                u32::try_from(p.total).unwrap_or(u32::MAX),
            );
        };
        self.0
            .generate_streaming(&req, cancel, &mut prog_cb, on_pcm_f32)?;
        Ok(())
    }
}

enum MusicStreamMsg {
    Pcm(Vec<u8>),
    Err(TtsError),
    Eof,
}

struct MusicReaderState {
    rx: Option<Receiver<MusicStreamMsg>>,
    pending: Vec<u8>,
    pending_off: usize,
    finished: bool,
}

/// Opaque Pull-mode 48 kHz stereo music generation stream.
///
/// Field declaration order guarantees `reader` and `worker` drop BEFORE `_lease`, so the worker
/// thread exits completely before releasing exclusive NPU ownership.
pub struct MusicStreamHandle {
    reader: Mutex<MusicReaderState>,
    cancel: CancelToken,
    progress: Arc<Mutex<BellbirdMusicProgress>>,
    worker: Option<JoinHandle<()>>,
    _lease: Option<NpuLeaseGuard>,
}

impl MusicStreamHandle {
    pub(crate) fn spawn(
        runner: Arc<dyn MusicRunner>,
        params: MusicRequestParams,
        cancel: CancelToken,
        lease: Option<NpuLeaseGuard>,
    ) -> Result<Self, TtsError> {
        let (tx, rx) = mpsc::sync_channel::<MusicStreamMsg>(MUSIC_CHANNEL_DEPTH);
        let progress = Arc::new(Mutex::new(BellbirdMusicProgress::default()));
        let worker_progress = Arc::clone(&progress);
        let worker_cancel = cancel.clone();

        let worker = std::thread::Builder::new()
            .name("bellbird-music".into())
            .spawn(move || {
                let mut on_progress = |stage: u8, current: u32, total: u32| {
                    if let Ok(mut guard) = worker_progress.lock() {
                        guard.stage = stage;
                        guard.current = current;
                        guard.total = total;
                    }
                };
                let mut aborted_send = false;
                let mut on_pcm_f32 = |samples: &[f32]| {
                    if aborted_send || worker_cancel.is_cancelled() {
                        return;
                    }
                    let mut bytes = Vec::with_capacity(samples.len() * 2);
                    f32_stereo_to_pcm16_le(samples, &mut bytes);
                    if bytes.is_empty() {
                        return;
                    }
                    let added_samples = (bytes.len() / 2) as u64;
                    if tx.send(MusicStreamMsg::Pcm(bytes)).is_err() {
                        aborted_send = true;
                        worker_cancel.cancel();
                        return;
                    }
                    if let Ok(mut guard) = worker_progress.lock() {
                        guard.emitted_samples =
                            guard.emitted_samples.saturating_add(added_samples);
                    }
                };
                let res = runner.run_streaming(
                    &params,
                    &worker_cancel,
                    &mut on_progress,
                    &mut on_pcm_f32,
                );
                match res {
                    Ok(()) if !worker_cancel.is_cancelled() => {
                        if let Ok(mut guard) = worker_progress.lock() {
                            guard.stage = MUSIC_STAGE_DONE;
                            if guard.total > 0 {
                                guard.current = guard.total;
                            }
                        }
                        let _ = tx.send(MusicStreamMsg::Eof);
                    }
                    Ok(()) => {
                        let _ = tx.send(MusicStreamMsg::Err(TtsError::Cancelled));
                    }
                    Err(err) => {
                        let _ = tx.send(MusicStreamMsg::Err(err));
                    }
                }
            })
            .map_err(|e| TtsError::Internal(format!("spawn music worker failed: {e}")))?;

        Ok(Self {
            reader: Mutex::new(MusicReaderState {
                rx: Some(rx),
                pending: Vec::new(),
                pending_off: 0,
                finished: false,
            }),
            cancel,
            progress,
            worker: Some(worker),
            _lease: lease,
        })
    }

    pub fn progress(&self) -> BellbirdMusicProgress {
        self.progress
            .lock()
            .map(|g| *g)
            .unwrap_or_default()
    }

    /// Pull 48 kHz stereo PCM16 LE bytes using interior mutability (`&self`) so concurrent
    /// `progress(&self)` polling never creates overlapping `&mut`/`&` borrows across FFI.
    pub fn read_pcm_into(&self, out_buf: &mut [u8]) -> Result<Option<ChunkMeta>, TtsError> {
        if out_buf.len() < MUSIC_FRAME_BYTES {
            return Err(TtsError::InvalidArgument(
                "out_buf must hold at least one stereo PCM16 frame (4 bytes)".into(),
            ));
        }
        let mut reader = self
            .reader
            .lock()
            .map_err(|_| TtsError::Internal("music reader mutex poisoned".into()))?;
        if reader.finished {
            return Ok(None);
        }
        if self.cancel.is_cancelled() {
            reader.finished = true;
            return Err(TtsError::Cancelled);
        }
        let max_bytes = (out_buf.len() / MUSIC_FRAME_BYTES) * MUSIC_FRAME_BYTES;
        let mut written = 0usize;

        while written < max_bytes {
            let avail = reader.pending.len().saturating_sub(reader.pending_off);
            if avail > 0 {
                let take = (max_bytes - written).min(avail);
                let aligned_take = (take / MUSIC_FRAME_BYTES) * MUSIC_FRAME_BYTES;
                if aligned_take == 0 {
                    break;
                }
                let off = reader.pending_off;
                out_buf[written..written + aligned_take]
                    .copy_from_slice(&reader.pending[off..off + aligned_take]);
                reader.pending_off += aligned_take;
                written += aligned_take;
                if reader.pending_off >= reader.pending.len() {
                    reader.pending.clear();
                    reader.pending_off = 0;
                }
                continue;
            }
            if written > 0 {
                // Return already-buffered bytes immediately for low latency.
                break;
            }
            let Some(rx) = reader.rx.as_ref() else {
                reader.finished = true;
                return Ok(None);
            };
            match rx.recv() {
                Ok(MusicStreamMsg::Pcm(chunk)) => {
                    if self.cancel.is_cancelled() {
                        reader.finished = true;
                        return Err(TtsError::Cancelled);
                    }
                    reader.pending = chunk;
                    reader.pending_off = 0;
                }
                Ok(MusicStreamMsg::Err(err)) => {
                    reader.finished = true;
                    return Err(err);
                }
                Ok(MusicStreamMsg::Eof) => {
                    reader.finished = true;
                    return Ok(None);
                }
                Err(_) => {
                    reader.finished = true;
                    return Err(if self.cancel.is_cancelled() {
                        TtsError::Cancelled
                    } else {
                        TtsError::Internal("music worker terminated unexpectedly".into())
                    });
                }
            }
        }

        if self.cancel.is_cancelled() {
            reader.finished = true;
            return Err(TtsError::Cancelled);
        }
        let bytes_written = u32::try_from(written).unwrap_or(u32::MAX);
        Ok(Some(ChunkMeta {
            bytes_written,
            is_final: false,
        }))
    }
}

impl Drop for MusicStreamHandle {
    fn drop(&mut self) {
        self.cancel.cancel();
        // Drop receiver BEFORE joining worker so a full sync_channel can never deadlock.
        if let Ok(mut reader) = self.reader.lock() {
            drop(reader.rx.take());
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::ptr;
    use std::sync::atomic::AtomicBool;

    use crate::ffi::{
        bellbird_model_modality, bellbird_music_get_progress, bellbird_music_open_self_check,
        bellbird_music_open_stream, bellbird_music_read_pcm_into, bellbird_music_stream_free,
        VoiceChunkMeta, VoiceStatus,
    };
    use crate::{
        current_engine, is_htp_active, list_voices, output_sample_rate, runtime, unload_model,
        DefaultMusicBinding, ModelModality, ModelSourceKey, DEFAULT_MUSIC_SLOT, DEFAULT_TTS_SLOT,
        INIT_MUTEX, TEST_GLOBAL_SERVICE_LOCK,
    };
    use voice_runtime::{LoadedModel, MemoryFootprint, NpuPolicy, ResidencyState};

    struct DummyMusicModel {
        healthy: AtomicBool,
    }
    impl LoadedModel for DummyMusicModel {
        fn model_id(&self) -> &str { "dummy-ace" }
        fn arch(&self) -> &str { "ace_music" }
        fn npu_policy(&self) -> NpuPolicy { NpuPolicy::ExclusiveNpu }
        fn residency(&self) -> ResidencyState { ResidencyState::Active }
        fn memory_footprint(&self) -> MemoryFootprint { MemoryFootprint::default() }
        fn park_npu(&self) -> Result<(), TtsError> { Ok(()) }
        fn activate_npu(&self) -> Result<(), TtsError> { Ok(()) }
        fn is_healthy(&self) -> bool { self.healthy.load(std::sync::atomic::Ordering::Acquire) }
        fn as_any(&self) -> &dyn std::any::Any { self }
        fn into_any_arc(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync> { self }
    }

    struct FakeMusicRunner {
        chunks: usize,
        chunk_frames: usize,
        wait_cancel: bool,
        seen_caption: Mutex<String>,
    }
    impl MusicRunner for FakeMusicRunner {
        fn run_streaming(
            &self,
            params: &MusicRequestParams,
            cancel: &CancelToken,
            on_progress: &mut dyn FnMut(u8, u32, u32),
            on_pcm_f32: &mut dyn FnMut(&[f32]),
        ) -> Result<(), TtsError> {
            *self.seen_caption.lock().unwrap() = params.caption.clone();
            on_progress(MUSIC_STAGE_ENCODING_TEXT, 2, 2);
            on_progress(MUSIC_STAGE_COMPOSING_LM, 1, 4);
            if self.wait_cancel {
                while !cancel.is_cancelled() {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                return Err(TtsError::Cancelled);
            }
            let buf = vec![0.5f32; self.chunk_frames * 2];
            for i in 0..self.chunks {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                on_progress(MUSIC_STAGE_DECODING_AUDIO, (i + 1) as u32, self.chunks as u32);
                on_pcm_f32(&buf);
            }
            Ok(())
        }
    }

    #[test]
    fn request_json_validation_and_pcm_conversion() {
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0}"#).is_ok());
        assert!(parse_music_request_json(r#"{"caption":"  ","duration_secs":10.0}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":1.9}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":120.1}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":0}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":65}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":1}"#).is_ok());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":64}"#).is_ok());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_cache":3}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"loop_depth":3}"#).is_err());
        let huge = format!(r#"{{"caption":"{}","duration_secs":10.0}}"#, "a".repeat(MAX_MUSIC_REQUEST_JSON_BYTES));
        assert!(parse_music_request_json(&huge).is_err());

        let mut out = Vec::new();
        // Includes clipping bounds, NaN safety, and dangling odd sample drop.
        f32_stereo_to_pcm16_le(&[2.0, -2.0, f32::NAN, 0.5, 0.25], &mut out);
        assert_eq!(out.len(), 8);
        let s = |i: usize| i16::from_le_bytes([out[i * 2], out[i * 2 + 1]]);
        assert_eq!((s(0), s(1), s(2)), (32767, -32767, 0));
        assert!(s(3) > 16380);
    }

    #[test]
    fn music_modality_routing_alignment_progress_cancel_and_self_check() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_tts = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };
        let prev_music = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };

        let model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
        let protected = runtime().register_protected(Arc::clone(&model) as Arc<dyn LoadedModel>).unwrap();
        let handle_id = protected.handle();
        let runner = Arc::new(FakeMusicRunner {
            chunks: 3,
            chunk_frames: 6,
            wait_cancel: false,
            seen_caption: Mutex::new(String::new()),
        });
        {
            let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(DefaultMusicBinding {
                protected,
                model: Arc::clone(&model) as Arc<dyn LoadedModel>,
                runner: Arc::clone(&runner) as Arc<dyn MusicRunner>,
                thermal: runtime().thermal().clone(),
                source: ModelSourceKey::Path("ace_test.qtts".into()),
            });
        }

        assert_eq!(bellbird_model_modality(), ModelModality::Music as u8);
        assert_eq!(output_sample_rate(), MUSIC_SAMPLE_RATE);
        assert!(is_htp_active());
        assert!(list_voices().is_empty());
        assert!(matches!(current_engine(), Err(TtsError::InvalidModel(msg)) if msg.contains("music")));

        model.healthy.store(false, std::sync::atomic::Ordering::Release);
        assert!(!is_htp_active());
        model.healthy.store(true, std::sync::atomic::Ordering::Release);

        // Open stream via C-ABI and read with odd buffer length (10 bytes -> aligned to 8 bytes).
        let req_json = CString::new(r#"{"caption":"night rain piano","duration_secs":8.0,"bpm":90}"#).unwrap();
        let mut h: *mut MusicStreamHandle = ptr::null_mut();
        unsafe {
            assert_eq!(bellbird_music_open_stream(req_json.as_ptr(), ptr::null(), &mut h), VoiceStatus::Ok);
            assert!(!h.is_null());

            // Buffer < 4 bytes rejected.
            let mut tiny = [0u8; 3];
            let mut meta = VoiceChunkMeta { bytes_written: 9, is_final: 1 };
            assert_eq!(bellbird_music_read_pcm_into(h, tiny.as_mut_ptr(), tiny.len(), &mut meta), VoiceStatus::ErrInvalidArg);
            assert_eq!((meta.bytes_written, meta.is_final), (0, 0));

            let mut buf = [0u8; 10];
            let mut total_bytes = 0usize;
            loop {
                let st = bellbird_music_read_pcm_into(h, buf.as_mut_ptr(), buf.len(), &mut meta);
                assert_eq!(st, VoiceStatus::Ok);
                assert_eq!(meta.bytes_written as usize % MUSIC_FRAME_BYTES, 0);
                total_bytes += meta.bytes_written as usize;
                if meta.is_final != 0 {
                    break;
                }
            }
            assert_eq!(total_bytes, 3 * 6 * MUSIC_FRAME_BYTES);
            let mut prog = BellbirdMusicProgress::default();
            assert_eq!(bellbird_music_get_progress(h, &mut prog), VoiceStatus::Ok);
            assert_eq!(prog.stage, MUSIC_STAGE_DONE);
            assert_eq!(prog.emitted_samples, (3 * 6 * 2) as u64);
            bellbird_music_stream_free(h);
        }

        // Verify self-check uses fixed public caption.
        unsafe {
            let mut sc: *mut MusicStreamHandle = ptr::null_mut();
            assert_eq!(bellbird_music_open_self_check(ptr::null(), &mut sc), VoiceStatus::Ok);
            let mut buf = [0u8; 64];
            let mut meta = VoiceChunkMeta { bytes_written: 0, is_final: 0 };
            while meta.is_final == 0 {
                assert_eq!(bellbird_music_read_pcm_into(sc, buf.as_mut_ptr(), buf.len(), &mut meta), VoiceStatus::Ok);
            }
            bellbird_music_stream_free(sc);
        }
        assert_eq!(runner.seen_caption.lock().unwrap().as_str(), SELF_CHECK_CAPTION);

        // Unload clears DEFAULT_MUSIC_SLOT cleanly.
        unload_model(handle_id).unwrap();
        assert_eq!(bellbird_model_modality(), ModelModality::Unknown as u8);
        assert_eq!(output_sample_rate(), 0);

        // Cancellation test with waiting worker.
        let cancel_model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
        let cancel_prot = runtime().register_protected(Arc::clone(&cancel_model) as Arc<dyn LoadedModel>).unwrap();
        let cancel_hid = cancel_prot.handle();
        let cancel_runner = Arc::new(FakeMusicRunner {
            chunks: 1,
            chunk_frames: 4,
            wait_cancel: true,
            seen_caption: Mutex::new(String::new()),
        });
        {
            let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(DefaultMusicBinding {
                protected: cancel_prot,
                model: cancel_model,
                runner: cancel_runner,
                thermal: runtime().thermal().clone(),
                source: ModelSourceKey::Path("ace_cancel.qtts".into()),
            });
        }
        let tok = CancelToken::new();
        let s = crate::open_music_stream(MusicRequestParams::self_check(), tok.clone()).unwrap();
        tok.cancel();
        let mut buf = [0u8; 16];
        assert_eq!(s.read_pcm_into(&mut buf).unwrap_err(), TtsError::Cancelled);
        drop(s);
        unload_model(cancel_hid).unwrap();

        if let Some(binding) = prev_music {
            *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
        if let Some(binding) = prev_tts {
            *DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
    }

    #[test]
    fn ace_runner_adapter_maps_stages_and_audio() {
        struct MockAce;
        impl voice_ace::AceMusicRunner for MockAce {
            fn generate_streaming(
                &self,
                req: &voice_ace::MusicRequest,
                _cancel: &CancelToken,
                on_progress: &mut dyn FnMut(voice_ace::MusicProgress),
                on_pcm_chunk: &mut dyn FnMut(&[f32]),
            ) -> Result<voice_ace::GeneratedSongInfo, TtsError> {
                assert_eq!(req.prompt.caption, "test synth");
                on_progress(voice_ace::MusicProgress {
                    stage: voice_ace::MusicStage::RenderingFlow,
                    current: 2,
                    total: 5,
                });
                on_pcm_chunk(&[0.25, -0.25]);
                Ok(voice_ace::GeneratedSongInfo {
                    sample_rate: MUSIC_SAMPLE_RATE,
                    channels: 2,
                    frames: 1,
                    total_samples: 2,
                    music_tokens: vec![],
                    latents: vec![],
                    timings: voice_ace::StageTimings::default(),
                    resolved_language: "en".into(),
                })
            }
        }
        let adapter = AceRunnerAdapter(Arc::new(MockAce));
        let params = parse_music_request_json(r#"{"caption":"test synth","duration_secs":4.0}"#).unwrap();
        let (mut seen_stage, mut seen_pcm) = (None, 0usize);
        adapter
            .run_streaming(
                &params,
                &CancelToken::new(),
                &mut |st, cur, tot| seen_stage = Some((st, cur, tot)),
                &mut |pcm| seen_pcm += pcm.len(),
            )
            .unwrap();
        assert_eq!(seen_stage, Some((MUSIC_STAGE_RENDERING_FLOW, 2, 5)));
        assert_eq!(seen_pcm, 2);
    }

    #[test]
    fn worker_panic_returns_internal_error_instead_of_eof() {
        struct PanicRunner;
        impl MusicRunner for PanicRunner {
            fn run_streaming(
                &self,
                _params: &MusicRequestParams,
                _cancel: &CancelToken,
                _on_progress: &mut dyn FnMut(u8, u32, u32),
                _on_pcm_f32: &mut dyn FnMut(&[f32]),
            ) -> Result<(), TtsError> {
                panic!("simulated worker crash");
            }
        }
        let handle = MusicStreamHandle::spawn(
            Arc::new(PanicRunner),
            MusicRequestParams::self_check(),
            CancelToken::new(),
            None,
        )
        .unwrap();
        let mut buf = [0u8; 16];
        let err = handle.read_pcm_into(&mut buf).unwrap_err();
        assert!(matches!(err, TtsError::Internal(msg) if msg.contains("unexpectedly")));
    }

    #[test]
    fn concurrent_read_and_progress_poll_are_consistent_and_deadlock_free() {
        struct SlowChunkRunner;
        impl MusicRunner for SlowChunkRunner {
            fn run_streaming(
                &self,
                _params: &MusicRequestParams,
                _cancel: &CancelToken,
                on_progress: &mut dyn FnMut(u8, u32, u32),
                on_pcm_f32: &mut dyn FnMut(&[f32]),
            ) -> Result<(), TtsError> {
                let pcm = vec![0.25f32; 8 * 2];
                for i in 0..6u32 {
                    on_progress(MUSIC_STAGE_DECODING_AUDIO, i + 1, 6);
                    on_pcm_f32(&pcm);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Ok(())
            }
        }
        let handle = Arc::new(
            MusicStreamHandle::spawn(
                Arc::new(SlowChunkRunner),
                MusicRequestParams::self_check(),
                CancelToken::new(),
                None,
            )
            .unwrap(),
        );
        let done = Arc::new(AtomicBool::new(false));
        let poll_handle = Arc::clone(&handle);
        let poll_done = Arc::clone(&done);
        let poller = std::thread::spawn(move || {
            let mut max_emitted = 0u64;
            while !poll_done.load(std::sync::atomic::Ordering::Acquire) {
                let p = poll_handle.progress();
                assert!(p.emitted_samples >= max_emitted);
                max_emitted = p.emitted_samples;
                std::thread::yield_now();
            }
            max_emitted
        });
        let mut total_bytes = 0usize;
        let mut buf = [0u8; 32];
        while let Some(meta) = handle.read_pcm_into(&mut buf).unwrap() {
            total_bytes += meta.bytes_written as usize;
        }
        done.store(true, std::sync::atomic::Ordering::Release);
        let _ = poller.join().unwrap();
        let final_prog = handle.progress();
        assert_eq!(total_bytes, 6 * 8 * MUSIC_FRAME_BYTES);
        assert_eq!(final_prog.stage, MUSIC_STAGE_DONE);
        assert_eq!(final_prog.emitted_samples, (6 * 8 * 2) as u64);
    }

    #[test]
    fn open_music_stream_when_uninitialized_does_not_deadlock() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_music = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };
        let err = crate::open_music_stream(MusicRequestParams::self_check(), CancelToken::new()).err().unwrap();
        assert!(matches!(err, TtsError::NotInitialized | TtsError::InvalidModel(_)));
        if let Some(binding) = prev_music {
            *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
    }
}
