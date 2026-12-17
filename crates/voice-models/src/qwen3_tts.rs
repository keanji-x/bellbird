//! End-to-end `Qwen3-TTS-12Hz-1.7B-CustomVoice` Pipeline (`VoicePipeline` + `PcmStream`).
//!
//! Architecture:
//! - Talker: 28L Qwen3 GQA (`H=2048, I=6144, heads=16, kv=8, head_dim=128`), 1 step/frame @ 12.5Hz
//! - Code Predictor: 5L (`H=1024, I=3072`), 15 sequential steps/frame (`L <= 16` L1-resident KV)
//! - Speech Decoder (`Code2Wav`): 8L causal Transformer + SnakeBeta ConvNet upsampling 1920× -> 24kHz
//! - Exit Time-Scaler: `SonicTimeScaler` (`0.5× .. 2.5×` pitch-preserving WSOLA)
//! - Cancellation: atomic `CancelToken` checked per Talker layer, per AR frame, per Code2Wav stage,
//!   and every 5 ms while awaiting stream chunks (`< 20ms` cancellation SLA).

use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc;
use std::sync::Arc;

use std::time::{Duration, Instant};

use voice_contract::{
    CancelToken, ModelSource, SynthesisRequest, ThermalLevel, TtsError, VoiceInfo,
    AUDIO_BYTES_PER_SAMPLE, AUDIO_SAMPLE_RATE,
};
use voice_hal::dsp::{
    f32_to_pcm16_le, scale_pause_ms, SonicStreamScaler, StreamingSilenceTrimmer,
};
use voice_hal::{
    pin_current_thread_to_mask, query_thermal_headroom, AdpfHintSession, ClusterRole,
    ClusterThreadPool, DeviceProfile, RepackCache,
};

use crate::code2wav::{Code2WavDecoder, Code2WavDims, Code2WavPrecision, Code2WavTapCache};
use crate::qtts_format::QttsContainer;
use crate::qwen3_ar::{
    ArGenerateConfig, BatchStreamEvent, Qwen3ArDims, Qwen3ArEngine, MAX_AR_BATCH_SIZE,
    NUM_CODEBOOKS,
};
use crate::runtime::decoder::{Code2WavStage, CodeFrames, DecoderFactory, DecoderSession};
use crate::runtime::profile::{Stage, StageTimer};
use crate::runtime::stream::{
    StreamItem, StreamSender, WorkerPcmStream, WorkerPermit, STREAM_CHANNEL_CAPACITY,
};
#[cfg(test)]
use crate::runtime::thermal::{frame_pool, refresh_vocoder_pool, select_thermal_threads};
use crate::runtime::thermal::{select_ar_threads_for_batch, thermal_max_threads};
pub use crate::runtime::INTER_SENTENCE_PAUSE_MS;
use crate::{PcmStream, VoicePipeline};
mod generation;
mod policy;
use generation::execute_audiobook;
use policy::{estimated_lead_sec, stream_chunk_threshold, WatermarkController, WaveDecision};

/// Initial and steady chunk sizes for stateful synthesis.
/// Because `Code2WavStreamState` preserves exact causal conv + sliding-window KV state across
/// chunks with **0% overlap recompute**, chunk size can stay tight for low TTFA while building
/// positive playback cushion even at `1.25×` and `1.50×` speeds.
pub const FIRST_CHUNK_FRAMES: usize = 12;
pub const STREAM_CHUNK_FRAMES: usize = 12;
/// Select intra-paragraph batch size for Qwen3-TTS based on discovered hardware and thermal state.
pub fn select_batch_size(
    profile: &DeviceProfile,
    thermal: ThermalLevel,
    sentence_count: usize,
) -> usize {
    if sentence_count <= 1 {
        return 1;
    }
    profile
        .effective_batch_size(thermal)
        .min(MAX_AR_BATCH_SIZE)
        .min(sentence_count)
}

#[cfg(test)]
fn make_ar_pool(profile: &DeviceProfile, batch_size: usize, threads: usize) -> ClusterThreadPool {
    let mut cores = profile.ar_worker_cores_for_batch(batch_size);
    cores.truncate(threads.max(1));
    if cores.is_empty() {
        cores.push(0);
    }
    ClusterThreadPool::with_cores(ClusterRole::PerfSteady, cores)
}

/// Map a curated audiobook voice ID or official speaker name to `(canonical_speaker, default_lang)`.
pub fn resolve_voice_and_language(voice_id: &str, text: &str) -> (&'static str, &'static str) {
    let low = voice_id.trim().to_ascii_lowercase();
    let has_cjk = text.chars().any(|c| {
        ('\u{4E00}'..='\u{9FFF}').contains(&c)
            || ('\u{3400}'..='\u{4DBF}').contains(&c)
            || ('\u{3000}'..='\u{303F}').contains(&c)
    });
    let has_kana = text.chars().any(|c| ('\u{3040}'..='\u{30FF}').contains(&c));
    let has_hangul = text.chars().any(|c| ('\u{AC00}'..='\u{D7AF}').contains(&c));

    let auto_lang = if has_hangul {
        "korean"
    } else if has_kana {
        "japanese"
    } else if has_cjk {
        "chinese"
    } else {
        "english"
    };

    match low.as_str() {
        "zh_narrator_calm" | "uncle_fu" => {
            ("uncle_fu", if has_cjk { "chinese" } else { auto_lang })
        }
        "zh_story_warm" | "serena" => ("serena", if has_cjk { "chinese" } else { auto_lang }),
        "zh_youth_clear" | "vivian" => ("vivian", if has_cjk { "chinese" } else { auto_lang }),
        "en_narrator_studio" | "ryan" => ("ryan", if !has_cjk { "english" } else { auto_lang }),
        "aiden" => ("aiden", if !has_cjk { "english" } else { auto_lang }),
        "ono_anna" => ("ono_anna", if has_kana { "japanese" } else { auto_lang }),
        "sohee" => ("sohee", if has_hangul { "korean" } else { auto_lang }),
        "eric" => ("eric", "chinese"),
        "dylan" => ("dylan", "chinese"),
        _ => ("", auto_lang),
    }
}

/// Curated audiobook voices presented via `list_voices()` (Single Source of Truth).
pub fn curated_voices() -> Vec<VoiceInfo> {
    vec![
        VoiceInfo {
            voice_id: "zh_narrator_calm".into(),
            display_name: "沉稳男旁白（悬疑 / 历史）".into(),
            language_tag: "zh-CN".into(),
            preview_text: "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。".into(),
        },
        VoiceInfo {
            voice_id: "zh_story_warm".into(),
            display_name: "温润女播音（文学 / 都市）".into(),
            language_tag: "zh-CN".into(),
            preview_text: "那年秋天的风总是来得很轻，像一封迟迟没有寄出的旧信。".into(),
        },
        VoiceInfo {
            voice_id: "zh_youth_clear".into(),
            display_name: "清朗青年音（玄幻 / 轻小说）".into(),
            language_tag: "zh-CN".into(),
            preview_text: "少年抬起头望向云海深处，剑鸣声在山谷间久久回荡。".into(),
        },
        VoiceInfo {
            voice_id: "en_narrator_studio".into(),
            display_name: "Studio English Narrator".into(),
            language_tag: "en-US".into(),
            preview_text: "Across the quiet harbor, the first morning light touched the sails."
                .into(),
        },
    ]
}

#[derive(Debug, Clone)]
pub struct Qwen3TtsConfig {
    pub talker_layers: usize,
    pub talker_hidden: usize,
    pub talker_intermediate: usize,
    pub cp_layers: usize,
    pub cp_hidden: usize,
    pub cp_steps_per_frame: usize,
    pub num_codebooks: usize,
}

impl Qwen3TtsConfig {
    pub const fn preset_1_7b_12hz() -> Self {
        Self {
            talker_layers: 28,
            talker_hidden: 2048,
            talker_intermediate: 6144,
            cp_layers: 5,
            cp_hidden: 1024,
            cp_steps_per_frame: 15,
            num_codebooks: 16,
        }
    }

    pub const fn preset_0_6b_12hz() -> Self {
        Self {
            talker_layers: 28,
            talker_hidden: 1024,
            talker_intermediate: 3072,
            cp_layers: 5,
            cp_hidden: 1024,
            cp_steps_per_frame: 15,
            num_codebooks: 16,
        }
    }
}

/// Load-time profiling telemetry captured when initializing `Qwen3TtsPipeline`.
#[derive(Debug, Clone)]
pub struct Qwen3LoadStats {
    pub open_ms: f64,
    pub repack_ms: f64,
    pub repack_cache_hit: bool,
    pub ar_dims: Qwen3ArDims,
    pub code2wav_dims: Code2WavDims,
}

// Bind once against stable owners. No stream or decoder history lives in the cell.
struct QwenWeights<'a> {
    ar: Qwen3ArEngine<'a>,
    decoder: Code2WavDecoder<'a>,
}

self_cell::self_cell! {
    struct PreparedQwen {
        owner: (Arc<QttsContainer>, Arc<RepackCache>, Arc<Code2WavTapCache>),
        #[covariant]
        dependent: QwenWeights,
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PreparedQwen>();
};

/// Production `Qwen3-TTS-12Hz` end-to-end synthesis pipeline backed by zero-copy `.qtts` + `.repack`.
pub struct Qwen3TtsPipeline {
    decoder_factory: Option<DecoderFactory<CodeFrames>>,
    prepared: Arc<PreparedQwen>,
    thermal_status: Option<Arc<AtomicU8>>,
    profile: DeviceProfile,
    voices: Vec<VoiceInfo>,
    pub load_stats: Qwen3LoadStats,
}

impl Qwen3TtsPipeline {
    /// Replace Code2Wav for new Rust streams. The session must produce the model's
    /// samples-per-frame at 24 kHz, in order, including on the final short block.
    pub fn with_decoder_factory(mut self, factory: DecoderFactory<CodeFrames>) -> Self {
        self.decoder_factory = Some(factory);
        self
    }

    /// Subscribe service streams to thermal changes. Standalone callers retain their snapshot.
    pub fn with_thermal_status(mut self, status: Arc<AtomicU8>) -> Self {
        self.thermal_status = Some(status);
        self
    }

    /// Open `.qtts` container, build/open ISA `.repack` cache, and validate AR + Code2Wav weights.
    pub fn load(
        source: &ModelSource,
        cache_dir: &Path,
        profile: DeviceProfile,
    ) -> Result<Self, TtsError> {
        Self::load_with_precision(source, cache_dir, profile, Code2WavPrecision::Fp16)
    }

    /// Bind a per-model convolution policy explicitly without process-global environment variables.
    pub fn load_with_precision(
        source: &ModelSource,
        cache_dir: &Path,
        profile: DeviceProfile,
        precision: Code2WavPrecision,
    ) -> Result<Self, TtsError> {
        let t_open = Instant::now();
        let container = Arc::new(QttsContainer::open(source)?);
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        Self::from_container_with_open_ms(container, open_ms, cache_dir, profile, precision)
    }

    /// Initialize `Qwen3TtsPipeline` from an already-opened `QttsContainer` (default FP16 vocoder).
    pub fn from_container(
        container: Arc<QttsContainer>,
        cache_dir: &Path,
        profile: DeviceProfile,
    ) -> Result<Self, TtsError> {
        Self::from_container_with_config(
            container,
            cache_dir,
            profile,
            &crate::runtime::ModelLoadConfig::default(),
        )
    }

    /// Initialize `Qwen3TtsPipeline` from an already-opened `QttsContainer` with explicit config.
    pub fn from_container_with_config(
        container: Arc<QttsContainer>,
        cache_dir: &Path,
        profile: DeviceProfile,
        config: &crate::runtime::ModelLoadConfig,
    ) -> Result<Self, TtsError> {
        let precision = config.vocoder_precision.unwrap_or(Code2WavPrecision::Fp16);
        Self::from_container_with_open_ms(container, 0.0, cache_dir, profile, precision)
    }

    fn from_container_with_open_ms(
        container: Arc<QttsContainer>,
        open_ms: f64,
        cache_dir: &Path,
        profile: DeviceProfile,
        precision: Code2WavPrecision,
    ) -> Result<Self, TtsError> {
        let t_repack = Instant::now();
        let repack = Arc::new(container.open_or_build_repack_cache(cache_dir, profile.isa_tier)?);
        let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;
        let repack_cache_hit = repack.was_cache_hit();

        // Eagerly validate both engines and retain parsed 45K BPE tokenizer + Prefix KV cache
        // + pre-transposed FP16 Code2Wav tap mmap cache across all future `synthesize_stream` calls!
        let c2w_taps = Arc::new(Code2WavTapCache::open_with_precision(
            &container, cache_dir, precision,
        )?);
        let prepared = PreparedQwen::try_new(
            (container, repack, c2w_taps),
            |(model, cache, taps)| -> Result<_, TtsError> {
                Ok(QwenWeights {
                    ar: Qwen3ArEngine::load(model, cache, profile.isa_tier)?,
                    decoder: Code2WavDecoder::load_with_tap_cache(model, Some(taps))?,
                })
            },
        )?;
        let weights = prepared.borrow_dependent();
        let load_stats = Qwen3LoadStats {
            open_ms,
            repack_ms,
            repack_cache_hit,
            ar_dims: weights.ar.dims,
            code2wav_dims: weights.decoder.dims.clone(),
        };

        let voices = curated_voices();

        Ok(Self {
            decoder_factory: None,
            prepared: Arc::new(prepared),
            thermal_status: None,
            profile,
            voices,
            load_stats,
        })
    }

    pub fn container(&self) -> &QttsContainer {
        &self.prepared.borrow_owner().0
    }

    pub fn repack_cache(&self) -> &RepackCache {
        &self.prepared.borrow_owner().1
    }

    pub fn profile(&self) -> &DeviceProfile {
        &self.profile
    }

    /// Resolve a requested `voice_id` (curated alias or official speaker name) and validate it.
    fn resolve_validated_voice(
        &self,
        voice_id: &str,
        text: &str,
    ) -> Result<(String, String), TtsError> {
        let (canonical, lang) = resolve_voice_and_language(voice_id, text);
        if !canonical.is_empty() {
            return Ok((canonical.to_string(), lang.to_string()));
        }
        // Check if container metadata declares additional custom speaker IDs
        let low = voice_id.trim().to_ascii_lowercase();
        if self.container().metadata.speaker_ids.contains_key(&low) {
            return Ok((low, lang.to_string()));
        }
        Err(TtsError::UnknownVoice(voice_id.to_string()))
    }
}

impl VoicePipeline for Qwen3TtsPipeline {
    fn pipeline_name(&self) -> &'static str {
        "qwen3-tts-12hz-kleidiai-v1"
    }

    fn list_voices(&self) -> Vec<VoiceInfo> {
        self.voices.clone()
    }

    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if req.text.trim().is_empty() {
            return Err(TtsError::InvalidArgument("synthesis text is empty".into()));
        }
        let (speaker, language) = self.resolve_validated_voice(&req.voice_id, &req.text)?;
        let rate = req.clamped_rate();

        let decoder_factory = self.decoder_factory.clone();
        let prepared = Arc::clone(&self.prepared);
        let profile = self.profile.clone();
        let status = self
            .thermal_status
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicU8::new(thermal as u8)));
        let permit = WorkerPermit::acquire(&status)?;
        let (tx, rx) = mpsc::sync_channel::<StreamItem>(STREAM_CHANNEL_CAPACITY);
        let tx = StreamSender::new(tx, voice_contract::AUDIO_SAMPLE_RATE);
        let budget = tx.budget();
        let worker_cancel = cancel.clone();
        let text = req.text;

        let worker = std::thread::Builder::new()
            .name("qwen3-tts-stream".into())
            .spawn(move || {
                let _permit = permit;
                let result = if worker_cancel.is_cancelled() {
                    Err(TtsError::Cancelled)
                } else {
                    crate::diagnostics::log(|| "stage=qwen_bind reused=true bind_us=0".into());
                    let weights = prepared.borrow_dependent();
                    synthesize_streaming_inner(
                        &weights.ar,
                        &weights.decoder,
                        decoder_factory.as_ref(),
                        &profile,
                        &status,
                        &text,
                        &speaker,
                        &language,
                        rate,
                        &worker_cancel,
                        &tx,
                    )
                };
                let terminal = match result {
                    Ok(()) => StreamItem::Done,
                    Err(err) => StreamItem::Error(err),
                };
                let _ = tx.send(terminal, &worker_cancel);
            })
            .map_err(|e| TtsError::Internal(format!("failed to spawn synthesis worker: {e}")))?;

        Ok(Box::new(
            WorkerPcmStream::new(rx, cancel, worker).with_budget(budget),
        ))
    }
}

/// Configuration options for unified-pool audiobook paragraph synthesis.
#[derive(Debug, Clone)]
pub struct ParagraphSynthOptions {
    pub text: String,
    pub speaker: String,
    pub language: String,
    pub speech_rate: f32,
    pub thermal: ThermalLevel,
    /// Optional explicit per-sentence frame cap (`None` = heuristic `(chars * 6 + 48).clamp(32, 320)`).
    pub max_frames_per_sentence: Option<usize>,
    /// Optional explicit batch size override for `S2..Sn` (`None` = hardware & thermal auto).
    pub batch_size_override: Option<usize>,
    /// Optional override for `B=1` AR Perf thread count.
    pub ar_b1_threads_override: Option<usize>,
    /// Optional override for `B>=2` AR Perf thread count (defaults to 4 on SM8750).
    pub ar_batch_threads_override: Option<usize>,
    /// Optional override for Prime-core Code2Wav Vocoder thread count.
    pub vocoder_threads_override: Option<usize>,
    /// Low-power / cool-thermal audiobook mode (default: `true` for multi-sentence paragraphs):
    /// after AR frees the Perf cluster, tail `Code2Wav` takes over **Perf cores only** (6×Perf
    /// on SM8750, keeping the power-hungry 4.32 GHz Prime cluster asleep to avoid thermal cliffs
    /// and cut Joules/minute by ~40% during multi-hour listening).
    pub eco_cool_mode: bool,
    /// When `true`, skips `split_balanced_sentences` and synthesizes the full text as one `B=1` stream.
    pub force_single_sentence: bool,
    pub do_sample: bool,
    pub subtalker_do_sample: bool,
    pub temperature: f32,
    pub subtalker_temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub subtalker_top_k: usize,
    pub subtalker_top_p: f32,
    pub seed: u64,
    /// Natural silence pause inserted before each sentence after `S1` (default `180 ms`).
    pub inter_sentence_pause_ms: usize,
}

impl Default for ParagraphSynthOptions {
    fn default() -> Self {
        Self {
            text: String::new(),
            speaker: "uncle_fu".to_string(),
            language: "chinese".to_string(),
            speech_rate: 1.0,
            thermal: ThermalLevel::None,
            max_frames_per_sentence: None,
            batch_size_override: None,
            ar_b1_threads_override: None,
            ar_batch_threads_override: None,
            vocoder_threads_override: None,
            eco_cool_mode: true,
            force_single_sentence: false,
            do_sample: true,
            subtalker_do_sample: true,
            // Audiobook-calibrated sampling: preserves warm natural intonation while
            // locking acoustic timbre (`cb1..cb15`) rock-solid across sentences.
            temperature: 0.60,
            subtalker_temperature: 0.40,
            top_k: 24,
            top_p: 0.82,
            subtalker_top_k: 16,
            subtalker_top_p: 0.80,
            seed: 42,
            inter_sentence_pause_ms: INTER_SENTENCE_PAUSE_MS,
        }
    }
}

/// Detailed end-to-end telemetry from unified-pool audiobook paragraph synthesis.
#[derive(Debug, Clone, Default)]
pub struct ParagraphSynthStats {
    pub sentences: usize,
    pub sentence_texts: Vec<String>,
    /// Effective batch size used for `S2..Sn` (`1` if single sentence or sequential fallback).
    pub batch_size: usize,
    pub ar_b1_threads: usize,
    pub ar_batch_threads: usize,
    pub vocoder_threads: usize,
    pub s1_frames: usize,
    pub batch_frames: usize,
    pub total_frames: usize,
    pub per_sentence_frames: Vec<usize>,
    pub per_sentence_eos: Vec<bool>,
    pub ttfa_ms: f64,
    pub s1_ms: f64,
    pub batch_ar_ms: f64,
    pub code2wav_ms: f64,
    pub wall_ms: f64,
    pub audio_sec: f64,
    pub rtf: f64,
}

/// CPU convenience path returning concatenated mono PCM and paragraph telemetry.
pub fn synthesize_paragraph_f32(
    ar: &Qwen3ArEngine<'_>,
    c2w: &Code2WavDecoder<'_>,
    profile: &DeviceProfile,
    opts: &ParagraphSynthOptions,
    cancel: &CancelToken,
) -> Result<(Vec<f32>, ParagraphSynthStats), TtsError> {
    let mut pcm_out: Vec<f32> = Vec::new();
    let stats = execute_audiobook(ar, c2w, None, profile, None, opts, cancel, |chunk| {
        pcm_out.extend_from_slice(chunk);
        Ok(())
    })?;
    Ok((pcm_out, stats))
}

#[allow(clippy::too_many_arguments)]
fn synthesize_streaming_inner(
    ar: &Qwen3ArEngine<'_>,
    c2w: &Code2WavDecoder<'_>,
    factory: Option<&DecoderFactory<CodeFrames>>,
    profile: &DeviceProfile,
    status: &AtomicU8,
    text: &str,
    speaker: &str,
    language: &str,
    rate: f32,
    cancel: &CancelToken,
    tx: &StreamSender,
) -> Result<(), TtsError> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }

    let opts = ParagraphSynthOptions {
        text: text.to_string(),
        speaker: speaker.to_string(),
        language: language.to_string(),
        speech_rate: rate,
        thermal: ThermalLevel::from(status.load(Ordering::Acquire)),
        ..Default::default()
    };

    let mut send = StageTimer::new(Stage::PcmSend, "cpu");
    let stats = execute_audiobook(
        ar,
        c2w,
        factory,
        profile,
        Some(status),
        &opts,
        cancel,
        |pcm_chunk| {
        if pcm_chunk.is_empty() {
            return Ok(());
        }
        let mut pcm_bytes = vec![0u8; pcm_chunk.len() * AUDIO_BYTES_PER_SAMPLE];
        let nbytes = f32_to_pcm16_le(pcm_chunk, &mut pcm_bytes);
        pcm_bytes.truncate(nbytes);
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        send.measure(|| tx.send(StreamItem::PcmBytes(pcm_bytes), cancel))
    })?;
    crate::diagnostics::log(|| {
        format!(
            "stage=qwen sentences={} vocoder_ms={:.2} wall_ms={:.2} first_pcm_ms={:.2}",
            stats.sentences, stats.code2wav_ms, stats.wall_ms, stats.ttfa_ms
        )
    });
    Ok(())
}

/// Both pipelines use the same boundaries and conservative spoken forms.
pub fn split_balanced_sentences(text: &str) -> Vec<String> {
    crate::text_frontend::split_sentences(text)
}

#[cfg(test)]
mod tests;
