//! Persistent process-wide VoxCPM prompt & tokenizer cache shared across synthesis streams.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use voice_contract::TtsError;

use super::tokenizer::VoxCpmTokenizer;
use voice_runtime::package::QttsContainer;

/// Acoustic voice-locking prompt (`prompt_text` + exact aligned latent patches `[P_ref][patch_size * feat_dim]`).
/// Conditioned via `feat_encoder` (`LocEnc`) — requires ZERO AudioVAE encoder weights and locks
/// VoxCPM 1.5's speaker timbre 100% consistently across every sentence and session!
#[derive(Debug, Clone)]
pub struct VoxCpmVoicePrompt {
    pub(crate) origin: voice_models::voice_store::AnchorOrigin,
    pub prompt_text: String,
    pub prompt_patches: Vec<Vec<f32>>,
    /// Optional cached `feat_encoder` embeddings `[P_ref * hidden_size]` so subsequent sentences
    /// skip redundant `LocEnc` forward passes completely!
    pub cached_feat_embeds: Option<Vec<f32>>,
    /// True iff `prompt_patches` are directly verified in-memory to be `AudioVaeEncoder` output
    /// (cloned audio from `create_voice_from_pcm`, or in-memory re-encoded Voice Design
    /// preview/anchor), so downstream callers can skip a redundant
    /// `AudioVAE -> preprocess -> AudioVaeEncoder` round-trip.
    ///
    /// Disk-reloaded `.bbvoice` records always use `false` because `.bbvoice` does not encode
    /// encoder-normalization provenance.
    #[allow(dead_code)]
    pub(crate) encoder_normalized: bool,
}

impl VoxCpmVoicePrompt {
    /// Construct an un-normalized voice prompt from raw latent patches (e.g. CLI capture).
    pub fn new(
        prompt_text: String,
        prompt_patches: Vec<Vec<f32>>,
        cached_feat_embeds: Option<Vec<f32>>,
    ) -> Self {
        Self {
            origin: Default::default(),
            prompt_text,
            prompt_patches,
            cached_feat_embeds,
            encoder_normalized: false,
        }
    }
}

/// Deterministic FNV-1a 64-bit fingerprint over reference audio patches + optional style control
/// tokens for in-place HTP LM KV prefix caching.
pub(super) fn hash_ref_audio_prefix(patches: &[Vec<f32>], control_tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&mut h, &(patches.len() as u64).to_le_bytes());
    for p in patches {
        mix(&mut h, &(p.len() as u64).to_le_bytes());
        for &v in p {
            mix(&mut h, &v.to_bits().to_le_bytes());
        }
    }
    mix(&mut h, &(control_tokens.len() as u64).to_le_bytes());
    for &tok in control_tokens {
        mix(&mut h, &tok.to_le_bytes());
    }
    h
}

/// Delimiter used to isolate text-only Voice Design anchor caches per sanitized style control
/// prompt without colliding with built-in base keys (e.g. `"voxcpm_default"`) or custom `.bbvoice`
/// IDs (`"custom_*"`).
pub(crate) const STYLE_PROMPT_KEY_SEP: &str = "\u{1f}style\u{1f}";

/// Maximum number of dynamic style-keyed Voice Design anchor entries retained in
/// `VoxCpmSharedCache`. Eviction only ever targets style-keyed entries, never base built-in
/// voice keys or enrolled custom voice prompts.
pub(crate) const MAX_STYLE_PROMPT_CACHE_ENTRIES: usize = 16;

/// Maximum number of raw 48 kHz Voice Design preview anchors (~460 KB PCM each) retained in
/// `VoxCpmSharedCache` for guaranteed preview-to-save reuse. Eviction removes the entire style
/// entry atomically so a cached preview anchor never loses its persistence PCM.
pub(crate) const MAX_DESIGN_AUDIO_CACHE_ENTRIES: usize = 4;

/// Derive a deterministic prompt cache key for a synthesis or Voice Design request.
///
/// - Normal synthesis (`synthesize_stream_with_intent`, `synthesize_batch_stream`) ALWAYS keys by
///   `voice_id` directly (`explicit_style_control = None`) so built-in voices keep their locked
///   base anchor when modulated by delivery presets (`brisk`, `calm_low`, etc.).
/// - Enrolled `.bbvoice` custom voices (`is_custom_voice == true`) ALWAYS key by `voice_id`.
/// - Style-scoped keys (`<voice_id>\x1fstyle\x1f<ctrl>`) are reserved EXCLUSIVELY for explicit
///   unsaved Voice Design preview (`synthesize_voice_design_preview`) and
///   `create_voice_from_style`, keeping temporary design anchors isolated from the neutral base
///   voice anchor.
pub(crate) fn prompt_cache_key(
    voice_id: &str,
    is_custom_voice: bool,
    explicit_style_control: Option<&str>,
) -> String {
    if is_custom_voice {
        return voice_id.to_owned();
    }
    match explicit_style_control.and_then(voice_models::style::sanitize_control_prompt) {
        Some(ctrl) => format!("{voice_id}{STYLE_PROMPT_KEY_SEP}{ctrl}"),
        None => voice_id.to_owned(),
    }
}

#[inline]
pub(crate) fn is_style_prompt_cache_key(key: &str) -> bool {
    key.contains(STYLE_PROMPT_KEY_SEP)
}

#[derive(Debug, Clone)]
struct CachedVoicePrompt {
    // Keep the waveform and EOS flag with the exact preview version until eviction.
    design_audio: Option<(Vec<i16>, bool)>,
    health: Option<(f64, u64, bool)>,
    version: u64,
    prompt: VoxCpmVoicePrompt,
}

/// Persistent process-wide VoxCPM state shared across `VoxCpm15Pipeline::synthesize_stream` calls
/// so 73K-vocab Llama BPE tokenizer parsing (~95 ms) happens ONCE and speaker voice locking
/// persists across every sentence and utterance!
pub struct VoxCpmSharedCache {
    pub tokenizer: Arc<VoxCpmTokenizer>,
    prompts: Mutex<HashMap<String, CachedVoicePrompt>>,
    next_prompt_version: AtomicU64,
}

impl VoxCpmSharedCache {
    fn next_version(&self) -> u64 {
        self.next_prompt_version.fetch_add(1, Ordering::Relaxed) + 1
    }

    #[cfg(test)]
    pub(crate) fn get_prompt(&self, cache_key: &str) -> Option<VoxCpmVoicePrompt> {
        self.prompts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(cache_key)
            .map(|entry| entry.prompt.clone())
    }

    pub(crate) fn get_prompt_snapshot(&self, cache_key: &str) -> Option<(u64, VoxCpmVoicePrompt)> {
        self.prompts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(cache_key)
            .map(|entry| (entry.version, entry.prompt.clone()))
    }

    #[cfg(test)]
    pub(crate) fn publish_prompt(
        &self,
        cache_key: &str,
        candidate: VoxCpmVoicePrompt,
    ) -> Option<(u64, VoxCpmVoicePrompt)> {
        self.publish_prompt_inserted(cache_key, candidate)
            .map(|(ver, prompt, _)| (ver, prompt))
    }

    pub(crate) fn publish_prompt_inserted(
        &self,
        cache_key: &str,
        candidate: VoxCpmVoicePrompt,
    ) -> Option<(u64, VoxCpmVoicePrompt, bool)> {
        self.publish_anchor(cache_key, candidate, None)
    }

    pub(super) fn publish_anchor(
        &self,
        cache_key: &str,
        candidate: VoxCpmVoicePrompt,
        design_audio: Option<(Vec<i16>, bool)>,
    ) -> Option<(u64, VoxCpmVoicePrompt, bool)> {
        // Custom voices MUST only get their enrolled prompt from `set_voices_dir` /
        // `create_voice_from_pcm`, never from cold-start locking (otherwise a concurrent
        // `delete_custom_voice` could be resurrected as an orphaned ghost prompt).
        let base_voice_id = cache_key
            .split(STYLE_PROMPT_KEY_SEP)
            .next()
            .unwrap_or(cache_key);
        if voice_models::voice_store::is_valid_custom_voice_id(base_voice_id) {
            return None;
        }
        let mut prompts = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = prompts.get(cache_key) {
            return Some((existing.version, existing.prompt.clone(), false));
        }
        if is_style_prompt_cache_key(cache_key) {
            // Bound dynamic style-keyed entries by evicting only the oldest style-keyed entry.
            // Never evict custom voice prompts or base built-in voice keys.
            loop {
                let style_count = prompts
                    .keys()
                    .filter(|k| is_style_prompt_cache_key(k))
                    .count();
                if style_count < MAX_STYLE_PROMPT_CACHE_ENTRIES {
                    break;
                }
                let oldest_key = prompts
                    .iter()
                    .filter(|(k, _)| is_style_prompt_cache_key(k))
                    .min_by_key(|(_, entry)| entry.version)
                    .map(|(k, _)| k.clone());
                let Some(evict_key) = oldest_key else {
                    break;
                };
                prompts.remove(&evict_key);
            }
        }
        if design_audio.is_some() {
            // Keep raw 48 kHz persistence PCM bounded (~1.8 MB max). Evict the entire oldest
            // design-audio entry atomically so a cached preview anchor never outlives its PCM.
            loop {
                let audio_count = prompts
                    .values()
                    .filter(|entry| entry.design_audio.is_some())
                    .count();
                if audio_count < MAX_DESIGN_AUDIO_CACHE_ENTRIES {
                    break;
                }
                let oldest_audio_key = prompts
                    .iter()
                    .filter(|(k, entry)| {
                        is_style_prompt_cache_key(k) && entry.design_audio.is_some()
                    })
                    .min_by_key(|(_, entry)| entry.version)
                    .map(|(k, _)| k.clone());
                let Some(evict_key) = oldest_audio_key else {
                    break;
                };
                prompts.remove(&evict_key);
            }
        }
        let version = self.next_version();
        prompts.insert(
            cache_key.to_owned(),
            CachedVoicePrompt {
                design_audio,
                health: None,
                version,
                prompt: candidate.clone(),
            },
        );
        Some((version, candidate, true))
    }

    pub(crate) fn cached_design(
        &self,
        key: &str,
    ) -> Option<(u64, VoxCpmVoicePrompt, Vec<i16>, bool)> {
        let prompts = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        let entry = prompts.get(key)?;
        let (pcm, stopped) = entry.design_audio.as_ref()?;
        Some((entry.version, entry.prompt.clone(), pcm.clone(), *stopped))
    }

    pub(crate) fn remove_design_if_version(&self, key: &str, expected_version: u64) -> bool {
        let mut prompts = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        if prompts
            .get(key)
            .is_some_and(|entry| entry.version == expected_version)
        {
            prompts.remove(key);
            true
        } else {
            false
        }
    }

    pub(crate) fn set_prompt(&self, voice_id: &str, prompt: VoxCpmVoicePrompt) {
        let mut prompts = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        prompts.insert(
            voice_id.to_owned(),
            CachedVoicePrompt {
                design_audio: None,
                health: None,
                version: self.next_version(),
                prompt,
            },
        );
    }

    // A replacement or deletion must invalidate even a late self-check audit.
    pub(super) fn store_health(&self, key: &str, version: u64, health: (f64, u64, bool)) {
        let mut prompts = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = prompts.get_mut(key).filter(|entry| entry.version == version) {
            entry.health = Some(health);
        }
    }

    pub(super) fn health(&self, key: &str, version: u64) -> Option<(f64, u64, bool)> {
        let prompts = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        prompts.get(key).filter(|entry| entry.version == version)?.health
    }

    pub(crate) fn remove_prompt(&self, voice_id: &str) {
        let mut prompts = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        prompts.remove(voice_id);
    }

    pub(crate) fn set_prompt_embeds_if_present(
        &self,
        voice_id: &str,
        expected_version: u64,
        embeds: Vec<f32>,
    ) -> bool {
        let mut prompts = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = prompts.get_mut(voice_id) {
            if entry.version == expected_version && entry.prompt.cached_feat_embeds.is_none() {
                entry.prompt.cached_feat_embeds = Some(embeds);
                return true;
            }
        }
        false
    }

    pub fn from_qtts(container: &QttsContainer) -> Result<Self, TtsError> {
        Ok(Self {
            tokenizer: Arc::new(VoxCpmTokenizer::from_qtts(container)?),
            prompts: Mutex::new(HashMap::new()),
            next_prompt_version: AtomicU64::new(0),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_tokenizer(tokenizer: VoxCpmTokenizer) -> Self {
        Self {
            tokenizer: Arc::new(tokenizer),
            prompts: Mutex::new(HashMap::new()),
            next_prompt_version: AtomicU64::new(0),
        }
    }
}
