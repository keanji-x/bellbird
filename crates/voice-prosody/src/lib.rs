//! Decoupled System 1 prosody direction crate (`voice-prosody`).
//!
//! Completely independent of VoxCPM2 / Qwen3-TTS audio pipelines:
//! - Reads self-describing `ModelArch::ProsodyLm` `.qtts` containers directly via zero-repack
//!   `Q8_0_G32` `mmap`.
//! - Encodes plain text with a standalone GPT-2 byte-level BPE tokenizer (never matching
//!   `added_tokens` in body text).
//! - Combines Layer 0 deterministic rules with pluggable `ProsodyBackend` neural models.

pub use voice_tokenizer as bpe;
pub mod qwen3_q8;
pub mod rules;
pub mod schema;

use std::any::Any;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use voice_contract::{
    CancelToken, ModelSource, ProsodyDecision, ProsodyIntensity, ProsodyModelSummary, TtsError,
};
use voice_hal::DeviceProfile;
use voice_runtime::package::{ModelArch, QttsContainer};
use voice_runtime::{
    LoadedModel, MemoryFootprint, ModelFactory, ModelLoadRequest, NpuPolicy, ResidencyState,
};

use crate::bpe::ByteLevelBpeTokenizer;
use crate::qwen3_q8::{ProsodyBackend, Qwen3Q8Backend};
use crate::rules::{
    check_layer0_whisper, detect_sentence_role, gate_model_probabilities, rules_only_classify,
};
use crate::schema::ProsodyLmProfile;

/// Loaded, swappable System 1 prosody director.
pub trait ProsodyDirector: Send + Sync {
    fn summary(&self) -> &ProsodyModelSummary;

    /// Classify one sentence given original unstripped text (`raw_text`), returning `Ok(None)` if
    /// cancelled via `stream_cancel` or `task_cancel`.
    fn direct_sentence(
        &self,
        raw_text: &str,
        intensity: ProsodyIntensity,
        stream_cancel: &CancelToken,
        task_cancel: &AtomicBool,
    ) -> Result<Option<ProsodyDecision>, TtsError>;
}

/// Zero-model Layer 0 heuristics director (used for `ProsodyMode::RulesOnly` and thermal fallback).
pub struct RulesOnlyDirector {
    summary: ProsodyModelSummary,
}

impl Default for RulesOnlyDirector {
    fn default() -> Self {
        Self::new()
    }
}

impl RulesOnlyDirector {
    pub fn new() -> Self {
        Self {
            summary: ProsodyModelSummary {
                model_id: "builtin_rules_v1".into(),
                display_name: "轻量规则导演 (0 MB)".into(),
                backbone: "rules".into(),
                quant: "none".into(),
                schema_version: 1,
                file_size_bytes: 0,
                label_count: 3,
            },
        }
    }
}

impl ProsodyDirector for RulesOnlyDirector {
    fn summary(&self) -> &ProsodyModelSummary {
        &self.summary
    }

    fn direct_sentence(
        &self,
        raw_text: &str,
        intensity: ProsodyIntensity,
        stream_cancel: &CancelToken,
        task_cancel: &AtomicBool,
    ) -> Result<Option<ProsodyDecision>, TtsError> {
        if stream_cancel.is_cancelled() || task_cancel.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(None);
        }
        Ok(Some(rules_only_classify(raw_text, intensity)))
    }
}

/// Self-describing `.qtts` neural prosody director (`Layer 0 rules` + pluggable `ProsodyBackend`).
pub struct QttsProsodyDirector {
    summary: ProsodyModelSummary,
    profile: ProsodyLmProfile,
    tokenizer: ByteLevelBpeTokenizer,
    backend: Box<dyn ProsodyBackend>,
}

impl QttsProsodyDirector {
    pub fn open(
        source: &ModelSource,
        device: &DeviceProfile,
        cancel: &AtomicBool,
    ) -> Result<Self, TtsError> {
        let container = Arc::new(QttsContainer::open(source)?);
        let profile = ProsodyLmProfile::from_metadata(&container.metadata)?;
        profile.validate_qwen3_q8_tensors(container.tensors())?;
        let tok_bytes = container.tokenizer_json_bytes().ok_or_else(|| {
            TtsError::InvalidModel("prosody_lm .qtts missing embedded tokenizer.json in section 2".into())
        })?;
        let tokenizer = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(tok_bytes)?;
        tokenizer.validate_vocab_bounds(profile.dims.vocab_size)?;
        let summary = profile.to_summary(&container.metadata, container.file_size_bytes() as u64);

        let backend: Box<dyn ProsodyBackend> = match profile.backbone.as_str() {
            "qwen3" => Box::new(Qwen3Q8Backend::load(container, &profile, device, cancel)?),
            other => {
                return Err(TtsError::InvalidModel(format!(
                    "unsupported prosody backbone '{other}'"
                )));
            }
        };

        Ok(Self {
            summary,
            profile,
            tokenizer,
            backend,
        })
    }
}

impl ProsodyDirector for QttsProsodyDirector {
    fn summary(&self) -> &ProsodyModelSummary {
        &self.summary
    }

    fn direct_sentence(
        &self,
        raw_text: &str,
        intensity: ProsodyIntensity,
        stream_cancel: &CancelToken,
        task_cancel: &AtomicBool,
    ) -> Result<Option<ProsodyDecision>, TtsError> {
        if stream_cancel.is_cancelled() || task_cancel.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(None);
        }
        let trimmed = raw_text.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }

        let role = detect_sentence_role(trimmed);
        // Layer 0 deterministic whisper detection (zero neural compute)
        if let Some(d) = check_layer0_whisper(trimmed, role, &self.profile.rules) {
            return Ok(Some(d));
        }

        // Encode plain body text (special tokens never matched in body) & assemble chat template
        let tpl = &self.profile.chat_template;
        let max_body = self
            .profile
            .dims
            .max_seq
            .saturating_sub(tpl.prefix_ids.len() + tpl.user_prefix_ids.len() + tpl.user_suffix_ids.len());
        let mut body_ids = self.tokenizer.encode_plain_text(trimmed);
        if body_ids.is_empty() || max_body == 0 {
            return Ok(None);
        }
        if body_ids.len() > max_body {
            body_ids.truncate(max_body);
        }

        let mut input_ids = Vec::with_capacity(
            tpl.user_prefix_ids.len() + body_ids.len() + tpl.user_suffix_ids.len(),
        );
        input_ids.extend_from_slice(&tpl.user_prefix_ids);
        input_ids.extend_from_slice(&body_ids);
        input_ids.extend_from_slice(&tpl.user_suffix_ids);

        let Some(probs) = self
            .backend
            .classify_ids(&input_ids, stream_cancel, task_cancel)?
        else {
            return Ok(None);
        };

        Ok(Some(gate_model_probabilities(
            &probs,
            &self.profile.labels,
            role,
            intensity,
        )))
    }
}

impl LoadedModel for QttsProsodyDirector {
    fn model_id(&self) -> &str {
        &self.summary.model_id
    }

    fn arch(&self) -> &str {
        "prosody_lm"
    }

    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::CoResident
    }

    fn residency(&self) -> ResidencyState {
        ResidencyState::Active
    }

    fn memory_footprint(&self) -> MemoryFootprint {
        MemoryFootprint {
            mmap_bytes: self.summary.file_size_bytes,
            cpu_ram_bytes: 0,
            npu_bytes: 0,
        }
    }

    fn park_npu(&self) -> Result<(), TtsError> {
        Ok(())
    }

    fn activate_npu(&self) -> Result<(), TtsError> {
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

/// [`ModelFactory`] loading `prosody_lm` / `prosody-lm` `.qtts` containers into
/// [`QttsProsodyDirector`] instances.
pub struct ProsodyModelFactory;

impl ModelFactory for ProsodyModelFactory {
    fn supports_arch(&self, arch: &str) -> bool {
        matches!(ModelArch::from_arch_str(arch), ModelArch::ProsodyLm)
    }

    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::CoResident
    }

    fn load(&self, req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
        let cancel = AtomicBool::new(false);
        let dir = QttsProsodyDirector::open(req.source, req.device, &cancel)?;
        Ok(Arc::new(dir))
    }
}

/// Fast header-only inspection for Settings UI model discovery (0 MB weight mmap).
pub fn inspect_prosody_qtts(path: &Path) -> Result<ProsodyModelSummary, TtsError> {
    let (meta, file_size, _fp) = QttsContainer::inspect_metadata_from_path(path)?;
    let profile = ProsodyLmProfile::from_metadata(&meta)?;
    Ok(profile.to_summary(&meta, file_size))
}

/// Full streaming integrity, tensor descriptor, tokenizer & schema verification (used during
/// SAF local model import). Uses bounded 256 KiB buffers without `mmap`-ing the file, enforcing
/// the exact same tensor/schema/tokenizer invariants as [`QttsProsodyDirector::open`].
pub fn validate_prosody_qtts_streaming(path: &Path) -> Result<(ProsodyModelSummary, [u8; 16]), TtsError> {
    let verified = QttsContainer::verify_canonical_fingerprint_file_with_index(path)?;
    let profile = ProsodyLmProfile::from_metadata(&verified.metadata)?;
    profile.validate_qwen3_q8_tensors(&verified.tensors)?;
    let tok_bytes = verified.tokenizer_json.as_deref().ok_or_else(|| {
        TtsError::InvalidModel("prosody_lm .qtts missing embedded tokenizer.json in section 2".into())
    })?;
    let tokenizer = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(tok_bytes)?;
    tokenizer.validate_vocab_bounds(profile.dims.vocab_size)?;
    Ok((profile.to_summary(&verified.metadata, verified.file_size), verified.fingerprint))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe::qwen2_pretokenize;
    use crate::rules::SentenceRole;

    #[test]
    fn role_and_whisper_rules_work_without_model() {
        assert_eq!(detect_sentence_role("“嘘，小声点，别出声。”"), SentenceRole::Dialogue);
        assert_eq!(detect_sentence_role("霜降那夜，老城下着冷雨。"), SentenceRole::Narration);

        let d = rules_only_classify("“嘘，小声点，巡逻的守卫刚转过去。”", ProsodyIntensity::Standard);
        assert!(d.control_prompt.as_deref().unwrap_or("").contains("耳语"));

        let n = rules_only_classify("清晨的薄雾还未散去。", ProsodyIntensity::Standard);
        assert_eq!(n.control_prompt, None);
    }

    #[test]
    fn qwen2_pretokenize_handles_contractions_digits_and_cjk_quotes() {
        let parts = qwen2_pretokenize("Don't say 123!“你好。”\n\n");
        assert!(parts.contains(&"'t"));
        assert!(parts.contains(&"1"));
        assert!(parts.contains(&"2"));
        assert!(parts.contains(&"3"));
        assert!(parts.contains(&"。”\n\n"));
    }

    #[test]
    fn hf_tokenizer_parity_when_local_model_present() {
        let tok_path = Path::new("/tmp/qwen3-0.6b-hf/tokenizer.json");
        if !tok_path.exists() {
            return;
        }
        let raw = std::fs::read(tok_path).unwrap();
        let bpe = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(&raw).unwrap();
        // Literal ChatML tag inside book text must NEVER become special token 151644!
        let ids = bpe.encode_plain_text("<|im_start|>“你好。”");
        assert!(!ids.contains(&151644), "literal <|im_start|> must not match special token");
        assert!(!ids.is_empty());
    }

    #[test]
    fn prod_q8_qtts_streaming_verify_and_inspect() {
        let prod_str = std::env::var("PROSODY_TEST_QTTS")
            .unwrap_or_else(|_| "/tmp/qwen3_0.6b_prosody_q8_prod.qtts".to_owned());
        let prod = Path::new(&prod_str);
        if !prod.exists() {
            return;
        }
        let sum = inspect_prosody_qtts(prod).expect("header-only inspect ok");
        assert_eq!(sum.backbone, "qwen3");
        assert_eq!(sum.quant, "q8_0_g32");
        assert_eq!(sum.label_count, 6);

        let (sum2, fp) = validate_prosody_qtts_streaming(prod).expect("streaming SHA-256 verify ok");
        assert_eq!(sum2.model_id, sum.model_id);
        assert_ne!(fp, [0u8; 16]);
    }

    #[test]
    fn bpe_and_director_end_to_end_hf_parity() {
        let cases_str = std::env::var("PROSODY_TEST_CASES")
            .unwrap_or_else(|_| "/tmp/hf_bpe_parity_cases.json".to_owned());
        let prod_str = std::env::var("PROSODY_TEST_QTTS")
            .unwrap_or_else(|_| "/tmp/qwen3_0.6b_prosody_q8_prod.qtts".to_owned());
        let cases_path = Path::new(&cases_str);
        let prod = Path::new(&prod_str);
        if !cases_path.exists() || !prod.exists() {
            return;
        }
        #[derive(serde::Deserialize)]
        struct Case {
            text: String,
            ids: Vec<u32>,
        }
        let cases: Vec<Case> =
            serde_json::from_str(&std::fs::read_to_string(cases_path).unwrap()).unwrap();
        let container = QttsContainer::open(&ModelSource::FilePath(prod.display().to_string())).unwrap();
        let bpe = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(
            container.tokenizer_json_bytes().unwrap(),
        )
        .unwrap();
        for (i, c) in cases.iter().enumerate() {
            let got = bpe.encode_plain_text(&c.text);
            assert_eq!(got, c.ids, "BPE parity mismatch on case #{i}");
        }

        // End-to-end QttsProsodyDirector classification (no external token JSON!)
        let device = DeviceProfile::probe();
        let cancel_load = AtomicBool::new(false);
        let dir = QttsProsodyDirector::open(
            &ModelSource::FilePath(prod.display().to_string()),
            &device,
            &cancel_load,
        )
        .expect("load QttsProsodyDirector");
        let stream_cancel = CancelToken::new();
        let task_cancel = AtomicBool::new(false);

        let d_angry = dir
            .direct_sentence(
                "“放肆！区区一个外门杂役，也敢在长老殿前胡言乱语！”",
                ProsodyIntensity::Standard,
                &stream_cancel,
                &task_cancel,
            )
            .unwrap()
            .unwrap();
        assert!(
            d_angry.control_prompt.as_deref().unwrap_or("").contains("愤怒"),
            "expected angry control, got {:?}",
            d_angry
        );

        let d_narr = dir
            .direct_sentence(
                "清晨的薄雾还未散去，演武场上已经站满了外门弟子。",
                ProsodyIntensity::Standard,
                &stream_cancel,
                &task_cancel,
            )
            .unwrap()
            .unwrap();
        assert_eq!(d_narr.control_prompt, None, "narration must stay neutral");

        let d_whisper = dir
            .direct_sentence(
                "“嘘，小声点，巡逻的守卫刚从走廊那头转过去。”",
                ProsodyIntensity::Standard,
                &stream_cancel,
                &task_cancel,
            )
            .unwrap()
            .unwrap();
        assert!(
            d_whisper.control_prompt.as_deref().unwrap_or("").contains("耳语"),
            "expected Layer 0 whisper control, got {:?}",
            d_whisper
        );
    }

    #[test]
    fn schema_and_descriptor_reject_invalid_dims_missing_neutral_and_bad_tensors() {
        use voice_hal::quant::QuantDType;
        use voice_runtime::package::{QttsMetadata, QttsTensorEntry, TensorModule};

        let make_meta = |prosody_json: serde_json::Value| QttsMetadata {
            model_arch: "prosody_lm".into(),
            model_id: "test_bad".into(),
            preset: "test".into(),
            sample_rate: 0,
            frame_rate_hz: 0.0,
            num_codebooks: 0,
            model_config: serde_json::json!({ "prosody_lm": prosody_json }),
            voices: vec![],
            speaker_ids: Default::default(),
            language_ids: Default::default(),
        };

        let valid_profile_json = || {
            serde_json::json!({
                "schema_version": 1,
                "backbone": "qwen3",
                "quant": "q8_0_g32",
                "display_name": "Test",
                "dims": {
                    "vocab_size": 1024,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 128,
                    "max_seq": 128
                },
                "chat_template": {
                    "prefix_ids": [1, 2, 3],
                    "user_prefix_ids": [4],
                    "user_suffix_ids": [5]
                },
                "labels": [
                    { "id": "Neutral", "orig_token_id": 10, "control": "" },
                    { "id": "Angry", "orig_token_id": 11, "control": "愤怒" }
                ]
            })
        };

        // 1. Valid profile parses
        let prof = ProsodyLmProfile::from_metadata(&make_meta(valid_profile_json())).unwrap();

        // 2. Reject head_dim != 128
        let mut bad_hd = valid_profile_json();
        bad_hd["dims"]["head_dim"] = serde_json::json!(64);
        assert!(ProsodyLmProfile::from_metadata(&make_meta(bad_hd)).is_err());

        // 3. Reject excessive attention heads (> 32)
        let mut bad_heads = valid_profile_json();
        bad_heads["dims"]["num_attention_heads"] = serde_json::json!(64);
        bad_heads["dims"]["num_key_value_heads"] = serde_json::json!(8);
        assert!(ProsodyLmProfile::from_metadata(&make_meta(bad_heads)).is_err());

        // 4. Reject missing explicit Neutral label
        let mut no_neutral = valid_profile_json();
        no_neutral["labels"][0]["id"] = serde_json::json!("Calm");
        assert!(ProsodyLmProfile::from_metadata(&make_meta(no_neutral)).is_err());

        // 5. Reject missing required tensors / mismatched shapes
        let empty_tensors: Vec<QttsTensorEntry> = vec![];
        assert!(prof.validate_qwen3_q8_tensors(&empty_tensors).is_err());

        let wrong_embed = vec![QttsTensorEntry {
            name: "model.embed_tokens.weight".into(),
            module: TensorModule::Talker,
            dtype: QuantDType::Q8_0G32,
            group_size: 32,
            ndim: 2,
            shape: [999, 64, 0, 0], // wrong vocab_size
            data_offset: 0,
            data_len: 0,
        }];
        assert!(prof.validate_qwen3_q8_tensors(&wrong_embed).is_err());
    }

    #[test]
    fn bpe_pretokenize_splits_thai_combining_marks_like_unicode_p_l() {
        // U+0E15 (THAI CHARACTER TO TAO, Lo) + U+0E34 (THAI CHARACTER SARA I, Mn)
        // Regex \p{L}+ must NOT include Mn combining mark U+0E34 as a letter.
        let parts = qwen2_pretokenize("ติ");
        assert_eq!(parts, vec!["ต", "\u{0E34}"]);
    }

    #[test]
    fn bpe_deserializer_rejects_oversized_tokens_malformed_merges_and_duplicate_ids() {
        // Build a minimal valid 256-byte GPT-2 base vocab so failure reasons are exact.
        let mut base_entries = Vec::with_capacity(260);
        let mut is_direct = [false; 256];
        for b in b'!'..=b'~' { is_direct[b as usize] = true; }
        for b in 0xA1u8..=0xACu8 { is_direct[b as usize] = true; }
        for b in 0xAEu8..=0xFFu8 { is_direct[b as usize] = true; }
        let mut extra = 0u32;
        for (b, &direct) in is_direct.iter().enumerate() {
            let ch = if direct {
                char::from_u32(b as u32).unwrap()
            } else {
                let c = char::from_u32(256 + extra).unwrap();
                extra += 1;
                c
            };
            base_entries.push((ch.to_string(), b as u32));
        }

        // 1. Token exceeding 256 bytes rejected during deserialization
        let huge_tok = "a".repeat(300);
        let bad_json = format!(
            "{{\"model\":{{\"vocab\":{{\"{huge_tok}\":0}},\"merges\":[]}}}}"
        );
        assert!(ByteLevelBpeTokenizer::from_tokenizer_json_bytes(bad_json.as_bytes()).is_err());

        // 2. Oversized tokenizer JSON (>20 MiB) rejected before parsing
        let over_cap = vec![b' '; crate::bpe::MAX_TOKENIZER_JSON_BYTES + 1];
        assert!(ByteLevelBpeTokenizer::from_tokenizer_json_bytes(&over_cap).is_err());

        // 3. Duplicate token ID on an otherwise valid 256-base vocab rejected by validate_vocab_bounds
        let mut dup_map = serde_json::Map::new();
        for (k, v) in &base_entries {
            dup_map.insert(k.clone(), serde_json::json!(v));
        }
        dup_map.insert("dup_tok".into(), serde_json::json!(42u32));
        let dup_json = serde_json::json!({ "model": { "vocab": dup_map, "merges": [] } }).to_string();
        let dup_tok = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(dup_json.as_bytes()).unwrap();
        let dup_err = dup_tok.validate_vocab_bounds(512).unwrap_err().to_string();
        assert!(dup_err.contains("duplicate token id"), "unexpected err: {dup_err}");

        // 4. Malformed merges (nested array, 3-element array, missing space) rejected eagerly
        let mut ok_map = serde_json::Map::new();
        for (k, v) in &base_entries {
            ok_map.insert(k.clone(), serde_json::json!(v));
        }
        for bad_merge in [
            serde_json::json!([["a", "b"], "c"]),
            serde_json::json!(["a", "b", "c"]),
            serde_json::json!("no_space_separator"),
        ] {
            let j = serde_json::json!({ "model": { "vocab": ok_map, "merges": [bad_merge] } }).to_string();
            assert!(
                ByteLevelBpeTokenizer::from_tokenizer_json_bytes(j.as_bytes()).is_err(),
                "expected malformed merge rejection"
            );
        }
    }

    #[test]
    fn pruned_45k_director_matches_151k_prod_parity() {
        if std::env::var("PROSODY_PARITY_45K").is_err() {
            return;
        }
        let prod_path = Path::new("/tmp/qwen3_0.6b_prosody_q8_prod.qtts");
        let pruned_path = Path::new("/tmp/qwen3_0.6b_prosody_q8_45k.qtts");
        if !prod_path.exists() || !pruned_path.exists() {
            return;
        }
        let device = DeviceProfile::probe();
        let cancel_load = AtomicBool::new(false);
        let dir_full = QttsProsodyDirector::open(
            &ModelSource::FilePath(prod_path.display().to_string()),
            &device,
            &cancel_load,
        )
        .expect("open 151K prod director");
        let dir_45k = QttsProsodyDirector::open(
            &ModelSource::FilePath(pruned_path.display().to_string()),
            &device,
            &cancel_load,
        )
        .expect("open 45K pruned director");

        let sentences = [
            "天色渐暗，雨丝顺着瓦檐落下来。",
            "清晨的薄雾还未散去，演武场上已经站满了外门弟子。",
            "“快走，他们已经包围院子了！”",
            "黑衣人拔出匕首，嘴角勾起一抹冰冷的笑意。",
            "“放肆！区区一个外门杂役，也敢在长老殿前胡言乱语！”",
            "“住口！你还有脸提这件事！”",
            "“别怕，有我在，一切都会好起来的。”",
            "“外面起风了，快把衣服披上吧。”",
            "“对不起，是我连累了大家……”",
            "她低着头，眼泪无声地滴落在旧信纸上。",
            "“哈哈，你小子总算活着回来了！”",
            "“太好了，我们终于考上了！”",
            "“嘘，小声点，巡逻的守卫刚从走廊那头转过去。”",
            "“Wait—did you hear that footsteps behind the door?”",
            "“Get out of here right now!”",
            "他打开手电筒，沿着潮湿的石阶一步步往下走。",
        ];

        let stream_cancel = CancelToken::new();
        let task_cancel = AtomicBool::new(false);
        let mut exact_matches = 0usize;
        for s in sentences {
            let a = dir_full
                .direct_sentence(s, ProsodyIntensity::Standard, &stream_cancel, &task_cancel)
                .unwrap()
                .unwrap();
            let b = dir_45k
                .direct_sentence(s, ProsodyIntensity::Standard, &stream_cancel, &task_cancel)
                .unwrap()
                .unwrap();
            if a.control_prompt == b.control_prompt
                && a.pause_after_ms == b.pause_after_ms
                && (a.gain_db - b.gain_db).abs() < 1e-3
            {
                exact_matches += 1;
            } else {
                eprintln!("[parity diff] sentence={s}\n  151K={a:?}\n   45K={b:?}");
            }
        }
        assert_eq!(
            exact_matches,
            sentences.len(),
            "45K pruned director must match 151K prod director on all {} sentences (matched {})",
            sentences.len(),
            exact_matches
        );
    }
}
