//! VoxCPM tokenizer adapter over `voice_tokenizer::SentencePieceBpeTokenizer`.

use voice_contract::TtsError;
use voice_runtime::package::QttsContainer;
use voice_tokenizer::SentencePieceBpeTokenizer;

use super::VOXCPM15_AUDIO_START_TOKEN;

/// VoxCPM wrapper adding `.qtts` loading, `<|audio_start|>` framing, and bounded `({control})`
/// prefix encoding on top of the shared [`SentencePieceBpeTokenizer`].
#[derive(Debug, Clone)]
pub struct VoxCpmTokenizer(SentencePieceBpeTokenizer);

impl VoxCpmTokenizer {
    /// Load directly from Section 2 (`tokenizer.json`) of a `.qtts` container.
    pub fn from_qtts(container: &QttsContainer) -> Result<Self, TtsError> {
        let bytes = container.tokenizer_json_bytes().ok_or_else(|| {
            TtsError::InvalidModel("VoxCPM .qtts missing embedded tokenizer.json".into())
        })?;
        Self::from_json_bytes(bytes)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, TtsError> {
        SentencePieceBpeTokenizer::from_json_bytes(bytes).map(Self)
    }

    pub fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }

    /// Official VoxCPM text whitespace normalization (`core.py`):
    /// `text = re.sub(r"\s+", " ", text.replace("\n", " "))`.
    pub fn normalize_input_text(text: &str) -> String {
        SentencePieceBpeTokenizer::normalize_input_text(text)
    }

    /// Run base SentencePiece-style Llama BPE (`Prepend("▁")`, `Replace(" ", "▁")`, BPE merges).
    pub fn encode_base(&self, text: &str) -> Vec<u32> {
        self.0.encode_base(text)
    }

    /// Encode text with VoxCPM's `mask_multichar_chinese_tokens` post-pass (no BOS `<s>`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.0.encode(text)
    }

    /// Sanitize and encode a VoxCPM2 `({control})` prefix tag without matching special tokens,
    /// enforcing [`voice_models::style::MAX_CONTROL_PROMPT_TOKENS`] with balanced enclosing parentheses.
    pub fn encode_control_tag(&self, raw_control: &str) -> Vec<u32> {
        self.encode_control_tag_with_budget(raw_control, voice_models::style::MAX_CONTROL_PROMPT_TOKENS)
    }

    /// Same as [`Self::encode_control_tag`], enforcing a caller-specified `max_tokens` ceiling so
    /// pathological UTF-8 byte-fallback prompts can never starve a tight static HTP KV window.
    pub fn encode_control_tag_with_budget(&self, raw_control: &str, max_tokens: usize) -> Vec<u32> {
        if max_tokens < 2 {
            return Vec::new();
        }
        let Some(clean) = voice_models::style::sanitize_control_prompt(raw_control) else {
            return Vec::new();
        };
        let norm = Self::normalize_input_text(&clean);
        let full = self.0.encode_plain(&format!("({norm})"), true);
        if full.len() <= max_tokens {
            return full;
        }
        // Shrink by Unicode scalar char until the closed `({prefix})` fits the token budget.
        let chars: Vec<char> = norm.chars().collect();
        let mut hi = chars.len().saturating_sub(1);
        while hi > 0 {
            let prefix: String = chars[..hi].iter().collect();
            let trimmed = prefix.trim_end();
            if !trimmed.is_empty() {
                let candidate = self.0.encode_plain(&format!("({trimmed})"), true);
                if candidate.len() <= max_tokens {
                    return candidate;
                }
            }
            hi -= 1;
        }
        Vec::new()
    }

    /// Normalize input text, tokenize with `mask_multichar_chinese_tokens`, and append
    /// `<|audio_start|>` (`101`). Returns `(prompt_tokens, target_text_token_len)`.
    pub fn encode_tts_prompt(&self, raw_text: &str) -> (Vec<u32>, usize) {
        let norm = Self::normalize_input_text(raw_text);
        let mut tokens = self.0.encode(&norm);
        let text_len = tokens.len();
        tokens.push(VOXCPM15_AUDIO_START_TOKEN);
        (tokens, text_len)
    }

    /// Normalize and encode text directly following a cached `({control})` prefix tag without
    /// inserting SentencePiece's leading `▁`. Matches official `f"({control}){text}"` for standard
    /// Chinese/English utterances; intentionally preserves the fixed `)` boundary for KV caching
    /// even if `text` starts with punctuation that could otherwise BPE-merge with `)`.
    pub fn encode_tts_prompt_after_control(&self, raw_text: &str) -> (Vec<u32>, usize) {
        let norm = Self::normalize_input_text(raw_text);
        let mut tokens = self.0.encode_plain(&norm, false);
        let text_len = tokens.len();
        tokens.push(VOXCPM15_AUDIO_START_TOKEN);
        (tokens, text_len)
    }
}
