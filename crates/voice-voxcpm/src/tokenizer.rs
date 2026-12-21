//! Pure-Rust Llama BPE tokenizer with `mask_multichar_chinese_tokens` post-pass.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use serde::Deserialize;
use voice_contract::TtsError;

use voice_runtime::package::QttsContainer;

use super::VOXCPM15_AUDIO_START_TOKEN;

// ============================================================================
// 2. Pure-Rust Llama BPE Tokenizer + `mask_multichar_chinese_tokens`
// ============================================================================

#[derive(Deserialize)]
struct RawTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    model: RawBpeModel,
}

#[derive(Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMergeEntry {
    Str(String),
    Pair(String, String),
}

#[derive(Deserialize)]
struct RawBpeModel {
    vocab: HashMap<String, u32>,
    merges: Vec<RawMergeEntry>,
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    fuse_unk: bool,
}

/// Pure-Rust SentencePiece-style Llama BPE tokenizer with VoxCPM's
/// `mask_multichar_chinese_tokens` post-pass.
#[derive(Debug, Clone)]
pub struct VoxCpmTokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // (id_a, id_b) -> (rank, merged_id)
    special_tokens: Vec<(String, u32)>,      // sorted longest-first for verbatim matching
    byte_ids: Option<[u32; 256]>,
    unk_id: u32,
    fuse_unk: bool,
    multichar_chinese_split: HashMap<u32, Vec<u32>>,
}

#[inline]
fn is_cjk_ideograph(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

impl VoxCpmTokenizer {
    /// Load directly from Section 2 (`tokenizer.json`) of a `.qtts` container.
    pub fn from_qtts(container: &QttsContainer) -> Result<Self, TtsError> {
        let bytes = container.tokenizer_json_bytes().ok_or_else(|| {
            TtsError::InvalidModel("VoxCPM .qtts missing embedded tokenizer.json".into())
        })?;
        Self::from_json_bytes(bytes)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, TtsError> {
        let raw: RawTokenizerJson = serde_json::from_slice(bytes)
            .map_err(|e| TtsError::InvalidModel(format!("invalid VoxCPM tokenizer.json: {e}")))?;

        let mut vocab = raw.model.vocab;
        let mut special_tokens = Vec::new();
        for tok in raw.added_tokens {
            vocab.entry(tok.content.clone()).or_insert(tok.id);
            if tok.special && !tok.content.is_empty() {
                special_tokens.push((tok.content, tok.id));
            }
        }
        special_tokens.sort_by_key(|t| Reverse(t.0.len()));

        let unk_id = raw
            .model
            .unk_token
            .as_deref()
            .and_then(|s| vocab.get(s).copied())
            .unwrap_or(0);

        let mut merges = HashMap::with_capacity(raw.model.merges.len());
        for (rank, entry) in raw.model.merges.into_iter().enumerate() {
            let (a, b) = match entry {
                RawMergeEntry::Str(s) => {
                    let Some((lhs, rhs)) = s.split_once(' ') else {
                        continue;
                    };
                    (lhs.to_owned(), rhs.to_owned())
                }
                RawMergeEntry::Pair(lhs, rhs) => (lhs, rhs),
            };
            if let (Some(&id_a), Some(&id_b)) = (vocab.get(&a), vocab.get(&b)) {
                let mut merged = String::with_capacity(a.len() + b.len());
                merged.push_str(&a);
                merged.push_str(&b);
                if let Some(&id_m) = vocab.get(&merged) {
                    merges.entry((id_a, id_b)).or_insert((rank as u32, id_m));
                }
            }
        }

        let byte_ids = if raw.model.byte_fallback {
            let mut tbl = [unk_id; 256];
            let mut all_present = true;
            for (b, slot) in tbl.iter_mut().enumerate() {
                let key = format!("<0x{b:02X}>");
                if let Some(&id) = vocab.get(&key) {
                    *slot = id;
                } else {
                    all_present = false;
                }
            }
            if all_present {
                Some(tbl)
            } else {
                None
            }
        } else {
            None
        };

        // Precompute `mask_multichar_chinese_tokens` lookup:
        // multichar_tokens = { tok in vocab | len(tok) >= 2 and all('\u4e00' <= c <= '\u9fff') }
        let multichar_set: HashSet<String> = vocab
            .keys()
            .filter(|tok| {
                let mut cnt = 0usize;
                let mut all_cjk = true;
                for c in tok.chars() {
                    cnt += 1;
                    if !is_cjk_ideograph(c) {
                        all_cjk = false;
                        break;
                    }
                }
                cnt >= 2 && all_cjk
            })
            .cloned()
            .collect();

        let mut multichar_chinese_split = HashMap::new();
        let mut char_buf = [0u8; 4];
        for (tok, &id) in &vocab {
            let clean = tok.replace('\u{2581}', "");
            if multichar_set.contains(&clean) {
                let split_ids: Vec<u32> = clean
                    .chars()
                    .map(|c| {
                        let s = c.encode_utf8(&mut char_buf);
                        vocab.get(s).copied().unwrap_or(unk_id)
                    })
                    .collect();
                multichar_chinese_split.insert(id, split_ids);
            }
        }

        Ok(Self {
            vocab,
            merges,
            special_tokens,
            byte_ids,
            unk_id,
            fuse_unk: raw.model.fuse_unk,
            multichar_chinese_split,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Official VoxCPM text whitespace normalization (`core.py`):
    /// `text = re.sub(r"\s+", " ", text.replace("\n", " "))`.
    pub fn normalize_input_text(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut in_ws = false;
        for c in text.chars() {
            if c == '\n' || c.is_whitespace() {
                if !in_ws {
                    out.push(' ');
                    in_ws = true;
                }
            } else {
                out.push(c);
                in_ws = false;
            }
        }
        out
    }

    /// Run base SentencePiece-style Llama BPE (`Prepend("▁")`, `Replace(" ", "▁")`, BPE merges).
    pub fn encode_base(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        // Split around special added tokens (if any appear verbatim in text)
        let mut out = Vec::new();
        let mut rest = text;
        let mut is_first_segment = true;

        while !rest.is_empty() {
            // Find earliest matching special token
            let mut best_match: Option<(usize, usize, u32)> = None;
            for (stok, sid) in &self.special_tokens {
                if let Some(pos) = rest.find(stok.as_str()) {
                    let take = match best_match {
                        None => true,
                        Some((best_pos, best_len, _)) => {
                            pos < best_pos || (pos == best_pos && stok.len() > best_len)
                        }
                    };
                    if take {
                        best_match = Some((pos, stok.len(), *sid));
                    }
                }
            }

            match best_match {
                Some((pos, len, sid)) => {
                    if pos > 0 {
                        self.encode_bpe_segment(&rest[..pos], is_first_segment, &mut out);
                    }
                    out.push(sid);
                    is_first_segment = false;
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_bpe_segment(rest, is_first_segment, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_bpe_segment(&self, seg: &str, prepend_sp: bool, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        // Normalizer: Prepend("▁") + Replace(" ", "▁")
        let mut norm = String::with_capacity(seg.len() + 3);
        if prepend_sp {
            norm.push('\u{2581}');
        }
        for c in seg.chars() {
            if c == ' ' {
                norm.push('\u{2581}');
            } else {
                norm.push(c);
            }
        }

        // Convert normalized chars into initial token IDs (with byte fallback)
        let mut ids: Vec<u32> = Vec::with_capacity(norm.len());
        let mut char_buf = [0u8; 4];
        for c in norm.chars() {
            let s = c.encode_utf8(&mut char_buf);
            if let Some(&id) = self.vocab.get(s) {
                ids.push(id);
            } else if let Some(ref byte_ids) = self.byte_ids {
                for &b in s.as_bytes() {
                    ids.push(byte_ids[b as usize]);
                }
            } else if !(self.fuse_unk && ids.last() == Some(&self.unk_id)) {
                ids.push(self.unk_id);
            }
        }

        let n = ids.len();
        if n <= 1 {
            out.extend_from_slice(&ids);
            return;
        }

        // O(N log N) BPE merge matching HF `tokenizers`: lowest rank, ties broken leftmost.
        let mut prev: Vec<usize> = (0..n)
            .map(|i| if i == 0 { usize::MAX } else { i - 1 })
            .collect();
        let mut next: Vec<usize> = (0..n)
            .map(|i| if i + 1 == n { usize::MAX } else { i + 1 })
            .collect();
        let mut alive = vec![true; n];

        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(n);
        for i in 0..(n - 1) {
            if let Some(&(rank, _)) = self.merges.get(&(ids[i], ids[i + 1])) {
                heap.push(Reverse((rank, i)));
            }
        }

        while let Some(Reverse((rank, left))) = heap.pop() {
            if !alive[left] {
                continue;
            }
            let right = next[left];
            if right == usize::MAX || !alive[right] {
                continue;
            }
            let Some(&(cur_rank, merged_id)) = self.merges.get(&(ids[left], ids[right])) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }

            // Merge right into left
            ids[left] = merged_id;
            alive[right] = false;
            let after = next[right];
            next[left] = after;
            if after != usize::MAX {
                prev[after] = left;
            }

            let before = prev[left];
            if before != usize::MAX && alive[before] {
                if let Some(&(r, _)) = self.merges.get(&(ids[before], ids[left])) {
                    heap.push(Reverse((r, before)));
                }
            }
            if after != usize::MAX && alive[after] {
                if let Some(&(r, _)) = self.merges.get(&(ids[left], ids[after])) {
                    heap.push(Reverse((r, left)));
                }
            }
        }

        let mut cur = 0usize;
        while cur != usize::MAX {
            if alive[cur] {
                out.push(ids[cur]);
            }
            cur = next[cur];
        }
    }

    /// Encode text with VoxCPM's `mask_multichar_chinese_tokens` post-pass (no BOS `<s>`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let base_ids = self.encode_base(text);
        self.apply_multichar_chinese_split(&base_ids)
    }

    /// Encode plain BPE text WITHOUT matching special/protocol tokens (e.g. `<|audio_start|>`),
    /// applying VoxCPM's `mask_multichar_chinese_tokens` post-pass.
    fn encode_plain(&self, text: &str, prepend_sp: bool) -> Vec<u32> {
        let mut base_ids = Vec::new();
        self.encode_bpe_segment(text, prepend_sp, &mut base_ids);
        self.apply_multichar_chinese_split(&base_ids)
    }

    fn apply_multichar_chinese_split(&self, base_ids: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(base_ids.len() * 2);
        for &id in base_ids {
            if let Some(split) = self.multichar_chinese_split.get(&id) {
                out.extend_from_slice(split);
            } else {
                out.push(id);
            }
        }
        out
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
        let full = self.encode_plain(&format!("({norm})"), true);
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
                let candidate = self.encode_plain(&format!("({trimmed})"), true);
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
        let mut tokens = self.encode(&norm);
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
        let mut tokens = self.encode_plain(&norm, false);
        let text_len = tokens.len();
        tokens.push(VOXCPM15_AUDIO_START_TOKEN);
        (tokens, text_len)
    }
}

