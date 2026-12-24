//! Pure-Rust SentencePiece-style Llama BPE tokenizer with `mask_multichar_chinese_tokens` post-pass.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::fmt;

use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::Deserialize;
use voice_contract::TtsError;

use crate::{
    bpe_merge_ids, check_tokenizer_json_len, compile_bpe_merges, deserialize_bounded_merges,
    deserialize_bounded_vocab, BoundedTokenStr, MergeSchedule, MAX_BPE_CUMULATIVE_STR_BYTES,
    MAX_BPE_VOCAB_ENTRIES,
};

#[derive(Deserialize)]
struct RawTokenizerJson {
    #[serde(default, deserialize_with = "deserialize_bounded_added_tokens")]
    added_tokens: Vec<RawAddedToken>,
    model: RawBpeModel,
}

#[derive(Deserialize)]
struct RawAddedToken {
    id: u32,
    content: BoundedTokenStr,
    #[serde(default)]
    special: bool,
}

fn deserialize_bounded_added_tokens<'de, D>(
    deserializer: D,
) -> Result<Vec<RawAddedToken>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedAddedTokensVisitor;
    impl<'de> Visitor<'de> for BoundedAddedTokensVisitor {
        type Value = Vec<RawAddedToken>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a bounded array of added_tokens")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let cap = seq.size_hint().unwrap_or(0).min(MAX_BPE_VOCAB_ENTRIES);
            let mut out = Vec::with_capacity(cap);
            let mut total_str_bytes = 0usize;
            while let Some(tok) = seq.next_element::<RawAddedToken>()? {
                if out.len() >= MAX_BPE_VOCAB_ENTRIES {
                    return Err(de::Error::custom(format!(
                        "added_tokens exceeds max entries ({MAX_BPE_VOCAB_ENTRIES})"
                    )));
                }
                total_str_bytes = total_str_bytes.saturating_add(tok.content.0.len());
                if total_str_bytes > MAX_BPE_CUMULATIVE_STR_BYTES {
                    return Err(de::Error::custom(
                        "added_tokens cumulative string bytes exceed budget",
                    ));
                }
                out.push(tok);
            }
            Ok(out)
        }
    }
    deserializer.deserialize_seq(BoundedAddedTokensVisitor)
}

#[derive(Deserialize)]
struct RawBpeModel {
    #[serde(deserialize_with = "deserialize_bounded_vocab")]
    vocab: HashMap<String, u32>,
    #[serde(deserialize_with = "deserialize_bounded_merges")]
    merges: Vec<(String, String)>,
    #[serde(default)]
    unk_token: Option<BoundedTokenStr>,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    fuse_unk: bool,
}

/// Pure-Rust SentencePiece-style Llama BPE tokenizer with the
/// `mask_multichar_chinese_tokens` post-pass used by VoxCPM / Llama-style TTS models.
#[derive(Debug, Clone)]
pub struct SentencePieceBpeTokenizer {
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

impl SentencePieceBpeTokenizer {
    /// Parse a HuggingFace `tokenizer.json` payload for a SentencePiece-style BPE model.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, TtsError> {
        check_tokenizer_json_len(bytes, "SentencePiece")?;
        let raw: RawTokenizerJson = serde_json::from_slice(bytes).map_err(|e| {
            TtsError::InvalidModel(format!("invalid SentencePiece tokenizer.json: {e}"))
        })?;

        let mut vocab = raw.model.vocab;
        let mut special_tokens = Vec::new();
        for tok in raw.added_tokens {
            let content = tok.content.0;
            vocab.entry(content.clone()).or_insert(tok.id);
            if tok.special && !content.is_empty() {
                special_tokens.push((content, tok.id));
            }
        }
        special_tokens.sort_by_key(|t| Reverse(t.0.len()));

        let unk_id = raw
            .model
            .unk_token
            .as_ref()
            .and_then(|s| vocab.get(s.0.as_str()).copied())
            .unwrap_or(0);

        let merges = compile_bpe_merges(&vocab, raw.model.merges);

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

    /// Collapse runs of whitespace (including `\n`) into single ASCII spaces.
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

        bpe_merge_ids(&mut ids, &self.merges, MergeSchedule::Immediate, out);
    }

    /// Encode text with the `mask_multichar_chinese_tokens` post-pass (no BOS `<s>`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let base_ids = self.encode_base(text);
        self.apply_multichar_chinese_split(&base_ids)
    }

    /// Encode plain BPE text WITHOUT matching special/protocol tokens (e.g. `<|audio_start|>`),
    /// applying the `mask_multichar_chinese_tokens` post-pass.
    pub fn encode_plain(&self, text: &str, prepend_sp: bool) -> Vec<u32> {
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
}

#[cfg(test)]
mod tests {
    use super::SentencePieceBpeTokenizer;

    #[test]
    fn sentencepiece_bpe_and_multichar_chinese_mask_work() {
        // Minimal Llama BPE JSON with ▁ normalizer, byte fallback, and multichar Chinese token
        let json = r#"{
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 1, "content": "<s>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "byte_fallback": true,
                "fuse_unk": true,
                "vocab": {
                    "<unk>": 0, "<s>": 1,
                    "▁": 10, "你": 11, "好": 12, "你好": 13, "▁你好": 14,
                    "世": 15, "界": 16, "世界": 17,
                    "H": 20, "i": 21, "▁H": 22, "▁Hi": 23
                },
                "merges": [
                    "你 好",
                    "▁ 你好",
                    "世 界",
                    "▁ H",
                    "▁H i"
                ]
            }
        }"#;
        let tok = SentencePieceBpeTokenizer::from_json_bytes(json.as_bytes())
            .expect("parse tokenizer");

        // Base BPE merges "▁你好" (14) and "世界" (17)
        assert_eq!(tok.encode_base("你好世界"), vec![14, 17]);
        // mask_multichar_chinese_tokens splits BOTH "▁你好" -> [你, 好] and "世界" -> [世, 界]
        // (dropping the leading ▁ on "▁你好", matching official utils.py!)
        assert_eq!(tok.encode("你好世界"), vec![11, 12, 15, 16]);
        // Non-Chinese tokens remain intact with ▁ prefix
        assert_eq!(tok.encode("Hi"), vec![23]);
        // Whitespace normalization collapses newlines and tabs into single spaces
        let norm = SentencePieceBpeTokenizer::normalize_input_text("Hi\n\t  你好");
        assert_eq!(norm, "Hi 你好");
        assert_eq!(tok.encode(&norm), vec![23, 11, 12]);
        assert_eq!(tok.vocab_size(), 14);
    }

    #[test]
    fn encode_plain_ignores_special_tokens_and_respects_prepend_flag() {
        let json = r#"{
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 101, "content": "<|audio_start|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {
                    "<unk>": 0, "<|audio_start|>": 101,
                    "▁": 10, "你": 11, "好": 12, "▁你": 13
                },
                "merges": ["▁ 你"]
            }
        }"#;
        let tok = SentencePieceBpeTokenizer::from_json_bytes(json.as_bytes())
            .expect("parse tokenizer");
        assert_eq!(tok.encode("<|audio_start|>你好"), vec![101, 11, 12]);
        assert!(!tok.encode_plain("<|audio_start|>你好", false).contains(&101));
        assert_eq!(tok.encode_plain("你好", true), vec![13, 12]);
        assert_eq!(tok.encode_plain("你好", false), vec![11, 12]);
    }

    #[test]
    fn sentencepiece_preserves_immediate_heap_preemption_for_inverted_ranks() {
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "▁": 10, "a": 1, "aa": 20, "aaa": 21
                },
                "merges": ["aa a", "a a"]
            }
        }"#;
        let tok = SentencePieceBpeTokenizer::from_json_bytes(json.as_bytes())
            .expect("parse inverted-rank SentencePiece tokenizer");
        // Immediate heap push lets newly formed ("aa","a") rank 0 preempt the trailing ("a","a").
        assert_eq!(tok.encode("aaaa"), vec![10, 21, 1]);
    }
}
