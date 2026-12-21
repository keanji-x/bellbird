//! Pure-Rust SentencePiece-style Llama BPE tokenizer with `mask_multichar_chinese_tokens` post-pass.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use serde::Deserialize;
use voice_contract::TtsError;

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
        let raw: RawTokenizerJson = serde_json::from_slice(bytes).map_err(|e| {
            TtsError::InvalidModel(format!("invalid SentencePiece tokenizer.json: {e}"))
        })?;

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
}
