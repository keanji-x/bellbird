//! Standalone GPT-2 byte-level BPE tokenizer matching HuggingFace Qwen2/Qwen3 `tokenizer.json`.
//!
//! - Runs Unicode NFC normalization -> Qwen2 regex-equivalent pre-tokenization -> ByteLevel
//!   UTF-8 byte mapping -> exact lowest-rank greedy BPE merge.
//! - NEVER matches `added_tokens` (e.g. `<|im_start|>`, `<think>`) inside body text; chat
//!   template tokens are supplied by the calling model.

use std::collections::{HashMap, HashSet};
use std::fmt;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;
use voice_contract::TtsError;

pub mod sentencepiece;
pub use sentencepiece::SentencePieceBpeTokenizer;

pub const MAX_TOKENIZER_JSON_BYTES: usize = 20 * 1024 * 1024;
pub const MAX_BPE_VOCAB_ENTRIES: usize = 262_144;
pub const MAX_BPE_MERGES: usize = 300_000;
pub const MAX_BPE_TOKEN_BYTES: usize = 256;
pub const MAX_BPE_CUMULATIVE_STR_BYTES: usize = 24 * 1024 * 1024;

#[derive(Deserialize)]
struct HfTokenizerJson {
    model: HfBpeModel,
}

#[derive(Deserialize)]
struct HfBpeModel {
    #[serde(deserialize_with = "deserialize_bounded_vocab")]
    vocab: HashMap<String, u32>,
    #[serde(deserialize_with = "deserialize_bounded_merges")]
    merges: HashMap<(String, String), usize>,
}

/// Zero-buffering bounded string wrapper (rejects oversized tokens inside Visitor before retention).
struct BoundedTokenStr(String);

impl<'de> Deserialize<'de> for BoundedTokenStr {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StrVisitor;
        impl<'de> Visitor<'de> for StrVisitor {
            type Value = BoundedTokenStr;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a bounded UTF-8 token string")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.len() > MAX_BPE_TOKEN_BYTES {
                    return Err(E::custom("BPE token exceeds 256 byte limit"));
                }
                Ok(BoundedTokenStr(v.to_owned()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                if v.len() > MAX_BPE_TOKEN_BYTES {
                    return Err(E::custom("BPE token exceeds 256 byte limit"));
                }
                Ok(BoundedTokenStr(v))
            }
        }
        deserializer.deserialize_str(StrVisitor)
    }
}

/// Zero-buffering custom Visitor for a single BPE merge entry (avoids `#[serde(untagged)]`
/// `Content` buffering completely: rejects wrong types, nested arrays, 3+ items, missing space,
/// or oversized strings immediately during streaming JSON parsing).
struct BoundedMergePair(String, String);

impl<'de> Deserialize<'de> for BoundedMergePair {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MergePairVisitor;
        impl<'de> Visitor<'de> for MergePairVisitor {
            type Value = BoundedMergePair;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a space-delimited BPE merge string or 2-element string array")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.len() > MAX_BPE_TOKEN_BYTES * 2 + 1 {
                    return Err(E::custom("BPE merge string exceeds max length"));
                }
                let Some((a, b)) = v.split_once(' ') else {
                    return Err(E::custom("BPE merge string missing space separator"));
                };
                if a.is_empty()
                    || b.is_empty()
                    || a.len() > MAX_BPE_TOKEN_BYTES
                    || b.len() > MAX_BPE_TOKEN_BYTES
                {
                    return Err(E::custom("BPE merge token empty or exceeds 256 byte limit"));
                }
                Ok(BoundedMergePair(a.to_owned(), b.to_owned()))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let first = seq
                    .next_element::<BoundedTokenStr>()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let second = seq
                    .next_element::<BoundedTokenStr>()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                if seq.next_element::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(3, &self));
                }
                if first.0.is_empty() || second.0.is_empty() {
                    return Err(de::Error::custom("BPE merge pair contains empty token"));
                }
                Ok(BoundedMergePair(first.0, second.0))
            }
        }
        deserializer.deserialize_any(MergePairVisitor)
    }
}

fn deserialize_bounded_vocab<'de, D>(deserializer: D) -> Result<HashMap<String, u32>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedVocabVisitor;
    impl<'de> Visitor<'de> for BoundedVocabVisitor {
        type Value = HashMap<String, u32>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a bounded BPE vocab map")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let cap = map.size_hint().unwrap_or(0).min(MAX_BPE_VOCAB_ENTRIES);
            let mut out = HashMap::with_capacity(cap);
            let mut total_str_bytes = 0usize;
            while let Some((BoundedTokenStr(k), v)) = map.next_entry::<BoundedTokenStr, u32>()? {
                if out.len() >= MAX_BPE_VOCAB_ENTRIES {
                    return Err(de::Error::custom(format!(
                        "BPE vocab exceeds max entries ({MAX_BPE_VOCAB_ENTRIES})"
                    )));
                }
                total_str_bytes = total_str_bytes.saturating_add(k.len());
                if total_str_bytes > MAX_BPE_CUMULATIVE_STR_BYTES {
                    return Err(de::Error::custom(
                        "BPE vocab cumulative string bytes exceed budget",
                    ));
                }
                out.insert(k, v);
            }
            Ok(out)
        }
    }
    deserializer.deserialize_map(BoundedVocabVisitor)
}

fn deserialize_bounded_merges<'de, D>(
    deserializer: D,
) -> Result<HashMap<(String, String), usize>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedMergesVisitor;
    impl<'de> Visitor<'de> for BoundedMergesVisitor {
        type Value = HashMap<(String, String), usize>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a bounded BPE merges array")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let cap = seq.size_hint().unwrap_or(0).min(MAX_BPE_MERGES);
            let mut out = HashMap::with_capacity(cap);
            let mut rank = 0usize;
            let mut total_str_bytes = 0usize;
            while let Some(BoundedMergePair(a, b)) = seq.next_element::<BoundedMergePair>()? {
                if rank >= MAX_BPE_MERGES {
                    return Err(de::Error::custom(format!(
                        "BPE merges exceed max entries ({MAX_BPE_MERGES})"
                    )));
                }
                total_str_bytes = total_str_bytes.saturating_add(a.len() + b.len());
                if total_str_bytes > MAX_BPE_CUMULATIVE_STR_BYTES {
                    return Err(de::Error::custom(
                        "BPE merges cumulative string bytes exceed budget",
                    ));
                }
                out.entry((a, b)).or_insert(rank);
                rank += 1;
            }
            Ok(out)
        }
    }
    deserializer.deserialize_seq(BoundedMergesVisitor)
}

pub struct ByteLevelBpeTokenizer {
    vocab: HashMap<String, u32>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
}

impl ByteLevelBpeTokenizer {
    pub fn from_tokenizer_json_bytes(json_bytes: &[u8]) -> Result<Self, TtsError> {
        if json_bytes.len() > MAX_TOKENIZER_JSON_BYTES {
            return Err(TtsError::InvalidModel(format!(
                "BPE tokenizer.json exceeds {} byte limit",
                MAX_TOKENIZER_JSON_BYTES
            )));
        }
        let parsed: HfTokenizerJson = serde_json::from_slice(json_bytes)
            .map_err(|e| TtsError::InvalidModel(format!("invalid BPE tokenizer.json: {e}")))?;
        if parsed.model.vocab.is_empty() {
            return Err(TtsError::InvalidModel("empty BPE vocab in tokenizer.json".into()));
        }
        let byte_to_char = build_gpt2_byte_to_char();
        // Verify all 256 GPT-2 byte-level base tokens exist so fallback can never drop bytes.
        let mut buf = [0u8; 4];
        for &ch in &byte_to_char {
            let key = ch.encode_utf8(&mut buf);
            if !parsed.model.vocab.contains_key(key) {
                return Err(TtsError::InvalidModel(format!(
                    "BPE vocab missing required byte-level base character U+{:04X}",
                    ch as u32
                )));
            }
        }
        Ok(Self {
            vocab: parsed.model.vocab,
            merge_ranks: parsed.model.merges,
            byte_to_char,
        })
    }

    /// Ensure every token ID in the BPE vocabulary is strictly `< vocab_size` and unique.
    pub fn validate_vocab_bounds(&self, vocab_size: usize) -> Result<(), TtsError> {
        let max_id = u32::try_from(vocab_size).unwrap_or(u32::MAX);
        let mut seen = HashSet::with_capacity(self.vocab.len());
        for (tok, &id) in &self.vocab {
            if id >= max_id {
                return Err(TtsError::InvalidModel(format!(
                    "BPE vocab token '{}' id {} exceeds model vocab_size {}",
                    tok, id, vocab_size
                )));
            }
            if !seen.insert(id) {
                return Err(TtsError::InvalidModel(format!(
                    "duplicate token id {} in BPE vocab",
                    id
                )));
            }
        }
        Ok(())
    }

    /// Approximate resident heap bytes owned by the vocabulary and merge-rank tables.
    pub fn heap_bytes(&self) -> u64 {
        let vocab_str_bytes: usize = self.vocab.keys().map(String::capacity).sum();
        let vocab_table = self.vocab.capacity() * (std::mem::size_of::<(String, u32)>() + 1);
        let merge_str_bytes: usize = self
            .merge_ranks
            .keys()
            .map(|(a, b)| a.capacity() + b.capacity())
            .sum();
        let merge_table =
            self.merge_ranks.capacity() * (std::mem::size_of::<((String, String), usize)>() + 1);
        (vocab_str_bytes + vocab_table + merge_str_bytes + merge_table) as u64
    }

    /// Encode plain body text strictly via NFC + Qwen2 pre-tokenization + ByteLevel BPE.
    /// Special/added tokens (e.g. literal `<|im_start|>`) are ALWAYS treated as ordinary text.
    pub fn encode_plain_text(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let normalized: String = text.nfc().collect();
        let pieces = qwen2_pretokenize(&normalized);
        let mut ids = Vec::with_capacity(pieces.len() * 2);
        let mut byte_buf = String::new();
        for piece in pieces {
            byte_buf.clear();
            for &b in piece.as_bytes() {
                byte_buf.push(self.byte_to_char[b as usize]);
            }
            if let Some(&id) = self.vocab.get(&byte_buf) {
                ids.push(id);
                continue;
            }
            self.bpe_encode_mapped(&byte_buf, &mut ids);
        }
        ids
    }

    fn bpe_encode_mapped(&self, mapped: &str, out: &mut Vec<u32>) {
        let mut tokens: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
        if tokens.len() <= 1 {
            for t in tokens {
                if let Some(&id) = self.vocab.get(&t) {
                    out.push(id);
                }
            }
            return;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..tokens.len().saturating_sub(1) {
                if let Some(&rank) = self.merge_ranks.get(&(tokens[i].clone(), tokens[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let first = tokens[idx].clone();
            let second = tokens[idx + 1].clone();
            let mut merged = String::with_capacity(first.len() + second.len());
            merged.push_str(&first);
            merged.push_str(&second);

            // Standard GPT-2 BPE merges all non-overlapping occurrences of the winning pair.
            let mut next = Vec::with_capacity(tokens.len());
            let mut i = 0;
            while i < tokens.len() {
                if i + 1 < tokens.len() && tokens[i] == first && tokens[i + 1] == second {
                    next.push(merged.clone());
                    i += 2;
                } else {
                    next.push(std::mem::take(&mut tokens[i]));
                    i += 1;
                }
            }
            tokens = next;
            if tokens.len() <= 1 {
                break;
            }
        }
        for tok in tokens {
            if let Some(&id) = self.vocab.get(&tok) {
                out.push(id);
            } else {
                // Single-byte fallback (guaranteed present in GPT-2 byte alphabet)
                for ch in tok.chars() {
                    let mut s = [0u8; 4];
                    if let Some(&id) = self.vocab.get(ch.encode_utf8(&mut s)) {
                        out.push(id);
                    }
                }
            }
        }
    }
}

fn build_gpt2_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }
    let mut extra = 0u32;
    for b in 0..256usize {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(256 + extra).unwrap();
            extra += 1;
        }
    }
    table
}

/// Exact procedural equivalent of the Qwen2/Qwen3 pre-tokenization regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn qwen2_pretokenize(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let rest = &s[i..];

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(m_len) = match_english_contraction(rest) {
            out.push(&s[i..i + m_len]);
            i += m_len;
            continue;
        }

        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().unwrap();
        let c0_len = c0.len_utf8();

        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(c0) {
            let mut end = c0_len;
            for (off, ch) in chars {
                if is_letter(ch) {
                    end = off + ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&s[i..i + end]);
            i += end;
            continue;
        }
        if c0 != '\r' && c0 != '\n' && !is_number(c0) {
            if let Some((_, c1)) = chars.clone().next() {
                if is_letter(c1) {
                    let mut end = c0_len;
                    for (off, ch) in chars {
                        if is_letter(ch) {
                            end = off + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&s[i..i + end]);
                    i += end;
                    continue;
                }
            }
        }

        // Branch 3: \p{N} (single digit/numeric char in Qwen2/Qwen3!)
        if is_number(c0) {
            out.push(&s[i..i + c0_len]);
            i += c0_len;
            continue;
        }

        // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        let start_after_opt_space = if c0 == ' ' {
            if let Some((_, c1)) = chars.clone().next() {
                if !c1.is_whitespace() && !is_letter(c1) && !is_number(c1) {
                    Some(c0_len)
                } else {
                    None
                }
            } else {
                None
            }
        } else if !c0.is_whitespace() && !is_letter(c0) && !is_number(c0) {
            Some(0)
        } else {
            None
        };
        if let Some(p_start) = start_after_opt_space {
            let mut end = p_start;
            for (off, ch) in rest[p_start..].char_indices() {
                if !ch.is_whitespace() && !is_letter(ch) && !is_number(ch) {
                    end = p_start + off + ch.len_utf8();
                } else {
                    break;
                }
            }
            // Optional trailing [\r\n]*
            for (off, ch) in rest[end..].char_indices() {
                if ch == '\r' || ch == '\n' {
                    end += ch.len_utf8();
                    let _ = off;
                } else {
                    break;
                }
            }
            out.push(&s[i..i + end]);
            i += end;
            continue;
        }

        // Whitespace branches:
        // Branch 5: \s*[\r\n]+
        // Branch 6: \s+(?!\S)
        // Branch 7: \s+
        if c0.is_whitespace() {
            let mut ws_end = 0usize;
            let mut last_nl_end = None;
            for (off, ch) in rest.char_indices() {
                if ch.is_whitespace() {
                    ws_end = off + ch.len_utf8();
                    if ch == '\r' || ch == '\n' {
                        last_nl_end = Some(ws_end);
                    }
                } else {
                    break;
                }
            }
            if let Some(nl_end) = last_nl_end {
                out.push(&s[i..i + nl_end]);
                i += nl_end;
                continue;
            }
            // No newline inside whitespace run:
            // If followed by non-whitespace and ws has >=2 chars, \s+(?!\S) takes all but the last whitespace char
            if i + ws_end < len {
                let mut prev_end = 0usize;
                let mut count = 0usize;
                for (off, ch) in rest[..ws_end].char_indices() {
                    if count > 0 {
                        prev_end = off;
                    }
                    let _ = ch;
                    count += 1;
                }
                let take = if count >= 2 { prev_end } else { ws_end };
                out.push(&s[i..i + take]);
                i += take;
            } else {
                out.push(&s[i..i + ws_end]);
                i += ws_end;
            }
            continue;
        }

        // Unreachable fallback: advance 1 char
        out.push(&s[i..i + c0_len]);
        i += c0_len;
    }
    out
}

#[inline]
fn is_letter(c: char) -> bool {
    // Match Unicode General Category \p{L} rather than derived Alphabetic:
    // exclude numeric letters (\p{Nl}, covered by is_number) and combining marks
    // (Other_Alphabetic Mn/Mc signs such as Thai/Lao/Indic/Arabic vowel marks).
    if !c.is_alphabetic() || c.is_numeric() {
        return false;
    }
    if unicode_normalization::char::canonical_combining_class(c) != 0 {
        return false;
    }
    !is_ccc0_combining_mark(c)
}

#[inline]
fn is_ccc0_combining_mark(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        // Thai & Lao non-spacing/spacing vowel & tone marks with ccc=0
        0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E
            | 0x0EB1 | 0x0EB4..=0x0EBC | 0x0EC8..=0x0ECE
            // Devanagari / Bengali / Gurmukhi / Gujarati / Oriya / Tamil / Telugu / Kannada / Malayalam / Sinhala vowel signs
            | 0x0900..=0x0903 | 0x093A..=0x094C | 0x094E..=0x094F | 0x0955..=0x0957 | 0x0962..=0x0963
            | 0x0981..=0x0983 | 0x09BE..=0x09C4 | 0x09C7..=0x09C8 | 0x09CB..=0x09CC | 0x09D7 | 0x09E2..=0x09E3
            | 0x0A01..=0x0A03 | 0x0A3E..=0x0A42 | 0x0A47..=0x0A48 | 0x0A4B..=0x0A4C | 0x0A70..=0x0A71 | 0x0A75
            | 0x0A81..=0x0A83 | 0x0ABE..=0x0AC5 | 0x0AC7..=0x0AC9 | 0x0ACB..=0x0ACC | 0x0AE2..=0x0AE3
            | 0x0B01..=0x0B03 | 0x0B3E..=0x0B44 | 0x0B47..=0x0B48 | 0x0B4B..=0x0B4C | 0x0B56..=0x0B57 | 0x0B62..=0x0B63
            | 0x0B82 | 0x0BBE..=0x0BC2 | 0x0BC6..=0x0BC8 | 0x0BCA..=0x0BCC | 0x0BD7
            | 0x0C00..=0x0C04 | 0x0C3E..=0x0C44 | 0x0C46..=0x0C48 | 0x0C4A..=0x0C4C | 0x0C62..=0x0C63
            | 0x0C81..=0x0C83 | 0x0CBE..=0x0CC4 | 0x0CC6..=0x0CC8 | 0x0CCA..=0x0CCC | 0x0CD5..=0x0CD6 | 0x0CE2..=0x0CE3
            | 0x0D00..=0x0D03 | 0x0D3E..=0x0D44 | 0x0D46..=0x0D48 | 0x0D4A..=0x0D4C | 0x0D57 | 0x0D62..=0x0D63
            | 0x0D82..=0x0D83 | 0x0DCF..=0x0DD4 | 0x0DD6 | 0x0DD8..=0x0DDF | 0x0DF2..=0x0DF3
            // Khmer / Myanmar / Tibetan dependent vowel signs
            | 0x102B..=0x1036 | 0x103B..=0x103E | 0x1056..=0x1059 | 0x105E..=0x1060 | 0x1062 | 0x1067..=0x1068 | 0x1071..=0x1074 | 0x1082..=0x1086 | 0x109C..=0x109D
            | 0x17B4..=0x17C8
    )
}

#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn match_english_contraction(rest: &str) -> Option<usize> {
    let b = rest.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return None;
    }
    if b.len() >= 3 {
        let a = b[1].to_ascii_lowercase();
        let c = b[2].to_ascii_lowercase();
        if matches!((a, c), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    let a = b[1].to_ascii_lowercase();
    if matches!(a, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}
