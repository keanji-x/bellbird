//! Standalone GPT-2 byte-level BPE tokenizer matching HuggingFace Qwen2/Qwen3 `tokenizer.json`.
//!
//! - Runs Unicode NFC normalization -> Qwen2 regex-equivalent pre-tokenization -> ByteLevel
//!   UTF-8 byte mapping -> exact lowest-rank greedy BPE merge.
//! - NEVER matches `added_tokens` (e.g. `<|im_start|>`, `<think>`) inside body text; chat
//!   template tokens are supplied by the calling model.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fmt;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;
use voice_contract::TtsError;

pub mod sentencepiece;
pub use sentencepiece::SentencePieceBpeTokenizer;

/// Normalize text to Unicode NFC using the tokenizer crate's existing dependency.
pub fn nfc_string(text: &str) -> String {
    text.nfc().collect()
}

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
    merges: Vec<(String, String)>,
}

pub(crate) fn check_tokenizer_json_len(json_bytes: &[u8], label: &str) -> Result<(), TtsError> {
    if json_bytes.len() > MAX_TOKENIZER_JSON_BYTES {
        return Err(TtsError::InvalidModel(format!(
            "{label} tokenizer.json exceeds {} byte limit",
            MAX_TOKENIZER_JSON_BYTES
        )));
    }
    Ok(())
}

/// Zero-buffering bounded string wrapper (rejects oversized tokens inside Visitor before retention).
pub(crate) struct BoundedTokenStr(pub(crate) String);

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

fn deserialize_bounded_vocab_with_limit<'de, D>(
    deserializer: D,
    max_entries: usize,
) -> Result<HashMap<String, u32>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedVocabVisitor {
        max_entries: usize,
    }
    impl<'de> Visitor<'de> for BoundedVocabVisitor {
        type Value = HashMap<String, u32>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a bounded BPE vocab map")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let cap = map.size_hint().unwrap_or(0).min(self.max_entries);
            let mut out = HashMap::with_capacity(cap);
            let mut entry_count = 0usize;
            let mut total_str_bytes = 0usize;
            while let Some((BoundedTokenStr(k), v)) = map.next_entry::<BoundedTokenStr, u32>()? {
                entry_count = entry_count.saturating_add(1);
                if entry_count > self.max_entries {
                    return Err(de::Error::custom(format!(
                        "BPE vocab exceeds max entries ({})",
                        self.max_entries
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
    deserializer.deserialize_map(BoundedVocabVisitor { max_entries })
}

pub(crate) fn deserialize_bounded_vocab<'de, D>(
    deserializer: D,
) -> Result<HashMap<String, u32>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_vocab_with_limit(deserializer, MAX_BPE_VOCAB_ENTRIES)
}

pub(crate) fn deserialize_bounded_merges<'de, D>(
    deserializer: D,
) -> Result<Vec<(String, String)>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedMergesVisitor;
    impl<'de> Visitor<'de> for BoundedMergesVisitor {
        type Value = Vec<(String, String)>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a bounded BPE merges array")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let cap = seq.size_hint().unwrap_or(0).min(MAX_BPE_MERGES);
            let mut out = Vec::with_capacity(cap);
            let mut total_str_bytes = 0usize;
            while let Some(BoundedMergePair(a, b)) = seq.next_element::<BoundedMergePair>()? {
                if out.len() >= MAX_BPE_MERGES {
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
                out.push((a, b));
            }
            Ok(out)
        }
    }
    deserializer.deserialize_seq(BoundedMergesVisitor)
}

/// Compile ordered BPE merge rules into `(id_a, id_b) -> (rank, merged_id)` (first rank wins).
pub(crate) fn compile_bpe_merges(
    vocab: &HashMap<String, u32>,
    raw_merges: Vec<(String, String)>,
) -> HashMap<(u32, u32), (u32, u32)> {
    let mut merges = HashMap::with_capacity(raw_merges.len());
    let mut merged = String::new();
    for (rank, (a, b)) in raw_merges.into_iter().enumerate() {
        let Ok(rank_u32) = u32::try_from(rank) else {
            break;
        };
        if let (Some(&id_a), Some(&id_b)) = (vocab.get(&a), vocab.get(&b)) {
            merged.clear();
            merged.reserve(a.len() + b.len());
            merged.push_str(&a);
            merged.push_str(&b);
            if let Some(&id_m) = vocab.get(&merged) {
                merges.entry((id_a, id_b)).or_insert((rank_u32, id_m));
            }
        }
    }
    merges
}

/// Scheduling policy for [`bpe_merge_ids`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MergeSchedule {
    /// Merge all non-overlapping occurrences of the lowest active rank before enqueueing newly
    /// created candidate pairs (classic GPT-2 BPE round semantics).
    RoundBatch,
    /// Push newly formed adjacent candidate pairs onto the heap immediately after each merge
    /// (HuggingFace `tokenizers` / original `SentencePieceBpeTokenizer` semantics).
    Immediate,
}

/// O(N log N) ID-indexed BPE merge supporting both classic GPT-2 round-batching and immediate
/// heap push semantics.
pub(crate) fn bpe_merge_ids(
    ids: &mut [u32],
    merges: &HashMap<(u32, u32), (u32, u32)>,
    schedule: MergeSchedule,
    out: &mut Vec<u32>,
) {
    bpe_merge_ids_with_spans(ids, merges, schedule, out, None);
}

pub(crate) fn bpe_merge_ids_with_spans(
    ids: &mut [u32],
    merges: &HashMap<(u32, u32), (u32, u32)>,
    schedule: MergeSchedule,
    out: &mut Vec<u32>,
    mut out_spans: Option<&mut Vec<usize>>,
) {
    let n = ids.len();
    if n <= 1 {
        out.extend_from_slice(ids);
        if let Some(os) = out_spans {
            if n == 1 {
                os.push(1);
            }
        }
        return;
    }

    let mut prev: Vec<usize> = (0..n)
        .map(|i| if i == 0 { usize::MAX } else { i - 1 })
        .collect();
    let mut next: Vec<usize> = (0..n)
        .map(|i| if i + 1 == n { usize::MAX } else { i + 1 })
        .collect();
    let mut alive = vec![true; n];
    let mut spans: Vec<usize> = if out_spans.is_some() { vec![1; n] } else { Vec::new() };

    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(n);
    for i in 0..(n - 1) {
        if let Some(&(rank, _)) = merges.get(&(ids[i], ids[i + 1])) {
            heap.push(Reverse((rank, i)));
        }
    }

    match schedule {
        MergeSchedule::RoundBatch => {
            let mut merged_in_round: Vec<usize> = Vec::new();
            let mut deferred: Vec<(u32, usize)> = Vec::new();
            while let Some(Reverse((round_rank, first_left))) = heap.pop() {
                merged_in_round.clear();
                deferred.clear();

                let mut cur_left = first_left;
                loop {
                    if alive[cur_left] {
                        let right = next[cur_left];
                        if right != usize::MAX && alive[right] {
                            if let Some(&(cur_rank, merged_id)) =
                                merges.get(&(ids[cur_left], ids[right]))
                            {
                                if cur_rank == round_rank {
                                    ids[cur_left] = merged_id;
                                    if !spans.is_empty() {
                                        spans[cur_left] += spans[right];
                                    }
                                    alive[right] = false;
                                    let after = next[right];
                                    next[cur_left] = after;
                                    if after != usize::MAX {
                                        prev[after] = cur_left;
                                    }
                                    merged_in_round.push(cur_left);
                                }
                            }
                        }
                    }
                    if let Some(&Reverse((next_rank, _))) = heap.peek() {
                        if next_rank == round_rank {
                            cur_left = heap.pop().unwrap().0 .1;
                            continue;
                        }
                    }
                    break;
                }

                // Enqueue candidate pairs formed during this round only AFTER all merges of `round_rank` complete.
                for &left in &merged_in_round {
                    if !alive[left] {
                        continue;
                    }
                    let before = prev[left];
                    if before != usize::MAX && alive[before] {
                        if let Some(&(r, _)) = merges.get(&(ids[before], ids[left])) {
                            deferred.push((r, before));
                        }
                    }
                    let after = next[left];
                    if after != usize::MAX && alive[after] {
                        if let Some(&(r, _)) = merges.get(&(ids[left], ids[after])) {
                            deferred.push((r, left));
                        }
                    }
                }
                for (r, pos) in deferred.drain(..) {
                    heap.push(Reverse((r, pos)));
                }
            }
        }
        MergeSchedule::Immediate => {
            while let Some(Reverse((rank, left))) = heap.pop() {
                if !alive[left] {
                    continue;
                }
                let right = next[left];
                if right == usize::MAX || !alive[right] {
                    continue;
                }
                let Some(&(cur_rank, merged_id)) = merges.get(&(ids[left], ids[right])) else {
                    continue;
                };
                if cur_rank != rank {
                    continue;
                }

                ids[left] = merged_id;
                if !spans.is_empty() {
                    spans[left] += spans[right];
                }
                alive[right] = false;
                let after = next[right];
                next[left] = after;
                if after != usize::MAX {
                    prev[after] = left;
                }

                let before = prev[left];
                if before != usize::MAX && alive[before] {
                    if let Some(&(r, _)) = merges.get(&(ids[before], ids[left])) {
                        heap.push(Reverse((r, before)));
                    }
                }
                if after != usize::MAX && alive[after] {
                    if let Some(&(r, _)) = merges.get(&(ids[left], ids[after])) {
                        heap.push(Reverse((r, left)));
                    }
                }
            }
        }
    }

    let mut cur = 0usize;
    while cur != usize::MAX {
        if alive[cur] {
            out.push(ids[cur]);
            if let Some(os) = out_spans.as_deref_mut() {
                os.push(spans[cur]);
            }
        }
        cur = next[cur];
    }
}

fn intern_bpe_symbol(
    s: &str,
    sym_to_id: &mut HashMap<String, u32>,
    sym_vocab_id: &mut Vec<Option<u32>>,
    intermediate_fallback: &mut HashMap<u32, Vec<u32>>,
) -> Result<u32, TtsError> {
    if let Some(&sid) = sym_to_id.get(s) {
        return Ok(sid);
    }
    let sid = u32::try_from(sym_vocab_id.len())
        .map_err(|_| TtsError::InvalidModel("BPE symbol table exceeds u32".into()))?;
    let mut fb = Vec::new();
    let mut buf = [0u8; 4];
    for ch in s.chars() {
        if let Some(&csid) = sym_to_id.get(ch.encode_utf8(&mut buf)) {
            if let Some(cvid) = sym_vocab_id[csid as usize] {
                fb.push(cvid);
            }
        }
    }
    sym_to_id.insert(s.to_owned(), sid);
    sym_vocab_id.push(None);
    intermediate_fallback.insert(sid, fb);
    Ok(sid)
}

pub struct ByteLevelBpeTokenizer {
    sym_to_id: HashMap<String, u32>,
    sym_vocab_id: Vec<Option<u32>>, // `Some(vocab_id)` for vocab tokens; `None` for intermediate-only merges
    merges: HashMap<(u32, u32), (u32, u32)>, // (sym_a, sym_b) -> (rank, merged_sym)
    intermediate_fallback: HashMap<u32, Vec<u32>>, // per-char vocab IDs for intermediate-only symbols
    byte_to_char: [char; 256],
}

impl ByteLevelBpeTokenizer {
    pub fn from_tokenizer_json_bytes(json_bytes: &[u8]) -> Result<Self, TtsError> {
        check_tokenizer_json_len(json_bytes, "BPE")?;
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
        let mut sym_to_id = HashMap::with_capacity(parsed.model.vocab.len());
        let mut sym_vocab_id = Vec::with_capacity(parsed.model.vocab.len());
        for (tok, vid) in parsed.model.vocab {
            let sid = u32::try_from(sym_vocab_id.len())
                .map_err(|_| TtsError::InvalidModel("BPE symbol table exceeds u32".into()))?;
            sym_to_id.insert(tok, sid);
            sym_vocab_id.push(Some(vid));
        }
        let mut merges = HashMap::with_capacity(parsed.model.merges.len());
        let mut intermediate_fallback = HashMap::new();
        let mut merged = String::new();
        for (rank, (a, b)) in parsed.model.merges.into_iter().enumerate() {
            let Ok(rank_u32) = u32::try_from(rank) else {
                break;
            };
            let id_a = intern_bpe_symbol(
                &a,
                &mut sym_to_id,
                &mut sym_vocab_id,
                &mut intermediate_fallback,
            )?;
            let id_b = intern_bpe_symbol(
                &b,
                &mut sym_to_id,
                &mut sym_vocab_id,
                &mut intermediate_fallback,
            )?;
            merged.clear();
            merged.reserve(a.len() + b.len());
            merged.push_str(&a);
            merged.push_str(&b);
            let id_m = intern_bpe_symbol(
                &merged,
                &mut sym_to_id,
                &mut sym_vocab_id,
                &mut intermediate_fallback,
            )?;
            merges.entry((id_a, id_b)).or_insert((rank_u32, id_m));
        }
        Ok(Self {
            sym_to_id,
            sym_vocab_id,
            merges,
            intermediate_fallback,
            byte_to_char,
        })
    }

    /// Ensure every token ID in the BPE vocabulary is strictly `< vocab_size` and unique.
    pub fn validate_vocab_bounds(&self, vocab_size: usize) -> Result<(), TtsError> {
        let max_id = u32::try_from(vocab_size).unwrap_or(u32::MAX);
        let mut seen = HashSet::with_capacity(self.sym_vocab_id.len());
        for (tok, &sid) in &self.sym_to_id {
            let Some(id) = self.sym_vocab_id[sid as usize] else {
                continue;
            };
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

    /// Approximate resident heap bytes owned by the symbol, vocabulary, and merge tables.
    pub fn heap_bytes(&self) -> u64 {
        let sym_str_bytes: usize = self.sym_to_id.keys().map(String::capacity).sum();
        let sym_table = self.sym_to_id.capacity() * (std::mem::size_of::<(String, u32)>() + 1);
        let vocab_id_vec = self.sym_vocab_id.capacity() * std::mem::size_of::<Option<u32>>();
        let merge_table =
            self.merges.capacity() * (std::mem::size_of::<((u32, u32), (u32, u32))>() + 1);
        let fb_vec_bytes: usize = self
            .intermediate_fallback
            .values()
            .map(|v| v.capacity() * std::mem::size_of::<u32>())
            .sum();
        let fb_table = self.intermediate_fallback.capacity()
            * (std::mem::size_of::<(u32, Vec<u32>)>() + 1);
        (sym_str_bytes + sym_table + vocab_id_vec + merge_table + fb_vec_bytes + fb_table) as u64
    }

    /// Encode plain body text strictly via NFC + Qwen2 pre-tokenization + ByteLevel BPE.
    /// Special/added tokens (e.g. literal `<|im_start|>`) are ALWAYS treated as ordinary text.
    pub fn encode_plain_text(&self, text: &str) -> Vec<u32> {
        self.encode_plain_text_inner(text, None)
    }

    /// Encode plain body text and return `(token_ids, token_raw_utf8_bytes)` sharing the exact
    /// same encoding path as [`Self::encode_plain_text`].
    pub fn encode_plain_text_with_tokens(&self, text: &str) -> (Vec<u32>, Vec<Vec<u8>>) {
        let mut token_bytes = Vec::new();
        let ids = self.encode_plain_text_inner(text, Some(&mut token_bytes));
        (ids, token_bytes)
    }

    fn encode_plain_text_inner(
        &self,
        text: &str,
        mut out_bytes: Option<&mut Vec<Vec<u8>>>,
    ) -> Vec<u32> {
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
            if let Some(&sid) = self.sym_to_id.get(&byte_buf) {
                if let Some(vid) = self.sym_vocab_id[sid as usize] {
                    ids.push(vid);
                    if let Some(ob) = out_bytes.as_deref_mut() {
                        ob.push(piece.as_bytes().to_vec());
                    }
                    continue;
                }
            }
            self.bpe_encode_mapped(
                &byte_buf,
                piece.as_bytes(),
                &mut ids,
                out_bytes.as_deref_mut(),
            );
        }
        ids
    }

    fn bpe_encode_mapped(
        &self,
        mapped: &str,
        raw_bytes: &[u8],
        out: &mut Vec<u32>,
        mut out_bytes: Option<&mut Vec<Vec<u8>>>,
    ) {
        let mut syms: Vec<u32> = Vec::with_capacity(mapped.len());
        let mut buf = [0u8; 4];
        for ch in mapped.chars() {
            if let Some(&sid) = self.sym_to_id.get(ch.encode_utf8(&mut buf)) {
                syms.push(sid);
            }
        }
        let mut merged = Vec::with_capacity(syms.len());
        let mut merged_spans = out_bytes.as_ref().map(|_| Vec::with_capacity(syms.len()));
        bpe_merge_ids_with_spans(
            &mut syms,
            &self.merges,
            MergeSchedule::RoundBatch,
            &mut merged,
            merged_spans.as_mut(),
        );
        let mut byte_pos = 0usize;
        for (idx, sid) in merged.into_iter().enumerate() {
            let span_len = merged_spans.as_ref().map_or(0, |s| s[idx]);
            if let Some(vid) = self.sym_vocab_id[sid as usize] {
                out.push(vid);
                if let Some(ob) = out_bytes.as_deref_mut() {
                    ob.push(raw_bytes[byte_pos..byte_pos + span_len].to_vec());
                }
            } else if let Some(fb) = self.intermediate_fallback.get(&sid) {
                out.extend_from_slice(fb);
                if let Some(ob) = out_bytes.as_deref_mut() {
                    debug_assert_eq!(fb.len(), span_len);
                    for &b in &raw_bytes[byte_pos..byte_pos + span_len] {
                        ob.push(vec![b]);
                    }
                }
            }
            byte_pos += span_len;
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Map, Value};

    fn base_byte_vocab() -> (Map<String, Value>, [char; 256]) {
        let byte_to_char = build_gpt2_byte_to_char();
        let mut vocab = Map::new();
        for (idx, &ch) in byte_to_char.iter().enumerate() {
            vocab.insert(ch.to_string(), json!(idx as u32));
        }
        (vocab, byte_to_char)
    }

    fn encode_bytes_to_bpe_str(s: &str, byte_to_char: &[char; 256]) -> String {
        s.as_bytes().iter().map(|&b| byte_to_char[b as usize]).collect()
    }

    #[test]
    fn byte_level_bpe_encodes_ascii_cjk_repeated_pairs_and_tie_breaks() {
        let (mut vocab, btc) = base_byte_vocab();
        let tok_aa = 256u32;
        let tok_aaa = 257u32;
        let tok_ab = 258u32;
        let tok_abc = 259u32;
        let tok_zh_ni = 260u32;
        let tok_zh_hao = 261u32;
        let tok_zh_nihao = 262u32;

        let ni_b = encode_bytes_to_bpe_str("你", &btc);
        let hao_b = encode_bytes_to_bpe_str("好", &btc);
        let ni_b0 = btc["你".as_bytes()[0] as usize].to_string();
        let ni_b1 = btc["你".as_bytes()[1] as usize].to_string();
        let ni_b2 = btc["你".as_bytes()[2] as usize].to_string();
        let ni_b01 = format!("{ni_b0}{ni_b1}");
        let hao_b0 = btc["好".as_bytes()[0] as usize].to_string();
        let hao_b1 = btc["好".as_bytes()[1] as usize].to_string();
        let hao_b2 = btc["好".as_bytes()[2] as usize].to_string();
        let hao_b01 = format!("{hao_b0}{hao_b1}");

        vocab.insert("aa".into(), json!(tok_aa));
        vocab.insert("aaa".into(), json!(tok_aaa));
        vocab.insert("ab".into(), json!(tok_ab));
        vocab.insert("abc".into(), json!(tok_abc));
        vocab.insert(ni_b01.clone(), json!(263u32));
        vocab.insert(ni_b.clone(), json!(tok_zh_ni));
        vocab.insert(hao_b01.clone(), json!(264u32));
        vocab.insert(hao_b.clone(), json!(tok_zh_hao));
        vocab.insert(format!("{ni_b}{hao_b}"), json!(tok_zh_nihao));

        let doc = json!({
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": [
                    "a a",
                    ["a", "b"],
                    "aa a",
                    ["ab", "c"],
                    format!("{ni_b0} {ni_b1}"),
                    format!("{ni_b01} {ni_b2}"),
                    format!("{hao_b0} {hao_b1}"),
                    format!("{hao_b01} {hao_b2}"),
                    [ni_b, hao_b],
                    "a a"
                ]
            }
        });
        let tok = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(
            serde_json::to_vec(&doc).unwrap().as_slice(),
        )
        .expect("parse ByteLevelBpeTokenizer");
        tok.validate_vocab_bounds(300).unwrap();
        assert!(tok.heap_bytes() > 0);

        // Repeated pairs: leftmost (a,a) merges first => "aaa" -> [aaa], "aaaa" -> [aa, aa], "aaaaa" -> [aa, aaa]
        assert_eq!(tok.encode_plain_text("aaa"), vec![tok_aaa]);
        assert_eq!(tok.encode_plain_text("aaaa"), vec![tok_aa, tok_aa]);
        assert_eq!(tok.encode_plain_text("aaaaa"), vec![tok_aa, tok_aaa]);
        // Tie-break: ("a","a") rank 0 beats ("a","b") rank 1; duplicate ("a","a") keeps rank 0
        assert_eq!(tok.encode_plain_text("aab"), vec![tok_aa, u32::from(b'b')]);
        assert_eq!(tok.encode_plain_text("abc"), vec![tok_abc]);
        // CJK multi-byte merge
        assert_eq!(tok.encode_plain_text("你好"), vec![tok_zh_nihao]);
        // Special-token literal is NEVER matched as a special token in plain body text
        assert!(!tok.encode_plain_text("").contains(&0));
        assert!(tok.encode_plain_text("<|im_start|>").len() > 1);
    }

    #[test]
    fn bpe_merge_ids_breaks_leftmost_position_before_higher_ranks() {
        // Verify exact ID-level tie-breaking and non-overlapping left-to-right merges
        let mut merges = HashMap::new();
        merges.insert((1, 1), (0, 10)); // rank 0: (1, 1) -> 10
        merges.insert((10, 1), (2, 11)); // rank 2: (10, 1) -> 11
        merges.insert((1, 10), (1, 12)); // rank 1: (1, 10) -> 12

        // [1, 1, 1] -> leftmost (1, 1) wins rank 0 => [10, 1] => rank 2 => [11]
        let mut ids = vec![1u32, 1, 1];
        let mut out = Vec::new();
        bpe_merge_ids(&mut ids, &merges, MergeSchedule::RoundBatch, &mut out);
        assert_eq!(out, vec![11]);

        // [1, 1, 1, 1] -> (1,1) at 0 and 2 => [10, 10]
        let mut ids4 = vec![1u32, 1, 1, 1];
        out.clear();
        bpe_merge_ids(&mut ids4, &merges, MergeSchedule::RoundBatch, &mut out);
        assert_eq!(out, vec![10, 10]);
    }

    #[test]
    fn bounded_json_validation_rejects_malformed_and_oversized_inputs() {
        let huge = vec![b' '; MAX_TOKENIZER_JSON_BYTES + 1];
        assert!(ByteLevelBpeTokenizer::from_tokenizer_json_bytes(&huge).is_err());
        assert!(SentencePieceBpeTokenizer::from_json_bytes(&huge).is_err());

        let long_tok = "x".repeat(MAX_BPE_TOKEN_BYTES + 1);
        let (mut vocab, _) = base_byte_vocab();
        vocab.insert(long_tok.clone(), json!(256));
        let bad_bpe_vocab = serde_json::to_vec(&json!({
            "model": { "vocab": vocab, "merges": [] }
        }))
        .unwrap();
        assert!(ByteLevelBpeTokenizer::from_tokenizer_json_bytes(&bad_bpe_vocab).is_err());

        // Malformed merge entries rejected in both BPE and SentencePiece loaders
        for bad_merge in [
            json!("missing_space"),
            json!(["a"]),
            json!(["a", "b", "c"]),
            json!(["", "b"]),
            json!([long_tok, "b"]),
        ] {
            let (base, _) = base_byte_vocab();
            let bpe_json = serde_json::to_vec(&json!({
                "model": { "vocab": base, "merges": [bad_merge] }
            }))
            .unwrap();
            assert!(
                ByteLevelBpeTokenizer::from_tokenizer_json_bytes(&bpe_json).is_err(),
                "expected ByteLevelBpeTokenizer rejection for merge {bad_merge}"
            );

            let sp_json = serde_json::to_vec(&json!({
                "model": { "vocab": { "a": 0, "b": 1 }, "merges": [bad_merge] }
            }))
            .unwrap();
            assert!(
                SentencePieceBpeTokenizer::from_json_bytes(&sp_json).is_err(),
                "expected SentencePieceBpeTokenizer rejection for merge {bad_merge}"
            );
        }

        // Oversized added_tokens entry rejected in SentencePiece loader
        let bad_sp_added = serde_json::to_vec(&json!({
            "added_tokens": [{ "id": 10, "content": long_tok, "special": true }],
            "model": { "vocab": { "a": 0 }, "merges": [] }
        }))
        .unwrap();
        assert!(SentencePieceBpeTokenizer::from_json_bytes(&bad_sp_added).is_err());
    }

    #[test]
    fn bpe_round_level_non_preemption_for_inverted_ranks() {
        let (mut vocab, _) = base_byte_vocab();
        let tok_aa = 256u32;
        let tok_aaa = 257u32;
        vocab.insert("aa".into(), json!(tok_aa));
        vocab.insert("aaa".into(), json!(tok_aaa));
        let doc = json!({
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": ["aa a", "a a"]
            }
        });
        let tok = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(
            serde_json::to_vec(&doc).unwrap().as_slice(),
        )
        .expect("parse inverted-rank BPE tokenizer");
        // Classic GPT-2 BPE merges ALL non-overlapping ("a","a") in one round before ("aa","a") rank 0.
        assert_eq!(tok.encode_plain_text("aaaa"), vec![tok_aa, tok_aa]);
        assert_eq!(tok.encode_plain_text("aaa"), vec![tok_aaa]);

        // Direct ID-level regression check for the same inverted-rank round semantics.
        let mut merges = HashMap::new();
        merges.insert((10, 1), (0, 11)); // rank 0: (10, 1) -> 11
        merges.insert((1, 1), (1, 10)); // rank 1: (1, 1) -> 10
        let mut ids = vec![1u32, 1, 1, 1];
        let mut out = Vec::new();
        bpe_merge_ids(&mut ids, &merges, MergeSchedule::RoundBatch, &mut out);
        assert_eq!(out, vec![10, 10]);

        // Immediate scheduling preserves HF/SentencePiece eager preemption semantics.
        let mut ids_imm = vec![1u32, 1, 1, 1];
        out.clear();
        bpe_merge_ids(&mut ids_imm, &merges, MergeSchedule::Immediate, &mut out);
        assert_eq!(out, vec![11, 1]);
    }

    #[test]
    fn byte_level_bpe_preserves_intermediate_merge_symbols_absent_from_vocab() {
        let (mut vocab, _) = base_byte_vocab();
        let tok_abc = 256u32;
        // Intentionally omit "ab" from vocab while keeping "a", "b", "c", and "abc".
        vocab.insert("abc".into(), json!(tok_abc));
        let doc = json!({
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": ["a b", "ab c"]
            }
        });
        let tok = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(
            serde_json::to_vec(&doc).unwrap().as_slice(),
        )
        .expect("parse tokenizer with intermediate-only merge symbol");
        tok.validate_vocab_bounds(257).unwrap();
        assert_eq!(tok.encode_plain_text("abc"), vec![tok_abc]);
        // "abcx" is not in vocab, so it bypasses the whole-word fast path and exercises
        // the multi-step intermediate-symbol merge: "a"+"b"->"ab", "ab"+"c"->"abc".
        assert_eq!(
            tok.encode_plain_text("abcx"),
            vec![tok_abc, u32::from(b'x')]
        );
        // Intermediate symbol absent from vocab falls back cleanly to its base byte tokens.
        assert_eq!(
            tok.encode_plain_text("ab"),
            vec![u32::from(b'a'), u32::from(b'b')]
        );
    }

    #[test]
    fn bounded_vocab_counts_duplicate_json_keys_against_limit() {
        let mut ok_de = serde_json::Deserializer::from_slice(br#"{"a":0,"a":1,"a":2}"#);
        let ok_map = deserialize_bounded_vocab_with_limit(&mut ok_de, 3).unwrap();
        assert_eq!(ok_map.len(), 1);

        let mut err_de = serde_json::Deserializer::from_slice(br#"{"a":0,"a":1,"a":2,"a":3}"#);
        assert!(deserialize_bounded_vocab_with_limit(&mut err_de, 3).is_err());

        // End-to-end check on ByteLevelBpeTokenizer with MAX_BPE_VOCAB_ENTRIES + 1 duplicate keys.
        let mut json_buf = String::from(r#"{"model":{"vocab":{"#);
        for i in 0..=MAX_BPE_VOCAB_ENTRIES {
            if i > 0 {
                json_buf.push(',');
            }
            json_buf.push_str(r#""a":0"#);
        }
        json_buf.push_str(r#"},"merges":[]}}"#);
        let err = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(json_buf.as_bytes())
            .err()
            .expect("duplicate keys exceeding MAX_BPE_VOCAB_ENTRIES must be rejected");
        assert!(
            err.to_string().contains("max entries"),
            "expected max entries rejection, got: {err}"
        );
    }

    #[test]
    fn encode_plain_text_with_tokens_matches_ids_and_nfc_bytes() {
        let (mut vocab, btc) = base_byte_vocab();
        let ni_b = encode_bytes_to_bpe_str("你", &btc);
        let hao_b = encode_bytes_to_bpe_str("好", &btc);
        let ni_b0 = btc["你".as_bytes()[0] as usize].to_string();
        let ni_b1 = btc["你".as_bytes()[1] as usize].to_string();
        let ni_b2 = btc["你".as_bytes()[2] as usize].to_string();
        let ni_b01 = format!("{ni_b0}{ni_b1}");
        let hao_b0 = btc["好".as_bytes()[0] as usize].to_string();
        let hao_b1 = btc["好".as_bytes()[1] as usize].to_string();
        let hao_b2 = btc["好".as_bytes()[2] as usize].to_string();
        let hao_b01 = format!("{hao_b0}{hao_b1}");
        // Include intermediate-only symbol ("ab" absent, "abc" present) to cover fallback bytes.
        vocab.insert("abc".into(), json!(256u32));
        vocab.insert(ni_b01.clone(), json!(257u32));
        vocab.insert(ni_b.clone(), json!(258u32));
        vocab.insert(hao_b01.clone(), json!(259u32));
        vocab.insert(hao_b.clone(), json!(260u32));
        vocab.insert(format!("{ni_b}{hao_b}"), json!(261u32));
        let doc = json!({
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": [
                    "a b",
                    "ab c",
                    format!("{ni_b0} {ni_b1}"),
                    format!("{ni_b01} {ni_b2}"),
                    format!("{hao_b0} {hao_b1}"),
                    format!("{hao_b01} {hao_b2}"),
                    [ni_b, hao_b]
                ]
            }
        });
        let tok = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(
            serde_json::to_vec(&doc).unwrap().as_slice(),
        )
        .unwrap();

        for sample in [
            "",
            "Golden sun, don't stop! We're flying abcx ab",
            "雨点敲打着玻璃窗\n你好世界",
            "夜空の星を見る e\u{0301}",
            "오늘 밤 달빛 아래",
        ] {
            let expected_ids = tok.encode_plain_text(sample);
            let (ids, bytes) = tok.encode_plain_text_with_tokens(sample);
            assert_eq!(ids, expected_ids);
            assert_eq!(bytes.len(), ids.len());
            let joined: Vec<u8> = bytes.into_iter().flatten().collect();
            let nfc: String = sample.nfc().collect();
            assert_eq!(joined, nfc.as_bytes());
        }
    }
}
