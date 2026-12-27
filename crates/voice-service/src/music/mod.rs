//! Pull-mode 48 kHz stereo music generation stream and progress state for `voice-service`.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(any(feature = "ace", test))]
use std::sync::Arc;

use serde::Deserialize;
use voice_contract::{CancelToken, TtsError};

pub const MUSIC_SAMPLE_RATE: u32 = 48_000;
pub const MUSIC_CHANNELS: u16 = 2;
pub const MUSIC_FRAME_BYTES: usize = 4; // 2 channels * 2 bytes (PCM16 LE)
pub const MAX_MUSIC_REQUEST_JSON_BYTES: usize = 64 * 1024;
pub const MAX_DIT_STEPS: usize = 64;
pub const MUSIC_CHANNEL_DEPTH: usize = 8;
pub const ROLLING_REF_FRAMES: usize = 64;
pub const ROLLING_LATENT_DIM: usize = 128;
pub const MAX_ROLLING_SESSION_ID_BYTES: usize = 128;
pub const SELF_CHECK_CAPTION: &str =
    "warm ambient lofi piano, soft vinyl crackle, relaxing study beat";

/// Lightweight trailing latent anchor cached across segments for Rolling Latent continuation.
/// At most `ROLLING_REF_FRAMES * ROLLING_LATENT_DIM` floats (32 KiB).
#[derive(Debug, Clone, PartialEq)]
pub struct RollingLatentAnchor {
    pub session_id: String,
    pub latents: Vec<f32>,
    pub frames: usize,
}

impl RollingLatentAnchor {
    pub fn is_valid(&self) -> bool {
        self.frames > 0
            && self.frames <= ROLLING_REF_FRAMES
            && self.latents.len() == self.frames.saturating_mul(ROLLING_LATENT_DIM)
            && self.latents.iter().all(|v| v.is_finite())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnchorNodeKind {
    RollingSet,
    ClearOnEof,
    Neutral,
}

#[derive(Debug, Clone, PartialEq)]
enum AnchorNodeState {
    InFlight,
    Pending(RollingLatentAnchor),
    PendingClear,
    ReadyToCommit(RollingLatentAnchor),
    Cleared,
    Committed,
    RolledBack,
}

#[derive(Debug, Clone)]
struct AnchorNode {
    session_id: Option<String>,
    dep_seq: Option<u64>,
    cancel: CancelToken,
    kind: AnchorNodeKind,
    state: AnchorNodeState,
}

/// Sequence-aware dual-slot Rolling Latent store with transitive dependency rollback,
/// strict `seq` promotion ordering, and cancellation-aware reference resolution.
#[derive(Debug, Default)]
pub struct RollingAnchorStore {
    next_seq: u64,
    committed: Option<(u64, RollingLatentAnchor)>,
    last_cleared_seq: u64,
    nodes: BTreeMap<u64, AnchorNode>,
}

impl RollingAnchorStore {
    pub fn clear(&mut self) {
        self.committed = None;
        self.last_cleared_seq = self.next_seq;
        for node in self.nodes.values_mut() {
            if matches!(
                node.state,
                AnchorNodeState::InFlight
                    | AnchorNodeState::Pending(_)
                    | AnchorNodeState::PendingClear
                    | AnchorNodeState::ReadyToCommit(_)
            ) {
                node.state = AnchorNodeState::RolledBack;
            }
        }
        self.gc_nodes();
    }

    fn register_stream(
        &mut self,
        session_id: Option<String>,
        cancel: CancelToken,
        kind: AnchorNodeKind,
    ) -> u64 {
        self.next_seq = self.next_seq.checked_add(1).expect("rolling anchor seq overflow");
        let seq = self.next_seq;
        self.nodes.insert(
            seq,
            AnchorNode {
                session_id,
                dep_seq: None,
                cancel,
                kind,
                state: AnchorNodeState::InFlight,
            },
        );
        seq
    }

    fn ancestors_healthy(&self, mut seq: u64) -> bool {
        loop {
            let Some(node) = self.nodes.get(&seq) else {
                return false;
            };
            match node.state {
                AnchorNodeState::RolledBack => return false,
                AnchorNodeState::InFlight
                | AnchorNodeState::Pending(_)
                | AnchorNodeState::PendingClear => {
                    if node.cancel.is_cancelled() {
                        return false;
                    }
                }
                AnchorNodeState::ReadyToCommit(_)
                | AnchorNodeState::Committed
                | AnchorNodeState::Cleared => {}
            }
            match node.dep_seq {
                None => return true,
                Some(parent) => seq = parent,
            }
        }
    }

    /// Resolve the reference latent for `my_seq` (called only after acquiring the NPU gate).
    ///
    /// Ignores `cancel.is_cancelled()` on nodes that cleanly consumed EOF (`ReadyToCommit`,
    /// `Committed`, `Cleared`) because `MusicStreamHandle::drop()` unconditionally cancels the
    /// stream token even after normal EOF completion.
    fn resolve_reference(&mut self, my_seq: u64) -> Option<Vec<f32>> {
        let sid = {
            let me = self.nodes.get(&my_seq)?;
            if matches!(me.state, AnchorNodeState::RolledBack) || me.cancel.is_cancelled() {
                return None;
            }
            me.session_id.as_deref()?.to_owned()
        };

        let mut picked_dep: Option<u64> = None;
        let mut picked_latents: Option<Vec<f32>> = None;

        for (&seq, node) in self.nodes.range(..my_seq).rev() {
            match &node.state {
                AnchorNodeState::RolledBack | AnchorNodeState::InFlight => continue,
                AnchorNodeState::PendingClear => {
                    if !node.cancel.is_cancelled() {
                        return None;
                    }
                }
                AnchorNodeState::Cleared => return None,
                AnchorNodeState::Committed => {
                    if node.session_id.as_deref() != Some(sid.as_str()) {
                        return None;
                    }
                    break;
                }
                AnchorNodeState::ReadyToCommit(anchor) => {
                    if !self.ancestors_healthy(seq) {
                        continue;
                    }
                    if node.session_id.as_deref() != Some(sid.as_str()) {
                        return None;
                    }
                    if anchor.is_valid() {
                        picked_dep = Some(seq);
                        picked_latents = Some(anchor.latents.clone());
                        break;
                    }
                }
                AnchorNodeState::Pending(anchor) => {
                    if node.cancel.is_cancelled() || !self.ancestors_healthy(seq) {
                        continue;
                    }
                    if node.session_id.as_deref() != Some(sid.as_str()) {
                        return None;
                    }
                    if anchor.is_valid() {
                        picked_dep = Some(seq);
                        picked_latents = Some(anchor.latents.clone());
                        break;
                    }
                }
            }
        }

        if let Some(latents) = picked_latents {
            if let Some(me) = self.nodes.get_mut(&my_seq) {
                me.dep_seq = picked_dep;
            }
            return Some(latents);
        }
        if let Some((c_seq, c_anchor)) = self.committed.as_ref() {
            if *c_seq < my_seq
                && *c_seq > self.last_cleared_seq
                && c_anchor.session_id == sid
                && c_anchor.is_valid()
            {
                let blocked_after_committed = self
                    .nodes
                    .range((c_seq.saturating_add(1))..my_seq)
                    .any(|(_, n)| match &n.state {
                        AnchorNodeState::Cleared => true,
                        AnchorNodeState::PendingClear => !n.cancel.is_cancelled(),
                        AnchorNodeState::RolledBack | AnchorNodeState::InFlight => false,
                        AnchorNodeState::Pending(_) => {
                            !n.cancel.is_cancelled()
                                && n.session_id.as_deref() != Some(sid.as_str())
                        }
                        AnchorNodeState::ReadyToCommit(_) | AnchorNodeState::Committed => {
                            n.session_id.as_deref() != Some(sid.as_str())
                        }
                    });
                if !blocked_after_committed {
                    return Some(c_anchor.latents.clone());
                }
            }
        }
        None
    }

    fn publish_pending(&mut self, my_seq: u64, anchor: RollingLatentAnchor) {
        if !anchor.is_valid() {
            return;
        }
        if !self.ancestors_healthy(my_seq) {
            self.rollback(my_seq);
            return;
        }
        let Some(node) = self.nodes.get_mut(&my_seq) else {
            return;
        };
        if node.cancel.is_cancelled() || !matches!(node.state, AnchorNodeState::InFlight) {
            return;
        }
        if node.kind == AnchorNodeKind::RollingSet {
            node.state = AnchorNodeState::Pending(anchor);
        }
    }

    fn publish_pending_clear(&mut self, my_seq: u64) {
        let Some(node) = self.nodes.get_mut(&my_seq) else {
            return;
        };
        if node.cancel.is_cancelled() || !matches!(node.state, AnchorNodeState::InFlight) {
            return;
        }
        if node.kind == AnchorNodeKind::ClearOnEof {
            node.state = AnchorNodeState::PendingClear;
        }
    }

    fn rollback(&mut self, root_seq: u64) {
        let mut stack = vec![root_seq];
        let mut visited = BTreeSet::new();
        while let Some(target) = stack.pop() {
            if !visited.insert(target) {
                continue;
            }
            if let Some(node) = self.nodes.get_mut(&target) {
                if !matches!(node.state, AnchorNodeState::Committed | AnchorNodeState::Cleared) {
                    node.state = AnchorNodeState::RolledBack;
                }
            }
            for (&seq, node) in self.nodes.range((target.saturating_add(1))..) {
                if node.dep_seq == Some(target) {
                    stack.push(seq);
                }
            }
        }
        self.gc_nodes();
    }

    fn mark_committed_and_detach(&mut self, seq: u64) {
        if let Some(node) = self.nodes.get_mut(&seq) {
            node.state = AnchorNodeState::Committed;
            node.dep_seq = None;
        }
        // Detach direct children once the parent is permanently committed so older
        // ancestors can be GC'd immediately and long rolling chains stay O(1).
        for child in self.nodes.values_mut() {
            if child.dep_seq == Some(seq) {
                child.dep_seq = None;
            }
        }
    }

    /// Commit EOF atomically while holding the store lock, re-checking cancellation so a
    /// concurrent cancel racing between `read_pcm_into` and lock acquisition rolls back cleanly
    /// instead of publishing `Cleared` / `ReadyToCommit`.
    fn commit_eof(
        &mut self,
        my_seq: u64,
        tail_candidate: Option<RollingLatentAnchor>,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let Some((kind, node_cancelled)) = self
            .nodes
            .get(&my_seq)
            .map(|n| (n.kind, n.cancel.is_cancelled()))
        else {
            return if cancel.is_cancelled() {
                Err(TtsError::Cancelled)
            } else {
                Ok(())
            };
        };
        if cancel.is_cancelled() || node_cancelled {
            self.rollback(my_seq);
            return Err(TtsError::Cancelled);
        }
        match kind {
            AnchorNodeKind::ClearOnEof => {
                if let Some(node) = self.nodes.get_mut(&my_seq) {
                    if matches!(node.state, AnchorNodeState::RolledBack) {
                        return Ok(());
                    }
                    node.state = AnchorNodeState::Cleared;
                    node.dep_seq = None;
                }
                if my_seq > self.last_cleared_seq {
                    self.last_cleared_seq = my_seq;
                }
                if self.committed.as_ref().is_some_and(|(c_seq, _)| *c_seq < my_seq) {
                    self.committed = None;
                }
                self.drain_promotable();
                self.gc_nodes();
            }
            AnchorNodeKind::Neutral => {
                if self
                    .nodes
                    .get(&my_seq)
                    .is_some_and(|n| !matches!(n.state, AnchorNodeState::RolledBack))
                {
                    self.mark_committed_and_detach(my_seq);
                }
                self.drain_promotable();
                self.gc_nodes();
            }
            AnchorNodeKind::RollingSet => {
                if !self.ancestors_healthy(my_seq) {
                    self.rollback(my_seq);
                    return Ok(());
                }
                let candidate = tail_candidate
                    .filter(RollingLatentAnchor::is_valid)
                    .or_else(|| {
                        self.nodes.get(&my_seq).and_then(|n| match &n.state {
                            AnchorNodeState::Pending(a) | AnchorNodeState::ReadyToCommit(a) => {
                                Some(a.clone())
                            }
                            _ => None,
                        })
                    });
                let is_rolled_back = self
                    .nodes
                    .get(&my_seq)
                    .is_none_or(|n| matches!(n.state, AnchorNodeState::RolledBack));
                if is_rolled_back {
                    return Ok(());
                }
                match candidate {
                    Some(anchor) => {
                        if let Some(node) = self.nodes.get_mut(&my_seq) {
                            node.state = AnchorNodeState::ReadyToCommit(anchor);
                        }
                    }
                    None => self.mark_committed_and_detach(my_seq),
                }
                self.drain_promotable();
                self.gc_nodes();
            }
        }
        Ok(())
    }

    fn drain_promotable(&mut self) {
        let seqs: Vec<u64> = self.nodes.keys().copied().collect();
        for seq in seqs {
            let (dep_seq, ready_anchor) = match self.nodes.get(&seq) {
                Some(n) => match &n.state {
                    AnchorNodeState::ReadyToCommit(a) => (n.dep_seq, a.clone()),
                    _ => continue,
                },
                None => continue,
            };
            let parent_ready = match dep_seq {
                None => true,
                Some(p) => match self.nodes.get(&p).map(|pn| &pn.state) {
                    Some(AnchorNodeState::Committed) => true,
                    Some(AnchorNodeState::RolledBack) | None => {
                        self.rollback(seq);
                        continue;
                    }
                    _ => false,
                },
            };
            if !parent_ready {
                continue;
            }
            self.mark_committed_and_detach(seq);
            let newer_than_clear = seq > self.last_cleared_seq;
            let newer_than_committed = self.committed.as_ref().is_none_or(|(c_seq, _)| seq > *c_seq);
            if newer_than_clear && newer_than_committed && ready_anchor.is_valid() {
                self.committed = Some((seq, ready_anchor));
            }
        }
    }

    fn gc_nodes(&mut self) {
        let mut keep = BTreeSet::new();
        let mut stack = Vec::new();
        for (&seq, node) in &self.nodes {
            if matches!(
                node.state,
                AnchorNodeState::InFlight
                    | AnchorNodeState::Pending(_)
                    | AnchorNodeState::PendingClear
                    | AnchorNodeState::ReadyToCommit(_)
            ) {
                stack.push(seq);
            }
        }
        while let Some(seq) = stack.pop() {
            if !keep.insert(seq) {
                continue;
            }
            if let Some(p) = self.nodes.get(&seq).and_then(|n| n.dep_seq) {
                stack.push(p);
            }
        }
        if let Some((c_seq, _)) = &self.committed {
            keep.insert(*c_seq);
        }
        if self.last_cleared_seq > 0 && self.nodes.contains_key(&self.last_cleared_seq) {
            keep.insert(self.last_cleared_seq);
        }
        self.nodes.retain(|seq, _| keep.contains(seq));
    }

    #[cfg(test)]
    pub(crate) fn committed_ref(&self) -> Option<&RollingLatentAnchor> {
        self.committed.as_ref().map(|(_, a)| a)
    }

    #[cfg(test)]
    pub(crate) fn latest_pending_ref(&self) -> Option<&RollingLatentAnchor> {
        self.nodes.values().rev().find_map(|n| match &n.state {
            AnchorNodeState::Pending(a) => Some(a),
            _ => None,
        })
    }

    #[cfg(test)]
    pub(crate) fn has_any_pending(&self) -> bool {
        self.nodes
            .values()
            .any(|n| matches!(n.state, AnchorNodeState::Pending(_)))
    }

    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

/// Trailing latent slice returned by a [`MusicRunner`] after a successful generation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RollingLatentTail {
    pub(crate) latents: Vec<f32>,
    pub(crate) frames: usize,
}

impl RollingLatentTail {
    pub(crate) fn from_full_latents(
        latents: &[f32],
        info_frames: usize,
        window_frames: Option<usize>,
    ) -> Option<Self> {
        if !latents.len().is_multiple_of(ROLLING_LATENT_DIM) || info_frames == 0 {
            return None;
        }
        let available_frames = (latents.len() / ROLLING_LATENT_DIM).min(info_frames);
        let max_by_window = window_frames.map_or(ROLLING_REF_FRAMES, |wf| wf / 2);
        let keep_frames = ROLLING_REF_FRAMES.min(available_frames).min(max_by_window);
        if keep_frames == 0 {
            return None;
        }
        let start_elem = (available_frames - keep_frames).checked_mul(ROLLING_LATENT_DIM)?;
        let end_elem = available_frames.checked_mul(ROLLING_LATENT_DIM)?;
        let tail = latents.get(start_elem..end_elem)?;
        if tail.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(Self {
            latents: tail.to_vec(),
            frames: keep_frames,
        })
    }
}

fn normalized_rolling_session_id(raw: Option<&str>) -> Option<&str> {
    raw.map(str::trim).filter(|s| !s.is_empty())
}

pub const MUSIC_STAGE_ENCODING_TEXT: u8 = 0;
pub const MUSIC_STAGE_COMPOSING_LM: u8 = 1;
pub const MUSIC_STAGE_RENDERING_FLOW: u8 = 2;
pub const MUSIC_STAGE_DECODING_AUDIO: u8 = 3;
pub const MUSIC_STAGE_DONE: u8 = 4;

pub const MUSIC_FLAG_NPU_RELEASED: u8 = 1;
pub const MUSIC_FLAG_DECODER_256: u8 = 2;
pub const MUSIC_FLAG_LYRIC_ALIGNMENT_READY: u8 = 4;

pub(crate) fn normalize_lyrics_for_hash(s: &str) -> String {
    s.replace("\r\n", "\n").replace('\r', "\n").trim().to_string()
}

/// Pure-Rust zero-dependency FIPS 180-4 SHA-256 returning lowercase 64-char hex.
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for (slot, b) in w[..16].iter_mut().zip(chunk.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(*b);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (hi, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hi = hi.wrapping_add(v);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

pub(crate) fn serialize_lyric_alignment_json(
    timeline: &voice_align::lyric_align::LyricAlignmentTimeline,
    lyrics_sha256: &str,
) -> Option<String> {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Word<'a> {
        text: &'a str,
        start_ms: u32,
        end_ms: u32,
    }
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Line<'a> {
        line_index: usize,
        text: &'a str,
        sung: bool,
        start_ms: u32,
        end_ms: u32,
        words: Vec<Word<'a>>,
    }
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Payload<'a> {
        version: u32,
        source: &'static str,
        lyrics_sha256: &'a str,
        duration_ms: u32,
        confidence: f32,
        lines: Vec<Line<'a>>,
    }
    let payload = Payload {
        version: 1,
        source: "ace_lm",
        lyrics_sha256,
        duration_ms: timeline.duration_ms,
        confidence: if timeline.confidence.is_finite() { timeline.confidence } else { 0.0 },
        lines: timeline
            .lines
            .iter()
            .map(|l| Line {
                line_index: l.line_index,
                text: &l.text,
                sung: l.sung,
                start_ms: l.start_ms,
                end_ms: l.end_ms,
                words: l
                    .words
                    .iter()
                    .map(|w| Word {
                        text: &w.text,
                        start_ms: w.start_ms,
                        end_ms: w.end_ms,
                    })
                    .collect(),
            })
            .collect(),
    };
    serde_json::to_string(&payload).ok()
}

/// C-ABI compatible snapshot of background music generation progress (pull-only, zero JNI callbacks).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BellbirdMusicProgress {
    pub stage: u8,
    pub flags: u8,
    pub _pad: [u8; 2],
    pub current: u32,
    pub total: u32,
    pub _pad2: u32,
    pub emitted_samples: u64,
}

const _: () = assert!(std::mem::size_of::<BellbirdMusicProgress>() == 24);
const _: () = assert!(std::mem::align_of::<BellbirdMusicProgress>() == 8);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicProgress, stage) == 0);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicProgress, flags) == 1);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicProgress, current) == 4);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicProgress, total) == 8);
const _: () = assert!(std::mem::offset_of!(BellbirdMusicProgress, emitted_samples) == 16);

/// Strictly validated parameters parsed from `bellbird_music_open_stream` JSON.
#[derive(Debug, Clone, Deserialize)]
pub struct MusicRequestParams {
    pub caption: String,
    #[serde(default)]
    pub lyrics: String,
    pub duration_secs: f32,
    #[serde(default)]
    pub max_duration_secs: Option<f32>,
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
    pub quality_profile: Option<String>,
    #[serde(default)]
    pub dit_steps: Option<usize>,
    #[serde(default)]
    pub dit_cache: Option<u32>,
    #[serde(default)]
    pub loop_depth: Option<usize>,
    #[serde(default)]
    pub continue_rolling: bool,
    #[serde(default)]
    pub rolling_session_id: Option<String>,
    #[serde(default)]
    pub warmup_only: bool,
    #[serde(default)]
    pub is_background: bool,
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
        if let Some(m) = self.max_duration_secs {
            if !m.is_finite() || !(2.0..=120.0).contains(&m) || m < self.duration_secs {
                return Err(TtsError::InvalidArgument(format!(
                    "max_duration_secs {m} must be finite, within [2.0, 120.0], and >= duration_secs {}",
                    self.duration_secs
                )));
            }
        }
        if self.bpm == Some(0) {
            return Err(TtsError::InvalidArgument("bpm must be > 0".into()));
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
        if let Some(ref profile) = self.quality_profile {
            if !matches!(profile.as_str(), "fast" | "balanced" | "studio") {
                return Err(TtsError::InvalidArgument(format!(
                    "quality_profile {profile:?} must be one of fast, balanced, studio"
                )));
            }
        }
        if let Some(steps) = self.dit_steps {
            if !(1..=MAX_DIT_STEPS).contains(&steps) {
                return Err(TtsError::InvalidArgument(format!(
                    "dit_steps {steps} must be within 1..={MAX_DIT_STEPS}"
                )));
            }
        }
        if self.dit_cache.is_some_and(|c| !matches!(c, 0 | 3 | 4)) {
            return Err(TtsError::InvalidArgument("dit_cache must be 0, 3, or 4".into()));
        }
        if let Some(d) = self.loop_depth {
            if d != 1 && d != 2 {
                return Err(TtsError::InvalidArgument("loop_depth must be 1 or 2".into()));
            }
        }
        if let Some(sid) = &self.rolling_session_id {
            if sid.len() > MAX_ROLLING_SESSION_ID_BYTES {
                return Err(TtsError::InvalidArgument(format!(
                    "rolling_session_id exceeds {MAX_ROLLING_SESSION_ID_BYTES} bytes"
                )));
            }
        }
        Ok(())
    }

    pub fn self_check() -> Self {
        Self {
            caption: SELF_CHECK_CAPTION.to_string(),
            lyrics: String::new(),
            duration_secs: 10.0,
            max_duration_secs: None,
            bpm: Some(86),
            keyscale: None,
            timesignature: None,
            language: None,
            seed: 42,
            temperature: None,
            top_k: None,
            top_p: None,
            rep_penalty: None,
            quality_profile: None,
            dit_steps: None,
            dit_cache: None,
            loop_depth: None,
            continue_rolling: false,
            rolling_session_id: None,
            warmup_only: false,
            is_background: false,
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

pub(crate) type DeferredRefFn<'a> = &'a mut dyn FnMut() -> Option<Vec<f32>>;
pub(crate) type SliceCallback<'a> = &'a mut dyn FnMut(&[f32]);

pub(crate) type LyricAlignCallback<'a> =
    &'a mut dyn FnMut(&voice_align::lyric_align::LyricAlignmentTimeline);

/// Streaming callbacks passed to [`MusicRunner::run_streaming`].
#[cfg_attr(not(any(feature = "ace", test)), allow(dead_code))]
pub(crate) struct MusicStreamHooks<'a> {
    pub(crate) on_progress: &'a mut dyn FnMut(u8, u32, u32),
    pub(crate) on_pcm_f32: SliceCallback<'a>,
    pub(crate) resolve_reference: Option<DeferredRefFn<'a>>,
    pub(crate) on_npu_released: Option<SliceCallback<'a>>,
    pub(crate) on_decoder_mode_256: Option<&'a mut dyn FnMut(bool)>,
    pub(crate) on_lyric_alignment: Option<LyricAlignCallback<'a>>,
}

impl<'a> MusicStreamHooks<'a> {
    pub(crate) fn new(
        on_progress: &'a mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &'a mut dyn FnMut(&[f32]),
    ) -> Self {
        Self {
            on_progress,
            on_pcm_f32,
            resolve_reference: None,
            on_npu_released: None,
            on_decoder_mode_256: None,
            on_lyric_alignment: None,
        }
    }

    pub(crate) fn with_deferred_ref(
        mut self,
        resolve_reference: &'a mut dyn FnMut() -> Option<Vec<f32>>,
    ) -> Self {
        self.resolve_reference = Some(resolve_reference);
        self
    }

    pub(crate) fn with_npu_released(mut self, on_npu_released: &'a mut dyn FnMut(&[f32])) -> Self {
        self.on_npu_released = Some(on_npu_released);
        self
    }

    pub(crate) fn with_decoder_mode_256(
        mut self,
        on_decoder_mode_256: &'a mut dyn FnMut(bool),
    ) -> Self {
        self.on_decoder_mode_256 = Some(on_decoder_mode_256);
        self
    }

    pub(crate) fn with_lyric_alignment(
        mut self,
        on_lyric_alignment: LyricAlignCallback<'a>,
    ) -> Self {
        self.on_lyric_alignment = Some(on_lyric_alignment);
        self
    }
}

/// Internal runner trait decoupled from `voice-ace` so `mock-backend` builds cleanly.
pub(crate) trait MusicRunner: Send + Sync {
    fn run_streaming(
        &self,
        params: &MusicRequestParams,
        cancel: &CancelToken,
        hooks: &mut MusicStreamHooks<'_>,
    ) -> Result<Option<RollingLatentTail>, TtsError>;

    fn warmup(
        &self,
        _params: &MusicRequestParams,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        Ok(())
    }

    fn window_frames(&self) -> Option<usize> {
        None
    }

    fn decoder_supports_256(&self) -> bool {
        false
    }

    fn recommended_duration_ms(&self) -> u32 {
        0
    }

    fn resolve_duration_ms(&self, _params: &MusicRequestParams) -> u32 {
        0
    }

    fn capabilities(&self) -> Option<String> {
        None
    }
}

#[cfg(feature = "ace")]
fn params_to_ace_request(params: &MusicRequestParams) -> Result<voice_ace::MusicRequest, TtsError> {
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
    let quality_profile = params
        .quality_profile
        .as_deref()
        .map(voice_ace::QualityProfile::parse_str)
        .transpose()
        .map_err(|e| TtsError::InvalidArgument(e.to_string()))?;
    Ok(voice_ace::MusicRequest {
        prompt: voice_ace::frontend::SongPrompt {
            caption: params.caption.clone(),
            lyrics: params.lyrics.clone(),
            duration_secs: params.duration_secs,
            max_duration_secs: params.max_duration_secs,
            bpm: params.bpm,
            keyscale: params.keyscale.clone(),
            timesignature: params.timesignature.clone(),
            language: params.language.clone(),
        },
        seed: params.seed,
        sample_params,
        quality_profile,
        dit_steps: params.dit_steps,
        dit_cache: params.dit_cache,
        loop_depth: params.loop_depth,
        initial_reference_latents: None,
        is_background: params.is_background,
    })
}

#[cfg(feature = "ace")]
pub(crate) struct AceRunnerAdapter(pub(crate) Arc<dyn voice_ace::AceMusicRunner>);

#[cfg(feature = "ace")]
impl MusicRunner for AceRunnerAdapter {
    fn run_streaming(
        &self,
        params: &MusicRequestParams,
        cancel: &CancelToken,
        hooks: &mut MusicStreamHooks<'_>,
    ) -> Result<Option<RollingLatentTail>, TtsError> {
        let window_frames = self.0.window_frames();
        let req = params_to_ace_request(params)?;
        let on_progress = &mut *hooks.on_progress;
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
        let mut ace_hooks = voice_ace::AceStreamHooks::new(&mut prog_cb, hooks.on_pcm_f32);
        let mut validate_ref;
        if let Some(resolve_reference) = hooks.resolve_reference.as_deref_mut() {
            validate_ref = || -> Option<Vec<f32>> {
                let ref_lat = resolve_reference()?;
                if !ref_lat.len().is_multiple_of(ROLLING_LATENT_DIM) || ref_lat.is_empty() {
                    return None;
                }
                let ref_frames = ref_lat.len() / ROLLING_LATENT_DIM;
                if ref_frames > ROLLING_REF_FRAMES || ref_lat.iter().any(|v| !v.is_finite()) {
                    return None;
                }
                Some(ref_lat)
            };
            ace_hooks.resolve_reference = Some(&mut validate_ref);
        }
        if let Some(cb) = hooks.on_npu_released.as_deref_mut() {
            ace_hooks.on_npu_released = Some(cb);
        }
        if let Some(cb) = hooks.on_decoder_mode_256.as_deref_mut() {
            ace_hooks.on_decoder_mode_256 = Some(cb);
        }
        if let Some(cb) = hooks.on_lyric_alignment.as_deref_mut() {
            ace_hooks = ace_hooks.with_lyric_alignment(cb);
        }
        let info = self.0.generate_streaming(&req, cancel, &mut ace_hooks)?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let tail = if normalized_rolling_session_id(params.rolling_session_id.as_deref()).is_some()
        {
            RollingLatentTail::from_full_latents(&info.latents, info.frames, window_frames)
        } else {
            None
        };
        Ok(tail)
    }

    fn warmup(
        &self,
        params: &MusicRequestParams,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let req = params_to_ace_request(params)?;
        self.0.warmup(&req, cancel)
    }

    fn window_frames(&self) -> Option<usize> {
        self.0.window_frames()
    }

    fn decoder_supports_256(&self) -> bool {
        self.0.decoder_supports_256()
    }

    fn recommended_duration_ms(&self) -> u32 {
        self.0.recommended_segment_duration_ms()
    }

    fn resolve_duration_ms(&self, params: &MusicRequestParams) -> u32 {
        let Ok(req) = params_to_ace_request(params) else {
            return 0;
        };
        self.0.resolve_segment_duration_ms(&req.prompt)
    }

    fn capabilities(&self) -> Option<String> {
        self.0
            .capabilities()
            .and_then(|c| serde_json::to_string(&c).ok())
    }
}

mod stream;
pub use stream::MusicStreamHandle;

#[cfg(test)]
mod tests;
