//! Pull-mode 48 kHz stereo music generation stream and progress state for `voice-service`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use serde::Deserialize;
use voice_contract::{CancelToken, ChunkMeta, TtsError};
use voice_runtime::NpuLeaseGuard;

pub const MUSIC_SAMPLE_RATE: u32 = 48_000;
pub const MUSIC_CHANNELS: u16 = 2;
pub const MUSIC_FRAME_BYTES: usize = 4; // 2 channels * 2 bytes (PCM16 LE)
pub const MAX_MUSIC_REQUEST_JSON_BYTES: usize = 64 * 1024;
pub const MAX_DIT_STEPS: usize = 64;
pub const MUSIC_CHANNEL_DEPTH: usize = 8;
pub const ROLLING_REF_FRAMES: usize = 128;
pub const ROLLING_LATENT_DIM: usize = 128;
pub const MAX_ROLLING_SESSION_ID_BYTES: usize = 128;
pub const SELF_CHECK_CAPTION: &str =
    "warm ambient lofi piano, soft vinyl crackle, relaxing study beat";

/// Lightweight trailing latent anchor cached across segments for Rolling Latent continuation.
/// At most `ROLLING_REF_FRAMES * ROLLING_LATENT_DIM` floats (64 KiB).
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
    pub dit_steps: Option<usize>,
    #[serde(default)]
    pub dit_cache: Option<u32>,
    #[serde(default)]
    pub loop_depth: Option<usize>,
    #[serde(default)]
    pub continue_rolling: bool,
    #[serde(default)]
    pub rolling_session_id: Option<String>,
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
        if let Some(steps) = self.dit_steps {
            if !(1..=MAX_DIT_STEPS).contains(&steps) {
                return Err(TtsError::InvalidArgument(format!(
                    "dit_steps {steps} must be within 1..={MAX_DIT_STEPS}"
                )));
            }
        }
        if self.dit_cache.is_some_and(|c| c > 2) {
            return Err(TtsError::InvalidArgument("dit_cache must be 0..=2".into()));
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
            bpm: Some(86),
            keyscale: None,
            timesignature: None,
            language: None,
            seed: 42,
            temperature: None,
            top_k: None,
            top_p: None,
            rep_penalty: None,
            dit_steps: None,
            dit_cache: None,
            loop_depth: None,
            continue_rolling: false,
            rolling_session_id: None,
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

/// Internal runner trait decoupled from `voice-ace` so `mock-backend` builds cleanly.
pub(crate) trait MusicRunner: Send + Sync {
    fn run_streaming(
        &self,
        params: &MusicRequestParams,
        initial_reference: Option<&[f32]>,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
    ) -> Result<Option<RollingLatentTail>, TtsError>;

    fn run_streaming_with_hooks(
        &self,
        params: &MusicRequestParams,
        initial_reference: Option<&[f32]>,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
        _on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<Option<RollingLatentTail>, TtsError> {
        self.run_streaming(params, initial_reference, cancel, on_progress, on_pcm_f32)
    }

    fn run_streaming_with_deferred_ref(
        &self,
        params: &MusicRequestParams,
        resolve_reference: &mut dyn FnMut() -> Option<Vec<f32>>,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<Option<RollingLatentTail>, TtsError> {
        let initial = resolve_reference();
        self.run_streaming_with_hooks(
            params,
            initial.as_deref(),
            cancel,
            on_progress,
            on_pcm_f32,
            on_npu_released,
        )
    }

    fn window_frames(&self) -> Option<usize> {
        None
    }
}

#[cfg(any(feature = "ace", test))]
pub(crate) struct AceRunnerAdapter(pub(crate) Arc<dyn voice_ace::AceMusicRunner>);

#[cfg(any(feature = "ace", test))]
impl MusicRunner for AceRunnerAdapter {
    fn run_streaming(
        &self,
        params: &MusicRequestParams,
        initial_reference: Option<&[f32]>,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
    ) -> Result<Option<RollingLatentTail>, TtsError> {
        self.run_streaming_with_hooks(
            params,
            initial_reference,
            cancel,
            on_progress,
            on_pcm_f32,
            &mut |_| {},
        )
    }

    fn run_streaming_with_hooks(
        &self,
        params: &MusicRequestParams,
        initial_reference: Option<&[f32]>,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<Option<RollingLatentTail>, TtsError> {
        let mut ref_buf = initial_reference.map(|s| s.to_vec());
        self.run_streaming_with_deferred_ref(
            params,
            &mut || ref_buf.take(),
            cancel,
            on_progress,
            on_pcm_f32,
            on_npu_released,
        )
    }

    fn run_streaming_with_deferred_ref(
        &self,
        params: &MusicRequestParams,
        resolve_reference: &mut dyn FnMut() -> Option<Vec<f32>>,
        cancel: &CancelToken,
        on_progress: &mut dyn FnMut(u8, u32, u32),
        on_pcm_f32: &mut dyn FnMut(&[f32]),
        on_npu_released: &mut dyn FnMut(&[f32]),
    ) -> Result<Option<RollingLatentTail>, TtsError> {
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
        let window_frames = self.0.window_frames();
        let mut validate_ref = || -> Option<Vec<f32>> {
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
        let req = voice_ace::MusicRequest {
            prompt: voice_ace::frontend::SongPrompt {
                caption: params.caption.clone(),
                lyrics: params.lyrics.clone(),
                duration_secs: params.duration_secs,
                bpm: params.bpm,
                keyscale: params.keyscale.clone(),
                timesignature: params.timesignature.clone(),
                language: params.language.clone(),
            },
            seed: params.seed,
            sample_params,
            dit_steps: params.dit_steps,
            dit_cache: params.dit_cache,
            loop_depth: params.loop_depth,
            initial_reference_latents: None,
        };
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
        let info = self.0.generate_streaming_with_deferred_ref(
            &req,
            cancel,
            &mut validate_ref,
            &mut prog_cb,
            on_pcm_f32,
            on_npu_released,
        )?;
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

    fn window_frames(&self) -> Option<usize> {
        self.0.window_frames()
    }
}

enum MusicStreamMsg {
    Pcm(Vec<u8>),
    Err(TtsError),
    Eof(Option<RollingLatentAnchor>),
}

struct MusicQueueState {
    buf: VecDeque<MusicStreamMsg>,
    npu_released: bool,
    reader_closed: bool,
    producer_closed: bool,
}

/// Cancellable stream queue that buffers without blocking while the producer holds the NPU
/// (breaking cross-stream backpressure deadlocks), then applies bounded backpressure with
/// prompt 5ms cancel wakeups during GPU drain.
struct MusicStreamQueue {
    state: Mutex<MusicQueueState>,
    cv: Condvar,
    bound: usize,
}

impl MusicStreamQueue {
    fn new(bound: usize) -> Self {
        Self {
            state: Mutex::new(MusicQueueState {
                buf: VecDeque::new(),
                npu_released: false,
                reader_closed: false,
                producer_closed: false,
            }),
            cv: Condvar::new(),
            bound: bound.max(1),
        }
    }

    fn mark_npu_released(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.npu_released = true;
        self.cv.notify_all();
    }

    fn close_reader(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.reader_closed = true;
        st.buf.clear();
        self.cv.notify_all();
    }

    fn close_producer(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.producer_closed = true;
        self.cv.notify_all();
    }

    fn push_pcm(&self, bytes: Vec<u8>, cancel: &CancelToken) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if st.reader_closed || cancel.is_cancelled() {
                return false;
            }
            if !st.npu_released || st.buf.len() < self.bound {
                st.buf.push_back(MusicStreamMsg::Pcm(bytes));
                self.cv.notify_all();
                return true;
            }
            let (next, _) = self
                .cv
                .wait_timeout(st, Duration::from_millis(5))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }

    fn push_terminal(&self, msg: MusicStreamMsg) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.reader_closed {
            st.buf.push_back(msg);
        }
        st.producer_closed = true;
        self.cv.notify_all();
    }

    fn pop(&self, cancel: &CancelToken) -> Option<MusicStreamMsg> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(msg) = st.buf.pop_front() {
                self.cv.notify_all();
                return Some(msg);
            }
            if st.producer_closed || st.reader_closed || cancel.is_cancelled() {
                return None;
            }
            let (next, _) = self
                .cv
                .wait_timeout(st, Duration::from_millis(5))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }
}

struct WorkerRollbackGuard<'a> {
    anchor_store: Option<&'a Arc<Mutex<RollingAnchorStore>>>,
    my_seq: Option<u64>,
    queue: &'a Arc<MusicStreamQueue>,
    armed: bool,
}

impl Drop for WorkerRollbackGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let (Some(store), Some(seq)) = (self.anchor_store, self.my_seq) {
            if let Ok(mut guard) = store.lock() {
                guard.rollback(seq);
            }
        }
        self.queue.mark_npu_released();
        self.queue.close_producer();
    }
}

struct MusicReaderState {
    rolling_anchor: Option<Arc<Mutex<RollingAnchorStore>>>,
    my_seq: Option<u64>,
    pending: Vec<u8>,
    pending_off: usize,
    finished: bool,
    eof_committed: bool,
}

/// Opaque Pull-mode 48 kHz stereo music generation stream.
///
/// Field declaration order guarantees `reader` and `worker` drop BEFORE `_lease`, so the worker
/// thread exits completely before releasing exclusive NPU ownership.
pub struct MusicStreamHandle {
    queue: Arc<MusicStreamQueue>,
    reader: Mutex<MusicReaderState>,
    cancel: CancelToken,
    progress: Arc<Mutex<BellbirdMusicProgress>>,
    worker: Option<JoinHandle<()>>,
    _lease: Option<NpuLeaseGuard>,
}

impl MusicStreamHandle {
    pub(crate) fn spawn(
        runner: Arc<dyn MusicRunner>,
        params: MusicRequestParams,
        cancel: CancelToken,
        rolling_anchor: Option<Arc<Mutex<RollingAnchorStore>>>,
        lease: Option<NpuLeaseGuard>,
    ) -> Result<Self, TtsError> {
        let queue = Arc::new(MusicStreamQueue::new(MUSIC_CHANNEL_DEPTH));
        let worker_queue = Arc::clone(&queue);
        let progress = Arc::new(Mutex::new(BellbirdMusicProgress::default()));
        let worker_progress = Arc::clone(&progress);
        let worker_anchor_arc = rolling_anchor.as_ref().map(Arc::clone);
        let worker_cancel = cancel.clone();
        let active_sid = normalized_rolling_session_id(params.rolling_session_id.as_deref())
            .map(str::to_owned);
        let node_kind = if active_sid.is_some() {
            AnchorNodeKind::RollingSet
        } else if !params.continue_rolling {
            AnchorNodeKind::ClearOnEof
        } else {
            AnchorNodeKind::Neutral
        };
        let my_seq = rolling_anchor.as_ref().and_then(|store| {
            store
                .lock()
                .ok()
                .map(|mut g| g.register_stream(active_sid.clone(), cancel.clone(), node_kind))
        });

        let window_frames_hook = runner.window_frames();
        let worker = std::thread::Builder::new()
            .name("bellbird-music".into())
            .spawn(move || {
                // Guarantees rollback + queue close even if the runner panics.
                let mut rollback_guard = WorkerRollbackGuard {
                    anchor_store: worker_anchor_arc.as_ref(),
                    my_seq,
                    queue: &worker_queue,
                    armed: true,
                };
                let mut resolve_reference = || -> Option<Vec<f32>> {
                    if !params.continue_rolling {
                        return None;
                    }
                    let (store, seq) = (worker_anchor_arc.as_ref()?, my_seq?);
                    store.lock().ok()?.resolve_reference(seq)
                };
                let mut on_progress = |stage: u8, current: u32, total: u32| {
                    if let Ok(mut guard) = worker_progress.lock() {
                        guard.stage = stage;
                        guard.current = current;
                        guard.total = total;
                    }
                };
                let mut aborted_send = false;
                let mut on_pcm_f32 = |samples: &[f32]| {
                    if aborted_send || worker_cancel.is_cancelled() {
                        return;
                    }
                    let mut bytes = Vec::with_capacity(samples.len() * 2);
                    f32_stereo_to_pcm16_le(samples, &mut bytes);
                    if bytes.is_empty() {
                        return;
                    }
                    let added_samples = (bytes.len() / 2) as u64;
                    if !worker_queue.push_pcm(bytes, &worker_cancel) {
                        aborted_send = true;
                        worker_cancel.cancel();
                        return;
                    }
                    if let Ok(mut guard) = worker_progress.lock() {
                        guard.emitted_samples =
                            guard.emitted_samples.saturating_add(added_samples);
                    }
                };
                let mut on_npu_released = |latents: &[f32]| {
                    if worker_cancel.is_cancelled() {
                        return;
                    }
                    // Publish speculative Pending / PendingClear BEFORE setting NPU_RELEASED flag
                    // or unblocking bounded GPU backpressure so any waiter sees the boundary atomically.
                    if let (Some(store), Some(seq)) = (worker_anchor_arc.as_ref(), my_seq) {
                        if let Some(sid) = active_sid.as_deref() {
                            if let Some(tail) = RollingLatentTail::from_full_latents(
                                latents,
                                latents.len() / ROLLING_LATENT_DIM,
                                window_frames_hook,
                            ) {
                                let candidate = RollingLatentAnchor {
                                    session_id: sid.to_owned(),
                                    latents: tail.latents,
                                    frames: tail.frames,
                                };
                                if let Ok(mut guard) = store.lock() {
                                    guard.publish_pending(seq, candidate);
                                }
                            }
                        } else if node_kind == AnchorNodeKind::ClearOnEof {
                            if let Ok(mut guard) = store.lock() {
                                guard.publish_pending_clear(seq);
                            }
                        }
                    }
                    if !worker_cancel.is_cancelled() {
                        if let Ok(mut guard) = worker_progress.lock() {
                            guard.flags |= MUSIC_FLAG_NPU_RELEASED;
                        }
                        worker_queue.mark_npu_released();
                    }
                };
                let res = runner.run_streaming_with_deferred_ref(
                    &params,
                    &mut resolve_reference,
                    &worker_cancel,
                    &mut on_progress,
                    &mut on_pcm_f32,
                    &mut on_npu_released,
                );
                match res {
                    Ok(tail_opt) if !worker_cancel.is_cancelled() => {
                        let candidate = match (active_sid.as_ref(), tail_opt) {
                            (Some(sid), Some(tail)) => Some(RollingLatentAnchor {
                                session_id: sid.clone(),
                                latents: tail.latents,
                                frames: tail.frames,
                            })
                            .filter(RollingLatentAnchor::is_valid),
                            _ => None,
                        };
                        if let Ok(mut guard) = worker_progress.lock() {
                            guard.stage = MUSIC_STAGE_DONE;
                            if guard.total > 0 {
                                guard.current = guard.total;
                            }
                        }
                        worker_queue.mark_npu_released();
                        worker_queue.push_terminal(MusicStreamMsg::Eof(candidate));
                        rollback_guard.armed = false;
                    }
                    Ok(_) => {
                        if let (Some(store), Some(seq)) = (worker_anchor_arc.as_ref(), my_seq) {
                            if let Ok(mut guard) = store.lock() {
                                guard.rollback(seq);
                            }
                        }
                        worker_queue.mark_npu_released();
                        worker_queue.push_terminal(MusicStreamMsg::Err(TtsError::Cancelled));
                        rollback_guard.armed = false;
                    }
                    Err(err) => {
                        if let (Some(store), Some(seq)) = (worker_anchor_arc.as_ref(), my_seq) {
                            if let Ok(mut guard) = store.lock() {
                                guard.rollback(seq);
                            }
                        }
                        worker_queue.mark_npu_released();
                        worker_queue.push_terminal(MusicStreamMsg::Err(err));
                        rollback_guard.armed = false;
                    }
                }
            })
            .map_err(|e| {
                if let (Some(store), Some(seq)) = (rolling_anchor.as_ref(), my_seq) {
                    if let Ok(mut guard) = store.lock() {
                        guard.rollback(seq);
                    }
                }
                TtsError::Internal(format!("spawn music worker failed: {e}"))
            })?;

        Ok(Self {
            queue,
            reader: Mutex::new(MusicReaderState {
                rolling_anchor,
                my_seq,
                pending: Vec::new(),
                pending_off: 0,
                finished: false,
                eof_committed: false,
            }),
            cancel,
            progress,
            worker: Some(worker),
            _lease: lease,
        })
    }

    fn rollback_if_uncommitted(&self, reader: &MusicReaderState) {
        if reader.eof_committed {
            return;
        }
        if let (Some(store), Some(seq)) = (reader.rolling_anchor.as_ref(), reader.my_seq) {
            if let Ok(mut guard) = store.lock() {
                guard.rollback(seq);
            }
        }
    }

    pub fn progress(&self) -> BellbirdMusicProgress {
        self.progress
            .lock()
            .map(|g| *g)
            .unwrap_or_default()
    }

    /// Pull 48 kHz stereo PCM16 LE bytes using interior mutability (`&self`) so concurrent
    /// `progress(&self)` polling never creates overlapping `&mut`/`&` borrows across FFI.
    pub fn read_pcm_into(&self, out_buf: &mut [u8]) -> Result<Option<ChunkMeta>, TtsError> {
        if out_buf.len() < MUSIC_FRAME_BYTES {
            return Err(TtsError::InvalidArgument(
                "out_buf must hold at least one stereo PCM16 frame (4 bytes)".into(),
            ));
        }
        let mut reader = self
            .reader
            .lock()
            .map_err(|_| TtsError::Internal("music reader mutex poisoned".into()))?;
        if reader.finished {
            return Ok(None);
        }
        if self.cancel.is_cancelled() {
            reader.finished = true;
            self.rollback_if_uncommitted(&reader);
            return Err(TtsError::Cancelled);
        }
        let max_bytes = (out_buf.len() / MUSIC_FRAME_BYTES) * MUSIC_FRAME_BYTES;
        let mut written = 0usize;

        while written < max_bytes {
            let avail = reader.pending.len().saturating_sub(reader.pending_off);
            if avail > 0 {
                let take = (max_bytes - written).min(avail);
                let aligned_take = (take / MUSIC_FRAME_BYTES) * MUSIC_FRAME_BYTES;
                if aligned_take == 0 {
                    break;
                }
                let off = reader.pending_off;
                out_buf[written..written + aligned_take]
                    .copy_from_slice(&reader.pending[off..off + aligned_take]);
                reader.pending_off += aligned_take;
                written += aligned_take;
                if reader.pending_off >= reader.pending.len() {
                    reader.pending.clear();
                    reader.pending_off = 0;
                }
                continue;
            }
            if written > 0 {
                // Return already-buffered bytes immediately for low latency.
                break;
            }
            match self.queue.pop(&self.cancel) {
                Some(MusicStreamMsg::Pcm(chunk)) => {
                    if self.cancel.is_cancelled() {
                        reader.finished = true;
                        self.rollback_if_uncommitted(&reader);
                        return Err(TtsError::Cancelled);
                    }
                    reader.pending = chunk;
                    reader.pending_off = 0;
                }
                Some(MusicStreamMsg::Err(err)) => {
                    reader.finished = true;
                    self.rollback_if_uncommitted(&reader);
                    return Err(err);
                }
                Some(MusicStreamMsg::Eof(tail_candidate)) => {
                    reader.finished = true;
                    if self.cancel.is_cancelled() {
                        self.rollback_if_uncommitted(&reader);
                        return Err(TtsError::Cancelled);
                    }
                    // Commit rolling anchor mutation strictly upon clean EOF consumption,
                    // re-checking cancellation atomically under the store lock.
                    if let (Some(store), Some(seq)) =
                        (reader.rolling_anchor.as_ref(), reader.my_seq)
                    {
                        if let Ok(mut guard) = store.lock() {
                            guard.commit_eof(seq, tail_candidate, &self.cancel)?;
                        }
                    }
                    reader.eof_committed = true;
                    return Ok(None);
                }
                None => {
                    reader.finished = true;
                    self.rollback_if_uncommitted(&reader);
                    return Err(if self.cancel.is_cancelled() {
                        TtsError::Cancelled
                    } else {
                        TtsError::Internal("music worker terminated unexpectedly".into())
                    });
                }
            }
        }

        if self.cancel.is_cancelled() {
            reader.finished = true;
            self.rollback_if_uncommitted(&reader);
            return Err(TtsError::Cancelled);
        }
        let bytes_written = u32::try_from(written).unwrap_or(u32::MAX);
        Ok(Some(ChunkMeta {
            bytes_written,
            is_final: false,
        }))
    }
}

impl Drop for MusicStreamHandle {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.queue.close_reader();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        if let Ok(reader) = self.reader.lock() {
            self.rollback_if_uncommitted(&reader);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::ptr;
    use std::sync::atomic::AtomicBool;

    use crate::ffi::{
        bellbird_model_modality, bellbird_music_get_progress, bellbird_music_open_self_check,
        bellbird_music_open_stream, bellbird_music_read_pcm_into, bellbird_music_stream_free,
        VoiceChunkMeta, VoiceStatus,
    };
    use crate::{
        current_engine, is_htp_active, list_voices, output_sample_rate, runtime, unload_model,
        DefaultMusicBinding, ModelModality, ModelSourceKey, DEFAULT_MUSIC_SLOT, DEFAULT_TTS_SLOT,
        INIT_MUTEX, TEST_GLOBAL_SERVICE_LOCK,
    };
    use voice_runtime::{LoadedModel, MemoryFootprint, NpuPolicy, ResidencyState};

    struct DummyMusicModel {
        healthy: AtomicBool,
    }
    impl LoadedModel for DummyMusicModel {
        fn model_id(&self) -> &str { "dummy-ace" }
        fn arch(&self) -> &str { "ace_music" }
        fn npu_policy(&self) -> NpuPolicy { NpuPolicy::ExclusiveNpu }
        fn residency(&self) -> ResidencyState { ResidencyState::Active }
        fn memory_footprint(&self) -> MemoryFootprint { MemoryFootprint::default() }
        fn park_npu(&self) -> Result<(), TtsError> { Ok(()) }
        fn activate_npu(&self) -> Result<(), TtsError> { Ok(()) }
        fn is_healthy(&self) -> bool { self.healthy.load(std::sync::atomic::Ordering::Acquire) }
        fn as_any(&self) -> &dyn std::any::Any { self }
        fn into_any_arc(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync> { self }
    }

    struct FakeMusicRunner {
        chunks: usize,
        chunk_frames: usize,
        wait_cancel: bool,
        seen_caption: Mutex<String>,
        seen_ref: Mutex<Option<Vec<f32>>>,
        emit_tail: Option<RollingLatentTail>,
    }
    impl MusicRunner for FakeMusicRunner {
        fn run_streaming(
            &self,
            params: &MusicRequestParams,
            initial_reference: Option<&[f32]>,
            cancel: &CancelToken,
            on_progress: &mut dyn FnMut(u8, u32, u32),
            on_pcm_f32: &mut dyn FnMut(&[f32]),
        ) -> Result<Option<RollingLatentTail>, TtsError> {
            *self.seen_caption.lock().unwrap() = params.caption.clone();
            *self.seen_ref.lock().unwrap() = initial_reference.map(|r| r.to_vec());
            on_progress(MUSIC_STAGE_ENCODING_TEXT, 2, 2);
            on_progress(MUSIC_STAGE_COMPOSING_LM, 1, 4);
            if self.wait_cancel {
                while !cancel.is_cancelled() {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                return Err(TtsError::Cancelled);
            }
            let buf = vec![0.5f32; self.chunk_frames * 2];
            for i in 0..self.chunks {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                on_progress(MUSIC_STAGE_DECODING_AUDIO, (i + 1) as u32, self.chunks as u32);
                on_pcm_f32(&buf);
            }
            Ok(self.emit_tail.clone())
        }
    }

    #[test]
    fn request_json_validation_and_pcm_conversion() {
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0}"#).is_ok());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"bpm":90}"#).is_ok());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"bpm":0}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"  ","duration_secs":10.0}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":1.9}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":120.1}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":0}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":65}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":1}"#).is_ok());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_steps":64}"#).is_ok());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"dit_cache":3}"#).is_err());
        assert!(parse_music_request_json(r#"{"caption":"lofi","duration_secs":10.0,"loop_depth":3}"#).is_err());
        let huge = format!(r#"{{"caption":"{}","duration_secs":10.0}}"#, "a".repeat(MAX_MUSIC_REQUEST_JSON_BYTES));
        assert!(parse_music_request_json(&huge).is_err());
        let long_sid = format!(
            r#"{{"caption":"lofi","duration_secs":10.0,"rolling_session_id":"{}"}}"#,
            "s".repeat(MAX_ROLLING_SESSION_ID_BYTES + 1)
        );
        assert!(parse_music_request_json(&long_sid).is_err());
        let ok_sid = format!(
            r#"{{"caption":"lofi","duration_secs":10.0,"continue_rolling":true,"rolling_session_id":"{}"}}"#,
            "s".repeat(MAX_ROLLING_SESSION_ID_BYTES)
        );
        assert!(parse_music_request_json(&ok_sid).is_ok());

        let mut out = Vec::new();
        // Includes clipping bounds, NaN safety, and dangling odd sample drop.
        f32_stereo_to_pcm16_le(&[2.0, -2.0, f32::NAN, 0.5, 0.25], &mut out);
        assert_eq!(out.len(), 8);
        let s = |i: usize| i16::from_le_bytes([out[i * 2], out[i * 2 + 1]]);
        assert_eq!((s(0), s(1), s(2)), (32767, -32767, 0));
        assert!(s(3) > 16380);
    }

    #[test]
    fn music_modality_routing_alignment_progress_cancel_and_self_check() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_tts = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };
        let prev_music = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };

        let model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
        let protected = runtime().register_protected(Arc::clone(&model) as Arc<dyn LoadedModel>).unwrap();
        let handle_id = protected.handle();
        let runner = Arc::new(FakeMusicRunner {
            chunks: 3,
            chunk_frames: 6,
            wait_cancel: false,
            seen_caption: Mutex::new(String::new()),
            seen_ref: Mutex::new(None),
            emit_tail: None,
        });
        {
            let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(DefaultMusicBinding {
                protected,
                model: Arc::clone(&model) as Arc<dyn LoadedModel>,
                runner: Arc::clone(&runner) as Arc<dyn MusicRunner>,
                rolling_anchor: Arc::new(Mutex::new(RollingAnchorStore::default())),
                thermal: runtime().thermal().clone(),
                source: ModelSourceKey::Path("ace_test.qtts".into()),
            });
        }

        assert_eq!(bellbird_model_modality(), ModelModality::Music as u8);
        assert_eq!(output_sample_rate(), MUSIC_SAMPLE_RATE);
        assert!(is_htp_active());
        assert!(list_voices().is_empty());
        assert!(matches!(current_engine(), Err(TtsError::InvalidModel(msg)) if msg.contains("music")));

        model.healthy.store(false, std::sync::atomic::Ordering::Release);
        assert!(!is_htp_active());
        model.healthy.store(true, std::sync::atomic::Ordering::Release);

        // Open stream via C-ABI and read with odd buffer length (10 bytes -> aligned to 8 bytes).
        let req_json = CString::new(r#"{"caption":"night rain piano","duration_secs":8.0,"bpm":90}"#).unwrap();
        let mut h: *mut MusicStreamHandle = ptr::null_mut();
        unsafe {
            assert_eq!(bellbird_music_open_stream(req_json.as_ptr(), ptr::null(), &mut h), VoiceStatus::Ok);
            assert!(!h.is_null());

            // Buffer < 4 bytes rejected.
            let mut tiny = [0u8; 3];
            let mut meta = VoiceChunkMeta { bytes_written: 9, is_final: 1 };
            assert_eq!(bellbird_music_read_pcm_into(h, tiny.as_mut_ptr(), tiny.len(), &mut meta), VoiceStatus::ErrInvalidArg);
            assert_eq!((meta.bytes_written, meta.is_final), (0, 0));

            let mut buf = [0u8; 10];
            let mut total_bytes = 0usize;
            loop {
                let st = bellbird_music_read_pcm_into(h, buf.as_mut_ptr(), buf.len(), &mut meta);
                assert_eq!(st, VoiceStatus::Ok);
                assert_eq!(meta.bytes_written as usize % MUSIC_FRAME_BYTES, 0);
                total_bytes += meta.bytes_written as usize;
                if meta.is_final != 0 {
                    break;
                }
            }
            assert_eq!(total_bytes, 3 * 6 * MUSIC_FRAME_BYTES);
            let mut prog = BellbirdMusicProgress::default();
            assert_eq!(bellbird_music_get_progress(h, &mut prog), VoiceStatus::Ok);
            assert_eq!(prog.stage, MUSIC_STAGE_DONE);
            assert_eq!(prog.emitted_samples, (3 * 6 * 2) as u64);
            bellbird_music_stream_free(h);
        }

        // Verify self-check uses fixed public caption.
        unsafe {
            let mut sc: *mut MusicStreamHandle = ptr::null_mut();
            assert_eq!(bellbird_music_open_self_check(ptr::null(), &mut sc), VoiceStatus::Ok);
            let mut buf = [0u8; 64];
            let mut meta = VoiceChunkMeta { bytes_written: 0, is_final: 0 };
            while meta.is_final == 0 {
                assert_eq!(bellbird_music_read_pcm_into(sc, buf.as_mut_ptr(), buf.len(), &mut meta), VoiceStatus::Ok);
            }
            bellbird_music_stream_free(sc);
        }
        assert_eq!(runner.seen_caption.lock().unwrap().as_str(), SELF_CHECK_CAPTION);

        // Unload clears DEFAULT_MUSIC_SLOT cleanly.
        unload_model(handle_id).unwrap();
        assert_eq!(bellbird_model_modality(), ModelModality::Unknown as u8);
        assert_eq!(output_sample_rate(), 0);

        // Cancellation test with waiting worker.
        let cancel_model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
        let cancel_prot = runtime().register_protected(Arc::clone(&cancel_model) as Arc<dyn LoadedModel>).unwrap();
        let cancel_hid = cancel_prot.handle();
        let cancel_runner = Arc::new(FakeMusicRunner {
            chunks: 1,
            chunk_frames: 4,
            wait_cancel: true,
            seen_caption: Mutex::new(String::new()),
            seen_ref: Mutex::new(None),
            emit_tail: None,
        });
        {
            let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(DefaultMusicBinding {
                protected: cancel_prot,
                model: cancel_model,
                runner: cancel_runner,
                rolling_anchor: Arc::new(Mutex::new(RollingAnchorStore::default())),
                thermal: runtime().thermal().clone(),
                source: ModelSourceKey::Path("ace_cancel.qtts".into()),
            });
        }
        let tok = CancelToken::new();
        let s = crate::open_music_stream(MusicRequestParams::self_check(), tok.clone()).unwrap();
        tok.cancel();
        let mut buf = [0u8; 16];
        assert_eq!(s.read_pcm_into(&mut buf).unwrap_err(), TtsError::Cancelled);
        drop(s);
        unload_model(cancel_hid).unwrap();

        if let Some(binding) = prev_music {
            *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
        if let Some(binding) = prev_tts {
            *DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
    }

    #[test]
    fn ace_runner_adapter_maps_stages_and_audio() {
        struct MockAce;
        impl voice_ace::AceMusicRunner for MockAce {
            fn generate_streaming(
                &self,
                req: &voice_ace::MusicRequest,
                _cancel: &CancelToken,
                on_progress: &mut dyn FnMut(voice_ace::MusicProgress),
                on_pcm_chunk: &mut dyn FnMut(&[f32]),
            ) -> Result<voice_ace::GeneratedSongInfo, TtsError> {
                assert_eq!(req.prompt.caption, "test synth");
                on_progress(voice_ace::MusicProgress {
                    stage: voice_ace::MusicStage::RenderingFlow,
                    current: 2,
                    total: 5,
                });
                on_pcm_chunk(&[0.25, -0.25]);
                Ok(voice_ace::GeneratedSongInfo {
                    sample_rate: MUSIC_SAMPLE_RATE,
                    channels: 2,
                    frames: 1,
                    total_samples: 2,
                    music_tokens: vec![],
                    latents: vec![],
                    timings: voice_ace::StageTimings::default(),
                    resolved_language: "en".into(),
                })
            }
        }
        let adapter = AceRunnerAdapter(Arc::new(MockAce));
        let params = parse_music_request_json(r#"{"caption":"test synth","duration_secs":4.0}"#).unwrap();
        let (mut seen_stage, mut seen_pcm) = (None, 0usize);
        adapter
            .run_streaming(
                &params,
                None,
                &CancelToken::new(),
                &mut |st, cur, tot| seen_stage = Some((st, cur, tot)),
                &mut |pcm| seen_pcm += pcm.len(),
            )
            .unwrap();
        assert_eq!(seen_stage, Some((MUSIC_STAGE_RENDERING_FLOW, 2, 5)));
        assert_eq!(seen_pcm, 2);
    }

    #[test]
    fn worker_panic_returns_internal_error_instead_of_eof() {
        struct PanicRunner;
        impl MusicRunner for PanicRunner {
            fn run_streaming(
                &self,
                _params: &MusicRequestParams,
                _initial_reference: Option<&[f32]>,
                _cancel: &CancelToken,
                _on_progress: &mut dyn FnMut(u8, u32, u32),
                _on_pcm_f32: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                panic!("simulated worker crash");
            }
        }
        let handle = MusicStreamHandle::spawn(
            Arc::new(PanicRunner),
            MusicRequestParams::self_check(),
            CancelToken::new(),
            None,
            None,
        )
        .unwrap();
        let mut buf = [0u8; 16];
        let err = handle.read_pcm_into(&mut buf).unwrap_err();
        assert!(matches!(err, TtsError::Internal(msg) if msg.contains("unexpectedly")));
    }

    #[test]
    fn concurrent_read_and_progress_poll_are_consistent_and_deadlock_free() {
        struct SlowChunkRunner;
        impl MusicRunner for SlowChunkRunner {
            fn run_streaming(
                &self,
                _params: &MusicRequestParams,
                _initial_reference: Option<&[f32]>,
                _cancel: &CancelToken,
                on_progress: &mut dyn FnMut(u8, u32, u32),
                on_pcm_f32: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                let pcm = vec![0.25f32; 8 * 2];
                for i in 0..6u32 {
                    on_progress(MUSIC_STAGE_DECODING_AUDIO, i + 1, 6);
                    on_pcm_f32(&pcm);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Ok(None)
            }
        }
        let handle = Arc::new(
            MusicStreamHandle::spawn(
                Arc::new(SlowChunkRunner),
                MusicRequestParams::self_check(),
                CancelToken::new(),
                None,
                None,
            )
            .unwrap(),
        );
        let done = Arc::new(AtomicBool::new(false));
        let poll_handle = Arc::clone(&handle);
        let poll_done = Arc::clone(&done);
        let poller = std::thread::spawn(move || {
            let mut max_emitted = 0u64;
            while !poll_done.load(std::sync::atomic::Ordering::Acquire) {
                let p = poll_handle.progress();
                assert!(p.emitted_samples >= max_emitted);
                max_emitted = p.emitted_samples;
                std::thread::yield_now();
            }
            max_emitted
        });
        let mut total_bytes = 0usize;
        let mut buf = [0u8; 32];
        while let Some(meta) = handle.read_pcm_into(&mut buf).unwrap() {
            total_bytes += meta.bytes_written as usize;
        }
        done.store(true, std::sync::atomic::Ordering::Release);
        let _ = poller.join().unwrap();
        let final_prog = handle.progress();
        assert_eq!(total_bytes, 6 * 8 * MUSIC_FRAME_BYTES);
        assert_eq!(final_prog.stage, MUSIC_STAGE_DONE);
        assert_eq!(final_prog.emitted_samples, (6 * 8 * 2) as u64);
    }

    #[test]
    fn rolling_latent_anchor_reuses_same_session_isolates_switch_self_check_and_unload() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_tts = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };
        let prev_music = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };

        let anchor_arc = Arc::new(Mutex::new(RollingAnchorStore::default()));
        let model = Arc::new(DummyMusicModel { healthy: AtomicBool::new(true) });
        let protected = runtime()
            .register_protected(Arc::clone(&model) as Arc<dyn LoadedModel>)
            .unwrap();
        let handle_id = protected.handle();
        let tail_latents = vec![0.25f32; 4 * ROLLING_LATENT_DIM];
        let runner = Arc::new(FakeMusicRunner {
            chunks: 1,
            chunk_frames: 4,
            wait_cancel: false,
            seen_caption: Mutex::new(String::new()),
            seen_ref: Mutex::new(None),
            emit_tail: Some(RollingLatentTail {
                latents: tail_latents.clone(),
                frames: 4,
            }),
        });
        {
            let mut slot = DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner());
            *slot = Some(DefaultMusicBinding {
                protected,
                model: Arc::clone(&model) as Arc<dyn LoadedModel>,
                runner: Arc::clone(&runner) as Arc<dyn MusicRunner>,
                rolling_anchor: Arc::clone(&anchor_arc),
                thermal: runtime().thermal().clone(),
                source: ModelSourceKey::Path("ace_rolling.qtts".into()),
            });
        }

        let drain = |handle: MusicStreamHandle| {
            let mut buf = [0u8; 64];
            while handle.read_pcm_into(&mut buf).unwrap().is_some() {}
        };

        // 1. Segment 1 with rolling_session_id = "s1", continue_rolling = false: no input ref, saves tail.
        let p1 = parse_music_request_json(
            r#"{"caption":"lofi","duration_secs":10.0,"continue_rolling":false,"rolling_session_id":"s1"}"#,
        )
        .unwrap();
        drain(crate::open_music_stream(p1, CancelToken::new()).unwrap());
        assert!(runner.seen_ref.lock().unwrap().is_none());
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| (a.session_id.as_str(), a.frames)),
            Some(("s1", 4))
        );

        // 2. Segment 2 with same session_id = "s1" & continue_rolling = true: receives tail.
        let p2 = parse_music_request_json(
            r#"{"caption":"lofi","duration_secs":10.0,"continue_rolling":true,"rolling_session_id":"s1"}"#,
        )
        .unwrap();
        drain(crate::open_music_stream(p2, CancelToken::new()).unwrap());
        assert_eq!(runner.seen_ref.lock().unwrap().as_deref(), Some(tail_latents.as_slice()));

        // 3. Self-check never reads nor mutates RollingLatentAnchor.
        drain(crate::open_music_self_check(CancelToken::new()).unwrap());
        assert!(runner.seen_ref.lock().unwrap().is_none());
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| a.session_id.as_str()),
            Some("s1")
        );

        // 4. Switching rolling_session_id to "s2" with continue_rolling=true does NOT reuse "s1".
        let p3 = parse_music_request_json(
            r#"{"caption":"jazz","duration_secs":10.0,"continue_rolling":true,"rolling_session_id":"s2"}"#,
        )
        .unwrap();
        drain(crate::open_music_stream(p3, CancelToken::new()).unwrap());
        assert!(runner.seen_ref.lock().unwrap().is_none());
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| a.session_id.as_str()),
            Some("s2")
        );

        // 5. continue_rolling=false and empty session_id clears anchor immediately.
        let p4 = parse_music_request_json(r#"{"caption":"folk","duration_secs":10.0}"#).unwrap();
        drain(crate::open_music_stream(p4, CancelToken::new()).unwrap());
        assert!(runner.seen_ref.lock().unwrap().is_none());
        assert!(anchor_arc.lock().unwrap().committed_ref().is_none());

        // 6. P1-4: Cancelled non-rolling request must NOT clear existing anchor, and
        //    cancelled/dropped rolling request before reading EOF must NOT overwrite anchor.
        let p_seed = parse_music_request_json(
            r#"{"caption":"ambient","duration_secs":10.0,"rolling_session_id":"s3"}"#,
        )
        .unwrap();
        drain(crate::open_music_stream(p_seed, CancelToken::new()).unwrap());
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| a.session_id.as_str()),
            Some("s3")
        );

        let cancel_clear = CancelToken::new();
        cancel_clear.cancel();
        let p_cancel_clear = parse_music_request_json(
            r#"{"caption":"folk","duration_secs":10.0}"#,
        )
        .unwrap();
        let h_cc = crate::open_music_stream(p_cancel_clear, cancel_clear).unwrap();
        let mut tmp_buf = [0u8; 16];
        assert_eq!(h_cc.read_pcm_into(&mut tmp_buf).unwrap_err(), TtsError::Cancelled);
        drop(h_cc);
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| a.session_id.as_str()),
            Some("s3")
        );

        // Early drop before consuming EOF must preserve "s3".
        let p_drop = parse_music_request_json(
            r#"{"caption":"synth","duration_secs":10.0,"rolling_session_id":"s4"}"#,
        )
        .unwrap();
        let h_drop = crate::open_music_stream(p_drop, CancelToken::new()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        drop(h_drop);
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| a.session_id.as_str()),
            Some("s3")
        );

        // 7. Unload clears anchor cleanly.
        unload_model(handle_id).unwrap();
        assert!(anchor_arc.lock().unwrap().committed_ref().is_none());
        assert!(!anchor_arc.lock().unwrap().has_any_pending());

        if let Some(binding) = prev_music {
            *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
        if let Some(binding) = prev_tts {
            *DEFAULT_TTS_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
    }

    #[test]
    fn rolling_tail_clamps_to_128_and_half_window_and_rejects_non_finite() {
        let mut big = vec![0.0f32; 200 * ROLLING_LATENT_DIM];
        for f in 0..200 {
            big[f * ROLLING_LATENT_DIM] = f as f32;
        }
        let tail = RollingLatentTail::from_full_latents(&big, 200, Some(768)).unwrap();
        assert_eq!(tail.frames, ROLLING_REF_FRAMES);
        assert_eq!(tail.latents[0], (200 - 128) as f32);

        let half_capped = RollingLatentTail::from_full_latents(&big, 200, Some(80)).unwrap();
        assert_eq!(half_capped.frames, 40);
        assert_eq!(half_capped.latents[0], 160.0);

        big[199 * ROLLING_LATENT_DIM] = f32::NAN;
        assert!(RollingLatentTail::from_full_latents(&big, 200, Some(768)).is_none());
    }

    #[test]
    fn ace_runner_adapter_clamps_ref_frames_and_returns_tail() {
        struct RefCaptureAce {
            seen_ref_len: Mutex<Option<usize>>,
        }
        impl voice_ace::AceMusicRunner for RefCaptureAce {
            fn window_frames(&self) -> Option<usize> {
                Some(72)
            }
            fn generate_streaming(
                &self,
                req: &voice_ace::MusicRequest,
                _cancel: &CancelToken,
                _on_progress: &mut dyn FnMut(voice_ace::MusicProgress),
                _on_pcm_chunk: &mut dyn FnMut(&[f32]),
            ) -> Result<voice_ace::GeneratedSongInfo, TtsError> {
                *self.seen_ref_len.lock().unwrap() =
                    req.initial_reference_latents.as_ref().map(|v| v.len());
                Ok(voice_ace::GeneratedSongInfo {
                    sample_rate: MUSIC_SAMPLE_RATE,
                    channels: 2,
                    frames: 80,
                    total_samples: 0,
                    music_tokens: vec![],
                    latents: vec![0.5f32; 80 * ROLLING_LATENT_DIM],
                    timings: voice_ace::StageTimings::default(),
                    resolved_language: "en".into(),
                })
            }
        }
        let ace = Arc::new(RefCaptureAce {
            seen_ref_len: Mutex::new(None),
        });
        let adapter = AceRunnerAdapter(Arc::clone(&ace) as Arc<dyn voice_ace::AceMusicRunner>);
        let params = parse_music_request_json(
            r#"{"caption":"lofi","duration_secs":10.0,"continue_rolling":true,"rolling_session_id":"s1"}"#,
        )
        .unwrap();

        // Reference > ROLLING_REF_FRAMES (129) is dropped safely at adapter boundary.
        let huge_ref = vec![0.1f32; (ROLLING_REF_FRAMES + 1) * ROLLING_LATENT_DIM];
        let tail = adapter
            .run_streaming(&params, Some(&huge_ref), &CancelToken::new(), &mut |_, _, _| {}, &mut |_| {})
            .unwrap()
            .unwrap();
        assert!(ace.seen_ref_len.lock().unwrap().is_none());
        // Captured tail clamped to window_frames / 2 = 36.
        assert_eq!(tail.frames, 36);

        // Valid finite reference within ROLLING_REF_FRAMES is forwarded to pipeline
        // (pipeline clamps against actual post-LM token count and window_frames).
        let ok_ref = vec![0.2f32; 36 * ROLLING_LATENT_DIM];
        adapter
            .run_streaming(&params, Some(&ok_ref), &CancelToken::new(), &mut |_, _, _| {}, &mut |_| {})
            .unwrap();
        assert_eq!(*ace.seen_ref_len.lock().unwrap(), Some(36 * ROLLING_LATENT_DIM));

        // 60-frame reference on short duration (2.0s) is forwarded to pipeline for post-LM clamping.
        let short_params = parse_music_request_json(
            r#"{"caption":"lofi","duration_secs":2.0,"continue_rolling":true,"rolling_session_id":"s1"}"#,
        )
        .unwrap();
        let ref_60 = vec![0.2f32; 60 * ROLLING_LATENT_DIM];
        adapter
            .run_streaming(&short_params, Some(&ref_60), &CancelToken::new(), &mut |_, _, _| {}, &mut |_| {})
            .unwrap();
        assert_eq!(*ace.seen_ref_len.lock().unwrap(), Some(60 * ROLLING_LATENT_DIM));

        // Non-finite reference is dropped cleanly.
        let mut nan_ref = vec![0.2f32; 16 * ROLLING_LATENT_DIM];
        nan_ref[3] = f32::NAN;
        adapter
            .run_streaming(&params, Some(&nan_ref), &CancelToken::new(), &mut |_, _, _| {}, &mut |_| {})
            .unwrap();
        assert!(ace.seen_ref_len.lock().unwrap().is_none());
    }

    #[test]
    fn open_music_stream_when_uninitialized_does_not_deadlock() {
        let _serial = TEST_GLOBAL_SERVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_music = {
            let _init = INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()).take()
        };
        let err = crate::open_music_stream(MusicRequestParams::self_check(), CancelToken::new()).err().unwrap();
        assert!(matches!(err, TtsError::NotInitialized | TtsError::InvalidModel(_)));
        if let Some(binding) = prev_music {
            *DEFAULT_MUSIC_SLOT.write().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        }
    }

    struct WaitGate {
        open: Mutex<bool>,
        cv: Condvar,
    }
    impl WaitGate {
        fn new() -> Self {
            Self { open: Mutex::new(false), cv: Condvar::new() }
        }
        fn open(&self) {
            *self.open.lock().unwrap_or_else(|e| e.into_inner()) = true;
            self.cv.notify_all();
        }
        fn wait_timeout(&self, dur: Duration) -> bool {
            let deadline = std::time::Instant::now() + dur;
            let mut g = self.open.lock().unwrap_or_else(|e| e.into_inner());
            while !*g {
                let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                    return false;
                };
                let (n, _) = self.cv.wait_timeout(g, rem).unwrap_or_else(|e| e.into_inner());
                g = n;
            }
            true
        }
    }

    #[test]
    fn bellbird_music_progress_layout_and_npu_released_flag() {
        assert_eq!(std::mem::size_of::<BellbirdMusicProgress>(), 24);
        assert_eq!(std::mem::align_of::<BellbirdMusicProgress>(), 8);
        assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, stage), 0);
        assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, flags), 1);
        assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, current), 4);
        assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, total), 8);
        assert_eq!(std::mem::offset_of!(BellbirdMusicProgress, emitted_samples), 16);

        let gate = Arc::new(WaitGate::new());
        struct HookRunner {
            gate: Arc<WaitGate>,
        }
        impl MusicRunner for HookRunner {
            fn run_streaming(
                &self,
                _: &MusicRequestParams,
                _: Option<&[f32]>,
                _: &CancelToken,
                _: &mut dyn FnMut(u8, u32, u32),
                _: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                unreachable!()
            }
            fn run_streaming_with_hooks(
                &self,
                _: &MusicRequestParams,
                _: Option<&[f32]>,
                _: &CancelToken,
                on_progress: &mut dyn FnMut(u8, u32, u32),
                on_pcm_f32: &mut dyn FnMut(&[f32]),
                on_npu_released: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                on_progress(MUSIC_STAGE_RENDERING_FLOW, 2, 2);
                let lat = vec![0.25f32; 4 * ROLLING_LATENT_DIM];
                on_npu_released(&lat);
                assert!(self.gate.wait_timeout(Duration::from_secs(5)));
                on_pcm_f32(&[0.1, -0.1, 0.2, -0.2]);
                Ok(None)
            }
        }
        let handle = MusicStreamHandle::spawn(
            Arc::new(HookRunner { gate: Arc::clone(&gate) }),
            MusicRequestParams::self_check(),
            CancelToken::new(),
            None,
            None,
        )
        .unwrap();

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while handle.progress().flags & MUSIC_FLAG_NPU_RELEASED == 0 {
            assert!(std::time::Instant::now() < deadline, "flag not set in time");
            std::thread::yield_now();
        }
        assert_eq!(handle.progress().stage, MUSIC_STAGE_RENDERING_FLOW);
        assert_eq!(handle.progress().flags, MUSIC_FLAG_NPU_RELEASED);
        gate.open();

        let mut buf = [0u8; 32];
        while handle.read_pcm_into(&mut buf).unwrap().is_some() {}
        let done = handle.progress();
        assert_eq!(done.stage, MUSIC_STAGE_DONE);
        assert_eq!(done.flags, MUSIC_FLAG_NPU_RELEASED);
    }

    #[test]
    fn speculative_rolling_anchor_ordering_transitive_rollback_and_late_eof_isolation() {
        let mk_lat = |val: f32| vec![val; 4 * ROLLING_LATENT_DIM];
        let anchor_arc = Arc::new(Mutex::new(RollingAnchorStore::default()));

        struct ScriptedRunner {
            tag: f32,
            seen_ref: Arc<Mutex<Option<Vec<f32>>>>,
            after_release: Option<Arc<WaitGate>>,
            fail_gpu: bool,
        }
        impl MusicRunner for ScriptedRunner {
            fn run_streaming(
                &self,
                _: &MusicRequestParams,
                _: Option<&[f32]>,
                _: &CancelToken,
                _: &mut dyn FnMut(u8, u32, u32),
                _: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                unreachable!()
            }
            fn run_streaming_with_hooks(
                &self,
                _: &MusicRequestParams,
                initial_reference: Option<&[f32]>,
                cancel: &CancelToken,
                _: &mut dyn FnMut(u8, u32, u32),
                on_pcm_f32: &mut dyn FnMut(&[f32]),
                on_npu_released: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                *self.seen_ref.lock().unwrap() = initial_reference.map(|r| r.to_vec());
                let lat = vec![self.tag; 4 * ROLLING_LATENT_DIM];
                on_npu_released(&lat);
                if let Some(g) = &self.after_release {
                    assert!(g.wait_timeout(Duration::from_secs(5)));
                }
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                if self.fail_gpu {
                    return Err(TtsError::Internal("gpu tail failed".into()));
                }
                on_pcm_f32(&[0.1, -0.1]);
                Ok(Some(RollingLatentTail { latents: lat, frames: 4 }))
            }
        }

        let drain = |h: &MusicStreamHandle| {
            let mut buf = [0u8; 32];
            while h.read_pcm_into(&mut buf).unwrap().is_some() {}
        };
        let wait_npu_released = |h: &MusicStreamHandle| {
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while h.progress().flags & MUSIC_FLAG_NPU_RELEASED == 0 {
                assert!(std::time::Instant::now() < deadline, "timed out waiting for NPU_RELEASED");
                std::thread::yield_now();
            }
        };
        let p_roll = |cont: bool, sid: &str| {
            parse_music_request_json(&format!(
                r#"{{"caption":"rolling","duration_secs":10.0,"continue_rolling":{cont},"rolling_session_id":"{sid}"}}"#
            ))
            .unwrap()
        };
        let p_clear = || parse_music_request_json(r#"{"caption":"nonroll","duration_secs":10.0}"#).unwrap();

        // Seed stream 0 -> committed = (s1, 0.0)
        let h0 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 0.0, seen_ref: Arc::new(Mutex::new(None)), after_release: None, fail_gpu: false }),
            p_roll(false, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        drain(&h0);
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(0.0));

        // --- Case 1: Child B finishes EOF BEFORE parent A. While A is pending, committed stays 0.0.
        //             When A later finishes EOF, store promotes A then B -> final committed is B (2.0), never regresses to A! ---
        let g_a = Arc::new(WaitGate::new());
        let h_a = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 1.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&g_a)), fail_gpu: false }),
            p_roll(true, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h_a);
        let seen_b = Arc::new(Mutex::new(None));
        let h_b = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 2.0, seen_ref: Arc::clone(&seen_b), after_release: None, fail_gpu: false }),
            p_roll(true, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h_b);
        assert_eq!(seen_b.lock().unwrap().as_deref(), Some(mk_lat(1.0).as_slice()));

        // B consumes EOF first -> stays ReadyToCommit waiting on A!
        drain(&h_b);
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(0.0));

        // Now A completes EOF -> promotes A (1.0) then B (2.0)!
        g_a.open();
        drain(&h_a);
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(2.0));
        assert!(!anchor_arc.lock().unwrap().has_any_pending());

        // --- Case 2: Child B' finishes EOF BEFORE parent A'; then A' FAILS -> committed stays 2.0 (zero pollution). ---
        let g_a2 = Arc::new(WaitGate::new());
        let h_a2 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 3.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&g_a2)), fail_gpu: true }),
            p_roll(true, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h_a2);
        let h_b2 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 4.0, seen_ref: Arc::new(Mutex::new(None)), after_release: None, fail_gpu: false }),
            p_roll(true, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        drain(&h_b2);
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(2.0));

        g_a2.open();
        let mut buf = [0u8; 32];
        let err_a2 = h_a2.read_pcm_into(&mut buf).unwrap_err();
        assert!(matches!(err_a2, TtsError::Internal(m) if m.contains("gpu tail failed")));
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(2.0));
        assert!(!anchor_arc.lock().unwrap().has_any_pending());

        // --- Case 3: 3-generation chain A3 -> B3 -> C3 all publish Pending. Rollback A3 ->
        //             C3 consuming EOF is blocked transitively and does NOT pollute committed! ---
        let g_a3 = Arc::new(WaitGate::new());
        let g_b3 = Arc::new(WaitGate::new());
        let g_c3 = Arc::new(WaitGate::new());
        let h_a3 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 5.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&g_a3)), fail_gpu: true }),
            p_roll(true, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h_a3);
        let seen_b3 = Arc::new(Mutex::new(None));
        let h_b3 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 6.0, seen_ref: Arc::clone(&seen_b3), after_release: Some(Arc::clone(&g_b3)), fail_gpu: false }),
            p_roll(true, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h_b3);
        let seen_c3 = Arc::new(Mutex::new(None));
        let h_c3 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 7.0, seen_ref: Arc::clone(&seen_c3), after_release: Some(Arc::clone(&g_c3)), fail_gpu: false }),
            p_roll(true, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h_c3);
        assert_eq!(seen_b3.lock().unwrap().as_deref(), Some(mk_lat(5.0).as_slice()));
        assert_eq!(seen_c3.lock().unwrap().as_deref(), Some(mk_lat(6.0).as_slice()));

        g_a3.open();
        assert!(matches!(h_a3.read_pcm_into(&mut buf).unwrap_err(), TtsError::Internal(_)));
        g_b3.open();
        g_c3.open();
        drain(&h_b3);
        drain(&h_c3);
        assert_eq!(anchor_arc.lock().unwrap().committed_ref().unwrap().latents, mk_lat(2.0));
        assert!(!anchor_arc.lock().unwrap().has_any_pending());

        // --- Case 4: Old non-rolling stream AND old channel late EOF never clear or overwrite new channel! ---
        let g_old_nr = Arc::new(WaitGate::new());
        let h_old_nr = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 8.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&g_old_nr)), fail_gpu: false }),
            p_clear(),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h_old_nr);

        let g_old_s1 = Arc::new(WaitGate::new());
        let h_old_s1 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 9.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&g_old_s1)), fail_gpu: false }),
            p_roll(false, "s1"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h_old_s1);

        let h_new_s2 = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 10.0, seen_ref: Arc::new(Mutex::new(None)), after_release: None, fail_gpu: false }),
            p_roll(false, "s2"),
            CancelToken::new(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        drain(&h_new_s2);
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| (a.session_id.as_str(), a.latents[0])),
            Some(("s2", 10.0))
        );

        // Late EOF from older non-rolling AND older s1 must NOT clear or overwrite s2!
        g_old_nr.open();
        drain(&h_old_nr);
        g_old_s1.open();
        drain(&h_old_s1);
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| (a.session_id.as_str(), a.latents[0])),
            Some(("s2", 10.0))
        );

        // --- Case 5: Worker cancel after pending publication rolls back pending without disturbing committed. ---
        let cancel_c = CancelToken::new();
        let g_c = Arc::new(WaitGate::new());
        let h_c = MusicStreamHandle::spawn(
            Arc::new(ScriptedRunner { tag: 11.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&g_c)), fail_gpu: false }),
            p_roll(true, "s2"),
            cancel_c.clone(),
            Some(Arc::clone(&anchor_arc)),
            None,
        )
        .unwrap();
        wait_npu_released(&h_c);
        assert_eq!(anchor_arc.lock().unwrap().latest_pending_ref().unwrap().latents, mk_lat(11.0));
        cancel_c.cancel();
        g_c.open();
        assert_eq!(h_c.read_pcm_into(&mut buf).unwrap_err(), TtsError::Cancelled);
        assert!(!anchor_arc.lock().unwrap().has_any_pending());
        assert_eq!(
            anchor_arc.lock().unwrap().committed_ref().map(|a| (a.session_id.as_str(), a.latents[0])),
            Some(("s2", 10.0))
        );
    }

    #[test]
    fn queue_does_not_deadlock_before_npu_release_and_cancels_promptly_when_full() {
        // 1. Multi-window Stream A emits > MUSIC_CHANNEL_DEPTH (16) chunks while holding NPU;
        //    reader does NOT read Stream A until Stream B acquires NPU and finishes.
        let npu_busy = Arc::new(Mutex::new(false));
        let b_done = Arc::new(WaitGate::new());

        struct BurstRunner {
            chunks: usize,
            release_after_burst: bool,
            npu_busy: Arc<Mutex<bool>>,
            signal_done: Option<Arc<WaitGate>>,
            hold_after_release: Option<Arc<WaitGate>>,
        }
        impl MusicRunner for BurstRunner {
            fn run_streaming(
                &self,
                _: &MusicRequestParams,
                _: Option<&[f32]>,
                _: &CancelToken,
                _: &mut dyn FnMut(u8, u32, u32),
                _: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                unreachable!()
            }
            fn run_streaming_with_hooks(
                &self,
                _: &MusicRequestParams,
                _: Option<&[f32]>,
                cancel: &CancelToken,
                _: &mut dyn FnMut(u8, u32, u32),
                on_pcm_f32: &mut dyn FnMut(&[f32]),
                on_npu_released: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                let pcm = vec![0.1f32; 8 * 2];
                if self.release_after_burst {
                    // Stream A: emit >8 chunks before releasing NPU (must NOT block!).
                    *self.npu_busy.lock().unwrap() = true;
                    for _ in 0..self.chunks {
                        on_pcm_f32(&pcm);
                    }
                    on_npu_released(&vec![0.1f32; 4 * ROLLING_LATENT_DIM]);
                    *self.npu_busy.lock().unwrap() = false;
                    if let Some(g) = &self.hold_after_release {
                        assert!(g.wait_timeout(Duration::from_secs(5)));
                    }
                    for _ in 0..self.chunks {
                        if cancel.is_cancelled() {
                            return Err(TtsError::Cancelled);
                        }
                        on_pcm_f32(&pcm);
                    }
                    Ok(None)
                } else {
                    // Stream B: wait briefly for Stream A to release NPU, emit, signal done.
                    let deadline = std::time::Instant::now() + Duration::from_secs(5);
                    while *self.npu_busy.lock().unwrap() {
                        assert!(std::time::Instant::now() < deadline);
                        std::thread::yield_now();
                    }
                    on_npu_released(&vec![0.2f32; 4 * ROLLING_LATENT_DIM]);
                    on_pcm_f32(&pcm);
                    if let Some(s) = &self.signal_done {
                        s.open();
                    }
                    Ok(None)
                }
            }
        }

        let ha = MusicStreamHandle::spawn(
            Arc::new(BurstRunner {
                chunks: MUSIC_CHANNEL_DEPTH * 2,
                release_after_burst: true,
                npu_busy: Arc::clone(&npu_busy),
                signal_done: None,
                hold_after_release: Some(Arc::clone(&b_done)),
            }),
            MusicRequestParams::self_check(),
            CancelToken::new(),
            None,
            None,
        )
        .unwrap();

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while ha.progress().flags & MUSIC_FLAG_NPU_RELEASED == 0 {
            assert!(std::time::Instant::now() < deadline, "Stream A deadlocked before releasing NPU");
            std::thread::yield_now();
        }

        let hb = MusicStreamHandle::spawn(
            Arc::new(BurstRunner {
                chunks: 1,
                release_after_burst: false,
                npu_busy,
                signal_done: Some(Arc::clone(&b_done)),
                hold_after_release: None,
            }),
            MusicRequestParams::self_check(),
            CancelToken::new(),
            None,
            None,
        )
        .unwrap();

        let mut buf = [0u8; 64];
        while hb.read_pcm_into(&mut buf).unwrap().is_some() {}
        assert!(b_done.wait_timeout(Duration::from_secs(5)));
        while ha.read_pcm_into(&mut buf).unwrap().is_some() {}

        // 2. Full-queue cancel during GPU drain exits in < 100 ms.
        let cancel_drain = CancelToken::new();
        let hd = MusicStreamHandle::spawn(
            Arc::new(BurstRunner {
                chunks: 64,
                release_after_burst: true,
                npu_busy: Arc::new(Mutex::new(false)),
                signal_done: None,
                hold_after_release: None,
            }),
            MusicRequestParams::self_check(),
            cancel_drain.clone(),
            None,
            None,
        )
        .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while hd.progress().flags & MUSIC_FLAG_NPU_RELEASED == 0 {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(15));
        let t0 = std::time::Instant::now();
        cancel_drain.cancel();
        let err = hd.read_pcm_into(&mut buf).unwrap_err();
        drop(hd);
        assert_eq!(err, TtsError::Cancelled);
        assert!(t0.elapsed() < Duration::from_millis(100), "cancel+join took {:?}", t0.elapsed());
    }

    #[test]
    fn dropped_completed_nodes_preserve_boundaries_and_gc_stays_bounded() {
        let mk_lat = |val: f32| vec![val; 4 * ROLLING_LATENT_DIM];

        struct SimpleRefRunner {
            tag: f32,
            seen_ref: Arc<Mutex<Option<Vec<f32>>>>,
            after_release: Option<Arc<WaitGate>>,
        }
        impl MusicRunner for SimpleRefRunner {
            fn run_streaming(
                &self,
                _: &MusicRequestParams,
                _: Option<&[f32]>,
                _: &CancelToken,
                _: &mut dyn FnMut(u8, u32, u32),
                _: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                unreachable!()
            }
            fn run_streaming_with_hooks(
                &self,
                _: &MusicRequestParams,
                initial_reference: Option<&[f32]>,
                cancel: &CancelToken,
                _: &mut dyn FnMut(u8, u32, u32),
                on_pcm_f32: &mut dyn FnMut(&[f32]),
                on_npu_released: &mut dyn FnMut(&[f32]),
            ) -> Result<Option<RollingLatentTail>, TtsError> {
                *self.seen_ref.lock().unwrap() = initial_reference.map(|r| r.to_vec());
                let lat = vec![self.tag; 4 * ROLLING_LATENT_DIM];
                on_npu_released(&lat);
                if let Some(g) = &self.after_release {
                    assert!(g.wait_timeout(Duration::from_secs(5)));
                }
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                on_pcm_f32(&[0.1, -0.1]);
                Ok(Some(RollingLatentTail { latents: lat, frames: 4 }))
            }
        }
        let drain_and_drop = |h: MusicStreamHandle| {
            let mut buf = [0u8; 32];
            while h.read_pcm_into(&mut buf).unwrap().is_some() {}
            drop(h); // unconditionally cancels token after clean EOF
        };
        let wait_rel = |h: &MusicStreamHandle| {
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while h.progress().flags & MUSIC_FLAG_NPU_RELEASED == 0 {
                assert!(std::time::Instant::now() < deadline, "timed out waiting for NPU_RELEASED");
                std::thread::yield_now();
            }
        };
        let p_roll = |cont: bool, sid: &str| {
            parse_music_request_json(&format!(
                r#"{{"caption":"rolling","duration_secs":10.0,"continue_rolling":{cont},"rolling_session_id":"{sid}"}}"#
            ))
            .unwrap()
        };
        let p_clear = || parse_music_request_json(r#"{"caption":"clear","duration_secs":10.0}"#).unwrap();

        // 1. Channel switch: A(s1) pending -> B(s2) EOF & Drop -> C(s2) MUST read B (not blocked by A).
        {
            let store = Arc::new(Mutex::new(RollingAnchorStore::default()));
            let ga = Arc::new(WaitGate::new());
            let ha = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 1.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&ga)) }),
                p_roll(false, "s1"),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            wait_rel(&ha);
            let hb = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 2.0, seen_ref: Arc::new(Mutex::new(None)), after_release: None }),
                p_roll(false, "s2"),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            drain_and_drop(hb);

            let seen_c = Arc::new(Mutex::new(None));
            let hc = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 3.0, seen_ref: Arc::clone(&seen_c), after_release: None }),
                p_roll(true, "s2"),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            drain_and_drop(hc);
            assert_eq!(seen_c.lock().unwrap().as_deref(), Some(mk_lat(2.0).as_slice()));
            ga.open();
            drain_and_drop(ha);
        }

        // 2. Non-rolling clear: A(s1) pending -> B clear & Drop -> C(s1) MUST see None (not re-read A).
        {
            let store = Arc::new(Mutex::new(RollingAnchorStore::default()));
            let ga = Arc::new(WaitGate::new());
            let ha = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 1.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&ga)) }),
                p_roll(false, "s1"),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            wait_rel(&ha);
            let hb = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 2.0, seen_ref: Arc::new(Mutex::new(None)), after_release: None }),
                p_clear(),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            drain_and_drop(hb);

            let seen_c = Arc::new(Mutex::new(None));
            let hc = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 3.0, seen_ref: Arc::clone(&seen_c), after_release: None }),
                p_roll(true, "s1"),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            drain_and_drop(hc);
            assert!(seen_c.lock().unwrap().is_none(), "C must not cross Cleared boundary to re-read A");
            ga.open();
            drain_and_drop(ha);
        }

        // 3. Child completes first: A(s1) pending -> B(s1) EOF & Drop -> C(s1) MUST read B (not skip back to A).
        {
            let store = Arc::new(Mutex::new(RollingAnchorStore::default()));
            let ga = Arc::new(WaitGate::new());
            let ha = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 1.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&ga)) }),
                p_roll(false, "s1"),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            wait_rel(&ha);
            let hb = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 2.0, seen_ref: Arc::new(Mutex::new(None)), after_release: None }),
                p_roll(true, "s1"),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            drain_and_drop(hb);

            let seen_c = Arc::new(Mutex::new(None));
            let hc = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 3.0, seen_ref: Arc::clone(&seen_c), after_release: None }),
                p_roll(true, "s1"),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            drain_and_drop(hc);
            assert_eq!(seen_c.lock().unwrap().as_deref(), Some(mk_lat(2.0).as_slice()));
            ga.open();
            drain_and_drop(ha);
            assert_eq!(store.lock().unwrap().committed_ref().unwrap().latents, mk_lat(3.0));
        }

        // 4. P2-1: Ancestor A cancelled (not yet rolled back) while B(dep=A) is Pending ->
        //          C must NOT read B's derived anchor.
        {
            let mut store = RollingAnchorStore::default();
            let ca = CancelToken::new();
            let cb = CancelToken::new();
            let cc = CancelToken::new();
            let sa = store.register_stream(Some("s1".into()), ca.clone(), AnchorNodeKind::RollingSet);
            store.publish_pending(sa, RollingLatentAnchor { session_id: "s1".into(), latents: mk_lat(1.0), frames: 4 });
            let sb = store.register_stream(Some("s1".into()), cb, AnchorNodeKind::RollingSet);
            assert_eq!(store.resolve_reference(sb).as_deref(), Some(mk_lat(1.0).as_slice()));
            store.publish_pending(sb, RollingLatentAnchor { session_id: "s1".into(), latents: mk_lat(2.0), frames: 4 });

            // Cancel A without calling rollback(sa) yet.
            ca.cancel();
            let sc = store.register_stream(Some("s1".into()), cc, AnchorNodeKind::RollingSet);
            assert!(store.resolve_reference(sc).is_none(), "descendant of cancelled pending ancestor must be ignored");
        }

        // 5. P2-4: 50 consecutive overlapping rolling segments keep store.node_count() <= 4.
        {
            let mut store = RollingAnchorStore::default();
            let mut prev: Option<(u64, f32)> = None;
            for i in 1..=50u32 {
                let seq = store.register_stream(Some("s1".into()), CancelToken::new(), AnchorNodeKind::RollingSet);
                let seen = store.resolve_reference(seq);
                if let Some((_, ptag)) = prev {
                    assert_eq!(seen.as_deref(), Some(mk_lat(ptag).as_slice()));
                } else {
                    assert!(seen.is_none());
                }
                let anchor = RollingLatentAnchor { session_id: "s1".into(), latents: mk_lat(i as f32), frames: 4 };
                store.publish_pending(seq, anchor.clone());
                if let Some((pseq, _)) = prev {
                    store.commit_eof(pseq, None, &CancelToken::new()).unwrap();
                }
                prev = Some((seq, i as f32));
                assert!(store.node_count() <= 4, "step {i}: node_count={} exceeded 4", store.node_count());
            }
            if let Some((last_seq, last_tag)) = prev {
                store.commit_eof(last_seq, None, &CancelToken::new()).unwrap();
                assert_eq!(store.committed_ref().unwrap().latents, mk_lat(last_tag));
                assert!(store.node_count() <= 4);
            }
        }

        // 6. PendingClear barrier: A(s1) pending -> B non-rolling releases NPU (PendingClear, not EOF yet)
        //    -> C(s1) must get None; after B is cancelled, C2(s1) can read still-valid A(s1).
        {
            let store = Arc::new(Mutex::new(RollingAnchorStore::default()));
            let ga = Arc::new(WaitGate::new());
            let gb = Arc::new(WaitGate::new());
            let cancel_b = CancelToken::new();

            let ha = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 1.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&ga)) }),
                p_roll(false, "s1"),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            wait_rel(&ha);

            let hb = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 2.0, seen_ref: Arc::new(Mutex::new(None)), after_release: Some(Arc::clone(&gb)) }),
                p_clear(),
                cancel_b.clone(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            wait_rel(&hb);

            let seen_c = Arc::new(Mutex::new(None));
            let hc = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 3.0, seen_ref: Arc::clone(&seen_c), after_release: None }),
                p_roll(true, "s1"),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            wait_rel(&hc);
            assert!(seen_c.lock().unwrap().is_none(), "C must not cross active PendingClear barrier to read A");
            // Drop C without consuming EOF so it does not place a newer ReadyToCommit(3.0) ahead of A.
            drop(hc);

            // Cancel B while still in PendingClear -> C2 can read still-valid A again.
            cancel_b.cancel();
            let seen_c2 = Arc::new(Mutex::new(None));
            let hc2 = MusicStreamHandle::spawn(
                Arc::new(SimpleRefRunner { tag: 4.0, seen_ref: Arc::clone(&seen_c2), after_release: None }),
                p_roll(true, "s1"),
                CancelToken::new(),
                Some(Arc::clone(&store)),
                None,
            )
            .unwrap();
            drain_and_drop(hc2);
            assert_eq!(seen_c2.lock().unwrap().as_deref(), Some(mk_lat(1.0).as_slice()));

            gb.open();
            let mut buf = [0u8; 32];
            assert_eq!(hb.read_pcm_into(&mut buf).unwrap_err(), TtsError::Cancelled);
            drop(hb);
            ga.open();
            drain_and_drop(ha);
        }

        // 7. TOCTOU race guard: commit_eof re-checks cancel while holding the store lock,
        //    rolling back PendingClear and Pending instead of committing Cleared / Committed.
        {
            let mut store = RollingAnchorStore::default();
            let c_seed = CancelToken::new();
            let s_seed = store.register_stream(Some("s1".into()), c_seed.clone(), AnchorNodeKind::RollingSet);
            let a_seed = RollingLatentAnchor { session_id: "s1".into(), latents: mk_lat(1.0), frames: 4 };
            store.publish_pending(s_seed, a_seed.clone());
            store.commit_eof(s_seed, Some(a_seed), &c_seed).unwrap();
            assert_eq!(store.committed_ref().unwrap().latents, mk_lat(1.0));

            // Cancelled PendingClear must rollback, return Cancelled, and preserve committed + last_cleared_seq.
            let c_clr = CancelToken::new();
            let s_clr = store.register_stream(None, c_clr.clone(), AnchorNodeKind::ClearOnEof);
            store.publish_pending_clear(s_clr);
            c_clr.cancel();
            assert_eq!(store.commit_eof(s_clr, None, &c_clr), Err(TtsError::Cancelled));
            assert_eq!(store.last_cleared_seq, 0);
            assert_eq!(store.committed_ref().unwrap().latents, mk_lat(1.0));

            // Cancelled Pending rolling node must rollback, return Cancelled, and preserve committed.
            let c_roll = CancelToken::new();
            let s_roll = store.register_stream(Some("s1".into()), c_roll.clone(), AnchorNodeKind::RollingSet);
            let a_roll = RollingLatentAnchor { session_id: "s1".into(), latents: mk_lat(9.0), frames: 4 };
            store.publish_pending(s_roll, a_roll.clone());
            c_roll.cancel();
            assert_eq!(store.commit_eof(s_roll, Some(a_roll), &c_roll), Err(TtsError::Cancelled));
            assert!(!store.has_any_pending());
            assert_eq!(store.committed_ref().unwrap().latents, mk_lat(1.0));
        }
    }
}
