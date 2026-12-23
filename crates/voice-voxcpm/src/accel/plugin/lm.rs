//! Stateful 3-shard W4A16 LM backbone accelerator adapter for VoxCPM2.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::{AccelRunParams, AccelSubgraphHandle, TensorIn, TensorOut};
use voice_runtime::accel::{AccelBackendHealth, CompiledSubgraph, PerfHint, PluginCompiledSubgraph};
use voice_runtime::observation::{Op, Probe};

use super::super::{LmBackboneAccel, LmBackboneSession};

/// Exclusive non-blocking utterance permit guarding stateful accelerator KV buffers.
///
/// Full-NPU LM handles own a single mutable KV buffer whose lifetime spans an entire utterance
/// (including caller-provided streaming callbacks). Failing fast on contention guarantees a slow
/// consumer or re-entrant callback can never deadlock another stream or corrupt KV state.
#[derive(Debug, Default)]
pub(in crate::accel) struct LmSessionGate {
    busy: AtomicBool,
}

pub(in crate::accel) struct LmSessionPermit<'a> {
    gate: &'a LmSessionGate,
}

impl Drop for LmSessionPermit<'_> {
    fn drop(&mut self) {
        self.gate.busy.store(false, Ordering::Release);
    }
}

impl LmSessionGate {
    pub(in crate::accel) fn try_acquire<'a>(
        &'a self,
        backend_name: &str,
        health: &AccelBackendHealth,
        cancel: &CancelToken,
    ) -> Result<LmSessionPermit<'a>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if health.is_poisoned() {
            return Err(TtsError::Internal(format!(
                "HTP LM ({backend_name}) disabled after prior backend failure"
            )));
        }
        if self
            .busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(TtsError::Internal(format!(
                "HTP LM ({backend_name}) busy with another active synthesis stream"
            )));
        }
        Ok(LmSessionPermit { gate: self })
    }
}

/// Stateful prefix-cache metadata guarding persistent HTP LM KV buffers across utterances.
#[derive(Debug, Default)]
pub(in crate::accel) struct LmPrefixCacheState {
    cached: Mutex<Option<(u64, usize)>>,
}

impl LmPrefixCacheState {
    pub(in crate::accel) fn has(
        &self,
        prefix_hash: u64,
        prefix_len: usize,
        max_seq: usize,
        poisoned: bool,
    ) -> bool {
        if prefix_len == 0 || prefix_len >= max_seq || poisoned {
            return false;
        }
        matches!(
            *self.cached.lock().unwrap_or_else(|e| e.into_inner()),
            Some((h, l)) if h == prefix_hash && l == prefix_len
        )
    }

    pub(in crate::accel) fn mark(&self, prefix_hash: u64, prefix_len: usize, max_seq: usize) {
        let mut g = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if prefix_len == 0 || prefix_len >= max_seq {
            *g = None;
        } else {
            *g = Some((prefix_hash, prefix_len));
        }
    }

    pub(in crate::accel) fn clear(&self) {
        *self.cached.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Invalidate cached prefix metadata whenever a write starts at `pos == 0` or overlaps
    /// any position inside `[0..cached_len)`, preventing KV drift on partial rewinds.
    pub(in crate::accel) fn invalidate_if_overwritten(&self, pos: usize) {
        let mut g = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if pos == 0 || matches!(*g, Some((_, cached_len)) if pos < cached_len) {
            *g = None;
        }
    }
}

/// Plugin-backed 3-shard W4A16 LM accelerator (`base_lm.p0` + `base_lm.p1` + `res_lm`).
pub struct PluginLmBackbone {
    base_p0: PluginCompiledSubgraph,
    base_p1: PluginCompiledSubgraph,
    res_lm: PluginCompiledSubgraph,
    max_seq: usize,
    health: Arc<AccelBackendHealth>,
    session_gate: LmSessionGate,
    cached_prefix: LmPrefixCacheState,
}

impl PluginLmBackbone {
    // Optional QNN v3 query. Older plugins reject the query and retain B1.
    pub(super) fn batch4_ready(&self) -> bool {
        let params = AccelRunParams::new(4, PerfHint::Balanced.to_abi());
        [&self.base_p0, &self.base_p1, &self.res_lm]
            .iter()
            .all(|shard| {
                let mut ready = [0.0];
                shard
                    .run_raw(
                        &[TensorIn::new(c"query_b4", &[0.0], 1, [1, 0, 0, 0])],
                        &mut [TensorOut::new(c"b4_ready", &mut ready, 1, [1, 0, 0, 0])],
                        &params,
                    )
                    .is_ok()
                    && ready[0] == 1.0
            })
    }

    pub const STATIC_MAX_SEQ: usize = 256;
    pub const MIN_STATIC_MAX_SEQ: usize = 64;
    pub const MAX_STATIC_MAX_SEQ: usize = 4096;
    pub const PREFILL_CHUNK: usize = 16;
    pub const HIDDEN_DIM: usize = 2048;
    pub const HEAD_DIM: usize = 128;

    pub(super) fn from_subgraphs(
        base_p0: PluginCompiledSubgraph,
        base_p1: PluginCompiledSubgraph,
        res_lm: PluginCompiledSubgraph,
        max_seq: usize,
    ) -> Self {
        let health = Arc::clone(base_p0.health());
        assert!(
            Arc::ptr_eq(&health, base_p1.health()) && Arc::ptr_eq(&health, res_lm.health()),
            "PluginLmBackbone shards must share one AccelBackendHealth instance"
        );
        let max_seq = max_seq.clamp(Self::MIN_STATIC_MAX_SEQ, Self::MAX_STATIC_MAX_SEQ);
        Self {
            base_p0,
            base_p1,
            res_lm,
            max_seq,
            health,
            session_gate: LmSessionGate::default(),
            cached_prefix: LmPrefixCacheState::default(),
        }
    }

    pub fn new(
        base_p0: AccelSubgraphHandle,
        base_p1: AccelSubgraphHandle,
        res_lm: AccelSubgraphHandle,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        Self::with_max_seq(base_p0, base_p1, res_lm, Self::STATIC_MAX_SEQ, health)
    }

    pub fn with_max_seq(
        base_p0: AccelSubgraphHandle,
        base_p1: AccelSubgraphHandle,
        res_lm: AccelSubgraphHandle,
        max_seq: usize,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        Self::from_subgraphs(
            PluginCompiledSubgraph::new("voxcpm2.base_lm.p0", base_p0, Arc::clone(&health)),
            PluginCompiledSubgraph::new("voxcpm2.base_lm.p1", base_p1, Arc::clone(&health)),
            PluginCompiledSubgraph::new("voxcpm2.res_lm", res_lm, health),
            max_seq,
        )
    }
}

struct PluginLmSession<'a> {
    parent: &'a PluginLmBackbone,
    _permit: LmSessionPermit<'a>,
}

impl LmBackboneAccel for PluginLmBackbone {
    fn backend_name(&self) -> &str {
        self.base_p0.backend_name()
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn acquire_session<'a>(
        &'a self,
        cancel: &CancelToken,
    ) -> Result<Box<dyn LmBackboneSession + 'a>, TtsError> {
        let permit = self.session_gate.try_acquire(
            self.base_p0.backend_name(),
            &self.health,
            cancel,
        )?;
        Ok(Box::new(PluginLmSession {
            parent: self,
            _permit: permit,
        }))
    }
}

// Serialize the whole operation, including validation of every shard. A partial
// device write makes the cached KV prefix unsafe to advertise on the next stream.
pub(in crate::accel) fn guarded_batch_step(
    health: &AccelBackendHealth,
    prefix: &LmPrefixCacheState,
    backend: &str,
    cancel: &CancelToken,
    step: impl FnOnce() -> Result<(), TtsError>,
) -> Result<(), TtsError> {
    health
        .execute_guarded_result("BatchLM", backend, cancel, step)
        .inspect_err(|_| prefix.clear())
}

impl LmBackboneSession for PluginLmSession<'_> {
    fn save_prefill_lane(
        &mut self,
        lane: usize,
        len: usize,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let params = AccelRunParams::new(4, PerfHint::Balanced.to_abi());
        guarded_batch_step(
            &self.parent.health,
            &self.parent.cached_prefix,
            self.parent.base_p0.backend_name(),
            cancel,
            || {
                for shard in [
                    &self.parent.base_p0,
                    &self.parent.base_p1,
                    &self.parent.res_lm,
                ] {
                    if cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    let id = [lane as f32];
                    let mut saved = [0.0];
                    shard
                        .run_raw(
                            &[TensorIn::new(c"save_lane", &id, 1, [1, 0, 0, 0])],
                            &mut [TensorOut::new(c"saved", &mut saved, 1, [1, 0, 0, 0])],
                            &params,
                        )
                        .map_err(|e| TtsError::Internal(format!("B4 snapshot: {e}")))?;
                    if saved[0] != len as f32 {
                        return Err(TtsError::Internal("B4 prefix length mismatch".into()));
                    }
                }
                Ok(())
            },
        )
    }

    fn decode_lanes(
        &mut self,
        req: &super::super::LmDecodeLanes<'_>,
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let super::super::LmDecodeLanes {
            ids,
            positions,
            x,
            rope,
            hint,
        } = *req;
        const H: usize = PluginLmBackbone::HIDDEN_DIM;
        const WIDTH: u32 = 4;
        const X: u32 = WIDTH * H as u32;
        const ROPE: u32 = WIDTH * PluginLmBackbone::HEAD_DIM as u32;
        let params = AccelRunParams::new(4, hint.to_abi());
        let mut slots = [-1f32; 4];
        let mut hidden = vec![0f32; 4 * H];
        let mut next = vec![f32::NAN; 4 * H];
        if x.len() != ids.len() * H || out.len() != x.len() {
            return Err(TtsError::InvalidArgument("invalid B4 input size".into()));
        }
        for (j, &b) in ids.iter().enumerate() {
            if b >= 4 || slots[b] >= 0. || positions[b] >= self.parent.max_seq {
                return Err(TtsError::InvalidArgument("invalid B4 position".into()));
            }
            slots[b] = positions[b] as f32;
            hidden[b * H..(b + 1) * H].copy_from_slice(&x[j * H..(j + 1) * H]);
        }
        let shards: &[&PluginCompiledSubgraph] = if rope.is_some() {
            &[&self.parent.base_p0, &self.parent.base_p1]
        } else {
            &[&self.parent.res_lm]
        };
        guarded_batch_step(
            &self.parent.health,
            &self.parent.cached_prefix,
            self.parent.base_p0.backend_name(),
            cancel,
            || {
                for shard in shards {
                    if cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    let mut inputs = vec![
                        TensorIn::new(c"x_in", &hidden, 1, [X, 0, 0, 0]),
                        TensorIn::new(c"positions", &slots, 1, [4, 0, 0, 0]),
                    ];
                    if let Some((cos, sin)) = rope {
                        inputs.push(TensorIn::new(c"cos_t", cos, 1, [ROPE, 0, 0, 0]));
                        inputs.push(TensorIn::new(c"sin_t", sin, 1, [ROPE, 0, 0, 0]));
                    }
                    next.fill(f32::NAN);
                    shard
                        .run_raw(
                            &inputs,
                            &mut [TensorOut::new(c"x_out", &mut next, 1, [X, 0, 0, 0])],
                            &params,
                        )
                        .map_err(|e| TtsError::Internal(format!("B4 decode: {e}")))?;
                    if !next.iter().all(|v| v.is_finite()) {
                        return Err(TtsError::Internal("invalid B4 LM output".into()));
                    }
                    std::mem::swap(&mut hidden, &mut next);
                }
                Ok(())
            },
        )?;
        for (j, &b) in ids.iter().enumerate() {
            out[j * H..(j + 1) * H].copy_from_slice(&hidden[b * H..(b + 1) * H]);
        }
        Ok(())
    }

    fn max_seq(&self) -> usize {
        self.parent.max_seq
    }

    fn has_cached_prefix(&self, prefix_hash: u64, prefix_len: usize) -> bool {
        self.parent.cached_prefix.has(
            prefix_hash,
            prefix_len,
            self.parent.max_seq,
            self.parent.health.is_poisoned(),
        )
    }

    fn mark_prefix_cached(&mut self, prefix_hash: u64, prefix_len: usize) {
        self.parent
            .cached_prefix
            .mark(prefix_hash, prefix_len, self.parent.max_seq);
    }

    fn clear_cached_prefix(&mut self) {
        self.parent.cached_prefix.clear();
    }

    fn step_base(
        &mut self,
        x_in: &[f32],
        pos: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if pos >= self.parent.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP base_lm pos={pos} exceeds static KV max_seq={}",
                self.parent.max_seq
            )));
        }
        if x_in.len() != PluginLmBackbone::HIDDEN_DIM
            || x_out.len() != PluginLmBackbone::HIDDEN_DIM
            || cos_t.len() != PluginLmBackbone::HEAD_DIM
            || sin_t.len() != PluginLmBackbone::HEAD_DIM
        {
            return Err(TtsError::InvalidArgument(
                "HTP base_lm input/output tensor length mismatch".into(),
            ));
        }

        self.parent.cached_prefix.invalidate_if_overwritten(pos);
        let params = AccelRunParams::for_lm_step(pos as u32, perf_hint.to_abi());
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let hd = PluginLmBackbone::HEAD_DIM as u32;

        let res = self.parent.health.execute_guarded(
            "BaseLM",
            self.parent.base_p0.backend_name(),
            cancel,
            || {
                let mut h_mid = [f32::NAN; PluginLmBackbone::HIDDEN_DIM];
                x_out.fill(f32::NAN);
                let probe = Probe::start(Op::P0);
                {
                    let in0 = [
                        TensorIn::new(c"x_in", x_in, 3, [1, 1, h_dim, 0]),
                        TensorIn::new(c"cos_t", cos_t, 4, [1, 1, 1, hd]),
                        TensorIn::new(c"sin_t", sin_t, 4, [1, 1, 1, hd]),
                    ];
                    let mut out0 = [TensorOut::new(c"x_out", &mut h_mid, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .base_p0
                        .run_raw(&in0, &mut out0, &params)
                        .inspect_err(|e| probe.failed_with_error(e))?;
                }
                if !probe.finish(&h_mid) {
                    return Ok(false);
                }
                let probe = Probe::start(Op::P1);
                {
                    let in1 = [
                        TensorIn::new(c"x_in", &h_mid, 3, [1, 1, h_dim, 0]),
                        TensorIn::new(c"cos_t", cos_t, 4, [1, 1, 1, hd]),
                        TensorIn::new(c"sin_t", sin_t, 4, [1, 1, 1, hd]),
                    ];
                    let mut out1 = [TensorOut::new(c"x_out", x_out, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .base_p1
                        .run_raw(&in1, &mut out1, &params)
                        .inspect_err(|e| probe.failed_with_error(e))?;
                }
                Ok(probe.finish(x_out))
            },
        );
        if res.is_err() {
            self.clear_cached_prefix();
        }
        res
    }

    fn step_res(
        &mut self,
        x_in: &[f32],
        pos: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if pos >= self.parent.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP res_lm pos={pos} exceeds static KV max_seq={}",
                self.parent.max_seq
            )));
        }
        if x_in.len() != PluginLmBackbone::HIDDEN_DIM
            || x_out.len() != PluginLmBackbone::HIDDEN_DIM
        {
            return Err(TtsError::InvalidArgument(
                "HTP res_lm input/output tensor length mismatch".into(),
            ));
        }

        self.parent.cached_prefix.invalidate_if_overwritten(pos);
        let params = AccelRunParams::for_lm_step(pos as u32, perf_hint.to_abi());
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;

        let res = self.parent.health.execute_guarded(
            "ResLM",
            self.parent.base_p0.backend_name(),
            cancel,
            || {
                x_out.fill(f32::NAN);
                let probe = Probe::start(Op::Res);
                {
                    let ins = [TensorIn::new(c"x_in", x_in, 3, [1, 1, h_dim, 0])];
                    let mut outs = [TensorOut::new(c"x_out", x_out, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .res_lm
                        .run_raw(&ins, &mut outs, &params)
                        .inspect_err(|e| probe.failed_with_error(e))?;
                }
                Ok(probe.finish(x_out))
            },
        );
        if res.is_err() {
            self.clear_cached_prefix();
        }
        res
    }

    fn prefill_base(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        seq_len: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if seq_len == 0 {
            return Ok(());
        }
        match start_pos.checked_add(seq_len) {
            Some(end) if end <= self.parent.max_seq => {}
            _ => {
                return Err(TtsError::InvalidArgument(format!(
                    "HTP base_lm prefill [{start_pos}..+{seq_len}) exceeds static KV max_seq={}",
                    self.parent.max_seq
                )));
            }
        }
        let expected_h = seq_len.saturating_mul(PluginLmBackbone::HIDDEN_DIM);
        let expected_hd = seq_len.saturating_mul(PluginLmBackbone::HEAD_DIM);
        if x_in.len() != expected_h
            || x_out.len() != expected_h
            || cos_t.len() != expected_hd
            || sin_t.len() != expected_hd
        {
            return Err(TtsError::InvalidArgument(
                "HTP base_lm prefill tensor length mismatch".into(),
            ));
        }

        self.parent
            .cached_prefix
            .invalidate_if_overwritten(start_pos);
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let hd = PluginLmBackbone::HEAD_DIM as u32;
        let mut h_mid = vec![0.0f32; PluginLmBackbone::PREFILL_CHUNK * PluginLmBackbone::HIDDEN_DIM];
        let mut offset = 0usize;
        while offset < seq_len {
            if cancel.is_cancelled() {
                self.clear_cached_prefix();
                return Err(TtsError::Cancelled);
            }
            let chunk = (seq_len - offset).min(PluginLmBackbone::PREFILL_CHUNK);
            let cur_pos = start_pos + offset;
            let params = AccelRunParams::for_lm_step(cur_pos as u32, perf_hint.to_abi());
            let x_slice = &x_in[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let out_slice = &mut x_out[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let cos_slice = &cos_t[offset * PluginLmBackbone::HEAD_DIM
                ..(offset + chunk) * PluginLmBackbone::HEAD_DIM];
            let sin_slice = &sin_t[offset * PluginLmBackbone::HEAD_DIM
                ..(offset + chunk) * PluginLmBackbone::HEAD_DIM];
            let mid_slice = &mut h_mid[..chunk * PluginLmBackbone::HIDDEN_DIM];
            let c_u32 = chunk as u32;

            let step_res = self.parent.health.execute_guarded(
                "BaseLM",
                self.parent.base_p0.backend_name(),
                cancel,
                || {
                    mid_slice.fill(f32::NAN);
                    out_slice.fill(f32::NAN);
                    let probe = Probe::start(Op::P0);
                    {
                        let in0 = [
                            TensorIn::new(c"x_in", x_slice, 3, [1, c_u32, h_dim, 0]),
                            TensorIn::new(c"cos_t", cos_slice, 4, [1, 1, c_u32, hd]),
                            TensorIn::new(c"sin_t", sin_slice, 4, [1, 1, c_u32, hd]),
                        ];
                        let mut out0 =
                            [TensorOut::new(c"x_out", mid_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .base_p0
                            .run_raw(&in0, &mut out0, &params)
                            .inspect_err(|e| probe.failed_with_error(e))?;
                    }
                    if !probe.finish(mid_slice) {
                        return Ok(false);
                    }
                    let probe = Probe::start(Op::P1);
                    {
                        let in1 = [
                            TensorIn::new(c"x_in", mid_slice, 3, [1, c_u32, h_dim, 0]),
                            TensorIn::new(c"cos_t", cos_slice, 4, [1, 1, c_u32, hd]),
                            TensorIn::new(c"sin_t", sin_slice, 4, [1, 1, c_u32, hd]),
                        ];
                        let mut out1 =
                            [TensorOut::new(c"x_out", out_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .base_p1
                            .run_raw(&in1, &mut out1, &params)
                            .inspect_err(|e| probe.failed_with_error(e))?;
                    }
                    Ok(probe.finish(out_slice))
                },
            );
            if let Err(err) = step_res {
                self.clear_cached_prefix();
                return Err(err);
            }
            offset += chunk;
        }
        Ok(())
    }

    fn prefill_res(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        seq_len: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if seq_len == 0 {
            return Ok(());
        }
        match start_pos.checked_add(seq_len) {
            Some(end) if end <= self.parent.max_seq => {}
            _ => {
                return Err(TtsError::InvalidArgument(format!(
                    "HTP res_lm prefill [{start_pos}..+{seq_len}) exceeds static KV max_seq={}",
                    self.parent.max_seq
                )));
            }
        }
        let expected_h = seq_len.saturating_mul(PluginLmBackbone::HIDDEN_DIM);
        if x_in.len() != expected_h || x_out.len() != expected_h {
            return Err(TtsError::InvalidArgument(
                "HTP res_lm prefill tensor length mismatch".into(),
            ));
        }

        self.parent
            .cached_prefix
            .invalidate_if_overwritten(start_pos);
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let mut offset = 0usize;
        while offset < seq_len {
            if cancel.is_cancelled() {
                self.clear_cached_prefix();
                return Err(TtsError::Cancelled);
            }
            let chunk = (seq_len - offset).min(PluginLmBackbone::PREFILL_CHUNK);
            let cur_pos = start_pos + offset;
            let params = AccelRunParams::for_lm_step(cur_pos as u32, perf_hint.to_abi());
            let x_slice = &x_in[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let out_slice = &mut x_out[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let c_u32 = chunk as u32;

            let step_res = self.parent.health.execute_guarded(
                "ResLM",
                self.parent.base_p0.backend_name(),
                cancel,
                || {
                    out_slice.fill(f32::NAN);
                    let probe = Probe::start(Op::Res);
                    {
                        let ins = [TensorIn::new(c"x_in", x_slice, 3, [1, c_u32, h_dim, 0])];
                        let mut outs =
                            [TensorOut::new(c"x_out", out_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .res_lm
                            .run_raw(&ins, &mut outs, &params)
                            .inspect_err(|e| probe.failed_with_error(e))?;
                    }
                    Ok(probe.finish(out_slice))
                },
            );
            if let Err(err) = step_res {
                self.clear_cached_prefix();
                return Err(err);
            }
            offset += chunk;
        }
        Ok(())
    }
}

