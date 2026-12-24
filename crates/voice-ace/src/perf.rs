//! Structured zero-PII `BellbirdPerf v2` telemetry helpers for ACE Music Flash.
//! Built solely on `voice_runtime::diagnostics` (unified `CLOCK_BOOTTIME` on Android/Linux, dynamic DEBUG gate).

use std::time::Instant;
pub(crate) use voice_runtime::diagnostics::{emit_kv as emit, enabled, mono_ms, next_run_id};
use voice_runtime::PerfHint;

#[inline]
pub(crate) fn perf_hint_id(h: PerfHint) -> u8 {
    h.to_abi() as u8
}

#[inline]
pub(crate) fn elapsed_us(t0: Instant) -> u64 {
    t0.elapsed().as_micros().min(u64::MAX as u128) as u64
}

#[inline]
pub(crate) fn us_to_ms(us: u64) -> f64 {
    us as f64 / 1000.0
}

/// Zero-allocation accumulator for one DSpark LM window (microseconds).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LmWinPerf {
    pub wall_us: u64,
    pub rounds: usize,
    pub tokens: usize,
    pub draft_us: u64,
    pub markov_us: u64,
    pub verify_npu_us: u64,
    pub verify_cpu_us: u64,
    pub accept_us: u64,
    pub rollback_us: u64,
    pub append_us: u64,
    pub wait_rb_us: u64,
}

impl LmWinPerf {
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn emit_win(&self, seg_id: u64, win_idx: usize) {
        let avg_commit = if self.rounds > 0 {
            self.tokens as f64 / self.rounds as f64
        } else {
            0.0
        };
        let p = *self;
        emit(|| {
            format!(
                "ev=lm_win t_ms={} seg={} win={} wall_ms={:.2} rounds={} tokens={} avg_commit={:.3} draft_ms={:.2} markov_ms={:.2} verify_npu_ms={:.2} verify_cpu_ms={:.2} accept_ms={:.2} rollback_ms={:.2} append_ms={:.2} wait_rb_ms={:.2}",
                mono_ms(),
                seg_id,
                win_idx,
                us_to_ms(p.wall_us),
                p.rounds,
                p.tokens,
                avg_commit,
                us_to_ms(p.draft_us),
                us_to_ms(p.markov_us),
                us_to_ms(p.verify_npu_us),
                us_to_ms(p.verify_cpu_us),
                us_to_ms(p.accept_us),
                us_to_ms(p.rollback_us),
                us_to_ms(p.append_us),
                us_to_ms(p.wait_rb_us),
            )
        });
    }
}

/// Zero-allocation accumulator for one DiT flow window (microseconds).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DitWinPerf {
    pub wall_us: u64,
    pub cond_us: u64,
    pub dit0_us: u64,
    pub dit1_us: u64,
    pub dit2_us: u64,
    pub tail_us: u64,
    pub cpu_us: u64,
    pub shards: usize,
}

impl DitWinPerf {
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn emit_win(&self, seg_id: u64, win_idx: usize) {
        let p = *self;
        emit(|| {
            format!(
                "ev=dit_win t_ms={} seg={} win={} wall_ms={:.2} cond_ms={:.2} dit0_ms={:.2} dit1_ms={:.2} dit2_ms={:.2} tail_ms={:.2} cpu_ms={:.2} shards={}",
                mono_ms(),
                seg_id,
                win_idx,
                us_to_ms(p.wall_us),
                us_to_ms(p.cond_us),
                us_to_ms(p.dit0_us),
                us_to_ms(p.dit1_us),
                us_to_ms(p.dit2_us),
                us_to_ms(p.tail_us),
                us_to_ms(p.cpu_us),
                p.shards,
            )
        });
    }
}

/// Cumulative micro-step telemetry for `NpuAceDecoder` (microseconds).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct NpuDecPushPerf {
    pub pre_n: usize,
    pub pre_npu_us: u64,
    pub pre_ver_us: u64,
    pub pre_ring_us: u64,
    pub front_n: usize,
    pub front_npu_us: u64,
    pub front_slice_us: u64,
    pub front_ver_us: u64,
    pub front_ring_us: u64,
    pub tail_n: usize,
    pub tail_npu_us: u64,
    pub tail_slice_us: u64,
    pub tail_ver_us: u64,
    pub tail_drain_us: u64,
    pub tail_alloc_us: u64,
    pub istft_us: u64,
    pub cb_us: u64,
    pub wall_us: u64,
}

impl NpuDecPushPerf {
    #[inline]
    pub fn add_from(&mut self, other: &Self) {
        self.pre_n += other.pre_n;
        self.pre_npu_us += other.pre_npu_us;
        self.pre_ver_us += other.pre_ver_us;
        self.pre_ring_us += other.pre_ring_us;
        self.front_n += other.front_n;
        self.front_npu_us += other.front_npu_us;
        self.front_slice_us += other.front_slice_us;
        self.front_ver_us += other.front_ver_us;
        self.front_ring_us += other.front_ring_us;
        self.tail_n += other.tail_n;
        self.tail_npu_us += other.tail_npu_us;
        self.tail_slice_us += other.tail_slice_us;
        self.tail_ver_us += other.tail_ver_us;
        self.tail_drain_us += other.tail_drain_us;
        self.tail_alloc_us += other.tail_alloc_us;
        self.istft_us += other.istft_us;
        self.cb_us += other.cb_us;
        self.wall_us += other.wall_us;
    }

    pub fn fmt_kv(&self) -> String {
        format!(
            "wall_ms={:.2} pre_n={} pre_npu_ms={:.2} pre_ver_ms={:.2} pre_ring_ms={:.2} \
front_n={} front_npu_ms={:.2} front_slice_ms={:.2} front_ver_ms={:.2} front_ring_ms={:.2} \
tail_n={} tail_npu_ms={:.2} tail_slice_ms={:.2} tail_ver_ms={:.2} tail_drain_ms={:.2} \
tail_alloc_ms={:.2} istft_ms={:.2} cb_ms={:.2}",
            us_to_ms(self.wall_us),
            self.pre_n,
            us_to_ms(self.pre_npu_us),
            us_to_ms(self.pre_ver_us),
            us_to_ms(self.pre_ring_us),
            self.front_n,
            us_to_ms(self.front_npu_us),
            us_to_ms(self.front_slice_us),
            us_to_ms(self.front_ver_us),
            us_to_ms(self.front_ring_us),
            self.tail_n,
            us_to_ms(self.tail_npu_us),
            us_to_ms(self.tail_slice_us),
            us_to_ms(self.tail_ver_us),
            us_to_ms(self.tail_drain_us),
            us_to_ms(self.tail_alloc_us),
            us_to_ms(self.istft_us),
            us_to_ms(self.cb_us),
        )
    }
}
