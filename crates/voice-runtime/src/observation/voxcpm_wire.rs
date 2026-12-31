//! Frozen legacy VoxCPM2 / Android `Observation.kt` fixed-layout wire codec.
//!
//! # Frozen Compatibility Boundary
//! This wire layout (operator IDs, header slot order, row stride) is **frozen for backward
//! compatibility with Android `Observation.kt` and `voice-cli --print-obs`**.
//! New models (ACE, future models) MUST NOT add model-specific [`Op`] variants or fields here;
//! use `voice_runtime::diagnostics` (`BellbirdPerf v2`) together with [`FaultKind`] instead.

use super::{Fault, FaultKind, Phase};
use std::{
    cell::{Cell, RefCell},
    sync::{Arc, Mutex},
    time::Instant,
};

macro_rules! operators {
    ($($op:ident=$id:literal, $phase:ident;)*) => {
        #[derive(Clone,Copy,Debug,PartialEq,Eq)]
        pub enum Op { $($op,)* }
        impl Op {
            pub const ALL:&'static [Self]=&[$(Self::$op,)*];
            pub fn id(self)->u16 {match self {$(Self::$op=>$id,)*}}
            pub fn phase(self)->Phase {match self {$(Self::$op=>Phase::$phase,)*}}
            pub fn find_in(name:&str, op_bindings:&[(Self, &str)])->Option<Self> {
                op_bindings.iter().find_map(|&(op, bound)| (bound == name).then_some(op))
            }
        }
    }
}
operators! {
    P0=1, OpenP0;
    P1=2, OpenP1;
    Res=3, OpenRes;
    Dit=4, OpenDit;
    Enc=5, OpenEnc;
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
pub enum Backend {
    #[default]
    Missing,
    Htp,
    Cpu,
    Failed,
    Plugin,
}

/// Per-stream LM backend summary carried in observation wire slot `[34]`.
///
/// Platform/backend-agnostic so QNN HTP, LiteRT NPU, and CoreML ANE all report `Accel`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamLmBackend {
    #[default]
    Unknown = 0,
    Accel = 1,
    Cpu = 2,
}

#[derive(Default, Clone, Copy, Debug)]
pub(super) struct Identity {
    pub(super) backend: Backend,
    pub(super) sdk: Option<(u16, u16)>,
    pub(super) open_failed: bool,
}
#[derive(Clone, Copy, Default, Debug)]
pub struct Catalog(pub(super) [Identity; Op::ALL.len()]);
pub static LATEST: Mutex<Catalog> = Mutex::new(Catalog(
    [Identity {
        backend: Backend::Missing,
        sdk: None,
        open_failed: false,
    }; Op::ALL.len()],
));

fn sdk(raw: &str) -> Option<(u16, u16)> {
    let mut parts = raw.trim_start_matches('v').split('.');
    let mut number = || {
        let s = parts.next()?;
        (s.len() <= 3 && s.bytes().all(|b| b.is_ascii_digit()))
            .then(|| s.parse().ok())
            .flatten()
    };
    let version = (number()?, number()?);
    (version.0 > 0 && parts.all(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())))
        .then_some(version)
}
impl Catalog {
    pub fn manifest(&mut self, root: &serde_json::Value, op_bindings: &[(Op, &str)]) {
        for &(op, name) in op_bindings {
            self.0[op as usize].sdk = root["subgraphs"][name]["qnn_sdk_version"]
                .as_str()
                .and_then(sdk);
        }
    }
    pub fn opened_local(&mut self, op: Op, ok: bool, qnn: bool) {
        self.0[op as usize].backend = if !ok {
            Backend::Failed
        } else if qnn {
            Backend::Htp
        } else {
            Backend::Plugin
        };
        self.0[op as usize].open_failed |= !ok;
    }
    pub fn opened(&mut self, op: Op, ok: bool, qnn: bool) {
        self.opened_local(op, ok, qnn);
        self.publish();
    }
    pub fn cpu(&mut self, ops: &[Op]) {
        for &op in ops {
            self.0[op as usize].backend = Backend::Cpu;
        }
    }
    pub fn publish(self) {
        *LATEST.lock().unwrap_or_else(|e| e.into_inner()) = self;
    }
    pub fn latest() -> Self {
        *LATEST.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn reset_latest() {
        *LATEST.lock().unwrap_or_else(|e| e.into_inner()) = Self::default();
    }
}

#[derive(Default, Clone, Copy)]
pub struct Metric {
    pub calls: u64,
    pub ns: u64,
    pub peak: f32,
    pub power: f64,
    pub n: u64,
    pub bad: u64,
    pub failed: bool,
}
impl Metric {
    // Independent lanes let LLVM vectorize the common finite case. Fall back
    // to f64 scalar accumulation only for NaN/Inf or overflow.
    fn scan(values: &[f32]) -> Self {
        let mut sum = [0f32; 8];
        let mut max = [0f32; 8];
        let (chunks, remainder) = values.as_chunks::<8>();
        for chunk in chunks {
            for i in 0..8 {
                let x = chunk[i];
                sum[i] += x * x;
                max[i] = max[i].max(x.abs());
            }
        }
        let mut m = Self {
            power: sum.iter().map(|&x| x as f64).sum(),
            peak: max.into_iter().fold(0., f32::max),
            n: values.len() as u64,
            ..Default::default()
        };
        let rest = if m.power.is_finite() {
            remainder
        } else {
            m.power = 0.;
            m.peak = 0.;
            values
        };
        for &x in rest {
            if x.is_finite() {
                m.peak = m.peak.max(x.abs());
                m.power += f64::from(x) * f64::from(x);
            } else {
                m.bad += 1;
                m.n -= 1;
            }
        }
        m
    }
    fn merge(&mut self, other: Self, ns: u64) {
        self.calls += 1;
        self.ns += ns;
        self.peak = self.peak.max(other.peak);
        self.power += other.power;
        self.n += other.n;
        self.bad += other.bad;
    }
}

#[derive(Default)]
pub struct Facts {
    pub catalog: Catalog,
    pub metrics: [Metric; Op::ALL.len()],
    pub anchor_ms: f64,
    pub prefill: f64,
    pub lm: f64,
    pub dit: f64,
    pub vae: f64,
    pub patches: u32,
    pub eos: bool,
    pub limit: bool,
    pub latent_peak: f32,
    pub tail_peak: f32,
    pub latent_bad: u64,
    pub kind: u8,
    pub anchor_patches: usize,
    pub anchor_health: Option<(f64, u64, bool)>,
    pub style: bool,
    pub speed: u32,
    pub scaler: bool,
    pub boundary: u64,
    previous: Option<i32>,
    pub total: Option<f64>,
    pub audit_ms: f64,
    pub first_patch_ms: Option<f64>,
    pub first_emit_ms: Option<f64>,
    pub setup_ms: Option<f64>,
    pub anchor_failed: bool,
    pub fault: Fault,
    pub stream_lm_backend: StreamLmBackend,
    pub stream_fallback_triggered: bool,
}
impl Facts {
    /// Record the first non-empty structured fault on this stream (first fault wins).
    pub fn record_fault(&mut self, fault: Fault) {
        if self.fault.kind == FaultKind::None && fault.kind != FaultKind::None {
            self.fault = fault;
        }
    }
    pub fn pcm(&mut self, bytes: &[u8], start: bool) {
        if bytes.len() < 2 {
            return;
        }
        let sample = |i: usize| i16::from_le_bytes([bytes[i], bytes[i + 1]]) as i32;
        if start
            && self
                .previous
                .is_some_and(|x| (sample(0) - x).abs() >= 16384)
        {
            self.boundary += 1;
        }
        self.previous = Some(sample(bytes.len() - 2));
    }
    pub fn patch(&mut self, p: &[f32]) {
        let m = Metric::scan(p);
        self.patches += 1;
        self.latent_peak = self.latent_peak.max(m.peak);
        self.tail_peak = m.peak;
        self.latent_bad += m.bad;
    }
    fn encode(&self, out: &mut [f64]) -> usize {
        const STRIDE: usize = 10;
        let header = [
            2.,
            0.,
            STRIDE as f64,
            Op::ALL.len() as f64,
            self.anchor_ms,
            self.prefill,
            self.lm,
            self.dit,
            self.vae,
            self.patches as f64,
            self.eos as u8 as f64,
            self.limit as u8 as f64,
            self.latent_peak as f64,
            self.tail_peak as f64,
            self.latent_bad as f64,
            self.kind as f64,
            self.anchor_patches as f64,
            self.anchor_health.map_or(f64::NAN, |v| v.0),
            self.anchor_health.map_or(-1., |v| v.1 as f64),
            self.anchor_health.map_or(-1., |v| v.2 as u8 as f64),
            self.style as u8 as f64,
            self.speed as f64,
            self.scaler as u8 as f64,
            self.boundary as f64,
            self.total.unwrap_or(-1.),
            self.audit_ms,
            self.first_patch_ms.unwrap_or(-1.),
            self.first_emit_ms.unwrap_or(-1.),
            self.setup_ms.unwrap_or(-1.),
            self.anchor_failed as u8 as f64,
            self.fault.kind as u8 as f64,
            self.fault.op.map_or(0, Op::id) as f64,
            self.fault.rc_abs as f64,
            self.fault.vendor_code as f64,
            self.stream_lm_backend as u8 as f64,
            self.stream_fallback_triggered as u8 as f64,
        ];
        let len = header.len() + Op::ALL.len() * STRIDE;
        if out.len() < len {
            return 0;
        }
        out[..header.len()].copy_from_slice(&header);
        out[1] = header.len() as f64;
        for (&op, row) in Op::ALL
            .iter()
            .zip(out[header.len()..].as_chunks_mut::<STRIDE>().0)
        {
            let i = op as usize;
            let m = self.metrics[i];
            let info = self.catalog.0[i];
            let (major, minor) = info.sdk.unwrap_or_default();
            let backend = if m.failed {
                Backend::Failed
            } else {
                info.backend
            };
            row.copy_from_slice(&[
                op.id() as f64,
                backend as u8 as f64,
                major as f64,
                minor as f64,
                m.calls as f64,
                m.peak as f64,
                (m.power / m.n as f64).sqrt(),
                m.bad as f64,
                m.ns as f64 / 1e6 / m.calls as f64,
                info.open_failed as u8 as f64,
            ]);
        }
        len
    }
}

#[derive(Default, Clone)]
pub struct Observation(Arc<Mutex<Facts>>);
impl Observation {
    pub fn update<R>(&self, f: impl FnOnce(&mut Facts) -> R) -> R {
        f(&mut self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }
    pub fn encode(&self, out: &mut [f64]) -> usize {
        self.update(|f| f.encode(out))
    }
    pub fn engine(out: &mut [f64]) -> usize {
        Facts {
            catalog: *LATEST.lock().unwrap_or_else(|e| e.into_inner()),
            ..Default::default()
        }
        .encode(out)
    }
    pub fn attach(&self) -> Scope {
        Scope(CURRENT.replace(Some(self.clone())), std::marker::PhantomData)
    }
}
thread_local! {
    static CURRENT:RefCell<Option<Observation>>=const{RefCell::new(None)};
    static CHECK:Cell<bool>=const{Cell::new(false)};
}
pub struct CheckScope(bool, std::marker::PhantomData<std::rc::Rc<()>>);
pub fn public_check() -> CheckScope {
    CheckScope(CHECK.replace(true), std::marker::PhantomData)
}
impl Drop for CheckScope {
    fn drop(&mut self) {
        CHECK.set(self.0);
    }
}
pub fn checking() -> bool {
    CHECK.get()
}
pub struct Scope(Option<Observation>, std::marker::PhantomData<std::rc::Rc<()>>);
impl Drop for Scope {
    fn drop(&mut self) {
        CURRENT.set(self.0.take());
    }
}
pub fn record(f: impl FnOnce(&mut Facts)) {
    CURRENT.with_borrow(|s| {
        if let Some(obs) = s {
            obs.update(f)
        }
    });
}

pub struct Probe(Op, Instant);
impl Probe {
    pub fn start(op: Op) -> Self {
        Self(op, Instant::now())
    }
    pub fn finish(self, values: &[f32]) -> bool {
        let ns = self.1.elapsed().as_nanos() as u64;
        let m = Metric::scan(values);
        record(|s| {
            s.metrics[self.0 as usize].merge(m, ns);
            if m.bad > 0 {
                s.record_fault(Fault {
                    kind: FaultKind::NonFinite,
                    op: Some(self.0),
                    rc_abs: 0,
                    vendor_code: 0,
                });
            }
        });
        m.bad == 0
    }
    // A cooperative stop says nothing about the selected backend's health.
    pub fn record_error(&self, error: &voice_contract::TtsError) {
        if !matches!(error, voice_contract::TtsError::Cancelled) {
            let fault = Fault::from_tts_error(Some(self.0), error);
            self.failed_with_fault(fault);
        }
    }

    pub fn failed_with_error(&self, detail: &str) {
        self.failed_with_fault(Fault::from_error_message(Some(self.0), detail));
    }

    fn failed_with_fault(&self, fault: Fault) {
        let ns = self.1.elapsed().as_nanos() as u64;
        record(|s| {
            let m = &mut s.metrics[self.0 as usize];
            m.merge(Metric::default(), ns);
            m.failed = true;
            s.record_fault(fault);
        });
    }

    pub fn failed(&self) {
        let ns = self.1.elapsed().as_nanos() as u64;
        record(|s| {
            let m = &mut s.metrics[self.0 as usize];
            m.merge(Metric::default(), ns);
            m.failed = true;
        });
    }
}
