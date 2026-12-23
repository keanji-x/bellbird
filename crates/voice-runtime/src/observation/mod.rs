//! Numeric, per-stream probes. Operator IDs are append-only wire identities.
//! The registry drives opening phases, storage and serialization.
//! Callers supply model-specific subgraph name bindings for manifest lookup.
mod breadcrumb;
#[cfg(unix)]
pub use breadcrumb::install;
pub use breadcrumb::{enter, Guard, Phase};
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

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FaultKind {
    #[default]
    None = 0,
    PluginRuntime = 1,
    PluginIo = 2,
    PluginUnsup = 3,
    PluginInvalid = 4,
    NonFinite = 5,
    BackendPoisoned = 6,
    RecoveryExhausted = 7,
    NpuSsr = 8,
    OpenFailed = 9,
    Internal = 10,
}

/// Strictly numeric, closed-set fault classification for zero-PII diagnostics v2.
/// Never carries arbitrary text, paths, or user input across FFI.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    pub kind: FaultKind,
    pub op: Option<Op>,
    /// Magnitude of a negative plugin ABI return code (e.g. `rc=-4` -> `4`; `0` = none).
    pub rc_abs: u16,
    /// Bounded numeric vendor error code (e.g. QNN `1007`; `0` = none).
    pub vendor_code: u32,
}

fn parse_bounded_digits(s: &str, max_digits: usize, max_val: u32) -> Option<u32> {
    let bytes = s.as_bytes();
    let mut len = 0usize;
    while len < bytes.len() && bytes[len].is_ascii_digit() {
        len += 1;
        if len > max_digits {
            return None;
        }
    }
    if len == 0 {
        return None;
    }
    let val: u32 = s[..len].parse().ok()?;
    (val > 0 && val <= max_val).then_some(val)
}

fn parse_plugin_rc_abs(msg: &str) -> u16 {
    let mut rest = msg;
    while let Some(idx) = rest.find("rc=-") {
        let after = &rest[idx + 4..];
        if let Some(val) = parse_bounded_digits(after, 3, 999) {
            return val as u16;
        }
        rest = after;
    }
    0
}

fn parse_vendor_error_code(msg: &str) -> u32 {
    let lower = msg.to_ascii_lowercase();
    for needle in ["error code:", "error_code="] {
        let mut rest = lower.as_str();
        while let Some(idx) = rest.find(needle) {
            let after = rest[idx + needle.len()..].trim_start_matches(' ');
            if let Some(val) = parse_bounded_digits(after, 6, 999_999) {
                return val;
            }
            rest = after;
        }
    }
    0
}

impl Fault {
    pub fn from_error_message(op: Option<Op>, msg: &str) -> Self {
        let rc_abs = parse_plugin_rc_abs(msg);
        let vendor_code = parse_vendor_error_code(msg);
        let kind = if msg.contains("SSR detected")
            || msg.contains("NPU crashed")
            || vendor_code == 1007
        {
            FaultKind::NpuSsr
        } else if msg.contains("non-finite") || msg.contains("Non-finite") {
            FaultKind::NonFinite
        } else if msg.contains("prior backend failure") || msg.contains("poisoned") {
            FaultKind::BackendPoisoned
        } else if msg.contains("exceeded bounded NPU recovery") {
            FaultKind::RecoveryExhausted
        } else if msg.contains("voice_accel_open_v3") {
            FaultKind::OpenFailed
        } else {
            match rc_abs {
                1 => FaultKind::PluginInvalid,
                2 => FaultKind::PluginUnsup,
                3 => FaultKind::PluginIo,
                4 => FaultKind::PluginRuntime,
                _ => FaultKind::Internal,
            }
        };
        Self {
            kind,
            op,
            rc_abs,
            vendor_code,
        }
    }

    pub fn from_tts_error(op: Option<Op>, err: &voice_contract::TtsError) -> Self {
        match err {
            voice_contract::TtsError::Cancelled => Self::default(),
            voice_contract::TtsError::Internal(msg)
            | voice_contract::TtsError::InvalidModel(msg)
            | voice_contract::TtsError::InvalidArgument(msg)
            | voice_contract::TtsError::UnknownVoice(msg) => Self::from_error_message(op, msg),
            voice_contract::TtsError::NotInitialized
            | voice_contract::TtsError::AlreadyInitialized => Self {
                kind: FaultKind::Internal,
                op,
                rc_abs: 0,
                vendor_code: 0,
            },
        }
    }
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

#[derive(Default, Clone, Copy, Debug)]
struct Identity {
    backend: Backend,
    sdk: Option<(u16, u16)>,
    open_failed: bool,
}
#[derive(Clone, Copy, Default, Debug)]
pub struct Catalog([Identity; Op::ALL.len()]);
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalog_ids_and_names_are_unique() {
        let bindings = [
            (Op::P0, "model.stage0"),
            (Op::P1, "model.stage1"),
            (Op::Res, "model.stage2"),
            (Op::Dit, "model.solver"),
            (Op::Enc, "model.encoder"),
        ];
        for (i, &op) in Op::ALL.iter().enumerate() {
            assert!(op.id() > 0);
            let name = bindings
                .iter()
                .find_map(|&(bound_op, name)| (bound_op == op).then_some(name))
                .expect("binding for op");
            assert_eq!(Op::find_in(name, &bindings), Some(op));
            assert!(!Op::ALL[..i].iter().any(|other| other.id() == op.id()));
        }
        assert_eq!(Op::find_in("model.unknown", &bindings), None);
        assert_eq!(Op::find_in("model.stage0", &[]), None);
    }
    #[test]
    fn records_are_scoped_versioned_and_bounded() {
        let a = Observation::default();
        let b = Observation::default();
        let _scope = a.attach();
        {
            let _nested = b.attach();
            Probe::start(Op::Enc).failed();
        }
        assert!(!Probe::start(Op::P0).finish(&[
            3.,
            4.,
            f32::NAN,
            f32::INFINITY,
            0.,
            0.,
            0.,
            0.,
            f32::NEG_INFINITY
        ]));
        let mut out = [0.; 128];
        assert_eq!(a.encode(&mut out[..5]), 0);
        assert_eq!(a.encode(&mut out), 34 + Op::ALL.len() * 10);
        let h = out[1] as usize;
        assert_eq!(h, 34);
        assert_eq!(&out[h + 4..h + 6], &[1., 4.]);
        assert_eq!(out[h + 7], 3.);
        assert_eq!(out[h + 4 * 10 + 1], 0.);
        assert_eq!(out[30], FaultKind::NonFinite as u8 as f64);
        assert_eq!(out[31], Op::P0.id() as f64);
        b.encode(&mut out);
        assert_eq!(out[h + 4 * 10 + 1], 3.);
        assert_eq!(out[h + 4], 0.);
    }

    #[test]
    fn fault_classification_extracts_ssr_codes_without_leaking_text() {
        let ssr = "voice_accel_run_v3 failed (rc=-4): Non-zero status code returned while running \
                   QNN_17157303550380448379_1 node. Status Message: NPU crashed. SSR detected. \
                   Caused QNN graph execute error. Error code: 1007";
        let f = Fault::from_error_message(Some(Op::P0), ssr);
        assert_eq!(
            f,
            Fault {
                kind: FaultKind::NpuSsr,
                op: Some(Op::P0),
                rc_abs: 4,
                vendor_code: 1007,
            }
        );

        // First fault wins; cascading poisoned errors must not overwrite the root SSR.
        let obs = Observation::default();
        let _scope = obs.attach();
        Probe::start(Op::P0).failed_with_error(ssr);
        Probe::start(Op::P1)
            .failed_with_error("BaseLM plugin `qnn-htp-v73` disabled after prior backend failure");
        let mut out = [0.0; 128];
        let n = obs.encode(&mut out);
        assert_eq!(n, 34 + Op::ALL.len() * 10);
        assert_eq!(&out[30..34], &[8.0, 1.0, 4.0, 1007.0]);

        // Hostile oversized numbers are rejected safely (bounded to 0).
        let hostile = "/private/user/path rc=-99999 Error code: 999999999999";
        let hf = Fault::from_error_message(None, hostile);
        assert_eq!(
            hf,
            Fault {
                kind: FaultKind::Internal,
                op: None,
                rc_abs: 0,
                vendor_code: 0,
            }
        );
    }

    #[test]
    fn opened_local_does_not_clobber_latest_inventory() {
        let _guard = LATEST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut baseline = Catalog::default();
        baseline.opened_local(Op::P0, true, true);
        baseline.opened_local(Op::Dit, true, true);
        baseline.publish();

        let mut speculative = Catalog::default();
        speculative.opened_local(Op::Dit, false, true);
        let latest = Catalog::latest();
        assert_eq!(latest.0[Op::P0 as usize].backend, Backend::Htp);
        assert_eq!(latest.0[Op::Dit as usize].backend, Backend::Htp);
        assert!(!latest.0[Op::Dit as usize].open_failed);

        Catalog::reset_latest();
        let reset = Catalog::latest();
        assert_eq!(reset.0[Op::P0 as usize].backend, Backend::Missing);
        assert_eq!(reset.0[Op::Dit as usize].backend, Backend::Missing);
    }
    static LATEST_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn failed_open_survives_cpu_fallback() {
        let _guard = LATEST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut c = Catalog::default();
        c.opened(Op::Dit, false, true);
        c.cpu(&[Op::Dit]);
        assert!(c.0[Op::Dit as usize].open_failed);
        assert_eq!(c.0[Op::Dit as usize].backend, Backend::Cpu);
    }

    #[test]
    fn sdk_is_numeric_and_per_graph() {
        let bindings = [
            (Op::P0, "model.stage0"),
            (Op::P1, "model.stage1"),
            (Op::Res, "model.stage2"),
        ];
        let mut c = Catalog::default();
        c.manifest(
            &serde_json::json!({"subgraphs":{"model.stage0":{"qnn_sdk_version":"2.48.40"},"model.stage1":{"qnn_sdk_version":"2.42.0"},"model.stage2":{"qnn_sdk_version":"2.48\nsecret"}}}),
            &bindings,
        );
        assert_eq!(c.0[0].sdk, Some((2, 48)));
        assert_eq!(c.0[1].sdk, Some((2, 42)));
        assert_eq!(c.0[2].sdk, None);
    }

    #[test]
    fn splits_are_not_seams() {
        let mut f = Facts::default();
        f.pcm(&[0, 0], true);
        f.pcm(&[0, 64], false);
        assert_eq!(f.boundary, 0);
        f.pcm(&[0, 0], true);
        assert_eq!(f.boundary, 1);
    }
}

#[cfg(test)]
mod benchmark {
    use super::*;
    use std::hint::black_box;

    // Comparative microbenchmark, never a timing assertion on shared runners.
    // Use a release build. The v1 guard already scans every accelerator output.
    #[test]
    #[ignore = "manual release benchmark"]
    fn operator_cost() {
        let lm = vec![0.25_f32; 2048];
        let vel = vec![0.5_f32; 512];
        let run = |observed: bool| {
            let mut samples = [0; 101];
            for elapsed in &mut samples {
                let t = Instant::now();
                let obs = Observation::default();
                let _scope = obs.attach();
                for _ in 0..50 {
                    for op in [Op::P0, Op::P1, Op::Res, Op::Enc]
                        .into_iter()
                        .chain([Op::Dit; 10])
                    {
                        let x = black_box(if op == Op::Dit { &vel } else { &lm });
                        black_box(if observed {
                            Probe::start(op).finish(x)
                        } else {
                            x.iter().all(|v| v.is_finite())
                        });
                    }
                    if observed {
                        record(|s| s.patch(black_box(&vel[..256])));
                    }
                }
                *elapsed = t.elapsed().as_nanos() as i64;
            }
            samples.sort_unstable();
            samples[50]
        };
        let baseline = run(false);
        let observed = run(true);
        eprintln!(
            "50 patches, ns median v1={baseline} v2={observed} delta={}",
            observed - baseline
        );
    }
}
