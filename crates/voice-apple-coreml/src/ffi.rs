//! Safe, lifetime-bound Rust wrapper around `objc/coreml_bridge.mm`.
//!
//! Raw C tensor descriptors (`BbCmlTensorIn` / `BbCmlTensorOut`) are strictly private to this
//! module and exist only on the stack frame of [`CoreMlModel::predict`]. Callers interact solely
//! with borrowed [`CoreMlInput`] / [`CoreMlOutput`] handles whose lifetimes prevent dangling
//! pointers and immutable-as-output aliasing at compile time.

use std::ffi::CStr;
#[cfg(target_vendor = "apple")]
use std::ffi::{c_char, c_void, CString};
use std::path::Path;
use std::sync::Mutex;

use voice_contract::{ThermalLevel, TtsError};

const DTYPE_F32: i32 = 0;
const DTYPE_F16: i32 = 1;
#[cfg(target_vendor = "apple")]
const MAX_STACK_IO: usize = 16;

/// Explicit CoreML compute-unit selection. `MLComputeUnitsAll` is intentionally omitted:
/// ANE subgraphs and vocoder must always pin an explicit execution target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum CoreMlComputeUnits {
    #[default]
    CpuAndNeuralEngine = 1,
    CpuAndGpu = 2,
}

impl CoreMlComputeUnits {
    pub const fn as_raw(self) -> i32 {
        self as i32
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoreMlPredictTiming {
    pub setup_us: u64,
    pub exec_us: u64,
    pub copy_us: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CoreMlPlanSummary {
    pub total_ops: u64,
    pub ane_ops: u64,
    pub gpu_ops: u64,
    pub cpu_ops: u64,
    pub other_ops: u64,
    pub ane_cost_fraction: f64,
    pub used_cost_weights: u8,
    _pad: [u8; 7],
}

impl CoreMlPlanSummary {
    pub const fn used_cost_weights(&self) -> bool {
        self.used_cost_weights != 0
    }

    pub fn ane_op_fraction(&self) -> f64 {
        if self.total_ops == 0 {
            0.0
        } else {
            self.ane_ops as f64 / self.total_ops as f64
        }
    }
}

#[cfg(target_vendor = "apple")]
#[repr(C)]
#[derive(Clone, Copy)]
struct BbCmlTensorIn {
    name: *const c_char,
    dtype: i32,
    rank: u32,
    dims: [u32; 4],
    data: *const c_void,
    numel: usize,
}

#[cfg(target_vendor = "apple")]
#[repr(C)]
#[derive(Clone, Copy)]
struct BbCmlTensorOut {
    name: *const c_char,
    dtype: i32,
    rank: u32,
    dims: [u32; 4],
    data: *mut c_void,
    numel: usize,
}

#[cfg(target_vendor = "apple")]
impl BbCmlTensorIn {
    const EMPTY: Self = Self {
        name: std::ptr::null(),
        dtype: 0,
        rank: 0,
        dims: [0; 4],
        data: std::ptr::null(),
        numel: 0,
    };
}

#[cfg(target_vendor = "apple")]
impl BbCmlTensorOut {
    const EMPTY: Self = Self {
        name: std::ptr::null(),
        dtype: 0,
        rank: 0,
        dims: [0; 4],
        data: std::ptr::null_mut(),
        numel: 0,
    };
}

fn validate_shape(label: &str, dims: &[u32], data_len: usize) -> Result<([u32; 4], u32), String> {
    if dims.is_empty() || dims.len() > 4 {
        return Err(format!("{label}: rank {} out of range 1..=4", dims.len()));
    }
    let mut out = [0u32; 4];
    let mut prod = 1usize;
    for (i, &d) in dims.iter().enumerate() {
        if d == 0 {
            return Err(format!("{label}: dim[{i}] must be non-zero"));
        }
        prod = prod
            .checked_mul(d as usize)
            .ok_or_else(|| format!("{label}: shape product overflow"))?;
        out[i] = d;
    }
    if prod != data_len {
        return Err(format!(
            "{label}: data len {data_len} != shape product {prod}"
        ));
    }
    Ok((out, dims.len() as u32))
}

enum InputData<'a> {
    F16(&'a [u16]),
    F32(&'a [f32]),
}

enum OutputData<'a> {
    F16(&'a mut [u16]),
    F32(&'a mut [f32]),
}

/// Lifetime-bound read-only CoreML input tensor.
///
/// Cannot outlive its borrowed name or data slice:
///
/// ```compile_fail
/// use voice_apple_coreml::CoreMlInput;
/// let dangling = {
///     let data = vec![0u16; 4];
///     CoreMlInput::f16(c"x", &[1, 4], &data).unwrap()
/// };
/// let _ = dangling;
/// ```
pub struct CoreMlInput<'a> {
    name: &'a CStr,
    dims: [u32; 4],
    rank: u32,
    data: InputData<'a>,
}

impl<'a> CoreMlInput<'a> {
    pub fn f16(name: &'a CStr, dims: &[u32], data: &'a [u16]) -> Result<Self, String> {
        let (d, rank) = validate_shape("CoreMlInput::f16", dims, data.len())?;
        Ok(Self {
            name,
            dims: d,
            rank,
            data: InputData::F16(data),
        })
    }

    pub fn f32(name: &'a CStr, dims: &[u32], data: &'a [f32]) -> Result<Self, String> {
        let (d, rank) = validate_shape("CoreMlInput::f32", dims, data.len())?;
        Ok(Self {
            name,
            dims: d,
            rank,
            data: InputData::F32(data),
        })
    }

    #[cfg(target_vendor = "apple")]
    fn to_raw(&self) -> BbCmlTensorIn {
        let (dtype, data, numel) = match self.data {
            InputData::F16(s) => (DTYPE_F16, s.as_ptr() as *const c_void, s.len()),
            InputData::F32(s) => (DTYPE_F32, s.as_ptr() as *const c_void, s.len()),
        };
        BbCmlTensorIn {
            name: self.name.as_ptr(),
            dtype,
            rank: self.rank,
            dims: self.dims,
            data,
            numel,
        }
    }

    #[cfg(not(target_vendor = "apple"))]
    fn _inspect(&self) -> (&CStr, u32, [u32; 4], i32, usize) {
        let (dtype, numel) = match self.data {
            InputData::F16(s) => (DTYPE_F16, s.len()),
            InputData::F32(s) => (DTYPE_F32, s.len()),
        };
        (self.name, self.rank, self.dims, dtype, numel)
    }
}

/// Lifetime-bound exclusively mutable CoreML output tensor.
///
/// Immutable slices cannot be passed as outputs:
///
/// ```compile_fail
/// use voice_apple_coreml::CoreMlOutput;
/// let data = vec![0u16; 4];
/// let _bad = CoreMlOutput::f16(c"y", &[1, 4], &data).unwrap();
/// ```
///
/// Cannot outlive its borrowed mutable buffer:
///
/// ```compile_fail
/// use voice_apple_coreml::CoreMlOutput;
/// let dangling = {
///     let mut data = vec![0u16; 4];
///     CoreMlOutput::f16(c"y", &[1, 4], &mut data).unwrap()
/// };
/// let _ = dangling;
/// ```
pub struct CoreMlOutput<'a> {
    name: &'a CStr,
    dims: [u32; 4],
    rank: u32,
    data: OutputData<'a>,
}

impl<'a> CoreMlOutput<'a> {
    pub fn f16(name: &'a CStr, dims: &[u32], data: &'a mut [u16]) -> Result<Self, String> {
        let (d, rank) = validate_shape("CoreMlOutput::f16", dims, data.len())?;
        Ok(Self {
            name,
            dims: d,
            rank,
            data: OutputData::F16(data),
        })
    }

    pub fn f32(name: &'a CStr, dims: &[u32], data: &'a mut [f32]) -> Result<Self, String> {
        let (d, rank) = validate_shape("CoreMlOutput::f32", dims, data.len())?;
        Ok(Self {
            name,
            dims: d,
            rank,
            data: OutputData::F32(data),
        })
    }

    #[cfg(target_vendor = "apple")]
    fn as_raw_mut(&mut self) -> BbCmlTensorOut {
        let (dtype, data, numel) = match &mut self.data {
            OutputData::F16(s) => (DTYPE_F16, s.as_mut_ptr() as *mut c_void, s.len()),
            OutputData::F32(s) => (DTYPE_F32, s.as_mut_ptr() as *mut c_void, s.len()),
        };
        BbCmlTensorOut {
            name: self.name.as_ptr(),
            dtype,
            rank: self.rank,
            dims: self.dims,
            data,
            numel,
        }
    }

    #[cfg(not(target_vendor = "apple"))]
    fn _inspect(&self) -> (&CStr, u32, [u32; 4], i32, usize) {
        let (dtype, numel) = match &self.data {
            OutputData::F16(s) => (DTYPE_F16, s.len()),
            OutputData::F32(s) => (DTYPE_F32, s.len()),
        };
        (self.name, self.rank, self.dims, dtype, numel)
    }
}

#[cfg(target_vendor = "apple")]
extern "C" {
    fn bb_coreml_open(
        mlmodelc_path: *const c_char,
        fn_name: *const c_char,
        compute_units: i32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut c_void;
    fn bb_coreml_close(handle: *mut c_void);
    fn bb_coreml_predict(
        handle: *mut c_void,
        ins: *const BbCmlTensorIn,
        n_ins: usize,
        outs: *mut BbCmlTensorOut,
        n_outs: usize,
        timing_out: *mut CoreMlPredictTiming,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn bb_coreml_compute_plan_audit(
        mlmodelc_path: *const c_char,
        fn_name: *const c_char,
        compute_units: i32,
        out_summary: *mut CoreMlPlanSummary,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn bb_apple_thermal_state() -> i32;
    fn bb_coreml_ane_available() -> i32;
}

/// Owned handle to a compiled CoreML `.mlmodelc` model (single-function or named function).
///
/// Serializes all predictions through an internal `Mutex<()>` so `CoreMlModel` is genuinely
/// `Send + Sync` by construction regardless of caller synchronization.
pub struct CoreMlModel {
    #[cfg(target_vendor = "apple")]
    handle: *mut c_void,
    predict_lock: Mutex<()>,
    #[cfg(target_vendor = "apple")]
    perf: Option<crate::perf::CoreMlModelPerf>,
}

// Safety: `handle` is exclusively owned, closed in `Drop`, and every prediction call is
// serialized under `predict_lock`.
unsafe impl Send for CoreMlModel {}
unsafe impl Sync for CoreMlModel {}

#[cfg(not(target_vendor = "apple"))]
fn unsupported_err() -> TtsError {
    TtsError::InvalidModel("CoreML backend is only supported on Apple Silicon (macOS/iOS)".into())
}

impl CoreMlModel {
    fn run_serialized<R>(&self, f: impl FnOnce() -> Result<R, String>) -> Result<R, String> {
        let _guard = self
            .predict_lock
            .lock()
            .map_err(|_| "CoreML predict lock poisoned".to_string())?;
        f()
    }

    pub fn open(
        mlmodelc_path: &Path,
        fn_name: Option<&str>,
        compute_units: CoreMlComputeUnits,
    ) -> Result<Self, TtsError> {
        Self::open_inner(mlmodelc_path, fn_name, compute_units, None).map(|(m, _)| m)
    }

    /// Open a compiled `.mlmodelc` model and attach short-lock `BellbirdPerf v2` telemetry
    /// (`ev=coreml_open` on success and periodic/drop `ev=coreml_stat` flushes).
    pub fn open_tagged(
        mlmodelc_path: &Path,
        fn_name: Option<&str>,
        compute_units: CoreMlComputeUnits,
        sg: &str,
        role: &'static str,
    ) -> Result<Self, TtsError> {
        let (model, open_ev) =
            Self::open_tagged_deferred(mlmodelc_path, fn_name, compute_units, sg, role)?;
        if let Some(ev) = open_ev {
            ev.emit();
        }
        Ok(model)
    }

    /// Open a tagged CoreML model and return the deferred `ev=coreml_open` payload so callers
    /// holding a mutex (such as `LazyCoreMlFn::open_mu`) can emit strictly after unlocking.
    pub fn open_tagged_deferred(
        mlmodelc_path: &Path,
        fn_name: Option<&str>,
        compute_units: CoreMlComputeUnits,
        sg: &str,
        role: &'static str,
    ) -> Result<(Self, Option<crate::perf::CoreMlOpenEvent>), TtsError> {
        Self::open_inner(mlmodelc_path, fn_name, compute_units, Some((sg, role)))
    }

    fn open_inner(
        mlmodelc_path: &Path,
        fn_name: Option<&str>,
        compute_units: CoreMlComputeUnits,
        tag: Option<(&str, &'static str)>,
    ) -> Result<(Self, Option<crate::perf::CoreMlOpenEvent>), TtsError> {
        #[cfg(target_vendor = "apple")]
        {
            let t0 = tag.map(|_| std::time::Instant::now());
            let path_str = mlmodelc_path.to_str().ok_or_else(|| {
                TtsError::InvalidModel(format!("non-UTF8 CoreML path: {}", mlmodelc_path.display()))
            })?;
            let c_path = CString::new(path_str)
                .map_err(|_| TtsError::InvalidModel("NUL byte in CoreML path".into()))?;
            let c_fn = match fn_name {
                Some(f) => Some(
                    CString::new(f)
                        .map_err(|_| TtsError::InvalidModel("NUL byte in CoreML function".into()))?,
                ),
                None => None,
            };
            let mut err_buf = [0 as c_char; 512];
            let handle = unsafe {
                bb_coreml_open(
                    c_path.as_ptr(),
                    c_fn.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                    compute_units.as_raw(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if handle.is_null() {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err(TtsError::Internal(format!(
                    "CoreML open {} (fn={fn_name:?}): {msg}",
                    mlmodelc_path.display()
                )));
            }
            let (perf, open_ev) = match tag {
                Some((sg, role)) => {
                    let open_ms = t0.map_or(0.0, |s| s.elapsed().as_secs_f64() * 1000.0);
                    let ev = voice_runtime::diagnostics::enabled().then(|| {
                        crate::perf::CoreMlOpenEvent::new(sg, fn_name, compute_units, open_ms)
                    });
                    (
                        Some(crate::perf::CoreMlModelPerf::new(
                            sg,
                            role,
                            compute_units,
                            fn_name,
                        )),
                        ev,
                    )
                }
                None => (None, None),
            };
            Ok((
                Self {
                    handle,
                    predict_lock: Mutex::new(()),
                    perf,
                },
                open_ev,
            ))
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (mlmodelc_path, fn_name, compute_units, tag);
            Err(unsupported_err())
        }
    }

    /// Execute prediction and record timing into the short-lock accumulator WITHOUT emitting.
    /// Call [`Self::flush_perf_if_due`] after releasing any outer caller mutex.
    pub fn predict_no_flush(
        &self,
        ins: &[CoreMlInput<'_>],
        outs: &mut [CoreMlOutput<'_>],
    ) -> Result<CoreMlPredictTiming, String> {
        let timing = self.run_serialized(|| {
            #[cfg(target_vendor = "apple")]
            {
                let mut err_buf = [0 as c_char; 512];
                let mut timing = CoreMlPredictTiming::default();
                let rc = if ins.len() <= MAX_STACK_IO && outs.len() <= MAX_STACK_IO {
                    let mut raw_ins = [BbCmlTensorIn::EMPTY; MAX_STACK_IO];
                    let mut raw_outs = [BbCmlTensorOut::EMPTY; MAX_STACK_IO];
                    for (dst, src) in raw_ins.iter_mut().zip(ins.iter()) {
                        *dst = src.to_raw();
                    }
                    for (dst, src) in raw_outs.iter_mut().zip(outs.iter_mut()) {
                        *dst = src.as_raw_mut();
                    }
                    unsafe {
                        bb_coreml_predict(
                            self.handle,
                            raw_ins.as_ptr(),
                            ins.len(),
                            raw_outs.as_mut_ptr(),
                            outs.len(),
                            &mut timing,
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    }
                } else {
                    let raw_ins: Vec<BbCmlTensorIn> = ins.iter().map(CoreMlInput::to_raw).collect();
                    let mut raw_outs: Vec<BbCmlTensorOut> =
                        outs.iter_mut().map(CoreMlOutput::as_raw_mut).collect();
                    unsafe {
                        bb_coreml_predict(
                            self.handle,
                            raw_ins.as_ptr(),
                            raw_ins.len(),
                            raw_outs.as_mut_ptr(),
                            raw_outs.len(),
                            &mut timing,
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    }
                };
                if rc != 0 {
                    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                        .to_string_lossy()
                        .into_owned();
                    return Err(format!("CoreML predict rc={rc}: {msg}"));
                }
                Ok(timing)
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                for inp in ins {
                    let _ = inp._inspect();
                }
                for out in outs.iter() {
                    let _ = out._inspect();
                }
                Err(unsupported_err().to_string())
            }
        })?;
        #[cfg(target_vendor = "apple")]
        if let Some(ref perf) = self.perf {
            perf.record_deferred(timing);
        }
        Ok(timing)
    }

    /// Flush accumulated `ev=coreml_stat` telemetry if `FLUSH_INTERVAL` calls have been recorded.
    /// Must NOT be called while holding any caller mutex.
    pub fn flush_perf_if_due(&self) {
        #[cfg(target_vendor = "apple")]
        if let Some(ref perf) = self.perf {
            perf.flush_if_due();
        }
    }

    pub fn predict(
        &self,
        ins: &[CoreMlInput<'_>],
        outs: &mut [CoreMlOutput<'_>],
    ) -> Result<CoreMlPredictTiming, String> {
        let timing = self.predict_no_flush(ins, outs)?;
        self.flush_perf_if_due();
        Ok(timing)
    }

    /// Run a static `MLComputePlan` audit on a compiled `.mlmodelc` directory.
    pub fn audit_compute_plan(
        mlmodelc_path: &Path,
        fn_name: Option<&str>,
        compute_units: CoreMlComputeUnits,
    ) -> Result<CoreMlPlanSummary, TtsError> {
        #[cfg(target_vendor = "apple")]
        {
            let path_str = mlmodelc_path.to_str().ok_or_else(|| {
                TtsError::InvalidModel(format!("non-UTF8 CoreML path: {}", mlmodelc_path.display()))
            })?;
            let c_path = CString::new(path_str)
                .map_err(|_| TtsError::InvalidModel("NUL byte in CoreML path".into()))?;
            let c_fn = match fn_name {
                Some(f) => Some(
                    CString::new(f)
                        .map_err(|_| TtsError::InvalidModel("NUL byte in CoreML function".into()))?,
                ),
                None => None,
            };
            let mut summary = CoreMlPlanSummary::default();
            let mut err_buf = [0 as c_char; 512];
            let rc = unsafe {
                bb_coreml_compute_plan_audit(
                    c_path.as_ptr(),
                    c_fn.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                    compute_units.as_raw(),
                    &mut summary,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err(TtsError::Internal(format!(
                    "CoreML compute plan audit {} (rc={rc}): {msg}",
                    mlmodelc_path.display()
                )));
            }
            Ok(summary)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (mlmodelc_path, fn_name, compute_units);
            Err(unsupported_err())
        }
    }
}

#[cfg(target_vendor = "apple")]
impl Drop for CoreMlModel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { bb_coreml_close(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Map Apple `NSProcessInfoThermalState` raw integer (`0=Nominal, 1=Fair, 2=Serious, 3=Critical`)
/// to Bellbird [`ThermalLevel`].
pub const fn map_apple_thermal_state(raw: i32) -> ThermalLevel {
    match raw {
        0 => ThermalLevel::None,
        1 => ThermalLevel::Light,
        2 => ThermalLevel::Moderate,
        3 => ThermalLevel::Critical,
        _ => ThermalLevel::None,
    }
}

/// Query live Apple `NSProcessInfo.processInfo.thermalState` mapped to Bellbird [`ThermalLevel`].
pub fn query_apple_thermal_level() -> ThermalLevel {
    #[cfg(target_vendor = "apple")]
    {
        map_apple_thermal_state(unsafe { bb_apple_thermal_state() })
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        ThermalLevel::None
    }
}

/// Read-only self-probe confirming a physical Apple Neural Engine is present in
/// `[MLModel availableComputeDevices]`. Returns `false` on simulators and non-Apple targets.
pub fn is_apple_ane_available() -> bool {
    #[cfg(target_vendor = "apple")]
    {
        unsafe { bb_coreml_ane_available() != 0 }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn thermal_mapping_matches_apple_semantics() {
        assert_eq!(map_apple_thermal_state(0), ThermalLevel::None);
        assert_eq!(map_apple_thermal_state(1), ThermalLevel::Light);
        assert_eq!(map_apple_thermal_state(2), ThermalLevel::Moderate);
        assert_eq!(map_apple_thermal_state(3), ThermalLevel::Critical);
        assert_eq!(map_apple_thermal_state(99), ThermalLevel::None);
    }

    #[test]
    fn tensor_constructors_validate_rank_zero_dims_and_numel() {
        let data = [0u16; 8];
        assert!(CoreMlInput::f16(c"x", &[1, 2, 1, 4], &data).is_ok());
        assert!(CoreMlInput::f16(c"x", &[], &data).is_err());
        assert!(CoreMlInput::f16(c"x", &[1, 1, 1, 2, 4], &data).is_err());
        assert!(CoreMlInput::f16(c"x", &[0, 8], &data).is_err());
        assert!(CoreMlInput::f16(c"x", &[2, 2], &data).is_err());

        let mut out = [0.0f32; 6];
        assert!(CoreMlOutput::f32(c"y", &[2, 3], &mut out).is_ok());
        assert!(CoreMlOutput::f32(c"y", &[2, 4], &mut out).is_err());
    }

    #[test]
    fn coreml_model_serializes_concurrent_calls() {
        assert_send_sync::<CoreMlModel>();
        let model = Arc::new(CoreMlModel {
            #[cfg(target_vendor = "apple")]
            handle: std::ptr::null_mut(),
            predict_lock: Mutex::new(()),
            #[cfg(target_vendor = "apple")]
            perf: None,
        });
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let m = Arc::clone(&model);
            let cur = Arc::clone(&in_flight);
            let peak = Arc::clone(&max_in_flight);
            handles.push(std::thread::spawn(move || {
                for _ in 0..8 {
                    let _ = m.run_serialized(|| {
                        let now = cur.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(now, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(1));
                        cur.fetch_sub(1, Ordering::SeqCst);
                        Ok(())
                    });
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(max_in_flight.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn compute_units_default_is_ane_and_plan_summary_distinguishes_weights() {
        assert_eq!(
            CoreMlComputeUnits::default(),
            CoreMlComputeUnits::CpuAndNeuralEngine
        );
        assert_eq!(CoreMlComputeUnits::CpuAndNeuralEngine.as_raw(), 1);
        assert_eq!(CoreMlComputeUnits::CpuAndGpu.as_raw(), 2);
        let empty = CoreMlPlanSummary::default();
        assert_eq!(empty.ane_op_fraction(), 0.0);
        assert!(!empty.used_cost_weights());
        let sample = CoreMlPlanSummary {
            total_ops: 10,
            ane_ops: 9,
            gpu_ops: 1,
            cpu_ops: 0,
            other_ops: 0,
            ane_cost_fraction: 0.95,
            used_cost_weights: 1,
            _pad: [0; 7],
        };
        assert!(sample.used_cost_weights());
        assert!((sample.ane_op_fraction() - 0.9).abs() < 1e-12);
    }

    #[cfg(not(target_vendor = "apple"))]
    #[test]
    fn non_apple_stubs_fail_closed() {
        assert!(!is_apple_ane_available());
        assert_eq!(query_apple_thermal_level(), ThermalLevel::None);
        assert!(CoreMlModel::open(
            Path::new("dummy.mlmodelc"),
            None,
            CoreMlComputeUnits::CpuAndNeuralEngine
        )
        .is_err());
        assert!(CoreMlModel::audit_compute_plan(
            Path::new("dummy.mlmodelc"),
            None,
            CoreMlComputeUnits::CpuAndNeuralEngine
        )
        .is_err());
    }
}
