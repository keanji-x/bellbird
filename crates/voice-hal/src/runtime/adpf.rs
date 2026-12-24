//! Dynamic Android ADPF (`APerformanceHintManager`) & Thermal Headroom (`AThermalManager`) bridge.
//!
//! Uses `dlopen("libandroid.so") + dlsym` on Android so `libvoice_engine.so` keeps zero extra
//! `DT_NEEDED` dependencies and remains binary-compatible down to Android API 31 while
//! transparently enabling ADPF Hint Sessions on Android 13+ (API 33+) and Predictive Thermal
//! Headroom on Android 12+ (API 31+). On non-Android hosts, all calls are zero-cost no-ops.

/// Predictive thermal headroom reading (`0.0` = cool, `>= 1.0` = throttling imminent/active).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalHeadroom {
    pub value: f32,
}

impl ThermalHeadroom {
    #[cfg(any(target_os = "android", test))]
    fn from_sample(value: f32) -> Option<Self> {
        (value.is_finite() && value >= 0.0).then_some(Self { value })
    }

    /// True when the OS predicts thermal throttling is approaching and the engine should
    /// proactively shift to Perf-only Eco mode before OEM daemons hard-slash clocks.
    #[inline]
    pub fn should_prefer_eco(&self) -> bool {
        self.value.is_finite() && self.value >= 0.80
    }

    /// True when throttling is severe/imminent and concurrency should step down.
    #[inline]
    pub fn is_hot(&self) -> bool {
        self.value.is_finite() && self.value >= 0.95
    }
}

#[cfg(target_os = "android")]
mod imp {
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use super::ThermalHeadroom;

    type GetHintManagerFn = unsafe extern "C" fn() -> *mut c_void;
    type CreateSessionFn =
        unsafe extern "C" fn(*mut c_void, *const i32, usize, i64) -> *mut c_void;
    type UpdateTargetFn = unsafe extern "C" fn(*mut c_void, i64) -> c_int;
    type ReportActualFn = unsafe extern "C" fn(*mut c_void, i64) -> c_int;
    type CloseSessionFn = unsafe extern "C" fn(*mut c_void);

    type AcquireThermalFn = unsafe extern "C" fn() -> *mut c_void;
    type GetStatusFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type GetHeadroomFn = unsafe extern "C" fn(*mut c_void, c_int) -> f32;

    struct AndroidAdpfFns {
        get_hint_manager: Option<GetHintManagerFn>,
        create_session: Option<CreateSessionFn>,
        update_target: Option<UpdateTargetFn>,
        report_actual: Option<ReportActualFn>,
        close_session: Option<CloseSessionFn>,
        acquire_thermal: Option<AcquireThermalFn>,
        get_status: Option<GetStatusFn>,
        get_headroom: Option<GetHeadroomFn>,
    }

    unsafe impl Send for AndroidAdpfFns {}
    unsafe impl Sync for AndroidAdpfFns {}

    fn load_fns() -> &'static AndroidAdpfFns {
        static FNS: OnceLock<AndroidAdpfFns> = OnceLock::new();
        FNS.get_or_init(|| unsafe {
            let handle = libc::dlopen(
                b"libandroid.so\0".as_ptr() as *const c_char,
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            );
            if handle.is_null() {
                return AndroidAdpfFns {
                    get_hint_manager: None,
                    create_session: None,
                    update_target: None,
                    report_actual: None,
                    close_session: None,
                    acquire_thermal: None,
                    get_status: None,
                    get_headroom: None,
                };
            }
            let sym = |name: &[u8]| -> *mut c_void {
                libc::dlsym(handle, name.as_ptr() as *const c_char)
            };
            let p_get = sym(b"APerformanceHint_getManager\0");
            let p_create = sym(b"APerformanceHint_createSession\0");
            let p_update = sym(b"APerformanceHint_updateTargetWorkDuration\0");
            let p_report = sym(b"APerformanceHint_reportActualWorkDuration\0");
            let p_close = sym(b"APerformanceHint_closeSession\0");
            let p_thm_acq = sym(b"AThermal_acquireManager\0");
            let p_thm_status = sym(b"AThermal_getCurrentThermalStatus\0");
            let p_thm_head = sym(b"AThermal_getThermalHeadroom\0");

            AndroidAdpfFns {
                get_hint_manager: (!p_get.is_null()).then(|| std::mem::transmute(p_get)),
                create_session: (!p_create.is_null()).then(|| std::mem::transmute(p_create)),
                update_target: (!p_update.is_null()).then(|| std::mem::transmute(p_update)),
                report_actual: (!p_report.is_null()).then(|| std::mem::transmute(p_report)),
                close_session: (!p_close.is_null()).then(|| std::mem::transmute(p_close)),
                acquire_thermal: (!p_thm_acq.is_null()).then(|| std::mem::transmute(p_thm_acq)),
                get_status: (!p_thm_status.is_null()).then(|| std::mem::transmute(p_thm_status)),
                get_headroom: (!p_thm_head.is_null()).then(|| std::mem::transmute(p_thm_head)),
            }
        })
    }

    struct ThermalCache {
        manager: usize, // *mut c_void stored as usize for Send
        last_query: Option<Instant>,
        last_value: Option<ThermalHeadroom>,
        last_status: Option<(Instant, Option<u8>)>,
    }

    fn thermal_cache() -> Option<std::sync::MutexGuard<'static, ThermalCache>> {
        static CACHE: OnceLock<Mutex<ThermalCache>> = OnceLock::new();
        let acquire = load_fns().acquire_thermal?;
        let cache = CACHE.get_or_init(|| {
            let mgr = unsafe { acquire() };
            Mutex::new(ThermalCache {
                manager: mgr as usize,
                last_query: None,
                last_value: None,
                last_status: None,
            })
        });
        let guard = cache.lock().ok()?;
        (guard.manager != 0).then_some(guard)
    }

    /// CLI/standalone users have no PowerManager listener. Dynamic binding
    /// keeps API 28/29 devices usable when Android's native API is absent.
    pub fn query_thermal_status() -> Option<u8> {
        let get = load_fns().get_status?;
        let mut guard = thermal_cache()?;
        if let Some((when, value)) = guard.last_status {
            if when.elapsed() < Duration::from_secs(1) {
                return value;
            }
        }
        let status = unsafe { get(guard.manager as *mut c_void) };
        let value = (0..=6).contains(&status).then_some(status as u8);
        guard.last_status = Some((Instant::now(), value));
        value
    }

    pub fn query_thermal_headroom(forecast_secs: i32) -> Option<ThermalHeadroom> {
        let get_headroom = load_fns().get_headroom?;
        let mut guard = thermal_cache()?;
        // Android recommends polling getThermalHeadroom no more frequently than once every ~10s.
        if let Some(prev) = guard.last_query {
            if prev.elapsed() < Duration::from_secs(10) {
                return guard.last_value;
            }
        }
        let secs = forecast_secs.clamp(0, 60) as c_int;
        let val = unsafe { get_headroom(guard.manager as *mut c_void, secs) };
        guard.last_query = Some(Instant::now());
        // An unsuccessful refresh invalidates the previous prediction. Keeping it
        // through repeated NaNs can make a cold (or hot) sample last indefinitely.
        guard.last_value = super::ThermalHeadroom::from_sample(val);
        guard.last_value
    }

    pub struct AdpfHintSession {
        session: *mut c_void,
        update_target: Option<UpdateTargetFn>,
        report_actual: ReportActualFn,
        close_session: CloseSessionFn,
    }

    unsafe impl Send for AdpfHintSession {}

    impl AdpfHintSession {
        pub fn try_new(tids: &[i32], target_duration: Duration) -> Option<Self> {
            if tids.is_empty() {
                return None;
            }
            let fns = load_fns();
            let (get_mgr, create, report, close) = (
                fns.get_hint_manager?,
                fns.create_session?,
                fns.report_actual?,
                fns.close_session?,
            );
            let target_ns = target_duration.as_nanos().clamp(1_000_000, 10_000_000_000) as i64;
            let mgr = unsafe { get_mgr() };
            if mgr.is_null() {
                return None;
            }
            let session = unsafe { create(mgr, tids.as_ptr(), tids.len(), target_ns) };
            if session.is_null() {
                return None;
            }
            Some(Self {
                session,
                update_target: fns.update_target,
                report_actual: report,
                close_session: close,
            })
        }

        #[inline]
        pub fn update_target(&self, target_duration: Duration) {
            if let Some(f) = self.update_target {
                let target_ns = target_duration.as_nanos().clamp(1_000_000, 10_000_000_000) as i64;
                unsafe {
                    let _ = f(self.session, target_ns);
                }
            }
        }

        #[inline]
        pub fn report_actual(&self, actual_duration: Duration) {
            let actual_ns = actual_duration.as_nanos().clamp(100_000, 30_000_000_000) as i64;
            unsafe {
                let _ = (self.report_actual)(self.session, actual_ns);
            }
        }
    }

    impl Drop for AdpfHintSession {
        fn drop(&mut self) {
            if !self.session.is_null() {
                unsafe {
                    (self.close_session)(self.session);
                }
                self.session = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(not(target_os = "android"))]
mod imp {
    use std::time::Duration;

    use super::ThermalHeadroom;

    pub fn query_thermal_headroom(_forecast_secs: i32) -> Option<ThermalHeadroom> {
        None
    }

    pub struct AdpfHintSession;

    impl AdpfHintSession {
        pub fn try_new(_tids: &[i32], _target_duration: Duration) -> Option<Self> {
            None
        }

        #[inline]
        pub fn update_target(&self, _target_duration: Duration) {}

        #[inline]
        pub fn report_actual(&self, _actual_duration: Duration) {}
    }
}

pub use imp::AdpfHintSession;
#[cfg(target_os = "android")]
pub use imp::query_thermal_status;

/// Query predictive OS thermal headroom (rate-limited to <= 1 query / 10s per Android guidance).
#[inline]
pub fn query_thermal_headroom(forecast_secs: i32) -> Option<ThermalHeadroom> {
    imp::query_thermal_headroom(forecast_secs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn unavailable_headroom_invalidates_prediction() {
        for value in [-1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(ThermalHeadroom::from_sample(value), None);
        }
        assert!(ThermalHeadroom::from_sample(1.1).unwrap().is_hot());
    }

    #[test]
    fn thermal_headroom_thresholds_behave_consistently() {
        assert!(!ThermalHeadroom { value: 0.45 }.should_prefer_eco());
        assert!(ThermalHeadroom { value: 0.82 }.should_prefer_eco());
        assert!(!ThermalHeadroom { value: 0.82 }.is_hot());
        assert!(ThermalHeadroom { value: 0.98 }.is_hot());
        assert!(!ThermalHeadroom { value: f32::NAN }.should_prefer_eco());
    }

    #[test]
    fn adpf_host_fallback_is_safe_noop() {
        assert!(AdpfHintSession::try_new(&[1, 2], Duration::from_millis(50)).is_none());
        let _ = query_thermal_headroom(10);
    }
}
