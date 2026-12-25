//! Model-agnostic fault taxonomy and bounded numeric error-code parsing.
//!
//! [`FaultKind`] is the canonical cross-model fault taxonomy shared with
//! `voice_runtime::diagnostics` (`BellbirdPerf v2`). Faults are strictly numeric,
//! closed-set records that never carry arbitrary text, paths, or user input across FFI.

use super::Op;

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

impl FaultKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::PluginRuntime => "plugin_runtime",
            Self::PluginIo => "plugin_io",
            Self::PluginUnsup => "plugin_unsup",
            Self::PluginInvalid => "plugin_invalid",
            Self::NonFinite => "non_finite",
            Self::BackendPoisoned => "backend_poisoned",
            Self::RecoveryExhausted => "recovery_exhausted",
            Self::NpuSsr => "npu_ssr",
            Self::OpenFailed => "open_failed",
            Self::Internal => "internal",
        }
    }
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
    if len < bytes.len() && (bytes[len].is_ascii_alphanumeric() || bytes[len] == b'_') {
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
    for needle in ["error code:", "error_code=", "qnn error handle:"] {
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

    /// Classify an `open_with_perf` error after stripping the untrusted `subgraph_id`
    /// from the `voice_accel_open_v3(<id>)` prefix so it cannot spoof kind, `rc`, or `vendor`.
    pub fn from_open_error_message(subgraph_id: &str, msg: &str) -> Self {
        let stripped;
        let text = if !subgraph_id.is_empty() {
            let prefix = format!("voice_accel_open_v3({subgraph_id})");
            if let Some(rest) = msg.strip_prefix(&prefix) {
                stripped = format!("voice_accel_open_v3(){rest}");
                stripped.as_str()
            } else {
                msg
            }
        } else {
            msg
        };
        Self::from_error_message(None, text)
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
