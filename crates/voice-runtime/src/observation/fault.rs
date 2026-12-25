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

    /// Classify an `open_with_perf` error strictly from its trusted framing so echoed
    /// `subgraph_id` text, paths, or pre-plugin HAL validation failures cannot spoof fields.
    pub fn from_open_error_message(subgraph_id: &str, msg: &str) -> Self {
        let failed_prefix = format!("voice_accel_open_v3({subgraph_id}) failed (rc=");
        if let Some(after_rc) = msg.strip_prefix(&failed_prefix) {
            let (rc_str, raw_detail) = after_rc.split_once("): ").unwrap_or((after_rc, ""));
            let rc_abs = rc_str
                .strip_prefix('-')
                .and_then(|s| parse_bounded_digits(s, 3, 999))
                .unwrap_or(0) as u16;
            if rc_abs != 4
                || raw_detail.starts_with("[E_DANGLING_CTX]")
                || raw_detail.starts_with("voice_accel_open_v3:")
                || raw_detail.starts_with("voice_accel_prepare_cache_v3:")
            {
                return Self { kind: FaultKind::OpenFailed, op: None, rc_abs, vendor_code: 0 };
            }
            let inner = format!("voice_accel_open_v3({subgraph_id})");
            let detail = raw_detail
                .strip_prefix(&inner)
                .and_then(|s| s.strip_prefix(": ").or_else(|| s.strip_prefix(':')).or_else(|| s.strip_prefix(' ')))
                .unwrap_or(raw_detail);
            if detail.starts_with("missing precompiled context ")
                || detail.starts_with("failed to hash source ONNX graph:")
            {
                return Self { kind: FaultKind::OpenFailed, op: None, rc_abs, vendor_code: 0 };
            }
            let vendor_code = parse_vendor_error_code(detail);
            let kind = if detail.contains("SSR detected")
                || detail.contains("NPU crashed")
                || vendor_code == 1007
            {
                FaultKind::NpuSsr
            } else if detail.contains("non-finite") || detail.contains("Non-finite") {
                FaultKind::NonFinite
            } else {
                FaultKind::OpenFailed
            };
            return Self { kind, op: None, rc_abs, vendor_code };
        }
        if msg == format!("voice_accel_open_v3({subgraph_id}) returned OK with NULL handle") {
            return Self { kind: FaultKind::OpenFailed, op: None, rc_abs: 0, vendor_code: 0 };
        }
        Self { kind: FaultKind::PluginInvalid, op: None, rc_abs: 0, vendor_code: 0 }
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
