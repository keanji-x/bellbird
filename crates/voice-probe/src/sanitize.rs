//! Strict privacy allowlist & redaction helpers for device probe reports.

fn looks_like_mac_address(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 17 {
        return false;
    }
    for win in bytes.windows(17) {
        let sep = win[2];
        if (sep == b':' || sep == b'-')
            && win[5] == sep
            && win[8] == sep
            && win[11] == sep
            && win[14] == sep
            && [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16]
                .iter()
                .all(|&i| win[i].is_ascii_hexdigit())
        {
            return true;
        }
    }
    false
}

fn looks_like_path_or_serial(s: &str) -> bool {
    // Reject filesystem path segments (e.g. `/sdcard/`, `/data/`, `/home/`, `/mnt/`, `C:\`)
    if s.contains(":/") || s.contains(":\\") || s.starts_with('/') || s.contains("/../") {
        return true;
    }
    // Any slash-separated path with >= 2 slashes (e.g. `a/b/c`)
    if s.bytes().filter(|&b| b == b'/').count() >= 2 {
        return true;
    }
    // Reject long opaque hex/numeric serial-like tokens (>= 15 digits or >= 16 hex chars)
    for tok in s.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.len() >= 15 && tok.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
        if tok.len() >= 16 && tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            return true;
        }
    }
    looks_like_mac_address(s)
}

/// Sanitize a display string BEFORE truncation: strip control chars, redact paths/MACs/serials.
pub fn sanitize_display(raw: &str, max_chars: usize) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|&ch| !ch.is_control())
        .collect();
    if cleaned.is_empty() {
        return String::new();
    }
    if looks_like_path_or_serial(&cleaned) {
        return "[redacted]".to_string();
    }
    cleaned.chars().take(max_chars).collect()
}

/// Sanitize a strict external identifier (e.g. `abi`, `android_release`): alphanumeric/dot/dash/underscore only,
/// no colons/paths/MACs/serials.
pub(super) fn sanitize_strict_ident(raw: &str, max_len: usize) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > max_len || looks_like_path_or_serial(trimmed) {
        return None;
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return None;
    }
    Some(trimmed.to_string())
}

/// Sanitize a strict identifier/token string (ASCII safe, no path separators, bounded length).
pub fn sanitize_token(raw: &str, max_len: usize) -> String {
    raw.trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':' | '+'))
        .take(max_len)
        .collect()
}
