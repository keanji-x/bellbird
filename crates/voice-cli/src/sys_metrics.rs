//! Shared process RSS and battery/thermal telemetry helpers for `voice-cli`.

pub(crate) fn read_peak_rss_mb() -> f64 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return kb / 1024.0;
                        }
                    }
                }
            }
        }
    }
    0.0
}

pub(crate) fn read_vm_rss_mb() -> f64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb: f64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

pub(crate) fn read_battery_temp_c() -> Option<f64> {
    for path in &[
        "/sys/class/power_supply/battery/temp",
        "/sys/class/thermal/thermal_zone0/temp",
    ] {
        if let Ok(raw) = std::fs::read_to_string(path) {
            if let Ok(v) = raw.trim().parse::<f64>() {
                return Some(if v > 1000.0 {
                    v / 1000.0
                } else if v > 100.0 {
                    v / 10.0
                } else {
                    v
                });
            }
        }
    }
    None
}
