// Pure C++17 BellbirdPerf v2 per-role QNN accumulator and Zero-PII formatters.
// Zero ONNX Runtime link dependency so host unit tests execute cleanly.
#pragma once

#include "../../common/cache_identity.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace voice_qnn {

struct RolePerfStat {
    bool initialized = false;
    bool emitted_once = false;
    uint32_t last_perf = 0u;
    int64_t last_emit_ms = 0;
    int64_t last_call_ms = 0;
    uint64_t delta_calls = 0u;
    uint64_t delta_ovr = 0u;
    uint64_t delta_run_us = 0u;
    uint64_t delta_bnd_us = 0u;
};

inline void reset_role_stat(RolePerfStat& s) noexcept {
    s = RolePerfStat{};
}

inline const char* role_stat_name(size_t role_idx) noexcept {
    switch (role_idx) {
        case 0u: return "pri";
        case 1u: return "pf16";
        default: return "aux";
    }
}

// Collapse single or paired (`ok/off`, `ok/fallback`, ...) htp_shared tags to the closed
// `BellbirdPerf v2` enum set: `ok`, `off`, or `fallback`.
inline const char* normalize_htp_shared_perf_tag(const std::string& raw) noexcept {
    if (raw == "ok") return "ok";
    if (raw == "off") return "off";
    if (raw == "fallback") return "fallback";
    if (raw.find("fallback") != std::string::npos) return "fallback";
    if (raw.find("ok") != std::string::npos) return "ok";
    return "off";
}

inline int format_qnn_open_line(
    char* buf,
    size_t cap,
    int64_t t_ms,
    const char* sg,
    const char* target,
    uint32_t init_perf,
    const char* htp_shared,
    uint32_t rpc_lat_ok,
    uint32_t share_ctx,
    uint32_t vtcm_mb,
    double open_ms
) noexcept {
    if (buf == nullptr || cap == 0u || sg == nullptr || target == nullptr || htp_shared == nullptr) {
        return -1;
    }
    char sg_buf[33];
    const char* safe_sg = sanitize_subgraph_id_buf(sg, sg_buf);
    const double safe_open_ms = (open_ms >= 0.0 && open_ms < 1e12) ? open_ms : 0.0;
    const int n = std::snprintf(
        buf, cap,
        "ev=qnn_open t_ms=%lld sg=%s target=%s init_perf=%u htp_shared=%s rpc_lat_ok=%u share_ctx=%u vtcm_mb=%u open_ms=%.2f",
        static_cast<long long>(t_ms),
        safe_sg,
        target,
        static_cast<unsigned>(init_perf),
        htp_shared,
        static_cast<unsigned>(rpc_lat_ok ? 1u : 0u),
        static_cast<unsigned>(share_ctx ? 1u : 0u),
        static_cast<unsigned>(vtcm_mb),
        safe_open_ms);
    return (n > 0 && static_cast<size_t>(n) < cap) ? n : -1;
}

inline int format_qnn_stat_line(
    char* buf,
    size_t cap,
    int64_t t_ms,
    const char* sg,
    const char* role,
    uint32_t init_perf,
    uint32_t perf,
    uint64_t calls,
    uint64_t ovr,
    uint64_t run_us,
    uint64_t bnd_us,
    const char* htp_shared
) noexcept {
    if (buf == nullptr || cap == 0u || sg == nullptr || role == nullptr || htp_shared == nullptr) {
        return -1;
    }
    char sg_buf[33];
    const char* safe_sg = sanitize_subgraph_id_buf(sg, sg_buf);
    const int n = std::snprintf(
        buf, cap,
        "ev=qnn_stat t_ms=%lld sg=%s role=%s init_perf=%u perf=%u calls=%llu ovr=%llu run_ms=%.2f bnd_ms=%.2f htp_shared=%s",
        static_cast<long long>(t_ms),
        safe_sg,
        role,
        static_cast<unsigned>(init_perf),
        static_cast<unsigned>(perf),
        static_cast<unsigned long long>(calls),
        static_cast<unsigned long long>(ovr),
        static_cast<double>(run_us) / 1000.0,
        static_cast<double>(bnd_us) / 1000.0,
        htp_shared);
    return (n > 0 && static_cast<size_t>(n) < cap) ? n : -1;
}

template <typename EmitFn>
inline void flush_role_stat(
    RolePerfStat& s,
    const char* sg,
    size_t role_idx,
    uint32_t init_perf,
    const char* htp_shared,
    int64_t now_ms,
    EmitFn&& emit
) noexcept {
    if (s.delta_calls == 0u) return;
    char buf[512];
    if (format_qnn_stat_line(
            buf, sizeof(buf), now_ms, sg, role_stat_name(role_idx),
            init_perf, s.last_perf, s.delta_calls, s.delta_ovr,
            s.delta_run_us, s.delta_bnd_us, htp_shared) > 0) {
        emit(buf);
    }
    s.delta_calls = 0u;
    s.delta_ovr = 0u;
    s.delta_run_us = 0u;
    s.delta_bnd_us = 0u;
    s.last_emit_ms = now_ms;
    s.emitted_once = true;
}

template <typename EmitFn>
inline void record_role_stat_step(
    RolePerfStat& s,
    const char* sg,
    size_t role_idx,
    uint32_t init_perf,
    const char* htp_shared,
    uint32_t perf_hint,
    uint64_t call_count,
    uint64_t ovr_count,
    uint64_t run_us,
    uint64_t bnd_us,
    int64_t now_ms,
    EmitFn&& emit
) noexcept {
    if (s.initialized && now_ms - s.last_call_ms > 500) {
        // Discard stale un-flushed tail deltas across an idle gap between capture sessions.
        reset_role_stat(s);
    }
    if (!s.initialized) {
        s.initialized = true;
        s.last_perf = perf_hint;
        s.last_emit_ms = now_ms;
    } else if (s.last_perf != perf_hint) {
        flush_role_stat(s, sg, role_idx, init_perf, htp_shared, now_ms, emit);
        s.last_perf = perf_hint;
    }
    s.last_call_ms = now_ms;
    s.delta_calls += (call_count > 0u) ? call_count : 1u;
    s.delta_ovr += ovr_count;
    s.delta_run_us += run_us;
    s.delta_bnd_us += bnd_us;
    if (s.delta_calls > 0u && (!s.emitted_once || now_ms - s.last_emit_ms >= 250)) {
        flush_role_stat(s, sg, role_idx, init_perf, htp_shared, now_ms, emit);
    }
}

}  // namespace voice_qnn
