// Model-agnostic graph I/O reflection, plan building, and hot-path validation
// helpers for the QNN HTP ABI v3 plugin (C++17, zero ORT dependency).
//
// Four execution modes are derived purely from reflected graph I/O:
//   - ExecMode::KvStateful:        inputs contain "k_in_0" (KV-cache autoregressive shard)
//   - ExecMode::RecurrentStateful: inputs contain FP16 "gdn_in", "k_in", "v_in" (multi-slot FP16 recurrent+KV)
//   - ExecMode::KvPairStateful:    inputs contain FP16 "k_in", "v_in" without "gdn_in" or "k_in_0" (paired draft/append KV)
//   - ExecMode::Stateless:         all other static float32 tensor graphs
#pragma once

#include "../common/cache_identity.h"
#include "voice_accel_plugin.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace voice_qnn {

struct TensorDesc {
    std::string          name;
    bool                 is_tensor = false;
    bool                 is_float32 = false;
    bool                 is_float16 = false;
    std::vector<int64_t> shape;
};

enum class ExecMode {
    Stateless,
    KvStateful,
    RecurrentStateful,
    KvPairStateful,
};

// ABI v3 `VoiceAccelRunParams::seq_pos` slot-packing contract for ExecMode::RecurrentStateful:
//   - bits [31:24] (top 8 bits):  logical state slot index (`slot_id`, 0..kRecurrentMaxSlots-1)
//   - bits [23:0]  (low 24 bits): contiguous sequence position (`pos`) within that slot
// Callers pass `pos == 0` to reset/start a slot, or `pos == slot.valid_len` to append strictly
// contiguously (no gaps, no implicit rewind). Packing preserves the frozen ABI v3 struct layout.
inline constexpr size_t   kRecurrentMaxSlots   = 4u;
inline constexpr uint32_t kRecurrentSlotShift  = 24u;
inline constexpr uint32_t kRecurrentSeqPosMask = 0x00FFFFFFu;

inline constexpr uint32_t recurrent_slot_id(uint32_t packed_seq_pos) {
    return packed_seq_pos >> kRecurrentSlotShift;
}

inline constexpr uint32_t recurrent_seq_pos(uint32_t packed_seq_pos) {
    return packed_seq_pos & kRecurrentSeqPosMask;
}

inline constexpr bool pack_recurrent_seq_pos(uint32_t slot_id, uint32_t pos, uint32_t* out_packed) {
    if (out_packed == nullptr || slot_id >= kRecurrentMaxSlots || pos > kRecurrentSeqPosMask) {
        return false;
    }
    *out_packed = (slot_id << kRecurrentSlotShift) | pos;
    return true;
}

inline constexpr bool recurrent_pos_contiguous(uint32_t pos, uint32_t valid_len) {
    return pos == 0u || pos == valid_len;
}

inline constexpr bool recurrent_pos_valid_with_override(
    uint32_t pos,
    uint32_t valid_len,
    bool     has_gdn_override
) {
    return has_gdn_override ? (pos <= valid_len) : recurrent_pos_contiguous(pos, valid_len);
}

// Zero stale FP16 KV tail `[pos .. valid_len)` across every head in layout `[kv_heads, max_seq, head_dim]`.
// Works identically on QnnHtpShared-backed and CPU-fallback buffers so rewound recurrent calls
// observe exact zeroed KV beyond `pos` without relying on finite attention-mask suppression.
inline bool zero_recurrent_kv_tail_u16(
    uint16_t* k_buf,
    uint16_t* v_buf,
    size_t    kv_heads,
    size_t    max_seq,
    size_t    head_dim,
    uint32_t  pos,
    uint32_t  valid_len
) noexcept {
    if (k_buf == nullptr || v_buf == nullptr || kv_heads == 0u || head_dim == 0u) return false;
    if (pos >= valid_len || static_cast<size_t>(valid_len) > max_seq) return false;
    const size_t tail_rows = static_cast<size_t>(valid_len - pos);
    if (tail_rows > std::numeric_limits<size_t>::max() / head_dim) return false;
    const size_t tail_elems = tail_rows * head_dim;
    if (tail_elems > std::numeric_limits<size_t>::max() / sizeof(uint16_t)) return false;
    if (max_seq > std::numeric_limits<size_t>::max() / head_dim) return false;
    const size_t head_stride = max_seq * head_dim;
    if (kv_heads > std::numeric_limits<size_t>::max() / head_stride) return false;
    const size_t pos_off = static_cast<size_t>(pos) * head_dim;
    const size_t tail_bytes = tail_elems * sizeof(uint16_t);
    for (size_t head = 0u; head < kv_heads; ++head) {
        const size_t dst_off = head * head_stride + pos_off;
        std::memset(k_buf + dst_off, 0, tail_bytes);
        std::memset(v_buf + dst_off, 0, tail_bytes);
    }
    return true;
}

// Restore a previously saved FP16 KV tail `[pos .. valid_len)` across every head.
inline void restore_recurrent_kv_tail_u16(
    uint16_t*       k_buf,
    uint16_t*       v_buf,
    const uint16_t* k_backup,
    const uint16_t* v_backup,
    size_t          kv_heads,
    size_t          max_seq,
    size_t          head_dim,
    uint32_t        pos,
    uint32_t        valid_len
) noexcept {
    if (!k_buf || !v_buf || !k_backup || !v_backup ||
        kv_heads == 0u || head_dim == 0u ||
        pos >= valid_len || static_cast<size_t>(valid_len) > max_seq) {
        return;
    }
    const size_t tail_elems = static_cast<size_t>(valid_len - pos) * head_dim;
    const size_t head_stride = max_seq * head_dim;
    const size_t pos_off = static_cast<size_t>(pos) * head_dim;
    const size_t tail_bytes = tail_elems * sizeof(uint16_t);
    for (size_t head = 0u; head < kv_heads; ++head) {
        const size_t dst_off = head * head_stride + pos_off;
        const size_t src_off = head * tail_elems;
        std::memcpy(k_buf + dst_off, k_backup + src_off, tail_bytes);
        std::memcpy(v_buf + dst_off, v_backup + src_off, tail_bytes);
    }
}

// Backup `[pos .. valid_len)` across every head into host scratch vectors BEFORE zeroing the tail
// in-place, so failed/throwing recurrent rewind runs preserve prior KV contents untouched.
inline bool save_and_zero_recurrent_kv_tail_u16(
    uint16_t*              k_buf,
    uint16_t*              v_buf,
    std::vector<uint16_t>* k_backup,
    std::vector<uint16_t>* v_backup,
    size_t                 kv_heads,
    size_t                 max_seq,
    size_t                 head_dim,
    uint32_t               pos,
    uint32_t               valid_len
) {
    if (!k_buf || !v_buf || !k_backup || !v_backup || kv_heads == 0u || head_dim == 0u) return false;
    if (pos >= valid_len || static_cast<size_t>(valid_len) > max_seq) return false;
    const size_t tail_rows = static_cast<size_t>(valid_len - pos);
    if (tail_rows > std::numeric_limits<size_t>::max() / head_dim) return false;
    const size_t tail_elems = tail_rows * head_dim;
    if (kv_heads > std::numeric_limits<size_t>::max() / tail_elems) return false;
    const size_t total_tail = kv_heads * tail_elems;
    if (tail_elems > std::numeric_limits<size_t>::max() / sizeof(uint16_t)) return false;
    if (max_seq > std::numeric_limits<size_t>::max() / head_dim) return false;
    const size_t head_stride = max_seq * head_dim;
    if (kv_heads > std::numeric_limits<size_t>::max() / head_stride) return false;

    k_backup->resize(total_tail);
    v_backup->resize(total_tail);
    const size_t pos_off = static_cast<size_t>(pos) * head_dim;
    const size_t tail_bytes = tail_elems * sizeof(uint16_t);
    for (size_t head = 0u; head < kv_heads; ++head) {
        const size_t src_off = head * head_stride + pos_off;
        const size_t dst_off = head * tail_elems;
        std::memcpy(k_backup->data() + dst_off, k_buf + src_off, tail_bytes);
        std::memcpy(v_backup->data() + dst_off, v_buf + src_off, tail_bytes);
    }
    return zero_recurrent_kv_tail_u16(k_buf, v_buf, kv_heads, max_seq, head_dim, pos, valid_len);
}

// Strong exception safety helper for recurrent slot buffer initialization.
// On any exception, calls `release_all()` and leaves `*ready = false` before rethrowing.
template <typename AllocAllFn, typename ReleaseAllFn>
inline void init_recurrent_slot_strong(
    bool*          ready,
    AllocAllFn&&   alloc_all,
    ReleaseAllFn&& release_all
) {
    if (ready == nullptr || *ready) {
        return;
    }
    try {
        alloc_all();
        *ready = true;
    } catch (...) {
        release_all();
        *ready = false;
        throw;
    }
}

// Only `.v8` siblings share EP contexts with the primary session; `.append` graphs reference
// an independent external context and MUST be opened standalone to avoid ORT 1.29 collisions.
inline constexpr bool aux_shares_ep_context(bool aux_is_v8, bool aux_is_append) noexcept {
    return aux_is_v8 && !aux_is_append;
}

// On ORT 1.29 + QNN HTP v79 (verified on Xiaomi 15), `dspark_draft.append.ctx.onnx` silently
// corrupts `rope_in` (`k_new` cosine drops from 1.000000 to 0.783435, max_abs=11.41, while
// `v_new` stays 1.000000) when `taps_in` uses `QnnHtpShared` and `rope_in` uses CPU memory.
// Uniform CPU I/O matches CPU FP16 to cos=1.000000, max_abs=0.0078, and total append I/O is
// ~31 KB (20 KB taps_in + 1 KB rope_in + 5 KB k_new + 5 KB v_new), so CPU I/O adds no overhead.
inline constexpr bool kv_pair_append_uses_htp_shared() noexcept {
    return false;
}

// Parse an optional ASCII boolean env flag ("1"/"true"/"on"/"yes" vs "0"/"false"/"off"/"no"),
// ignoring leading/trailing ASCII whitespace. Strictly allocation-free and `noexcept`.
// Returns false if unset, empty, or unrecognized (leaving `*out_value` untouched).
inline bool parse_env_bool_flag(const char* raw, bool* out_value) noexcept {
    if (raw == nullptr || out_value == nullptr) {
        return false;
    }
    auto is_ws = [](char ch) noexcept {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
    };
    const char* begin = raw;
    while (*begin != '\0' && is_ws(*begin)) ++begin;
    const char* end = begin;
    while (*end != '\0') ++end;
    while (end > begin && is_ws(*(end - 1))) --end;
    const size_t len = static_cast<size_t>(end - begin);
    if (len == 0u || len > 5u) {
        return false;
    }
    char lower[6]{};
    for (size_t i = 0u; i < len; ++i) {
        const char ch = begin[i];
        lower[i] = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + ('a' - 'A')) : ch;
    }
    if (std::strcmp(lower, "1") == 0 || std::strcmp(lower, "true") == 0 ||
        std::strcmp(lower, "on") == 0 || std::strcmp(lower, "yes") == 0) {
        *out_value = true;
        return true;
    }
    if (std::strcmp(lower, "0") == 0 || std::strcmp(lower, "false") == 0 ||
        std::strcmp(lower, "off") == 0 || std::strcmp(lower, "no") == 0) {
        *out_value = false;
        return true;
    }
    return false;
}

// Runtime `QnnHtpShared` selection policy by subgraph id and optional env overrides.
// - Global kill-switch `VOICE_QNN_DISABLE_SHMEM=1` always disables shared ION buffers.
// - `ming.*` stateless subgraphs default to `false` (uniform CPU I/O): ORT 1.29 + QNN HTP
//   silently corrupts small tensors (`time [1]`, `guidance [1]`, `cos/sin [1,64]`,
//   `mask [1,1,1,384]`) under `QnnHtpShared` and allocates 86 simultaneous ION buffers across
//   20 Ming sessions.
// - ACE NPU vocoder subgraphs (`dec_*`: `dec_pre`, `dec_front`, `dec_tail`) default to `false`
//   so they never open a `QnnHtpShared` allocator/mapping on CDSP domain 11.
// - Tiny ACE DiT glue subgraphs (`front_cond`, `front_step`, `tail`, `tail_*`) default to `false`
//   to avoid exhausting CDSP `memRegister` mappings (`QNN error handle: 8003`).
// - `VOICE_QNN_STATELESS_SHMEM=1|0` overrides those defaults for A/B testing.
// - All other subgraphs (including `music0..5`, `write`, `dspark_draft`, `head_raw`, `dit0..2*`,
//   and `voxcpm2.*`) default to `true`.
inline bool subgraph_uses_htp_shared(
    const std::string& subgraph_id,
    const char*        disable_shmem_env,
    const char*        stateless_shmem_env
) noexcept {
    bool parsed = false;
    if (parse_env_bool_flag(disable_shmem_env, &parsed) && parsed) {
        return false;
    }
    const bool default_cpu_io =
        subgraph_id.rfind("ming.", 0u) == 0u ||
        subgraph_id.rfind("dec_", 0u) == 0u ||
        subgraph_id == "front_cond" ||
        subgraph_id == "front_step" ||
        subgraph_id == "tail" ||
        subgraph_id.rfind("tail_", 0u) == 0u;
    if (default_cpu_io) {
        if (parse_env_bool_flag(stateless_shmem_env, &parsed)) {
            return parsed;
        }
        return false;
    }
    return true;
}

// Skip shared B=4 sibling subgraphs (`*.b4.ctx.onnx`) by default on Hexagon v73 (SM8550):
// Real-device 5-way ablation on Xiaomi 13 Ultra (Issue #213) proved `m=1` + `pf16` run cleanly
// on `qnn-htp-v73`, while loading the `.b4` sibling triggers a CDSP SSR (`QNN error 1007`) on
// first BaseLM execute. `VOICE_QNN_ALLOW_V73_B4=1` explicitly re-enables B=4 for A/B testing;
// v75+ (SM8650/SM8750/SM8850/SM8950) remain enabled unconditionally.
inline bool arch_enables_b4_sibling(
    uint16_t    hexagon_arch,
    const char* allow_v73_b4_env
) noexcept {
    if (hexagon_arch == 73u) {
        bool parsed = false;
        return parse_env_bool_flag(allow_v73_b4_env, &parsed) && parsed;
    }
    return true;
}

inline bool is_alnum_byte(char c) noexcept {
    return std::isalnum(static_cast<unsigned char>(c)) != 0;
}

inline bool contains_ci(const char* haystack, const char* needle, bool whole_word = false) noexcept {
    if (haystack == nullptr || needle == nullptr || *needle == '\0') return false;
    const size_t nlen = std::strlen(needle);
    for (const char* h = haystack; *h != '\0'; ++h) {
        size_t i = 0;
        while (i < nlen && h[i] != '\0' &&
               std::tolower(static_cast<unsigned char>(h[i])) ==
                   std::tolower(static_cast<unsigned char>(needle[i]))) {
            ++i;
        }
        if (i == nlen &&
            (!whole_word || ((h == haystack || !is_alnum_byte(h[-1])) &&
                             (h[nlen] == '\0' || !is_alnum_byte(h[nlen]))))) {
            return true;
        }
    }
    return false;
}

// Detect QNN HTP FastRPC `memRegister` mapping exhaustion (`QNN error handle: 8003`).
inline bool is_qnn_mem_register_error(const char* msg) noexcept {
    if (msg == nullptr) return false;
    if (std::strstr(msg, "memRegister") != nullptr) return true;
    constexpr char code[] = "QNN error handle: 8003";
    constexpr size_t code_len = sizeof(code) - 1u;
    for (const char* match = std::strstr(msg, code); match != nullptr;
         match = std::strstr(match + 1, code)) {
        if ((match == msg || !is_alnum_byte(match[-1])) &&
            (match[code_len] == '\0' || !is_alnum_byte(match[code_len]))) {
            return true;
        }
    }
    return false;
}

enum class OpenFailure { Resource, Model, SharedIo, Rpc, Other };

// Classify exceptions with Resource/Model taking precedence over SharedIo so mixed
// OOM/corrupt-graph messages never trigger blind retries.
inline OpenFailure classify_open_failure(const std::exception& e) noexcept {
    const char* msg = e.what();
    auto has = [msg](const char* key) noexcept { return contains_ci(msg, key); };
    if (dynamic_cast<const std::bad_alloc*>(&e) != nullptr ||
        has("bad_alloc") || contains_ci(msg, "oom", /*whole_word=*/true) ||
        has("out of memory") || has("out_of_memory") ||
        has("not enough memory") || has("insufficient memory") ||
        contains_ci(msg, "enomem", /*whole_word=*/true) ||
        has("allocate memory") || has("resource_exhausted")) {
        return OpenFailure::Resource;
    }
    if (has("INVALID_PROTOBUF") || has("InvalidProtobuf") || has("Protobuf parsing failed") ||
        has("No such file") || has("INVALID_GRAPH") || has("invalid model")) {
        return OpenFailure::Model;
    }
    if (is_qnn_mem_register_error(msg) || has("QnnHtpShared") ||
        has("enable_htp_shared_memory_allocator")) {
        return OpenFailure::SharedIo;
    }
    if (has("rpc_control_latency")) {
        return OpenFailure::Rpc;
    }
    return OpenFailure::Other;
}

// Never apply this retry to a KV graph. Allows at most one fallback attempt and
// only for pure SharedIo failures (Resource/Model/Rpc/Other rethrow immediately).
template <typename RunFn, typename DowngradeFn>
inline int32_t run_stateless_with_io_fallback(bool shared, RunFn&& run, DowngradeFn&& downgrade) {
    try {
        return run();
    } catch (const std::exception& e) {
        if (!shared || classify_open_failure(e) != OpenFailure::SharedIo) {
            throw;
        }
        downgrade();
    }
    return run();
}

// Poison reusable output buffers with NaN before execution so an incomplete write
// cannot silently pass finiteness checks with stale data from a prior run.
inline void invalidate_stateless_output(float* data, size_t count) noexcept {
    std::fill_n(data, count, std::numeric_limits<float>::quiet_NaN());
}

// Parse optional `VOICE_QNN_RPC_LATENCY` (microseconds) for FastRPC control latency tuning.
// - Unset or empty -> `default_us` (100 us).
// - Falsy boolean ("0", "off", "false", "no") -> 0 (disabled).
// - Strict unsigned decimal in [0..10000] -> parsed value.
// - Invalid / negative / overflow / > 10000 -> `default_us` (fail-safe).
inline uint32_t parse_rpc_control_latency_us(
    const char* raw,
    uint32_t    default_us = 100u
) noexcept {
    if (raw == nullptr) {
        return default_us;
    }
    auto is_ws = [](char ch) noexcept {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
    };
    const char* begin = raw;
    while (*begin != '\0' && is_ws(*begin)) ++begin;
    const char* end = begin;
    while (*end != '\0') ++end;
    while (end > begin && is_ws(*(end - 1))) --end;
    if (begin == end) {
        return default_us;
    }
    bool parsed_bool = false;
    if (parse_env_bool_flag(raw, &parsed_bool) && !parsed_bool) {
        return 0u;
    }
    uint64_t val = 0u;
    for (const char* p = begin; p < end; ++p) {
        if (*p < '0' || *p > '9') {
            return default_us;
        }
        val = val * 10u + static_cast<uint64_t>(*p - '0');
        if (val > 10000u) {
            return default_us;
        }
    }
    return static_cast<uint32_t>(val);
}

// Two-phase session opener that safely handles optional `rpc_control_latency` fallback:
// 1. Options build (`make_opts_fn(rpc_lat)`): retries once with `0` ONLY on explicit
//    `OpenFailure::Rpc` before `Ort::Session` starts.
// 2. Session creation (`create_sess_fn(opts)`): marks `*entered_create = true` right before
//    entering session registration. Never retries shared-context or `QnnHtpShared` opens,
//    and retries standalone CPU-IO opens once ONLY on explicit `OpenFailure::Rpc`.
template <typename MakeOptsFn, typename CreateSessFn, typename WarnFn>
inline auto open_session_with_rpc_latency_fallback(
    uint32_t       configured_rpc_lat,
    bool           share_ctx,
    bool           use_htp_shared,
    bool*          rpc_lat_unsupported,
    uint32_t*      out_active_rpc_lat,
    MakeOptsFn&&   make_opts_fn,
    CreateSessFn&& create_sess_fn,
    WarnFn&&       on_warn,
    bool*          entered_create = nullptr
) -> decltype(create_sess_fn(make_opts_fn(0u))) {
    const bool already_unsupported =
        (rpc_lat_unsupported != nullptr && *rpc_lat_unsupported);
    uint32_t rpc_lat = already_unsupported ? 0u : configured_rpc_lat;
    if (out_active_rpc_lat != nullptr) *out_active_rpc_lat = rpc_lat;

    using OptsT = decltype(make_opts_fn(0u));
    OptsT opts = [&]() -> OptsT {
        if (rpc_lat == 0u) {
            return make_opts_fn(0u);
        }
        try {
            return make_opts_fn(rpc_lat);
        } catch (const std::exception& e) {
            if (classify_open_failure(e) != OpenFailure::Rpc) throw;
            on_warn("AppendExecutionProvider failed with rpc_control_latency; retrying without it");
            rpc_lat = 0u;
            if (out_active_rpc_lat != nullptr) *out_active_rpc_lat = 0u;
            OptsT plain = make_opts_fn(0u);
            if (rpc_lat_unsupported != nullptr) *rpc_lat_unsupported = true;
            return plain;
        }
    }();

    if (entered_create != nullptr) *entered_create = true;
    if (rpc_lat == 0u || share_ctx || use_htp_shared) {
        return create_sess_fn(opts);
    }

    try {
        return create_sess_fn(opts);
    } catch (const std::exception& e) {
        if (classify_open_failure(e) != OpenFailure::Rpc) throw;
        on_warn("session open failed with rpc_control_latency; retrying without it");
        OptsT fallback_opts = make_opts_fn(0u);
        if (out_active_rpc_lat != nullptr) *out_active_rpc_lat = 0u;
        auto sess = create_sess_fn(fallback_opts);
        if (rpc_lat_unsupported != nullptr) *rpc_lat_unsupported = true;
        return sess;
    }
}

// Open an independent non-weight-shared session (e.g. `dspark_draft.append.ctx.onnx`).
// When `allow_htp_shared` is true, tries `use_htp_shared=true`, then falls back to `false`
// without touching any other session. When false, skips the shared attempt and opens straight
// with `use_htp_shared=false`. Failures propagate so callers never return a broken handle.
template <typename OpenFn, typename WarnFn>
inline auto open_standalone_session(
    OpenFn&& open_fn,
    bool*    out_htp_shared,
    WarnFn&& on_warn,
    bool     allow_htp_shared = true
) -> decltype(open_fn(false)) {
    using SessionPtr = decltype(open_fn(false));
    if (!allow_htp_shared) {
        if (out_htp_shared != nullptr) *out_htp_shared = false;
        try {
            return open_fn(false);
        } catch (...) {
            on_warn("mandatory standalone session failed");
            throw;
        }
    }
    try {
        SessionPtr s = open_fn(true);
        if (out_htp_shared != nullptr) *out_htp_shared = true;
        return s;
    } catch (...) {
        if (out_htp_shared != nullptr) *out_htp_shared = false;
        try {
            SessionPtr s = open_fn(false);
            on_warn("standalone session fell back to CPU allocator (htp_shared=0)");
            return s;
        } catch (...) {
            on_warn("mandatory standalone session failed");
            throw;
        }
    }
}

enum class SharedSessionRole { Primary, Prefill, Batch4 };

template <typename SessionPtr>
struct SharedSessionGroup {
    SessionPtr m1{};
    SessionPtr pf16{};
    SessionPtr b4{};
    bool       htp_shared_enabled = false;
    bool       share_group_closed = true;
};

// Pure fail-closed helper for ORT weight-shared session groups.
// Never destroys or reopens an already-opened Primary session (avoiding ORT 1.29
// duplicate-graph registration collisions in `ep_context_model_graph_map`), and never
// replays an old context path. Tracks whether `ep.stop_share_ep_contexts=1` was actually
// delivered by a successful trailing sibling open (`out.share_group_closed`).
template <typename OpenFn, typename WarnFn>
inline auto open_shared_session_group(
    bool        has_pf16,
    bool        has_b4,
    OpenFn&&    open_fn,
    WarnFn&&    on_warn,
    bool        allow_htp_shared = true,
    const bool* primary_entered_reg = nullptr
) -> SharedSessionGroup<decltype(open_fn(SharedSessionRole::Primary, false, false, true))> {
    using SessionPtr = decltype(open_fn(SharedSessionRole::Primary, false, false, true));
    SharedSessionGroup<SessionPtr> out{};
    out.htp_shared_enabled = allow_htp_shared;
    out.share_group_closed = true;
    bool share_group_open = false;

    // Finalize `out.share_group_closed` strictly before return-value initialization
    // (safe even under C++17 `-fno-elide-constructors`).
    struct FinalizeGuard {
        bool* open;
        bool* closed;
        bool  active = true;
        void run() noexcept {
            if (!active) return;
            active = false;
            *closed = !*open;
        }
        ~FinalizeGuard() noexcept { run(); }
    };
    FinalizeGuard guard{&share_group_open, &out.share_group_closed};

    auto try_open = [&](SharedSessionRole role, bool share_ctx, bool stop_share,
                        SessionPtr* dst, const char* warn_msg) -> bool {
        try {
            SessionPtr s = open_fn(role, share_ctx, stop_share, out.htp_shared_enabled);
            *dst = std::move(s);
            return true;
        } catch (const std::exception& e) {
            const bool share_entered =
                share_ctx && role == SharedSessionRole::Primary &&
                primary_entered_reg != nullptr && *primary_entered_reg;
            const bool retry_io = !share_entered && classify_open_failure(e) == OpenFailure::SharedIo;
            if (out.htp_shared_enabled && retry_io) {
                out.htp_shared_enabled = false;
                try {
                    SessionPtr s = open_fn(role, share_ctx, stop_share, false);
                    *dst = std::move(s);
                    return true;
                } catch (...) {
                    if (role == SharedSessionRole::Primary) throw;
                }
            } else if (role == SharedSessionRole::Primary) {
                throw;
            }
        } catch (...) {
            if (role == SharedSessionRole::Primary) throw;
        }
        dst->reset();
        on_warn(warn_msg);
        return false;
    };

    const bool share_any = has_pf16 || has_b4;
    if (!share_any) {
        try_open(SharedSessionRole::Primary, false, false, &out.m1, "");
    } else {
        if (try_open(SharedSessionRole::Primary, true, false, &out.m1, "")) {
            share_group_open = true;
        }
        bool sibling_failed = false;
        if (has_pf16) {
            const bool pf_stop = !has_b4;
            const bool pf_ok = try_open(
                SharedSessionRole::Prefill, true, pf_stop, &out.pf16,
                "optional prefill sibling failed; shared EP context group left open");
            if (pf_ok && pf_stop) {
                share_group_open = false;
            } else if (!pf_ok) {
                sibling_failed = true;
            }
        }
        if (has_b4) {
            const bool b4_ok = try_open(
                SharedSessionRole::Batch4, true, true, &out.b4,
                "optional sibling session failed; shared EP context group left open");
            if (b4_ok && !sibling_failed) {
                share_group_open = false;
            }
        }
    }
    guard.run();
    return out;
}

// Fail-closed orchestrator matching `voice_accel_open_v3` under `g_ort_share_mu`.
// - If `plan_needs_share && *dangling`, fails closed immediately without opening any session.
// - If `plan_needs_share` and Primary fails AFTER entering session registration
//   (`*primary_entered_reg == true`), latches `*dangling = true` and returns `false`.
//   Pre-registration failures (e.g. `bad_alloc` building options) rethrow WITHOUT latching.
// - If `plan_needs_share && !group.share_group_closed`, latches `*dangling = true`, drops all
//   sessions opened during this call, leaves `*out_group` empty, and returns `false`.
// - Non-shared opens (`!plan_needs_share`) never touch or clear `*dangling`.
template <typename OpenFn, typename WarnFn, typename SessionPtr>
inline bool try_open_shared_session_group_fail_closed(
    bool                            has_pf16,
    bool                            has_b4,
    bool*                           dangling,
    OpenFn&&                        open_fn,
    WarnFn&&                        on_warn,
    SharedSessionGroup<SessionPtr>* out_group,
    bool                            allow_htp_shared = true,
    const bool*                     primary_entered_reg = nullptr
) {
    const bool plan_needs_share = has_pf16 || has_b4;
    if (out_group != nullptr) {
        *out_group = SharedSessionGroup<SessionPtr>{};
    }
    if (plan_needs_share && dangling != nullptr && *dangling) {
        on_warn("prior shared EP context group is dangling; failing closed");
        return false;
    }
    try {
        auto group = open_shared_session_group(
            has_pf16, has_b4,
            std::forward<OpenFn>(open_fn),
            std::forward<WarnFn>(on_warn),
            allow_htp_shared,
            primary_entered_reg);
        if (plan_needs_share && !group.share_group_closed) {
            if (dangling != nullptr) {
                *dangling = true;
            }
            group.b4.reset();
            group.pf16.reset();
            group.m1.reset();
            return false;
        }
        if (out_group != nullptr) {
            *out_group = std::move(group);
        }
        return true;
    } catch (...) {
        if (plan_needs_share && primary_entered_reg != nullptr && *primary_entered_reg) {
            if (dangling != nullptr) {
                *dangling = true;
            }
            on_warn("shared EP context group failed after entering session registration; failing closed");
            return false;
        }
        throw;
    }
}

struct RecurrentSpec {
    size_t seq_len = 0u;
    size_t hidden_dim = 0u;
    size_t ctrl_dim = 0u;
    size_t gdn_rows = 0u;
    size_t gdn_cols = 0u;
    size_t kv_heads = 0u;
    size_t max_seq = 0u;
    size_t head_dim = 0u;
    bool   has_tap_out = false;
    size_t tap_cols = 0u;
    bool   has_gdn_trace = false;
    size_t trace_rows = 0u;
    size_t trace_cols = 0u;
};

struct KvPairSpec {
    size_t seq_len = 0u;
    size_t hidden_dim = 0u;
    size_t ctrl_dim = 0u;
    size_t layers = 0u;
    size_t kv_heads = 0u;
    size_t max_seq = 0u;
    size_t head_dim = 0u;
};

struct KvPairAppendSpec {
    size_t seq_len = 0u;
    size_t taps_dim = 0u;
    size_t layers = 0u;
    size_t kv_heads = 0u;
    size_t head_dim = 0u;
};

struct StatelessSlot {
    std::string          name;
    std::vector<int64_t> shape;
    size_t               numel = 0u;
    bool                 batched = false;
};

struct StatelessPlan {
    uint32_t                   static_batch = 1u;
    std::vector<StatelessSlot> inputs;
    std::vector<StatelessSlot> outputs;
};

// Cap per-plan `QnnHtpShared` I/O footprint so oversized stateless graphs (e.g.
// NPU vocoder `dec_front` ~69.2 MiB, `dec_tail` ~31.4 MiB) do not exhaust CDSP
// DMA-BUF mappings across domains and instead use the caller-slice CPU zero-copy path.
inline constexpr size_t kMaxStatelessHtpSharedBytes = 16u * 1024u * 1024u;

inline bool stateless_plan_uses_htp_shared(
    const StatelessPlan& plan,
    size_t               max_bytes = kMaxStatelessHtpSharedBytes
) noexcept {
    size_t total_bytes = 0u;
    auto add_slots = [&](const std::vector<StatelessSlot>& slots) noexcept -> bool {
        for (const auto& slot : slots) {
            if (slot.numel > std::numeric_limits<size_t>::max() / sizeof(float)) {
                return false;
            }
            const size_t bytes = slot.numel * sizeof(float);
            if (bytes > max_bytes || total_bytes > max_bytes - bytes) {
                return false;
            }
            total_bytes += bytes;
        }
        return true;
    };
    return add_slots(plan.inputs) && add_slots(plan.outputs);
}

struct KvSpec {
    uint32_t layers = 0u;
    bool     has_rope = false;
    size_t   hidden_dim = 0u;
    size_t   kv_heads = 0u;
    size_t   head_dim = 0u;
    size_t   max_seq = 0u;
    size_t   seq_len = 0u;
    size_t   batch = 0u;
};

inline bool checked_shape_numel(const std::vector<int64_t>& shape, size_t* out_numel) {
    if (out_numel == nullptr || shape.empty()) {
        return false;
    }
    size_t total = 1u;
    for (int64_t d : shape) {
        if (d <= 0 || static_cast<uint64_t>(d) > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const size_t du = static_cast<size_t>(d);
        if (total > std::numeric_limits<size_t>::max() / du) {
            return false;
        }
        total *= du;
    }
    *out_numel = total;
    return true;
}

inline bool checked_shape_bytes(
    const std::vector<int64_t>& shape,
    size_t                      elem_bytes,
    size_t*                     out_bytes
) {
    size_t numel = 0u;
    if (out_bytes == nullptr || elem_bytes == 0u || !checked_shape_numel(shape, &numel) ||
        numel > std::numeric_limits<size_t>::max() / elem_bytes) {
        return false;
    }
    *out_bytes = numel * elem_bytes;
    return true;
}

inline bool all_f32_finite(const float* data, size_t n) noexcept {
    if (n > 0u && data == nullptr) return false;
    // IEEE-754 float32: exponent bits 23..30 all-ones iff NaN or Inf.
    size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t acc = vdupq_n_u32(0u);
    for (; i + 16u <= n; i += 16u) {
        const uint32x4_t v0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(data + i)), exp_mask), exp_mask);
        const uint32x4_t v1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(data + i + 4u)), exp_mask), exp_mask);
        const uint32x4_t v2 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(data + i + 8u)), exp_mask), exp_mask);
        const uint32x4_t v3 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(data + i + 12u)), exp_mask), exp_mask);
        acc = vorrq_u32(acc, vorrq_u32(vorrq_u32(v0, v1), vorrq_u32(v2, v3)));
    }
    if (vmaxvq_u32(acc) != 0u) return false;
#endif
    uint32_t bad = 0u;
    for (; i < n; ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, data + i, sizeof(bits));
        bad |= ((bits & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
    }
    return bad == 0u;
}

// Validate finiteness of ALL KvStateful outputs (x_out + every layer's k_out/v_out)
// before committing any slice into the persistent KV cache.
template <typename FloatContainer>
inline bool validate_kv_outputs_finite(
    const float*                       x_out,
    size_t                             x_elems,
    const std::vector<FloatContainer>& k_outs,
    const std::vector<FloatContainer>& v_outs,
    size_t                             kv_elems_per_layer
) noexcept {
    if (!all_f32_finite(x_out, x_elems)) return false;
    if (k_outs.size() != v_outs.size()) return false;
    for (size_t l = 0u; l < k_outs.size(); ++l) {
        if (k_outs[l].size() < kv_elems_per_layer || v_outs[l].size() < kv_elems_per_layer) {
            return false;
        }
        if (!all_f32_finite(k_outs[l].data(), kv_elems_per_layer) ||
            !all_f32_finite(v_outs[l].data(), kv_elems_per_layer)) {
            return false;
        }
    }
    return true;
}

// Strided variant for chunked prefill outputs shaped [1, kv_heads, chunk_seq, head_dim],
// validating only the active [0..valid_seq) prefix per head that will be scattered into KV.
template <typename FloatContainer>
inline bool validate_kv_chunk_outputs_finite(
    const float*                       x_out,
    size_t                             x_valid_elems,
    const std::vector<FloatContainer>& k_outs,
    const std::vector<FloatContainer>& v_outs,
    size_t                             kv_heads,
    size_t                             chunk_seq,
    size_t                             valid_seq,
    size_t                             head_dim
) noexcept {
    if (valid_seq > chunk_seq) return false;
    if (valid_seq == chunk_seq) {
        if (kv_heads != 0u && chunk_seq > std::numeric_limits<size_t>::max() / kv_heads) return false;
        const size_t hk = kv_heads * chunk_seq;
        if (head_dim != 0u && hk > std::numeric_limits<size_t>::max() / head_dim) return false;
        return validate_kv_outputs_finite(x_out, x_valid_elems, k_outs, v_outs, hk * head_dim);
    }
    if (!all_f32_finite(x_out, x_valid_elems)) return false;
    if (k_outs.size() != v_outs.size()) return false;
    if (head_dim != 0u && chunk_seq > std::numeric_limits<size_t>::max() / head_dim) return false;
    const size_t head_stride = chunk_seq * head_dim;
    const size_t valid_elems = valid_seq * head_dim;
    if (kv_heads != 0u && head_stride > std::numeric_limits<size_t>::max() / kv_heads) return false;
    const size_t layer_elems = kv_heads * head_stride;
    for (size_t l = 0u; l < k_outs.size(); ++l) {
        if (k_outs[l].size() < layer_elems || v_outs[l].size() < layer_elems) {
            return false;
        }
        for (size_t head = 0u; head < kv_heads; ++head) {
            const size_t off = head * head_stride;
            if (!all_f32_finite(k_outs[l].data() + off, valid_elems) ||
                !all_f32_finite(v_outs[l].data() + off, valid_elems)) {
                return false;
            }
        }
    }
    return true;
}

// Type-erased allocator hook for `FloatBuf` (keeps `graph_plan.h` ORT-free and host-testable).
struct FloatAllocOps {
    void* ctx = nullptr;
    void* (*alloc)(void* ctx, size_t bytes) noexcept = nullptr;
    void  (*free)(void* ctx, void* ptr) noexcept = nullptr;

    bool valid() const noexcept {
        return ctx != nullptr && alloc != nullptr && free != nullptr;
    }
};

// Move-only RAII float32 buffer backed by either an external shared-memory allocator
// (e.g. QnnHtpShared FastRPC memory) or a standard CPU `std::vector<float>` fallback.
// When backed by shared memory, the allocator behind `alloc_ops_.ctx` MUST outlive `FloatBuf`.
class FloatBuf {
public:
    FloatBuf() noexcept = default;
    ~FloatBuf() noexcept { reset(); }

    FloatBuf(const FloatBuf&) = delete;
    FloatBuf& operator=(const FloatBuf&) = delete;

    FloatBuf(FloatBuf&& other) noexcept
        : fallback_(std::move(other.fallback_)),
          alloc_ops_(other.alloc_ops_),
          shared_ptr_(other.shared_ptr_),
          len_(other.len_) {
        other.alloc_ops_ = FloatAllocOps{};
        other.shared_ptr_ = nullptr;
        other.len_ = 0u;
    }

    FloatBuf& operator=(FloatBuf&& other) noexcept {
        if (this != &other) {
            reset();
            fallback_ = std::move(other.fallback_);
            alloc_ops_ = other.alloc_ops_;
            shared_ptr_ = other.shared_ptr_;
            len_ = other.len_;
            other.alloc_ops_ = FloatAllocOps{};
            other.shared_ptr_ = nullptr;
            other.len_ = 0u;
        }
        return *this;
    }

    bool try_assign_shared(FloatAllocOps ops, size_t count, float fill_value) noexcept {
        reset();
        if (!ops.valid()) return false;
        if (count == 0u) return true;
        if (count > std::numeric_limits<size_t>::max() / sizeof(float)) return false;
        void* raw = ops.alloc(ops.ctx, count * sizeof(float));
        if (raw == nullptr) return false;
        alloc_ops_ = ops;
        shared_ptr_ = static_cast<float*>(raw);
        len_ = count;
        if (fill_value == 0.0f) {
            std::memset(shared_ptr_, 0, count * sizeof(float));
        } else {
            std::fill_n(shared_ptr_, count, fill_value);
        }
        return true;
    }

    void assign_cpu(size_t count, float fill_value) {
        reset();
        fallback_.assign(count, fill_value);
        len_ = count;
    }

    void clear() noexcept { reset(); }

    void reset() noexcept {
        if (shared_ptr_ != nullptr) {
            if (alloc_ops_.free != nullptr) {
                alloc_ops_.free(alloc_ops_.ctx, shared_ptr_);
            }
            shared_ptr_ = nullptr;
        }
        alloc_ops_ = FloatAllocOps{};
        std::vector<float>().swap(fallback_);
        len_ = 0u;
    }

    float* data() noexcept { return shared_ptr_ != nullptr ? shared_ptr_ : fallback_.data(); }
    const float* data() const noexcept { return shared_ptr_ != nullptr ? shared_ptr_ : fallback_.data(); }
    size_t size() const noexcept { return shared_ptr_ != nullptr ? len_ : fallback_.size(); }
    bool empty() const noexcept { return size() == 0u; }
    bool is_shared() const noexcept { return shared_ptr_ != nullptr; }

    float& operator[](size_t i) noexcept { return data()[i]; }
    const float& operator[](size_t i) const noexcept { return data()[i]; }

    float* begin() noexcept { return data(); }
    float* end() noexcept { return data() + size(); }
    const float* begin() const noexcept { return data(); }
    const float* end() const noexcept { return data() + size(); }

private:
    std::vector<float> fallback_;
    FloatAllocOps      alloc_ops_{};
    float*             shared_ptr_ = nullptr;
    size_t             len_ = 0u;
};

// Two-stage `QnnHtpShared` allocator lookup policy:
//   1. Try direct `(OrtDeviceAllocator, 0, OrtMemTypeDefault)` lookup (`try_direct()`).
//   2. Only when `allow_input_probe` is true (uniform-domain executors: KvStateful / Stateless),
//      fall back to probing session input MemoryInfo descriptors via `try_probe()`.
// Existing executors (`RecurrentStateful`, `KvPairStateful`) keep `allow_input_probe=false`
// so their pre-existing allocator discovery behavior is unchanged.
template <typename DirectFn, typename ProbeFn>
inline bool resolve_htp_shared_allocator(
    bool       enabled,
    bool       allow_input_probe,
    DirectFn&& try_direct,
    ProbeFn&&  try_probe
) {
    if (!enabled) return false;
    if (try_direct()) return true;
    if (!allow_input_probe) return false;
    return try_probe();
}

inline constexpr bool is_f16_finite_bits(uint16_t h) noexcept {
    return (h & 0x7C00u) != 0x7C00u;
}

inline bool all_f16_finite(const uint16_t* data, size_t count) noexcept {
    if (count > 0u && data == nullptr) return false;
    size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint16x8_t exp_mask = vdupq_n_u16(0x7C00u);
    uint16x8_t acc = vdupq_n_u16(0u);
    for (; i + 16u <= count; i += 16u) {
        const uint16x8_t v0 = vceqq_u16(vandq_u16(vld1q_u16(data + i), exp_mask), exp_mask);
        const uint16x8_t v1 = vceqq_u16(vandq_u16(vld1q_u16(data + i + 8u), exp_mask), exp_mask);
        acc = vorrq_u16(acc, vorrq_u16(v0, v1));
    }
    for (; i + 8u <= count; i += 8u) {
        const uint16x8_t v0 = vceqq_u16(vandq_u16(vld1q_u16(data + i), exp_mask), exp_mask);
        acc = vorrq_u16(acc, v0);
    }
    if (vmaxvq_u16(acc) != 0u) return false;
#endif
    for (; i < count; ++i) {
        if (!is_f16_finite_bits(data[i])) return false;
    }
    return true;
}

inline uint16_t f32_to_f16_bits(float value) noexcept {
    uint32_t x = 0u; std::memcpy(&x, &value, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t rb = 1u << (shift - 1), rem = mant & ((1u << shift) - 1u);
        uint32_t hm = mant >> shift;
        if (rem > rb || (rem == rb && (hm & 1u) != 0u)) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | ((((x >> 23) & 0xFFu) == 0xFFu && mant != 0u) ? 0x7E00u : 0x7C00u));
    }
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u)) {
        if (++hm == 0x400u) return static_cast<uint16_t>(sign | (exp + 1 >= 31 ? 0x7C00u : (static_cast<uint32_t>(exp + 1) << 10)));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hm);
}

inline bool convert_f32_to_f16_checked(const float* src, uint16_t* dst, size_t n) noexcept {
    if (n > 0u && (src == nullptr || dst == nullptr)) return false;
    size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t limit = vdupq_n_f32(65520.0f);
    const uint16x4_t f16_exp_mask = vdup_n_u16(0x7C00u);
    uint32x4_t ok = vdupq_n_u32(0xFFFFFFFFu);
    uint16x4_t bad_h = vdup_n_u16(0u);
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t v = vld1q_f32(src + i);
        ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v), limit));
        float16x4_t h;
        __asm__("fcvtn %0.4h, %1.4s" : "=w"(h) : "w"(v));
        const uint16x4_t hu = vreinterpret_u16_f16(h);
        bad_h = vorr_u16(bad_h, vceq_u16(vand_u16(hu, f16_exp_mask), f16_exp_mask));
        vst1_u16(dst + i, hu);
    }
    if (vminvq_u32(ok) != 0xFFFFFFFFu || vmaxv_u16(bad_h) != 0u) return false;
#endif
    for (; i < n; ++i) {
        const uint16_t h = f32_to_f16_bits(src[i]);
        if (!is_f16_finite_bits(h)) return false;
        dst[i] = h;
    }
    return true;
}

inline bool validate_recurrent_outputs_finite(
    const uint16_t* gdn_out,   size_t gdn_elems,
    const uint16_t* k_new,     const uint16_t* v_new, size_t kv_new_elems,
    const uint16_t* tap_out,   size_t tap_elems,
    const uint16_t* trace_out, size_t trace_elems
) noexcept {
    return all_f16_finite(gdn_out, gdn_elems) &&
           all_f16_finite(k_new, kv_new_elems) &&
           all_f16_finite(v_new, kv_new_elems) &&
           (tap_elems == 0u || all_f16_finite(tap_out, tap_elems)) &&
           (trace_elems == 0u || all_f16_finite(trace_out, trace_elems));
}

inline bool try_commit_recurrent_step(
    int*            parity,
    uint32_t*       valid_len,
    uint32_t        pos,
    uint32_t        n,
    int             nxt,
    const uint16_t* gdn_out,   size_t gdn_elems,
    const uint16_t* k_new,     const uint16_t* v_new, size_t kv_new_elems,
    const uint16_t* tap_out,   size_t tap_elems,
    const uint16_t* trace_out, size_t trace_elems
) noexcept {
    if (!parity || !valid_len ||
        !validate_recurrent_outputs_finite(
            gdn_out, gdn_elems, k_new, v_new, kv_new_elems, tap_out, tap_elems, trace_out, trace_elems)) {
        return false;
    }
    *parity = nxt;
    *valid_len = pos + n;
    return true;
}

inline constexpr bool outputs_arg_valid(const VoiceTensorOut* outputs, uint32_t n_out) noexcept {
    return n_out == 0u || outputs != nullptr;
}

inline constexpr bool kv_pair_outputs_valid(bool is_append, const VoiceTensorOut* outputs, uint32_t n_out) noexcept {
    return is_append ? (n_out == 0u) : (n_out == 1u && outputs != nullptr);
}

// Return the smallest index i such that sorted_seqs[i] >= m, or static_cast<size_t>(-1)
// if m == 0, sorted_seqs is empty, or m exceeds sorted_seqs.back().
inline size_t select_kv_pair_append_index(
    const std::vector<size_t>& sorted_seqs,
    size_t                     m
) noexcept {
    if (m == 0u || sorted_seqs.empty()) {
        return static_cast<size_t>(-1);
    }
    for (size_t i = 0u; i < sorted_seqs.size(); ++i) {
        if (sorted_seqs[i] >= m) {
            return i;
        }
    }
    return static_cast<size_t>(-1);
}

inline bool kv_pair_valid_rows_f16_finite(
    const uint16_t* buf,
    size_t          heads_total,
    size_t          run_seq,
    size_t          valid_rows,
    size_t          head_dim
) noexcept {
    if (valid_rows > run_seq) {
        return false;
    }
    if (head_dim > 0u && run_seq > std::numeric_limits<size_t>::max() / head_dim) {
        return false;
    }
    const size_t src_stride = run_seq * head_dim;
    if (heads_total > 0u && src_stride > std::numeric_limits<size_t>::max() / heads_total) {
        return false;
    }
    const size_t valid_elems = valid_rows * head_dim;
    if (heads_total == 0u || valid_elems == 0u) {
        return true;
    }
    if (buf == nullptr) {
        return false;
    }
    for (size_t lh = 0u; lh < heads_total; ++lh) {
        if (!all_f16_finite(buf + lh * src_stride, valid_elems)) {
            return false;
        }
    }
    return true;
}

inline bool try_commit_kv_pair_append_step(
    uint32_t*       valid_len,
    uint32_t        pos,
    uint32_t        n_a,
    const uint16_t* k_new,
    const uint16_t* v_new,
    size_t          kv_new_elems
) noexcept {
    if (!valid_len || !all_f16_finite(k_new, kv_new_elems) || !all_f16_finite(v_new, kv_new_elems)) {
        return false;
    }
    *valid_len = pos + n_a;
    return true;
}

inline ExecMode classify_exec_mode(const std::vector<TensorDesc>& inputs) {
    bool has_gdn_f16 = false, has_any_gdn = false, has_k_f16 = false, has_v_f16 = false;
    for (const auto& t : inputs) {
        if (t.name == "k_in_0") {
            return ExecMode::KvStateful;
        }
        if (t.name == "gdn_in") {
            has_any_gdn = true;
            if (t.is_tensor && t.is_float16) has_gdn_f16 = true;
        }
        if (t.is_tensor && t.is_float16) {
            if (t.name == "k_in") has_k_f16 = true;
            if (t.name == "v_in") has_v_f16 = true;
        }
    }
    if (has_gdn_f16 && has_k_f16 && has_v_f16) {
        return ExecMode::RecurrentStateful;
    }
    if (!has_any_gdn && has_k_f16 && has_v_f16) {
        return ExecMode::KvPairStateful;
    }
    return ExecMode::Stateless;
}

inline bool infer_recurrent_spec(
    const std::vector<TensorDesc>& inputs,
    const std::vector<TensorDesc>& outputs,
    RecurrentSpec*                 out_spec,
    std::string*                   err_out
) {
    if (!out_spec) return false;
    auto find = [](const std::vector<TensorDesc>& v, const char* name) -> const TensorDesc* {
        for (const auto& t : v) {
            if (t.name == name) return &t;
        }
        return nullptr;
    };
    if (inputs.size() != 5u || outputs.size() < 4u || outputs.size() > 6u) {
        if (err_out) *err_out = "recurrent graph must have 5 inputs and 4..6 outputs";
        return false;
    }
    const auto* h_in = find(inputs, "hidden_in");
    const auto* c_in = find(inputs, "ctrl_in");
    const auto* g_in = find(inputs, "gdn_in");
    const auto* k_in = find(inputs, "k_in");
    const auto* v_in = find(inputs, "v_in");
    const auto* h_out = find(outputs, "hidden_out");
    const auto* g_out = find(outputs, "gdn_out");
    const auto* k_new = find(outputs, "k_new");
    const auto* v_new = find(outputs, "v_new");
    if (!h_in || !c_in || !g_in || !k_in || !v_in || !h_out || !g_out || !k_new || !v_new) {
        if (err_out) *err_out = "recurrent graph missing required tensor names";
        return false;
    }
    if (!h_in->is_tensor || !c_in->is_tensor || !g_in->is_tensor || !k_in->is_tensor ||
        !v_in->is_tensor || !h_out->is_tensor || !g_out->is_tensor || !k_new->is_tensor ||
        !v_new->is_tensor) {
        if (err_out) *err_out = "recurrent graph I/O entries must be tensors";
        return false;
    }
    if (!h_in->is_float32 || !c_in->is_float32 || !h_out->is_float32 ||
        !g_in->is_float16 || !k_in->is_float16 || !v_in->is_float16 ||
        !g_out->is_float16 || !k_new->is_float16 || !v_new->is_float16) {
        if (err_out) *err_out = "recurrent graph element type mismatch (expected FP32 hidden/ctrl, FP16 state)";
        return false;
    }
    if (h_in->shape.size() != 2u || c_in->shape.size() != 2u || g_in->shape.size() != 2u ||
        k_in->shape.size() != 3u || v_in->shape.size() != 3u ||
        h_out->shape != h_in->shape || g_out->shape != g_in->shape ||
        v_in->shape != k_in->shape || k_new->shape.size() != 3u || v_new->shape != k_new->shape) {
        if (err_out) *err_out = "recurrent graph tensor rank/shape mismatch";
        return false;
    }
    const int64_t n = h_in->shape[0];
    const int64_t H = h_in->shape[1];
    const int64_t C = c_in->shape[1];
    const int64_t gr = g_in->shape[0];
    const int64_t gc = g_in->shape[1];
    const int64_t kv_h = k_in->shape[0];
    const int64_t cap = k_in->shape[1];
    const int64_t hd = k_in->shape[2];
    if (n <= 0 || H <= 0 || C <= 0 || gr <= 0 || gc <= 0 || kv_h <= 0 || cap <= 0 || hd <= 0 ||
        n > cap || static_cast<uint64_t>(cap) > static_cast<uint64_t>(kRecurrentSeqPosMask) ||
        c_in->shape[0] != n || k_new->shape[0] != kv_h || k_new->shape[1] != n || k_new->shape[2] != hd) {
        if (err_out) *err_out = "recurrent graph dimension mismatch";
        return false;
    }
    size_t bytes_check = 0u;
    if (!checked_shape_bytes(h_in->shape, sizeof(float), &bytes_check) ||
        !checked_shape_bytes(c_in->shape, sizeof(float), &bytes_check) ||
        !checked_shape_bytes(g_in->shape, sizeof(uint16_t), &bytes_check) ||
        !checked_shape_bytes(k_in->shape, sizeof(uint16_t), &bytes_check) ||
        !checked_shape_bytes(k_new->shape, sizeof(uint16_t), &bytes_check)) {
        if (err_out) *err_out = "recurrent graph tensor size overflow";
        return false;
    }
    RecurrentSpec spec{
        static_cast<size_t>(n), static_cast<size_t>(H), static_cast<size_t>(C),
        static_cast<size_t>(gr), static_cast<size_t>(gc),
        static_cast<size_t>(kv_h), static_cast<size_t>(cap), static_cast<size_t>(hd),
    };
    bool s_h = false, s_g = false, s_k = false, s_v = false;
    auto mark = [&](bool* flag) {
        if (*flag) { if (err_out) *err_out = "recurrent graph duplicate output"; return false; }
        *flag = true;
        return true;
    };
    for (const auto& t : outputs) {
        if (t.name == "hidden_out") { if (!mark(&s_h)) return false; }
        else if (t.name == "gdn_out") { if (!mark(&s_g)) return false; }
        else if (t.name == "k_new") { if (!mark(&s_k)) return false; }
        else if (t.name == "v_new") { if (!mark(&s_v)) return false; }
        else if (t.name == "tap_out") {
            if (!mark(&spec.has_tap_out) || !t.is_tensor || !t.is_float16 || t.shape.size() != 2u ||
                t.shape[0] != n || t.shape[1] <= 0 || !checked_shape_bytes(t.shape, sizeof(uint16_t), &bytes_check)) {
                if (err_out) *err_out = "recurrent graph invalid optional output 'tap_out'";
                return false;
            }
            spec.tap_cols = static_cast<size_t>(t.shape[1]);
        } else if (t.name == "gdn_trace") {
            if (!mark(&spec.has_gdn_trace) || !t.is_tensor || !t.is_float16 || t.shape.size() != 2u ||
                t.shape[0] <= 0 || t.shape[1] <= 0 || !checked_shape_bytes(t.shape, sizeof(uint16_t), &bytes_check)) {
                if (err_out) *err_out = "recurrent graph invalid optional output 'gdn_trace'";
                return false;
            }
            spec.trace_rows = static_cast<size_t>(t.shape[0]);
            spec.trace_cols = static_cast<size_t>(t.shape[1]);
        } else {
            if (err_out) *err_out = "recurrent graph unknown output '" + t.name + "'";
            return false;
        }
    }
    *out_spec = spec;
    return true;
}

inline bool infer_kv_pair_spec(
    const std::vector<TensorDesc>& inputs,
    const std::vector<TensorDesc>& outputs,
    KvPairSpec*                    out_spec,
    std::string*                   err_out
) {
    if (!out_spec) return false;
    auto find = [](const std::vector<TensorDesc>& v, const char* name) -> const TensorDesc* {
        for (const auto& t : v) { if (t.name == name) return &t; }
        return nullptr;
    };
    if (inputs.size() != 4u || outputs.size() != 1u) {
        if (err_out) *err_out = "kv_pair graph must have 4 inputs and 1 output";
        return false;
    }
    const auto *h_in = find(inputs, "hidden_in"), *c_in = find(inputs, "ctrl_in");
    const auto *k_in = find(inputs, "k_in"), *v_in = find(inputs, "v_in"), *h_out = find(outputs, "hidden_out");
    if (!h_in || !c_in || !k_in || !v_in || !h_out ||
        !h_in->is_tensor || !c_in->is_tensor || !k_in->is_tensor || !v_in->is_tensor || !h_out->is_tensor ||
        !h_in->is_float32 || !c_in->is_float32 || !h_out->is_float32 || !k_in->is_float16 || !v_in->is_float16) {
        if (err_out) *err_out = "kv_pair graph missing/invalid I/O descriptors";
        return false;
    }
    if (h_in->shape.size() != 2u || c_in->shape.size() != 2u ||
        k_in->shape.size() != 4u || v_in->shape != k_in->shape || h_out->shape != h_in->shape) {
        if (err_out) *err_out = "kv_pair graph tensor rank/shape mismatch";
        return false;
    }
    const int64_t n = h_in->shape[0], H = h_in->shape[1], C = c_in->shape[1];
    const int64_t L = k_in->shape[0], kv_h = k_in->shape[1], cap = k_in->shape[2], hd = k_in->shape[3];
    size_t bytes_check = 0u;
    if (n <= 0 || H <= 0 || C <= 0 || L <= 0 || kv_h <= 0 || cap <= 0 || hd <= 0 || n > cap ||
        static_cast<uint64_t>(cap) > static_cast<uint64_t>(kRecurrentSeqPosMask) || c_in->shape[0] != n ||
        !checked_shape_bytes(h_in->shape, sizeof(float), &bytes_check) ||
        !checked_shape_bytes(c_in->shape, sizeof(float), &bytes_check) ||
        !checked_shape_bytes(k_in->shape, sizeof(uint16_t), &bytes_check)) {
        if (err_out) *err_out = "kv_pair graph dimension or size error";
        return false;
    }
    *out_spec = {static_cast<size_t>(n), static_cast<size_t>(H), static_cast<size_t>(C),
                 static_cast<size_t>(L), static_cast<size_t>(kv_h), static_cast<size_t>(cap), static_cast<size_t>(hd)};
    return true;
}

inline bool infer_kv_pair_append_spec(
    const KvPairSpec&              primary,
    const std::vector<TensorDesc>& inputs,
    const std::vector<TensorDesc>& outputs,
    KvPairAppendSpec*              out_spec,
    std::string*                   err_out
) {
    if (!out_spec) return false;
    auto find = [](const std::vector<TensorDesc>& v, const char* name) -> const TensorDesc* {
        for (const auto& t : v) { if (t.name == name) return &t; }
        return nullptr;
    };
    if (inputs.size() != 2u || outputs.size() != 2u) {
        if (err_out) *err_out = "kv_pair append graph must have 2 inputs and 2 outputs";
        return false;
    }
    const auto *taps_in = find(inputs, "taps_in"), *rope_in = find(inputs, "rope_in");
    const auto *k_new = find(outputs, "k_new"), *v_new = find(outputs, "v_new");
    if (!taps_in || !rope_in || !k_new || !v_new ||
        !taps_in->is_tensor || !rope_in->is_tensor || !k_new->is_tensor || !v_new->is_tensor ||
        !taps_in->is_float16 || !rope_in->is_float32 || !k_new->is_float16 || !v_new->is_float16) {
        if (err_out) *err_out = "kv_pair append graph missing/invalid I/O descriptors";
        return false;
    }
    if (taps_in->shape.size() != 2u || rope_in->shape.size() != 2u ||
        k_new->shape.size() != 4u || v_new->shape != k_new->shape) {
        if (err_out) *err_out = "kv_pair append graph tensor rank/shape mismatch";
        return false;
    }
    const int64_t n_a = taps_in->shape[0], d_t = taps_in->shape[1];
    size_t bytes_check = 0u;
    if (primary.layers == 0u || primary.kv_heads == 0u || primary.head_dim == 0u || primary.max_seq == 0u ||
        n_a <= 0 || d_t <= 0 || static_cast<size_t>(n_a) > primary.max_seq ||
        rope_in->shape[0] != n_a || static_cast<size_t>(rope_in->shape[1]) != primary.head_dim ||
        k_new->shape[0] != static_cast<int64_t>(primary.layers) ||
        k_new->shape[1] != static_cast<int64_t>(primary.kv_heads) ||
        k_new->shape[2] != n_a || k_new->shape[3] != static_cast<int64_t>(primary.head_dim) ||
        !checked_shape_bytes(taps_in->shape, sizeof(uint16_t), &bytes_check) ||
        !checked_shape_bytes(rope_in->shape, sizeof(float), &bytes_check) ||
        !checked_shape_bytes(k_new->shape, sizeof(uint16_t), &bytes_check)) {
        if (err_out) *err_out = "kv_pair append graph dimension or size error";
        return false;
    }
    *out_spec = {static_cast<size_t>(n_a), static_cast<size_t>(d_t),
                 primary.layers, primary.kv_heads, primary.head_dim};
    return true;
}

inline bool recurrent_sibling_compatible(const RecurrentSpec& primary, const RecurrentSpec& pf) {
    return pf.seq_len > 1u &&
           pf.seq_len <= primary.max_seq &&
           pf.seq_len != primary.seq_len &&
           pf.hidden_dim == primary.hidden_dim &&
           pf.ctrl_dim == primary.ctrl_dim &&
           pf.gdn_rows == primary.gdn_rows &&
           pf.gdn_cols == primary.gdn_cols &&
           pf.kv_heads == primary.kv_heads &&
           pf.max_seq == primary.max_seq &&
           pf.head_dim == primary.head_dim;
}

inline bool build_stateless_plan(
    const std::vector<TensorDesc>& inputs,
    const std::vector<TensorDesc>& outputs,
    uint32_t                       max_batch,
    StatelessPlan*                 out_plan,
    std::string*                   err_out
) {
    if (out_plan == nullptr) {
        if (err_out) *err_out = "build_stateless_plan: NULL out_plan";
        return false;
    }
    if (max_batch == 0u) {
        if (err_out) *err_out = "build_stateless_plan: max_batch must be >= 1";
        return false;
    }
    if (inputs.empty() || outputs.empty()) {
        if (err_out) *err_out = "build_stateless_plan: graph must have at least 1 input and 1 output";
        return false;
    }

    auto validate_side = [&](const std::vector<TensorDesc>& descs,
                             const char* side,
                             std::vector<StatelessSlot>* dst) -> bool {
        dst->clear();
        dst->reserve(descs.size());
        for (size_t i = 0; i < descs.size(); ++i) {
            const auto& d = descs[i];
            if (d.name.empty()) {
                if (err_out) *err_out = std::string("build_stateless_plan: empty ") + side + " tensor name";
                return false;
            }
            for (size_t j = 0; j < i; ++j) {
                if (descs[j].name == d.name) {
                    if (err_out) {
                        *err_out = std::string("build_stateless_plan: duplicate ") + side +
                                   " tensor '" + d.name + "'";
                    }
                    return false;
                }
            }
            if (!d.is_tensor || !d.is_float32) {
                if (err_out) {
                    *err_out = std::string("build_stateless_plan: ") + side + " tensor '" +
                               d.name + "' must be a float32 tensor";
                }
                return false;
            }
            if (d.shape.empty() || d.shape.size() > 4u) {
                if (err_out) {
                    *err_out = std::string("build_stateless_plan: ") + side + " tensor '" +
                               d.name + "' rank=" + std::to_string(d.shape.size()) +
                               " out of range [1, 4]";
                }
                return false;
            }
            size_t numel = 0u;
            if (!checked_shape_numel(d.shape, &numel)) {
                if (err_out) {
                    *err_out = std::string("build_stateless_plan: ") + side + " tensor '" +
                               d.name + "' has invalid or overflowing static shape";
                }
                return false;
            }
            StatelessSlot slot;
            slot.name = d.name;
            slot.shape = d.shape;
            slot.numel = numel;
            slot.batched = false;
            dst->push_back(std::move(slot));
        }
        return true;
    };

    StatelessPlan plan;
    if (!validate_side(inputs, "input", &plan.inputs) ||
        !validate_side(outputs, "output", &plan.outputs)) {
        return false;
    }

    // Derive `static_batch`: require matching batch evidence on BOTH inputs and outputs.
    // If at least one input and at least one output have rank >= 2 && shape[0] > 1,
    // and ALL such tensors share the exact same shape[0] in [2, max_batch], mark those
    // slots batched and expose that shared batch size. Otherwise static_batch = 1.
    int64_t shared_batch = 0;
    bool batch_uniform = true;
    bool has_in_batch = false;
    bool has_out_batch = false;
    auto inspect_batch = [&](const std::vector<StatelessSlot>& slots, bool* seen_side) {
        for (const auto& s : slots) {
            if (s.shape.size() >= 2u && s.shape[0] > 1) {
                *seen_side = true;
                if (shared_batch == 0) {
                    shared_batch = s.shape[0];
                } else if (shared_batch != s.shape[0]) {
                    batch_uniform = false;
                }
            }
        }
    };
    inspect_batch(plan.inputs, &has_in_batch);
    inspect_batch(plan.outputs, &has_out_batch);

    if (has_in_batch && has_out_batch && batch_uniform &&
        shared_batch >= 2 && shared_batch <= static_cast<int64_t>(max_batch)) {
        plan.static_batch = static_cast<uint32_t>(shared_batch);
        for (auto& s : plan.inputs) {
            s.batched = (s.shape.size() >= 2u && s.shape[0] == shared_batch);
        }
        for (auto& s : plan.outputs) {
            s.batched = (s.shape.size() >= 2u && s.shape[0] == shared_batch);
        }
    } else {
        plan.static_batch = 1u;
    }

    *out_plan = std::move(plan);
    return true;
}

namespace graph_plan_detail {

template <typename Desc>
inline bool match_stateless_side(
    const std::vector<StatelessSlot>& slots,
    uint32_t                          static_batch,
    uint32_t                          batch_size,
    const Desc*                       descs,
    uint32_t                          count,
    const char*                       side,
    uint32_t*                         slot_map,
    size_t*                           copy_elems,
    uint32_t*                         agreed_lanes,
    std::string*                      err_out
) {
    constexpr uint32_t kUnassigned = std::numeric_limits<uint32_t>::max();
    const size_t n_slots = slots.size();
    if (static_cast<size_t>(count) != n_slots) {
        if (err_out) {
            *err_out = std::string("stateless ") + side + " count mismatch (got " +
                       std::to_string(count) + ", expected " + std::to_string(n_slots) + ")";
        }
        return false;
    }
    for (size_t s = 0; s < n_slots; ++s) {
        slot_map[s] = kUnassigned;
    }

    for (uint32_t i = 0; i < count; ++i) {
        const auto& desc = descs[i];
        if (desc.name == nullptr || desc.data == nullptr) {
            if (err_out) {
                *err_out = std::string("stateless NULL ") + side + " descriptor at index " +
                           std::to_string(i);
            }
            return false;
        }

        size_t slot_idx = n_slots;
        if (std::strcmp(desc.name, slots[i].name.c_str()) == 0) {
            slot_idx = i;
        } else {
            for (size_t s = 0; s < n_slots; ++s) {
                if (std::strcmp(desc.name, slots[s].name.c_str()) == 0) {
                    slot_idx = s;
                    break;
                }
            }
        }
        if (slot_idx == n_slots) {
            if (err_out) {
                *err_out = std::string("unknown stateless ") + side + " tensor '" +
                           desc.name + "'";
            }
            return false;
        }
        if (slot_map[slot_idx] != kUnassigned) {
            if (err_out) {
                *err_out = std::string("duplicate stateless ") + side + " tensor '" +
                           desc.name + "'";
            }
            return false;
        }

        const auto& slot = slots[slot_idx];
        if (static_cast<size_t>(desc.rank) != slot.shape.size()) {
            if (err_out) {
                *err_out = std::string("stateless ") + side + " tensor '" + slot.name +
                           "' rank mismatch";
            }
            return false;
        }

        size_t elems = slot.numel;
        if (!slot.batched) {
            for (size_t d = 0; d < slot.shape.size(); ++d) {
                if (static_cast<int64_t>(desc.dims[d]) != slot.shape[d]) {
                    if (err_out) {
                        *err_out = std::string("stateless ") + side + " tensor '" + slot.name +
                                   "' shape mismatch";
                    }
                    return false;
                }
            }
        } else {
            const uint32_t lanes = desc.dims[0];
            if (lanes != batch_size && lanes != static_batch) {
                if (err_out) {
                    *err_out = std::string("stateless ") + side + " tensor '" + slot.name +
                               "' batch dim mismatch";
                }
                return false;
            }
            if (*agreed_lanes == 0u) {
                *agreed_lanes = lanes;
            } else if (*agreed_lanes != lanes) {
                if (err_out) {
                    *err_out = std::string("stateless ") + side + " tensor '" + slot.name +
                               "' disagrees on batch lane count";
                }
                return false;
            }
            for (size_t d = 1; d < slot.shape.size(); ++d) {
                if (static_cast<int64_t>(desc.dims[d]) != slot.shape[d]) {
                    if (err_out) {
                        *err_out = std::string("stateless ") + side + " tensor '" + slot.name +
                                   "' trailing shape mismatch";
                    }
                    return false;
                }
            }
            elems = static_cast<size_t>(lanes) * (slot.numel / static_cast<size_t>(static_batch));
        }

        slot_map[slot_idx] = i;
        copy_elems[slot_idx] = elems;
    }

    return true;
}

}  // namespace graph_plan_detail

// Zero-heap-allocation hot-path descriptor matcher for ExecMode::Stateless.
// Writes caller index -> slot mappings (`slot_map[slot_idx] = caller_idx`) and
// active element counts (`copy_elems[slot_idx]`) into pre-sized caller buffers.
inline bool match_stateless_call(
    const StatelessPlan&  plan,
    uint32_t              batch_size,
    const VoiceTensorIn*  in_descs,
    uint32_t              n_in,
    const VoiceTensorOut* out_descs,
    uint32_t              n_out,
    uint32_t*             in_slot_map,
    uint32_t*             out_slot_map,
    size_t*               in_copy_elems,
    size_t*               out_copy_elems,
    std::string*          err_out
) {
    if (in_descs == nullptr || out_descs == nullptr ||
        in_slot_map == nullptr || out_slot_map == nullptr ||
        in_copy_elems == nullptr || out_copy_elems == nullptr) {
        if (err_out) *err_out = "match_stateless_call: NULL argument";
        return false;
    }
    if (batch_size == 0u || batch_size > plan.static_batch) {
        if (err_out) {
            *err_out = "batch_size=" + std::to_string(batch_size) +
                       " unsupported (allowed 1.." + std::to_string(plan.static_batch) + ")";
        }
        return false;
    }
    uint32_t agreed_lanes = 0u;
    if (!graph_plan_detail::match_stateless_side(
            plan.inputs, plan.static_batch, batch_size, in_descs, n_in, "input",
            in_slot_map, in_copy_elems, &agreed_lanes, err_out)) {
        return false;
    }
    return graph_plan_detail::match_stateless_side(
        plan.outputs, plan.static_batch, batch_size, out_descs, n_out, "output",
        out_slot_map, out_copy_elems, &agreed_lanes, err_out);
}

// Select the first matching stateless plan (0 = primary, 1.. = alternates) without allocation.
inline size_t select_stateless_plan_index(
    const StatelessPlan* const* plans,
    size_t                      n_plans,
    uint32_t                    batch_size,
    const VoiceTensorIn*        in_descs,
    uint32_t                    n_in,
    const VoiceTensorOut*       out_descs,
    uint32_t                    n_out,
    uint32_t*                   in_slot_map,
    uint32_t*                   out_slot_map,
    size_t*                     in_copy_elems,
    size_t*                     out_copy_elems,
    std::string*                primary_err_out
) {
    for (size_t i = 0u; i < n_plans; ++i) {
        if (!plans[i] || batch_size > plans[i]->static_batch) continue;
        std::string alt_err;
        if (match_stateless_call(
                *plans[i], batch_size, in_descs, n_in, out_descs, n_out,
                in_slot_map, out_slot_map, in_copy_elems, out_copy_elems,
                i == 0u ? primary_err_out : &alt_err)) {
            return i;
        }
    }
    if (primary_err_out && primary_err_out->empty()) {
        *primary_err_out = "no stateless plan matched call descriptors";
    }
    return n_plans;
}

inline bool infer_kv_spec(
    const std::vector<TensorDesc>& inputs,
    const std::vector<TensorDesc>& outputs,
    size_t                         expected_batch,
    size_t                         min_max_seq,
    size_t                         max_max_seq,
    KvSpec*                        out_spec,
    std::string*                   err_out
) {
    if (out_spec == nullptr || expected_batch == 0u ||
        min_max_seq == 0u || max_max_seq < min_max_seq) {
        if (err_out) *err_out = "infer_kv_spec: invalid arguments";
        return false;
    }

    constexpr uint32_t kMaxLayers = 1024u;
    const TensorDesc* x_in_desc = nullptr;
    const TensorDesc* k_in_0_desc = nullptr;
    bool has_cos = false;
    bool has_sin = false;
    std::vector<bool> seen_k_idx;

    for (const auto& t : inputs) {
        if (t.name == "x_in") {
            if (x_in_desc != nullptr) {
                if (err_out) *err_out = "infer_kv_spec: duplicate input 'x_in'";
                return false;
            }
            x_in_desc = &t;
        } else if (t.name == "cos_t") {
            if (has_cos) {
                if (err_out) *err_out = "infer_kv_spec: duplicate input 'cos_t'";
                return false;
            }
            has_cos = true;
        } else if (t.name == "sin_t") {
            if (has_sin) {
                if (err_out) *err_out = "infer_kv_spec: duplicate input 'sin_t'";
                return false;
            }
            has_sin = true;
        } else if (t.name.compare(0, 5, "k_in_") == 0) {
            uint32_t li = 0u;
            if (!parse_layer_index(t.name, "k_in_", kMaxLayers, &li)) {
                if (err_out) *err_out = "infer_kv_spec: invalid KV layer name '" + t.name + "'";
                return false;
            }
            if (li >= seen_k_idx.size()) {
                seen_k_idx.resize(static_cast<size_t>(li) + 1u, false);
            }
            if (seen_k_idx[li]) {
                if (err_out) *err_out = "infer_kv_spec: duplicate input '" + t.name + "'";
                return false;
            }
            seen_k_idx[li] = true;
            if (li == 0u) {
                k_in_0_desc = &t;
            }
        }
    }

    if (seen_k_idx.empty()) {
        if (err_out) *err_out = "infer_kv_spec: missing k_in_0 input";
        return false;
    }
    for (size_t i = 0; i < seen_k_idx.size(); ++i) {
        if (!seen_k_idx[i]) {
            if (err_out) {
                *err_out = "infer_kv_spec: non-contiguous k_in_* indices (missing k_in_" +
                           std::to_string(i) + ")";
            }
            return false;
        }
    }
    if (has_cos != has_sin) {
        if (err_out) *err_out = "infer_kv_spec: cos_t and sin_t must both be present or both absent";
        return false;
    }
    if (x_in_desc == nullptr || k_in_0_desc == nullptr) {
        if (err_out) *err_out = "infer_kv_spec: missing required x_in or k_in_0 input";
        return false;
    }

    const uint32_t layers = static_cast<uint32_t>(seen_k_idx.size());
    const bool has_rope = has_cos;
    const size_t expected_in_count = (has_rope ? 4u : 2u) + 2u * static_cast<size_t>(layers);
    const size_t expected_out_count = 1u + 2u * static_cast<size_t>(layers);
    if (inputs.size() != expected_in_count || outputs.size() != expected_out_count) {
        if (err_out) {
            *err_out = "infer_kv_spec: unexpected I/O count (got " +
                       std::to_string(inputs.size()) + "/" + std::to_string(outputs.size()) +
                       ", expected " + std::to_string(expected_in_count) + "/" +
                       std::to_string(expected_out_count) + ")";
        }
        return false;
    }

    if (!x_in_desc->is_tensor || !x_in_desc->is_float32 || x_in_desc->shape.size() != 3u ||
        x_in_desc->shape[0] != static_cast<int64_t>(expected_batch) ||
        x_in_desc->shape[1] <= 0 || x_in_desc->shape[2] <= 0) {
        if (err_out) *err_out = "infer_kv_spec: invalid x_in shape or type";
        return false;
    }
    if (!k_in_0_desc->is_tensor || !k_in_0_desc->is_float32 || k_in_0_desc->shape.size() != 4u ||
        k_in_0_desc->shape[0] != static_cast<int64_t>(expected_batch) ||
        k_in_0_desc->shape[1] <= 0 ||
        k_in_0_desc->shape[2] < static_cast<int64_t>(min_max_seq) ||
        k_in_0_desc->shape[2] > static_cast<int64_t>(max_max_seq) ||
        k_in_0_desc->shape[3] <= 0) {
        if (err_out) *err_out = "infer_kv_spec: invalid k_in_0 shape or type";
        return false;
    }

    KvSpec spec;
    spec.layers = layers;
    spec.has_rope = has_rope;
    spec.batch = expected_batch;
    spec.seq_len = static_cast<size_t>(x_in_desc->shape[1]);
    spec.hidden_dim = static_cast<size_t>(x_in_desc->shape[2]);
    spec.kv_heads = static_cast<size_t>(k_in_0_desc->shape[1]);
    spec.max_seq = static_cast<size_t>(k_in_0_desc->shape[2]);
    spec.head_dim = static_cast<size_t>(k_in_0_desc->shape[3]);

    if (spec.max_seq > static_cast<size_t>(std::numeric_limits<int64_t>::max()) - spec.seq_len) {
        if (err_out) *err_out = "infer_kv_spec: attn_mask sequence dimension overflow";
        return false;
    }

    const std::vector<int64_t> shape_x{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.hidden_dim)};
    const std::vector<int64_t> shape_mask{
        static_cast<int64_t>(spec.batch),
        1,
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.max_seq + spec.seq_len)};
    const std::vector<int64_t> shape_rope{
        static_cast<int64_t>(spec.batch),
        1,
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.head_dim)};
    const std::vector<int64_t> shape_kv_in{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.kv_heads),
        static_cast<int64_t>(spec.max_seq),
        static_cast<int64_t>(spec.head_dim)};
    const std::vector<int64_t> shape_kv_out{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.kv_heads),
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.head_dim)};

    size_t numel_x = 0u, numel_mask = 0u, numel_rope = 0u, numel_kv_in = 0u, numel_kv_out = 0u;
    if (!checked_shape_numel(shape_x, &numel_x) ||
        !checked_shape_numel(shape_mask, &numel_mask) ||
        (has_rope && !checked_shape_numel(shape_rope, &numel_rope)) ||
        !checked_shape_numel(shape_kv_in, &numel_kv_in) ||
        !checked_shape_numel(shape_kv_out, &numel_kv_out)) {
        if (err_out) *err_out = "infer_kv_spec: tensor element count overflow";
        return false;
    }

    bool seen_x_in = false;
    bool seen_mask = false;
    bool seen_cos = false;
    bool seen_sin = false;
    std::vector<bool> seen_k_in(layers, false);
    std::vector<bool> seen_v_in(layers, false);

    for (const auto& t : inputs) {
        const std::vector<int64_t>* exp_shape = nullptr;
        size_t exp_numel = 0u;
        bool dup = false;
        uint32_t li = 0u;

        if (t.name == "x_in") {
            dup = seen_x_in;
            seen_x_in = true;
            exp_shape = &shape_x;
            exp_numel = numel_x;
        } else if (t.name == "attn_mask") {
            dup = seen_mask;
            seen_mask = true;
            exp_shape = &shape_mask;
            exp_numel = numel_mask;
        } else if (has_rope && t.name == "cos_t") {
            dup = seen_cos;
            seen_cos = true;
            exp_shape = &shape_rope;
            exp_numel = numel_rope;
        } else if (has_rope && t.name == "sin_t") {
            dup = seen_sin;
            seen_sin = true;
            exp_shape = &shape_rope;
            exp_numel = numel_rope;
        } else if (parse_layer_index(t.name, "k_in_", layers, &li)) {
            dup = seen_k_in[li];
            seen_k_in[li] = true;
            exp_shape = &shape_kv_in;
            exp_numel = numel_kv_in;
        } else if (parse_layer_index(t.name, "v_in_", layers, &li)) {
            dup = seen_v_in[li];
            seen_v_in[li] = true;
            exp_shape = &shape_kv_in;
            exp_numel = numel_kv_in;
        }

        if (dup || exp_shape == nullptr ||
            !validate_tensor_spec(t.is_tensor, t.is_float32, t.shape, *exp_shape, exp_numel)) {
            if (err_out) *err_out = "infer_kv_spec: unexpected input '" + t.name + "'";
            return false;
        }
    }

    bool seen_x_out = false;
    std::vector<bool> seen_k_out(layers, false);
    std::vector<bool> seen_v_out(layers, false);

    for (const auto& t : outputs) {
        const std::vector<int64_t>* exp_shape = nullptr;
        size_t exp_numel = 0u;
        bool dup = false;
        uint32_t li = 0u;

        if (t.name == "x_out") {
            dup = seen_x_out;
            seen_x_out = true;
            exp_shape = &shape_x;
            exp_numel = numel_x;
        } else if (parse_layer_index(t.name, "k_out_", layers, &li)) {
            dup = seen_k_out[li];
            seen_k_out[li] = true;
            exp_shape = &shape_kv_out;
            exp_numel = numel_kv_out;
        } else if (parse_layer_index(t.name, "v_out_", layers, &li)) {
            dup = seen_v_out[li];
            seen_v_out[li] = true;
            exp_shape = &shape_kv_out;
            exp_numel = numel_kv_out;
        }

        if (dup || exp_shape == nullptr ||
            !validate_tensor_spec(t.is_tensor, t.is_float32, t.shape, *exp_shape, exp_numel)) {
            if (err_out) *err_out = "infer_kv_spec: unexpected output '" + t.name + "'";
            return false;
        }
    }

    *out_spec = spec;
    return true;
}

inline bool kv_sibling_compatible(
    const KvSpec& primary,
    const KvSpec& sibling,
    bool          require_seq_gt_1,
    size_t        expected_batch
) {
    if (sibling.layers != primary.layers ||
        sibling.has_rope != primary.has_rope ||
        sibling.hidden_dim != primary.hidden_dim ||
        sibling.kv_heads != primary.kv_heads ||
        sibling.head_dim != primary.head_dim ||
        sibling.max_seq != primary.max_seq ||
        sibling.batch != expected_batch) {
        return false;
    }
    return require_seq_gt_1 ? (sibling.seq_len >= 2u) : (sibling.seq_len == 1u);
}

}  // namespace voice_qnn
