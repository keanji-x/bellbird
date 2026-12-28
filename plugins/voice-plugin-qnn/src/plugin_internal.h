// Internal shared types, per-mode executor state, and helpers for the QNN HTP ABI v3 plugin.
#pragma once

#include "voice_accel_plugin.h"
#include "voice_soc_arches.h"
#include "../../common/cache_identity.h"
#include "../../common/perf_bridge.h"
#include "qnn_perf.h"
#include "graph_plan.h"

#include <onnxruntime_cxx_api.h>
#include <onnxruntime_run_options_config_keys.h>

#include <dlfcn.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifdef __ANDROID__
#include <android/log.h>
#define VOICE_QNN_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BellbirdQnn", __VA_ARGS__)
#define VOICE_QNN_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "BellbirdQnn", __VA_ARGS__)
#else
#define VOICE_QNN_LOGI(...) ((void)0)
#define VOICE_QNN_LOGW(...) ((void)0)
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <variant>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define VOICE_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define VOICE_PLUGIN_EXPORT
#endif

namespace voice_qnn_plugin {

using bellbird_perf::perf_boot_ms;
using bellbird_perf::perf_emit;
using bellbird_perf::perf_enabled;

inline constexpr size_t   kDefaultLmMaxSeq = 256u;
inline constexpr size_t   kMinLmMaxSeq     = voice_qnn::kMinManifestLmMaxSeq;
inline constexpr size_t   kMaxLmMaxSeq     = voice_qnn::kMaxManifestLmMaxSeq;
inline constexpr float    kLmMaskNeg       = -100.0f;
inline constexpr uint32_t kMaxBatch        = 4u;
inline constexpr size_t   kLastErrorCap    = 512u;

static_assert(VOICE_PERF_BURST == 0u && VOICE_PERF_SUSTAINED == 1u &&
                  VOICE_PERF_BALANCED == 2u && VOICE_PERF_ECO == 3u,
              "VOICE_PERF_* enum values must match run_opts_by_perf indices 0..3");

// Defined once in voice_plugin_qnn.cpp (thread-local global error buffer).
void set_global_error_cstr(const char* msg) noexcept;
void set_global_error(const std::string& msg) noexcept;
const char* get_global_error() noexcept;

inline bool all_finite(const float* data, size_t n) noexcept {
    return voice_qnn::all_f32_finite(data, n);
}

inline bool checked_mul_size(size_t a, size_t b, size_t* out) noexcept {
    if (!out || (a != 0u && b > std::numeric_limits<size_t>::max() / a)) return false;
    *out = a * b;
    return true;
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu, bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 113u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --e; }
            bits = sign | (e << 23) | ((mant & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void convert_f16_to_f32(const uint16_t* src, float* dst, size_t n) noexcept {
    size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 8u <= n; i += 8u) {
        const uint16x8_t hw = vld1q_u16(src + i);
        float32x4_t lo, hi;
        __asm__(
            "fcvtl %0.4s, %2.4h\n\t"
            "fcvtl2 %1.4s, %2.8h"
            : "=&w"(lo), "=w"(hi)
            : "w"(hw));
        vst1q_f32(dst + i, lo);
        vst1q_f32(dst + i + 4u, hi);
    }
    for (; i + 4u <= n; i += 4u) {
        const uint16x4_t hw = vld1_u16(src + i);
        float32x4_t lo;
        __asm__("fcvtl %0.4s, %1.4h" : "=w"(lo) : "w"(hw));
        vst1q_f32(dst + i, lo);
    }
#endif
    for (; i < n; ++i) dst[i] = f16_bits_to_f32(src[i]);
}

inline void* ort_float_alloc(void* ctx, size_t bytes) noexcept {
    auto* alloc = static_cast<OrtAllocator*>(ctx);
    if (alloc == nullptr) return nullptr;
    void* raw = nullptr;
    OrtStatus* st = Ort::GetApi().AllocatorAlloc(alloc, bytes, &raw);
    if (st != nullptr) {
        Ort::GetApi().ReleaseStatus(st);
        return nullptr;
    }
    return raw;
}

inline void ort_float_free(void* ctx, void* ptr) noexcept {
    auto* alloc = static_cast<OrtAllocator*>(ctx);
    if (alloc == nullptr || ptr == nullptr) return;
    OrtStatus* st = Ort::GetApi().AllocatorFree(alloc, ptr);
    if (st != nullptr) {
        Ort::GetApi().ReleaseStatus(st);
    }
}

inline voice_qnn::FloatAllocOps make_ort_float_alloc_ops(OrtAllocator* alloc) noexcept {
    if (alloc == nullptr) return voice_qnn::FloatAllocOps{};
    return voice_qnn::FloatAllocOps{alloc, &ort_float_alloc, &ort_float_free};
}

inline void release_htp_shared(OrtMemoryInfo*& mi, OrtAllocator*& alloc) noexcept {
    const OrtApi& api = Ort::GetApi();
    if (alloc) { api.ReleaseAllocator(alloc); alloc = nullptr; }
    if (mi) { api.ReleaseMemoryInfo(mi); mi = nullptr; }
}

inline void try_init_htp_shared(
    Ort::Session&   session,
    bool            enabled,
    const char*     sg,
    const char*     role,
    OrtMemoryInfo** out_mi,
    OrtAllocator**  out_alloc,
    bool            allow_input_probe = false
) {
    if (!enabled || !out_mi || !out_alloc) return;
    const OrtApi& api = Ort::GetApi();
    auto try_create_with = [&](OrtAllocatorType alloc_type, int device_id, OrtMemType mem_type) -> bool {
        OrtMemoryInfo* smi = nullptr;
        OrtStatus* st = api.CreateMemoryInfo("QnnHtpShared", alloc_type, device_id, mem_type, &smi);
        if (st != nullptr || smi == nullptr) {
            if (st) api.ReleaseStatus(st);
            return false;
        }
        OrtAllocator* salloc = nullptr;
        st = api.CreateAllocator(session, smi, &salloc);
        if (st == nullptr && salloc != nullptr) {
            *out_mi = smi;
            *out_alloc = salloc;
            return true;
        }
        if (st) api.ReleaseStatus(st);
        api.ReleaseMemoryInfo(smi);
        return false;
    };

    const bool ok = voice_qnn::resolve_htp_shared_allocator(
        enabled,
        allow_input_probe,
        [&]() -> bool {
            return try_create_with(OrtDeviceAllocator, 0, OrtMemTypeDefault);
        },
        [&]() -> bool {
            // Probe session input MemoryInfo descriptors for a matching `QnnHtpShared` entry
            // (enabled only for uniform-domain executors: KvStateful / Stateless).
            try {
                const auto in_mem_infos = session.GetMemoryInfoForInputs();
                for (const auto& info : in_mem_infos) {
                    if (info == nullptr) continue;
                    if (info.GetAllocatorName() == "QnnHtpShared") {
                        return try_create_with(
                            info.GetAllocatorType(), info.GetDeviceId(), info.GetMemoryType());
                    }
                }
            } catch (...) {
            }
            return false;
        });
    if (!ok) {
        VOICE_QNN_LOGW("%s: QnnHtpShared allocator unavailable (%s); using CPU allocator", sg, role);
    }
}

inline void reflect_session_io(
    Ort::Session&                        session,
    std::vector<voice_qnn::TensorDesc>*  out_inputs,
    std::vector<voice_qnn::TensorDesc>*  out_outputs
) {
    Ort::AllocatorWithDefaultOptions alloc;
    const size_t n_in = session.GetInputCount();
    out_inputs->clear();
    out_inputs->reserve(n_in);
    for (size_t i = 0; i < n_in; ++i) {
        voice_qnn::TensorDesc desc;
        auto name_alloc = session.GetInputNameAllocated(i, alloc);
        desc.name = name_alloc.get();
        const auto type_info = session.GetInputTypeInfo(i);
        desc.is_tensor = (type_info.GetONNXType() == ONNX_TYPE_TENSOR);
        if (desc.is_tensor) {
            const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            const auto etype = tensor_info.GetElementType();
            desc.is_float32 = (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
            desc.is_float16 = (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
            desc.shape = tensor_info.GetShape();
        }
        out_inputs->push_back(std::move(desc));
    }

    const size_t n_out = session.GetOutputCount();
    out_outputs->clear();
    out_outputs->reserve(n_out);
    for (size_t i = 0; i < n_out; ++i) {
        voice_qnn::TensorDesc desc;
        auto name_alloc = session.GetOutputNameAllocated(i, alloc);
        desc.name = name_alloc.get();
        const auto type_info = session.GetOutputTypeInfo(i);
        desc.is_tensor = (type_info.GetONNXType() == ONNX_TYPE_TENSOR);
        if (desc.is_tensor) {
            const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            const auto etype = tensor_info.GetElementType();
            desc.is_float32 = (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
            desc.is_float16 = (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
            desc.shape = tensor_info.GetShape();
        }
        out_outputs->push_back(std::move(desc));
    }
}

// ---------------------------------------------------------------------------
// Per-mode segregated executor state structs
// ---------------------------------------------------------------------------

struct StatelessAlt {
    Ort::Session* session = nullptr;
    uint32_t* last_perf_hint = nullptr;
    voice_qnn::StatelessPlan plan;
    OrtMemoryInfo* shared_mem_info = nullptr;
    OrtAllocator* shared_alloc = nullptr;
    bool uses_shared = false;
    std::vector<voice_qnn::FloatBuf> in_bufs;
    std::vector<voice_qnn::FloatBuf> out_bufs;
    std::vector<const char*> in_names;
    std::vector<const char*> out_names;
    std::vector<Ort::Value> in_tensors;
    std::vector<Ort::Value> out_tensors;

    ~StatelessAlt() noexcept {
        // Strict teardown: Ort::Value -> FloatBuf -> shared_alloc/shared_mem_info
        // (sibling Ort::Session lives on QnnPluginHandle and outlives `state`).
        in_tensors.clear();
        out_tensors.clear();
        in_bufs.clear();
        out_bufs.clear();
        release_htp_shared(shared_mem_info, shared_alloc);
    }
};

struct StatelessState {
    voice_qnn::StatelessPlan plan;
    OrtMemoryInfo* shared_mem_info = nullptr;
    OrtAllocator* shared_alloc = nullptr;
    bool uses_shared = false;
    std::vector<voice_qnn::FloatBuf> in_bufs;
    std::vector<voice_qnn::FloatBuf> out_bufs;
    std::vector<const char*> in_names;
    std::vector<const char*> out_names;
    std::vector<Ort::Value> in_tensors;
    std::vector<Ort::Value> out_tensors;
    // Optional weight-shared sibling stateless plans (e.g., `.pf16.ctx.onnx`, `.v8.ctx.onnx`).
    std::vector<std::unique_ptr<StatelessAlt>> alts;
    std::vector<const voice_qnn::StatelessPlan*> plan_ptrs;
    std::vector<uint32_t> scratch_in_map;
    std::vector<uint32_t> scratch_out_map;
    std::vector<size_t> scratch_in_copy;
    std::vector<size_t> scratch_out_copy;
    std::vector<Ort::Value> scratch_zc_in;
    std::vector<Ort::Value> scratch_zc_out;

    ~StatelessState() noexcept {
        alts.clear();
        scratch_zc_in.clear();
        scratch_zc_out.clear();
        in_tensors.clear();
        out_tensors.clear();
        in_bufs.clear();
        out_bufs.clear();
        release_htp_shared(shared_mem_info, shared_alloc);
    }
};

struct BatchDecode {
    std::unique_ptr<Ort::Session> session;
    OrtMemoryInfo* shared_mem_info = nullptr;
    OrtAllocator* shared_alloc = nullptr;
    bool uses_shared = false;
    uint32_t last_perf_hint = 0u;
    std::array<size_t, 4> positions{};
    voice_qnn::FloatBuf lm_x_in_buf;
    voice_qnn::FloatBuf lm_x_out_buf;
    voice_qnn::FloatBuf lm_mask_buf;
    voice_qnn::FloatBuf lm_cos_buf;
    voice_qnn::FloatBuf lm_sin_buf;
    std::vector<voice_qnn::FloatBuf> lm_k_in_bufs;
    std::vector<voice_qnn::FloatBuf> lm_v_in_bufs;
    std::vector<voice_qnn::FloatBuf> lm_k_out_bufs;
    std::vector<voice_qnn::FloatBuf> lm_v_out_bufs;
    std::vector<std::string> lm_in_name_strs;
    std::vector<std::string> lm_out_name_strs;
    std::vector<const char*> lm_in_names;
    std::vector<const char*> lm_out_names;
    std::vector<Ort::Value> lm_in_tensors;
    std::vector<Ort::Value> lm_out_tensors;

    ~BatchDecode() noexcept {
        // Strict teardown: Ort::Value -> FloatBuf -> shared_alloc/shared_mem_info -> Ort::Session.
        lm_in_tensors.clear();
        lm_out_tensors.clear();
        lm_k_in_bufs.clear();
        lm_v_in_bufs.clear();
        lm_k_out_bufs.clear();
        lm_v_out_bufs.clear();
        lm_x_in_buf.clear();
        lm_x_out_buf.clear();
        lm_mask_buf.clear();
        lm_cos_buf.clear();
        lm_sin_buf.clear();
        release_htp_shared(shared_mem_info, shared_alloc);
        session.reset();
    }
};

struct KvState {
    voice_qnn::KvSpec spec;
    OrtMemoryInfo* shared_mem_info = nullptr;
    OrtAllocator* shared_alloc = nullptr;
    bool uses_shared = false;
    size_t prefill_chunk = 0u;
    uint32_t valid_len = 0u;
    uint32_t dirty_len = 0u;
    voice_qnn::FloatBuf x_in_buf;
    voice_qnn::FloatBuf x_out_buf;
    voice_qnn::FloatBuf mask_buf;
    voice_qnn::FloatBuf cos_buf;
    voice_qnn::FloatBuf sin_buf;
    std::vector<voice_qnn::FloatBuf> k_in_bufs;
    std::vector<voice_qnn::FloatBuf> v_in_bufs;
    std::vector<voice_qnn::FloatBuf> k_out_bufs;
    std::vector<voice_qnn::FloatBuf> v_out_bufs;
    std::vector<std::string> in_name_strs;
    std::vector<std::string> out_name_strs;
    std::vector<const char*> in_names;
    std::vector<const char*> out_names;
    std::vector<Ort::Value> in_tensors;
    std::vector<Ort::Value> out_tensors;

    // Optional weight-shared chunked prefill buffers (share KV buffers & memory domain with M1).
    voice_qnn::FloatBuf pf16_x_in_buf;
    voice_qnn::FloatBuf pf16_x_out_buf;
    voice_qnn::FloatBuf pf16_mask_buf;
    voice_qnn::FloatBuf pf16_cos_buf;
    voice_qnn::FloatBuf pf16_sin_buf;
    std::vector<voice_qnn::FloatBuf> pf16_k_out_bufs;
    std::vector<voice_qnn::FloatBuf> pf16_v_out_bufs;
    std::vector<std::string> pf16_in_name_strs;
    std::vector<std::string> pf16_out_name_strs;
    std::vector<const char*> pf16_in_names;
    std::vector<const char*> pf16_out_names;
    std::vector<Ort::Value> pf16_in_tensors;
    std::vector<Ort::Value> pf16_out_tensors;

    // Optional weight-shared batch-4 decode session.
    std::unique_ptr<BatchDecode> b4;

    void clear_pf16_buffers() noexcept {
        prefill_chunk = 0u;
        pf16_in_tensors.clear();
        pf16_out_tensors.clear();
        pf16_in_names.clear();
        pf16_out_names.clear();
        pf16_in_name_strs.clear();
        pf16_out_name_strs.clear();
        pf16_k_out_bufs.clear();
        pf16_v_out_bufs.clear();
        pf16_x_in_buf.clear();
        pf16_x_out_buf.clear();
        pf16_mask_buf.clear();
        pf16_cos_buf.clear();
        pf16_sin_buf.clear();
    }

    ~KvState() noexcept {
        // Strict teardown: Ort::Value -> FloatBuf -> shared_alloc/shared_mem_info
        // (primary/pf16 Ort::Session live on QnnPluginHandle and outlive `state`).
        clear_pf16_buffers();
        b4.reset();
        in_tensors.clear();
        out_tensors.clear();
        k_in_bufs.clear();
        v_in_bufs.clear();
        k_out_bufs.clear();
        v_out_bufs.clear();
        x_in_buf.clear();
        x_out_buf.clear();
        mask_buf.clear();
        cos_buf.clear();
        sin_buf.clear();
        release_htp_shared(shared_mem_info, shared_alloc);
    }
};

struct RecurrentBuf {
    OrtAllocator* alloc = nullptr;
    uint16_t* ptr = nullptr;
    size_t count = 0u;
    std::vector<uint16_t> fallback;

    RecurrentBuf() = default;
    RecurrentBuf(const RecurrentBuf&) = delete;
    RecurrentBuf& operator=(const RecurrentBuf&) = delete;
    ~RecurrentBuf() { release(); }

    void assign_zero(OrtAllocator* a, size_t elems) {
        release();
        if (a != nullptr && elems > 0u &&
            elems <= std::numeric_limits<size_t>::max() / sizeof(uint16_t)) {
            void* p = a->Alloc(a, elems * sizeof(uint16_t));
            if (p != nullptr) {
                alloc = a;
                ptr = reinterpret_cast<uint16_t*>(p);
                count = elems;
                std::memset(ptr, 0, elems * sizeof(uint16_t));
                return;
            }
        }
        fallback.assign(elems, 0u);
        ptr = fallback.data();
        count = elems;
    }
    const OrtMemoryInfo* mem_info(const OrtMemoryInfo* shared_mi, const OrtMemoryInfo* cpu_mi) const {
        return (alloc != nullptr && shared_mi != nullptr) ? shared_mi : cpu_mi;
    }
    void zero() {
        if (ptr != nullptr && count > 0u) {
            std::memset(ptr, 0, count * sizeof(uint16_t));
        }
    }
    bool empty() const { return count == 0u; }
    uint16_t* data() { return ptr; }
    const uint16_t* data() const { return ptr; }
    void release() {
        if (alloc != nullptr && ptr != nullptr) {
            alloc->Free(alloc, ptr);
        }
        alloc = nullptr;
        ptr = nullptr;
        count = 0u;
        fallback.clear();
    }
};

struct RecurrentSlot {
    RecurrentBuf gdn_buf[2];
    RecurrentBuf k_buf;
    RecurrentBuf v_buf;
    bool ready = false;
    int gdn_parity = 0;
    uint32_t valid_len = 0u;

    void release() {
        gdn_buf[0].release();
        gdn_buf[1].release();
        k_buf.release();
        v_buf.release();
        ready = false;
        gdn_parity = 0;
        valid_len = 0u;
    }
};

struct RecurrentState {
    static constexpr size_t kMaxSlots = voice_qnn::kRecurrentMaxSlots;
    voice_qnn::RecurrentSpec spec;
    voice_qnn::RecurrentSpec pf_spec;
    voice_qnn::RecurrentSpec verify_spec;
    size_t pf_seq_len = 0u;
    size_t verify_seq_len = 0u;
    OrtMemoryInfo* shared_mem_info = nullptr;
    OrtAllocator* shared_alloc = nullptr;
    std::array<RecurrentSlot, kMaxSlots> slots;
    RecurrentBuf k_new_buf;
    RecurrentBuf v_new_buf;
    RecurrentBuf gdn_stage_buf;
    RecurrentBuf zero_kv_buf;
    RecurrentBuf tap_out_buf;
    RecurrentBuf trace_out_buf;
    std::vector<uint16_t> k_tail_backup;
    std::vector<uint16_t> v_tail_backup;

    ~RecurrentState() {
        for (auto& s : slots) s.release();
        k_new_buf.release();
        v_new_buf.release();
        gdn_stage_buf.release();
        zero_kv_buf.release();
        tap_out_buf.release();
        trace_out_buf.release();
        release_htp_shared(shared_mem_info, shared_alloc);
    }
};

struct KvPairSlot {
    RecurrentBuf k_buf;
    RecurrentBuf v_buf;
    bool ready = false;
    uint32_t valid_len = 0u;

    void release() {
        k_buf.release();
        v_buf.release();
        ready = false;
        valid_len = 0u;
    }
};

struct KvPairAppendEntry {
    size_t                      seq_len = 0u;
    Ort::Session*               session = nullptr;
    voice_qnn::KvPairAppendSpec spec{};
    uint8_t                     last_perf = 0xFFu;
};

struct KvPairState {
    static constexpr size_t kMaxSlots = voice_qnn::kRecurrentMaxSlots;
    voice_qnn::KvPairSpec spec;
    bool has_append = false;
    voice_qnn::KvPairAppendSpec append_spec;
    size_t max_append_seq = 0u;
    std::vector<KvPairAppendEntry> append_entries;
    std::vector<size_t> append_sorted_seqs;
    OrtMemoryInfo* shared_mem_info = nullptr;
    OrtAllocator* shared_alloc = nullptr;
    OrtMemoryInfo* append_shared_mem_info = nullptr;
    OrtAllocator* append_shared_alloc = nullptr;
    std::array<KvPairSlot, kMaxSlots> slots;
    RecurrentBuf k_new_buf;
    RecurrentBuf v_new_buf;
    RecurrentBuf taps_f16_buf;
    std::vector<float> rope_stage_buf;

    ~KvPairState() {
        for (auto& s : slots) s.release();
        k_new_buf.release();
        v_new_buf.release();
        taps_f16_buf.release();
        rope_stage_buf.clear();
        release_htp_shared(append_shared_mem_info, append_shared_alloc);
        release_htp_shared(shared_mem_info, shared_alloc);
    }
};

using ModeState = std::variant<
    std::monostate,
    std::unique_ptr<StatelessState>,
    std::unique_ptr<KvState>,
    std::unique_ptr<RecurrentState>,
    std::unique_ptr<KvPairState>>;

struct QnnPluginHandle {
    voice_qnn::ExecMode mode = voice_qnn::ExecMode::Stateless;
    uint32_t static_batch = 1u;
    std::string subgraph_id;
    std::string runtime_dir;
    std::string model_path;
    char last_error[kLastErrorCap] = "";
    mutable std::mutex err_mu;
    uint16_t hexagon_arch = 0;
    std::mutex run_mu;
    // Per-handle non-PII telemetry (protected by `run_mu`).
    uint64_t primary_calls = 0u;
    uint64_t pf_calls = 0u;
    uint64_t aux_calls = 0u;
    uint64_t run_us = 0u;
    uint64_t boundary_us = 0u;
    const char* htp_shared_perf = "off";
    std::array<const char*, 3> role_htp_shared{"off", "off", "off"};
    uint32_t vtcm_mb = 0u;
    std::array<voice_qnn::RolePerfStat, 3> role_stats{};

    std::unique_ptr<Ort::Session> session;
    std::unique_ptr<Ort::Session> lm_pf16_session;
    std::unique_ptr<Ort::Session> aux_session;
    std::vector<std::unique_ptr<Ort::Session>> append_sessions;
    Ort::MemoryInfo mem_info{nullptr};
    uint32_t initial_perf_hint = 0u;
    uint32_t session_last_perf_hint = 0u;
    uint32_t pf16_last_perf_hint = 0u;
    uint32_t aux_last_perf_hint = 0u;
    Ort::RunOptions default_run_opts{nullptr};
    std::array<Ort::RunOptions, 4> run_opts_by_perf{
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
    };

    // Declared AFTER `session`, `lm_pf16_session`, and `aux_session` so reverse-order
    // destruction frees all Ort::Value tensors, QnnHtpShared buffers, and allocator handles
    // before closing sessions.
    ModeState state;
};

inline void clear_lm_pf16_state(QnnPluginHandle* h) {
    if (auto* kv = std::get_if<std::unique_ptr<KvState>>(&h->state); kv && *kv) {
        (*kv)->clear_pf16_buffers();
    }
    h->lm_pf16_session.reset();
}

inline void clear_handle_error(QnnPluginHandle* h) noexcept {
    if (h != nullptr) {
        std::lock_guard<std::mutex> err_lock(h->err_mu);
        h->last_error[0] = '\0';
    }
}

inline int32_t set_handle_error_cstr(QnnPluginHandle* h, int32_t code, const char* msg) noexcept {
    const char* safe = msg ? msg : "";
    VOICE_QNN_LOGW("%s", safe);
    if (h != nullptr) {
        std::lock_guard<std::mutex> err_lock(h->err_mu);
        std::snprintf(h->last_error, kLastErrorCap, "%s", safe);
    }
    set_global_error_cstr(safe);
    return code;
}

inline int32_t set_handle_error(QnnPluginHandle* h, int32_t code, const std::string& msg) noexcept {
    return set_handle_error_cstr(h, code, msg.c_str());
}

using SteadyClock = std::chrono::steady_clock;

inline uint64_t elapsed_us(SteadyClock::time_point start, SteadyClock::time_point end) noexcept {
    if (end <= start) return 0u;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
}

inline void flush_all_role_stats_locked(QnnPluginHandle* h) noexcept {
    if (h == nullptr) return;
    if (!perf_enabled()) {
        for (auto& rs : h->role_stats) {
            voice_qnn::reset_role_stat(rs);
        }
        return;
    }
    const int64_t now_ms = perf_boot_ms();
    for (size_t i = 0u; i < h->role_stats.size(); ++i) {
        voice_qnn::flush_role_stat(
            h->role_stats[i], h->subgraph_id.c_str(), i,
            h->initial_perf_hint, h->role_htp_shared[i], now_ms, perf_emit);
    }
}

// Accumulates `Session::Run` duration and host boundary overhead under `h->run_mu`.
struct CallTimerGuard {
    QnnPluginHandle* h = nullptr;
    SteadyClock::time_point t0;
    uint64_t run_us = 0u;
    uint64_t call_count = 0u;
    uint64_t ovr_count = 0u;
    size_t role_idx = 0u;
    uint32_t perf_hint = 0u;
    bool has_role = false;
    bool active = false;

    explicit CallTimerGuard(QnnPluginHandle* handle) noexcept : h(handle), t0(SteadyClock::now()) {}
    void record_run(SteadyClock::time_point rs, SteadyClock::time_point re) noexcept {
        run_us += elapsed_us(rs, re);
        active = true;
    }
    void record_run_role(
        size_t r_idx,
        uint32_t p_hint,
        bool used_ovr,
        SteadyClock::time_point rs,
        SteadyClock::time_point re
    ) noexcept {
        run_us += elapsed_us(rs, re);
        role_idx = r_idx;
        perf_hint = p_hint;
        has_role = true;
        call_count += 1u;
        if (used_ovr) ovr_count += 1u;
        active = true;
    }
    ~CallTimerGuard() noexcept {
        if (!active || h == nullptr) return;
        const uint64_t total_us = elapsed_us(t0, SteadyClock::now());
        const uint64_t bnd_us = (total_us > run_us) ? (total_us - run_us) : 0u;
        h->run_us += run_us;
        h->boundary_us += bnd_us;
        if (has_role && role_idx < h->role_stats.size()) {
            if (perf_enabled()) {
                voice_qnn::record_role_stat_step(
                    h->role_stats[role_idx],
                    h->subgraph_id.c_str(),
                    role_idx,
                    h->initial_perf_hint,
                    h->role_htp_shared[role_idx],
                    perf_hint,
                    call_count,
                    ovr_count,
                    run_us,
                    bnd_us,
                    perf_boot_ms(),
                    perf_emit);
            } else {
                for (auto& rs : h->role_stats) {
                    voice_qnn::reset_role_stat(rs);
                }
            }
        }
    }
};

// Must be called while holding `h->run_mu`.
// Callers MUST update `*session_last_perf` only AFTER `session->Run(...)` returns without throwing.
inline const Ort::RunOptions& select_run_opts(
    const QnnPluginHandle* h,
    uint32_t               session_last_perf,
    uint32_t               perf_hint,
    bool*                  used_override_out = nullptr
) {
    if (perf_hint == h->initial_perf_hint && session_last_perf == h->initial_perf_hint) {
        if (used_override_out != nullptr) *used_override_out = false;
        return h->default_run_opts;
    }
    if (used_override_out != nullptr) *used_override_out = true;
    return h->run_opts_by_perf[perf_hint];
}

// ---------------------------------------------------------------------------
// Per-mode executor entrypoints (implemented in src/exec_*.cpp)
// ---------------------------------------------------------------------------

int32_t init_stateless_executor(
    QnnPluginHandle*                          h,
    const std::vector<voice_qnn::TensorDesc>& in_descs,
    const std::vector<voice_qnn::TensorDesc>& out_descs,
    bool                                      aux_is_v8,
    bool                                      htp_shared_enabled,
    std::string*                              err_out
);
int32_t run_stateless(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,
    uint32_t                   n_in,
    const VoiceTensorOut*      outputs,
    uint32_t                   n_out
);

int32_t init_kv_executor(
    QnnPluginHandle*                          h,
    const std::vector<voice_qnn::TensorDesc>& in_descs,
    const std::vector<voice_qnn::TensorDesc>& out_descs,
    std::unique_ptr<Ort::Session>             pending_b4_session,
    bool                                      is_precompiled,
    size_t                                    manifest_lm_max_seq,
    bool                                      htp_shared_enabled,
    std::string*                              err_out
);
int32_t run_kv_batch(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,
    uint32_t                   n_in,
    const VoiceTensorOut*      outputs,
    uint32_t                   n_out
);
int32_t run_kv_shard(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,
    uint32_t                   n_in,
    const VoiceTensorOut*      outputs,
    uint32_t                   n_out
);

int32_t init_recurrent_executor(
    QnnPluginHandle*                          h,
    const std::vector<voice_qnn::TensorDesc>& in_descs,
    const std::vector<voice_qnn::TensorDesc>& out_descs,
    bool                                      aux_is_v8,
    bool                                      htp_shared_enabled,
    std::string*                              err_out
);
int32_t run_recurrent_stateful(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,
    uint32_t                   n_in,
    const VoiceTensorOut*      outputs,
    uint32_t                   n_out
);

int32_t init_kv_pair_executor(
    QnnPluginHandle*                          h,
    const std::vector<voice_qnn::TensorDesc>& in_descs,
    const std::vector<voice_qnn::TensorDesc>& out_descs,
    bool                                      aux_is_append,
    bool                                      htp_shared_enabled,
    bool                                      append_htp_shared_enabled,
    std::string*                              err_out
);
int32_t run_kv_pair_stateful(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,
    uint32_t                   n_in,
    const VoiceTensorOut*      outputs,
    uint32_t                   n_out
);

}  // namespace voice_qnn_plugin
