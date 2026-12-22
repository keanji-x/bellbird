// Native Qualcomm QNN HTP Accelerator Plugin for Bellbird Voice Engine (ABI v3).
// Implements the 6-function versioned C-ABI declared in `voice_accel_plugin.h`
// using ONNX Runtime QNN EP with strict `session.disable_cpu_ep_fallback = 1`.
//
// Model-agnostic data-driven subgraph executor with four modes derived purely
// from reflected ONNX graph I/O:
//   1. ExecMode::Stateless         (any static float32 graph)
//   2. ExecMode::KvStateful        (KV-cache autoregressive shard with "k_in_0..L-1")
//   3. ExecMode::RecurrentStateful (multi-slot FP16 recurrent+KV with "gdn_in/k_in/v_in")
//   4. ExecMode::KvPairStateful    (multi-slot paired draft/append FP16 KV with "k_in/v_in")

#include "voice_accel_plugin.h"
#include "voice_soc_arches.h"
#include "cache_identity.h"
#include "graph_plan.h"

#include <onnxruntime_cxx_api.h>
#include <onnxruntime_run_options_config_keys.h>

#include <sys/stat.h>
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
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define VOICE_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define VOICE_PLUGIN_EXPORT
#endif

namespace {

constexpr size_t kDefaultLmMaxSeq = 256;
constexpr size_t kMinLmMaxSeq = 64;
constexpr size_t kMaxLmMaxSeq = 4096;
constexpr float  kLmMaskNeg = -100.0f;
constexpr uint32_t kMaxBatch = 4u;

static_assert(VOICE_PERF_BURST == 0u && VOICE_PERF_SUSTAINED == 1u &&
                  VOICE_PERF_BALANCED == 2u && VOICE_PERF_ECO == 3u,
              "VOICE_PERF_* enum values must match run_opts_by_perf indices 0..3");

constexpr size_t kLastErrorCap = 512;
thread_local char g_last_error[kLastErrorCap] = "";

void set_global_error_cstr(const char* msg) noexcept {
    std::snprintf(g_last_error, kLastErrorCap, "%s", msg ? msg : "");
}

void set_global_error(const std::string& msg) noexcept {
    set_global_error_cstr(msg.c_str());
}

bool file_readable(const std::string& path) {
    return voice_qnn::file_readable_regular(path);
}

bool file_nonempty(const std::string& path) {
    struct stat st {};
    int fd = voice_qnn::open_regular_nofollow(path, &st);
    if (fd < 0) return false;
    ::close(fd);
    return st.st_size > 0;
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

// Qualcomm's closed-source FastRPC stub (`libcdsprpc.so`) requires `ADSP_LIBRARY_PATH` to locate
// remote Hexagon Skel libraries. Pin the first successfully configured `runtime_dir` once per
// process, verify `setenv` succeeds, and reject conflicting directories rather than mutating
// process-global environment variables repeatedly.
bool configure_adsp_env(const std::string& runtime_dir, std::string* err_out) {
    static std::mutex mu;
    static std::string configured_dir;
    std::lock_guard<std::mutex> lock(mu);
    if (!configured_dir.empty()) {
        if (configured_dir == runtime_dir) {
            return true;
        }
        if (err_out) {
            *err_out = "ADSP_LIBRARY_PATH already pinned to '" + configured_dir +
                       "'; refusing conflicting runtime_dir '" + runtime_dir + "'";
        }
        return false;
    }
    std::string adsp = runtime_dir;
    adsp += ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
    if (::setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1) != 0) {
        if (err_out) {
            *err_out = "setenv(ADSP_LIBRARY_PATH) failed for runtime_dir '" + runtime_dir + "'";
        }
        return false;
    }
    configured_dir = runtime_dir;
    return true;
}

bool is_known_hexagon_arch(uint16_t arch) {
    return voice_qnn_is_known_hexagon_arch(arch);
}

bool has_htp_arch_libs(const std::string& runtime_dir, uint16_t arch) {
    char stub[64];
    char skel[64];
    std::snprintf(stub, sizeof(stub), "libQnnHtpV%uStub.so", static_cast<unsigned>(arch));
    std::snprintf(skel, sizeof(skel), "libQnnHtpV%uSkel.so", static_cast<unsigned>(arch));
    return file_readable(join_path(runtime_dir, stub)) && file_readable(join_path(runtime_dir, skel));
}

// Hardware identification is owned exclusively by Rust HAL (`voice-hal`), which passes the
// authoritative target_tag ("qnn:vNN") explicitly via ABI v3. Never infer or upgrade
// to a newer chip from packaged Stub/Skel filenames or environment variables.
bool parse_qnn_target_tag(const char* target_tag, uint16_t* out_arch) {
    if (target_tag == nullptr) return false;
    const size_t len = ::strnlen(target_tag, 32);
    if (len < 6 || len >= 32) return false;
    if (std::strncmp(target_tag, "qnn:v", 5) != 0) return false;
    if (target_tag[5] < '1' || target_tag[5] > '9') return false;
    uint32_t val = 0;
    for (size_t i = 5; i < len; ++i) {
        const char ch = target_tag[i];
        if (ch < '0' || ch > '9') return false;
        val = val * 10u + static_cast<uint32_t>(ch - '0');
        if (val > 65535u) return false;
    }
    *out_arch = static_cast<uint16_t>(val);
    return true;
}

uint16_t validate_requested_htp_arch(
    const std::string& runtime_dir,
    const char* requested_target_tag,
    std::string* err_out
) {
    uint16_t target_arch = 0;
    if (!parse_qnn_target_tag(requested_target_tag, &target_arch)) {
        if (err_out) {
            *err_out = "requested_target_tag must be an authoritative 'qnn:vNN' tag; refusing self-probe";
        }
        return 0;
    }
    if (!is_known_hexagon_arch(target_arch)) {
        if (err_out) {
            *err_out = "unsupported Hexagon arch v" + std::to_string(static_cast<unsigned>(target_arch));
        }
        return 0;
    }
    if (!has_htp_arch_libs(runtime_dir, target_arch)) {
        if (err_out) {
            *err_out = "missing libQnnHtpV" + std::to_string(static_cast<unsigned>(target_arch)) +
                       "{Stub,Skel}.so in runtime_dir: " + runtime_dir;
        }
        return 0;
    }
    return target_arch;
}

// Resolves QNN HTP performance mode string strictly from `perf_hint`; returns nullptr if unknown.
const char* resolve_perf_mode(uint32_t perf_hint) {
    switch (perf_hint) {
        case VOICE_PERF_BURST:
            return "burst";
        case VOICE_PERF_SUSTAINED:
            return "sustained_high_performance";
        case VOICE_PERF_BALANCED:
            return "balanced";
        case VOICE_PERF_ECO:
            return "low_balanced";
        default:
            return nullptr;
    }
}

Ort::Env& get_ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "voice_plugin_qnn");
    return env;
}

bool all_finite(const float* data, size_t n) {
    // IEEE-754 float32: exponent bits 23..30 all-ones iff NaN or Inf.
    size_t i = 0;
#if defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t acc = vdupq_n_u32(0u);
    for (; i + 16 <= n; i += 16) {
        const uint32x4_t v0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(data + i)), exp_mask), exp_mask);
        const uint32x4_t v1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(data + i + 4)), exp_mask), exp_mask);
        const uint32x4_t v2 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(data + i + 8)), exp_mask), exp_mask);
        const uint32x4_t v3 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(data + i + 12)), exp_mask), exp_mask);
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

float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu, bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) bits = sign;
        else {
            uint32_t e = 113u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --e; }
            bits = sign | (e << 23) | ((mant & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f; std::memcpy(&out, &bits, sizeof(out));
    return out;
}

void convert_f16_to_f32(const uint16_t* src, float* dst, size_t n) noexcept {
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
void release_htp_shared(OrtMemoryInfo*& mi, OrtAllocator*& alloc) noexcept {
    const OrtApi& api = Ort::GetApi();
    if (alloc) { api.ReleaseAllocator(alloc); alloc = nullptr; }
    if (mi) { api.ReleaseMemoryInfo(mi); mi = nullptr; }
}
void try_init_htp_shared(
    Ort::Session&   session,
    bool            enabled,
    const char*     sg,
    const char*     role,
    OrtMemoryInfo** out_mi,
    OrtAllocator**  out_alloc
) {
    if (!enabled || !out_mi || !out_alloc) return;
    const OrtApi& api = Ort::GetApi();
    OrtMemoryInfo* smi = nullptr;
    OrtStatus* st = api.CreateMemoryInfo("QnnHtpShared", OrtDeviceAllocator, 0, OrtMemTypeDefault, &smi);
    if (st != nullptr || smi == nullptr) {
        if (st) api.ReleaseStatus(st);
        VOICE_QNN_LOGW("%s: QnnHtpShared MemoryInfo unavailable (%s); using CPU allocator", sg, role);
        return;
    }
    OrtAllocator* salloc = nullptr;
    st = api.CreateAllocator(session, smi, &salloc);
    if (st == nullptr && salloc != nullptr) {
        *out_mi = smi;
        *out_alloc = salloc;
    } else {
        if (st) api.ReleaseStatus(st);
        api.ReleaseMemoryInfo(smi);
        VOICE_QNN_LOGW("%s: QnnHtpShared CreateAllocator failed (%s); using CPU allocator", sg, role);
    }
}
bool checked_mul_size(size_t a, size_t b, size_t* out) {
    if (!out || (a != 0u && b > std::numeric_limits<size_t>::max() / a)) return false;
    *out = a * b;
    return true;
}

void reflect_session_io(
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

struct LmIoBindingTarget {
    std::vector<float>*              x_in_buf = nullptr;
    std::vector<float>*              x_out_buf = nullptr;
    std::vector<float>*              mask_buf = nullptr;
    std::vector<float>*              cos_buf = nullptr;
    std::vector<float>*              sin_buf = nullptr;
    std::vector<std::vector<float>>* k_in_bufs = nullptr;
    std::vector<std::vector<float>>* v_in_bufs = nullptr;
    std::vector<std::vector<float>>* k_out_bufs = nullptr;
    std::vector<std::vector<float>>* v_out_bufs = nullptr;
    std::vector<std::string>*        in_name_strs = nullptr;
    std::vector<const char*>*        in_names = nullptr;
    std::vector<Ort::Value>*         in_tensors = nullptr;
    std::vector<std::string>*        out_name_strs = nullptr;
    std::vector<const char*>*        out_names = nullptr;
    std::vector<Ort::Value>*         out_tensors = nullptr;
};

// Bind pre-allocated buffers to Ort::Value tensors using I/O descriptors
// already reflected and validated by `voice_qnn::infer_kv_spec`.
bool bind_kv_session_io(
    const std::vector<voice_qnn::TensorDesc>& in_descs,
    const std::vector<voice_qnn::TensorDesc>& out_descs,
    const Ort::MemoryInfo&                    mem_info,
    const std::string&                        sg,
    const char*                               label,
    const voice_qnn::KvSpec&                  spec,
    const LmIoBindingTarget&                  target,
    std::string*                              err_out
) {
    const uint32_t layers = spec.layers;
    const bool has_rope = spec.has_rope;

    const std::array<int64_t, 3> shape_x{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.hidden_dim)};
    const std::array<int64_t, 4> shape_mask{
        static_cast<int64_t>(spec.batch),
        1,
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.max_seq + spec.seq_len)};
    const std::array<int64_t, 4> shape_rope{
        static_cast<int64_t>(spec.batch),
        1,
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.head_dim)};
    const std::array<int64_t, 4> shape_kv_in{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.kv_heads),
        static_cast<int64_t>(spec.max_seq),
        static_cast<int64_t>(spec.head_dim)};
    const std::array<int64_t, 4> shape_kv_out{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.kv_heads),
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.head_dim)};

    target.in_tensors->clear();
    target.in_names->clear();
    target.in_name_strs->clear();
    target.out_tensors->clear();
    target.out_names->clear();
    target.out_name_strs->clear();

    target.in_name_strs->reserve(in_descs.size());
    target.in_tensors->reserve(in_descs.size());
    for (const auto& desc : in_descs) {
        const std::string& name = desc.name;
        float* ptr = nullptr;
        const int64_t* dims_ptr = nullptr;
        size_t rank = 0;
        size_t len = 0;
        uint32_t li = 0u;

        if (name == "x_in") {
            ptr = target.x_in_buf->data();
            len = target.x_in_buf->size();
            dims_ptr = shape_x.data();
            rank = shape_x.size();
        } else if (name == "attn_mask") {
            ptr = target.mask_buf->data();
            len = target.mask_buf->size();
            dims_ptr = shape_mask.data();
            rank = shape_mask.size();
        } else if (has_rope && name == "cos_t") {
            ptr = target.cos_buf->data();
            len = target.cos_buf->size();
            dims_ptr = shape_rope.data();
            rank = shape_rope.size();
        } else if (has_rope && name == "sin_t") {
            ptr = target.sin_buf->data();
            len = target.sin_buf->size();
            dims_ptr = shape_rope.data();
            rank = shape_rope.size();
        } else if (voice_qnn::parse_layer_index(name, "k_in_", layers, &li)) {
            ptr = (*target.k_in_bufs)[li].data();
            len = (*target.k_in_bufs)[li].size();
            dims_ptr = shape_kv_in.data();
            rank = shape_kv_in.size();
        } else if (voice_qnn::parse_layer_index(name, "v_in_", layers, &li)) {
            ptr = (*target.v_in_bufs)[li].data();
            len = (*target.v_in_bufs)[li].size();
            dims_ptr = shape_kv_in.data();
            rank = shape_kv_in.size();
        }

        if (ptr == nullptr ||
            !voice_qnn::validate_tensor_spec(
                desc.is_tensor, desc.is_float32, desc.shape, dims_ptr, rank, len)) {
            if (err_out != nullptr) {
                *err_out = "voice_accel_open_v3(" + sg + "): failed binding " + label +
                           " input '" + name + "'";
            }
            return false;
        }
        target.in_name_strs->push_back(name);
        target.in_tensors->push_back(Ort::Value::CreateTensor<float>(
            mem_info, ptr, len, dims_ptr, rank));
    }
    target.in_names->reserve(in_descs.size());
    for (const auto& s : *target.in_name_strs) {
        target.in_names->push_back(s.c_str());
    }

    target.out_name_strs->reserve(out_descs.size());
    target.out_tensors->reserve(out_descs.size());
    for (const auto& desc : out_descs) {
        const std::string& name = desc.name;
        float* ptr = nullptr;
        const int64_t* dims_ptr = nullptr;
        size_t rank = 0;
        size_t len = 0;
        uint32_t li = 0u;

        if (name == "x_out") {
            ptr = target.x_out_buf->data();
            len = target.x_out_buf->size();
            dims_ptr = shape_x.data();
            rank = shape_x.size();
        } else if (voice_qnn::parse_layer_index(name, "k_out_", layers, &li)) {
            ptr = (*target.k_out_bufs)[li].data();
            len = (*target.k_out_bufs)[li].size();
            dims_ptr = shape_kv_out.data();
            rank = shape_kv_out.size();
        } else if (voice_qnn::parse_layer_index(name, "v_out_", layers, &li)) {
            ptr = (*target.v_out_bufs)[li].data();
            len = (*target.v_out_bufs)[li].size();
            dims_ptr = shape_kv_out.data();
            rank = shape_kv_out.size();
        }

        if (ptr == nullptr ||
            !voice_qnn::validate_tensor_spec(
                desc.is_tensor, desc.is_float32, desc.shape, dims_ptr, rank, len)) {
            if (err_out != nullptr) {
                *err_out = "voice_accel_open_v3(" + sg + "): failed binding " + label +
                           " output '" + name + "'";
            }
            return false;
        }
        target.out_name_strs->push_back(name);
        target.out_tensors->push_back(Ort::Value::CreateTensor<float>(
            mem_info, ptr, len, dims_ptr, rank));
    }
    target.out_names->reserve(out_descs.size());
    for (const auto& s : *target.out_name_strs) {
        target.out_names->push_back(s.c_str());
    }

    return true;
}

struct BatchDecode {
    std::unique_ptr<Ort::Session> session;
    uint32_t last_perf_hint = 0u;
    std::array<size_t, 4> positions{};
    std::vector<float> lm_x_in_buf;
    std::vector<float> lm_x_out_buf;
    std::vector<float> lm_mask_buf;
    std::vector<float> lm_cos_buf;
    std::vector<float> lm_sin_buf;
    std::vector<std::vector<float>> lm_k_in_bufs;
    std::vector<std::vector<float>> lm_v_in_bufs;
    std::vector<std::vector<float>> lm_k_out_bufs;
    std::vector<std::vector<float>> lm_v_out_bufs;
    std::vector<std::string> lm_in_name_strs;
    std::vector<std::string> lm_out_name_strs;
    std::vector<const char*> lm_in_names;
    std::vector<const char*> lm_out_names;
    std::vector<Ort::Value> lm_in_tensors;
    std::vector<Ort::Value> lm_out_tensors;
};

struct QnnPluginHandle {
    voice_qnn::ExecMode mode = voice_qnn::ExecMode::Stateless;
    uint32_t static_batch = 1u;
    std::string subgraph_id;
    std::string runtime_dir;
    std::string model_path;
    char last_error[kLastErrorCap] = "";
    uint16_t hexagon_arch = 0;
    std::mutex run_mu;
    // Per-handle non-PII telemetry (protected by `run_mu`).
    uint64_t primary_calls = 0u;
    uint64_t pf_calls = 0u;
    uint64_t aux_calls = 0u;
    uint64_t run_us = 0u;
    uint64_t boundary_us = 0u;

    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem_info{nullptr};
    uint32_t initial_perf_hint = 0u;
    uint32_t session_last_perf_hint = 0u;
    uint32_t pf16_last_perf_hint = 0u;
    Ort::RunOptions default_run_opts{nullptr};
    std::array<Ort::RunOptions, 4> run_opts_by_perf{
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
    };

    // Generic stateless execution plan + pre-allocated scratch buffers
    // (zero heap allocation in voice_accel_run_v3!)
    voice_qnn::StatelessPlan stateless_plan;
    std::vector<std::vector<float>> stateless_in_bufs;
    std::vector<std::vector<float>> stateless_out_bufs;
    std::vector<const char*> stateless_in_names;
    std::vector<const char*> stateless_out_names;
    std::vector<Ort::Value> stateless_in_tensors;
    std::vector<Ort::Value> stateless_out_tensors;
    // Optional weight-shared sibling stateless plans (e.g., `.pf16.ctx.onnx`, `.v8.ctx.onnx`)
    struct StatelessAlt {
        Ort::Session* session = nullptr;
        uint32_t* last_perf_hint = nullptr;
        voice_qnn::StatelessPlan plan;
        std::vector<std::vector<float>> in_bufs;
        std::vector<std::vector<float>> out_bufs;
        std::vector<const char*> in_names;
        std::vector<const char*> out_names;
        std::vector<Ort::Value> in_tensors;
        std::vector<Ort::Value> out_tensors;
    };
    std::vector<std::unique_ptr<StatelessAlt>> stateless_alts;
    std::vector<const voice_qnn::StatelessPlan*> stateless_plan_ptrs;
    std::vector<uint32_t> scratch_in_map;
    std::vector<uint32_t> scratch_out_map;
    std::vector<size_t> scratch_in_copy;
    std::vector<size_t> scratch_out_copy;
    std::vector<Ort::Value> scratch_zc_in;
    std::vector<Ort::Value> scratch_zc_out;

    // Generic static-KV shard spec + pre-allocated buffers
    // (zero heap allocation & zero KV FFI copy in run!)
    voice_qnn::KvSpec kv;
    size_t kv_prefill_chunk = 0u;
    uint32_t lm_kv_valid_len = 0u;
    uint32_t lm_kv_dirty_len = 0u;
    std::vector<float> lm_x_in_buf;
    std::vector<float> lm_x_out_buf;
    std::vector<float> lm_mask_buf;
    std::vector<float> lm_cos_buf;
    std::vector<float> lm_sin_buf;
    std::vector<std::vector<float>> lm_k_in_bufs;
    std::vector<std::vector<float>> lm_v_in_bufs;
    std::vector<std::vector<float>> lm_k_out_bufs;
    std::vector<std::vector<float>> lm_v_out_bufs;
    std::vector<std::string> lm_in_name_strs;
    std::vector<std::string> lm_out_name_strs;
    std::vector<const char*> lm_in_names;
    std::vector<const char*> lm_out_names;
    std::vector<Ort::Value> lm_in_tensors;
    std::vector<Ort::Value> lm_out_tensors;

    // Optional weight-shared chunked prefill & batch-decode / auxiliary sibling sessions
    // (share KV buffers & HTP weights with `session`).
    std::unique_ptr<BatchDecode> b4;
    std::unique_ptr<Ort::Session> lm_pf16_session;
    std::unique_ptr<Ort::Session> aux_session;
    uint32_t aux_last_perf_hint = 0u;
    std::vector<float> lm_pf16_x_in_buf;
    std::vector<float> lm_pf16_x_out_buf;
    std::vector<float> lm_pf16_mask_buf;
    std::vector<float> lm_pf16_cos_buf;
    std::vector<float> lm_pf16_sin_buf;
    std::vector<std::vector<float>> lm_pf16_k_out_bufs;
    std::vector<std::vector<float>> lm_pf16_v_out_bufs;
    std::vector<std::string> lm_pf16_in_name_strs;
    std::vector<std::string> lm_pf16_out_name_strs;
    std::vector<const char*> lm_pf16_in_names;
    std::vector<const char*> lm_pf16_out_names;
    std::vector<Ort::Value> lm_pf16_in_tensors;
    std::vector<Ort::Value> lm_pf16_out_tensors;

    // Optional multi-slot FP16 recurrent+KV state bank (ExecMode::RecurrentStateful)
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
    struct RecurrentBank {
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

        ~RecurrentBank() {
            for (auto& s : slots) s.release();
            k_new_buf.release(); v_new_buf.release(); gdn_stage_buf.release();
            zero_kv_buf.release(); tap_out_buf.release(); trace_out_buf.release();
            release_htp_shared(shared_mem_info, shared_alloc);
        }
    };
    struct KvPairSlot {
        RecurrentBuf k_buf, v_buf;
        bool ready = false;
        uint32_t valid_len = 0u;
        void release() { k_buf.release(); v_buf.release(); ready = false; valid_len = 0u; }
    };
    struct KvPairBank {
        static constexpr size_t kMaxSlots = voice_qnn::kRecurrentMaxSlots;
        voice_qnn::KvPairSpec spec;
        bool has_append = false;
        voice_qnn::KvPairAppendSpec append_spec;
        OrtMemoryInfo* shared_mem_info = nullptr;
        OrtAllocator* shared_alloc = nullptr;
        OrtMemoryInfo* append_shared_mem_info = nullptr;
        OrtAllocator* append_shared_alloc = nullptr;
        std::array<KvPairSlot, kMaxSlots> slots;
        RecurrentBuf k_new_buf, v_new_buf, taps_f16_buf;
        ~KvPairBank() {
            for (auto& s : slots) s.release();
            k_new_buf.release(); v_new_buf.release(); taps_f16_buf.release();
            release_htp_shared(append_shared_mem_info, append_shared_alloc);
            release_htp_shared(shared_mem_info, shared_alloc);
        }
    };
    // Declared after `session`, `lm_pf16_session`, `b4`, and `aux_session` so reverse-order
    // destruction frees all QnnHtpShared buffers and allocator handles before closing sessions.
    std::unique_ptr<RecurrentBank> recurrent;
    std::unique_ptr<KvPairBank> kv_pair;
};

void clear_lm_pf16_state(QnnPluginHandle* h) {
    h->kv_prefill_chunk = 0u;
    h->lm_pf16_in_tensors.clear();
    h->lm_pf16_out_tensors.clear();
    h->lm_pf16_in_names.clear();
    h->lm_pf16_out_names.clear();
    h->lm_pf16_in_name_strs.clear();
    h->lm_pf16_out_name_strs.clear();
    h->lm_pf16_k_out_bufs.clear();
    h->lm_pf16_v_out_bufs.clear();
    h->lm_pf16_x_in_buf.clear();
    h->lm_pf16_x_out_buf.clear();
    h->lm_pf16_mask_buf.clear();
    h->lm_pf16_cos_buf.clear();
    h->lm_pf16_sin_buf.clear();
    h->lm_pf16_session.reset();
}

int32_t set_handle_error_cstr(QnnPluginHandle* h, int32_t code, const char* msg) noexcept {
    const char* safe = msg ? msg : "";
    VOICE_QNN_LOGW("%s", safe);
    if (h != nullptr) {
        std::snprintf(h->last_error, kLastErrorCap, "%s", safe);
    }
    set_global_error_cstr(safe);
    return code;
}

int32_t set_handle_error(QnnPluginHandle* h, int32_t code, const std::string& msg) noexcept {
    return set_handle_error_cstr(h, code, msg.c_str());
}

int32_t probe_internal(
    const char*     runtime_dir,
    const char*     requested_target_tag,
    VoiceAccelInfo* out_info,
    std::string*    err_out
) {
    if (runtime_dir == nullptr || runtime_dir[0] == '\0' || out_info == nullptr) {
        if (err_out) *err_out = "voice_accel_probe_v3: invalid NULL/empty argument";
        return VOICE_ACCEL_ERR_INVALID;
    }

    std::memset(out_info, 0, sizeof(*out_info));
    const std::string rdir(runtime_dir);

    if (!file_readable(join_path(rdir, "libQnnHtp.so"))) {
        if (err_out) *err_out = "missing libQnnHtp.so in runtime_dir: " + rdir;
        return VOICE_ACCEL_ERR_UNSUP;
    }
    if (!file_readable(join_path(rdir, "libQnnSystem.so"))) {
        if (err_out) *err_out = "missing libQnnSystem.so in runtime_dir: " + rdir;
        return VOICE_ACCEL_ERR_UNSUP;
    }

    const uint16_t arch = validate_requested_htp_arch(rdir, requested_target_tag, err_out);
    if (arch == 0) {
        return VOICE_ACCEL_ERR_UNSUP;
    }

    const bool fast_rpc_ok = (::access("/dev/adsprpc-smd", R_OK) == 0) ||
                             (::access("/dev/fastrpc-cdsp", R_OK) == 0) ||
                             (::access("/dev/fastrpc-cdsp-secure", R_OK) == 0);
    if (!fast_rpc_ok) {
        if (err_out) *err_out = "FastRPC node (/dev/adsprpc-smd or /dev/fastrpc-cdsp) is not accessible (R) on this device";
        return VOICE_ACCEL_ERR_UNSUP;
    }

    uint32_t flags = VOICE_ACCEL_FLAG_BALANCED;
    if (file_readable(join_path(rdir, "libQnnHtpPrepare.so"))) {
        flags |= VOICE_ACCEL_FLAG_PREPARE;
    }
    if (voice_qnn_arch_supports_native_w4a16(arch)) {
        flags |= VOICE_ACCEL_FLAG_NATIVE_W4A16;
    }

    out_info->abi_version = VOICE_ACCEL_ABI_VERSION;
    out_info->max_batch = kMaxBatch;
    out_info->flags = flags;
    out_info->reserved = 0u;
    std::snprintf(out_info->backend_id, sizeof(out_info->backend_id), "qnn");
    std::snprintf(out_info->target_tag, sizeof(out_info->target_tag),
                  "qnn:v%u", static_cast<unsigned>(arch));
    std::snprintf(out_info->backend_name, sizeof(out_info->backend_name),
                  "qnn-htp-v%u", static_cast<unsigned>(arch));
    return VOICE_ACCEL_OK;
}

bool ensure_parent_dir(const std::string& file_path) {
    const auto slash = file_path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return true;
    const std::string dir = file_path.substr(0, slash);
    struct stat st {};
    if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    return ::mkdir(dir.c_str(), 0755) == 0;
}

using SteadyClock = std::chrono::steady_clock;

inline uint64_t elapsed_us(SteadyClock::time_point start, SteadyClock::time_point end) noexcept {
    if (end <= start) return 0u;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
}

// Accumulates `Session::Run` duration and host boundary overhead under `h->run_mu`.
struct CallTimerGuard {
    QnnPluginHandle* h = nullptr;
    SteadyClock::time_point t0;
    uint64_t run_us = 0u;
    bool active = false;

    explicit CallTimerGuard(QnnPluginHandle* handle) noexcept : h(handle), t0(SteadyClock::now()) {}
    void record_run(SteadyClock::time_point rs, SteadyClock::time_point re) noexcept {
        run_us += elapsed_us(rs, re);
        active = true;
    }
    ~CallTimerGuard() noexcept {
        if (!active || h == nullptr) return;
        const uint64_t total_us = elapsed_us(t0, SteadyClock::now());
        h->run_us += run_us;
        h->boundary_us += (total_us > run_us) ? (total_us - run_us) : 0u;
    }
};

// Must be called while holding `h->run_mu`.
// Avoids attaching `qnn.htp_performance_mode` on every Run() when the requested hint matches
// this specific Ort::Session's already-active initial hint. Callers MUST update
// `*session_last_perf` only AFTER `session->Run(...)` returns without throwing.
const Ort::RunOptions& select_run_opts(
    const QnnPluginHandle* h,
    uint32_t               session_last_perf,
    uint32_t               perf_hint
) {
    if (perf_hint == h->initial_perf_hint && session_last_perf == h->initial_perf_hint) {
        return h->default_run_opts;
    }
    return h->run_opts_by_perf[perf_hint];
}

int32_t run_recurrent_stateful(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    if (!h->recurrent || params->batch_size != 1u ||
        (n_in != 2u && n_in != 3u) || n_out < 1u || n_out > 4u || outputs == nullptr) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent stateful requires batch=1, 2..3 inputs, 1..4 outputs");
    }
    // See `graph_plan.h` for the ABI v3 `seq_pos` slot-packing contract.
    const uint32_t slot_id = voice_qnn::recurrent_slot_id(params->seq_pos);
    const uint32_t pos = voice_qnn::recurrent_seq_pos(params->seq_pos);
    auto& bank = *h->recurrent;
    if (slot_id >= voice_qnn::kRecurrentMaxSlots) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): invalid recurrent slot_id=" + std::to_string(slot_id));
    }

    const VoiceTensorIn* h_in = nullptr;
    const VoiceTensorIn* c_in = nullptr;
    const VoiceTensorIn* g_in = nullptr;
    for (uint32_t i = 0; i < n_in; ++i) {
        if (!inputs[i].name || !inputs[i].data) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: NULL recurrent input");
        }
        const VoiceTensorIn** dst = nullptr;
        if (std::strcmp(inputs[i].name, "hidden_in") == 0) dst = &h_in;
        else if (std::strcmp(inputs[i].name, "ctrl_in") == 0) dst = &c_in;
        else if (std::strcmp(inputs[i].name, "gdn_in") == 0) dst = &g_in;
        else return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: unknown recurrent input");
        if (*dst != nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: duplicate recurrent input");
        }
        *dst = &inputs[i];
    }

    const VoiceTensorOut* h_out = nullptr;
    const VoiceTensorOut* tap_out_req = nullptr;
    const VoiceTensorOut* trace_out_req = nullptr;
    const VoiceTensorOut* gdn_out_req = nullptr;
    for (uint32_t i = 0; i < n_out; ++i) {
        if (!outputs[i].name || !outputs[i].data) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: NULL recurrent output");
        }
        const VoiceTensorOut** dst = nullptr;
        if (std::strcmp(outputs[i].name, "hidden_out") == 0) dst = &h_out;
        else if (std::strcmp(outputs[i].name, "tap_out") == 0) dst = &tap_out_req;
        else if (std::strcmp(outputs[i].name, "gdn_trace") == 0) dst = &trace_out_req;
        else if (std::strcmp(outputs[i].name, "gdn_out") == 0) dst = &gdn_out_req;
        else return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: unknown recurrent output");
        if (*dst != nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: duplicate recurrent output");
        }
        *dst = &outputs[i];
    }

    if (!h_in || !c_in || !h_out || h_in->rank != 2u || c_in->rank != 2u || h_out->rank != 2u) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent stateful tensor name/rank mismatch");
    }

    const size_t n = h_in->dims[0];
    Ort::Session* active_session = nullptr;
    const voice_qnn::RecurrentSpec* active_spec = nullptr;
    uint32_t* active_last_perf = nullptr;
    if (n == bank.spec.seq_len) {
        active_session = h->session.get();
        active_spec = &bank.spec;
        active_last_perf = &h->session_last_perf_hint;
    } else if (bank.pf_seq_len > 1u && n == bank.pf_seq_len && h->lm_pf16_session != nullptr) {
        active_session = h->lm_pf16_session.get();
        active_spec = &bank.pf_spec;
        active_last_perf = &h->pf16_last_perf_hint;
    } else if (bank.verify_seq_len > 1u && n == bank.verify_seq_len && h->aux_session != nullptr) {
        active_session = h->aux_session.get();
        active_spec = &bank.verify_spec;
        active_last_perf = &h->aux_last_perf_hint;
    } else {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): unsupported recurrent seq_len=" + std::to_string(n));
    }
    const auto& spec = *active_spec;
    if (h_in->dims[1] != spec.hidden_dim || c_in->dims[0] != n || c_in->dims[1] != spec.ctrl_dim ||
        h_out->dims[0] != n || h_out->dims[1] != spec.hidden_dim) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent stateful tensor shape mismatch");
    }
    if (g_in != nullptr &&
        (g_in->rank != 2u || g_in->dims[0] != spec.gdn_rows || g_in->dims[1] != spec.gdn_cols)) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent gdn_in override shape mismatch");
    }
    if (tap_out_req != nullptr &&
        (!spec.has_tap_out || tap_out_req->rank != 2u ||
         tap_out_req->dims[0] != n || tap_out_req->dims[1] != spec.tap_cols)) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent tap_out unavailable or shape mismatch");
    }
    if (trace_out_req != nullptr &&
        (!spec.has_gdn_trace || trace_out_req->rank != 2u ||
         trace_out_req->dims[0] != spec.trace_rows || trace_out_req->dims[1] != spec.trace_cols)) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent gdn_trace unavailable or shape mismatch");
    }
    if (gdn_out_req != nullptr &&
        (gdn_out_req->rank != 2u || gdn_out_req->dims[0] != spec.gdn_rows || gdn_out_req->dims[1] != spec.gdn_cols)) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent gdn_out shape mismatch");
    }
    if (n == 0u || n > spec.max_seq || static_cast<size_t>(pos) > spec.max_seq - n) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): pos+n exceeds max_seq");
    }

    const size_t h_elems = n * spec.hidden_dim;
    const size_t c_elems = n * spec.ctrl_dim;
    const size_t gdn_elems = spec.gdn_rows * spec.gdn_cols;
    if (!all_finite(h_in->data, h_elems) || !all_finite(c_in->data, c_elems) ||
        (g_in != nullptr && !all_finite(g_in->data, gdn_elems))) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): non-finite input element");
    }

    std::lock_guard<std::mutex> lock(h->run_mu);
    CallTimerGuard timer(h);
    auto& slot = bank.slots[slot_id];
    if (!voice_qnn::recurrent_pos_valid_with_override(pos, slot.valid_len, g_in != nullptr)) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): non-contiguous recurrent pos=" +
                std::to_string(pos) + " expected=" + std::to_string(slot.valid_len));
    }
    const size_t kv_elems = spec.kv_heads * spec.max_seq * spec.head_dim;
    if (!slot.ready) {
        try {
            voice_qnn::init_recurrent_slot_strong(
                &slot.ready,
                [&]() {
                    slot.gdn_buf[0].assign_zero(bank.shared_alloc, gdn_elems);
                    slot.gdn_buf[1].assign_zero(bank.shared_alloc, gdn_elems);
                    slot.k_buf.assign_zero(bank.shared_alloc, kv_elems);
                    slot.v_buf.assign_zero(bank.shared_alloc, kv_elems);
                    slot.gdn_parity = 0;
                    slot.valid_len = 0u;
                },
                [&]() { slot.release(); });
        } catch (const std::exception& e) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_RUNTIME,
                "voice_accel_run_v3(" + h->subgraph_id + "): recurrent slot alloc failed: " + e.what());
        } catch (...) {
            return set_handle_error_cstr(
                h, VOICE_ACCEL_ERR_RUNTIME,
                "voice_accel_run_v3: recurrent slot alloc failed");
        }
    } else if (pos == 0u && g_in == nullptr) {
        slot.gdn_buf[0].zero();
        slot.k_buf.zero();
        slot.v_buf.zero();
        slot.gdn_parity = 0;
        slot.valid_len = 0u;
    }

    try {
        const bool is_reset = (pos == 0u);
        const int cur = slot.gdn_parity;
        const int nxt = cur ^ 1;
        if (g_in != nullptr) {
            if (!voice_qnn::convert_f32_to_f16_checked(g_in->data, bank.gdn_stage_buf.data(), gdn_elems)) {
                return set_handle_error(
                    h, VOICE_ACCEL_ERR_INVALID,
                    "voice_accel_run_v3(" + h->subgraph_id + "): gdn_in overflows FP16");
            }
        }
        auto* gdn_in_buf = (g_in != nullptr) ? &bank.gdn_stage_buf : &slot.gdn_buf[cur];
        auto* k_in_buf = &slot.k_buf;
        auto* v_in_buf = &slot.v_buf;
        if (is_reset && g_in != nullptr && slot.valid_len > 0u) {
            if (bank.zero_kv_buf.empty()) {
                bank.zero_kv_buf.assign_zero(bank.shared_alloc, kv_elems);
            }
            k_in_buf = &bank.zero_kv_buf;
            v_in_buf = &bank.zero_kv_buf;
        }

        const std::array<int64_t, 2> sh_h{static_cast<int64_t>(n), static_cast<int64_t>(spec.hidden_dim)};
        const std::array<int64_t, 2> sh_c{static_cast<int64_t>(n), static_cast<int64_t>(spec.ctrl_dim)};
        const std::array<int64_t, 2> sh_g{static_cast<int64_t>(spec.gdn_rows), static_cast<int64_t>(spec.gdn_cols)};
        const std::array<int64_t, 3> sh_kv{
            static_cast<int64_t>(spec.kv_heads),
            static_cast<int64_t>(spec.max_seq),
            static_cast<int64_t>(spec.head_dim)};
        const std::array<int64_t, 3> sh_kv_new{
            static_cast<int64_t>(spec.kv_heads),
            static_cast<int64_t>(n),
            static_cast<int64_t>(spec.head_dim)};
        const size_t kv_new_elems = spec.kv_heads * n * spec.head_dim;

        static constexpr const char* kInNames[5] = {"hidden_in", "ctrl_in", "gdn_in", "k_in", "v_in"};
        const OrtMemoryInfo* cpu_mi = static_cast<const OrtMemoryInfo*>(h->mem_info);

        std::array<Ort::Value, 5> in_vals{
            Ort::Value::CreateTensor<float>(h->mem_info, const_cast<float*>(h_in->data), h_elems, sh_h.data(), sh_h.size()),
            Ort::Value::CreateTensor<float>(h->mem_info, const_cast<float*>(c_in->data), c_elems, sh_c.data(), sh_c.size()),
            Ort::Value::CreateTensor(gdn_in_buf->mem_info(bank.shared_mem_info, cpu_mi), gdn_in_buf->data(), gdn_elems * sizeof(uint16_t), sh_g.data(), sh_g.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
            Ort::Value::CreateTensor(k_in_buf->mem_info(bank.shared_mem_info, cpu_mi), k_in_buf->data(), kv_elems * sizeof(uint16_t), sh_kv.data(), sh_kv.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
            Ort::Value::CreateTensor(v_in_buf->mem_info(bank.shared_mem_info, cpu_mi), v_in_buf->data(), kv_elems * sizeof(uint16_t), sh_kv.data(), sh_kv.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
        };

        std::array<const char*, 6> out_names{};
        std::vector<Ort::Value> out_vals;
        out_vals.reserve(6u);
        size_t no_graph = 0u;
        out_names[no_graph++] = "hidden_out";
        out_vals.push_back(Ort::Value::CreateTensor<float>(h->mem_info, h_out->data, h_elems, sh_h.data(), sh_h.size()));
        out_names[no_graph++] = "gdn_out";
        out_vals.push_back(Ort::Value::CreateTensor(slot.gdn_buf[nxt].mem_info(bank.shared_mem_info, cpu_mi), slot.gdn_buf[nxt].data(), gdn_elems * sizeof(uint16_t), sh_g.data(), sh_g.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
        out_names[no_graph++] = "k_new";
        out_vals.push_back(Ort::Value::CreateTensor(bank.k_new_buf.mem_info(bank.shared_mem_info, cpu_mi), bank.k_new_buf.data(), kv_new_elems * sizeof(uint16_t), sh_kv_new.data(), sh_kv_new.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
        out_names[no_graph++] = "v_new";
        out_vals.push_back(Ort::Value::CreateTensor(bank.v_new_buf.mem_info(bank.shared_mem_info, cpu_mi), bank.v_new_buf.data(), kv_new_elems * sizeof(uint16_t), sh_kv_new.data(), sh_kv_new.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
        const std::array<int64_t, 2> sh_tap{static_cast<int64_t>(n), static_cast<int64_t>(spec.tap_cols)};
        const size_t tap_elems = spec.has_tap_out ? (n * spec.tap_cols) : 0u;
        if (spec.has_tap_out) {
            out_names[no_graph++] = "tap_out";
            out_vals.push_back(Ort::Value::CreateTensor(bank.tap_out_buf.mem_info(bank.shared_mem_info, cpu_mi), bank.tap_out_buf.data(), tap_elems * sizeof(uint16_t), sh_tap.data(), sh_tap.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
        }
        const std::array<int64_t, 2> sh_tr{static_cast<int64_t>(spec.trace_rows), static_cast<int64_t>(spec.trace_cols)};
        const size_t tr_elems = spec.has_gdn_trace ? (spec.trace_rows * spec.trace_cols) : 0u;
        if (spec.has_gdn_trace) {
            out_names[no_graph++] = "gdn_trace";
            out_vals.push_back(Ort::Value::CreateTensor(bank.trace_out_buf.mem_info(bank.shared_mem_info, cpu_mi), bank.trace_out_buf.data(), tr_elems * sizeof(uint16_t), sh_tr.data(), sh_tr.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
        }

        const Ort::RunOptions& run_opts = select_run_opts(h, *active_last_perf, params->perf_hint);
        if (active_session == h->session.get()) ++h->primary_calls;
        else if (active_session == h->lm_pf16_session.get()) ++h->pf_calls;
        else ++h->aux_calls;
        const auto run_t0 = SteadyClock::now();
        active_session->Run(
            run_opts,
            kInNames, in_vals.data(), in_vals.size(),
            out_names.data(), out_vals.data(), no_graph);
        timer.record_run(run_t0, SteadyClock::now());
        *active_last_perf = params->perf_hint;

        if (!all_finite(h_out->data, h_elems)) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_RUNTIME,
                "voice_accel_run_v3(" + h->subgraph_id + "): non-finite hidden_out");
        }
        if (!voice_qnn::try_commit_recurrent_step(
                &slot.gdn_parity, &slot.valid_len, pos, static_cast<uint32_t>(n), nxt,
                slot.gdn_buf[nxt].data(), gdn_elems,
                bank.k_new_buf.data(), bank.v_new_buf.data(), kv_new_elems,
                bank.tap_out_buf.data(), tap_elems,
                bank.trace_out_buf.data(), tr_elems)) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_RUNTIME,
                "voice_accel_run_v3(" + h->subgraph_id + "): non-finite FP16 recurrent output");
        }
        if (tap_out_req) convert_f16_to_f32(bank.tap_out_buf.data(), tap_out_req->data, tap_elems);
        if (trace_out_req) convert_f16_to_f32(bank.trace_out_buf.data(), trace_out_req->data, tr_elems);
        if (gdn_out_req) convert_f16_to_f32(slot.gdn_buf[nxt].data(), gdn_out_req->data, gdn_elems);

        if (is_reset && g_in != nullptr) {
            slot.k_buf.zero();
            slot.v_buf.zero();
        }
        const size_t row_u16 = n * spec.head_dim;
        for (size_t head = 0; head < spec.kv_heads; ++head) {
            const size_t src_off = head * row_u16;
            const size_t dst_off = (head * spec.max_seq + pos) * spec.head_dim;
            std::memcpy(slot.k_buf.data() + dst_off, bank.k_new_buf.data() + src_off, row_u16 * sizeof(uint16_t));
            std::memcpy(slot.v_buf.data() + dst_off, bank.v_new_buf.data() + src_off, row_u16 * sizeof(uint16_t));
        }
        h->last_error[0] = '\0';
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown recurrent exception");
    }
}

int32_t run_kv_pair_stateful(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    if (!h->kv_pair || params->batch_size != 1u || n_in != 2u) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: kv_pair requires batch=1, 2 inputs");
    }
    const uint32_t slot_id = voice_qnn::recurrent_slot_id(params->seq_pos);
    const uint32_t pos = voice_qnn::recurrent_seq_pos(params->seq_pos);
    if (slot_id >= voice_qnn::kRecurrentMaxSlots) {
        return set_handle_error(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: invalid kv_pair slot_id=" + std::to_string(slot_id));
    }
    const VoiceTensorIn *h_in = nullptr, *c_in = nullptr, *taps_in = nullptr, *rope_in = nullptr;
    for (uint32_t i = 0; i < n_in; ++i) {
        if (!inputs[i].name || !inputs[i].data) return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "NULL kv_pair input");
        const VoiceTensorIn** dst = nullptr;
        if (std::strcmp(inputs[i].name, "hidden_in") == 0) dst = &h_in;
        else if (std::strcmp(inputs[i].name, "ctrl_in") == 0) dst = &c_in;
        else if (std::strcmp(inputs[i].name, "taps_in") == 0) dst = &taps_in;
        else if (std::strcmp(inputs[i].name, "rope_in") == 0) dst = &rope_in;
        else return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "unknown kv_pair input");
        if (*dst) return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "duplicate kv_pair input");
        *dst = &inputs[i];
    }
    auto& bank = *h->kv_pair;
    const auto& spec = bank.spec;
    const size_t kv_elems = spec.layers * spec.kv_heads * spec.max_seq * spec.head_dim;
    const OrtMemoryInfo* cpu_mi = static_cast<const OrtMemoryInfo*>(h->mem_info);
    auto ensure_slot = [&](QnnPluginHandle::KvPairSlot& slot, bool reset_zero) -> int32_t {
        if (!slot.ready) {
            try {
                voice_qnn::init_recurrent_slot_strong(&slot.ready, [&]() {
                    slot.k_buf.assign_zero(bank.shared_alloc, kv_elems);
                    slot.v_buf.assign_zero(bank.shared_alloc, kv_elems);
                    slot.valid_len = 0u;
                }, [&]() { slot.release(); });
            } catch (const std::exception& e) { return set_handle_error(h, VOICE_ACCEL_ERR_RUNTIME, e.what()); }
              catch (...) { return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "kv_pair slot alloc failed"); }
        } else if (reset_zero) {
            slot.k_buf.zero(); slot.v_buf.zero(); slot.valid_len = 0u;
        }
        return VOICE_ACCEL_OK;
    };
    auto f16_tensor = [&](QnnPluginHandle::RecurrentBuf& buf, size_t elems, const int64_t* sh, size_t rank) {
        return Ort::Value::CreateTensor(buf.mem_info(bank.shared_mem_info, cpu_mi), buf.data(),
                                        elems * sizeof(uint16_t), sh, rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    };
    const OrtMemoryInfo* append_mi =
        voice_qnn::kv_pair_append_uses_htp_shared() ? bank.append_shared_mem_info : nullptr;
    auto append_f16_tensor = [&](QnnPluginHandle::RecurrentBuf& buf, size_t elems, const int64_t* sh, size_t rank) {
        return Ort::Value::CreateTensor(buf.mem_info(append_mi, cpu_mi), buf.data(),
                                        elems * sizeof(uint16_t), sh, rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    };
    if (h_in && c_in) {
        if (!voice_qnn::kv_pair_outputs_valid(false, outputs, n_out) ||
            !outputs[0].name || !outputs[0].data || std::strcmp(outputs[0].name, "hidden_out") != 0)
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair draft requires 1 output 'hidden_out'");
        const VoiceTensorOut* h_out = &outputs[0];
        if (h_in->rank != 2u || c_in->rank != 2u || h_out->rank != 2u ||
            h_in->dims[0] != spec.seq_len || h_in->dims[1] != spec.hidden_dim ||
            c_in->dims[0] != spec.seq_len || c_in->dims[1] != spec.ctrl_dim ||
            h_out->dims[0] != spec.seq_len || h_out->dims[1] != spec.hidden_dim)
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair draft tensor shape mismatch");
        const size_t h_elems = spec.seq_len * spec.hidden_dim, c_elems = spec.seq_len * spec.ctrl_dim;
        if (!all_finite(h_in->data, h_elems) || !all_finite(c_in->data, c_elems))
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "non-finite kv_pair draft input");
        std::lock_guard<std::mutex> lock(h->run_mu);
        CallTimerGuard timer(h);
        auto& slot = bank.slots[slot_id];
        if (pos != slot.valid_len)
            return set_handle_error(h, VOICE_ACCEL_ERR_INVALID, "kv_pair draft pos mismatch: got " + std::to_string(pos));
        if (int32_t rc = ensure_slot(slot, false); rc != VOICE_ACCEL_OK) return rc;
        try {
            const std::array<int64_t, 2> sh_h{static_cast<int64_t>(spec.seq_len), static_cast<int64_t>(spec.hidden_dim)};
            const std::array<int64_t, 2> sh_c{static_cast<int64_t>(spec.seq_len), static_cast<int64_t>(spec.ctrl_dim)};
            const std::array<int64_t, 4> sh_kv{static_cast<int64_t>(spec.layers), static_cast<int64_t>(spec.kv_heads),
                                               static_cast<int64_t>(spec.max_seq), static_cast<int64_t>(spec.head_dim)};
            static constexpr const char* kInNames[4] = {"hidden_in", "ctrl_in", "k_in", "v_in"};
            static constexpr const char* kOutNames[1] = {"hidden_out"};
            std::array<Ort::Value, 4> in_vals{
                Ort::Value::CreateTensor<float>(h->mem_info, const_cast<float*>(h_in->data), h_elems, sh_h.data(), 2),
                Ort::Value::CreateTensor<float>(h->mem_info, const_cast<float*>(c_in->data), c_elems, sh_c.data(), 2),
                f16_tensor(slot.k_buf, kv_elems, sh_kv.data(), 4),
                f16_tensor(slot.v_buf, kv_elems, sh_kv.data(), 4),
            };
            std::array<Ort::Value, 1> out_vals{Ort::Value::CreateTensor<float>(h->mem_info, h_out->data, h_elems, sh_h.data(), 2)};
            ++h->primary_calls;
            const auto run_t0 = SteadyClock::now();
            h->session->Run(select_run_opts(h, h->session_last_perf_hint, params->perf_hint),
                            kInNames, in_vals.data(), 4, kOutNames, out_vals.data(), 1);
            timer.record_run(run_t0, SteadyClock::now());
            h->session_last_perf_hint = params->perf_hint;
            if (!all_finite(h_out->data, h_elems))
                return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "non-finite kv_pair hidden_out");
            h->last_error[0] = '\0';
            return VOICE_ACCEL_OK;
        } catch (const std::exception& e) { return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what()); }
          catch (...) { return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "unknown kv_pair draft exception"); }
    }
    if (taps_in && rope_in) {
        if (!bank.has_append || !h->aux_session)
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_UNSUP, "kv_pair append sibling not loaded");
        if (!voice_qnn::kv_pair_outputs_valid(true, outputs, n_out))
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append expects n_out=0");
        const auto& a = bank.append_spec;
        if (taps_in->rank != 2u || rope_in->rank != 2u ||
            taps_in->dims[0] != a.seq_len || taps_in->dims[1] != a.taps_dim ||
            rope_in->dims[0] != a.seq_len || rope_in->dims[1] != a.head_dim)
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append tensor shape mismatch");
        if (static_cast<size_t>(pos) > spec.max_seq - a.seq_len)
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append pos+n exceeds max_seq");
        const size_t taps_elems = a.seq_len * a.taps_dim, rope_elems = a.seq_len * a.head_dim;
        if (!all_finite(taps_in->data, taps_elems) || !all_finite(rope_in->data, rope_elems))
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "non-finite kv_pair append input");
        std::lock_guard<std::mutex> lock(h->run_mu);
        CallTimerGuard timer(h);
        auto& slot = bank.slots[slot_id];
        if (!voice_qnn::recurrent_pos_contiguous(pos, slot.valid_len))
            return set_handle_error(h, VOICE_ACCEL_ERR_INVALID, "non-contiguous kv_pair append pos=" + std::to_string(pos));
        if (int32_t rc = ensure_slot(slot, false); rc != VOICE_ACCEL_OK) return rc;
        try {
            if (!voice_qnn::convert_f32_to_f16_checked(taps_in->data, bank.taps_f16_buf.data(), taps_elems))
                return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append taps_in overflows FP16");
            const std::array<int64_t, 2> sh_t{static_cast<int64_t>(a.seq_len), static_cast<int64_t>(a.taps_dim)};
            const std::array<int64_t, 2> sh_r{static_cast<int64_t>(a.seq_len), static_cast<int64_t>(a.head_dim)};
            const std::array<int64_t, 4> sh_kn{static_cast<int64_t>(a.layers), static_cast<int64_t>(a.kv_heads),
                                               static_cast<int64_t>(a.seq_len), static_cast<int64_t>(a.head_dim)};
            const size_t kv_new_elems = a.layers * a.kv_heads * a.seq_len * a.head_dim;
            static constexpr const char* kInNames[2] = {"taps_in", "rope_in"};
            static constexpr const char* kOutNames[2] = {"k_new", "v_new"};
            std::array<Ort::Value, 2> in_vals{
                append_f16_tensor(bank.taps_f16_buf, taps_elems, sh_t.data(), 2),
                Ort::Value::CreateTensor<float>(h->mem_info, const_cast<float*>(rope_in->data), rope_elems, sh_r.data(), 2),
            };
            std::array<Ort::Value, 2> out_vals{
                append_f16_tensor(bank.k_new_buf, kv_new_elems, sh_kn.data(), 4),
                append_f16_tensor(bank.v_new_buf, kv_new_elems, sh_kn.data(), 4),
            };
            ++h->aux_calls;
            const auto run_t0 = SteadyClock::now();
            h->aux_session->Run(select_run_opts(h, h->aux_last_perf_hint, params->perf_hint),
                                kInNames, in_vals.data(), 2, kOutNames, out_vals.data(), 2);
            timer.record_run(run_t0, SteadyClock::now());
            h->aux_last_perf_hint = params->perf_hint;
            if (!voice_qnn::try_commit_kv_pair_append_step(
                    &slot.valid_len, pos, static_cast<uint32_t>(a.seq_len),
                    bank.k_new_buf.data(), bank.v_new_buf.data(), kv_new_elems))
                return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "non-finite kv_pair append k_new/v_new");
            if (pos == 0u) {
                slot.k_buf.zero();
                slot.v_buf.zero();
            }
            const size_t row_u16 = a.seq_len * a.head_dim, rows = a.layers * a.kv_heads;
            for (size_t r = 0; r < rows; ++r) {
                const size_t src_off = r * row_u16, dst_off = (r * spec.max_seq + pos) * a.head_dim;
                std::memcpy(slot.k_buf.data() + dst_off, bank.k_new_buf.data() + src_off, row_u16 * sizeof(uint16_t));
                std::memcpy(slot.v_buf.data() + dst_off, bank.v_new_buf.data() + src_off, row_u16 * sizeof(uint16_t));
            }
            h->last_error[0] = '\0';
            return VOICE_ACCEL_OK;
        } catch (const std::exception& e) { return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what()); }
          catch (...) { return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "unknown kv_pair append exception"); }
    }
    return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "invalid kv_pair input pair");
}

int32_t run_stateless(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    if (params->seq_pos != 0u) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): stateless graph requires seq_pos=0");
    }
    uint32_t max_b = h->stateless_plan.static_batch;
    for (const auto& alt : h->stateless_alts) {
        max_b = std::max(max_b, alt->plan.static_batch);
    }
    const uint32_t B = params->batch_size;
    if (B == 0u || B > max_b) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_UNSUP,
            "voice_accel_run_v3(" + h->subgraph_id + "): batch_size=" + std::to_string(B) +
                " unsupported (allowed 1.." + std::to_string(max_b) + ")");
    }
    if (params->perf_hint >= h->run_opts_by_perf.size()) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: invalid perf_hint=" + std::to_string(params->perf_hint));
    }

    std::lock_guard<std::mutex> lock(h->run_mu);
    CallTimerGuard timer(h);

    std::string match_err;
    const size_t plan_idx = voice_qnn::select_stateless_plan_index(
        h->stateless_plan_ptrs.data(), h->stateless_plan_ptrs.size(), B,
        inputs, n_in, outputs, n_out,
        h->scratch_in_map.data(), h->scratch_out_map.data(),
        h->scratch_in_copy.data(), h->scratch_out_copy.data(),
        &match_err);
    if (plan_idx >= h->stateless_plan_ptrs.size()) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): " + match_err);
    }
    const voice_qnn::StatelessPlan* active_plan = &h->stateless_plan;
    Ort::Session* active_session = h->session.get();
    uint32_t* active_last_perf_ptr = &h->session_last_perf_hint;
    auto* active_in_bufs = &h->stateless_in_bufs;
    auto* active_out_bufs = &h->stateless_out_bufs;
    auto* active_in_names = &h->stateless_in_names;
    auto* active_out_names = &h->stateless_out_names;
    auto* active_in_tensors = &h->stateless_in_tensors;
    auto* active_out_tensors = &h->stateless_out_tensors;
    if (plan_idx > 0u) {
        auto& alt = *h->stateless_alts[plan_idx - 1u];
        active_plan = &alt.plan;
        active_session = alt.session;
        active_last_perf_ptr = alt.last_perf_hint;
        active_in_bufs = &alt.in_bufs;
        active_out_bufs = &alt.out_bufs;
        active_in_names = &alt.in_names;
        active_out_names = &alt.out_names;
        active_in_tensors = &alt.in_tensors;
        active_out_tensors = &alt.out_tensors;
    }

    const size_t n_slots_in = active_plan->inputs.size();
    const size_t n_slots_out = active_plan->outputs.size();
    bool exact_zero_copy = true;
    for (size_t s = 0; s < n_slots_in; ++s) {
        const VoiceTensorIn& caller = inputs[h->scratch_in_map[s]];
        const size_t copy_n = h->scratch_in_copy[s];
        if (!all_finite(caller.data, copy_n)) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_INVALID,
                "voice_accel_run_v3(" + h->subgraph_id + "): non-finite input tensor element");
        }
        if (copy_n != active_plan->inputs[s].numel) {
            exact_zero_copy = false;
        }
    }
    for (size_t s = 0; s < n_slots_out; ++s) {
        if (h->scratch_out_copy[s] != active_plan->outputs[s].numel) {
            exact_zero_copy = false;
        }
    }
    // Disallow aliasing between caller input and output slices in zero-copy mode.
    if (exact_zero_copy) {
        for (size_t si = 0; si < n_slots_in && exact_zero_copy; ++si) {
            const float* in_lo = inputs[h->scratch_in_map[si]].data;
            const float* in_hi = in_lo + h->scratch_in_copy[si];
            for (size_t so = 0; so < n_slots_out; ++so) {
                const float* out_lo = outputs[h->scratch_out_map[so]].data;
                const float* out_hi = out_lo + h->scratch_out_copy[so];
                if (in_lo < out_hi && out_lo < in_hi) {
                    exact_zero_copy = false;
                    break;
                }
            }
        }
    }

    try {
        uint32_t& active_last_perf = *active_last_perf_ptr;
        const Ort::RunOptions& run_opts =
            select_run_opts(h, active_last_perf, params->perf_hint);

        if (exact_zero_copy) {
            struct ZeroCopyClearGuard {
                std::vector<Ort::Value>& in;
                std::vector<Ort::Value>& out;
                ~ZeroCopyClearGuard() {
                    in.clear();
                    out.clear();
                }
            };
            h->scratch_zc_in.clear();
            h->scratch_zc_out.clear();
            ZeroCopyClearGuard zc_guard{h->scratch_zc_in, h->scratch_zc_out};
            for (size_t s = 0; s < n_slots_in; ++s) {
                const VoiceTensorIn& caller = inputs[h->scratch_in_map[s]];
                const auto& slot = active_plan->inputs[s];
                h->scratch_zc_in.push_back(Ort::Value::CreateTensor<float>(
                    h->mem_info,
                    const_cast<float*>(caller.data),
                    slot.numel,
                    slot.shape.data(),
                    slot.shape.size()));
            }
            for (size_t s = 0; s < n_slots_out; ++s) {
                const VoiceTensorOut& caller = outputs[h->scratch_out_map[s]];
                const auto& slot = active_plan->outputs[s];
                h->scratch_zc_out.push_back(Ort::Value::CreateTensor<float>(
                    h->mem_info,
                    caller.data,
                    slot.numel,
                    slot.shape.data(),
                    slot.shape.size()));
            }
            if (active_session == h->session.get()) ++h->primary_calls;
            else if (active_session == h->lm_pf16_session.get()) ++h->pf_calls;
            else ++h->aux_calls;
            const auto run_t0 = SteadyClock::now();
            active_session->Run(
                run_opts,
                active_in_names->data(),
                h->scratch_zc_in.data(),
                h->scratch_zc_in.size(),
                active_out_names->data(),
                h->scratch_zc_out.data(),
                h->scratch_zc_out.size());
            timer.record_run(run_t0, SteadyClock::now());
            active_last_perf = params->perf_hint;
        } else {
            for (size_t s = 0; s < n_slots_in; ++s) {
                const VoiceTensorIn& caller = inputs[h->scratch_in_map[s]];
                const size_t copy_n = h->scratch_in_copy[s];
                auto& dst = (*active_in_bufs)[s];
                std::memcpy(dst.data(), caller.data, copy_n * sizeof(float));
                if (copy_n < dst.size()) {
                    std::fill(dst.begin() + static_cast<std::ptrdiff_t>(copy_n), dst.end(), 0.0f);
                }
            }
            if (active_session == h->session.get()) ++h->primary_calls;
            else if (active_session == h->lm_pf16_session.get()) ++h->pf_calls;
            else ++h->aux_calls;
            const auto run_t0 = SteadyClock::now();
            active_session->Run(
                run_opts,
                active_in_names->data(),
                active_in_tensors->data(),
                active_in_tensors->size(),
                active_out_names->data(),
                active_out_tensors->data(),
                active_out_tensors->size());
            timer.record_run(run_t0, SteadyClock::now());
            active_last_perf = params->perf_hint;

            for (size_t s = 0; s < n_slots_out; ++s) {
                const VoiceTensorOut& caller = outputs[h->scratch_out_map[s]];
                std::memcpy(caller.data, (*active_out_bufs)[s].data(),
                            h->scratch_out_copy[s] * sizeof(float));
            }
        }
        h->last_error[0] = '\0';
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown stateless exception");
    }
}

// Keep fixed physical lanes across decode steps, even when shorter sentences finish.
int32_t run_lm_batch(QnnPluginHandle* h, const VoiceAccelRunParams* params,
                     const VoiceTensorIn* in, uint32_t ni, const VoiceTensorOut* out, uint32_t no) {
    auto valid = [](const auto& t, const char* name, size_t n) {
        return t.name && t.data && std::strcmp(t.name, name) == 0 && t.rank == 1 && t.dims[0] == n;
    };
    // ABI v3 max_batch is library-wide. This read-only query reports the actual
    // per-shard capability after optional session creation and binding.
    if (ni == 1 && no == 1 && valid(in[0], "query_b4", 1) && valid(out[0], "b4_ready", 1)) {
        out[0].data[0] = h->b4 ? 1.0f : 0.0f;
        return VOICE_ACCEL_OK;
    }
    if (!h->b4 || no != 1 || !out->data || !out->name || ni == 0)
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 unavailable or invalid descriptors");
    std::lock_guard<std::mutex> lock(h->run_mu);
    CallTimerGuard timer(h);
    auto& b = *h->b4;
    const size_t S = h->kv.max_seq;
    const size_t D = h->kv.head_dim;
    const size_t H = h->kv.hidden_dim;
    const size_t KV = h->kv.kv_heads;
    const uint32_t L = h->kv.layers;
    // Copy the verified B1 prefix once after each prefill. Decode never modifies B1 KV.
    if (ni == 1 && valid(in[0], "save_lane", 1) && valid(out[0], "saved", 1)) {
        const float lane = in[0].data[0];
        if (!(lane >= 0 && lane < 4) || lane != static_cast<int>(lane) ||
            h->lm_kv_valid_len == 0 || h->lm_kv_valid_len > S) return VOICE_ACCEL_ERR_INVALID;
        const size_t id = static_cast<size_t>(lane);
        b.positions[id] = h->lm_kv_valid_len;
        const size_t count = KV * S * D;
        for (uint32_t l = 0; l < L; ++l) {
            std::copy_n(h->lm_k_in_bufs[l].data(), count, b.lm_k_in_bufs[l].data() + id * count);
            std::copy_n(h->lm_v_in_bufs[l].data(), count, b.lm_v_in_bufs[l].data() + id * count);
        }
        out[0].data[0] = static_cast<float>(b.positions[id]);
        return VOICE_ACCEL_OK;
    }
    if (ni != (h->kv.has_rope ? 4u : 2u) || !valid(in[0], "x_in", 4 * H) ||
        !valid(in[1], "positions", 4) || !valid(out[0], "x_out", 4 * H) ||
        (h->kv.has_rope && (!valid(in[2], "cos_t", 4 * D) || !valid(in[3], "sin_t", 4 * D))))
        return VOICE_ACCEL_ERR_INVALID;
    if (!all_finite(in[0].data, 4 * H))
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 non-finite x_in");
    if (h->kv.has_rope &&
        (!all_finite(in[2].data, 4 * D) || !all_finite(in[3].data, 4 * D)))
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 non-finite RoPE cos_t/sin_t");
    for (size_t i = 0; i < 4; ++i) {
        const float pos = in[1].data[i];
        if (pos != -1 && (pos != b.positions[i] || b.positions[i] >= S || b.positions[i] == 0))
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 position mismatch");
        auto mask = b.lm_mask_buf.data() + i * (S + 1);
        const size_t n = pos == -1 ? 0 : b.positions[i];
        std::fill(mask, mask + n, 0.f);
        std::fill(mask + n, mask + S, kLmMaskNeg);
        mask[S] = 0;
    }
    std::copy_n(in[0].data, 4 * H, b.lm_x_in_buf.data());
    if (h->kv.has_rope) {
        std::copy_n(in[2].data, 4 * D, b.lm_cos_buf.data());
        std::copy_n(in[3].data, 4 * D, b.lm_sin_buf.data());
    }
    try {
        const Ort::RunOptions& run_opts =
            select_run_opts(h, b.last_perf_hint, params->perf_hint);
        ++h->aux_calls;
        const auto run_t0 = SteadyClock::now();
        b.session->Run(run_opts, b.lm_in_names.data(),
                       b.lm_in_tensors.data(), b.lm_in_names.size(), b.lm_out_names.data(),
                       b.lm_out_tensors.data(), b.lm_out_names.size());
        timer.record_run(run_t0, SteadyClock::now());
        b.last_perf_hint = params->perf_hint;
    } catch (const std::exception& e) {
        b.positions.fill(0);
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        b.positions.fill(0);
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown LM B4 exception");
    }
    if (!all_finite(b.lm_x_out_buf.data(), 4 * H))
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "LM B4 non-finite x_out");
    for (size_t i = 0; i < 4; ++i) {
        if (in[1].data[i] == -1) continue;
        const size_t pos = b.positions[i]++;
        for (uint32_t l = 0; l < L; ++l) {
            for (size_t head = 0; head < KV; ++head) {
                const size_t row = i * KV + head;
                const size_t dst = (row * S + pos) * D;
                std::copy_n(b.lm_k_out_bufs[l].data() + row * D, D, b.lm_k_in_bufs[l].data() + dst);
                std::copy_n(b.lm_v_out_bufs[l].data() + row * D, D, b.lm_v_in_bufs[l].data() + dst);
            }
        }
    }
    std::copy_n(b.lm_x_out_buf.data(), 4 * H, out[0].data);
    return VOICE_ACCEL_OK;
}

int32_t run_lm_shard(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    if (params->batch_size != 1u) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_UNSUP,
            "voice_accel_run(" + h->subgraph_id + "): LM shard requires batch_size=1");
    }
    const uint32_t L = h->kv.layers;
    const bool has_rope = h->kv.has_rope;
    const size_t H = h->kv.hidden_dim;
    const size_t KV = h->kv.kv_heads;
    const size_t HD = h->kv.head_dim;
    const size_t max_seq = h->kv.max_seq;
    const uint32_t pos = params->seq_pos;
    if (pos >= max_seq) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): kv pos=" + std::to_string(pos) +
                " >= max_seq=" + std::to_string(max_seq));
    }

    const uint32_t expected_in = has_rope ? 3u : 1u;
    if (n_in != expected_in || n_out != 1u) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: LM shard tensor count mismatch");
    }
    const VoiceTensorIn* t_x = nullptr;
    const VoiceTensorIn* t_cos = nullptr;
    const VoiceTensorIn* t_sin = nullptr;
    for (uint32_t i = 0; i < n_in; ++i) {
        if (inputs[i].name == nullptr || inputs[i].data == nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: NULL LM input");
        }
        const VoiceTensorIn** slot = nullptr;
        if (std::strcmp(inputs[i].name, "x_in") == 0) slot = &t_x;
        else if (has_rope && std::strcmp(inputs[i].name, "cos_t") == 0) slot = &t_cos;
        else if (has_rope && std::strcmp(inputs[i].name, "sin_t") == 0) slot = &t_sin;
        else {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: unknown LM input");
        }
        if (*slot != nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: duplicate LM input");
        }
        *slot = &inputs[i];
    }

    if (outputs[0].name == nullptr || outputs[0].data == nullptr ||
        std::strcmp(outputs[0].name, "x_out") != 0) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: invalid LM output descriptor");
    }
    const VoiceTensorOut* t_out = &outputs[0];

    if (t_x == nullptr || (has_rope && (t_cos == nullptr || t_sin == nullptr))) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: missing required LM input");
    }

    if (t_x->rank != 3u || t_x->dims[0] != 1u || t_x->dims[2] != H ||
        t_out->rank != 3u || t_out->dims[0] != 1u || t_out->dims[2] != H ||
        t_x->dims[1] != t_out->dims[1]) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): x_in/x_out must be [1, seq_len, " +
                std::to_string(H) + "]");
    }
    const uint32_t seq_len = t_x->dims[1];
    if (seq_len == 0u || static_cast<size_t>(seq_len) > max_seq - static_cast<size_t>(pos)) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): pos+seq_len (" + std::to_string(pos) + "+" +
                std::to_string(seq_len) + ") exceeds max_seq=" + std::to_string(max_seq));
    }
    if (!all_finite(t_x->data, static_cast<size_t>(seq_len) * H)) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: non-finite LM x_in");
    }
    if (has_rope) {
        if (t_cos->rank != 4u || t_cos->dims[0] != 1u || t_cos->dims[1] != 1u ||
            t_cos->dims[2] != seq_len || t_cos->dims[3] != HD ||
            t_sin->rank != 4u || t_sin->dims[0] != 1u || t_sin->dims[1] != 1u ||
            t_sin->dims[2] != seq_len || t_sin->dims[3] != HD) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_INVALID,
                "voice_accel_run_v3: cos_t/sin_t must be rank-4 [1, 1, seq_len, " +
                    std::to_string(HD) + "]");
        }
        const size_t expected_rope = static_cast<size_t>(seq_len) * HD;
        if (!all_finite(t_cos->data, expected_rope) || !all_finite(t_sin->data, expected_rope)) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: non-finite RoPE cos_t/sin_t");
        }
    }

    if (params->perf_hint >= h->run_opts_by_perf.size()) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: invalid perf_hint=" + std::to_string(params->perf_hint));
    }

    std::lock_guard<std::mutex> lock(h->run_mu);
    CallTimerGuard timer(h);

    // Clear ONLY dirty stale KV positions at or after `pos`.
    // - `pos == 0`: clear `[0..dirty)` (guarantees zero cross-utterance leakage).
    // - `0 < pos < lm_kv_valid_len`: in-place rewind to verified prefix boundary, clearing `[pos..dirty)`.
    // - `pos > lm_kv_valid_len`: reject out-of-order jump so unpopulated KV slots are never attended.
    uint32_t clear_start = 0u;
    uint32_t clear_count = 0u;
    uint32_t new_valid = 0u;
    uint32_t new_dirty = 0u;
    if (!voice_qnn::compute_lm_kv_clear_range(
            pos,
            h->lm_kv_valid_len,
            h->lm_kv_dirty_len,
            static_cast<uint32_t>(max_seq),
            &clear_start,
            &clear_count,
            &new_valid,
            &new_dirty)) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): pos=" + std::to_string(pos) +
                " exceeds valid KV prefix len=" + std::to_string(h->lm_kv_valid_len));
    }
    if (clear_count > 0u) {
        const size_t clear_bytes = static_cast<size_t>(clear_count) * HD * sizeof(float);
        for (uint32_t li = 0; li < L; ++li) {
            for (size_t head = 0; head < KV; ++head) {
                const size_t off = (head * max_seq + static_cast<size_t>(clear_start)) * HD;
                std::memset(h->lm_k_in_bufs[li].data() + off, 0, clear_bytes);
                std::memset(h->lm_v_in_bufs[li].data() + off, 0, clear_bytes);
            }
        }
    }
    h->lm_kv_valid_len = new_valid;
    h->lm_kv_dirty_len = new_dirty;

    try {
        if (seq_len >= 2u && h->lm_pf16_session != nullptr &&
            static_cast<size_t>(seq_len) <= h->kv_prefill_chunk) {
            const Ort::RunOptions& run_opts =
                select_run_opts(h, h->pf16_last_perf_hint, params->perf_hint);
            // Fast weight-shared chunked causal prefill path.
            const size_t S = h->kv_prefill_chunk;
            const size_t total_kv = max_seq + S;
            for (size_t q = 0; q < S; ++q) {
                float* row = h->lm_pf16_mask_buf.data() + q * total_kv;
                for (size_t s = 0; s < pos; ++s) row[s] = 0.0f;
                for (size_t s = pos; s < max_seq; ++s) row[s] = kLmMaskNeg;
                for (size_t k = 0; k <= q; ++k) row[max_seq + k] = 0.0f;
                for (size_t k = q + 1; k < S; ++k) row[max_seq + k] = kLmMaskNeg;
            }

            const size_t valid_x = static_cast<size_t>(seq_len) * H;
            std::memcpy(h->lm_pf16_x_in_buf.data(), t_x->data, valid_x * sizeof(float));
            if (static_cast<size_t>(seq_len) < S) {
                std::memset(
                    h->lm_pf16_x_in_buf.data() + valid_x,
                    0,
                    (S - static_cast<size_t>(seq_len)) * H * sizeof(float));
            }
            if (has_rope) {
                const size_t valid_rope = static_cast<size_t>(seq_len) * HD;
                std::memcpy(h->lm_pf16_cos_buf.data(), t_cos->data, valid_rope * sizeof(float));
                std::memcpy(h->lm_pf16_sin_buf.data(), t_sin->data, valid_rope * sizeof(float));
                for (size_t q = seq_len; q < S; ++q) {
                    float* c_dst = h->lm_pf16_cos_buf.data() + q * HD;
                    float* s_dst = h->lm_pf16_sin_buf.data() + q * HD;
                    std::fill(c_dst, c_dst + HD, 1.0f);
                    std::fill(s_dst, s_dst + HD, 0.0f);
                }
            }

            ++h->pf_calls;
            const auto run_t0 = SteadyClock::now();
            h->lm_pf16_session->Run(
                run_opts,
                h->lm_pf16_in_names.data(),
                h->lm_pf16_in_tensors.data(),
                h->lm_pf16_in_names.size(),
                h->lm_pf16_out_names.data(),
                h->lm_pf16_out_tensors.data(),
                h->lm_pf16_out_names.size());
            timer.record_run(run_t0, SteadyClock::now());
            h->pf16_last_perf_hint = params->perf_hint;

            // Scatter ONLY valid [0..seq_len) tokens per head from [1, KV, S, HD] into [1, KV, max_seq, HD].
            const size_t copy_bytes = static_cast<size_t>(seq_len) * HD * sizeof(float);
            for (uint32_t li = 0; li < L; ++li) {
                for (size_t head = 0; head < KV; ++head) {
                    const size_t dst_off = (head * max_seq + static_cast<size_t>(pos)) * HD;
                    const size_t src_off = (head * S) * HD;
                    std::memcpy(
                        h->lm_k_in_bufs[li].data() + dst_off,
                        h->lm_pf16_k_out_bufs[li].data() + src_off,
                        copy_bytes);
                    std::memcpy(
                        h->lm_v_in_bufs[li].data() + dst_off,
                        h->lm_pf16_v_out_bufs[li].data() + src_off,
                        copy_bytes);
                }
            }
            std::memcpy(t_out->data, h->lm_pf16_x_out_buf.data(), valid_x * sizeof(float));
        } else {
            // Single-token decode (seq_len == 1) or fallback when chunked prefill context is absent/smaller.
            for (uint32_t q = 0; q < seq_len; ++q) {
                const uint32_t cur_pos = pos + q;
                for (size_t s = 0; s < cur_pos; ++s) {
                    h->lm_mask_buf[s] = 0.0f;
                }
                for (size_t s = cur_pos; s < max_seq; ++s) {
                    h->lm_mask_buf[s] = kLmMaskNeg;
                }
                h->lm_mask_buf[max_seq] = 0.0f;

                std::memcpy(
                    h->lm_x_in_buf.data(),
                    t_x->data + static_cast<size_t>(q) * H,
                    H * sizeof(float));
                if (has_rope) {
                    std::memcpy(
                        h->lm_cos_buf.data(),
                        t_cos->data + static_cast<size_t>(q) * HD,
                        HD * sizeof(float));
                    std::memcpy(
                        h->lm_sin_buf.data(),
                        t_sin->data + static_cast<size_t>(q) * HD,
                        HD * sizeof(float));
                }

                const Ort::RunOptions& run_opts =
                    select_run_opts(h, h->session_last_perf_hint, params->perf_hint);
                ++h->primary_calls;
                const auto run_t0 = SteadyClock::now();
                h->session->Run(
                    run_opts,
                    h->lm_in_names.data(),
                    h->lm_in_tensors.data(),
                    h->lm_in_names.size(),
                    h->lm_out_names.data(),
                    h->lm_out_tensors.data(),
                    h->lm_out_names.size());
                timer.record_run(run_t0, SteadyClock::now());
                h->session_last_perf_hint = params->perf_hint;

                // Scatter [1, KV, 1, HD] outputs into persistent [1, KV, max_seq, HD] KV buffers.
                for (uint32_t li = 0; li < L; ++li) {
                    for (size_t head = 0; head < KV; ++head) {
                        const size_t dst_off = (head * max_seq + static_cast<size_t>(cur_pos)) * HD;
                        const size_t src_off = head * HD;
                        std::memcpy(
                            h->lm_k_in_bufs[li].data() + dst_off,
                            h->lm_k_out_bufs[li].data() + src_off,
                            HD * sizeof(float));
                        std::memcpy(
                            h->lm_v_in_bufs[li].data() + dst_off,
                            h->lm_v_out_bufs[li].data() + src_off,
                            HD * sizeof(float));
                    }
                }

                std::memcpy(
                    t_out->data + static_cast<size_t>(q) * H,
                    h->lm_x_out_buf.data(),
                    H * sizeof(float));
            }
        }

        h->lm_kv_valid_len = pos + seq_len;
        h->lm_kv_dirty_len = std::max(h->lm_kv_dirty_len, h->lm_kv_valid_len);
        h->last_error[0] = '\0';
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        h->lm_kv_valid_len = 0u;
        h->lm_kv_dirty_len = static_cast<uint32_t>(max_seq);
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        h->lm_kv_valid_len = 0u;
        h->lm_kv_dirty_len = static_cast<uint32_t>(max_seq);
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown LM exception");
    }
}

}  // namespace

extern "C" {

VOICE_PLUGIN_EXPORT int32_t voice_accel_probe_v3(
    const char*     runtime_dir,
    const char*     requested_target_tag,
    VoiceAccelInfo* out_info
) {
    try {
        std::string err;
        int32_t rc = probe_internal(runtime_dir, requested_target_tag, out_info, &err);
        if (rc != VOICE_ACCEL_OK) {
            VOICE_QNN_LOGW("probe_v3 failed: %s", err.c_str());
            set_global_error(err);
        } else {
            set_global_error("");
        }
        return rc;
    } catch (const std::exception& e) {
        set_global_error_cstr(e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
        set_global_error_cstr("voice_accel_probe_v3: unknown C++ exception");
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_PLUGIN_EXPORT int32_t voice_accel_prepare_cache_v3(
    const char* runtime_dir,
    const char* source_path,
    const char* out_ctx_path,
    uint32_t    opt_level
) {
    std::string tmp_path;
    try {
        if (runtime_dir == nullptr || runtime_dir[0] == '\0' ||
            source_path == nullptr || source_path[0] == '\0' ||
            out_ctx_path == nullptr || out_ctx_path[0] == '\0') {
            set_global_error_cstr("voice_accel_prepare_cache_v3: invalid NULL/empty argument");
            return VOICE_ACCEL_ERR_INVALID;
        }

        const std::string rdir(runtime_dir);
        const std::string src(source_path);
        const std::string dst(out_ctx_path);

        if (!file_readable(src)) {
            set_global_error("voice_accel_prepare_cache_v3: source graph unreadable: " + src);
            return VOICE_ACCEL_ERR_IO;
        }
        if (!file_readable(join_path(rdir, "libQnnHtp.so")) ||
            !file_readable(join_path(rdir, "libQnnHtpPrepare.so"))) {
            set_global_error("voice_accel_prepare_cache_v3: libQnnHtp.so or libQnnHtpPrepare.so missing in " + rdir);
            return VOICE_ACCEL_ERR_UNSUP;
        }

        ensure_parent_dir(dst);
        std::string adsp_err;
        if (!configure_adsp_env(rdir, &adsp_err)) {
            set_global_error("voice_accel_prepare_cache_v3: " + adsp_err);
            return VOICE_ACCEL_ERR_RUNTIME;
        }

        const uint32_t clamped_opt = (opt_level == 0u) ? 3u : std::min<uint32_t>(opt_level, 3u);
        static std::atomic<uint64_t> s_prepare_tmp_seq{0};
        const uint64_t tmp_seq = s_prepare_tmp_seq.fetch_add(1, std::memory_order_relaxed);
        tmp_path = dst + ".tmp." + std::to_string(static_cast<long>(::getpid())) + "." +
                   std::to_string(tmp_seq) + ".onnx";
        ::unlink(tmp_path.c_str());

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
        opts.AddConfigEntry("ep.context_enable", "1");
        opts.AddConfigEntry("ep.context_embed_mode", "1");
        opts.AddConfigEntry("ep.context_file_path", tmp_path.c_str());

        std::unordered_map<std::string, std::string> qnn_opts;
        qnn_opts["backend_path"] = join_path(rdir, "libQnnHtp.so");
        qnn_opts["htp_performance_mode"] = "sustained_high_performance";
        qnn_opts["htp_graph_finalization_optimization_mode"] = std::to_string(clamped_opt);
        qnn_opts["enable_htp_fp16_precision"] = "1";
        qnn_opts["qnn_context_priority"] = "high";
        opts.AppendExecutionProvider("QNN", qnn_opts);

        {
            Ort::Session compile_sess(get_ort_env(), src.c_str(), opts);
            (void)compile_sess;
        }

        if (!file_nonempty(tmp_path)) {
            ::unlink(tmp_path.c_str());
            set_global_error("voice_accel_prepare_cache_v3: QNN EP did not produce context binary at " + tmp_path);
            return VOICE_ACCEL_ERR_RUNTIME;
        }

        if (::rename(tmp_path.c_str(), dst.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            set_global_error("voice_accel_prepare_cache_v3: atomic rename failed to " + dst);
            return VOICE_ACCEL_ERR_IO;
        }

        set_global_error_cstr("");
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        if (!tmp_path.empty()) ::unlink(tmp_path.c_str());
        set_global_error_cstr(e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
        if (!tmp_path.empty()) ::unlink(tmp_path.c_str());
        set_global_error_cstr("voice_accel_prepare_cache_v3: unknown C++ exception");
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_PLUGIN_EXPORT int32_t voice_accel_open_v3(
    const char*                 runtime_dir,
    const char*                 cache_dir,
    const uint8_t               model_fp[16],
    const char*                 subgraph_id,
    const VoiceAccelOpenConfig* config,
    void**                      out_handle
) {
    try {
        if (out_handle != nullptr) {
            *out_handle = nullptr;
        }
        if (runtime_dir == nullptr || runtime_dir[0] == '\0' ||
            model_fp == nullptr ||
            subgraph_id == nullptr || subgraph_id[0] == '\0' ||
            config == nullptr ||
            out_handle == nullptr) {
            set_global_error_cstr("voice_accel_open_v3: invalid NULL/empty argument");
            return VOICE_ACCEL_ERR_INVALID;
        }

        if (config->abi_version != VOICE_ACCEL_ABI_VERSION) {
            set_global_error("voice_accel_open_v3: unsupported config abi_version=" +
                             std::to_string(config->abi_version) + " (expected " +
                             std::to_string(VOICE_ACCEL_ABI_VERSION) + ")");
            return VOICE_ACCEL_ERR_UNSUP;
        }
        if (config->flags != 0u || config->reserved != 0u) {
            set_global_error_cstr("voice_accel_open_v3: non-zero config.flags/reserved");
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (::strnlen(config->target_tag, sizeof(config->target_tag)) == sizeof(config->target_tag)) {
            set_global_error_cstr("voice_accel_open_v3: config.target_tag missing NUL terminator");
            return VOICE_ACCEL_ERR_INVALID;
        }
        const char* init_perf = resolve_perf_mode(config->initial_perf_hint);
        if (init_perf == nullptr) {
            set_global_error("voice_accel_open_v3: invalid initial_perf_hint=" +
                             std::to_string(config->initial_perf_hint));
            return VOICE_ACCEL_ERR_INVALID;
        }

        const std::string sg(subgraph_id);
        if (!voice_qnn::is_safe_manifest_filename(sg + ".ctx.onnx")) {
            set_global_error("voice_accel_open_v3: unsafe or empty subgraph_id '" + sg + "'");
            return VOICE_ACCEL_ERR_INVALID;
        }

        VoiceAccelInfo info{};
        std::string probe_err;
        int32_t prc = probe_internal(runtime_dir, config->target_tag, &info, &probe_err);
        if (prc != VOICE_ACCEL_OK) {
            set_global_error(probe_err);
            return prc;
        }
        uint16_t probed_arch = 0;
        if (!parse_qnn_target_tag(info.target_tag, &probed_arch)) {
            set_global_error_cstr("voice_accel_open_v3: invalid probed target_tag");
            return VOICE_ACCEL_ERR_RUNTIME;
        }

        const std::string rdir(runtime_dir);
        const std::string cdir = (cache_dir != nullptr) ? std::string(cache_dir) : std::string();

        std::string adsp_err;
        if (!configure_adsp_env(rdir, &adsp_err)) {
            set_global_error("voice_accel_open_v3: " + adsp_err);
            return VOICE_ACCEL_ERR_RUNTIME;
        }

        if (cdir.empty()) {
            set_global_error("voice_accel_open_v3: empty cache_dir is not permitted");
            return VOICE_ACCEL_ERR_INVALID;
        }
        const bool isolated_cache_dir = (cdir != rdir);
        const std::string cdir_manifest = join_path(cdir, "accel_bundle_manifest.json");
        const std::string rdir_manifest = join_path(rdir, "accel_bundle_manifest.json");
        const std::string cdir_ctx = join_path(cdir, sg + ".ctx.onnx");
        const std::string rt_ctx = join_path(rdir, sg + ".ctx.onnx");

        // Manifest-verified precompiled `.ctx.onnx` ALWAYS takes strict priority.
        // When `cache_dir` is a distinct staged directory (`isolated_cache_dir`, e.g. Android
        // `cacheDir/accel/qnn/gen_<hash>`), NEVER fall back to scanning `runtime_dir` for stale graphs!
        std::string load_path;
        std::string pf16_path, b4_path, aux_path;
        bool aux_is_v8 = false, aux_is_append = false;
        const bool has_precompiled_cdir = (file_nonempty(cdir_manifest) || file_nonempty(cdir_ctx));
        const bool has_precompiled_rdir = (!isolated_cache_dir && (file_nonempty(rdir_manifest) || file_nonempty(rt_ctx)));
        const bool is_precompiled = (has_precompiled_cdir || has_precompiled_rdir);
        size_t manifest_lm_max_seq = 0u;

        if (is_precompiled) {
            const std::string bundle_dir = has_precompiled_cdir ? cdir : rdir;
            // For optional shards omitted by a valid manifest (e.g. Hybrid bundles),
            // return VOICE_ACCEL_ERR_UNSUP (missing promised shards still fail with IO/INVALID).
            if (voice_qnn::manifest_declares_subgraph(bundle_dir, sg) == 0) {
                set_global_error("voice_accel_open_v3(" + sg + "): subgraph not bundled in this manifest");
                return VOICE_ACCEL_ERR_UNSUP;
            }
            const std::string primary_name = sg + ".ctx.onnx";
            load_path = join_path(bundle_dir, primary_name);
            if (!file_nonempty(load_path)) {
                set_global_error("voice_accel_open_v3(" + sg + "): missing precompiled context " + load_path);
                return VOICE_ACCEL_ERR_IO;
            }
            std::string pf16_name;
            {
                const std::string candidate = join_path(bundle_dir, sg + ".pf16.ctx.onnx");
                if (file_nonempty(candidate)) {
                    pf16_path = candidate;
                    pf16_name = sg + ".pf16.ctx.onnx";
                }
            }
            std::vector<std::string> extra_optional;
            {
                const std::string v8_name = sg + ".v8.ctx.onnx";
                const std::string app_name = sg + ".append.ctx.onnx";
                const std::string v8_cand = join_path(bundle_dir, v8_name);
                const std::string app_cand = join_path(bundle_dir, app_name);
                if (file_nonempty(v8_cand)) {
                    aux_path = v8_cand;
                    aux_is_v8 = true;
                    extra_optional.push_back(v8_name);
                } else if (file_nonempty(app_cand)) {
                    aux_path = app_cand;
                    aux_is_append = true;
                    extra_optional.push_back(app_name);
                }
            }
            std::string manifest_err;
            if (!voice_qnn::verify_precompiled_bundle_manifest(
                    bundle_dir, model_fp, "qnn", std::string(info.target_tag), sg, primary_name,
                    pf16_name, &manifest_err, &manifest_lm_max_seq, extra_optional)) {
                set_global_error("voice_accel_open_v3(" + sg + "): " + manifest_err);
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (aux_path.empty() && voice_qnn::manifest_declares_subgraph(bundle_dir, sg + ".b4") == 1) {
                const std::string sibling = sg + ".b4.ctx.onnx";
                size_t b4_seq = 0;
                if (pf16_path.empty() || !voice_qnn::verify_precompiled_bundle_manifest(
                        bundle_dir, model_fp, "qnn", std::string(info.target_tag), sg + ".b4",
                        sibling, "", &manifest_err, &b4_seq) || b4_seq != manifest_lm_max_seq) {
                    // Never load an unverified sibling. The B1 graph and its external
                    // weights have already passed independent manifest verification.
                    VOICE_QNN_LOGW("%s: skipping invalid B4 sibling (%s)", sg.c_str(), manifest_err.c_str());
                } else {
                    b4_path = join_path(bundle_dir, sibling);
                }
            }
        } else {
            // Online source-`.onnx` compilation is strictly opt-in for explicit non-Android CLI workflows.
#ifdef __ANDROID__
            set_global_error("voice_accel_open_v3(" + sg + "): missing manifest-verified precompiled context (online .onnx shadowing disabled on Android)");
            return VOICE_ACCEL_ERR_IO;
#else
            const char* allow_online = std::getenv("VOICE_QNN_ALLOW_ONLINE_COMPILE");
            if (!allow_online || std::strcmp(allow_online, "1") != 0) {
                set_global_error("voice_accel_open_v3(" + sg + "): no manifest-verified precompiled context found (set VOICE_QNN_ALLOW_ONLINE_COMPILE=1 for explicit CLI source .onnx)");
                return VOICE_ACCEL_ERR_IO;
            }
            std::string src_onnx;
            if (!voice_qnn::resolve_online_source_onnx(rdir, cdir, sg, &src_onnx)) {
                set_global_error("voice_accel_open_v3(" + sg + "): no source ONNX in cache_dir or precompiled context found");
                return VOICE_ACCEL_ERR_IO;
            }
            const std::string graph_id = voice_qnn::compute_graph_export_identity(
                rdir, model_fp, sg, probed_arch, static_cast<uint32_t>(ORT_API_VERSION), src_onnx);
            if (graph_id.empty()) {
                set_global_error("voice_accel_open_v3: failed to hash source ONNX graph: " + src_onnx);
                return VOICE_ACCEL_ERR_IO;
            }
            if (!cdir.empty()) {
                const std::string fname =
                    voice_qnn::build_qnn_cache_filename(model_fp, sg, probed_arch, graph_id);
                const std::string ctx_cache_path = join_path(cdir, fname);
                if (file_nonempty(ctx_cache_path)) {
                    load_path = ctx_cache_path;
                } else {
                    if ((info.flags & VOICE_ACCEL_FLAG_PREPARE) == 0u) {
                        set_global_error("voice_accel_open_v3: cache miss for graph identity " + graph_id +
                                         " and libQnnHtpPrepare.so is missing");
                        return VOICE_ACCEL_ERR_UNSUP;
                    }
                    int32_t crc = voice_accel_prepare_cache_v3(rdir.c_str(), src_onnx.c_str(), ctx_cache_path.c_str(), 3u);
                    if (crc != VOICE_ACCEL_OK) return crc;
                    load_path = ctx_cache_path;
                }
            } else {
                if ((info.flags & VOICE_ACCEL_FLAG_PREPARE) == 0u) {
                    set_global_error("voice_accel_open_v3: uncompiled ONNX requires libQnnHtpPrepare.so");
                    return VOICE_ACCEL_ERR_UNSUP;
                }
                load_path = src_onnx;
            }
#endif
        }

        auto h = std::make_unique<QnnPluginHandle>();
        h->subgraph_id = sg;
        h->runtime_dir = rdir;
        h->model_path = load_path;
        h->hexagon_arch = probed_arch;

        auto make_qnn_opts = [&](bool share_ctx, bool stop_share, bool use_htp_shared) {
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(1);
            opts.SetInterOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            opts.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
            if (share_ctx) {
                opts.AddConfigEntry("ep.share_ep_contexts", "1");
            }
            if (stop_share) {
                opts.AddConfigEntry("ep.stop_share_ep_contexts", "1");
            }

            std::unordered_map<std::string, std::string> qnn_opts;
            qnn_opts["backend_path"] = join_path(rdir, "libQnnHtp.so");
            qnn_opts["htp_performance_mode"] = init_perf;
            qnn_opts["htp_graph_finalization_optimization_mode"] = "3";
            qnn_opts["enable_htp_fp16_precision"] = "1";
            if (use_htp_shared) {
                qnn_opts["enable_htp_shared_memory_allocator"] = "1";
            }
            qnn_opts["qnn_context_priority"] = "high";
            opts.AppendExecutionProvider("QNN", qnn_opts);
            return opts;
        };

        // QNN EP may fail RPCMem initialization during Session construction when
        // `enable_htp_shared_memory_allocator=1` is unsupported by older drivers.
        // Hold g_ort_share_mu across the entire shared-context open sequence and
        // never destroy/reopen an already-opened Primary session (ORT 1.29 graph map).
        bool htp_shared_enabled = false;
        bool append_htp_shared_enabled = false;
        {
            static std::mutex g_ort_share_mu;
            const bool has_pf16 = !pf16_path.empty();
            const bool has_b4 = !b4_path.empty();
            const bool has_aux = !aux_path.empty();
            const bool aux_shared = voice_qnn::aux_shares_ep_context(aux_is_v8, aux_is_append);
            const bool has_shared_third = has_b4 || (has_aux && aux_shared);
            const std::string& third_path = has_b4 ? b4_path : aux_path;
            std::unique_lock<std::mutex> share_lock(g_ort_share_mu, std::defer_lock);
            if (has_pf16 || has_shared_third || (has_aux && aux_is_append)) {
                share_lock.lock();
            }
            auto group = voice_qnn::open_shared_session_group(
                has_pf16,
                has_shared_third,
                [&](voice_qnn::SharedSessionRole role,
                    bool share_ctx,
                    bool stop_share,
                    bool use_htp_shared) -> std::unique_ptr<Ort::Session> {
                    const char* path = load_path.c_str();
                    if (role == voice_qnn::SharedSessionRole::Prefill) {
                        path = pf16_path.c_str();
                    } else if (role == voice_qnn::SharedSessionRole::Batch4) {
                        path = third_path.c_str();
                    }
                    auto opts = make_qnn_opts(share_ctx, stop_share, use_htp_shared);
                    return std::make_unique<Ort::Session>(get_ort_env(), path, opts);
                },
                [&](const char* msg) {
                    VOICE_QNN_LOGW("%s: %s", sg.c_str(), msg);
                });
            h->session = std::move(group.m1);
            h->lm_pf16_session = std::move(group.pf16);
            if (group.b4 != nullptr) {
                if (has_b4) {
                    h->b4 = std::make_unique<BatchDecode>();
                    h->b4->session = std::move(group.b4);
                } else {
                    h->aux_session = std::move(group.b4);
                }
            }
            htp_shared_enabled = group.htp_shared_enabled;

            if (has_aux && aux_is_append) {
                try {
                    h->aux_session = voice_qnn::open_standalone_session(
                        [&](bool use_htp_shared) -> std::unique_ptr<Ort::Session> {
                            auto opts = make_qnn_opts(/*share_ctx=*/false, /*stop_share=*/false, use_htp_shared);
                            return std::make_unique<Ort::Session>(get_ort_env(), aux_path.c_str(), opts);
                        },
                        &append_htp_shared_enabled,
                        [&](const char* msg) {
                            VOICE_QNN_LOGW("%s: %s", sg.c_str(), msg);
                        },
                        voice_qnn::kv_pair_append_uses_htp_shared());
                } catch (...) {
                    VOICE_QNN_LOGW("%s: mandatory append session failed", sg.c_str());
                    set_global_error("voice_accel_open_v3(" + sg + "): mandatory append session failed");
                    return VOICE_ACCEL_ERR_RUNTIME;
                }
                if (h->aux_session == nullptr) {
                    VOICE_QNN_LOGW("%s: mandatory append session failed", sg.c_str());
                    set_global_error("voice_accel_open_v3(" + sg + "): mandatory append session failed");
                    return VOICE_ACCEL_ERR_RUNTIME;
                }
            }
        }
        h->mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        h->initial_perf_hint = config->initial_perf_hint;
        h->session_last_perf_hint = config->initial_perf_hint;
        h->pf16_last_perf_hint = config->initial_perf_hint;
        h->aux_last_perf_hint = config->initial_perf_hint;
        if (h->b4) {
            h->b4->last_perf_hint = config->initial_perf_hint;
        }
        h->default_run_opts = Ort::RunOptions{};
        for (uint32_t perf = 0u; perf < h->run_opts_by_perf.size(); ++perf) {
            Ort::RunOptions opts;
            const char* perf_mode = resolve_perf_mode(perf);
            if (perf_mode == nullptr) {
                set_global_error_cstr("voice_accel_open_v3: internal perf_mode resolution failure");
                return VOICE_ACCEL_ERR_RUNTIME;
            }
            opts.AddConfigEntry(kOrtRunOptionsConfigQnnPerfMode, perf_mode);
            h->run_opts_by_perf[perf] = std::move(opts);
        }

        std::vector<voice_qnn::TensorDesc> in_descs;
        std::vector<voice_qnn::TensorDesc> out_descs;
        reflect_session_io(*h->session, &in_descs, &out_descs);
        h->mode = voice_qnn::classify_exec_mode(in_descs);

        if (h->mode == voice_qnn::ExecMode::KvStateful) {
            h->aux_session.reset();
            std::string kv_err;
            if (!voice_qnn::infer_kv_spec(
                    in_descs, out_descs, /*expected_batch=*/1u, kMinLmMaxSeq, kMaxLmMaxSeq,
                    &h->kv, &kv_err)) {
                set_global_error("voice_accel_open_v3(" + sg + "): " + kv_err);
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (h->kv.seq_len != 1u) {
                set_global_error(
                    "voice_accel_open_v3(" + sg + "): primary KV session must have seq_len=1 (got " +
                    std::to_string(h->kv.seq_len) + ")");
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (manifest_lm_max_seq != 0u && h->kv.max_seq != manifest_lm_max_seq) {
                set_global_error(
                    "voice_accel_open_v3(" + sg + "): graph k_in_0 static KV max_seq=" +
                    std::to_string(h->kv.max_seq) + " conflicts with manifest compile_options.lm_max_seq=" +
                    std::to_string(manifest_lm_max_seq));
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (is_precompiled && manifest_lm_max_seq == 0u && h->kv.max_seq < kDefaultLmMaxSeq) {
                set_global_error(
                    "voice_accel_open_v3(" + sg + "): legacy manifest graph k_in_0 static KV max_seq=" +
                    std::to_string(h->kv.max_seq) + " < default " + std::to_string(kDefaultLmMaxSeq));
                return VOICE_ACCEL_ERR_INVALID;
            }

            const uint32_t L = h->kv.layers;
            const bool has_rope = h->kv.has_rope;
            const size_t H = h->kv.hidden_dim;
            const size_t KV = h->kv.kv_heads;
            const size_t HD = h->kv.head_dim;
            const size_t detected_max_seq = h->kv.max_seq;

            h->lm_x_in_buf.assign(H, 0.0f);
            h->lm_x_out_buf.assign(H, 0.0f);
            h->lm_mask_buf.assign(detected_max_seq + 1u, kLmMaskNeg);
            h->lm_mask_buf[detected_max_seq] = 0.0f;
            if (has_rope) {
                h->lm_cos_buf.assign(HD, 0.0f);
                h->lm_sin_buf.assign(HD, 0.0f);
            }
            const size_t kv_in_elems = KV * detected_max_seq * HD;
            const size_t kv_out_elems = KV * 1u * HD;
            h->lm_k_in_bufs.resize(L);
            h->lm_v_in_bufs.resize(L);
            h->lm_k_out_bufs.resize(L);
            h->lm_v_out_bufs.resize(L);
            for (uint32_t li = 0; li < L; ++li) {
                h->lm_k_in_bufs[li].assign(kv_in_elems, 0.0f);
                h->lm_v_in_bufs[li].assign(kv_in_elems, 0.0f);
                h->lm_k_out_bufs[li].assign(kv_out_elems, 0.0f);
                h->lm_v_out_bufs[li].assign(kv_out_elems, 0.0f);
            }

            LmIoBindingTarget m1_target{};
            m1_target.x_in_buf = &h->lm_x_in_buf;
            m1_target.x_out_buf = &h->lm_x_out_buf;
            m1_target.mask_buf = &h->lm_mask_buf;
            m1_target.cos_buf = &h->lm_cos_buf;
            m1_target.sin_buf = &h->lm_sin_buf;
            m1_target.k_in_bufs = &h->lm_k_in_bufs;
            m1_target.v_in_bufs = &h->lm_v_in_bufs;
            m1_target.k_out_bufs = &h->lm_k_out_bufs;
            m1_target.v_out_bufs = &h->lm_v_out_bufs;
            m1_target.in_name_strs = &h->lm_in_name_strs;
            m1_target.in_names = &h->lm_in_names;
            m1_target.in_tensors = &h->lm_in_tensors;
            m1_target.out_name_strs = &h->lm_out_name_strs;
            m1_target.out_names = &h->lm_out_names;
            m1_target.out_tensors = &h->lm_out_tensors;

            std::string bind_err;
            if (!bind_kv_session_io(
                    in_descs, out_descs, h->mem_info, sg, "LM", h->kv, m1_target, &bind_err)) {
                set_global_error(bind_err);
                return VOICE_ACCEL_ERR_INVALID;
            }

            if (h->b4) {
                try {
                    std::vector<voice_qnn::TensorDesc> b4_in_descs;
                    std::vector<voice_qnn::TensorDesc> b4_out_descs;
                    reflect_session_io(*h->b4->session, &b4_in_descs, &b4_out_descs);
                    voice_qnn::KvSpec b4_spec;
                    std::string b4_err;
                    if (!voice_qnn::infer_kv_spec(
                            b4_in_descs, b4_out_descs, /*expected_batch=*/4u, kMinLmMaxSeq,
                            kMaxLmMaxSeq, &b4_spec, &b4_err) ||
                        !voice_qnn::kv_sibling_compatible(
                            h->kv, b4_spec, /*require_seq_gt_1=*/false, /*expected_batch=*/4u)) {
                        VOICE_QNN_LOGW("%s: disabling incompatible B4 (%s)", sg.c_str(), b4_err.c_str());
                        h->b4.reset();
                    } else {
                        auto& b = *h->b4;
                        b.lm_x_in_buf.resize(4u * H);
                        b.lm_x_out_buf.resize(4u * H);
                        b.lm_mask_buf.resize(4u * (detected_max_seq + 1u));
                        if (has_rope) {
                            b.lm_cos_buf.resize(4u * HD);
                            b.lm_sin_buf.resize(4u * HD);
                        }
                        b.lm_k_in_bufs.resize(L, std::vector<float>(4u * kv_in_elems));
                        b.lm_v_in_bufs.resize(L, std::vector<float>(4u * kv_in_elems));
                        b.lm_k_out_bufs.resize(L, std::vector<float>(4u * kv_out_elems));
                        b.lm_v_out_bufs.resize(L, std::vector<float>(4u * kv_out_elems));
                        LmIoBindingTarget target{};
                        target.x_in_buf = &b.lm_x_in_buf;
                        target.x_out_buf = &b.lm_x_out_buf;
                        target.mask_buf = &b.lm_mask_buf;
                        target.cos_buf = &b.lm_cos_buf;
                        target.sin_buf = &b.lm_sin_buf;
                        target.k_in_bufs = &b.lm_k_in_bufs;
                        target.v_in_bufs = &b.lm_v_in_bufs;
                        target.k_out_bufs = &b.lm_k_out_bufs;
                        target.v_out_bufs = &b.lm_v_out_bufs;
                        target.in_name_strs = &b.lm_in_name_strs;
                        target.in_names = &b.lm_in_names;
                        target.in_tensors = &b.lm_in_tensors;
                        target.out_name_strs = &b.lm_out_name_strs;
                        target.out_names = &b.lm_out_names;
                        target.out_tensors = &b.lm_out_tensors;

                        if (!bind_kv_session_io(
                                b4_in_descs, b4_out_descs, h->mem_info, sg, "B4", b4_spec,
                                target, &b4_err)) {
                            VOICE_QNN_LOGW("%s: disabling B4 (%s)", sg.c_str(), b4_err.c_str());
                            h->b4.reset();
                        }
                    }
                } catch (...) {
                    VOICE_QNN_LOGW("%s: B4 buffer setup failed, keeping B1", sg.c_str());
                    h->b4.reset();
                }
            }
            // Bind optional weight-shared chunked prefill session directly to the SAME KV buffers.
            // Any prefill scratch allocation or binding error gracefully degrades to m=1-only.
            if (h->lm_pf16_session != nullptr) {
                try {
                    std::vector<voice_qnn::TensorDesc> pf_in_descs;
                    std::vector<voice_qnn::TensorDesc> pf_out_descs;
                    reflect_session_io(*h->lm_pf16_session, &pf_in_descs, &pf_out_descs);
                    voice_qnn::KvSpec pf_spec;
                    std::string pf_err;
                    if (!voice_qnn::infer_kv_spec(
                            pf_in_descs, pf_out_descs, /*expected_batch=*/1u, kMinLmMaxSeq,
                            kMaxLmMaxSeq, &pf_spec, &pf_err) ||
                        !voice_qnn::kv_sibling_compatible(
                            h->kv, pf_spec, /*require_seq_gt_1=*/true, /*expected_batch=*/1u)) {
                        VOICE_QNN_LOGW(
                            "voice_accel_open_v3(%s): incompatible prefill sibling (%s); continuing with m=1-only",
                            sg.c_str(), pf_err.c_str());
                        clear_lm_pf16_state(h.get());
                    } else {
                        const size_t S = pf_spec.seq_len;
                        h->kv_prefill_chunk = S;
                        h->lm_pf16_x_in_buf.assign(S * H, 0.0f);
                        h->lm_pf16_x_out_buf.assign(S * H, 0.0f);
                        h->lm_pf16_mask_buf.assign(S * (detected_max_seq + S), kLmMaskNeg);
                        if (has_rope) {
                            h->lm_pf16_cos_buf.assign(S * HD, 1.0f);
                            h->lm_pf16_sin_buf.assign(S * HD, 0.0f);
                        }
                        const size_t pf_kv_out_elems = KV * S * HD;
                        h->lm_pf16_k_out_bufs.resize(L);
                        h->lm_pf16_v_out_bufs.resize(L);
                        for (uint32_t li = 0; li < L; ++li) {
                            h->lm_pf16_k_out_bufs[li].assign(pf_kv_out_elems, 0.0f);
                            h->lm_pf16_v_out_bufs[li].assign(pf_kv_out_elems, 0.0f);
                        }

                        LmIoBindingTarget pf_target{};
                        pf_target.x_in_buf = &h->lm_pf16_x_in_buf;
                        pf_target.x_out_buf = &h->lm_pf16_x_out_buf;
                        pf_target.mask_buf = &h->lm_pf16_mask_buf;
                        pf_target.cos_buf = &h->lm_pf16_cos_buf;
                        pf_target.sin_buf = &h->lm_pf16_sin_buf;
                        pf_target.k_in_bufs = &h->lm_k_in_bufs;
                        pf_target.v_in_bufs = &h->lm_v_in_bufs;
                        pf_target.k_out_bufs = &h->lm_pf16_k_out_bufs;
                        pf_target.v_out_bufs = &h->lm_pf16_v_out_bufs;
                        pf_target.in_name_strs = &h->lm_pf16_in_name_strs;
                        pf_target.in_names = &h->lm_pf16_in_names;
                        pf_target.in_tensors = &h->lm_pf16_in_tensors;
                        pf_target.out_name_strs = &h->lm_pf16_out_name_strs;
                        pf_target.out_names = &h->lm_pf16_out_names;
                        pf_target.out_tensors = &h->lm_pf16_out_tensors;

                        if (!bind_kv_session_io(
                                pf_in_descs, pf_out_descs, h->mem_info, sg, "pf LM", pf_spec,
                                pf_target, &pf_err)) {
                            VOICE_QNN_LOGW(
                                "voice_accel_open_v3(%s): prefill I/O binding failed (%s); continuing with m=1-only",
                                sg.c_str(), pf_err.c_str());
                            clear_lm_pf16_state(h.get());
                        }
                    }
                } catch (const std::exception& e) {
                    VOICE_QNN_LOGW(
                        "voice_accel_open_v3(%s): prefill scratch/I/O setup threw (%s); continuing with m=1-only",
                        sg.c_str(), e.what());
                    clear_lm_pf16_state(h.get());
                } catch (...) {
                    VOICE_QNN_LOGW(
                        "voice_accel_open_v3(%s): prefill scratch/I/O setup threw unknown exception; continuing with m=1-only",
                        sg.c_str());
                    clear_lm_pf16_state(h.get());
                }
            }
            h->static_batch = h->b4 ? 4u : 1u;
        } else if (h->mode == voice_qnn::ExecMode::RecurrentStateful) {
            h->b4.reset();
            auto bank = std::make_unique<QnnPluginHandle::RecurrentBank>();
            std::string rec_err;
            if (!voice_qnn::infer_recurrent_spec(in_descs, out_descs, &bank->spec, &rec_err)) {
                set_global_error("voice_accel_open_v3(" + sg + "): " + rec_err);
                return VOICE_ACCEL_ERR_INVALID;
            }
            size_t max_n = bank->spec.seq_len;
            size_t max_tap = 0u, max_trace = 0u;
            auto note_spec_caps = [&](const voice_qnn::RecurrentSpec& s) -> bool {
                max_n = std::max(max_n, s.seq_len);
                if (s.has_tap_out) {
                    size_t elems = 0u;
                    if (!checked_mul_size(s.seq_len, s.tap_cols, &elems)) return false;
                    max_tap = std::max(max_tap, elems);
                }
                if (s.has_gdn_trace) {
                    size_t elems = 0u;
                    if (!checked_mul_size(s.trace_rows, s.trace_cols, &elems)) return false;
                    max_trace = std::max(max_trace, elems);
                }
                return true;
            };
            if (!note_spec_caps(bank->spec)) {
                set_global_error("voice_accel_open_v3(" + sg + "): recurrent output size overflow");
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (h->lm_pf16_session != nullptr) {
                try {
                    std::vector<voice_qnn::TensorDesc> pf_in_descs;
                    std::vector<voice_qnn::TensorDesc> pf_out_descs;
                    reflect_session_io(*h->lm_pf16_session, &pf_in_descs, &pf_out_descs);
                    voice_qnn::RecurrentSpec pf_spec;
                    std::string pf_err;
                    if (voice_qnn::infer_recurrent_spec(pf_in_descs, pf_out_descs, &pf_spec, &pf_err) &&
                        voice_qnn::recurrent_sibling_compatible(bank->spec, pf_spec) &&
                        note_spec_caps(pf_spec)) {
                        bank->pf_spec = pf_spec;
                        bank->pf_seq_len = pf_spec.seq_len;
                    } else {
                        VOICE_QNN_LOGW("%s: ignoring incompatible recurrent pf sibling (%s)", sg.c_str(), pf_err.c_str());
                        clear_lm_pf16_state(h.get());
                    }
                } catch (...) {
                    clear_lm_pf16_state(h.get());
                }
            }
            if (h->aux_session != nullptr) {
                if (!aux_is_v8) {
                    h->aux_session.reset();
                } else {
                    try {
                        std::vector<voice_qnn::TensorDesc> v_in_descs;
                        std::vector<voice_qnn::TensorDesc> v_out_descs;
                        reflect_session_io(*h->aux_session, &v_in_descs, &v_out_descs);
                        voice_qnn::RecurrentSpec v_spec;
                        std::string v_err;
                        if (voice_qnn::infer_recurrent_spec(v_in_descs, v_out_descs, &v_spec, &v_err) &&
                            voice_qnn::recurrent_sibling_compatible(bank->spec, v_spec) &&
                            v_spec.seq_len != bank->pf_seq_len &&
                            note_spec_caps(v_spec)) {
                            bank->verify_spec = v_spec;
                            bank->verify_seq_len = v_spec.seq_len;
                        } else {
                            VOICE_QNN_LOGW("%s: ignoring incompatible recurrent verify sibling (%s)", sg.c_str(), v_err.c_str());
                            h->aux_session.reset();
                        }
                    } catch (...) {
                        h->aux_session.reset();
                    }
                }
            }
            try_init_htp_shared(*h->session, htp_shared_enabled, sg.c_str(), "primary",
                                &bank->shared_mem_info, &bank->shared_alloc);
            size_t kv_new_tmp = 0u, kv_new_cap = 0u, gdn_cap = 0u;
            if (!checked_mul_size(bank->spec.kv_heads, max_n, &kv_new_tmp) ||
                !checked_mul_size(kv_new_tmp, bank->spec.head_dim, &kv_new_cap) ||
                !checked_mul_size(bank->spec.gdn_rows, bank->spec.gdn_cols, &gdn_cap)) {
                set_global_error("voice_accel_open_v3(" + sg + "): recurrent buffer size overflow");
                return VOICE_ACCEL_ERR_INVALID;
            }
            bank->k_new_buf.assign_zero(bank->shared_alloc, kv_new_cap);
            bank->v_new_buf.assign_zero(bank->shared_alloc, kv_new_cap);
            bank->gdn_stage_buf.assign_zero(bank->shared_alloc, gdn_cap);
            if (max_tap > 0u) {
                bank->tap_out_buf.assign_zero(bank->shared_alloc, max_tap);
            }
            if (max_trace > 0u) {
                bank->trace_out_buf.assign_zero(bank->shared_alloc, max_trace);
            }
            h->recurrent = std::move(bank);
            h->static_batch = 1u;
        } else if (h->mode == voice_qnn::ExecMode::KvPairStateful) {
            h->b4.reset();
            clear_lm_pf16_state(h.get());
            auto bank = std::make_unique<QnnPluginHandle::KvPairBank>();
            std::string kp_err;
            if (!voice_qnn::infer_kv_pair_spec(in_descs, out_descs, &bank->spec, &kp_err)) {
                set_global_error("voice_accel_open_v3(" + sg + "): " + kp_err);
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (aux_is_append) {
                if (h->aux_session == nullptr) {
                    set_global_error("voice_accel_open_v3(" + sg + "): mandatory append session missing");
                    return VOICE_ACCEL_ERR_RUNTIME;
                }
                std::string a_err;
                try {
                    std::vector<voice_qnn::TensorDesc> a_in_descs;
                    std::vector<voice_qnn::TensorDesc> a_out_descs;
                    reflect_session_io(*h->aux_session, &a_in_descs, &a_out_descs);
                    voice_qnn::KvPairAppendSpec a_spec;
                    if (!voice_qnn::infer_kv_pair_append_spec(bank->spec, a_in_descs, a_out_descs, &a_spec, &a_err)) {
                        VOICE_QNN_LOGW("%s: invalid kv_pair append session (%s)", sg.c_str(), a_err.c_str());
                        set_global_error("voice_accel_open_v3(" + sg + "): " + a_err);
                        return VOICE_ACCEL_ERR_INVALID;
                    }
                    bank->append_spec = a_spec;
                    bank->has_append = true;
                } catch (...) {
                    VOICE_QNN_LOGW("%s: failed reflecting kv_pair append session", sg.c_str());
                    set_global_error("voice_accel_open_v3(" + sg + "): failed reflecting kv_pair append session");
                    return VOICE_ACCEL_ERR_RUNTIME;
                }
            } else {
                h->aux_session.reset();
            }
            try_init_htp_shared(*h->session, htp_shared_enabled, sg.c_str(), "primary",
                                &bank->shared_mem_info, &bank->shared_alloc);
            if (bank->has_append) {
                const bool use_append_shared =
                    voice_qnn::kv_pair_append_uses_htp_shared() && append_htp_shared_enabled;
                if (use_append_shared) {
                    try_init_htp_shared(*h->aux_session, true, sg.c_str(), "append",
                                        &bank->append_shared_mem_info, &bank->append_shared_alloc);
                }
                const auto& a = bank->append_spec;
                size_t t1 = 0u, t2 = 0u, kv_new_cap = 0u, taps_cap = 0u;
                if (!checked_mul_size(a.layers, a.kv_heads, &t1) ||
                    !checked_mul_size(t1, a.seq_len, &t2) ||
                    !checked_mul_size(t2, a.head_dim, &kv_new_cap) ||
                    !checked_mul_size(a.seq_len, a.taps_dim, &taps_cap)) {
                    set_global_error("voice_accel_open_v3(" + sg + "): kv_pair append buffer overflow");
                    return VOICE_ACCEL_ERR_INVALID;
                }
                OrtAllocator* append_buf_alloc = use_append_shared ? bank->append_shared_alloc : nullptr;
                bank->k_new_buf.assign_zero(append_buf_alloc, kv_new_cap);
                bank->v_new_buf.assign_zero(append_buf_alloc, kv_new_cap);
                bank->taps_f16_buf.assign_zero(append_buf_alloc, taps_cap);
            }
            h->kv_pair = std::move(bank);
            h->static_batch = 1u;
        } else {
            h->b4.reset();
            if (!aux_is_v8) h->aux_session.reset();

            std::string plan_err;
            if (!voice_qnn::build_stateless_plan(
                    in_descs, out_descs, kMaxBatch, &h->stateless_plan, &plan_err)) {
                set_global_error("voice_accel_open_v3(" + sg + "): " + plan_err);
                return VOICE_ACCEL_ERR_INVALID;
            }
            h->static_batch = h->stateless_plan.static_batch;

            auto setup_stateless_buffers =
                [&](const voice_qnn::StatelessPlan& plan,
                    std::vector<std::vector<float>>& in_bufs,
                    std::vector<const char*>& in_names,
                    std::vector<Ort::Value>& in_tensors,
                    std::vector<std::vector<float>>& out_bufs,
                    std::vector<const char*>& out_names,
                    std::vector<Ort::Value>& out_tensors) {
                    const size_t n_in = plan.inputs.size();
                    in_bufs.resize(n_in);
                    in_names.resize(n_in);
                    in_tensors.reserve(n_in);
                    for (size_t i = 0; i < n_in; ++i) {
                        const auto& slot = plan.inputs[i];
                        in_bufs[i].assign(slot.numel, 0.0f);
                        in_names[i] = slot.name.c_str();
                        in_tensors.push_back(Ort::Value::CreateTensor<float>(
                            h->mem_info,
                            in_bufs[i].data(),
                            in_bufs[i].size(),
                            slot.shape.data(),
                            slot.shape.size()));
                    }
                    const size_t n_out = plan.outputs.size();
                    out_bufs.resize(n_out);
                    out_names.resize(n_out);
                    out_tensors.reserve(n_out);
                    for (size_t i = 0; i < n_out; ++i) {
                        const auto& slot = plan.outputs[i];
                        out_bufs[i].assign(slot.numel, 0.0f);
                        out_names[i] = slot.name.c_str();
                        out_tensors.push_back(Ort::Value::CreateTensor<float>(
                            h->mem_info,
                            out_bufs[i].data(),
                            out_bufs[i].size(),
                            slot.shape.data(),
                            slot.shape.size()));
                    }
                };

            setup_stateless_buffers(
                h->stateless_plan,
                h->stateless_in_bufs, h->stateless_in_names, h->stateless_in_tensors,
                h->stateless_out_bufs, h->stateless_out_names, h->stateless_out_tensors);

            size_t max_in_slots = h->stateless_plan.inputs.size();
            size_t max_out_slots = h->stateless_plan.outputs.size();

            // Bind optional weight-shared sibling plans (`.pf16.ctx.onnx`, `.v8.ctx.onnx`).
            auto try_bind_stateless_alt = [&](Ort::Session* sess, uint32_t* perf_ptr, const char* label) -> bool {
                if (!sess) return false;
                try {
                    std::vector<voice_qnn::TensorDesc> alt_in_descs, alt_out_descs;
                    reflect_session_io(*sess, &alt_in_descs, &alt_out_descs);
                    auto alt = std::make_unique<QnnPluginHandle::StatelessAlt>();
                    std::string alt_err;
                    if (!voice_qnn::build_stateless_plan(alt_in_descs, alt_out_descs, kMaxBatch, &alt->plan, &alt_err)) {
                        VOICE_QNN_LOGW("%s: ignoring incompatible stateless %s sibling (%s)", sg.c_str(), label, alt_err.c_str());
                        return false;
                    }
                    alt->session = sess;
                    alt->last_perf_hint = perf_ptr;
                    setup_stateless_buffers(alt->plan, alt->in_bufs, alt->in_names, alt->in_tensors,
                                            alt->out_bufs, alt->out_names, alt->out_tensors);
                    max_in_slots = std::max(max_in_slots, alt->plan.inputs.size());
                    max_out_slots = std::max(max_out_slots, alt->plan.outputs.size());
                    h->stateless_alts.push_back(std::move(alt));
                    return true;
                } catch (...) {
                    return false;
                }
            };
            if (h->lm_pf16_session != nullptr &&
                !try_bind_stateless_alt(h->lm_pf16_session.get(), &h->pf16_last_perf_hint, "pf16")) {
                clear_lm_pf16_state(h.get());
            }
            if (h->aux_session != nullptr &&
                !try_bind_stateless_alt(h->aux_session.get(), &h->aux_last_perf_hint, "v8")) {
                h->aux_session.reset();
            }
            h->stateless_plan_ptrs.reserve(1u + h->stateless_alts.size());
            h->stateless_plan_ptrs.push_back(&h->stateless_plan);
            for (const auto& alt : h->stateless_alts) {
                h->stateless_plan_ptrs.push_back(&alt->plan);
            }
            h->scratch_in_map.resize(max_in_slots);
            h->scratch_in_copy.resize(max_in_slots);
            h->scratch_out_map.resize(max_out_slots);
            h->scratch_out_copy.resize(max_out_slots);
            h->scratch_zc_in.reserve(max_in_slots);
            h->scratch_zc_out.reserve(max_out_slots);
        }

        const char* aux_tag = "off";
        if (h->aux_session != nullptr) {
            aux_tag = aux_is_v8 ? "v8" : (aux_is_append ? "append" : "off");
        } else if (h->b4 != nullptr) {
            aux_tag = "b4";
        }
        std::string htp_shared_tag = "na";
        if (h->recurrent != nullptr) {
            htp_shared_tag = (h->recurrent->shared_alloc != nullptr) ? "ok" : "fallback";
        } else if (h->kv_pair != nullptr) {
            const char* p_tag = (h->kv_pair->shared_alloc != nullptr) ? "ok" : "fallback";
            if (h->kv_pair->has_append) {
                const char* a_tag = !voice_qnn::kv_pair_append_uses_htp_shared()
                                        ? "off"
                                        : ((h->kv_pair->append_shared_alloc != nullptr) ? "ok" : "fallback");
                htp_shared_tag = std::string(p_tag) + "/" + a_tag;
            } else {
                htp_shared_tag = p_tag;
            }
        }
        VOICE_QNN_LOGI("opened %s on qnn-htp-v%u (batch=%u, pf=%s, aux=%s, htp_shared=%s)",
                       sg.c_str(),
                       static_cast<unsigned>(probed_arch),
                       static_cast<unsigned>(h->static_batch),
                       (h->lm_pf16_session != nullptr) ? "on" : "off",
                       aux_tag,
                       htp_shared_tag.c_str());
        *out_handle = h.release();
        set_global_error_cstr("");
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        VOICE_QNN_LOGW("voice_accel_open_v3: %s", e.what());
        set_global_error_cstr(e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
        VOICE_QNN_LOGW("voice_accel_open_v3: unknown C++ exception");
        set_global_error_cstr("voice_accel_open_v3: unknown C++ exception");
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_PLUGIN_EXPORT int32_t voice_accel_run_v3(
    void*                      handle,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    QnnPluginHandle* h = static_cast<QnnPluginHandle*>(handle);
    try {
        if (handle == nullptr || params == nullptr || inputs == nullptr ||
            !voice_qnn::outputs_arg_valid(outputs, n_out)) {
            set_global_error_cstr("voice_accel_run_v3: NULL argument");
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (params->flags != 0u ||
            params->reserved[0] != 0u || params->reserved[1] != 0u ||
            params->reserved[2] != 0u || params->reserved[3] != 0u) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: non-zero params.flags/reserved");
        }
        if (resolve_perf_mode(params->perf_hint) == nullptr) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_INVALID,
                "voice_accel_run_v3: invalid perf_hint=" + std::to_string(params->perf_hint));
        }
        if (h->mode == voice_qnn::ExecMode::KvStateful) {
            if (params->batch_size == 4u) return run_lm_batch(h, params, inputs, n_in, outputs, n_out);
            return run_lm_shard(h, params, inputs, n_in, outputs, n_out);
        }
        if (h->mode == voice_qnn::ExecMode::RecurrentStateful) {
            return run_recurrent_stateful(h, params, inputs, n_in, outputs, n_out);
        }
        if (h->mode == voice_qnn::ExecMode::KvPairStateful) {
            return run_kv_pair_stateful(h, params, inputs, n_in, outputs, n_out);
        }
        return run_stateless(h, params, inputs, n_in, outputs, n_out);
    } catch (const std::exception& e) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown C++ exception");
    }
}

VOICE_PLUGIN_EXPORT void voice_accel_close_v3(void* handle) {
    try {
        if (handle == nullptr) return;
        auto* h = static_cast<QnnPluginHandle*>(handle);
        const uint64_t total_calls = h->primary_calls + h->pf_calls + h->aux_calls;
        if (total_calls > 0u) {
            VOICE_QNN_LOGI(
                "closed %s (primary=%llu, pf=%llu, aux=%llu, run_ms=%.1f, boundary_ms=%.1f)",
                h->subgraph_id.c_str(),
                static_cast<unsigned long long>(h->primary_calls),
                static_cast<unsigned long long>(h->pf_calls),
                static_cast<unsigned long long>(h->aux_calls),
                static_cast<double>(h->run_us) / 1000.0,
                static_cast<double>(h->boundary_us) / 1000.0);
        }
        delete h;
    } catch (...) {
    }
}

VOICE_PLUGIN_EXPORT const char* voice_accel_last_error_v3(void* handle) {
    if (handle != nullptr) {
        auto* h = static_cast<QnnPluginHandle*>(handle);
        return h->last_error;
    }
    return g_last_error;
}

}  // extern "C"
