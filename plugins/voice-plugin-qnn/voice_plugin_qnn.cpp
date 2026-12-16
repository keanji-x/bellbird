// Native Qualcomm QNN HTP Accelerator Plugin for Bellbird Voice Engine (ABI v3).
// Implements the 6-function versioned C-ABI declared in `voice_accel_plugin.h`
// using ONNX Runtime QNN EP with strict `session.disable_cpu_ep_fallback = 1`.
//
// Supported subgraphs (max_batch = 4; pure single-step static tensor execution):
//   1. "voxcpm2.locdit.b1"  (batch_size == 1, 5-in/1-out single-step denoiser)
//   2. "voxcpm2.locdit.b4"  (batch_size in 1..=4, 5-in/1-out single-step denoiser)
//   3. "voxcpm2.locenc.b1"  (batch_size == 1)
//   4. "voxcpm2.locenc.b4"  (batch_size in 1..=4, zero-padded unused lanes)
//   5. "voxcpm2.base_lm.p0" (batch_size == 1, 14L W4A16 RoPE static KV shard)
//   6. "voxcpm2.base_lm.p1" (batch_size == 1, 14L W4A16 RoPE static KV shard + norm)
//   7. "voxcpm2.res_lm"     (batch_size == 1,  8L W4A16 NoRoPE static KV shard + norm)

#include "voice_accel_plugin.h"
#include "voice_soc_arches.h"
#include "cache_identity.h"

#include <onnxruntime_cxx_api.h>
#include <onnxruntime_run_options_config_keys.h>

#include <sys/stat.h>
#include <unistd.h>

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

constexpr size_t kPatchSize = 4;
constexpr size_t kFeatDim = 64;
constexpr size_t kPatchElems = kPatchSize * kFeatDim;  // 256
constexpr size_t kHiddenDim = 1024;
constexpr size_t kLmHiddenDim = 2048;
constexpr size_t kDefaultLmMaxSeq = 256;
constexpr size_t kMinLmMaxSeq = 64;
constexpr size_t kMaxLmMaxSeq = 4096;
constexpr size_t kLmPrefillChunk = 16;
constexpr size_t kLmKvHeads = 2;
constexpr size_t kLmHeadDim = 128;
constexpr float  kLmMaskNeg = -100.0f;
constexpr size_t kMuElems = 2 * kHiddenDim;            // 2048
constexpr size_t kVelElems = 2 * kPatchElems;          // 512 (pos[256], neg[256])
constexpr uint32_t kMaxBatch = 4u;

static_assert(VOICE_PERF_BURST == 0u && VOICE_PERF_SUSTAINED == 1u &&
                  VOICE_PERF_BALANCED == 2u && VOICE_PERF_ECO == 3u,
              "VOICE_PERF_* enum values must match run_opts_by_perf indices 0..3");

constexpr const char* kLocDiTInputNames[5] = {
    "x_in",
    "mu_in",
    "cond_in",
    "sin_t",
    "sin_dt",
};
constexpr const char* kLocDiTOutputNames[1] = {
    "vel_out",
};

constexpr const char* kLocEncInputNames[1] = {
    "patch_feat",
};
constexpr const char* kLocEncOutputNames[1] = {
    "lm_embed",
};

enum class SubgraphKind {
    LocDiTB1,
    LocDiTB4,
    LocEncB1,
    LocEncB4,
    LmBaseP0,
    LmBaseP1,
    LmRes,
};

bool parse_subgraph_kind(const std::string& sg, SubgraphKind* out_kind) {
    if (sg == "voxcpm2.locdit.b1") {
        *out_kind = SubgraphKind::LocDiTB1;
        return true;
    }
    if (sg == "voxcpm2.locdit.b4") {
        *out_kind = SubgraphKind::LocDiTB4;
        return true;
    }
    if (sg == "voxcpm2.locenc.b1") {
        *out_kind = SubgraphKind::LocEncB1;
        return true;
    }
    if (sg == "voxcpm2.locenc.b4") {
        *out_kind = SubgraphKind::LocEncB4;
        return true;
    }
    if (sg == "voxcpm2.base_lm.p0") {
        *out_kind = SubgraphKind::LmBaseP0;
        return true;
    }
    if (sg == "voxcpm2.base_lm.p1") {
        *out_kind = SubgraphKind::LmBaseP1;
        return true;
    }
    if (sg == "voxcpm2.res_lm") {
        *out_kind = SubgraphKind::LmRes;
        return true;
    }
    return false;
}

bool is_locdit_kind(SubgraphKind k) {
    return k == SubgraphKind::LocDiTB1 || k == SubgraphKind::LocDiTB4;
}

bool is_lm_kind(SubgraphKind k) {
    return k == SubgraphKind::LmBaseP0 || k == SubgraphKind::LmBaseP1 || k == SubgraphKind::LmRes;
}

uint32_t lm_shard_layers(SubgraphKind k) {
    switch (k) {
        case SubgraphKind::LmBaseP0:
        case SubgraphKind::LmBaseP1:
            return 14u;
        case SubgraphKind::LmRes:
            return 8u;
        default:
            return 0u;
    }
}

bool lm_shard_has_rope(SubgraphKind k) {
    return k == SubgraphKind::LmBaseP0 || k == SubgraphKind::LmBaseP1;
}

uint32_t kind_max_batch(SubgraphKind k) {
    return (k == SubgraphKind::LocDiTB4 || k == SubgraphKind::LocEncB4) ? kMaxBatch : 1u;
}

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
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

int64_t ort_shape_numel(const std::vector<int64_t>& shape) {
    if (shape.empty()) return 0;
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d <= 0) return -1;
        if (n > LLONG_MAX / d) return -1;
        n *= d;
    }
    return n;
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

bool detect_lm_max_seq(
    Ort::Session&       session,
    const std::string&  sg,
    const char*         label,
    size_t*             out_max_seq,
    std::string*        err_out
) {
    Ort::AllocatorWithDefaultOptions alloc;
    const size_t n_in = session.GetInputCount();
    for (size_t i = 0; i < n_in; ++i) {
        auto name_alloc = session.GetInputNameAllocated(i, alloc);
        if (std::strcmp(name_alloc.get(), "k_in_0") != 0) {
            continue;
        }
        const auto type_info = session.GetInputTypeInfo(i);
        if (type_info.GetONNXType() != ONNX_TYPE_TENSOR) {
            break;
        }
        const auto shape = type_info.GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() == 4u && shape[0] == 1 &&
            shape[1] == static_cast<int64_t>(kLmKvHeads) &&
            shape[3] == static_cast<int64_t>(kLmHeadDim) &&
            shape[2] >= static_cast<int64_t>(kMinLmMaxSeq) &&
            shape[2] <= static_cast<int64_t>(kMaxLmMaxSeq)) {
            *out_max_seq = static_cast<size_t>(shape[2]);
            return true;
        }
        if (err_out != nullptr) {
            *err_out = "voice_accel_open_v3(" + sg + "): " + label +
                       " k_in_0 has invalid static KV shape";
        }
        return false;
    }
    if (err_out != nullptr) {
        *err_out = "voice_accel_open_v3(" + sg + "): " + label + " missing k_in_0 input";
    }
    return false;
}

bool bind_lm_session_io(
    Ort::Session&            session,
    const Ort::MemoryInfo&   mem_info,
    const std::string&       sg,
    const char*              label,
    uint32_t                 layers,
    bool                     has_rope,
    size_t                   lm_max_seq,
    size_t                   seq_len,
    const LmIoBindingTarget& target,
    std::string*             err_out, int64_t batch = 1
) {
    const size_t expected_in_count = (has_rope ? 4u : 2u) + 2u * static_cast<size_t>(layers);
    const size_t expected_out_count = 1u + 2u * static_cast<size_t>(layers);
    if (session.GetInputCount() != expected_in_count ||
        session.GetOutputCount() != expected_out_count) {
        if (err_out != nullptr) {
            *err_out = "voice_accel_open_v3(" + sg + "): unexpected " + label + " I/O count (got " +
                       std::to_string(session.GetInputCount()) + "/" +
                       std::to_string(session.GetOutputCount()) + ", expected " +
                       std::to_string(expected_in_count) + "/" +
                       std::to_string(expected_out_count) + ")";
        }
        return false;
    }

    Ort::AllocatorWithDefaultOptions alloc;
    const std::array<int64_t, 3> shape_x{
        batch, static_cast<int64_t>(seq_len), static_cast<int64_t>(kLmHiddenDim)};
    const std::array<int64_t, 4> shape_mask{
        batch, 1, static_cast<int64_t>(seq_len), static_cast<int64_t>(lm_max_seq + seq_len)};
    const std::array<int64_t, 4> shape_rope{
        batch, 1, static_cast<int64_t>(seq_len), static_cast<int64_t>(kLmHeadDim)};
    const std::array<int64_t, 4> shape_kv_in{
        batch, static_cast<int64_t>(kLmKvHeads), static_cast<int64_t>(lm_max_seq),
        static_cast<int64_t>(kLmHeadDim)};
    const std::array<int64_t, 4> shape_kv_out{
        batch, static_cast<int64_t>(kLmKvHeads), static_cast<int64_t>(seq_len),
        static_cast<int64_t>(kLmHeadDim)};

    target.in_tensors->clear();
    target.in_names->clear();
    target.in_name_strs->clear();
    target.out_tensors->clear();
    target.out_names->clear();
    target.out_name_strs->clear();

    target.in_name_strs->reserve(expected_in_count);
    target.in_tensors->reserve(expected_in_count);
    bool seen_x_in = false;
    bool seen_mask = false;
    bool seen_cos = false;
    bool seen_sin = false;
    std::vector<bool> seen_k_in(layers, false);
    std::vector<bool> seen_v_in(layers, false);

    for (size_t i = 0; i < expected_in_count; ++i) {
        auto name_alloc = session.GetInputNameAllocated(i, alloc);
        std::string name(name_alloc.get());
        const auto type_info = session.GetInputTypeInfo(i);
        const bool is_tensor = (type_info.GetONNXType() == ONNX_TYPE_TENSOR);
        bool is_float32 = false;
        std::vector<int64_t> shape;
        if (is_tensor) {
            const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            is_float32 = (tensor_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
            shape = tensor_info.GetShape();
        }
        float* ptr = nullptr;
        const int64_t* dims_ptr = nullptr;
        size_t rank = 0;
        size_t len = 0;
        uint32_t li = 0u;
        bool duplicate = false;

        if (name == "x_in") {
            duplicate = seen_x_in;
            seen_x_in = true;
            ptr = target.x_in_buf->data();
            len = target.x_in_buf->size();
            dims_ptr = shape_x.data();
            rank = shape_x.size();
        } else if (name == "attn_mask") {
            duplicate = seen_mask;
            seen_mask = true;
            ptr = target.mask_buf->data();
            len = target.mask_buf->size();
            dims_ptr = shape_mask.data();
            rank = shape_mask.size();
        } else if (has_rope && name == "cos_t") {
            duplicate = seen_cos;
            seen_cos = true;
            ptr = target.cos_buf->data();
            len = target.cos_buf->size();
            dims_ptr = shape_rope.data();
            rank = shape_rope.size();
        } else if (has_rope && name == "sin_t") {
            duplicate = seen_sin;
            seen_sin = true;
            ptr = target.sin_buf->data();
            len = target.sin_buf->size();
            dims_ptr = shape_rope.data();
            rank = shape_rope.size();
        } else if (voice_qnn::parse_layer_index(name, "k_in_", layers, &li)) {
            duplicate = seen_k_in[li];
            seen_k_in[li] = true;
            ptr = (*target.k_in_bufs)[li].data();
            len = (*target.k_in_bufs)[li].size();
            dims_ptr = shape_kv_in.data();
            rank = shape_kv_in.size();
        } else if (voice_qnn::parse_layer_index(name, "v_in_", layers, &li)) {
            duplicate = seen_v_in[li];
            seen_v_in[li] = true;
            ptr = (*target.v_in_bufs)[li].data();
            len = (*target.v_in_bufs)[li].size();
            dims_ptr = shape_kv_in.data();
            rank = shape_kv_in.size();
        }

        if (duplicate || ptr == nullptr ||
            !voice_qnn::validate_tensor_spec(is_tensor, is_float32, shape, dims_ptr, rank, len)) {
            if (err_out != nullptr) {
                *err_out = "voice_accel_open_v3(" + sg + "): unexpected " + label + " input '" +
                           name + "' (tensor=" + std::to_string(is_tensor ? 1 : 0) +
                           ", f32=" + std::to_string(is_float32 ? 1 : 0) +
                           ", rank=" + std::to_string(shape.size()) +
                           ", numel=" + std::to_string(ort_shape_numel(shape)) + ")";
            }
            return false;
        }
        target.in_name_strs->push_back(std::move(name));
        target.in_tensors->push_back(Ort::Value::CreateTensor<float>(
            mem_info, ptr, len, dims_ptr, rank));
    }
    target.in_names->reserve(expected_in_count);
    for (const auto& s : *target.in_name_strs) {
        target.in_names->push_back(s.c_str());
    }

    target.out_name_strs->reserve(expected_out_count);
    target.out_tensors->reserve(expected_out_count);
    bool seen_x_out = false;
    std::vector<bool> seen_k_out(layers, false);
    std::vector<bool> seen_v_out(layers, false);

    for (size_t i = 0; i < expected_out_count; ++i) {
        auto name_alloc = session.GetOutputNameAllocated(i, alloc);
        std::string name(name_alloc.get());
        const auto type_info = session.GetOutputTypeInfo(i);
        const bool is_tensor = (type_info.GetONNXType() == ONNX_TYPE_TENSOR);
        bool is_float32 = false;
        std::vector<int64_t> shape;
        if (is_tensor) {
            const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            is_float32 = (tensor_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
            shape = tensor_info.GetShape();
        }
        float* ptr = nullptr;
        const int64_t* dims_ptr = nullptr;
        size_t rank = 0;
        size_t len = 0;
        uint32_t li = 0u;
        bool duplicate = false;

        if (name == "x_out") {
            duplicate = seen_x_out;
            seen_x_out = true;
            ptr = target.x_out_buf->data();
            len = target.x_out_buf->size();
            dims_ptr = shape_x.data();
            rank = shape_x.size();
        } else if (voice_qnn::parse_layer_index(name, "k_out_", layers, &li)) {
            duplicate = seen_k_out[li];
            seen_k_out[li] = true;
            ptr = (*target.k_out_bufs)[li].data();
            len = (*target.k_out_bufs)[li].size();
            dims_ptr = shape_kv_out.data();
            rank = shape_kv_out.size();
        } else if (voice_qnn::parse_layer_index(name, "v_out_", layers, &li)) {
            duplicate = seen_v_out[li];
            seen_v_out[li] = true;
            ptr = (*target.v_out_bufs)[li].data();
            len = (*target.v_out_bufs)[li].size();
            dims_ptr = shape_kv_out.data();
            rank = shape_kv_out.size();
        }

        if (duplicate || ptr == nullptr ||
            !voice_qnn::validate_tensor_spec(is_tensor, is_float32, shape, dims_ptr, rank, len)) {
            if (err_out != nullptr) {
                *err_out = "voice_accel_open_v3(" + sg + "): unexpected " + label + " output '" +
                           name + "' (tensor=" + std::to_string(is_tensor ? 1 : 0) +
                           ", f32=" + std::to_string(is_float32 ? 1 : 0) +
                           ", rank=" + std::to_string(shape.size()) +
                           ", numel=" + std::to_string(ort_shape_numel(shape)) + ")";
            }
            return false;
        }
        target.out_name_strs->push_back(std::move(name));
        target.out_tensors->push_back(Ort::Value::CreateTensor<float>(
            mem_info, ptr, len, dims_ptr, rank));
    }
    target.out_names->reserve(expected_out_count);
    for (const auto& s : *target.out_name_strs) {
        target.out_names->push_back(s.c_str());
    }

    return true;
}

struct BatchDecode {
    std::unique_ptr<Ort::Session> session;
    std::array<size_t, 4> positions{};
    std::vector<float> lm_x_in_buf;    // 2048
    std::vector<float> lm_x_out_buf;   // 2048
    std::vector<float> lm_mask_buf;    // lm_max_seq + 1
    std::vector<float> lm_cos_buf;     // 128
    std::vector<float> lm_sin_buf;     // 128
    std::vector<std::vector<float>> lm_k_in_bufs;   // [L][2 * lm_max_seq * 128]
    std::vector<std::vector<float>> lm_v_in_bufs;   // [L][2 * lm_max_seq * 128]
    std::vector<std::vector<float>> lm_k_out_bufs;  // [L][2 * 1 * 128]
    std::vector<std::vector<float>> lm_v_out_bufs;  // [L][2 * 1 * 128]
    std::vector<std::string> lm_in_name_strs;
    std::vector<std::string> lm_out_name_strs;
    std::vector<const char*> lm_in_names;
    std::vector<const char*> lm_out_names;
    std::vector<Ort::Value> lm_in_tensors;
    std::vector<Ort::Value> lm_out_tensors;

};

struct QnnPluginHandle {
    SubgraphKind kind = SubgraphKind::LocDiTB1;
    uint32_t static_batch = 1u;
    std::string subgraph_id;
    std::string runtime_dir;
    std::string model_path;
    char last_error[kLastErrorCap] = "";
    uint16_t hexagon_arch = 0;
    std::mutex run_mu;

    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem_info{nullptr};
    std::array<Ort::RunOptions, 4> run_opts_by_perf{
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
    };

    // Pre-allocated LocDiT scratch buffers (zero heap allocation in voice_accel_run!)
    std::vector<float> x_buf;       // B * 256
    std::vector<float> mu_buf;      // B * 2048
    std::vector<float> cond_buf;    // B * 256
    std::vector<float> sin_t_buf;   // 1024
    std::vector<float> sin_dt_buf;  // 1024 (precomputed at dt = 0.0)
    std::vector<float> vel_buf;     // B * 512

    // Pre-allocated LocEnc scratch buffers
    std::vector<float> enc_in_buf;   // B * 256
    std::vector<float> enc_out_buf;  // B * 2048

    // Pre-allocated static-KV LM shard buffers (zero heap allocation & zero KV FFI copy in run!)
    uint32_t lm_layers = 0u;
    bool lm_has_rope = false;
    size_t lm_max_seq = kDefaultLmMaxSeq;
    uint32_t lm_kv_valid_len = 0u;
    uint32_t lm_kv_dirty_len = 0u;
    std::vector<float> lm_x_in_buf;    // 2048
    std::vector<float> lm_x_out_buf;   // 2048
    std::vector<float> lm_mask_buf;    // lm_max_seq + 1
    std::vector<float> lm_cos_buf;     // 128
    std::vector<float> lm_sin_buf;     // 128
    std::vector<std::vector<float>> lm_k_in_bufs;   // [L][2 * lm_max_seq * 128]
    std::vector<std::vector<float>> lm_v_in_bufs;   // [L][2 * lm_max_seq * 128]
    std::vector<std::vector<float>> lm_k_out_bufs;  // [L][2 * 1 * 128]
    std::vector<std::vector<float>> lm_v_out_bufs;  // [L][2 * 1 * 128]
    std::vector<std::string> lm_in_name_strs;
    std::vector<std::string> lm_out_name_strs;
    std::vector<const char*> lm_in_names;
    std::vector<const char*> lm_out_names;
    std::vector<Ort::Value> lm_in_tensors;
    std::vector<Ort::Value> lm_out_tensors;

    // Optional weight-shared m=16 chunked prefill session (shares KV buffers & HTP weights with `session`).
    std::unique_ptr<BatchDecode> b4;
    std::unique_ptr<Ort::Session> lm_pf16_session;
    std::vector<float> lm_pf16_x_in_buf;    // 16 * 2048
    std::vector<float> lm_pf16_x_out_buf;   // 16 * 2048
    std::vector<float> lm_pf16_mask_buf;    // 16 * (lm_max_seq + 16)
    std::vector<float> lm_pf16_cos_buf;     // 16 * 128
    std::vector<float> lm_pf16_sin_buf;     // 16 * 128
    std::vector<std::vector<float>> lm_pf16_k_out_bufs;  // [L][2 * 16 * 128]
    std::vector<std::vector<float>> lm_pf16_v_out_bufs;  // [L][2 * 16 * 128]
    std::vector<std::string> lm_pf16_in_name_strs;
    std::vector<std::string> lm_pf16_out_name_strs;
    std::vector<const char*> lm_pf16_in_names;
    std::vector<const char*> lm_pf16_out_names;
    std::vector<Ort::Value> lm_pf16_in_tensors;
    std::vector<Ort::Value> lm_pf16_out_tensors;

    std::array<Ort::Value, 5> dit_in_tensors{
        Ort::Value{nullptr}, Ort::Value{nullptr}, Ort::Value{nullptr},
        Ort::Value{nullptr}, Ort::Value{nullptr},
    };
    Ort::Value enc_in_tensor{nullptr};
    Ort::Value out_tensor{nullptr};
};

void clear_lm_pf16_state(QnnPluginHandle* h) {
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

int32_t run_locdit(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    if (params->seq_pos != 0u) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): stateless LocDiT requires seq_pos=0");
    }
    const uint32_t B = params->batch_size;
    if (B == 0u || B > h->static_batch) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_UNSUP,
            "voice_accel_run_v3(" + h->subgraph_id + "): batch_size=" + std::to_string(B) +
                " unsupported (allowed 1.." + std::to_string(h->static_batch) + ")");
    }

    if (n_in != 5u || n_out != 1u) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: LocDiT requires exact 5 inputs and 1 output");
    }
    const VoiceTensorIn* t_x = nullptr;
    const VoiceTensorIn* t_mu = nullptr;
    const VoiceTensorIn* t_cond = nullptr;
    const VoiceTensorIn* t_sin_t = nullptr;
    const VoiceTensorIn* t_sin_dt = nullptr;
    for (uint32_t i = 0; i < n_in; ++i) {
        if (inputs[i].name == nullptr || inputs[i].data == nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: NULL LocDiT input");
        }
        const VoiceTensorIn** slot = nullptr;
        if (std::strcmp(inputs[i].name, "x_in") == 0) slot = &t_x;
        else if (std::strcmp(inputs[i].name, "mu_in") == 0) slot = &t_mu;
        else if (std::strcmp(inputs[i].name, "cond_in") == 0) slot = &t_cond;
        else if (std::strcmp(inputs[i].name, "sin_t") == 0) slot = &t_sin_t;
        else if (std::strcmp(inputs[i].name, "sin_dt") == 0) slot = &t_sin_dt;
        else {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: unknown LocDiT input");
        }
        if (*slot != nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: duplicate LocDiT input");
        }
        *slot = &inputs[i];
    }

    if (outputs[0].name == nullptr || outputs[0].data == nullptr ||
        std::strcmp(outputs[0].name, "vel_out") != 0) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: invalid LocDiT output descriptor");
    }
    const VoiceTensorOut* t_vel = &outputs[0];

    if (t_x == nullptr || t_mu == nullptr || t_cond == nullptr ||
        t_sin_t == nullptr || t_sin_dt == nullptr || t_vel == nullptr) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: missing required single-step LocDiT tensor "
            "(need x_in, mu_in, cond_in, sin_t, sin_dt, vel_out)");
    }

    // Validate exact native ONNX/QNN tensor ranks & dimensions:
    //   B1: x_in/cond_in=[4,64], mu_in=[2,1024], sin_t/sin_dt=[1,1024], vel_out=[8,64]
    //   B4: x_in/cond_in=[N,4,64], mu_in=[N,2,1024], sin_t/sin_dt=[1,1024], vel_out=[N,8,64]
    //       where N is either `h->static_batch` (pre-padded) or active `B`.
    if (t_sin_t->rank != 2u || t_sin_t->dims[0] != 1u || t_sin_t->dims[1] != kHiddenDim ||
        t_sin_dt->rank != 2u || t_sin_dt->dims[0] != 1u || t_sin_dt->dims[1] != kHiddenDim) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): sin_t/sin_dt must be rank-2 [1, 1024]");
    }

    uint32_t copy_lanes = B;
    if (h->static_batch == 1u) {
        if (t_x->rank != 2u || t_x->dims[0] != kPatchSize || t_x->dims[1] != kFeatDim ||
            t_cond->rank != 2u || t_cond->dims[0] != kPatchSize || t_cond->dims[1] != kFeatDim ||
            t_mu->rank != 2u || t_mu->dims[0] != 2u || t_mu->dims[1] != kHiddenDim ||
            t_vel->rank != 2u || t_vel->dims[0] != 2u * kPatchSize || t_vel->dims[1] != kFeatDim) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_INVALID,
                "voice_accel_run_v3(" + h->subgraph_id + "): B1 single-step tensor shape mismatch");
        }
    } else {
        const uint32_t n_lanes = t_x->dims[0];
        if ((n_lanes != B && n_lanes != h->static_batch) ||
            t_x->rank != 3u || t_x->dims[1] != kPatchSize || t_x->dims[2] != kFeatDim ||
            t_cond->rank != 3u || t_cond->dims[0] != n_lanes || t_cond->dims[1] != kPatchSize || t_cond->dims[2] != kFeatDim ||
            t_mu->rank != 3u || t_mu->dims[0] != n_lanes || t_mu->dims[1] != 2u || t_mu->dims[2] != kHiddenDim ||
            t_vel->rank != 3u || t_vel->dims[0] != n_lanes || t_vel->dims[1] != 2u * kPatchSize || t_vel->dims[2] != kFeatDim) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_INVALID,
                "voice_accel_run_v3(" + h->subgraph_id + "): B4 single-step tensor shape mismatch");
        }
        copy_lanes = n_lanes;
    }

    const size_t copy_x = static_cast<size_t>(copy_lanes) * kPatchElems;
    const size_t copy_mu = static_cast<size_t>(copy_lanes) * kMuElems;
    const size_t copy_vel = static_cast<size_t>(copy_lanes) * kVelElems;
    if (!all_finite(t_x->data, copy_x) || !all_finite(t_mu->data, copy_mu) ||
        !all_finite(t_cond->data, copy_x) || !all_finite(t_sin_t->data, kHiddenDim) ||
        !all_finite(t_sin_dt->data, kHiddenDim)) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): non-finite input tensor element");
    }

    if (params->perf_hint >= h->run_opts_by_perf.size()) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: invalid perf_hint=" + std::to_string(params->perf_hint));
    }

    std::lock_guard<std::mutex> lock(h->run_mu);

    std::memcpy(h->x_buf.data(), t_x->data, copy_x * sizeof(float));
    std::memcpy(h->mu_buf.data(), t_mu->data, copy_mu * sizeof(float));
    std::memcpy(h->cond_buf.data(), t_cond->data, copy_x * sizeof(float));
    std::memcpy(h->sin_t_buf.data(), t_sin_t->data, kHiddenDim * sizeof(float));
    std::memcpy(h->sin_dt_buf.data(), t_sin_dt->data, kHiddenDim * sizeof(float));
    if (copy_lanes < h->static_batch) {
        std::fill(h->x_buf.begin() + static_cast<std::ptrdiff_t>(copy_x), h->x_buf.end(), 0.0f);
        std::fill(h->mu_buf.begin() + static_cast<std::ptrdiff_t>(copy_mu), h->mu_buf.end(), 0.0f);
        std::fill(h->cond_buf.begin() + static_cast<std::ptrdiff_t>(copy_x), h->cond_buf.end(), 0.0f);
    }

    try {
        const Ort::RunOptions& run_opts = h->run_opts_by_perf[params->perf_hint];

        h->session->Run(
            run_opts,
            kLocDiTInputNames,
            h->dit_in_tensors.data(),
            5,
            kLocDiTOutputNames,
            &h->out_tensor,
            1);

        std::memcpy(t_vel->data, h->vel_buf.data(), copy_vel * sizeof(float));
        h->last_error[0] = '\0';
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown LocDiT exception");
    }
}

int32_t run_locenc(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    if (params->seq_pos != 0u) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): stateless LocEnc requires seq_pos=0");
    }
    const uint32_t B = params->batch_size;
    if (B == 0u || B > h->static_batch) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_UNSUP,
            "voice_accel_run(" + h->subgraph_id + "): batch_size=" + std::to_string(B) +
                " unsupported (allowed 1.." + std::to_string(h->static_batch) + ")");
    }

    if (n_in != 1u || n_out != 1u ||
        inputs[0].name == nullptr || inputs[0].data == nullptr ||
        outputs[0].name == nullptr || outputs[0].data == nullptr ||
        std::strcmp(inputs[0].name, "patch_feat") != 0 ||
        std::strcmp(outputs[0].name, "lm_embed") != 0) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: LocEnc requires exact 1 input (patch_feat) and 1 output (lm_embed)");
    }
    const VoiceTensorIn* t_patch = &inputs[0];
    const VoiceTensorOut* t_embed = &outputs[0];

    const size_t active_in = static_cast<size_t>(B) * kPatchElems;
    const size_t active_out = static_cast<size_t>(B) * kLmHiddenDim;
    if (t_patch->rank != 3u || t_patch->dims[0] != B || t_patch->dims[1] != kPatchSize || t_patch->dims[2] != kFeatDim ||
        t_embed->rank != 2u || t_embed->dims[0] != B || t_embed->dims[1] != kLmHiddenDim) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): LocEnc tensor shape mismatch for batch_size=" +
                std::to_string(B));
    }
    if (!all_finite(t_patch->data, active_in)) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: non-finite LocEnc input");
    }

    if (params->perf_hint >= h->run_opts_by_perf.size()) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: invalid perf_hint=" + std::to_string(params->perf_hint));
    }

    std::lock_guard<std::mutex> lock(h->run_mu);

    std::memcpy(h->enc_in_buf.data(), t_patch->data, active_in * sizeof(float));
    if (B < h->static_batch) {
        std::fill(h->enc_in_buf.begin() + static_cast<std::ptrdiff_t>(active_in), h->enc_in_buf.end(), 0.0f);
    }

    try {
        const Ort::RunOptions& run_opts = h->run_opts_by_perf[params->perf_hint];

        h->session->Run(
            run_opts,
            kLocEncInputNames,
            &h->enc_in_tensor,
            1,
            kLocEncOutputNames,
            &h->out_tensor,
            1);

        std::memcpy(t_embed->data, h->enc_out_buf.data(), active_out * sizeof(float));
        h->last_error[0] = '\0';
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown LocEnc exception");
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
    auto& b = *h->b4;
    const size_t S = h->lm_max_seq, D = kLmHeadDim, H = kLmHiddenDim;
    // Copy the verified B1 prefix once after each prefill. Decode never modifies B1 KV.
    if (ni == 1 && valid(in[0],"save_lane",1) && valid(out[0],"saved",1)) {
        const float lane = in[0].data[0];
        if (!(lane >= 0 && lane < 4) || lane != static_cast<int>(lane) ||
            h->lm_kv_valid_len == 0 || h->lm_kv_valid_len > S) return VOICE_ACCEL_ERR_INVALID;
        const size_t id = static_cast<size_t>(lane);
        b.positions[id] = h->lm_kv_valid_len;
        const size_t count = kLmKvHeads*S*D;
        for (size_t l=0; l<h->lm_layers; ++l) {
            std::copy_n(h->lm_k_in_bufs[l].data(),count,b.lm_k_in_bufs[l].data()+id*count);
            std::copy_n(h->lm_v_in_bufs[l].data(),count,b.lm_v_in_bufs[l].data()+id*count);
        }
        out[0].data[0] = static_cast<float>(b.positions[id]);
        return VOICE_ACCEL_OK;
    }
    if (ni != (h->lm_has_rope ? 4u : 2u) || !valid(in[0],"x_in",4*H) ||
        !valid(in[1],"positions",4) || !valid(out[0],"x_out",4*H) ||
        (h->lm_has_rope && (!valid(in[2],"cos_t",4*D) || !valid(in[3],"sin_t",4*D))))
        return VOICE_ACCEL_ERR_INVALID;
    for (size_t i=0;i<4;++i) {
        const float pos=in[1].data[i];
        if (pos != -1 && (pos != b.positions[i] || b.positions[i]>=S || b.positions[i]==0))
            return set_handle_error_cstr(h,VOICE_ACCEL_ERR_INVALID,"LM B4 position mismatch");
        auto mask=b.lm_mask_buf.data()+i*(S+1);
        const size_t n=pos==-1 ? 0 : b.positions[i];
        std::fill(mask,mask+n,0.f);
        std::fill(mask+n,mask+S,kLmMaskNeg);
        mask[S]=0;
    }
    std::copy_n(in[0].data,4*H,b.lm_x_in_buf.data());
    if (h->lm_has_rope) {
        std::copy_n(in[2].data,4*D,b.lm_cos_buf.data());
        std::copy_n(in[3].data,4*D,b.lm_sin_buf.data());
    }
    b.session->Run(h->run_opts_by_perf[params->perf_hint], b.lm_in_names.data(),
                   b.lm_in_tensors.data(), b.lm_in_names.size(), b.lm_out_names.data(),
                   b.lm_out_tensors.data(), b.lm_out_names.size());
    if (!all_finite(b.lm_x_out_buf.data(),4*H)) return VOICE_ACCEL_ERR_RUNTIME;
    for (size_t i=0;i<4;++i) {
        if (in[1].data[i]==-1) continue;
        const size_t pos=b.positions[i]++;
        for (size_t l=0;l<h->lm_layers;++l) {
            for (size_t head=0;head<kLmKvHeads;++head) {
                const size_t row=i*kLmKvHeads+head;
                const size_t dst=(row*S+pos)*D;
                std::copy_n(b.lm_k_out_bufs[l].data()+row*D,D,b.lm_k_in_bufs[l].data()+dst);
                std::copy_n(b.lm_v_out_bufs[l].data()+row*D,D,b.lm_v_in_bufs[l].data()+dst);
            }
        }
    }
    std::copy_n(b.lm_x_out_buf.data(),4*H,out[0].data);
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
    const size_t max_seq = h->lm_max_seq;
    const uint32_t pos = params->seq_pos;
    if (pos >= max_seq) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): kv pos=" + std::to_string(pos) +
                " >= max_seq=" + std::to_string(max_seq));
    }

    const uint32_t expected_in = h->lm_has_rope ? 3u : 1u;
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
        else if (h->lm_has_rope && std::strcmp(inputs[i].name, "cos_t") == 0) slot = &t_cos;
        else if (h->lm_has_rope && std::strcmp(inputs[i].name, "sin_t") == 0) slot = &t_sin;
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

    if (t_x == nullptr || (h->lm_has_rope && (t_cos == nullptr || t_sin == nullptr))) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: missing required LM input");
    }

    if (t_x->rank != 3u || t_x->dims[0] != 1u || t_x->dims[2] != kLmHiddenDim ||
        t_out->rank != 3u || t_out->dims[0] != 1u || t_out->dims[2] != kLmHiddenDim ||
        t_x->dims[1] != t_out->dims[1]) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): x_in/x_out must be [1, seq_len, 2048]");
    }
    const uint32_t seq_len = t_x->dims[1];
    if (seq_len == 0u || seq_len > kLmPrefillChunk) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): seq_len=" + std::to_string(seq_len) +
                " out of range [1, " + std::to_string(kLmPrefillChunk) + "]");
    }
    if (static_cast<size_t>(seq_len) > max_seq - static_cast<size_t>(pos)) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): pos+seq_len (" + std::to_string(pos) + "+" +
                std::to_string(seq_len) + ") exceeds max_seq=" + std::to_string(max_seq));
    }
    if (!all_finite(t_x->data, static_cast<size_t>(seq_len) * kLmHiddenDim)) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: non-finite LM x_in");
    }
    if (h->lm_has_rope) {
        if (t_cos->rank != 4u || t_cos->dims[0] != 1u || t_cos->dims[1] != 1u ||
            t_cos->dims[2] != seq_len || t_cos->dims[3] != kLmHeadDim ||
            t_sin->rank != 4u || t_sin->dims[0] != 1u || t_sin->dims[1] != 1u ||
            t_sin->dims[2] != seq_len || t_sin->dims[3] != kLmHeadDim) {
            return set_handle_error_cstr(
                h, VOICE_ACCEL_ERR_INVALID,
                "voice_accel_run_v3: cos_t/sin_t must be rank-4 [1, 1, seq_len, 128]");
        }
        const size_t expected_rope = static_cast<size_t>(seq_len) * kLmHeadDim;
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
        const size_t clear_bytes = static_cast<size_t>(clear_count) * kLmHeadDim * sizeof(float);
        for (uint32_t li = 0; li < h->lm_layers; ++li) {
            for (size_t head = 0; head < kLmKvHeads; ++head) {
                const size_t off = (head * max_seq + static_cast<size_t>(clear_start)) * kLmHeadDim;
                std::memset(h->lm_k_in_bufs[li].data() + off, 0, clear_bytes);
                std::memset(h->lm_v_in_bufs[li].data() + off, 0, clear_bytes);
            }
        }
    }
    h->lm_kv_valid_len = new_valid;
    h->lm_kv_dirty_len = new_dirty;

    try {
        const Ort::RunOptions& run_opts = h->run_opts_by_perf[params->perf_hint];

        if (seq_len >= 2u && h->lm_pf16_session != nullptr) {
            // Fast weight-shared m=16 causal chunked prefill path.
            const size_t S = kLmPrefillChunk;
            const size_t total_kv = max_seq + S;
            for (size_t q = 0; q < S; ++q) {
                float* row = h->lm_pf16_mask_buf.data() + q * total_kv;
                for (size_t s = 0; s < pos; ++s) row[s] = 0.0f;
                for (size_t s = pos; s < max_seq; ++s) row[s] = kLmMaskNeg;
                for (size_t k = 0; k <= q; ++k) row[max_seq + k] = 0.0f;
                for (size_t k = q + 1; k < S; ++k) row[max_seq + k] = kLmMaskNeg;
            }

            const size_t valid_x = static_cast<size_t>(seq_len) * kLmHiddenDim;
            std::memcpy(h->lm_pf16_x_in_buf.data(), t_x->data, valid_x * sizeof(float));
            if (seq_len < S) {
                std::memset(
                    h->lm_pf16_x_in_buf.data() + valid_x,
                    0,
                    (S - seq_len) * kLmHiddenDim * sizeof(float));
            }
            if (h->lm_has_rope) {
                const size_t valid_rope = static_cast<size_t>(seq_len) * kLmHeadDim;
                std::memcpy(h->lm_pf16_cos_buf.data(), t_cos->data, valid_rope * sizeof(float));
                std::memcpy(h->lm_pf16_sin_buf.data(), t_sin->data, valid_rope * sizeof(float));
                for (size_t q = seq_len; q < S; ++q) {
                    float* c_dst = h->lm_pf16_cos_buf.data() + q * kLmHeadDim;
                    float* s_dst = h->lm_pf16_sin_buf.data() + q * kLmHeadDim;
                    std::fill(c_dst, c_dst + kLmHeadDim, 1.0f);
                    std::fill(s_dst, s_dst + kLmHeadDim, 0.0f);
                }
            }

            h->lm_pf16_session->Run(
                run_opts,
                h->lm_pf16_in_names.data(),
                h->lm_pf16_in_tensors.data(),
                h->lm_pf16_in_names.size(),
                h->lm_pf16_out_names.data(),
                h->lm_pf16_out_tensors.data(),
                h->lm_pf16_out_names.size());

            // Scatter ONLY valid [0..seq_len) tokens per head from [1, 2, 16, 128] into [1, 2, max_seq, 128].
            const size_t copy_bytes = static_cast<size_t>(seq_len) * kLmHeadDim * sizeof(float);
            for (uint32_t li = 0; li < h->lm_layers; ++li) {
                for (size_t head = 0; head < kLmKvHeads; ++head) {
                    const size_t dst_off = (head * max_seq + static_cast<size_t>(pos)) * kLmHeadDim;
                    const size_t src_off = (head * S) * kLmHeadDim;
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
            // Single-token decode (seq_len == 1) or fallback when pf16 context is not packaged.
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
                    t_x->data + static_cast<size_t>(q) * kLmHiddenDim,
                    kLmHiddenDim * sizeof(float));
                if (h->lm_has_rope) {
                    std::memcpy(
                        h->lm_cos_buf.data(),
                        t_cos->data + static_cast<size_t>(q) * kLmHeadDim,
                        kLmHeadDim * sizeof(float));
                    std::memcpy(
                        h->lm_sin_buf.data(),
                        t_sin->data + static_cast<size_t>(q) * kLmHeadDim,
                        kLmHeadDim * sizeof(float));
                }

                h->session->Run(
                    run_opts,
                    h->lm_in_names.data(),
                    h->lm_in_tensors.data(),
                    h->lm_in_names.size(),
                    h->lm_out_names.data(),
                    h->lm_out_tensors.data(),
                    h->lm_out_names.size());

                // Scatter [1, KV=2, 1, HD=128] outputs into persistent [1, KV=2, max_seq, HD=128] KV buffers.
                for (uint32_t li = 0; li < h->lm_layers; ++li) {
                    for (size_t head = 0; head < kLmKvHeads; ++head) {
                        const size_t dst_off = (head * max_seq + static_cast<size_t>(cur_pos)) * kLmHeadDim;
                        const size_t src_off = head * kLmHeadDim;
                        std::memcpy(
                            h->lm_k_in_bufs[li].data() + dst_off,
                            h->lm_k_out_bufs[li].data() + src_off,
                            kLmHeadDim * sizeof(float));
                        std::memcpy(
                            h->lm_v_in_bufs[li].data() + dst_off,
                            h->lm_v_out_bufs[li].data() + src_off,
                            kLmHeadDim * sizeof(float));
                    }
                }

                std::memcpy(
                    t_out->data + static_cast<size_t>(q) * kLmHiddenDim,
                    h->lm_x_out_buf.data(),
                    kLmHiddenDim * sizeof(float));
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
        tmp_path = dst + ".tmp." + std::to_string(static_cast<long>(::getpid())) + ".onnx";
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
        SubgraphKind kind = SubgraphKind::LocDiTB1;
        if (!parse_subgraph_kind(sg, &kind)) {
            set_global_error("voice_accel_open_v3: unsupported subgraph_id '" + sg + "'");
            return VOICE_ACCEL_ERR_UNSUP;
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

        // Non-W4A16 Hexagon arches (e.g. v69 Hybrid HTP) do not support Full-NPU LM shards.
        if (is_lm_kind(kind) && (info.flags & VOICE_ACCEL_FLAG_NATIVE_W4A16) == 0u) {
            set_global_error("voice_accel_open_v3(" + sg + "): LM shards require native W4A16 HTP arch");
            return VOICE_ACCEL_ERR_UNSUP;
        }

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
        std::string pf16_path, b4_path;
        const bool has_precompiled_cdir = (file_nonempty(cdir_manifest) || file_nonempty(cdir_ctx));
        const bool has_precompiled_rdir = (!isolated_cache_dir && (file_nonempty(rdir_manifest) || file_nonempty(rt_ctx)));
        const bool is_precompiled = (has_precompiled_cdir || has_precompiled_rdir);
        size_t manifest_lm_max_seq = 0u;

        if (is_precompiled) {
            const std::string bundle_dir = has_precompiled_cdir ? cdir : rdir;
            // For optional LM shards on Hybrid bundles whose valid manifest intentionally omits the
            // shard, return VOICE_ACCEL_ERR_UNSUP (while missing promised shards still fail with IO/INVALID).
            if (is_lm_kind(kind) && voice_qnn::manifest_declares_subgraph(bundle_dir, sg) == 0) {
                set_global_error("voice_accel_open_v3(" + sg + "): LM shard not bundled in this Hybrid manifest");
                return VOICE_ACCEL_ERR_UNSUP;
            }
            const std::string primary_name = sg + ".ctx.onnx";
            load_path = join_path(bundle_dir, primary_name);
            if (!file_nonempty(load_path)) {
                set_global_error("voice_accel_open_v3(" + sg + "): missing precompiled context " + load_path);
                return VOICE_ACCEL_ERR_IO;
            }
            std::string pf16_name;
            if (is_lm_kind(kind)) {
                const std::string candidate = join_path(bundle_dir, sg + ".pf16.ctx.onnx");
                if (file_nonempty(candidate)) {
                    pf16_path = candidate;
                    pf16_name = sg + ".pf16.ctx.onnx";
                }
            }
            std::string manifest_err;
            if (!voice_qnn::verify_precompiled_bundle_manifest(
                    bundle_dir, model_fp, "qnn", std::string(info.target_tag), sg, primary_name, pf16_name, &manifest_err, &manifest_lm_max_seq)) {
                set_global_error("voice_accel_open_v3(" + sg + "): " + manifest_err);
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (is_lm_kind(kind) && voice_qnn::manifest_declares_subgraph(bundle_dir, sg + ".b4") == 1) {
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
        h->kind = kind;
        h->static_batch = kind_max_batch(kind);
        h->subgraph_id = sg;
        h->runtime_dir = rdir;
        h->model_path = load_path;
        h->hexagon_arch = probed_arch;

        auto make_qnn_opts = [&](bool share_ctx, bool stop_share) {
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
            qnn_opts["qnn_context_priority"] = "high";
            opts.AppendExecutionProvider("QNN", qnn_opts);
            return opts;
        };

        if (!pf16_path.empty()) {
            // Serialize paired weight-shared session creation on the shared Ort::Env.
            static std::mutex g_ort_share_mu;
            std::lock_guard<std::mutex> share_lock(g_ort_share_mu);
            auto opts_m1 = make_qnn_opts(/*share_ctx=*/true, /*stop_share=*/false);
            h->session = std::make_unique<Ort::Session>(get_ort_env(), load_path.c_str(), opts_m1);
            try {
                auto opts_pf16 = make_qnn_opts(true, b4_path.empty());
                h->lm_pf16_session = std::make_unique<Ort::Session>(
                    get_ort_env(), pf16_path.c_str(), opts_pf16);
                if (!b4_path.empty()) {
                    auto opts_b4 = make_qnn_opts(true, true);
                    h->b4 = std::make_unique<BatchDecode>();
                    h->b4->session = std::make_unique<Ort::Session>(
                        get_ort_env(), b4_path.c_str(), opts_b4);
                }
            } catch (...) {
                // Close the shared EP slot while still holding g_ort_share_mu.
                // A failure of the standalone B1 retry must propagate to the caller.
                VOICE_QNN_LOGW("%s: optional LM session failed, reopening B1", sg.c_str());
                h->b4.reset();
                h->lm_pf16_session.reset();
                h->session.reset();
                auto standalone = make_qnn_opts(true, true);
                h->session = std::make_unique<Ort::Session>(get_ort_env(), load_path.c_str(), standalone);
            }
        } else {
            auto opts = make_qnn_opts(/*share_ctx=*/false, /*stop_share=*/false);
            h->session = std::make_unique<Ort::Session>(get_ort_env(), load_path.c_str(), opts);
        }
        h->mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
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

        const size_t B = static_cast<size_t>(h->static_batch);
        const int64_t expected_in0 = static_cast<int64_t>(B * kPatchElems);

        if (is_locdit_kind(kind)) {
            if (h->session->GetInputCount() != 5 || h->session->GetOutputCount() != 1) {
                set_global_error("voice_accel_open(" + sg + "): unexpected graph I/O count (expected 5 inputs, 1 output)");
                return VOICE_ACCEL_ERR_INVALID;
            }
            const auto in0_shape = h->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
            if (ort_shape_numel(in0_shape) != expected_in0) {
                set_global_error("voice_accel_open(" + sg + "): x_in element count mismatch for static_batch=" +
                                 std::to_string(B));
                return VOICE_ACCEL_ERR_INVALID;
            }

            h->x_buf.assign(B * kPatchElems, 0.0f);
            h->mu_buf.assign(B * kMuElems, 0.0f);
            h->cond_buf.assign(B * kPatchElems, 0.0f);
            h->sin_t_buf.assign(kHiddenDim, 0.0f);
            h->sin_dt_buf.assign(kHiddenDim, 0.0f);
            h->vel_buf.assign(B * kVelElems, 0.0f);

            const std::array<int64_t, 2> shape_sin{1, 1024};
            if (kind == SubgraphKind::LocDiTB1) {
                const std::array<int64_t, 2> shape_x{4, 64};
                const std::array<int64_t, 2> shape_mu{2, 1024};
                const std::array<int64_t, 2> shape_cond{4, 64};
                const std::array<int64_t, 2> shape_vel{8, 64};

                h->dit_in_tensors[0] = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->x_buf.data(), h->x_buf.size(), shape_x.data(), shape_x.size());
                h->dit_in_tensors[1] = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->mu_buf.data(), h->mu_buf.size(), shape_mu.data(), shape_mu.size());
                h->dit_in_tensors[2] = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->cond_buf.data(), h->cond_buf.size(), shape_cond.data(), shape_cond.size());
                h->dit_in_tensors[3] = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->sin_t_buf.data(), h->sin_t_buf.size(), shape_sin.data(), shape_sin.size());
                h->dit_in_tensors[4] = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->sin_dt_buf.data(), h->sin_dt_buf.size(), shape_sin.data(), shape_sin.size());
                h->out_tensor = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->vel_buf.data(), h->vel_buf.size(), shape_vel.data(), shape_vel.size());
            } else {
                const std::array<int64_t, 3> shape_x{static_cast<int64_t>(B), 4, 64};
                const std::array<int64_t, 3> shape_mu{static_cast<int64_t>(B), 2, 1024};
                const std::array<int64_t, 3> shape_cond{static_cast<int64_t>(B), 4, 64};
                const std::array<int64_t, 3> shape_vel{static_cast<int64_t>(B), 8, 64};

                h->dit_in_tensors[0] = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->x_buf.data(), h->x_buf.size(), shape_x.data(), shape_x.size());
                h->dit_in_tensors[1] = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->mu_buf.data(), h->mu_buf.size(), shape_mu.data(), shape_mu.size());
                h->dit_in_tensors[2] = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->cond_buf.data(), h->cond_buf.size(), shape_cond.data(), shape_cond.size());
                h->dit_in_tensors[3] = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->sin_t_buf.data(), h->sin_t_buf.size(), shape_sin.data(), shape_sin.size());
                h->dit_in_tensors[4] = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->sin_dt_buf.data(), h->sin_dt_buf.size(), shape_sin.data(), shape_sin.size());
                h->out_tensor = Ort::Value::CreateTensor<float>(
                    h->mem_info, h->vel_buf.data(), h->vel_buf.size(), shape_vel.data(), shape_vel.size());
            }
        } else if (is_lm_kind(kind)) {
            const uint32_t L = lm_shard_layers(kind);
            const bool has_rope = lm_shard_has_rope(kind);
            size_t detected_max_seq = kDefaultLmMaxSeq;
            std::string detect_err;
            if (!detect_lm_max_seq(*h->session, sg, "LM", &detected_max_seq, &detect_err)) {
                set_global_error(detect_err);
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (manifest_lm_max_seq != 0u && detected_max_seq != manifest_lm_max_seq) {
                set_global_error(
                    "voice_accel_open_v3(" + sg + "): graph k_in_0 static KV max_seq=" +
                    std::to_string(detected_max_seq) + " conflicts with manifest compile_options.lm_max_seq=" +
                    std::to_string(manifest_lm_max_seq));
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (is_precompiled && manifest_lm_max_seq == 0u && detected_max_seq < kDefaultLmMaxSeq) {
                set_global_error(
                    "voice_accel_open_v3(" + sg + "): legacy manifest graph k_in_0 static KV max_seq=" +
                    std::to_string(detected_max_seq) + " < default " + std::to_string(kDefaultLmMaxSeq));
                return VOICE_ACCEL_ERR_INVALID;
            }

            h->lm_layers = L;
            h->lm_has_rope = has_rope;
            h->lm_max_seq = detected_max_seq;
            h->lm_x_in_buf.assign(kLmHiddenDim, 0.0f);
            h->lm_x_out_buf.assign(kLmHiddenDim, 0.0f);
            h->lm_mask_buf.assign(detected_max_seq + 1u, kLmMaskNeg);
            h->lm_mask_buf[detected_max_seq] = 0.0f;
            if (has_rope) {
                h->lm_cos_buf.assign(kLmHeadDim, 0.0f);
                h->lm_sin_buf.assign(kLmHeadDim, 0.0f);
            }
            const size_t kv_in_elems = kLmKvHeads * detected_max_seq * kLmHeadDim;
            const size_t kv_out_elems = kLmKvHeads * 1u * kLmHeadDim;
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
            if (!bind_lm_session_io(
                    *h->session, h->mem_info, sg, "LM", L, has_rope, detected_max_seq, 1u,
                    m1_target, &bind_err)) {
                set_global_error(bind_err);
                return VOICE_ACCEL_ERR_INVALID;
            }

            if (h->b4) {
                try {
                    auto& b = *h->b4;
                    b.lm_x_in_buf.resize(4*kLmHiddenDim);
                    b.lm_x_out_buf.resize(4*kLmHiddenDim);
                    b.lm_mask_buf.resize(4*(detected_max_seq+1));
                    if (has_rope) {
                        b.lm_cos_buf.resize(4*kLmHeadDim);
                        b.lm_sin_buf.resize(4*kLmHeadDim);
                    }
                    b.lm_k_in_bufs.resize(L, std::vector<float>(4*kv_in_elems));
                    b.lm_v_in_bufs.resize(L, std::vector<float>(4*kv_in_elems));
                    b.lm_k_out_bufs.resize(L, std::vector<float>(4*kv_out_elems));
                    b.lm_v_out_bufs.resize(L, std::vector<float>(4*kv_out_elems));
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

                    if (!bind_lm_session_io(*b.session, h->mem_info, sg, "B4", L, has_rope,
                                            detected_max_seq, 1, target, &bind_err, 4)) {
                        VOICE_QNN_LOGW("%s: disabling B4 (%s)", sg.c_str(), bind_err.c_str());
                        h->b4.reset();
                    }
                } catch (...) {
                    VOICE_QNN_LOGW("%s: B4 buffer setup failed, keeping B1", sg.c_str());
                    h->b4.reset();
                }
            }
            // Bind optional weight-shared m=16 chunked prefill session directly to the SAME KV buffers.
            // Any pf16 scratch allocation or binding error gracefully degrades to m=1-only Full-NPU.
            if (h->lm_pf16_session != nullptr) {
                try {
                    const size_t S = kLmPrefillChunk;
                    h->lm_pf16_x_in_buf.assign(S * kLmHiddenDim, 0.0f);
                    h->lm_pf16_x_out_buf.assign(S * kLmHiddenDim, 0.0f);
                    h->lm_pf16_mask_buf.assign(S * (detected_max_seq + S), kLmMaskNeg);
                    if (has_rope) {
                        h->lm_pf16_cos_buf.assign(S * kLmHeadDim, 1.0f);
                        h->lm_pf16_sin_buf.assign(S * kLmHeadDim, 0.0f);
                    }
                    const size_t pf16_kv_out_elems = kLmKvHeads * S * kLmHeadDim;
                    h->lm_pf16_k_out_bufs.resize(L);
                    h->lm_pf16_v_out_bufs.resize(L);
                    for (uint32_t li = 0; li < L; ++li) {
                        h->lm_pf16_k_out_bufs[li].assign(pf16_kv_out_elems, 0.0f);
                        h->lm_pf16_v_out_bufs[li].assign(pf16_kv_out_elems, 0.0f);
                    }

                    LmIoBindingTarget pf16_target{};
                    pf16_target.x_in_buf = &h->lm_pf16_x_in_buf;
                    pf16_target.x_out_buf = &h->lm_pf16_x_out_buf;
                    pf16_target.mask_buf = &h->lm_pf16_mask_buf;
                    pf16_target.cos_buf = &h->lm_pf16_cos_buf;
                    pf16_target.sin_buf = &h->lm_pf16_sin_buf;
                    pf16_target.k_in_bufs = &h->lm_k_in_bufs;
                    pf16_target.v_in_bufs = &h->lm_v_in_bufs;
                    pf16_target.k_out_bufs = &h->lm_pf16_k_out_bufs;
                    pf16_target.v_out_bufs = &h->lm_pf16_v_out_bufs;
                    pf16_target.in_name_strs = &h->lm_pf16_in_name_strs;
                    pf16_target.in_names = &h->lm_pf16_in_names;
                    pf16_target.in_tensors = &h->lm_pf16_in_tensors;
                    pf16_target.out_name_strs = &h->lm_pf16_out_name_strs;
                    pf16_target.out_names = &h->lm_pf16_out_names;
                    pf16_target.out_tensors = &h->lm_pf16_out_tensors;

                    std::string pf16_err;
                    if (!bind_lm_session_io(
                            *h->lm_pf16_session, h->mem_info, sg, "pf16 LM", L, has_rope,
                            detected_max_seq, S, pf16_target, &pf16_err)) {
                        VOICE_QNN_LOGW(
                            "voice_accel_open_v3(%s): pf16 I/O binding failed (%s); continuing with m=1-only",
                            sg.c_str(), pf16_err.c_str());
                        (void)pf16_err;
                        clear_lm_pf16_state(h.get());
                    }
                } catch (const std::exception& e) {
                    VOICE_QNN_LOGW(
                        "voice_accel_open_v3(%s): pf16 scratch/I/O setup threw (%s); continuing with m=1-only",
                        sg.c_str(), e.what());
                    (void)e;
                    clear_lm_pf16_state(h.get());
                } catch (...) {
                    VOICE_QNN_LOGW(
                        "voice_accel_open_v3(%s): pf16 scratch/I/O setup threw unknown exception; continuing with m=1-only",
                        sg.c_str());
                    clear_lm_pf16_state(h.get());
                }
            }
        } else {
            if (h->session->GetInputCount() != 1 || h->session->GetOutputCount() != 1) {
                set_global_error("voice_accel_open(" + sg + "): unexpected graph I/O count (expected 1 input, 1 output)");
                return VOICE_ACCEL_ERR_INVALID;
            }
            const auto in0_shape = h->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
            if (ort_shape_numel(in0_shape) != expected_in0) {
                set_global_error("voice_accel_open(" + sg + "): patch_feat element count mismatch for static_batch=" +
                                 std::to_string(B));
                return VOICE_ACCEL_ERR_INVALID;
            }

            h->enc_in_buf.assign(B * kPatchElems, 0.0f);
            h->enc_out_buf.assign(B * kLmHiddenDim, 0.0f);

            const std::array<int64_t, 3> shape_in{static_cast<int64_t>(B), 4, 64};
            const std::array<int64_t, 2> shape_out{static_cast<int64_t>(B), static_cast<int64_t>(kLmHiddenDim)};
            h->enc_in_tensor = Ort::Value::CreateTensor<float>(
                h->mem_info, h->enc_in_buf.data(), h->enc_in_buf.size(), shape_in.data(), shape_in.size());
            h->out_tensor = Ort::Value::CreateTensor<float>(
                h->mem_info, h->enc_out_buf.data(), h->enc_out_buf.size(), shape_out.data(), shape_out.size());
        }

        const bool has_pf16 = (h->lm_pf16_session != nullptr);
        (void)has_pf16;
        *out_handle = h.release();
        set_global_error_cstr("");
        VOICE_QNN_LOGI("opened %s on qnn-htp-v%u (batch=%u, pf16=%s, graph=%s)",
                       sg.c_str(),
                       static_cast<unsigned>(probed_arch),
                       static_cast<unsigned>(B),
                       has_pf16 ? "on" : "off",
                       load_path.c_str());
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
        if (handle == nullptr || params == nullptr || inputs == nullptr || outputs == nullptr) {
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
        if (is_locdit_kind(h->kind)) {
            return run_locdit(h, params, inputs, n_in, outputs, n_out);
        }
        if (is_lm_kind(h->kind)) {
            if (params->batch_size == 4) return run_lm_batch(h, params, inputs, n_in, outputs, n_out);
            return run_lm_shard(h, params, inputs, n_in, outputs, n_out);
        }
        return run_locenc(h, params, inputs, n_in, outputs, n_out);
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
