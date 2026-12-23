// Experimental LiteRT v2.5.0 ABI v3 accelerator plugin for Bellbird.
//
// Design guarantees:
//   - Frozen Bellbird ABI v3 contract (`crates/voice-hal/include/voice_accel_plugin.h`)
//   - Reflection-driven stateless float32 subgraph execution via LiteRT CompiledModel C API
//   - Strict anti-silent-CPU-fallback: `litert:npu` and `litert:gpu` MUST pass
//     `LiteRtCompiledModelIsNonCpuFullyAccelerated` or fail closed with delegation metrics
//   - `litert:cpu` is unconditionally rejected on Android; allowed on host only with
//     `VOICE_LITERT_ALLOW_CPU=1` for local verification and SNR testing
//   - `accel_bundle_manifest.json` verification (`O_NOFOLLOW`, SHA-256, `model_fp`, `target_tag`)
#include "litert_plan.h"
#include "voice_accel_diag_ext.h"
#include "voice_accel_plugin.h"

#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"

#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define VOICE_EXPORT __attribute__((visibility("default")))
#else
#define VOICE_EXPORT
#endif

#if defined(__ANDROID__)
static constexpr bool kIsAndroid = true;
#else
static constexpr bool kIsAndroid = false;
#endif

namespace {

constexpr size_t kLastErrorCap = 512;
thread_local char g_last_error[kLastErrorCap] = "";
thread_local char g_handle_error_copy[kLastErrorCap] = "";
// LiteRT 2.5.0 requires callers to serialize NPU compiled-model creation across handles.
std::mutex g_compile_mutex;
std::atomic<VoiceAccelDiagSinkFn> g_diag_sink{nullptr};

void emit_diag(
    uint8_t step,
    uint8_t is_failure,
    int32_t accel_status,
    int32_t vendor_status,
    uint32_t delegated_nodes,
    uint32_t total_nodes,
    uint32_t probe_attempted_bits,
    uint32_t probe_success_bits,
    uint8_t dispatch_present,
    uint8_t selected_adapter
) noexcept {
    VoiceAccelDiagSinkFn sink = g_diag_sink.load(std::memory_order_acquire);
    if (sink == nullptr) return;
    VoiceAccelDiagEvent ev{};
    ev.version = VOICE_ACCEL_DIAG_EXT_VERSION;
    ev.backend = VOICE_ACCEL_DIAG_BACKEND_LITERT;
    ev.step = step;
    ev.is_failure = is_failure;
    ev.dispatch_present = dispatch_present;
    ev.selected_adapter = selected_adapter;
    ev.reserved = 0u;
    ev.accel_status = accel_status;
    ev.vendor_status = vendor_status;
    ev.delegated_nodes = delegated_nodes;
    ev.total_nodes = total_nodes;
    ev.probe_attempted_bits = probe_attempted_bits;
    ev.probe_success_bits = probe_success_bits;
    sink(&ev);
}

void emit_step(uint8_t step) noexcept {
    emit_diag(step, 0u, 0, 0, VOICE_ACCEL_DIAG_UNKNOWN_COUNT, VOICE_ACCEL_DIAG_UNKNOWN_COUNT, 0u, 0u,
              VOICE_ACCEL_DIAG_DISPATCH_UNKNOWN, VOICE_ACCEL_DIAG_ADAPTER_NONE);
}

void on_before_model_mmap() noexcept {
    emit_step(VOICE_ACCEL_DIAG_STEP_MODEL_MMAP);
}

void emit_fail(uint8_t step, int32_t accel_status, int32_t vendor_status,
               uint32_t delegated = VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
               uint32_t total = VOICE_ACCEL_DIAG_UNKNOWN_COUNT) noexcept {
    emit_diag(step, 1u, accel_status, vendor_status, delegated, total, 0u, 0u,
              VOICE_ACCEL_DIAG_DISPATCH_UNKNOWN, VOICE_ACCEL_DIAG_ADAPTER_NONE);
}

uint32_t mtk_adapter_probe_bit(size_t idx) noexcept {
    switch (idx) {
        case 0: return VOICE_ACCEL_DIAG_PROBE_MTK_USDK;
        case 1: return VOICE_ACCEL_DIAG_PROBE_MTK_MGVI;
        case 2: return VOICE_ACCEL_DIAG_PROBE_MTK_USDK_10;
        case 3: return VOICE_ACCEL_DIAG_PROBE_MTK_USDK_9;
        case 4: return VOICE_ACCEL_DIAG_PROBE_MTK_USDK_8;
        case 5: return VOICE_ACCEL_DIAG_PROBE_MTK_NEURON;
        default: return 0u;
    }
}

uint8_t mtk_adapter_code(size_t idx) noexcept {
    switch (idx) {
        case 0: return VOICE_ACCEL_DIAG_ADAPTER_MTK_USDK;
        case 1: return VOICE_ACCEL_DIAG_ADAPTER_MTK_MGVI;
        case 2: return VOICE_ACCEL_DIAG_ADAPTER_MTK_USDK_10;
        case 3: return VOICE_ACCEL_DIAG_ADAPTER_MTK_USDK_9;
        case 4: return VOICE_ACCEL_DIAG_ADAPTER_MTK_USDK_8;
        case 5: return VOICE_ACCEL_DIAG_ADAPTER_MTK_NEURON;
        default: return VOICE_ACCEL_DIAG_ADAPTER_NONE;
    }
}

uint32_t google_adapter_probe_bit(size_t idx) noexcept {
    switch (idx) {
        case 0: return VOICE_ACCEL_DIAG_PROBE_GOOGLE_EDGETPU;
        case 1: return VOICE_ACCEL_DIAG_PROBE_GOOGLE_EDGETPU_CLI;
        case 2: return VOICE_ACCEL_DIAG_PROBE_GOOGLE_DARWINN;
        case 3: return VOICE_ACCEL_DIAG_PROBE_GOOGLE_TENSOR_TPU;
        default: return 0u;
    }
}

uint8_t google_adapter_code(size_t idx) noexcept {
    switch (idx) {
        case 0: return VOICE_ACCEL_DIAG_ADAPTER_GOOGLE_EDGETPU;
        case 1: return VOICE_ACCEL_DIAG_ADAPTER_GOOGLE_EDGETPU_CLI;
        case 2: return VOICE_ACCEL_DIAG_ADAPTER_GOOGLE_DARWINN;
        case 3: return VOICE_ACCEL_DIAG_ADAPTER_GOOGLE_TENSOR_TPU;
        default: return VOICE_ACCEL_DIAG_ADAPTER_NONE;
    }
}

void set_global_error_cstr(const char* msg) noexcept {
    std::snprintf(g_last_error, kLastErrorCap, "%s", msg ? msg : "");
}

void set_global_error_exception(const char* fn, const char* what) noexcept {
    std::snprintf(
        g_last_error,
        kLastErrorCap,
        "%s: exception: %s",
        fn ? fn : "litert",
        what ? what : "unknown"
    );
}

void set_global_error(const std::string& msg) noexcept {
    set_global_error_cstr(msg.c_str());
}

void copy_cstr(char* dst, size_t dst_cap, const char* src) {
    if (dst == nullptr || dst_cap == 0) return;
    std::memset(dst, 0, dst_cap);
    if (src == nullptr) return;
    const size_t n = std::strlen(src);
    const size_t take = (n < dst_cap - 1) ? n : (dst_cap - 1);
    std::memcpy(dst, src, take);
    dst[take] = '\0';
}

bool is_nul_terminated_nonempty(const char* buf, size_t cap) {
    if (buf == nullptr || cap == 0 || buf[0] == '\0') return false;
    return std::memchr(buf, '\0', cap) != nullptr;
}

bool try_dlopen_symbol(const char* so_name) {
    void* h = ::dlopen(so_name, RTLD_LAZY | RTLD_LOCAL);
    if (h != nullptr) {
        ::dlclose(h);
        return true;
    }
    return false;
}

bool check_mtk_npu_ready(
    const std::string& runtime_dir,
    std::string* matched_adapter,
    uint32_t* probe_attempted,
    uint32_t* probe_success,
    uint8_t* dispatch_present,
    uint8_t* selected_adapter
) {
    const std::string dispatch_path =
        voice_qnn::join_path_simple(runtime_dir, "libLiteRtDispatch_MediaTek.so");
    *probe_attempted |= VOICE_ACCEL_DIAG_PROBE_MTK_DISPATCH;
    if (!voice_qnn::file_readable_regular(dispatch_path)) {
        if (*dispatch_present == VOICE_ACCEL_DIAG_DISPATCH_UNKNOWN) {
            *dispatch_present = VOICE_ACCEL_DIAG_DISPATCH_MISSING;
        }
        return false;
    }
    *probe_success |= VOICE_ACCEL_DIAG_PROBE_MTK_DISPATCH;
    *dispatch_present = VOICE_ACCEL_DIAG_DISPATCH_PRESENT;
    size_t idx = 0;
    for (const char* adapter : voice_litert::kMtkNeuronAdapterCandidates) {
        const uint32_t bit = mtk_adapter_probe_bit(idx);
        *probe_attempted |= bit;
        if (try_dlopen_symbol(adapter)) {
            *probe_success |= bit;
            *selected_adapter = mtk_adapter_code(idx);
            if (matched_adapter) *matched_adapter = adapter;
            return true;
        }
        ++idx;
    }
    return false;
}

bool check_google_tensor_npu_ready(
    const std::string& runtime_dir,
    std::string* matched_lib,
    uint32_t* probe_attempted,
    uint32_t* probe_success,
    uint8_t* dispatch_present,
    uint8_t* selected_adapter
) {
    const std::string dispatch_path =
        voice_qnn::join_path_simple(runtime_dir, "libLiteRtDispatch_GoogleTensor.so");
    *probe_attempted |= VOICE_ACCEL_DIAG_PROBE_GOOGLE_DISPATCH;
    if (!voice_qnn::file_readable_regular(dispatch_path)) {
        if (*dispatch_present == VOICE_ACCEL_DIAG_DISPATCH_UNKNOWN) {
            *dispatch_present = VOICE_ACCEL_DIAG_DISPATCH_MISSING;
        }
        return false;
    }
    *probe_success |= VOICE_ACCEL_DIAG_PROBE_GOOGLE_DISPATCH;
    *dispatch_present = VOICE_ACCEL_DIAG_DISPATCH_PRESENT;
    size_t idx = 0;
    for (const char* cand : voice_litert::kGoogleTensorLibCandidates) {
        const uint32_t bit = google_adapter_probe_bit(idx);
        *probe_attempted |= bit;
        if (try_dlopen_symbol(cand)) {
            *probe_success |= bit;
            *selected_adapter = google_adapter_code(idx);
            if (matched_lib) *matched_lib = cand;
            return true;
        }
        ++idx;
    }
    return false;
}

bool check_gpu_ready(
    const std::string& runtime_dir,
    uint32_t* probe_attempted,
    uint32_t* probe_success
) {
    const std::string gpu_accel_path =
        voice_qnn::join_path_simple(runtime_dir, "libLiteRtClGlAccelerator.so");
    *probe_attempted |= VOICE_ACCEL_DIAG_PROBE_GPU_ACCEL;
    const bool ok = voice_qnn::file_readable_regular(gpu_accel_path);
    if (ok) {
        *probe_success |= VOICE_ACCEL_DIAG_PROBE_GPU_ACCEL;
    }
    return ok;
}

const char* litert_status_string(LiteRtStatus st) {
    switch (st) {
        case kLiteRtStatusOk: return "ok";
        case kLiteRtStatusErrorInvalidArgument: return "invalid_argument";
        case kLiteRtStatusErrorMemoryAllocationFailure: return "memory_allocation_failure";
        case kLiteRtStatusErrorRuntimeFailure: return "runtime_failure";
        case kLiteRtStatusErrorMissingInputTensor: return "missing_input_tensor";
        case kLiteRtStatusErrorUnsupported: return "unsupported";
        case kLiteRtStatusErrorNotFound: return "not_found";
        case kLiteRtStatusErrorTimeoutExpired: return "timeout_expired";
        case kLiteRtStatusErrorWrongVersion: return "wrong_version";
        case kLiteRtStatusErrorAlreadyExists: return "already_exists";
        case kLiteRtStatusErrorFailedPrecondition: return "failed_precondition";
        case kLiteRtStatusCancelled: return "cancelled";
        case kLiteRtStatusErrorFileIO: return "file_io";
        case kLiteRtStatusErrorInvalidFlatbuffer: return "invalid_flatbuffer";
        case kLiteRtStatusErrorDynamicLoading: return "dynamic_loading";
        case kLiteRtStatusErrorSerialization: return "serialization";
        case kLiteRtStatusErrorCompilation: return "compilation";
        default: return "error";
    }
}

std::string litert_err(const char* step, LiteRtStatus st) {
    return std::string(step) + " failed: " + litert_status_string(st) +
           " (code=" + std::to_string(static_cast<int>(st)) + ")";
}

bool ensure_single_non_symlink_dir(const std::string& path) {
    if (path.empty()) return false;
    struct stat st {};
    if (::lstat(path.c_str(), &st) == 0) {
        return S_ISDIR(st.st_mode);
    }
    if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) {
        return false;
    }
    if (::lstat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
        return false;
    }
    return true;
}

bool ensure_writable_compile_cache_dir(const std::string& cache_dir, std::string* out_dir) {
    if (out_dir == nullptr) return false;
    out_dir->clear();
    const std::string resolved = voice_litert::resolve_litert_compile_cache_dir(cache_dir);
    if (resolved.empty()) {
        return false;
    }
    // Create missing parent (e.g. `<app_cache_dir>/litert_compile_cache`) and leaf safely.
    const size_t slash = resolved.rfind('/');
    if (slash != std::string::npos && slash > 0) {
        const std::string parent = resolved.substr(0, slash);
        if (!ensure_single_non_symlink_dir(parent)) {
            return false;
        }
    }
    if (!ensure_single_non_symlink_dir(resolved)) {
        return false;
    }
    if (::access(resolved.c_str(), W_OK | X_OK) != 0) {
        return false;
    }
    *out_dir = resolved;
    return true;
}

struct LiteRtHandle {
    std::mutex mutex;
    std::string last_error;
    std::string target_tag;
    std::string subgraph_id;

    // Read-only file mapping backing `LiteRtCreateModelFromBuffer`. Declared before LiteRT
    // handles so `~LiteRtHandle()` explicitly destroys `in_buffers`, `out_buffers`, `compiled`,
    // `model`, and `env` first, and member destruction calls `munmap` last (zero UAF).
    voice_litert::MappedFile model_map;

    LiteRtEnvironment env = nullptr;
    LiteRtModel model = nullptr;
    LiteRtCompiledModel compiled = nullptr;
    std::vector<LiteRtTensorBuffer> in_buffers;
    std::vector<LiteRtTensorBuffer> out_buffers;

    voice_litert::StatelessPlan plan;
    std::vector<uint32_t> in_slot_map;
    std::vector<uint32_t> out_slot_map;
    std::vector<size_t> in_copy_elems;
    std::vector<size_t> out_copy_elems;

    int32_t last_accel_status = VOICE_ACCEL_OK;
    int32_t last_vendor_status = 0;
    bool open_succeeded = false;

    ~LiteRtHandle() {
        // Always pass is_failure=0 so DESTROY acts solely as an active_event sentinel and NEVER
        // overwrites the real failure recorded in last_failure_event (e.g. COMPILE / CREATE_MODEL).
        if (!open_succeeded || env != nullptr || model != nullptr || compiled != nullptr ||
            !in_buffers.empty() || !out_buffers.empty()) {
            // Pass accel_status=0 and vendor_status=0 so DESTROY never overwrites the real
            // failure status stored by breadcrumb.rs.
            emit_diag(VOICE_ACCEL_DIAG_STEP_DESTROY, 0u,
                      0, 0,
                      VOICE_ACCEL_DIAG_UNKNOWN_COUNT, VOICE_ACCEL_DIAG_UNKNOWN_COUNT, 0u, 0u,
                      VOICE_ACCEL_DIAG_DISPATCH_UNKNOWN, VOICE_ACCEL_DIAG_ADAPTER_NONE);
        }
        for (auto b : in_buffers) {
            if (b != nullptr) LiteRtDestroyTensorBuffer(b);
        }
        for (auto b : out_buffers) {
            if (b != nullptr) LiteRtDestroyTensorBuffer(b);
        }
        if (compiled != nullptr) LiteRtDestroyCompiledModel(compiled);
        if (model != nullptr) LiteRtDestroyModel(model);
        if (env != nullptr) LiteRtDestroyEnvironment(env);
    }

    int32_t fail(int32_t code, const std::string& msg, int32_t vendor_status = 0) {
        last_accel_status = code;
        last_vendor_status = vendor_status;
        last_error = msg;
        set_global_error(msg);
        return code;
    }
};

struct LiteRtOptionsDeleter {
    void operator()(LiteRtOptions o) const noexcept {
        if (o != nullptr) LiteRtDestroyOptions(o);
    }
};
using UniqueLiteRtOptions = std::unique_ptr<std::remove_pointer_t<LiteRtOptions>, LiteRtOptionsDeleter>;

std::string collect_delegation_metrics(
    LiteRtCompiledModel compiled,
    uint32_t* out_delegated = nullptr,
    uint32_t* out_total = nullptr
) {
    if (out_delegated) *out_delegated = VOICE_ACCEL_DIAG_UNKNOWN_COUNT;
    if (out_total) *out_total = VOICE_ACCEL_DIAG_UNKNOWN_COUNT;
    LiteRtDelegationMetricsConst metrics = nullptr;
    if (LiteRtCompiledModelGetDelegationMetrics(compiled, &metrics) != kLiteRtStatusOk ||
        metrics == nullptr) {
        return "delegation_metrics=unavailable";
    }
    int total_nodes = 0;
    if (LiteRtGetDelegationMetricsTotalNodeCount(metrics, &total_nodes) != kLiteRtStatusOk) {
        return "delegation_metrics=unavailable";
    }
    if (out_total && total_nodes >= 0) {
        *out_total = static_cast<uint32_t>(total_nodes);
    }
    LiteRtParamIndex num_accels = 0;
    std::vector<std::pair<std::string, int>> per_accel;
    uint64_t delegated_sum = 0;
    bool any_delegated = false;
    if (LiteRtGetNumDelegationMetricsAccelerators(metrics, &num_accels) == kLiteRtStatusOk) {
        for (LiteRtParamIndex i = 0; i < num_accels; ++i) {
            LiteRtAcceleratorDelegationMetricsConst am = nullptr;
            if (LiteRtGetDelegationMetricsAccelerator(metrics, i, &am) != kLiteRtStatusOk || !am) {
                continue;
            }
            const char* name = nullptr;
            int delegated = 0;
            if (LiteRtGetAcceleratorDelegationMetricsName(am, &name) == kLiteRtStatusOk &&
                LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(am, &delegated) == kLiteRtStatusOk) {
                per_accel.emplace_back(name ? name : "unknown", delegated);
                if (delegated >= 0) {
                    delegated_sum += static_cast<uint64_t>(delegated);
                    any_delegated = true;
                }
            }
        }
    }
    if (out_delegated && any_delegated) {
        *out_delegated = delegated_sum > static_cast<uint64_t>(total_nodes > 0 ? total_nodes : 0) && total_nodes > 0
            ? static_cast<uint32_t>(total_nodes)
            : static_cast<uint32_t>(delegated_sum);
    }
    return voice_litert::format_delegation_summary(total_nodes, per_accel);
}

bool reflect_tensor_desc(
    const char* name,
    LiteRtTensor tensor,
    voice_litert::TensorDesc* out_desc,
    std::string* err_out
) {
    if (name == nullptr || name[0] == '\0' || tensor == nullptr) {
        if (err_out) *err_out = "LiteRT signature tensor missing name or handle";
        return false;
    }
    LiteRtTensorTypeId type_id = kLiteRtUnrankedTensorType;
    LiteRtStatus st = LiteRtGetTensorTypeId(tensor, &type_id);
    if (st != kLiteRtStatusOk || type_id != kLiteRtRankedTensorType) {
        if (err_out) *err_out = std::string("tensor '") + name + "' is not a ranked tensor";
        return false;
    }
    LiteRtRankedTensorType rtype{};
    st = LiteRtGetRankedTensorType(tensor, &rtype);
    if (st != kLiteRtStatusOk) {
        if (err_out) *err_out = litert_err("LiteRtGetRankedTensorType", st);
        return false;
    }
    out_desc->name = name;
    out_desc->is_float32 = (rtype.element_type == kLiteRtElementTypeFloat32);
    out_desc->shape.clear();
    out_desc->shape.reserve(rtype.layout.rank);
    for (unsigned int d = 0; d < rtype.layout.rank; ++d) {
        out_desc->shape.push_back(static_cast<int64_t>(rtype.layout.dimensions[d]));
    }
    return true;
}

bool create_io_buffer(
    LiteRtEnvironment env,
    LiteRtTensor tensor,
    LiteRtTensorBufferRequirements reqs,
    LiteRtTensorBuffer* out_buf,
    std::string* err_out
) {
    LiteRtRankedTensorType rtype{};
    LiteRtStatus st = LiteRtGetRankedTensorType(tensor, &rtype);
    if (st != kLiteRtStatusOk) {
        if (err_out) *err_out = litert_err("LiteRtGetRankedTensorType", st);
        return false;
    }
    st = LiteRtCreateManagedTensorBufferFromRequirements(env, &rtype, reqs, out_buf);
    if (st != kLiteRtStatusOk || *out_buf == nullptr) {
        if (err_out) *err_out = litert_err("LiteRtCreateManagedTensorBufferFromRequirements", st);
        return false;
    }
    return true;
}

LiteRtEnvOption make_str_option(LiteRtEnvOptionTag tag, const char* value) {
    LiteRtEnvOption opt{};
    opt.tag = tag;
    opt.value.type = kLiteRtAnyTypeString;
    opt.value.str_value = value;
    return opt;
}

}  // namespace

extern "C" {

VOICE_EXPORT int32_t voice_accel_set_diag_sink_v3(VoiceAccelDiagSinkFn sink) {
    g_diag_sink.store(sink, std::memory_order_release);
    return VOICE_ACCEL_OK;
}

VOICE_EXPORT int32_t voice_accel_probe_v3(
    const char*     runtime_dir,
    const char*     requested_target_tag,
    VoiceAccelInfo* out_info
) {
    uint32_t probe_attempted = 0u;
    uint32_t probe_success = 0u;
    uint8_t dispatch_present = VOICE_ACCEL_DIAG_DISPATCH_UNKNOWN;
    uint8_t selected_adapter = VOICE_ACCEL_DIAG_ADAPTER_NONE;
    try {
        emit_step(VOICE_ACCEL_DIAG_STEP_PROBE);
        if (out_info == nullptr) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_PROBE, VOICE_ACCEL_ERR_INVALID, 0);
            set_global_error("probe_v3: out_info is NULL");
            return VOICE_ACCEL_ERR_INVALID;
        }
        std::memset(out_info, 0, sizeof(*out_info));
        if (runtime_dir == nullptr || runtime_dir[0] == '\0') {
            emit_fail(VOICE_ACCEL_DIAG_STEP_PROBE, VOICE_ACCEL_ERR_INVALID, 0);
            set_global_error("probe_v3: runtime_dir is NULL or empty");
            return VOICE_ACCEL_ERR_INVALID;
        }

        const std::string rdir(runtime_dir);
        const std::string lib_litert = voice_qnn::join_path_simple(rdir, "libLiteRt.so");
        probe_attempted |= VOICE_ACCEL_DIAG_PROBE_LITERT_SO;
        if (!voice_qnn::file_readable_regular(lib_litert)) {
            emit_diag(VOICE_ACCEL_DIAG_STEP_PROBE, 1u, VOICE_ACCEL_ERR_IO, 0,
                      VOICE_ACCEL_DIAG_UNKNOWN_COUNT, VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
                      probe_attempted, probe_success, dispatch_present, selected_adapter);
            set_global_error("probe_v3: libLiteRt.so not readable in runtime_dir");
            return VOICE_ACCEL_ERR_IO;
        }
        probe_success |= VOICE_ACCEL_DIAG_PROBE_LITERT_SO;

        const auto kind = voice_litert::classify_litert_target_tag(requested_target_tag);
        if (kind == voice_litert::TargetKind::Unsupported) {
            emit_diag(VOICE_ACCEL_DIAG_STEP_PROBE, 1u, VOICE_ACCEL_ERR_UNSUP, 0,
                      VOICE_ACCEL_DIAG_UNKNOWN_COUNT, VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
                      probe_attempted, probe_success, dispatch_present, selected_adapter);
            set_global_error(std::string("probe_v3: unsupported target_tag '") +
                             requested_target_tag + "'");
            return VOICE_ACCEL_ERR_UNSUP;
        }

        const bool cpu_allowed =
            voice_litert::is_litert_cpu_allowed(kIsAndroid, std::getenv("VOICE_LITERT_ALLOW_CPU"));

        std::string chosen_tag;
        std::string chosen_name;

        if (kind == voice_litert::TargetKind::Cpu) {
            if (!cpu_allowed) {
                emit_diag(VOICE_ACCEL_DIAG_STEP_PROBE, 1u, VOICE_ACCEL_ERR_UNSUP, 0,
                          VOICE_ACCEL_DIAG_UNKNOWN_COUNT, VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
                          probe_attempted, probe_success, dispatch_present, selected_adapter);
                set_global_error("probe_v3: litert:cpu forbidden (non-Android VOICE_LITERT_ALLOW_CPU=1 required)");
                return VOICE_ACCEL_ERR_UNSUP;
            }
            selected_adapter = VOICE_ACCEL_DIAG_ADAPTER_CPU_HOST;
            chosen_tag = voice_litert::kTargetCpu;
            chosen_name = "litert-cpu-host";
        } else if (kind == voice_litert::TargetKind::Npu || kind == voice_litert::TargetKind::AutoSelfProbe) {
            std::string adapter;
            if (check_mtk_npu_ready(rdir, &adapter, &probe_attempted, &probe_success, &dispatch_present, &selected_adapter)) {
                chosen_tag = voice_litert::kTargetNpu;
                chosen_name = "litert-mtk-npu";
            } else if (check_google_tensor_npu_ready(rdir, &adapter, &probe_attempted, &probe_success, &dispatch_present, &selected_adapter)) {
                chosen_tag = voice_litert::kTargetNpu;
                chosen_name = "litert-tensor-npu";
            } else if (kind == voice_litert::TargetKind::Npu) {
                emit_diag(VOICE_ACCEL_DIAG_STEP_PROBE, 1u, VOICE_ACCEL_ERR_UNSUP, 0,
                          VOICE_ACCEL_DIAG_UNKNOWN_COUNT, VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
                          probe_attempted, probe_success, dispatch_present, selected_adapter);
                set_global_error("probe_v3: litert:npu dispatch runtime or vendor driver unavailable");
                return VOICE_ACCEL_ERR_UNSUP;
            }
        }

        if (chosen_tag.empty() &&
            (kind == voice_litert::TargetKind::Gpu || kind == voice_litert::TargetKind::AutoSelfProbe)) {
            if (check_gpu_ready(rdir, &probe_attempted, &probe_success)) {
                selected_adapter = VOICE_ACCEL_DIAG_ADAPTER_GPU_OPENCL;
                chosen_tag = voice_litert::kTargetGpu;
                chosen_name = "litert-gpu";
            } else if (kind == voice_litert::TargetKind::Gpu) {
                emit_diag(VOICE_ACCEL_DIAG_STEP_PROBE, 1u, VOICE_ACCEL_ERR_UNSUP, 0,
                          VOICE_ACCEL_DIAG_UNKNOWN_COUNT, VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
                          probe_attempted, probe_success, dispatch_present, selected_adapter);
                set_global_error("probe_v3: libLiteRtClGlAccelerator.so not readable in runtime_dir");
                return VOICE_ACCEL_ERR_UNSUP;
            }
        }

        if (chosen_tag.empty() && kind == voice_litert::TargetKind::AutoSelfProbe && cpu_allowed) {
            selected_adapter = VOICE_ACCEL_DIAG_ADAPTER_CPU_HOST;
            chosen_tag = voice_litert::kTargetCpu;
            chosen_name = "litert-cpu-host";
        }

        if (chosen_tag.empty()) {
            emit_diag(VOICE_ACCEL_DIAG_STEP_PROBE, 1u, VOICE_ACCEL_ERR_UNSUP, 0,
                      VOICE_ACCEL_DIAG_UNKNOWN_COUNT, VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
                      probe_attempted, probe_success, dispatch_present, selected_adapter);
            set_global_error("probe_v3: no supported LiteRT NPU or GPU accelerator available");
            return VOICE_ACCEL_ERR_UNSUP;
        }

        emit_diag(VOICE_ACCEL_DIAG_STEP_PROBE, 0u, VOICE_ACCEL_OK, 0,
                  VOICE_ACCEL_DIAG_UNKNOWN_COUNT, VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
                  probe_attempted, probe_success, dispatch_present, selected_adapter);

        out_info->abi_version = VOICE_ACCEL_ABI_VERSION;
        out_info->max_batch = voice_litert::kMaxBatch;
        out_info->flags = VOICE_ACCEL_FLAG_BALANCED;
        out_info->reserved = 0u;
        copy_cstr(out_info->backend_id, sizeof(out_info->backend_id), voice_litert::kBackendId);
        copy_cstr(out_info->target_tag, sizeof(out_info->target_tag), chosen_tag.c_str());
        copy_cstr(out_info->backend_name, sizeof(out_info->backend_name), chosen_name.c_str());
        set_global_error("");
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        emit_fail(VOICE_ACCEL_DIAG_STEP_PROBE, VOICE_ACCEL_ERR_RUNTIME, 0);
        set_global_error_exception("probe_v3", e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
        emit_fail(VOICE_ACCEL_DIAG_STEP_PROBE, VOICE_ACCEL_ERR_RUNTIME, 0);
        set_global_error_cstr("probe_v3: unknown exception");
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_EXPORT int32_t voice_accel_open_v3(
    const char*                 runtime_dir,
    const char*                 cache_dir,
    const uint8_t               model_fp[16],
    const char*                 subgraph_id,
    const VoiceAccelOpenConfig* config,
    void**                      out_handle
) {
    uint8_t cur_step = VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY;
    auto step = [&](uint8_t s) noexcept {
        cur_step = s;
        emit_step(s);
    };
    try {
        if (out_handle == nullptr) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY, VOICE_ACCEL_ERR_INVALID, 0);
            set_global_error("open_v3: out_handle is NULL");
            return VOICE_ACCEL_ERR_INVALID;
        }
        *out_handle = nullptr;

        if (runtime_dir == nullptr || runtime_dir[0] == '\0' ||
            cache_dir == nullptr || cache_dir[0] == '\0' ||
            model_fp == nullptr || subgraph_id == nullptr || subgraph_id[0] == '\0' ||
            config == nullptr) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY, VOICE_ACCEL_ERR_INVALID, 0);
            set_global_error("open_v3: NULL or empty required argument");
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (config->abi_version != VOICE_ACCEL_ABI_VERSION) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY, VOICE_ACCEL_ERR_INVALID, 0);
            set_global_error("open_v3: config.abi_version mismatch (expected 3)");
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (config->flags != 0u || config->reserved != 0u) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY, VOICE_ACCEL_ERR_INVALID, 0);
            set_global_error("open_v3: config.flags and config.reserved must be 0");
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (!is_nul_terminated_nonempty(config->target_tag, sizeof(config->target_tag))) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY, VOICE_ACCEL_ERR_INVALID, 0);
            set_global_error("open_v3: config.target_tag must be non-empty NUL-terminated ASCII");
            return VOICE_ACCEL_ERR_INVALID;
        }

        const std::string sg(subgraph_id);
        if (!voice_litert::is_safe_subgraph_id(sg)) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY, VOICE_ACCEL_ERR_INVALID, 0);
            set_global_error("open_v3: unsafe subgraph_id");
            return VOICE_ACCEL_ERR_INVALID;
        }

        const auto kind = voice_litert::classify_litert_target_tag(config->target_tag);
        if (kind == voice_litert::TargetKind::AutoSelfProbe ||
            kind == voice_litert::TargetKind::Unsupported) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY, VOICE_ACCEL_ERR_UNSUP, 0);
            set_global_error(std::string("open_v3: invalid/unsupported target_tag '") +
                             config->target_tag + "'");
            return VOICE_ACCEL_ERR_UNSUP;
        }
        if (kind == voice_litert::TargetKind::Cpu &&
            !voice_litert::is_litert_cpu_allowed(kIsAndroid, std::getenv("VOICE_LITERT_ALLOW_CPU"))) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY, VOICE_ACCEL_ERR_UNSUP, 0);
            set_global_error("open_v3: litert:cpu forbidden (non-Android VOICE_LITERT_ALLOW_CPU=1 required)");
            return VOICE_ACCEL_ERR_UNSUP;
        }

        const std::string rdir(runtime_dir);
        const std::string cdir(cache_dir);
        const std::string tflite_fname = sg + ".tflite";

        auto h = std::make_unique<LiteRtHandle>();
        h->target_tag = config->target_tag;
        h->subgraph_id = sg;

        // 1. Verify manifest AND mmap `.tflite` read-only via O_NOFOLLOW (no TOCTOU reopen,
        //    no anonymous heap copy). MODEL_MMAP fires strictly before `map_regular_file_nofollow`.
        step(VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY);
        std::string err;
        if (!voice_litert::verify_litert_bundle_manifest(
                cdir, model_fp, config->target_tag, sg, tflite_fname, &err, &h->model_map,
                (1024u * 1024u * 1024u), &on_before_model_mmap)) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY, VOICE_ACCEL_ERR_IO, 0);
            return h->fail(VOICE_ACCEL_ERR_IO, "open_v3: " + err);
        }

        // 2. Create LiteRT environment. Compiler cache dir MUST live outside any Android
        //    closed generation dir (`.../accel/<backend>/gen_<16hex>`) or bundle dir.
        step(VOICE_ACCEL_DIAG_STEP_CREATE_ENV);
        std::string compiler_cache_dir;
        std::vector<LiteRtEnvOption> env_opts;
        env_opts.push_back(make_str_option(kLiteRtEnvOptionTagDispatchLibraryDir, rdir.c_str()));
        env_opts.push_back(make_str_option(kLiteRtEnvOptionTagCompilerPluginLibraryDir, rdir.c_str()));
        env_opts.push_back(make_str_option(kLiteRtEnvOptionTagRuntimeLibraryDir, rdir.c_str()));
        if (ensure_writable_compile_cache_dir(cdir, &compiler_cache_dir)) {
            env_opts.push_back(make_str_option(kLiteRtEnvOptionTagCompilerCacheDir,
                                               compiler_cache_dir.c_str()));
        }
        LiteRtStatus st = LiteRtCreateEnvironment(
            static_cast<int>(env_opts.size()), env_opts.data(), &h->env);
        if (st != kLiteRtStatusOk || h->env == nullptr) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_CREATE_ENV, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
            return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtCreateEnvironment", st), static_cast<int32_t>(st));
        }

        // 3. Load `.tflite` model directly from the verified read-only file mapping (zero TOCTOU).
        step(VOICE_ACCEL_DIAG_STEP_CREATE_MODEL);
        st = LiteRtCreateModelFromBuffer(
            h->env, h->model_map.data(), h->model_map.size(), &h->model);
        if (st != kLiteRtStatusOk || h->model == nullptr) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_CREATE_MODEL, VOICE_ACCEL_ERR_IO, static_cast<int32_t>(st));
            return h->fail(VOICE_ACCEL_ERR_IO, litert_err("LiteRtCreateModelFromBuffer", st), static_cast<int32_t>(st));
        }

        // 4. Reflect signature 0 inputs & outputs and build stateless float32 plan.
        step(VOICE_ACCEL_DIAG_STEP_REFLECT_IO);
        LiteRtParamIndex num_sigs = 0;
        st = LiteRtGetNumModelSignatures(h->model, &num_sigs);
        if (st != kLiteRtStatusOk || num_sigs == 0) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_REFLECT_IO, VOICE_ACCEL_ERR_UNSUP, static_cast<int32_t>(st));
            return h->fail(VOICE_ACCEL_ERR_UNSUP, "open_v3: model has zero signatures", static_cast<int32_t>(st));
        }
        LiteRtSignature sig = nullptr;
        st = LiteRtGetModelSignature(h->model, 0, &sig);
        if (st != kLiteRtStatusOk || sig == nullptr) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_REFLECT_IO, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
            return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtGetModelSignature", st), static_cast<int32_t>(st));
        }

        LiteRtParamIndex n_in = 0, n_out = 0;
        if (LiteRtGetNumSignatureInputs(sig, &n_in) != kLiteRtStatusOk ||
            LiteRtGetNumSignatureOutputs(sig, &n_out) != kLiteRtStatusOk) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_REFLECT_IO, VOICE_ACCEL_ERR_RUNTIME, 0);
            return h->fail(VOICE_ACCEL_ERR_RUNTIME, "open_v3: failed to query signature I/O counts");
        }

        std::vector<LiteRtTensor> in_tensors(n_in, nullptr);
        std::vector<LiteRtTensor> out_tensors(n_out, nullptr);
        std::vector<voice_litert::TensorDesc> in_descs(n_in);
        std::vector<voice_litert::TensorDesc> out_descs(n_out);

        for (LiteRtParamIndex i = 0; i < n_in; ++i) {
            const char* name = nullptr;
            if (LiteRtGetSignatureInputName(sig, i, &name) != kLiteRtStatusOk ||
                LiteRtGetSignatureInputTensorByIndex(sig, i, &in_tensors[i]) != kLiteRtStatusOk ||
                !reflect_tensor_desc(name, in_tensors[i], &in_descs[i], &err)) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_REFLECT_IO, VOICE_ACCEL_ERR_UNSUP, 0);
                return h->fail(VOICE_ACCEL_ERR_UNSUP,
                               err.empty() ? "open_v3: failed to reflect input tensor" : err);
            }
        }
        for (LiteRtParamIndex i = 0; i < n_out; ++i) {
            const char* name = nullptr;
            if (LiteRtGetSignatureOutputName(sig, i, &name) != kLiteRtStatusOk ||
                LiteRtGetSignatureOutputTensorByIndex(sig, i, &out_tensors[i]) != kLiteRtStatusOk ||
                !reflect_tensor_desc(name, out_tensors[i], &out_descs[i], &err)) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_REFLECT_IO, VOICE_ACCEL_ERR_UNSUP, 0);
                return h->fail(VOICE_ACCEL_ERR_UNSUP,
                               err.empty() ? "open_v3: failed to reflect output tensor" : err);
            }
        }

        if (!voice_litert::build_stateless_plan(
                in_descs, out_descs, voice_litert::kMaxBatch, &h->plan, &err)) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_REFLECT_IO, VOICE_ACCEL_ERR_UNSUP, 0);
            return h->fail(VOICE_ACCEL_ERR_UNSUP, "open_v3: " + err);
        }

        // 5. Compile model with explicit hardware accelerator (no silent multi-target downgrade),
        //    serialized process-wide per LiteRT 2.5.0 thread-safety contract.
        step(VOICE_ACCEL_DIAG_STEP_CREATE_OPTIONS);
        LiteRtOptions raw_opts = nullptr;
        st = LiteRtCreateOptions(&raw_opts);
        if (st != kLiteRtStatusOk || raw_opts == nullptr) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_CREATE_OPTIONS, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
            return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtCreateOptions", st), static_cast<int32_t>(st));
        }
        UniqueLiteRtOptions opts(raw_opts);

        LiteRtHwAcceleratorSet accel_set = kLiteRtHwAcceleratorCpu;
        if (kind == voice_litert::TargetKind::Npu) {
            accel_set = kLiteRtHwAcceleratorNpu;
        } else if (kind == voice_litert::TargetKind::Gpu) {
            accel_set = kLiteRtHwAcceleratorGpu;
        }
        st = LiteRtSetOptionsHardwareAccelerators(opts.get(), accel_set);
        if (st != kLiteRtStatusOk) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_CREATE_OPTIONS, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
            return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                           litert_err("LiteRtSetOptionsHardwareAccelerators", st), static_cast<int32_t>(st));
        }

        {
            step(VOICE_ACCEL_DIAG_STEP_WAIT_COMPILE_LOCK);
            std::lock_guard<std::mutex> compile_lock(g_compile_mutex);
            step(VOICE_ACCEL_DIAG_STEP_COMPILE);
            st = LiteRtCreateCompiledModel(h->env, h->model, opts.get(), &h->compiled);
            if (st != kLiteRtStatusOk || h->compiled == nullptr) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_COMPILE, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
                return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                               litert_err("LiteRtCreateCompiledModel", st), static_cast<int32_t>(st));
            }

            // 6. Strict anti-silent-CPU-fallback gate for NPU and GPU targets.
            if (kind == voice_litert::TargetKind::Npu || kind == voice_litert::TargetKind::Gpu) {
                step(VOICE_ACCEL_DIAG_STEP_CHECK_FULL_ACCELERATION);
                bool non_cpu_full = false;
                st = LiteRtCompiledModelIsNonCpuFullyAccelerated(h->compiled, &non_cpu_full);
                step(VOICE_ACCEL_DIAG_STEP_READ_DELEGATION_METRICS);
                uint32_t delegated_nodes = VOICE_ACCEL_DIAG_UNKNOWN_COUNT;
                uint32_t total_nodes = VOICE_ACCEL_DIAG_UNKNOWN_COUNT;
                const std::string metrics_str = collect_delegation_metrics(
                    h->compiled, &delegated_nodes, &total_nodes);
                if (st != kLiteRtStatusOk) {
                    emit_fail(VOICE_ACCEL_DIAG_STEP_CHECK_FULL_ACCELERATION,
                              VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st),
                              delegated_nodes, total_nodes);
                    return h->fail(
                        VOICE_ACCEL_ERR_RUNTIME,
                        litert_err("LiteRtCompiledModelIsNonCpuFullyAccelerated", st) +
                            " (" + metrics_str + ")", static_cast<int32_t>(st));
                }
                if (!non_cpu_full) {
                    emit_fail(VOICE_ACCEL_DIAG_STEP_CHECK_FULL_ACCELERATION,
                              VOICE_ACCEL_ERR_UNSUP, 0,
                              delegated_nodes, total_nodes);
                    return h->fail(
                        VOICE_ACCEL_ERR_UNSUP,
                        "open_v3: refusing silent CPU fallback for target '" + h->target_tag +
                            "' (" + metrics_str + ")");
                }
                emit_diag(VOICE_ACCEL_DIAG_STEP_READ_DELEGATION_METRICS, 0u, VOICE_ACCEL_OK, 0,
                          delegated_nodes, total_nodes, 0u, 0u,
                          VOICE_ACCEL_DIAG_DISPATCH_UNKNOWN, VOICE_ACCEL_DIAG_ADAPTER_NONE);
            }
        }
        opts.reset();

        // 7. Allocate managed I/O tensor buffers matching compiled model requirements.
        step(VOICE_ACCEL_DIAG_STEP_ALLOC_INPUT);
        h->in_buffers.resize(n_in, nullptr);
        for (LiteRtParamIndex i = 0; i < n_in; ++i) {
            LiteRtTensorBufferRequirements reqs = nullptr;
            st = LiteRtGetCompiledModelInputBufferRequirements(h->compiled, 0, i, &reqs);
            if (st != kLiteRtStatusOk || reqs == nullptr ||
                !create_io_buffer(h->env, in_tensors[i], reqs, &h->in_buffers[i], &err)) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_ALLOC_INPUT, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
                return h->fail(
                    VOICE_ACCEL_ERR_RUNTIME,
                    err.empty() ? litert_err("LiteRtGetCompiledModelInputBufferRequirements", st) : err);
            }
        }
        step(VOICE_ACCEL_DIAG_STEP_ALLOC_OUTPUT);
        h->out_buffers.resize(n_out, nullptr);
        for (LiteRtParamIndex i = 0; i < n_out; ++i) {
            LiteRtTensorBufferRequirements reqs = nullptr;
            st = LiteRtGetCompiledModelOutputBufferRequirements(h->compiled, 0, i, &reqs);
            if (st != kLiteRtStatusOk || reqs == nullptr ||
                !create_io_buffer(h->env, out_tensors[i], reqs, &h->out_buffers[i], &err)) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_ALLOC_OUTPUT, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
                return h->fail(
                    VOICE_ACCEL_ERR_RUNTIME,
                    err.empty() ? litert_err("LiteRtGetCompiledModelOutputBufferRequirements", st) : err);
            }
        }

        h->in_slot_map.resize(n_in, 0u);
        h->out_slot_map.resize(n_out, 0u);
        h->in_copy_elems.resize(n_in, 0u);
        h->out_copy_elems.resize(n_out, 0u);

        // Compilation, non-CPU acceleration checks, and I/O requirement reflection are complete.
        // Drop clean file-backed page-cache RSS immediately while keeping the mapping alive for
        // `LiteRtModel`'s lifetime; subsequent metadata reads fault pages back transparently.
        step(VOICE_ACCEL_DIAG_STEP_MADVISE);
        h->model_map.advise_dontneed();

        step(VOICE_ACCEL_DIAG_STEP_OPEN_DONE);
        h->open_succeeded = true;
        set_global_error("");
        *out_handle = h.release();
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        if (out_handle != nullptr) *out_handle = nullptr;
        emit_fail(cur_step, VOICE_ACCEL_ERR_RUNTIME, 0);
        set_global_error_exception("open_v3", e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
        if (out_handle != nullptr) *out_handle = nullptr;
        emit_fail(cur_step, VOICE_ACCEL_ERR_RUNTIME, 0);
        set_global_error_cstr("open_v3: unknown exception");
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_EXPORT int32_t voice_accel_run_v3(
    void*                      handle,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    try {
        if (handle == nullptr || params == nullptr) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_INVALID, 0);
            set_global_error("run_v3: handle or params is NULL");
            return VOICE_ACCEL_ERR_INVALID;
        }
        auto* h = static_cast<LiteRtHandle*>(handle);
        std::lock_guard<std::mutex> lock(h->mutex);

        if (params->flags != 0u ||
            params->reserved[0] != 0u || params->reserved[1] != 0u ||
            params->reserved[2] != 0u || params->reserved[3] != 0u) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_INVALID, 0);
            return h->fail(VOICE_ACCEL_ERR_INVALID, "run_v3: params.flags and params.reserved must be 0");
        }

        std::string err;
        if (!voice_litert::match_stateless_call(
                h->plan, params->batch_size, inputs, n_in, outputs, n_out,
                h->in_slot_map.data(), h->out_slot_map.data(),
                h->in_copy_elems.data(), h->out_copy_elems.data(), &err)) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_INVALID, 0);
            return h->fail(VOICE_ACCEL_ERR_INVALID, "run_v3: " + err);
        }

        // Record RUN strictly before touching input buffers or invoking LiteRT.
        emit_step(VOICE_ACCEL_DIAG_STEP_RUN);

        // Validate input finiteness and copy into LiteRT input tensor buffers.
        for (size_t s = 0; s < h->plan.inputs.size(); ++s) {
            const auto& src = inputs[h->in_slot_map[s]];
            const size_t copy_elems = h->in_copy_elems[s];
            const size_t total_elems = h->plan.inputs[s].numel;
            if (!voice_litert::all_finite_f32(src.data, copy_elems)) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_INVALID, 0);
                return h->fail(VOICE_ACCEL_ERR_INVALID,
                               "run_v3: non-finite (NaN/Inf) value in input '" +
                                   h->plan.inputs[s].name + "'");
            }
            size_t packed_bytes = 0u;
            LiteRtStatus st = LiteRtGetTensorBufferPackedSize(h->in_buffers[s], &packed_bytes);
            const size_t total_bytes = total_elems * sizeof(float);
            const size_t copy_bytes = copy_elems * sizeof(float);
            if (st != kLiteRtStatusOk || packed_bytes < total_bytes) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
                return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                               "run_v3: input buffer size insufficient for '" +
                                   h->plan.inputs[s].name + "'", static_cast<int32_t>(st));
            }
            void* mapped = nullptr;
            st = LiteRtLockTensorBuffer(h->in_buffers[s], &mapped, kLiteRtTensorBufferLockModeWrite);
            if (st != kLiteRtStatusOk || mapped == nullptr) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
                return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtLockTensorBuffer(in)", st),
                               static_cast<int32_t>(st));
            }
            std::memcpy(mapped, src.data, copy_bytes);
            if (copy_bytes < total_bytes) {
                std::memset(static_cast<uint8_t*>(mapped) + copy_bytes, 0, total_bytes - copy_bytes);
            }
            st = LiteRtUnlockTensorBuffer(h->in_buffers[s]);
            if (st != kLiteRtStatusOk) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
                return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtUnlockTensorBuffer(in)", st),
                               static_cast<int32_t>(st));
            }
        }

        // Synchronous execution of signature 0.
        LiteRtStatus st = LiteRtRunCompiledModel(
            h->compiled, 0,
            h->in_buffers.size(), h->in_buffers.data(),
            h->out_buffers.size(), h->out_buffers.data());
        if (st != kLiteRtStatusOk) {
            emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
            return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtRunCompiledModel", st),
                           static_cast<int32_t>(st));
        }

        // Copy outputs back and verify finiteness.
        for (size_t s = 0; s < h->plan.outputs.size(); ++s) {
            auto& dst = outputs[h->out_slot_map[s]];
            const size_t copy_elems = h->out_copy_elems[s];
            const size_t copy_bytes = copy_elems * sizeof(float);
            size_t packed_bytes = 0u;
            st = LiteRtGetTensorBufferPackedSize(h->out_buffers[s], &packed_bytes);
            if (st != kLiteRtStatusOk || packed_bytes < copy_bytes) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
                return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                               "run_v3: output buffer size insufficient for '" +
                                   h->plan.outputs[s].name + "'", static_cast<int32_t>(st));
            }
            void* mapped = nullptr;
            st = LiteRtLockTensorBuffer(h->out_buffers[s], &mapped, kLiteRtTensorBufferLockModeRead);
            if (st != kLiteRtStatusOk || mapped == nullptr) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
                return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtLockTensorBuffer(out)", st),
                               static_cast<int32_t>(st));
            }
            std::memcpy(dst.data, mapped, copy_bytes);
            st = LiteRtUnlockTensorBuffer(h->out_buffers[s]);
            if (st != kLiteRtStatusOk) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_RUNTIME, static_cast<int32_t>(st));
                return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtUnlockTensorBuffer(out)", st),
                               static_cast<int32_t>(st));
            }
            if (!voice_litert::all_finite_f32(dst.data, copy_elems)) {
                emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_RUNTIME, 0);
                return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                               "run_v3: non-finite (NaN/Inf) value in output '" +
                                   h->plan.outputs[s].name + "'");
            }
        }

        h->last_error.clear();
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_RUNTIME, 0);
        set_global_error_exception("run_v3", e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
        emit_fail(VOICE_ACCEL_DIAG_STEP_RUN, VOICE_ACCEL_ERR_RUNTIME, 0);
        set_global_error_cstr("run_v3: unknown exception");
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_EXPORT void voice_accel_close_v3(void* handle) {
    try {
        delete static_cast<LiteRtHandle*>(handle);
    } catch (...) {
        // Never allow exceptions to cross C-ABI boundary.
    }
}

VOICE_EXPORT const char* voice_accel_last_error_v3(void* handle) {
    try {
        if (handle == nullptr) {
            return g_last_error;
        }
        auto* h = static_cast<LiteRtHandle*>(handle);
        std::lock_guard<std::mutex> lock(h->mutex);
        std::snprintf(g_handle_error_copy, kLastErrorCap, "%s", h->last_error.c_str());
        return g_handle_error_copy;
    } catch (...) {
        return "last_error_v3: exception";
    }
}

}  // extern "C"
