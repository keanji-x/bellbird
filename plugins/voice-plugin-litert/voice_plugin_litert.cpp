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
#include "../common/perf_bridge.h"
#include "voice_accel_plugin.h"

#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"

#include <dlfcn.h>
#include <link.h>
#if defined(__ANDROID__)
#include <malloc.h>
#endif
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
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
// Serialize updates to the per-vendor isolated Dispatch/CompilerPlugin symlink dir.
std::mutex g_vendor_dispatch_mutex;

using bellbird_perf::PerfClock;
using bellbird_perf::perf_boot_ms;
using bellbird_perf::perf_elapsed_us;
using bellbird_perf::perf_emit;
using bellbird_perf::perf_enabled;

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
    int flags = RTLD_LAZY | RTLD_LOCAL;
#ifdef RTLD_NODELETE
    flags |= RTLD_NODELETE;
#endif
    void* h = ::dlopen(so_name, flags);
    if (h != nullptr) {
        ::dlclose(h);
        return true;
    }
    return false;
}

const void* lookup_sym_fbase(const void* sym) noexcept {
    Dl_info sym_info{};
    if (sym == nullptr || ::dladdr(sym, &sym_info) == 0) {
        return nullptr;
    }
    return sym_info.dli_fbase;
}

// Determine the exact `dladdr().dli_fbase` of an open `dlopen` handle via a two-phase
// `dl_iterate_phdr` snapshot followed by `dlopen(..., RTLD_NOLOAD) == target_handle`
// (never calls `dlopen`/`dlclose`/`dladdr` inside the `dl_iterate_phdr` callback, avoiding
// Bionic linker mutex deadlocks; Pass 1 matches exact `dlpi_name`, Pass 2 falls back to
// unique basenames for Android `sphal` linker namespaces; fails closed on OOM or ambiguity).
const void* resolve_open_dso_fbase(void* target_handle) noexcept {
    if (target_handle == nullptr) {
        return nullptr;
    }
    try {
        struct LoadedDso {
            std::string name;
            const void* seg_addr = nullptr;
        };
        std::vector<LoadedDso> loaded;
        const int rc = ::dl_iterate_phdr(
            [](struct dl_phdr_info* info, size_t /*size*/, void* data) -> int {
                auto* out = static_cast<std::vector<LoadedDso>*>(data);
                if (info == nullptr || info->dlpi_name == nullptr || info->dlpi_name[0] == '\0' ||
                    info->dlpi_phdr == nullptr) {
                    return 0;
                }
                uintptr_t min_vaddr = 0u;
                bool has_load = false;
                for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
                    if (info->dlpi_phdr[i].p_type == PT_LOAD && info->dlpi_phdr[i].p_memsz > 0) {
                        const uintptr_t vaddr = static_cast<uintptr_t>(info->dlpi_phdr[i].p_vaddr);
                        if (!has_load || vaddr < min_vaddr) {
                            min_vaddr = vaddr;
                            has_load = true;
                        }
                    }
                }
                if (!has_load) {
                    return 0;
                }
                const void* seg_addr = reinterpret_cast<const void*>(
                    static_cast<uintptr_t>(info->dlpi_addr) + min_vaddr);
                try {
                    out->push_back(LoadedDso{std::string(info->dlpi_name), seg_addr});
                } catch (...) {
                    return 1;
                }
                return 0;
            },
            &loaded);
        if (rc != 0) {
            return nullptr;
        }
        auto matches_target = [target_handle](const char* name) noexcept -> bool {
            void* probe = ::dlopen(name, RTLD_LAZY | RTLD_NOLOAD);
            if (probe == nullptr) {
                return false;
            }
            const bool match = (probe == target_handle);
            (void)::dlclose(probe);
            return match;
        };
        // Pass 1: exact `dlpi_name` lookup (unambiguous across directories).
        for (const auto& entry : loaded) {
            if (matches_target(entry.name.c_str())) {
                return lookup_sym_fbase(entry.seg_addr);
            }
        }
        // Pass 2: unique basename fallback for Android `sphal` linker namespaces where
        // full `/vendor/lib64/...` paths are rejected by `classloader-namespace` allowlists.
        auto dso_basename = [](const std::string& path) noexcept -> const char* {
            const size_t slash = path.find_last_of('/');
            return (slash == std::string::npos) ? path.c_str() : (path.c_str() + slash + 1u);
        };
        for (size_t i = 0; i < loaded.size(); ++i) {
            const char* base = dso_basename(loaded[i].name);
            if (base[0] == '\0' || base == loaded[i].name.c_str()) {
                continue;
            }
            bool unique = true;
            for (size_t j = 0; j < loaded.size(); ++j) {
                if (i != j && std::strcmp(base, dso_basename(loaded[j].name)) == 0) {
                    unique = false;
                    break;
                }
            }
            if (unique && matches_target(base)) {
                return lookup_sym_fbase(loaded[i].seg_addr);
            }
        }
    } catch (...) {
        return nullptr;
    }
    return nullptr;
}

voice_litert::MtkNeuronCaps probe_mtk_npu_caps(
    const std::string& runtime_dir,
    bool               probe_l1_symbols
) {
    const std::string dispatch_path =
        voice_qnn::join_path_simple(runtime_dir, voice_litert::kMtkDispatchLib);
    if (!voice_qnn::file_readable_regular(dispatch_path)) {
        return voice_litert::MtkNeuronCaps{};
    }
    int flags = RTLD_LAZY | RTLD_LOCAL;
#ifdef RTLD_NODELETE
    flags |= RTLD_NODELETE;
#endif
    return voice_litert::probe_mtk_neuron_adapter_caps(
        probe_l1_symbols,
        [flags](const char* adapter) noexcept -> void* {
            return ::dlopen(adapter, flags);
        },
        [](void* h) noexcept -> const void* {
            return resolve_open_dso_fbase(h);
        },
        [](void* h, const char* sym) noexcept -> void* {
            return ::dlsym(h, sym);
        },
        [](const void* sym) noexcept -> const void* {
            return lookup_sym_fbase(sym);
        },
        [](void* h) noexcept {
            (void)::dlclose(h);
        });
}

bool check_google_tensor_npu_ready(const std::string& runtime_dir) {
    const std::string dispatch_path =
        voice_qnn::join_path_simple(runtime_dir, voice_litert::kGoogleTensorDispatchLib);
    if (!voice_qnn::file_readable_regular(dispatch_path)) {
        return false;
    }
    for (const char* cand : voice_litert::kGoogleTensorLibCandidates) {
        if (try_dlopen_symbol(cand)) {
            return true;
        }
    }
    return false;
}

voice_litert::NpuVendor detect_active_npu_vendor(
    const std::string&          runtime_dir,
    voice_litert::MtkNeuronCaps* out_mtk_caps = nullptr
) {
    if (out_mtk_caps != nullptr) {
        *out_mtk_caps = voice_litert::MtkNeuronCaps{};
    }
    const voice_litert::MtkNeuronCaps mtk_caps =
        probe_mtk_npu_caps(runtime_dir, out_mtk_caps != nullptr);
    if (mtk_caps.ready) {
        if (out_mtk_caps != nullptr) {
            *out_mtk_caps = mtk_caps;
        }
        return voice_litert::NpuVendor::MediaTek;
    }
    if (check_google_tensor_npu_ready(runtime_dir)) {
        return voice_litert::NpuVendor::GoogleTensor;
    }
    return voice_litert::NpuVendor::None;
}

bool check_gpu_ready(const std::string& runtime_dir) {
    const std::string gpu_accel_path =
        voice_qnn::join_path_simple(runtime_dir, "libLiteRtClGlAccelerator.so");
    return voice_qnn::file_readable_regular(gpu_accel_path);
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

#ifdef VOICE_LITERT_SDK_VERSION
constexpr const char* kCompiledLiteRtSdkVersion = VOICE_LITERT_SDK_VERSION;
#else
constexpr const char* kCompiledLiteRtSdkVersion = nullptr;
#endif

std::string query_litert_runtime_version(const std::string& lib_litert_path) {
    using GetVersionFn = const char* (*)();
    void* handle = ::dlopen(lib_litert_path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
    void* sym = handle ? ::dlsym(handle, "LiteRtGetVersion") : ::dlsym(RTLD_DEFAULT, "LiteRtGetVersion");
    if (handle != nullptr) ::dlclose(handle);
    std::string runtime_ver;
    if (sym != nullptr) {
        const char* raw = reinterpret_cast<GetVersionFn>(sym)();
        if (raw != nullptr && raw[0] != '\0') runtime_ver = raw;
    }
    return voice_litert::select_litert_compat_version(runtime_ver, kCompiledLiteRtSdkVersion);
}

std::string compute_litert_cache_key_tag(const std::string& lib_litert_path, const std::string& runtime_ver) {
    struct stat st {};
    if (::stat(lib_litert_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return {};
    static std::mutex fp_mu;
    static std::string cached_path, cached_fp16;
    static dev_t c_dev = 0; static ino_t c_ino = 0; static off_t c_size = 0;
    static int64_t c_sec = 0, c_nsec = 0;
    std::string fp16;
    {
        std::lock_guard<std::mutex> lock(fp_mu);
        const int64_t m_sec = static_cast<int64_t>(st.st_mtim.tv_sec), m_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
        if (cached_path == lib_litert_path && c_dev == st.st_dev && c_ino == st.st_ino &&
            c_size == st.st_size && c_sec == m_sec && c_nsec == m_nsec && !cached_fp16.empty()) {
            fp16 = cached_fp16;
        } else if (const std::string hex = voice_qnn::sha256_file_hex(lib_litert_path); hex.size() >= 16u) {
            fp16 = cached_fp16 = hex.substr(0, 16u);
            cached_path = lib_litert_path; c_dev = st.st_dev; c_ino = st.st_ino;
            c_size = st.st_size; c_sec = m_sec; c_nsec = m_nsec;
        }
    }
    if (fp16.empty()) return {};
    const std::string ver_tag = runtime_ver.empty() ? std::string() : voice_litert::sanitize_version_tag(runtime_ver);
    return ver_tag.empty() ? ("lib_" + fp16) : (ver_tag + "_" + fp16.substr(0, 12u));
}

using RegisterTensorBufferFn = LiteRtStatus (*)(LiteRtCompiledModel, LiteRtTensorBuffer);
using UnregisterTensorBufferFn = LiteRtStatus (*)(LiteRtCompiledModel, LiteRtTensorBuffer);

struct TensorBufferRegApi {
    RegisterTensorBufferFn   register_fn = nullptr;
    UnregisterTensorBufferFn unregister_fn = nullptr;
    bool available() const noexcept {
        return register_fn != nullptr && unregister_fn != nullptr;
    }
};

// Resolve paired optional NPU tensor-buffer pre-registration symbols strictly from the
// exact `libLiteRt.so` DSO backing the strongly bound `LiteRtDestroyCompiledModel` symbol
// (verified via `dladdr().dli_fbase`, zero `RTLD_DEFAULT` fallback). Missing either symbol
// or any DSO mismatch gracefully skips pre-registration.
TensorBufferRegApi resolve_tensor_buffer_reg_api() noexcept {
    Dl_info anchor_info{};
    if (::dladdr(reinterpret_cast<const void*>(&LiteRtDestroyCompiledModel), &anchor_info) == 0 ||
        anchor_info.dli_fname == nullptr || anchor_info.dli_fbase == nullptr) {
        return TensorBufferRegApi{};
    }
    const auto resolved = voice_litert::resolve_paired_symbols_same_dso(
        anchor_info.dli_fname,
        anchor_info.dli_fbase,
        "LiteRtCompiledModelRegisterTensorBuffer",
        "LiteRtCompiledModelUnregisterTensorBuffer",
        [](const char* fname) noexcept -> void* {
            return ::dlopen(fname, RTLD_NOW | RTLD_NOLOAD);
        },
        [](void* dso, const char* name) noexcept -> void* {
            return ::dlsym(dso, name);
        },
        [](const void* sym) noexcept -> const void* {
            return lookup_sym_fbase(sym);
        },
        [](void* dso) noexcept {
            (void)::dlclose(dso);
        });
    if (!resolved.available()) {
        return TensorBufferRegApi{};
    }
    return TensorBufferRegApi{
        reinterpret_cast<RegisterTensorBufferFn>(resolved.register_sym),
        reinterpret_cast<UnregisterTensorBufferFn>(resolved.unregister_sym),
    };
}

struct LiteRtHandle {
    std::mutex mutex;
    std::string last_error;
    std::string target_tag;
    std::string subgraph_id;
    const char* delegate_name = "cpu";
    voice_litert::LiteRtPerfStat perf_stat{};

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
    std::vector<size_t> in_packed_bytes;
    std::vector<size_t> out_packed_bytes;
    std::vector<voice_litert::SparseInputState> in_sparse;
    std::vector<void*> out_mapped;
    TensorBufferRegApi reg_api;
    std::vector<voice_litert::BufferRegState> in_reg_states;
    std::vector<voice_litert::BufferRegState> out_reg_states;

    void destroy_compile_state() noexcept {
        // Single teardown path shared by cold-cache reload (empty I/O buffer vectors) and
        // `~LiteRtHandle()`: unregisters paired pre-registrations, destroys non-deferred
        // buffers, destroys `compiled`, destroys any failed-unregister buffers strictly
        // after `LiteRtDestroyCompiledModel`, then destroys `model` and `env`.
        voice_litert::teardown_compiled_and_tensor_buffers(
            compiled != nullptr,
            reg_api.unregister_fn != nullptr,
            in_buffers,
            in_reg_states,
            out_buffers,
            out_reg_states,
            [&](LiteRtTensorBuffer b) noexcept {
                return reg_api.unregister_fn(compiled, b) == kLiteRtStatusOk;
            },
            [](LiteRtTensorBuffer b) noexcept {
                LiteRtDestroyTensorBuffer(b);
            },
            [&]() noexcept {
                if (compiled != nullptr) {
                    LiteRtDestroyCompiledModel(compiled);
                    compiled = nullptr;
                }
            },
            [&]() noexcept {
                if (model != nullptr) {
                    LiteRtDestroyModel(model);
                    model = nullptr;
                }
            },
            [&]() noexcept {
                if (env != nullptr) {
                    LiteRtDestroyEnvironment(env);
                    env = nullptr;
                }
            });
    }

    ~LiteRtHandle() {
        destroy_compile_state();
    }

    int32_t fail(int32_t code, const std::string& msg) {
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

std::string collect_delegation_metrics(LiteRtCompiledModel compiled) {
    LiteRtDelegationMetricsConst metrics = nullptr;
    if (LiteRtCompiledModelGetDelegationMetrics(compiled, &metrics) != kLiteRtStatusOk ||
        metrics == nullptr) {
        return "delegation_metrics=unavailable";
    }
    int total_nodes = 0;
    if (LiteRtGetDelegationMetricsTotalNodeCount(metrics, &total_nodes) != kLiteRtStatusOk) {
        return "delegation_metrics=unavailable";
    }
    LiteRtParamIndex num_accels = 0;
    std::vector<std::pair<std::string, int>> per_accel;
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
            }
        }
    }
    return voice_litert::format_delegation_summary(total_nodes, per_accel);
}

bool reflect_tensor_desc(
    const char* name,
    LiteRtTensor tensor,
    voice_litert::TensorDesc* out_desc,
    LiteRtRankedTensorType* out_rtype,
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
    if (out_rtype != nullptr) {
        *out_rtype = rtype;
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
    const LiteRtRankedTensorType& rtype,
    LiteRtTensorBufferRequirements reqs,
    LiteRtTensorBuffer* out_buf,
    std::string* err_out
) {
    const LiteRtStatus st =
        LiteRtCreateManagedTensorBufferFromRequirements(env, &rtype, reqs, out_buf);
    if (st != kLiteRtStatusOk || *out_buf == nullptr) {
        if (err_out) *err_out = litert_err("LiteRtCreateManagedTensorBufferFromRequirements", st);
        return false;
    }
    return true;
}

void free_opaque_payload(void* p) {
    std::free(p);
}

LiteRtEnvOption make_str_option(LiteRtEnvOptionTag tag, const char* value) {
    LiteRtEnvOption opt{};
    opt.tag = tag;
    opt.value.type = kLiteRtAnyTypeString;
    opt.value.str_value = value;
    return opt;
}

LiteRtEnvOption make_int_option(LiteRtEnvOptionTag tag, int64_t value) {
    LiteRtEnvOption opt{};
    opt.tag = tag;
    opt.value.type = kLiteRtAnyTypeInt;
    opt.value.int_value = value;
    return opt;
}

struct CompileContext {
    std::string dispatch_dir;
    std::string compiler_dir;
    std::string runtime_dir;
    std::string cache_dir;
    std::string cache_key_tag;
    std::string subgraph_id;
    const char* mediatek_compile_toml = nullptr;
    voice_litert::VerifiedCompileCacheDir verified_cache;
    voice_litert::TargetKind kind = voice_litert::TargetKind::Unsupported;
};

struct SignatureReflection {
    std::vector<LiteRtRankedTensorType> in_rtypes;
    std::vector<LiteRtRankedTensorType> out_rtypes;
};

void reclaim_allocator_pages() noexcept {
#if defined(__ANDROID__)
#if defined(M_PURGE_ALL)
    if (::mallopt(M_PURGE_ALL, 0) != 0) {
        return;
    }
#endif
#if defined(M_PURGE)
    (void)::mallopt(M_PURGE, 0);
#endif
#endif
}

int32_t create_env_model_and_compile(
    LiteRtHandle*         h,
    const CompileContext& ctx,
    SignatureReflection*  out_sig,
    bool*                 out_cache_mutated
) {
    if (out_cache_mutated != nullptr) {
        *out_cache_mutated = false;
    }

    std::vector<LiteRtEnvOption> env_opts;
    env_opts.push_back(
        make_str_option(kLiteRtEnvOptionTagDispatchLibraryDir, ctx.dispatch_dir.c_str()));
    env_opts.push_back(
        make_str_option(kLiteRtEnvOptionTagCompilerPluginLibraryDir, ctx.compiler_dir.c_str()));
    env_opts.push_back(
        make_str_option(kLiteRtEnvOptionTagRuntimeLibraryDir, ctx.runtime_dir.c_str()));
    const uint32_t auto_reg_mask = voice_litert::auto_register_accelerators_mask(
        ctx.kind,
        static_cast<uint32_t>(kLiteRtHwAcceleratorNpu),
        static_cast<uint32_t>(kLiteRtHwAcceleratorGpu),
        static_cast<uint32_t>(kLiteRtHwAcceleratorCpu));
    env_opts.push_back(make_int_option(
        kLiteRtEnvOptionTagAutoRegisterAccelerators,
        static_cast<int64_t>(auto_reg_mask)));
    bool use_cache = false;
    if (!voice_litert::prepare_verified_compile_cache_use(
            ctx.cache_dir,
            ctx.cache_key_tag,
            ctx.subgraph_id,
            ctx.verified_cache,
            &use_cache)) {
        return h->fail(
            VOICE_ACCEL_ERR_IO,
            "open_v3: compile cache directory identity changed before environment creation");
    }
    if (use_cache) {
        env_opts.push_back(make_str_option(
            kLiteRtEnvOptionTagCompilerCacheDir, ctx.verified_cache.path.c_str()));
    }

    LiteRtStatus st = LiteRtCreateEnvironment(
        static_cast<int>(env_opts.size()), env_opts.data(), &h->env);
    if (st != kLiteRtStatusOk || h->env == nullptr) {
        return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtCreateEnvironment", st));
    }

    // Load `.tflite` model directly from the verified read-only file mapping (zero TOCTOU).
    st = LiteRtCreateModelFromBuffer(
        h->env, h->model_map.data(), h->model_map.size(), &h->model);
    if (st != kLiteRtStatusOk || h->model == nullptr) {
        return h->fail(VOICE_ACCEL_ERR_IO, litert_err("LiteRtCreateModelFromBuffer", st));
    }

    // Reflect signature 0 inputs & outputs into pure value copies prior to compilation.
    if (out_sig != nullptr) {
        LiteRtParamIndex num_sigs = 0;
        st = LiteRtGetNumModelSignatures(h->model, &num_sigs);
        if (st != kLiteRtStatusOk || num_sigs == 0) {
            return h->fail(VOICE_ACCEL_ERR_UNSUP, "open_v3: model has zero signatures");
        }
        LiteRtSignature sig = nullptr;
        st = LiteRtGetModelSignature(h->model, 0, &sig);
        if (st != kLiteRtStatusOk || sig == nullptr) {
            return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtGetModelSignature", st));
        }

        LiteRtParamIndex n_in = 0, n_out = 0;
        if (LiteRtGetNumSignatureInputs(sig, &n_in) != kLiteRtStatusOk ||
            LiteRtGetNumSignatureOutputs(sig, &n_out) != kLiteRtStatusOk) {
            return h->fail(
                VOICE_ACCEL_ERR_RUNTIME, "open_v3: failed to query signature I/O counts");
        }

        out_sig->in_rtypes.assign(n_in, LiteRtRankedTensorType{});
        out_sig->out_rtypes.assign(n_out, LiteRtRankedTensorType{});
        std::vector<voice_litert::TensorDesc> in_descs(n_in);
        std::vector<voice_litert::TensorDesc> out_descs(n_out);
        std::string err;

        for (LiteRtParamIndex i = 0; i < n_in; ++i) {
            const char* name = nullptr;
            LiteRtTensor tensor = nullptr;
            if (LiteRtGetSignatureInputName(sig, i, &name) != kLiteRtStatusOk ||
                LiteRtGetSignatureInputTensorByIndex(sig, i, &tensor) != kLiteRtStatusOk ||
                !reflect_tensor_desc(name, tensor, &in_descs[i], &out_sig->in_rtypes[i], &err)) {
                return h->fail(
                    VOICE_ACCEL_ERR_UNSUP,
                    err.empty() ? "open_v3: failed to reflect input tensor" : err);
            }
        }
        for (LiteRtParamIndex i = 0; i < n_out; ++i) {
            const char* name = nullptr;
            LiteRtTensor tensor = nullptr;
            if (LiteRtGetSignatureOutputName(sig, i, &name) != kLiteRtStatusOk ||
                LiteRtGetSignatureOutputTensorByIndex(sig, i, &tensor) != kLiteRtStatusOk ||
                !reflect_tensor_desc(name, tensor, &out_descs[i], &out_sig->out_rtypes[i], &err)) {
                return h->fail(
                    VOICE_ACCEL_ERR_UNSUP,
                    err.empty() ? "open_v3: failed to reflect output tensor" : err);
            }
        }

        if (!voice_litert::build_stateless_plan(
                in_descs, out_descs, voice_litert::kMaxBatch, &h->plan, &err)) {
            return h->fail(VOICE_ACCEL_ERR_UNSUP, "open_v3: " + err);
        }
    }

    // Compile model with explicit hardware accelerator (no silent multi-target downgrade),
    // serialized process-wide per LiteRT 2.5.0 thread-safety contract.
    LiteRtOptions raw_opts = nullptr;
    st = LiteRtCreateOptions(&raw_opts);
    if (st != kLiteRtStatusOk || raw_opts == nullptr) {
        return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtCreateOptions", st));
    }
    UniqueLiteRtOptions opts(raw_opts);

    LiteRtHwAcceleratorSet accel_set = kLiteRtHwAcceleratorCpu;
    if (ctx.kind == voice_litert::TargetKind::Npu) {
        accel_set = kLiteRtHwAcceleratorNpu;
    } else if (ctx.kind == voice_litert::TargetKind::Gpu) {
        accel_set = kLiteRtHwAcceleratorGpu;
    }
    st = LiteRtSetOptionsHardwareAccelerators(opts.get(), accel_set);
    if (st != kLiteRtStatusOk) {
        return h->fail(
            VOICE_ACCEL_ERR_RUNTIME,
            litert_err("LiteRtSetOptionsHardwareAccelerators", st));
    }

    if (ctx.mediatek_compile_toml != nullptr) {
        const size_t len = std::strlen(ctx.mediatek_compile_toml) + 1u;
        void* payload = std::malloc(len);
        if (payload == nullptr) {
            return h->fail(
                VOICE_ACCEL_ERR_RUNTIME,
                "open_v3: failed to allocate MediaTek opaque options payload");
        }
        std::memcpy(payload, ctx.mediatek_compile_toml, len);
        LiteRtOpaqueOptions opaque = nullptr;
        st = LiteRtCreateOpaqueOptions(
            voice_litert::kMediatekOpaqueOptionsId, payload, &free_opaque_payload, &opaque);
        if (st != kLiteRtStatusOk || opaque == nullptr) {
            std::free(payload);
            return h->fail(
                VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtCreateOpaqueOptions", st));
        }
        st = LiteRtAddOpaqueOptions(opts.get(), opaque);
        if (st != kLiteRtStatusOk) {
            LiteRtDestroyOpaqueOptions(opaque);
            return h->fail(
                VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtAddOpaqueOptions", st));
        }
    }

    int32_t rc = VOICE_ACCEL_OK;
    {
        std::lock_guard<std::mutex> compile_lock(g_compile_mutex);
        rc = voice_litert::run_locked_compile_with_cache_guard(
            use_cache,
            ctx.kind == voice_litert::TargetKind::Npu ||
                ctx.kind == voice_litert::TargetKind::Gpu,
            [&]() {
                return voice_litert::verify_litert_compile_cache_dir_identity(
                    ctx.cache_dir,
                    ctx.cache_key_tag,
                    ctx.subgraph_id,
                    ctx.verified_cache);
            },
            [&](voice_litert::CompileCacheSnapshot* out) {
                return voice_litert::snapshot_compile_cache_dir_fd(
                    ctx.verified_cache.leaf_fd.fd, out);
            },
            [&]() -> int32_t {
                st = LiteRtCreateCompiledModel(h->env, h->model, opts.get(), &h->compiled);
                if (st != kLiteRtStatusOk || h->compiled == nullptr) {
                    return h->fail(
                        VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtCreateCompiledModel", st));
                }

                // Strict anti-silent-CPU-fallback gate for NPU and GPU targets.
                if (ctx.kind == voice_litert::TargetKind::Npu ||
                    ctx.kind == voice_litert::TargetKind::Gpu) {
                    bool non_cpu_full = false;
                    st = LiteRtCompiledModelIsNonCpuFullyAccelerated(h->compiled, &non_cpu_full);
                    const std::string metrics_str = collect_delegation_metrics(h->compiled);
                    if (st != kLiteRtStatusOk) {
                        return h->fail(
                            VOICE_ACCEL_ERR_RUNTIME,
                            litert_err("LiteRtCompiledModelIsNonCpuFullyAccelerated", st) +
                                " (" + metrics_str + ")");
                    }
                    if (!non_cpu_full) {
                        return h->fail(
                            VOICE_ACCEL_ERR_UNSUP,
                            "open_v3: refusing silent CPU fallback for target '" + h->target_tag +
                                "' (" + metrics_str + ")");
                    }
                }
                return VOICE_ACCEL_OK;
            },
            [&]() -> int32_t {
                return h->fail(
                    VOICE_ACCEL_ERR_IO,
                    "open_v3: compile cache directory replaced during compilation");
            },
            out_cache_mutated);
    }
    return rc;
}

}  // namespace

extern "C" {

VOICE_EXPORT int32_t voice_accel_probe_v3(
    const char*     runtime_dir,
    const char*     requested_target_tag,
    VoiceAccelInfo* out_info
) {
    try {
        if (out_info == nullptr) {
            set_global_error("probe_v3: out_info is NULL");
            return VOICE_ACCEL_ERR_INVALID;
        }
        std::memset(out_info, 0, sizeof(*out_info));
        if (runtime_dir == nullptr || runtime_dir[0] == '\0') {
            set_global_error("probe_v3: runtime_dir is NULL or empty");
            return VOICE_ACCEL_ERR_INVALID;
        }

        const std::string rdir(runtime_dir);
        const std::string lib_litert = voice_qnn::join_path_simple(rdir, "libLiteRt.so");
        if (!voice_qnn::file_readable_regular(lib_litert)) {
            set_global_error("probe_v3: libLiteRt.so not readable in runtime_dir");
            return VOICE_ACCEL_ERR_IO;
        }

        const auto kind = voice_litert::classify_litert_target_tag(requested_target_tag);
        if (kind == voice_litert::TargetKind::Unsupported) {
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
                set_global_error("probe_v3: litert:cpu forbidden (non-Android VOICE_LITERT_ALLOW_CPU=1 required)");
                return VOICE_ACCEL_ERR_UNSUP;
            }
            chosen_tag = voice_litert::kTargetCpu;
            chosen_name = "litert-cpu-host";
        } else if (kind == voice_litert::TargetKind::Npu || kind == voice_litert::TargetKind::AutoSelfProbe) {
            const auto vendor = detect_active_npu_vendor(rdir);
            if (vendor == voice_litert::NpuVendor::MediaTek) {
                chosen_tag = voice_litert::kTargetNpu;
                chosen_name = "litert-mtk-npu";
            } else if (vendor == voice_litert::NpuVendor::GoogleTensor) {
                chosen_tag = voice_litert::kTargetNpu;
                chosen_name = "litert-tensor-npu";
            } else if (kind == voice_litert::TargetKind::Npu) {
                set_global_error("probe_v3: litert:npu dispatch runtime or vendor driver unavailable");
                return VOICE_ACCEL_ERR_UNSUP;
            }
        }

        if (chosen_tag.empty() &&
            (kind == voice_litert::TargetKind::Gpu || kind == voice_litert::TargetKind::AutoSelfProbe)) {
            if (check_gpu_ready(rdir)) {
                chosen_tag = voice_litert::kTargetGpu;
                chosen_name = "litert-gpu";
            } else if (kind == voice_litert::TargetKind::Gpu) {
                set_global_error("probe_v3: libLiteRtClGlAccelerator.so not readable in runtime_dir");
                return VOICE_ACCEL_ERR_UNSUP;
            }
        }

        if (chosen_tag.empty() && kind == voice_litert::TargetKind::AutoSelfProbe && cpu_allowed) {
            chosen_tag = voice_litert::kTargetCpu;
            chosen_name = "litert-cpu-host";
        }

        if (chosen_tag.empty()) {
            set_global_error("probe_v3: no supported LiteRT NPU or GPU accelerator available");
            return VOICE_ACCEL_ERR_UNSUP;
        }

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
        set_global_error_exception("probe_v3", e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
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
    try {
        if (out_handle == nullptr) {
            set_global_error("open_v3: out_handle is NULL");
            return VOICE_ACCEL_ERR_INVALID;
        }
        *out_handle = nullptr;

        if (runtime_dir == nullptr || runtime_dir[0] == '\0' ||
            cache_dir == nullptr || cache_dir[0] == '\0' ||
            model_fp == nullptr || subgraph_id == nullptr || subgraph_id[0] == '\0' ||
            config == nullptr) {
            set_global_error("open_v3: NULL or empty required argument");
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (config->abi_version != VOICE_ACCEL_ABI_VERSION) {
            set_global_error("open_v3: config.abi_version mismatch (expected 3)");
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (config->flags != 0u || config->reserved != 0u) {
            set_global_error("open_v3: config.flags and config.reserved must be 0");
            return VOICE_ACCEL_ERR_INVALID;
        }
        std::string cfg_err;
        if (!voice_litert::validate_perf_hint(config->initial_perf_hint, &cfg_err)) {
            set_global_error("open_v3: " + cfg_err);
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (!is_nul_terminated_nonempty(config->target_tag, sizeof(config->target_tag))) {
            set_global_error("open_v3: config.target_tag must be non-empty NUL-terminated ASCII");
            return VOICE_ACCEL_ERR_INVALID;
        }

        const std::string sg(subgraph_id);
        if (!voice_litert::is_safe_subgraph_id(sg)) {
            set_global_error("open_v3: unsafe subgraph_id");
            return VOICE_ACCEL_ERR_INVALID;
        }

        const auto kind = voice_litert::classify_litert_target_tag(config->target_tag);
        if (kind == voice_litert::TargetKind::AutoSelfProbe ||
            kind == voice_litert::TargetKind::Unsupported) {
            set_global_error(std::string("open_v3: invalid/unsupported target_tag '") +
                             config->target_tag + "'");
            return VOICE_ACCEL_ERR_UNSUP;
        }
        if (kind == voice_litert::TargetKind::Cpu &&
            !voice_litert::is_litert_cpu_allowed(kIsAndroid, std::getenv("VOICE_LITERT_ALLOW_CPU"))) {
            set_global_error("open_v3: litert:cpu forbidden (non-Android VOICE_LITERT_ALLOW_CPU=1 required)");
            return VOICE_ACCEL_ERR_UNSUP;
        }

        const std::string rdir(runtime_dir);
        const std::string cdir(cache_dir);
        const std::string tflite_fname = sg + ".tflite";

        auto h = std::make_unique<LiteRtHandle>();
        h->target_tag = config->target_tag;
        h->subgraph_id = sg;

        const std::string lib_litert_path = voice_qnn::join_path_simple(rdir, "libLiteRt.so");
        const std::string runtime_ver = query_litert_runtime_version(lib_litert_path);
        const std::string cache_key_tag = compute_litert_cache_key_tag(lib_litert_path, runtime_ver);

        // 1. Verify manifest AND mmap `.tflite` read-only via O_NOFOLLOW (no TOCTOU reopen,
        //    no anonymous heap copy).
        std::string err;
        if (!voice_litert::verify_litert_bundle_manifest(
                cdir, model_fp, config->target_tag, sg, tflite_fname, &err, &h->model_map,
                (1024u * 1024u * 1024u), runtime_ver)) {
            set_global_error("open_v3: " + err);
            return VOICE_ACCEL_ERR_IO;
        }

        // 2. Create LiteRT environment. Compiler cache dir MUST live outside any Android
        //    closed generation dir (`.../accel/<backend>/gen_<16hex>`) or bundle dir.
        //    When multiple vendor dispatch/compiler plugins (or subdirectories/directory
        //    symlinks) coexist in `runtime_dir`, isolate the active vendor into
        //    `<app_cache_dir>/litert_vendor_dispatch/<ver>_<vendor>_<rdir_hash16>` via exact
        //    symlinks so LiteRT 2.5.0 cannot lock onto the wrong vendor singleton.
        voice_litert::NpuVendor active_vendor = voice_litert::NpuVendor::None;
        voice_litert::MtkNeuronCaps mtk_caps{};
        std::string dispatch_dir = rdir;
        std::string compiler_dir = rdir;
        if (kind == voice_litert::TargetKind::Npu) {
            active_vendor = detect_active_npu_vendor(rdir, &mtk_caps);
            if (active_vendor == voice_litert::NpuVendor::None) {
                return h->fail(
                    VOICE_ACCEL_ERR_UNSUP,
                    "open_v3: litert:npu dispatch runtime or vendor driver unavailable");
            }

            std::string real_rdir;
            if (!voice_litert::canonicalize_dir_path(rdir, &real_rdir, &err)) {
                return h->fail(VOICE_ACCEL_ERR_IO, "open_v3: " + err);
            }

            bool has_vendor_conflict = false;
            std::string conflict_err;
            if (!voice_litert::inspect_runtime_dir_vendor_conflict(
                    real_rdir, active_vendor, &has_vendor_conflict, &conflict_err)) {
                return h->fail(VOICE_ACCEL_ERR_IO, "open_v3: " + conflict_err);
            }
            if (has_vendor_conflict) {
                const std::string staging_dir = voice_litert::resolve_litert_vendor_dispatch_dir(
                    cdir, cache_key_tag, active_vendor, real_rdir);
                if (staging_dir.empty()) {
                    return h->fail(
                        VOICE_ACCEL_ERR_IO,
                        "open_v3: cannot isolate conflicting LiteRT vendor dispatch libraries "
                        "(cache_dir is not an Android accel/<backend>/gen_<16hex> dir, invalid "
                        "cache key, or invalid canonical runtime_dir)");
                }
                {
                    std::lock_guard<std::mutex> dispatch_lock(g_vendor_dispatch_mutex);
                    if (!voice_litert::reconcile_vendor_library_dir(
                            real_rdir, staging_dir, active_vendor, &err)) {
                        return h->fail(VOICE_ACCEL_ERR_IO, "open_v3: " + err);
                    }
                }
                dispatch_dir = staging_dir;
                compiler_dir = staging_dir;
            }
        }

        const char* mtk_compile_toml = voice_litert::mediatek_compile_options_toml(
            kind,
            active_vendor == voice_litert::NpuVendor::MediaTek,
            mtk_caps.has_l1_cache_api);

        CompileContext compile_ctx;
        compile_ctx.dispatch_dir = std::move(dispatch_dir);
        compile_ctx.compiler_dir = std::move(compiler_dir);
        compile_ctx.runtime_dir = rdir;
        compile_ctx.cache_dir = cdir;
        compile_ctx.cache_key_tag =
            voice_litert::make_compile_cache_key_tag(cache_key_tag, mtk_compile_toml);
        compile_ctx.subgraph_id = sg;
        compile_ctx.mediatek_compile_toml = mtk_compile_toml;
        compile_ctx.kind = kind;
        (void)voice_litert::ensure_litert_compile_cache_dir(
            compile_ctx.cache_dir,
            compile_ctx.cache_key_tag,
            compile_ctx.subgraph_id,
            &compile_ctx.verified_cache);

        // 3-6. Create environment & model, reflect signature 0 into pure value copies, compile
        //      under `g_compile_mutex`, and enforce non-CPU full acceleration. On a cold JIT
        //      compile that persists new/updated cache artifact(s), tear down compile-time arena
        //      state, release allocator pages, and reload ONCE against the warm disk cache.
        SignatureReflection sig_refl;
        bool cache_mutated = false;
        const int32_t rc = voice_litert::run_compile_with_single_cold_cache_reload(
            [&](bool is_reload) {
                return create_env_model_and_compile(
                    h.get(),
                    compile_ctx,
                    is_reload ? nullptr : &sig_refl,
                    is_reload ? nullptr : &cache_mutated);
            },
            [&]() { return cache_mutated; },
            [&]() {
                h->destroy_compile_state();
                h->model_map.advise_dontneed();
                reclaim_allocator_pages();
            });
        if (rc != VOICE_ACCEL_OK) {
            return rc;
        }

        // 7. Allocate managed I/O tensor buffers matching compiled model requirements using the
        //    value-copied ranked tensor types captured prior to compilation, cache their packed
        //    byte capacities, determine sparse-input eligibility, and pre-register with the NPU.
        const size_t n_in = sig_refl.in_rtypes.size();
        const size_t n_out = sig_refl.out_rtypes.size();
        LiteRtStatus st = kLiteRtStatusOk;
        h->in_buffers.resize(n_in, nullptr);
        h->in_packed_bytes.resize(n_in, 0u);
        h->in_sparse.resize(n_in);
        for (size_t i = 0; i < n_in; ++i) {
            LiteRtTensorBufferRequirements reqs = nullptr;
            st = LiteRtGetCompiledModelInputBufferRequirements(
                h->compiled, 0, static_cast<LiteRtParamIndex>(i), &reqs);
            if (st != kLiteRtStatusOk || reqs == nullptr ||
                !create_io_buffer(h->env, sig_refl.in_rtypes[i], reqs, &h->in_buffers[i], &err)) {
                return h->fail(
                    VOICE_ACCEL_ERR_RUNTIME,
                    err.empty() ? litert_err("LiteRtGetCompiledModelInputBufferRequirements", st) : err);
            }
            size_t packed_bytes = 0u;
            st = LiteRtGetTensorBufferPackedSize(h->in_buffers[i], &packed_bytes);
            const size_t total_elems = h->plan.inputs[i].numel;
            if (st != kLiteRtStatusOk ||
                total_elems > (std::numeric_limits<size_t>::max() / sizeof(float)) ||
                packed_bytes < total_elems * sizeof(float)) {
                return h->fail(
                    VOICE_ACCEL_ERR_RUNTIME,
                    "open_v3: input buffer size insufficient for '" + h->plan.inputs[i].name + "'");
            }
            const size_t total_bytes = total_elems * sizeof(float);
            h->in_packed_bytes[i] = packed_bytes;

            size_t hw_bytes = 0u;
            LiteRtTensorBufferType buf_type = kLiteRtTensorBufferTypeUnknown;
            int num_strides = -1;
            const uint32_t* strides = nullptr;
            if (LiteRtGetTensorBufferSize(h->in_buffers[i], &hw_bytes) == kLiteRtStatusOk &&
                LiteRtGetTensorBufferType(h->in_buffers[i], &buf_type) == kLiteRtStatusOk &&
                LiteRtGetTensorBufferRequirementsStrides(reqs, &num_strides, &strides) == kLiteRtStatusOk) {
                h->in_sparse[i].eligible = voice_litert::is_sparse_input_buffer_eligible(
                    total_bytes,
                    packed_bytes,
                    hw_bytes,
                    num_strides,
                    static_cast<uint32_t>(buf_type),
                    static_cast<uint32_t>(kLiteRtTensorBufferTypeHostMemory),
                    static_cast<uint32_t>(kLiteRtTensorBufferTypeAhwb));
            }
        }
        h->out_buffers.resize(n_out, nullptr);
        h->out_packed_bytes.resize(n_out, 0u);
        for (size_t i = 0; i < n_out; ++i) {
            LiteRtTensorBufferRequirements reqs = nullptr;
            st = LiteRtGetCompiledModelOutputBufferRequirements(
                h->compiled, 0, static_cast<LiteRtParamIndex>(i), &reqs);
            if (st != kLiteRtStatusOk || reqs == nullptr ||
                !create_io_buffer(h->env, sig_refl.out_rtypes[i], reqs, &h->out_buffers[i], &err)) {
                return h->fail(
                    VOICE_ACCEL_ERR_RUNTIME,
                    err.empty() ? litert_err("LiteRtGetCompiledModelOutputBufferRequirements", st) : err);
            }
            size_t packed_bytes = 0u;
            st = LiteRtGetTensorBufferPackedSize(h->out_buffers[i], &packed_bytes);
            const size_t total_elems = h->plan.outputs[i].numel;
            if (st != kLiteRtStatusOk ||
                total_elems > (std::numeric_limits<size_t>::max() / sizeof(float)) ||
                packed_bytes < total_elems * sizeof(float)) {
                return h->fail(
                    VOICE_ACCEL_ERR_RUNTIME,
                    "open_v3: output buffer size insufficient for '" + h->plan.outputs[i].name + "'");
            }
            h->out_packed_bytes[i] = packed_bytes;
        }

        h->reg_api = resolve_tensor_buffer_reg_api();
        (void)voice_litert::register_tensor_buffers_paired(
            h->reg_api.available(),
            h->in_buffers,
            h->in_reg_states,
            h->out_buffers,
            h->out_reg_states,
            [&](LiteRtTensorBuffer b) noexcept {
                return h->reg_api.register_fn(h->compiled, b) == kLiteRtStatusOk;
            },
            [&](LiteRtTensorBuffer b) noexcept {
                return h->reg_api.unregister_fn(h->compiled, b) == kLiteRtStatusOk;
            });

        h->in_slot_map.resize(n_in, 0u);
        h->out_slot_map.resize(n_out, 0u);
        h->in_copy_elems.resize(n_in, 0u);
        h->out_copy_elems.resize(n_out, 0u);
        h->out_mapped.resize(n_out, nullptr);
        h->delegate_name = voice_litert::delegate_name_for_target(kind);

        // Compilation, non-CPU acceleration checks, and I/O requirement reflection are complete.
        // Drop clean file-backed page-cache RSS immediately while keeping the mapping alive for
        // `LiteRtModel`'s lifetime; subsequent metadata reads fault pages back transparently.
        h->model_map.advise_dontneed();

        set_global_error("");
        *out_handle = h.release();
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        if (out_handle != nullptr) *out_handle = nullptr;
        set_global_error_exception("open_v3", e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
        if (out_handle != nullptr) *out_handle = nullptr;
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
            set_global_error("run_v3: handle or params is NULL");
            return VOICE_ACCEL_ERR_INVALID;
        }
        auto* h = static_cast<LiteRtHandle*>(handle);
        std::lock_guard<std::mutex> lock(h->mutex);
        const bool prof = perf_enabled();
        const auto t0 = prof ? PerfClock::now() : PerfClock::time_point{};

        std::string err;
        if (!voice_litert::validate_stateless_run_params(params, &err)) {
            return h->fail(VOICE_ACCEL_ERR_INVALID, "run_v3: " + err);
        }
        if (!voice_litert::match_stateless_call(
                h->plan, params->batch_size, inputs, n_in, outputs, n_out,
                h->in_slot_map.data(), h->out_slot_map.data(),
                h->in_copy_elems.data(), h->out_copy_elems.data(), &err)) {
            return h->fail(VOICE_ACCEL_ERR_INVALID, "run_v3: " + err);
        }

        // Validate input finiteness and synchronize into LiteRT input tensor buffers
        // (1-pass fused NEON copy+check, with auto-adaptive sparse XOR diff for large
        // persistent unstrided tensors such as autoregressive KV caches).
        for (size_t s = 0; s < h->plan.inputs.size(); ++s) {
            const auto& src = inputs[h->in_slot_map[s]];
            const size_t copy_elems = h->in_copy_elems[s];
            const size_t total_elems = h->plan.inputs[s].numel;
            const size_t total_bytes = total_elems * sizeof(float);
            if (h->in_packed_bytes[s] < total_bytes) {
                return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                               "run_v3: input buffer size insufficient for '" +
                                   h->plan.inputs[s].name + "'");
            }

            LiteRtStatus lock_st = kLiteRtStatusOk;
            LiteRtStatus unlock_st = kLiteRtStatusOk;
            bool null_mapped = false;
            const auto outcome = voice_litert::sync_input_buffer(
                h->in_sparse[s],
                src.data,
                copy_elems,
                total_elems,
                [&](void** out_mapped) -> bool {
                    lock_st = LiteRtLockTensorBuffer(
                        h->in_buffers[s], out_mapped, kLiteRtTensorBufferLockModeWrite);
                    if (lock_st != kLiteRtStatusOk) {
                        return false;
                    }
                    if (*out_mapped == nullptr) {
                        null_mapped = true;
                        (void)LiteRtUnlockTensorBuffer(h->in_buffers[s]);
                        return false;
                    }
                    return true;
                },
                [&]() -> bool {
                    unlock_st = LiteRtUnlockTensorBuffer(h->in_buffers[s]);
                    return unlock_st == kLiteRtStatusOk;
                });

            if (outcome != voice_litert::InputSyncOutcome::Ok) {
                switch (outcome) {
                    case voice_litert::InputSyncOutcome::NonFinite:
                        return h->fail(VOICE_ACCEL_ERR_INVALID,
                                       "run_v3: non-finite (NaN/Inf) value in input '" +
                                           h->plan.inputs[s].name + "'");
                    case voice_litert::InputSyncOutcome::InvalidArg:
                        return h->fail(VOICE_ACCEL_ERR_INVALID,
                                       "run_v3: invalid input buffer descriptor for '" +
                                           h->plan.inputs[s].name + "'");
                    case voice_litert::InputSyncOutcome::LockError:
                        return h->fail(
                            VOICE_ACCEL_ERR_RUNTIME,
                            null_mapped
                                ? std::string("LiteRtLockTensorBuffer(in) returned null pointer")
                                : litert_err("LiteRtLockTensorBuffer(in)", lock_st));
                    case voice_litert::InputSyncOutcome::UnlockError:
                        return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                                       litert_err("LiteRtUnlockTensorBuffer(in)", unlock_st));
                    case voice_litert::InputSyncOutcome::Ok:
                        break;
                }
            }
        }

        // Synchronous execution of signature 0.
        const auto run_t0 = prof ? PerfClock::now() : PerfClock::time_point{};
        LiteRtStatus st = LiteRtRunCompiledModel(
            h->compiled, 0,
            h->in_buffers.size(), h->in_buffers.data(),
            h->out_buffers.size(), h->out_buffers.data());
        const auto run_t1 = prof ? PerfClock::now() : PerfClock::time_point{};
        if (st != kLiteRtStatusOk) {
            for (auto& sp : h->in_sparse) {
                sp.invalidate();
            }
            return h->fail(VOICE_ACCEL_ERR_RUNTIME, litert_err("LiteRtRunCompiledModel", st));
        }

        // Zero-double-copy transactional output commit: lock all outputs (Read) and validate
        // finiteness with NEON BEFORE mutating any caller output buffer (pre-commit errors
        // leave caller buffers untouched); then copy directly from locked buffers and unlock
        // every output cleanly (post-commit unlock failures still return VOICE_ACCEL_ERR_RUNTIME).
        LiteRtStatus out_lock_st = kLiteRtStatusOk;
        LiteRtStatus out_unlock_st = kLiteRtStatusOk;
        size_t failed_out_slot = 0u;
        const auto out_outcome = voice_litert::commit_outputs_transactional(
            h->plan.outputs.size(),
            outputs,
            h->out_slot_map.data(),
            h->out_copy_elems.data(),
            h->out_packed_bytes.data(),
            h->out_mapped.data(),
            [&](size_t s, void** mapped) -> bool {
                out_lock_st = LiteRtLockTensorBuffer(
                    h->out_buffers[s], mapped, kLiteRtTensorBufferLockModeRead);
                return out_lock_st == kLiteRtStatusOk;
            },
            [&](size_t s) -> bool {
                const LiteRtStatus ust = LiteRtUnlockTensorBuffer(h->out_buffers[s]);
                if (ust != kLiteRtStatusOk && out_unlock_st == kLiteRtStatusOk) {
                    out_unlock_st = ust;
                }
                return ust == kLiteRtStatusOk;
            },
            &failed_out_slot);
        if (out_outcome != voice_litert::OutputCommitOutcome::Ok) {
            switch (out_outcome) {
                case voice_litert::OutputCommitOutcome::SizeInsufficient:
                    return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                                   "run_v3: output buffer size insufficient for '" +
                                       h->plan.outputs[failed_out_slot].name + "'");
                case voice_litert::OutputCommitOutcome::LockError:
                    return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                                   litert_err("LiteRtLockTensorBuffer(out)", out_lock_st));
                case voice_litert::OutputCommitOutcome::NullMapped:
                    return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                                   "LiteRtLockTensorBuffer(out) returned null pointer");
                case voice_litert::OutputCommitOutcome::NonFinite:
                    return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                                   "run_v3: non-finite (NaN/Inf) value in output '" +
                                       h->plan.outputs[failed_out_slot].name + "'");
                case voice_litert::OutputCommitOutcome::UnlockError:
                    return h->fail(VOICE_ACCEL_ERR_RUNTIME,
                                   litert_err("LiteRtUnlockTensorBuffer(out)", out_unlock_st));
                case voice_litert::OutputCommitOutcome::Ok:
                    break;
            }
        }

        if (prof) {
            const uint64_t total_us = perf_elapsed_us(t0, PerfClock::now());
            const uint64_t run_us = perf_elapsed_us(run_t0, run_t1);
            const uint64_t bnd_us = (total_us > run_us) ? (total_us - run_us) : 0u;
            voice_litert::record_litert_stat_step(
                h->perf_stat,
                h->subgraph_id.c_str(),
                h->delegate_name,
                run_us,
                bnd_us,
                perf_boot_ms(),
                perf_emit);
        } else {
            voice_litert::reset_litert_stat(h->perf_stat);
        }
        h->last_error.clear();
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        set_global_error_exception("run_v3", e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
        set_global_error_cstr("run_v3: unknown exception");
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_EXPORT void voice_accel_close_v3(void* handle) {
    try {
        auto* h = static_cast<LiteRtHandle*>(handle);
        if (h != nullptr) {
            std::lock_guard<std::mutex> lock(h->mutex);
            if (perf_enabled()) {
                voice_litert::flush_litert_stat(
                    h->perf_stat, h->subgraph_id.c_str(), h->delegate_name, perf_boot_ms(), perf_emit);
            } else {
                voice_litert::reset_litert_stat(h->perf_stat);
            }
        }
        delete h;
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
