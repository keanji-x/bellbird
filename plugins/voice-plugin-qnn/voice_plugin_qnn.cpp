// Native Qualcomm QNN HTP Accelerator Plugin for Bellbird Voice Engine (ABI v3).
// Implements the 6-function versioned C-ABI declared in `voice_accel_plugin.h`
// using ONNX Runtime QNN EP with strict `session.disable_cpu_ep_fallback = 1`.
//
// Per-mode execution logic lives in `src/exec_{stateless,kv,recurrent,kv_pair}.cpp`.

#include "src/plugin_internal.h"

#include <atomic>
#include <unordered_map>

namespace voice_qnn_plugin {

namespace {

thread_local char g_last_error[kLastErrorCap] = "";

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

bool ensure_parent_dir(const std::string& file_path) {
    const auto slash = file_path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return true;
    const std::string dir = file_path.substr(0, slash);
    struct stat st {};
    if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    return ::mkdir(dir.c_str(), 0755) == 0;
}

// Pin the first successfully configured `runtime_dir` once per process for FastRPC Skel lookup.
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

bool has_htp_arch_libs(const std::string& runtime_dir, uint16_t arch) {
    char stub[64];
    char skel[64];
    std::snprintf(stub, sizeof(stub), "libQnnHtpV%uStub.so", static_cast<unsigned>(arch));
    std::snprintf(skel, sizeof(skel), "libQnnHtpV%uSkel.so", static_cast<unsigned>(arch));
    return file_readable(join_path(runtime_dir, stub)) && file_readable(join_path(runtime_dir, skel));
}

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
    const char*        requested_target_tag,
    std::string*       err_out
) {
    uint16_t target_arch = 0;
    if (!parse_qnn_target_tag(requested_target_tag, &target_arch)) {
        if (err_out) {
            *err_out = "requested_target_tag must be an authoritative 'qnn:vNN' tag; refusing self-probe";
        }
        return 0;
    }
    if (!voice_qnn_is_known_hexagon_arch(target_arch)) {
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

#if defined(VOICE_XIAOMI18_V85) && VOICE_XIAOMI18_V85
// The host sets this after HAL authorization on this device. It cannot
// enable a graph or bypass normal ABI v3 probe / target validation.
std::atomic<bool> g_sm8950_tuning{false};

// Revalidate this opt-in on changes to the graph package or runtime. The
// slim .2 and full-weight control manifests bind the same five graph hashes.
// These pins only select a performance hint, after normal bundle verification.
bool matches_xiaomi18_profile(const std::string& rdir, const std::string& cdir) {
    if (!g_sm8950_tuning.load(std::memory_order_acquire)) return false;
    const auto manifest = voice_qnn::sha256_file_hex_cached(join_path(cdir, "accel_bundle_manifest.json"));
    if (manifest != "646fe657fe264e692e34f448bab9e80340007ac70c2ac49b8d9708318d451c54" &&
        manifest != "424fead11bcd2edd3d87c0cfc748ad66c39fd4d10e2b41cb3f5c0d96b65cd0f5")
        return false;

    // QAIRT 2.53.0 and Android ORT QNN 1.29.0 (APK-stripped or CLI).
    auto digest = [&](const char* name) { return voice_qnn::sha256_file_hex_cached(join_path(rdir, name)); };
    const auto ort = digest("libonnxruntime.so");
    return (ort == "e2a6d0c78ef47a0696495b64b05a1fbc0b85571481215bd0c9051cf8834b7181" ||
            ort == "f1caf5448b86fb5ab6584f26c219786dc3c807d20b2bc02667782c2dd3c7a32c") &&
           digest("libQnnHtp.so") == "327c4d8d0fde344f179e01a45d5f1a87ceb8b2781dc832ee40a16b00ad6354a3" &&
           digest("libQnnSystem.so") == "edb7a38e50fb1351aa45a21150bf7b21f04ee9ff1276d4e420c23d5462141de3" &&
           digest("libQnnHtpV85Stub.so") == "8d9a454541062af84741c4e7091a7b85b0d0f9fda86bf6e5192350c421529190" &&
           digest("libQnnHtpV85Skel.so") == "ca168e61f3ed23197c027c74e02ea2514fb7cc1f0a65dbc44341de3c5faa21ae";
}
#endif

const char* resolve_perf_mode(uint32_t perf_hint) {
    switch (perf_hint) {
        case VOICE_PERF_BURST: return "burst";
        case VOICE_PERF_SUSTAINED: return "sustained_high_performance";
        case VOICE_PERF_BALANCED: return "balanced";
        case VOICE_PERF_ECO: return "low_balanced";
        default: return nullptr;
    }
}

Ort::Env& get_ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "voice_plugin_qnn");
    return env;
}

Ort::SessionOptions make_qnn_session_opts(
    const std::string& rdir,
    const char*        init_perf,
    bool               share_ctx,
    bool               stop_share,
    bool               use_htp_shared,
    uint32_t           rpc_control_latency_us = 0u
) {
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
    if (rpc_control_latency_us > 0u) {
        qnn_opts["rpc_control_latency"] = std::to_string(rpc_control_latency_us);
    }
    qnn_opts["qnn_context_priority"] = "high";
    opts.AppendExecutionProvider("QNN", qnn_opts);
    return opts;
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

struct ResolvedBundlePaths {
    std::string load_path;
    std::string pf16_path;
    std::string b4_path;
    std::string aux_path;
    std::vector<std::string> append_paths;
    bool aux_is_v8 = false;
    bool aux_is_append = false;
    bool is_precompiled = false;
    size_t manifest_lm_max_seq = 0u;
};

int32_t resolve_bundle_paths(
    const std::string&    rdir,
    const std::string&    cdir,
    const uint8_t         model_fp[16],
    const VoiceAccelInfo& info,
    uint16_t              probed_arch,
    const std::string&    sg,
    ResolvedBundlePaths*  out,
    std::string*          err_out
) {
    const bool isolated_cache_dir = (cdir != rdir);
    const std::string cdir_manifest = join_path(cdir, "accel_bundle_manifest.json");
    const std::string rdir_manifest = join_path(rdir, "accel_bundle_manifest.json");
    const std::string cdir_ctx = join_path(cdir, sg + ".ctx.onnx");
    const std::string rt_ctx = join_path(rdir, sg + ".ctx.onnx");

    const bool has_precompiled_cdir = (file_nonempty(cdir_manifest) || file_nonempty(cdir_ctx));
    const bool has_precompiled_rdir = (!isolated_cache_dir && (file_nonempty(rdir_manifest) || file_nonempty(rt_ctx)));
    out->is_precompiled = (has_precompiled_cdir || has_precompiled_rdir);

    if (out->is_precompiled) {
        const std::string bundle_dir = has_precompiled_cdir ? cdir : rdir;
        if (voice_qnn::manifest_declares_subgraph(bundle_dir, sg) == 0) {
            if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): subgraph not bundled in this manifest";
            return VOICE_ACCEL_ERR_UNSUP;
        }
        const std::string primary_name = sg + ".ctx.onnx";
        out->load_path = join_path(bundle_dir, primary_name);
        if (!file_nonempty(out->load_path)) {
            if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): missing precompiled context " + out->load_path;
            return VOICE_ACCEL_ERR_IO;
        }
        std::string pf16_name;
        if (const std::string cand = join_path(bundle_dir, sg + ".pf16.ctx.onnx"); file_nonempty(cand)) {
            out->pf16_path = cand;
            pf16_name = sg + ".pf16.ctx.onnx";
        }
        std::vector<std::string> extra_optional;
        const std::string v8_name = sg + ".v8.ctx.onnx";
        if (const std::string v8_cand = join_path(bundle_dir, v8_name); file_nonempty(v8_cand)) {
            out->aux_path = v8_cand;
            out->aux_is_v8 = true;
            extra_optional.push_back(v8_name);
        } else {
            for (const char* suffix : {".append.ctx.onnx", ".append4.ctx.onnx", ".append16.ctx.onnx"}) {
                const std::string app_name = sg + suffix;
                if (const std::string app_cand = join_path(bundle_dir, app_name); file_nonempty(app_cand)) {
                    out->append_paths.push_back(app_cand);
                    extra_optional.push_back(app_name);
                }
            }
            if (!out->append_paths.empty()) {
                out->aux_is_append = true;
                out->aux_path = out->append_paths[0];
            }
        }
        std::string manifest_err;
        if (!voice_qnn::verify_precompiled_bundle_manifest(
                bundle_dir, model_fp, "qnn", std::string(info.target_tag), sg, primary_name,
                pf16_name, &manifest_err, &out->manifest_lm_max_seq, extra_optional)) {
            if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): " + manifest_err;
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (out->aux_path.empty() && voice_qnn::manifest_declares_subgraph(bundle_dir, sg + ".b4") == 1) {
            const std::string sibling = sg + ".b4.ctx.onnx";
            size_t b4_seq = 0;
            if (out->pf16_path.empty() ||
                !voice_qnn::verify_precompiled_bundle_manifest(
                    bundle_dir, model_fp, "qnn", std::string(info.target_tag), sg + ".b4",
                    sibling, "", &manifest_err, &b4_seq) ||
                b4_seq != out->manifest_lm_max_seq) {
                VOICE_QNN_LOGW("%s: skipping invalid B4 sibling (%s)", sg.c_str(), manifest_err.c_str());
            } else {
                out->b4_path = join_path(bundle_dir, sibling);
            }
        }
        return VOICE_ACCEL_OK;
    }

    // Online source-`.onnx` compilation is strictly opt-in for explicit non-Android CLI workflows.
#ifdef __ANDROID__
    (void)probed_arch;
    if (err_out) {
        *err_out = "voice_accel_open_v3(" + sg +
                   "): missing manifest-verified precompiled context (online .onnx shadowing disabled on Android)";
    }
    return VOICE_ACCEL_ERR_IO;
#else
    const char* allow_online = std::getenv("VOICE_QNN_ALLOW_ONLINE_COMPILE");
    if (!allow_online || std::strcmp(allow_online, "1") != 0) {
        if (err_out) {
            *err_out = "voice_accel_open_v3(" + sg +
                       "): no manifest-verified precompiled context found (set VOICE_QNN_ALLOW_ONLINE_COMPILE=1 for explicit CLI source .onnx)";
        }
        return VOICE_ACCEL_ERR_IO;
    }
    std::string src_onnx;
    if (!voice_qnn::resolve_online_source_onnx(rdir, cdir, sg, &src_onnx)) {
        if (err_out) {
            *err_out = "voice_accel_open_v3(" + sg +
                       "): no source ONNX in cache_dir or precompiled context found";
        }
        return VOICE_ACCEL_ERR_IO;
    }
    const std::string graph_id = voice_qnn::compute_graph_export_identity(
        rdir, model_fp, sg, probed_arch, static_cast<uint32_t>(ORT_API_VERSION), src_onnx);
    if (graph_id.empty()) {
        if (err_out) *err_out = "voice_accel_open_v3: failed to hash source ONNX graph: " + src_onnx;
        return VOICE_ACCEL_ERR_IO;
    }
    const std::string fname = voice_qnn::build_qnn_cache_filename(model_fp, sg, probed_arch, graph_id);
    const std::string ctx_cache_path = join_path(cdir, fname);
    if (file_nonempty(ctx_cache_path)) {
        out->load_path = ctx_cache_path;
        return VOICE_ACCEL_OK;
    }
    if ((info.flags & VOICE_ACCEL_FLAG_PREPARE) == 0u) {
        if (err_out) {
            *err_out = "voice_accel_open_v3: cache miss for graph identity " + graph_id +
                       " and libQnnHtpPrepare.so is missing";
        }
        return VOICE_ACCEL_ERR_UNSUP;
    }
    int32_t crc = voice_accel_prepare_cache_v3(rdir.c_str(), src_onnx.c_str(), ctx_cache_path.c_str(), 3u);
    if (crc != VOICE_ACCEL_OK) {
        if (err_out) *err_out = get_global_error();
        return crc;
    }
    out->load_path = ctx_cache_path;
    return VOICE_ACCEL_OK;
#endif
}

}  // namespace

void set_global_error_cstr(const char* msg) noexcept {
    std::snprintf(g_last_error, kLastErrorCap, "%s", msg ? msg : "");
}

void set_global_error(const std::string& msg) noexcept {
    set_global_error_cstr(msg.c_str());
}

const char* get_global_error() noexcept {
    return g_last_error;
}

}  // namespace voice_qnn_plugin

using namespace voice_qnn_plugin;

extern "C" {

#if defined(VOICE_XIAOMI18_V85) && VOICE_XIAOMI18_V85
// Optional private extension in the dedicated build only (outside ABI v3).
VOICE_PLUGIN_EXPORT void bellbird_qnn_set_sm8950_tuning(uint32_t enabled) noexcept {
    g_sm8950_tuning.store(enabled == 1u, std::memory_order_release);
}
#endif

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
        if (out_handle != nullptr) *out_handle = nullptr;
        if (runtime_dir == nullptr || runtime_dir[0] == '\0' ||
            model_fp == nullptr ||
            subgraph_id == nullptr || subgraph_id[0] == '\0' ||
            config == nullptr || out_handle == nullptr) {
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
        if (cdir.empty()) {
            set_global_error("voice_accel_open_v3: empty cache_dir is not permitted");
            return VOICE_ACCEL_ERR_INVALID;
        }
        std::string adsp_err;
        if (!configure_adsp_env(rdir, &adsp_err)) {
            set_global_error("voice_accel_open_v3: " + adsp_err);
            return VOICE_ACCEL_ERR_RUNTIME;
        }

        ResolvedBundlePaths paths;
        std::string resolve_err;
        int32_t rrc = resolve_bundle_paths(
            rdir, cdir, model_fp, info, probed_arch, sg, &paths, &resolve_err);
        if (rrc != VOICE_ACCEL_OK) {
            set_global_error(resolve_err);
            return rrc;
        }

        auto h = std::make_unique<QnnPluginHandle>();
        h->subgraph_id = sg;
        h->runtime_dir = rdir;
        h->model_path = paths.load_path;
        h->hexagon_arch = probed_arch;

        const auto open_t0 = SteadyClock::now();
        bool htp_shared_enabled = false;
        bool append_htp_shared_enabled = false;
        bool open_share_ctx = false;
        const bool allow_htp_shared = voice_qnn::subgraph_uses_htp_shared(
            sg,
            std::getenv("VOICE_QNN_DISABLE_SHMEM"),
            std::getenv("VOICE_QNN_STATELESS_SHMEM"));
        bool tuned_profile = false;
#if defined(VOICE_XIAOMI18_V85) && VOICE_XIAOMI18_V85
        tuned_profile = probed_arch == 85u && paths.is_precompiled && matches_xiaomi18_profile(rdir, cdir);
#endif
        const uint32_t configured_rpc_lat = voice_qnn::session_rpc_latency_us(
            probed_arch, sg, tuned_profile, std::getenv("VOICE_QNN_RPC_LATENCY"));
        // Never carry failed comparisons into a concurrent open or another model.
        bool rpc_unsupported = false;
        uint32_t active_rpc_lat = configured_rpc_lat;
        unsigned attempts = 0u;
        auto open_ort_session = [&](const char* path,
                                    const char* role,
                                    bool share_ctx,
                                    bool stop_share,
                                    bool use_htp_shared) -> std::unique_ptr<Ort::Session> {
            auto log_failure = [&](const char* stage, const std::exception& e) {
                [[maybe_unused]] const auto reason = voice_qnn::classify_open_failure(e);
                VOICE_QNN_LOGW("%s role=%s stage=%s reason=%s rpc_lat=%u shared_io=%d share_ctx=%d attempt=%u",
                               sg.c_str(), role, stage, voice_qnn::open_failure_tag(reason),
                               active_rpc_lat, use_htp_shared, share_ctx, attempts);
            };
            return voice_qnn::open_session_with_rpc_latency_fallback(
                configured_rpc_lat,
                share_ctx,
                use_htp_shared,
                &rpc_unsupported,
                &active_rpc_lat,
                [&](uint32_t rpc_lat) {
                    ++attempts;
                    try {
                        return make_qnn_session_opts(
                            rdir, init_perf, share_ctx, stop_share, use_htp_shared, rpc_lat);
                    } catch (const std::exception& e) {
                        log_failure("options", e);
                        throw;
                    }
                },
                [&](const Ort::SessionOptions& opts) {
                    try {
                        auto session = std::make_unique<Ort::Session>(get_ort_env(), path, opts);
                        VOICE_QNN_LOGI("%s role=%s session=qnn-htp-v%u rpc_lat=%u shared_io=%d attempt=%u",
                                       sg.c_str(), role, static_cast<unsigned>(probed_arch),
                                       active_rpc_lat, use_htp_shared, attempts);
                        return session;
                    } catch (const std::exception& e) {
                        log_failure("create", e);
                        throw;
                    }
                },
                [&](const char* msg) {
                    VOICE_QNN_LOGW("%s role=%s: %s", sg.c_str(), role, msg);
                });
        };
        std::unique_ptr<Ort::Session> pending_b4_session;
        {
            static std::mutex g_ort_share_mu;
            static bool g_share_group_dangling = false;

            const bool has_pf16 = !paths.pf16_path.empty();
            const bool has_b4 = !paths.b4_path.empty();
            const bool has_aux = !paths.aux_path.empty();
            const bool aux_shared = voice_qnn::aux_shares_ep_context(paths.aux_is_v8, paths.aux_is_append);
            const bool has_shared_third = has_b4 || (has_aux && aux_shared);
            const bool plan_needs_share = has_pf16 || has_shared_third;
            open_share_ctx = plan_needs_share;
            const std::string& third_path = has_b4 ? paths.b4_path : paths.aux_path;

            std::unique_lock<std::mutex> share_lock(g_ort_share_mu, std::defer_lock);
            if (plan_needs_share || (has_aux && paths.aux_is_append)) {
                share_lock.lock();
            }

            voice_qnn::SharedSessionGroup<std::unique_ptr<Ort::Session>> group{};
            const bool group_ok = voice_qnn::try_open_shared_session_group_fail_closed(
                has_pf16,
                has_shared_third,
                &g_share_group_dangling,
                [&](voice_qnn::SharedSessionRole role,
                    bool share_ctx,
                    bool stop_share,
                    bool use_htp_shared) -> std::unique_ptr<Ort::Session> {
                    const char* path = paths.load_path.c_str();
                    if (role == voice_qnn::SharedSessionRole::Prefill) {
                        path = paths.pf16_path.c_str();
                    } else if (role == voice_qnn::SharedSessionRole::Batch4) {
                        path = third_path.c_str();
                    }
                    const char* label = role == voice_qnn::SharedSessionRole::Primary ? "primary" :
                        role == voice_qnn::SharedSessionRole::Prefill ? "pf16" : (has_b4 ? "b4" : "v8");
                    return open_ort_session(path, label, share_ctx, stop_share, use_htp_shared);
                },
                [&](const char* msg) {
                    VOICE_QNN_LOGW("%s: %s", sg.c_str(), msg);
                },
                &group,
                allow_htp_shared);
            if (!group_ok) {
                set_global_error(
                    "voice_accel_open_v3(" + sg +
                    "): shared EP context group is dangling or failed to close cleanly; failing closed");
                return VOICE_ACCEL_ERR_RUNTIME;
            }
            h->session = std::move(group.m1);
            h->lm_pf16_session = std::move(group.pf16);
            if (group.b4 != nullptr) {
                if (has_b4) {
                    pending_b4_session = std::move(group.b4);
                } else {
                    h->aux_session = std::move(group.b4);
                }
            }
            htp_shared_enabled = group.htp_shared_enabled;

            if (has_aux && paths.aux_is_append) {
                const size_t n_app = paths.append_paths.size();
                if (n_app == 0u || n_app > 3u) {
                    set_global_error("voice_accel_open_v3(" + sg + "): unsupported append sibling count=" +
                                     std::to_string(n_app));
                    return VOICE_ACCEL_ERR_INVALID;
                }
                const bool app_has_pf = (n_app >= 2u);
                const bool app_has_b4 = (n_app >= 3u);
                voice_qnn::SharedSessionGroup<std::unique_ptr<Ort::Session>> app_group{};
                try {
                    const bool app_ok = voice_qnn::try_open_shared_session_group_fail_closed(
                        app_has_pf,
                        app_has_b4,
                        &g_share_group_dangling,
                        [&](voice_qnn::SharedSessionRole role,
                            bool share_ctx,
                            bool stop_share,
                            bool use_htp_shared) -> std::unique_ptr<Ort::Session> {
                            size_t idx = 0u;
                            if (role == voice_qnn::SharedSessionRole::Prefill) idx = 1u;
                            else if (role == voice_qnn::SharedSessionRole::Batch4) idx = 2u;
                            return open_ort_session(
                                paths.append_paths[idx].c_str(), "append",
                                share_ctx,
                                stop_share,
                                use_htp_shared);
                        },
                        [&](const char* msg) {
                            VOICE_QNN_LOGW("%s: %s", sg.c_str(), msg);
                        },
                        &app_group,
                        voice_qnn::kv_pair_append_uses_htp_shared());
                    if (!app_ok) {
                        set_global_error("voice_accel_open_v3(" + sg +
                                         "): append shared EP context group is dangling; failing closed");
                        return VOICE_ACCEL_ERR_RUNTIME;
                    }
                    if (app_group.m1 == nullptr ||
                        (app_has_pf && app_group.pf16 == nullptr) ||
                        (app_has_b4 && app_group.b4 == nullptr)) {
                        VOICE_QNN_LOGW("%s: mandatory append session group failed", sg.c_str());
                        set_global_error("voice_accel_open_v3(" + sg + "): mandatory append session group failed");
                        return VOICE_ACCEL_ERR_RUNTIME;
                    }
                    append_htp_shared_enabled = app_group.htp_shared_enabled;
                    h->append_sessions.reserve(n_app);
                    h->append_sessions.push_back(std::move(app_group.m1));
                    if (app_has_pf) h->append_sessions.push_back(std::move(app_group.pf16));
                    if (app_has_b4) h->append_sessions.push_back(std::move(app_group.b4));
                } catch (...) {
                    VOICE_QNN_LOGW("%s: mandatory append session group failed", sg.c_str());
                    set_global_error("voice_accel_open_v3(" + sg + "): mandatory append session group failed");
                    return VOICE_ACCEL_ERR_RUNTIME;
                }
            }
        }

        h->mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        h->initial_perf_hint = config->initial_perf_hint;
        h->session_last_perf_hint = config->initial_perf_hint;
        h->pf16_last_perf_hint = config->initial_perf_hint;
        h->aux_last_perf_hint = config->initial_perf_hint;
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

        std::string init_err;
        int32_t irc = VOICE_ACCEL_OK;
        switch (h->mode) {
            case voice_qnn::ExecMode::KvStateful:
                irc = init_kv_executor(
                    h.get(), in_descs, out_descs, std::move(pending_b4_session),
                    paths.is_precompiled, paths.manifest_lm_max_seq, htp_shared_enabled, &init_err);
                break;
            case voice_qnn::ExecMode::RecurrentStateful:
                irc = init_recurrent_executor(
                    h.get(), in_descs, out_descs, paths.aux_is_v8, htp_shared_enabled, &init_err);
                break;
            case voice_qnn::ExecMode::KvPairStateful:
                irc = init_kv_pair_executor(
                    h.get(), in_descs, out_descs, paths.aux_is_append,
                    htp_shared_enabled, append_htp_shared_enabled, &init_err);
                break;
            case voice_qnn::ExecMode::Stateless:
                irc = init_stateless_executor(
                    h.get(), in_descs, out_descs, paths.aux_is_v8, htp_shared_enabled, &init_err);
                break;
        }
        if (irc != VOICE_ACCEL_OK) {
            set_global_error(init_err);
            return irc;
        }

        const char* aux_tag = "off";
        if (h->aux_session != nullptr || !h->append_sessions.empty()) {
            aux_tag = paths.aux_is_v8 ? "v8" : (paths.aux_is_append ? "append" : "off");
        } else if (auto* kv = std::get_if<std::unique_ptr<KvState>>(&h->state); kv && *kv && (*kv)->b4) {
            aux_tag = "b4";
        }
        const char* disabled_or_fallback = allow_htp_shared ? "fallback" : "off";
        std::string htp_shared_tag = "na";
        std::array<const char*, 3> role_shared{"off", "off", "off"};
        if (auto* kv = std::get_if<std::unique_ptr<KvState>>(&h->state); kv && *kv) {
            const char* p_tag = (*kv)->uses_shared ? "ok" : disabled_or_fallback;
            role_shared = {p_tag, h->lm_pf16_session ? p_tag : "off", "off"};
            if ((*kv)->b4 != nullptr) {
                const char* b_tag = (*kv)->b4->uses_shared ? "ok" : disabled_or_fallback;
                role_shared[2] = b_tag;
                htp_shared_tag = std::string(p_tag) + "/" + b_tag;
            } else {
                htp_shared_tag = p_tag;
            }
        } else if (auto* st = std::get_if<std::unique_ptr<StatelessState>>(&h->state); st && *st) {
            const char* p_tag = (*st)->uses_shared ? "ok" : disabled_or_fallback;
            role_shared = {p_tag, "off", "off"};
            for (const auto& alt : (*st)->alts) {
                if (!alt) continue;
                const size_t index = alt->session == h->lm_pf16_session.get() ? 1u : 2u;
                role_shared[index] = alt->uses_shared ? "ok" : disabled_or_fallback;
            }
            htp_shared_tag = p_tag;
        } else if (auto* rec = std::get_if<std::unique_ptr<RecurrentState>>(&h->state); rec && *rec) {
            const char* p_tag = ((*rec)->shared_alloc != nullptr) ? "ok" : disabled_or_fallback;
            role_shared = {p_tag, p_tag, p_tag};
            htp_shared_tag = p_tag;
        } else if (auto* kp = std::get_if<std::unique_ptr<KvPairState>>(&h->state); kp && *kp) {
            const char* p_tag = ((*kp)->shared_alloc != nullptr) ? "ok" : disabled_or_fallback;
            role_shared = {p_tag, p_tag, p_tag};
            if ((*kp)->has_append) {
                const char* a_tag = !voice_qnn::kv_pair_append_uses_htp_shared()
                                        ? "off"
                                        : (((*kp)->append_shared_alloc != nullptr) ? "ok" : "fallback");
                role_shared[2] = a_tag;
                htp_shared_tag = std::string(p_tag) + "/" + a_tag;
            } else {
                htp_shared_tag = p_tag;
            }
        }
        const char* htp_shared_perf = voice_qnn::normalize_htp_shared_perf_tag(htp_shared_tag);
        h->htp_shared_perf = htp_shared_perf;
        h->role_htp_shared = role_shared;
        VOICE_QNN_LOGI("opened %s on qnn-htp-v%u (batch=%u, pf=%s, aux=%s, htp_shared=%s, rpc_lat=%u)",
                       sg.c_str(),
                       static_cast<unsigned>(probed_arch),
                       static_cast<unsigned>(h->static_batch),
                       (h->lm_pf16_session != nullptr) ? "on" : "off",
                       aux_tag,
                       htp_shared_tag.c_str(),
                       static_cast<unsigned>(active_rpc_lat));
        VOICE_QNN_LOGI("%s shared_io_requested=%d primary=%s pf16=%s aux=%s rpc_requested=%u attempts=%u",
                       sg.c_str(), allow_htp_shared, role_shared[0], role_shared[1], role_shared[2],
                       configured_rpc_lat, attempts);
        if (perf_enabled()) {
            const uint32_t rpc_lat_ok = (configured_rpc_lat == 0u || active_rpc_lat > 0u) ? 1u : 0u;
            const uint32_t share_ctx_val = open_share_ctx ? 1u : 0u;
            const double open_ms = static_cast<double>(elapsed_us(open_t0, SteadyClock::now())) / 1000.0;
            char perf_buf[512];
            if (voice_qnn::format_qnn_open_line(
                    perf_buf, sizeof(perf_buf), perf_boot_ms(),
                    sg.c_str(), info.target_tag,
                    config->initial_perf_hint, htp_shared_perf,
                    rpc_lat_ok, share_ctx_val, h->vtcm_mb, open_ms) > 0) {
                perf_emit(perf_buf);
            }
        }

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
    const VoiceTensorIn*       inputs,
    uint32_t                   n_in,
    const VoiceTensorOut*      outputs,
    uint32_t                   n_out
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
        switch (h->mode) {
            case voice_qnn::ExecMode::KvStateful:
                if (params->batch_size == 4u) return run_kv_batch(h, params, inputs, n_in, outputs, n_out);
                return run_kv_shard(h, params, inputs, n_in, outputs, n_out);
            case voice_qnn::ExecMode::RecurrentStateful:
                return run_recurrent_stateful(h, params, inputs, n_in, outputs, n_out);
            case voice_qnn::ExecMode::KvPairStateful:
                return run_kv_pair_stateful(h, params, inputs, n_in, outputs, n_out);
            case voice_qnn::ExecMode::Stateless:
                return run_stateless(h, params, inputs, n_in, outputs, n_out);
        }
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: invalid executor mode");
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
        {
            std::lock_guard<std::mutex> lock(h->run_mu);
            flush_all_role_stats_locked(h);
        }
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
        thread_local char tls_last_error[kLastErrorCap] = "";
        std::lock_guard<std::mutex> err_lock(h->err_mu);
        std::memcpy(tls_last_error, h->last_error, sizeof(tls_last_error));
        tls_last_error[kLastErrorCap - 1u] = '\0';
        return tls_last_error;
    }
    return g_last_error;
}

}  // extern "C"
