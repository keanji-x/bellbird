// Pure C++17 reflection, validation, target classification, and manifest
// verification helpers for Bellbird's experimental LiteRT ABI v3 plugin.
// Zero LiteRT link dependency so unit tests execute cleanly on host.
#pragma once

#include "../common/cache_identity.h"
#include "voice_accel_plugin.h"
#include "voice_f32_finite.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace voice_litert {

inline constexpr uint32_t kMaxBatch = 4u;
inline constexpr char kBackendId[] = "litert";
inline constexpr char kTargetNpu[] = "litert:npu";
inline constexpr char kTargetGpu[] = "litert:gpu";
inline constexpr char kTargetCpu[] = "litert:cpu";
inline constexpr char kMediatekOpaqueOptionsId[] = "mediatek";
// MediaTek Neuron compilation options (TOML keys and integer enum values verified against
// LiteRT 2.5.0 `litert_mediatek_options.h` and `LrtCreateMediatekOptionsFromToml`):
//   - `use_get_supported_operations = false`: avoids NULL-deref SIGSEGV observed on
//     Dimensity 9400 / Android 16 (LiteRT 2.5.0).
//   - `performance_mode = 1`: `NeuronPreferFastSingleAnswer` (universal across Neuron
//     versions; minimizes per-call APU latency for short sequential TTS subgraphs).
//   - `optimization_hint = 3`: `LowLatency (1<<0) | DeepFusion (1<<1)` (multi-core APU
//     parallelism + operator fusion to minimize DRAM traffic).
//   - `l1_cache_optimizations = true`: emitted ONLY when the active Neuron adapter exports
//     both `Neuron_getL1MemorySizeKb` and `NeuronCompilation_setL1MemorySizeKb` (LiteRT
//     2.5.0 invokes them without a NULL check when enabled).
inline constexpr char kMediatekCompileOptionsBaseToml[] =
    "use_get_supported_operations = false\n"
    "performance_mode = 1\n"
    "optimization_hint = 3\n";
inline constexpr char kMediatekCompileOptionsWithL1Toml[] =
    "use_get_supported_operations = false\n"
    "performance_mode = 1\n"
    "optimization_hint = 3\n"
    "l1_cache_optimizations = true\n";

inline constexpr const char* kMtkNeuronAdapterCandidates[] = {
    "libneuronusdk_adapter.mtk.so",
    "libneuron_adapter_mgvi.so",
    "libneuronusdk_adapter.10.mtk.so",
    "libneuronusdk_adapter.9.mtk.so",
    "libneuronusdk_adapter.8.mtk.so",
    "libneuron_adapter.so",
    "libneuronusdk_adapter.so",
};

// Same-DSO paired optional symbol validation helpers:
//   - `resolve_paired_symbols_on_open_dso`: looks up two symbols on an already-open DSO
//     handle and verifies via `sym_fbase_fn` that BOTH resolve inside `expected_fbase`
//     (rejecting missing symbols, `dladdr` failures, or symbols from `DT_NEEDED` deps).
//   - `resolve_paired_symbols_same_dso`: opens the DSO backing a strongly bound anchor
//     symbol (`anchor_fname` + `anchor_fbase`), delegates to `resolve_paired_symbols_on_open_dso`,
//     and closes the DSO handle (zero `RTLD_DEFAULT` fallback).
struct PairedOptionalSymbols {
    void* register_sym = nullptr;
    void* unregister_sym = nullptr;
    bool available() const noexcept {
        return register_sym != nullptr && unregister_sym != nullptr;
    }
};

template <typename LookupSymFn, typename SymFbaseFn>
inline PairedOptionalSymbols resolve_paired_symbols_on_open_dso(
    void*         dso,
    const void*   expected_fbase,
    const char*   first_sym_name,
    const char*   second_sym_name,
    LookupSymFn&& lookup_sym_fn,
    SymFbaseFn&&  sym_fbase_fn
) noexcept {
    if (dso == nullptr || expected_fbase == nullptr ||
        first_sym_name == nullptr || second_sym_name == nullptr) {
        return PairedOptionalSymbols{};
    }
    void* first_sym = lookup_sym_fn(dso, first_sym_name);
    void* second_sym = lookup_sym_fn(dso, second_sym_name);
    if (first_sym == nullptr || second_sym == nullptr) {
        return PairedOptionalSymbols{};
    }
    const void* first_base = sym_fbase_fn(first_sym);
    const void* second_base = sym_fbase_fn(second_sym);
    if (first_base == nullptr || second_base == nullptr ||
        first_base != expected_fbase || second_base != expected_fbase) {
        return PairedOptionalSymbols{};
    }
    return PairedOptionalSymbols{first_sym, second_sym};
}

template <typename OpenDsoFn, typename LookupSymFn, typename SymFbaseFn, typename CloseDsoFn>
inline PairedOptionalSymbols resolve_paired_symbols_same_dso(
    const char*   anchor_fname,
    const void*   anchor_fbase,
    const char*   register_sym_name,
    const char*   unregister_sym_name,
    OpenDsoFn&&   open_dso_fn,
    LookupSymFn&& lookup_sym_fn,
    SymFbaseFn&&  sym_fbase_fn,
    CloseDsoFn&&  close_dso_fn
) noexcept {
    if (anchor_fname == nullptr || anchor_fname[0] == '\0' || anchor_fbase == nullptr ||
        register_sym_name == nullptr || unregister_sym_name == nullptr) {
        return PairedOptionalSymbols{};
    }
    void* dso = open_dso_fn(anchor_fname);
    if (dso == nullptr) {
        return PairedOptionalSymbols{};
    }
    const PairedOptionalSymbols resolved = resolve_paired_symbols_on_open_dso(
        dso,
        anchor_fbase,
        register_sym_name,
        unregister_sym_name,
        lookup_sym_fn,
        sym_fbase_fn);
    close_dso_fn(dso);
    return resolved;
}

struct MtkNeuronCaps {
    bool ready = false;
    bool has_l1_cache_api = false;
};

// Probe MediaTek Neuron adapter candidates via injectable dlopen/dlsym/dladdr/dlclose hooks.
//   - When `probe_l1_symbols == false` (`probe_v3` fast path), stops at the first loadable
//     adapter and leaves `has_l1_cache_api = false`.
//   - When `probe_l1_symbols == true` (`open_v3` path), inspects EVERY loadable candidate
//     and sets `has_l1_cache_api = true` ONLY when >= 1 adapter loaded AND EVERY loadable
//     adapter exports BOTH `Neuron_getL1MemorySizeKb` and `NeuronCompilation_setL1MemorySizeKb`
//     inside that candidate adapter's OWN DSO (`dli_fbase == adapter_fbase`, verified before
//     `dlclose` via `resolve_paired_symbols_on_open_dso`).
template <typename OpenFn, typename HandleFbaseFn, typename SymFn, typename SymFbaseFn, typename CloseFn>
inline MtkNeuronCaps probe_mtk_neuron_adapter_caps(
    bool            probe_l1_symbols,
    OpenFn&&        open_fn,
    HandleFbaseFn&& handle_fbase_fn,
    SymFn&&         sym_fn,
    SymFbaseFn&&    sym_fbase_fn,
    CloseFn&&       close_fn
) noexcept {
    MtkNeuronCaps caps{};
    bool all_loaded_have_l1 = true;
    for (const char* adapter : kMtkNeuronAdapterCandidates) {
        void* h = open_fn(adapter);
        if (h == nullptr) {
            continue;
        }
        caps.ready = true;
        if (probe_l1_symbols) {
            const void* adapter_fbase = handle_fbase_fn(h);
            const PairedOptionalSymbols syms = resolve_paired_symbols_on_open_dso(
                h,
                adapter_fbase,
                "Neuron_getL1MemorySizeKb",
                "NeuronCompilation_setL1MemorySizeKb",
                sym_fn,
                sym_fbase_fn);
            if (!syms.available()) {
                all_loaded_have_l1 = false;
            }
        }
        close_fn(h);
        if (!probe_l1_symbols) {
            return caps;
        }
    }
    caps.has_l1_cache_api = probe_l1_symbols && caps.ready && all_loaded_have_l1;
    return caps;
}

inline constexpr const char* kGoogleTensorLibCandidates[] = {
    "libedgetpu.so",
    "libedgetpu_client.google.so",
    "libdarwinn_runtime.so",
    "libgoogle_tensor_tpu.so",
};

inline constexpr char kMtkDispatchLib[] = "libLiteRtDispatch_MediaTek.so";
inline constexpr char kMtkCompilerPluginLib[] = "libLiteRtCompilerPlugin_MediaTek.so";
inline constexpr char kGoogleTensorDispatchLib[] = "libLiteRtDispatch_GoogleTensor.so";
inline constexpr char kGoogleTensorCompilerPluginLib[] = "libLiteRtCompilerPlugin_google_tensor.so";

enum class NpuVendor {
    None,
    MediaTek,
    GoogleTensor,
};

inline const char* vendor_slug(NpuVendor vendor) noexcept {
    switch (vendor) {
        case NpuVendor::MediaTek:
            return "mtk";
        case NpuVendor::GoogleTensor:
            return "google_tensor";
        case NpuVendor::None:
            return "";
    }
    return "";
}

inline const char* vendor_dispatch_lib_name(NpuVendor vendor) noexcept {
    switch (vendor) {
        case NpuVendor::MediaTek:
            return kMtkDispatchLib;
        case NpuVendor::GoogleTensor:
            return kGoogleTensorDispatchLib;
        case NpuVendor::None:
            return nullptr;
    }
    return nullptr;
}

inline const char* vendor_compiler_plugin_lib_name(NpuVendor vendor) noexcept {
    switch (vendor) {
        case NpuVendor::MediaTek:
            return kMtkCompilerPluginLib;
        case NpuVendor::GoogleTensor:
            return kGoogleTensorCompilerPluginLib;
        case NpuVendor::None:
            return nullptr;
    }
    return nullptr;
}

inline bool is_litert_vendor_plugin_filename(const std::string& name) {
    constexpr const char kDispatchPrefix[] = "libLiteRtDispatch_";
    constexpr size_t kDispatchPrefixLen = sizeof(kDispatchPrefix) - 1u;
    constexpr const char kCompilerPrefix[] = "libLiteRtCompilerPlugin_";
    constexpr size_t kCompilerPrefixLen = sizeof(kCompilerPrefix) - 1u;
    constexpr const char kSoSuffix[] = ".so";
    constexpr size_t kSoSuffixLen = sizeof(kSoSuffix) - 1u;

    const bool starts_dispatch =
        name.size() >= kDispatchPrefixLen + kSoSuffixLen &&
        name.compare(0, kDispatchPrefixLen, kDispatchPrefix) == 0;
    const bool starts_compiler =
        name.size() >= kCompilerPrefixLen + kSoSuffixLen &&
        name.compare(0, kCompilerPrefixLen, kCompilerPrefix) == 0;
    if (!starts_dispatch && !starts_compiler) {
        return false;
    }
    return name.compare(name.size() - kSoSuffixLen, kSoSuffixLen, kSoSuffix) == 0;
}

enum class TargetKind {
    AutoSelfProbe,
    Npu,
    Gpu,
    Cpu,
    Unsupported,
};

inline TargetKind classify_litert_target_tag(const char* raw_tag) {
    if (raw_tag == nullptr || raw_tag[0] == '\0') {
        return TargetKind::AutoSelfProbe;
    }
    if (std::strcmp(raw_tag, kTargetNpu) == 0) {
        return TargetKind::Npu;
    }
    if (std::strcmp(raw_tag, kTargetGpu) == 0) {
        return TargetKind::Gpu;
    }
    if (std::strcmp(raw_tag, kTargetCpu) == 0) {
        return TargetKind::Cpu;
    }
    return TargetKind::Unsupported;
}

// Host-only CPU escape hatch for numeric SNR tests and `voice-cli verify-plugin --execute`.
// Unconditionally forbidden on Android.
inline bool is_litert_cpu_allowed(bool is_android, const char* env_allow_cpu) {
    return !is_android && env_allow_cpu != nullptr && std::strcmp(env_allow_cpu, "1") == 0;
}

// Compute the `kLiteRtEnvOptionTagAutoRegisterAccelerators` bitmask for an explicit target so
// `litert:npu` does not auto-register GPU/OpenCL or CPU accelerators (and vice versa).
inline constexpr uint32_t auto_register_accelerators_mask(
    TargetKind kind,
    uint32_t   npu_bit,
    uint32_t   gpu_bit,
    uint32_t   cpu_bit
) noexcept {
    switch (kind) {
        case TargetKind::Npu:
            return npu_bit;
        case TargetKind::Gpu:
            return gpu_bit;
        case TargetKind::Cpu:
            return cpu_bit;
        case TargetKind::AutoSelfProbe:
        case TargetKind::Unsupported:
            return 0u;
    }
    return 0u;
}

// Select MediaTek Neuron compile-time TOML opaque options for `litert:npu`.
// `mtk_l1_cache_supported` MUST only be true when the loaded Neuron adapter exports both
// `Neuron_getL1MemorySizeKb` and `NeuronCompilation_setL1MemorySizeKb`.
inline const char* mediatek_compile_options_toml(
    TargetKind kind,
    bool       mtk_npu_ready,
    bool       mtk_l1_cache_supported
) noexcept {
    if (kind == TargetKind::Npu && mtk_npu_ready) {
        return mtk_l1_cache_supported ? kMediatekCompileOptionsWithL1Toml
                                      : kMediatekCompileOptionsBaseToml;
    }
    return nullptr;
}

inline bool is_safe_subgraph_id(const std::string& id) {
    if (id.empty() || id.size() > 128 || id[0] == '.' || id.find("..") != std::string::npos) {
        return false;
    }
    for (unsigned char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

using voice_f32::all_finite_f32_bytes;
using voice_f32::copy_and_check_finite_f32;

// Auto-adaptive sparse differential input sync for large, persistent, unstrided input
// buffers (e.g. autoregressive KV caches where >99% of bytes are unchanged across steps).
// Restricted to HostMemory and AHWB (whose LiteRT 2.5.0 `AhwbBuffer::Lock(Write)` caches
// the persistent mapping and preserves unmodified bytes across runs).
inline constexpr size_t kSparseInputMinBytes = 64u * 1024u;
inline constexpr uint8_t kSparseInputHighChurnLimit = 2u;

inline bool is_sparse_input_buffer_eligible(
    size_t   total_bytes,
    size_t   packed_bytes,
    size_t   hw_bytes,
    int      num_strides,
    uint32_t buf_type,
    uint32_t host_mem_type,
    uint32_t ahwb_type
) noexcept {
    if (total_bytes < kSparseInputMinBytes) return false;
    if (num_strides != 0) return false;
    if (packed_bytes < total_bytes || hw_bytes != packed_bytes) return false;
    return buf_type == host_mem_type || buf_type == ahwb_type;
}

struct SparseInputState {
    bool eligible = false;
    bool disabled = false;
    bool valid = false;
    uint8_t high_churn_streak = 0u;
    // Raw IEEE-754 float32 bit patterns of the last successfully committed input buffer.
    // Invariant: whenever `valid == true`, every element in `shadow` is finite and
    // bit-identical to the underlying device input tensor buffer.
    std::vector<uint32_t> shadow;

    void invalidate() noexcept {
        valid = false;
    }

    void disable() noexcept {
        valid = false;
        disabled = true;
        high_churn_streak = 0u;
        std::vector<uint32_t>().swap(shadow);
    }
};

enum class InputSyncOutcome {
    Ok,
    NonFinite,
    InvalidArg,
    LockError,
    UnlockError,
};

// Synchronize one float32 input tensor into a lockable device buffer:
//   - Direct single-pass NEON copy+check for small, strided, partial-batch, or high-churn slots.
//   - Sparse NEON XOR-diff against `state.shadow` for persistent large unstrided slots:
//       * skips Lock/Unlock completely when 0 bytes changed;
//       * validates and writes only differing 64-byte blocks (minimizing dirty DMA-BUF cache lines);
//       * permanently frees `shadow` after `kSparseInputHighChurnLimit` consecutive >50% churn steps;
//       * invalidates `state` on any non-finite input or lock/unlock failure so the next call reseeds.
template <typename LockFn, typename UnlockFn>
inline InputSyncOutcome sync_input_buffer(
    SparseInputState& state,
    const float*      src,
    size_t            copy_elems,
    size_t            total_elems,
    LockFn&&          lock_fn,
    UnlockFn&&        unlock_fn
) {
    if (copy_elems > total_elems || (copy_elems > 0u && src == nullptr)) {
        state.invalidate();
        return InputSyncOutcome::InvalidArg;
    }

    const bool use_sparse =
        state.eligible && !state.disabled && copy_elems == total_elems && total_elems > 0u;

    // Path A: direct 1-pass fused copy + check (small, strided, partial-batch, disabled, or cold seed).
    if (!use_sparse || !state.valid || state.shadow.size() != total_elems) {
        state.invalidate();
        void* mapped = nullptr;
        if (!lock_fn(&mapped) || mapped == nullptr) {
            return InputSyncOutcome::LockError;
        }
        const bool finite = copy_and_check_finite_f32(mapped, src, copy_elems);
        if (finite && copy_elems < total_elems) {
            const size_t copy_bytes = copy_elems * sizeof(float);
            const size_t total_bytes = total_elems * sizeof(float);
            std::memset(static_cast<uint8_t*>(mapped) + copy_bytes, 0, total_bytes - copy_bytes);
        }
        const bool unlocked = unlock_fn();
        if (!unlocked) {
            return InputSyncOutcome::UnlockError;
        }
        if (!finite) {
            return InputSyncOutcome::NonFinite;
        }
        if (use_sparse) {
            state.shadow.resize(total_elems);
            std::memcpy(state.shadow.data(), src, total_elems * sizeof(uint32_t));
            state.valid = true;
            state.high_churn_streak = 0u;
        }
        return InputSyncOutcome::Ok;
    }

    // Path B: hot sparse differential update (state.valid == true && shadow.size() == total_elems).
    const auto* src_u8 = reinterpret_cast<const uint8_t*>(src);
    uint32_t* shadow = state.shadow.data();
    void* mapped = nullptr;
    uint8_t* mapped_u8 = nullptr;
    bool locked = false;
    size_t changed_chunks = 0u;

    auto ensure_locked = [&]() -> bool {
        if (locked) return true;
        if (!lock_fn(&mapped) || mapped == nullptr) {
            return false;
        }
        mapped_u8 = static_cast<uint8_t*>(mapped);
        locked = true;
        return true;
    };

    auto abort_with = [&](InputSyncOutcome reason) -> InputSyncOutcome {
        state.invalidate();
        if (locked && !unlock_fn()) {
            return InputSyncOutcome::UnlockError;
        }
        return reason;
    };

    size_t i = 0u;
    for (; i + 16u <= total_elems; i += 16u) {
        const size_t off = i * sizeof(uint32_t);
        const auto res = voice_f32::sync_sparse_block16_f32(
            src_u8 + off,
            shadow + i,
            [&](uint8_t** out_mapped_blk) noexcept -> bool {
                if (!ensure_locked()) return false;
                *out_mapped_blk = mapped_u8 + off;
                return true;
            });
        if (res == voice_f32::SparseBlock16Result::Unchanged) {
            continue;
        }
        if (res == voice_f32::SparseBlock16Result::NonFinite) {
            return abort_with(InputSyncOutcome::NonFinite);
        }
        if (res == voice_f32::SparseBlock16Result::LockFailed) {
            return abort_with(InputSyncOutcome::LockError);
        }
        ++changed_chunks;
    }
    bool tail_changed = false;
    for (; i < total_elems; ++i) {
        uint32_t sbits = 0u;
        const size_t off = i * sizeof(uint32_t);
        std::memcpy(&sbits, src_u8 + off, sizeof(sbits));
        if (sbits == shadow[i]) {
            continue;
        }
        if (!voice_f32::is_f32_bits_finite(sbits)) {
            return abort_with(InputSyncOutcome::NonFinite);
        }
        if (!ensure_locked()) {
            return abort_with(InputSyncOutcome::LockError);
        }
        std::memcpy(mapped_u8 + off, &sbits, sizeof(sbits));
        shadow[i] = sbits;
        tail_changed = true;
    }
    if (tail_changed) {
        ++changed_chunks;
    }

    if (locked && !unlock_fn()) {
        state.invalidate();
        return InputSyncOutcome::UnlockError;
    }

    const size_t total_chunks = ((total_elems - 1u) / 16u) + 1u;
    if (changed_chunks > total_chunks / 2u) {
        if (++state.high_churn_streak >= kSparseInputHighChurnLimit) {
            state.disable();
        }
    } else {
        state.high_churn_streak = 0u;
    }
    return InputSyncOutcome::Ok;
}

// Optional TensorBuffer pre-registration lifecycle helpers:
//   - Requires BOTH `Register` and `Unregister` symbols to be resolved; missing either
//     symbol gracefully skips pre-registration (zero hard link dependency on newer LiteRT
//     APIs).
//   - Partial registration failure atomically rolls back all previously registered buffers;
//     any buffer whose unregister fails is marked `UnregisterFailedDeferDestroy`.
//   - Teardown unregisters `Registered` buffers, destroys non-deferred buffers, destroys
//     the compiled model, and ONLY THEN destroys `UnregisterFailedDeferDestroy` buffers
//     (strictly after `DestroyCompiledModel` and before `DestroyModel`/`DestroyEnvironment`,
//     eliminating UAF when unregister fails).
enum class BufferRegState : uint8_t {
    NotRegistered = 0u,
    Registered = 1u,
    UnregisterFailedDeferDestroy = 2u,
};

template <typename BufferHandle, typename RegisterFn, typename UnregisterFn>
inline bool register_tensor_buffers_paired(
    bool                             has_paired_api,
    const std::vector<BufferHandle>& in_buffers,
    std::vector<BufferRegState>&     in_states,
    const std::vector<BufferHandle>& out_buffers,
    std::vector<BufferRegState>&     out_states,
    RegisterFn&&                     register_fn,
    UnregisterFn&&                   unregister_fn
) {
    in_states.assign(in_buffers.size(), BufferRegState::NotRegistered);
    out_states.assign(out_buffers.size(), BufferRegState::NotRegistered);
    if (!has_paired_api) {
        return false;
    }

    auto rollback_registered = [&]() {
        for (size_t i = in_buffers.size(); i-- > 0u;) {
            if (in_states[i] == BufferRegState::Registered && in_buffers[i] != nullptr) {
                in_states[i] = unregister_fn(in_buffers[i])
                    ? BufferRegState::NotRegistered
                    : BufferRegState::UnregisterFailedDeferDestroy;
            }
        }
        for (size_t i = out_buffers.size(); i-- > 0u;) {
            if (out_states[i] == BufferRegState::Registered && out_buffers[i] != nullptr) {
                out_states[i] = unregister_fn(out_buffers[i])
                    ? BufferRegState::NotRegistered
                    : BufferRegState::UnregisterFailedDeferDestroy;
            }
        }
    };

    for (size_t i = 0u; i < in_buffers.size(); ++i) {
        if (in_buffers[i] == nullptr) continue;
        if (!register_fn(in_buffers[i])) {
            rollback_registered();
            return false;
        }
        in_states[i] = BufferRegState::Registered;
    }
    for (size_t i = 0u; i < out_buffers.size(); ++i) {
        if (out_buffers[i] == nullptr) continue;
        if (!register_fn(out_buffers[i])) {
            rollback_registered();
            return false;
        }
        out_states[i] = BufferRegState::Registered;
    }
    return true;
}

template <
    typename BufferHandle,
    typename UnregisterFn,
    typename DestroyBufFn,
    typename DestroyCompiledFn,
    typename DestroyModelFn,
    typename DestroyEnvFn>
inline void teardown_compiled_and_tensor_buffers(
    bool                         has_compiled,
    bool                         has_unregister_api,
    std::vector<BufferHandle>&   in_buffers,
    std::vector<BufferRegState>& in_states,
    std::vector<BufferHandle>&   out_buffers,
    std::vector<BufferRegState>& out_states,
    UnregisterFn&&               unregister_fn,
    DestroyBufFn&&               destroy_buf_fn,
    DestroyCompiledFn&&          destroy_compiled_fn,
    DestroyModelFn&&             destroy_model_fn,
    DestroyEnvFn&&               destroy_env_fn
) noexcept {
    auto unregister_vec = [&](std::vector<BufferHandle>& bufs, std::vector<BufferRegState>& states) {
        for (size_t i = 0u; i < bufs.size(); ++i) {
            if (bufs[i] == nullptr || i >= states.size()) continue;
            if (states[i] == BufferRegState::Registered) {
                if (has_compiled && has_unregister_api && unregister_fn(bufs[i])) {
                    states[i] = BufferRegState::NotRegistered;
                } else if (has_compiled) {
                    states[i] = BufferRegState::UnregisterFailedDeferDestroy;
                } else {
                    states[i] = BufferRegState::NotRegistered;
                }
            }
        }
    };
    auto destroy_matching = [&](std::vector<BufferHandle>& bufs,
                                std::vector<BufferRegState>& states,
                                bool deferred_only) {
        for (size_t i = 0u; i < bufs.size(); ++i) {
            if (bufs[i] == nullptr) continue;
            const bool is_deferred =
                (i < states.size() && states[i] == BufferRegState::UnregisterFailedDeferDestroy);
            if (is_deferred == deferred_only) {
                destroy_buf_fn(bufs[i]);
                bufs[i] = nullptr;
            }
        }
    };

    unregister_vec(in_buffers, in_states);
    unregister_vec(out_buffers, out_states);
    destroy_matching(in_buffers, in_states, /*deferred_only=*/false);
    destroy_matching(out_buffers, out_states, /*deferred_only=*/false);
    destroy_compiled_fn();
    destroy_matching(in_buffers, in_states, /*deferred_only=*/true);
    destroy_matching(out_buffers, out_states, /*deferred_only=*/true);
    destroy_model_fn();
    destroy_env_fn();
}

enum class OutputCommitOutcome {
    Ok,
    SizeInsufficient,
    LockError,
    NullMapped,
    NonFinite,
    UnlockError,
};

// Zero-double-copy transactional output commit:
//   Pass 1 (pre-commit): verify capacity, lock all outputs (Read), and validate finiteness
//           of EVERY output BEFORE mutating any caller output buffer. Any failure here
//           (SizeInsufficient, LockError, NullMapped, NonFinite) leaves ALL caller output
//           buffers untouched and unlocks every buffer locked so far.
//   Pass 2 (commit + unlock): copy directly from locked buffers into caller output buffers,
//           then unlock every locked buffer (never leaking locks even if an earlier unlock
//           fails). A post-commit UnlockError means caller buffers received finite outputs
//           prior to the unlock failure; the plugin still returns VOICE_ACCEL_ERR_RUNTIME
//           so the caller discards the failed step.
template <typename LockFn, typename UnlockFn>
inline OutputCommitOutcome commit_outputs_transactional(
    size_t                n_out_slots,
    const VoiceTensorOut* outputs,
    const uint32_t*       out_slot_map,
    const size_t*         out_copy_elems,
    const size_t*         out_packed_bytes,
    void**                out_mapped,
    LockFn&&              lock_fn,
    UnlockFn&&            unlock_fn,
    size_t*               out_failed_slot
) {
    if (out_failed_slot != nullptr) {
        *out_failed_slot = 0u;
    }
    size_t locked_count = 0u;
    struct UnlockGuard {
        std::remove_reference_t<UnlockFn>* fn;
        size_t* count;
        ~UnlockGuard() noexcept {
            for (size_t i = 0u; i < *count; ++i) {
                (void)(*fn)(i);
            }
        }
    } guard{&unlock_fn, &locked_count};

    for (size_t s = 0u; s < n_out_slots; ++s) {
        const size_t copy_elems = out_copy_elems[s];
        if (copy_elems > (std::numeric_limits<size_t>::max() / sizeof(float)) ||
            out_packed_bytes[s] < copy_elems * sizeof(float)) {
            if (out_failed_slot != nullptr) *out_failed_slot = s;
            return OutputCommitOutcome::SizeInsufficient;
        }
        void* mapped = nullptr;
        if (!lock_fn(s, &mapped)) {
            if (out_failed_slot != nullptr) *out_failed_slot = s;
            return OutputCommitOutcome::LockError;
        }
        locked_count = s + 1u;
        if (mapped == nullptr) {
            if (out_failed_slot != nullptr) *out_failed_slot = s;
            return OutputCommitOutcome::NullMapped;
        }
        if (!all_finite_f32_bytes(mapped, copy_elems)) {
            if (out_failed_slot != nullptr) *out_failed_slot = s;
            return OutputCommitOutcome::NonFinite;
        }
        out_mapped[s] = mapped;
    }

    for (size_t s = 0u; s < n_out_slots; ++s) {
        const size_t copy_elems = out_copy_elems[s];
        if (copy_elems > 0u) {
            auto& dst = outputs[out_slot_map[s]];
            std::memcpy(dst.data, out_mapped[s], copy_elems * sizeof(float));
        }
    }

    const size_t to_unlock = locked_count;
    locked_count = 0u;
    bool had_unlock_err = false;
    for (size_t s = 0u; s < to_unlock; ++s) {
        if (!unlock_fn(s) && !had_unlock_err) {
            had_unlock_err = true;
            if (out_failed_slot != nullptr) *out_failed_slot = s;
        }
    }
    return had_unlock_err ? OutputCommitOutcome::UnlockError : OutputCommitOutcome::Ok;
}

struct TensorDesc {
    std::string          name;
    bool                 is_float32 = false;
    std::vector<int64_t> shape;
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

inline bool checked_shape_numel(const std::vector<int64_t>& shape, size_t* out_numel) {
    if (out_numel == nullptr || shape.empty()) {
        return false;
    }
    size_t total = 1u;
    for (int64_t d : shape) {
        if (d <= 0 ||
            static_cast<uint64_t>(d) > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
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

inline bool validate_perf_hint(uint32_t perf_hint, std::string* err_out) {
    if (perf_hint > VOICE_PERF_ECO) {
        if (err_out) {
            *err_out = "invalid perf_hint=" + std::to_string(perf_hint) +
                       " (expected 0.." + std::to_string(VOICE_PERF_ECO) + ")";
        }
        return false;
    }
    return true;
}

inline bool validate_stateless_run_params(
    const VoiceAccelRunParams* params,
    std::string*               err_out
) {
    if (params == nullptr) {
        if (err_out) *err_out = "params is NULL";
        return false;
    }
    if (params->flags != 0u ||
        params->reserved[0] != 0u || params->reserved[1] != 0u ||
        params->reserved[2] != 0u || params->reserved[3] != 0u) {
        if (err_out) *err_out = "params.flags and params.reserved must be 0";
        return false;
    }
    if (!validate_perf_hint(params->perf_hint, err_out)) {
        return false;
    }
    if (params->seq_pos != 0u) {
        if (err_out) {
            *err_out = "stateless plugin requires params.seq_pos == 0 (got " +
                       std::to_string(params->seq_pos) + ")";
        }
        return false;
    }
    return true;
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
                if (err_out) *err_out = std::string("empty ") + side + " tensor name";
                return false;
            }
            for (size_t j = 0; j < i; ++j) {
                if (descs[j].name == d.name) {
                    if (err_out) *err_out = std::string("duplicate ") + side + " tensor '" + d.name + "'";
                    return false;
                }
            }
            if (!d.is_float32) {
                if (err_out) *err_out = std::string(side) + " tensor '" + d.name + "' must be float32";
                return false;
            }
            if (d.shape.empty() || d.shape.size() > 4u) {
                if (err_out) {
                    *err_out = std::string(side) + " tensor '" + d.name + "' rank=" +
                               std::to_string(d.shape.size()) + " out of range [1, 4]";
                }
                return false;
            }
            size_t numel = 0u;
            if (!checked_shape_numel(d.shape, &numel)) {
                if (err_out) {
                    *err_out = std::string(side) + " tensor '" + d.name +
                               "' has dynamic, zero, or overflowing shape";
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

    // Require matching batch evidence on BOTH inputs and outputs.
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

namespace detail {

template <typename Desc>
inline bool match_side(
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
            *err_out = std::string(side) + " count mismatch (got " + std::to_string(count) +
                       ", expected " + std::to_string(n_slots) + ")";
        }
        return false;
    }
    for (size_t s = 0; s < n_slots; ++s) slot_map[s] = kUnassigned;

    for (uint32_t i = 0; i < count; ++i) {
        const auto& desc = descs[i];
        if (desc.name == nullptr || desc.data == nullptr) {
            if (err_out) *err_out = std::string("NULL ") + side + " descriptor at index " + std::to_string(i);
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
            if (err_out) *err_out = std::string("unknown ") + side + " tensor '" + desc.name + "'";
            return false;
        }
        if (slot_map[slot_idx] != kUnassigned) {
            if (err_out) *err_out = std::string("duplicate ") + side + " tensor '" + desc.name + "'";
            return false;
        }

        const auto& slot = slots[slot_idx];
        if (static_cast<size_t>(desc.rank) != slot.shape.size()) {
            if (err_out) *err_out = std::string(side) + " tensor '" + slot.name + "' rank mismatch";
            return false;
        }
        size_t elems = slot.numel;
        if (!slot.batched) {
            for (size_t d = 0; d < slot.shape.size(); ++d) {
                if (static_cast<int64_t>(desc.dims[d]) != slot.shape[d]) {
                    if (err_out) *err_out = std::string(side) + " tensor '" + slot.name + "' shape mismatch";
                    return false;
                }
            }
        } else {
            const uint32_t lanes = desc.dims[0];
            if (lanes != batch_size && lanes != static_batch) {
                if (err_out) *err_out = std::string(side) + " tensor '" + slot.name + "' batch dim mismatch";
                return false;
            }
            if (*agreed_lanes == 0u) {
                *agreed_lanes = lanes;
            } else if (*agreed_lanes != lanes) {
                if (err_out) *err_out = std::string(side) + " tensor '" + slot.name + "' disagrees on batch lanes";
                return false;
            }
            for (size_t d = 1; d < slot.shape.size(); ++d) {
                if (static_cast<int64_t>(desc.dims[d]) != slot.shape[d]) {
                    if (err_out) *err_out = std::string(side) + " tensor '" + slot.name + "' trailing shape mismatch";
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

}  // namespace detail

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
    if (!detail::match_side(
            plan.inputs, plan.static_batch, batch_size, in_descs, n_in, "input",
            in_slot_map, in_copy_elems, &agreed_lanes, err_out)) {
        return false;
    }
    return detail::match_side(
        plan.outputs, plan.static_batch, batch_size, out_descs, n_out, "output",
        out_slot_map, out_copy_elems, &agreed_lanes, err_out);
}

inline std::string format_delegation_summary(
    int total_nodes,
    const std::vector<std::pair<std::string, int>>& delegated_by_accel
) {
    int non_cpu_delegated = 0;
    std::string detail;
    for (const auto& kv : delegated_by_accel) {
        if (!detail.empty()) detail += ",";
        detail += kv.first + ":" + std::to_string(kv.second);
        if (kv.first.find("Cpu") == std::string::npos &&
            kv.first.find("CPU") == std::string::npos &&
            kv.first.find("XNNPACK") == std::string::npos) {
            non_cpu_delegated += kv.second;
        }
    }
    std::string out = "delegated=" + std::to_string(non_cpu_delegated) + "/" +
                      std::to_string(total_nodes) + " nodes";
    if (!detail.empty()) {
        out += " [" + detail + "]";
    }
    return out;
}

// Resolve a safe LiteRT JIT compiler cache directory that NEVER pollutes an Android closed
// generation directory (`.../accel/<backend>/gen_<16hex>`) or a bundle directory containing
// `accel_bundle_manifest.json`.
// Rules:
//   1. If `cache_dir` ends with `/accel/<backend>/gen_<16hex>`, return
//      `<app_cache_dir>/litert_compile_cache/<gen_16hex>` (outside `accel/`).
//   2. Otherwise return empty string (omit `CompilerCacheDir` to avoid polluting bundle dirs).
inline bool is_gen_16hex_dir(const std::string& name) {
    if (name.size() != 20u || name.compare(0, 4, "gen_") != 0) return false;
    for (size_t i = 4u; i < 20u; ++i) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline bool parse_semver_like(const std::string& ver, uint32_t* out_major = nullptr, uint32_t* out_minor = nullptr) {
    if (ver.empty() || ver.size() > 64u) return false;
    auto is_digit = [](char c) { return c >= '0' && c <= '9'; };
    auto parse_u32 = [&](size_t& pos, uint32_t* dst) -> bool {
        if (pos >= ver.size() || !is_digit(ver[pos])) return false;
        uint64_t acc = 0u;
        while (pos < ver.size() && is_digit(ver[pos])) {
            acc = acc * 10u + static_cast<uint64_t>(ver[pos++] - '0');
            if (acc > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
        }
        if (dst) *dst = static_cast<uint32_t>(acc);
        return true;
    };
    auto parse_idents = [&](size_t& pos) -> bool {
        size_t seg = 0u;
        for (; pos < ver.size() && ver[pos] != '+'; ++pos) {
            const char c = ver[pos];
            if (c == '.') { if (seg == 0u) return false; seg = 0u; }
            else if (is_digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-') ++seg;
            else return false;
        }
        return seg > 0u;
    };
    size_t pos = 0u;
    if (!parse_u32(pos, out_major) || pos >= ver.size() || ver[pos++] != '.' || !parse_u32(pos, out_minor)) return false;
    if (pos < ver.size() && ver[pos] == '.' && !parse_u32(++pos, nullptr)) return false;
    if (pos < ver.size() && ver[pos] == '-' && !parse_idents(++pos)) return false;
    if (pos < ver.size() && ver[pos] == '+' && (!parse_idents(++pos) || pos != ver.size())) return false;
    return pos == ver.size();
}

inline bool is_valid_litert_version(const std::string& ver) {
    return parse_semver_like(ver);
}

inline std::string select_litert_compat_version(const std::string& runtime_ver, const char* compile_ver) {
    if (!runtime_ver.empty() && is_valid_litert_version(runtime_ver)) return runtime_ver;
    if (compile_ver != nullptr && compile_ver[0] != '\0' && is_valid_litert_version(compile_ver)) return compile_ver;
    return {};
}

inline bool parse_major_minor(const std::string& ver, uint32_t* out_major, uint32_t* out_minor) {
    return out_major != nullptr && out_minor != nullptr && parse_semver_like(ver, out_major, out_minor);
}

inline bool check_litert_version_compat(
    const std::string& manifest_ver,
    const std::string& plugin_ver,
    std::string*       err_out
) {
    uint32_t m_maj = 0u, m_min = 0u, p_maj = 0u, p_min = 0u;
    if (!parse_major_minor(manifest_ver, &m_maj, &m_min)) {
        if (err_out) *err_out = "accel_bundle_manifest.json: invalid runtime_compat.litert_version '" + manifest_ver + "'";
        return false;
    }
    if (!parse_major_minor(plugin_ver, &p_maj, &p_min)) {
        if (err_out) *err_out = "invalid plugin litert_version '" + plugin_ver + "'";
        return false;
    }
    if (m_maj != p_maj || m_min != p_min) {
        if (err_out) {
            *err_out = "accel_bundle_manifest.json: incompatible runtime_compat.litert_version '" +
                       manifest_ver + "' (plugin expects " + std::to_string(p_maj) + "." +
                       std::to_string(p_min) + ".x)";
        }
        return false;
    }
    return true;
}

inline std::string sanitize_version_tag_bounded(const std::string& raw, size_t max_len) {
    if (raw.empty() || raw.size() > max_len || raw.find("..") != std::string::npos ||
        raw.find('/') != std::string::npos || raw.find('\\') != std::string::npos) {
        return std::string();
    }
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        out.push_back(ok ? static_cast<char>(c) : '_');
    }
    if (out.empty() || out[0] == '.') return std::string();
    return out;
}

inline std::string sanitize_version_tag(const std::string& raw) {
    return sanitize_version_tag_bounded(raw, 48u);
}

namespace detail {

// POSIX `open(..., O_NOFOLLOW)` follows symlinks when the path ends with `/` or `/.`
// (or traverses `..`). Reject any non-normalized trailing slash (except `"/"`) or dot leaf.
inline bool is_safe_nofollow_dir_path(const std::string& p) noexcept {
    if (p.empty()) return false;
    if (p.size() > 1u && p.back() == '/') return false;
    if (p == "." || p == "..") return false;
    if (p.size() >= 2u && p.compare(p.size() - 2u, 2u, "/.") == 0) return false;
    if (p.size() >= 3u && p.compare(p.size() - 3u, 3u, "/..") == 0) return false;
    return true;
}

}  // namespace detail

inline bool resolve_app_cache_root_and_gen_from_cache_dir(
    const std::string& cache_dir,
    std::string*       out_app_cache_dir,
    std::string*       out_gen_name
) {
    if (out_app_cache_dir == nullptr || out_gen_name == nullptr) {
        return false;
    }
    out_app_cache_dir->clear();
    out_gen_name->clear();
    // Strip trailing slashes.
    std::string cur = cache_dir;
    while (cur.size() > 1u && cur.back() == '/') {
        cur.pop_back();
    }
    auto split_last = [](std::string p) -> std::pair<std::string, std::string> {
        while (p.size() > 1u && p.back() == '/') {
            p.pop_back();
        }
        const size_t slash = p.rfind('/');
        if (slash == std::string::npos) return {"", p};
        if (slash == 0) return {"/", p.substr(1)};
        std::string parent = p.substr(0, slash);
        while (parent.size() > 1u && parent.back() == '/') {
            parent.pop_back();
        }
        return {parent, p.substr(slash + 1)};
    };
    const auto [parent1, gen_name] = split_last(cur);
    if (!is_gen_16hex_dir(gen_name) || parent1.empty()) {
        return false;
    }
    const auto [parent2, backend_name] = split_last(parent1);
    if (backend_name.empty() || backend_name == "." || backend_name == ".." || parent2.empty()) {
        return false;
    }
    const auto [app_cache_dir, accel_name] = split_last(parent2);
    if (accel_name != "accel" || !detail::is_safe_nofollow_dir_path(app_cache_dir)) {
        return false;
    }
    *out_app_cache_dir = app_cache_dir;
    *out_gen_name = gen_name;
    return true;
}

inline std::string sha256_bytes_hex(const uint8_t* data, size_t len);

// Fold an optional compile-options payload (e.g. MediaTek TOML) into the LiteRT compile
// cache key tag so any change in compiler flags lands in a distinct cache directory
// without ever reusing stale compiled artifacts. Preserves `sanitize_version_tag`'s
// 48-char bound even for long prerelease `base_cache_key_tag` values (37..128 chars).
inline std::string make_compile_cache_key_tag(
    const std::string& base_cache_key_tag,
    const char*        compile_options_toml
) {
    if (compile_options_toml == nullptr || compile_options_toml[0] == '\0') {
        return sanitize_version_tag(base_cache_key_tag);
    }
    const std::string base = sanitize_version_tag_bounded(base_cache_key_tag, 128u);
    if (base.empty()) {
        return std::string();
    }
    const size_t toml_len = std::strlen(compile_options_toml);
    const std::string opt_hash8 = sha256_bytes_hex(
        reinterpret_cast<const uint8_t*>(compile_options_toml), toml_len).substr(0, 8u);
    if (base.size() + 12u <= 48u) {
        return base + "_opt" + opt_hash8;
    }
    const std::string combined = base + "\n" + std::string(compile_options_toml, toml_len);
    const std::string combined_hash16 = sha256_bytes_hex(
        reinterpret_cast<const uint8_t*>(combined.data()), combined.size()).substr(0, 16u);
    return "k_" + combined_hash16 + "_opt" + opt_hash8;
}

inline std::string resolve_litert_compile_cache_dir(
    const std::string& cache_dir,
    const std::string& litert_version_tag,
    const std::string& subgraph_id
) {
    const std::string ver_tag = sanitize_version_tag(litert_version_tag);
    std::string app_cache_dir;
    std::string gen_name;
    if (ver_tag.empty() || !is_safe_subgraph_id(subgraph_id) ||
        !resolve_app_cache_root_and_gen_from_cache_dir(cache_dir, &app_cache_dir, &gen_name)) {
        return std::string();
    }
    return voice_qnn::join_path_simple(
        voice_qnn::join_path_simple(
            voice_qnn::join_path_simple(app_cache_dir, "litert_compile_cache"),
            ver_tag + "_" + gen_name),
        subgraph_id);
}

// Resolve `<app_cache_dir>/litert_vendor_dispatch/<ver_tag>_<vendor_slug>_<rdir_hash16>`
// (sibling to `litert_compile_cache`, never inside `accel/` or `litert_compile_cache/`) so
// LiteRT 2.5.0 sees only the active vendor's Dispatch & CompilerPlugin libraries via symlink
// isolation, and distinct canonical `runtime_dir` paths never collide on the same staging leaf.
inline std::string resolve_litert_vendor_dispatch_dir(
    const std::string& cache_dir,
    const std::string& litert_version_tag,
    NpuVendor          vendor,
    const std::string& canonical_runtime_dir
) {
    const char* slug = vendor_slug(vendor);
    if (slug == nullptr || slug[0] == '\0' || canonical_runtime_dir.empty() ||
        canonical_runtime_dir[0] != '/') {
        return std::string();
    }
    const std::string ver_tag = sanitize_version_tag(litert_version_tag);
    std::string app_cache_dir;
    std::string gen_name;
    if (ver_tag.empty() ||
        !resolve_app_cache_root_and_gen_from_cache_dir(cache_dir, &app_cache_dir, &gen_name)) {
        return std::string();
    }
    const std::string rdir_hash16 =
        sha256_bytes_hex(
            reinterpret_cast<const uint8_t*>(canonical_runtime_dir.data()),
            canonical_runtime_dir.size())
            .substr(0, 16u);
    return voice_qnn::join_path_simple(
        voice_qnn::join_path_simple(app_cache_dir, "litert_vendor_dispatch"),
        ver_tag + "_" + slug + "_" + rdir_hash16);
}

inline bool canonicalize_dir_path(
    const std::string& path,
    std::string*       out_real,
    std::string*       err_out
) {
    if (out_real == nullptr) {
        if (err_out) *err_out = "canonicalize_dir_path: NULL out_real";
        return false;
    }
    out_real->clear();
    if (path.empty()) {
        if (err_out) *err_out = "canonicalize_dir_path: empty path";
        return false;
    }
    char* raw_real = ::realpath(path.c_str(), nullptr);
    if (raw_real == nullptr) {
        const int saved_errno = errno;
        if (err_out) {
            *err_out = "realpath failed for runtime_dir '" + path +
                       "': " + std::strerror(saved_errno);
        }
        return false;
    }
    std::unique_ptr<char, decltype(&std::free)> real_guard(raw_real, &std::free);
    *out_real = raw_real;
    return true;
}

struct ScopedDir {
    DIR* dir = nullptr;
    explicit ScopedDir(DIR* d) noexcept : dir(d) {}
    ~ScopedDir() noexcept {
        if (dir != nullptr) ::closedir(dir);
    }
    ScopedDir(const ScopedDir&) = delete;
    ScopedDir& operator=(const ScopedDir&) = delete;
};

inline bool read_symlink_target_at(
    int          dir_fd,
    const char*  name,
    off_t        size_hint,
    std::string* out_target
) {
    if (name == nullptr || name[0] == '\0' || out_target == nullptr) return false;
    out_target->clear();
    size_t cap = (size_hint > 0) ? (static_cast<size_t>(size_hint) + 2u) : 256u;
    if (cap < 256u) cap = 256u;
    constexpr size_t kMaxCap = 65536u;
    while (cap <= kMaxCap) {
        out_target->assign(cap, '\0');
        const ssize_t n = ::readlinkat(dir_fd, name, out_target->data(), out_target->size());
        if (n < 0) {
            out_target->clear();
            return false;
        }
        if (static_cast<size_t>(n) < out_target->size()) {
            out_target->resize(static_cast<size_t>(n));
            return true;
        }
        if (cap == kMaxCap) {
            out_target->clear();
            return false;
        }
        cap = std::min(cap * 2u, kMaxCap);
    }
    return false;
}

// Non-recursively scan `runtime_dir` for LiteRT vendor dispatch/compiler plugin libraries or any
// subdirectory / directory-or-dangling symlink (since LiteRT's `FindLiteRtSharedLibs` walks
// subdirectories and symlinks recursively).
// Requires `active_vendor != NpuVendor::None` (fails closed otherwise).
// Sets `*out_has_conflict = true` if:
//   (i)  any non-`.`/`..` entry is a directory, or a symlink that is broken/looping or points
//        to a directory (forcing isolation into a strictly flat single-vendor staging dir); OR
//   (ii) any matching vendor plugin file is not one of `active_vendor`'s dispatch/compiler
//        filenames.
inline bool inspect_runtime_dir_vendor_conflict(
    const std::string& runtime_dir,
    NpuVendor          active_vendor,
    bool*              out_has_conflict,
    std::string*       err_out
) {
    if (out_has_conflict == nullptr) {
        if (err_out) *err_out = "inspect_runtime_dir_vendor_conflict: NULL out_has_conflict";
        return false;
    }
    *out_has_conflict = false;
    const char* want_dispatch = vendor_dispatch_lib_name(active_vendor);
    const char* want_compiler = vendor_compiler_plugin_lib_name(active_vendor);
    if (want_dispatch == nullptr || want_compiler == nullptr) {
        if (err_out) {
            *err_out = "inspect_runtime_dir_vendor_conflict: unrecognized active_vendor";
        }
        return false;
    }
    if (runtime_dir.empty()) {
        if (err_out) *err_out = "inspect_runtime_dir_vendor_conflict: empty runtime_dir";
        return false;
    }
    ScopedDir dir(::opendir(runtime_dir.c_str()));
    if (dir.dir == nullptr) {
        const int saved_errno = errno;
        if (err_out) {
            *err_out = "opendir failed for runtime_dir '" + runtime_dir +
                       "': " + std::strerror(saved_errno);
        }
        return false;
    }
    const int dir_fd = ::dirfd(dir.dir);
    if (dir_fd < 0) {
        const int saved_errno = errno;
        if (err_out) {
            *err_out = "dirfd failed for runtime_dir '" + runtime_dir +
                       "': " + std::strerror(saved_errno);
        }
        return false;
    }

    while (true) {
        errno = 0;
        const struct dirent* entry = ::readdir(dir.dir);
        if (entry == nullptr) {
            if (errno != 0) {
                const int saved_errno = errno;
                if (err_out) {
                    *err_out = "readdir failed for runtime_dir '" + runtime_dir +
                               "': " + std::strerror(saved_errno);
                }
                return false;
            }
            break;
        }
        const char* dname = entry->d_name;
        if (std::strcmp(dname, ".") == 0 || std::strcmp(dname, "..") == 0) {
            continue;
        }
        struct stat lst {};
        if (::fstatat(dir_fd, dname, &lst, AT_SYMLINK_NOFOLLOW) != 0) {
            const int saved_errno = errno;
            if (err_out) {
                *err_out = "fstatat failed for runtime_dir entry '" +
                           voice_qnn::join_path_simple(runtime_dir, dname) +
                           "': " + std::strerror(saved_errno);
            }
            return false;
        }
        if (S_ISDIR(lst.st_mode)) {
            *out_has_conflict = true;
            return true;
        }
        if (S_ISLNK(lst.st_mode)) {
            struct stat st {};
            const int stat_rc = ::fstatat(dir_fd, dname, &st, 0);
            if (stat_rc != 0 || S_ISDIR(st.st_mode)) {
                *out_has_conflict = true;
                return true;
            }
        }
        const std::string name(dname);
        if (!is_litert_vendor_plugin_filename(name)) {
            continue;
        }
        if (name != want_dispatch && name != want_compiler) {
            *out_has_conflict = true;
            return true;
        }
    }
    return true;
}

inline std::string sha256_bytes_hex(const uint8_t* data, size_t len) {
    voice_qnn::Sha256 h;
    if (len > 0 && data != nullptr) {
        h.update(data, len);
    }
    return h.final_hex(64);
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ~ScopedFd() noexcept {
        if (fd >= 0) ::close(fd);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&& other) noexcept : fd(other.fd) {
        other.fd = -1;
    }
    ScopedFd& operator=(ScopedFd&& other) noexcept {
        if (this != &other) {
            if (fd >= 0) ::close(fd);
            fd = other.fd;
            other.fd = -1;
        }
        return *this;
    }
};

struct ScopedFlock {
    int fd = -1;
    explicit ScopedFlock(int f) noexcept : fd(f) {}
    ~ScopedFlock() noexcept {
        if (fd >= 0) {
            (void)::flock(fd, LOCK_UN);
            ::close(fd);
        }
    }
    ScopedFlock(const ScopedFlock&) = delete;
    ScopedFlock& operator=(const ScopedFlock&) = delete;
};

inline void remove_flat_dir_best_effort(int parent_fd, const char* dir_name) noexcept {
    if (parent_fd < 0 || dir_name == nullptr || dir_name[0] == '\0') {
        return;
    }
    constexpr int kDirOpenFlags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    const int raw_fd = ::openat(parent_fd, dir_name, kDirOpenFlags);
    if (raw_fd >= 0) {
        ScopedFd dir_fd(raw_fd);
        const int dup_fd = ::dup(dir_fd.fd);
        if (dup_fd >= 0) {
            DIR* raw_dir = ::fdopendir(dup_fd);
            if (raw_dir != nullptr) {
                ScopedDir dir(raw_dir);
                ::rewinddir(dir.dir);
                while (true) {
                    errno = 0;
                    const struct dirent* entry = ::readdir(dir.dir);
                    if (entry == nullptr) break;
                    const char* dname = entry->d_name;
                    if (std::strcmp(dname, ".") == 0 || std::strcmp(dname, "..") == 0) {
                        continue;
                    }
                    struct stat st {};
                    if (::fstatat(dir_fd.fd, dname, &st, AT_SYMLINK_NOFOLLOW) == 0 &&
                        !S_ISDIR(st.st_mode)) {
                        (void)::unlinkat(dir_fd.fd, dname, 0);
                    }
                }
            } else {
                ::close(dup_fd);
            }
        }
    }
    (void)::unlinkat(parent_fd, dir_name, AT_REMOVEDIR);
}

inline uint64_t next_staging_seq() noexcept {
    static std::atomic<uint64_t> g_seq{0u};
    return g_seq.fetch_add(1u, std::memory_order_relaxed);
}

namespace detail {

#if defined(__linux__) && defined(SYS_renameat2)
#ifndef RENAME_EXCHANGE
inline constexpr unsigned int kRenameExchangeFlag = 2u;
#else
inline constexpr unsigned int kRenameExchangeFlag = static_cast<unsigned int>(RENAME_EXCHANGE);
#endif
#endif

struct VendorReconcileOps {
    int (*symlinkat_fn)(const char* target, int newdirfd, const char* linkpath) = nullptr;
    int (*renameat_fn)(int olddirfd, const char* oldpath, int newdirfd, const char* newpath) = nullptr;
    int (*exchange_dir_fn)(int dirfd, const char* tmp_name, const char* leaf_name) = nullptr;
};

inline int default_symlinkat(const char* target, int newdirfd, const char* linkpath) noexcept {
    return ::symlinkat(target, newdirfd, linkpath);
}

inline int default_renameat(
    int olddirfd, const char* oldpath, int newdirfd, const char* newpath
) noexcept {
    return ::renameat(olddirfd, oldpath, newdirfd, newpath);
}

inline int default_exchange_dir(int dirfd, const char* tmp_name, const char* leaf_name) noexcept {
#if defined(__linux__) && defined(SYS_renameat2)
    return static_cast<int>(
        ::syscall(SYS_renameat2, dirfd, tmp_name, dirfd, leaf_name, kRenameExchangeFlag));
#else
    (void)dirfd;
    (void)tmp_name;
    (void)leaf_name;
    errno = ENOSYS;
    return -1;
#endif
}

inline VendorReconcileOps default_vendor_reconcile_ops() noexcept {
    return VendorReconcileOps{
        &default_symlinkat,
        &default_renameat,
        &default_exchange_dir,
    };
}

// Core implementation parameterized by `VendorReconcileOps` so fault-injection tests exercise
// the exact production code paths with zero dead wrappers.
inline bool reconcile_vendor_library_dir_with_ops(
    const std::string&        runtime_dir,
    const std::string&        staging_dir,
    NpuVendor                 active_vendor,
    const VendorReconcileOps& ops,
    std::string*              err_out
) {
    if (ops.symlinkat_fn == nullptr || ops.renameat_fn == nullptr || ops.exchange_dir_fn == nullptr) {
        if (err_out) *err_out = "reconcile_vendor_library_dir: NULL ops function pointer";
        return false;
    }
    const char* dispatch_lib = vendor_dispatch_lib_name(active_vendor);
    const char* compiler_lib = vendor_compiler_plugin_lib_name(active_vendor);
    if (dispatch_lib == nullptr || compiler_lib == nullptr) {
        if (err_out) *err_out = "reconcile_vendor_library_dir: unrecognized active_vendor";
        return false;
    }

    std::string real_rdir;
    if (!canonicalize_dir_path(runtime_dir, &real_rdir, err_out)) {
        return false;
    }

    const std::string dispatch_target = voice_qnn::join_path_simple(real_rdir, dispatch_lib);
    if (!voice_qnn::file_readable_regular(dispatch_target)) {
        if (err_out) {
            *err_out = "required vendor dispatch library missing or unreadable: " + dispatch_target;
        }
        return false;
    }
    const std::string compiler_target = voice_qnn::join_path_simple(real_rdir, compiler_lib);
    const bool has_compiler = voice_qnn::file_readable_regular(compiler_target);

    std::string clean_staging = staging_dir;
    while (clean_staging.size() > 1u && clean_staging.back() == '/') {
        clean_staging.pop_back();
    }
    const size_t slash = clean_staging.rfind('/');
    if (slash == std::string::npos || slash == 0u) {
        if (err_out) *err_out = "invalid vendor staging_dir: " + staging_dir;
        return false;
    }
    const std::string parent_dir = clean_staging.substr(0, slash);
    const std::string leaf_name = clean_staging.substr(slash + 1u);
    if (leaf_name.empty() || leaf_name == "." || leaf_name == "..") {
        if (err_out) *err_out = "invalid vendor staging_dir leaf: " + staging_dir;
        return false;
    }

    // Pre-allocate ALL strings and buffers BEFORE any mutating filesystem call so cleanup
    // paths never allocate.
    const std::string lock_name = "." + leaf_name + ".lock";
    std::string tmp_buf(leaf_name.size() + 64u, '\0');
    std::vector<std::pair<std::string, std::string>> expected;
    expected.reserve(2u);
    expected.emplace_back(dispatch_lib, dispatch_target);
    if (has_compiler) {
        expected.emplace_back(compiler_lib, compiler_target);
    }
    std::string verify_buf;
    verify_buf.reserve(4096u);

    auto find_expected_target = [&](const char* name) -> const std::string* {
        for (const auto& kv : expected) {
            if (kv.first == name) return &kv.second;
        }
        return nullptr;
    };

    constexpr int kDirOpenFlags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    int raw_parent_fd = ::open(parent_dir.c_str(), kDirOpenFlags);
    if (raw_parent_fd < 0 && errno == ENOENT) {
        if (::mkdir(parent_dir.c_str(), 0700) != 0 && errno != EEXIST) {
            const int saved_errno = errno;
            if (err_out) {
                *err_out = "mkdir failed for vendor parent dir '" + parent_dir +
                           "': " + std::strerror(saved_errno);
            }
            return false;
        }
        raw_parent_fd = ::open(parent_dir.c_str(), kDirOpenFlags);
    }
    if (raw_parent_fd < 0) {
        const int saved_errno = errno;
        if (err_out) {
            *err_out = "open failed for vendor parent dir '" + parent_dir +
                       "': " + std::strerror(saved_errno);
        }
        return false;
    }
    ScopedFd parent_fd(raw_parent_fd);
    struct stat pst {};
    if (::fstat(parent_fd.fd, &pst) != 0 || !S_ISDIR(pst.st_mode)) {
        if (err_out) {
            *err_out = "vendor parent path is not a real directory: " + parent_dir;
        }
        return false;
    }

    // Cross-process exclusive advisory lock stored in parent_dir (never inside leaf_name).
    const int raw_lock_fd = ::openat(
        parent_fd.fd, lock_name.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (raw_lock_fd < 0) {
        const int saved_errno = errno;
        if (err_out) {
            *err_out = "openat failed for vendor lock file '" +
                       voice_qnn::join_path_simple(parent_dir, lock_name) +
                       "': " + std::strerror(saved_errno);
        }
        return false;
    }
    ScopedFd lock_fd_check(raw_lock_fd);
    struct stat lock_st {};
    if (::fstat(lock_fd_check.fd, &lock_st) != 0 || !S_ISREG(lock_st.st_mode)) {
        if (err_out) {
            *err_out = "vendor lock path is not a regular file: " +
                       voice_qnn::join_path_simple(parent_dir, lock_name);
        }
        return false;
    }
    while (::flock(lock_fd_check.fd, LOCK_EX) != 0) {
        if (errno != EINTR) {
            const int saved_errno = errno;
            if (err_out) {
                *err_out = "flock failed for vendor lock file '" +
                           voice_qnn::join_path_simple(parent_dir, lock_name) +
                           "': " + std::strerror(saved_errno);
            }
            return false;
        }
    }
    const int locked_raw = lock_fd_check.fd;
    lock_fd_check.fd = -1;
    ScopedFlock lock_guard(locked_raw);

    // Fast-path check under the lock: inspect existing `leaf_name` without touching disk.
    bool leaf_existed = false;
    {
        const int raw_leaf_fd = ::openat(parent_fd.fd, leaf_name.c_str(), kDirOpenFlags);
        if (raw_leaf_fd >= 0) {
            ScopedFd leaf_fd(raw_leaf_fd);
            struct stat lst {};
            if (::fstat(leaf_fd.fd, &lst) != 0 || !S_ISDIR(lst.st_mode)) {
                if (err_out) {
                    *err_out = "vendor staging path is not a real directory: " + clean_staging;
                }
                return false;
            }
            const int dup_fd = ::dup(leaf_fd.fd);
            if (dup_fd < 0) {
                const int saved_errno = errno;
                if (err_out) {
                    *err_out = "dup failed for vendor staging dir '" + clean_staging +
                               "': " + std::strerror(saved_errno);
                }
                return false;
            }
            DIR* raw_dir = ::fdopendir(dup_fd);
            if (raw_dir == nullptr) {
                const int saved_errno = errno;
                ::close(dup_fd);
                if (err_out) {
                    *err_out = "fdopendir failed for vendor staging dir '" + clean_staging +
                               "': " + std::strerror(saved_errno);
                }
                return false;
            }
            ScopedDir dir(raw_dir);
            ::rewinddir(dir.dir);
            size_t matched_expected = 0u;
            bool has_mismatch = false;
            while (true) {
                errno = 0;
                const struct dirent* entry = ::readdir(dir.dir);
                if (entry == nullptr) {
                    if (errno != 0) {
                        const int saved_errno = errno;
                        if (err_out) {
                            *err_out = "readdir failed for vendor staging dir '" + clean_staging +
                                       "': " + std::strerror(saved_errno);
                        }
                        return false;
                    }
                    break;
                }
                const char* dname = entry->d_name;
                if (std::strcmp(dname, ".") == 0 || std::strcmp(dname, "..") == 0) {
                    continue;
                }
                struct stat st {};
                if (::fstatat(leaf_fd.fd, dname, &st, AT_SYMLINK_NOFOLLOW) != 0) {
                    const int saved_errno = errno;
                    if (err_out) {
                        *err_out = "fstatat failed for staging entry '" +
                                   voice_qnn::join_path_simple(clean_staging, dname) +
                                   "': " + std::strerror(saved_errno);
                    }
                    return false;
                }
                if (S_ISDIR(st.st_mode)) {
                    if (err_out) {
                        *err_out = "unexpected subdirectory inside vendor staging_dir: " +
                                   voice_qnn::join_path_simple(clean_staging, dname);
                    }
                    return false;
                }
                if (!S_ISLNK(st.st_mode) && !S_ISREG(st.st_mode)) {
                    if (err_out) {
                        *err_out = "unexpected non-regular entry inside vendor staging_dir: " +
                                   voice_qnn::join_path_simple(clean_staging, dname);
                    }
                    return false;
                }
                const std::string* want_target = find_expected_target(dname);
                if (want_target == nullptr || !S_ISLNK(st.st_mode)) {
                    has_mismatch = true;
                    continue;
                }
                if (!read_symlink_target_at(leaf_fd.fd, dname, st.st_size, &verify_buf) ||
                    verify_buf != *want_target) {
                    has_mismatch = true;
                    continue;
                }
                ++matched_expected;
            }
            if (!has_mismatch && matched_expected == expected.size()) {
                return true;
            }
            leaf_existed = true;
        } else if (errno == ENOENT) {
            leaf_existed = false;
        } else {
            const int saved_errno = errno;
            if (err_out) {
                *err_out = "openat failed for vendor staging dir '" + clean_staging +
                           "': " + std::strerror(saved_errno);
            }
            return false;
        }
    }

    // Strictly noexcept RAII guards storing only raw pointers/fds/scalars (zero heap alloc).
    struct TempDirGuard {
        int parent_fd = -1;
        int tmp_fd = -1;
        const char* tmp_name = nullptr;
        const std::pair<std::string, std::string>* expected_data = nullptr;
        size_t created_count = 0u;
        bool active = false;

        ~TempDirGuard() noexcept {
            if (active) {
                if (tmp_fd >= 0) {
                    for (size_t i = 0u; i < created_count; ++i) {
                        (void)::unlinkat(tmp_fd, expected_data[i].first.c_str(), 0);
                    }
                }
                if (tmp_fd >= 0) {
                    (void)::close(tmp_fd);
                    tmp_fd = -1;
                }
                if (parent_fd >= 0 && tmp_name != nullptr && tmp_name[0] != '\0') {
                    (void)::unlinkat(parent_fd, tmp_name, AT_REMOVEDIR);
                }
            } else if (tmp_fd >= 0) {
                (void)::close(tmp_fd);
                tmp_fd = -1;
            }
        }
    } tmp_guard{parent_fd.fd, -1, tmp_buf.c_str(), expected.data(), 0u, false};

    const unsigned long pid_ul = static_cast<unsigned long>(::getpid());
    bool tmp_created = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        const int n = std::snprintf(
            tmp_buf.data(), tmp_buf.size(), ".tmp_%s_%lu_%llu",
            leaf_name.c_str(), pid_ul, static_cast<unsigned long long>(next_staging_seq()));
        if (n <= 0 || static_cast<size_t>(n) >= tmp_buf.size()) {
            errno = ENAMETOOLONG;
            break;
        }
        if (::mkdirat(parent_fd.fd, tmp_buf.c_str(), 0700) == 0) {
            tmp_guard.active = true;
            tmp_created = true;
            break;
        }
        if (errno != EEXIST) {
            break;
        }
    }
    if (!tmp_created) {
        const int saved_errno = errno;
        if (err_out) {
            *err_out = "mkdirat failed for temp vendor staging dir under '" + parent_dir +
                       "': " + std::strerror(saved_errno);
        }
        return false;
    }

    const int raw_tmp_fd = ::openat(parent_fd.fd, tmp_buf.c_str(), kDirOpenFlags);
    if (raw_tmp_fd < 0) {
        const int saved_errno = errno;
        if (err_out) {
            *err_out = "openat failed for temp vendor staging dir '" +
                       voice_qnn::join_path_simple(parent_dir, tmp_buf.c_str()) +
                       "': " + std::strerror(saved_errno);
        }
        return false;
    }
    tmp_guard.tmp_fd = raw_tmp_fd;

    struct stat tst {};
    if (::fstat(tmp_guard.tmp_fd, &tst) != 0 || !S_ISDIR(tst.st_mode)) {
        if (err_out) {
            *err_out = "temp vendor staging path is not a real directory: " +
                       voice_qnn::join_path_simple(parent_dir, tmp_buf.c_str());
        }
        return false;
    }

    for (size_t i = 0u; i < expected.size(); ++i) {
        const char* lib_name = expected[i].first.c_str();
        const std::string& want_target = expected[i].second;
        if (ops.symlinkat_fn(want_target.c_str(), tmp_guard.tmp_fd, lib_name) != 0) {
            const int saved_errno = errno;
            if (err_out) {
                *err_out = "symlinkat failed for temp '" + expected[i].first + "' -> '" +
                           want_target + "': " + std::strerror(saved_errno);
            }
            return false;
        }
        tmp_guard.created_count = i + 1u;

        struct stat st {};
        if (::fstatat(tmp_guard.tmp_fd, lib_name, &st, AT_SYMLINK_NOFOLLOW) != 0 ||
            !S_ISLNK(st.st_mode) ||
            !read_symlink_target_at(tmp_guard.tmp_fd, lib_name, st.st_size, &verify_buf) ||
            verify_buf != want_target) {
            if (err_out) {
                *err_out = "symlink verification failed in temp vendor staging dir for '" +
                           expected[i].first + "'";
            }
            return false;
        }
    }

    if (!leaf_existed) {
        if (ops.renameat_fn(parent_fd.fd, tmp_buf.c_str(), parent_fd.fd, leaf_name.c_str()) != 0) {
            const int saved_errno = errno;
            if (err_out) {
                *err_out = "renameat(publish) failed for vendor staging dir '" + clean_staging +
                           "': " + std::strerror(saved_errno);
            }
            return false;
        }
        tmp_guard.active = false;
        return true;
    }

    // Single-syscall atomic RENAME_EXCHANGE on Linux/Android (zero missing-path window).
    // Fail closed without touching `leaf_name` if unsupported or failing.
    if (ops.exchange_dir_fn(parent_fd.fd, tmp_buf.c_str(), leaf_name.c_str()) != 0) {
        const int ex_errno = errno;
        if (err_out) {
            *err_out = "renameat2(RENAME_EXCHANGE) failed for vendor staging dir '" +
                       clean_staging + "': " + std::strerror(ex_errno);
        }
        return false;
    }
    tmp_guard.active = false;
    // `tmp_buf` now holds the old stale directory; remove its entries and rmdir it.
    remove_flat_dir_best_effort(parent_fd.fd, tmp_buf.c_str());
    return true;
}

}  // namespace detail

// Reconcile an isolated vendor-specific staging directory containing ONLY symlinks to
// `active_vendor`'s dispatch library (required) and compiler plugin library (optional) in
// `realpath(runtime_dir)`.
//
// Concurrency & atomicity guarantees:
//   - Acquires a cross-process exclusive `flock` on `<parent_dir>/.<leaf_name>.lock` (stored
//     in `parent_dir`, NEVER inside `leaf_name`, so LiteRT never scans it).
//   - Fast-path returns immediately without disk mutation when `leaf_name` already contains
//     only the exact expected symlinks.
//   - On cold create or stale repair, populates a private temp dir `.tmp_<leaf>_<pid>_<seq>`,
//     verifies every symlink with `readlinkat`, and publishes atomically via `renameat`
//     (cold create) or `renameat2(RENAME_EXCHANGE)` (stale repair, failing closed without
//     touching `leaf_name` if unavailable). Strictly `noexcept` `TempDirGuard` removes `.tmp_*`
//     on any failure.
//   - All directory operations use dirfd + `*at` syscalls with `O_DIRECTORY | O_NOFOLLOW |
//     O_CLOEXEC`. Fails closed if parent, lock, or staging dir is a symlink/non-dir, if the
//     required dispatch lib is missing, or if any subdirectory / non-regular entry exists
//     inside `staging_dir`.
inline bool reconcile_vendor_library_dir(
    const std::string& runtime_dir,
    const std::string& staging_dir,
    NpuVendor          active_vendor,
    std::string*       err_out
) {
    return detail::reconcile_vendor_library_dir_with_ops(
        runtime_dir, staging_dir, active_vendor, detail::default_vendor_reconcile_ops(), err_out);
}

class MappedFile;

inline bool map_regular_file_nofollow(
    const std::string& path,
    size_t             max_bytes,
    MappedFile*        out_map,
    std::string*       err_out
);

// Minimal move-only RAII wrapper for a read-only private file mapping (`PROT_READ | MAP_PRIVATE`).
// Keeps the kernel inode pinned after the source fd is closed so unlinking the path never raises
// SIGBUS, and lets callers drop clean file-backed page-cache RSS via `advise_dontneed()` while
// preserving the virtual address range for LiteRT's `LiteRtModel` lifetime contract.
class MappedFile {
public:
    MappedFile() noexcept = default;
    ~MappedFile() noexcept { reset(); }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0u;
    }

    MappedFile& operator=(MappedFile&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0u;
        }
        return *this;
    }

    const uint8_t* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return data_ == nullptr || size_ == 0u; }
    explicit operator bool() const noexcept { return data_ != nullptr && size_ > 0u; }

    void reset() noexcept {
        if (data_ != nullptr && size_ > 0u) {
            ::munmap(const_cast<uint8_t*>(data_), size_);
        }
        data_ = nullptr;
        size_ = 0u;
    }

    void advise_dontneed() const noexcept {
        if (data_ != nullptr && size_ > 0u) {
            (void)::madvise(const_cast<uint8_t*>(data_), size_, MADV_DONTNEED);
        }
    }

private:
    MappedFile(const uint8_t* data, size_t size) noexcept
        : data_(data), size_(size) {}

    friend bool map_regular_file_nofollow(
        const std::string& path,
        size_t             max_bytes,
        MappedFile*        out_map,
        std::string*       err_out
    );

    const uint8_t* data_ = nullptr;
    size_t size_ = 0u;
};

// Map a regular non-symlink file read-only via O_NOFOLLOW + MAP_PRIVATE (bounded).
// Closes the fd immediately after mmap succeeds; the kernel retains an inode reference until
// `munmap`, eliminating TOCTOU between SHA-256 verification and model loading without pinning
// anonymous heap memory.
inline bool map_regular_file_nofollow(
    const std::string& path,
    size_t             max_bytes,
    MappedFile*        out_map,
    std::string*       err_out
) {
    if (out_map == nullptr) {
        if (err_out) *err_out = "map_regular_file_nofollow: NULL out_map";
        return false;
    }
    out_map->reset();
    struct stat st {};
    ScopedFd fd(voice_qnn::open_regular_nofollow(path, &st));
    if (fd.fd < 0) {
        if (err_out) *err_out = "unreadable or symlink file: " + path;
        return false;
    }
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(max_bytes)) {
        if (err_out) *err_out = "invalid file size: " + path;
        return false;
    }
    const size_t expected = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, expected, PROT_READ, MAP_PRIVATE, fd.fd, 0);
    if (ptr == MAP_FAILED) {
        const int saved_errno = errno;
        if (err_out) {
            *err_out = "mmap failed for file: " + path +
                       " (errno=" + std::to_string(saved_errno) + ": " +
                       std::strerror(saved_errno) + ")";
        }
        return false;
    }
    *out_map = MappedFile(static_cast<const uint8_t*>(ptr), expected);
    return true;
}

// Verify `accel_bundle_manifest.json` for a LiteRT `.tflite` subgraph bundle,
// reusing `voice_qnn`'s strict RFC 8259 JSON parser, SHA-256, and O_NOFOLLOW helpers.
// When `out_primary_map` is non-null, maps `primary_tflite_filename` read-only via `O_NOFOLLOW`
// + `MAP_PRIVATE`, verifies SHA-256 directly over the mapped bytes (zero-copy, single fd open),
// and transfers ownership to `*out_primary_map` to eliminate TOCTOU.
inline bool verify_litert_bundle_manifest(
    const std::string& bundle_dir,
    const uint8_t      model_fp[16],
    const std::string& expected_target_tag,
    const std::string& subgraph_id,
    const std::string& primary_tflite_filename,
    std::string*       err_out,
    MappedFile*        out_primary_map = nullptr,
    size_t             max_primary_bytes = (1024u * 1024u * 1024u),
    const std::string& plugin_litert_version = ""
) {
    if (out_primary_map != nullptr) {
        out_primary_map->reset();
    }
    if (!is_safe_subgraph_id(subgraph_id)) {
        if (err_out) *err_out = "unsafe subgraph_id: " + subgraph_id;
        return false;
    }
    if (!voice_qnn::is_safe_manifest_filename(primary_tflite_filename)) {
        if (err_out) *err_out = "unsafe tflite filename: " + primary_tflite_filename;
        return false;
    }
    const std::string manifest_path =
        voice_qnn::join_path_simple(bundle_dir, "accel_bundle_manifest.json");
    std::string raw;
    if (!voice_qnn::read_regular_file_bounded(manifest_path, voice_qnn::kMaxBundleManifestBytes, &raw, err_out)) {
        if (err_out && err_out->empty()) {
            *err_out = "missing accel_bundle_manifest.json in " + bundle_dir;
        }
        return false;
    }

    voice_qnn::MiniJson root;
    voice_qnn::MiniJsonParser parser(raw);
    if (!parser.parse(&root) || root.kind != voice_qnn::MiniJson::Kind::Object) {
        if (err_out) *err_out = "malformed JSON in accel_bundle_manifest.json";
        return false;
    }

    const auto* sv = root.get("schema_version");
    const auto* rabi = root.get("runtime_abi");
    const auto* bid = root.get("backend_id");
    const auto* ttag = root.get("target_tag");
    const auto* mfp = root.get("model_fp");
    const auto* sgs = root.get("subgraphs");
    if (!sv || sv->kind != voice_qnn::MiniJson::Kind::Int || sv->int_val != 1) {
        if (err_out) *err_out = "accel_bundle_manifest.json: unsupported schema_version";
        return false;
    }
    if (!rabi || rabi->kind != voice_qnn::MiniJson::Kind::Int || rabi->int_val != 3) {
        if (err_out) *err_out = "accel_bundle_manifest.json: missing or mismatched runtime_abi (expected 3)";
        return false;
    }
    if (!bid || bid->kind != voice_qnn::MiniJson::Kind::String || bid->str_val != kBackendId) {
        if (err_out) *err_out = "accel_bundle_manifest.json: backend_id mismatch (expected 'litert')";
        return false;
    }
    if (!ttag || ttag->kind != voice_qnn::MiniJson::Kind::String || ttag->str_val != expected_target_tag) {
        if (err_out) *err_out = "accel_bundle_manifest.json: target_tag mismatch";
        return false;
    }
    const std::string expected_fp = voice_qnn::hex_fingerprint16(model_fp);
    if (!mfp || mfp->kind != voice_qnn::MiniJson::Kind::String || mfp->str_val != expected_fp) {
        if (err_out) *err_out = "accel_bundle_manifest.json: model_fp mismatch";
        return false;
    }
    if (const auto* rc = root.get("runtime_compat")) {
        if (rc->kind != voice_qnn::MiniJson::Kind::Object) {
            if (err_out) *err_out = "accel_bundle_manifest.json: runtime_compat must be an object";
            return false;
        }
        if (const auto* lv = rc->get("litert_version")) {
            if (lv->kind != voice_qnn::MiniJson::Kind::String || !is_valid_litert_version(lv->str_val)) {
                if (err_out) *err_out = "accel_bundle_manifest.json: invalid runtime_compat.litert_version";
                return false;
            }
            if (!plugin_litert_version.empty() &&
                !check_litert_version_compat(lv->str_val, plugin_litert_version, err_out)) {
                return false;
            }
        }
    }
    if (!sgs || sgs->kind != voice_qnn::MiniJson::Kind::Object) {
        if (err_out) *err_out = "accel_bundle_manifest.json: missing subgraphs object";
        return false;
    }
    const auto* sg_entry = sgs->get(subgraph_id);
    if (!sg_entry || sg_entry->kind != voice_qnn::MiniJson::Kind::Object) {
        if (err_out) *err_out = "accel_bundle_manifest.json: subgraph '" + subgraph_id + "' not registered";
        return false;
    }
    const auto* files = sg_entry->get("files");
    if (!files || files->kind != voice_qnn::MiniJson::Kind::Object || files->obj_val.empty()) {
        if (err_out) *err_out = "accel_bundle_manifest.json: missing files map for '" + subgraph_id + "'";
        return false;
    }
    if (files->get(primary_tflite_filename) == nullptr) {
        if (err_out) {
            *err_out = "accel_bundle_manifest.json: primary graph '" + primary_tflite_filename + "' not listed";
        }
        return false;
    }

    MappedFile mapped_primary;
    for (const auto& kv : files->obj_val) {
        const std::string& fname = kv.first;
        const auto& digest = kv.second;
        if (!voice_qnn::is_safe_manifest_filename(fname) ||
            digest.kind != voice_qnn::MiniJson::Kind::String ||
            !voice_qnn::is_lower_hex_of_len(digest.str_val, 64)) {
            if (err_out) *err_out = "accel_bundle_manifest.json: invalid file/sha256 entry for '" + fname + "'";
            return false;
        }
        const std::string full_path = voice_qnn::join_path_simple(bundle_dir, fname);
        std::string actual;
        if (fname == primary_tflite_filename && out_primary_map != nullptr) {
            if (!map_regular_file_nofollow(full_path, max_primary_bytes, &mapped_primary, err_out)) {
                return false;
            }
            actual = sha256_bytes_hex(mapped_primary.data(), mapped_primary.size());
        } else {
            actual = voice_qnn::sha256_file_hex(full_path);
        }
        if (actual.empty() || actual != digest.str_val) {
            if (err_out) *err_out = "accel_bundle_manifest.json: SHA-256 mismatch or symlink for '" + fname + "'";
            return false;
        }
    }
    if (out_primary_map != nullptr) {
        *out_primary_map = std::move(mapped_primary);
    }
    return true;
}

// ---------------------------------------------------------------------------
// POSIX compile-cache directory snapshot helpers (zero LiteRT link deps)
// ---------------------------------------------------------------------------

struct CompileCacheEntry {
    std::string rel_path;
    uint64_t    dev = 0u;
    uint64_t    ino = 0u;
    uint64_t    size = 0u;
};

using CompileCacheSnapshot = std::vector<CompileCacheEntry>;

struct DirIdentity {
    uint64_t dev = 0u;
    uint64_t ino = 0u;
    bool operator==(const DirIdentity& other) const noexcept {
        return dev == other.dev && ino == other.ino;
    }
};

namespace detail {

inline int open_retry_eintr(const char* path, int flags) noexcept {
    int fd = -1;
    do {
        fd = ::open(path, flags);
    } while (fd < 0 && errno == EINTR);
    return fd;
}

inline int openat_retry_eintr(int dir_fd, const char* name, int flags) noexcept {
    int fd = -1;
    do {
        fd = ::openat(dir_fd, name, flags);
    } while (fd < 0 && errno == EINTR);
    return fd;
}

inline int fstatat_retry_eintr(
    int dir_fd, const char* name, struct stat* st, int flags
) noexcept {
    int rc = -1;
    do {
        rc = ::fstatat(dir_fd, name, st, flags);
    } while (rc != 0 && errno == EINTR);
    return rc;
}

inline int mkdirat_retry_eintr(int parent_fd, const char* name, mode_t mode) noexcept {
    int rc = -1;
    do {
        rc = ::mkdirat(parent_fd, name, mode);
    } while (rc != 0 && errno == EINTR);
    return rc;
}

inline int faccessat_retry_eintr(int dir_fd, const char* name, int mode, int flags) noexcept {
    int rc = -1;
    do {
        rc = ::faccessat(dir_fd, name, mode, flags);
    } while (rc != 0 && errno == EINTR);
    return rc;
}

inline ScopedFd open_or_create_subdir_nofollow(int parent_fd, const char* name) noexcept {
    if (mkdirat_retry_eintr(parent_fd, name, 0700) != 0 && errno != EEXIST) {
        return ScopedFd(-1);
    }
    constexpr int kSubDirFlags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    return ScopedFd(openat_retry_eintr(parent_fd, name, kSubDirFlags));
}

inline bool snapshot_compile_cache_dir_walk(
    ScopedFd              owned_fd,
    const std::string&    prefix,
    int                   depth,
    int                   max_depth,
    CompileCacheSnapshot* out
) {
    DIR* raw_dir = ::fdopendir(owned_fd.fd);
    if (raw_dir == nullptr) {
        return false;
    }
    owned_fd.fd = -1;  // ownership transferred to ScopedDir
    ScopedDir dir(raw_dir);
    const int dfd = ::dirfd(dir.dir);
    if (dfd < 0) {
        return false;
    }
    while (true) {
        const struct dirent* entry = nullptr;
        do {
            errno = 0;
            entry = ::readdir(dir.dir);
        } while (entry == nullptr && errno == EINTR);
        if (entry == nullptr) {
            if (errno != 0) {
                return false;
            }
            break;
        }
        const char* dname = entry->d_name;
        if (std::strcmp(dname, ".") == 0 || std::strcmp(dname, "..") == 0) {
            continue;
        }
        struct stat st {};
        if (fstatat_retry_eintr(dfd, dname, &st, AT_SYMLINK_NOFOLLOW) != 0) {
            if (errno == ENOENT) {
                continue;
            }
            return false;
        }
        if (S_ISREG(st.st_mode)) {
            if (st.st_size <= 0) {
                continue;
            }
            CompileCacheEntry rec;
            rec.rel_path = prefix.empty() ? std::string(dname) : (prefix + "/" + dname);
            rec.dev = static_cast<uint64_t>(st.st_dev);
            rec.ino = static_cast<uint64_t>(st.st_ino);
            rec.size = static_cast<uint64_t>(st.st_size);
            out->push_back(std::move(rec));
        } else if (S_ISDIR(st.st_mode) && depth < max_depth) {
            constexpr int kSubDirFlags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
            const std::string sub_prefix =
                prefix.empty() ? std::string(dname) : (prefix + "/" + dname);
            ScopedFd sub_fd(openat_retry_eintr(dfd, dname, kSubDirFlags));
            if (sub_fd.fd < 0) {
                if (errno == ENOENT) {
                    continue;
                }
                return false;
            }
            if (!snapshot_compile_cache_dir_walk(
                    std::move(sub_fd), sub_prefix, depth + 1, max_depth, out)) {
                return false;
            }
        }
    }
    return true;
}

inline bool walk_compile_cache_dir_chain(
    const std::string&          cache_dir,
    const std::string&          litert_version_tag,
    const std::string&          subgraph_id,
    bool                        create_missing,
    ScopedFd*                   out_leaf_fd,
    std::array<DirIdentity, 4>* out_chain
) {
    if (out_leaf_fd == nullptr || out_chain == nullptr) {
        return false;
    }
    *out_leaf_fd = ScopedFd(-1);
    *out_chain = std::array<DirIdentity, 4>{};

    const std::string ver_tag = sanitize_version_tag(litert_version_tag);
    std::string app_cache_dir;
    std::string gen_name;
    if (ver_tag.empty() || !is_safe_subgraph_id(subgraph_id) ||
        !resolve_app_cache_root_and_gen_from_cache_dir(cache_dir, &app_cache_dir, &gen_name) ||
        !is_safe_nofollow_dir_path(app_cache_dir)) {
        return false;
    }

    constexpr int kDirFlags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    auto record_dir_id = [](int fd, DirIdentity* dst) noexcept -> bool {
        struct stat st {};
        if (::fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode)) {
            return false;
        }
        dst->dev = static_cast<uint64_t>(st.st_dev);
        dst->ino = static_cast<uint64_t>(st.st_ino);
        return true;
    };

    std::array<DirIdentity, 4> chain{};
    ScopedFd app_cache_fd(open_retry_eintr(app_cache_dir.c_str(), kDirFlags));
    if (app_cache_fd.fd < 0 || !record_dir_id(app_cache_fd.fd, &chain[0])) {
        return false;
    }

    const std::string gen_leaf = ver_tag + "_" + gen_name;
    const std::array<const char*, 3> hops = {
        "litert_compile_cache",
        gen_leaf.c_str(),
        subgraph_id.c_str(),
    };
    ScopedFd parent_fd(-1);
    ScopedFd cur_fd(std::move(app_cache_fd));
    for (size_t i = 0u; i < hops.size(); ++i) {
        ScopedFd next_fd = create_missing
            ? open_or_create_subdir_nofollow(cur_fd.fd, hops[i])
            : ScopedFd(openat_retry_eintr(cur_fd.fd, hops[i], kDirFlags));
        if (next_fd.fd < 0 || !record_dir_id(next_fd.fd, &chain[i + 1u])) {
            return false;
        }
        parent_fd = std::move(cur_fd);
        cur_fd = std::move(next_fd);
    }

    if (create_missing) {
        struct stat entry_st {};
        if (fstatat_retry_eintr(
                parent_fd.fd, subgraph_id.c_str(), &entry_st, AT_SYMLINK_NOFOLLOW) != 0 ||
            !S_ISDIR(entry_st.st_mode) ||
            static_cast<uint64_t>(entry_st.st_dev) != chain[3].dev ||
            static_cast<uint64_t>(entry_st.st_ino) != chain[3].ino) {
            return false;
        }
        // Check write/search permission on the pinned `leaf_fd` inode directly (no path
        // re-lookup, no `AT_SYMLINK_NOFOLLOW` EINVAL portability hazard).
        if (faccessat_retry_eintr(cur_fd.fd, ".", W_OK | X_OK, 0) != 0) {
            return false;
        }
    }

    *out_leaf_fd = std::move(cur_fd);
    *out_chain = chain;
    return true;
}

}  // namespace detail

struct VerifiedCompileCacheDir {
    ScopedFd                   leaf_fd{-1};
    std::string                path;
    std::array<DirIdentity, 4> chain{};  // [app_cache_dir, litert_compile_cache, <ver>_<gen>, <subgraph_id>]
};

inline bool snapshot_compile_cache_dir_fd(
    int                   leaf_dir_fd,
    CompileCacheSnapshot* out
) {
    if (out == nullptr) {
        return false;
    }
    out->clear();
    if (leaf_dir_fd < 0) {
        return false;
    }
    constexpr int kRootDirFlags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
    constexpr int kMaxCacheDepth = 3;
    ScopedFd root_fd(detail::openat_retry_eintr(leaf_dir_fd, ".", kRootDirFlags));
    if (root_fd.fd < 0) {
        return false;
    }
    if (!detail::snapshot_compile_cache_dir_walk(
            std::move(root_fd), std::string(), 0, kMaxCacheDepth, out)) {
        out->clear();
        return false;
    }
    std::sort(
        out->begin(), out->end(),
        [](const CompileCacheEntry& a, const CompileCacheEntry& b) {
            return a.rel_path < b.rel_path;
        });
    return true;
}

// Precondition: `before` and `after` are sorted by `rel_path` ascending
// (guaranteed by `snapshot_compile_cache_dir_fd`).
// A rare concurrent write by another process into a shared cache dir at worst
// triggers one idempotent, fail-closed cache reload.
// Timestamps (`mtime`/`ctime`) are intentionally excluded: LiteRT 2.5.0 calls
// `utimensat` on warm cache hits for LRU tracking, whereas cold compilation or
// corrupted-cache rebuild creates a new file, replaces the inode, or changes
// file size.
inline bool compile_cache_snapshot_mutated(
    const CompileCacheSnapshot& before,
    const CompileCacheSnapshot& after
) noexcept {
    size_t bi = 0u;
    for (const auto& entry : after) {
        if (entry.size == 0u) {
            continue;
        }
        while (bi < before.size() && before[bi].rel_path < entry.rel_path) {
            ++bi;
        }
        if (bi == before.size() || before[bi].rel_path != entry.rel_path) {
            return true;
        }
        const auto& prev = before[bi];
        if (prev.dev != entry.dev ||
            prev.ino != entry.ino ||
            prev.size != entry.size) {
            return true;
        }
        ++bi;
    }
    return false;
}

// Create and verify `<app_cache_dir>/litert_compile_cache/<ver_tag>_<gen_name>/<subgraph_id>`
// strictly via dirfd-chained `mkdirat`/`openat(..., O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`.
// Keeps `leaf_fd` open and pins the full 4-level `(dev, ino)` directory chain in `*out` so
// callers can snapshot via `leaf_fd` and re-verify full path identity without TOCTOU re-lookup.
inline bool ensure_litert_compile_cache_dir(
    const std::string&       cache_dir,
    const std::string&       litert_version_tag,
    const std::string&       subgraph_id,
    VerifiedCompileCacheDir* out
) {
    if (out == nullptr) {
        return false;
    }
    *out = VerifiedCompileCacheDir{};
    ScopedFd leaf_fd(-1);
    std::array<DirIdentity, 4> chain{};
    if (!detail::walk_compile_cache_dir_chain(
            cache_dir, litert_version_tag, subgraph_id, /*create_missing=*/true,
            &leaf_fd, &chain)) {
        return false;
    }
    const std::string resolved = resolve_litert_compile_cache_dir(
        cache_dir, litert_version_tag, subgraph_id);
    if (resolved.empty()) {
        return false;
    }
    out->leaf_fd = std::move(leaf_fd);
    out->path = resolved;
    out->chain = chain;
    return true;
}

// Re-verify (read-only, no `mkdirat`) that all 4 hops of the `O_NOFOLLOW` dirfd chain still
// resolve to the exact `(dev, ino)` identities pinned in `expected`.
inline bool verify_litert_compile_cache_dir_identity(
    const std::string&             cache_dir,
    const std::string&             litert_version_tag,
    const std::string&             subgraph_id,
    const VerifiedCompileCacheDir& expected
) {
    if (expected.leaf_fd.fd < 0) {
        return false;
    }
    ScopedFd leaf_fd(-1);
    std::array<DirIdentity, 4> chain{};
    if (!detail::walk_compile_cache_dir_chain(
            cache_dir, litert_version_tag, subgraph_id, /*create_missing=*/false,
            &leaf_fd, &chain)) {
        return false;
    }
    return chain == expected.chain;
}

// Shared pre-env gate used by both pass 1 and pass 2 (reload).
// Returns `true` with `*out_use_cache = false` when no verified cache directory was pinned
// (`leaf_fd < 0`). When a verified cache directory is pinned, fails closed (returns `false`)
// if any hop in the 4-level directory chain no longer matches.
inline bool prepare_verified_compile_cache_use(
    const std::string&             cache_dir,
    const std::string&             litert_version_tag,
    const std::string&             subgraph_id,
    const VerifiedCompileCacheDir& verified_cache,
    bool*                          out_use_cache
) {
    if (out_use_cache == nullptr) {
        return false;
    }
    *out_use_cache = false;
    if (verified_cache.leaf_fd.fd < 0) {
        return true;
    }
    if (!verify_litert_compile_cache_dir_identity(
            cache_dir, litert_version_tag, subgraph_id, verified_cache)) {
        return false;
    }
    *out_use_cache = true;
    return true;
}

// Shared guard run while holding the compile mutex. Re-verifies compile-cache
// directory identity both before compile and unconditionally after compile
// (including reload passes and when pre-compile snapshotting fails).
template <
    typename VerifyIdentityFn,
    typename SnapshotFn,
    typename CompileAndGateFn,
    typename OnIdentityMismatchFn>
inline int32_t run_locked_compile_with_cache_guard(
    bool                   use_cache,
    bool                   track_mutation,
    VerifyIdentityFn&&     verify_identity,
    SnapshotFn&&           take_snapshot,
    CompileAndGateFn&&     compile_and_gate,
    OnIdentityMismatchFn&& on_identity_mismatch,
    bool*                  out_cache_mutated
) {
    if (out_cache_mutated != nullptr) {
        *out_cache_mutated = false;
    }
    if (use_cache && !verify_identity()) {
        return on_identity_mismatch();
    }

    CompileCacheSnapshot before_cache;
    const bool has_before_cache =
        use_cache && track_mutation && out_cache_mutated != nullptr &&
        take_snapshot(&before_cache);

    const int32_t rc = compile_and_gate();
    if (rc != 0) {
        return rc;
    }

    if (use_cache) {
        if (!verify_identity()) {
            return on_identity_mismatch();
        }
        if (has_before_cache) {
            CompileCacheSnapshot after_cache;
            if (take_snapshot(&after_cache)) {
                *out_cache_mutated =
                    compile_cache_snapshot_mutated(before_cache, after_cache);
            }
        }
    }
    return VOICE_ACCEL_OK;
}

// Shared orchestrator enforcing at most one cold-cache teardown + reload pass.
template <typename CompileFn, typename CacheMutatedFn, typename ReclaimFn>
inline int32_t run_compile_with_single_cold_cache_reload(
    CompileFn&&      compile_fn,
    CacheMutatedFn&& cache_mutated_fn,
    ReclaimFn&&      reclaim_fn
) {
    const int32_t rc = compile_fn(/*is_reload=*/false);
    if (rc != VOICE_ACCEL_OK) {
        return rc;
    }
    if (!cache_mutated_fn()) {
        return VOICE_ACCEL_OK;
    }
    reclaim_fn();
    return compile_fn(/*is_reload=*/true);
}

// ---------------------------------------------------------------------------
// BellbirdPerf v2 per-handle delta counter & closed-set formatter
// ---------------------------------------------------------------------------

using voice_qnn::sanitize_subgraph_id;
using voice_qnn::sanitize_subgraph_id_buf;

struct LiteRtPerfStat {
    bool initialized = false;
    bool emitted_once = false;
    int64_t last_emit_ms = 0;
    int64_t last_call_ms = 0;
    uint64_t delta_calls = 0u;
    uint64_t delta_run_us = 0u;
    uint64_t delta_bnd_us = 0u;
};

inline void reset_litert_stat(LiteRtPerfStat& s) noexcept {
    s = LiteRtPerfStat{};
}

inline const char* delegate_name_for_target(TargetKind kind) noexcept {
    switch (kind) {
        case TargetKind::Npu: return "npu";
        case TargetKind::Gpu: return "gpu";
        case TargetKind::Cpu: return "cpu";
        default: return "cpu";
    }
}

inline int format_litert_stat_line(
    char* buf,
    size_t cap,
    int64_t t_ms,
    const char* sg,
    const char* delegate,
    uint64_t calls,
    uint64_t run_us,
    uint64_t bnd_us
) noexcept {
    if (buf == nullptr || cap == 0u || sg == nullptr || delegate == nullptr) {
        return -1;
    }
    char sg_buf[33];
    const char* safe_sg = sanitize_subgraph_id_buf(sg, sg_buf);
    const int n = std::snprintf(
        buf, cap,
        "ev=litert_stat t_ms=%lld sg=%s delegate=%s calls=%llu run_ms=%.2f bnd_ms=%.2f",
        static_cast<long long>(t_ms),
        safe_sg,
        delegate,
        static_cast<unsigned long long>(calls),
        static_cast<double>(run_us) / 1000.0,
        static_cast<double>(bnd_us) / 1000.0);
    return (n > 0 && static_cast<size_t>(n) < cap) ? n : -1;
}

template <typename EmitFn>
inline void flush_litert_stat(
    LiteRtPerfStat& s,
    const char* sg,
    const char* delegate,
    int64_t now_ms,
    EmitFn&& emit
) noexcept {
    if (s.delta_calls == 0u) return;
    char buf[512];
    if (format_litert_stat_line(
            buf, sizeof(buf), now_ms, sg, delegate,
            s.delta_calls, s.delta_run_us, s.delta_bnd_us) > 0) {
        emit(buf);
    }
    s.delta_calls = 0u;
    s.delta_run_us = 0u;
    s.delta_bnd_us = 0u;
    s.last_emit_ms = now_ms;
    s.emitted_once = true;
}

template <typename EmitFn>
inline void record_litert_stat_step(
    LiteRtPerfStat& s,
    const char* sg,
    const char* delegate,
    uint64_t run_us,
    uint64_t bnd_us,
    int64_t now_ms,
    EmitFn&& emit
) noexcept {
    if (s.initialized && now_ms - s.last_call_ms > 500) {
        // Discard stale un-flushed tail deltas across an idle gap between capture sessions.
        reset_litert_stat(s);
    }
    if (!s.initialized) {
        s.initialized = true;
        s.last_emit_ms = now_ms;
    }
    s.last_call_ms = now_ms;
    s.delta_calls += 1u;
    s.delta_run_us += run_us;
    s.delta_bnd_us += bnd_us;
    if (s.delta_calls > 0u && (!s.emitted_once || now_ms - s.last_emit_ms >= 250)) {
        flush_litert_stat(s, sg, delegate, now_ms, emit);
    }
}

}  // namespace voice_litert
