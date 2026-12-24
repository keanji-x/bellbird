// Header-only BellbirdPerf v2 zero-linkage dlsym telemetry bridge (C++17).
// Single source of truth shared across QNN, LiteRT, and Vulkan native libraries:
// - Unified CLOCK_BOOTTIME millisecond timestamps (matches Rust mono_ms(), Kotlin elapsedRealtime(), L0 /proc/uptime)
// - Resolves `bellbird_perf_{enabled,emit}_v1` via dlopen("libvoice_engine.so", RTLD_NOLOAD | RTLD_LAZY)
//   so Android Bionic RTLD_LOCAL isolation never hides them, with zero new DT_NEEDED dependencies.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <time.h>

namespace bellbird_perf {

struct PerfSyms {
    using EnabledFn = uint8_t (*)();
    using EmitFn = uint8_t (*)(const char*);
    using LoggableFn = int (*)(int, const char*, int);
    using LogWriteFn = int (*)(int, const char*, const char*);
    std::atomic<EnabledFn> enabled{nullptr};
    std::atomic<EmitFn> emit{nullptr};
    LoggableFn is_loggable = nullptr;
    LogWriteFn log_write = nullptr;
    PerfSyms() noexcept {
        is_loggable = reinterpret_cast<LoggableFn>(::dlsym(RTLD_DEFAULT, "__android_log_is_loggable"));
        log_write = reinterpret_cast<LogWriteFn>(::dlsym(RTLD_DEFAULT, "__android_log_write"));
    }
};

inline bool perf_env_profile() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("VOICE_PROFILE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

inline int64_t perf_boot_ms() noexcept {
    struct timespec ts {};
#if defined(__linux__) || defined(__ANDROID__)
    constexpr clockid_t kClock = CLOCK_BOOTTIME;
#else
    constexpr clockid_t kClock = CLOCK_MONOTONIC;
#endif
    if (::clock_gettime(kClock, &ts) == 0 && ts.tv_sec >= 0 && ts.tv_nsec >= 0) {
        return static_cast<int64_t>(ts.tv_sec) * 1000LL +
               static_cast<int64_t>(ts.tv_nsec) / 1000000LL;
    }
    return 0LL;
}

inline PerfSyms& perf_syms() noexcept {
    static PerfSyms s;
    return s;
}

inline void resolve_perf_engine_syms(PerfSyms& s) noexcept {
    if (s.enabled.load(std::memory_order_acquire) != nullptr &&
        s.emit.load(std::memory_order_acquire) != nullptr) {
        return;
    }
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    auto en = s.enabled.load(std::memory_order_relaxed);
    auto em = s.emit.load(std::memory_order_relaxed);
    if (en != nullptr && em != nullptr) return;
    static int64_t last_probe_ms = -1;
    static void* pinned_eng = nullptr;
    const int64_t now_ms = perf_boot_ms();
    if (last_probe_ms >= 0 && now_ms - last_probe_ms < 500) return;
    last_probe_ms = now_ms;

    void* eng = (pinned_eng != nullptr)
        ? pinned_eng
        : ::dlopen("libvoice_engine.so", RTLD_NOLOAD | RTLD_LAZY);
    if (eng != nullptr) {
        if (en == nullptr) {
            en = reinterpret_cast<PerfSyms::EnabledFn>(::dlsym(eng, "bellbird_perf_enabled_v1"));
        }
        if (em == nullptr) {
            em = reinterpret_cast<PerfSyms::EmitFn>(::dlsym(eng, "bellbird_perf_emit_v1"));
        }
        if (pinned_eng == nullptr) {
            if (en != nullptr || em != nullptr) {
                pinned_eng = eng;
            } else {
                ::dlclose(eng);
            }
        }
    }
    if (en == nullptr) {
        en = reinterpret_cast<PerfSyms::EnabledFn>(::dlsym(RTLD_DEFAULT, "bellbird_perf_enabled_v1"));
    }
    if (em == nullptr) {
        em = reinterpret_cast<PerfSyms::EmitFn>(::dlsym(RTLD_DEFAULT, "bellbird_perf_emit_v1"));
    }
    if (en != nullptr) s.enabled.store(en, std::memory_order_release);
    if (em != nullptr) s.emit.store(em, std::memory_order_release);
}

inline bool perf_enabled() noexcept {
    PerfSyms& s = perf_syms();
    resolve_perf_engine_syms(s);
    if (auto fn = s.enabled.load(std::memory_order_acquire); fn != nullptr) {
        return fn() != 0u;
    }
    if (s.is_loggable != nullptr && s.is_loggable(3, "BellbirdPerf", 4) != 0) return true;
    return perf_env_profile();
}

inline void perf_emit(const char* line) noexcept {
    if (line == nullptr || line[0] == '\0') return;
    PerfSyms& s = perf_syms();
    resolve_perf_engine_syms(s);
    if (auto fn = s.emit.load(std::memory_order_acquire); fn != nullptr) {
        fn(line);
        return;
    }
#ifdef __ANDROID__
    if (s.log_write != nullptr) { s.log_write(3, "BellbirdPerf", line); return; }
#endif
    if (perf_env_profile()) std::fprintf(stderr, "BellbirdPerf: %s\n", line);
}

using PerfClock = std::chrono::steady_clock;

inline uint64_t perf_elapsed_us(PerfClock::time_point a, PerfClock::time_point b) noexcept {
    if (b <= a) return 0u;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
}

inline double perf_elapsed_ms(PerfClock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(PerfClock::now() - t0).count();
}

}  // namespace bellbird_perf
