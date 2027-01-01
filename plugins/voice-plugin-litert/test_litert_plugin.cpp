// Host unit tests for `litert_plan.h` (zero LiteRT link dependency).
#include "litert_plan.h"

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

static void write_file(const std::string& path, const std::string& body) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    assert(f.good());
    f.write(body.data(), static_cast<std::streamsize>(body.size()));
    assert(f.good());
}

static std::string read_file_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    assert(f.good());
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

namespace {

struct FaultInjectState {
    int symlink_calls = 0;
    int fail_symlink_on = 0;
    int symlink_errno = EIO;
    int rename_calls = 0;
    int exchange_calls = 0;
    bool force_exchange_enosys = false;

    void reset() { *this = FaultInjectState{}; }
};

FaultInjectState g_fault;

int fi_symlinkat(const char* target, int newdirfd, const char* linkpath) {
    ++g_fault.symlink_calls;
    if (g_fault.fail_symlink_on > 0 && g_fault.symlink_calls == g_fault.fail_symlink_on) {
        errno = g_fault.symlink_errno;
        return -1;
    }
    return voice_litert::detail::default_symlinkat(target, newdirfd, linkpath);
}

int fi_renameat(int olddirfd, const char* oldpath, int newdirfd, const char* newpath) {
    ++g_fault.rename_calls;
    return voice_litert::detail::default_renameat(olddirfd, oldpath, newdirfd, newpath);
}

int fi_exchange_dir(int dirfd, const char* tmp_name, const char* leaf_name) {
    ++g_fault.exchange_calls;
    if (g_fault.force_exchange_enosys) {
        errno = ENOSYS;
        return -1;
    }
    return voice_litert::detail::default_exchange_dir(dirfd, tmp_name, leaf_name);
}

voice_litert::detail::VendorReconcileOps fault_ops() {
    return voice_litert::detail::VendorReconcileOps{
        &fi_symlinkat,
        &fi_renameat,
        &fi_exchange_dir,
    };
}

VoiceTensorOut make_out(const char* name, float* buf, std::initializer_list<uint32_t> dims) {
    VoiceTensorOut t{};
    t.name = name;
    t.data = buf;
    t.rank = static_cast<uint32_t>(dims.size());
    size_t i = 0;
    for (uint32_t d : dims) t.dims[i++] = d;
    return t;
}

// 10. Vectorized/branchless finiteness, fused copy+check, sparse input sync,
//     optional paired TensorBuffer registration/teardown, and transactional
//     zero-double-copy output commit helpers (kept out of main() so ASan
//     stack frame instrumentation remains bounded).
void test_io_neon_sparse_and_transactional_commit() {
    // 10a. all_finite_f32_bytes & copy_and_check_finite_f32 across aligned, unaligned,
    //      sub-16, exact-16, and >16 lengths, including -0.0f, subnormals, NaN, and +/-Inf.
    for (size_t len : {size_t{0}, size_t{1}, size_t{3}, size_t{15}, size_t{16},
                       size_t{17}, size_t{31}, size_t{32}, size_t{37}}) {
        std::vector<float> src(len);
        for (size_t i = 0; i < len; ++i) {
            if (i % 5u == 0u) src[i] = -0.0f;
            else if (i % 5u == 1u) src[i] = std::numeric_limits<float>::denorm_min();
            else if (i % 5u == 2u) src[i] = -std::numeric_limits<float>::max();
            else if (i % 5u == 3u) src[i] = std::numeric_limits<float>::max();
            else src[i] = static_cast<float>(i) * 0.25f - 3.5f;
        }
        assert(voice_litert::all_finite_f32_bytes(src.data(), len));

        // Unaligned (+1 byte) byte buffer read & write check (zero alignment UB).
        std::vector<uint8_t> unaligned_dst(len * sizeof(float) + 3u, 0xAAu);
        uint8_t* dst_ptr = unaligned_dst.data() + 1u;
        assert(voice_litert::copy_and_check_finite_f32(dst_ptr, src.data(), len));
        assert(voice_litert::all_finite_f32_bytes(dst_ptr, len));
        if (len > 0u) {
            assert(std::memcmp(dst_ptr, src.data(), len * sizeof(float)) == 0);
        }
        assert(unaligned_dst[0] == 0xAAu);
        assert(unaligned_dst[len * sizeof(float) + 1u] == 0xAAu);

        // Inject NaN, +Inf, -Inf at start, mid, and end positions.
        if (len > 0u) {
            for (size_t pos : {size_t{0}, len / 2u, len - 1u}) {
                for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity()}) {
                    std::vector<float> bad_src = src;
                    bad_src[pos] = bad;
                    assert(!voice_litert::all_finite_f32_bytes(bad_src.data(), len));
                    std::vector<uint8_t> bad_unaligned(len * sizeof(float) + 2u, 0u);
                    std::memcpy(bad_unaligned.data() + 1u, bad_src.data(), len * sizeof(float));
                    assert(!voice_litert::all_finite_f32_bytes(bad_unaligned.data() + 1u, len));
                    assert(!voice_litert::copy_and_check_finite_f32(dst_ptr, bad_src.data(), len));
                }
            }
        }
    }
    assert(voice_litert::copy_and_check_finite_f32(nullptr, nullptr, 0u));
    float dummy_f = 1.0f;
    assert(!voice_litert::copy_and_check_finite_f32(nullptr, &dummy_f, 1u));
    assert(!voice_litert::copy_and_check_finite_f32(&dummy_f, nullptr, 1u));

    // 10b. Sparse input buffer eligibility predicate (HostMemory and AHWB only).
    constexpr uint32_t kHost = 1u, kAhwb = 2u, kIon = 3u, kDma = 4u, kCl = 10u;
    constexpr size_t kMinB = voice_litert::kSparseInputMinBytes;
    assert(!voice_litert::is_sparse_input_buffer_eligible(kMinB - 4u, kMinB - 4u, kMinB - 4u, 0, kAhwb, kHost, kAhwb));
    assert(voice_litert::is_sparse_input_buffer_eligible(kMinB, kMinB, kMinB, 0, kAhwb, kHost, kAhwb));
    assert(voice_litert::is_sparse_input_buffer_eligible(kMinB, kMinB, kMinB, 0, kHost, kHost, kAhwb));
    assert(!voice_litert::is_sparse_input_buffer_eligible(kMinB, kMinB, kMinB, 0, kIon, kHost, kAhwb));
    assert(!voice_litert::is_sparse_input_buffer_eligible(kMinB, kMinB, kMinB, 0, kDma, kHost, kAhwb));
    assert(!voice_litert::is_sparse_input_buffer_eligible(kMinB, kMinB, kMinB, 1, kAhwb, kHost, kAhwb));
    assert(!voice_litert::is_sparse_input_buffer_eligible(kMinB, kMinB, kMinB + 64u, 0, kAhwb, kHost, kAhwb));
    assert(!voice_litert::is_sparse_input_buffer_eligible(kMinB, kMinB - 4u, kMinB - 4u, 0, kAhwb, kHost, kAhwb));
    assert(!voice_litert::is_sparse_input_buffer_eligible(kMinB, kMinB, kMinB, 0, kCl, kHost, kAhwb));

    // 10c. sync_input_buffer: ineligible direct path (partial batch zero-tail & NaN guard).
    {
        voice_litert::SparseInputState st{};
        st.eligible = false;
        std::vector<float> src = {1.0f, -2.5f, 3.0f, 4.0f};
        std::vector<float> dev(8u, 99.0f);
        int locks = 0, unlocks = 0;
        auto lock_ok = [&](void** p) { ++locks; *p = dev.data(); return true; };
        auto unlock_ok = [&]() { ++unlocks; return true; };

        assert(voice_litert::sync_input_buffer(st, src.data(), 4u, 8u, lock_ok, unlock_ok) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(locks == 1 && unlocks == 1 && !st.valid && st.shadow.empty());
        for (size_t i = 0; i < 4u; ++i) assert(dev[i] == src[i]);
        for (size_t i = 4u; i < 8u; ++i) assert(dev[i] == 0.0f);

        src[2] = std::numeric_limits<float>::quiet_NaN();
        assert(voice_litert::sync_input_buffer(st, src.data(), 4u, 8u, lock_ok, unlock_ok) ==
               voice_litert::InputSyncOutcome::NonFinite);
        assert(locks == 2 && unlocks == 2);
        // Invalid args (copy_elems > total_elems or NULL src) rejected without locking.
        assert(voice_litert::sync_input_buffer(st, src.data(), 9u, 8u, lock_ok, unlock_ok) ==
               voice_litert::InputSyncOutcome::InvalidArg);
        assert(voice_litert::sync_input_buffer(st, nullptr, 1u, 8u, lock_ok, unlock_ok) ==
               voice_litert::InputSyncOutcome::InvalidArg);
        assert(locks == 2 && unlocks == 2);
    }

    // 10d. sync_input_buffer: sparse eligible path (non-multiple-of-16 size + Ming dec KV delta,
    //      0-lock unchanged fast path, -0.0f toggle, single spike tolerance, NaN rollback/recovery,
    //      partial-batch invalidation, lock/null/unlock errors, run-failure invalidation, and
    //      unified 64-byte block churn auto-disable).
    {
        const size_t kElems = 16387u;  // 64 KiB + 12 B (tests both 16-wide and tail!)
        voice_litert::SparseInputState st{};
        st.eligible = true;
        std::vector<float> src(kElems, 0.0f);
        for (size_t i = 0; i < kElems; ++i) src[i] = static_cast<float>((i % 97u)) * 0.125f;
        std::vector<float> dev(kElems, -77.0f);
        int locks = 0, unlocks = 0;
        bool fail_lock = false, fail_unlock = false, return_null = false;
        auto lock_fn = [&](void** p) {
            if (fail_lock) return false;
            if (return_null) { *p = nullptr; return true; }
            ++locks;
            *p = dev.data();
            return true;
        };
        auto unlock_fn = [&]() {
            ++unlocks;
            return !fail_unlock;
        };

        // Call 1: cold seed.
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(locks == 1 && unlocks == 1 && st.valid && !st.disabled && st.shadow.size() == kElems);
        assert(std::memcmp(dev.data(), src.data(), kElems * sizeof(float)) == 0);

        // Call 2: identical input -> 0 locks, 0 unlocks!
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(locks == 1 && unlocks == 1 && st.valid);

        // Call 3: sparse delta (64 floats in interior + 1 tail float + -0.0f toggle).
        for (size_t k = 0; k < 64u; ++k) src[512u + k] = 42.0f + static_cast<float>(k);
        src[0] = -0.0f;            // +0.0f -> -0.0f bit change in first chunk
        src[kElems - 1u] = -0.0f;  // tail bit change
        // Plant sentinel in an untouched element of dev to verify untouched blocks are NOT overwritten.
        const float orig_untouched = dev[4000u];
        dev[4000u] = 12345.0f;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(locks == 2 && unlocks == 2 && st.valid && st.high_churn_streak == 0u);
        assert(dev[4000u] == 12345.0f);  // untouched chunk was genuinely skipped!
        dev[4000u] = orig_untouched;
        assert(std::memcmp(dev.data(), src.data(), kElems * sizeof(float)) == 0);
        uint32_t bits0 = 0u, bits_last = 0u;
        std::memcpy(&bits0, &dev[0], 4u);
        std::memcpy(&bits_last, &dev[kElems - 1u], 4u);
        assert(bits0 == 0x80000000u && bits_last == 0x80000000u);

        // Call 4: single utterance-boundary spike (>50% mutated) increments streak to 1, stays enabled.
        for (size_t i = 0; i < (kElems * 3u) / 4u; ++i) src[i] += 1.0f;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(locks == 3 && unlocks == 3 && st.valid && !st.disabled && st.high_churn_streak == 1u);
        assert(std::memcmp(dev.data(), src.data(), kElems * sizeof(float)) == 0);

        // Call 5: sparse step resets high_churn_streak back to 0.
        src[100u] += 0.5f;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(locks == 4 && unlocks == 4 && st.valid && !st.disabled && st.high_churn_streak == 0u);

        // Call 6: NaN in a later changed chunk AFTER an earlier valid changed chunk ->
        //         returns NonFinite, unlocks cleanly, invalidates shadow; Call 7 reseeds cleanly.
        src[32u] = 777.0f;
        src[kElems - 1u] = std::numeric_limits<float>::infinity();
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::NonFinite);
        assert(locks == 5 && unlocks == 5 && !st.valid);
        src[kElems - 1u] = -3.25f;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(locks == 6 && unlocks == 6 && st.valid);
        assert(std::memcmp(dev.data(), src.data(), kElems * sizeof(float)) == 0);

        // Lock error, null-mapped error, unlock error, and run-failure invalidation all
        // invalidate shadow cleanly and recover on re-seed without leaking locks.
        src[64u] += 2.0f;
        fail_lock = true;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::LockError);
        assert(locks == 6 && unlocks == 6 && !st.valid);
        fail_lock = false;
        // Null-mapped on cold seed (Path A).
        return_null = true;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::LockError);
        assert(locks == 6 && unlocks == 6 && !st.valid);
        return_null = false;
        // Re-seed.
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(locks == 7 && unlocks == 7 && st.valid);
        // Null-mapped on hot sparse path (Path B).
        src[80u] += 1.0f;
        return_null = true;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::LockError);
        assert(locks == 7 && unlocks == 7 && !st.valid);
        return_null = false;
        // Re-seed, then simulate post-run failure invalidation (`st.invalidate()`).
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(locks == 8 && unlocks == 8 && st.valid);
        st.invalidate();
        dev[2000u] = -999.0f;  // corrupted/stale device memory must be overwritten on reseed
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(locks == 9 && unlocks == 9 && st.valid);
        assert(std::memcmp(dev.data(), src.data(), kElems * sizeof(float)) == 0);
        // Unlock error on sparse write invalidates shadow.
        src[128u] += 2.0f;
        fail_unlock = true;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::UnlockError);
        assert(locks == 10 && unlocks == 10 && !st.valid);
        fail_unlock = false;

        // Partial batch on an eligible slot invalidates shadow and zero-fills tail.
        assert(voice_litert::sync_input_buffer(st, src.data(), 100u, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(!st.valid && dev[100u] == 0.0f && dev[kElems - 1u] == 0.0f);

        // Re-seed and verify exact 50% vs >50% dirty-chunk threshold including the tail chunk:
        // kElems = 16387 => total_chunks = (16387 + 15) / 16 = 1025, half = 512.
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(st.valid && !st.disabled && st.high_churn_streak == 0u);
        // 512 full chunks changed (512 <= 512) -> NOT high churn.
        for (size_t b = 0u; b < 512u; ++b) src[b * 16u] += 0.25f;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(st.valid && !st.disabled && st.high_churn_streak == 0u);
        // 512 full chunks + 1 tail float changed = 513/1025 chunks (> 512) -> streak=1.
        for (size_t b = 0u; b < 512u; ++b) src[b * 16u] += 0.25f;
        src[kElems - 1u] += 0.25f;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(st.valid && !st.disabled && st.high_churn_streak == 1u);
        // Second consecutive 512 full chunks + 1 tail float step permanently disables & frees shadow.
        for (size_t b = 0u; b < 512u; ++b) src[b * 16u] += 0.25f;
        src[kElems - 1u] += 0.25f;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(st.disabled && !st.valid && st.shadow.empty() && st.shadow.capacity() == 0u);
        assert(std::memcmp(dev.data(), src.data(), kElems * sizeof(float)) == 0);
        // Subsequent call stays on direct path without re-allocating shadow.
        const int prev_locks = locks;
        assert(voice_litert::sync_input_buffer(st, src.data(), kElems, kElems, lock_fn, unlock_fn) ==
               voice_litert::InputSyncOutcome::Ok);
        assert(locks == prev_locks + 1 && unlocks == locks && st.shadow.empty());
    }

    // 10f. Same-DSO optional paired TensorBuffer registration & full lifecycle teardown:
    //      (1) missing Register only, missing Unregister only, DSO base mismatch, and happy
    //          path for `resolve_paired_symbols_same_dso` (zero RTLD_DEFAULT fallback);
    //      (2) partial registration failure with both inputs & outputs registered AND rollback
    //          unregister failure -> destructor does NOT retry failed slots and strictly runs:
    //          normal buf destroy -> destroy_compiled -> deferred buf destroy (once each) ->
    //          destroy_model -> destroy_env;
    //      (3) teardown unregister failure defers failed buffer strictly AFTER destroy_compiled
    //          and BEFORE destroy_model / destroy_env.
    {
        // (1) Same-DSO resolution boundary matrix.
        {
            void* kDsoHandle = reinterpret_cast<void*>(0xAAAA);
            const void* kBaseGood = reinterpret_cast<const void*>(0x100000);
            const void* kBaseOther = reinterpret_cast<const void*>(0x200000);
            void* kRegSym = reinterpret_cast<void*>(0x100010);
            void* kUnregSym = reinterpret_cast<void*>(0x100020);
            const char* kRegName = "LiteRtCompiledModelRegisterTensorBuffer";
            const char* kUnregName = "LiteRtCompiledModelUnregisterTensorBuffer";

            auto run_resolve = [&](const char* fname,
                                   const void* fbase,
                                   void* ret_dso,
                                   void* ret_reg,
                                   void* ret_unreg,
                                   const void* reg_fbase,
                                   const void* unreg_fbase,
                                   int* out_opens,
                                   int* out_closes) {
                int opens = 0, closes = 0;
                auto res = voice_litert::resolve_paired_symbols_same_dso(
                    fname, fbase, kRegName, kUnregName,
                    [&](const char*) -> void* { ++opens; return ret_dso; },
                    [&](void* dso, const char* sym) -> void* {
                        assert(dso == kDsoHandle);
                        if (std::strcmp(sym, kRegName) == 0) return ret_reg;
                        if (std::strcmp(sym, kUnregName) == 0) return ret_unreg;
                        return nullptr;
                    },
                    [&](const void* sym) -> const void* {
                        if (sym == kRegSym) return reg_fbase;
                        if (sym == kUnregSym) return unreg_fbase;
                        return nullptr;
                    },
                    [&](void* dso) { assert(dso == kDsoHandle); ++closes; });
                if (out_opens) *out_opens = opens;
                if (out_closes) *out_closes = closes;
                return res;
            };

            int opens = 0, closes = 0;
            // Happy path: both symbols from exact same DSO.
            auto ok = run_resolve("/lib/libLiteRt.so", kBaseGood, kDsoHandle,
                                  kRegSym, kUnregSym, kBaseGood, kBaseGood, &opens, &closes);
            assert(ok.available() && ok.register_sym == kRegSym && ok.unregister_sym == kUnregSym);
            assert(opens == 1 && closes == 1);

            // Missing Register only -> fails closed, closes DSO, skips registration.
            auto no_reg = run_resolve("/lib/libLiteRt.so", kBaseGood, kDsoHandle,
                                      nullptr, kUnregSym, nullptr, kBaseGood, &opens, &closes);
            assert(!no_reg.available() && opens == 1 && closes == 1);

            // Missing Unregister only -> fails closed, closes DSO, skips registration.
            auto no_unreg = run_resolve("/lib/libLiteRt.so", kBaseGood, kDsoHandle,
                                        kRegSym, nullptr, kBaseGood, nullptr, &opens, &closes);
            assert(!no_unreg.available() && opens == 1 && closes == 1);

            // Register symbol DSO base mismatch -> fails closed.
            auto bad_reg_base = run_resolve("/lib/libLiteRt.so", kBaseGood, kDsoHandle,
                                            kRegSym, kUnregSym, kBaseOther, kBaseGood, &opens, &closes);
            assert(!bad_reg_base.available() && opens == 1 && closes == 1);

            // Unregister symbol DSO base mismatch -> fails closed.
            auto bad_unreg_base = run_resolve("/lib/libLiteRt.so", kBaseGood, kDsoHandle,
                                              kRegSym, kUnregSym, kBaseGood, kBaseOther, &opens, &closes);
            assert(!bad_unreg_base.available() && opens == 1 && closes == 1);

            // Missing anchor / failed dlopen -> fails closed without closing null handle.
            auto bad_anchor = run_resolve(nullptr, kBaseGood, kDsoHandle,
                                          kRegSym, kUnregSym, kBaseGood, kBaseGood, &opens, &closes);
            assert(!bad_anchor.available() && opens == 0 && closes == 0);
            auto failed_open = run_resolve("/lib/libLiteRt.so", kBaseGood, nullptr,
                                           kRegSym, kUnregSym, kBaseGood, kBaseGood, &opens, &closes);
            assert(!failed_open.available() && opens == 1 && closes == 0);

            // Wire unavailable result into register_tensor_buffers_paired -> 0 register/unregister calls.
            std::vector<void*> in_bufs = {reinterpret_cast<void*>(0x1001), reinterpret_cast<void*>(0x1002)};
            std::vector<void*> out_bufs = {reinterpret_cast<void*>(0x2001)};
            std::vector<voice_litert::BufferRegState> in_st, out_st;
            int reg_calls = 0, unreg_calls = 0;
            assert(!voice_litert::register_tensor_buffers_paired(
                no_unreg.available(), in_bufs, in_st, out_bufs, out_st,
                [&](void*) { ++reg_calls; return true; },
                [&](void*) { ++unreg_calls; return true; }));
            assert(reg_calls == 0 && unreg_calls == 0);
            for (auto s : in_st) assert(s == voice_litert::BufferRegState::NotRegistered);
            for (auto s : out_st) assert(s == voice_litert::BufferRegState::NotRegistered);

            std::vector<std::string> events;
            voice_litert::teardown_compiled_and_tensor_buffers(
                /*has_compiled=*/true, /*has_unregister_api=*/no_unreg.available(),
                in_bufs, in_st, out_bufs, out_st,
                [&](void*) { events.push_back("unreg"); return true; },
                [&](void* b) { events.push_back("destroy_buf:" + std::to_string(reinterpret_cast<uintptr_t>(b))); },
                [&]() { events.push_back("destroy_compiled"); },
                [&]() { events.push_back("destroy_model"); },
                [&]() { events.push_back("destroy_env"); });
            const std::vector<std::string> expected_skip = {
                "destroy_buf:4097",
                "destroy_buf:4098",
                "destroy_buf:8193",
                "destroy_compiled",
                "destroy_model",
                "destroy_env",
            };
            assert(events == expected_skip);
        }

        // (2) Partial registration failure AFTER both inputs & outputs registered, WITH rollback
        //     unregister failures on one input (in1) and one output (out0):
        //     - destructor MUST NOT retry unregister on already-failed rollback slots;
        //     - full teardown order MUST be:
        //       normal buffers -> destroy_compiled -> deferred buffers (each strictly once) ->
        //       destroy_model -> destroy_env.
        {
            void* in0 = reinterpret_cast<void*>(0x10);
            void* in1 = reinterpret_cast<void*>(0x20);
            void* out0 = reinterpret_cast<void*>(0x30);
            void* out1 = reinterpret_cast<void*>(0x40);
            std::vector<void*> in_bufs = {in0, in1};
            std::vector<void*> out_bufs = {out0, out1};
            std::vector<voice_litert::BufferRegState> in_st, out_st;
            std::vector<void*> reg_log, rollback_unreg_log;
            assert(!voice_litert::register_tensor_buffers_paired(
                /*has_paired_api=*/true, in_bufs, in_st, out_bufs, out_st,
                [&](void* b) {
                    reg_log.push_back(b);
                    return b != out1;  // in0, in1, out0 succeed; out1 fails!
                },
                [&](void* b) {
                    rollback_unreg_log.push_back(b);
                    // Simulate rollback unregister failure on both an input (in1) and an output (out0).
                    return (b != in1) && (b != out0);
                }));
            assert((reg_log == std::vector<void*>{in0, in1, out0, out1}));
            assert((rollback_unreg_log == std::vector<void*>{in1, in0, out0}));
            assert(in_st[0] == voice_litert::BufferRegState::NotRegistered);
            assert(in_st[1] == voice_litert::BufferRegState::UnregisterFailedDeferDestroy);
            assert(out_st[0] == voice_litert::BufferRegState::UnregisterFailedDeferDestroy);
            assert(out_st[1] == voice_litert::BufferRegState::NotRegistered);

            std::vector<std::string> events;
            voice_litert::teardown_compiled_and_tensor_buffers(
                /*has_compiled=*/true, /*has_unregister_api=*/true,
                in_bufs, in_st, out_bufs, out_st,
                [&](void* b) {
                    events.push_back("unreg:" + std::to_string(reinterpret_cast<uintptr_t>(b)));
                    return true;
                },
                [&](void* b) {
                    events.push_back("destroy_buf:" + std::to_string(reinterpret_cast<uintptr_t>(b)));
                },
                [&]() {
                    events.push_back("destroy_compiled");
                },
                [&]() {
                    events.push_back("destroy_model");
                },
                [&]() {
                    events.push_back("destroy_env");
                });

            // Exact sequence: zero unregister retries on teardown; normal buffers (in0, out1)
            // destroyed first -> destroy_compiled -> deferred buffers (in1, out0, once each) ->
            // destroy_model -> destroy_env.
            const std::vector<std::string> expected_partial = {
                "destroy_buf:16",
                "destroy_buf:64",
                "destroy_compiled",
                "destroy_buf:32",
                "destroy_buf:48",
                "destroy_model",
                "destroy_env",
            };
            assert(events == expected_partial);
            assert(in_bufs[0] == nullptr && in_bufs[1] == nullptr &&
                   out_bufs[0] == nullptr && out_bufs[1] == nullptr);
        }

        // (3) Unregister failure during normal teardown MUST defer destroying the failed buffer
        //     strictly AFTER `destroy_compiled` and BEFORE `destroy_model` / `destroy_env`.
        {
            void* b0 = reinterpret_cast<void*>(0x100);
            void* b1 = reinterpret_cast<void*>(0x200);
            void* b2 = reinterpret_cast<void*>(0x300);
            std::vector<void*> in_bufs = {b0, b1};
            std::vector<void*> out_bufs = {b2};
            std::vector<voice_litert::BufferRegState> in_st, out_st;
            assert(voice_litert::register_tensor_buffers_paired(
                /*has_paired_api=*/true, in_bufs, in_st, out_bufs, out_st,
                [](void*) { return true; },
                [](void*) { return true; }));
            assert(in_st[0] == voice_litert::BufferRegState::Registered);
            assert(in_st[1] == voice_litert::BufferRegState::Registered);
            assert(out_st[0] == voice_litert::BufferRegState::Registered);

            std::vector<std::string> events;
            voice_litert::teardown_compiled_and_tensor_buffers(
                /*has_compiled=*/true, /*has_unregister_api=*/true,
                in_bufs, in_st, out_bufs, out_st,
                [&](void* b) {
                    events.push_back("unreg:" + std::to_string(reinterpret_cast<uintptr_t>(b)));
                    return b != b1;  // b1 fails unregister!
                },
                [&](void* b) {
                    events.push_back("destroy_buf:" + std::to_string(reinterpret_cast<uintptr_t>(b)));
                },
                [&]() {
                    events.push_back("destroy_compiled");
                },
                [&]() {
                    events.push_back("destroy_model");
                },
                [&]() {
                    events.push_back("destroy_env");
                });
            const std::vector<std::string> expected = {
                "unreg:256",
                "unreg:512",
                "unreg:768",
                "destroy_buf:256",
                "destroy_buf:768",
                "destroy_compiled",
                "destroy_buf:512",
                "destroy_model",
                "destroy_env",
            };
            assert(events == expected);
            assert(in_bufs[0] == nullptr && in_bufs[1] == nullptr && out_bufs[0] == nullptr);
        }
    }

    // 10e. commit_outputs_transactional: happy path, NaN transactionality, lock/null/size/unlock errors.
    {
        std::vector<float> dev0 = {1.0f, 2.0f, -3.5f, 4.25f};
        std::vector<float> dev1 = {10.0f, -0.0f, 30.0f};
        std::vector<float> caller0(4u, -99.0f);
        std::vector<float> caller1(3u, -88.0f);
        // Deliberately reorder caller descriptors (`out_slot_map = {1, 0}`).
        VoiceTensorOut outs[2] = {
            make_out("b", caller1.data(), {3}),
            make_out("a", caller0.data(), {4}),
        };
        const uint32_t slot_map[2] = {1u, 0u};
        const size_t copy_elems[2] = {4u, 3u};
        size_t packed_bytes[2] = {16u, 12u};
        void* mapped_ptrs[2] = {nullptr, nullptr};
        void* dev_ptrs[2] = {dev0.data(), dev1.data()};

        int lock_cnt[2] = {0, 0};
        int unlock_cnt[2] = {0, 0};
        int fail_lock_slot = -1;
        int null_map_slot = -1;
        int fail_unlock_slot = -1;
        auto reset_io = [&]() {
            lock_cnt[0] = lock_cnt[1] = 0;
            unlock_cnt[0] = unlock_cnt[1] = 0;
            fail_lock_slot = null_map_slot = fail_unlock_slot = -1;
            std::fill(caller0.begin(), caller0.end(), -99.0f);
            std::fill(caller1.begin(), caller1.end(), -88.0f);
        };
        auto lock_fn = [&](size_t s, void** p) {
            if (static_cast<int>(s) == fail_lock_slot) return false;
            ++lock_cnt[s];
            *p = (static_cast<int>(s) == null_map_slot) ? nullptr : dev_ptrs[s];
            return true;
        };
        auto unlock_fn = [&](size_t s) {
            ++unlock_cnt[s];
            return static_cast<int>(s) != fail_unlock_slot;
        };

        // Happy path.
        reset_io();
        size_t failed_slot = 99u;
        assert(voice_litert::commit_outputs_transactional(
                   2u, outs, slot_map, copy_elems, packed_bytes, mapped_ptrs,
                   lock_fn, unlock_fn, &failed_slot) == voice_litert::OutputCommitOutcome::Ok);
        assert(lock_cnt[0] == 1 && lock_cnt[1] == 1 && unlock_cnt[0] == 1 && unlock_cnt[1] == 1);
        assert(std::memcmp(caller0.data(), dev0.data(), 16u) == 0);
        assert(std::memcmp(caller1.data(), dev1.data(), 12u) == 0);

        // Non-finite in slot 1 MUST NOT mutate caller0 OR caller1, and MUST unlock both!
        reset_io();
        dev1[2] = std::numeric_limits<float>::quiet_NaN();
        assert(voice_litert::commit_outputs_transactional(
                   2u, outs, slot_map, copy_elems, packed_bytes, mapped_ptrs,
                   lock_fn, unlock_fn, &failed_slot) == voice_litert::OutputCommitOutcome::NonFinite);
        assert(failed_slot == 1u);
        assert(lock_cnt[0] == 1 && lock_cnt[1] == 1 && unlock_cnt[0] == 1 && unlock_cnt[1] == 1);
        for (float v : caller0) assert(v == -99.0f);
        for (float v : caller1) assert(v == -88.0f);
        dev1[2] = 30.0f;

        // LockError on slot 1 unlocks slot 0 and mutates nothing.
        reset_io();
        fail_lock_slot = 1;
        assert(voice_litert::commit_outputs_transactional(
                   2u, outs, slot_map, copy_elems, packed_bytes, mapped_ptrs,
                   lock_fn, unlock_fn, &failed_slot) == voice_litert::OutputCommitOutcome::LockError);
        assert(failed_slot == 1u && lock_cnt[0] == 1 && unlock_cnt[0] == 1 && lock_cnt[1] == 0 && unlock_cnt[1] == 0);
        for (float v : caller0) assert(v == -99.0f);

        // NullMapped on slot 1 unlocks BOTH slot 0 and slot 1 and mutates nothing.
        reset_io();
        null_map_slot = 1;
        assert(voice_litert::commit_outputs_transactional(
                   2u, outs, slot_map, copy_elems, packed_bytes, mapped_ptrs,
                   lock_fn, unlock_fn, &failed_slot) == voice_litert::OutputCommitOutcome::NullMapped);
        assert(failed_slot == 1u && lock_cnt[0] == 1 && lock_cnt[1] == 1 && unlock_cnt[0] == 1 && unlock_cnt[1] == 1);
        for (float v : caller0) assert(v == -99.0f);

        // SizeInsufficient on slot 1 unlocks slot 0 and mutates nothing.
        reset_io();
        packed_bytes[1] = 8u;
        assert(voice_litert::commit_outputs_transactional(
                   2u, outs, slot_map, copy_elems, packed_bytes, mapped_ptrs,
                   lock_fn, unlock_fn, &failed_slot) == voice_litert::OutputCommitOutcome::SizeInsufficient);
        assert(failed_slot == 1u && lock_cnt[0] == 1 && unlock_cnt[0] == 1 && lock_cnt[1] == 0);
        for (float v : caller0) assert(v == -99.0f);
        packed_bytes[1] = 12u;

        // Post-commit UnlockError on slot 0: finite outputs were already committed prior
        // to unlock, slot 1 is still unlocked (zero leaked locks), and UnlockError is returned
        // so the caller discards the failed step.
        reset_io();
        fail_unlock_slot = 0;
        assert(voice_litert::commit_outputs_transactional(
                   2u, outs, slot_map, copy_elems, packed_bytes, mapped_ptrs,
                   lock_fn, unlock_fn, &failed_slot) == voice_litert::OutputCommitOutcome::UnlockError);
        assert(failed_slot == 0u && lock_cnt[0] == 1 && lock_cnt[1] == 1 && unlock_cnt[0] == 1 && unlock_cnt[1] == 1);
        assert(std::memcmp(caller0.data(), dev0.data(), 16u) == 0);
        assert(std::memcmp(caller1.data(), dev1.data(), 12u) == 0);
    }
}

}  // namespace

int main() {
    // 1. Target tag classification & Android CPU rejection
    assert(voice_litert::classify_litert_target_tag(nullptr) == voice_litert::TargetKind::AutoSelfProbe);
    assert(voice_litert::classify_litert_target_tag("") == voice_litert::TargetKind::AutoSelfProbe);
    assert(voice_litert::classify_litert_target_tag("litert:npu") == voice_litert::TargetKind::Npu);
    assert(voice_litert::classify_litert_target_tag("litert:gpu") == voice_litert::TargetKind::Gpu);
    assert(voice_litert::classify_litert_target_tag("litert:cpu") == voice_litert::TargetKind::Cpu);
    assert(voice_litert::classify_litert_target_tag("qnn:v79") == voice_litert::TargetKind::Unsupported);
    assert(voice_litert::classify_litert_target_tag("litert:tpu") == voice_litert::TargetKind::Unsupported);

    assert(!voice_litert::is_litert_cpu_allowed(true, "1"));
    assert(!voice_litert::is_litert_cpu_allowed(true, nullptr));
    assert(!voice_litert::is_litert_cpu_allowed(false, nullptr));
    assert(!voice_litert::is_litert_cpu_allowed(false, "0"));
    assert(voice_litert::is_litert_cpu_allowed(false, "1"));

    // 1a. MediaTek Neuron adapter candidates preserve existing priority and append generic name
    {
        const char* expected[] = {
            "libneuronusdk_adapter.mtk.so",
            "libneuron_adapter_mgvi.so",
            "libneuronusdk_adapter.10.mtk.so",
            "libneuronusdk_adapter.9.mtk.so",
            "libneuronusdk_adapter.8.mtk.so",
            "libneuron_adapter.so",
            "libneuronusdk_adapter.so",
        };
        constexpr size_t kExpectedCount = sizeof(expected) / sizeof(expected[0]);
        constexpr size_t kActualCount =
            sizeof(voice_litert::kMtkNeuronAdapterCandidates) /
            sizeof(voice_litert::kMtkNeuronAdapterCandidates[0]);
        static_assert(kActualCount == kExpectedCount);
        for (size_t i = 0; i < kExpectedCount; ++i) {
            assert(std::string(voice_litert::kMtkNeuronAdapterCandidates[i]) == expected[i]);
        }
    }

    // 1b. Auto-register accelerator mask isolates each requested target strictly
    {
        constexpr uint32_t kCpu = 1u << 0;
        constexpr uint32_t kGpu = 1u << 1;
        constexpr uint32_t kNpu = 1u << 2;
        static_assert(voice_litert::auto_register_accelerators_mask(
                          voice_litert::TargetKind::Npu, kNpu, kGpu, kCpu) == kNpu);
        static_assert(voice_litert::auto_register_accelerators_mask(
                          voice_litert::TargetKind::Gpu, kNpu, kGpu, kCpu) == kGpu);
        static_assert(voice_litert::auto_register_accelerators_mask(
                          voice_litert::TargetKind::Cpu, kNpu, kGpu, kCpu) == kCpu);
        static_assert(voice_litert::auto_register_accelerators_mask(
                          voice_litert::TargetKind::AutoSelfProbe, kNpu, kGpu, kCpu) == 0u);
        static_assert(voice_litert::auto_register_accelerators_mask(
                          voice_litert::TargetKind::Unsupported, kNpu, kGpu, kCpu) == 0u);
        assert(voice_litert::auto_register_accelerators_mask(
                   voice_litert::TargetKind::Npu, kNpu, kGpu, kCpu) == kNpu);
        assert(voice_litert::auto_register_accelerators_mask(
                   voice_litert::TargetKind::Gpu, kNpu, kGpu, kCpu) == kGpu);
        assert(voice_litert::auto_register_accelerators_mask(
                   voice_litert::TargetKind::Cpu, kNpu, kGpu, kCpu) == kCpu);
        assert(voice_litert::auto_register_accelerators_mask(
                   voice_litert::TargetKind::AutoSelfProbe, kNpu, kGpu, kCpu) == 0u);
        assert(voice_litert::auto_register_accelerators_mask(
                   voice_litert::TargetKind::Unsupported, kNpu, kGpu, kCpu) == 0u);
    }

    // 1c. MediaTek opaque options configure Neuron compiler flags safely on MediaTek NPU
    {
        assert(std::string(voice_litert::kMediatekOpaqueOptionsId) == "mediatek");
        const std::string expected_base =
            "use_get_supported_operations = false\n"
            "performance_mode = 1\n"
            "optimization_hint = 3\n";
        const std::string expected_with_l1 =
            "use_get_supported_operations = false\n"
            "performance_mode = 1\n"
            "optimization_hint = 3\n"
            "l1_cache_optimizations = true\n";
        assert(std::string(voice_litert::kMediatekCompileOptionsBaseToml) == expected_base);
        assert(std::string(voice_litert::kMediatekCompileOptionsWithL1Toml) == expected_with_l1);

        assert(std::string(voice_litert::mediatek_compile_options_toml(
                   voice_litert::TargetKind::Npu, true, false)) == expected_base);
        assert(std::string(voice_litert::mediatek_compile_options_toml(
                   voice_litert::TargetKind::Npu, true, true)) == expected_with_l1);
        for (bool l1 : {false, true}) {
            assert(voice_litert::mediatek_compile_options_toml(
                       voice_litert::TargetKind::Npu, false, l1) == nullptr);
            assert(voice_litert::mediatek_compile_options_toml(
                       voice_litert::TargetKind::Gpu, true, l1) == nullptr);
            assert(voice_litert::mediatek_compile_options_toml(
                       voice_litert::TargetKind::Gpu, false, l1) == nullptr);
            assert(voice_litert::mediatek_compile_options_toml(
                       voice_litert::TargetKind::Cpu, true, l1) == nullptr);
            assert(voice_litert::mediatek_compile_options_toml(
                       voice_litert::TargetKind::Cpu, false, l1) == nullptr);
            assert(voice_litert::mediatek_compile_options_toml(
                       voice_litert::TargetKind::AutoSelfProbe, true, l1) == nullptr);
            assert(voice_litert::mediatek_compile_options_toml(
                       voice_litert::TargetKind::AutoSelfProbe, false, l1) == nullptr);
            assert(voice_litert::mediatek_compile_options_toml(
                       voice_litert::TargetKind::Unsupported, true, l1) == nullptr);
            assert(voice_litert::mediatek_compile_options_toml(
                       voice_litert::TargetKind::Unsupported, false, l1) == nullptr);
        }
    }

    // 2. Finiteness checks
    {
        const float ok[3] = {0.0f, -1.5f, 42.25f};
        const float nan_v[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
        const float inf_v[2] = {std::numeric_limits<float>::infinity(), 0.0f};
        assert(voice_litert::all_finite_f32_bytes(ok, 3));
        assert(voice_litert::all_finite_f32_bytes(nullptr, 0));
        assert(!voice_litert::all_finite_f32_bytes(nullptr, 1));
        assert(!voice_litert::all_finite_f32_bytes(nan_v, 2));
        assert(!voice_litert::all_finite_f32_bytes(inf_v, 2));
    }

    // 3. Subgraph ID safety
    assert(voice_litert::is_safe_subgraph_id("voxcpm2.locdit.b1"));
    assert(voice_litert::is_safe_subgraph_id("voxcpm2.locenc.b4"));
    assert(!voice_litert::is_safe_subgraph_id(""));
    assert(!voice_litert::is_safe_subgraph_id("../escape"));
    assert(!voice_litert::is_safe_subgraph_id(".hidden"));
    assert(!voice_litert::is_safe_subgraph_id("a/b"));

    // 4. Delegation metrics formatting
    {
        const std::string s = voice_litert::format_delegation_summary(
            42, {{"NpuAccelerator", 38}, {"CpuAccelerator", 4}});
        assert(s == "delegated=38/42 nodes [NpuAccelerator:38,CpuAccelerator:4]");
        const std::string zero = voice_litert::format_delegation_summary(
            10, {{"XNNPACK", 10}});
        assert(zero == "delegated=0/10 nodes [XNNPACK:10]");
    }

    // 5. Stateless plan reflection & matching (VoxCPM2 LocDiT B1 / B4 & LocEnc)
    auto td = [](const std::string& name, std::vector<int64_t> shape, bool is_f32 = true) {
        voice_litert::TensorDesc d;
        d.name = name;
        d.is_float32 = is_f32;
        d.shape = std::move(shape);
        return d;
    };
    auto make_in = [](const char* name, float* buf, std::initializer_list<uint32_t> dims) {
        VoiceTensorIn t{};
        t.name = name;
        t.data = buf;
        t.rank = static_cast<uint32_t>(dims.size());
        size_t i = 0;
        for (uint32_t d : dims) t.dims[i++] = d;
        return t;
    };

    {
        // LocDiT B4 (shared batch=4, sin_t/sin_dt unbatched)
        voice_litert::StatelessPlan plan;
        std::string err;
        assert(voice_litert::build_stateless_plan(
            {
                td("x_in", {4, 4, 64}),
                td("mu_in", {4, 2, 1024}),
                td("cond_in", {4, 4, 64}),
                td("sin_t", {1, 1024}),
                td("sin_dt", {1, 1024}),
            },
            {td("vel_out", {4, 8, 64})},
            4u, &plan, &err));
        assert(plan.static_batch == 4u);
        assert(plan.inputs[0].batched && !plan.inputs[3].batched && plan.outputs[0].batched);

        float dummy = 0.0f;
        uint32_t in_map[5]{}, out_map[1]{};
        size_t in_copy[5]{}, out_copy[1]{};
        // Reordered partial batch=2
        VoiceTensorIn call_b2[5] = {
            make_in("sin_dt", &dummy, {1, 1024}),
            make_in("mu_in", &dummy, {2, 2, 1024}),
            make_in("x_in", &dummy, {2, 4, 64}),
            make_in("cond_in", &dummy, {2, 4, 64}),
            make_in("sin_t", &dummy, {1, 1024}),
        };
        VoiceTensorOut out_b2[1] = {make_out("vel_out", &dummy, {2, 8, 64})};
        assert(voice_litert::match_stateless_call(
            plan, 2u, call_b2, 5u, out_b2, 1u, in_map, out_map, in_copy, out_copy, &err));
        assert(in_copy[0] == 512u && in_copy[1] == 4096u && out_copy[0] == 1024u);

        // Pre-padded batch=2 with dims[0]=4
        VoiceTensorIn call_b4[5] = {
            make_in("x_in", &dummy, {4, 4, 64}),
            make_in("mu_in", &dummy, {4, 2, 1024}),
            make_in("cond_in", &dummy, {4, 4, 64}),
            make_in("sin_t", &dummy, {1, 1024}),
            make_in("sin_dt", &dummy, {1, 1024}),
        };
        VoiceTensorOut out_b4[1] = {make_out("vel_out", &dummy, {4, 8, 64})};
        assert(voice_litert::match_stateless_call(
            plan, 2u, call_b4, 5u, out_b4, 1u, in_map, out_map, in_copy, out_copy, &err));
        assert(in_copy[0] == 1024u && out_copy[0] == 2048u);

        // Negative cases: mismatch lanes, batch_size=5, duplicate, unknown, non-f32, dynamic dim
        assert(!voice_litert::match_stateless_call(
            plan, 2u, call_b2, 5u, out_b4, 1u, in_map, out_map, in_copy, out_copy, &err));
        assert(!voice_litert::match_stateless_call(
            plan, 5u, call_b4, 5u, out_b4, 1u, in_map, out_map, in_copy, out_copy, &err));
        call_b2[0].name = "x_in";
        assert(!voice_litert::match_stateless_call(
            plan, 2u, call_b2, 5u, out_b2, 1u, in_map, out_map, in_copy, out_copy, &err));
        call_b2[0].name = "unknown";
        assert(!voice_litert::match_stateless_call(
            plan, 2u, call_b2, 5u, out_b2, 1u, in_map, out_map, in_copy, out_copy, &err));

        voice_litert::StatelessPlan bad;
        assert(!voice_litert::build_stateless_plan({td("x", {1, 4}, false)}, {td("y", {1, 4})}, 4u, &bad, &err));
        assert(!voice_litert::build_stateless_plan({td("x", {1, -1})}, {td("y", {1, 4})}, 4u, &bad, &err));
        assert(!voice_litert::build_stateless_plan({td("x", {1, 2, 3, 4, 5})}, {td("y", {1, 4})}, 4u, &bad, &err));
        // UINT32_MAX shape overflow guard (parity with QNN graph_plan.h)
        const int64_t too_big = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
        size_t numel_out = 0u;
        assert(!voice_litert::checked_shape_numel({1, too_big}, &numel_out));
        assert(!voice_litert::build_stateless_plan({td("x", {1, too_big})}, {td("y", {1, 4})}, 4u, &bad, &err));
        assert(voice_litert::checked_shape_numel({1, static_cast<int64_t>(std::numeric_limits<uint32_t>::max())}, &numel_out));
        assert(numel_out == static_cast<size_t>(std::numeric_limits<uint32_t>::max()));
    }

    // 5b. Perf hint and stateless run params validation
    {
        std::string verr;
        assert(voice_litert::validate_perf_hint(VOICE_PERF_BURST, &verr));
        assert(voice_litert::validate_perf_hint(VOICE_PERF_SUSTAINED, &verr));
        assert(voice_litert::validate_perf_hint(VOICE_PERF_BALANCED, &verr));
        assert(voice_litert::validate_perf_hint(VOICE_PERF_ECO, &verr));
        assert(!voice_litert::validate_perf_hint(VOICE_PERF_ECO + 1u, &verr));

        assert(!voice_litert::validate_stateless_run_params(nullptr, &verr));
        VoiceAccelRunParams p{};
        p.batch_size = 1u;
        p.perf_hint = VOICE_PERF_BALANCED;
        p.seq_pos = 0u;
        p.flags = 0u;
        assert(voice_litert::validate_stateless_run_params(&p, &verr));

        p.perf_hint = VOICE_PERF_ECO + 1u;
        assert(!voice_litert::validate_stateless_run_params(&p, &verr));
        p.perf_hint = VOICE_PERF_BALANCED;

        p.seq_pos = 1u;
        assert(!voice_litert::validate_stateless_run_params(&p, &verr));
        p.seq_pos = 0u;

        p.flags = 1u;
        assert(!voice_litert::validate_stateless_run_params(&p, &verr));
        p.flags = 0u;

        p.reserved[3] = 7u;
        assert(!voice_litert::validate_stateless_run_params(&p, &verr));
    }

    // 6. Manifest verification (`accel_bundle_manifest.json`) & TOCTOU-free buffer load
    const char* env_tmp = std::getenv("TMPDIR");
    const std::string tmp_root =
        (env_tmp != nullptr && env_tmp[0] != '\0') ? std::string(env_tmp) : std::string(".");
    const std::string tmp =
        voice_qnn::join_path_simple(tmp_root, "voice_litert_plan_test_" + std::to_string(::getpid()));
    std::filesystem::remove_all(tmp);
    assert(::mkdir(tmp.c_str(), 0755) == 0);

    // 6a. Compile cache dir resolver (version/fingerprint + per-subgraph isolated outside Android gen_<16hex> / bundle dir)
    assert(voice_litert::resolve_litert_compile_cache_dir(
               "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_0123456789abcdef",
               "lib_0123456789abcdef",
               "voxcpm2.locdit.b1") ==
           "/data/user/0/io.bellbird.tts/cache/litert_compile_cache/lib_0123456789abcdef_gen_0123456789abcdef/voxcpm2.locdit.b1");
    assert(voice_litert::resolve_litert_compile_cache_dir(
               "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_0123456789abcdef/",
               "2.6.0-rc1",
               "ming.dit") ==
           "/data/user/0/io.bellbird.tts/cache/litert_compile_cache/2.6.0-rc1_gen_0123456789abcdef/ming.dit");
    assert(voice_litert::resolve_litert_compile_cache_dir(
               "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_0123456789abcdef",
               "2.6.0-rc1",
               "ming.dit") !=
           voice_litert::resolve_litert_compile_cache_dir(
               "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_0123456789abcdef",
               "2.6.0-rc1",
               "ming.enc"));
    assert(voice_litert::resolve_litert_compile_cache_dir(
               "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_0123456789abcdef",
               "",
               "ming.dit").empty());
    assert(voice_litert::resolve_litert_compile_cache_dir(
               "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_0123456789abcdef",
               "../evil",
               "ming.dit").empty());
    assert(voice_litert::resolve_litert_compile_cache_dir(
               "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_0123456789abcdef",
               "2.6.0-rc1",
               "").empty());
    assert(voice_litert::resolve_litert_compile_cache_dir(
               "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_0123456789abcdef",
               "2.6.0-rc1",
               "../escape").empty());
    assert(voice_litert::resolve_litert_compile_cache_dir(
               "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_0123456789abcdef",
               "2.6.0-rc1",
               "a/b").empty());
    assert(voice_litert::resolve_litert_compile_cache_dir(
               "/some/bundle/dir",
               "lib_0123456789abcdef",
               "ming.dit").empty());

    // 6b. Compile-options cache key fingerprinting isolates distinct MediaTek TOML payloads
    {
        const std::string gen_dir =
            "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_0123456789abcdef";
        const std::string base_tag = "2.5.0_0123456789ab";
        assert(voice_litert::make_compile_cache_key_tag(base_tag, nullptr) == base_tag);
        assert(voice_litert::make_compile_cache_key_tag(base_tag, "") == base_tag);
        assert(voice_litert::make_compile_cache_key_tag("", voice_litert::kMediatekCompileOptionsBaseToml).empty());
        assert(voice_litert::make_compile_cache_key_tag("../evil", voice_litert::kMediatekCompileOptionsBaseToml).empty());

        const std::string tag_legacy =
            voice_litert::make_compile_cache_key_tag(base_tag, "use_get_supported_operations = false\n");
        const std::string tag_base =
            voice_litert::make_compile_cache_key_tag(base_tag, voice_litert::kMediatekCompileOptionsBaseToml);
        const std::string tag_l1 =
            voice_litert::make_compile_cache_key_tag(base_tag, voice_litert::kMediatekCompileOptionsWithL1Toml);
        assert(!tag_legacy.empty() && !tag_base.empty() && !tag_l1.empty());
        assert(tag_base.size() <= 48u && tag_l1.size() <= 48u);
        assert(tag_base != base_tag);
        assert(tag_l1 != base_tag);
        assert(tag_base != tag_legacy);
        assert(tag_l1 != tag_legacy);
        assert(tag_base != tag_l1);

        const std::string dir_unkeyed =
            voice_litert::resolve_litert_compile_cache_dir(gen_dir, base_tag, "ming.dit");
        const std::string dir_base =
            voice_litert::resolve_litert_compile_cache_dir(gen_dir, tag_base, "ming.dit");
        const std::string dir_l1 =
            voice_litert::resolve_litert_compile_cache_dir(gen_dir, tag_l1, "ming.dit");
        assert(!dir_base.empty() && !dir_l1.empty());
        assert(dir_base != dir_unkeyed && dir_l1 != dir_unkeyed && dir_base != dir_l1);

        // Exact 36 / 37 / 48 / 49 / 129 char base_tag boundaries + fail-closed checks.
        const std::string tag36(36u, 'a');
        const std::string tag37(37u, 'b');
        const std::string tag48(48u, 'c');
        const std::string tag49(49u, 'd');
        const std::string tag129(129u, 'e');
        const std::string k36 =
            voice_litert::make_compile_cache_key_tag(tag36, voice_litert::kMediatekCompileOptionsBaseToml);
        const std::string k37a =
            voice_litert::make_compile_cache_key_tag(tag37, voice_litert::kMediatekCompileOptionsBaseToml);
        const std::string k37b =
            voice_litert::make_compile_cache_key_tag(tag37, voice_litert::kMediatekCompileOptionsWithL1Toml);
        const std::string k48 =
            voice_litert::make_compile_cache_key_tag(tag48, voice_litert::kMediatekCompileOptionsBaseToml);
        const std::string k49a =
            voice_litert::make_compile_cache_key_tag(tag49, voice_litert::kMediatekCompileOptionsBaseToml);
        const std::string k49b =
            voice_litert::make_compile_cache_key_tag(tag49, voice_litert::kMediatekCompileOptionsWithL1Toml);
        assert(k36.size() == 48u && k36.compare(0u, 36u, tag36) == 0);
        assert(k37a.size() == 30u && k37b.size() == 30u && k37a != k37b);
        assert(k48.size() == 30u);
        assert(k49a.size() == 30u && k49b.size() == 30u && k49a != k49b && k49a != k48);
        assert(voice_litert::make_compile_cache_key_tag(tag129, voice_litert::kMediatekCompileOptionsBaseToml).empty());
        assert(voice_litert::make_compile_cache_key_tag(".leadingdot", voice_litert::kMediatekCompileOptionsBaseToml).empty());
        for (const std::string& k : {k36, k37a, k37b, k48, k49a, k49b}) {
            assert(!voice_litert::resolve_litert_compile_cache_dir(gen_dir, k, "ming.dit").empty());
        }

        // 6c. Multi-adapter MediaTek Neuron L1 capability aggregation & same-DSO ownership matrix.
        struct FakeAdapter {
            bool        present = false;
            bool        has_get_l1 = false;
            bool        has_set_l1 = false;
            const void* adapter_fbase = nullptr;
            const void* get_l1_fbase = nullptr;
            const void* set_l1_fbase = nullptr;
        };
        const void* kDepFbase = reinterpret_cast<const void*>(0x900000);
        auto make_adapter = [](bool present,
                               bool has_get,
                               bool has_set,
                               uintptr_t own_base_id,
                               const void* override_adapter_fbase = reinterpret_cast<const void*>(1u),
                               const void* override_get_fbase = reinterpret_cast<const void*>(1u),
                               const void* override_set_fbase = reinterpret_cast<const void*>(1u)) {
            const void* own = reinterpret_cast<const void*>(0x100000u + own_base_id * 0x1000u);
            const void* sentinel = reinterpret_cast<const void*>(1u);
            FakeAdapter fa{};
            fa.present = present;
            fa.has_get_l1 = has_get;
            fa.has_set_l1 = has_set;
            fa.adapter_fbase = (override_adapter_fbase == sentinel) ? own : override_adapter_fbase;
            fa.get_l1_fbase = (override_get_fbase == sentinel) ? own : override_get_fbase;
            fa.set_l1_fbase = (override_set_fbase == sentinel) ? own : override_set_fbase;
            return fa;
        };
        auto run_probe = [](bool probe_l1,
                            const std::vector<FakeAdapter>& table,
                            int* out_opens,
                            int* out_closes,
                            int* out_syms) {
            constexpr size_t kN =
                sizeof(voice_litert::kMtkNeuronAdapterCandidates) /
                sizeof(voice_litert::kMtkNeuronAdapterCandidates[0]);
            assert(table.size() == kN);
            int opens = 0, closes = 0, syms = 0;
            // Encode (idx, is_set_sym) into synthetic non-null symbol addresses for sym_fbase_fn.
            auto caps = voice_litert::probe_mtk_neuron_adapter_caps(
                probe_l1,
                [&](const char* name) -> void* {
                    for (size_t i = 0u; i < kN; ++i) {
                        if (std::strcmp(name, voice_litert::kMtkNeuronAdapterCandidates[i]) == 0) {
                            if (!table[i].present) return nullptr;
                            ++opens;
                            return reinterpret_cast<void*>(static_cast<uintptr_t>(i + 1u));
                        }
                    }
                    return nullptr;
                },
                [&](void* h) -> const void* {
                    assert(opens == closes + 1);
                    const size_t idx = static_cast<size_t>(reinterpret_cast<uintptr_t>(h)) - 1u;
                    return table[idx].adapter_fbase;
                },
                [&](void* h, const char* sym) -> void* {
                    assert(opens == closes + 1);
                    ++syms;
                    const size_t idx = static_cast<size_t>(reinterpret_cast<uintptr_t>(h)) - 1u;
                    if (std::strcmp(sym, "Neuron_getL1MemorySizeKb") == 0) {
                        return table[idx].has_get_l1
                            ? reinterpret_cast<void*>(static_cast<uintptr_t>(0x100u + idx * 2u))
                            : nullptr;
                    }
                    if (std::strcmp(sym, "NeuronCompilation_setL1MemorySizeKb") == 0) {
                        return table[idx].has_set_l1
                            ? reinterpret_cast<void*>(static_cast<uintptr_t>(0x100u + idx * 2u + 1u))
                            : nullptr;
                    }
                    return nullptr;
                },
                [&](const void* sym) -> const void* {
                    assert(opens == closes + 1);
                    const uintptr_t raw = reinterpret_cast<uintptr_t>(sym) - 0x100u;
                    const size_t idx = static_cast<size_t>(raw / 2u);
                    const bool is_set = (raw % 2u) != 0u;
                    return is_set ? table[idx].set_l1_fbase : table[idx].get_l1_fbase;
                },
                [&](void*) { ++closes; });
            if (out_opens) *out_opens = opens;
            if (out_closes) *out_closes = closes;
            if (out_syms) *out_syms = syms;
            return caps;
        };

        constexpr size_t kCandN =
            sizeof(voice_litert::kMtkNeuronAdapterCandidates) /
            sizeof(voice_litert::kMtkNeuronAdapterCandidates[0]);
        int opens = 0, closes = 0, syms = 0;

        // None loadable -> ready=false, has_l1=false.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(!c.ready && !c.has_l1_cache_api && opens == 0 && closes == 0 && syms == 0);
        }
        // Single adapter missing Neuron_getL1MemorySizeKb only -> ready=true, has_l1=false.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[0] = make_adapter(true, false, true, 0u);
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(c.ready && !c.has_l1_cache_api && opens == 1 && closes == 1);
        }
        // Single adapter missing NeuronCompilation_setL1MemorySizeKb only -> ready=true, has_l1=false.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[0] = make_adapter(true, true, false, 0u);
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(c.ready && !c.has_l1_cache_api && opens == 1 && closes == 1);
        }
        // Single adapter exporting BOTH symbols in its own DSO -> ready=true, has_l1=true.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[2] = make_adapter(true, true, true, 2u);
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(c.ready && c.has_l1_cache_api && opens == 1 && closes == 1);
        }
        // Negative (same-DSO): get_l1 in adapter DSO, set_l1 resolved from DT_NEEDED dep -> fail closed.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[0] = make_adapter(true, true, true, 0u,
                                  reinterpret_cast<const void*>(1u),
                                  reinterpret_cast<const void*>(1u),
                                  kDepFbase);
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(c.ready && !c.has_l1_cache_api && opens == 1 && closes == 1);
        }
        // Negative (same-DSO): set_l1 in adapter DSO, get_l1 resolved from DT_NEEDED dep -> fail closed.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[0] = make_adapter(true, true, true, 0u,
                                  reinterpret_cast<const void*>(1u),
                                  kDepFbase,
                                  reinterpret_cast<const void*>(1u));
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(c.ready && !c.has_l1_cache_api && opens == 1 && closes == 1);
        }
        // Negative (dependency-only): BOTH symbols share same DSO, but it is a DT_NEEDED dep != adapter -> fail closed.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[0] = make_adapter(true, true, true, 0u,
                                  reinterpret_cast<const void*>(1u),
                                  kDepFbase,
                                  kDepFbase);
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(c.ready && !c.has_l1_cache_api && opens == 1 && closes == 1);
        }
        // Negative (dladdr/base lookup failure): adapter_fbase is nullptr -> fail closed.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[0] = make_adapter(true, true, true, 0u, nullptr);
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(c.ready && !c.has_l1_cache_api && opens == 1 && closes == 1);
        }
        // Negative (dladdr failure on symbol): sym_fbase_fn returns nullptr -> fail closed.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[0] = make_adapter(true, true, true, 0u,
                                  reinterpret_cast<const void*>(1u),
                                  nullptr,
                                  reinterpret_cast<const void*>(1u));
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(c.ready && !c.has_l1_cache_api && opens == 1 && closes == 1);
        }
        // Mixed capabilities across multiple adapters (both candidate orders) -> conservative has_l1=false.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[0] = make_adapter(true, true, true, 0u);
            tbl[5] = make_adapter(true, false, false, 5u);
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(c.ready && !c.has_l1_cache_api && opens == 2 && closes == 2);
        }
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[0] = make_adapter(true, true, false, 0u);
            tbl[5] = make_adapter(true, true, true, 5u);
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(c.ready && !c.has_l1_cache_api && opens == 2 && closes == 2);
        }
        // Multiple adapters ALL exporting both symbols in their own DSO -> ready=true, has_l1=true.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[0] = make_adapter(true, true, true, 0u);
            tbl[1] = make_adapter(true, true, true, 1u);
            auto c = run_probe(true, tbl, &opens, &closes, &syms);
            assert(c.ready && c.has_l1_cache_api && opens == 2 && closes == 2);
        }
        // Fast probe_v3 path (`probe_l1=false`) stops on first loadable adapter with 0 dlsym calls.
        {
            std::vector<FakeAdapter> tbl(kCandN);
            tbl[0] = make_adapter(true, true, true, 0u);
            tbl[1] = make_adapter(true, true, true, 1u);
            auto c = run_probe(false, tbl, &opens, &closes, &syms);
            assert(c.ready && !c.has_l1_cache_api && opens == 1 && closes == 1 && syms == 0);
        }
    }

    const uint8_t fp[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const std::string fp_hex = voice_qnn::hex_fingerprint16(fp);
    const std::string sg = "voxcpm2.locdit.b1";
    const std::string fname = sg + ".tflite";
    const std::string fpath = voice_qnn::join_path_simple(tmp, fname);
    write_file(fpath, "TFL3_FAKE_MODEL_PAYLOAD");
    const std::string fsha = voice_qnn::sha256_file_hex(fpath);

    std::string merr;
    // Missing manifest fails closed
    assert(!voice_litert::verify_litert_bundle_manifest(tmp, fp, "litert:npu", sg, fname, &merr));

    auto write_manifest = [&](const std::string& body) {
        write_file(voice_qnn::join_path_simple(tmp, "accel_bundle_manifest.json"), body);
    };

    const std::string good_json =
        "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"litert\","
        "\"target_tag\":\"litert:npu\",\"model_fp\":\"" + fp_hex + "\","
        "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + fname + "\":\"" + fsha + "\"}}}}";
    write_manifest(good_json);
    voice_litert::MappedFile loaded_map;
    assert(voice_litert::verify_litert_bundle_manifest(
        tmp, fp, "litert:npu", sg, fname, &merr, &loaded_map));
    assert(static_cast<bool>(loaded_map));
    assert(!loaded_map.empty());
    assert(loaded_map.size() == std::strlen("TFL3_FAKE_MODEL_PAYLOAD"));
    assert(std::string(
               reinterpret_cast<const char*>(loaded_map.data()),
               loaded_map.size()) == "TFL3_FAKE_MODEL_PAYLOAD");
    // Drop clean file-backed pages and verify transparent page-fault reload (zero UAF).
    loaded_map.advise_dontneed();
    assert(std::string(
               reinterpret_cast<const char*>(loaded_map.data()),
               loaded_map.size()) == "TFL3_FAKE_MODEL_PAYLOAD");

    // Wrong target_tag / model_fp / runtime_abi / backend_id must fail
    assert(!voice_litert::verify_litert_bundle_manifest(tmp, fp, "litert:gpu", sg, fname, &merr));
    // runtime_compat.litert_version compatibility & malformed checks
    auto rc_manifest = [&](const std::string& rc) {
        return "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"litert\","
               "\"target_tag\":\"litert:npu\",\"model_fp\":\"" + fp_hex + "\"," + rc +
               "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + fname + "\":\"" + fsha + "\"}}}}";
    };
    assert(voice_litert::is_valid_litert_version("2.5"));
    assert(voice_litert::is_valid_litert_version("2.5.0"));
    assert(voice_litert::is_valid_litert_version("2.5.0-rc.1+build.42"));
    for (const char* bad_ver : {"", "..", "2", "2.", "2.5.", "2.5.foo", "2.5+", "2.5-", "2.5.0.1", "2.5..0", "2.5.0-rc..1", "2.5.0+build."}) {
        assert(!voice_litert::is_valid_litert_version(bad_ver));
    }
    // Fallback to compile-time SDK version rejects incompatible 2.6.0 when runtime symbol is absent.
    const std::string fallback_ver = voice_litert::select_litert_compat_version("", "2.5.0");
    assert(fallback_ver == "2.5.0");
    assert(voice_litert::select_litert_compat_version("2.7.1", "2.5.0") == "2.7.1");
    write_manifest(rc_manifest("\"runtime_compat\":{\"litert_version\":\"2.6.0\"},"));
    assert(!voice_litert::verify_litert_bundle_manifest(
        tmp, fp, "litert:npu", sg, fname, &merr, nullptr, 1024u * 1024u, fallback_ver));
    write_manifest(rc_manifest("\"runtime_compat\":{\"litert_version\":\"2.5.3\"},"));
    assert(voice_litert::verify_litert_bundle_manifest(
        tmp, fp, "litert:npu", sg, fname, &merr, nullptr, 1024u * 1024u, "2.5.0"));
    assert(!voice_litert::verify_litert_bundle_manifest(
        tmp, fp, "litert:npu", sg, fname, &merr, nullptr, 1024u * 1024u, "2.6.0"));
    // Unknown runtime version still rejects malformed manifest versions.
    write_manifest(rc_manifest("\"runtime_compat\":{\"litert_version\":\"2.5.foo\"},"));
    assert(!voice_litert::verify_litert_bundle_manifest(
        tmp, fp, "litert:npu", sg, fname, &merr, nullptr, 1024u * 1024u, ""));
    for (const char* bad_rc : {
             "\"runtime_compat\":[],",
             "\"runtime_compat\":{\"litert_version\":\"\"},",
             "\"runtime_compat\":{\"litert_version\":\"2.5+\"},",
             "\"runtime_compat\":{\"litert_version\":\"bad!\"},",
             "\"runtime_compat\":{\"litert_version\":25},",
             "\"runtime_compat\":{\"litert_version\":null},",
         }) {
        write_manifest(rc_manifest(bad_rc));
        assert(!voice_litert::verify_litert_bundle_manifest(
            tmp, fp, "litert:npu", sg, fname, &merr, nullptr, 1024u * 1024u, "2.5.0"));
    }
    uint8_t wrong_fp[16];
    std::memcpy(wrong_fp, fp, 16);
    wrong_fp[0] ^= 0xFFu;
    assert(!voice_litert::verify_litert_bundle_manifest(tmp, wrong_fp, "litert:npu", sg, fname, &merr));
    write_manifest(
        "{\"schema_version\":1,\"runtime_abi\":2,\"backend_id\":\"litert\","
        "\"target_tag\":\"litert:npu\",\"model_fp\":\"" + fp_hex + "\","
        "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + fname + "\":\"" + fsha + "\"}}}}");
    assert(!voice_litert::verify_litert_bundle_manifest(tmp, fp, "litert:npu", sg, fname, &merr));
    write_manifest(
        "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\","
        "\"target_tag\":\"litert:npu\",\"model_fp\":\"" + fp_hex + "\","
        "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + fname + "\":\"" + fsha + "\"}}}}");
    assert(!voice_litert::verify_litert_bundle_manifest(tmp, fp, "litert:npu", sg, fname, &merr));

    // Tampered .tflite bytes must fail SHA-256 check and leave out_primary_map empty
    write_manifest(good_json);
    write_file(fpath, "TAMPERED_TFLITE_BYTES");
    assert(!voice_litert::verify_litert_bundle_manifest(tmp, fp, "litert:npu", sg, fname, &merr));
    assert(!voice_litert::verify_litert_bundle_manifest(
        tmp, fp, "litert:npu", sg, fname, &merr, &loaded_map));
    assert(!loaded_map && loaded_map.empty() && loaded_map.data() == nullptr && loaded_map.size() == 0u);

    // Symlinked .tflite must fail O_NOFOLLOW check
    const std::string ext_file = voice_qnn::join_path_simple(tmp_root, "voice_litert_ext_" + std::to_string(::getpid()) + ".tflite");
    write_file(ext_file, "TFL3_FAKE_MODEL_PAYLOAD");
    ::unlink(fpath.c_str());
    assert(::symlink(ext_file.c_str(), fpath.c_str()) == 0);
    assert(!voice_litert::verify_litert_bundle_manifest(tmp, fp, "litert:npu", sg, fname, &merr));

    // 7. MappedFile direct tests: move-only contract, multi-page MADV_DONTNEED, unlink safety,
    //    error paths (null out_map, missing, symlink, empty, > max_bytes), idempotent reset().
    static_assert(!std::is_copy_constructible_v<voice_litert::MappedFile>);
    static_assert(!std::is_copy_assignable_v<voice_litert::MappedFile>);
    static_assert(std::is_move_constructible_v<voice_litert::MappedFile>);
    static_assert(std::is_move_assignable_v<voice_litert::MappedFile>);

    {
        voice_litert::MappedFile empty_map;
        assert(!empty_map && empty_map.empty() && empty_map.data() == nullptr && empty_map.size() == 0u);
        empty_map.advise_dontneed();  // safe no-op
        empty_map.reset();
        empty_map.reset();

        std::string map_err;
        assert(!voice_litert::map_regular_file_nofollow(ext_file, 1024u, nullptr, &map_err));
        assert(!voice_litert::map_regular_file_nofollow(
            voice_qnn::join_path_simple(tmp, "does_not_exist.tflite"), 1024u, &empty_map, &map_err));
        assert(!empty_map);
        // Symlink rejected
        assert(!voice_litert::map_regular_file_nofollow(fpath, 1024u, &empty_map, &map_err));
        assert(!empty_map);

        // Empty file rejected
        const std::string zero_file = voice_qnn::join_path_simple(tmp, "empty.tflite");
        write_file(zero_file, "");
        assert(!voice_litert::map_regular_file_nofollow(zero_file, 1024u, &empty_map, &map_err));
        assert(!empty_map);

        // Exceeds max_bytes rejected
        assert(!voice_litert::map_regular_file_nofollow(ext_file, 4u, &empty_map, &map_err));
        assert(!empty_map);

        // Multi-page file (64 KiB + 17 bytes): map, unlink, advise_dontneed, read back, move, reset
        const std::string mp_path = voice_qnn::join_path_simple(tmp, "multipage.tflite");
        std::string mp_payload(65536u + 17u, '\0');
        for (size_t i = 0; i < mp_payload.size(); ++i) {
            mp_payload[i] = static_cast<char>((i * 37u + 13u) & 0xFFu);
        }
        write_file(mp_path, mp_payload);

        voice_litert::MappedFile m1;
        assert(voice_litert::map_regular_file_nofollow(mp_path, mp_payload.size(), &m1, &map_err));
        assert(static_cast<bool>(m1) && m1.size() == mp_payload.size());
        const uint8_t* orig_ptr = m1.data();
        const size_t orig_size = m1.size();

        // Unlink after map succeeds; fd is already closed, kernel keeps inode pinned (no SIGBUS).
        assert(::unlink(mp_path.c_str()) == 0);
        m1.advise_dontneed();
        assert(std::memcmp(m1.data(), mp_payload.data(), mp_payload.size()) == 0);

        // Move construct transfers ownership cleanly
        voice_litert::MappedFile m2(std::move(m1));
        assert(!m1 && m1.empty() && m1.data() == nullptr && m1.size() == 0u);
        assert(static_cast<bool>(m2) && m2.data() == orig_ptr && m2.size() == orig_size);
        m2.advise_dontneed();
        assert(std::memcmp(m2.data(), mp_payload.data(), mp_payload.size()) == 0);

        // Move assign into an already-live MappedFile releases the old mapping cleanly
        voice_litert::MappedFile m3;
        assert(voice_litert::map_regular_file_nofollow(ext_file, 1024u, &m3, &map_err));
        assert(static_cast<bool>(m3));
        m3 = std::move(m2);
        assert(!m2 && m2.empty() && m2.data() == nullptr && m2.size() == 0u);
        assert(static_cast<bool>(m3) && m3.data() == orig_ptr && m3.size() == orig_size);
        assert(std::memcmp(m3.data(), mp_payload.data(), mp_payload.size()) == 0);

        // Repeated reset() is idempotent
        m3.reset();
        assert(!m3 && m3.empty() && m3.data() == nullptr && m3.size() == 0u);
        m3.reset();
        assert(!m3 && m3.empty() && m3.data() == nullptr && m3.size() == 0u);
    }

    // LiteRtPerfStat immediate first emit, 250ms interval flush, reset, and subgraph sanitization.
    {
        assert(voice_litert::sanitize_subgraph_id("GraphA") == "grapha");
        assert(voice_litert::sanitize_subgraph_id("bad sg=1") == "custom");
        assert(voice_litert::sanitize_subgraph_id(std::string(33, 'a')) == "custom");
        assert(std::string(voice_litert::delegate_name_for_target(voice_litert::TargetKind::Npu)) == "npu");
        assert(std::string(voice_litert::delegate_name_for_target(voice_litert::TargetKind::Gpu)) == "gpu");
        assert(std::string(voice_litert::delegate_name_for_target(voice_litert::TargetKind::Cpu)) == "cpu");
        std::vector<std::string> emitted;
        auto sink = [&](const char* line) { emitted.emplace_back(line); };
        voice_litert::LiteRtPerfStat ls{};
        // First step emits immediately (!emitted_once) with sanitized subgraph name.
        voice_litert::record_litert_stat_step(ls, "GraphA", "npu", 1200u, 300u, 2000, sink);
        assert(emitted.size() == 1u);
        assert(emitted[0] ==
               "ev=litert_stat t_ms=2000 sg=grapha delegate=npu calls=1 run_ms=1.20 bnd_ms=0.30");
        // Within 250ms steps accumulate without emitting.
        voice_litert::record_litert_stat_step(ls, "voxcpm2.locdit.b1", "npu", 800u, 200u, 2100, sink);
        assert(emitted.size() == 1u);
        // At >= 250ms elapsed, bucket flushes.
        voice_litert::record_litert_stat_step(ls, "voxcpm2.locdit.b1", "npu", 1000u, 500u, 2250, sink);
        assert(emitted.size() == 2u);
        assert(emitted[1] ==
               "ev=litert_stat t_ms=2250 sg=voxcpm2.locdit.b1 delegate=npu calls=2 run_ms=1.80 bnd_ms=0.70");
        voice_litert::flush_litert_stat(ls, "voxcpm2.locdit.b1", "npu", 2300, sink);
        assert(emitted.size() == 2u);
        // Accumulate then reset (simulating disabled perf session): must NOT leak.
        voice_litert::record_litert_stat_step(ls, "bad sg=1", "gpu", 500u, 250u, 2350, sink);
        assert(emitted.size() == 2u);
        voice_litert::reset_litert_stat(ls);
        voice_litert::flush_litert_stat(ls, "bad sg=1", "gpu", 2400, sink);
        assert(emitted.size() == 2u);
        // Re-enabling starts fresh and emits immediately with sanitized sg.
        voice_litert::record_litert_stat_step(ls, "bad sg=1", "gpu", 600u, 150u, 2450, sink);
        assert(emitted.size() == 3u);
        assert(emitted[2] ==
               "ev=litert_stat t_ms=2450 sg=custom delegate=gpu calls=1 run_ms=0.60 bnd_ms=0.15");
    }

    // 8. Per-vendor Dispatch & CompilerPlugin isolation helpers
    {
        assert(std::string(voice_litert::kMtkDispatchLib) == "libLiteRtDispatch_MediaTek.so");
        assert(std::string(voice_litert::kMtkCompilerPluginLib) == "libLiteRtCompilerPlugin_MediaTek.so");
        assert(std::string(voice_litert::kGoogleTensorDispatchLib) == "libLiteRtDispatch_GoogleTensor.so");
        assert(std::string(voice_litert::kGoogleTensorCompilerPluginLib) ==
               "libLiteRtCompilerPlugin_google_tensor.so");

        assert(std::string(voice_litert::vendor_slug(voice_litert::NpuVendor::MediaTek)) == "mtk");
        assert(std::string(voice_litert::vendor_slug(voice_litert::NpuVendor::GoogleTensor)) ==
               "google_tensor");
        assert(std::string(voice_litert::vendor_slug(voice_litert::NpuVendor::None)).empty());
        assert(voice_litert::vendor_dispatch_lib_name(voice_litert::NpuVendor::None) == nullptr);
        assert(voice_litert::vendor_compiler_plugin_lib_name(voice_litert::NpuVendor::None) == nullptr);

        assert(voice_litert::is_litert_vendor_plugin_filename("libLiteRtDispatch_MediaTek.so"));
        assert(voice_litert::is_litert_vendor_plugin_filename("libLiteRtDispatch_GoogleTensor.so"));
        assert(voice_litert::is_litert_vendor_plugin_filename("libLiteRtCompilerPlugin_MediaTek.so"));
        assert(voice_litert::is_litert_vendor_plugin_filename("libLiteRtCompilerPlugin_google_tensor.so"));
        assert(voice_litert::is_litert_vendor_plugin_filename("libLiteRtDispatch_Qualcomm.so"));
        assert(!voice_litert::is_litert_vendor_plugin_filename("libLiteRt.so"));
        assert(!voice_litert::is_litert_vendor_plugin_filename("libLiteRtClGlAccelerator.so"));
        assert(!voice_litert::is_litert_vendor_plugin_filename("libLiteRtDispatch_MediaTek.txt"));
        assert(!voice_litert::is_litert_vendor_plugin_filename("libLiteRtDispatch_"));
        assert(!voice_litert::is_litert_vendor_plugin_filename(""));

        // 8a. resolve_litert_vendor_dispatch_dir (sibling to litert_compile_cache, keyed by
        //     canonical runtime_dir hash so distinct runtime dirs never collide)
        const std::string gen_dir =
            "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_0123456789abcdef";
        const std::string rdir_a = "/data/app/~~aaa/io.bellbird.tts/lib/arm64";
        const std::string rdir_b = "/data/app/~~bbb/io.bellbird.tts/lib/arm64";
        const std::string hash_a = voice_litert::sha256_bytes_hex(
            reinterpret_cast<const uint8_t*>(rdir_a.data()), rdir_a.size()).substr(0, 16u);
        const std::string hash_b = voice_litert::sha256_bytes_hex(
            reinterpret_cast<const uint8_t*>(rdir_b.data()), rdir_b.size()).substr(0, 16u);
        assert(hash_a != hash_b);
        const std::string mtk_stage = voice_litert::resolve_litert_vendor_dispatch_dir(
            gen_dir, "2.5.0_abcdef012345", voice_litert::NpuVendor::MediaTek, rdir_a);
        const std::string mtk_stage_b = voice_litert::resolve_litert_vendor_dispatch_dir(
            gen_dir, "2.5.0_abcdef012345", voice_litert::NpuVendor::MediaTek, rdir_b);
        assert(mtk_stage ==
               "/data/user/0/io.bellbird.tts/cache/litert_vendor_dispatch/2.5.0_abcdef012345_mtk_" +
                   hash_a);
        assert(mtk_stage_b ==
               "/data/user/0/io.bellbird.tts/cache/litert_vendor_dispatch/2.5.0_abcdef012345_mtk_" +
                   hash_b);
        assert(mtk_stage != mtk_stage_b);
        assert(mtk_stage.find("/accel/") == std::string::npos);
        assert(mtk_stage.find("/litert_compile_cache/") == std::string::npos);
        assert(voice_litert::resolve_litert_vendor_dispatch_dir(
                   gen_dir + "/", "2.5.0_abcdef012345", voice_litert::NpuVendor::GoogleTensor, rdir_a) ==
               "/data/user/0/io.bellbird.tts/cache/litert_vendor_dispatch/2.5.0_abcdef012345_google_tensor_" +
                   hash_a);
        assert(voice_litert::resolve_litert_vendor_dispatch_dir(
                   gen_dir, "2.5.0_abcdef012345", voice_litert::NpuVendor::None, rdir_a).empty());
        assert(voice_litert::resolve_litert_vendor_dispatch_dir(
                   gen_dir, "2.5.0_abcdef012345", voice_litert::NpuVendor::MediaTek, "").empty());
        assert(voice_litert::resolve_litert_vendor_dispatch_dir(
                   gen_dir, "2.5.0_abcdef012345", voice_litert::NpuVendor::MediaTek, "relative/path").empty());
        assert(voice_litert::resolve_litert_vendor_dispatch_dir(
                   gen_dir, "", voice_litert::NpuVendor::MediaTek, rdir_a).empty());
        assert(voice_litert::resolve_litert_vendor_dispatch_dir(
                   gen_dir, "../evil", voice_litert::NpuVendor::MediaTek, rdir_a).empty());
        assert(voice_litert::resolve_litert_vendor_dispatch_dir(
                   "/some/bundle/dir", "2.5.0_abcdef012345", voice_litert::NpuVendor::MediaTek, rdir_a).empty());
        assert(voice_litert::resolve_litert_vendor_dispatch_dir(
                   "/data/user/0/io.bellbird.tts/cache/not_accel/litert/gen_0123456789abcdef",
                   "2.5.0_abcdef012345", voice_litert::NpuVendor::MediaTek, rdir_a).empty());
        assert(voice_litert::resolve_litert_vendor_dispatch_dir(
                   "/data/user/0/io.bellbird.tts/cache/accel/litert/gen_nothex",
                   "2.5.0_abcdef012345", voice_litert::NpuVendor::MediaTek, rdir_a).empty());

        const std::string iso_root_raw = voice_qnn::join_path_simple(tmp, "vendor_dispatch");
        std::filesystem::remove_all(iso_root_raw);
        assert(::mkdir(iso_root_raw.c_str(), 0700) == 0);
        const std::string iso_root = std::filesystem::canonical(iso_root_raw).string();

        // 8b. inspect_runtime_dir_vendor_conflict
        const std::string rdir_mtk_only = voice_qnn::join_path_simple(iso_root, "rt_mtk_only");
        assert(::mkdir(rdir_mtk_only.c_str(), 0700) == 0);
        write_file(voice_qnn::join_path_simple(rdir_mtk_only, "libLiteRt.so"), "core");
        write_file(voice_qnn::join_path_simple(rdir_mtk_only, "libLiteRtClGlAccelerator.so"), "gpu");
        write_file(voice_qnn::join_path_simple(rdir_mtk_only, voice_litert::kMtkDispatchLib), "mtk-d");
        write_file(voice_qnn::join_path_simple(rdir_mtk_only, voice_litert::kMtkCompilerPluginLib), "mtk-c");

        bool has_conflict = true;
        std::string iso_err;
        assert(!voice_litert::inspect_runtime_dir_vendor_conflict(
            voice_qnn::join_path_simple(iso_root, "missing_rt"),
            voice_litert::NpuVendor::MediaTek, &has_conflict, &iso_err));
        assert(!voice_litert::inspect_runtime_dir_vendor_conflict(
            rdir_mtk_only, voice_litert::NpuVendor::None, &has_conflict, &iso_err));
        assert(voice_litert::inspect_runtime_dir_vendor_conflict(
            rdir_mtk_only, voice_litert::NpuVendor::MediaTek, &has_conflict, &iso_err));
        assert(!has_conflict);
        assert(voice_litert::inspect_runtime_dir_vendor_conflict(
            rdir_mtk_only, voice_litert::NpuVendor::GoogleTensor, &has_conflict, &iso_err));
        assert(has_conflict);

        // Dual MTK + GoogleTensor runtime dir
        const std::string rdir_dual = voice_qnn::join_path_simple(iso_root, "rt_dual");
        assert(::mkdir(rdir_dual.c_str(), 0700) == 0);
        write_file(voice_qnn::join_path_simple(rdir_dual, "libLiteRt.so"), "core");
        write_file(voice_qnn::join_path_simple(rdir_dual, voice_litert::kMtkDispatchLib), "mtk-d");
        write_file(voice_qnn::join_path_simple(rdir_dual, voice_litert::kMtkCompilerPluginLib), "mtk-c");
        write_file(voice_qnn::join_path_simple(rdir_dual, voice_litert::kGoogleTensorDispatchLib), "gt-d");
        write_file(voice_qnn::join_path_simple(rdir_dual, voice_litert::kGoogleTensorCompilerPluginLib), "gt-c");

        assert(voice_litert::inspect_runtime_dir_vendor_conflict(
            rdir_dual, voice_litert::NpuVendor::MediaTek, &has_conflict, &iso_err));
        assert(has_conflict);
        assert(voice_litert::inspect_runtime_dir_vendor_conflict(
            rdir_dual, voice_litert::NpuVendor::GoogleTensor, &has_conflict, &iso_err));
        assert(has_conflict);
        assert(!voice_litert::inspect_runtime_dir_vendor_conflict(
            rdir_dual, voice_litert::NpuVendor::None, &has_conflict, &iso_err));

        // Unknown third dispatch lib triggers conflict
        const std::string rdir_third = voice_qnn::join_path_simple(iso_root, "rt_third");
        assert(::mkdir(rdir_third.c_str(), 0700) == 0);
        write_file(voice_qnn::join_path_simple(rdir_third, voice_litert::kMtkDispatchLib), "mtk-d");
        write_file(voice_qnn::join_path_simple(rdir_third, "libLiteRtDispatch_Other.so"), "other-d");
        assert(voice_litert::inspect_runtime_dir_vendor_conflict(
            rdir_third, voice_litert::NpuVendor::MediaTek, &has_conflict, &iso_err));
        assert(has_conflict);

        // Single-vendor runtime_dir containing a subdirectory with another vendor's dispatch lib
        const std::string rdir_subdir = voice_qnn::join_path_simple(iso_root, "rt_subdir");
        assert(::mkdir(rdir_subdir.c_str(), 0700) == 0);
        write_file(voice_qnn::join_path_simple(rdir_subdir, voice_litert::kMtkDispatchLib), "mtk-d");
        const std::string hidden_sub = voice_qnn::join_path_simple(rdir_subdir, "nested");
        assert(::mkdir(hidden_sub.c_str(), 0700) == 0);
        write_file(voice_qnn::join_path_simple(hidden_sub, voice_litert::kGoogleTensorDispatchLib), "gt-d");
        assert(voice_litert::inspect_runtime_dir_vendor_conflict(
            rdir_subdir, voice_litert::NpuVendor::MediaTek, &has_conflict, &iso_err));
        assert(has_conflict);

        // Single-vendor runtime_dir containing a directory symlink -> conflict
        const std::string rdir_dirsym = voice_qnn::join_path_simple(iso_root, "rt_dirsym");
        assert(::mkdir(rdir_dirsym.c_str(), 0700) == 0);
        write_file(voice_qnn::join_path_simple(rdir_dirsym, voice_litert::kMtkDispatchLib), "mtk-d");
        const std::string ext_dir = voice_qnn::join_path_simple(iso_root, "ext_dir");
        assert(::mkdir(ext_dir.c_str(), 0700) == 0);
        assert(::symlink(ext_dir.c_str(),
                         voice_qnn::join_path_simple(rdir_dirsym, "dir_link").c_str()) == 0);
        assert(voice_litert::inspect_runtime_dir_vendor_conflict(
            rdir_dirsym, voice_litert::NpuVendor::MediaTek, &has_conflict, &iso_err));
        assert(has_conflict);

        // Single-vendor runtime_dir containing a self-referential symlink loop -> conflict
        const std::string rdir_loop = voice_qnn::join_path_simple(iso_root, "rt_loop");
        assert(::mkdir(rdir_loop.c_str(), 0700) == 0);
        write_file(voice_qnn::join_path_simple(rdir_loop, voice_litert::kMtkDispatchLib), "mtk-d");
        const std::string loop_link = voice_qnn::join_path_simple(rdir_loop, "self_loop");
        assert(::symlink(loop_link.c_str(), loop_link.c_str()) == 0);
        assert(voice_litert::inspect_runtime_dir_vendor_conflict(
            rdir_loop, voice_litert::NpuVendor::MediaTek, &has_conflict, &iso_err));
        assert(has_conflict);

        // 8c. reconcile_vendor_library_dir
        const std::string rdir_dual_link = voice_qnn::join_path_simple(iso_root, "rt_dual_link");
        assert(::symlink(rdir_dual.c_str(), rdir_dual_link.c_str()) == 0);
        const std::string real_rdir_dual = std::filesystem::canonical(rdir_dual).string();
        const std::string staging_parent = voice_qnn::join_path_simple(iso_root, "litert_vendor_dispatch");
        const std::string staging_mtk = voice_qnn::join_path_simple(staging_parent, "2.5.0_mtk");

        assert(voice_litert::reconcile_vendor_library_dir(
            rdir_dual_link, staging_mtk, voice_litert::NpuVendor::MediaTek, &iso_err));
        struct stat st_parent {};
        struct stat st_stage {};
        assert(::lstat(staging_parent.c_str(), &st_parent) == 0 && S_ISDIR(st_parent.st_mode));
        assert(::lstat(staging_mtk.c_str(), &st_stage) == 0 && S_ISDIR(st_stage.st_mode));

        auto read_link_eq = [](const std::string& p, const std::string& expected_target) {
            struct stat st {};
            assert(::lstat(p.c_str(), &st) == 0 && S_ISLNK(st.st_mode));
            std::string actual(std::max<size_t>(static_cast<size_t>(st.st_size) + 2u, 256u), '\0');
            const ssize_t n = ::readlink(p.c_str(), actual.data(), actual.size());
            assert(n >= 0 && static_cast<size_t>(n) < actual.size());
            actual.resize(static_cast<size_t>(n));
            assert(actual == expected_target);
        };
        auto assert_no_tmp_or_old_residue = [](const std::string& parent_dir) {
            for (const auto& ent : std::filesystem::directory_iterator(parent_dir)) {
                const std::string name = ent.path().filename().string();
                assert(name.compare(0, 5, ".tmp_") != 0);
                assert(name.compare(0, 5, ".old_") != 0);
            }
        };
        const std::string staged_mtk_d =
            voice_qnn::join_path_simple(staging_mtk, voice_litert::kMtkDispatchLib);
        const std::string staged_mtk_c =
            voice_qnn::join_path_simple(staging_mtk, voice_litert::kMtkCompilerPluginLib);
        read_link_eq(staged_mtk_d, voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkDispatchLib));
        read_link_eq(staged_mtk_c, voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkCompilerPluginLib));
        assert(::lstat(voice_qnn::join_path_simple(staging_mtk, voice_litert::kGoogleTensorDispatchLib).c_str(), &st_stage) != 0);
        assert_no_tmp_or_old_residue(staging_parent);

        // Idempotent re-run hits fast path and preserves both directory and symlink inodes
        struct stat st_dir_before {};
        struct stat st_before {};
        assert(::lstat(staging_mtk.c_str(), &st_dir_before) == 0);
        assert(::lstat(staged_mtk_d.c_str(), &st_before) == 0);
        assert(voice_litert::reconcile_vendor_library_dir(
            rdir_dual, staging_mtk, voice_litert::NpuVendor::MediaTek, &iso_err));
        struct stat st_dir_after {};
        struct stat st_after {};
        assert(::lstat(staging_mtk.c_str(), &st_dir_after) == 0);
        assert(::lstat(staged_mtk_d.c_str(), &st_after) == 0);
        assert(st_dir_before.st_ino == st_dir_after.st_ino);
        assert(st_before.st_ino == st_after.st_ino);
        assert_no_tmp_or_old_residue(staging_parent);

        // Purges stale opposite-vendor symlink, unexpected regular file, and fixes mismatched symlink
        const std::string stale_gt =
            voice_qnn::join_path_simple(staging_mtk, voice_litert::kGoogleTensorDispatchLib);
        assert(::symlink("/nonexistent/wrong.so", stale_gt.c_str()) == 0);
        const std::string stale_reg = voice_qnn::join_path_simple(staging_mtk, "unexpected.so");
        write_file(stale_reg, "stale");
        assert(::unlink(staged_mtk_d.c_str()) == 0);
        assert(::symlink("/nonexistent/other.so", staged_mtk_d.c_str()) == 0);

        assert(voice_litert::reconcile_vendor_library_dir(
            rdir_dual, staging_mtk, voice_litert::NpuVendor::MediaTek, &iso_err));
        assert(::lstat(stale_gt.c_str(), &st_stage) != 0);
        assert(::lstat(stale_reg.c_str(), &st_stage) != 0);
        read_link_eq(staged_mtk_d, voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkDispatchLib));
        read_link_eq(staged_mtk_c, voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkCompilerPluginLib));
        assert_no_tmp_or_old_residue(staging_parent);

        // Optional compiler plugin removed from runtime_dir -> stale compiler symlink purged
        const std::string rdir_mtk_no_compiler = voice_qnn::join_path_simple(iso_root, "rt_mtk_nc");
        assert(::mkdir(rdir_mtk_no_compiler.c_str(), 0700) == 0);
        write_file(voice_qnn::join_path_simple(rdir_mtk_no_compiler, voice_litert::kMtkDispatchLib), "mtk-d");
        const std::string real_rdir_nc = std::filesystem::canonical(rdir_mtk_no_compiler).string();
        assert(voice_litert::reconcile_vendor_library_dir(
            rdir_mtk_no_compiler, staging_mtk, voice_litert::NpuVendor::MediaTek, &iso_err));
        read_link_eq(staged_mtk_d, voice_qnn::join_path_simple(real_rdir_nc, voice_litert::kMtkDispatchLib));
        assert(::lstat(staged_mtk_c.c_str(), &st_stage) != 0);
        assert_no_tmp_or_old_residue(staging_parent);

        // Fails closed on unexpected subdirectory inside staging_dir (original untouched, zero residue)
        const std::string bad_subdir = voice_qnn::join_path_simple(staging_mtk, "nested");
        assert(::mkdir(bad_subdir.c_str(), 0700) == 0);
        assert(!voice_litert::reconcile_vendor_library_dir(
            rdir_dual, staging_mtk, voice_litert::NpuVendor::MediaTek, &iso_err));
        assert(::lstat(bad_subdir.c_str(), &st_stage) == 0 && S_ISDIR(st_stage.st_mode));
        assert_no_tmp_or_old_residue(staging_parent);
        assert(::rmdir(bad_subdir.c_str()) == 0);

        // Fails closed on symlinked staging dir (original symlink untouched, zero residue)
        const std::string sym_target = voice_qnn::join_path_simple(iso_root, "sym_target_dir");
        assert(::mkdir(sym_target.c_str(), 0700) == 0);
        const std::string sym_stage = voice_qnn::join_path_simple(staging_parent, "sym_stage");
        assert(::symlink(sym_target.c_str(), sym_stage.c_str()) == 0);
        assert(!voice_litert::reconcile_vendor_library_dir(
            rdir_dual, sym_stage, voice_litert::NpuVendor::MediaTek, &iso_err));
        read_link_eq(sym_stage, sym_target);
        assert_no_tmp_or_old_residue(staging_parent);

        // Fails closed on symlinked parent dir
        const std::string sym_parent = voice_qnn::join_path_simple(iso_root, "sym_parent");
        assert(::symlink(sym_target.c_str(), sym_parent.c_str()) == 0);
        assert(!voice_litert::reconcile_vendor_library_dir(
            rdir_dual,
            voice_qnn::join_path_simple(sym_parent, "2.5.0_mtk"),
            voice_litert::NpuVendor::MediaTek,
            &iso_err));

        // Fails closed when required dispatch lib is missing or active_vendor is None (zero residue)
        const std::string rdir_empty = voice_qnn::join_path_simple(iso_root, "rt_empty");
        assert(::mkdir(rdir_empty.c_str(), 0700) == 0);
        assert(!voice_litert::reconcile_vendor_library_dir(
            rdir_empty, staging_mtk, voice_litert::NpuVendor::MediaTek, &iso_err));
        assert(!voice_litert::reconcile_vendor_library_dir(
            rdir_dual, staging_mtk, voice_litert::NpuVendor::None, &iso_err));
        assert_no_tmp_or_old_residue(staging_parent);

        // 8d. Dual-process (fork) concurrent cold-start creation & stale repair
        auto run_dual_proc_reconcile = [&](const std::string& target_staging,
                                           const std::string& target_rdir) {
            int gate[2] = {-1, -1};
            assert(::pipe(gate) == 0);
            std::cout.flush();
            std::cerr.flush();
            const pid_t pid = ::fork();
            assert(pid >= 0);
            if (pid == 0) {
                ::close(gate[1]);
                char b = 0;
                const ssize_t r = ::read(gate[0], &b, 1);
                ::close(gate[0]);
                if (r != 1) _exit(2);
                std::string child_err;
                const bool ok = voice_litert::reconcile_vendor_library_dir(
                    target_rdir, target_staging, voice_litert::NpuVendor::MediaTek, &child_err);
                _exit(ok ? 0 : 1);
            }
            ::close(gate[0]);
            const char go = 'g';
            assert(::write(gate[1], &go, 1) == 1);
            ::close(gate[1]);
            std::string parent_err;
            const bool parent_ok = voice_litert::reconcile_vendor_library_dir(
                target_rdir, target_staging, voice_litert::NpuVendor::MediaTek, &parent_err);
            int status = 0;
            assert(::waitpid(pid, &status, 0) == pid);
            assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
            assert(parent_ok);
        };

        const std::string race_cold_stage =
            voice_qnn::join_path_simple(staging_parent, "2.5.0_mtk_race_cold");
        run_dual_proc_reconcile(race_cold_stage, rdir_dual);
        read_link_eq(
            voice_qnn::join_path_simple(race_cold_stage, voice_litert::kMtkDispatchLib),
            voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkDispatchLib));
        read_link_eq(
            voice_qnn::join_path_simple(race_cold_stage, voice_litert::kMtkCompilerPluginLib),
            voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkCompilerPluginLib));
        assert_no_tmp_or_old_residue(staging_parent);

        // Concurrent repair of a stale/mismatched staging directory
        const std::string race_stale_stage =
            voice_qnn::join_path_simple(staging_parent, "2.5.0_mtk_race_stale");
        assert(::mkdir(race_stale_stage.c_str(), 0700) == 0);
        assert(::symlink("/nonexistent/stale.so",
                         voice_qnn::join_path_simple(race_stale_stage, voice_litert::kMtkDispatchLib).c_str()) == 0);
        assert(::symlink("/nonexistent/gt.so",
                         voice_qnn::join_path_simple(race_stale_stage, voice_litert::kGoogleTensorDispatchLib).c_str()) == 0);
        write_file(voice_qnn::join_path_simple(race_stale_stage, "junk.so"), "junk");
        run_dual_proc_reconcile(race_stale_stage, rdir_dual);
        read_link_eq(
            voice_qnn::join_path_simple(race_stale_stage, voice_litert::kMtkDispatchLib),
            voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkDispatchLib));
        read_link_eq(
            voice_qnn::join_path_simple(race_stale_stage, voice_litert::kMtkCompilerPluginLib),
            voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkCompilerPluginLib));
        assert(::lstat(voice_qnn::join_path_simple(race_stale_stage, voice_litert::kGoogleTensorDispatchLib).c_str(), &st_stage) != 0);
        assert(::lstat(voice_qnn::join_path_simple(race_stale_stage, "junk.so").c_str(), &st_stage) != 0);
        assert_no_tmp_or_old_residue(staging_parent);

        // 8e. Fault-injection tests exercising exact production paths (zero dead wrappers)
        auto child_reconcile_ok = [](const std::string& target_staging,
                                     const std::string& target_rdir) {
            std::cout.flush();
            std::cerr.flush();
            const pid_t pid = ::fork();
            assert(pid >= 0);
            if (pid == 0) {
                std::string child_err;
                const bool ok = voice_litert::reconcile_vendor_library_dir(
                    target_rdir, target_staging, voice_litert::NpuVendor::MediaTek, &child_err);
                _exit(ok ? 0 : 1);
            }
            int status = 0;
            assert(::waitpid(pid, &status, 0) == pid);
            assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        };

        // (a) Post-first-symlink failure: fails cleanly, zero .tmp_ residue, original untouched,
        //     lock released so a second process immediately succeeds.
        const std::string fi_symlink_stage =
            voice_qnn::join_path_simple(staging_parent, "2.5.0_mtk_fi_symlink");
        assert(::mkdir(fi_symlink_stage.c_str(), 0700) == 0);
        assert(::symlink("/nonexistent/orig_sym.so",
                         voice_qnn::join_path_simple(fi_symlink_stage, voice_litert::kMtkDispatchLib).c_str()) == 0);
        write_file(voice_qnn::join_path_simple(fi_symlink_stage, "keep_me.so"), "orig");

        g_fault.reset();
        g_fault.fail_symlink_on = 2;
        g_fault.symlink_errno = ENOSPC;
        assert(!voice_litert::detail::reconcile_vendor_library_dir_with_ops(
            rdir_dual, fi_symlink_stage, voice_litert::NpuVendor::MediaTek, fault_ops(), &iso_err));
        assert(g_fault.symlink_calls == 2);
        assert_no_tmp_or_old_residue(staging_parent);
        read_link_eq(
            voice_qnn::join_path_simple(fi_symlink_stage, voice_litert::kMtkDispatchLib),
            "/nonexistent/orig_sym.so");
        assert(read_file_text(voice_qnn::join_path_simple(fi_symlink_stage, "keep_me.so")) == "orig");

        child_reconcile_ok(fi_symlink_stage, rdir_dual);
        read_link_eq(
            voice_qnn::join_path_simple(fi_symlink_stage, voice_litert::kMtkDispatchLib),
            voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkDispatchLib));
        read_link_eq(
            voice_qnn::join_path_simple(fi_symlink_stage, voice_litert::kMtkCompilerPluginLib),
            voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkCompilerPluginLib));
        assert(::lstat(voice_qnn::join_path_simple(fi_symlink_stage, "keep_me.so").c_str(), &st_stage) != 0);
        assert_no_tmp_or_old_residue(staging_parent);

        // (b) Exchange unsupported (ENOSYS): fails closed without touching existing leaf_name,
        //     zero .tmp_/.old_ residue, lock released, forked child retries and repairs cleanly.
        const std::string fi_enosys_stage =
            voice_qnn::join_path_simple(staging_parent, "2.5.0_mtk_fi_enosys");
        assert(::mkdir(fi_enosys_stage.c_str(), 0700) == 0);
        assert(::symlink("/nonexistent/orig_rb.so",
                         voice_qnn::join_path_simple(fi_enosys_stage, voice_litert::kMtkDispatchLib).c_str()) == 0);
        write_file(voice_qnn::join_path_simple(fi_enosys_stage, "keep_rb.so"), "orig_rb");

        g_fault.reset();
        g_fault.force_exchange_enosys = true;
        assert(!voice_litert::detail::reconcile_vendor_library_dir_with_ops(
            rdir_dual, fi_enosys_stage, voice_litert::NpuVendor::MediaTek, fault_ops(), &iso_err));
        assert(g_fault.exchange_calls == 1);
        assert(g_fault.rename_calls == 0);
        assert_no_tmp_or_old_residue(staging_parent);
        read_link_eq(
            voice_qnn::join_path_simple(fi_enosys_stage, voice_litert::kMtkDispatchLib),
            "/nonexistent/orig_rb.so");
        assert(read_file_text(voice_qnn::join_path_simple(fi_enosys_stage, "keep_rb.so")) == "orig_rb");

        child_reconcile_ok(fi_enosys_stage, rdir_dual);
        read_link_eq(
            voice_qnn::join_path_simple(fi_enosys_stage, voice_litert::kMtkDispatchLib),
            voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkDispatchLib));
        read_link_eq(
            voice_qnn::join_path_simple(fi_enosys_stage, voice_litert::kMtkCompilerPluginLib),
            voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkCompilerPluginLib));
        assert(::lstat(voice_qnn::join_path_simple(fi_enosys_stage, "keep_rb.so").c_str(), &st_stage) != 0);
        assert_no_tmp_or_old_residue(staging_parent);

#if defined(__linux__) && defined(SYS_renameat2)
        // (c) Atomic RENAME_EXCHANGE success path on Linux (single syscall, no fallback renameat)
        const std::string fi_exchange_stage =
            voice_qnn::join_path_simple(staging_parent, "2.5.0_mtk_fi_exchange");
        assert(::mkdir(fi_exchange_stage.c_str(), 0700) == 0);
        assert(::symlink("/nonexistent/stale_ex.so",
                         voice_qnn::join_path_simple(fi_exchange_stage, voice_litert::kMtkDispatchLib).c_str()) == 0);
        write_file(voice_qnn::join_path_simple(fi_exchange_stage, "junk_ex.so"), "junk");

        g_fault.reset();
        assert(voice_litert::detail::reconcile_vendor_library_dir_with_ops(
            rdir_dual, fi_exchange_stage, voice_litert::NpuVendor::MediaTek, fault_ops(), &iso_err));
        assert(g_fault.exchange_calls == 1);
        assert(g_fault.rename_calls == 0);
        read_link_eq(
            voice_qnn::join_path_simple(fi_exchange_stage, voice_litert::kMtkDispatchLib),
            voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkDispatchLib));
        read_link_eq(
            voice_qnn::join_path_simple(fi_exchange_stage, voice_litert::kMtkCompilerPluginLib),
            voice_qnn::join_path_simple(real_rdir_dual, voice_litert::kMtkCompilerPluginLib));
        assert(::lstat(voice_qnn::join_path_simple(fi_exchange_stage, "junk_ex.so").c_str(), &st_stage) != 0);
        assert_no_tmp_or_old_residue(staging_parent);
#endif

        std::filesystem::remove_all(iso_root);
    }

    // 9. Compile-cache directory snapshot & mutation detection helpers
    {
        const std::string cache_root_raw = voice_qnn::join_path_simple(tmp, "compile_cache_test");
        std::filesystem::remove_all(cache_root_raw);
        assert(::mkdir(cache_root_raw.c_str(), 0700) == 0);
        const std::string cache_root = std::filesystem::canonical(cache_root_raw).string();
        const std::string cache_dir = voice_qnn::join_path_simple(cache_root, "cache");
        assert(::mkdir(cache_dir.c_str(), 0700) == 0);

        auto set_file_mtime = [](const std::string& path, time_t sec, long nsec) {
            struct timespec ts[2];
            ts[0].tv_sec = sec;
            ts[0].tv_nsec = nsec;
            ts[1].tv_sec = sec;
            ts[1].tv_nsec = nsec;
            assert(::utimensat(AT_FDCWD, path.c_str(), ts, AT_SYMLINK_NOFOLLOW) == 0);
        };

        // Invalid / negative / non-dir fd inputs fail closed
        voice_litert::CompileCacheSnapshot snap;
        voice_litert::ScopedFd cache_fd(
            ::open(cache_dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        assert(cache_fd.fd >= 0);
        assert(!voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, nullptr));
        snap.push_back({"stale", 0u, 0u, 1u});
        assert(!voice_litert::snapshot_compile_cache_dir_fd(-1, &snap));
        assert(snap.empty());

        const std::string regular_root = voice_qnn::join_path_simple(cache_root, "not_a_dir");
        write_file(regular_root, "bytes");
        voice_litert::ScopedFd reg_fd(::open(regular_root.c_str(), O_RDONLY | O_CLOEXEC));
        assert(reg_fd.fd >= 0);
        snap.push_back({"stale", 0u, 0u, 1u});
        assert(!voice_litert::snapshot_compile_cache_dir_fd(reg_fd.fd, &snap));
        assert(snap.empty());

        // Empty cache dir -> unchanged (false), then top-level new non-empty file -> true
        voice_litert::CompileCacheSnapshot before;
        voice_litert::CompileCacheSnapshot after;
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &before));
        assert(before.empty());
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        assert(!voice_litert::compile_cache_snapshot_mutated(before, after));

        // 0-byte placeholder file added -> ignored (false)
        const std::string zero_placeholder = voice_qnn::join_path_simple(cache_dir, "lock.tmp");
        write_file(zero_placeholder, "");
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        assert(after.empty());
        assert(!voice_litert::compile_cache_snapshot_mutated(before, after));

        // Symlink file & symlink directory inside cache dir -> ignored safely (false)
        const std::string ext_payload = voice_qnn::join_path_simple(cache_root, "ext.bin");
        write_file(ext_payload, "external-payload");
        const std::string ext_subdir = voice_qnn::join_path_simple(cache_root, "ext_sub");
        assert(::mkdir(ext_subdir.c_str(), 0700) == 0);
        write_file(voice_qnn::join_path_simple(ext_subdir, "nested.bin"), "nested-external");
        assert(::symlink(ext_payload.c_str(),
                         voice_qnn::join_path_simple(cache_dir, "link.bin").c_str()) == 0);
        assert(::symlink(ext_subdir.c_str(),
                         voice_qnn::join_path_simple(cache_dir, "link_dir").c_str()) == 0);
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        assert(after.empty());
        assert(!voice_litert::compile_cache_snapshot_mutated(before, after));

        // Top-level new non-empty regular file -> mutated (true)
        const std::string top_bin = voice_qnn::join_path_simple(cache_dir, "z_top.bin");
        write_file(top_bin, "abcd");
        set_file_mtime(top_bin, 1700000100, 123456789L);
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        assert(after.size() == 1u && after[0].rel_path == "z_top.bin" && after[0].size == 4u);
        assert(voice_litert::compile_cache_snapshot_mutated(before, after));

        // Warm hit (identical snapshot) -> false
        before = after;
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        assert(!voice_litert::compile_cache_snapshot_mutated(before, after));

        // Nested subdirectory (depth 1 and depth 2) new non-empty files -> true & sorted
        const std::string d1 = voice_qnn::join_path_simple(cache_dir, "a_sub");
        assert(::mkdir(d1.c_str(), 0700) == 0);
        const std::string f1 = voice_qnn::join_path_simple(d1, "model.bin");
        write_file(f1, "123456");
        set_file_mtime(f1, 1700000200, 111L);
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        assert(after.size() == 2u);
        assert(after[0].rel_path == "a_sub/model.bin");
        assert(after[1].rel_path == "z_top.bin");
        assert(voice_litert::compile_cache_snapshot_mutated(before, after));

        before = after;
        const std::string d2 = voice_qnn::join_path_simple(d1, "d2");
        assert(::mkdir(d2.c_str(), 0700) == 0);
        const std::string f2 = voice_qnn::join_path_simple(d2, "blob.bin");
        write_file(f2, "xyz");
        set_file_mtime(f2, 1700000300, 222L);
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        assert(after.size() == 3u && after[0].rel_path == "a_sub/d2/blob.bin");
        assert(voice_litert::compile_cache_snapshot_mutated(before, after));

        // Modified existing file: grown & shrunk (same ino, different size) -> true
        const auto find_entry = [](const voice_litert::CompileCacheSnapshot& s,
                                   const std::string& rel) -> const voice_litert::CompileCacheEntry* {
            for (const auto& e : s) {
                if (e.rel_path == rel) return &e;
            }
            return nullptr;
        };
        before = after;
        const auto* top_before_grow = find_entry(before, "z_top.bin");
        assert(top_before_grow != nullptr);
        const uint64_t top_orig_dev = top_before_grow->dev;
        const uint64_t top_orig_ino = top_before_grow->ino;
        write_file(top_bin, "abcdef");
        set_file_mtime(top_bin, 1700000100, 123456789L);
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        const auto* top_after_grow = find_entry(after, "z_top.bin");
        assert(top_after_grow != nullptr && top_after_grow->dev == top_orig_dev &&
               top_after_grow->ino == top_orig_ino && top_after_grow->size == 6u);
        assert(voice_litert::compile_cache_snapshot_mutated(before, after));

        before = after;
        write_file(top_bin, "ab");
        set_file_mtime(top_bin, 1700000100, 123456789L);
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        const auto* top_after_shrink = find_entry(after, "z_top.bin");
        assert(top_after_shrink != nullptr && top_after_shrink->dev == top_orig_dev &&
               top_after_shrink->ino == top_orig_ino && top_after_shrink->size == 2u);
        assert(voice_litert::compile_cache_snapshot_mutated(before, after));

        // Warm cache hit utimensat simulation: mtime_sec / mtime_nsec (and ctime) bumped while
        // (rel_path, dev, ino, size) remain identical -> false
        before = after;
        set_file_mtime(top_bin, 1700000101, 123456789L);
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        const auto* top_after_touch_sec = find_entry(after, "z_top.bin");
        assert(top_after_touch_sec != nullptr && top_after_touch_sec->dev == top_orig_dev &&
               top_after_touch_sec->ino == top_orig_ino && top_after_touch_sec->size == 2u);
        assert(!voice_litert::compile_cache_snapshot_mutated(before, after));

        before = after;
        set_file_mtime(top_bin, 1700000101, 987654321L);
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        const auto* top_after_touch_nsec = find_entry(after, "z_top.bin");
        assert(top_after_touch_nsec != nullptr && top_after_touch_nsec->dev == top_orig_dev &&
               top_after_touch_nsec->ino == top_orig_ino && top_after_touch_nsec->size == 2u);
        assert(!voice_litert::compile_cache_snapshot_mutated(before, after));

        // Removed entry only -> false
        before = after;
        assert(::unlink(f2.c_str()) == 0);
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        assert(!voice_litert::compile_cache_snapshot_mutated(before, after));

        // Depth > max_depth (3) is safely bounded: depth 3 recorded, depth 4+ ignored
        before = after;
        const std::string d3 = voice_qnn::join_path_simple(d2, "d3");
        const std::string d4 = voice_qnn::join_path_simple(d3, "d4");
        const std::string d5 = voice_qnn::join_path_simple(d4, "d5");
        assert(::mkdir(d3.c_str(), 0700) == 0);
        assert(::mkdir(d4.c_str(), 0700) == 0);
        assert(::mkdir(d5.c_str(), 0700) == 0);
        const std::string f3 = voice_qnn::join_path_simple(d3, "at_max.bin");
        write_file(f3, "d3");
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        assert(voice_litert::compile_cache_snapshot_mutated(before, after));
        bool saw_d3 = false;
        for (const auto& e : after) {
            if (e.rel_path == "a_sub/d2/d3/at_max.bin") saw_d3 = true;
        }
        assert(saw_d3);

        before = after;
        write_file(voice_qnn::join_path_simple(d4, "too_deep4.bin"), "d4");
        write_file(voice_qnn::join_path_simple(d5, "too_deep5.bin"), "d5");
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        assert(!voice_litert::compile_cache_snapshot_mutated(before, after));

        // Direct check: 0-byte entry passed in `after` does not trigger mutation
        voice_litert::CompileCacheSnapshot synthetic_after = before;
        synthetic_after.push_back({"placeholder.bin", 0u, 0u, 0u});
        assert(!voice_litert::compile_cache_snapshot_mutated(before, synthetic_after));

        // Direct check: file deletion (present in `before`, absent in `after`) returns false
        voice_litert::CompileCacheSnapshot deleted_before = {
            {"a.bin", 1u, 10u, 12u},
            {"b.bin", 1u, 20u, 24u},
        };
        voice_litert::CompileCacheSnapshot deleted_after = {
            {"a.bin", 1u, 10u, 12u},
        };
        assert(!voice_litert::compile_cache_snapshot_mutated(deleted_before, deleted_after));

        // Equal-size atomic rename replacement preserving mtime must be detected via ino
        before = after;
        const std::string replacement_tmp =
            voice_qnn::join_path_simple(cache_root, "top_replacement.bin");
        write_file(replacement_tmp, "AB");
        set_file_mtime(replacement_tmp, 1700000101, 987654321L);
        assert(::rename(replacement_tmp.c_str(), top_bin.c_str()) == 0);
        set_file_mtime(top_bin, 1700000101, 987654321L);
        assert(voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &after));
        const auto* top_before_rename = find_entry(before, "z_top.bin");
        const auto* top_after_rename = find_entry(after, "z_top.bin");
        assert(top_before_rename != nullptr && top_after_rename != nullptr);
        assert(top_after_rename->size == top_before_rename->size);
        assert(top_after_rename->ino != top_before_rename->ino);
        assert(voice_litert::compile_cache_snapshot_mutated(before, after));

        // Unreadable nested subdirectory fails closed (false + cleared snapshot)
        assert(::geteuid() != 0);
        {
            const std::string unreadable_dir = voice_qnn::join_path_simple(cache_dir, "no_access");
            assert(::mkdir(unreadable_dir.c_str(), 0700) == 0);
            assert(::chmod(unreadable_dir.c_str(), 0000) == 0);
            snap.push_back({"stale", 0u, 0u, 1u});
            const bool snap_ok = voice_litert::snapshot_compile_cache_dir_fd(cache_fd.fd, &snap);
            assert(::chmod(unreadable_dir.c_str(), 0700) == 0);
            assert(!snap_ok);
            assert(snap.empty());
            assert(::rmdir(unreadable_dir.c_str()) == 0);
        }

        std::filesystem::remove_all(cache_root);
    }

    // 10. Cold-compile single-reload state machine orchestrator
    {
        // Case 1: Warm hit -> 1 compile, 0 reclaim, VOICE_ACCEL_OK
        {
            std::vector<bool> calls;
            int reclaims = 0;
            const int32_t rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    calls.push_back(is_reload);
                    return VOICE_ACCEL_OK;
                },
                []() { return false; },
                [&]() { ++reclaims; });
            assert(rc == VOICE_ACCEL_OK);
            assert(calls.size() == 1u && !calls[0]);
            assert(reclaims == 0);
        }

        // Case 2: Cold write -> 2 compiles (false -> true), 1 reclaim, never loops 3rd time
        {
            std::vector<bool> calls;
            int reclaims = 0;
            int mutated_queries = 0;
            const int32_t rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    calls.push_back(is_reload);
                    return VOICE_ACCEL_OK;
                },
                [&]() {
                    ++mutated_queries;
                    return true;  // even if mutated stayed true, must NOT loop
                },
                [&]() { ++reclaims; });
            assert(rc == VOICE_ACCEL_OK);
            assert(calls.size() == 2u && !calls[0] && calls[1]);
            assert(mutated_queries == 1);
            assert(reclaims == 1);
        }

        // Case 3: Initial compile failure -> 1 compile, 0 reclaim, returns error
        {
            std::vector<bool> calls;
            int reclaims = 0;
            int mutated_queries = 0;
            const int32_t rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    calls.push_back(is_reload);
                    return VOICE_ACCEL_ERR_RUNTIME;
                },
                [&]() {
                    ++mutated_queries;
                    return true;
                },
                [&]() { ++reclaims; });
            assert(rc == VOICE_ACCEL_ERR_RUNTIME);
            assert(calls.size() == 1u && !calls[0]);
            assert(mutated_queries == 0);
            assert(reclaims == 0);
        }

        // Case 4: Reload compile failure -> 2 compiles, 1 reclaim, returns VOICE_ACCEL_ERR_RUNTIME, cleans state
        {
            std::vector<bool> calls;
            int reclaims = 0;
            bool state_alive = false;
            const int32_t rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    calls.push_back(is_reload);
                    state_alive = true;
                    if (is_reload) {
                        state_alive = false;
                        return VOICE_ACCEL_ERR_RUNTIME;
                    }
                    return VOICE_ACCEL_OK;
                },
                []() { return true; },
                [&]() {
                    ++reclaims;
                    state_alive = false;
                });
            assert(rc == VOICE_ACCEL_ERR_RUNTIME);
            assert(calls.size() == 2u && !calls[0] && calls[1]);
            assert(reclaims == 1);
            assert(!state_alive);
        }

        // Case 5: Reload non-CPU gate rejection -> 2 compiles, 1 reclaim, VOICE_ACCEL_ERR_UNSUP
        {
            std::vector<bool> calls;
            int reclaims = 0;
            const int32_t rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    calls.push_back(is_reload);
                    return is_reload ? VOICE_ACCEL_ERR_UNSUP : VOICE_ACCEL_OK;
                },
                []() { return true; },
                [&]() { ++reclaims; });
            assert(rc == VOICE_ACCEL_ERR_UNSUP);
            assert(calls.size() == 2u && !calls[0] && calls[1]);
            assert(reclaims == 1);
        }
    }

    // 11. TOCTOU-free dirfd-chained `ensure_litert_compile_cache_dir` and
    //     `verify_litert_compile_cache_dir_identity`
    static_assert(!std::is_copy_constructible_v<voice_litert::VerifiedCompileCacheDir>);
    static_assert(!std::is_copy_assignable_v<voice_litert::VerifiedCompileCacheDir>);
    static_assert(std::is_move_constructible_v<voice_litert::VerifiedCompileCacheDir>);
    static_assert(std::is_move_assignable_v<voice_litert::VerifiedCompileCacheDir>);
    {
        const std::string ec_root_raw = voice_qnn::join_path_simple(tmp, "ensure_cache_test");
        std::filesystem::remove_all(ec_root_raw);
        assert(::mkdir(ec_root_raw.c_str(), 0700) == 0);
        const std::string ec_root = std::filesystem::canonical(ec_root_raw).string();
        const std::string app_cache = voice_qnn::join_path_simple(ec_root, "app_cache");
        assert(::mkdir(app_cache.c_str(), 0700) == 0);
        const std::string gen_cache = app_cache + "/accel/litert/gen_0123456789abcdef";
        const std::string ver_tag = "2.5.0_abcdef012345";
        const std::string sg_id = "ming.dit";
        const std::string compile_root =
            voice_qnn::join_path_simple(app_cache, "litert_compile_cache");
        const std::string gen_dir =
            voice_qnn::join_path_simple(compile_root, ver_tag + "_gen_0123456789abcdef");
        const std::string sg_dir = voice_qnn::join_path_simple(gen_dir, sg_id);
        const std::string sym_target = voice_qnn::join_path_simple(ec_root, "sym_target");
        assert(::mkdir(sym_target.c_str(), 0700) == 0);

        auto is_dir_empty = [](const std::string& path) {
            return std::filesystem::directory_iterator(path) ==
                   std::filesystem::directory_iterator();
        };

        auto assert_verified_empty = [](const voice_litert::VerifiedCompileCacheDir& v) {
            assert(v.leaf_fd.fd < 0);
            assert(v.path.empty());
            for (size_t i = 0u; i < v.chain.size(); ++i) {
                assert(v.chain[i].dev == 0u);
                assert(v.chain[i].ino == 0u);
            }
        };

        auto assert_chain_matches_disk = [&](const voice_litert::VerifiedCompileCacheDir& v) {
            const std::array<std::string, 4> paths = {app_cache, compile_root, gen_dir, sg_dir};
            for (size_t i = 0u; i < paths.size(); ++i) {
                struct stat hop_st {};
                assert(::lstat(paths[i].c_str(), &hop_st) == 0 && S_ISDIR(hop_st.st_mode));
                assert(v.chain[i].dev == static_cast<uint64_t>(hop_st.st_dev));
                assert(v.chain[i].ino == static_cast<uint64_t>(hop_st.st_ino));
            }
        };

        // Invalid arguments rejected before touching disk
        voice_litert::VerifiedCompileCacheDir verified;
        assert(!voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));
        assert(!voice_litert::ensure_litert_compile_cache_dir(gen_cache, ver_tag, sg_id, nullptr));
        assert(!voice_litert::ensure_litert_compile_cache_dir(gen_cache, "", sg_id, &verified));
        assert_verified_empty(verified);
        assert(!voice_litert::ensure_litert_compile_cache_dir(gen_cache, ver_tag, "../bad", &verified));
        assert_verified_empty(verified);
        assert(!voice_litert::ensure_litert_compile_cache_dir("/non/accel/dir", ver_tag, sg_id, &verified));
        assert_verified_empty(verified);

        // Clean creation of all 3 levels pins `leaf_fd` and full 4-level `(dev, ino)` chain
        assert(voice_litert::ensure_litert_compile_cache_dir(gen_cache, ver_tag, sg_id, &verified));
        assert(verified.leaf_fd.fd >= 0);
        assert(verified.path == sg_dir);
        struct stat st {};
        assert_chain_matches_disk(verified);
        assert(voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));
        assert(!voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, "", sg_id, verified));
        assert(!voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, "../bad", verified));
        assert(!voice_litert::verify_litert_compile_cache_dir_identity(
            "/non/accel/dir", ver_tag, sg_id, verified));

        // Idempotent re-call succeeds and keeps identity consistent
        assert(voice_litert::ensure_litert_compile_cache_dir(gen_cache, ver_tag, sg_id, &verified));
        assert(verified.leaf_fd.fd >= 0 && verified.path == sg_dir);
        assert(voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));

        // Post-validation replacement Case 1a: leaf replaced with a symlink ->
        // identity check returns false, while snapshot_compile_cache_dir_fd stays bound to orig inode
        write_file(voice_qnn::join_path_simple(sg_dir, "orig.bin"), "orig-bytes");
        const std::string sg_moved = voice_qnn::join_path_simple(ec_root, "sg_moved_1a");
        assert(::rename(sg_dir.c_str(), sg_moved.c_str()) == 0);
        assert(::symlink(sym_target.c_str(), sg_dir.c_str()) == 0);
        assert(!voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));
        voice_litert::CompileCacheSnapshot pinned_snap;
        assert(voice_litert::snapshot_compile_cache_dir_fd(verified.leaf_fd.fd, &pinned_snap));
        assert(pinned_snap.size() == 1u && pinned_snap[0].rel_path == "orig.bin");
        assert(::unlink(sg_dir.c_str()) == 0);

        // Post-validation replacement Case 1b: leaf replaced with a fresh directory ->
        // identity check returns false, while snapshot_compile_cache_dir_fd still sees ONLY orig.bin
        assert(::mkdir(sg_dir.c_str(), 0700) == 0);
        write_file(voice_qnn::join_path_simple(sg_dir, "swapped.bin"), "swapped-bytes");
        assert(!voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));
        assert(voice_litert::snapshot_compile_cache_dir_fd(verified.leaf_fd.fd, &pinned_snap));
        assert(pinned_snap.size() == 1u && pinned_snap[0].rel_path == "orig.bin");
        std::filesystem::remove_all(sg_dir);
        assert(::rename(sg_moved.c_str(), sg_dir.c_str()) == 0);
        assert(voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));

        // Post-validation replacement Case 2a: `<ver>_<gen>` parent replaced with symlink ->
        // identity check returns false, while snapshot_compile_cache_dir_fd stays bound to orig inode
        const std::string gen_moved = voice_qnn::join_path_simple(ec_root, "gen_moved_2a");
        assert(::mkdir(voice_qnn::join_path_simple(sym_target, sg_id).c_str(), 0700) == 0);
        assert(::rename(gen_dir.c_str(), gen_moved.c_str()) == 0);
        assert(::symlink(sym_target.c_str(), gen_dir.c_str()) == 0);
        assert(!voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));
        assert(voice_litert::snapshot_compile_cache_dir_fd(verified.leaf_fd.fd, &pinned_snap));
        assert(pinned_snap.size() == 1u && pinned_snap[0].rel_path == "orig.bin");
        assert(::unlink(gen_dir.c_str()) == 0);

        // Post-validation replacement Case 2b: `<ver>_<gen>` parent replaced with fresh dir
        // containing `<subgraph_id>` -> identity check returns false
        assert(::mkdir(gen_dir.c_str(), 0700) == 0);
        assert(::mkdir(sg_dir.c_str(), 0700) == 0);
        assert(!voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));
        std::filesystem::remove_all(gen_dir);
        assert(::rename(gen_moved.c_str(), gen_dir.c_str()) == 0);
        std::filesystem::remove_all(voice_qnn::join_path_simple(sym_target, sg_id));
        assert(voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));

        // Post-validation replacement Case 2c: `<ver>_<gen>` replaced with fresh dir, then the
        // ORIGINAL leaf directory is renamed back into the new parent -> leaf `(dev, ino)`
        // matches `chain[3]`, yet identity check STILL rejects because `chain[2]` changed.
        const std::string gen_orig_2c = voice_qnn::join_path_simple(ec_root, "gen_orig_2c");
        assert(::rename(gen_dir.c_str(), gen_orig_2c.c_str()) == 0);
        assert(::mkdir(gen_dir.c_str(), 0700) == 0);
        const std::string orig_leaf_in_2c = voice_qnn::join_path_simple(gen_orig_2c, sg_id);
        assert(::rename(orig_leaf_in_2c.c_str(), sg_dir.c_str()) == 0);
        assert(::lstat(sg_dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
        assert(verified.chain[3].dev == static_cast<uint64_t>(st.st_dev));
        assert(verified.chain[3].ino == static_cast<uint64_t>(st.st_ino));
        assert(!voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));
        assert(::rename(sg_dir.c_str(), orig_leaf_in_2c.c_str()) == 0);
        assert(::rmdir(gen_dir.c_str()) == 0);
        assert(::rename(gen_orig_2c.c_str(), gen_dir.c_str()) == 0);
        assert(voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));

        // Post-validation replacement Case 2d: `litert_compile_cache` replaced with fresh dir,
        // then ORIGINAL `<ver>_<gen>` (with ORIGINAL leaf) is renamed into the new parent ->
        // `chain[2]` and `chain[3]` are unchanged, yet identity check STILL rejects because
        // `chain[1]` changed.
        const std::string cr_orig_2d = voice_qnn::join_path_simple(ec_root, "cr_orig_2d");
        const std::string gen_leaf_name = ver_tag + "_gen_0123456789abcdef";
        const std::string orig_gen_in_2d = voice_qnn::join_path_simple(cr_orig_2d, gen_leaf_name);
        assert(::rename(compile_root.c_str(), cr_orig_2d.c_str()) == 0);
        assert(::mkdir(compile_root.c_str(), 0700) == 0);
        assert(::rename(orig_gen_in_2d.c_str(), gen_dir.c_str()) == 0);
        assert(::lstat(gen_dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
        assert(verified.chain[2].dev == static_cast<uint64_t>(st.st_dev));
        assert(verified.chain[2].ino == static_cast<uint64_t>(st.st_ino));
        assert(::lstat(sg_dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
        assert(verified.chain[3].dev == static_cast<uint64_t>(st.st_dev));
        assert(verified.chain[3].ino == static_cast<uint64_t>(st.st_ino));
        assert(!voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));
        assert(::rename(gen_dir.c_str(), orig_gen_in_2d.c_str()) == 0);
        assert(::rmdir(compile_root.c_str()) == 0);
        assert(::rename(cr_orig_2d.c_str(), compile_root.c_str()) == 0);
        assert(voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));

        // Post-validation replacement Case 2e: `app_cache` replaced with fresh dir, then
        // ORIGINAL `litert_compile_cache` (with original `<ver>_<gen>` and leaf) is renamed
        // back into the new `app_cache` -> `chain[1..3]` match, yet identity check STILL
        // rejects because `chain[0]` changed.
        const std::string ac_orig_2e = voice_qnn::join_path_simple(ec_root, "ac_orig_2e");
        const std::string orig_cr_in_2e = voice_qnn::join_path_simple(ac_orig_2e, "litert_compile_cache");
        assert(::rename(app_cache.c_str(), ac_orig_2e.c_str()) == 0);
        assert(::mkdir(app_cache.c_str(), 0700) == 0);
        assert(::rename(orig_cr_in_2e.c_str(), compile_root.c_str()) == 0);
        assert(!voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));
        assert(::rename(compile_root.c_str(), orig_cr_in_2e.c_str()) == 0);
        assert(::rmdir(app_cache.c_str()) == 0);
        assert(::rename(ac_orig_2e.c_str(), app_cache.c_str()) == 0);
        assert(voice_litert::verify_litert_compile_cache_dir_identity(
            gen_cache, ver_tag, sg_id, verified));

        // Rejects read-only leaf directory (`chmod 0500`, non-root host)
        assert(::geteuid() != 0);
        assert(::chmod(sg_dir.c_str(), 0500) == 0);
        verified.path = "stale";
        const bool ro_ok =
            voice_litert::ensure_litert_compile_cache_dir(gen_cache, ver_tag, sg_id, &verified);
        assert(::chmod(sg_dir.c_str(), 0700) == 0);
        assert(!ro_ok);
        assert_verified_empty(verified);

        // Rejects when `<subgraph_id>` leaf is a symlink
        std::filesystem::remove_all(sg_dir);
        assert(::symlink(sym_target.c_str(), sg_dir.c_str()) == 0);
        verified.path = "stale";
        assert(!voice_litert::ensure_litert_compile_cache_dir(gen_cache, ver_tag, sg_id, &verified));
        assert_verified_empty(verified);
        assert(::lstat(sg_dir.c_str(), &st) == 0 && S_ISLNK(st.st_mode));
        assert(::unlink(sg_dir.c_str()) == 0);

        // Rejects when `<subgraph_id>` leaf is a regular file
        write_file(sg_dir, "not-a-dir");
        verified.path = "stale";
        assert(!voice_litert::ensure_litert_compile_cache_dir(gen_cache, ver_tag, sg_id, &verified));
        assert_verified_empty(verified);
        assert(::lstat(sg_dir.c_str(), &st) == 0 && S_ISREG(st.st_mode));
        assert(::unlink(sg_dir.c_str()) == 0);

        // Rejects when `<ver>_<gen>` parent dir is a symlink (nothing created at symlink target)
        std::filesystem::remove_all(gen_dir);
        assert(::symlink(sym_target.c_str(), gen_dir.c_str()) == 0);
        verified.path = "stale";
        assert(!voice_litert::ensure_litert_compile_cache_dir(gen_cache, ver_tag, sg_id, &verified));
        assert_verified_empty(verified);
        assert(is_dir_empty(sym_target));
        assert(::unlink(gen_dir.c_str()) == 0);

        // Rejects when `litert_compile_cache` is a symlink (nothing created at symlink target)
        std::filesystem::remove_all(compile_root);
        assert(::symlink(sym_target.c_str(), compile_root.c_str()) == 0);
        verified.path = "stale";
        assert(!voice_litert::ensure_litert_compile_cache_dir(gen_cache, ver_tag, sg_id, &verified));
        assert_verified_empty(verified);
        assert(is_dir_empty(sym_target));

        // Rejects `app_cache_dir` symlink even when `cache_dir` uses duplicate slashes (`//`)
        // or dot segments (`/.`, `/..`) that would otherwise bypass POSIX `O_NOFOLLOW`
        const std::string app_cache_sym = voice_qnn::join_path_simple(ec_root, "app_cache_sym");
        assert(::symlink(sym_target.c_str(), app_cache_sym.c_str()) == 0);
        const std::string bad_cache_dirs[] = {
            app_cache_sym + "/accel/litert/gen_0123456789abcdef",
            app_cache_sym + "//accel/litert/gen_0123456789abcdef",
            app_cache_sym + "/./accel/litert/gen_0123456789abcdef",
            app_cache_sym + "/../accel/litert/gen_0123456789abcdef",
            "./accel/litert/gen_0123456789abcdef",
            "../accel/litert/gen_0123456789abcdef",
        };
        for (const std::string& bad_cdir : bad_cache_dirs) {
            verified.path = "stale";
            assert(!voice_litert::ensure_litert_compile_cache_dir(
                bad_cdir, ver_tag, sg_id, &verified));
            assert_verified_empty(verified);
        }
        assert(is_dir_empty(sym_target));

        std::filesystem::remove_all(ec_root);
    }

    // 12. `prepare_verified_compile_cache_use` + `run_locked_compile_with_cache_guard`
    //     (standalone and composed with `run_compile_with_single_cold_cache_reload`) on real
    //     temp directories
    {
        const std::string guard_root_raw = voice_qnn::join_path_simple(tmp, "cache_guard_test");
        std::filesystem::remove_all(guard_root_raw);
        assert(::mkdir(guard_root_raw.c_str(), 0700) == 0);
        const std::string guard_root = std::filesystem::canonical(guard_root_raw).string();
        const std::string app_cache = voice_qnn::join_path_simple(guard_root, "app_cache");
        assert(::mkdir(app_cache.c_str(), 0700) == 0);
        const std::string gen_cache = app_cache + "/accel/litert/gen_0123456789abcdef";
        const std::string ver_tag = "2.5.0_abcdef012345";
        const std::string sg_id = "ming.dit";
        const std::string sg_backup = voice_qnn::join_path_simple(guard_root, "sg_backup");

        auto swap_leaf_dir = [&](const std::string& leaf_path) {
            std::filesystem::remove_all(sg_backup);
            assert(::rename(leaf_path.c_str(), sg_backup.c_str()) == 0);
            assert(::mkdir(leaf_path.c_str(), 0700) == 0);
        };
        auto reset_case = [&](const std::string& case_name,
                              voice_litert::VerifiedCompileCacheDir* out_verified) {
            std::filesystem::remove_all(sg_backup);
            std::filesystem::remove_all(voice_qnn::join_path_simple(app_cache, "litert_compile_cache"));
            const std::string sg_case = sg_id + "." + case_name;
            assert(voice_litert::ensure_litert_compile_cache_dir(
                gen_cache, ver_tag, sg_case, out_verified));
            return sg_case;
        };

        // (0) Unverified cache (`leaf_fd < 0`) -> succeeds with `use_cache == false`, and
        //     NULL `out_use_cache` fails closed.
        {
            voice_litert::VerifiedCompileCacheDir empty_v;
            assert(!voice_litert::prepare_verified_compile_cache_use(
                gen_cache, ver_tag, sg_id, empty_v, nullptr));
            bool use_cache = true;
            assert(voice_litert::prepare_verified_compile_cache_use(
                gen_cache, ver_tag, sg_id, empty_v, &use_cache));
            assert(!use_cache);
        }

        // (a1) Pass 1 pre-env swap -> `prepare_verified_compile_cache_use` fails closed
        //      (VOICE_ACCEL_ERR_IO), compile NOT invoked, never silently falls back to uncached.
        {
            voice_litert::VerifiedCompileCacheDir v;
            const std::string sg_case = reset_case("pre_env_swap_pass1", &v);
            swap_leaf_dir(v.path);
            bool use_cache = true;
            assert(!voice_litert::prepare_verified_compile_cache_use(
                gen_cache, ver_tag, sg_case, v, &use_cache));
            assert(!use_cache);

            std::vector<bool> passes;
            int compile_calls = 0;
            int reclaims = 0;
            bool orch_mutated = false;
            const int32_t orch_rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    passes.push_back(is_reload);
                    bool pass_use_cache = false;
                    if (!voice_litert::prepare_verified_compile_cache_use(
                            gen_cache, ver_tag, sg_case, v, &pass_use_cache)) {
                        return VOICE_ACCEL_ERR_IO;
                    }
                    return voice_litert::run_locked_compile_with_cache_guard(
                        pass_use_cache,
                        /*track_mutation=*/true,
                        [&]() {
                            return voice_litert::verify_litert_compile_cache_dir_identity(
                                gen_cache, ver_tag, sg_case, v);
                        },
                        [&](voice_litert::CompileCacheSnapshot* out) {
                            return voice_litert::snapshot_compile_cache_dir_fd(v.leaf_fd.fd, out);
                        },
                        [&]() -> int32_t {
                            ++compile_calls;
                            return VOICE_ACCEL_OK;
                        },
                        [&]() -> int32_t { return VOICE_ACCEL_ERR_IO; },
                        is_reload ? nullptr : &orch_mutated);
                },
                [&]() { return orch_mutated; },
                [&]() { ++reclaims; });
            assert(orch_rc == VOICE_ACCEL_ERR_IO);
            assert(!orch_mutated);
            assert(passes.size() == 1u && !passes[0]);
            assert(compile_calls == 0);
            assert(reclaims == 0);
        }

        // (a2) Pass 2 (reload) pre-env swap -> `prepare_verified_compile_cache_use` fails closed
        //      (VOICE_ACCEL_ERR_IO), reload compile NOT invoked.
        {
            voice_litert::VerifiedCompileCacheDir v;
            const std::string sg_case = reset_case("pre_env_swap_pass2", &v);
            std::vector<bool> passes;
            int compile_pass1 = 0;
            int compile_pass2 = 0;
            int reclaims = 0;
            bool orch_mutated = false;
            const int32_t orch_rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    passes.push_back(is_reload);
                    bool pass_use_cache = false;
                    if (!voice_litert::prepare_verified_compile_cache_use(
                            gen_cache, ver_tag, sg_case, v, &pass_use_cache)) {
                        return VOICE_ACCEL_ERR_IO;
                    }
                    assert(pass_use_cache);
                    return voice_litert::run_locked_compile_with_cache_guard(
                        pass_use_cache,
                        /*track_mutation=*/true,
                        [&]() {
                            return voice_litert::verify_litert_compile_cache_dir_identity(
                                gen_cache, ver_tag, sg_case, v);
                        },
                        [&](voice_litert::CompileCacheSnapshot* out) {
                            return voice_litert::snapshot_compile_cache_dir_fd(v.leaf_fd.fd, out);
                        },
                        [&]() -> int32_t {
                            if (is_reload) {
                                ++compile_pass2;
                            } else {
                                ++compile_pass1;
                                write_file(voice_qnn::join_path_simple(v.path, "cold.bin"), "cache");
                            }
                            return VOICE_ACCEL_OK;
                        },
                        [&]() -> int32_t { return VOICE_ACCEL_ERR_IO; },
                        is_reload ? nullptr : &orch_mutated);
                },
                [&]() { return orch_mutated; },
                [&]() {
                    ++reclaims;
                    swap_leaf_dir(v.path);
                });
            assert(orch_rc == VOICE_ACCEL_ERR_IO);
            assert(orch_mutated);
            assert(passes.size() == 2u && !passes[0] && passes[1]);
            assert(compile_pass1 == 1);
            assert(compile_pass2 == 0);
            assert(reclaims == 1);
        }

        // (a3) Pass 1 under-lock pre-compile swap (TOCTOU window after `prepare_verified_compile_cache_use`
        //      passed) -> fails closed with VOICE_ACCEL_ERR_IO, compile not called, reload not triggered.
        {
            voice_litert::VerifiedCompileCacheDir v;
            const std::string sg_case = reset_case("pre_swap", &v);
            bool use_cache = false;
            assert(voice_litert::prepare_verified_compile_cache_use(
                gen_cache, ver_tag, sg_case, v, &use_cache));
            assert(use_cache);
            swap_leaf_dir(v.path);
            bool mutated = true;
            int verify_calls = 0;
            int snapshot_calls = 0;
            int compile_calls = 0;
            int mismatch_calls = 0;
            const int32_t rc = voice_litert::run_locked_compile_with_cache_guard(
                use_cache,
                /*track_mutation=*/true,
                [&]() {
                    ++verify_calls;
                    return voice_litert::verify_litert_compile_cache_dir_identity(
                        gen_cache, ver_tag, sg_case, v);
                },
                [&](voice_litert::CompileCacheSnapshot* out) {
                    ++snapshot_calls;
                    return voice_litert::snapshot_compile_cache_dir_fd(v.leaf_fd.fd, out);
                },
                [&]() -> int32_t {
                    ++compile_calls;
                    return VOICE_ACCEL_OK;
                },
                [&]() -> int32_t {
                    ++mismatch_calls;
                    return VOICE_ACCEL_ERR_IO;
                },
                &mutated);
            assert(rc == VOICE_ACCEL_ERR_IO);
            assert(!mutated);
            assert(verify_calls == 1);
            assert(snapshot_calls == 0);
            assert(compile_calls == 0);
            assert(mismatch_calls == 1);

            // Composed with reload orchestrator: reload must not trigger.
            const std::string sg_case_orch = reset_case("pre_swap_orch", &v);
            std::vector<bool> passes;
            int reclaims = 0;
            int orch_compile_calls = 0;
            bool orch_mutated = true;
            const int32_t orch_rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    passes.push_back(is_reload);
                    bool pass_use_cache = false;
                    if (!voice_litert::prepare_verified_compile_cache_use(
                            gen_cache, ver_tag, sg_case_orch, v, &pass_use_cache)) {
                        return VOICE_ACCEL_ERR_IO;
                    }
                    assert(pass_use_cache);
                    swap_leaf_dir(v.path);
                    return voice_litert::run_locked_compile_with_cache_guard(
                        pass_use_cache,
                        /*track_mutation=*/true,
                        [&]() {
                            return voice_litert::verify_litert_compile_cache_dir_identity(
                                gen_cache, ver_tag, sg_case_orch, v);
                        },
                        [&](voice_litert::CompileCacheSnapshot* out) {
                            return voice_litert::snapshot_compile_cache_dir_fd(v.leaf_fd.fd, out);
                        },
                        [&]() -> int32_t {
                            ++orch_compile_calls;
                            return VOICE_ACCEL_OK;
                        },
                        [&]() -> int32_t { return VOICE_ACCEL_ERR_IO; },
                        is_reload ? nullptr : &orch_mutated);
                },
                [&]() { return orch_mutated; },
                [&]() { ++reclaims; });
            assert(orch_rc == VOICE_ACCEL_ERR_IO);
            assert(!orch_mutated);
            assert(passes.size() == 1u && !passes[0]);
            assert(orch_compile_calls == 0);
            assert(reclaims == 0);
        }

        // (b) Pass 1 during-compile swap even when take_snapshot fails (has_before_cache == false)
        //     -> post-check STILL runs and fails closed with VOICE_ACCEL_ERR_IO, reload not triggered.
        {
            voice_litert::VerifiedCompileCacheDir v;
            const std::string sg_case = reset_case("snap_fail_swap", &v);
            bool use_cache = false;
            assert(voice_litert::prepare_verified_compile_cache_use(
                gen_cache, ver_tag, sg_case, v, &use_cache));
            assert(use_cache);
            bool mutated = true;
            int verify_calls = 0;
            int snapshot_calls = 0;
            int compile_calls = 0;
            int mismatch_calls = 0;
            const int32_t rc = voice_litert::run_locked_compile_with_cache_guard(
                use_cache,
                /*track_mutation=*/true,
                [&]() {
                    ++verify_calls;
                    return voice_litert::verify_litert_compile_cache_dir_identity(
                        gen_cache, ver_tag, sg_case, v);
                },
                [&](voice_litert::CompileCacheSnapshot*) {
                    ++snapshot_calls;
                    return false;
                },
                [&]() -> int32_t {
                    ++compile_calls;
                    swap_leaf_dir(v.path);
                    return VOICE_ACCEL_OK;
                },
                [&]() -> int32_t {
                    ++mismatch_calls;
                    return VOICE_ACCEL_ERR_IO;
                },
                &mutated);
            assert(rc == VOICE_ACCEL_ERR_IO);
            assert(!mutated);
            assert(verify_calls == 2);
            assert(snapshot_calls == 1);
            assert(compile_calls == 1);
            assert(mismatch_calls == 1);

            // Composed with reload orchestrator: reload must not trigger.
            const std::string sg_case2 = reset_case("snap_fail_swap_orch", &v);
            std::vector<bool> passes;
            int reclaims = 0;
            int orch_verify = 0;
            bool orch_mutated = true;
            const int32_t orch_rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    passes.push_back(is_reload);
                    bool pass_use_cache = false;
                    if (!voice_litert::prepare_verified_compile_cache_use(
                            gen_cache, ver_tag, sg_case2, v, &pass_use_cache)) {
                        return VOICE_ACCEL_ERR_IO;
                    }
                    assert(pass_use_cache);
                    return voice_litert::run_locked_compile_with_cache_guard(
                        pass_use_cache,
                        /*track_mutation=*/true,
                        [&]() {
                            ++orch_verify;
                            return voice_litert::verify_litert_compile_cache_dir_identity(
                                gen_cache, ver_tag, sg_case2, v);
                        },
                        [&](voice_litert::CompileCacheSnapshot*) { return false; },
                        [&]() -> int32_t {
                            swap_leaf_dir(v.path);
                            return VOICE_ACCEL_OK;
                        },
                        [&]() -> int32_t { return VOICE_ACCEL_ERR_IO; },
                        is_reload ? nullptr : &orch_mutated);
                },
                [&]() { return orch_mutated; },
                [&]() { ++reclaims; });
            assert(orch_rc == VOICE_ACCEL_ERR_IO);
            assert(!orch_mutated);
            assert(orch_verify == 2);
            assert(passes.size() == 1u && !passes[0]);
            assert(reclaims == 0);
        }

        // (c) Pass 2 (reload, out_cache_mutated == nullptr) during-compile swap
        //     -> post-check STILL runs and fails closed with VOICE_ACCEL_ERR_IO.
        {
            voice_litert::VerifiedCompileCacheDir v;
            const std::string sg_case = reset_case("reload_swap_standalone", &v);
            bool use_cache = false;
            assert(voice_litert::prepare_verified_compile_cache_use(
                gen_cache, ver_tag, sg_case, v, &use_cache));
            assert(use_cache);
            int verify_calls = 0;
            int snapshot_calls = 0;
            int compile_calls = 0;
            int mismatch_calls = 0;
            const int32_t rc = voice_litert::run_locked_compile_with_cache_guard(
                use_cache,
                /*track_mutation=*/true,
                [&]() {
                    ++verify_calls;
                    return voice_litert::verify_litert_compile_cache_dir_identity(
                        gen_cache, ver_tag, sg_case, v);
                },
                [&](voice_litert::CompileCacheSnapshot* out) {
                    ++snapshot_calls;
                    return voice_litert::snapshot_compile_cache_dir_fd(v.leaf_fd.fd, out);
                },
                [&]() -> int32_t {
                    ++compile_calls;
                    swap_leaf_dir(v.path);
                    return VOICE_ACCEL_OK;
                },
                [&]() -> int32_t {
                    ++mismatch_calls;
                    return VOICE_ACCEL_ERR_IO;
                },
                /*out_cache_mutated=*/nullptr);
            assert(rc == VOICE_ACCEL_ERR_IO);
            assert(verify_calls == 2);
            assert(snapshot_calls == 0);
            assert(compile_calls == 1);
            assert(mismatch_calls == 1);

            // Composed with reload orchestrator: pass 1 writes cold cache, pass 2 swaps dir.
            const std::string sg_case2 = reset_case("reload_swap_orch", &v);
            std::vector<bool> passes;
            int verify_pass1 = 0;
            int verify_pass2 = 0;
            int snapshot_pass2 = 0;
            int reclaims = 0;
            int mismatches = 0;
            bool orch_mutated = false;
            const int32_t orch_rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    passes.push_back(is_reload);
                    bool pass_use_cache = false;
                    if (!voice_litert::prepare_verified_compile_cache_use(
                            gen_cache, ver_tag, sg_case2, v, &pass_use_cache)) {
                        return VOICE_ACCEL_ERR_IO;
                    }
                    assert(pass_use_cache);
                    return voice_litert::run_locked_compile_with_cache_guard(
                        pass_use_cache,
                        /*track_mutation=*/true,
                        [&]() {
                            if (is_reload) {
                                ++verify_pass2;
                            } else {
                                ++verify_pass1;
                            }
                            return voice_litert::verify_litert_compile_cache_dir_identity(
                                gen_cache, ver_tag, sg_case2, v);
                        },
                        [&](voice_litert::CompileCacheSnapshot* out) {
                            if (is_reload) ++snapshot_pass2;
                            return voice_litert::snapshot_compile_cache_dir_fd(v.leaf_fd.fd, out);
                        },
                        [&]() -> int32_t {
                            if (!is_reload) {
                                write_file(voice_qnn::join_path_simple(v.path, "cold.bin"), "cache");
                            } else {
                                swap_leaf_dir(v.path);
                            }
                            return VOICE_ACCEL_OK;
                        },
                        [&]() -> int32_t {
                            ++mismatches;
                            return VOICE_ACCEL_ERR_IO;
                        },
                        is_reload ? nullptr : &orch_mutated);
                },
                [&]() { return orch_mutated; },
                [&]() { ++reclaims; });
            assert(orch_rc == VOICE_ACCEL_ERR_IO);
            assert(passes.size() == 2u && !passes[0] && passes[1]);
            assert(orch_mutated);
            assert(reclaims == 1);
            assert(verify_pass1 == 2);
            assert(verify_pass2 == 2);
            assert(snapshot_pass2 == 0);
            assert(mismatches == 1);
        }

        // (d) Pass 1 normal cold write + Pass 2 clean reload -> succeeds (0),
        //     reload runs once, post-check runs on both passes.
        {
            voice_litert::VerifiedCompileCacheDir v;
            const std::string sg_case = reset_case("normal_cold_reload", &v);
            std::vector<bool> passes;
            int verify_pass1 = 0;
            int verify_pass2 = 0;
            int snapshot_pass1 = 0;
            int snapshot_pass2 = 0;
            int reclaims = 0;
            int mismatches = 0;
            bool orch_mutated = false;
            const int32_t orch_rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    passes.push_back(is_reload);
                    bool pass_use_cache = false;
                    if (!voice_litert::prepare_verified_compile_cache_use(
                            gen_cache, ver_tag, sg_case, v, &pass_use_cache)) {
                        return VOICE_ACCEL_ERR_IO;
                    }
                    assert(pass_use_cache);
                    return voice_litert::run_locked_compile_with_cache_guard(
                        pass_use_cache,
                        /*track_mutation=*/true,
                        [&]() {
                            if (is_reload) {
                                ++verify_pass2;
                            } else {
                                ++verify_pass1;
                            }
                            return voice_litert::verify_litert_compile_cache_dir_identity(
                                gen_cache, ver_tag, sg_case, v);
                        },
                        [&](voice_litert::CompileCacheSnapshot* out) {
                            if (is_reload) {
                                ++snapshot_pass2;
                            } else {
                                ++snapshot_pass1;
                            }
                            return voice_litert::snapshot_compile_cache_dir_fd(v.leaf_fd.fd, out);
                        },
                        [&]() -> int32_t {
                            if (!is_reload) {
                                write_file(voice_qnn::join_path_simple(v.path, "cold.bin"), "cache");
                            }
                            return VOICE_ACCEL_OK;
                        },
                        [&]() -> int32_t {
                            ++mismatches;
                            return VOICE_ACCEL_ERR_IO;
                        },
                        is_reload ? nullptr : &orch_mutated);
                },
                [&]() { return orch_mutated; },
                [&]() { ++reclaims; });
            assert(orch_rc == VOICE_ACCEL_OK);
            assert(passes.size() == 2u && !passes[0] && passes[1]);
            assert(orch_mutated);
            assert(reclaims == 1);
            assert(verify_pass1 == 2);
            assert(verify_pass2 == 2);
            assert(snapshot_pass1 == 2);
            assert(snapshot_pass2 == 0);
            assert(mismatches == 0);
        }

        // (e) Warm cache hit `utimensat` LRU touch on existing cache file (same rel_path/dev/ino/size)
        //     composed with `run_compile_with_single_cold_cache_reload` -> compiles EXACTLY ONCE
        //     (0 teardown, 0 reload).
        {
            voice_litert::VerifiedCompileCacheDir v;
            const std::string sg_case = reset_case("warm_hit_utimensat", &v);
            const std::string warm_file = voice_qnn::join_path_simple(v.path, "warm.bin");
            write_file(warm_file, "cached-model-bytes");
            struct timespec init_ts[2] = {{1700000100, 111}, {1700000100, 111}};
            assert(::utimensat(AT_FDCWD, warm_file.c_str(), init_ts, AT_SYMLINK_NOFOLLOW) == 0);
            struct stat st_before {};
            assert(::lstat(warm_file.c_str(), &st_before) == 0);

            std::vector<bool> passes;
            int reclaims = 0;
            int mismatches = 0;
            bool orch_mutated = true;
            const int32_t orch_rc = voice_litert::run_compile_with_single_cold_cache_reload(
                [&](bool is_reload) {
                    passes.push_back(is_reload);
                    bool pass_use_cache = false;
                    if (!voice_litert::prepare_verified_compile_cache_use(
                            gen_cache, ver_tag, sg_case, v, &pass_use_cache)) {
                        return VOICE_ACCEL_ERR_IO;
                    }
                    assert(pass_use_cache);
                    return voice_litert::run_locked_compile_with_cache_guard(
                        pass_use_cache,
                        /*track_mutation=*/true,
                        [&]() {
                            return voice_litert::verify_litert_compile_cache_dir_identity(
                                gen_cache, ver_tag, sg_case, v);
                        },
                        [&](voice_litert::CompileCacheSnapshot* out) {
                            return voice_litert::snapshot_compile_cache_dir_fd(v.leaf_fd.fd, out);
                        },
                        [&]() -> int32_t {
                            // Simulate LiteRT 2.5.0 LRU touch via utimensat on warm hit.
                            struct timespec touch_ts[2] = {{1700000999, 987654321}, {1700000999, 987654321}};
                            assert(::utimensat(
                                       AT_FDCWD, warm_file.c_str(), touch_ts, AT_SYMLINK_NOFOLLOW) == 0);
                            return VOICE_ACCEL_OK;
                        },
                        [&]() -> int32_t {
                            ++mismatches;
                            return VOICE_ACCEL_ERR_IO;
                        },
                        is_reload ? nullptr : &orch_mutated);
                },
                [&]() { return orch_mutated; },
                [&]() { ++reclaims; });
            struct stat st_after {};
            assert(::lstat(warm_file.c_str(), &st_after) == 0);
            assert(st_after.st_dev == st_before.st_dev);
            assert(st_after.st_ino == st_before.st_ino);
            assert(st_after.st_size == st_before.st_size);
#if defined(__APPLE__)
            assert(st_after.st_mtimespec.tv_sec != st_before.st_mtimespec.tv_sec);
#else
            assert(st_after.st_mtim.tv_sec != st_before.st_mtim.tv_sec);
#endif
            assert(orch_rc == VOICE_ACCEL_OK);
            assert(!orch_mutated);
            assert(passes.size() == 1u && !passes[0]);
            assert(reclaims == 0);
            assert(mismatches == 0);
        }

        std::filesystem::remove_all(guard_root);
    }

    test_io_neon_sparse_and_transactional_commit();

    ::unlink(ext_file.c_str());
    std::filesystem::remove_all(tmp);

    std::cout << "[ok] test_litert_plugin passed all assertions." << std::endl;
    return 0;
}
