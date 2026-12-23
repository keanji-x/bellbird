#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "vk_ace_decoder_ext.h"
#include "vk_caps.h"

// Capability-driven Vulkan kernel dispatch plan (zero Vulkan header dependency).
constexpr uint64_t kDefaultWinoScratchBytes = 72ull << 20;
constexpr int kMaxWinoStripH = 136; // kTileT (272) / 2
constexpr std::array<int, 8> kDefaultWinoC1StripH = {0, 0, 0, 136, 68, 34, 17, 8};
constexpr std::array<int, 8> kDefaultWinoUpStripH = {0, 0, 0,  68, 68, 34, 17, 17};

inline uint64_t vk_align256_u64(uint64_t n) noexcept {
    return (n + 255ull) & ~255ull;
}

enum class VkGpuVendor : uint32_t {
    Unknown = 0u,
    QualcommAdreno = 0x5143u,
    ArmMali = 0x13B5u,
    ImaginationPowerVR = 0x1010u,
    Apple = 0x106Bu,
    Nvidia = 0x10DEu,
    Amd = 0x1002u,
    Intel = 0x8086u,
};

enum class VkBlockKernel : uint8_t {
    Direct = 0,
    WinogradF2x2 = 1,
};

enum class VkKernelProfileId : uint8_t {
    PortableDirect = 0,
    AdrenoFastWinograd = 1,
    ExplicitWinograd = 2,
};

struct VkBlockDispatchPlan {
    VkBlockKernel kernel = VkBlockKernel::Direct;
    int c1_strip_h = 0;
    int up_strip_h = 0;
};

struct VkKernelPlan {
    VkKernelProfileId profile = VkKernelProfileId::PortableDirect;
    const char* profile_name = "portable_direct";
    std::array<VkBlockDispatchPlan, 8> blocks{};
    uint64_t wino_scratch_bytes = 0u;
    bool single_trailing_wino_barrier = false;

    bool block_uses_winograd(int idx) const noexcept {
        return idx >= 0 && idx < 8 && blocks[static_cast<size_t>(idx)].kernel == VkBlockKernel::WinogradF2x2;
    }

    bool uses_winograd() const noexcept {
        for (int i = 0; i < 8; ++i) {
            if (block_uses_winograd(i)) return true;
        }
        return false;
    }
};

inline uint64_t wino_c1_strip_bytes(int idx, int strip_h) noexcept {
    if (idx < 0 || idx >= 8 || strip_h <= 0) return 0u;
    const auto& b = kAcedecBlocks[idx];
    const uint64_t w_pairs = b.f_in / 2u;
    if (w_pairs == 0u) return 0u;
    const uint64_t t_strip = static_cast<uint64_t>(strip_h) * w_pairs;
    const uint64_t v_bytes = 16ull * t_strip * b.c_in * 2ull;
    const uint64_t m_bytes = 16ull * t_strip * b.c_out * 2ull;
    return vk_align256_u64(v_bytes) + m_bytes;
}

inline uint64_t wino_up_strip_bytes(int idx, int strip_h) noexcept {
    if (idx < 0 || idx >= 8 || strip_h <= 0) return 0u;
    const auto& b = kAcedecBlocks[idx];
    const uint64_t w_up = b.f_in + 1u;
    const uint64_t v_w = w_up + 1u;
    const uint64_t c_up = b.c_out * b.st * b.sf;
    const uint64_t t_v = static_cast<uint64_t>(strip_h) * v_w;
    const uint64_t m_up = static_cast<uint64_t>(strip_h) * w_up;
    const uint64_t v_bytes = 4ull * t_v * b.c_out * 2ull;
    const uint64_t m_bytes = 4ull * m_up * c_up * 2ull;
    return vk_align256_u64(v_bytes) + m_bytes;
}

inline VkKernelPlan make_portable_direct_plan() noexcept {
    VkKernelPlan plan{};
    plan.profile = VkKernelProfileId::PortableDirect;
    plan.profile_name = "portable_direct";
    plan.wino_scratch_bytes = 0u;
    plan.single_trailing_wino_barrier = false;
    return plan;
}

inline VkKernelPlan make_default_winograd_plan(VkKernelProfileId profile, const char* name) noexcept {
    VkKernelPlan plan{};
    plan.profile = profile;
    plan.profile_name = name;
    plan.wino_scratch_bytes = kDefaultWinoScratchBytes;
    plan.single_trailing_wino_barrier = true;
    for (int i = 4; i <= 7; ++i) {
        const auto idx = static_cast<size_t>(i);
        plan.blocks[idx] = {VkBlockKernel::WinogradF2x2, kDefaultWinoC1StripH[idx], kDefaultWinoUpStripH[idx]};
    }
    return plan;
}

inline bool validate_vk_kernel_plan(
    const VkKernelPlan& plan, uint64_t max_storage_buffer_range, std::string* reason = nullptr
) {
    auto fail = [reason](const std::string& msg) {
        if (reason) *reason = msg;
        return false;
    };
    char buf[192];
    if (plan.wino_scratch_bytes > max_storage_buffer_range) {
        std::snprintf(buf, sizeof(buf), "wino_scratch_bytes (%llu) > maxStorageBufferRange (%llu)",
                      static_cast<unsigned long long>(plan.wino_scratch_bytes),
                      static_cast<unsigned long long>(max_storage_buffer_range));
        return fail(buf);
    }
    if (plan.uses_winograd() && plan.wino_scratch_bytes == 0u) {
        return fail("winograd plan requires non-zero wino_scratch_bytes");
    }
    for (int i = 0; i < 8; ++i) {
        const auto& bp = plan.blocks[static_cast<size_t>(i)];
        if (bp.kernel != VkBlockKernel::WinogradF2x2) continue;
        if (i < 3 || i > 7) {
            std::snprintf(buf, sizeof(buf), "block.%d does not support WinogradF2x2 (allowed: 3..7)", i);
            return fail(buf);
        }
        const auto& b = kAcedecBlocks[i];
        if (b.st != 1u || b.up_kh != 3u || b.up_kw != 2u) {
            std::snprintf(buf, sizeof(buf), "block.%d geometry (st=%llu, up=%llux%llu) incompatible with 1D Winograd F(2,3)",
                          i, static_cast<unsigned long long>(b.st),
                          static_cast<unsigned long long>(b.up_kh),
                          static_cast<unsigned long long>(b.up_kw));
            return fail(buf);
        }
        if (bp.c1_strip_h <= 0 || bp.c1_strip_h > kMaxWinoStripH) {
            std::snprintf(buf, sizeof(buf), "block.%d c1_strip_h (%d) out of range [1, %d]", i, bp.c1_strip_h, kMaxWinoStripH);
            return fail(buf);
        }
        if (bp.up_strip_h <= 0 || bp.up_strip_h > kMaxWinoStripH) {
            std::snprintf(buf, sizeof(buf), "block.%d up_strip_h (%d) out of range [1, %d]", i, bp.up_strip_h, kMaxWinoStripH);
            return fail(buf);
        }
        const uint64_t c1_bytes = wino_c1_strip_bytes(i, bp.c1_strip_h);
        if (c1_bytes == 0u || c1_bytes > plan.wino_scratch_bytes) {
            std::snprintf(buf, sizeof(buf), "block.%d c1 strip requires %llu B > scratch %llu B",
                          i, static_cast<unsigned long long>(c1_bytes),
                          static_cast<unsigned long long>(plan.wino_scratch_bytes));
            return fail(buf);
        }
        const uint64_t up_bytes = wino_up_strip_bytes(i, bp.up_strip_h);
        if (up_bytes == 0u || up_bytes > plan.wino_scratch_bytes) {
            std::snprintf(buf, sizeof(buf), "block.%d up strip requires %llu B > scratch %llu B",
                          i, static_cast<unsigned long long>(up_bytes),
                          static_cast<unsigned long long>(plan.wino_scratch_bytes));
            return fail(buf);
        }
    }
    if (reason) reason->clear();
    return true;
}

inline VkKernelPlan select_vk_kernel_plan(
    const VkDeviceCapSnapshot& caps, int32_t mode, const char* profile_override = nullptr
) {
    std::string norm;
    if (profile_override != nullptr) {
        const size_t n = std::strlen(profile_override);
        norm.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            norm.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(profile_override[i]))));
        }
    }
    if (norm == "direct") {
        return make_portable_direct_plan();
    }
    if (norm == "winograd" || norm == "adreno_wino") {
        if (mode == VK_ACE_MODE_FP32 && caps.max_storage_buffer_range >= kDefaultWinoScratchBytes) {
            return make_default_winograd_plan(VkKernelProfileId::ExplicitWinograd, "explicit_winograd");
        }
        return make_portable_direct_plan();
    }
    // nullptr / "" / "auto" / unrecognized values all fall through to auto policy.
    if (mode == VK_ACE_MODE_FP32 &&
        caps.vendor_id == static_cast<uint32_t>(VkGpuVendor::QualcommAdreno) &&
        caps.max_storage_buffer_range >= kDefaultWinoScratchBytes &&
        (caps.subgroup_size == 0u || caps.subgroup_size >= 32u)) {
        return make_default_winograd_plan(VkKernelProfileId::AdrenoFastWinograd, "adreno_fast_winograd");
    }
    return make_portable_direct_plan();
}
