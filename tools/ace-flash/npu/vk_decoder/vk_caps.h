#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

// Lightweight Vulkan 1.2 capability & ACEDEC01 layout checks (no Vulkan header dependency).
constexpr uint32_t kVkDecoderMinApiVersion = (1u << 22) | (2u << 12); // VK_MAKE_VERSION(1, 2, 0)
constexpr uint64_t kAcedecAlign = 256ull;
constexpr uint32_t kExpectedAcedecTensorCount = 68u;
constexpr uint32_t kMinWorkGroupInvocations = 256u;
constexpr uint32_t kMinWorkGroupCountX = 4096u;
constexpr uint32_t kMinWorkGroupCountY = 35278u; // snake_nhwc on block.7 tile: (274*1030+7)/8
constexpr uint32_t kMinWorkGroupCountZ = 256u;   // pixel_shuffle on block.7 tile: 2048/16 = 128
constexpr uint32_t kMinDescriptorSetStorageBuffers = 6u;
constexpr uint32_t kMinPerStageDescriptorStorageBuffers = 5u;

struct AcedecBlockSpec { uint64_t c_in, c_out, st, sf, up_kh, up_kw, f_in; };
static constexpr AcedecBlockSpec kAcedecBlocks[8] = {
    {1024, 2048, 1, 1, 3, 3,    8}, {1024, 1024, 2, 2, 2, 2,    8},
    {1024,  512, 2, 2, 2, 2,   16}, { 512,  512, 1, 2, 3, 2,   32},
    { 512,  512, 1, 2, 3, 2,   64}, { 512,  256, 1, 4, 3, 2,  128},
    { 256,  256, 1, 2, 3, 2,  512}, { 256,  128, 1, 2, 3, 2, 1024},
};

struct VkDeviceCapSnapshot {
    uint32_t api_version = 0;
    bool has_compute_queue = false;
    bool shader_float16 = false;
    bool storage_buffer_16bit_access = false;
    uint64_t max_storage_buffer_range = 0;
    uint64_t min_storage_buffer_offset_alignment = 0;
    uint32_t max_compute_work_group_invocations = 0;
    uint32_t max_compute_work_group_count[3] = {0, 0, 0};
    uint32_t max_descriptor_set_storage_buffers = 0;
    uint32_t max_per_stage_descriptor_storage_buffers = 0;
};

inline bool check_vk_decoder_caps(
    const VkDeviceCapSnapshot& c, uint64_t req_bytes, std::string* reason = nullptr
) {
    auto fail = [reason](const std::string& m) { if (reason) *reason = m; return false; };
    char buf[160];
    if (c.api_version < kVkDecoderMinApiVersion) {
        std::snprintf(buf, sizeof(buf), "requires Vulkan >= 1.2.0 (got %u.%u.%u)",
                      (c.api_version >> 22) & 0x7fu, (c.api_version >> 12) & 0x3ffu, c.api_version & 0xfffu);
        return fail(buf);
    }
    if (!c.has_compute_queue) return fail("no Vulkan compute queue family");
    if (!c.shader_float16) return fail("missing VkPhysicalDeviceVulkan12Features::shaderFloat16");
    if (!c.storage_buffer_16bit_access) return fail("missing VkPhysicalDevice16BitStorageFeatures::storageBuffer16BitAccess");
    if (c.max_storage_buffer_range < req_bytes) {
        std::snprintf(buf, sizeof(buf), "maxStorageBufferRange (%llu) < required (%llu bytes)",
                      static_cast<unsigned long long>(c.max_storage_buffer_range), static_cast<unsigned long long>(req_bytes));
        return fail(buf);
    }
    if (c.min_storage_buffer_offset_alignment == 0 || c.min_storage_buffer_offset_alignment > kAcedecAlign ||
        (kAcedecAlign % c.min_storage_buffer_offset_alignment) != 0) {
        std::snprintf(buf, sizeof(buf), "minStorageBufferOffsetAlignment (%llu) incompatible with %llu B alignment",
                      static_cast<unsigned long long>(c.min_storage_buffer_offset_alignment), static_cast<unsigned long long>(kAcedecAlign));
        return fail(buf);
    }
    if (c.max_compute_work_group_invocations < kMinWorkGroupInvocations) {
        std::snprintf(buf, sizeof(buf), "maxComputeWorkGroupInvocations (%u) < %u",
                      c.max_compute_work_group_invocations, kMinWorkGroupInvocations);
        return fail(buf);
    }
    if (c.max_compute_work_group_count[0] < kMinWorkGroupCountX ||
        c.max_compute_work_group_count[1] < kMinWorkGroupCountY ||
        c.max_compute_work_group_count[2] < kMinWorkGroupCountZ) {
        std::snprintf(buf, sizeof(buf), "maxComputeWorkGroupCount (%u,%u,%u) < (%u,%u,%u)",
                      c.max_compute_work_group_count[0], c.max_compute_work_group_count[1], c.max_compute_work_group_count[2],
                      kMinWorkGroupCountX, kMinWorkGroupCountY, kMinWorkGroupCountZ);
        return fail(buf);
    }
    if (c.max_descriptor_set_storage_buffers < kMinDescriptorSetStorageBuffers) {
        std::snprintf(buf, sizeof(buf), "maxDescriptorSetStorageBuffers (%u) < %u",
                      c.max_descriptor_set_storage_buffers, kMinDescriptorSetStorageBuffers);
        return fail(buf);
    }
    if (c.max_per_stage_descriptor_storage_buffers < kMinPerStageDescriptorStorageBuffers) {
        std::snprintf(buf, sizeof(buf), "maxPerStageDescriptorStorageBuffers (%u) < %u",
                      c.max_per_stage_descriptor_storage_buffers, kMinPerStageDescriptorStorageBuffers);
        return fail(buf);
    }
    if (reason) reason->clear();
    return true;
}

inline bool validate_acedec_entry(uint64_t offset, uint64_t bytes, uint64_t file_size) {
    return bytes > 0 && (offset % kAcedecAlign) == 0 && offset <= file_size && bytes <= file_size - offset;
}

inline uint64_t expected_acedec_tensor_bytes(const std::string& name) {
    if (name == "bottleneck.act.alpha" || name == "bottleneck.act.inverse_beta") return 128ull * 4ull;
    if (name == "bottleneck.act2.alpha" || name == "bottleneck.act2.inverse_beta" ||
        name == "bottleneck.conv1.bias" || name == "bottleneck.conv2.bias" || name == "bottleneck.shortcut.bias") return 8192ull * 4ull;
    if (name == "bottleneck.conv1.weight" || name == "bottleneck.shortcut.weight") return 8192ull * 128ull * 2ull;
    if (name == "bottleneck.conv2.weight") return 8192ull * 8192ull * 2ull;
    if (name == "output.weight") return 2ull * 128ull * 7ull * 7ull * 2ull;
    if (name == "output.bias") return 2ull * 4ull;
    if (name.size() > 8 && name.compare(0, 6, "block.") == 0 && name[6] >= '0' && name[6] <= '7' && name[7] == '.') {
        const auto& b = kAcedecBlocks[name[6] - '0'];
        const std::string suf = name.substr(8);
        if (suf == "alpha" || suf == "inverse_beta") return b.f_in * 4ull;
        if (suf == "conv1.bias" || suf == "bias") return b.c_out * 4ull;
        if (suf == "shortcut.weight") return b.c_out * b.c_in * 2ull;
        if (suf == "conv1.weight") return b.c_out * b.c_in * 9ull * 2ull;
        if (suf == "upsample.weight") return (b.c_out * b.st * b.sf) * b.c_out * b.up_kh * b.up_kw * 2ull;
    }
    return 0ull;
}
