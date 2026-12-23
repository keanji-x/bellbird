#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

// Lightweight Vulkan 1.2 capability & ACEDEC01 layout checks (no Vulkan header dependency).
constexpr uint32_t kVkDecoderMinApiVersion = (1u << 22) | (2u << 12); // VK_MAKE_VERSION(1, 2, 0)
constexpr uint64_t kAcedecAlign = 256ull;
constexpr uint32_t kExpectedAcedecTensorCount = 68u;
constexpr uint32_t kMaxAcedecNameLen = 256u;
constexpr uint32_t kMinWorkGroupInvocations = 256u;
constexpr uint32_t kMinWorkGroupSizeX = 64u;
constexpr uint32_t kMinWorkGroupSizeY = 16u;
constexpr uint32_t kMinWorkGroupSizeZ = 8u;
constexpr uint32_t kMinSharedMemoryBytes = 4928u; // out_conv7x7.comp: 14*22*2*8 bytes LDS
constexpr uint32_t kMinWorkGroupCountX = 4096u;
constexpr uint32_t kMinWorkGroupCountY = 35278u; // snake_nhwc on block.7 tile (272): (274*1030+7)/8
constexpr uint32_t kMinWorkGroupCountY256 = 37338u; // snake_nhwc on block.7 tile (288): (290*1030+7)/8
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
    uint32_t max_compute_shared_memory_size = 16384u;
    uint32_t max_compute_work_group_size[3] = {128u, 128u, 64u};
    uint32_t vendor_id = 0u;
    uint32_t device_id = 0u;
    uint32_t subgroup_size = 0u;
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
    if (c.max_compute_shared_memory_size < kMinSharedMemoryBytes) {
        std::snprintf(buf, sizeof(buf), "maxComputeSharedMemorySize (%u) < %u bytes",
                      c.max_compute_shared_memory_size, kMinSharedMemoryBytes);
        return fail(buf);
    }
    if (c.max_compute_work_group_size[0] < kMinWorkGroupSizeX ||
        c.max_compute_work_group_size[1] < kMinWorkGroupSizeY ||
        c.max_compute_work_group_size[2] < kMinWorkGroupSizeZ) {
        std::snprintf(buf, sizeof(buf), "maxComputeWorkGroupSize (%u,%u,%u) < (%u,%u,%u)",
                      c.max_compute_work_group_size[0], c.max_compute_work_group_size[1], c.max_compute_work_group_size[2],
                      kMinWorkGroupSizeX, kMinWorkGroupSizeY, kMinWorkGroupSizeZ);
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

struct AcedecTocEntry {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

// Pure in-memory ACEDEC01 TOC parser and validator (zero file I/O, no Vulkan dependency).
inline bool parse_toc_memory(
    const uint8_t* data, size_t size,
    std::vector<AcedecTocEntry>* out, uint64_t* max_b, std::string* err
) {
    auto fail = [err](const std::string& m) { if (err) *err = m; return false; };
    if (!data || size < 12) return fail("buffer too small for ACEDEC01 header");
    if (std::memcmp(data, "ACEDEC01", 8) != 0) return fail("invalid ACEDEC01 magic");
    uint32_t count = 0;
    std::memcpy(&count, data + 8, 4);
    if (count != kExpectedAcedecTensorCount) {
        return fail("expected " + std::to_string(kExpectedAcedecTensorCount) + " tensors, got " + std::to_string(count));
    }
    const uint64_t total = static_cast<uint64_t>(size);
    uint64_t pos = 12, mx = 0;
    std::vector<AcedecTocEntry> entries;
    entries.reserve(count);
    std::unordered_map<std::string, bool> seen;
    for (uint32_t i = 0; i < count; ++i) {
        if (pos > total || 20 > total - pos) return fail("truncated TOC entry");
        uint32_t nlen = 0; uint64_t off = 0, nb = 0;
        std::memcpy(&nlen, data + pos, 4);
        std::memcpy(&off, data + pos + 4, 8);
        std::memcpy(&nb, data + pos + 12, 8);
        pos += 20;
        if (nlen == 0 || nlen > kMaxAcedecNameLen || nlen > total - pos) return fail("invalid tensor name length");
        std::string name(reinterpret_cast<const char*>(data + pos), nlen);
        pos += nlen;
        const uint64_t exp_nb = expected_acedec_tensor_bytes(name);
        if (exp_nb == 0) return fail("unexpected ACEDEC01 tensor name: " + name);
        if (nb != exp_nb) {
            return fail("tensor '" + name + "' byte size " + std::to_string(nb) + " != expected " + std::to_string(exp_nb));
        }
        if (!validate_acedec_entry(off, nb, total)) return fail("invalid ACEDEC01 bounds/alignment for '" + name + "'");
        if (!seen.emplace(name, true).second) return fail("duplicate tensor entry: " + name);
        mx = std::max(mx, nb);
        entries.push_back({std::move(name), off, nb});
    }
    if (pos > UINT64_MAX - (kAcedecAlign - 1ull)) return fail("TOC size alignment overflow");
    const uint64_t data_start = (pos + (kAcedecAlign - 1ull)) & ~(kAcedecAlign - 1ull);
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(entries.size());
    for (const auto& e : entries) {
        if (e.offset < data_start) return fail("tensor payload overlaps ACEDEC01 header/TOC: " + e.name);
        spans.emplace_back(e.offset, e.offset + e.bytes);
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i - 1].second > spans[i].first) return fail("overlapping ACEDEC01 tensor payload ranges");
    }
    if (out) *out = std::move(entries);
    if (max_b) *max_b = mx;
    if (err) err->clear();
    return true;
}

// Portable IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even, no __fp16 extension).
inline uint16_t f32_to_f16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u); // Inf
        uint16_t payload = static_cast<uint16_t>(mant >> 13);
        return static_cast<uint16_t>(sign | 0x7E00u | (payload ? payload : 1u)); // quiet NaN
    }
    int32_t unbiased = static_cast<int32_t>(exp) - 127 + 15;
    if (unbiased >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> Inf
    }
    if (unbiased <= 0) {
        if (unbiased < -10) return sign; // underflow -> signed zero
        uint32_t sig = mant | 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - unbiased);
        uint32_t half_mant = sig >> shift;
        uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half_mant & 1u))) half_mant += 1u;
        return static_cast<uint16_t>(sign | half_mant);
    }
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant += 1u;
        if (half_mant == 0x400u) {
            half_mant = 0;
            unbiased += 1;
            if (unbiased >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(unbiased) << 10) | half_mant);
}
