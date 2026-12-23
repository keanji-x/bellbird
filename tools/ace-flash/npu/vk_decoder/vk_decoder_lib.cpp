// In-process Vulkan 1.2 FP16/FP32-acc Audio Decoder shared library for ACE Music Flash.
// Exports pure C-ABI (vk_ace_decoder.h), reads ACEDEC01 from memory, serializes decode calls via mutex.
#include "vk_ace_decoder_ext.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <time.h>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan.h>
#include "vk_caps.h"
#include "vk_kernel_plan.h"
#include "vk_memory_arena.h"
#include "vk_shaders.h"
#include "../../../../plugins/common/perf_bridge.h"

namespace {
constexpr int kFrames128 = static_cast<int>(VK_ACE_DECODER_FRAMES);
constexpr int kTileT128 = 272;
constexpr int kFrames256 = static_cast<int>(VK_ACE_DECODER_FRAMES_256);
constexpr int kTileT256 = 288;
constexpr std::array<int, 2> kStarts128 = {0, 240};
constexpr std::array<int, 2> kKeepsL128 = {0, 16};
constexpr std::array<int, 2> kKeepsR128 = {256, 272};
constexpr std::array<int, 2> kDstRows128 = {0, 256};
constexpr std::array<int, 4> kStarts256 = {0, 256, 512, 736};
constexpr std::array<int, 4> kKeepsL256 = {0, 16, 16, 48};
constexpr std::array<int, 4> kKeepsR256 = {272, 272, 272, 288};
constexpr std::array<int, 4> kDstRows256 = {0, 272, 528, 784};

inline VkDeviceSize align256(VkDeviceSize n) noexcept { return (n + 255ull) & ~255ull; }

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127u - 15u + 1u;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_f16_checked(float v, const char* what) {
    const uint16_t h = f32_to_f16(v);
    if ((h & 0x7C00u) == 0x7C00u) {
        throw std::runtime_error(std::string("FP16 overflow/non-finite in Winograd transform: ") + what);
    }
    return h;
}

inline uint16_t read_u16_le(const uint8_t* src, size_t idx) noexcept {
    uint16_t bits = 0;
    std::memcpy(&bits, src + idx * sizeof(bits), sizeof(bits));
    return bits;
}

void transform_wino_c1_3x3(const uint8_t* src, uint16_t* dst, int ci_dim, int co_dim) {
    const int oc4_dim = co_dim / 4;
    for (int ci = 0; ci < ci_dim; ++ci) {
        for (int oc4 = 0; oc4 < oc4_dim; ++oc4) {
            float g[3][3][4];
            for (int kh = 0; kh < 3; ++kh) {
                for (int kw = 0; kw < 3; ++kw) {
                    const size_t base = (((static_cast<size_t>(kh) * 3 + kw) * ci_dim + ci) * oc4_dim + oc4) * 4;
                    for (int c = 0; c < 4; ++c) g[kh][kw][c] = f16_to_f32(read_u16_le(src, base + static_cast<size_t>(c)));
                }
            }
            float t[4][3][4];
            for (int kw = 0; kw < 3; ++kw) {
                for (int c = 0; c < 4; ++c) {
                    const float g0 = g[0][kw][c], g1 = g[1][kw][c], g2 = g[2][kw][c];
                    t[0][kw][c] = g0;
                    t[1][kw][c] = 0.5f * (g0 + g1 + g2);
                    t[2][kw][c] = 0.5f * (g0 - g1 + g2);
                    t[3][kw][c] = g2;
                }
            }
            for (int ph = 0; ph < 4; ++ph) {
                for (int c = 0; c < 4; ++c) {
                    const float a0 = t[ph][0][c], a1 = t[ph][1][c], a2 = t[ph][2][c];
                    const float u[4] = {a0, 0.5f * (a0 + a1 + a2), 0.5f * (a0 - a1 + a2), a2};
                    for (int pw = 0; pw < 4; ++pw) {
                        const int p = ph * 4 + pw;
                        dst[((static_cast<size_t>(p) * ci_dim + ci) * oc4_dim + oc4) * 4 + c] =
                            f32_to_f16_checked(u[pw], "conv1");
                    }
                }
            }
        }
    }
}

void transform_wino_up_3x2(const uint8_t* src, uint16_t* dst, int ci_dim, int co_dim) {
    const int oc4_dim = co_dim / 4;
    for (int kw = 0; kw < 2; ++kw) {
        for (int ci = 0; ci < ci_dim; ++ci) {
            for (int oc4 = 0; oc4 < oc4_dim; ++oc4) {
                const size_t base0 = (((static_cast<size_t>(0) * 2 + kw) * ci_dim + ci) * oc4_dim + oc4) * 4;
                const size_t base1 = (((static_cast<size_t>(1) * 2 + kw) * ci_dim + ci) * oc4_dim + oc4) * 4;
                const size_t base2 = (((static_cast<size_t>(2) * 2 + kw) * ci_dim + ci) * oc4_dim + oc4) * 4;
                for (int c = 0; c < 4; ++c) {
                    const size_t sc = static_cast<size_t>(c);
                    const float g0 = f16_to_f32(read_u16_le(src, base0 + sc));
                    const float g1 = f16_to_f32(read_u16_le(src, base1 + sc));
                    const float g2 = f16_to_f32(read_u16_le(src, base2 + sc));
                    const float u[4] = {g0, 0.5f * (g0 + g1 + g2), 0.5f * (g0 - g1 + g2), g2};
                    for (int p = 0; p < 4; ++p) {
                        dst[(((static_cast<size_t>(p) * 2 + kw) * ci_dim + ci) * oc4_dim + oc4) * 4 + c] =
                            f32_to_f16_checked(u[p], "upsample");
                    }
                }
            }
        }
    }
}

struct Buf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkDeviceSize size = 0; void* mapped = nullptr; };
struct BufSlice { VkBuffer buf = VK_NULL_HANDLE; VkDeviceSize offset = 0, range = 0; };
struct Pipe { VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VkPipelineLayout pl = VK_NULL_HANDLE; VkPipeline pipe = VK_NULL_HANDLE; };

constexpr uint32_t kQueryPoolSlots = 32u;

using bellbird_perf::PerfClock;
using bellbird_perf::perf_boot_ms;
using bellbird_perf::perf_emit;
using bellbird_perf::perf_enabled;

inline double elapsed_ms(PerfClock::time_point t0) noexcept {
    return bellbird_perf::perf_elapsed_ms(t0);
}

void set_err(char* buf, size_t cap, const char* msg) noexcept {
    if (!buf || cap == 0) return;
    const char* s = msg ? msg : "";
    const size_t n = std::min(cap - 1, std::strlen(s));
    if (n > 0) std::memcpy(buf, s, n);
    buf[n] = '\0';
}
void ck(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string("Vulkan error ") + std::to_string(static_cast<int>(r)) + " at " + what);
}
BufSlice whole(const Buf& b) { return {b.buf, 0, b.size}; }

struct VkCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qf = 0;
    VkPhysicalDeviceMemoryProperties mp{};
    VkDeviceCapSnapshot selected_caps{};
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    float ts_period_ns = 0.0f;
    uint32_t ts_valid_bits = 0u;
    bool ts_ok = false;
    bool query_pool_attempted = false;
    std::vector<Buf> bufs;
    std::vector<VkDeviceMemory> arena_mems;
    std::vector<Pipe> pipes;

    void init(uint64_t req_bytes, uint32_t min_wg_y = kMinWorkGroupCountY) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        VkInstance tmp_inst = VK_NULL_HANDLE; ck(vkCreateInstance(&ici, nullptr, &tmp_inst), "CreateInstance"); inst = tmp_inst;
        uint32_t n = 0; ck(vkEnumeratePhysicalDevices(inst, &n, nullptr), "EnumPDCount");
        if (n == 0) throw std::runtime_error("No Vulkan physical devices found");
        std::vector<VkPhysicalDevice> pds(n); ck(vkEnumeratePhysicalDevices(inst, &n, pds.data()), "EnumPD");

        std::string rejections; bool ok = false;
        for (uint32_t i = 0; i < n; ++i) {
            VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(pds[i], &props);
            uint32_t qn = 0, qfam = 0; bool has_q = false;
            uint32_t q_ts_bits = 0u;
            vkGetPhysicalDeviceQueueFamilyProperties(pds[i], &qn, nullptr);
            std::vector<VkQueueFamilyProperties> qp(qn);
            if (qn) vkGetPhysicalDeviceQueueFamilyProperties(pds[i], &qn, qp.data());
            for (uint32_t j = 0; j < qn; ++j) if (qp[j].queueFlags & VK_QUEUE_COMPUTE_BIT) { has_q = true; qfam = j; q_ts_bits = qp[j].timestampValidBits; break; }
            VkDeviceCapSnapshot snap;
            snap.api_version = props.apiVersion; snap.has_compute_queue = has_q;
            snap.vendor_id = props.vendorID; snap.device_id = props.deviceID;
            snap.max_storage_buffer_range = props.limits.maxStorageBufferRange;
            snap.min_storage_buffer_offset_alignment = props.limits.minStorageBufferOffsetAlignment;
            snap.max_compute_work_group_invocations = props.limits.maxComputeWorkGroupInvocations;
            snap.max_compute_shared_memory_size = props.limits.maxComputeSharedMemorySize;
            for (int d = 0; d < 3; ++d) {
                snap.max_compute_work_group_count[d] = props.limits.maxComputeWorkGroupCount[d];
                snap.max_compute_work_group_size[d] = props.limits.maxComputeWorkGroupSize[d];
            }
            snap.max_descriptor_set_storage_buffers = props.limits.maxDescriptorSetStorageBuffers;
            snap.max_per_stage_descriptor_storage_buffers = props.limits.maxPerStageDescriptorStorageBuffers;
            if (props.apiVersion >= kVkDecoderMinApiVersion) {
                VkPhysicalDevice16BitStorageFeatures f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
                VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; f12.pNext = &f16;
                VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext = &f12;
                vkGetPhysicalDeviceFeatures2(pds[i], &f2);
                snap.shader_float16 = (f12.shaderFloat16 == VK_TRUE);
                snap.storage_buffer_16bit_access = (f16.storageBuffer16BitAccess == VK_TRUE);
                VkPhysicalDeviceSubgroupProperties sg_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
                VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                props2.pNext = &sg_props;
                vkGetPhysicalDeviceProperties2(pds[i], &props2);
                snap.subgroup_size = sg_props.subgroupSize;
            }
            std::string reason;
            if (check_vk_decoder_caps(snap, req_bytes, &reason)) {
                if (snap.max_compute_work_group_count[1] >= min_wg_y) {
                    pd = pds[i]; qf = qfam; selected_caps = snap;
                    ts_valid_bits = q_ts_bits;
                    ts_period_ns = props.limits.timestampPeriod;
                    ts_ok = (ts_valid_bits > 0u && ts_period_ns > 0.0f && std::isfinite(ts_period_ns));
                    ok = true; break;
                }
                reason = "maxComputeWorkGroupCount[1] (" + std::to_string(snap.max_compute_work_group_count[1]) +
                         ") < " + std::to_string(min_wg_y);
            }
            rejections += "\n  - GPU[" + std::to_string(i) + "] " + props.deviceName + ": " + reason;
        }
        if (!ok) throw std::runtime_error("No Vulkan physical device meets ACE decoder requirements:" + rejections);

        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        VkPhysicalDevice16BitStorageFeatures f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES}; f16.storageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; f12.shaderFloat16 = VK_TRUE; f12.pNext = &f16;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.pNext = &f12; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        VkDevice tmp_dev = VK_NULL_HANDLE; ck(vkCreateDevice(pd, &dci, nullptr, &tmp_dev), "CreateDevice"); dev = tmp_dev;
        vkGetDeviceQueue(dev, qf, 0, &queue);
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = qf; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VkCommandPool tmp_cp = VK_NULL_HANDLE; ck(vkCreateCommandPool(dev, &cpci, nullptr, &tmp_cp), "CmdPool"); cmd_pool = tmp_cp;
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT; dpci.maxSets = 2048; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VkDescriptorPool tmp_dp = VK_NULL_HANDLE; ck(vkCreateDescriptorPool(dev, &dpci, nullptr, &tmp_dp), "DescPool"); desc_pool = tmp_dp;
        // VkQueryPool is allocated lazily on the first decode where perf_enabled() is true.
    }

    void ensure_query_pool() noexcept {
        if (query_pool != VK_NULL_HANDLE || query_pool_attempted || !ts_ok || dev == VK_NULL_HANDLE) {
            return;
        }
        query_pool_attempted = true;
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = kQueryPoolSlots;
        VkQueryPool tmp_qp = VK_NULL_HANDLE;
        if (vkCreateQueryPool(dev, &qpci, nullptr, &tmp_qp) == VK_SUCCESS) {
            query_pool = tmp_qp;
        } else {
            ts_ok = false;
        }
    }

    void destroy() noexcept {
        if (dev != VK_NULL_HANDLE) {
            const VkResult wait_res = vkDeviceWaitIdle(dev);
            if (wait_res != VK_SUCCESS && wait_res != VK_ERROR_DEVICE_LOST) {
                // Do not destroy resources that may still be in flight on the GPU.
                return;
            }
            for (const auto& p : pipes) {
                if (p.pipe) vkDestroyPipeline(dev, p.pipe, nullptr);
                if (p.pl) vkDestroyPipelineLayout(dev, p.pl, nullptr);
                if (p.dsl) vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr);
            }
            pipes.clear();
            for (const auto& b : bufs) {
                if (b.mapped) vkUnmapMemory(dev, b.mem);
                if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
                if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
            }
            bufs.clear();
            for (VkDeviceMemory mem : arena_mems) {
                if (mem) vkFreeMemory(dev, mem, nullptr);
            }
            arena_mems.clear();
            if (query_pool) { vkDestroyQueryPool(dev, query_pool, nullptr); query_pool = VK_NULL_HANDLE; }
            query_pool_attempted = false;
            if (desc_pool) { vkDestroyDescriptorPool(dev, desc_pool, nullptr); desc_pool = VK_NULL_HANDLE; }
            if (cmd_pool) { vkDestroyCommandPool(dev, cmd_pool, nullptr); cmd_pool = VK_NULL_HANDLE; }
            vkDestroyDevice(dev, nullptr); dev = VK_NULL_HANDLE;
        }
        if (inst) { vkDestroyInstance(inst, nullptr); inst = VK_NULL_HANDLE; }
    }

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
        throw std::runtime_error("No Vulkan memory type matching flags " + std::to_string(req));
    }

    Buf create_buf(VkDeviceSize size, bool host_vis) {
        bufs.reserve(bufs.size() + 1); // ensure push_back cannot throw after vkCreateBuffer
        Buf b; b.size = size;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bci.size = size; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer tmp_buf = VK_NULL_HANDLE; ck(vkCreateBuffer(dev, &bci, nullptr, &tmp_buf), "CreateBuf"); b.buf = tmp_buf;
        bufs.push_back(b);
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryPropertyFlags req = host_vis ? (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) { mt = i; break; }
        if (mt == UINT32_MAX) mt = find_mem(mr.memoryTypeBits, host_vis ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
        VkDeviceMemory tmp_mem = VK_NULL_HANDLE; ck(vkAllocateMemory(dev, &mai, nullptr, &tmp_mem), "AllocMem"); bufs.back().mem = tmp_mem;
        ck(vkBindBufferMemory(dev, bufs.back().buf, bufs.back().mem, 0), "BindMem");
        if (host_vis) { void* tmp_map = nullptr; ck(vkMapMemory(dev, bufs.back().mem, 0, size, 0, &tmp_map), "MapMem"); bufs.back().mapped = tmp_map; }
        return bufs.back();
    }

    std::vector<Buf> create_aliased_buffers(const std::vector<VkArenaAllocReq>& reqs) {
        if (reqs.empty()) return {};
        bufs.reserve(bufs.size() + reqs.size());
        std::vector<size_t> indices;
        indices.reserve(reqs.size());
        std::vector<VkArenaAllocReq> hw_reqs;
        hw_reqs.reserve(reqs.size());
        uint32_t common_bits = UINT32_MAX;
        for (const auto& req : reqs) {
            Buf b;
            b.size = req.size;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = req.size;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VkBuffer tmp_buf = VK_NULL_HANDLE;
            ck(vkCreateBuffer(dev, &bci, nullptr, &tmp_buf), "CreateAliasedBuf");
            b.buf = tmp_buf;
            const size_t pos = bufs.size();
            bufs.push_back(b); // mem == VK_NULL_HANDLE so destroy() never calls vkFreeMemory on it
            indices.push_back(pos);
            VkMemoryRequirements mr{};
            vkGetBufferMemoryRequirements(dev, b.buf, &mr);
            common_bits &= mr.memoryTypeBits;
            uint64_t hw_align = 0;
            if (!vk_lcm_u64(req.align, mr.alignment, &hw_align)) {
                throw std::runtime_error("Alignment LCM overflow for aliased arena buffer");
            }
            hw_reqs.push_back({req.name, mr.size, hw_align, req.birth, req.death});
        }
        if (common_bits == 0u) {
            throw std::runtime_error("No common Vulkan memory type for aliased arena buffers");
        }
        VkArenaPlan arena_plan;
        std::string err;
        if (!plan_static_arena(hw_reqs, kAcedecAlign, &arena_plan, &err)) {
            throw std::runtime_error("Static Vulkan arena planning failed: " + err);
        }
        const uint32_t mt = find_mem(common_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        arena_mems.reserve(arena_mems.size() + 1);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = arena_plan.total_bytes;
        mai.memoryTypeIndex = mt;
        VkDeviceMemory tmp_mem = VK_NULL_HANDLE;
        ck(vkAllocateMemory(dev, &mai, nullptr, &tmp_mem), "AllocArenaMem");
        arena_mems.push_back(tmp_mem);
        std::vector<Buf> out;
        out.reserve(indices.size());
        for (size_t i = 0; i < indices.size(); ++i) {
            Buf& b = bufs[indices[i]];
            ck(vkBindBufferMemory(dev, b.buf, tmp_mem, arena_plan.slots[i].offset), "BindArenaMem");
            out.push_back(b);
        }
        return out;
    }

    Pipe create_pipe(const uint32_t* spv, size_t spv_bytes, uint32_t n_bind, uint32_t pc_bytes) {
        pipes.reserve(pipes.size() + 1); // ensure push_back cannot throw after vkCreateDescriptorSetLayout
        Pipe p; std::vector<VkDescriptorSetLayoutBinding> binds(n_bind);
        for (uint32_t i = 0; i < n_bind; ++i) binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dslci.bindingCount = n_bind; dslci.pBindings = binds.data();
        VkDescriptorSetLayout tmp_dsl = VK_NULL_HANDLE; ck(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &tmp_dsl), "DSL"); p.dsl = tmp_dsl; pipes.push_back(p);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; plci.setLayoutCount = 1; plci.pSetLayouts = &pipes.back().dsl;
        plci.pushConstantRangeCount = pc_bytes ? 1 : 0; plci.pPushConstantRanges = pc_bytes ? &pcr : nullptr;
        VkPipelineLayout tmp_pl = VK_NULL_HANDLE; ck(vkCreatePipelineLayout(dev, &plci, nullptr, &tmp_pl), "PL"); pipes.back().pl = tmp_pl;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smci.codeSize = spv_bytes; smci.pCode = spv;
        VkShaderModule sm = VK_NULL_HANDLE; ck(vkCreateShaderModule(dev, &smci, nullptr, &sm), "SM");
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpci.layout = pipes.back().pl;
        VkPipeline tmp_pipe = VK_NULL_HANDLE; VkResult pr = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &tmp_pipe);
        vkDestroyShaderModule(dev, sm, nullptr); ck(pr, "Pipe"); pipes.back().pipe = tmp_pipe; return pipes.back();
    }

    void dispatch(VkCommandBuffer cb, const Pipe& p, const std::vector<BufSlice>& slices, const void* pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz, bool emit_barrier = true) {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsai.descriptorPool = desc_pool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &p.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE; ck(vkAllocateDescriptorSets(dev, &dsai, &ds), "AllocDS");
        std::vector<VkDescriptorBufferInfo> dbis(slices.size()); std::vector<VkWriteDescriptorSet> writes(slices.size());
        for (size_t i = 0; i < slices.size(); ++i) {
            dbis[i] = {slices[i].buf, slices[i].offset, slices[i].range};
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, static_cast<uint32_t>(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &ds, 0, nullptr);
        if (pc_bytes) vkCmdPushConstants(cb, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
        vkCmdDispatch(cb, gx, gy, gz);
        if (emit_barrier) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
    }
    ~VkCtx() { destroy(); }
};
} // namespace

struct VkAceDecoderHandle {
    std::mutex mu;
    bool poisoned = false;
    bool supports_256 = false;
    uint64_t blk_seq = 0u;
    VkCtx vk;
    VkKernelPlan plan{};
    std::unordered_map<std::string, BufSlice> W;
    std::array<BufSlice, 8> W_c1_u{}, W_up_u{}, Act_pair{};
    Pipe p_snake_lin{}, p_conv_fp32{}, p_conv_main{}, p_snake{}, p_ps{}, p_out7{}, p_util{};
    Pipe p_wino_c1_in{}, p_wino_c1_gemm{}, p_wino_c1_out{}, p_wino_up_in{}, p_wino_up_gemm{}, p_wino_up_out{};
    Buf b_lat_f32{}, b_lat_f16{}, b_bn_a{}, b_bn_b{}, b_bn_sc{}, b_left{}, b_right{}, b_b2{}, b_ping{}, b_pong{}, b_sc{}, b_spec{};
    Buf b_wino_w{}, b_act{};
    VkDeviceSize wino_c1_out_offset = 0;
    VkDeviceSize max_wino_c1_out_bytes = kAceMaxWinoC1OutBytes;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    void init(const uint8_t* blob, size_t blob_bytes, int32_t mode) {
        uint64_t max_tensor = 0; std::vector<AcedecTocEntry> toc; std::string err;
        if (!parse_toc_memory(blob, blob_bytes, &toc, &max_tensor, &err)) throw std::runtime_error("Weight validation failed: " + err);
        const VkDeviceSize max_wino_pp_256 = ace_ping_pong_bytes(true, kAceWinoScratchBytes256, true);
        const VkDeviceSize max_wino_pp_128 = ace_ping_pong_bytes(true, kDefaultWinoScratchBytes, false);
        try {
            vk.init(std::max<uint64_t>(max_wino_pp_256, max_tensor), kMinWorkGroupCountY256);
            supports_256 = true;
        } catch (...) {
            vk.destroy();
            vk.init(std::max<uint64_t>(max_wino_pp_128, max_tensor), kMinWorkGroupCountY);
            supports_256 = false;
        }
        plan = select_vk_kernel_plan(vk.selected_caps, mode, std::getenv("BELLBIRD_VK_KERNEL_PROFILE"));
        std::string plan_err;
        if (!validate_vk_kernel_plan(plan, vk.selected_caps.max_storage_buffer_range, &plan_err)) {
            plan = make_portable_direct_plan();
        }
        const VkDeviceSize arena_wino_scratch = supports_256
            ? std::max<VkDeviceSize>(kAceWinoScratchBytes256, plan.wino_scratch_bytes)
            : plan.wino_scratch_bytes;
        max_wino_c1_out_bytes = supports_256 ? kAceMaxWinoC1OutBytes256 : kAceMaxWinoC1OutBytes;
        const VkDeviceSize ping_pong_bytes = ace_ping_pong_bytes(plan.uses_winograd(), arena_wino_scratch, supports_256);
        wino_c1_out_offset = plan.uses_winograd() ? vk_align256_u64(arena_wino_scratch) : 0u;
        Buf w_buf = vk.create_buf(static_cast<VkDeviceSize>(blob_bytes), true);
        std::memcpy(w_buf.mapped, blob, blob_bytes);
        for (const auto& e : toc) W[e.name] = {w_buf.buf, e.offset, e.bytes};
        p_snake_lin = vk.create_pipe(kSpv_snake_lin, sizeof(kSpv_snake_lin), 5, 12);
        p_conv_fp32 = vk.create_pipe(kSpv_conv_fp32, sizeof(kSpv_conv_fp32), 5, 36);
        p_conv_main = (mode == VK_ACE_MODE_FP32) ? p_conv_fp32
                    : (mode == VK_ACE_MODE_MIX)  ? vk.create_pipe(kSpv_conv_mix, sizeof(kSpv_conv_mix), 5, 36)
                                                 : vk.create_pipe(kSpv_conv_fp16, sizeof(kSpv_conv_fp16), 5, 36);
        p_snake = vk.create_pipe(kSpv_snake_nhwc, sizeof(kSpv_snake_nhwc), 4, 16);
        p_ps = vk.create_pipe(kSpv_pixel_shuffle, sizeof(kSpv_pixel_shuffle), 4, 40);
        p_out7 = vk.create_pipe(kSpv_out_conv7x7, sizeof(kSpv_out_conv7x7), 4, 24);
        p_util = vk.create_pipe(kSpv_util_misc, sizeof(kSpv_util_misc), 3, 12);
        if (plan.uses_winograd()) {
            p_wino_c1_in = vk.create_pipe(kSpv_wino_c1_in, sizeof(kSpv_wino_c1_in), 2, 24);
            p_wino_c1_gemm = vk.create_pipe(kSpv_wino_c1_gemm, sizeof(kSpv_wino_c1_gemm), 3, 16);
            p_wino_c1_out = vk.create_pipe(kSpv_wino_c1_out_spad, sizeof(kSpv_wino_c1_out_spad), 4, 32);
            p_wino_up_in = vk.create_pipe(kSpv_wino_up_in, sizeof(kSpv_wino_up_in), 2, 24);
            p_wino_up_gemm = vk.create_pipe(kSpv_wino_up_gemm, sizeof(kSpv_wino_up_gemm), 3, 20);
            p_wino_up_out = vk.create_pipe(kSpv_wino_up_out_ps, sizeof(kSpv_wino_up_out_ps), 4, 32);
            // Compute exact 256B-aligned sizes for Winograd transformed weights and packed snake params per plan.
            VkDeviceSize wino_w_bytes = 0, act_bytes = 0;
            std::array<VkDeviceSize, 8> c1_off{}, up_off{}, c1_sz{}, up_sz{}, act_off{}, act_sz{};
            for (int i = 0; i < 8; ++i) {
                if (!plan.block_uses_winograd(i)) continue;
                const auto& b = kAcedecBlocks[i];
                const VkDeviceSize c_up = b.c_out * b.st * b.sf;
                c1_off[i] = wino_w_bytes;
                c1_sz[i] = 16ull * b.c_in * b.c_out * 2ull;
                wino_w_bytes += align256(c1_sz[i]);
                up_off[i] = wino_w_bytes;
                up_sz[i] = 4ull * (2ull * b.c_out) * c_up * 2ull;
                wino_w_bytes += align256(up_sz[i]);
                act_off[i] = act_bytes;
                act_sz[i] = 2ull * b.f_in * 4ull;
                act_bytes += align256(act_sz[i]);
            }
            b_wino_w = vk.create_buf(wino_w_bytes, true);
            b_act = vk.create_buf(act_bytes, true);
            auto* w_base = static_cast<const uint8_t*>(blob);
            auto* uw_dst = static_cast<uint8_t*>(b_wino_w.mapped);
            auto* act_dst = static_cast<uint8_t*>(b_act.mapped);
            for (int i = 0; i < 8; ++i) {
                if (!plan.block_uses_winograd(i)) continue;
                const auto& b = kAcedecBlocks[i];
                const std::string p = "block." + std::to_string(i);
                const int c_up = static_cast<int>(b.c_out * b.st * b.sf);
                transform_wino_c1_3x3(
                    w_base + W.at(p + ".conv1.weight").offset,
                    reinterpret_cast<uint16_t*>(uw_dst + c1_off[i]),
                    static_cast<int>(b.c_in), static_cast<int>(b.c_out));
                transform_wino_up_3x2(
                    w_base + W.at(p + ".upsample.weight").offset,
                    reinterpret_cast<uint16_t*>(uw_dst + up_off[i]),
                    static_cast<int>(b.c_out), c_up);
                W_c1_u[i] = {b_wino_w.buf, c1_off[i], c1_sz[i]};
                W_up_u[i] = {b_wino_w.buf, up_off[i], up_sz[i]};
                const size_t half_act = static_cast<size_t>(b.f_in * 4ull);
                std::memcpy(act_dst + act_off[i], w_base + W.at(p + ".alpha").offset, half_act);
                std::memcpy(act_dst + act_off[i] + half_act, w_base + W.at(p + ".inverse_beta").offset, half_act);
                Act_pair[i] = {b_act.buf, act_off[i], act_sz[i]};
            }
        }
        const int max_frames = supports_256 ? kFrames256 : kFrames128;
        const VkDeviceSize max_spec_bytes =
            2ull * 2ull * static_cast<VkDeviceSize>(max_frames * 4) * 2048ull * 4ull;
        b_lat_f32 = vk.create_buf(static_cast<VkDeviceSize>(max_frames) * 128ull * 4ull, true);
        b_lat_f16 = vk.create_buf(static_cast<VkDeviceSize>(max_frames) * 128ull * 2ull, true);
        std::memset(b_lat_f32.mapped, 0, static_cast<size_t>(b_lat_f32.size));
        std::memset(b_lat_f16.mapped, 0, static_cast<size_t>(b_lat_f16.size));
        const auto arena_reqs = make_ace_decoder_arena_reqs(ping_pong_bytes, supports_256);
        const auto arena_bufs = vk.create_aliased_buffers(arena_reqs);
        b_left  = arena_bufs[0];
        b_right = arena_bufs[1];
        b_b2    = arena_bufs[2];
        b_bn_a  = arena_bufs[3];
        b_bn_sc = arena_bufs[4];
        b_bn_b  = arena_bufs[5];
        b_sc    = arena_bufs[6];
        b_ping  = arena_bufs[7];
        b_pong  = arena_bufs[8];
        b_spec = vk.create_buf(max_spec_bytes, true);
        std::memset(b_spec.mapped, 0, static_cast<size_t>(b_spec.size));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = vk.cmd_pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        ck(vkAllocateCommandBuffers(vk.dev, &cbai, &cb), "AllocCB");
        if (perf_enabled()) {
            const double safe_period = (std::isfinite(vk.ts_period_ns) && vk.ts_period_ns >= 0.0f)
                ? static_cast<double>(vk.ts_period_ns)
                : 0.0;
            char buf[256];
            const int n = std::snprintf(
                buf, sizeof(buf),
                "ev=vk_open t_ms=%llu mode=%d ts_ok=%d ts_period_ns=%.2f",
                static_cast<unsigned long long>(perf_boot_ms()),
                static_cast<int>(mode),
                vk.ts_ok ? 1 : 0,
                safe_period);
            if (n > 0 && static_cast<size_t>(n) < sizeof(buf)) {
                perf_emit(buf);
            }
        }
    }

    void run_conv(const Pipe& p_c, BufSlice x, BufSlice w, BufSlice bias, BufSlice res, BufSlice y,
                  int W_stride, int CI, int H_out, int W_out, int OC, int KH, int KW, int flags) {
        int W_blocks = (W_out + 3) / 4;
        int pc[9] = {W_stride, CI / 4, H_out, W_out, W_blocks, OC / 4, KH, KW, flags};
        const bool is_16x4 = (p_c.pipe == p_conv_fp32.pipe);
        const uint32_t gx = is_16x4 ? static_cast<uint32_t>((OC + 127) / 128) : static_cast<uint32_t>((OC + 63) / 64);
        const uint32_t gy = is_16x4 ? static_cast<uint32_t>((H_out * W_blocks + 3) / 4) : static_cast<uint32_t>((H_out * W_blocks + 15) / 16);
        vk.dispatch(cb, p_c, {x, w, bias, res, y}, pc, sizeof(pc), gx, gy, 1);
    }
    void run_snake_pad(BufSlice x, BufSlice a, BufSlice ib, BufSlice y, int H, int W_dim, int C, int W_stride) {
        int pc[4] = {H, W_dim, C / 4, W_stride};
        vk.dispatch(cb, p_snake, {x, a, ib, y}, pc, sizeof(pc), static_cast<uint32_t>((C / 4 + 31) / 32), static_cast<uint32_t>(((H + 2) * W_stride + 7) / 8), 1);
    }
    // Conflict-free two-slot ping-pong protocol:
    // - x_in may alias scratch_a, MUST NOT overlap scratch_b
    // - x_out may alias scratch_b, MUST NOT overlap scratch_a
    void run_block(int idx, const Pipe& p_c, BufSlice x_in, BufSlice scratch_a, BufSlice scratch_b, BufSlice x_out, int H, int W_dim) {
        const auto& b = kAcedecBlocks[idx]; const std::string p = "block." + std::to_string(idx); const int W_pad = W_dim + 6;
        const int ci = static_cast<int>(b.c_in), co = static_cast<int>(b.c_out), st = static_cast<int>(b.st), sf = static_cast<int>(b.sf);
        const int ukh = static_cast<int>(b.up_kh), ukw = static_cast<int>(b.up_kw);
        run_conv(p_c, x_in, W.at(p + ".shortcut.weight"), W.at(p + ".bias"), whole(b_sc), whole(b_sc), W_dim, ci, H, W_dim, co, 1, 1, 0);
        run_snake_pad(x_in, W.at(p + ".alpha"), W.at(p + ".inverse_beta"), scratch_b, H, W_dim, ci, W_pad);
        run_conv(p_c, scratch_b, W.at(p + ".conv1.weight"), W.at(p + ".conv1.bias"), whole(b_sc), scratch_a, W_pad, ci, H, W_dim, co, 3, 3, 1);
        run_snake_pad(scratch_a, W.at(p + ".alpha"), W.at(p + ".inverse_beta"), scratch_b, H, W_dim, co, W_pad);
        const int H_up = H + 2 - ukh + 1, W_up = W_dim + 2 - ukw + 1, C_up = co * st * sf;
        run_conv(p_c, scratch_b, W.at(p + ".upsample.weight"), W.at(p + ".bias"), whole(b_sc), scratch_a, W_pad, co, H_up, W_up, C_up, ukh, ukw, 0);
        const int H_out = H * st, W_out = W_dim * sf;
        int pc[10] = {H_up, W_up, C_up, H, W_dim, H_out, W_out, co, st, sf};
        vk.dispatch(cb, p_ps, {scratch_a, whole(b_sc), W.at(p + ".bias"), x_out}, pc, sizeof(pc), static_cast<uint32_t>((co / 4 + 15) / 16), static_cast<uint32_t>(H_out), static_cast<uint32_t>((W_up + 7) / 8));
    }
    // Conflict-free Winograd two-slot protocol:
    // - x_in may alias scratch_a, MUST NOT overlap scratch_b
    // - x_out may alias scratch_b, MUST NOT overlap scratch_a
    // - scratch_a[0..wino_off) holds v_sl/m_sl; scratch_a[wino_off..wino_off+kMaxWinoC1OutBytes) holds c1_out (strictly disjoint)
    void run_block_wino(int idx, BufSlice x_in, BufSlice scratch_a, BufSlice scratch_b, BufSlice x_out, int H, int W_dim) {
        const auto& bp = plan.blocks[static_cast<size_t>(idx)];
        const auto& b = kAcedecBlocks[idx];
        const std::string p = "block." + std::to_string(idx);
        const int ci = static_cast<int>(b.c_in), co = static_cast<int>(b.c_out);
        const int sf = static_cast<int>(b.sf), W_pad = W_dim + 6;
        const int c_up = co * static_cast<int>(b.st) * sf;
        const int ci4 = ci / 4, co4 = co / 4, cup4 = c_up / 4;
        const int H_pairs = H / 2, W_pairs = W_dim / 2;
        const int W_up = W_dim + 1, V_w = W_up + 1, W_out = W_dim * sf;
        const BufSlice c1_out = {scratch_a.buf, wino_c1_out_offset, max_wino_c1_out_bytes};

        // 1. Fast 1x1 shortcut GEMM (batch=1): x_in -> b_sc
        {
            const int M_sc = H * W_dim;
            int pc_sc[4] = {M_sc, co4, ci4, 0};
            vk.dispatch(cb, p_wino_c1_gemm, {x_in, W.at(p + ".shortcut.weight"), whole(b_sc)}, pc_sc, sizeof(pc_sc),
                        static_cast<uint32_t>((co4 / 2 + 15) / 16), static_cast<uint32_t>(((M_sc + 3) / 4 + 3) / 4), 1u);
        }
        // 2. First snake + zero-pad: x_in -> scratch_b (x_in is dead after this barrier)
        run_snake_pad(x_in, W.at(p + ".alpha"), W.at(p + ".inverse_beta"), scratch_b, H, W_dim, ci, W_pad);
        // 3. Winograd F(2x2, 3x3) conv1 + fused bias + snake + zero-pad: scratch_b -> c1_out (in scratch_a)
        const int c1_sh = bp.c1_strip_h;
        for (int th0 = 0; th0 < H_pairs; th0 += c1_sh) {
            const int sh = std::min(c1_sh, H_pairs - th0);
            const int T_strip = sh * W_pairs;
            const VkDeviceSize v_bytes = 16ull * static_cast<VkDeviceSize>(T_strip) * ci * 2ull;
            const VkDeviceSize m_off = align256(v_bytes);
            const VkDeviceSize m_bytes = 16ull * static_cast<VkDeviceSize>(T_strip) * co * 2ull;
            BufSlice v_sl = {scratch_a.buf, 0, v_bytes};
            BufSlice m_sl = {scratch_a.buf, m_off, m_bytes};
            int pc_in[6] = {W_pad, ci4, W_pairs, th0, sh, T_strip};
            vk.dispatch(cb, p_wino_c1_in, {scratch_b, v_sl}, pc_in, sizeof(pc_in),
                        static_cast<uint32_t>((ci4 + 15) / 16), static_cast<uint32_t>((T_strip + 7) / 8), 1u);
            // Loop p=0..15 with gz=1 so each U[p] (64-512 KB) stays L2-resident;
            // emit trailing barrier only after p=15 when plan.single_trailing_wino_barrier is enabled.
            for (int pi = 0; pi < 16; ++pi) {
                const bool emit_bar = !plan.single_trailing_wino_barrier || (pi == 15);
                int pc_gm[4] = {T_strip, co4, ci4, pi};
                vk.dispatch(cb, p_wino_c1_gemm, {v_sl, W_c1_u[idx], m_sl}, pc_gm, sizeof(pc_gm),
                            static_cast<uint32_t>((co4 / 2 + 15) / 16), static_cast<uint32_t>(((T_strip + 3) / 4 + 3) / 4), 1u, emit_bar);
            }
            int pc_out[8] = {H, W_dim, W_pad, co4, W_pairs, th0, sh, T_strip};
            vk.dispatch(cb, p_wino_c1_out, {m_sl, W.at(p + ".conv1.bias"), Act_pair[idx], c1_out}, pc_out, sizeof(pc_out),
                        static_cast<uint32_t>((co4 + 15) / 16), static_cast<uint32_t>((T_strip + 7) / 8), 1u);
        }
        // 4. 1D Winograd F(2, 3) upsample + fused vectorized pixel_shuffle: c1_out + b_sc -> x_out (unpadded)
        const int up_sh = bp.up_strip_h;
        for (int th0 = 0; th0 < H_pairs; th0 += up_sh) {
            const int sh = std::min(up_sh, H_pairs - th0);
            const int T_v = sh * V_w;
            const int M_up = sh * W_up;
            const VkDeviceSize v_bytes = 4ull * static_cast<VkDeviceSize>(T_v) * co * 2ull;
            const VkDeviceSize m_off = align256(v_bytes);
            const VkDeviceSize m_bytes = 4ull * static_cast<VkDeviceSize>(M_up) * c_up * 2ull;
            BufSlice v_sl = {scratch_a.buf, 0, v_bytes};
            BufSlice m_sl = {scratch_a.buf, m_off, m_bytes};
            int pc_in[6] = {W_pad, co4, V_w, th0, sh, T_v};
            vk.dispatch(cb, p_wino_up_in, {c1_out, v_sl}, pc_in, sizeof(pc_in),
                        static_cast<uint32_t>((co4 + 15) / 16), static_cast<uint32_t>((T_v + 7) / 8), 1u);
            for (int pi = 0; pi < 4; ++pi) {
                const bool emit_bar = !plan.single_trailing_wino_barrier || (pi == 3);
                int pc_gm[5] = {sh, W_up, cup4, co4, pi};
                vk.dispatch(cb, p_wino_up_gemm, {v_sl, W_up_u[idx], m_sl}, pc_gm, sizeof(pc_gm),
                            static_cast<uint32_t>((cup4 / 2 + 15) / 16), static_cast<uint32_t>(((M_up + 3) / 4 + 3) / 4), 1u, emit_bar);
            }
            int pc_out[8] = {sh, W_up, cup4, W_dim, W_out, co4, th0, sf};
            vk.dispatch(cb, p_wino_up_out, {m_sl, whole(b_sc), W.at(p + ".bias"), x_out}, pc_out, sizeof(pc_out),
                        static_cast<uint32_t>((co4 + 15) / 16), static_cast<uint32_t>(sh), static_cast<uint32_t>((W_up + 7) / 8));
        }
    }
    void flush_cb() {
        ck(vkEndCommandBuffer(cb), "EndCB");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        ck(vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE), "Submit"); ck(vkQueueWaitIdle(vk.queue), "WaitIdle");
        ck(vkResetDescriptorPool(vk.dev, vk.desc_pool, 0), "ResetDP"); ck(vkResetCommandBuffer(cb, 0), "ResetCB");
    }

    void recover_after_failure() noexcept {
        if (vk.dev == VK_NULL_HANDLE || vk.queue == VK_NULL_HANDLE || cb == VK_NULL_HANDLE) { poisoned = true; return; }
        if (vkQueueWaitIdle(vk.queue) != VK_SUCCESS) { poisoned = true; return; }
        const VkResult r_dp = vkResetDescriptorPool(vk.dev, vk.desc_pool, 0);
        const VkResult r_cb = vkResetCommandBuffer(cb, 0);
        if (r_dp != VK_SUCCESS || r_cb != VK_SUCCESS) poisoned = true;
    }

    void decode_impl(
        int frames,
        int tile_t,
        const int* starts,
        const int* keeps_l,
        const int* keeps_r,
        const int* dst_rows,
        size_t n_tiles,
        const float* latents,
        float* spectrum_out
    ) {
        const bool prof = perf_enabled();
        if (prof) vk.ensure_query_pool();
        const bool use_ts = prof && vk.ts_ok && (vk.query_pool != VK_NULL_HANDLE);
        const uint64_t seq = prof ? (++blk_seq) : 0u;
        const auto t_wall = prof ? PerfClock::now() : PerfClock::time_point{};
        double rec_ms = 0.0, gpu_wait_ms = 0.0, bn_ms = 0.0, out7_ms = 0.0;
        std::array<double, 8> blk_ms{};
        std::array<uint64_t, kQueryPoolSlots> ts_vals{};
        auto ts_reset = [&](uint32_t count) {
            if (use_ts) vkCmdResetQueryPool(cb, vk.query_pool, 0u, count);
        };
        auto ts_write = [&](uint32_t slot, VkPipelineStageFlagBits stage) {
            if (use_ts) vkCmdWriteTimestamp(cb, stage, vk.query_pool, slot);
        };
        auto ts_read = [&](uint32_t count) -> bool {
            if (!use_ts) return false;
            return vkGetQueryPoolResults(
                       vk.dev, vk.query_pool, 0u, count,
                       static_cast<size_t>(count) * sizeof(uint64_t),
                       ts_vals.data(), sizeof(uint64_t),
                       VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;
        };
        auto ts_delta_ms = [&](uint32_t a, uint32_t b) -> double {
            const uint64_t mask = (vk.ts_valid_bits >= 64u)
                ? ~0ull
                : ((1ull << vk.ts_valid_bits) - 1ull);
            const uint64_t diff = (ts_vals[b] - ts_vals[a]) & mask;
            const double ms = static_cast<double>(diff) * static_cast<double>(vk.ts_period_ns) * 1e-6;
            return (std::isfinite(ms) && ms >= 0.0) ? ms : 0.0;
        };

        const int full_t = frames * 4;
        const size_t lat_floats = static_cast<size_t>(frames) * 128u;
        const VkDeviceSize side_spec_bytes = 2ull * static_cast<VkDeviceSize>(full_t) * 2048ull * 4ull;
        const auto t_lat = prof ? PerfClock::now() : PerfClock::time_point{};
        std::memcpy(b_lat_f32.mapped, latents, lat_floats * sizeof(float));
        uint16_t* lf16 = reinterpret_cast<uint16_t*>(b_lat_f16.mapped);
        for (size_t i = 0; i < lat_floats; ++i) lf16[i] = f32_to_f16(latents[i]);
        const double lat_ms = prof ? elapsed_ms(t_lat) : 0.0;
        const VkDeviceSize row_b2_bytes = 32ull * 512ull * 2ull;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        auto tr = prof ? PerfClock::now() : PerfClock::time_point{};
        ck(vkBeginCommandBuffer(cb, &bi), "BeginPre");
        ts_reset(4u);
        ts_write(0u, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        run_conv(p_conv_fp32, whole(b_lat_f16), W.at("bottleneck.shortcut.weight"), W.at("bottleneck.shortcut.bias"), whole(b_bn_sc), whole(b_bn_sc), frames, 128, 1, frames, 8192, 1, 1, 1);
        int pc_sn0[3] = {frames, 128, 0}, pc_sn1[3] = {frames, 8192, 1}, pc_u0[3] = {frames, 0, 0}, pc_u1[3] = {frames * 8, 0, 1};
        vk.dispatch(cb, p_snake_lin, {whole(b_lat_f32), whole(b_lat_f16), W.at("bottleneck.act.alpha"), W.at("bottleneck.act.inverse_beta"), whole(b_bn_a)}, pc_sn0, sizeof(pc_sn0), 2, static_cast<uint32_t>((frames + 3) / 4), 1);
        run_conv(p_conv_fp32, whole(b_bn_a), W.at("bottleneck.conv1.weight"), W.at("bottleneck.conv1.bias"), whole(b_bn_sc), whole(b_bn_b), frames, 128, 1, frames, 8192, 1, 1, 1);
        vk.dispatch(cb, p_snake_lin, {whole(b_lat_f32), whole(b_bn_b), W.at("bottleneck.act2.alpha"), W.at("bottleneck.act2.inverse_beta"), whole(b_bn_a)}, pc_sn1, sizeof(pc_sn1), 128, static_cast<uint32_t>((frames + 3) / 4), 1);
        run_conv(p_conv_fp32, whole(b_bn_a), W.at("bottleneck.conv2.weight"), W.at("bottleneck.conv2.bias"), whole(b_bn_sc), whole(b_bn_b), frames, 8192, 1, frames, 8192, 1, 1, 3);
        vk.dispatch(cb, p_util, {whole(b_bn_b), whole(b_ping), whole(b_ping)}, pc_u0, sizeof(pc_u0), 16, static_cast<uint32_t>((frames * 8 + 3) / 4), 1);
        ts_write(1u, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        ts_write(2u, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        run_block(0, p_conv_fp32, whole(b_ping), whole(b_ping), whole(b_pong), whole(b_pong), frames, 8);
        vk.dispatch(cb, p_util, {whole(b_pong), whole(b_left), whole(b_right)}, pc_u1, sizeof(pc_u1), 16, static_cast<uint32_t>((frames * 8 + 3) / 4), 1);
        ts_write(3u, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        if (prof) rec_ms += elapsed_ms(tr);
        auto tg = prof ? PerfClock::now() : PerfClock::time_point{};
        flush_cb();
        if (prof) gpu_wait_ms += elapsed_ms(tg);
        if (ts_read(4u)) {
            bn_ms = ts_delta_ms(0u, 1u);
            blk_ms[0] = ts_delta_ms(2u, 3u);
        }
        for (int side = 0; side < 2; ++side) {
            tr = prof ? PerfClock::now() : PerfClock::time_point{};
            ck(vkBeginCommandBuffer(cb, &bi), "BeginB12");
            ts_reset(16u);
            ts_write(0u, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
            run_block(1, p_conv_fp32, (side == 0) ? whole(b_left) : whole(b_right), whole(b_ping), whole(b_pong), whole(b_pong), frames, 8);
            ts_write(1u, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            ts_write(2u, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            run_block(2, p_conv_fp32, whole(b_pong), whole(b_pong), whole(b_ping), whole(b_b2), frames * 2, 16);
            ts_write(3u, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            BufSlice side_spec = {b_spec.buf, static_cast<VkDeviceSize>(side) * side_spec_bytes, side_spec_bytes};
            for (size_t ti = 0; ti < n_tiles; ++ti) {
                uint32_t base = 4u;
                if (ti > 0) {
                    tr = prof ? PerfClock::now() : PerfClock::time_point{};
                    ck(vkBeginCommandBuffer(cb, &bi), "BeginTile");
                    ts_reset(12u);
                    base = 0u;
                }
                BufSlice b2_slice = {b_b2.buf, static_cast<VkDeviceSize>(starts[ti]) * row_b2_bytes, static_cast<VkDeviceSize>(tile_t) * row_b2_bytes};
                BufSlice cur = b2_slice;
                bool cur_is_pong = false;
                ts_write(base + 0u, (ti > 0) ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                if (plan.block_uses_winograd(3)) {
                    run_block_wino(3, cur, whole(b_ping), whole(b_pong), whole(b_pong), tile_t, static_cast<int>(kAcedecBlocks[3].f_in));
                } else {
                    run_block(3, p_conv_main, cur, whole(b_ping), whole(b_pong), whole(b_pong), tile_t, static_cast<int>(kAcedecBlocks[3].f_in));
                }
                ts_write(base + 1u, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                cur = whole(b_pong);
                cur_is_pong = true;
                for (int idx = 4; idx <= 7; ++idx) {
                    const uint32_t slot = base + static_cast<uint32_t>((idx - 3) * 2);
                    const int w_dim = static_cast<int>(kAcedecBlocks[idx].f_in);
                    const BufSlice scratch_a = cur_is_pong ? whole(b_pong) : whole(b_ping);
                    const BufSlice scratch_b = cur_is_pong ? whole(b_ping) : whole(b_pong);
                    ts_write(slot, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    if (plan.block_uses_winograd(idx)) {
                        run_block_wino(idx, cur, scratch_a, scratch_b, scratch_b, tile_t, w_dim);
                    } else {
                        run_block(idx, p_conv_main, cur, scratch_a, scratch_b, scratch_b, tile_t, w_dim);
                    }
                    ts_write(slot + 1u, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    cur = scratch_b;
                    cur_is_pong = !cur_is_pong;
                }
                int pc7[6] = {tile_t, 2048, keeps_l[ti], keeps_r[ti], dst_rows[ti], full_t};
                ts_write(base + 10u, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                vk.dispatch(cb, p_out7, {cur, W.at("output.weight"), W.at("output.bias"), side_spec}, pc7, sizeof(pc7), 128u, static_cast<uint32_t>((keeps_r[ti] - keeps_l[ti] + 7) / 8), 1);
                ts_write(base + 11u, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                if (side == 1 && ti + 1 == n_tiles) {
                    VkMemoryBarrier hm{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; hm.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; hm.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hm, 0, nullptr, 0, nullptr);
                }
                if (prof) rec_ms += elapsed_ms(tr);
                tg = prof ? PerfClock::now() : PerfClock::time_point{};
                flush_cb();
                if (prof) gpu_wait_ms += elapsed_ms(tg);
                const uint32_t read_cnt = (ti == 0) ? 16u : 12u;
                if (ts_read(read_cnt)) {
                    if (ti == 0) {
                        blk_ms[1] += ts_delta_ms(0u, 1u);
                        blk_ms[2] += ts_delta_ms(2u, 3u);
                    }
                    blk_ms[3] += ts_delta_ms(base + 0u, base + 1u);
                    blk_ms[4] += ts_delta_ms(base + 2u, base + 3u);
                    blk_ms[5] += ts_delta_ms(base + 4u, base + 5u);
                    blk_ms[6] += ts_delta_ms(base + 6u, base + 7u);
                    blk_ms[7] += ts_delta_ms(base + 8u, base + 9u);
                    out7_ms += ts_delta_ms(base + 10u, base + 11u);
                }
            }
        }
        const auto tm = prof ? PerfClock::now() : PerfClock::time_point{};
        std::memcpy(spectrum_out, b_spec.mapped, static_cast<size_t>(2ull * side_spec_bytes));
        if (prof) {
            const double memcpy_ms = elapsed_ms(tm);
            const double wall_ms = elapsed_ms(t_wall);
            char buf[512];
            const int n = std::snprintf(
                buf, sizeof(buf),
                "ev=vk_blk t_ms=%llu blk=%llu wall_ms=%.2f lat_ms=%.2f rec_ms=%.2f gpu_wait_ms=%.2f memcpy_ms=%.2f bn_ms=%.2f b0_ms=%.2f b1_ms=%.2f b2_ms=%.2f b3_ms=%.2f b4_ms=%.2f b5_ms=%.2f b6_ms=%.2f b7_ms=%.2f out7_ms=%.2f",
                static_cast<unsigned long long>(perf_boot_ms()),
                static_cast<unsigned long long>(seq),
                wall_ms, lat_ms, rec_ms, gpu_wait_ms, memcpy_ms,
                bn_ms, blk_ms[0], blk_ms[1], blk_ms[2], blk_ms[3],
                blk_ms[4], blk_ms[5], blk_ms[6], blk_ms[7], out7_ms);
            if (n > 0 && static_cast<size_t>(n) < sizeof(buf)) {
                perf_emit(buf);
            }
        }
    }

    void decode_128(const float* latents, float* spectrum_out) {
        decode_impl(kFrames128, kTileT128, kStarts128.data(), kKeepsL128.data(), kKeepsR128.data(), kDstRows128.data(), kStarts128.size(), latents, spectrum_out);
    }

    void decode_256(const float* latents, float* spectrum_out) {
        decode_impl(kFrames256, kTileT256, kStarts256.data(), kKeepsL256.data(), kKeepsR256.data(), kDstRows256.data(), kStarts256.size(), latents, spectrum_out);
    }
};

static int32_t decode_entry(
    VkAceDecoderHandle* handle,
    const float* latents,
    size_t latent_floats,
    float* spectrum_out,
    size_t spectrum_floats,
    bool is_256,
    char* err_buf,
    size_t err_cap
) {
    const size_t exp_lat = is_256 ? VK_ACE_DECODER_LATENT_FLOATS_256 : VK_ACE_DECODER_LATENT_FLOATS;
    const size_t exp_spec = is_256 ? VK_ACE_DECODER_SPEC_FLOATS_256 : VK_ACE_DECODER_SPEC_FLOATS;
    try {
        if (!handle || !latents || !spectrum_out) {
            set_err(err_buf, err_cap, is_256 ? "null argument passed to vk_ace_decoder_decode_256" : "null argument passed to vk_ace_decoder_decode_128");
            return VK_ACE_ERR_INVALID;
        }
        if (latent_floats != exp_lat) {
            set_err(err_buf, err_cap, is_256 ? "latent_floats must equal 32768 (256x128)" : "latent_floats must equal 16384 (128x128)");
            return VK_ACE_ERR_INVALID;
        }
        if (spectrum_floats != exp_spec) {
            set_err(err_buf, err_cap, is_256 ? "spectrum_floats must equal 8388608 (2x2x1024x2048)" : "spectrum_floats must equal 4194304 (2x2x512x2048)");
            return VK_ACE_ERR_INVALID;
        }
        for (size_t i = 0; i < latent_floats; ++i) {
            if (!std::isfinite(latents[i])) {
                set_err(err_buf, err_cap, "non-finite value in latents input");
                return VK_ACE_ERR_INVALID;
            }
        }
        std::lock_guard<std::mutex> lock(handle->mu);
        if (handle->poisoned) {
            set_err(err_buf, err_cap, "decoder handle is poisoned after prior Vulkan failure");
            return VK_ACE_ERR_RUNTIME;
        }
        if (is_256 && !handle->supports_256) {
            set_err(err_buf, err_cap, "device does not meet 256-frame Vulkan decoder requirements");
            return VK_ACE_ERR_UNSUP;
        }
        try {
            if (is_256) {
                handle->decode_256(latents, spectrum_out);
            } else {
                handle->decode_128(latents, spectrum_out);
            }
        } catch (...) {
            handle->recover_after_failure();
            throw;
        }
        set_err(err_buf, err_cap, "");
        return VK_ACE_OK;
    } catch (const std::exception& e) {
        set_err(err_buf, err_cap, e.what());
        return VK_ACE_ERR_RUNTIME;
    } catch (...) {
        set_err(err_buf, err_cap,
                is_256 ? "unknown exception in vk_ace_decoder_decode_256"
                       : "unknown exception in vk_ace_decoder_decode_128");
        return VK_ACE_ERR_RUNTIME;
    }
}

extern "C" uint32_t vk_ace_decoder_abi_version(void) { return VK_ACE_DECODER_ABI_VERSION; }

extern "C" VkAceDecoderHandle* vk_ace_decoder_open_memory(const uint8_t* blob, size_t blob_bytes, int32_t mode, char* err_buf, size_t err_cap) {
    try {
        if (!blob || blob_bytes == 0) { set_err(err_buf, err_cap, "blob pointer is null or empty"); return nullptr; }
        if (mode < VK_ACE_MODE_FP32 || mode > VK_ACE_MODE_FP16) { set_err(err_buf, err_cap, "invalid decoder mode"); return nullptr; }
        auto* handle = new VkAceDecoderHandle();
        try { handle->init(blob, blob_bytes, mode); } catch (...) { delete handle; throw; }
        set_err(err_buf, err_cap, ""); return handle;
    } catch (const std::exception& e) { set_err(err_buf, err_cap, e.what()); return nullptr; }
    catch (...) { set_err(err_buf, err_cap, "unknown exception in vk_ace_decoder_open_memory"); return nullptr; }
}

extern "C" int32_t vk_ace_decoder_decode_128(VkAceDecoderHandle* handle, const float* latents, size_t latent_floats, float* spectrum_out, size_t spectrum_floats, char* err_buf, size_t err_cap) {
    return decode_entry(handle, latents, latent_floats, spectrum_out, spectrum_floats, false, err_buf, err_cap);
}

extern "C" int32_t vk_ace_decoder_decode_256(VkAceDecoderHandle* handle, const float* latents, size_t latent_floats, float* spectrum_out, size_t spectrum_floats, char* err_buf, size_t err_cap) {
    return decode_entry(handle, latents, latent_floats, spectrum_out, spectrum_floats, true, err_buf, err_cap);
}

extern "C" void vk_ace_decoder_close(VkAceDecoderHandle* handle) {
    try { delete handle; } catch (...) {}
}
