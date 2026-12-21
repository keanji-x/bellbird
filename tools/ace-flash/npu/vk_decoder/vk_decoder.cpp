// Standalone Vulkan 1.2 FP16/FP32-acc Audio Decoder for ACE Music Flash.
// - Enumerates all physical GPUs and validates Vulkan 1.2 capabilities via vk_caps.h
// - Validates exact count/names/byte sizes of all 68 ACEDEC01 tensors before GPU use
// - Untiled bottleneck + block.0..2, 2-tile exact TILE_T=272/HALO_T=16 for block.3..7 + out7x7
// - Per-tile vkQueueSubmit + final SHADER_WRITE->HOST_READ barrier + RAII cleanup
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <time.h>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan.h>

#include "vk_caps.h"
#include "vk_shaders.h"

static constexpr uint32_t kMaxNameLen = 256;
static constexpr int kFrames = 128, kFullT = kFrames * 4, kTileT = 272;
static constexpr VkDeviceSize kPeakBytes = 148ull << 20, kScBytes = 74ull << 20;
static constexpr VkDeviceSize kB2Bytes = static_cast<VkDeviceSize>(kFullT) * 32ull * 512ull * 2ull;
static constexpr VkDeviceSize kSideSpecBytes = 2ull * static_cast<VkDeviceSize>(kFullT) * 2048ull * 4ull;

struct TocEntry { std::string name; uint64_t offset = 0, bytes = 0; };
struct Buf { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkDeviceSize size = 0; void* mapped = nullptr; };
struct BufSlice { VkBuffer buf = VK_NULL_HANDLE; VkDeviceSize offset = 0, range = 0; };
struct Pipe { VkDescriptorSetLayout dsl = VK_NULL_HANDLE; VkPipelineLayout pl = VK_NULL_HANDLE; VkPipeline pipe = VK_NULL_HANDLE; };

static double now_ms() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
static void ck(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string("Vulkan error ") + std::to_string(static_cast<int>(r)) + " at " + what);
}
static bool parse_int_arg(const char* s, int* out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < -2147483648L || v > 2147483647L) return false;
    *out = static_cast<int>(v);
    return true;
}
static bool parse_toc(const std::string& path, uint64_t* fsz_out, std::vector<TocEntry>* out, uint64_t* max_b, std::string* err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { *err = "cannot open weight file: " + path; return false; }
    std::streamoff tell = f.tellg();
    if (tell < 12) { *err = "file too small for ACEDEC01 header"; return false; }
    const uint64_t fsz = static_cast<uint64_t>(tell);
    f.seekg(0);
    uint8_t hdr[12];
    if (!f.read(reinterpret_cast<char*>(hdr), 12) || std::memcmp(hdr, "ACEDEC01", 8) != 0) {
        *err = "invalid ACEDEC01 magic"; return false;
    }
    uint32_t count = 0;
    std::memcpy(&count, hdr + 8, 4);
    if (count != kExpectedAcedecTensorCount) {
        *err = "expected " + std::to_string(kExpectedAcedecTensorCount) + " tensors, got " + std::to_string(count);
        return false;
    }
    uint64_t pos = 12, mx = 0;
    std::vector<TocEntry> entries; entries.reserve(count);
    std::unordered_map<std::string, bool> seen;
    for (uint32_t i = 0; i < count; ++i) {
        uint8_t rec[20];
        if (pos > fsz || 20 > fsz - pos || !f.read(reinterpret_cast<char*>(rec), 20)) { *err = "truncated TOC entry"; return false; }
        uint32_t nlen = 0; uint64_t off = 0, nb = 0;
        std::memcpy(&nlen, rec, 4); std::memcpy(&off, rec + 4, 8); std::memcpy(&nb, rec + 12, 8);
        pos += 20;
        if (nlen == 0 || nlen > kMaxNameLen || nlen > fsz - pos) { *err = "invalid tensor name length"; return false; }
        std::string name(nlen, '\0');
        if (!f.read(name.data(), nlen)) { *err = "failed reading tensor name"; return false; }
        pos += nlen;
        const uint64_t exp_nb = expected_acedec_tensor_bytes(name);
        if (exp_nb == 0) { *err = "unexpected ACEDEC01 tensor name: " + name; return false; }
        if (nb != exp_nb) {
            *err = "tensor '" + name + "' byte size " + std::to_string(nb) + " != expected " + std::to_string(exp_nb);
            return false;
        }
        if (!validate_acedec_entry(off, nb, fsz)) { *err = "invalid ACEDEC01 bounds/alignment for '" + name + "'"; return false; }
        if (!seen.emplace(name, true).second) { *err = "duplicate tensor entry: " + name; return false; }
        mx = std::max(mx, nb);
        entries.push_back({std::move(name), off, nb});
    }
    *fsz_out = fsz; *out = std::move(entries); *max_b = mx;
    return true;
}

struct VkCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qf = 0;
    VkPhysicalDeviceMemoryProperties mp {};
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    std::vector<Buf> bufs;
    std::vector<Pipe> pipes;

    void init(uint64_t req_bytes) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        VkInstance tmp_inst = VK_NULL_HANDLE;
        ck(vkCreateInstance(&ici, nullptr, &tmp_inst), "CreateInstance");
        inst = tmp_inst;
        uint32_t n = 0;
        ck(vkEnumeratePhysicalDevices(inst, &n, nullptr), "EnumPDCount");
        if (n == 0) throw std::runtime_error("No Vulkan physical devices found");
        std::vector<VkPhysicalDevice> pds(n);
        ck(vkEnumeratePhysicalDevices(inst, &n, pds.data()), "EnumPD");

        std::string rejections;
        bool ok = false;
        for (uint32_t i = 0; i < n; ++i) {
            VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(pds[i], &props);
            uint32_t qn = 0, qfam = 0; bool has_q = false;
            vkGetPhysicalDeviceQueueFamilyProperties(pds[i], &qn, nullptr);
            std::vector<VkQueueFamilyProperties> qp(qn);
            if (qn) vkGetPhysicalDeviceQueueFamilyProperties(pds[i], &qn, qp.data());
            for (uint32_t j = 0; j < qn; ++j) if (qp[j].queueFlags & VK_QUEUE_COMPUTE_BIT) { has_q = true; qfam = j; break; }
            VkDeviceCapSnapshot snap;
            snap.api_version = props.apiVersion;
            snap.has_compute_queue = has_q;
            snap.max_storage_buffer_range = props.limits.maxStorageBufferRange;
            snap.min_storage_buffer_offset_alignment = props.limits.minStorageBufferOffsetAlignment;
            snap.max_compute_work_group_invocations = props.limits.maxComputeWorkGroupInvocations;
            for (int d = 0; d < 3; ++d) snap.max_compute_work_group_count[d] = props.limits.maxComputeWorkGroupCount[d];
            snap.max_descriptor_set_storage_buffers = props.limits.maxDescriptorSetStorageBuffers;
            snap.max_per_stage_descriptor_storage_buffers = props.limits.maxPerStageDescriptorStorageBuffers;
            if (props.apiVersion >= kVkDecoderMinApiVersion) {
                VkPhysicalDevice16BitStorageFeatures f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
                VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; f12.pNext = &f16;
                VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext = &f12;
                vkGetPhysicalDeviceFeatures2(pds[i], &f2);
                snap.shader_float16 = (f12.shaderFloat16 == VK_TRUE);
                snap.storage_buffer_16bit_access = (f16.storageBuffer16BitAccess == VK_TRUE);
            }
            std::string reason;
            if (check_vk_decoder_caps(snap, req_bytes, &reason)) {
                pd = pds[i]; qf = qfam; ok = true;
                std::printf("[vk] Selected GPU[%u]: %s (api=%u.%u.%u, maxSSBO=%llu MB, minAlign=%llu B)\n",
                            i, props.deviceName, VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
                            VK_VERSION_PATCH(props.apiVersion), static_cast<unsigned long long>(snap.max_storage_buffer_range >> 20),
                            static_cast<unsigned long long>(snap.min_storage_buffer_offset_alignment));
                break;
            }
            rejections += "\n  - GPU[" + std::to_string(i) + "] " + props.deviceName + ": " + reason;
        }
        if (!ok) throw std::runtime_error("No Vulkan physical device meets ACE decoder requirements:" + rejections);

        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        VkPhysicalDevice16BitStorageFeatures f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        f16.storageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.shaderFloat16 = VK_TRUE; f12.pNext = &f16;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f12; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        VkDevice tmp_dev = VK_NULL_HANDLE;
        ck(vkCreateDevice(pd, &dci, nullptr, &tmp_dev), "CreateDevice");
        dev = tmp_dev;
        vkGetDeviceQueue(dev, qf, 0, &queue);
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qf; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VkCommandPool tmp_cp = VK_NULL_HANDLE;
        ck(vkCreateCommandPool(dev, &cpci, nullptr, &tmp_cp), "CmdPool");
        cmd_pool = tmp_cp;
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT; dpci.maxSets = 2048; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VkDescriptorPool tmp_dp = VK_NULL_HANDLE;
        ck(vkCreateDescriptorPool(dev, &dpci, nullptr, &tmp_dp), "DescPool");
        desc_pool = tmp_dp;
    }
    void destroy() noexcept {
        if (dev != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(dev);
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
        Buf b; b.size = size;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = size; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer tmp_buf = VK_NULL_HANDLE;
        ck(vkCreateBuffer(dev, &bci, nullptr, &tmp_buf), "CreateBuf");
        b.buf = tmp_buf;
        bufs.push_back(b); // track only valid handles for RAII cleanup
        VkMemoryRequirements mr{}; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryPropertyFlags req = host_vis
            ? (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) { mt = i; break; }
        if (mt == UINT32_MAX)
            mt = find_mem(mr.memoryTypeBits, host_vis ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                                      : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
        VkDeviceMemory tmp_mem = VK_NULL_HANDLE;
        ck(vkAllocateMemory(dev, &mai, nullptr, &tmp_mem), "AllocMem");
        bufs.back().mem = tmp_mem;
        ck(vkBindBufferMemory(dev, bufs.back().buf, bufs.back().mem, 0), "BindMem");
        if (host_vis) {
            void* tmp_map = nullptr;
            ck(vkMapMemory(dev, bufs.back().mem, 0, size, 0, &tmp_map), "MapMem");
            bufs.back().mapped = tmp_map;
        }
        return bufs.back();
    }
    Pipe create_pipe(const uint32_t* spv, size_t spv_bytes, uint32_t n_bind, uint32_t pc_bytes) {
        Pipe p; std::vector<VkDescriptorSetLayoutBinding> binds(n_bind);
        for (uint32_t i = 0; i < n_bind; ++i) binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = n_bind; dslci.pBindings = binds.data();
        VkDescriptorSetLayout tmp_dsl = VK_NULL_HANDLE;
        ck(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &tmp_dsl), "DSL");
        p.dsl = tmp_dsl;
        pipes.push_back(p); // track only valid handles for RAII cleanup
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &pipes.back().dsl;
        plci.pushConstantRangeCount = pc_bytes ? 1 : 0; plci.pPushConstantRanges = pc_bytes ? &pcr : nullptr;
        VkPipelineLayout tmp_pl = VK_NULL_HANDLE;
        ck(vkCreatePipelineLayout(dev, &plci, nullptr, &tmp_pl), "PL");
        pipes.back().pl = tmp_pl;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smci.codeSize = spv_bytes; smci.pCode = spv;
        VkShaderModule sm = VK_NULL_HANDLE; ck(vkCreateShaderModule(dev, &smci, nullptr, &sm), "SM");
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpci.layout = pipes.back().pl;
        VkPipeline tmp_pipe = VK_NULL_HANDLE;
        VkResult pr = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &tmp_pipe);
        vkDestroyShaderModule(dev, sm, nullptr);
        ck(pr, "Pipe");
        pipes.back().pipe = tmp_pipe;
        return pipes.back();
    }
    void dispatch(VkCommandBuffer cb, const Pipe& p, const std::vector<BufSlice>& slices,
                  const void* pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz) {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = desc_pool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &p.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE; ck(vkAllocateDescriptorSets(dev, &dsai, &ds), "AllocDS");
        std::vector<VkDescriptorBufferInfo> dbis(slices.size());
        std::vector<VkWriteDescriptorSet> writes(slices.size());
        for (size_t i = 0; i < slices.size(); ++i) {
            dbis[i] = {slices[i].buf, slices[i].offset, slices[i].range};
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, static_cast<uint32_t>(i), 0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &ds, 0, nullptr);
        if (pc_bytes) vkCmdPushConstants(cb, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
        vkCmdDispatch(cb, gx, gy, gz);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    ~VkCtx() { destroy(); }
};
static BufSlice whole(const Buf& b) { return {b.buf, 0, b.size}; }

static int run_decoder(const std::string& bin_path, const std::string& lat_path, const std::string& out_path, int repeats, int mode) {
    uint64_t w_sz = 0, max_tensor = 0; std::vector<TocEntry> toc; std::string err;
    if (!parse_toc(bin_path, &w_sz, &toc, &max_tensor, &err)) throw std::runtime_error("Weight validation failed: " + err);

    std::vector<float> latent(kFrames * 128);
    {
        std::ifstream lf(lat_path, std::ios::binary | std::ios::ate);
        const uint64_t expected = static_cast<uint64_t>(latent.size()) * sizeof(float);
        if (!lf || lf.tellg() != static_cast<std::streamoff>(expected))
            throw std::runtime_error("Invalid latent file (expected " + std::to_string(expected) + " bytes): " + lat_path);
        lf.seekg(0);
        if (!lf.read(reinterpret_cast<char*>(latent.data()), static_cast<std::streamsize>(expected)))
            throw std::runtime_error("Failed reading latent file: " + lat_path);
    }

    const double t0 = now_ms();
    VkCtx vk;
    vk.init(std::max<uint64_t>(kPeakBytes, max_tensor));
    Buf w_buf = vk.create_buf(w_sz, true);
    {
        std::ifstream wf(bin_path, std::ios::binary);
        if (!wf || !wf.read(reinterpret_cast<char*>(w_buf.mapped), static_cast<std::streamsize>(w_sz)))
            throw std::runtime_error("Failed reading weight payload: " + bin_path);
    }
    std::unordered_map<std::string, BufSlice> W;
    for (const auto& e : toc) W[e.name] = {w_buf.buf, e.offset, e.bytes};

    Pipe p_snake_lin = vk.create_pipe(kSpv_snake_lin, sizeof(kSpv_snake_lin), 5, 12);
    Pipe p_conv_fp32 = vk.create_pipe(kSpv_conv_fp32, sizeof(kSpv_conv_fp32), 5, 36);
    Pipe p_conv_main = (mode == 0) ? p_conv_fp32
                     : (mode == 1) ? vk.create_pipe(kSpv_conv_mix, sizeof(kSpv_conv_mix), 5, 36)
                                   : vk.create_pipe(kSpv_conv_fp16, sizeof(kSpv_conv_fp16), 5, 36);
    Pipe p_snake = vk.create_pipe(kSpv_snake_nhwc, sizeof(kSpv_snake_nhwc), 4, 16);
    Pipe p_ps = vk.create_pipe(kSpv_pixel_shuffle, sizeof(kSpv_pixel_shuffle), 4, 40);
    Pipe p_out7 = vk.create_pipe(kSpv_out_conv7x7, sizeof(kSpv_out_conv7x7), 4, 24);
    Pipe p_util = vk.create_pipe(kSpv_util_misc, sizeof(kSpv_util_misc), 3, 12);

    Buf b_lat_f32 = vk.create_buf(kFrames * 128 * 4, true), b_lat_f16 = vk.create_buf(kFrames * 128 * 2, true);
    Buf b_bn_a = vk.create_buf(kFrames * 8192 * 2, false), b_bn_b = vk.create_buf(kFrames * 8192 * 2, false);
    Buf b_bn_sc = vk.create_buf(kFrames * 8192 * 2, false), b_left = vk.create_buf(kFrames * 8 * 1024 * 2, false);
    Buf b_right = vk.create_buf(kFrames * 8 * 1024 * 2, false), b_b2 = vk.create_buf(kB2Bytes, false);
    Buf b_a = vk.create_buf(kPeakBytes, false), b_b = vk.create_buf(kPeakBytes, false);
    Buf b_up = vk.create_buf(kPeakBytes, false), b_sc = vk.create_buf(kScBytes, false);
    Buf b_spec = vk.create_buf(2ull * kSideSpecBytes, true);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = vk.cmd_pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE; ck(vkAllocateCommandBuffers(vk.dev, &cbai, &cb), "AllocCB");
    const double load_ms = now_ms() - t0;

    auto run_conv = [&](const Pipe& p_c, BufSlice x, BufSlice w, BufSlice bias, BufSlice res, BufSlice y,
                        int W_stride, int CI, int H_out, int W_out, int OC, int KH, int KW, int flags) {
        int W_blocks = (W_out + 3) / 4;
        int pc[9] = {W_stride, CI / 4, H_out, W_out, W_blocks, OC / 4, KH, KW, flags};
        vk.dispatch(cb, p_c, {x, w, bias, res, y}, pc, sizeof(pc),
                    static_cast<uint32_t>((OC + 63) / 64), static_cast<uint32_t>((H_out * W_blocks + 15) / 16), 1);
    };
    auto run_snake_pad = [&](BufSlice x, BufSlice a, BufSlice ib, BufSlice y, int H, int W_dim, int C, int W_stride) {
        int pc[4] = {H, W_dim, C / 4, W_stride};
        vk.dispatch(cb, p_snake, {x, a, ib, y}, pc, sizeof(pc),
                    static_cast<uint32_t>((C / 4 + 31) / 32), static_cast<uint32_t>(((H + 2) * W_stride + 7) / 8), 1);
    };
    auto run_block = [&](int idx, const Pipe& p_c, BufSlice x_in, BufSlice x_tmp, BufSlice x_out, int H, int W_dim) {
        const auto& b = kAcedecBlocks[idx]; const std::string p = "block." + std::to_string(idx); const int W_pad = W_dim + 6;
        const int ci = static_cast<int>(b.c_in), co = static_cast<int>(b.c_out);
        const int st = static_cast<int>(b.st), sf = static_cast<int>(b.sf);
        const int ukh = static_cast<int>(b.up_kh), ukw = static_cast<int>(b.up_kw);
        run_conv(p_c, x_in, W[p + ".shortcut.weight"], W[p + ".bias"], whole(b_sc), whole(b_sc), W_dim, ci, H, W_dim, co, 1, 1, 0);
        run_snake_pad(x_in, W[p + ".alpha"], W[p + ".inverse_beta"], whole(b_up), H, W_dim, ci, W_pad);
        run_conv(p_c, whole(b_up), W[p + ".conv1.weight"], W[p + ".conv1.bias"], whole(b_sc), x_out, W_pad, ci, H, W_dim, co, 3, 3, 1);
        run_snake_pad(x_out, W[p + ".alpha"], W[p + ".inverse_beta"], whole(b_up), H, W_dim, co, W_pad);
        const int H_up = H + 2 - ukh + 1, W_up = W_dim + 2 - ukw + 1, C_up = co * st * sf;
        run_conv(p_c, whole(b_up), W[p + ".upsample.weight"], W[p + ".bias"], whole(b_sc), x_tmp, W_pad, co, H_up, W_up, C_up, ukh, ukw, 0);
        const int H_out = H * st, W_out = W_dim * sf;
        int pc[10] = {H_up, W_up, C_up, H, W_dim, H_out, W_out, co, st, sf};
        vk.dispatch(cb, p_ps, {x_tmp, whole(b_sc), W[p + ".bias"], x_out}, pc, sizeof(pc),
                    static_cast<uint32_t>((co + 15) / 16), static_cast<uint32_t>(H_out), static_cast<uint32_t>((W_out + 15) / 16));
    };
    auto flush_cb = [&]() {
        ck(vkEndCommandBuffer(cb), "EndCB");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        ck(vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE), "Submit");
        ck(vkQueueWaitIdle(vk.queue), "WaitIdle");
        ck(vkResetDescriptorPool(vk.dev, vk.desc_pool, 0), "ResetDP");
        ck(vkResetCommandBuffer(cb, 0), "ResetCB");
    };

    const std::array<int, 2> starts = {0, 240}, keeps_l = {0, 16}, keeps_r = {256, 272}, dst_rows = {0, 256};
    const VkDeviceSize row_b2_bytes = 32ull * 512ull * 2ull;
    for (int rep = 0; rep < repeats; ++rep) {
        const double ts = now_ms();
        std::memcpy(b_lat_f32.mapped, latent.data(), latent.size() * sizeof(float));
        uint16_t* lf16 = reinterpret_cast<uint16_t*>(b_lat_f16.mapped);
        for (size_t i = 0; i < latent.size(); ++i) { __fp16 h = static_cast<__fp16>(latent[i]); std::memcpy(&lf16[i], &h, 2); }

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        ck(vkBeginCommandBuffer(cb, &bi), "BeginPre");
        run_conv(p_conv_fp32, whole(b_lat_f16), W["bottleneck.shortcut.weight"], W["bottleneck.shortcut.bias"], whole(b_bn_sc), whole(b_bn_sc), kFrames, 128, 1, kFrames, 8192, 1, 1, 1);
        int pc_sn0[3] = {kFrames, 128, 0}, pc_sn1[3] = {kFrames, 8192, 1}, pc_u0[3] = {kFrames, 0, 0}, pc_u1[3] = {kFrames * 8, 0, 1};
        vk.dispatch(cb, p_snake_lin, {whole(b_lat_f32), whole(b_lat_f16), W["bottleneck.act.alpha"], W["bottleneck.act.inverse_beta"], whole(b_bn_a)}, pc_sn0, sizeof(pc_sn0), 2, (kFrames + 3) / 4, 1);
        run_conv(p_conv_fp32, whole(b_bn_a), W["bottleneck.conv1.weight"], W["bottleneck.conv1.bias"], whole(b_bn_sc), whole(b_bn_b), kFrames, 128, 1, kFrames, 8192, 1, 1, 1);
        vk.dispatch(cb, p_snake_lin, {whole(b_lat_f32), whole(b_bn_b), W["bottleneck.act2.alpha"], W["bottleneck.act2.inverse_beta"], whole(b_bn_a)}, pc_sn1, sizeof(pc_sn1), 128, (kFrames + 3) / 4, 1);
        run_conv(p_conv_fp32, whole(b_bn_a), W["bottleneck.conv2.weight"], W["bottleneck.conv2.bias"], whole(b_bn_sc), whole(b_bn_b), kFrames, 8192, 1, kFrames, 8192, 1, 1, 3);
        vk.dispatch(cb, p_util, {whole(b_bn_b), whole(b_a), whole(b_a)}, pc_u0, sizeof(pc_u0), 16, (kFrames * 8 + 3) / 4, 1);
        run_block(0, p_conv_fp32, whole(b_a), whole(b_a), whole(b_b), kFrames, 8);
        vk.dispatch(cb, p_util, {whole(b_b), whole(b_left), whole(b_right)}, pc_u1, sizeof(pc_u1), 16, (kFrames * 8 + 3) / 4, 1);
        flush_cb();

        for (int side = 0; side < 2; ++side) {
            ck(vkBeginCommandBuffer(cb, &bi), "BeginB12");
            run_block(1, p_conv_fp32, (side == 0) ? whole(b_left) : whole(b_right), whole(b_a), whole(b_b), kFrames, 8);
            run_block(2, p_conv_fp32, whole(b_b), whole(b_a), whole(b_b2), kFrames * 2, 16);
            flush_cb();
            // 2 exact tiles along T=512 (HALO_T=16 >= exact receptive field 5*2+3 = 13).
            BufSlice side_spec = {b_spec.buf, static_cast<VkDeviceSize>(side) * kSideSpecBytes, kSideSpecBytes};
            for (int ti = 0; ti < 2; ++ti) {
                ck(vkBeginCommandBuffer(cb, &bi), "BeginTile");
                BufSlice b2_slice = {b_b2.buf, static_cast<VkDeviceSize>(starts[ti]) * row_b2_bytes, static_cast<VkDeviceSize>(kTileT) * row_b2_bytes};
                run_block(3, p_conv_main, b2_slice, whole(b_a), whole(b_b), kTileT, 32);
                run_block(4, p_conv_main, whole(b_b), whole(b_b), whole(b_a), kTileT, 64);
                run_block(5, p_conv_main, whole(b_a), whole(b_a), whole(b_b), kTileT, 128);
                run_block(6, p_conv_main, whole(b_b), whole(b_b), whole(b_a), kTileT, 512);
                run_block(7, p_conv_main, whole(b_a), whole(b_a), whole(b_b), kTileT, 1024);
                int pc7[6] = {kTileT, 2048, keeps_l[ti], keeps_r[ti], dst_rows[ti], kFullT};
                vk.dispatch(cb, p_out7, {whole(b_b), W["output.weight"], W["output.bias"], side_spec}, pc7, sizeof(pc7), 128u, static_cast<uint32_t>((keeps_r[ti] - keeps_l[ti] + 7) / 8), 1);
                if (side == 1 && ti == 1) {
                    VkMemoryBarrier hm{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    hm.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    hm.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hm, 0, nullptr, 0, nullptr);
                }
                flush_cb();
            }
        }
        const double infer_ms = now_ms() - ts;
        std::printf("vk_decoder mode=%d run=%d load_ms=%.1f infer_ms=%.1f rtf_128f=%.3f rtf_stride96=%.3f\n",
                    mode, rep, load_ms, infer_ms, (infer_ms / 1000.0) / 5.12, (infer_ms / 1000.0) / 3.84);
        std::fflush(stdout);
    }

    std::ofstream out(out_path, std::ios::binary);
    if (!out || !out.write(reinterpret_cast<const char*>(b_spec.mapped), static_cast<std::streamsize>(2ull * kSideSpecBytes)))
        throw std::runtime_error("Failed writing output spectrum: " + out_path);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <decoder_fp16.bin> <latent.f32> <spectrum.f32> [repeats=3] [mode=0(0:fp32,1:mix,2:fp16)]\n", argv[0]);
        return 2;
    }
    int repeats = 3, mode = 0;
    if (argc >= 5 && (!parse_int_arg(argv[4], &repeats) || repeats < 1)) { std::fprintf(stderr, "Invalid repeats: %s\n", argv[4]); return 2; }
    if (argc >= 6 && (!parse_int_arg(argv[5], &mode) || mode < 0 || mode > 2)) { std::fprintf(stderr, "Invalid mode: %s\n", argv[5]); return 2; }
    try { return run_decoder(argv[1], argv[2], argv[3], repeats, mode); }
    catch (const std::exception& e) { std::fprintf(stderr, "Error: %s\n", e.what()); return 1; }
}
