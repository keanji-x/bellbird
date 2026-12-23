"""Unit tests for the Vulkan 1.2 ACE Flash decoder packer, tiling, and vk_caps.h."""

import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

NPU_DIR = Path(__file__).resolve().parents[1]
if str(NPU_DIR) not in sys.path:
    sys.path.insert(0, str(NPU_DIR))

from pack_decoder_vk import (  # noqa: E402
    BLOCK_SPECS,
    EXPECTED_SHAPES,
    MAGIC,
    REQUIRED_NAMES,
    pack_conv_weight,
    pack_linear_weight,
    pack_weights_dict,
    read_toc,
)

VK_DIR = NPU_DIR / "vk_decoder"


def _expected_bytes(name: str, shape: tuple[int, ...]) -> int:
    elem = 4 if name.endswith((".alpha", ".inverse_beta", ".bias")) else 2
    return int(np.prod(shape)) * elem


def _make_mini_weights() -> dict[str, np.ndarray]:
    mini = {
        "bottleneck.act.alpha": np.ones(8, "f"), "bottleneck.act.inverse_beta": np.ones(8, "f"),
        "bottleneck.act2.alpha": np.ones(16, "f"), "bottleneck.act2.inverse_beta": np.ones(16, "f"),
        "bottleneck.conv1.bias": np.zeros(16, "f"), "bottleneck.conv2.bias": np.zeros(16, "f"),
        "bottleneck.shortcut.bias": np.zeros(16, "f"), "bottleneck.conv1.weight": np.zeros((16, 8), "f"),
        "bottleneck.conv2.weight": np.zeros((16, 16), "f"), "bottleneck.shortcut.weight": np.zeros((16, 8), "f"),
        "output.weight": np.zeros((2, 8, 7, 7), "f"), "output.bias": np.zeros(2, "f"),
    }
    for i in range(8):
        p = f"block.{i}"
        mini.update({
            f"{p}.alpha": np.ones(4, "f"), f"{p}.inverse_beta": np.ones(4, "f"),
            f"{p}.conv1.bias": np.zeros(8, "f"), f"{p}.bias": np.zeros(8, "f"),
            f"{p}.shortcut.weight": np.zeros((8, 8, 1, 1), "f"),
            f"{p}.conv1.weight": np.zeros((8, 8, 3, 3), "f"),
            f"{p}.upsample.weight": np.zeros((16, 8, 3, 2), "f"),
        })
    return mini


def test_pack_conv_and_linear_layout():
    rng = np.random.default_rng(7)
    w = rng.normal(size=(16, 8, 3, 2)).astype(np.float32)
    packed = pack_conv_weight(w)
    assert packed.dtype == np.float16 and packed.shape == (3, 2, 2, 4, 4, 4)
    flat = packed.reshape(3, 2, 8, 4, 4)
    for kh in range(3):
        for kw in range(2):
            for ci in range(8):
                for oc in range(16):
                    assert flat[kh, kw, ci, oc // 4, oc % 4] == np.float16(w[oc, ci, kh, kw])
    assert pack_linear_weight(rng.normal(size=(16, 8)).astype(np.float32)).shape == (8, 4, 4)
    with pytest.raises(ValueError, match="unaligned"):
        pack_conv_weight(np.zeros((12, 8, 3, 3), "f"))
    with pytest.raises(ValueError, match="finite"):
        pack_conv_weight(np.full((8, 8, 3, 3), np.nan, "f"))
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="FP16 conversion overflowed"):
        pack_conv_weight(np.full((8, 8, 1, 1), 1e6, "f"))


def test_pack_decoder_vk_exact_schema_and_rejections():
    assert len(REQUIRED_NAMES) == 68 and len(EXPECTED_SHAPES) == 68
    assert set(REQUIRED_NAMES) == set(EXPECTED_SHAPES.keys())
    assert len(BLOCK_SPECS) == 8

    # Shrunk 68-tensor dict must be rejected (exact decoder shapes enforced).
    with pytest.raises(ValueError, match="expected exact shape"):
        pack_weights_dict(_make_mini_weights())

    # Missing tensor must be rejected.
    m = _make_mini_weights(); del m["block.3.conv1.weight"]
    with pytest.raises(ValueError, match="Missing 1 required"):
        pack_weights_dict(m)

    # Malformed TOC headers & alignment/bounds checks.
    with pytest.raises(ValueError, match="header"):
        read_toc(b"BADMAGIC\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="Invalid ACEDEC01 bounds"):
        read_toc(MAGIC + struct.pack("<IIQQ", 1, 1, 257, 4) + b"a" + b"\x00" * 300)
    with pytest.raises(ValueError, match="Duplicate"):
        rec = struct.pack("<IQQ", 1, 256, 4) + b"a"
        read_toc(MAGIC + struct.pack("<I", 2) + rec + rec + b"\x00" * 300)


def test_vk_decoder_tiling_and_pixel_shuffle_limits():
    # block.3..7 each add r=2; out_conv7x7 adds r=3 => exact receptive field = 5*2 + 3 = 13.
    full_t, tile_t, halo_t, exact_rf = 512, 272, 16, 5 * 2 + 3
    assert halo_t >= exact_rf
    covered = np.zeros(full_t, dtype=np.int32)
    for start, keep_l, keep_r, dst_row0 in [(0, 0, 256, 0), (240, 16, 272, 256)]:
        assert start + tile_t <= full_t
        if start > 0:
            assert keep_l >= exact_rf
        if start + tile_t < full_t:
            assert tile_t - keep_r >= exact_rf
        covered[dst_row0 : dst_row0 + (keep_r - keep_l)] += 1
    assert np.all(covered == 1)

    # Verify pixel_shuffle 3D dispatch stays far below Vulkan 1.2 min limit 65,535.
    for _ci, co, st, sf, _kh, _kw, f_in in BLOCK_SPECS:
        h_out = tile_t if f_in >= 32 else 128 * st
        w_out = f_in * sf
        gx, gy, gz = (co + 15) // 16, h_out, (w_out + 15) // 16
        assert max(gx, gy, gz) < 65535 and gx <= 4096 and gz <= 256


def test_vk_caps_header_preflight_and_exact_sizes(tmp_path):
    checks = "\n".join(
        f'    assert(expected_acedec_tensor_bytes("{k}") == {_expected_bytes(k, s)}ull);'
        for k, s in EXPECTED_SHAPES.items()
    )
    src, exe = tmp_path / "test_vk_caps.cpp", tmp_path / "test_vk_caps"
    src.write_text(
        f"""#include <cassert>
#include <cstdint>
#include <limits>
#include <string>
#include "vk_caps.h"
static VkDeviceCapSnapshot good() {{
    return {{kVkDecoderMinApiVersion, true, true, true, 256ull << 20, 256, 256, {{65535, 65535, 65535}}, 8, 5}};
}}
int main() {{
    const uint64_t req = 148ull << 20;
    std::string r;
    assert(kExpectedAcedecTensorCount == 68u);
    assert(check_vk_decoder_caps(good(), req, &r) && r.empty());
    {{ auto c = good(); c.min_storage_buffer_offset_alignment = 64; assert(check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.api_version = (1u << 22) | (1u << 12); assert(!check_vk_decoder_caps(c, req, &r) && r.find("1.2.0") != std::string::npos); }}
    {{ auto c = good(); c.has_compute_queue = false; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.shader_float16 = false; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.storage_buffer_16bit_access = false; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.max_storage_buffer_range = req - 1; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.min_storage_buffer_offset_alignment = 0; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.min_storage_buffer_offset_alignment = 512; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.min_storage_buffer_offset_alignment = 192; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.max_compute_work_group_invocations = 128; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.max_compute_work_group_count[0] = 1024; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.max_compute_work_group_count[1] = 4096; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.max_compute_work_group_count[2] = 64; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.max_descriptor_set_storage_buffers = 4; assert(!check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.max_per_stage_descriptor_storage_buffers = 4; assert(!check_vk_decoder_caps(c, req, &r) && r.find("maxPerStageDescriptorStorageBuffers") != std::string::npos); }}
    {{ auto c = good(); c.max_per_stage_descriptor_storage_buffers = 5; assert(check_vk_decoder_caps(c, req, &r)); }}
    assert(kMinSharedMemoryBytes == 4928u);
    assert(kMinWorkGroupSizeX == 64u && kMinWorkGroupSizeY == 16u && kMinWorkGroupSizeZ == 8u);
    {{ auto c = good(); c.max_compute_shared_memory_size = kMinSharedMemoryBytes; assert(check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.max_compute_shared_memory_size = kMinSharedMemoryBytes - 1u; assert(!check_vk_decoder_caps(c, req, &r) && r.find("maxComputeSharedMemorySize") != std::string::npos); }}
    {{ auto c = good(); c.max_compute_work_group_size[0] = 64u; c.max_compute_work_group_size[1] = 16u; c.max_compute_work_group_size[2] = 8u; assert(check_vk_decoder_caps(c, req, &r)); }}
    {{ auto c = good(); c.max_compute_work_group_size[0] = 63u; assert(!check_vk_decoder_caps(c, req, &r) && r.find("maxComputeWorkGroupSize") != std::string::npos); }}
    {{ auto c = good(); c.max_compute_work_group_size[1] = 15u; assert(!check_vk_decoder_caps(c, req, &r) && r.find("maxComputeWorkGroupSize") != std::string::npos); }}
    {{ auto c = good(); c.max_compute_work_group_size[2] = 7u; assert(!check_vk_decoder_caps(c, req, &r) && r.find("maxComputeWorkGroupSize") != std::string::npos); }}
    assert(validate_acedec_entry(256, 512, 1024));
    assert(!validate_acedec_entry(256, 0, 1024));
    assert(!validate_acedec_entry(260, 128, 1024));
    assert(!validate_acedec_entry(1024, 256, 1024));
    assert(!validate_acedec_entry(2048, 4, 1024));
    assert(!validate_acedec_entry(std::numeric_limits<uint64_t>::max() - 255ull, 512, 4096));
    assert(expected_acedec_tensor_bytes("unknown.tensor") == 0ull);
    assert(expected_acedec_tensor_bytes("block.8.bias") == 0ull);
    assert(expected_acedec_tensor_bytes("block.0.bias") != 256ull);
{checks}
    return 0;
}}
""",
        encoding="utf-8",
    )
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{VK_DIR}", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_vk_ace_decoder_header_c_and_cpp_and_toc_f16(tmp_path):
    # 1. Verify vk_ace_decoder.h compiles cleanly as both strict C11 and C++17.
    c_src = tmp_path / "check_c.c"
    c_obj = tmp_path / "check_c.o"
    c_src.write_text(
        """#include "vk_ace_decoder.h"
#if VK_ACE_DECODER_ABI_VERSION != 1u
#error unexpected ABI version
#endif
#if VK_ACE_DECODER_SPEC_FLOATS != (2u * 2u * 512u * 2048u)
#error unexpected SPEC_FLOATS
#endif
int check_c(VkAceDecoderHandle* h, const uint8_t* b, const float* l, float* s) {
    (void)vk_ace_decoder_abi_version();
    (void)vk_ace_decoder_open_memory(b, 0, VK_ACE_MODE_FP32, NULL, 0);
    (void)vk_ace_decoder_decode_128(h, l, VK_ACE_DECODER_LATENT_FLOATS, s, VK_ACE_DECODER_SPEC_FLOATS, NULL, 0);
    vk_ace_decoder_close(h);
    return VK_ACE_OK + VK_ACE_ERR_INVALID + VK_ACE_ERR_UNSUP + VK_ACE_ERR_RUNTIME;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", f"-I{VK_DIR}", str(c_src), "-o", str(c_obj)], check=True)

    cpp_src = tmp_path / "check_cpp.cpp"
    cpp_exe = tmp_path / "check_cpp"
    # 2. Verify parse_toc_memory (valid/truncated/oob/dup/illegal name) and portable f32_to_f16.
    toc_entries = []
    cur = 4096
    for name in REQUIRED_NAMES:
        nb = _expected_bytes(name, EXPECTED_SHAPES[name])
        enc = name.encode("utf-8")
        toc_entries.append((enc, cur, nb))
        cur = (cur + nb + 255) & ~255
    valid_blob = bytearray(MAGIC + struct.pack("<I", len(toc_entries)))
    for enc, off, nb in toc_entries:
        valid_blob.extend(struct.pack("<IQQ", len(enc), off, nb) + enc)
    blob_path = tmp_path / "valid_toc.bin"
    blob_path.write_bytes(valid_blob)
    total_fake = cur

    # Corrupt variants
    bad_dup = bytearray(MAGIC + struct.pack("<I", len(toc_entries)))
    for idx, (enc, off, nb) in enumerate(toc_entries):
        e = toc_entries[0][0] if idx == 1 else enc
        bad_dup.extend(struct.pack("<IQQ", len(e), off, nb) + e)
    (tmp_path / "dup_toc.bin").write_bytes(bad_dup)

    bad_name = bytearray(MAGIC + struct.pack("<I", len(toc_entries)))
    for idx, (enc, off, nb) in enumerate(toc_entries):
        e = b"evil.tensor" if idx == 0 else enc
        bad_name.extend(struct.pack("<IQQ", len(e), off, nb) + e)
    (tmp_path / "bad_name_toc.bin").write_bytes(bad_name)

    bad_oob = bytearray(MAGIC + struct.pack("<I", len(toc_entries)))
    for idx, (enc, off, nb) in enumerate(toc_entries):
        o = total_fake if idx == 0 else off
        bad_oob.extend(struct.pack("<IQQ", len(enc), o, nb) + enc)
    (tmp_path / "oob_toc.bin").write_bytes(bad_oob)

    bad_hdr_overlap = bytearray(MAGIC + struct.pack("<I", len(toc_entries)))
    for idx, (enc, off, nb) in enumerate(toc_entries):
        o = 256 if idx == 0 else off
        bad_hdr_overlap.extend(struct.pack("<IQQ", len(enc), o, nb) + enc)
    (tmp_path / "hdr_overlap_toc.bin").write_bytes(bad_hdr_overlap)

    bad_overlap = bytearray(MAGIC + struct.pack("<I", len(toc_entries)))
    for idx, (enc, off, nb) in enumerate(toc_entries):
        o = toc_entries[0][1] if idx == 1 else off
        bad_overlap.extend(struct.pack("<IQQ", len(enc), o, nb) + enc)
    (tmp_path / "overlap_toc.bin").write_bytes(bad_overlap)

    cpp_src.write_text(
        f"""#include <cassert>
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "vk_ace_decoder.h"
#include "vk_caps.h"

struct SparseMmap {{
    int fd = -1;
    void* ptr = nullptr;
    size_t len = 0;
    SparseMmap(const char* src_path, size_t total_len) : len(total_len) {{
        std::ifstream f(src_path, std::ios::binary | std::ios::ate);
        auto n = static_cast<size_t>(f.tellg());
        assert(n <= total_len);
        f.seekg(0);
        std::vector<uint8_t> hdr(n);
        f.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(n));
        std::string tmp = std::string(src_path) + ".sparse";
        fd = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        assert(fd >= 0);
        assert(::ftruncate(fd, static_cast<off_t>(total_len)) == 0);
        assert(::pwrite(fd, hdr.data(), n, 0) == static_cast<ssize_t>(n));
        ptr = ::mmap(nullptr, total_len, PROT_READ, MAP_PRIVATE, fd, 0);
        assert(ptr != MAP_FAILED);
    }}
    const uint8_t* data() const {{ return static_cast<const uint8_t*>(ptr); }}
    ~SparseMmap() {{
        if (ptr && ptr != MAP_FAILED) ::munmap(ptr, len);
        if (fd >= 0) ::close(fd);
    }}
}};

int main() {{
    assert(VK_ACE_DECODER_ABI_VERSION == 1u);
    assert(VK_ACE_DECODER_FRAMES == 128u && VK_ACE_DECODER_LATENT_DIM == 128u);
    assert(VK_ACE_DECODER_SPEC_FLOATS == 4194304u);
    assert(VK_ACE_MODE_FP32 == 0 && VK_ACE_MODE_MIX == 1 && VK_ACE_MODE_FP16 == 2);

    std::vector<AcedecTocEntry> entries;
    uint64_t mx = 0;
    std::string err;
    assert(!parse_toc_memory(nullptr, 0, &entries, &mx, &err));
    const uint8_t bad_magic[] = "BADMAGIC1234";
    assert(!parse_toc_memory(bad_magic, sizeof(bad_magic), &entries, &mx, &err) && err.find("magic") != std::string::npos);

    {{
        SparseMmap ok("{blob_path}", {total_fake}ull);
        assert(parse_toc_memory(ok.data(), ok.len, &entries, &mx, &err) && err.empty());
        assert(entries.size() == 68u && mx == 8192ull * 8192ull * 2ull);
        assert(!parse_toc_memory(ok.data(), 24, &entries, &mx, &err) && err.find("truncated") != std::string::npos);
        assert(!parse_toc_memory(ok.data(), ok.len - 256, &entries, &mx, &err) && err.find("bounds") != std::string::npos);
    }}
    {{
        SparseMmap dup("{tmp_path / 'dup_toc.bin'}", {total_fake}ull);
        assert(!parse_toc_memory(dup.data(), dup.len, &entries, &mx, &err) && err.find("duplicate") != std::string::npos);
    }}
    {{
        SparseMmap badn("{tmp_path / 'bad_name_toc.bin'}", {total_fake}ull);
        assert(!parse_toc_memory(badn.data(), badn.len, &entries, &mx, &err) && err.find("unexpected") != std::string::npos);
    }}
    {{
        SparseMmap oob("{tmp_path / 'oob_toc.bin'}", {total_fake}ull);
        assert(!parse_toc_memory(oob.data(), oob.len, &entries, &mx, &err) && err.find("bounds") != std::string::npos);
    }}
    {{
        SparseMmap hov("{tmp_path / 'hdr_overlap_toc.bin'}", {total_fake}ull);
        assert(!parse_toc_memory(hov.data(), hov.len, &entries, &mx, &err) && err.find("header/TOC") != std::string::npos);
    }}
    {{
        SparseMmap ov("{tmp_path / 'overlap_toc.bin'}", {total_fake}ull);
        assert(!parse_toc_memory(ov.data(), ov.len, &entries, &mx, &err) && err.find("overlapping") != std::string::npos);
    }}

    assert(f32_to_f16(0.0f) == 0x0000u);
    assert(f32_to_f16(-0.0f) == 0x8000u);
    assert(f32_to_f16(1.0f) == 0x3C00u);
    assert(f32_to_f16(-1.0f) == 0xBC00u);
    assert(f32_to_f16(1.5f) == 0x3E00u);
    assert(f32_to_f16(65504.0f) == 0x7BFFu);
    assert(f32_to_f16(-65504.0f) == 0xFBFFu);
    // Overflow -> +-Inf
    assert(f32_to_f16(65520.0f) == 0x7C00u);
    assert(f32_to_f16(1e9f) == 0x7C00u);
    assert(f32_to_f16(-1e9f) == 0xFC00u);
    // Explicit Inf and NaN
    assert(f32_to_f16(std::numeric_limits<float>::infinity()) == 0x7C00u);
    assert(f32_to_f16(-std::numeric_limits<float>::infinity()) == 0xFC00u);
    uint16_t nan_h = f32_to_f16(std::numeric_limits<float>::quiet_NaN());
    assert((nan_h & 0x7C00u) == 0x7C00u && (nan_h & 0x03FFu) != 0u);
    // Subnormals & underflow
    assert(f32_to_f16(5.960464477539063e-8f) == 0x0001u);  // min positive subnormal 2^-24
    assert(f32_to_f16(-5.960464477539063e-8f) == 0x8001u);
    assert(f32_to_f16(6.097555160522461e-5f) == 0x03FFu);  // max subnormal
    assert(f32_to_f16(6.103515625e-5f) == 0x0400u);        // min positive normal 2^-14
    assert(f32_to_f16(1e-12f) == 0x0000u);
    assert(f32_to_f16(-1e-12f) == 0x8000u);
    // Round-to-nearest-even halfway tie at 1.0 + 2^-11 (rounds to even 1.0) vs 1.0 + 3*2^-11 (rounds to 1.0 + 2^-9)
    assert(f32_to_f16(1.0f + 1.0f / 2048.0f) == 0x3C00u);
    assert(f32_to_f16(1.0f + 3.0f / 2048.0f) == 0x3C02u);
    return 0;
}}
""",
        encoding="utf-8",
    )
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{VK_DIR}", str(cpp_src), "-o", str(cpp_exe)], check=True)
    subprocess.run([str(cpp_exe)], check=True)


def test_vk_kernel_plan_selection_and_budget(tmp_path):
    src, exe = tmp_path / "test_vk_kernel_plan.cpp", tmp_path / "test_vk_kernel_plan"
    src.write_text(
        """#include <cassert>
#include <cstdint>
#include <string>
#include "vk_kernel_plan.h"

static VkDeviceCapSnapshot make_caps(uint32_t vendor_id, uint32_t subgroup_size, uint64_t max_ssbo = 256ull << 20) {
    VkDeviceCapSnapshot c;
    c.api_version = kVkDecoderMinApiVersion;
    c.has_compute_queue = true;
    c.shader_float16 = true;
    c.storage_buffer_16bit_access = true;
    c.max_storage_buffer_range = max_ssbo;
    c.min_storage_buffer_offset_alignment = 256;
    c.max_compute_work_group_invocations = 256;
    c.max_compute_work_group_count[0] = 65535;
    c.max_compute_work_group_count[1] = 65535;
    c.max_compute_work_group_count[2] = 65535;
    c.max_descriptor_set_storage_buffers = 8;
    c.max_per_stage_descriptor_storage_buffers = 5;
    c.vendor_id = vendor_id;
    c.subgroup_size = subgroup_size;
    return c;
}

static void assert_all_direct(const VkKernelPlan& p) {
    assert(p.profile == VkKernelProfileId::PortableDirect);
    assert(!p.uses_winograd());
    assert(p.wino_scratch_bytes == 0u);
    assert(!p.single_trailing_wino_barrier);
    for (int i = 0; i < 8; ++i) assert(!p.block_uses_winograd(i));
}

static void assert_default_wino(const VkKernelPlan& p, VkKernelProfileId expected_profile) {
    constexpr int exp_c1[8] = {0, 0, 0, 136, 68, 34, 17, 8};
    constexpr int exp_up[8] = {0, 0, 0,  68, 68, 34, 17, 17};
    assert(p.profile == expected_profile);
    assert(p.uses_winograd());
    assert(p.wino_scratch_bytes == kDefaultWinoScratchBytes);
    assert(p.single_trailing_wino_barrier);
    for (int i = 0; i < 4; ++i) assert(!p.block_uses_winograd(i));
    for (int i = 4; i <= 7; ++i) {
        assert(p.block_uses_winograd(i));
        assert(p.blocks[i].c1_strip_h == exp_c1[i]);
        assert(p.blocks[i].up_strip_h == exp_up[i]);
    }
    assert(!p.block_uses_winograd(-1));
    assert(!p.block_uses_winograd(8));
}

int main() {
    std::string reason;
    // Adreno 830 (0x5143), subgroup=64, FP32 -> AdrenoFastWinograd
    auto adreno = make_caps(static_cast<uint32_t>(VkGpuVendor::QualcommAdreno), 64u);
    auto p_adreno = select_vk_kernel_plan(adreno, VK_ACE_MODE_FP32);
    assert_default_wino(p_adreno, VkKernelProfileId::AdrenoFastWinograd);
    assert(validate_vk_kernel_plan(p_adreno, adreno.max_storage_buffer_range, &reason) && reason.empty());

    // Adreno with subgroup_size == 0 (unknown) still enables AdrenoFastWinograd
    auto adreno_sg0 = make_caps(static_cast<uint32_t>(VkGpuVendor::QualcommAdreno), 0u);
    assert_default_wino(select_vk_kernel_plan(adreno_sg0, VK_ACE_MODE_FP32, nullptr), VkKernelProfileId::AdrenoFastWinograd);
    assert_default_wino(select_vk_kernel_plan(adreno_sg0, VK_ACE_MODE_FP32, ""), VkKernelProfileId::AdrenoFastWinograd);
    assert_default_wino(select_vk_kernel_plan(adreno_sg0, VK_ACE_MODE_FP32, "AUTO"), VkKernelProfileId::AdrenoFastWinograd);
    assert_default_wino(select_vk_kernel_plan(adreno_sg0, VK_ACE_MODE_FP32, "bogus_profile"), VkKernelProfileId::AdrenoFastWinograd);

    // Adreno MIX / FP16 -> PortableDirect
    assert_all_direct(select_vk_kernel_plan(adreno, VK_ACE_MODE_MIX));
    assert_all_direct(select_vk_kernel_plan(adreno, VK_ACE_MODE_FP16));

    // ARM Mali / PowerVR / Unknown FP32 -> PortableDirect
    auto mali = make_caps(static_cast<uint32_t>(VkGpuVendor::ArmMali), 32u);
    auto pvr = make_caps(static_cast<uint32_t>(VkGpuVendor::ImaginationPowerVR), 32u);
    auto unk = make_caps(static_cast<uint32_t>(VkGpuVendor::Unknown), 64u);
    assert_all_direct(select_vk_kernel_plan(mali, VK_ACE_MODE_FP32));
    assert_all_direct(select_vk_kernel_plan(pvr, VK_ACE_MODE_FP32));
    assert_all_direct(select_vk_kernel_plan(unk, VK_ACE_MODE_FP32));

    // Adreno low SSBO range or small subgroup -> PortableDirect
    auto adreno_low_mem = make_caps(static_cast<uint32_t>(VkGpuVendor::QualcommAdreno), 64u, kDefaultWinoScratchBytes - 1u);
    auto adreno_small_sg = make_caps(static_cast<uint32_t>(VkGpuVendor::QualcommAdreno), 16u);
    assert_all_direct(select_vk_kernel_plan(adreno_low_mem, VK_ACE_MODE_FP32));
    assert_all_direct(select_vk_kernel_plan(adreno_small_sg, VK_ACE_MODE_FP32));

    // Explicit overrides (case-insensitive)
    assert_all_direct(select_vk_kernel_plan(adreno, VK_ACE_MODE_FP32, "direct"));
    assert_all_direct(select_vk_kernel_plan(adreno, VK_ACE_MODE_FP32, "DIRECT"));
    assert_default_wino(select_vk_kernel_plan(mali, VK_ACE_MODE_FP32, "winograd"), VkKernelProfileId::ExplicitWinograd);
    assert_default_wino(select_vk_kernel_plan(mali, VK_ACE_MODE_FP32, "ADRENO_WINO"), VkKernelProfileId::ExplicitWinograd);
    // Explicit winograd still refuses non-FP32 or insufficient SSBO range
    assert_all_direct(select_vk_kernel_plan(mali, VK_ACE_MODE_MIX, "winograd"));
    assert_all_direct(select_vk_kernel_plan(mali, VK_ACE_MODE_FP16, "adreno_wino"));
    assert_all_direct(select_vk_kernel_plan(adreno_low_mem, VK_ACE_MODE_FP32, "winograd"));

    // Strip byte helpers
    assert(wino_c1_strip_bytes(-1, 8) == 0u);
    assert(wino_c1_strip_bytes(8, 8) == 0u);
    assert(wino_c1_strip_bytes(4, 0) == 0u);
    assert(wino_up_strip_bytes(4, -1) == 0u);
    assert(wino_c1_strip_bytes(4, 68) <= kDefaultWinoScratchBytes);
    assert(wino_up_strip_bytes(7, 17) <= kDefaultWinoScratchBytes);

    // Validation rejections
    {
        auto bad = make_default_winograd_plan(VkKernelProfileId::ExplicitWinograd, "bad_blk2");
        bad.blocks[2] = {VkBlockKernel::WinogradF2x2, 136, 68};
        assert(!validate_vk_kernel_plan(bad, 256ull << 20, &reason) && reason.find("block.2") != std::string::npos);
    }
    {
        auto bad = make_default_winograd_plan(VkKernelProfileId::ExplicitWinograd, "bad_c1");
        bad.blocks[4].c1_strip_h = 0;
        assert(!validate_vk_kernel_plan(bad, 256ull << 20, &reason) && reason.find("c1_strip_h") != std::string::npos);
    }
    {
        auto bad = make_default_winograd_plan(VkKernelProfileId::ExplicitWinograd, "bad_up");
        bad.blocks[7].up_strip_h = kMaxWinoStripH + 1;
        assert(!validate_vk_kernel_plan(bad, 256ull << 20, &reason) && reason.find("up_strip_h") != std::string::npos);
    }
    {
        auto bad = make_default_winograd_plan(VkKernelProfileId::ExplicitWinograd, "bad_scratch");
        bad.wino_scratch_bytes = 16ull << 20;
        assert(!validate_vk_kernel_plan(bad, 256ull << 20, &reason) && reason.find("scratch") != std::string::npos);
    }
    {
        auto bad = make_default_winograd_plan(VkKernelProfileId::ExplicitWinograd, "bad_range");
        assert(!validate_vk_kernel_plan(bad, kDefaultWinoScratchBytes - 1u, &reason) && reason.find("maxStorageBufferRange") != std::string::npos);
    }
    {
        auto bad = make_default_winograd_plan(VkKernelProfileId::ExplicitWinograd, "zero_scratch");
        bad.wino_scratch_bytes = 0u;
        assert(!validate_vk_kernel_plan(bad, 256ull << 20, &reason) && reason.find("non-zero") != std::string::npos);
    }

    // Valid custom subset plan (only block.6 and block.7 using WinogradF2x2)
    {
        VkKernelPlan custom = make_portable_direct_plan();
        custom.profile = VkKernelProfileId::ExplicitWinograd;
        custom.profile_name = "custom_b6_b7";
        custom.blocks[6] = {VkBlockKernel::WinogradF2x2, 17, 17};
        custom.blocks[7] = {VkBlockKernel::WinogradF2x2, 8, 17};
        custom.wino_scratch_bytes = std::max(
            std::max(wino_c1_strip_bytes(6, 17), wino_up_strip_bytes(6, 17)),
            std::max(wino_c1_strip_bytes(7, 8), wino_up_strip_bytes(7, 17))
        );
        assert(custom.uses_winograd());
        assert(!custom.block_uses_winograd(4) && !custom.block_uses_winograd(5));
        assert(custom.block_uses_winograd(6) && custom.block_uses_winograd(7));
        assert(validate_vk_kernel_plan(custom, 256ull << 20, &reason) && reason.empty());
    }

    // PortableDirect with zero scratch passes even against max_storage_buffer_range == 0
    assert(validate_vk_kernel_plan(make_portable_direct_plan(), 0u, &reason));
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{VK_DIR}", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_vk_memory_arena_planner_and_ace_footprint(tmp_path):
    src = tmp_path / "test_vk_memory_arena.cpp"
    exe = tmp_path / "test_vk_memory_arena"
    src.write_text(
        """#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include "vk_caps.h"
#include "vk_kernel_plan.h"
#include "vk_memory_arena.h"

int main() {
    std::string err;
    uint64_t aligned = 0;

    // 1. vk_align_up_u64 (power-of-two, non-power-of-two, overflow, zero align)
    assert(vk_align_up_u64(0, 256, &aligned) && aligned == 0);
    assert(vk_align_up_u64(1, 256, &aligned) && aligned == 256);
    assert(vk_align_up_u64(256, 256, &aligned) && aligned == 256);
    assert(vk_align_up_u64(10, 6, &aligned) && aligned == 12);
    assert(vk_align_up_u64(12, 6, &aligned) && aligned == 12);
    assert(!vk_align_up_u64(10, 0, &aligned));
    assert(!vk_align_up_u64(10, 256, nullptr));
    assert(!vk_align_up_u64(std::numeric_limits<uint64_t>::max(), 2, &aligned));
    assert(!vk_align_up_u64(std::numeric_limits<uint64_t>::max() - 10, 256, &aligned));

    // 2. Empty & invalid request checks
    VkArenaPlan plan;
    assert(plan_static_arena({}, 256, &plan, &err) && plan.total_bytes == 0 && plan.slots.empty());
    assert(!plan_static_arena({{"z", 0, 256, 0, 1}}, 256, &plan, &err));
    assert(!plan_static_arena({{"a0", 64, 0, 0, 1}}, 256, &plan, &err));
    assert(!plan_static_arena({{"bad", 64, 256, 2, 1}}, 256, &plan, &err));
    assert(!plan_static_arena({{"ok", 64, 256, 0, 1}}, 0, &plan, &err));
    assert(!plan_static_arena({{"ok", 64, 256, 0, 1}}, 256, nullptr, &err));

    // 3. Disjoint lifetimes reuse exact same offset; overlapping lifetimes never collide
    {
        const std::vector<VkArenaAllocReq> reqs = {
            {"a", 1024, 256, 0, 1},
            {"b", 1024, 256, 2, 3},
            {"c", 1024, 256, 1, 2}, // overlaps both a and b
        };
        assert(plan_static_arena(reqs, 256, &plan, &err) && err.empty());
        assert(plan.total_bytes == 2048u);
        assert(plan.slots[0].offset == 0u);
        assert(plan.slots[1].offset == 0u);
        assert(plan.slots[2].offset == 1024u);
    }

    // 4. Multiple overlapping intervals with gaps (best-fit lowest aligned slot)
    {
        const std::vector<VkArenaAllocReq> reqs = {
            {"big1", 4096, 256, 0, 1},
            {"big2", 4096, 256, 6, 10},
            {"mid",  2048, 256, 0, 10},
            {"tiny1", 512, 256, 2, 4}, // fits inside [0, 4096) gap between big1 and big2
            {"tiny2", 512, 256, 2, 4}, // fits inside [512, 4096) gap between big1 and big2
        };
        assert(plan_static_arena(reqs, 256, &plan, &err) && err.empty());
        assert(verify_arena_plan(reqs, plan, 256, &err));
        assert(plan.total_bytes == 6144u);
        assert(plan.slots[3].offset == 0u && plan.slots[4].offset == 512u);
    }

    // 5. 4 KiB and 64 KiB alignment constraints
    for (uint64_t align : {4096ull, 65536ull}) {
        const std::vector<VkArenaAllocReq> reqs = {
            {"x", 1000, 1, 0, 5},
            {"y", 2000, align, 0, 5},
            {"z", 3000, 256, 0, 5},
        };
        assert(plan_static_arena(reqs, align, &plan, &err) && err.empty());
        for (const auto& s : plan.slots) assert((s.offset % align) == 0u);
        assert(verify_arena_plan(reqs, plan, align, &err));
        assert(plan.total_bytes == 2u * align + 1000u);
    }

    // 6. Negative verify_arena_plan cases: overlap, unaligned, out-of-bounds, overflow
    {
        const std::vector<VkArenaAllocReq> reqs = {
            {"a", 1024, 256, 0, 2},
            {"b", 1024, 256, 2, 4}, // closed interval endpoint touches at t=2 -> overlaps
        };
        VkArenaPlan overlap_plan{1536u, {{0u, 1024u}, {512u, 1024u}}};
        assert(!verify_arena_plan(reqs, overlap_plan, 256, &err) && err.find("overlapping") != std::string::npos);

        VkArenaPlan unaligned_plan{2048u, {{0u, 1024u}, {1025u, 1024u}}};
        assert(!verify_arena_plan(reqs, unaligned_plan, 256, &err) && err.find("aligned") != std::string::npos);

        VkArenaPlan oob_plan{1024u, {{0u, 1024u}, {1024u, 1024u}}};
        assert(!verify_arena_plan(reqs, oob_plan, 256, &err) && err.find("exceeds") != std::string::npos);

        VkArenaPlan ovf_plan{std::numeric_limits<uint64_t>::max(), {{0u, 1024u}, {std::numeric_limits<uint64_t>::max() - 255u, 1024u}}};
        assert(!verify_arena_plan(reqs, ovf_plan, 256, &err));

        VkArenaPlan bad_size_plan{2048u, {{0u, 512u}, {1024u, 1024u}}};
        assert(!verify_arena_plan(reqs, bad_size_plan, 256, &err) && err.find("size") != std::string::npos);

        // Non-divisible alignment constraints: must satisfy BOTH req.align AND min_align (checked LCM).
        {
            uint64_t lcm = 0;
            assert(vk_lcm_u64(6u, 256u, &lcm) && lcm == 768u);
            assert(vk_lcm_u64(256u, 4096u, &lcm) && lcm == 4096u);
            assert(!vk_lcm_u64(0u, 256u, &lcm));
            assert(!vk_lcm_u64(std::numeric_limits<uint64_t>::max(), 2u, &lcm));

            const std::vector<VkArenaAllocReq> non_div = {
                {"a", 256u, 256u, 0, 1},
                {"b",  64u,   6u, 0, 1},
            };
            assert(plan_static_arena(non_div, 256u, &plan, &err) && err.empty());
            assert((plan.slots[1].offset % 6u) == 0u && (plan.slots[1].offset % 256u) == 0u);
            assert(plan.slots[1].offset == 768u);
            assert(verify_arena_plan(non_div, plan, 256u, &err));

            // Offset 256 is divisible by min_align (256) but NOT by req.align (6) -> must be rejected!
            VkArenaPlan bad_non_div{320u, {{0u, 256u}, {256u, 64u}}};
            assert(!verify_arena_plan(non_div, bad_non_div, 256u, &err) && err.find("req.align") != std::string::npos);

            // LCM overflow must be rejected cleanly
            const std::vector<VkArenaAllocReq> lcm_ovf = {
                {"ov", 64u, std::numeric_limits<uint64_t>::max(), 0, 1},
            };
            assert(!plan_static_arena(lcm_ovf, 2u, &plan, &err) && err.find("LCM overflow") != std::string::npos);
        }

        // Overflow inside plan_static_arena
        const std::vector<VkArenaAllocReq> huge = {
            {"h1", (std::numeric_limits<uint64_t>::max() / 2u) + 256u, 256, 0, 1},
            {"h2", (std::numeric_limits<uint64_t>::max() / 2u) + 256u, 256, 0, 1},
        };
        assert(!plan_static_arena(huge, 256, &plan, &err) && err.find("overflow") != std::string::npos);
    }

    // 7. Real ACE decoder graph footprint (reusing production make_ace_decoder_arena_reqs + per-block & mixed-mode budgets)
    constexpr uint64_t kOldFootprint = 616ull << 20;
    const uint64_t wino_pp = ace_ping_pong_bytes(true, kDefaultWinoScratchBytes);
    const uint64_t direct_pp = ace_ping_pong_bytes(false, 0u);

    // Winograd footprint <= 380 MiB (saves > 230 MiB vs 616 MiB)
    VkArenaPlan wino_plan;
    assert(plan_static_arena(make_ace_decoder_arena_reqs(wino_pp), kAcedecAlign, &wino_plan, &err) && err.empty());
    assert(wino_plan.total_bytes <= (380ull << 20));
    assert(kOldFootprint - wino_plan.total_bytes > (230ull << 20));

    // Direct footprint <= 372 MiB (saves > 240 MiB vs 616 MiB)
    VkArenaPlan direct_plan;
    assert(plan_static_arena(make_ace_decoder_arena_reqs(direct_pp), kAcedecAlign, &direct_plan, &err) && err.empty());
    assert(direct_plan.total_bytes <= (372ull << 20));
    assert(kOldFootprint - direct_plan.total_bytes > (240ull << 20));

    // Mixed-mode custom plan (Direct on b0..5, Winograd on b6..7 with exact peak scratch)
    {
        const uint64_t mixed_wino = std::max(
            std::max(wino_c1_strip_bytes(6, 17), wino_up_strip_bytes(6, 17)),
            std::max(wino_c1_strip_bytes(7, 8), wino_up_strip_bytes(7, 17))
        );
        const uint64_t mixed_pp = ace_ping_pong_bytes(true, mixed_wino);
        VkArenaPlan mixed_plan;
        assert(plan_static_arena(make_ace_decoder_arena_reqs(mixed_pp), kAcedecAlign, &mixed_plan, &err) && err.empty());
        assert(mixed_plan.total_bytes <= wino_plan.total_bytes);
    }

    // Verify per-block tensor byte sizes across all 8 ACE blocks fit within arena regions
    for (int i = 0; i < 8; ++i) {
        const auto& b = kAcedecBlocks[i];
        const uint64_t h = (i >= 3) ? 272ull : ((i == 2) ? 256ull : 128ull);
        const uint64_t w_dim = b.f_in;
        const uint64_t w_pad = w_dim + 6ull;
        const uint64_t sc_bytes = h * w_dim * b.c_out * 2ull;
        const uint64_t spad1_bytes = (h + 2ull) * w_pad * b.c_in * 2ull;
        const uint64_t spad2_bytes = (h + 2ull) * w_pad * b.c_out * 2ull;
        const uint64_t c1_bytes = h * w_dim * b.c_out * 2ull;
        const uint64_t h_up = h + 2ull - b.up_kh + 1ull;
        const uint64_t w_up = w_dim + 2ull - b.up_kw + 1ull;
        const uint64_t up_bytes = h_up * w_up * (b.c_out * b.st * b.sf) * 2ull;
        const uint64_t out_bytes = (h * b.st) * (w_dim * b.sf) * b.c_out * 2ull;
        assert(sc_bytes <= kAceScBytes);
        assert(spad1_bytes <= direct_pp && spad2_bytes <= direct_pp);
        assert(c1_bytes <= direct_pp && up_bytes <= direct_pp && out_bytes <= direct_pp);
        if (i >= 3) {
            assert(spad2_bytes <= kAceMaxWinoC1OutBytes);
        }
    }

    std::cout << "ACE arena Winograd=" << (wino_plan.total_bytes >> 20) << "MiB "
              << "Direct=" << (direct_plan.total_bytes >> 20) << "MiB "
              << "Old=" << (kOldFootprint >> 20) << "MiB\\n";
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{VK_DIR}", str(src), "-o", str(exe)], check=True)
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "ACE arena Winograd=378MiB Direct=370MiB Old=616MiB" in res.stdout, res.stdout
