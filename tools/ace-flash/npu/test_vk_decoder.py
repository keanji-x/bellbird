"""Unit tests for the Vulkan 1.2 ACE Flash decoder packer, tiling, and vk_caps.h."""

import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pack_decoder_vk import (
    BLOCK_SPECS,
    EXPECTED_SHAPES,
    MAGIC,
    REQUIRED_NAMES,
    pack_conv_weight,
    pack_linear_weight,
    pack_weights_dict,
    read_toc,
)

VK_DIR = Path(__file__).resolve().parent / "vk_decoder"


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
