#!/usr/bin/env bash
# Build standalone Android arm64-v8a Vulkan 1.2 FP16 Audio Decoder for ACE Music Flash.
# Links only standard Android NDK system libraries (libvulkan.so, libm.so, libdl.so, libc.so)
# with 16 KB ELF page alignment. Zero vendor SDKs.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
ndk="${ANDROID_NDK_HOME:-/opt/android-ndk-r29}"
glslc="${GLSLC:-$ndk/shader-tools/linux-x86_64/glslc}"
cxx="${CXX_aarch64_linux_android:-$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang++}"
readelf="${LLVM_READELF:-$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readelf}"

out_dir="${1:-$here/../../../../target/bird-flash/vk-build}"
mkdir -p "$out_dir/spv"

for comp in "$here"/shaders/*.comp; do
    base="$(basename "${comp%.comp}")"
    "$glslc" --target-env=vulkan1.2 -O "$comp" -o "$out_dir/spv/$base.spv"
done

python3 - "$out_dir/spv" "$out_dir/vk_shaders.h" <<'PY'
import struct
import sys
from pathlib import Path

spv_dir = Path(sys.argv[1])
hdr_path = Path(sys.argv[2])
names = sorted(p.stem for p in spv_dir.glob("*.spv"))
with hdr_path.open("w", encoding="utf-8") as f:
    f.write("#pragma once\n#include <cstdint>\n")
    for s in names:
        data = (spv_dir / f"{s}.spv").read_bytes()
        words = struct.unpack(f"<{len(data) // 4}I", data)
        f.write(f"static const uint32_t kSpv_{s}[] = {{\n")
        for i in range(0, len(words), 12):
            f.write("  " + ",".join(f"0x{w:08x}u" for w in words[i : i + 12]) + ",\n")
        f.write("};\n")
PY

"$cxx" -std=c++17 -O3 -Wall -Wextra -Werror -Wno-missing-field-initializers \
    -static-libstdc++ -Wl,-z,max-page-size=16384 \
    -I"$out_dir" "$here/vk_decoder.cpp" -o "$out_dir/vk_decoder" -lvulkan

echo "Built $out_dir/vk_decoder"
if [[ -x "$readelf" ]]; then
    "$readelf" -d "$out_dir/vk_decoder" | grep NEEDED
    "$readelf" -l "$out_dir/vk_decoder" | grep LOAD
fi
