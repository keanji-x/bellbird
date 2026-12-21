#!/usr/bin/env bash
# Build standalone Android arm64-v8a Vulkan 1.2 FP16 Audio Decoder (16 KB aligned, zero vendor SDKs).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
if [[ -z "${ANDROID_NDK_HOME:-}" || ! -d "${ANDROID_NDK_HOME}" ]]; then
    echo "ERROR: ANDROID_NDK_HOME must be set to an existing Android NDK directory" >&2
    exit 1
fi
ndk="$ANDROID_NDK_HOME"
glslc="${GLSLC:-$ndk/shader-tools/linux-x86_64/glslc}"
cxx="${CXX_aarch64_linux_android:-$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang++}"
readelf="${LLVM_READELF:-$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readelf}"
for t in "$glslc" "$cxx" "$readelf"; do
    [[ -x "$t" ]] || { echo "ERROR: required NDK tool missing/non-executable: $t" >&2; exit 1; }
done

out_dir="${1:-$here/../../../../target/bird-flash/vk-build}"
mkdir -p "$out_dir/spv"
for comp in "$here"/shaders/*.comp; do
    "$glslc" --target-env=vulkan1.2 -O "$comp" -o "$out_dir/spv/$(basename "${comp%.comp}").spv"
done

python3 - "$out_dir/spv" "$out_dir/vk_shaders.h" <<'PY'
import struct, sys
from pathlib import Path
spv_dir, hdr = Path(sys.argv[1]), Path(sys.argv[2])
names = sorted(p.stem for p in spv_dir.glob("*.spv"))
if len(names) != 8:
    raise SystemExit(f"ERROR: expected 8 SPIR-V shaders, found {len(names)}: {names}")
with hdr.open("w", encoding="utf-8") as f:
    f.write("#pragma once\n#include <cstdint>\n")
    for s in names:
        words = struct.unpack(f"<{len(d := (spv_dir / f'{s}.spv').read_bytes()) // 4}I", d)
        f.write(f"static const uint32_t kSpv_{s}[] = {{\n")
        for i in range(0, len(words), 12):
            f.write("  " + ",".join(f"0x{w:08x}u" for w in words[i : i + 12]) + ",\n")
        f.write("};\n")
PY

"$cxx" -std=c++17 -O3 -Wall -Wextra -Werror -Wno-missing-field-initializers \
    -static-libstdc++ -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384 \
    -I"$out_dir" -I"$here" "$here/vk_decoder.cpp" -o "$out_dir/vk_decoder" -lvulkan

python3 - "$readelf" "$out_dir/vk_decoder" <<'PY'
import re, subprocess, sys
readelf, binary = sys.argv[1], sys.argv[2]
allowed = {"libvulkan.so", "libm.so", "libdl.so", "libc.so"}
needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", subprocess.check_output([readelf, "-d", binary], text=True))
if not needed or (bad := [x for x in needed if x not in allowed]):
    raise SystemExit(f"ERROR: invalid DT_NEEDED in {binary}: needed={needed} bad={bad if needed else 'none'}")
loads = [l for l in subprocess.check_output([readelf, "-lW", binary], text=True).splitlines() if l.strip().startswith("LOAD ")]
if not loads:
    raise SystemExit(f"ERROR: no PT_LOAD segments in {binary}")
for l in loads:
    if int((tok := l.strip().split()[-1]), 16) < 0x4000:
        raise SystemExit(f"ERROR: PT_LOAD align {tok} < 0x4000 in: {l}")
print(f"Verified ELF {binary}: DT_NEEDED={needed}, PT_LOAD={len(loads)} (all >= 0x4000)")
PY
