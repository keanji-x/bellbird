#!/usr/bin/env bash
# Build Android arm64-v8a Vulkan 1.2 FP16 Audio Decoder shared library + CLI (16 KB aligned, zero vendor SDKs).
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

spirv_val="${SPIRV_VAL:-$ndk/shader-tools/linux-x86_64/spirv-val}"
out_dir="${1:-$here/../../../../target/bird-flash/vk-build}"
mkdir -p "$out_dir/spv"
for comp in "$here"/shaders/*.comp; do
    spv="$out_dir/spv/$(basename "${comp%.comp}").spv"
    "$glslc" --target-env=vulkan1.2 -O "$comp" -o "$spv"
    if [[ -x "$spirv_val" ]]; then
        "$spirv_val" --target-env vulkan1.2 "$spv"
    fi
done

python3 - "$out_dir/spv" "$out_dir/vk_shaders.h" <<'PY'
import struct, sys
from pathlib import Path
spv_dir, hdr = Path(sys.argv[1]), Path(sys.argv[2])
names = sorted(p.stem for p in spv_dir.glob("*.spv"))
if len(names) != 14:
    raise SystemExit(f"ERROR: expected 14 SPIR-V shaders, found {len(names)}: {names}")
with hdr.open("w", encoding="utf-8") as f:
    f.write("#pragma once\n#include <cstdint>\n")
    for s in names:
        words = struct.unpack(f"<{len(d := (spv_dir / f'{s}.spv').read_bytes()) // 4}I", d)
        f.write(f"static const uint32_t kSpv_{s}[] = {{\n")
        for i in range(0, len(words), 12):
            f.write("  " + ",".join(f"0x{w:08x}u" for w in words[i : i + 12]) + ",\n")
        f.write("};\n")
PY

common_flags=(-std=c++17 -O3 -Wall -Wextra -Werror -Wno-missing-field-initializers -fPIC -fvisibility=hidden -I"$out_dir" -I"$here")
link_flags=(-static-libstdc++ -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384 -Wl,--exclude-libs,ALL -lvulkan)

"$cxx" "${common_flags[@]}" -c "$here/vk_decoder_lib.cpp" -o "$out_dir/vk_decoder_lib.o"
"$cxx" -shared -Wl,-soname,libvk_ace_decoder.so "$out_dir/vk_decoder_lib.o" -o "$out_dir/libvk_ace_decoder.so" "${link_flags[@]}"
"$cxx" "${common_flags[@]}" "$here/vk_decoder.cpp" "$out_dir/vk_decoder_lib.o" -o "$out_dir/vk_decoder" "${link_flags[@]}"

python3 - "$readelf" "$out_dir/libvk_ace_decoder.so" "$out_dir/vk_decoder" <<'PY'
import re, subprocess, sys

readelf, so_path, cli_path = sys.argv[1], sys.argv[2], sys.argv[3]
allowed = {"libvulkan.so", "libm.so", "libdl.so", "libc.so"}
expected_exports = {
    "vk_ace_decoder_abi_version",
    "vk_ace_decoder_open_memory",
    "vk_ace_decoder_decode_128",
    "vk_ace_decoder_close",
}

for binary in (so_path, cli_path):
    needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", subprocess.check_output([readelf, "-d", binary], text=True))
    if not needed or (bad := [x for x in needed if x not in allowed]):
        raise SystemExit(f"ERROR: invalid DT_NEEDED in {binary}: needed={needed} bad={bad if needed else 'none'}")
    loads = [l for l in subprocess.check_output([readelf, "-lW", binary], text=True).splitlines() if l.strip().startswith("LOAD ")]
    if not loads:
        raise SystemExit(f"ERROR: no PT_LOAD segments in {binary}")
    for l in loads:
        parts = l.strip().split()
        p_off, p_vaddr, p_align = int(parts[1], 16), int(parts[2], 16), int(parts[-1], 16)
        if p_align < 0x4000:
            raise SystemExit(f"ERROR: PT_LOAD align {parts[-1]} < 0x4000 in: {l}")
        if (p_off % 0x4000) != (p_vaddr % 0x4000):
            raise SystemExit(f"ERROR: PT_LOAD offset/vaddr not 16KB congruent in: {l}")
    print(f"Verified ELF {binary}: DT_NEEDED={needed}, PT_LOAD={len(loads)} (all >= 0x4000 and 16KB congruent)")

dynsyms = subprocess.check_output([readelf, "--dyn-syms", "-W", so_path], text=True)
defined = set()
for line in dynsyms.splitlines():
    parts = line.split()
    if len(parts) >= 8 and parts[6] != "UND" and parts[4] in ("GLOBAL", "WEAK"):
        if parts[3] != "FUNC":
            raise SystemExit(f"ERROR: exported dynamic symbol is not FUNC in {so_path}: {line}")
        defined.add(parts[7].split("@")[0])
if defined != expected_exports:
    raise SystemExit(f"ERROR: unexpected exported symbols in {so_path}: got={sorted(defined)} expected={sorted(expected_exports)}")
print(f"Verified FUNC exports in {so_path}: {sorted(defined)}")
PY
