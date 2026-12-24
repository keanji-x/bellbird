#!/usr/bin/env bash
set -euo pipefail

# Build `libvoice_plugin_qnn.so` (Android arm64-v8a, 16 KB page-aligned, -Werror).
#
# Required environment (provide either ORT_ROOT or both ORT_HEADERS_DIR + ORT_LIBS_DIR):
#   ORT_ROOT         Directory containing `headers/` (or `include/`) and `libs/` (or `lib/`)
#   ORT_HEADERS_DIR  Explicit path to ONNX Runtime C/C++ headers (`onnxruntime_cxx_api.h`)
#   ORT_LIBS_DIR     Explicit path to Android arm64-v8a `libonnxruntime.so`
#
# Optional overrides:
#   ANDROID_NDK_HOME (default: /opt/android-ndk-r29)
#   ANDROID_API      (default: 31)
#   OUT_DIR          (default: <repo>/target/plugins/arm64-v8a)
#   VOICE_XIAOMI18_V85=1  Restricted Xiaomi 18 build, never set for universal releases

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

NDK_HOME="${ANDROID_NDK_HOME:-/opt/android-ndk-r29}"
ANDROID_API="${ANDROID_API:-31}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/target/plugins/arm64-v8a}"
OUT_SO="${OUT_DIR}/libvoice_plugin_qnn.so"

ORT_HEADERS="${ORT_HEADERS_DIR:-}"
ORT_LIBS="${ORT_LIBS_DIR:-}"
if [[ -n "${ORT_ROOT:-}" ]]; then
    if [[ -z "${ORT_HEADERS}" ]]; then
        if [[ -d "${ORT_ROOT}/headers" ]]; then
            ORT_HEADERS="${ORT_ROOT}/headers"
        elif [[ -d "${ORT_ROOT}/include" ]]; then
            ORT_HEADERS="${ORT_ROOT}/include"
        fi
    fi
    if [[ -z "${ORT_LIBS}" ]]; then
        if [[ -d "${ORT_ROOT}/libs" ]]; then
            ORT_LIBS="${ORT_ROOT}/libs"
        elif [[ -d "${ORT_ROOT}/lib" ]]; then
            ORT_LIBS="${ORT_ROOT}/lib"
        fi
    fi
fi

if [[ -z "${ORT_HEADERS}" || ! -f "${ORT_HEADERS}/onnxruntime_cxx_api.h" ]]; then
    echo "ERROR: Missing ONNX Runtime headers (expected onnxruntime_cxx_api.h)." >&2
    echo "Set ORT_ROOT or ORT_HEADERS_DIR + ORT_LIBS_DIR before running build.sh." >&2
    exit 1
fi
if [[ -z "${ORT_LIBS}" || ! -f "${ORT_LIBS}/libonnxruntime.so" ]]; then
    echo "ERROR: Missing Android arm64-v8a libonnxruntime.so in ORT_LIBS_DIR (${ORT_LIBS:-unset})." >&2
    echo "Set ORT_ROOT or ORT_HEADERS_DIR + ORT_LIBS_DIR before running build.sh." >&2
    exit 1
fi

TOOLCHAIN="${NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
CXX="${TOOLCHAIN}/aarch64-linux-android${ANDROID_API}-clang++"
READELF="${TOOLCHAIN}/llvm-readelf"
NM="${TOOLCHAIN}/llvm-nm"
STRIP="${TOOLCHAIN}/llvm-strip"
ADDR2LINE="${TOOLCHAIN}/llvm-addr2line"
DWARFDUMP="${TOOLCHAIN}/llvm-dwarfdump"
# In clang, EARLIER -ffile-prefix-map flags win:
# keep specific mappings FIRST and HOME=/user LAST.
PREFIX_FLAGS=(
    "-ffile-prefix-map=${REPO_ROOT}=/src"
    "-ffile-prefix-map=${ORT_HEADERS}=/ort"
)
if [[ -n "${ORT_ROOT:-}" ]]; then
    PREFIX_FLAGS+=("-ffile-prefix-map=${ORT_ROOT}=/ort")
fi
if [[ -n "${QNN_SDK_ROOT:-}" ]]; then
    PREFIX_FLAGS+=("-ffile-prefix-map=${QNN_SDK_ROOT}=/qnn")
fi
PREFIX_FLAGS+=(
    "-ffile-prefix-map=${TOOLCHAIN}=/toolchain"
    "-ffile-prefix-map=${NDK_HOME}=/ndk"
)
if [[ -n "${TMPDIR:-}" ]]; then
    PREFIX_FLAGS+=("-ffile-prefix-map=${TMPDIR}=/tmp-build")
fi
if [[ -n "${HOME:-}" && "${HOME}" != "/" ]]; then
    PREFIX_FLAGS+=("-ffile-prefix-map=${HOME}=/user")
fi

POLICY_FLAGS=()
case "${VOICE_XIAOMI18_V85:-0}" in
    0) ;;
    1) POLICY_FLAGS+=("-DVOICE_XIAOMI18_V85=1") ;;
    *) echo "ERROR: VOICE_XIAOMI18_V85 must be 0 or 1" >&2; exit 1 ;;
esac

if [[ ! -x "${CXX}" ]]; then
    echo "ERROR: Android NDK clang++ not found at ${CXX}" >&2
    exit 1
fi

echo "[check] Verifying voice_soc_arches.h sync with soc_registry.toml..."
python3 "${REPO_ROOT}/scripts/gen_soc_arches_header.py" --check

SYMBOLS_DIR="${SYMBOLS_DIR:-${OUT_DIR}/symbols}"
DEBUG_SO="${SYMBOLS_DIR}/libvoice_plugin_qnn.so.debug"
mkdir -p "${OUT_DIR}" "${SYMBOLS_DIR}"

echo "[build] Compiling ${OUT_SO} (API ${ANDROID_API}, 16KB page aligned, -Werror, build-id=sha1)..."
"${CXX}" \
    -std=c++17 \
    -O3 \
    -g1 \
    "${POLICY_FLAGS[@]}" \
    "${PREFIX_FLAGS[@]}" \
    -fPIC \
    -fvisibility=hidden \
    -fvisibility-inlines-hidden \
    -Wall -Wextra -Werror -Wno-unused-parameter \
    -I"${REPO_ROOT}/crates/voice-hal/include" \
    -I"${SCRIPT_DIR}" \
    -I"${SCRIPT_DIR}/src" \
    -I"${ORT_HEADERS}" \
    -shared \
    -static-libstdc++ \
    -Wl,-soname,libvoice_plugin_qnn.so \
    -Wl,-z,max-page-size=16384 \
    -Wl,-z,common-page-size=16384 \
    -Wl,--build-id=sha1 \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,--exclude-libs,ALL \
    -L"${ORT_LIBS}" \
    "${SCRIPT_DIR}/voice_plugin_qnn.cpp" \
    "${SCRIPT_DIR}/src/exec_stateless.cpp" \
    "${SCRIPT_DIR}/src/exec_kv.cpp" \
    "${SCRIPT_DIR}/src/exec_recurrent.cpp" \
    "${SCRIPT_DIR}/src/exec_kv_pair.cpp" \
    -lonnxruntime \
    -llog \
    -ldl \
    -lm \
    -o "${DEBUG_SO}"

cp -f "${DEBUG_SO}" "${OUT_SO}"
"${STRIP}" --strip-unneeded "${OUT_SO}"

echo ""
echo "[verify] GNU Build ID & symbolication:"
BID_S=$("${READELF}" -n "${OUT_SO}" | awk '/Build ID:/ && !found {print $3; found=1}')
BID_D=$("${READELF}" -n "${DEBUG_SO}" | awk '/Build ID:/ && !found {print $3; found=1}')
if [[ -z "${BID_S}" || "${BID_S}" != "${BID_D}" ]]; then
    echo "ERROR: Build ID missing or mismatch for ${OUT_SO} (stripped=${BID_S} debug=${BID_D})" >&2
    exit 1
fi
echo "  Build ID: ${BID_S}"
if [[ -x "${ADDR2LINE}" ]]; then
    PROBE_ADDR=$("${NM}" -D --defined-only "${OUT_SO}" | awk '$3 == "voice_accel_probe_v3" && !found {print $1; found=1}')
    if [[ -z "${PROBE_ADDR}" ]]; then
        echo "ERROR: voice_accel_probe_v3 not found in ${OUT_SO}" >&2
        exit 1
    fi
    A2L_OUT=$("${ADDR2LINE}" -e "${DEBUG_SO}" -f -C "0x${PROBE_ADDR}")
    RESOLVED=$(printf '%s\n' "${A2L_OUT}" | sed -n '1p')
    LOC=$(printf '%s\n' "${A2L_OUT}" | sed -n '2p')
    if [[ -z "${RESOLVED}" || "${RESOLVED}" == "??" || -z "${LOC}" || "${LOC}" == "??:0" || "${LOC}" == "?:0" || "${LOC}" == *":0" || "${LOC}" != *":"* ]]; then
        echo "ERROR: Failed to resolve valid file:line for voice_accel_probe_v3 (0x${PROBE_ADDR}) in ${DEBUG_SO} (sym='${RESOLVED}' loc='${LOC}')" >&2
        exit 1
    fi
    echo "  Symbolized voice_accel_probe_v3 (0x${PROBE_ADDR}) -> ${RESOLVED} @ ${LOC}"
else
    echo "ERROR: llvm-addr2line not found at ${ADDR2LINE}" >&2
    exit 1
fi
if [[ ! -x "${DWARFDUMP}" ]]; then
    echo "ERROR: llvm-dwarfdump not found or not executable at ${DWARFDUMP}" >&2
    exit 1
fi
# Exclude llvm-dwarfdump's own line-1 file-format header (which echoes the CLI path).
DWARF_LINE_RAW=$("${DWARFDUMP}" --debug-line "${DEBUG_SO}")
DWARF_LINE_OUT=$(printf '%s\n' "${DWARF_LINE_RAW}" | sed '1{/:[[:space:]]file format /d}')
AUDIT_REGEX='(/mnt/data2/|/home/'
if [[ -n "${HOME:-}" && "${HOME}" != "/" ]]; then
    HOME_ESC=$(printf '%s' "${HOME}" | sed 's/[][(){}.+*?^$|\\]/\\&/g')
    AUDIT_REGEX="${AUDIT_REGEX}|${HOME_ESC}"
fi
AUDIT_REGEX="${AUDIT_REGEX})"
GREP_RC=0
grep -E "${AUDIT_REGEX}" <<< "${DWARF_LINE_OUT}" >/dev/null || GREP_RC=$?
if [[ "${GREP_RC}" -eq 0 ]]; then
    echo "ERROR: Local filesystem path leaked into DWARF .debug_line of ${DEBUG_SO}" >&2
    exit 1
elif [[ "${GREP_RC}" -ne 1 ]]; then
    echo "ERROR: DWARF .debug_line path audit grep failed (rc=${GREP_RC}) for ${DEBUG_SO}" >&2
    exit 1
fi
echo "  DWARF .debug_line path audit: CLEAN"

echo ""
echo "[verify] File size:"
ls -lh "${OUT_SO}"

echo ""
echo "[verify] Exported dynamic symbols (nm -D --defined-only):"
EXPORTED=$("${NM}" -D --defined-only "${OUT_SO}" | awk '{print $3}')
echo "${EXPORTED}"
for req in voice_accel_probe_v3 voice_accel_open_v3 voice_accel_run_v3 voice_accel_close_v3 voice_accel_last_error_v3; do
    if ! grep -qx "${req}" <<< "${EXPORTED}"; then
        echo "ERROR: Missing required plugin symbol: ${req}" >&2
        exit 1
    fi
done

echo ""
echo "[verify] Dynamic dependencies (NEEDED / SONAME / RUNPATH):"
DYN_OUT=$("${READELF}" -d "${OUT_SO}")
echo "${DYN_OUT}" | grep -E "NEEDED|SONAME|RUNPATH|RPATH" || {
    echo "ERROR: Expected NEEDED/SONAME entries not found in ${OUT_SO}" >&2
    exit 1
}

echo ""
echo "[verify] Program headers (16KB / 0x4000 LOAD alignment check):"
LOAD_LINES=$("${READELF}" -l -W "${OUT_SO}" | awk '$1 == "LOAD"')
if [[ -z "${LOAD_LINES}" ]]; then
    echo "ERROR: No PT_LOAD segments found in ${OUT_SO}" >&2
    exit 1
fi
echo "${LOAD_LINES}"
while read -r align; do
    [[ -z "${align}" ]] && continue
    if (( align < 0x4000 )); then
        echo "ERROR: ${OUT_SO} has LOAD alignment ${align} < 0x4000 (16 KB)!" >&2
        exit 1
    fi
done < <(echo "${LOAD_LINES}" | awk '{print $NF}')

echo "[ok] ${OUT_SO} built and verified."
