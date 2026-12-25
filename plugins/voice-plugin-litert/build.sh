#!/usr/bin/env bash
set -euo pipefail

# Build `libvoice_plugin_litert.so` (experimental Bellbird ABI v3 LiteRT plugin).
#
# Usage:
#   plugins/voice-plugin-litert/build.sh [--target android|host]
#
# Required environment (provide either LITERT_ROOT or LITERT_HEADERS_DIR + LITERT_LIBS_DIR):
#   LITERT_ROOT         Output directory produced by `scripts/fetch-litert-sdk.sh`
#   LITERT_HEADERS_DIR  Explicit path to LiteRT C headers (`litert/c/litert_compiled_model.h`)
#   LITERT_LIBS_DIR     Explicit path to target `libLiteRt.so`
#
# Optional overrides:
#   ANDROID_NDK_HOME (default: /opt/android-ndk-r29)
#   ANDROID_API      (default: 31)
#   OUT_DIR          (default: <repo>/target/plugins/{arm64-v8a|linux-x86_64})

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

TARGET="android"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET="${2:-}"
            shift 2
            ;;
        -h|--help)
            sed -n '3,16p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "${TARGET}" != "android" && "${TARGET}" != "host" ]]; then
    echo "ERROR: Invalid --target '${TARGET}' (expected 'android' or 'host')." >&2
    exit 2
fi

LITERT_HEADERS="${LITERT_HEADERS_DIR:-}"
LITERT_LIBS="${LITERT_LIBS_DIR:-}"
if [[ -n "${LITERT_ROOT:-}" ]]; then
    if [[ -z "${LITERT_HEADERS}" && -d "${LITERT_ROOT}/include" ]]; then
        LITERT_HEADERS="${LITERT_ROOT}/include"
    fi
    if [[ -z "${LITERT_LIBS}" ]]; then
        if [[ "${TARGET}" == "android" && -d "${LITERT_ROOT}/lib/arm64-v8a" ]]; then
            LITERT_LIBS="${LITERT_ROOT}/lib/arm64-v8a"
        elif [[ "${TARGET}" == "host" && -d "${LITERT_ROOT}/lib/linux-x86_64" ]]; then
            LITERT_LIBS="${LITERT_ROOT}/lib/linux-x86_64"
        fi
    fi
fi

if [[ -z "${LITERT_HEADERS}" || ! -f "${LITERT_HEADERS}/litert/c/litert_compiled_model.h" ]]; then
    echo "ERROR: Missing LiteRT C headers (expected litert/c/litert_compiled_model.h)." >&2
    echo "Run scripts/fetch-litert-sdk.sh --out-dir <dir> and set LITERT_ROOT or LITERT_HEADERS_DIR." >&2
    exit 1
fi
if [[ -z "${LITERT_LIBS}" || ! -f "${LITERT_LIBS}/libLiteRt.so" ]]; then
    echo "ERROR: Missing libLiteRt.so in LITERT_LIBS_DIR (${LITERT_LIBS:-unset})." >&2
    exit 1
fi

if [[ "${TARGET}" == "android" ]]; then
    NDK_HOME="${ANDROID_NDK_HOME:-/opt/android-ndk-r29}"
    ANDROID_API="${ANDROID_API:-31}"
    OUT_DIR="${OUT_DIR:-${REPO_ROOT}/target/plugins/arm64-v8a}"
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
        "-ffile-prefix-map=${LITERT_HEADERS}=/litert"
    )
    if [[ -n "${LITERT_ROOT:-}" ]]; then
        PREFIX_FLAGS+=("-ffile-prefix-map=${LITERT_ROOT}=/litert")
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
    EXTRA_LIBS=(-llog -ldl -lm)
    if [[ ! -x "${CXX}" ]]; then
        echo "ERROR: Android NDK clang++ not found at ${CXX}" >&2
        exit 1
    fi
else
    OUT_DIR="${OUT_DIR:-${REPO_ROOT}/target/plugins/linux-x86_64}"
    CXX="${CXX:-g++}"
    READELF="${READELF:-readelf}"
    NM="${NM:-nm}"
    STRIP="${STRIP:-strip}"
    ADDR2LINE="${ADDR2LINE:-addr2line}"
    DWARFDUMP="${DWARFDUMP:-$(command -v llvm-dwarfdump || true)}"
    # Keep specific mappings FIRST and HOME=/user LAST.
    PREFIX_FLAGS=(
        "-ffile-prefix-map=${REPO_ROOT}=/src"
        "-ffile-prefix-map=${LITERT_HEADERS}=/litert"
    )
    if [[ -n "${LITERT_ROOT:-}" ]]; then
        PREFIX_FLAGS+=("-ffile-prefix-map=${LITERT_ROOT}=/litert")
    fi
    if [[ -n "${TMPDIR:-}" ]]; then
        PREFIX_FLAGS+=("-ffile-prefix-map=${TMPDIR}=/tmp-build")
    fi
    if [[ -n "${HOME:-}" && "${HOME}" != "/" ]]; then
        PREFIX_FLAGS+=("-ffile-prefix-map=${HOME}=/user")
    fi
    EXTRA_LIBS=(-ldl -lm -lpthread)
fi

OUT_SO="${OUT_DIR}/libvoice_plugin_litert.so"
SYMBOLS_DIR="${SYMBOLS_DIR:-${OUT_DIR}/symbols}"
DEBUG_SO="${SYMBOLS_DIR}/libvoice_plugin_litert.so.debug"
mkdir -p "${OUT_DIR}" "${SYMBOLS_DIR}"

EXTRA_DEFS=()
if [[ -n "${LITERT_VERSION:-}" ]]; then
    if [[ ! "${LITERT_VERSION}" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?(-[A-Za-z0-9.-]+)?(\+[A-Za-z0-9.-]+)?$ ]]; then
        echo "ERROR: Invalid LITERT_VERSION '${LITERT_VERSION}'." >&2
        exit 1
    fi
    EXTRA_DEFS+=("-DVOICE_LITERT_SDK_VERSION=\"${LITERT_VERSION}\"")
fi

echo "[build] Compiling ${OUT_SO} (target=${TARGET}, 16KB page aligned, -Werror, build-id=sha1)..."
"${CXX}" \
    -std=c++17 \
    -O3 \
    -g1 \
    "${PREFIX_FLAGS[@]}" \
    "${EXTRA_DEFS[@]}" \
    -fPIC \
    -fvisibility=hidden \
    -fvisibility-inlines-hidden \
    -Wall -Wextra -Werror -Wno-unused-parameter \
    -I"${REPO_ROOT}/crates/voice-hal/include" \
    -I"${LITERT_HEADERS}" \
    -shared \
    -static-libstdc++ \
    -Wl,-soname,libvoice_plugin_litert.so \
    -Wl,-z,max-page-size=16384 \
    -Wl,-z,common-page-size=16384 \
    -Wl,--build-id=sha1 \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,--exclude-libs,ALL \
    -L"${LITERT_LIBS}" \
    "${SCRIPT_DIR}/voice_plugin_litert.cpp" \
    -lLiteRt \
    "${EXTRA_LIBS[@]}" \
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
if command -v "${ADDR2LINE}" >/dev/null 2>&1 || [[ -x "${ADDR2LINE}" ]]; then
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
    echo "ERROR: addr2line not found at ${ADDR2LINE}" >&2
    exit 1
fi
if [[ "${TARGET}" == "android" && ! -x "${DWARFDUMP}" ]]; then
    echo "ERROR: llvm-dwarfdump not found or not executable at ${DWARFDUMP}" >&2
    exit 1
fi
if [[ -n "${DWARFDUMP}" && -x "${DWARFDUMP}" ]]; then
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
fi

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

echo "[ok] ${OUT_SO} built and verified (target=${TARGET})."
