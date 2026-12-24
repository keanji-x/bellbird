#!/usr/bin/env bash
set -euo pipefail

# Cross-compile Track A Voice Engine (`libvoice_engine.so` + `voice-cli`) for Android arm64-v8a.
#
# Environment overrides:
#   ANDROID_NDK_HOME  (default: /opt/android-ndk-r29)
#   ANDROID_API       (default: 31)
#   VOICE_BACKEND     (default: mock-backend; options: mock-backend, kleidiai-backend)
#   BUILD_PROFILE     (default: release; options: release, debug)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NDK_HOME="${ANDROID_NDK_HOME:-/opt/android-ndk-r29}"
ANDROID_API="${ANDROID_API:-31}"
VOICE_BACKEND="${VOICE_BACKEND:-mock-backend}"
BUILD_PROFILE="${BUILD_PROFILE:-release}"
TARGET="aarch64-linux-android"

TOOLCHAIN="${NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
CLANG="${TOOLCHAIN}/${TARGET}${ANDROID_API}-clang"
CLANGXX="${TOOLCHAIN}/${TARGET}${ANDROID_API}-clang++"
LLVM_AR="${TOOLCHAIN}/llvm-ar"
LLVM_NM="${TOOLCHAIN}/llvm-nm"
LLVM_READELF="${TOOLCHAIN}/llvm-readelf"
LLVM_STRIP="${TOOLCHAIN}/llvm-strip"

if [[ ! -x "${CLANG}" ]]; then
    echo "ERROR: Android NDK clang not found at ${CLANG}" >&2
    echo "Set ANDROID_NDK_HOME or ANDROID_API (current: ${NDK_HOME}, API ${ANDROID_API})." >&2
    exit 1
fi

if ! rustup target list --installed | grep -qx "${TARGET}"; then
    echo "ERROR: Rust target '${TARGET}' not installed. Run: rustup target add ${TARGET}" >&2
    exit 1
fi

export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${CLANG}"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_AR="${LLVM_AR}"
export CC_aarch64_linux_android="${CLANG}"
export CXX_aarch64_linux_android="${CLANGXX}"
export AR_aarch64_linux_android="${LLVM_AR}"
export RANLIB_aarch64_linux_android="${TOOLCHAIN}/llvm-ranlib"
export ANDROID_NDK_HOME="${NDK_HOME}"
export ANDROID_API="${ANDROID_API}"

PROFILE_FLAG=()
PROFILE_DIR="debug"
if [[ "${BUILD_PROFILE}" == "release" ]]; then
    PROFILE_FLAG=(--release)
    PROFILE_DIR="release"
fi

CARGO_HOME_DIR="${CARGO_HOME:-${HOME:+${HOME}/.cargo}}"
# In rustc, LATER --remap-path-prefix flags override earlier ones:
# keep HOME=/user FIRST so specific mappings placed AFTER it win.
REMAP_FLAGS=""
if [[ -n "${HOME:-}" && "${HOME}" != "/" ]]; then
    REMAP_FLAGS="--remap-path-prefix=${HOME}=/user"
fi
if [[ -n "${CARGO_HOME_DIR}" ]]; then
    REMAP_FLAGS="${REMAP_FLAGS:+${REMAP_FLAGS} }--remap-path-prefix=${CARGO_HOME_DIR}=/cargo"
fi
REMAP_FLAGS="${REMAP_FLAGS:+${REMAP_FLAGS} }--remap-path-prefix=${ROOT_DIR}=/src"
COMMON_RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }${REMAP_FLAGS} -C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,--build-id=sha1"
# In clang, EARLIER -ffile-prefix-map flags win:
# keep specific mappings FIRST and HOME=/user LAST.
CFLAGS_PREFIX="-ffile-prefix-map=${ROOT_DIR}=/src"
if [[ -n "${HOME:-}" && "${HOME}" != "/" ]]; then
    CFLAGS_PREFIX="${CFLAGS_PREFIX} -ffile-prefix-map=${HOME}=/user"
fi
export CFLAGS_aarch64_linux_android="${CFLAGS_PREFIX}"

echo "==> Building libvoice_engine.so (${TARGET}, API ${ANDROID_API}, backend=${VOICE_BACKEND}, profile=${BUILD_PROFILE})"
(
    cd "${ROOT_DIR}"
    RUSTFLAGS="${COMMON_RUSTFLAGS}" \
    cargo build \
        --target "${TARGET}" \
        "${PROFILE_FLAG[@]}" \
        -p voice-service \
        --no-default-features \
        --features "${VOICE_BACKEND}"
)

echo "==> Building voice-cli (${TARGET}, API ${ANDROID_API}, profile=${BUILD_PROFILE})"
(
    cd "${ROOT_DIR}"
    RUSTFLAGS="${COMMON_RUSTFLAGS}" \
    cargo build \
        --target "${TARGET}" \
        "${PROFILE_FLAG[@]}" \
        -p voice-cli
)

OUT_DIR="${CARGO_TARGET_DIR:-${ROOT_DIR}/target}/${TARGET}/${PROFILE_DIR}"
SO_PATH="${OUT_DIR}/libvoice_engine.so"
CLI_PATH="${OUT_DIR}/voice-cli"
DIST_DIR="${ROOT_DIR}/target/android-dist/arm64-v8a"
mkdir -p "${DIST_DIR}"
cp -f "${SO_PATH}" "${DIST_DIR}/libvoice_engine.so"
cp -f "${CLI_PATH}" "${DIST_DIR}/voice-cli"
cp -f "${ROOT_DIR}/crates/voice-contract/include/voice_engine.h" "${DIST_DIR}/voice_engine.h"

echo ""
echo "==> Artifact verification (${DIST_DIR})"
ls -lh "${DIST_DIR}/libvoice_engine.so" "${DIST_DIR}/voice-cli"

echo ""
echo "==> ELF machine, 16KB page alignment & dynamic dependencies (libvoice_engine.so)"
"${LLVM_READELF}" -h "${DIST_DIR}/libvoice_engine.so" | grep -E 'Class:|Machine:|Type:'
"${LLVM_READELF}" -d "${DIST_DIR}/libvoice_engine.so" | grep -E 'NEEDED|SONAME' || true

verify_16kb_alignment() {
    local bin="$1"
    local load_lines
    load_lines=$("${LLVM_READELF}" -l -W "${bin}" | awk '$1 == "LOAD"')
    echo "  LOAD segments ($(basename "${bin}")):"
    echo "${load_lines}" | sed 's/^/    /'
    local bad=0
    while read -r align; do
        [[ -z "${align}" ]] && continue
        if (( align < 0x4000 )); then
            echo "ERROR: $(basename "${bin}") has LOAD alignment ${align} < 0x4000 (16 KB)!" >&2
            bad=1
        fi
    done < <(echo "${load_lines}" | awk '{print $NF}')
    if [[ "${bad}" -ne 0 ]]; then
        exit 1
    fi
}

verify_16kb_alignment "${DIST_DIR}/libvoice_engine.so"
verify_16kb_alignment "${DIST_DIR}/voice-cli"

echo ""
echo "==> Checking private stream adapter and JNI separation"
engine_symbols=$("${LLVM_NM}" -D --defined-only "${DIST_DIR}/libvoice_engine.so" | awk '{print $3}')
for sym in \
    bellbird_stream_enable_audiobook \
    bellbird_list_style_presets_json \
    bellbird_supports_style_control \
    bellbird_synthesize_stream_with_control \
    bellbird_set_voices_dir \
    bellbird_supports_voice_cloning \
    bellbird_list_custom_voices_json \
    bellbird_create_voice_from_pcm \
    bellbird_delete_custom_voice \
    bellbird_rename_custom_voice \
    bellbird_synthesize_stream_with_intent; do
    if ! grep -qx "${sym}" <<<"$engine_symbols"; then
        echo "ERROR: Missing private adapter symbol '${sym}' in engine" >&2
        exit 1
    fi
done
if grep -q '^Java_' <<<"$engine_symbols"; then
    echo "ERROR: Unexpected Java_* JNI symbols in libvoice_engine.so" >&2
    exit 1
fi

echo "==> Exported voice_* C-ABI symbols"
EXPORTED_SYMS=$("${LLVM_NM}" -D --defined-only "${DIST_DIR}/libvoice_engine.so" | awk '$3 ~ /^voice_/ {print $3}' | sort)
echo "${EXPORTED_SYMS}"

REQUIRED_SYMS=(
    voice_cancel
    voice_cancel_token_free
    voice_cancel_token_new
    voice_free_string
    voice_init_from_fd
    voice_init_from_path
    voice_list_voices_json
    voice_notify_thermal_status
    voice_read_pcm_into
    voice_stream_free
    voice_synthesize_stream
)

MISSING=0
for sym in "${REQUIRED_SYMS[@]}"; do
    if ! echo "${EXPORTED_SYMS}" | grep -qx "${sym}"; then
        echo "ERROR: Missing required C-ABI symbol: ${sym}" >&2
        MISSING=1
    fi
done

if [[ "${MISSING}" -ne 0 ]]; then
    exit 1
fi

echo ""
echo "==> SUCCESS: All ${#REQUIRED_SYMS[@]} frozen C-ABI symbols verified in arm64-v8a libvoice_engine.so!"
echo "==> Output bundle: ${DIST_DIR}"
