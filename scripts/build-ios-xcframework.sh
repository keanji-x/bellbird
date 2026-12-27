#!/usr/bin/env bash
# Build BellbirdEngine.xcframework from crates/voice-ios (staticlib, zero dlopen).
#
# Host Xcode targets linking BellbirdEngine.xcframework should pass `-ObjC` (or
# `-force_load`) in OTHER_LDFLAGS so `+[BellbirdAppleBackendLoader load]` in
# `libvoice_ios.a` executes at app launch and registers `AppleAceModelFactory`.
# As a safeguard against dead-stripping, hosts may also call the idempotent
# `bellbird_register_apple_backends()` declared in `bellbird_apple.h` at launch.
#
# Usage:
#   ./scripts/build-ios-xcframework.sh [--with-sim] [--with-macos | --macos-only] [--out-dir <dir>] [--profile release|debug]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

WITH_SIM=0
WITH_MACOS=0
MACOS_ONLY=0
PROFILE="release"
OUT_DIR="${REPO_ROOT}/build/ios"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-sim)
            WITH_SIM=1
            shift
            ;;
        --with-macos)
            WITH_MACOS=1
            shift
            ;;
        --macos-only)
            MACOS_ONLY=1
            WITH_MACOS=1
            shift
            ;;
        --out-dir)
            [[ $# -ge 2 ]] || { echo "error: --out-dir requires a path" >&2; exit 2; }
            OUT_DIR="$2"
            shift 2
            ;;
        --profile)
            [[ $# -ge 2 ]] || { echo "error: --profile requires release or debug" >&2; exit 2; }
            PROFILE="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

case "${PROFILE}" in
    release)
        # Disable thin-LTO / stripping for static archives: Xcode Apple LLVM rejects
        # newer rustc LLVM bitcode and stripping drops Rust extern "C" exports.
        CARGO_PROFILE_ARGS=(
            --release
            --config 'profile.release.lto=false'
            --config 'profile.release.strip="none"'
        )
        ;;
    debug)
        CARGO_PROFILE_ARGS=()
        ;;
    *)
        echo "error: invalid --profile '${PROFILE}' (expected release or debug)" >&2
        exit 2
        ;;
esac

if [[ "${MACOS_ONLY}" -eq 1 && "${WITH_SIM}" -eq 1 ]]; then
    echo "error: --macos-only cannot be combined with --with-sim" >&2
    exit 2
fi

if [[ "${MACOS_ONLY}" -eq 0 ]]; then
    export IPHONEOS_DEPLOYMENT_TARGET="${IPHONEOS_DEPLOYMENT_TARGET:-18.0}"
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: build-ios-xcframework.sh must be run on macOS" >&2
    exit 1
fi

command -v cargo >/dev/null 2>&1 || { echo "error: cargo not found" >&2; exit 1; }
command -v nm >/dev/null 2>&1 || { echo "error: nm not found" >&2; exit 1; }
command -v xcodebuild >/dev/null 2>&1 || { echo "error: xcodebuild not found" >&2; exit 1; }
command -v rustup >/dev/null 2>&1 || { echo "error: rustup not found" >&2; exit 1; }

REQUIRED_TARGETS=()
if [[ "${MACOS_ONLY}" -eq 0 ]]; then
    REQUIRED_TARGETS+=("aarch64-apple-ios")
fi
if [[ "${WITH_SIM}" -eq 1 ]]; then
    REQUIRED_TARGETS+=("aarch64-apple-ios-sim")
fi
if [[ "${WITH_MACOS}" -eq 1 ]]; then
    REQUIRED_TARGETS+=("aarch64-apple-darwin")
fi

INSTALLED_TARGETS="$(rustup target list --installed)"
for tgt in "${REQUIRED_TARGETS[@]}"; do
    if ! grep -Fxq "${tgt}" <<<"${INSTALLED_TARGETS}"; then
        echo "error: Rust target '${tgt}' is not installed (run: rustup target add ${tgt})" >&2
        exit 1
    fi
done

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

# Exclusive staging directory so user files under $OUT_DIR (e.g. $OUT_DIR/headers) are never deleted.
STAGE_DIR="$(mktemp -d "${OUT_DIR}/.stage-XXXXXX")"
trap 'rm -rf "${STAGE_DIR}"' EXIT

HEADERS_DIR="${STAGE_DIR}/headers"
mkdir -p "${HEADERS_DIR}"
cp "${REPO_ROOT}/crates/voice-contract/include/voice_engine.h" "${HEADERS_DIR}/"
cp "${REPO_ROOT}/crates/voice-service/include/bellbird_bridge.h" "${HEADERS_DIR}/"
cp "${REPO_ROOT}/crates/voice-ios/include/bellbird_apple.h" "${HEADERS_DIR}/"
cat > "${HEADERS_DIR}/module.modulemap" <<'EOF'
module BellbirdEngine {
    header "voice_engine.h"
    header "bellbird_bridge.h"
    header "bellbird_apple.h"
    export *
}
EOF

TARGET_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}"
if [[ "${TARGET_DIR}" != /* ]]; then
    mkdir -p "${TARGET_DIR}"
    TARGET_DIR="$(cd "${TARGET_DIR}" && pwd)"
fi
IOS_LIB="${TARGET_DIR}/aarch64-apple-ios/${PROFILE}/libvoice_ios.a"

verify_exported_symbols() {
    local lib="$1"
    local syms
    # Ignore warnings/errors from rustup precompiled std members on stderr and avoid
    # SIGPIPE under `set -o pipefail` by capturing output before matching.
    syms="$(nm -gU "${lib}" 2>/dev/null || true)"
    for sym in \
        _voice_init_from_path \
        _bellbird_register_apple_backends \
        _bellbird_music_render_to_wav \
        _bellbird_music_stream_lyric_alignment_json \
        _bellbird_music_dsp_crossfade_pcm16 \
        _bellbird_music_dsp_fade_in_pcm16 \
        _bellbird_music_dsp_fade_out_pcm16 \
        _bellbird_music_dsp_check_pcm_health \
        _bellbird_music_write_wav_atomic; do
        if ! grep -Eq "(^|[[:space:]])${sym}$" <<<"${syms}"; then
            echo "error: ${lib} is missing required exported symbol '${sym}'" >&2
            exit 1
        fi
    done
}

XC_ARGS=()

if [[ "${MACOS_ONLY}" -eq 0 ]]; then
    echo "==> Building voice-ios for aarch64-apple-ios (${PROFILE}, IPHONEOS_DEPLOYMENT_TARGET=${IPHONEOS_DEPLOYMENT_TARGET})..."
    (
        cd "${REPO_ROOT}"
        cargo build -p voice-ios --target aarch64-apple-ios --target-dir "${TARGET_DIR}" ${CARGO_PROFILE_ARGS[@]+"${CARGO_PROFILE_ARGS[@]}"}
    )
    verify_exported_symbols "${IOS_LIB}"

    XC_ARGS+=(-library "${IOS_LIB}" -headers "${HEADERS_DIR}")
fi

if [[ "${WITH_SIM}" -eq 1 ]]; then
    SIM_LIB="${TARGET_DIR}/aarch64-apple-ios-sim/${PROFILE}/libvoice_ios.a"
    echo "==> Building voice-ios for aarch64-apple-ios-sim (${PROFILE}, IPHONEOS_DEPLOYMENT_TARGET=${IPHONEOS_DEPLOYMENT_TARGET})..."
    (
        cd "${REPO_ROOT}"
        cargo build -p voice-ios --target aarch64-apple-ios-sim --target-dir "${TARGET_DIR}" ${CARGO_PROFILE_ARGS[@]+"${CARGO_PROFILE_ARGS[@]}"}
    )
    verify_exported_symbols "${SIM_LIB}"
    XC_ARGS+=(-library "${SIM_LIB}" -headers "${HEADERS_DIR}")
fi

if [[ "${WITH_MACOS}" -eq 1 ]]; then
    export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"
    MACOS_LIB="${TARGET_DIR}/aarch64-apple-darwin/${PROFILE}/libvoice_ios.a"
    echo "==> Building voice-ios for aarch64-apple-darwin (${PROFILE}, MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET})..."
    (
        cd "${REPO_ROOT}"
        cargo build -p voice-ios --target aarch64-apple-darwin --target-dir "${TARGET_DIR}" ${CARGO_PROFILE_ARGS[@]+"${CARGO_PROFILE_ARGS[@]}"}
    )
    verify_exported_symbols "${MACOS_LIB}"
    XC_ARGS+=(-library "${MACOS_LIB}" -headers "${HEADERS_DIR}")
fi

XCFRAMEWORK_PATH="${OUT_DIR}/BellbirdEngine.xcframework"
rm -rf "${XCFRAMEWORK_PATH}"

echo "==> Creating ${XCFRAMEWORK_PATH}..."
xcodebuild -create-xcframework "${XC_ARGS[@]}" -output "${XCFRAMEWORK_PATH}"

echo "==> Done: ${XCFRAMEWORK_PATH}"
echo "    Reminder: host Xcode targets should pass -ObjC (or -force_load) in OTHER_LDFLAGS"
echo "    so +[BellbirdAppleBackendLoader load] auto-registers AppleAceModelFactory;"
echo "    alternatively call bellbird_register_apple_backends() (bellbird_apple.h) once at launch."
