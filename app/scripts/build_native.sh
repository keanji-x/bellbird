#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NDK="${ANDROID_NDK_HOME:-/opt/android-ndk-r29}"
ANDROID_API="${ANDROID_API:-31}"
VOICE_BACKEND="${VOICE_BACKEND:-kleidiai-backend}"
TOOLCHAIN="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
CLANG="$TOOLCHAIN/aarch64-linux-android${ANDROID_API}-clang"
CLANGXX="$TOOLCHAIN/aarch64-linux-android${ANDROID_API}-clang++"
AR="$TOOLCHAIN/llvm-ar"
RANLIB="$TOOLCHAIN/llvm-ranlib"
READELF="$TOOLCHAIN/llvm-readelf"
STRIP="$TOOLCHAIN/llvm-strip"
ADDR2LINE="$TOOLCHAIN/llvm-addr2line"

JNILIBS_DIR="$REPO_ROOT/app/android/app/src/main/jniLibs/arm64-v8a"
SYMBOLS_DIR="${SYMBOLS_DIR:-$JNILIBS_DIR/../symbols/arm64-v8a}"
mkdir -p "$JNILIBS_DIR" "$SYMBOLS_DIR"

sh_quote() {
  printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

CARGO_HOME_DIR="${CARGO_HOME:-${HOME}/.cargo}"
SEP=$'\x1f'
ENCODED_RUSTFLAGS=""
if [[ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]]; then
  ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS}"
elif [[ -n "${RUSTFLAGS:-}" ]]; then
  read -r -a _legacy_rustflags <<< "${RUSTFLAGS}"
  for _flag in "${_legacy_rustflags[@]}"; do
    ENCODED_RUSTFLAGS="${ENCODED_RUSTFLAGS:+${ENCODED_RUSTFLAGS}${SEP}}${_flag}"
  done
fi
for _flag in \
  "--remap-path-prefix=${REPO_ROOT}=/src" \
  "--remap-path-prefix=${CARGO_HOME_DIR}=/cargo" \
  "--remap-path-prefix=${HOME}=/home" \
  "--remap-path-prefix=${NDK}=/ndk" \
  "--remap-path-prefix=${TOOLCHAIN}=/toolchain" \
  "-C" \
  "link-arg=-Wl,-soname,libvoice_engine.so" \
  "-C" \
  "link-arg=-Wl,-z,max-page-size=16384" \
  "-C" \
  "link-arg=-Wl,--build-id=sha1"; do
  ENCODED_RUSTFLAGS="${ENCODED_RUSTFLAGS:+${ENCODED_RUSTFLAGS}${SEP}}${_flag}"
done
if [[ -n "${TMPDIR:-}" ]]; then
  ENCODED_RUSTFLAGS="${ENCODED_RUSTFLAGS}${SEP}--remap-path-prefix=${TMPDIR}=/tmp-build"
fi

CC_PREFIX_FLAGS="$(sh_quote "-ffile-prefix-map=${REPO_ROOT}=/src") $(sh_quote "-ffile-prefix-map=${HOME}=/home") $(sh_quote "-ffile-prefix-map=${NDK}=/ndk") $(sh_quote "-ffile-prefix-map=${TOOLCHAIN}=/toolchain")"
if [[ -n "${TMPDIR:-}" ]]; then
  CC_PREFIX_FLAGS="${CC_PREFIX_FLAGS} $(sh_quote "-ffile-prefix-map=${TMPDIR}=/tmp-build")"
fi
export CFLAGS_aarch64_linux_android="${CFLAGS_aarch64_linux_android:+${CFLAGS_aarch64_linux_android} }${CC_PREFIX_FLAGS}"
export CXXFLAGS_aarch64_linux_android="${CXXFLAGS_aarch64_linux_android:+${CXXFLAGS_aarch64_linux_android} }${CC_PREFIX_FLAGS}"

echo "==> [1/2] Building Rust libvoice_engine.so (aarch64-linux-android, backend=${VOICE_BACKEND}, 16KB aligned)..."
cd "$REPO_ROOT"
env -u RUSTFLAGS \
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CLANG" \
CARGO_TARGET_AARCH64_LINUX_ANDROID_AR="$AR" \
CC_aarch64_linux_android="$CLANG" \
CXX_aarch64_linux_android="$CLANGXX" \
AR_aarch64_linux_android="$AR" \
RANLIB_aarch64_linux_android="$RANLIB" \
ANDROID_NDK_HOME="$NDK" \
ANDROID_API="$ANDROID_API" \
CC_SHELL_ESCAPED_FLAGS=1 \
CARGO_PROFILE_RELEASE_DEBUG=line-tables-only \
CARGO_PROFILE_RELEASE_STRIP=none \
CARGO_ENCODED_RUSTFLAGS="$ENCODED_RUSTFLAGS" \
cargo build --release --target aarch64-linux-android -p voice-service --no-default-features --features "$VOICE_BACKEND"

TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
cp -f "$TARGET_DIR/aarch64-linux-android/release/libvoice_engine.so" "$SYMBOLS_DIR/libvoice_engine.so.debug"
cp -f "$TARGET_DIR/aarch64-linux-android/release/libvoice_engine.so" "$JNILIBS_DIR/libvoice_engine.so"
"$STRIP" --strip-unneeded "$JNILIBS_DIR/libvoice_engine.so"

echo "==> [2/2] Building C JNI bridge libvoice_jni.so (aarch64-linux-android, 16KB aligned)..."
"$CLANG" -shared -fPIC -O2 -g1 -Wall -Wextra -Werror \
  -ffile-prefix-map="${REPO_ROOT}=/src" \
  -ffile-prefix-map="${HOME}=/home" \
  -ffile-prefix-map="${NDK}=/ndk" \
  -ffile-prefix-map="${TOOLCHAIN}=/toolchain" \
  -I"$REPO_ROOT/crates/voice-contract/include" \
  -I"$REPO_ROOT/crates/voice-service/include" \
  "$REPO_ROOT/app/android/app/src/main/cpp/voice_jni.c" \
  -L"$JNILIBS_DIR" -lvoice_engine -llog \
  -Wl,-z,max-page-size=16384 \
  -Wl,--build-id=sha1 \
  -Wl,-z,defs -Wl,-soname,libvoice_jni.so \
  -o "$SYMBOLS_DIR/libvoice_jni.so.debug"
cp -f "$SYMBOLS_DIR/libvoice_jni.so.debug" "$JNILIBS_DIR/libvoice_jni.so"
"$STRIP" --strip-unneeded "$JNILIBS_DIR/libvoice_jni.so"

verify_16kb_alignment() {
  local bin="$1"
  local load_lines
  load_lines=$("$READELF" -l -W "$bin" | awk '$1 == "LOAD"')
  if [[ -z "${load_lines}" ]]; then
    echo "ERROR: No PT_LOAD segments found in $(basename "$bin")!" >&2
    exit 1
  fi
  echo "  LOAD segments ($(basename "$bin")):"
  echo "$load_lines" | sed 's/^/    /'
  local bad=0
  while read -r align; do
    [[ -z "$align" ]] && continue
    if (( align < 0x4000 )); then
      echo "ERROR: $(basename "$bin") has LOAD alignment ${align} < 0x4000 (16 KB)!" >&2
      bad=1
    fi
  done < <(echo "$load_lines" | awk '{print $NF}')
  if [[ "$bad" -ne 0 ]]; then
    exit 1
  fi
}

verify_build_id_and_symbolize() {
  local stripped="$1"
  local debug_so="$2"
  local known_sym="$3"
  local bid_s bid_d addr a2l_out resolved loc dwarfdump dwarf_out
  bid_s=$("$READELF" -n "$stripped" | awk '/Build ID:/ {print $3; exit}')
  bid_d=$("$READELF" -n "$debug_so" | awk '/Build ID:/ {print $3; exit}')
  if [[ -z "$bid_s" || "$bid_s" != "$bid_d" ]]; then
    echo "ERROR: Build ID mismatch or missing for $(basename "$stripped") (stripped=$bid_s debug=$bid_d)" >&2
    exit 1
  fi
  echo "  Build ID ($(basename "$stripped")): $bid_s"
  if [[ -x "$ADDR2LINE" ]]; then
    addr=$("$TOOLCHAIN/llvm-nm" -D --defined-only "$stripped" | awk -v s="$known_sym" '$3 == s {print $1; exit}')
    if [[ -z "$addr" ]]; then
      echo "ERROR: Symbol $known_sym not found in $stripped" >&2
      exit 1
    fi
    a2l_out=$("$ADDR2LINE" -e "$debug_so" -f -C "0x$addr")
    resolved=$(printf '%s\n' "$a2l_out" | sed -n '1p')
    loc=$(printf '%s\n' "$a2l_out" | sed -n '2p')
    if [[ -z "$resolved" || "$resolved" == "??" || -z "$loc" || "$loc" == "??:0" || "$loc" == "?:0" || "$loc" == *":0" || "$loc" != *":"* ]]; then
      echo "ERROR: llvm-addr2line failed to resolve valid file:line for $known_sym (0x$addr) in $debug_so (got sym='$resolved' loc='$loc')" >&2
      exit 1
    fi
    echo "  Symbolized $known_sym (0x$addr) -> $resolved @ $loc"
  else
    echo "ERROR: llvm-addr2line not found at $ADDR2LINE" >&2
    exit 1
  fi
  dwarfdump="$TOOLCHAIN/llvm-dwarfdump"
  if [[ -x "$dwarfdump" ]]; then
    # Exclude llvm-dwarfdump's own line-1 file-format header (which echoes the CLI path).
    dwarf_out=$("$dwarfdump" --debug-line "$debug_so" | sed '1{/:[[:space:]]file format /d}')
    if printf '%s\n' "$dwarf_out" | grep -E "(/mnt/data2/|/home/|${HOME})" >/dev/null; then
      echo "ERROR: Local filesystem path leaked into DWARF .debug_line of $debug_so" >&2
      exit 1
    fi
    echo "  DWARF .debug_line path audit ($(basename "$debug_so")): CLEAN"
  fi
}

echo "==> Verifying 16KB alignment, Build IDs, and symbols..."
verify_16kb_alignment "$JNILIBS_DIR/libvoice_engine.so"
verify_16kb_alignment "$JNILIBS_DIR/libvoice_jni.so"
verify_build_id_and_symbolize "$JNILIBS_DIR/libvoice_engine.so" "$SYMBOLS_DIR/libvoice_engine.so.debug" "voice_cancel_token_new"
verify_build_id_and_symbolize "$JNILIBS_DIR/libvoice_jni.so" "$SYMBOLS_DIR/libvoice_jni.so.debug" "Java_io_bellbird_tts_EngineBridge_nativeInstallBreadcrumb"
"$READELF" --dyn-syms -W "$JNILIBS_DIR/libvoice_jni.so" | grep "Java_io_bellbird_tts_EngineBridge_" | awk '{print $NF}' | sort
for jni_sym in \
  Java_io_bellbird_tts_EngineBridge_nativeInstallBreadcrumb \
  Java_io_bellbird_tts_EngineBridge_nativeObservation \
  Java_io_bellbird_tts_EngineBridge_nativeOpenSelfCheck \
  Java_io_bellbird_tts_EngineBridge_nativeEnableAudiobookBuffer \
  Java_io_bellbird_tts_EngineBridge_nativeListStylePresetsJson \
  Java_io_bellbird_tts_EngineBridge_nativeSupportsStyleControl \
  Java_io_bellbird_tts_EngineBridge_nativeSynthesizeStreamWithControl \
  Java_io_bellbird_tts_EngineBridge_nativeSetVoicesDir \
  Java_io_bellbird_tts_EngineBridge_nativeSupportsVoiceCloning \
  Java_io_bellbird_tts_EngineBridge_nativeListCustomVoicesJson \
  Java_io_bellbird_tts_EngineBridge_nativeCreateVoiceFromPcm \
  Java_io_bellbird_tts_EngineBridge_nativeDeleteCustomVoice \
  Java_io_bellbird_tts_EngineBridge_nativeRenameCustomVoice \
  Java_io_bellbird_tts_EngineBridge_nativeSynthesizeStreamWithIntent \
  Java_io_bellbird_tts_EngineBridge_nativeProsodySetConfig \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyLoadPath \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyLoadFd \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyUnload \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyStatusJson \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyInspectJson \
  Java_io_bellbird_tts_EngineBridge_nativeProsodyValidateFileJson; do
  "$TOOLCHAIN/llvm-nm" -D --defined-only "$JNILIBS_DIR/libvoice_jni.so" |
    awk '{print $3}' | grep -x "$jni_sym"
done
ls -lh "$JNILIBS_DIR"
