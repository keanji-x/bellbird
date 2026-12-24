#!/usr/bin/env bash
# Mirrors the CI host `verify` job (Registry, Rust, Python & Plugin ABI v3) plus optional
# Android native build. Separate CI jobs cover Flutter (`flutter analyze && flutter test`)
# and Android JVM unit tests (`./gradlew :app:testDebugUnitTest`).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

echo "=== [1/9] Frozen C-ABI contract guard ==="
FROZEN_ABI_PATHS=(
  crates/voice-contract/
  crates/voice-hal/include/voice_accel_plugin.h
  tools/ace-flash/npu/vk_decoder/vk_ace_decoder.h
)
BASE_REF="${VERIFY_BASE_REF:-origin/main}"
if git rev-parse --verify --quiet "${BASE_REF}" >/dev/null; then
  git diff --exit-code "${BASE_REF}"...HEAD -- "${FROZEN_ABI_PATHS[@]}"
fi
git diff --exit-code HEAD -- "${FROZEN_ABI_PATHS[@]}"

echo ""
echo "=== [2/9] Architecture Constitution invariants ==="
check_zero_matches() {
  local label="$1"
  shift
  local rc=0
  grep "$@" && rc=0 || rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "ERROR: ${label}: forbidden match found" >&2
    exit 1
  elif [ "$rc" -ne 1 ]; then
    echo "ERROR: ${label}: grep failed with exit code ${rc} (missing or renamed path?)" >&2
    exit "$rc"
  fi
}

check_zero_matches "R2 (no core::arch/std::arch outside voice-hal)" \
  -rn 'core::arch\|std::arch' crates/ --exclude-dir=voice-hal
check_zero_matches "R5 (no prosody UI ghost in app/lib)" \
  -rn -i 'prosody' app/lib/
check_zero_matches "Pure-JVM music seam (no android.* imports)" \
  -rn 'import android\.' \
  app/android/app/src/main/kotlin/io/bellbird/tts/music/DualSlotPlaybackCoordinator.kt \
  app/android/app/src/main/kotlin/io/bellbird/tts/music/MusicSessionCache.kt \
  app/android/app/src/main/kotlin/io/bellbird/tts/music/StreamingStartGate.kt \
  app/android/app/src/main/kotlin/io/bellbird/tts/music/MusicSegmentPlaybackLoop.kt \
  app/android/app/src/main/kotlin/io/bellbird/tts/music/MusicStreamingEngine.kt
check_zero_matches "Pure-Dart continuation seam (no direct or transitive Flutter imports)" \
  -rnE 'package:flutter|dart:ui|music_radio_models' \
  app/lib/core/platform/models/music_playback_state.dart \
  app/lib/features/infinity_fm/player/music_radio_policy.dart \
  app/lib/features/infinity_fm/player/music_continuation_state.dart \
  app/lib/features/infinity_fm/player/endless_radio_scheduler.dart

echo ""
echo "=== [3/9] Shell script syntax check ==="
for s in \
  scripts/*.sh \
  app/scripts/build_native.sh \
  tools/detect-app/build.sh \
  plugins/voice-plugin-template/build.sh \
  plugins/voice-plugin-qnn/build.sh \
  plugins/voice-plugin-litert/build.sh \
  tools/ace-flash/npu/vk_decoder/build.sh \
  tools/resident/device-cancel.sh \
  tools/resident/soak-device.sh; do
  bash -n "$s"
done

echo ""
echo "=== [4/9] SoC registry, language registry & release catalog sync ==="
python3 scripts/gen_soc_arches_header.py --check
python3 scripts/gen_language_registry.py --check
python3 scripts/release_catalog.py --check

echo ""
echo "=== [5/9] Python unit tests ==="
PYTHONPATH=tools/qtts-packer pytest -q \
  tools/qtts-packer/tests \
  tools/qnn-locdit-export/test_compile_htp_offline.py \
  tools/qnn-locdit-export/test_model_recipe.py \
  tools/qnn-locdit-export/test_lm_prefill.py \
  tools/qnn-locdit-export/test_export_common.py \
  scripts/tests \
  tools/ming-export/test_ming_export.py \
  tools/litert-export/test_export_ming_litert.py \
  tools/ace-flash/npu/tests/test_pack_ace_qtts.py \
  tools/ace-flash/npu/tests/test_vk_decoder.py \
  tools/bellbird-prof/bellbird_prof/tests

echo ""
echo "=== [6/9] Rust clippy (-D warnings) ==="
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p voice-hal --features device-probe --all-targets -- -D warnings
cargo clippy -p voice-service --no-default-features --features kleidiai-backend --all-targets -- -D warnings
cargo check -p voice-service --no-default-features
cargo check -p voice-service --no-default-features --features voxcpm
cargo check -p voice-service --no-default-features --features ming
cargo check -p voice-service --no-default-features --features ace
cargo check --manifest-path tools/detect-app/native/Cargo.toml

echo ""
echo "=== [7/9] Rust workspace & device-probe tests ==="
cargo test --workspace
cargo test -p voice-hal --features device-probe
cargo test -p voice-service --no-default-features --features kleidiai-backend

echo ""
echo "=== [8/9] C++ QNN/LiteRT unit tests & ABI v3 template plugin verification ==="
WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/bellbird-verify.XXXXXX")"
trap 'rm -rf "${WORK_TMP}"' EXIT
CACHE_ID_BIN="${WORK_TMP}/test_cache_identity"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
  -Icrates/voice-hal/include \
  -Iplugins/voice-plugin-qnn \
  plugins/voice-plugin-qnn/test_cache_identity.cpp \
  -o "${CACHE_ID_BIN}"
"${CACHE_ID_BIN}"
CACHE_ID_NO_NRVO_BIN="${WORK_TMP}/test_cache_identity_no_nrvo"
g++ -std=c++17 -O0 -fno-elide-constructors -Wall -Wextra -Werror -pthread \
  -Icrates/voice-hal/include \
  -Iplugins/voice-plugin-qnn \
  plugins/voice-plugin-qnn/test_cache_identity.cpp \
  -o "${CACHE_ID_NO_NRVO_BIN}"
"${CACHE_ID_NO_NRVO_BIN}"
LITERT_TEST_BIN="${WORK_TMP}/test_litert_plugin"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
  -Icrates/voice-hal/include \
  -Iplugins/voice-plugin-litert \
  plugins/voice-plugin-litert/test_litert_plugin.cpp \
  -o "${LITERT_TEST_BIN}"
"${LITERT_TEST_BIN}"
./plugins/voice-plugin-template/build.sh --target host
cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --json
if [[ "${VERIFY_PLUGIN_EXECUTE:-0}" == "1" ]]; then
  cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --execute --json
fi

echo ""
echo "=== [9/9] Optional Android arm64-v8a build ==="
if [[ "${SKIP_ANDROID:-0}" == "1" ]]; then
  echo "Skipped (SKIP_ANDROID=1)"
else
  ./scripts/build-android.sh
fi
