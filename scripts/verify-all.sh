#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

echo "=== [1/8] Frozen C-ABI contract guard ==="
git diff --exit-code -- crates/voice-contract/

echo ""
echo "=== [2/8] Shell script syntax check ==="
for s in scripts/*.sh tools/detect-app/build.sh plugins/voice-plugin-template/build.sh; do
  bash -n "$s"
done

echo ""
echo "=== [3/8] SoC registry & release catalog sync ==="
python3 scripts/gen_soc_arches_header.py --check
python3 scripts/release_catalog.py --check

echo ""
echo "=== [4/8] Python unit tests ==="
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
  tools/ace-flash/npu/tests/test_vk_decoder.py

echo ""
echo "=== [5/8] Rust clippy (-D warnings) ==="
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p voice-hal --features device-probe --all-targets -- -D warnings
cargo clippy -p voice-service --no-default-features --features kleidiai-backend --all-targets -- -D warnings
cargo check --manifest-path tools/detect-app/native/Cargo.toml

echo ""
echo "=== [6/8] Rust workspace & device-probe tests ==="
cargo test --workspace
cargo test -p voice-hal --features device-probe
cargo test -p voice-service --no-default-features --features kleidiai-backend

echo ""
echo "=== [7/8] C++ cache_identity & ABI v3 template plugin verification ==="
WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/bellbird-verify.XXXXXX")"
trap 'rm -rf "${WORK_TMP}"' EXIT
CACHE_ID_BIN="${WORK_TMP}/test_cache_identity"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
  -Icrates/voice-hal/include \
  -Iplugins/voice-plugin-qnn \
  plugins/voice-plugin-qnn/test_cache_identity.cpp \
  -o "${CACHE_ID_BIN}"
"${CACHE_ID_BIN}"
./plugins/voice-plugin-template/build.sh --target host
cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --json
if [[ "${VERIFY_PLUGIN_EXECUTE:-0}" == "1" ]]; then
  cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --execute --json
fi

echo ""
echo "=== [8/8] Optional Android arm64-v8a build ==="
if [[ "${SKIP_ANDROID:-0}" == "1" ]]; then
  echo "Skipped (SKIP_ANDROID=1)"
else
  ./scripts/build-android.sh
fi
