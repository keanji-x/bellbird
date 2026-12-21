#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

echo "=== [1/7] Frozen C-ABI contract guard ==="
git diff --exit-code -- crates/voice-contract/

echo ""
echo "=== [2/7] Shell script syntax check ==="
for s in scripts/*.sh tools/detect-app/build.sh plugins/voice-plugin-template/build.sh; do
  bash -n "$s"
done

echo ""
echo "=== [3/7] SoC registry & release catalog sync ==="
python3 scripts/gen_soc_arches_header.py --check
python3 scripts/release_catalog.py --check

echo ""
echo "=== [4/7] Python unit tests ==="
PYTHONPATH=tools/qtts-packer pytest -q \
  tools/qtts-packer/tests \
  tools/qnn-locdit-export/test_compile_htp_offline.py \
  tools/qnn-locdit-export/test_model_recipe.py \
  tools/qnn-locdit-export/test_lm_prefill.py \
  tools/qnn-locdit-export/test_export_common.py \
  scripts/test_verify_npu_summary.py \
  scripts/test_release_catalog.py \
  scripts/test_device_guide_sync.py \
  scripts/test_bbpack.py \
  scripts/test_build_apk.py \
  scripts/test_docs_links.py \
  tools/ming-export/test_ming_export.py \
  tools/litert-export/test_export_ming_litert.py

echo ""
echo "=== [5/7] Rust clippy (-D warnings) ==="
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p voice-hal --features device-probe --all-targets -- -D warnings
cargo clippy -p voice-service --no-default-features --features kleidiai-backend --all-targets -- -D warnings

echo ""
echo "=== [6/7] Rust workspace & device-probe tests ==="
cargo test --workspace
cargo test -p voice-hal --features device-probe
cargo test -p voice-service --no-default-features --features kleidiai-backend

echo ""
echo "=== [7/7] Optional Android arm64-v8a build ==="
if [[ "${SKIP_ANDROID:-0}" == "1" ]]; then
  echo "Skipped (SKIP_ANDROID=1)"
else
  ./scripts/build-android.sh
fi
