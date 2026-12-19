#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

echo "=== [1/5] Python qtts-packer unit tests ==="
PYTHONPATH=tools/qtts-packer pytest tools/qtts-packer/tests -v

echo ""
echo "=== [2/5] Rust workspace unit tests ==="
cargo test --workspace

echo ""
echo "=== [3/5] Rust voice-service kleidiai-backend tests ==="
cargo test -p voice-service --no-default-features --features kleidiai-backend

echo ""
echo "=== [4/5] Cross-language .qtts -> Rust mmap + Online Repack E2E ==="
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli make-fixture \
    --work-dir "${TMP_DIR}/ckpt" \
    --output "${TMP_DIR}/fixture.qtts"
cargo run --release -p voice-cli -- inspect-qtts "${TMP_DIR}/fixture.qtts" --repack-dir "${TMP_DIR}/repack"
cargo run --release -p voice-cli -- inspect-qtts "${TMP_DIR}/fixture.qtts" --repack-dir "${TMP_DIR}/repack"

echo ""
echo "=== [5/5] Android arm64-v8a cross-compilation & C-ABI verification ==="
./scripts/build-android.sh
