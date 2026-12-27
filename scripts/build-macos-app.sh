#!/usr/bin/env bash
# Package BellbirdMac into a standalone macOS 15+ Bellbird.app bundle.
# Usage: ./scripts/build-macos-app.sh [--demo-only | --xcframework <path>] [--out <dir>] [--open]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEMO_ONLY=0
XCF_SRC=""
OUT_DIR="${REPO_ROOT}/build/macos"
OPEN_APP=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --demo-only) DEMO_ONLY=1; shift ;;
        --xcframework)
            [[ $# -ge 2 ]] || { echo "error: --xcframework requires a path" >&2; exit 2; }
            XCF_SRC="$2"; shift 2 ;;
        --out)
            [[ $# -ge 2 ]] || { echo "error: --out requires a directory" >&2; exit 2; }
            OUT_DIR="$2"; shift 2 ;;
        --open) OPEN_APP=1; shift ;;
        -h|--help) sed -n '2,3p' "$0"; exit 0 ;;
        *) echo "error: unknown argument: $1" >&2; exit 2 ;;
    esac
done

[[ "${DEMO_ONLY}" -eq 1 && -n "${XCF_SRC}" ]] && { echo "error: --demo-only cannot be combined with --xcframework" >&2; exit 2; }
[[ "$(uname -s)" == "Darwin" ]] || { echo "error: build-macos-app.sh must be run on macOS" >&2; exit 1; }
command -v swift >/dev/null 2>&1 || { echo "error: swift not found" >&2; exit 1; }

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
FRAMEWORKS_DIR="${REPO_ROOT}/apple/Frameworks"
XCF_DST="${FRAMEWORKS_DIR}/BellbirdEngine.xcframework"

install_xcframework() {
    local src="$1"
    [[ -d "${src}" ]] || { echo "error: xcframework not found: ${src}" >&2; exit 1; }
    src="$(cd -P "${src}" && pwd -P)"
    mkdir -p "${FRAMEWORKS_DIR}"
    local dst_parent
    dst_parent="$(cd -P "${FRAMEWORKS_DIR}" && pwd -P)"
    if [[ "${src}" != "${dst_parent}/BellbirdEngine.xcframework" ]]; then
        rm -rf "${XCF_DST}"
        cp -R "${src}" "${XCF_DST}"
    fi
}

if [[ "${DEMO_ONLY}" -eq 0 ]]; then
    if [[ -n "${XCF_SRC}" ]]; then
        install_xcframework "${XCF_SRC}"
    else
        "${SCRIPT_DIR}/build-ios-xcframework.sh" --macos-only --out-dir "${OUT_DIR}"
        install_xcframework "${OUT_DIR}/BellbirdEngine.xcframework"
    fi
fi

SWIFT_ARGS=(-c release --package-path "${REPO_ROOT}/apple" --product BellbirdMac)
if [[ "${DEMO_ONLY}" -eq 1 ]]; then
    echo "==> Building demo-only BellbirdMac (isolating native XCFramework via BELLBIRD_APPLE_DEMO_ONLY=1)..."
    BELLBIRD_APPLE_DEMO_ONLY=1 swift build "${SWIFT_ARGS[@]}"
    BIN_DIR="$(BELLBIRD_APPLE_DEMO_ONLY=1 swift build -c release --package-path "${REPO_ROOT}/apple" --show-bin-path)"
else
    if [[ -d "${XCF_DST}" ]]; then
        echo "==> Linking BellbirdEngine.xcframework with -ObjC (A6)..."
        SWIFT_ARGS+=(-Xlinker -ObjC)
    else
        echo "==> Building demo-only BellbirdMac (no BellbirdEngine.xcframework present)..."
    fi
    swift build "${SWIFT_ARGS[@]}"
    BIN_DIR="$(swift build -c release --package-path "${REPO_ROOT}/apple" --show-bin-path)"
fi
BIN_PATH="${BIN_DIR}/BellbirdMac"
[[ -x "${BIN_PATH}" ]] || { echo "error: built binary not found at ${BIN_PATH}" >&2; exit 1; }

APP_DIR="${OUT_DIR}/Bellbird.app"
rm -rf "${APP_DIR}"
mkdir -p "${APP_DIR}/Contents/MacOS"
cp "${BIN_PATH}" "${APP_DIR}/Contents/MacOS/BellbirdMac"
chmod +x "${APP_DIR}/Contents/MacOS/BellbirdMac"

cat > "${APP_DIR}/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
    <key>CFBundleDevelopmentRegion</key><string>en</string>
    <key>CFBundleDisplayName</key><string>Bellbird</string>
    <key>CFBundleExecutable</key><string>BellbirdMac</string>
    <key>CFBundleIdentifier</key><string>io.bellbird.infinityfm.mac</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>CFBundleName</key><string>Bellbird</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>0.1.0</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>LSMinimumSystemVersion</key><string>15.0</string>
    <key>NSHighResolutionCapable</key><true/>
</dict></plist>
EOF

echo "==> Packaged: ${APP_DIR}"
echo "    Launch:      open \"${APP_DIR}\""
echo "    Smoke check: \"${APP_DIR}/Contents/MacOS/BellbirdMac\" --smoke-check"
echo "    Optional env: BELLBIRD_MODEL_DIR, BELLBIRD_DATA_DIR, BELLBIRD_BBPACK_PUBKEY"
[[ "${OPEN_APP}" -eq 1 ]] && open "${APP_DIR}" || true
