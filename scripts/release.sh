#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="v1.0.0-beta.1"
TARGET="all"

usage() {
    cat <<'EOF'
Usage: scripts/release.sh [--version <ver>] [--target <voxcpm15|shell|all>]

Options:
  --version <ver>     Release version tag (default: v1.0.0-beta.1)
  --target <target>   Artifact target: voxcpm15 | shell | all (default: all)
  -h, --help          Show this help message

Environment overrides:
  FLUTTER_BIN         Flutter bin dir or flutter binary path (default: flutter on PATH)
  ANDROID_HOME        Android SDK root directory (or ANDROID_SDK_ROOT)
  CARGO_TARGET_DIR    Rust cross-compile target dir (default: /tmp/bellbird-android-target)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)
            VERSION="${2:-}"
            shift 2
            ;;
        --target)
            TARGET="${2:-}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -z "$VERSION" ]]; then
    echo "ERROR: --version must not be empty." >&2
    exit 1
fi

case "$TARGET" in
    voxcpm15|shell|all) ;;
    *)
        echo "ERROR: Invalid --target '$TARGET' (expected voxcpm15|shell|all)." >&2
        exit 1
        ;;
esac

# Resolve toolchains (respecting FLUTTER_BIN / ANDROID_HOME / ANDROID_SDK_ROOT overrides)
ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "$ANDROID_HOME" ]]; then
    echo "ERROR: ANDROID_HOME (or ANDROID_SDK_ROOT) is not set. Set it to your Android SDK root directory." >&2
    exit 1
fi
ANDROID_SDK_ROOT="${ANDROID_SDK_ROOT:-$ANDROID_HOME}"
export ANDROID_HOME ANDROID_SDK_ROOT

if [[ -n "${FLUTTER_BIN:-}" ]]; then
    if [[ -d "$FLUTTER_BIN" ]]; then
        FLUTTER_CMD="$FLUTTER_BIN/flutter"
        export PATH="$FLUTTER_BIN:$PATH"
    else
        FLUTTER_CMD="$FLUTTER_BIN"
        export PATH="$(dirname "$FLUTTER_BIN"):$PATH"
    fi
else
    FLUTTER_CMD="$(command -v flutter 2>/dev/null || true)"
fi

if [[ -z "$FLUTTER_CMD" || ! -x "$FLUTTER_CMD" ]]; then
    echo "ERROR: Flutter executable not found. Add 'flutter' to PATH or set FLUTTER_BIN." >&2
    exit 1
fi

BUILD_TOOLS_DIR="$(find "$ANDROID_HOME/build-tools" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort -V | tail -n 1 || true)"
if [[ -z "$BUILD_TOOLS_DIR" ]]; then
    echo "ERROR: No Android SDK build-tools found under $ANDROID_HOME/build-tools" >&2
    exit 1
fi

ZIPALIGN="$BUILD_TOOLS_DIR/zipalign"
APKSIGNER="$BUILD_TOOLS_DIR/apksigner"
if [[ ! -x "$ZIPALIGN" || ! -x "$APKSIGNER" ]]; then
    echo "ERROR: zipalign or apksigner missing in $BUILD_TOOLS_DIR" >&2
    exit 1
fi

ASSETS_DIR="$REPO_ROOT/app/android/app/src/main/assets"
JNILIBS_DIR="$REPO_ROOT/app/android/app/src/main/jniLibs/arm64-v8a"
MODELS_DIR="$REPO_ROOT/target/models"
OUT_DIR="$REPO_ROOT/dist/release/$VERSION"
BUILT_APK="$REPO_ROOT/app/build/app/outputs/flutter-apk/app-release.apk"
BUILD_NAME="${VERSION#v}"

STAGED_ASSET=""
STAGED_ASSET_ID=""
STAGED_TMP_DIR=""
STAGE_DIR=""

file_identity() {
    local path="$1"
    stat -c '%d:%i' "$path" 2>/dev/null || stat -f '%d:%i' "$path" 2>/dev/null
}

cleanup_assets() {
    if [[ -n "$STAGED_TMP_DIR" && -d "$STAGED_TMP_DIR" ]]; then
        rm -rf "$STAGED_TMP_DIR"
        STAGED_TMP_DIR=""
    fi
    if [[ -n "$STAGED_ASSET" ]]; then
        if [[ -n "$STAGED_ASSET_ID" && ( -e "$STAGED_ASSET" || -L "$STAGED_ASSET" ) ]]; then
            local current_id=""
            current_id="$(file_identity "$STAGED_ASSET" || true)"
            if [[ "$current_id" == "$STAGED_ASSET_ID" ]]; then
                rm -f "$STAGED_ASSET"
            else
                echo "WARN: Skipping cleanup of $STAGED_ASSET (file identity changed)." >&2
            fi
        fi
        STAGED_ASSET=""
        STAGED_ASSET_ID=""
    fi
}

cleanup_all() {
    cleanup_assets
    if [[ -n "$STAGE_DIR" && -d "$STAGE_DIR" ]]; then
        rm -rf "$STAGE_DIR"
        STAGE_DIR=""
    fi
}
trap cleanup_all EXIT

stage_model_exclusively() {
    local src_model="$1"
    local target_asset="$2"
    local target_dir
    target_dir="$(dirname "$target_asset")"

    # Hard-link first: record source identity before publishing so we never claim ownership
    # from the public target path; POSIX link(2) fails atomically with EEXIST if target exists.
    local src_id=""
    src_id="$(file_identity "$src_model")"
    if ln "$src_model" "$target_asset" 2>/dev/null; then
        STAGED_ASSET="$target_asset"
        STAGED_ASSET_ID="$src_id"
        return 0
    fi

    # Never overwrite or claim ownership of a pre-existing file or symlink.
    if [[ -e "$target_asset" || -L "$target_asset" ]]; then
        echo "ERROR: Refusing to overwrite existing asset: $target_asset" >&2
        return 1
    fi

    # Cross-filesystem fallback: copy into a private 0700 temp dir on the target filesystem,
    # then publish via atomic exclusive link(2) so target_asset is never opened with O_TRUNC.
    local tmp_dir=""
    tmp_dir="$(mktemp -d "$target_dir/.release-stage.XXXXXX")"
    STAGED_TMP_DIR="$tmp_dir"
    local tmp_copy="$tmp_dir/model.tmp"
    cp "$src_model" "$tmp_copy"
    local tmp_id=""
    tmp_id="$(file_identity "$tmp_copy")"
    if ! ln "$tmp_copy" "$target_asset" 2>/dev/null; then
        rm -rf "$tmp_dir"
        STAGED_TMP_DIR=""
        echo "ERROR: Refusing to overwrite concurrently created asset: $target_asset" >&2
        return 1
    fi
    STAGED_ASSET="$target_asset"
    STAGED_ASSET_ID="$tmp_id"
    rm -rf "$tmp_dir"
    STAGED_TMP_DIR=""
}

KEY_PROPERTIES="$REPO_ROOT/app/android/key.properties"
if [[ ! -f "$KEY_PROPERTIES" ]]; then
    echo "ERROR: Release signing config missing: $KEY_PROPERTIES (refusing debug fallback)." >&2
    echo "       Run scripts/gen-release-keystore.sh or configure key.properties first." >&2
    exit 1
fi

read_key_prop() {
    local key="$1"
    awk -F= -v k="$key" '$1 == k { sub(/^[^=]*=/, ""); gsub(/\r$/, ""); print; exit }' "$KEY_PROPERTIES"
}

# Pin EXPECTED_CERT_SHA256 in CI/release environments to enforce a specific release identity.
# Otherwise derive it from the configured keystore to verify build-signing consistency.
EXPECTED_CERT_SHA256="${EXPECTED_CERT_SHA256:-}"
if [[ -z "$EXPECTED_CERT_SHA256" ]]; then
    STORE_FILE="$(read_key_prop storeFile)"
    STORE_PASS="$(read_key_prop storePassword)"
    KEY_ALIAS="$(read_key_prop keyAlias)"
    if [[ -z "$STORE_FILE" || -z "$STORE_PASS" || -z "$KEY_ALIAS" ]]; then
        echo "ERROR: Incomplete signing properties in $KEY_PROPERTIES (need storeFile, storePassword, keyAlias)." >&2
        exit 1
    fi
    if [[ "$STORE_FILE" != /* ]]; then
        STORE_FILE="$REPO_ROOT/app/android/$STORE_FILE"
    fi
    if [[ ! -f "$STORE_FILE" ]]; then
        echo "ERROR: Release keystore file not found: $STORE_FILE" >&2
        exit 1
    fi
    KEYTOOL_CMD="${JAVA_HOME:+$JAVA_HOME/bin/keytool}"
    if [[ -z "$KEYTOOL_CMD" || ! -x "$KEYTOOL_CMD" ]]; then
        KEYTOOL_CMD="$(command -v keytool 2>/dev/null || true)"
    fi
    if [[ -n "$KEYTOOL_CMD" && -x "$KEYTOOL_CMD" ]]; then
        EXPECTED_CERT_SHA256="$(
            KEYTOOL_STOREPASS="$STORE_PASS" \
                "$KEYTOOL_CMD" -list -v -keystore "$STORE_FILE" -alias "$KEY_ALIAS" \
                -storepass:env KEYTOOL_STOREPASS 2>/dev/null \
                | awk '/SHA256:/ { gsub(/:/, "", $2); print tolower($2); exit }'
        )"
    fi
fi
if [[ -z "$EXPECTED_CERT_SHA256" ]]; then
    echo "ERROR: Could not derive expected release certificate SHA-256 (ensure keytool is on PATH or set EXPECTED_CERT_SHA256)." >&2
    exit 1
fi
EXPECTED_CERT_SHA256="$(tr '[:upper:]' '[:lower:]' <<< "${EXPECTED_CERT_SHA256//:/}")"

mkdir -p "$ASSETS_DIR" "$OUT_DIR"

check_no_stale_accel_assets() {
    local stale_dir=""
    for stale_dir in "$ASSETS_DIR/accel" "$ASSETS_DIR/htp"; do
        if [[ -e "$stale_dir" || -L "$stale_dir" ]]; then
            echo "ERROR: Unexpected stale accelerator assets found at $stale_dir. Remove it before running release.sh." >&2
            exit 1
        fi
    done
}
check_no_stale_accel_assets

echo "==> Bellbird Release Pipeline"
echo "    Version     : $VERSION (build-name=$BUILD_NAME)"
echo "    Target      : $TARGET"
echo "    Flutter     : $FLUTTER_CMD"
echo "    Android SDK : $ANDROID_HOME (build-tools: $(basename "$BUILD_TOOLS_DIR"))"
echo "    Output Dir  : $OUT_DIR"

echo ""
echo "==> [1/4] Building M7.1 kleidiai-backend libvoice_engine.so + libvoice_jni.so..."
RUSTC_WRAPPER="" \
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/bellbird-android-target}" \
CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" \
RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-2}" \
VOICE_BACKEND="kleidiai-backend" \
"$REPO_ROOT/app/scripts/build_native.sh"

build_apk_variant() {
    local variant_label="$1"
    local out_apk_name="$2"
    local src_model="${3:-}"
    local asset_name="${4:-}"

    cleanup_assets

    local existing_assets=()
    shopt -s nullglob
    existing_assets=("$ASSETS_DIR"/*.qtts)
    shopt -u nullglob
    if [[ ${#existing_assets[@]} -gt 0 ]]; then
        echo "ERROR: Pre-existing .qtts asset(s) found in $ASSETS_DIR: ${existing_assets[*]}. Move or remove them before running release.sh." >&2
        exit 1
    fi
    check_no_stale_accel_assets

    if [[ -n "$src_model" ]]; then
        if [[ ! -f "$src_model" ]]; then
            echo "ERROR: Required model file not found for '$variant_label': $src_model" >&2
            exit 1
        fi
        local target_asset="$ASSETS_DIR/$asset_name"
        echo ""
        echo "==> Staging model for [$variant_label]: $(basename "$src_model") -> assets/$asset_name"
        stage_model_exclusively "$src_model" "$target_asset"
    else
        echo ""
        echo "==> Building empty-shell APK [$variant_label] (no bundled .qtts)..."
    fi

    (
        cd "$REPO_ROOT/app"
        "$FLUTTER_CMD" build apk --release --target-platform android-arm64 --build-name="$BUILD_NAME"
    )

    if [[ ! -f "$BUILT_APK" ]]; then
        echo "ERROR: Expected APK not found at $BUILT_APK" >&2
        exit 1
    fi

    echo "==> Verifying 16KB page alignment (zipalign -c -P 16 4) for $out_apk_name..."
    "$ZIPALIGN" -c -P 16 4 "$BUILT_APK"

    echo "==> Verifying APK signature (apksigner verify) for $out_apk_name..."
    local cert_info=""
    cert_info="$("$APKSIGNER" verify --print-certs "$BUILT_APK")"
    echo "$cert_info"
    if grep -q 'CN=Android Debug' <<< "$cert_info"; then
        echo "ERROR: Refusing to package debug-signed APK ($out_apk_name)!" >&2
        exit 1
    fi
    local actual_sha256=""
    actual_sha256="$(awk '/Signer #1 certificate SHA-256 digest:/ { print tolower($NF); exit }' <<< "$cert_info")"
    if [[ -z "$actual_sha256" ]]; then
        echo "ERROR: Could not extract Signer #1 SHA-256 digest from apksigner output for $out_apk_name!" >&2
        exit 1
    fi
    if [[ "$actual_sha256" != "$EXPECTED_CERT_SHA256" ]]; then
        echo "ERROR: APK signer SHA-256 mismatch for $out_apk_name!" >&2
        echo "       Expected: $EXPECTED_CERT_SHA256" >&2
        echo "       Actual  : $actual_sha256" >&2
        exit 1
    fi

    cp -f "$BUILT_APK" "$OUT_DIR/$out_apk_name"
    cleanup_assets
    echo "==> Packaged: $OUT_DIR/$out_apk_name ($(du -h "$OUT_DIR/$out_apk_name" | awk '{print $1}'))"
}

echo ""
echo "==> [2/4] Building Release APK artifact(s)..."
if [[ "$TARGET" == "voxcpm15" || "$TARGET" == "all" ]]; then
    build_apk_variant \
        "voxcpm15" \
        "Bellbird-${VERSION}-voxcpm15-arm64.apk" \
        "$MODELS_DIR/voxcpm_1.5.qtts" \
        "voxcpm_1.5.qtts"
fi

if [[ "$TARGET" == "shell" || "$TARGET" == "all" ]]; then
    build_apk_variant \
        "shell" \
        "Bellbird-${VERSION}-shell-arm64.apk"
fi

echo ""
echo "==> [3/4] Bundling C-ABI native engine SDK tarball..."
ENGINE_SO="$JNILIBS_DIR/libvoice_engine.so"
ENGINE_H="$REPO_ROOT/crates/voice-contract/include/voice_engine.h"
ENGINE_TAR="$OUT_DIR/bellbird-engine-${VERSION}-arm64.tar.gz"
if [[ ! -f "$ENGINE_SO" || ! -f "$ENGINE_H" ]]; then
    echo "ERROR: Missing engine binary ($ENGINE_SO) or header ($ENGINE_H)" >&2
    exit 1
fi

STAGE_DIR="$(mktemp -d)"
mkdir -p "$STAGE_DIR/bellbird-engine-${VERSION}-arm64/lib/arm64-v8a" "$STAGE_DIR/bellbird-engine-${VERSION}-arm64/include"
cp -f "$ENGINE_SO" "$STAGE_DIR/bellbird-engine-${VERSION}-arm64/lib/arm64-v8a/libvoice_engine.so"
cp -f "$ENGINE_H" "$STAGE_DIR/bellbird-engine-${VERSION}-arm64/include/voice_engine.h"
tar -czf "$ENGINE_TAR" -C "$STAGE_DIR" "bellbird-engine-${VERSION}-arm64"
rm -rf "$STAGE_DIR"
STAGE_DIR=""
echo "==> Packaged: $ENGINE_TAR ($(du -h "$ENGINE_TAR" | awk '{print $1}'))"

echo ""
echo "==> [4/4] Generating SHA256SUMS.txt..."
(
    cd "$OUT_DIR"
    rm -f SHA256SUMS.txt
    shopt -s nullglob
    FILES=(Bellbird-*.apk bellbird-engine-*.tar.gz)
    if [[ ${#FILES[@]} -eq 0 ]]; then
        echo "ERROR: No release artifacts found in $OUT_DIR" >&2
        exit 1
    fi
    sha256sum "${FILES[@]}" > SHA256SUMS.txt
    cat SHA256SUMS.txt
)

echo ""
echo "==> Bellbird $VERSION release artifacts ready in $OUT_DIR"
ls -lh "$OUT_DIR"
