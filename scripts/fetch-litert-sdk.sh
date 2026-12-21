#!/usr/bin/env bash
set -euo pipefail

# Reproducibly fetch and verify LiteRT C headers (google-ai-edge/LiteRT tag v<version>),
# Android arm64-v8a runtime .so libraries from Google Maven AARs, and optional host Linux
# x86_64 libLiteRt.so from the PyPI `ai-edge-litert==<version>` wheel.
#
# Usage:
#   scripts/fetch-litert-sdk.sh --out-dir <dir> [--version 2.5.0] [--aar-dir <dir>] [--with-host]
#
# Layout created under <out-dir>:
#   include/litert/c/...          LiteRT C headers + required transitive includes
#   lib/arm64-v8a/*.so            Extracted arm64-v8a runtime .so libraries (16 KB verified)
#   lib/linux-x86_64/libLiteRt.so Host runtime .so (when --with-host is passed)
#   cache/aars/*.aar              Downloaded AAR cache (unless --aar-dir is specified)
#   cache/wheels/*.whl            Downloaded wheel cache (when --with-host is passed)

VERSION="2.5.0"
OUT_DIR=""
AAR_DIR=""
WITH_HOST=0

usage() {
    cat <<'EOF'
Usage: scripts/fetch-litert-sdk.sh --out-dir <dir> [options]

Options:
  --out-dir <dir>    Destination SDK directory (required; never commit to git).
  --version <ver>    LiteRT release version (default: 2.5.0).
  --aar-dir <dir>    Reuse pre-downloaded Google Maven AARs from <dir>.
  --with-host        Also download Linux x86_64 libLiteRt.so from ai-edge-litert==<ver>.
  -h, --help         Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir)
            OUT_DIR="${2:-}"
            shift 2
            ;;
        --version)
            VERSION="${2:-}"
            shift 2
            ;;
        --aar-dir)
            AAR_DIR="${2:-}"
            shift 2
            ;;
        --with-host)
            WITH_HOST=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${OUT_DIR}" ]]; then
    echo "ERROR: --out-dir is required." >&2
    usage >&2
    exit 2
fi

if [[ ! "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "ERROR: Invalid version '${VERSION}' (expected X.Y.Z)." >&2
    exit 2
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

TMP_BASE="${TMPDIR:-${OUT_DIR}/.tmp}"
mkdir -p "${TMP_BASE}"

EFFECTIVE_AAR_DIR="${AAR_DIR:-${OUT_DIR}/cache/aars}"
if [[ -n "${AAR_DIR}" ]]; then
    EFFECTIVE_AAR_DIR="$(cd "${AAR_DIR}" && pwd)"
else
    mkdir -p "${EFFECTIVE_AAR_DIR}"
fi

INCLUDE_DIR="${OUT_DIR}/include"
ANDROID_LIB_DIR="${OUT_DIR}/lib/arm64-v8a"
HOST_LIB_DIR="${OUT_DIR}/lib/linux-x86_64"
mkdir -p "${INCLUDE_DIR}" "${ANDROID_LIB_DIR}"

MAVEN_BASE="https://dl.google.com/dl/android/maven2/com/google/ai/edge/litert"
AAR_ARTIFACTS=(
    "litert"
    "litert-gpu"
    "litert-npu-runtime-mediatek"
    "litert-npu-runtime-google-tensor"
)

echo "==> [1/4] Fetching/verifying Google Maven AARs (LiteRT ${VERSION})..."
for artifact in "${AAR_ARTIFACTS[@]}"; do
    aar_name="${artifact}-${VERSION}.aar"
    aar_path="${EFFECTIVE_AAR_DIR}/${aar_name}"
    if [[ ! -f "${aar_path}" ]]; then
        if [[ -n "${AAR_DIR}" ]]; then
            echo "ERROR: Missing expected AAR in --aar-dir: ${aar_path}" >&2
            exit 1
        fi
        url="${MAVEN_BASE}/${artifact}/${VERSION}/${aar_name}"
        tmp_aar="${TMP_BASE}/${aar_name}.part"
        echo "    Downloading ${url}"
        curl -fSL --retry 3 --retry-delay 2 "${url}" -o "${tmp_aar}"
        mv -f "${tmp_aar}" "${aar_path}"
    else
        echo "    Using cached ${aar_path}"
    fi
done

echo "==> [2/4] Extracting arm64-v8a runtime .so libraries..."
python3 - "${EFFECTIVE_AAR_DIR}" "${VERSION}" "${ANDROID_LIB_DIR}" <<'PY'
import pathlib, stat, sys, zipfile

aar_dir = pathlib.Path(sys.argv[1])
version = sys.argv[2]
out_dir = pathlib.Path(sys.argv[3])

expected = {
    f"litert-{version}.aar": ["jni/arm64-v8a/libLiteRt.so"],
    f"litert-gpu-{version}.aar": ["jni/arm64-v8a/libLiteRtClGlAccelerator.so"],
    f"litert-npu-runtime-mediatek-{version}.aar": [
        "jni/arm64-v8a/libLiteRtDispatch_MediaTek.so",
        "jni/arm64-v8a/libLiteRtCompilerPlugin_MediaTek.so",
    ],
    f"litert-npu-runtime-google-tensor-{version}.aar": [
        "jni/arm64-v8a/libLiteRtDispatch_GoogleTensor.so",
        "jni/arm64-v8a/libLiteRtCompilerPlugin_google_tensor.so",
    ],
}

extracted = []
for aar_name, members in expected.items():
    aar_path = aar_dir / aar_name
    if not aar_path.is_file() or aar_path.is_symlink():
        raise SystemExit(f"ERROR: AAR missing or symlink: {aar_path}")
    with zipfile.ZipFile(aar_path, "r") as zf:
        names = set(zf.namelist())
        for member in members:
            if member not in names:
                raise SystemExit(f"ERROR: {aar_name} missing expected entry {member}")
            dst = out_dir / pathlib.Path(member).name
            data = zf.read(member)
            if not data:
                raise SystemExit(f"ERROR: Empty entry {member} in {aar_name}")
            dst.write_bytes(data)
            dst.chmod(0o644)
            extracted.append(dst.name)

# Verify ELF64 AArch64 + 16 KB (0x4000) PT_LOAD alignment without external tools.
import struct
EM_AARCH64 = 183
PT_LOAD = 1
for name in extracted:
    p = out_dir / name
    buf = p.read_bytes()
    if len(buf) < 64 or buf[:4] != b"\x7fELF" or buf[4] != 2 or buf[5] != 1:
        raise SystemExit(f"ERROR: {p} is not little-endian ELF64")
    e_machine = struct.unpack_from("<H", buf, 18)[0]
    e_phoff = struct.unpack_from("<Q", buf, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", buf, 54)
    if e_machine != EM_AARCH64:
        raise SystemExit(f"ERROR: {p} e_machine={e_machine} != EM_AARCH64 ({EM_AARCH64})")
    loads = 0
    min_align = None
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type = struct.unpack_from("<I", buf, off)[0]
        if p_type == PT_LOAD:
            p_align = struct.unpack_from("<Q", buf, off + 48)[0]
            loads += 1
            min_align = p_align if min_align is None else min(min_align, p_align)
    if loads == 0 or min_align is None or min_align < 0x4000:
        raise SystemExit(
            f"ERROR: {p} PT_LOAD alignment {hex(min_align or 0)} < 0x4000 (16 KB)!"
        )
    print(f"    [ok] {name:44s} {len(buf):>9d} bytes  PT_LOAD={loads}  min_align={hex(min_align)}")
PY

echo "==> [3/4] Fetching LiteRT v${VERSION} C headers + transitive includes..."
python3 - "${VERSION}" "${INCLUDE_DIR}" <<'PY'
import collections, json, pathlib, re, sys, urllib.error, urllib.request

version = sys.argv[1]
inc_dir = pathlib.Path(sys.argv[2])
tag = f"v{version}"
raw_base = f"https://raw.githubusercontent.com/google-ai-edge/LiteRT/{tag}"
api_base = "https://api.github.com/repos/google-ai-edge/LiteRT/contents"

HEADERS = {"User-Agent": "bellbird-fetch-litert-sdk"}

def http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()

def list_headers_in(repo_dir: str) -> list[str]:
    url = f"{api_base}/{repo_dir}?ref={tag}"
    data = json.loads(http_get(url).decode("utf-8"))
    out = []
    for item in data:
        if item.get("type") == "file" and item["name"].endswith(".h"):
            out.append(f"{repo_dir}/{item['name']}")
    return sorted(out)

seed_headers = [
    "litert/c/litert_any.h",
    "litert/c/litert_builder.h",
    "litert/c/litert_common.h",
    "litert/c/litert_compiled_model.h",
    "litert/c/litert_custom_op_kernel.h",
    "litert/c/litert_custom_tensor_buffer.h",
    "litert/c/litert_environment.h",
    "litert/c/litert_environment_options.h",
    "litert/c/litert_event.h",
    "litert/c/litert_event_type.h",
    "litert/c/litert_gl_types.h",
    "litert/c/litert_layout.h",
    "litert/c/litert_metrics.h",
    "litert/c/litert_model.h",
    "litert/c/litert_model_types.h",
    "litert/c/litert_op_code.h",
    "litert/c/litert_op_options.h",
    "litert/c/litert_op_resolver.h",
    "litert/c/litert_opaque_options.h",
    "litert/c/litert_opencl_types.h",
    "litert/c/litert_options.h",
    "litert/c/litert_platform_support.h",
    "litert/c/litert_profiler.h",
    "litert/c/litert_profiler_event.h",
    "litert/c/litert_profiler_types.h",
    "litert/c/litert_tensor_buffer.h",
    "litert/c/litert_tensor_buffer_requirements.h",
    "litert/c/litert_tensor_buffer_types.h",
    "litert/c/litert_webgpu_types.h",
]
try:
    for sub in ("litert/c", "litert/c/internal", "litert/c/options"):
        for h in list_headers_in(sub):
            if h not in seed_headers:
                seed_headers.append(h)
except Exception as exc:
    print(f"    [warn] GitHub API listing unavailable ({exc}); falling back to seed + transitive scan")

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
queue = collections.deque(seed_headers)
seen = set()
fetched = 0
cached = 0
missing_optional = []

while queue:
    rel = queue.popleft()
    if rel in seen:
        continue
    seen.add(rel)
    if ".." in pathlib.PurePosixPath(rel).parts or rel.startswith("/"):
        continue
    dst = inc_dir / rel
    if dst.is_file() and dst.stat().st_size > 0:
        text = dst.read_text(encoding="utf-8", errors="replace")
        cached += 1
    else:
        url = f"{raw_base}/{rel}"
        try:
            raw = http_get(url)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                missing_optional.append(rel)
                continue
            raise
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)
        text = raw.decode("utf-8", errors="replace")
        fetched += 1

    for inc in INCLUDE_RE.findall(text):
        if inc.startswith(("litert/", "tflite/", "tensorflow/lite/")):
            queue.append(inc)

# Synthesize CMake-generated `litert/build_common/build_config.h` if absent in source tag.
build_cfg = inc_dir / "litert" / "build_common" / "build_config.h"
if not build_cfg.is_file():
    build_cfg.parent.mkdir(parents=True, exist_ok=True)
    build_cfg.write_text(
        "#ifndef LITERT_BUILD_COMMON_BUILD_CONFIG_H_\n"
        "#define LITERT_BUILD_COMMON_BUILD_CONFIG_H_\n"
        "#define LITERT_BUILD_CONFIG_DISABLE_GPU 0\n"
        "#define LITERT_BUILD_CONFIG_DISABLE_NPU 0\n"
        "#endif  // LITERT_BUILD_COMMON_BUILD_CONFIG_H_\n",
        encoding="utf-8",
    )
    missing_optional = [m for m in missing_optional if m != "litert/build_common/build_config.h"]

required_headers = [
    "litert/build_common/build_config.h",
    "litert/c/litert_any.h",
    "litert/c/litert_common.h",
    "litert/c/litert_compiled_model.h",
    "litert/c/litert_environment.h",
    "litert/c/litert_environment_options.h",
    "litert/c/litert_model.h",
    "litert/c/litert_model_types.h",
    "litert/c/litert_options.h",
    "litert/c/litert_tensor_buffer.h",
    "litert/c/litert_tensor_buffer_requirements.h",
    "litert/c/litert_tensor_buffer_types.h",
]
for req in required_headers:
    if not (inc_dir / req).is_file():
        raise SystemExit(f"ERROR: Required LiteRT header missing after fetch: {inc_dir / req}")

print(f"    [ok] Headers ready: {fetched} fetched, {cached} cached ({len(missing_optional)} optional missing)")
if missing_optional:
    print(f"    [note] Unresolved transitive headers (may be optional/unused): {missing_optional[:10]}")
PY

if [[ "${WITH_HOST}" -eq 1 ]]; then
    echo "==> [4/4] Fetching host Linux x86_64 libLiteRt.so (ai-edge-litert==${VERSION})..."
    WHEEL_CACHE="${OUT_DIR}/cache/wheels"
    mkdir -p "${WHEEL_CACHE}" "${HOST_LIB_DIR}"
    python3 - "${VERSION}" "${WHEEL_CACHE}" "${HOST_LIB_DIR}" <<'PY'
import json, pathlib, stat, sys, urllib.request, zipfile

version = sys.argv[1]
wheel_cache = pathlib.Path(sys.argv[2])
host_lib_dir = pathlib.Path(sys.argv[3])

py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
req = urllib.request.Request(
    f"https://pypi.org/pypi/ai-edge-litert/{version}/json",
    headers={"User-Agent": "bellbird-fetch-litert-sdk"},
)
with urllib.request.urlopen(req, timeout=30) as resp:
    meta = json.loads(resp.read().decode("utf-8"))

candidates = [
    u for u in meta.get("urls", [])
    if u.get("filename", "").endswith(".whl")
    and "manylinux" in u["filename"]
    and "x86_64" in u["filename"]
]
if not candidates:
    raise SystemExit(f"ERROR: No manylinux x86_64 wheel found for ai-edge-litert=={version}")

chosen = next((u for u in candidates if py_tag in u["filename"]), candidates[0])
whl_path = wheel_cache / chosen["filename"]
if not whl_path.is_file():
    print(f"    Downloading {chosen['filename']}")
    urllib.request.urlretrieve(chosen["url"], whl_path)
else:
    print(f"    Using cached {whl_path}")

found_libs = []
with zipfile.ZipFile(whl_path, "r") as zf:
    for name in zf.namelist():
        base = pathlib.PurePosixPath(name).name
        if base == "libLiteRt.so" or (base.startswith("libLiteRt") and base.endswith(".so")):
            data = zf.read(name)
            dst = host_lib_dir / base
            dst.write_bytes(data)
            dst.chmod(0o644)
            found_libs.append((base, len(data)))

if not any(name == "libLiteRt.so" for name, _ in found_libs):
    raise SystemExit(f"ERROR: Wheel {whl_path.name} did not contain libLiteRt.so (found: {found_libs})")

for name, sz in sorted(found_libs):
    print(f"    [ok] host {name:40s} {sz:>9d} bytes")
PY
else
    echo "==> [4/4] Skipping host wheel (--with-host not requested)."
fi

echo ""
echo "[ok] LiteRT ${VERSION} SDK ready:"
echo "  LITERT_HEADERS_DIR=${INCLUDE_DIR}"
echo "  LITERT_ANDROID_LIBS_DIR=${ANDROID_LIB_DIR}"
if [[ "${WITH_HOST}" -eq 1 ]]; then
    echo "  LITERT_HOST_LIBS_DIR=${HOST_LIB_DIR}"
fi
