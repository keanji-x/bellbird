"""Generate download recommendations and release notes from the same catalog."""
import argparse
import json
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
from bellbird_tools.fs_safe import no_dup_object_pairs_hook  # noqa: E402
from bellbird_tools.soc_registry import load_soc_registry  # noqa: E402
MANIFEST = ROOT / "build/release-manifest.json"
SITE_MODELS = ROOT / "site/models.json"
ASSET_MODELS = ROOT / "app/assets/models.json"
REPO = "keanji-x/bellbird"
BASE = f"https://github.com/{REPO}/releases"
GUIDE = "https://keanji-x.github.io/bellbird/download.html"
MIRRORS = {
    "cn": "https://modelscope.cn/models/KeanjiX/bellbird",
    "intl": "https://huggingface.co/xiejiann/bellbird",
    "pages": "https://keanji-x.github.io/bellbird/models.json",
}
START = "<!-- support:start -->"
END = "<!-- support:end -->"
_SEMVER_RELEASE_RE = re.compile(
    r"^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-rc\.([1-9]\d*))?$"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_CATALOG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SAFE_LANGUAGE_CODE_RE = re.compile(r"^[a-z]{2,3}$")
_SAFE_MODEL_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_FORBIDDEN_PERCENT_ESCAPE_RE = re.compile(r"%(00|25|2e|2f|5c)", re.IGNORECASE)
_MALFORMED_PERCENT_ESCAPE_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_CONTROL_OR_WHITESPACE_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_MAX_CATALOG_JSON_BYTES = 262_144
_MAX_CATALOG_JSON_DEPTH = 32
_MAX_URL_LENGTH = 1024
_MAX_RELATIVE_PATH_LENGTH = 512
_INT64_MAX = (1 << 63) - 1
_MIN_ENFORCED_VERSION_CODE = 40_000  # v0.4.0-rc.1 and all future releases
_MIN_CORE_VERSION = "v0.4.0"
_DETECT_TAG_RE = re.compile(r"^detect-v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def derive_version_code_from_tag(tag: str) -> int | None:
    """Deterministically map a release tag `vM.m.p[-rc.N]` to a monotonic Android versionCode.

    Formula:
      - `vM.m.p-rc.N` (1 <= N <= 98) -> M * 1_000_000 + m * 10_000 + p * 100 + N
      - `vM.m.p`                     -> M * 1_000_000 + m * 10_000 + p * 100 + 99
    Returns `None` for non-release dev/beta/model/detect tags.
    Raises `ValueError` if numeric components exceed safe slot bounds.
    """
    m = _SEMVER_RELEASE_RE.fullmatch(tag.strip())
    if not m:
        return None
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    rc = int(m.group(4)) if m.group(4) is not None else None
    if major > 2000 or minor > 99 or patch > 99:
        raise ValueError(
            f"Release tag {tag!r} exceeds versionCode slot bounds (major<=2000, minor<=99, patch<=99)"
        )
    if rc is not None and not (1 <= rc <= 98):
        raise ValueError(f"Release candidate number in {tag!r} must be in 1..98")
    return major * 1_000_000 + minor * 10_000 + patch * 100 + (rc if rc is not None else 99)


_CORE_TAG_BASE_RE = r"v(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"


def _validate_core_version_code(key: str, asset: dict, preview: bool) -> int:
    """Validate `core_qcom` tag & `version_code`, returning the effective published versionCode."""
    tag = asset.get("tag")
    pattern = _CORE_TAG_BASE_RE + (r"-rc\.[1-9]\d*" if preview else "")
    if not isinstance(tag, str) or not re.fullmatch(pattern, tag):
        raise ValueError(f"Invalid release: {key}")
    expected_vc = derive_version_code_from_tag(tag)
    if expected_vc is None:
        raise ValueError(f"Invalid core release tag for {key}: {tag!r}")
    if "version_code" in asset:
        vc = asset["version_code"]
        if type(vc) is not int or vc <= 0:
            raise ValueError(f"Invalid version_code for {key}: {vc!r}")
        if vc != expected_vc:
            raise ValueError(
                f"Mismatched version_code for {key} ({tag}): got {vc}, expected {expected_vc}"
            )
        return vc
    if expected_vc >= _MIN_ENFORCED_VERSION_CODE:
        raise ValueError(
            f"Missing required version_code={expected_vc} on {key} ({tag}) in release-manifest.json"
        )
    return 1


def max_published_core_version_code(data: dict) -> int:
    """Return the highest validated Core APK `version_code` (or 1 for legacy < v0.4.0 entries)."""
    if not isinstance(data, dict):
        raise ValueError("release-manifest.json root must be an object")
    highest = 1
    found_core = False
    for ch_name in ("archive", "stable", "preview"):
        ch = data.get(ch_name)
        if ch is None:
            continue
        if not isinstance(ch, dict):
            raise ValueError(f"release-manifest.json channel {ch_name!r} must be an object")
        if ch_name == "preview" and not ch:
            continue
        core = ch.get("core_qcom")
        if not isinstance(core, dict):
            raise ValueError(f"release-manifest.json {ch_name}.core_qcom must be an object")
        found_core = True
        vc = _validate_core_version_code("core_qcom", core, preview=(ch_name == "preview"))
        if vc > highest:
            highest = vc
    if not found_core:
        raise ValueError("release-manifest.json contains no core_qcom release entries")
    return highest


def _check_json_depth(value: object, depth: int = 0) -> None:
    if isinstance(value, dict):
        next_depth = depth + 1
        if next_depth > _MAX_CATALOG_JSON_DEPTH:
            raise ValueError(f"JSON nesting depth exceeds {_MAX_CATALOG_JSON_DEPTH}")
        for child in value.values():
            _check_json_depth(child, next_depth)
    elif isinstance(value, list):
        next_depth = depth + 1
        if next_depth > _MAX_CATALOG_JSON_DEPTH:
            raise ValueError(f"JSON nesting depth exceeds {_MAX_CATALOG_JSON_DEPTH}")
        for child in value:
            _check_json_depth(child, next_depth)


def _loads_strict_json(raw_text: str):
    def _reject_constant(val: str) -> None:
        raise ValueError(f"Non-standard JSON constant not allowed: {val!r}")

    parsed = json.loads(
        raw_text,
        object_pairs_hook=no_dup_object_pairs_hook,
        parse_constant=_reject_constant,
    )
    _check_json_depth(parsed)
    return parsed


def _is_safe_model_filename(name: str) -> bool:
    return bool(name) and ".." not in name and bool(_SAFE_MODEL_FILE_RE.fullmatch(name))


def _is_safe_relative_repo_path(path: str) -> bool:
    if not path or len(path) > _MAX_RELATIVE_PATH_LENGTH:
        return False
    if path.startswith("/") or path.endswith("/"):
        return False
    if "\\" in path or "%" in path:
        return False
    return all(_is_safe_model_filename(seg) for seg in path.split("/"))


def _decode_strict_percent_utf8(raw_path: str) -> str | None:
    out = bytearray()
    i = 0
    n = len(raw_path)
    while i < n:
        ch = raw_path[i]
        if ch == "%":
            if i + 2 >= n:
                return None
            try:
                out.append(int(raw_path[i + 1 : i + 3], 16))
            except ValueError:
                return None
            i += 3
        else:
            out.extend(ch.encode("utf-8"))
            i += 1
    try:
        return out.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None


def _is_allowed_bellbird_https_url(raw_url: str) -> bool:
    if not raw_url or len(raw_url) > _MAX_URL_LENGTH:
        return False
    if _CONTROL_OR_WHITESPACE_RE.search(raw_url) or "\\" in raw_url:
        return False
    if any(ch in raw_url for ch in '<>"^`{|}[]'):
        return False
    if _MALFORMED_PERCENT_ESCAPE_RE.search(raw_url):
        return False
    scheme_sep = raw_url.find("://")
    if scheme_sep <= 0 or raw_url[:scheme_sep].lower() != "https":
        return False
    after_scheme = raw_url[scheme_sep + 3 :]
    m_sep = re.search(r"[/?#]", after_scheme)
    raw_authority = after_scheme if m_sep is None else after_scheme[: m_sep.start()]
    if not raw_authority or "@" in raw_authority or ":" in raw_authority:
        return False
    try:
        parsed = urllib.parse.urlsplit(raw_url)
    except ValueError:
        return False
    if parsed.scheme.lower() != "https" or not parsed.netloc or parsed.port is not None:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    host = (parsed.hostname or "").lower()
    if not host or raw_authority.lower() != host:
        return False
    rest = "" if m_sep is None else after_scheme[m_sep.start() :]
    raw_path = re.split(r"[?#]", rest, maxsplit=1)[0]
    if _MALFORMED_PERCENT_ESCAPE_RE.search(raw_path) or _FORBIDDEN_PERCENT_ESCAPE_RE.search(raw_path):
        return False
    decoded_path = _decode_strict_percent_utf8(raw_path)
    if decoded_path is None:
        return False
    if "\\" in decoded_path or any(ord(c) < 0x20 or ord(c) == 0x7F for c in decoded_path):
        return False
    if ".." in raw_path.split("/") or ".." in decoded_path.split("/"):
        return False
    if host == "keanji-x.github.io":
        return raw_path == "/bellbird" or raw_path.startswith("/bellbird/")
    if host == "github.com":
        return raw_path == "/keanji-x/bellbird" or raw_path.startswith("/keanji-x/bellbird/")
    if host in ("modelscope.cn", "www.modelscope.cn"):
        return raw_path == "/models/KeanjiX/bellbird" or raw_path.startswith("/models/KeanjiX/bellbird/")
    if host in ("huggingface.co", "www.huggingface.co"):
        return (
            raw_path == "/xiejiann/bellbird"
            or raw_path.startswith("/xiejiann/bellbird/")
            or raw_path.startswith("/api/resolve-cache/models/xiejiann/bellbird/")
        )
    return False


def validate_models_catalog(
    manifest_data: dict,
    site_models_path: Path = SITE_MODELS,
    asset_models_path: Path = ASSET_MODELS,
) -> dict:
    """Enforce byte-identical models.json copies, full client parser parity, and `minAppVersionCode`."""
    if not site_models_path.is_file():
        raise ValueError(f"Missing model catalog: {site_models_path}")
    if not asset_models_path.is_file():
        raise ValueError(f"Missing bundled model catalog: {asset_models_path}")
    site_bytes = site_models_path.read_bytes()
    asset_bytes = asset_models_path.read_bytes()
    if site_bytes != asset_bytes:
        raise ValueError(
            "site/models.json and app/assets/models.json have drifted; keep them byte-identical"
        )
    if not site_bytes or len(site_bytes) > _MAX_CATALOG_JSON_BYTES:
        raise ValueError(
            f"models.json size {len(site_bytes)} bytes out of allowed range 1..{_MAX_CATALOG_JSON_BYTES}"
        )
    doc = _loads_strict_json(site_bytes.decode("utf-8"))
    if not isinstance(doc, dict) or type(doc.get("schemaVersion")) is not int or doc.get("schemaVersion") != 1:
        raise ValueError("models.json schemaVersion must be integer 1")
    updated_at = doc.get("updatedAt")
    if not isinstance(updated_at, str) or not updated_at:
        raise ValueError("models.json updatedAt must be a non-empty string")
    models = doc.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("models.json models must be a non-empty list")

    max_core_vc = max_published_core_version_code(manifest_data)
    seen_model_ids: set[str] = set()
    for entry in models:
        if not isinstance(entry, dict):
            raise ValueError("models.json entry must be an object")
        mid = entry.get("id")
        if not isinstance(mid, str) or not _SAFE_CATALOG_ID_RE.fullmatch(mid):
            raise ValueError(f"models.json entry has invalid id: {mid!r}")
        if mid in seen_model_ids:
            raise ValueError(f"Duplicate model id in models.json: {mid!r}")
        seen_model_ids.add(mid)
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"models.json entry {mid} missing non-empty name")
        m_size = entry.get("sizeBytes")
        if type(m_size) is not int or m_size < 0 or m_size > _INT64_MAX:
            raise ValueError(f"models.json entry {mid} has invalid sizeBytes: {m_size!r}")
        caps = entry.get("capabilities")
        if not isinstance(caps, list) or any(not isinstance(c, str) or not c for c in caps):
            raise ValueError(f"models.json entry {mid} has invalid capabilities: {caps!r}")
        if "languages" in entry:
            langs = entry["languages"]
            if not isinstance(langs, list) or not langs:
                raise ValueError(f"models.json entry {mid} has invalid languages: {langs!r}")
            seen_langs: set[str] = set()
            for lang in langs:
                if not isinstance(lang, str) or not _SAFE_LANGUAGE_CODE_RE.fullmatch(lang):
                    raise ValueError(f"models.json entry {mid} has invalid language code: {lang!r}")
                if lang in seen_langs:
                    raise ValueError(f"models.json entry {mid} has duplicate language code: {lang!r}")
                seen_langs.add(lang)
        status = entry.get("status")
        if not isinstance(status, str) or status not in ("available", "coming_soon"):
            raise ValueError(f"Invalid model status for {mid}: {status!r}")
        targets = entry.get("targets")
        if not isinstance(targets, dict):
            raise ValueError(f"Invalid targets map for {mid}")
        for arch, target in targets.items():
            if not isinstance(arch, str) or not _SAFE_CATALOG_ID_RE.fullmatch(arch):
                raise ValueError(f"Invalid target arch key for {mid}: {arch!r}")
            if not isinstance(target, dict):
                raise ValueError(f"Invalid target object for {mid}/{arch}")
            version = target.get("version")
            if not isinstance(version, str) or not version:
                raise ValueError(f"Missing or empty target version for {mid}/{arch}")
            fname = target.get("fileName")
            if (
                not isinstance(fname, str)
                or not _is_safe_model_filename(fname)
                or not fname.lower().endswith((".bbpack", ".qtts"))
            ):
                raise ValueError(f"Invalid model target fileName for {mid}/{arch}: {fname!r}")
            t_size = target.get("sizeBytes")
            if type(t_size) is not int or t_size < 0 or t_size > _INT64_MAX:
                raise ValueError(f"Invalid target sizeBytes for {mid}/{arch}: {t_size!r}")
            sha = target.get("sha256")
            if not isinstance(sha, str):
                raise ValueError(f"Invalid target sha256 type for {mid}/{arch}: {sha!r}")
            cn_path = target.get("cnPath")
            if not isinstance(cn_path, str):
                raise ValueError(f"Invalid target cnPath type for {mid}/{arch}: {cn_path!r}")
            if cn_path and not _is_safe_relative_repo_path(cn_path):
                raise ValueError(f"Invalid target cnPath for {mid}/{arch}: {cn_path!r}")
            intl_url = target.get("intlUrl")
            if not isinstance(intl_url, str):
                raise ValueError(f"Invalid target intlUrl type for {mid}/{arch}: {intl_url!r}")
            if intl_url and not _is_allowed_bellbird_https_url(intl_url):
                raise ValueError(f"Disallowed target intlUrl for {mid}/{arch}: {intl_url!r}")
            if "minAppVersionCode" in target:
                min_vc = target["minAppVersionCode"]
                if type(min_vc) is not int or min_vc < 0 or min_vc > _INT64_MAX:
                    raise ValueError(
                        f"Invalid minAppVersionCode for {mid}/{arch}: {min_vc!r} (expected non-negative int)"
                    )
            else:
                min_vc = 0
            has_download = bool(cn_path) or bool(intl_url)
            if has_download:
                if not _SHA256_RE.fullmatch(sha):
                    raise ValueError(
                        f"Downloadable target {mid}/{arch} requires valid 64-char lowercase sha256"
                    )
                if min_vc > max_core_vc:
                    raise ValueError(
                        f"Downloadable target {mid}/{arch} requires minAppVersionCode={min_vc}, "
                        f"exceeding highest published Core APK version_code={max_core_vc} "
                        f"in build/release-manifest.json"
                    )
            elif sha and not _SHA256_RE.fullmatch(sha):
                raise ValueError(f"Invalid sha256 for {mid}/{arch}: {sha!r}")
    return doc


def _fetch_github_release(tag: str) -> dict:
    return json.loads(subprocess.check_output(
        ["gh", "api", f"repos/{REPO}/releases/tags/{tag}"]
    ))


def _parse_detect_semver(tag: str) -> tuple[int, int, int] | None:
    m = _DETECT_TAG_RE.fullmatch(tag.strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _sync_notes(data: dict, synced_tag: str, kind: str, testing: bool) -> None:
    """Keep manifest notes strictly aligned with managed + retired tags."""
    notes = data.setdefault("notes", {})
    if synced_tag not in notes:
        if kind == "detect":
            notes[synced_tag] = (
                "查看手机芯片和 NPU 信息，无需安装主程序。检测结果不能证明语音合成已启用 NPU。\n\n"
                "Check your chipset and NPU capabilities without installing Core. "
                "Detection alone does not verify NPU playback."
            )
        elif testing:
            notes[synced_tag] = (
                f"Bellbird 高通多架构主程序测试版（{synced_tag}），支持应用内选源直下 .bbpack 模型。\n\n"
                f"Bellbird Qualcomm multi-arch Core preview ({synced_tag}) with in-app .bbpack downloads."
            )
        else:
            notes[synced_tag] = (
                f"Bellbird 高通多架构主程序（{synced_tag}），支持应用内选源直下 .bbpack 模型。\n\n"
                f"Bellbird Qualcomm multi-arch Core ({synced_tag}) with in-app .bbpack downloads."
            )
    keep: set[str] = set()
    for ch_name in ("archive", "stable", "preview"):
        ch = data.get(ch_name)
        if isinstance(ch, dict):
            for asset in ch.values():
                if isinstance(asset, dict) and isinstance(asset.get("tag"), str):
                    keep.add(asset["tag"])
    for stale_tag in list(notes):
        if stale_tag not in keep:
            del notes[stale_tag]


def sync_release(
    data: dict,
    tag: str,
    *,
    release: dict | None = None,
    ignore_unmanaged: bool = False,
) -> tuple[bool, str]:
    """Sync a published GitHub Release into `data` (monotonic, Core v0.4.0+ & Detect only).

    Returns `(updated, message)`. When `ignore_unmanaged=True`, draft, legacy/unmanaged,
    or older non-downgradeable releases return `(False, reason)` instead of raising.
    """
    tag = tag.strip()
    detect_ver = _parse_detect_semver(tag)
    core_vc = derive_version_code_from_tag(tag) if detect_ver is None else None
    if detect_ver is None and core_vc is None:
        msg = f"Ignored unmanaged release tag: {tag!r}"
        if ignore_unmanaged:
            return False, msg
        raise ValueError(msg)

    if core_vc is not None and core_vc < _MIN_ENFORCED_VERSION_CODE:
        msg = f"Ignored legacy pre-{_MIN_CORE_VERSION} core tag: {tag!r}"
        if ignore_unmanaged:
            return False, msg
        raise ValueError(msg)

    if release is None:
        release = _fetch_github_release(tag)

    if not isinstance(release, dict):
        raise ValueError(f"Invalid release payload for {tag!r}")
    if release.get("tag_name") != tag:
        raise ValueError(f"Release tag mismatch: expected {tag!r}, got {release.get('tag_name')!r}")
    if release.get("draft"):
        msg = f"Ignored draft release: {tag!r}"
        if ignore_unmanaged:
            return False, msg
        raise ValueError(msg)

    assets_list = release.get("assets") or []
    files = {a["name"]: a for a in assets_list if isinstance(a, dict) and a.get("state") == "uploaded"}
    uploaded_apks = {name for name in files if name.endswith(".apk")}

    if detect_ver is not None:
        expected_apk = "Bellbird-Detect.apk"
        expected_sum = "Bellbird-Detect.apk.sha256"
        if uploaded_apks != {expected_apk}:
            raise ValueError(f"Unexpected APK asset set for {tag}: {sorted(uploaded_apks)}")
        if expected_sum not in files:
            raise ValueError(f"Missing checksum {expected_sum} for {tag}")
        apk = files[expected_apk]
        size = apk.get("size")
        digest = apk.get("digest")
        if type(size) is not int or size <= 0:
            raise ValueError(f"Invalid asset size for {expected_apk} ({tag}): {size!r}")
        if not isinstance(digest, str) or not digest.startswith("sha256:"):
            raise ValueError(f"Missing sha256 digest for {expected_apk} ({tag})")
        sha256 = digest.removeprefix("sha256:")
        if not _SHA256_RE.fullmatch(sha256):
            raise ValueError(f"Invalid sha256 digest for {expected_apk} ({tag}): {digest!r}")
        base_key = "archive" if "archive" in data else "stable"
        existing = data[base_key].get("detect")
        if isinstance(existing, dict) and isinstance(existing.get("tag"), str):
            existing_ver = _parse_detect_semver(existing["tag"])
            if existing_ver is not None and detect_ver < existing_ver:
                msg = f"Ignored older detect release {tag} (current: {existing['tag']})"
                if ignore_unmanaged:
                    return False, msg
                raise ValueError(msg)
        new_entry = {
            "tag": tag,
            "file": expected_apk,
            "bytes": size,
            "sha256": sha256,
        }
        before = json.dumps(data, sort_keys=True)
        data[base_key]["detect"] = new_entry
        _sync_notes(data, tag, kind="detect", testing=False)
        after = json.dumps(data, sort_keys=True)
        return before != after, f"Synced detect release {tag}"

    # Core release (v0.4.0+)
    is_rc = "-rc." in tag
    if bool(release.get("prerelease")) is not is_rc:
        raise ValueError(f"Wrong release channel for {tag}: prerelease={release.get('prerelease')!r}")
    expected_apk = f"bellbird-{tag}-qcom-arm64.apk"
    expected_sum = "SHA256SUMS.txt"
    if uploaded_apks != {expected_apk}:
        raise ValueError(f"Unexpected APK asset set for {tag}: {sorted(uploaded_apks)}")
    if expected_sum not in files:
        raise ValueError(f"Missing checksum {expected_sum} for {tag}")
    apk = files[expected_apk]
    size = apk.get("size")
    digest = apk.get("digest")
    if type(size) is not int or size <= 0:
        raise ValueError(f"Invalid asset size for {expected_apk} ({tag}): {size!r}")
    if not isinstance(digest, str) or not digest.startswith("sha256:"):
        raise ValueError(f"Missing sha256 digest for {expected_apk} ({tag})")
    sha256 = digest.removeprefix("sha256:")
    if not _SHA256_RE.fullmatch(sha256):
        raise ValueError(f"Invalid sha256 digest for {expected_apk} ({tag}): {digest!r}")

    new_core = {
        "tag": tag,
        "file": expected_apk,
        "version_code": core_vc,
        "bytes": size,
        "sha256": sha256,
    }
    before = json.dumps(data, sort_keys=True)

    if not is_rc:
        if "archive" in data:
            archived = data.pop("archive")
            data["stable"] = {"core_qcom": new_core, "detect": archived["detect"]}
        else:
            existing_core = data["stable"]["core_qcom"]
            existing_vc = derive_version_code_from_tag(existing_core["tag"]) or 0
            if core_vc < existing_vc:
                msg = f"Ignored older stable core release {tag} (current: {existing_core['tag']})"
                if ignore_unmanaged:
                    return False, msg
                raise ValueError(msg)
            data["stable"]["core_qcom"] = new_core

        prev_core = (data.get("preview") or {}).get("core_qcom")
        if prev_core:
            prev_vc = derive_version_code_from_tag(prev_core["tag"]) or 0
            if prev_vc <= core_vc:
                data["preview"] = {}
                data["downloads"] = "stable"
            elif data.get("downloads") not in ("stable", "preview"):
                data["downloads"] = "stable"
        else:
            data["downloads"] = "stable"
    else:
        base_key = "archive" if "archive" in data else "stable"
        base_vc = derive_version_code_from_tag(data[base_key]["core_qcom"]["tag"]) or 0
        if core_vc <= base_vc:
            msg = f"Ignored preview {tag} not newer than {base_key} ({data[base_key]['core_qcom']['tag']})"
            if ignore_unmanaged:
                return False, msg
            raise ValueError(msg)
        prev_core = (data.get("preview") or {}).get("core_qcom")
        if prev_core:
            prev_vc = derive_version_code_from_tag(prev_core["tag"]) or 0
            if core_vc < prev_vc:
                msg = f"Ignored older preview release {tag} (current: {prev_core['tag']})"
                if ignore_unmanaged:
                    return False, msg
                raise ValueError(msg)
        data["preview"] = {"core_qcom": new_core}
        if base_key == "archive":
            data["downloads"] = "preview"

    _sync_notes(data, tag, kind="core", testing=is_rc)
    after = json.dumps(data, sort_keys=True)
    return before != after, f"Synced {'preview' if is_rc else 'stable'} core release {tag}"


def refresh(assets, preview, releases, frozen=()):
    """Read each selected public release once. Never infer pairings from Latest."""
    managed = {}
    for asset in assets.values():
        managed.setdefault(asset["tag"], set()).add(asset["file"])
    for key, asset in assets.items():
        tag = asset["tag"]
        if not re.fullmatch(r"[a-z0-9.-]+", tag):
            raise ValueError("Invalid release tag")
        if tag not in releases:
            releases[tag] = json.loads(subprocess.check_output(
                ["gh", "api", f"repos/{REPO}/releases/tags/{tag}"]
            ))
        release = releases[tag]
        is_detect = key == "detect" or tag.startswith("detect-")
        wrong_channel = False if is_detect else (bool(release["prerelease"]) is not preview)
        if release["draft"] or wrong_channel or release["tag_name"] != tag:
            raise ValueError(f"Wrong release channel: {tag}")
        files = {a["name"]: a for a in release["assets"] if a["state"] == "uploaded"}
        if tag not in frozen and {f for f in files if f.endswith(".apk")} != managed[tag]:
            raise ValueError(f"Partial release: preserve the historical APK list for {tag}")
        apk = files[asset["file"]]
        if checksum(asset) not in files:
            raise ValueError(f"Missing checksum for {tag}")
        asset.update(bytes=apk["size"], sha256=apk["digest"].removeprefix("sha256:"))


def checksum(asset):
    return asset["file"] + ".sha256" if asset["tag"].startswith("detect-") else "SHA256SUMS.txt"


def package(key, asset, preview):
    tag, name = asset["tag"], asset["file"]
    kind = key.split("_")[0]
    tags = {
        "core": _CORE_TAG_BASE_RE,
        "detect": r"detect-v(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)",
    }
    if kind not in tags:
        raise ValueError(f"Unsupported release asset kind: {key}")
    pattern = tags[kind] + (r"-rc\.[1-9]\d*" if preview else "")
    if not re.fullmatch(pattern, tag) or not re.fullmatch(r"[\w.-]+\.apk", name):
        raise ValueError(f"Invalid release: {key}")
    size = asset["bytes"]
    if type(size) is not int or size <= 0 or not re.fullmatch("[a-f0-9]{64}", asset["sha256"]):
        raise ValueError(f"Invalid metadata: {key}")
    if kind == "core":
        _validate_core_version_code(key, asset, preview)
    url = f"{BASE}/download/{tag}/"
    return dict(id=key, kind=kind, status="available", version=tag, fileName=name, bytes=size,
                size=f"{size / 2**30:.2f} GiB" if size >= 2**30 else f"{size / 2**20:.2f} MiB",
                sha256=asset["sha256"], downloadUrl=url + name, sha256Url=url + checksum(asset),
                releaseUrl=f"{BASE}/tag/{tag}")


def channel(assets, preview):
    if not assets and preview:
        return {}
    allowed = {"core_qcom"} if preview else {"core_qcom", "detect"}
    extra = set(assets) - allowed
    if extra:
        raise ValueError(
            "Unsupported legacy or unexpected release asset(s): "
            + ", ".join(sorted(extra))
        )
    packages = {k: package(k, v, preview) for k, v in assets.items()}
    core = packages.get("core_qcom")
    if not core or core["fileName"] != f"bellbird-{core['version']}-qcom-arm64.apk":
        raise ValueError("Missing or mismatched Qualcomm Core")
    if not preview and packages.get("detect", {}).get("fileName") != "Bellbird-Detect.apk":
        raise ValueError("Missing detector")
    return packages


def _published_model_arches(models_doc: dict | None, core_vc: int) -> set[str]:
    """Return arch keys (e.g. 'v79') that have at least one published downloadable .bbpack target."""
    if not isinstance(models_doc, dict):
        return set()
    published: set[str] = set()
    for entry in models_doc.get("models", []):
        if not isinstance(entry, dict) or entry.get("status") != "available":
            continue
        targets = entry.get("targets")
        if not isinstance(targets, dict):
            continue
        for arch, target in targets.items():
            if not isinstance(target, dict):
                continue
            fname = str(target.get("fileName", "")).lower()
            has_source = bool(target.get("cnPath")) or bool(target.get("intlUrl"))
            sha_ok = bool(_SHA256_RE.fullmatch(str(target.get("sha256", ""))))
            min_vc = target.get("minAppVersionCode", 0)
            if (
                fname.endswith(".bbpack")
                and has_source
                and sha_ok
                and isinstance(min_vc, int)
                and min_vc <= core_vc
            ):
                published.add(arch)
    return published


def catalog(data, models_doc=None):
    registry = load_soc_registry(ROOT / "crates/voice-hal/soc_registry.toml")
    socs = {s["id"]: s for s in registry["soc"]}
    arches = {a["arch"]: a for a in registry["hexagon_arch"]}
    base = "archive" if "archive" in data else "stable"
    if base == "archive" and ("stable" in data or data["downloads"] != "preview"):
        raise ValueError("Archived builds cannot be selected for downloads")
    stable = channel(data[base], False)
    preview = channel(data.get("preview"), True)
    if stable and preview:
        base_core = data[base]["core_qcom"]
        prev_core = data["preview"]["core_qcom"]
        base_derived = derive_version_code_from_tag(base_core["tag"])
        prev_derived = derive_version_code_from_tag(prev_core["tag"])
        if base_derived is None or prev_derived is None:
            raise ValueError("Core release tags must derive a valid versionCode")
        if prev_derived <= base_derived:
            raise ValueError(
                f"Preview core tag {prev_core['tag']} ({prev_derived}) must exceed "
                f"{base} core tag {base_core['tag']} ({base_derived})"
            )
        base_vc = base_core.get("version_code")
        prev_vc = prev_core.get("version_code")
        if type(base_vc) is int and type(prev_vc) is int and prev_vc <= base_vc:
            raise ValueError(
                f"Preview core version_code ({prev_vc}) must exceed {base} core version_code ({base_vc})"
            )
    channels = {base: stable, "preview": preview}
    selected = channels.get(data["downloads"])
    if not selected:
        raise ValueError("Missing download set")
    selected_core_tag = selected["core_qcom"]["version"]
    selected_core_vc = derive_version_code_from_tag(selected_core_tag) or 0
    core_ready = selected_core_vc >= _MIN_ENFORCED_VERSION_CODE
    if models_doc is None and SITE_MODELS.is_file():
        models_doc = _loads_strict_json(SITE_MODELS.read_text(encoding="utf-8"))
    published_arches = _published_model_arches(models_doc, selected_core_vc) if core_ready else set()
    chips = {}
    for row in data["devices"]:
        soc = socs[row["soc"]]
        group = [soc] + [socs[key] for key in row.get("also", [])]
        arch = soc["hexagon_arch"]
        if any(s["hexagon_arch"] != arch or not arch for s in group[1:]):
            raise ValueError("A download route cannot span different targets")
        key = f"v{arch}" if arch else soc["id"]
        if key in chips:
            raise ValueError(f"Duplicate download route: {key}")
        unsupported = row.get("unsupported", False)
        if type(unsupported) is not bool:
            raise ValueError(f"Invalid support flag: {key}")
        native_w4a16 = bool(arch and arches.get(arch, {}).get("native_w4a16", False))
        if not unsupported and (
            not native_w4a16
            or any(s["vendor"] != "qualcomm" or s["status"] == "detect_only" for s in group)
        ):
            raise ValueError(f"Non-W4A16 or ineligible chip cannot be marked supported: {key}")
        supported = not unsupported and "core_qcom" in selected
        if supported:
            unsupported_reason = ""
        elif arch and not native_w4a16:
            unsupported_reason = "v69_no_w4a16" if arch == 69 else "no_native_w4a16"
        elif soc["vendor"] == "mediatek":
            unsupported_reason = "mediatek_npu_closed"
        else:
            unsupported_reason = "unsupported"
        device = row.get("device", {})
        verified = device.get("verified", False)
        if type(verified) is not bool or (verified and soc["status"] != "verified"):
            raise ValueError(f"Invalid device verification: {key}")
        if device and (not supported or not all(device.get(lang) for lang in ("zh", "en"))):
            raise ValueError(f"Invalid device record: {key}")
        chips[key] = dict(
            name=" / ".join(s["marketing_name"] for s in group),
            nameZh=" / ".join(
                "骁龙 8 至尊版"
                if s["marketing_name"] == "Snapdragon 8 Elite"
                else s["marketing_name"]
                .replace("Snapdragon", "骁龙")
                .replace("Dimensity", "天玑")
                for s in group
            ),
            models=[token for s in group for token in s["model_tokens"]],
            core="core_qcom" if supported else None,
            supported=supported,
            modelPublished=supported and (key in published_arches),
            unsupported=not supported,
            unsupportedReason=unsupported_reason,
            verifiedDevice=verified,
            record={lang: device.get(lang, "") for lang in ("zh", "en")},
            communityReport=bool(device.get("issue")),
        )
    assets = dict(selected, detect=stable["detect"])
    for key, item in assets.items():
        size = item["bytes"]
        amount = f"{size / 1e9:.2f} GB" if size >= 1e9 else f"{size / 1e6:.1f} MB"
        assets[key] = dict(item, size=amount)
    public = dict(
        assets=assets,
        mirrors=dict(MIRRORS),
        chips=chips,
        scope=data["scope"],
        coreReady=core_ready,
        minCoreVersion=_MIN_CORE_VERSION,
        unverified=data["downloads"] == "preview",
    )
    return public, channels


def history(chip, lang):
    record = chip["record"]
    if lang:
        mark = "🟢 " if chip["verifiedDevice"] else "🟡 " if chip["communityReport"] else ""
        note = mark + record[lang]
    elif chip["verifiedDevice"]:
        note = f"{record['zh']} · 历史实测 / {record['en']} · prior test"
    elif chip["communityReport"]:
        note = f"{record['zh']} · 社区 / {record['en']} · community"
    else:
        note = " / ".join(filter(None, record.values()))
    return note


def label(chip):
    return chip["name"] + " (" + " / ".join(chip["models"]) + ")"


def _chip_sort_key(item):
    key = item[0]
    return (1, int(key[1:])) if re.fullmatch(r"v\d+", key) else (0, 0)


def table(public, lang):
    zh = lang == "zh"
    core = public["assets"]["core_qcom"]
    mirrors = public["mirrors"]
    core_ready = bool(public.get("coreReady"))
    guide = f"[{'安装指南' if zh else 'Installation guide'} ↗]({GUIDE}?lang={lang})"
    if zh:
        first = (
            f"1. **安装 1 个高通多架构主程序 APK。** [下载 {core['size']} APK]({core['downloadUrl']})"
            if core_ready
            else f"1. **安装 1 个高通多架构主程序 APK（`{_MIN_CORE_VERSION}` 即将发布）。** [查看 GitHub Releases ↗]({BASE})"
        )
        second = (
            f"2. **打开 Bellbird，在全屏模型页选源直下 `.bbpack`。** "
            f"支持 [国内站 ModelScope]({mirrors['cn']})、"
            f"[国际站 Hugging Face]({mirrors['intl']}) 或本地文件夹导入。"
        )
        header = "| 芯片 | 架构 | 机型记录 | 模型状态 |"
    else:
        first = (
            f"1. **Install 1 Qualcomm multi-arch Core APK.** [Download {core['size']} APK]({core['downloadUrl']})"
            if core_ready
            else f"1. **Install 1 Qualcomm multi-arch Core APK (`{_MIN_CORE_VERSION}` coming soon).** [View GitHub Releases ↗]({BASE})"
        )
        second = (
            f"2. **Open Bellbird and download `.bbpack` in-app.** "
            f"Choose [ModelScope (CN)]({mirrors['cn']}), "
            f"[Hugging Face (Global)]({mirrors['intl']}), or Local Folder."
        )
        header = "| Chipset | Arch | Device history | Model status |"
    lines = [
        public["scope"][lang] + " " + guide, "",
        first,
        second, "",
        header,
        "|---|---|---|---|",
    ]
    for key, chip in sorted(public["chips"].items(), key=_chip_sort_key, reverse=True):
        if chip["core"]:
            name = chip["nameZh" if zh else "name"]
            if core_ready and chip.get("modelPublished"):
                delivery = "应用内直下 .bbpack" if zh else "In-app .bbpack"
            else:
                delivery = "即将发布 .bbpack" if zh else ".bbpack coming soon"
            lines.append(f"| {name} | `{key}` | {history(chip, lang)} | {delivery} |")
    legend = "🟢 项目实测　🟡 社区反馈" if zh else "🟢 Project test · 🟡 Community report"
    if public["unverified"]:
        legend += "　·　当前版本待验证" if zh else " · Current build awaiting device tests"
    return "\n".join([*lines, "", legend])


def render_notes(data, public, channels):
    """Render Core-only and Detect GitHub Release notes without legacy ModelPack APKs."""
    notes = {}
    if data.get("frozen"):
        raise ValueError("Frozen historical model tags are no longer supported")
    mirrors = public["mirrors"]
    retired = {a["version"] for a in channels.get("archive", {}).values() if a["kind"] != "detect"}
    for name, packages in channels.items():
        testing = name == "preview"
        if not packages:
            continue
        for tag, asset in {a["version"]: a for a in packages.values()}.items():
            if tag in retired:
                continue
            kind = asset["kind"]
            product = {"detect": "Detect", "core": "Core"}[kind]
            version = tag.removeprefix("detect-")
            title = f"Bellbird {product} {version}"
            lines = []
            if kind == "detect":
                lines.append(f"[下载检测工具 / Download Detect · {asset['size']}]({asset['downloadUrl']})")
            else:
                tag_vc = derive_version_code_from_tag(tag) or 0
                tag_supports_bbpack = tag_vc >= _MIN_ENFORCED_VERSION_CODE
                if not tag_supports_bbpack:
                    title += f" · 历史归档 / Retired pre-{_MIN_CORE_VERSION}"
                    lines += [
                        f"**历史版本（早于 {_MIN_CORE_VERSION}，不含应用内 `.bbpack` 下载）/ Retired pre-{_MIN_CORE_VERSION} release**",
                        f"该版本不再推荐新装，请使用 `{_MIN_CORE_VERSION}+` 主程序并在应用内直下 `.bbpack` 模型。 / "
                        f"No longer recommended for new installs; use Core `{_MIN_CORE_VERSION}+` with in-app `.bbpack` downloads.",
                    ]
                else:
                    if testing:
                        title += " · 待真机验证 / Unverified preview"
                        lines += [
                            "**测试版 · 待真机验证 / Preview · Not yet device-tested**",
                            "覆盖安装后可能无法直接降级。 / In-place downgrade may be unavailable.",
                            data["preview_warning"],
                        ]
                    elif name == data["downloads"]:
                        lines.append(f"[安装指南 / Install guide]({GUIDE})")
                    lines.append(f"**1. [下载主程序 / Download Core {asset['version']} · "
                                 f"{asset['size']}]({asset['downloadUrl']})**")
                    lines.append("\n".join([
                        "**2. 打开 Bellbird，在全屏模型页选源直下 `.bbpack` / Open Bellbird and download `.bbpack` in-app**",
                        "",
                        f"- 国内站 / CN Mirror: [ModelScope]({mirrors['cn']})",
                        f"- 国际站 / Global Mirror: [Hugging Face]({mirrors['intl']})",
                        "- 本地导入 / Local: 从设备本地文件夹选择已下载的 `.bbpack` / Import a downloaded `.bbpack` from a local folder",
                    ]))
                    rows = [
                        "| 芯片 / Chipset | 架构 / Arch | 真机记录 / Device history |",
                        "|---|---|---|",
                    ]
                    for key, chip in sorted(public["chips"].items(), key=_chip_sort_key, reverse=True):
                        if not chip["core"]:
                            continue
                        record = "待真机验证 / Untested" if testing else history(chip, None)
                        rows.append(f"| {label(chip)} | `{key}` | {record} |")
                    lines.append("\n".join(rows))
            lines += [data["notes"][tag], f"[SHA-256 · {product}]({asset['sha256Url']})"]
            notes[tag] = {"name": title, "body": "\n\n".join(lines)}
    if set(data["notes"]) != set(notes) | retired:
        raise ValueError("Release summaries must match managed tags")
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on stale generated content")
    parser.add_argument("--refresh", action="store_true", help="Read public asset metadata via gh")
    parser.add_argument(
        "--sync-release",
        metavar="TAG",
        help="Sync a published GitHub Release tag (Core v0.4.0+ or detect-vM.m.p) into build/release-manifest.json",
    )
    parser.add_argument(
        "--ignore-unmanaged",
        action="store_true",
        help="With --sync-release, exit cleanly without edits for draft, legacy, or older tags",
    )
    parser.add_argument("--notes-dir", type=Path, help="Export reviewable Release titles and bodies")
    parser.add_argument("--check-live", action="store_true", help="Compare public assets, titles and bodies")
    args = parser.parse_args()
    if args.check_live:
        args.check = args.refresh = True
    if args.sync_release and (args.check or args.refresh or args.notes_dir or args.check_live):
        raise SystemExit("--sync-release cannot be combined with --check, --refresh, --notes-dir, or --check-live")
    data = json.loads(MANIFEST.read_text())
    releases = {}
    if args.sync_release:
        updated, message = sync_release(
            data,
            args.sync_release,
            ignore_unmanaged=args.ignore_unmanaged,
        )
        print(message)
        if not updated:
            return
    if args.refresh:
        base = "archive" if "archive" in data else "stable"
        active = {"detect": data[base]["detect"]} if base == "archive" else data[base]
        refresh(active, base == "archive", releases, data.get("frozen", []))
        refresh(data.get("preview", {}), True, releases, data.get("frozen", []))
    models_doc = validate_models_catalog(data)
    public, channels = catalog(data, models_doc=models_doc)
    notes = render_notes(data, public, channels)
    outputs = {
        MANIFEST: json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        ROOT / "site/releases.js": "// Generated by scripts/release_catalog.py\nconst RELEASES = "
        + json.dumps(public, ensure_ascii=False, indent=2) + ";\n",
    }
    for lang, name in [("zh", "README.zh-CN.md"), ("en", "README.md")]:
        path = ROOT / name
        before, after = path.read_text().split(START)
        _, after = after.split(END)
        outputs[path] = before + START + "\n" + table(public, lang) + "\n" + END + after
    for path, content in outputs.items():
        if args.check:
            if not path.exists() or path.read_text() != content:
                raise SystemExit(f"Stale {path.name}. Run python3 scripts/release_catalog.py")
        else:
            path.write_text(content)

    if args.notes_dir:
        if args.notes_dir.exists() and {p.stem for p in args.notes_dir.glob("*.json")} - notes.keys():
            raise SystemExit("Use a clean output directory without retired notes")
        args.notes_dir.mkdir(parents=True, exist_ok=True)
        for tag, doc in notes.items():
            (args.notes_dir / f"{tag}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    if args.check_live:
        stale = [tag for tag, doc in notes.items() if any(
            releases[tag][k].strip() != v.strip() for k, v in doc.items()
        )]
        if stale:
            raise SystemExit("Release text drift: " + ", ".join(stale))


if __name__ == "__main__":
    main()
