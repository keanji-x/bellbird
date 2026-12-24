"""Static per-channel Dart <-> Kotlin bridge contract guard."""
from __future__ import annotations
import pathlib, re

REPO = pathlib.Path(__file__).resolve().parents[2]
DART_CHANNELS = REPO / "app/lib/core/platform/bellbird_channels.dart"
DART_TTS_FILES = sorted((REPO / "app/lib/core/platform").glob("*_bridge_api.dart"))
DART_ROLE_API = REPO / "app/lib/features/voice_studio/role_api.dart"
KT_MAIN = REPO / "app/android/app/src/main/kotlin/io/bellbird/tts/MainActivity.kt"
KT_ROLE_MEDIA = REPO / "app/android/app/src/main/kotlin/io/bellbird/tts/roles/RoleMedia.kt"
KT_HANDLERS = sorted((REPO / "app/android/app/src/main/kotlin/io/bellbird/tts/channels").glob("*.kt"))
CHANNEL_MAP = {
    "tts": "METHOD_CHANNEL", "previewEvents": "EVENT_CHANNEL",
    "voiceRecordingEvents": "RECORDING_EVENT_CHANNEL", "modelDownloadEvents": "MODEL_DOWNLOAD_EVENT_CHANNEL",
    "engineInitEvents": "ENGINE_INIT_EVENT_CHANNEL", "musicEvents": "MUSIC_EVENT_CHANNEL",
}
_STR_RE = re.compile(r"""(['"])([^'"]*)\1""")
_INVOKE_RE = re.compile(r"(\b[A-Za-z_]\w*)\s*\.\s*invoke(?:Map|List)?Method\b")
_HELPER_RE = re.compile(r"""\b_openBackgroundSettings\s*\(\s*(['"])([^'"]+)\1""")
_WHEN_RE = re.compile(r"\bwhen\s*\(\s*call\.method\s*\)\s*\{")
_KT_LABELS_RE = re.compile(r'("(?:[^"\\]|\\.)*"(?:\s*,\s*"(?:[^"\\]|\\.)*")*)\s*->\s*$')
_DART_CH_RE = re.compile(r"""static\s+const\s+String\s+(\w+)\s*=\s*['"]([^'"]+)['"]\s*;""")
_KT_CH_RE = re.compile(r'''const\s+val\s+(\w+)\s*=\s*"([^"]+)"''')


def _scan(src: str) -> tuple[str, set[int]]:
    """Strip // and nested /* /* */ */ comments; return cleaned text and non-string indices."""
    out, live, i, n, blk, pos = [], set(), 0, len(src), 0, 0
    while i < n:
        ch, nxt = src[i], src[i + 1] if i + 1 < n else ""
        if blk:
            if ch == "/" and nxt == "*": blk, i = blk + 1, i + 2
            elif ch == "*" and nxt == "/": blk, i = blk - 1, i + 2
            else:
                if ch == "\n": out.append("\n"); pos += 1
                i += 1
        elif ch == "/" and nxt == "/":
            while i < n and src[i] != "\n": i += 1
        elif ch == "/" and nxt == "*": blk, i = 1, i + 2
        elif ch in ("'", '"'):
            q, start = ch, i; i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n: i += 2
                elif src[i] == q: i += 1; break
                else: i += 1
            tok = src[start:i]; out.append(tok); pos += len(tok)
        else: out.append(ch); live.add(pos); pos += 1; i += 1
    return "".join(out), live


def _skip_generics(text: str, i: int) -> int:
    while i < len(text) and text[i].isspace(): i += 1
    if i < len(text) and text[i] == "<":
        depth = 0
        while i < len(text):
            depth += (text[i] == "<") - (text[i] == ">"); i += 1
            if depth == 0: break
        while i < len(text) and text[i].isspace(): i += 1
    return i


def extract_dart_methods(src: str, receiver: str | None = None) -> set[str]:
    clean, live = _scan(src)
    methods: set[str] = set()
    for m in _INVOKE_RE.finditer(clean):
        if m.start() not in live or (receiver and m.group(1) != receiver): continue
        i = _skip_generics(clean, m.end())
        if i < len(clean) and clean[i] == "(":
            i += 1
            while i < len(clean) and clean[i].isspace(): i += 1
            if (lit := _STR_RE.match(clean, i)): methods.add(lit.group(2))
    if receiver in (None, "_channel"):
        methods.update(m.group(2) for m in _HELPER_RE.finditer(clean) if m.start() in live)
    return methods


def extract_kotlin_methods(src: str) -> set[str]:
    clean, live = _scan(src)
    methods: set[str] = set()
    for m in _WHEN_RE.finditer(clean):
        if m.start() not in live: continue
        i, depth, buf = m.end(), 1, []
        while i < len(clean) and depth > 0:
            ch, on = clean[i], i in live
            if on and ch in "{}": depth += 1 if ch == "{" else -1; buf.clear()
            elif depth == 1:
                buf.append(ch)
                if on and ch == ">" and i > 0 and clean[i - 1] == "-":
                    if (hit := _KT_LABELS_RE.search("".join(buf))):
                        methods.update(x.group(2) for x in _STR_RE.finditer(hit.group(1)))
                    buf.clear()
            i += 1
    return methods


def test_channel_constants_semantic_mapping() -> None:
    dart = dict(_DART_CH_RE.findall(_scan(DART_CHANNELS.read_text("utf-8"))[0]))
    kt = dict(_KT_CH_RE.findall(_scan(KT_MAIN.read_text("utf-8"))[0]))
    role_match = re.search(r'MethodChannel\(messenger,\s*"([^"]+)"\)', _scan(KT_ROLE_MEDIA.read_text("utf-8"))[0])
    assert role_match and set(dart) == set(CHANNEL_MAP) | {"roleMedia"}
    for dk, kk in CHANNEL_MAP.items(): assert dart[dk] == kt[kk], f"{dk} != {kk}"
    assert dart["roleMedia"] == role_match.group(1)


def test_per_channel_methods_bidirectional_parity() -> None:
    role_src = DART_ROLE_API.read_text("utf-8")
    tts_dart = set().union(*(extract_dart_methods(p.read_text("utf-8")) for p in DART_TTS_FILES)) | extract_dart_methods(role_src, "_tts")
    tts_kt = set().union(*(extract_kotlin_methods(p.read_text("utf-8")) for p in KT_HANDLERS))
    assert tts_dart == tts_kt and len(tts_dart) >= 60, f"tts drift: dart={sorted(tts_dart - tts_kt)} kt={sorted(tts_kt - tts_dart)}"
    media_dart, media_kt = extract_dart_methods(role_src, "_media"), extract_kotlin_methods(KT_ROLE_MEDIA.read_text("utf-8"))
    assert media_dart == media_kt and len(media_dart) >= 12, f"role_media drift: dart={sorted(media_dart - media_kt)} kt={sorted(media_kt - media_dart)}"


def test_parsers_handle_nested_comments_strings_and_multiline_labels() -> None:
    dart = '/* a /* b */ _tts.invokeMethod(\'x\'); */\nfinal s = "_tts.invokeMethod(\'y\')";\n_tts.invokeMethod<Map<String, List<int>>>(\'m1\');\n_media.invokeMapMethod(\'m2\');'
    assert extract_dart_methods(dart, "_tts") == {"m1"} and extract_dart_methods(dart, "_media") == {"m2"}
    kt = 'when (call.method) {\n/* /* n */ "bad" -> Unit */\n"a",\n"b" -> { val z = "}"; when (x) { "in" -> call.argument("arg") } }\n"c" -> call.argument("k")\nelse -> return false\n}'
    assert extract_kotlin_methods(kt) == {"a", "b", "c"}
