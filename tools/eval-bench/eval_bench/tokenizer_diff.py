"""Layer 1. IDs in the report are original embedding IDs on both sides."""

import importlib.util
import itertools
import json
import struct
from difflib import SequenceMatcher

import regex

from . import MODELS, QWEN, ROOT, corpus, report

HF = MODELS / "Qwen3-TTS-12Hz-1.7B-CustomVoice"
HF_PATTERN = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
RUST_PATTERN = regex.compile(
    r"(?ai:'s|'t|'re|'ve|'m|'ll|'d)|[\r\n]+|[0-9]| ?[A-Za-z]+| +|(?:(?![\x00-\x7f])[\p{Alphabetic}\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af])+|.",
    regex.DOTALL,
)


def byte_table():
    extra = iter(range(256, 512))
    return [
        chr(i if 33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255 else next(extra))
        for i in range(256)
    ]


TABLE = byte_table()
REVERSE = {ch: i for i, ch in enumerate(TABLE)}


def encode_bytes(piece):
    return "".join(TABLE[b] for b in piece.encode())


def decode_bytes(tokens):
    return bytes(REVERSE[c] for tok in tokens for c in tok)


class Official:
    def __init__(self, root=HF):
        self.vocab = json.loads((root / "vocab.json").read_text())
        lines = (root / "merges.txt").read_text().splitlines()
        self.ranks = {
            tuple(line.split()): i
            for i, line in enumerate(lines)
            if line and not line.startswith("#version:")
        }

    def encode(self, text):
        output = []
        for piece in HF_PATTERN.findall(text):
            items = list(encode_bytes(piece))
            while len(items) > 1:
                pairs = itertools.pairwise(items)
                best = min(
                    (p for p in pairs if p in self.ranks),
                    key=self.ranks.get,
                    default=None,
                )
                if best is None:
                    break
                merged = []
                i = 0
                while i < len(items):
                    if i + 1 < len(items) and (items[i], items[i + 1]) == best:
                        merged.append(items[i] + items[i + 1])
                        i += 2
                    else:
                        merged.append(items[i])
                        i += 1
                items = merged
            output.extend(items)
        return output


_QTTS_HEADER_MOD = None


def _read_qtts_header(path):
    global _QTTS_HEADER_MOD
    try:
        from qtts_packer.header import read_qtts_header
    except ImportError:
        if _QTTS_HEADER_MOD is None:
            header_path = ROOT / "tools" / "qtts-packer" / "qtts_packer" / "header.py"
            spec = importlib.util.spec_from_file_location("_eval_bench_qtts_header", header_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load canonical QTTS header parser from {header_path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _QTTS_HEADER_MOD = mod
        read_qtts_header = _QTTS_HEADER_MOD.read_qtts_header
    return read_qtts_header(path, verify_crc=True, error_cls=ValueError)


def load_vocab(path):
    info = _read_qtts_header(path)
    offset, size = info["vocab_offset"], info["vocab_size"]
    if size < 16 or offset + size > info["file_size"] or size > 64 * 1024**2:
        raise ValueError("bad vocab bounds")
    with path.open("rb") as f:
        f.seek(offset)
        count, _, length = struct.unpack("<III4x", f.read(16))
        if 16 + count * 4 + length > size:
            raise ValueError("truncated remap")
        ids = struct.unpack(f"<{count}I", f.read(count * 4))
        vocab = json.loads(f.read(length))["model"]["vocab"]
    return ids, vocab


class Pruned:
    def __init__(self, path=MODELS / QWEN):
        self.remap, tokens = load_vocab(path)
        self.vocab = {}
        self.pruned = {}
        for token, idx in tokens.items():
            if not 0 <= idx < len(self.remap):
                continue
            orig = self.remap[idx]
            if orig >= 151643:
                continue
            if (
                orig == 77091
                and token.startswith("<")
                and token.endswith(">")
                and len(token) > 2
            ):
                token = "assistant"
            if token and all(c in REVERSE for c in token):
                self.vocab[token] = orig
                self.pruned[token] = idx
        if not set(TABLE) <= self.vocab.keys():
            raise ValueError("missing byte fallback")
        self.max_len = min(64, max(map(len, self.vocab)))

    def encode(self, text):
        return [
            token
            for piece in RUST_PATTERN.findall(text)
            for token in self.dp(encode_bytes(piece))
        ]

    def dp(self, s):
        n = len(s)
        if n <= self.max_len and s in self.vocab:
            return [s]
        best = [(n + 1, 0)] * (n + 1)
        prev = [0] * (n + 1)
        best[0] = (0, 0)
        for i in range(n):
            for j in range(i + 1, min(n, i + self.max_len) + 1):
                rank = self.vocab.get(s[i:j])
                if rank is not None:
                    candidate = (best[i][0] + 1, best[i][1] + rank)
                    if candidate < best[j]:
                        best[j] = candidate
                        prev[j] = i
        tokens = []
        while n:
            tokens.append(s[prev[n] : n])
            n = prev[n]
        return tokens[::-1]


def engine_sentences(text):
    """Mirror split_balanced_sentences + normalize_sentence_for_tts."""

    def cjk(c):
        return "\u4e00" <= c <= "\u9fff"

    def clean(s):
        out = ""
        for part in regex.split(r"[\r\n]+", s.strip()):
            if out and part:
                if cjk(out[-1]) or cjk(part[0]):
                    if out[-1] not in "，。！？；：,.!?":
                        out += "，"
                elif not out.endswith(" "):
                    out += " "
            out += part
        return out + "。" if out and cjk(out[-1]) else out

    start = 0
    for end, c in enumerate(text, 1):
        n = end - start
        if (
            n >= 64
            or (n >= 10 and c in "。！？；.!?\n")
            or (n >= 42 and c in "，,：:")
            or end == len(text)
        ):
            if result := clean(text[start:end]):
                yield result
            start = end


def compare(row, hf, dp):
    text = row["text"]
    a, b = hf.encode(text), dp.encode(text)
    x, y = [hf.vocab[t] for t in a], [dp.vocab[t] for t in b]
    if decode_bytes(a) != text.encode() or decode_bytes(b) != text.encode():
        raise ValueError("byte round-trip failed")
    changes = []
    for op, i, j, k, l in SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
        if op != "equal":
            raw = decode_bytes(a[i:j])
            changes.append(
                {
                    "span": raw.decode(errors="backslashreplace"),
                    "hf": x[i:j],
                    "dp": y[k:l],
                    "hf_tokens": a[i:j],
                    "dp_tokens": b[k:l],
                }
            )
    cleaned = list(engine_sentences(text))
    preserved = regex.sub(r"[\s，。]", "", "".join(cleaned)) == regex.sub(
        r"[\s，。]", "", text
    )
    return {
        "id": row["id"],
        "category": row.get("category"),
        "text": text,
        "normalized": cleaned,
        "lossless": preserved,
        "hf_ids": x,
        "dp_ids": y,
        "pruned_ids": [dp.pruned[t] for t in b],
        "equal": x == y,
        "byte_count": sum(len(t) == 1 for t in b),
        "non_ascii_byte_count": sum(len(t) == 1 and REVERSE[t] >= 128 for t in b),
        "changes": changes,
    }


def run(hf_dir=HF, qtts=MODELS / QWEN):
    hf, dp = Official(hf_dir), Pruned(qtts)
    rows = [compare(r, hf, dp) for r in corpus()]
    exact = sum(r["equal"] for r in rows)
    count = sum(len(r["dp_ids"]) for r in rows)
    singles = sum(r["byte_count"] for r in rows)
    summary = {
        "samples": len(rows),
        "equal": exact,
        "exact_rate": exact / len(rows),
        "vocab": len(dp.remap),
        "hf_tokens": sum(len(r["hf_ids"]) for r in rows),
        "dp_tokens": count,
        "byte_tokens": singles,
        "byte_rate": singles / count,
        "non_ascii_byte_tokens": sum(r["non_ascii_byte_count"] for r in rows),
        "lossless": sum(r["lossless"] for r in rows),
    }
    lines = [
        "# Layer 1 · 分词对照",
        "",
        f"原始 ID 全序列一致 {exact}/{len(rows)}，DP 单字节 {singles}/{count} ({singles / count:.2%})，规范化保字 {summary['lossless']}/{len(rows)}。",
        "",
        "|样本|HF|DP|单字节|分歧片段 HF → DP|",
        "|---|---:|---:|---:|---|",
    ]
    for r in rows:
        spans = " · ".join(f"{c['span']!r} {c['hf']} → {c['dp']}" for c in r["changes"])
        lines.append(
            f"|{r['id']}|{len(r['hf_ids'])}|{len(r['dp_ids'])}|{r['byte_count']}|{spans or '一致'}|"
        )
    report("tokenizer_diff", {"summary": summary, "rows": rows}, lines)
    print(summary)
    return summary
