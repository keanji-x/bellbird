"""Binary writer & reader for `.qtts` (`QTTS0001` v1) matching `docs/QTTS_FORMAT.md`
and `crates/voice-models/src/qtts_format.rs` byte-for-byte.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Iterator

import numpy as np

from .quant import align_up
from .vocab_prune import PrunedVocab

QTTS_MAGIC = b"QTTS0001"
QTTS_VERSION = 1
QTTS_HEADER_LEN = 128

QTTS_FLAG_ENCODER_STRIPPED = 1 << 0
QTTS_FLAG_VOCAB_PRUNED = 1 << 1
QTTS_FLAG_HAS_PREFIX_KV = 1 << 2


class TensorModule(IntEnum):
    TEXT_EMBEDDING = 0
    TALKER = 1
    CODE_PREDICTOR = 2
    CODE2WAV = 3
    OTHER = 4


class QuantDType(IntEnum):
    F32 = 0
    F16 = 1
    BF16 = 2
    Q8_0G32 = 3
    Q4_0G32 = 4
    Q8_ROW = 5


@dataclass
class PrefixKvBlob:
    voice_id: str
    num_layers: int
    prefix_len: int
    num_kv_heads: int
    head_dim: int
    kv_dtype: QuantDType
    k_bytes: bytes
    v_bytes: bytes


@dataclass
class TensorBlob:
    name: str
    module: TensorModule
    dtype: QuantDType
    group_size: int
    shape: tuple[int, ...]
    payload: bytes


@dataclass
class QttsReadback:
    version: int
    flags: int
    model_fingerprint: bytes
    metadata: dict[str, Any]
    vocab_count: int
    orig_vocab_size: int
    pruned_to_orig_ids: np.ndarray | None
    prefix_kv: dict[str, dict[str, Any]] = field(default_factory=dict)
    tensors: dict[str, dict[str, Any]] = field(default_factory=dict)


@contextmanager
def _atomic_output(path: Path) -> Iterator[BinaryIO]:
    """Publish a complete file without truncating an inode still mapped by readers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    )
    try:
        with tmp:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    except BaseException:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def write_qtts_container(
    output_path: Path,
    metadata: dict[str, Any],
    tensors: list[TensorBlob],
    vocab: PrunedVocab | None,
    prefix_kvs: list[PrefixKvBlob],
    flags: int,
) -> bytes:
    """Serialize all sections into a 64-byte aligned `.qtts` container file.

    Returns the 16-byte `model_fingerprint`.
    """
    meta_bytes = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    # Build Section 2: Pruned Vocab
    if vocab is not None:
        remap_bytes = vocab.pruned_to_orig_ids.astype("<u4").tobytes()
        vocab_bytes = (
            struct.pack(
                "<IIII",
                len(vocab.pruned_to_orig_ids),
                vocab.orig_vocab_size,
                len(vocab.pruned_tokenizer_json),
                0,
            )
            + remap_bytes
            + vocab.pruned_tokenizer_json
        )
    else:
        vocab_bytes = b""

    # Compute section offsets (all 64-byte aligned)
    meta_off = align_up(QTTS_HEADER_LEN, 64)
    vocab_off = align_up(meta_off + len(meta_bytes), 64)
    prefix_kv_off = align_up(vocab_off + len(vocab_bytes), 64)

    # Compute exact length of Section 3 (Prefix KV Index)
    prefix_index_len = 8 if prefix_kvs else 0
    for pk in prefix_kvs:
        prefix_index_len += 4 + len(pk.voice_id.encode("utf-8")) + 52

    tensor_index_off = align_up(prefix_kv_off + prefix_index_len, 64)

    # Compute exact length of Section 4 (Tensor Index)
    tensor_index_len = 0
    for t in tensors:
        tensor_index_len += 4 + len(t.name.encode("utf-8")) + 56

    # Section 5: 64B-aligned payloads (Prefix KV K/V blobs, then Tensor payloads)
    cursor = align_up(tensor_index_off + tensor_index_len, 64)

    prefix_index_parts = []
    payload_writes: list[tuple[int, bytes]] = []
    if prefix_kvs:
        prefix_index_parts.append(struct.pack("<II", len(prefix_kvs), 0))
        for pk in prefix_kvs:
            vid_bytes = pk.voice_id.encode("utf-8")
            k_off = align_up(cursor, 64)
            k_len = len(pk.k_bytes)
            payload_writes.append((k_off, pk.k_bytes))
            v_off = align_up(k_off + k_len, 64)
            v_len = len(pk.v_bytes)
            payload_writes.append((v_off, pk.v_bytes))
            cursor = align_up(v_off + v_len, 64)
            prefix_index_parts.append(
                struct.pack("<I", len(vid_bytes))
                + vid_bytes
                + struct.pack(
                    "<IIIIHHQQQQ",
                    pk.num_layers,
                    pk.prefix_len,
                    pk.num_kv_heads,
                    pk.head_dim,
                    int(pk.kv_dtype),
                    0,
                    k_off,
                    k_len,
                    v_off,
                    v_len,
                )
            )
    prefix_kv_index_bytes = b"".join(prefix_index_parts)
    assert len(prefix_kv_index_bytes) == prefix_index_len

    tensor_index_parts = []
    for t in tensors:
        name_bytes = t.name.encode("utf-8")
        if len(t.shape) > 4:
            raise ValueError(f"Tensor {t.name} has ndim={len(t.shape)} > 4")
        shape4 = list(t.shape) + [0] * (4 - len(t.shape))
        d_off = align_up(cursor, 64)
        d_len = len(t.payload)
        payload_writes.append((d_off, t.payload))
        cursor = align_up(d_off + d_len, 64)
        tensor_index_parts.append(
            struct.pack("<I", len(name_bytes))
            + name_bytes
            + struct.pack(
                "<HHHHQQQQQQ",
                int(t.module),
                int(t.dtype),
                t.group_size,
                len(t.shape),
                shape4[0],
                shape4[1],
                shape4[2],
                shape4[3],
                d_off,
                d_len,
            )
        )
    tensor_index_bytes = b"".join(tensor_index_parts)
    assert len(tensor_index_bytes) == tensor_index_len

    # Hash the canonical bytes in file order, including every scale and quant.
    # The v1 header still stores the first 128 bits of SHA-256.
    fp_hash = hashlib.sha256()
    fp_hash.update(meta_bytes)
    fp_hash.update(vocab_bytes)
    fp_hash.update(prefix_kv_index_bytes)
    fp_hash.update(tensor_index_bytes)
    for _, blob in payload_writes:
        fp_hash.update(blob)
    fingerprint = fp_hash.digest()[:16]

    # Build 128-byte fixed header + IEEE CRC32 over first 100 bytes
    hdr_prefix = struct.pack(
        "<8sII16sQQQQQQQQI",
        QTTS_MAGIC,
        QTTS_VERSION,
        flags,
        fingerprint,
        meta_off,
        len(meta_bytes),
        vocab_off if vocab_bytes else 0,
        len(vocab_bytes),
        prefix_kv_off if prefix_kv_index_bytes else 0,
        len(prefix_kv_index_bytes),
        tensor_index_off,
        len(tensor_index_bytes),
        len(tensors),
    )
    assert len(hdr_prefix) == 100
    crc = zlib.crc32(hdr_prefix) & 0xFFFFFFFF
    header = hdr_prefix + struct.pack("<I24s", crc, b"\x00" * 24)
    assert len(header) == QTTS_HEADER_LEN

    with _atomic_output(output_path) as f:
        def write_at(offset: int, data: bytes) -> None:
            if not data:
                return
            pos = f.tell()
            if offset > pos:
                f.write(b"\x00" * (offset - pos))
            elif offset < pos:
                raise RuntimeError(f"Overlapping section write at 0x{offset:x} < 0x{pos:x}")
            f.write(data)

        write_at(0, header)
        write_at(meta_off, meta_bytes)
        if vocab_bytes:
            write_at(vocab_off, vocab_bytes)
        if prefix_kv_index_bytes:
            write_at(prefix_kv_off, prefix_kv_index_bytes)
        write_at(tensor_index_off, tensor_index_bytes)
        for off, blob in payload_writes:
            write_at(off, blob)

    return fingerprint


def inspect_qtts_container(path: Path) -> QttsReadback:
    """Parse and verify a `.qtts` container file (header CRC32, 64B alignment, all sections)."""
    raw = path.read_bytes()
    if len(raw) < QTTS_HEADER_LEN:
        raise ValueError("File smaller than 128B QTTS header")
    (
        magic,
        version,
        flags,
        fingerprint,
        meta_off,
        meta_len,
        vocab_off,
        vocab_len,
        pkv_off,
        pkv_len,
        tidx_off,
        tidx_len,
        tensor_count,
        header_crc,
    ) = struct.unpack_from("<8sII16sQQQQQQQQII", raw, 0)

    if magic != QTTS_MAGIC:
        raise ValueError(f"Invalid magic: {magic!r}")
    if version != QTTS_VERSION:
        raise ValueError(f"Unsupported version: {version}")
    actual_crc = zlib.crc32(raw[:100]) & 0xFFFFFFFF
    if actual_crc != header_crc:
        raise ValueError(f"Header CRC32 mismatch: expected 0x{header_crc:08x}, got 0x{actual_crc:08x}")

    metadata = json.loads(raw[meta_off : meta_off + meta_len].decode("utf-8"))

    vocab_count = 0
    orig_vocab_size = 0
    pruned_ids = None
    if vocab_len >= 16:
        vocab_count, orig_vocab_size, tok_json_len, _ = struct.unpack_from("<IIII", raw, vocab_off)
        remap_start = vocab_off + 16
        remap_end = remap_start + vocab_count * 4
        pruned_ids = np.frombuffer(raw[remap_start:remap_end], dtype="<u4").copy()
        assert remap_end + tok_json_len <= vocab_off + vocab_len

    prefix_kv: dict[str, dict[str, Any]] = {}
    if pkv_len >= 8:
        v_count, _ = struct.unpack_from("<II", raw, pkv_off)
        pos = pkv_off + 8
        for _ in range(v_count):
            (vid_len,) = struct.unpack_from("<I", raw, pos)
            pos += 4
            vid = raw[pos : pos + vid_len].decode("utf-8")
            pos += vid_len
            n_layers, plen, n_kv, hdim, kv_dt, _, k_off, k_len, v_off, v_len = struct.unpack_from(
                "<IIIIHHQQQQ", raw, pos
            )
            pos += 52
            assert k_off % 64 == 0 and v_off % 64 == 0
            prefix_kv[vid] = {
                "num_layers": n_layers,
                "prefix_len": plen,
                "num_kv_heads": n_kv,
                "head_dim": hdim,
                "kv_dtype": QuantDType(kv_dt),
                "k_offset": k_off,
                "k_len": k_len,
                "v_offset": v_off,
                "v_len": v_len,
            }

    tensors: dict[str, dict[str, Any]] = {}
    pos = tidx_off
    for _ in range(tensor_count):
        (name_len,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        name = raw[pos : pos + name_len].decode("utf-8")
        pos += name_len
        mod, dt, gs, ndim, d0, d1, d2, d3, d_off, d_len = struct.unpack_from(
            "<HHHHQQQQQQ", raw, pos
        )
        pos += 56
        assert d_off % 64 == 0, f"Tensor {name} offset 0x{d_off:x} not 64B aligned"
        tensors[name] = {
            "module": TensorModule(mod),
            "dtype": QuantDType(dt),
            "group_size": gs,
            "shape": tuple([d0, d1, d2, d3][:ndim]),
            "data_offset": d_off,
            "data_len": d_len,
        }

    return QttsReadback(
        version=version,
        flags=flags,
        model_fingerprint=fingerprint,
        metadata=metadata,
        vocab_count=vocab_count,
        orig_vocab_size=orig_vocab_size,
        pruned_to_orig_ids=pruned_ids,
        prefix_kv=prefix_kv,
        tensors=tensors,
    )
