"""Stdlib-only facade loading `tools/qtts-packer/qtts_packer/header.py` directly.

Loads the single canonical header parser file via `importlib.util` so callers
such as `scripts/bbpack.py` and `scripts/build-apk.py` stay 100% stdlib-only
(never executing `qtts_packer/__init__.py` or importing `numpy`) with zero
duplicated parsing logic.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_HEADER_PATH = Path(__file__).resolve().parents[1] / "qtts-packer" / "qtts_packer" / "header.py"
_SPEC = importlib.util.spec_from_file_location("_bellbird_qtts_header_impl", _HEADER_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load canonical QTTS header module from {_HEADER_PATH}")
_IMPL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_IMPL)

QTTS_MAGIC = _IMPL.QTTS_MAGIC
QTTS_VERSION = _IMPL.QTTS_VERSION
QTTS_HEADER_LEN = _IMPL.QTTS_HEADER_LEN
QTTS_FLAG_ENCODER_STRIPPED = _IMPL.QTTS_FLAG_ENCODER_STRIPPED
QTTS_FLAG_VOCAB_PRUNED = _IMPL.QTTS_FLAG_VOCAB_PRUNED
QTTS_FLAG_HAS_PREFIX_KV = _IMPL.QTTS_FLAG_HAS_PREFIX_KV
MAX_META_BYTES = _IMPL.MAX_META_BYTES
MAX_VOCAB_BYTES = _IMPL.MAX_VOCAB_BYTES
MAX_PREFIX_INDEX_BYTES = _IMPL.MAX_PREFIX_INDEX_BYTES
MAX_TENSOR_INDEX_BYTES = _IMPL.MAX_TENSOR_INDEX_BYTES
MAX_TENSORS = _IMPL.MAX_TENSORS
MIN_TENSOR_INDEX_ENTRY_BYTES = _IMPL.MIN_TENSOR_INDEX_ENTRY_BYTES
verify_qtts_header_bytes = _IMPL.verify_qtts_header_bytes
read_qtts_header = _IMPL.read_qtts_header

__all__ = [
    "QTTS_MAGIC",
    "QTTS_VERSION",
    "QTTS_HEADER_LEN",
    "QTTS_FLAG_ENCODER_STRIPPED",
    "QTTS_FLAG_VOCAB_PRUNED",
    "QTTS_FLAG_HAS_PREFIX_KV",
    "MAX_META_BYTES",
    "MAX_VOCAB_BYTES",
    "MAX_PREFIX_INDEX_BYTES",
    "MAX_TENSOR_INDEX_BYTES",
    "MAX_TENSORS",
    "MIN_TENSOR_INDEX_ENTRY_BYTES",
    "verify_qtts_header_bytes",
    "read_qtts_header",
]
