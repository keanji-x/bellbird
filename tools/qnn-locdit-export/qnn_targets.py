"""Shared Qualcomm Hexagon targets for offline compilation and APK packaging."""

import sys
from dataclasses import replace
from pathlib import Path

_TOOLS_DIR = str(Path(__file__).resolve().parents[1])
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from bellbird_tools.soc_registry import (  # noqa: E402
    SOC_REGISTRY_PATH,
    HexagonTarget,
    load_hexagon_targets as _load_hexagon_targets,
)


def load_hexagon_targets(registry_path: Path = SOC_REGISTRY_PATH) -> dict[str, HexagonTarget]:
    """Load Hexagon HTP target buckets, preserving `RuntimeError` contract for callers."""
    return _load_hexagon_targets(registry_path, error_cls=RuntimeError)

# Single source of truth: `crates/voice-hal/soc_registry.toml`.
HEXAGON_TARGETS: dict[str, HexagonTarget] = load_hexagon_targets()

__all__ = [
    "HEXAGON_TARGETS",
    "SOC_REGISTRY_PATH",
    "HexagonTarget",
    "load_hexagon_targets",
    "resolve_target",
]


def resolve_target(arch: str, profile: str | None = None) -> HexagonTarget:
    """Use an architecture default or a registered SoC, never a free-form QNN number."""
    target = HEXAGON_TARGETS[arch]
    if profile is None or profile == f"voxcpm2-npu-{arch}":
        return target
    for soc, model in target.models:
        if profile == f"voxcpm2-npu-{soc}":
            return replace(target, soc_model=model)
    raise ValueError("ModelPack profile and architecture disagree")
