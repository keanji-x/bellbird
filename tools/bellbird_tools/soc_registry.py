"""Canonical stdlib-only loader and validator for `crates/voice-hal/soc_registry.toml`."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SOC_REGISTRY_PATH = REPO_ROOT / "crates" / "voice-hal" / "soc_registry.toml"


@dataclass(frozen=True)
class HexagonTarget:
    """Declarative Qualcomm Hexagon HTP architecture bucket."""

    name: str
    htp_arch: str
    soc_model: str
    native_w4a16: bool
    example_socs: str
    models: tuple[tuple[str, str], ...] = ()
    vtcm_mb: int = 0

    @property
    def target_tag(self) -> str:
        return f"qnn:{self.name}"

    @property
    def preferred_weight_bits(self) -> int:
        return 4 if self.native_w4a16 else 8


def load_soc_registry(
    registry_path: Path = SOC_REGISTRY_PATH,
    *,
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Load and validate `soc_registry.toml` schema invariants."""
    if registry_path.is_symlink() or not registry_path.is_file():
        raise error_cls(f"Expected regular registry file: {registry_path}")
    data = tomllib.loads(registry_path.read_text(encoding="utf-8"))
    schema_version = data.get("schema_version")
    if type(schema_version) is not int or schema_version != 1:
        raise error_cls(f"Unsupported soc_registry.toml schema_version: {schema_version!r}")

    arches = data.get("hexagon_arch")
    socs = data.get("soc")
    if not isinstance(arches, list) or not arches or not all(isinstance(r, dict) for r in arches):
        raise error_cls("soc_registry.toml must define a non-empty [[hexagon_arch]] list")
    if not isinstance(socs, list) or not socs or not all(isinstance(r, dict) for r in socs):
        raise error_cls("soc_registry.toml must define a non-empty [[soc]] list")

    seen: set[int] = set()
    for entry in arches:
        arch = entry.get("arch")
        target_tag = entry.get("target_tag")
        raw_w4 = entry.get("native_w4a16")
        pref_bits = entry.get("preferred_weight_bits")
        default_model = entry.get("default_qnn_soc_model")
        example_socs = entry.get("example_socs")
        if type(arch) is not int or not (68 <= arch <= 99):
            raise error_cls(f"Invalid Hexagon arch: {arch!r}")
        if type(raw_w4) is not bool:
            raise error_cls(f"native_w4a16 must be bool for v{arch}: {raw_w4!r}")
        if type(pref_bits) is not int or pref_bits != (4 if raw_w4 else 8):
            raise error_cls(f"Inconsistent preferred_weight_bits={pref_bits!r} for v{arch}")
        if type(default_model) is not int or default_model <= 0:
            raise error_cls(f"Invalid default_qnn_soc_model={default_model!r} for v{arch}")
        vtcm_mb = entry.get("vtcm_mb", 0)
        if type(vtcm_mb) is not int or not (0 <= vtcm_mb <= 64):
            raise error_cls(f"Invalid vtcm_mb={vtcm_mb!r} for v{arch} (expected int in 0..=64)")
        if type(example_socs) is not str or not example_socs:
            raise error_cls(f"example_socs must be non-empty str for v{arch}")
        if arch in seen:
            raise error_cls(f"Duplicate Hexagon arch: {arch}")
        if type(target_tag) is not str or target_tag != f"qnn:v{arch}":
            raise error_cls(f"Mismatched target_tag {target_tag!r} for arch {arch}")
        if not any(
            s.get("vendor") == "qualcomm"
            and type(s.get("hexagon_arch")) is int
            and s.get("hexagon_arch") == arch
            and type(s.get("qnn_soc_model")) is int
            and s.get("qnn_soc_model") == default_model
            for s in socs
        ):
            raise error_cls(
                f"default_qnn_soc_model={default_model} for v{arch} matches no [[soc]] entry"
            )
        seen.add(arch)

    valid_fp16 = {"supported", "unsupported", "unknown"}
    for entry in socs:
        soc_id = entry.get("id", "<unknown>")
        native_fp16 = entry.get("native_fp16", "unknown")
        if type(native_fp16) is not str or native_fp16 not in valid_fp16:
            raise error_cls(
                f"Invalid native_fp16={native_fp16!r} for soc {soc_id!r} "
                "(expected 'supported', 'unsupported', or 'unknown')"
            )
        physical_vtcm_mb = entry.get("physical_vtcm_mb", 0)
        if type(physical_vtcm_mb) is not int or not (0 <= physical_vtcm_mb <= 64):
            raise error_cls(
                f"Invalid physical_vtcm_mb={physical_vtcm_mb!r} for soc {soc_id!r} "
                "(expected int in 0..=64)"
            )
        if entry.get("vendor") != "qualcomm":
            if physical_vtcm_mb != 0:
                raise error_cls(
                    f"Non-Qualcomm soc {soc_id!r} must set physical_vtcm_mb=0, got {physical_vtcm_mb}"
                )
            if native_fp16 != "unknown":
                raise error_cls(
                    f"Non-Qualcomm soc {soc_id!r} must set native_fp16='unknown', got {native_fp16!r}"
                )
        entry["native_fp16"] = native_fp16
        entry["physical_vtcm_mb"] = physical_vtcm_mb

    return data


def load_hexagon_targets(
    registry_path: Path = SOC_REGISTRY_PATH,
    *,
    error_cls: type[Exception] = ValueError,
) -> dict[str, HexagonTarget]:
    """Load validated Hexagon HTP target buckets from `soc_registry.toml`."""
    data = load_soc_registry(registry_path, error_cls=error_cls)
    socs = data["soc"]
    targets: dict[str, HexagonTarget] = {}
    for entry in data["hexagon_arch"]:
        arch = entry["arch"]
        name = f"v{arch}"
        targets[name] = HexagonTarget(
            name=name,
            htp_arch=str(arch),
            soc_model=str(entry["default_qnn_soc_model"]),
            native_w4a16=entry["native_w4a16"],
            example_socs=entry["example_socs"],
            models=tuple(
                (soc["id"], str(soc["qnn_soc_model"]))
                for soc in socs
                if soc.get("vendor") == "qualcomm"
                and soc.get("backend") == "qnn"
                and soc.get("hexagon_arch") == arch
                and soc.get("status") in ("verified", "compat")
                and type(soc.get("qnn_soc_model")) is int
                and soc["qnn_soc_model"] > 0
                and isinstance(soc.get("id"), str)
            ),
            vtcm_mb=entry.get("vtcm_mb", 0),
        )
    return targets
