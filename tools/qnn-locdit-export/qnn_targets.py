"""Shared Qualcomm Hexagon targets for offline compilation and APK packaging."""

import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

SOC_REGISTRY_PATH = Path(__file__).resolve().parents[2] / "crates" / "voice-hal" / "soc_registry.toml"


@dataclass(frozen=True)
class HexagonTarget:
    """Declarative Qualcomm Hexagon HTP architecture bucket."""

    name: str
    htp_arch: str
    soc_model: str
    native_w4a16: bool
    example_socs: str
    models: tuple[tuple[str, str], ...] = ()

    @property
    def target_tag(self) -> str:
        return f"qnn:{self.name}"

    @property
    def preferred_weight_bits(self) -> int:
        return 4 if self.native_w4a16 else 8


def load_hexagon_targets(registry_path: Path = SOC_REGISTRY_PATH) -> dict[str, HexagonTarget]:
    """Load Hexagon HTP target buckets from the single source of truth `soc_registry.toml`."""
    if registry_path.is_symlink() or not registry_path.is_file():
        raise RuntimeError(f"Expected regular registry file: {registry_path}")
    data = tomllib.loads(registry_path.read_text(encoding="utf-8"))
    schema_version = data.get("schema_version")
    if type(schema_version) is not int or schema_version != 1:
        raise RuntimeError(f"Unsupported soc_registry.toml schema_version: {schema_version!r}")
    for table in ("soc", "hexagon_arch"):
        rows = data.get(table, [])
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise RuntimeError(f"Invalid [[{table}]] entries in {registry_path}")
    socs = data.get("soc", ())
    targets: dict[str, HexagonTarget] = {}
    for entry in data.get("hexagon_arch", ()):
        arch = entry.get("arch")
        soc_model = entry.get("default_qnn_soc_model")
        native_w4a16 = entry.get("native_w4a16")
        pref_bits = entry.get("preferred_weight_bits")
        example_socs = entry.get("example_socs")
        if type(arch) is not int or not (68 <= arch <= 99):
            raise RuntimeError(f"Invalid Hexagon arch in soc_registry.toml: {arch!r}")
        if type(soc_model) is not int or soc_model <= 0:
            raise RuntimeError(f"Invalid default_qnn_soc_model for v{arch}: {soc_model!r}")
        if type(native_w4a16) is not bool:
            raise RuntimeError(f"native_w4a16 must be bool for v{arch}: {native_w4a16!r}")
        if type(example_socs) is not str or not example_socs:
            raise RuntimeError(f"example_socs must be non-empty str for v{arch}")
        if not any(
            s.get("vendor") == "qualcomm"
            and type(s.get("hexagon_arch")) is int
            and s.get("hexagon_arch") == arch
            and type(s.get("qnn_soc_model")) is int
            and s.get("qnn_soc_model") == soc_model
            for s in socs
        ):
            raise RuntimeError(
                f"default_qnn_soc_model={soc_model} for v{arch} matches no [[soc]] entry"
            )
        name = f"v{arch}"
        if name in targets:
            raise RuntimeError(f"Duplicate hexagon_arch {name} in soc_registry.toml")
        target = HexagonTarget(
            name=name,
            htp_arch=str(arch),
            soc_model=str(soc_model),
            native_w4a16=native_w4a16,
            example_socs=example_socs,
            models=tuple(
                (soc["id"], str(soc["qnn_soc_model"])) for soc in socs
                if soc.get("vendor") == "qualcomm" and soc.get("backend") == "qnn"
                and soc.get("hexagon_arch") == arch and soc.get("status") in ("verified", "compat")
                and type(soc.get("qnn_soc_model")) is int and soc["qnn_soc_model"] > 0
                and isinstance(soc.get("id"), str)
            ),
        )
        if entry.get("target_tag") != target.target_tag:
            raise RuntimeError(f"Expected target_tag={target.target_tag!r} for {name}")
        if type(pref_bits) is not int or pref_bits != target.preferred_weight_bits:
            raise RuntimeError(f"Inconsistent preferred_weight_bits={pref_bits!r} for {name}")
        targets[name] = target
    if not targets:
        raise RuntimeError(f"No [[hexagon_arch]] entries found in {registry_path}")
    return targets


# Single source of truth: `crates/voice-hal/soc_registry.toml`.
HEXAGON_TARGETS: dict[str, HexagonTarget] = load_hexagon_targets()

def resolve_target(arch: str, profile: str | None = None) -> HexagonTarget:
    """Use an architecture default or a registered SoC, never a free-form QNN number."""
    target = HEXAGON_TARGETS[arch]
    if profile is None or profile == f"voxcpm2-npu-{arch}":
        return target
    for soc, model in target.models:
        if profile == f"voxcpm2-npu-{soc}":
            return replace(target, soc_model=model)
    raise ValueError("ModelPack profile and architecture disagree")
