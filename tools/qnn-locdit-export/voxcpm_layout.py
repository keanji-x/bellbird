"""Shared VoxCPM2 graph layout. No exporter, SDK or device dependencies."""
from dataclasses import dataclass
from pathlib import Path
import re
import tomllib


@dataclass(frozen=True)
class GraphGroup:
    primary: str
    lm: bool

    @property
    def b4(self) -> str:
        return self.primary.removesuffix(".b1") + ".b4"

    @property
    def sources(self) -> tuple[str, str]:
        # The compiler derives LM B4 from decode. Acoustic B4 is exported.
        return self.primary, self.primary + ".pf16" if self.lm else self.b4

    @property
    def contexts(self) -> tuple[str, ...]:
        return (*self.sources, self.b4) if self.lm else self.sources

    @property
    def weights(self) -> str:
        return self.primary + ".ctx_qnn.bin"


def _groups() -> tuple[GraphGroup, ...]:
    profile = Path(__file__).resolve().parents[2] / "build/profiles/_voxcpm2_qnn_full.toml"
    with profile.open("rb") as f:
        names = tomllib.load(f)["accel"]["subgraphs"]
    groups = []
    for name in names:
        if not re.fullmatch(r"voxcpm2\.[a-z0-9_]+(?:_lm(?:\.p[0-9]+)?|\.b1)", name):
            raise ValueError(f"Unrecognized VoxCPM2 graph: {name}")
        groups.append(GraphGroup(name, "_lm" in name))
    if not groups or len(set(names)) != len(groups):
        raise ValueError("Expected distinct Full-NPU graph names")
    return tuple(groups)


GROUPS = _groups()
PRIMARY = tuple(g.primary for g in GROUPS)
LM_SHARDS = tuple(g.primary for g in GROUPS if g.lm)
ACOUSTIC = tuple(g.primary for g in GROUPS if not g.lm)
B4 = tuple(g.b4 for g in GROUPS)
LM_B4 = frozenset(g.b4 for g in GROUPS if g.lm)
INPUTS = frozenset(name + ".onnx" for g in GROUPS for name in g.sources)
LM_INPUTS = frozenset(name + ".onnx" for g in GROUPS if g.lm for name in g.sources)
WEIGHTS = {g.primary: g.weights for g in GROUPS}
ARTIFACTS = frozenset(name + ".ctx.onnx" for g in GROUPS for name in g.contexts) | frozenset(WEIGHTS.values())
PF16_RESIDUAL_LAYOUT_KEY = "bellbird.residual_layout"
PF16_RESIDUAL_LAYOUT_VALUE = "4d"
