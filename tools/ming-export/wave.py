"""Name the six fixed W8A16 AudioVAE stages for the Ming runtime."""

import sys
from pathlib import Path

from frame import export

source, output = map(Path, sys.argv[1:])
for i in range(6):
    export(
        source / f"block{i}.fixed.onnx",
        output / f"ming.wave{i}.onnx",
        ["input"],
        ["output"],
    )
