"""Compare the phone fixture with FP32 on the same frame. Not an audio metric."""

import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
for name, size in [("latent", 64), ("feedback", 896)]:
    ref, actual = (np.fromfile(root / f"{name}.{ext}", "<f4") for ext in ("ref", "bin"))
    if ref.size != size or actual.size != size or not np.linalg.norm(ref):
        raise ValueError(f"{name}: invalid or empty fixture")
    relative = np.linalg.norm(actual - ref) / np.linalg.norm(ref)
    print(f"{name}: relative L2={relative:.6f}, max abs={abs(actual - ref).max():.6f}")
    if not relative < 0.01:
        raise ValueError(f"{name}: exceeds 1% regression tolerance for this fixture")
