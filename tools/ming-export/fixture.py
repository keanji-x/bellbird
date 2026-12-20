"""Build a fixed, single-frame test and CPU references from a captured LM output."""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

root, graphs, out = map(Path, sys.argv[1:])
options = ort.SessionOptions()
options.intra_op_num_threads = 4


def load(path):
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    keys = [p.name for p in session.get_inputs()]
    return lambda *args: session.run(None, dict(zip(keys, args, strict=True)))[0]


hidden = np.fromfile(root / "decode/check.y", "<f4").reshape(1, 1, 896)
condition = load(root / "stop.onnx")(hidden)
prev = np.fromfile(root / "policy24-book0.latent", "<f4", 64).reshape(1, 1, 64)
z = np.fromfile(root / "longnoise.bin", "<f4", 64, offset=256).reshape(1, 1, 64)
out.mkdir(exist_ok=True, parents=True)
condition.tofile(out / "condition")
prev.tofile(out / "previous")
z.tofile(out / "noise")
flow = load(graphs / "ming.dit.onnx")
agg = load(graphs / "ming.feedback.onnx")
for i in range(3):
    t = np.array([i / 3], "f")
    z += (np.float32((i + 1) / 3) - t) * flow(z, t, condition, prev, np.ones(1, "f"))
z.tofile(out / "latent.ref")
agg(z).tofile(out / "feedback.ref")
