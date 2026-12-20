"""Give the Ming dense acoustic graphs stable public I/O names for ABI v3."""

import argparse
import hashlib
from pathlib import Path

import onnx
from onnx import helper


def export(source, dest, inputs, outputs, time_input=False):
    model = onnx.load(source)
    graph = model.graph
    ports = [*graph.input, *graph.output]
    names = [*inputs, *outputs]
    if len(graph.input) != len(inputs) or len(graph.output) != len(outputs):
        raise ValueError(f"unexpected I/O count in {source.name}")
    rename = {p.name: name for p, name in zip(ports, names, strict=True)}
    if time_input:
        time = graph.input[1]
        if time.name != "t" or time.type.tensor_type.shape.dim:
            raise ValueError("expected scalar timestep")
        time.type.tensor_type.shape.dim.add().dim_value = 1
        rename[time.name] = "scalar_time"
        graph.node.insert(0, helper.make_node("Squeeze", ["time"], ["scalar_time"]))
    for node in graph.node:
        for refs in (node.input, node.output):
            for i, key in enumerate(refs):
                refs[i] = rename.get(key, key)
    for p, name in zip(ports, names, strict=True):
        p.name = name
    onnx.checker.check_model(model)
    onnx.save(model, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    flow = args.dest / "ming.dit.onnx"
    agg = args.dest / "ming.feedback.onnx"
    export(
        args.source / "guided.fixed.onnx",
        flow,
        ["latent", "time", "condition", "previous", "guidance"],
        ["velocity"],
        True,
    )
    export(args.source / "agg.fixed.onnx", agg, ["latent"], ["embedding"])
    # Fixture identity only. A packaged model uses its QTTS fingerprint.
    h = hashlib.sha256()
    for path in (flow, agg):
        with path.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
    print(h.hexdigest()[:32])
