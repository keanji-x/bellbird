"""Generate an experimental VoxCPM2 PF16 ONNX graph for QNN 2.53 on v79.

Usage: python reshape_prefill.py input.pf16.onnx output.pf16.onnx
Always use a separate output. This does not create a release receipt.
"""

import argparse
from pathlib import Path
import re

import numpy as np
import onnx
from onnx import helper, numpy_helper


def reshape_residuals(model):
    graph = model.graph
    if not graph.input or any(
        t.name in {"shapeA", "shapeB"} for t in graph.initializer
    ):
        raise ValueError("Missing input or residual shapes already present")
    dims = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
    if graph.input[0].name != "x_in" or dims != [1, 16, 2048]:
        raise ValueError("Expected the VoxCPM2 PF16 graph")
    for name, shape in (("shapeA", [16, 1, 1, 2048]), ("shapeB", [16, 2048])):
        graph.initializer.append(
            numpy_helper.from_array(np.array(shape, dtype=np.int64), name)
        )

    # Keep each token in the leading axis across Add, quantize and dequantize.
    # Restore the original 2D shape immediately afterwards.
    nodes = []
    consumers = {}
    for op in graph.node:
        for name in op.input:
            consumers.setdefault(name, []).append(op)

    def only_consumer(name, kind):
        uses = consumers.get(name, [])
        # FP16 down-projection layers also reshape the raw residual to [1, S, H].
        if kind == "QuantizeLinear":
            uses = [
                op
                for op in uses
                if not (
                    op.op_type == "Reshape"
                    and list(op.input) == [name, "shape_1_1_h"]
                    and list(op.output) == [name + "_3"]
                )
            ]
        if len(uses) != 1 or uses[0].op_type != kind or uses[0].input[0] != name:
            raise ValueError(f"Expected {name} to feed exactly one {kind}")
        return uses[0]

    restore = set()
    changes = 0
    for node in graph.node:
        output = node.output[0]
        if node.op_type == "Add" and re.fullmatch(r"l\d+_r[12]", output):
            quant = only_consumer(output, "QuantizeLinear")
            dequant = only_consumer(quant.output[0], "DequantizeLinear")
            restore.add(dequant.output[0])
            for index, source in enumerate(list(node.input)):
                reshaped = f"{output}{index}resh"
                nodes.append(
                    helper.make_node("Reshape", [source, "shapeA"], [reshaped])
                )
                node.input[index] = reshaped
        if output in restore:
            node.output[0] = output + "unflat"
            nodes.append(node)
            nodes.append(
                helper.make_node("Reshape", [node.output[0], "shapeB"], [output])
            )
            restore.remove(output)
            changes += 1
        else:
            nodes.append(node)
    if restore or not changes:
        raise ValueError("Unexpected residual QDQ pattern")
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    onnx.checker.check_model(model)
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = onnx.load(args.source)
    count = reshape_residuals(model)
    with args.output.open("xb") as dest:
        onnx.save(model, dest)
    print(f"Updated {count} residual additions")
