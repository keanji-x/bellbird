"""Stateful HTP shards for eight-row prefill and single-token ACE Flash decoding."""

import argparse
import json
from pathlib import Path

import numpy as np
from lm_graphs import export
from tower import Graph, tensors

CAPACITY = 328
# Row width 128. Three conv/GDN states followed by one grouped KV pair per 4 layers.
STATE_ROWS = 3 * (3 * 48 + 16 * 128) + 2 * CAPACITY * 4
WIDTH = 128


def layout(capacity, layers=4):
    if not 8 <= capacity <= 24576:
        raise ValueError("Unsupported LM capacity")
    if layers % 4 != 0 or layers <= 0:
        raise ValueError("layers must be a positive multiple of 4")
    groups = layers // 4
    return (capacity + 64 + 127) // 128 * 128, groups * (3 * (3 * 48 + 16 * 128) + 8 * capacity)


def controls(start, n, capacity=CAPACITY):
    """Rotary factors, then right-aligned causal bias for each incoming row."""
    if n not in (1, 8, 16) or start < 0 or start + n > capacity:
        raise ValueError("Invalid attention span")
    result = np.zeros((n, layout(capacity)[0]), np.float32)
    angles = np.outer(start + np.arange(n), 1e7 ** (-np.arange(32) / 32))
    result[:, :32], result[:, 32:64] = np.cos(angles), np.sin(angles)
    pos = np.arange(capacity)
    valid = (pos >= capacity - n - start) & (
        pos <= capacity - n + np.arange(n)[:, None]
    )
    result[:, 64 : 64 + capacity] = np.where(valid, 0.0, -10000.0)
    return result.reshape(-1, WIDTH)


class CachedGraph(Graph):
    def __init__(self, weights, n, capacity=CAPACITY, layers=4, quant=None, calib=None):
        super().__init__(weights, "lm", n, quant=quant, calib=calib)
        self.capacity = capacity
        self.shard_layers = layers
        control_width, self.state_rows = layout(capacity, layers=layers)
        self.header_rows = n * (16 + control_width // WIDTH)
        self.cursor = self.header_rows
        self.updates = []
        self.control = self.op(
            "Reshape", self.cut("x", 0, n * 16, self.header_rows), [n, control_width]
        )

    def read(self, *dims):
        rows, rem = divmod(int(np.prod(dims)), WIDTH)
        if rem:
            raise ValueError("Cache shape is not aligned")
        lo = self.cursor
        self.cursor += rows
        return self.op("Reshape", self.cut("x", 0, lo, self.cursor), list(dims))

    def write(self, value):
        self.updates.append(self.op("Reshape", value, [-1, WIDTH]))

    def conv_window(self, projected):
        window = self.op("Concat", self.read(3, 6144), projected, axis=0)
        self.write(self.cut(window, 0, self.n, self.n + 3))
        return window, [0, 0, 0, 0], self.n + 3

    def recurrence(self, q, k, v, b, rate, heads=16):
        state = self.read(heads, 128, 128)
        y, updated = self.delta(q, k, v, b, rate, state, heads)
        self.write(updated)
        return y

    def delta(self, q, k, v, b, rate, state, heads):
        return self.delta_block(q, k, v, b, rate, state, self.n, heads=heads)

    def rotary_factors(self):
        return self.cut(self.control, 1, 0, 32), self.cut(self.control, 1, 32, 64)

    def kv_window(self, k, v):
        def append(x):
            history = self.read(2, self.capacity, 256)
            y = self.op(
                "Concat", self.cut(history, 1, self.n, self.capacity), x, axis=1
            )
            self.write(y)
            return y

        return append(k), append(v)

    def attend(self, q, k, v, d, causal=False):
        if not causal:
            raise ValueError("Only causal attention is supported")
        logits = self.op(
            "Mul", self.op("MatMul", q, self.transpose(k, 0, 2, 1)), d**-0.5
        )
        biased = self.op(
            "Add", logits, self.cut(self.control, 1, 64, 64 + self.capacity)
        )
        return self.op("MatMul", self.op("Softmax", biased, axis=-1), v)

    def shard(self, index, path):
        n = self.n
        L = self.shard_layers
        x = self.op("Reshape", self.cut("x", 0, 0, n * 16), [n, 2048])
        for i in range(L * index, L * index + L):
            x = self.layer(x, i)
        expected_updates = 2 * L
        if self.cursor != self.state_rows + self.header_rows or len(self.updates) != expected_updates:
            raise ValueError("Invalid cache layout")
        y = self.op(
            "Concat", self.op("Reshape", x, [16 * n, WIDTH]), *self.updates, axis=0
        )
        self.save("x", y, [self.cursor, WIDTH], [16 * n + self.state_rows, WIDTH], path)


def build(weights, name, path, n, capacity=CAPACITY, layers=4, quant=None, calib=None):
    if name in ("write", "inject"):
        export(weights, name, path, rows=n, quant=quant, calib=calib)
    else:
        index = int(name.removeprefix("music").removeprefix("lm"))
        if index not in range(24 // layers):
            raise ValueError("Invalid shard")
        CachedGraph(weights, n, capacity, layers=layers, quant=quant, calib=calib).shard(index, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=int, default=CAPACITY)
    parser.add_argument("--layers", type=int, default=4, choices=[4, 8])
    parser.add_argument("--prefill", type=int, default=8, choices=[8, 16])
    parser.add_argument("--quant", choices=["w4a16", "w8a16", "w8a8"], default=None)
    parser.add_argument("--calib", type=Path, default=None)
    args = parser.parse_args()
    weights = tensors(args.model)
    calib = json.loads(args.calib.read_text()) if args.calib else None
    for n, suffix in [(1, ""), (args.prefill, f".pf{args.prefill}")]:
        build(
            weights,
            args.name,
            args.output / (args.name + suffix + ".onnx"),
            n,
            args.capacity,
            layers=args.layers,
            quant=args.quant,
            calib=calib,
        )
