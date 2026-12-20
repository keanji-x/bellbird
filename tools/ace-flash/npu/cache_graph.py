"""Stateful HTP shards for eight-row prefill and single-token ACE Flash decoding."""

import argparse
from pathlib import Path

import numpy as np
from lm_graphs import export
from tower import Graph, tensors

CAPACITY = 328
# Row width 128. Three conv/GDN states followed by one grouped KV pair.
STATE_ROWS = 3 * (3 * 48 + 16 * 128) + 2 * CAPACITY * 4
WIDTH = 128


def layout(capacity):
    if not 8 <= capacity <= 24576:
        raise ValueError("Unsupported LM capacity")
    return (capacity + 64 + 127) // 128 * 128, 3 * (3 * 48 + 16 * 128) + 8 * capacity


def controls(start, n, capacity=CAPACITY):
    """Rotary factors, then right-aligned causal bias for each incoming row."""
    if n not in (1, 8) or start < 0 or start + n > capacity:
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
    def __init__(self, weights, n, capacity=CAPACITY):
        super().__init__(weights, "lm", n)
        self.capacity = capacity
        control_width, self.state_rows = layout(capacity)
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
        # S has shape [head, key, value]. A row sees the decayed prior and
        # this row's rank-one correction. Keep the old state until both uses.
        op, n = self.op, self.n
        if n == 1:
            decay = op("Reshape", op("Exp", op("Max", rate, -14.0)), [heads, 1, 1])
            old = op("Mul", state, decay)
            diff = op("Mul", b, op("Sub", v, op("MatMul", k, old)))
            new = op("Add", old, op("Mul", self.transpose(k, 0, 2, 1), diff))
            return op("Mul", op("MatMul", q, new), 128**-0.5), new

        lower = np.tril(np.ones((n, n), np.float32))
        prefix = self.transpose(op("MatMul", lower, rate), 1, 0)
        prefix = op("Reshape", prefix, [heads, n, 1])

        def exp(x):
            return op("Exp", op("Max", op("Min", x, 0.0), -14.0))

        damping = exp(prefix)
        gaps = exp(op("Sub", prefix, self.transpose(prefix, 0, 2, 1)))
        weights = op("Mul", gaps, lower)
        kt = self.transpose(k, 0, 2, 1)
        rhs = op("Mul", b, op("Sub", v, op("Mul", damping, op("MatMul", k, state))))
        # Eight positions, solve strictly causal corrections by block substitution.
        coeff = op("Mul", op("Mul", op("MatMul", k, kt), gaps), -np.tril(lower, -1))
        coeff = op("Mul", coeff, b)
        rows, cols = np.indices((n, n))
        inverse = op(
            "Add",
            op("Mul", coeff, np.tril(lower, -1) * (rows // 2 == cols // 2)),
            np.eye(n, dtype=np.float32),
        )
        for half in (2, 4):
            mask = (rows // (2 * half) == cols // (2 * half)) & (
                rows // half > cols // half
            )
            cross = op("Mul", coeff, mask.astype(np.float32))
            inverse = op(
                "Add", inverse, op("MatMul", op("MatMul", inverse, cross), inverse)
            )
        updates = op("MatMul", inverse, rhs)
        att = op("Mul", op("MatMul", q, kt), weights)
        out = op(
            "Add",
            op("Mul", damping, op("MatMul", q, state)),
            op("MatMul", att, updates),
        )
        last = self.cut(weights, 1, n - 1, n)
        final = op(
            "Add",
            op("Mul", state, self.cut(damping, 1, n - 1, n)),
            op("MatMul", op("Mul", kt, last), updates),
        )
        return op("Mul", out, 128**-0.5), final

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
        x = self.op("Reshape", self.cut("x", 0, 0, n * 16), [n, 2048])
        for i in range(4 * index, 4 * index + 4):
            x = self.layer(x, i)
        if self.cursor != self.state_rows + self.header_rows or len(self.updates) != 8:
            raise ValueError("Invalid cache layout")
        y = self.op(
            "Concat", self.op("Reshape", x, [16 * n, WIDTH]), *self.updates, axis=0
        )
        self.save("x", y, [self.cursor, WIDTH], [16 * n + self.state_rows, WIDTH], path)


def build(weights, name, path, n, capacity=CAPACITY):
    if name in ("write", "inject"):
        export(weights, name, path, rows=n)
    else:
        index = int(name.removeprefix("music"))
        if index not in range(6):
            raise ValueError("Invalid shard")
        CachedGraph(weights, n, capacity).shard(index, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=int, default=CAPACITY)
    args = parser.parse_args()
    weights = tensors(args.model)
    for n, suffix in [(1, ""), (8, ".pf8")]:
        build(
            weights,
            args.name,
            args.output / (args.name + suffix + ".onnx"),
            n,
            args.capacity,
        )
