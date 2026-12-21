"""Export, resize, calibrate, quantize (block-wise W8A16 QDQ), verify, and compile Ming decode graphs.

Canonical Full-NPU contract for each 4-layer shard ``ming.dec{0..5}`` (default ``capacity=383``):
- Inputs:
  - ``x``: ``float32 [1, 896]``
  - ``past``: ``float32 [1, 16, capacity, 64]``
  - ``cos``: ``float32 [1, 64]``
  - ``sin``: ``float32 [1, 64]``
  - ``mask``: ``float32 [1, 1, 1, capacity + 1]`` (kept in FP16 during QDQ rewrite)
- Outputs:
  - ``hidden``: ``float32 [1, 896]``
  - ``kv``: ``float32 [1, 16, 1, 64]``

Integrates with ``tools/qnn-locdit-export/htp_ops.py`` (shared block-wise W8A16 QDQ helper)
and ``tools/qnn-locdit-export/compile_htp_offline.py`` (offline HTP compilation & manifest).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

_EXPORT_DIR = Path(__file__).resolve().parent
_QNN_EXPORT_DIR = _EXPORT_DIR.parent / "qnn-locdit-export"
_PACKER_DIR = _EXPORT_DIR.parent / "qtts-packer"
for _p in (str(_QNN_EXPORT_DIR), str(_PACKER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_CAPACITY = 383
GROUPS = 6
LAYERS_PER_GROUP = 4
WIDTH = 896
FF = 4864
Q_HEADS = 14
KV_HEADS = 2
HEAD_DIM = 64
DEFAULT_HEADROOM = 1.25
DEFAULT_MAX_REL_L2 = 0.02

INPUT_NAMES = ("x", "past", "cos", "sin", "mask")
OUTPUT_NAMES = ("hidden", "kv")

# Exact 61-op per-layer topology shared between exported shards and block-wise W8A16 QDQ.
EXPECTED_LAYER_OPS: Tuple[str, ...] = (
    # 0..7: input RMSNorm (prescaled by 1/16 to avoid FP16 square overflow)
    "Mul", "Mul", "ReduceMean", "Mul", "Add", "Sqrt", "Div", "Mul",
    # 8..15: Q projection + RoPE
    "MatMul", "Add", "Reshape", "Transpose", "Mul", "MatMul", "Mul", "Add",
    # 16..23: K projection + RoPE
    "MatMul", "Add", "Reshape", "Transpose", "Mul", "MatMul", "Mul", "Add",
    # 24..27: V projection
    "MatMul", "Add", "Reshape", "Transpose",
    # 28..31: past K/V slice & concat
    "Slice", "Concat", "Slice", "Concat",
    # 32..39: GQA scores & softmax
    "Reshape", "Transpose", "MatMul", "Reshape", "Mul", "Add", "Softmax", "Reshape",
    # 40..45: Attn*V + O projection + residual
    "MatMul", "Reshape", "Transpose", "Reshape", "MatMul", "Add",
    # 46..53: post RMSNorm
    "Mul", "Mul", "ReduceMean", "Mul", "Add", "Sqrt", "Div", "Mul",
    # 54..60: SwiGLU + down projection + residual
    "MatMul", "MatMul", "Sigmoid", "Mul", "Mul", "MatMul", "Add",
)
assert len(EXPECTED_LAYER_OPS) == 61

# Attention QK^T, reshape, scale, and +mask stay FP16 to preserve causal -10000 masking.
FP16_SLOTS: Tuple[int, ...] = (34, 35, 36, 37)
# Strictly non-negative intermediate outputs get unsigned [0, peak] UINT16 quantization.
UNSIGNED_SLOTS: Tuple[int, ...] = (1, 2, 3, 4, 5, 38, 47, 48, 49, 50, 51, 56)
# Softmax and Sigmoid are naturally bounded in [0, 1].
FIXED_UNIT_SLOTS: Tuple[int, ...] = (38, 56)


def validate_capacity(capacity: int) -> int:
    """Validate static KV cache capacity for decode graphs."""
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
        raise ValueError(f"capacity must be a positive integer, got {capacity!r}")
    if capacity > 1024:
        raise ValueError(f"capacity={capacity} exceeds Ming context limit 1024")
    return capacity


def rope_cos_sin(pos: int, head_dim: int = HEAD_DIM, theta: float = 1e6) -> Tuple[np.ndarray, np.ndarray]:
    """Compute float32 RoPE ``(cos, sin)`` rows of shape ``[1, head_dim]`` for ``pos``."""
    if pos < 0:
        raise ValueError(f"position must be >= 0, got {pos}")
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    half = head_dim // 2
    idx = np.arange(half, dtype=np.float64)
    angles = float(pos) * (theta ** (-idx / float(half)))
    cos = np.tile(np.cos(angles), 2).astype(np.float32).reshape(1, head_dim)
    sin = np.tile(np.sin(angles), 2).astype(np.float32).reshape(1, head_dim)
    return cos, sin


def make_decode_mask(pos: int, capacity: int = DEFAULT_CAPACITY) -> np.ndarray:
    """Build causal attention mask ``[1, 1, 1, capacity + 1]`` for decode step ``pos``."""
    validate_capacity(capacity)
    if pos < 0 or pos >= capacity:
        raise ValueError(f"pos={pos} out of range for capacity={capacity}")
    mask = np.zeros((1, 1, 1, capacity + 1), dtype=np.float32)
    mask[0, 0, 0, pos:capacity] = -10000.0
    return mask


def pad_past_kv(past: np.ndarray, capacity: int) -> np.ndarray:
    """Zero-pad ``past`` KV cache ``[..., old_cap, head_dim]`` up to ``capacity``."""
    validate_capacity(capacity)
    if past.ndim < 2:
        raise ValueError(f"past must have at least 2 dims, got shape {past.shape}")
    old_cap = int(past.shape[-2])
    if capacity < old_cap:
        raise ValueError(f"cannot shrink KV capacity from {old_cap} to {capacity}")
    if capacity == old_cap:
        return past
    pad_width = [(0, 0)] * past.ndim
    pad_width[-2] = (0, capacity - old_cap)
    return np.pad(past, pad_width, mode="constant", constant_values=0.0)


def _rename_io(model: Any, input_names: Sequence[str], output_names: Sequence[str]) -> None:
    graph = model.graph
    if len(graph.input) != len(input_names) or len(graph.output) != len(output_names):
        raise ValueError(
            f"expected {len(input_names)} inputs / {len(output_names)} outputs, "
            f"got {len(graph.input)} / {len(graph.output)}"
        )
    rename: Dict[str, str] = {}
    for port, target in zip((*graph.input, *graph.output), (*input_names, *output_names), strict=True):
        if port.name != target:
            rename[port.name] = target
            port.name = target
    if not rename:
        return
    for node in graph.node:
        for refs in (node.input, node.output):
            for i, ref in enumerate(refs):
                if ref in rename:
                    refs[i] = rename[ref]


def _validate_decode_layout(model: Any, label: str) -> Tuple[List[Any], List[Any]]:
    core_len = len(EXPECTED_LAYER_OPS) * LAYERS_PER_GROUP
    core = list(model.graph.node[:core_len])
    tail = list(model.graph.node[core_len:])
    if [n.op_type for n in core] != list(EXPECTED_LAYER_OPS) * LAYERS_PER_GROUP or [
        n.op_type for n in tail
    ] != ["Concat"]:
        raise ValueError(f"unexpected decode topology in {label}")
    return core, tail


def build_decode_shard(
    layers: Sequence[Mapping[str, np.ndarray]],
    dest: Path,
    *,
    capacity: int = DEFAULT_CAPACITY,
) -> Path:
    """Export one 4-layer FP32 decode shard directly from ``model.safetensors`` layers."""
    import onnx
    from htp_ops import HtpGraphBuilder
    from onnx import helper as H

    validate_capacity(capacity)
    if len(layers) != LAYERS_PER_GROUP:
        raise ValueError(f"expected {LAYERS_PER_GROUP} layers per shard, got {len(layers)}")

    g = HtpGraphBuilder()

    def const(value: np.ndarray | Sequence[float | int]) -> str:
        return g.add_const(f"c{g.next_id()}", np.asarray(value))

    def op(kind: str, *args: str, **kw: Any) -> str:
        out = f"v{g.next_id()}"
        g.nodes.append(H.make_node(kind, list(args), [out], **kw))
        return out

    def reshape(x: str, *shape: int) -> str:
        return op("Reshape", x, const(np.array(shape, dtype=np.int64)))

    def scalar(val: float) -> str:
        return const(np.array([val], dtype=np.float32))

    def norm(x: str, weight: np.ndarray) -> str:
        small = op("Mul", x, scalar(1.0 / 16.0))
        mean = op("ReduceMean", op("Mul", small, small), axes=[-1], keepdims=1)
        rms = op("Sqrt", op("Add", op("Mul", mean, scalar(256.0)), scalar(1e-6)))
        return op("Mul", op("Div", x, rms), const(np.asarray(weight, dtype=np.float32)))

    rot = np.zeros((HEAD_DIM, HEAD_DIM), dtype=np.float32)
    rot[HEAD_DIM // 2 :, : HEAD_DIM // 2] = -np.eye(HEAD_DIM // 2, dtype=np.float32)
    rot[: HEAD_DIM // 2, HEAD_DIM // 2 :] = np.eye(HEAD_DIM // 2, dtype=np.float32)
    rotation = const(rot)

    def rope(x: str) -> str:
        return op("Add", op("Mul", x, "cos"), op("Mul", op("MatMul", x, rotation), "sin"))

    x = "x"
    new_kv: List[str] = []
    for idx, layer in enumerate(layers):

        def linear(a: str, key: str, layer: Mapping[str, np.ndarray] = layer) -> str:
            return g.float_linear(
                a, layer[key + ".weight"], key, bias=layer.get(key + ".bias")
            )

        h = norm(x, layer["input_layernorm.weight"])

        def heads(name: str, count: int, h: str = h, linear: Any = linear) -> str:
            y = linear(h, f"self_attn.{name}_proj")
            return op("Transpose", reshape(y, 1, 1, count, HEAD_DIM), perm=[0, 2, 1, 3])

        q = rope(heads("q", Q_HEADS))
        k_new = rope(heads("k", KV_HEADS))
        v_new = heads("v", KV_HEADS)
        new_kv.extend([k_new, v_new])

        pk = op("Slice", "past", const([4 * idx]), const([4 * idx + 2]), const([1]))
        k_all = op("Concat", pk, k_new, axis=2)
        pv = op("Slice", "past", const([4 * idx + 2]), const([4 * idx + 4]), const([1]))
        v_all = op("Concat", pv, v_new, axis=2)

        scores = op(
            "MatMul",
            reshape(q, 1, KV_HEADS, Q_HEADS // KV_HEADS, HEAD_DIM),
            op("Transpose", k_all, perm=[0, 1, 3, 2]),
        )
        scores = op(
            "Add",
            op("Mul", reshape(scores, 1, Q_HEADS, 1, capacity + 1), scalar(0.125)),
            "mask",
        )
        probs = reshape(
            op("Softmax", scores, axis=-1),
            1,
            KV_HEADS,
            Q_HEADS // KV_HEADS,
            capacity + 1,
        )
        attended = reshape(op("MatMul", probs, v_all), 1, Q_HEADS, 1, HEAD_DIM)
        z = reshape(op("Transpose", attended, perm=[0, 2, 1, 3]), 1, WIDTH)
        x = op("Add", x, linear(z, "self_attn.o_proj"))

        h = norm(x, layer["post_attention_layernorm.weight"])
        gate = linear(h, "mlp.gate_proj")
        up = linear(h, "mlp.up_proj")
        silu_gate = op("Mul", gate, op("Sigmoid", gate))
        x = op("Add", x, linear(op("Mul", silu_gate, up), "mlp.down_proj"))

    g.nodes[-1].output[0] = "hidden"
    g.nodes.append(H.make_node("Concat", new_kv, ["kv"], axis=1))
    info = H.make_tensor_value_info
    graph = H.make_graph(
        g.nodes,
        "ming_decode",
        [
            info("x", onnx.TensorProto.FLOAT, [1, WIDTH]),
            info("past", onnx.TensorProto.FLOAT, [1, 16, capacity, HEAD_DIM]),
            info("cos", onnx.TensorProto.FLOAT, [1, HEAD_DIM]),
            info("sin", onnx.TensorProto.FLOAT, [1, HEAD_DIM]),
            info("mask", onnx.TensorProto.FLOAT, [1, 1, 1, capacity + 1]),
        ],
        [
            info("hidden", onnx.TensorProto.FLOAT, [1, WIDTH]),
            info("kv", onnx.TensorProto.FLOAT, [1, 16, 1, HEAD_DIM]),
        ],
        g.inits,
    )
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 17)], ir_version=9)
    _validate_decode_layout(model, dest.name)
    onnx.checker.check_model(model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dest))
    return dest


def resize_decode_capacity(
    src_path: Path,
    dst_path: Path,
    capacity: int,
    *,
    canonical_io: bool = True,
) -> Path:
    """Resize a 4-layer decode ONNX graph's static KV cache capacity and optionally normalize I/O."""
    import onnx
    from onnx import numpy_helper as N

    validate_capacity(capacity)
    model = onnx.load(str(src_path))
    core, _ = _validate_decode_layout(model, src_path.name)
    g = model.graph

    old_cap: int | None = None
    seen_mask = False
    for inp in g.input:
        dims = inp.type.tensor_type.shape.dim
        if inp.name == "past":
            if len(dims) != 4 or [dims[0].dim_value, dims[1].dim_value, dims[3].dim_value] != [
                1,
                16,
                HEAD_DIM,
            ]:
                raise ValueError(f"unexpected past shape in {src_path.name}")
            old_cap = dims[2].dim_value
            if capacity < old_cap:
                raise ValueError(f"cannot shrink capacity from {old_cap} to {capacity}")
            dims[2].dim_value = capacity
        elif inp.name == "mask":
            if len(dims) != 4 or [dims[0].dim_value, dims[1].dim_value, dims[2].dim_value] != [
                1,
                1,
                1,
            ]:
                raise ValueError(f"unexpected mask shape in {src_path.name}")
            seen_mask = True
            dims[3].dim_value = capacity + 1
    if old_cap is None or not seen_mask:
        raise ValueError(f"missing past/mask inputs in {src_path.name}")

    reshape_targets: Dict[str, np.ndarray] = {}
    for layer in range(LAYERS_PER_GROUP):
        n35 = core[layer * len(EXPECTED_LAYER_OPS) + 35]
        n39 = core[layer * len(EXPECTED_LAYER_OPS) + 39]
        reshape_targets[n35.input[1]] = np.array([1, Q_HEADS, 1, capacity + 1], dtype=np.int64)
        reshape_targets[n39.input[1]] = np.array(
            [1, KV_HEADS, Q_HEADS // KV_HEADS, capacity + 1], dtype=np.int64
        )
    if len(reshape_targets) != 2 * LAYERS_PER_GROUP:
        raise ValueError(
            f"expected {2 * LAYERS_PER_GROUP} unique GQA reshape constants in {src_path.name}"
        )

    updated = 0
    for idx, init in enumerate(g.initializer):
        if init.name in reshape_targets:
            arr = N.to_array(init)
            target = reshape_targets[init.name]
            if (
                arr.dtype != np.int64
                or arr.shape != (4,)
                or int(arr[-1]) != old_cap + 1
                or list(arr[:3]) != list(target[:3])
            ):
                raise ValueError(f"unexpected GQA reshape constant {init.name}: {arr}")
            g.initializer[idx].CopyFrom(N.from_array(target, init.name))
            updated += 1
    if updated != len(reshape_targets):
        raise ValueError(f"updated {updated}/{len(reshape_targets)} reshape constants in {src_path.name}")

    if canonical_io:
        _rename_io(model, INPUT_NAMES, OUTPUT_NAMES)

    del g.value_info[:]
    onnx.checker.check_model(model)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))
    return dst_path


def collect_calibration_trajectory(
    dec_paths: Sequence[Path],
    *,
    fixture_dir: Path,
    flow_onnx: Path,
    agg_onnx: Path,
    capacity: int = DEFAULT_CAPACITY,
    n_steps: int = 32,
    seed: int = 1234,
) -> Tuple[List[List[Dict[str, np.ndarray]]], Dict[str, Any]]:
    """Roll ``n_steps`` real autoregressive steps starting from a captured ``pos=154`` fixture."""
    import onnxruntime as ort

    validate_capacity(capacity)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    decs = [ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"]) for p in dec_paths]
    so_aux = ort.SessionOptions()
    so_aux.intra_op_num_threads = 8
    flow = ort.InferenceSession(str(flow_onnx), so_aux, providers=["CPUExecutionProvider"])
    agg = ort.InferenceSession(str(agg_onnx), so_aux, providers=["CPUExecutionProvider"])

    flow_in = [i.name for i in flow.get_inputs()]
    flow_t_shape = flow.get_inputs()[1].shape
    agg_in = agg.get_inputs()[0]

    x0 = np.fromfile(fixture_dir / "check.x", dtype=np.float32).reshape(1, WIDTH)
    cache255 = np.fromfile(fixture_dir / "check.cache", dtype=np.float32).reshape(
        GROUPS, 1, 16, 255, HEAD_DIM
    )
    cache = pad_past_kv(cache255, capacity).copy()
    pos0 = int(np.fromfile(fixture_dir / "check.pos", dtype=np.float32)[0])
    if pos0 + n_steps > capacity:
        raise ValueError(f"calibration trajectory {pos0}..{pos0 + n_steps} exceeds capacity={capacity}")

    rng = np.random.default_rng(seed)
    prev_z = np.zeros((1, 64), dtype=np.float32)
    per_shard_inputs: List[List[Dict[str, np.ndarray]]] = [[] for _ in range(GROUPS)]
    fp32_ref: Dict[str, Any] = {"pos": pos0, "y": None, "kv": []}

    x = x0.copy()
    for step in range(n_steps):
        pos = pos0 + step
        cos, sin = rope_cos_sin(pos)
        mask = make_decode_mask(pos, capacity)
        cur_x = x.copy()
        for grp in range(GROUPS):
            feed = {"x": cur_x.copy(), "past": cache[grp].copy(), "cos": cos, "sin": sin, "mask": mask}
            per_shard_inputs[grp].append(feed)
            y_out, kv_out = decs[grp].run(None, feed)
            if step == 0:
                fp32_ref["kv"].append(kv_out.copy())
            cache[grp, 0, :, pos, :] = kv_out[0, :, 0, :]
            cur_x = y_out
        if step == 0:
            fp32_ref["y"] = cur_x.copy()

        rms = np.sqrt(np.mean(cur_x * cur_x, axis=-1, keepdims=True) + 1e-6)
        cond = (cur_x / rms).astype(np.float32)
        z = rng.standard_normal((1, 64)).astype(np.float32)
        for s_idx in range(3):
            t_arr = np.array([s_idx / 3.0], dtype=np.float32) if flow_t_shape else np.array(s_idx / 3.0, dtype=np.float32)
            feed_flow = {
                flow_in[0]: z.reshape(1, 1, 64),
                flow_in[1]: t_arr,
                flow_in[2]: cond.reshape(1, 1, WIDTH),
                flow_in[3]: prev_z.reshape(1, 1, 64),
            }
            if len(flow_in) == 5:
                feed_flow[flow_in[4]] = np.array([1.0], dtype=np.float32)
            vel = flow.run(None, feed_flow)[0]
            z = (z + vel.reshape(1, 64) / 3.0).astype(np.float32)
        prev_z = z
        x = agg.run(None, {agg_in.name: z.reshape(agg_in.shape)})[0].reshape(1, WIDTH).astype(np.float32)

    return per_shard_inputs, fp32_ref


def calibrate_and_quantize_shard(
    src_path: Path,
    dst_path: Path,
    samples: Sequence[Dict[str, np.ndarray]],
    *,
    headroom: float = DEFAULT_HEADROOM,
) -> Path:
    """Collect per-tensor activation peaks on ``samples`` and apply shared block-wise W8A16 QDQ."""
    import onnx
    import onnxruntime as ort
    from htp_ops import quantize_block_w8a16_qdq
    from onnx import helper as H

    model = onnx.load(str(src_path))
    core, _ = _validate_decode_layout(model, src_path.name)
    g = model.graph
    out_hidden = g.output[0].name
    out_kv = g.output[1].name
    taps = [n.output[0] for n in core if n.output[0] not in (out_hidden, out_kv)]
    g.output.extend(H.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None) for t in taps)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    ref = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])

    in_peaks = {"x": 1e-6, "past": 1e-6}
    node_peaks: Dict[str, float] = {}
    for feed in samples:
        vals = ref.run(None, feed)
        y_h, y_kv, tap_vals = vals[0], vals[1], vals[2:]
        in_peaks["x"] = max(in_peaks["x"], float(np.abs(feed["x"]).max()))
        in_peaks["past"] = max(in_peaks["past"], float(np.abs(feed["past"]).max()))
        node_peaks[out_hidden] = max(node_peaks.get(out_hidden, 1e-6), float(np.abs(y_h).max()))
        node_peaks[out_kv] = max(node_peaks.get(out_kv, 1e-6), float(np.abs(y_kv).max()))
        for key, arr in zip(taps, tap_vals, strict=True):
            node_peaks[key] = max(node_peaks.get(key, 1e-6), float(np.abs(arr).max()))
    del ref
    del g.output[2:]

    quantize_block_w8a16_qdq(
        model,
        block_op_count=len(EXPECTED_LAYER_OPS),
        core_node_count=len(core),
        input_peaks={
            "x": in_peaks["x"] * headroom,
            "past": in_peaks["past"] * headroom,
            "cos": 1.0,
            "sin": 1.0,
        },
        node_peaks=node_peaks,
        fp16_slots=FP16_SLOTS,
        unsigned_slots=UNSIGNED_SLOTS,
        fixed_unit_slots=FIXED_UNIT_SLOTS,
        headroom=headroom,
    )
    onnx.checker.check_model(model)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))
    return dst_path


def verify_host_chained(
    qdq_paths: Sequence[Path],
    fixture_dir: Path,
    fp32_ref: Mapping[str, Any],
    *,
    capacity: int = DEFAULT_CAPACITY,
    max_rel_l2: float = DEFAULT_MAX_REL_L2,
) -> float:
    """Verify chained 24-layer host QDQ accuracy against FP32 reference and enforce ``max_rel_l2``."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    pos = int(fp32_ref["pos"])
    x = np.fromfile(fixture_dir / "check.x", dtype=np.float32).reshape(1, WIDTH)
    cache255 = np.fromfile(fixture_dir / "check.cache", dtype=np.float32).reshape(
        GROUPS, 1, 16, 255, HEAD_DIM
    )
    cache = pad_past_kv(cache255, capacity)
    cos, sin = rope_cos_sin(pos)
    mask = make_decode_mask(pos, capacity)

    cur_x = x.copy()
    for grp, path in enumerate(qdq_paths):
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        y_out, kv_out = sess.run(None, {"x": cur_x, "past": cache[grp], "cos": cos, "sin": sin, "mask": mask})
        kv_ref = fp32_ref["kv"][grp]
        kv_err = float(np.linalg.norm(kv_out - kv_ref) / (np.linalg.norm(kv_ref) + 1e-12))
        print(f"  ming.dec{grp}: host QDQ kv rel_L2 = {kv_err:.6f} ({kv_err * 100:.3f}%)")
        cur_x = y_out
    y_ref = fp32_ref["y"]
    rel_l2 = float(np.linalg.norm(cur_x - y_ref) / (np.linalg.norm(y_ref) + 1e-12))
    print(f"  chained 24L hidden rel_L2 = {rel_l2:.6f} ({rel_l2 * 100:.3f}%)")
    if not np.isfinite(rel_l2) or rel_l2 > max_rel_l2:
        raise RuntimeError(
            f"Ming W8A16 decode failed rel_L2 gate: {rel_l2:.6f} > {max_rel_l2:.6f}"
        )
    return rel_l2


def compile_decode_bundle(
    src_dir: Path,
    out_dir: Path,
    *,
    arch: str,
    model_fp: str,
    opt_mode: str = "3",
) -> None:
    """Compile ``ming.dec0..5.onnx`` via ``compile_htp_offline.py`` and verify single EPContext."""
    import compile_htp_offline as cho
    import onnx

    target = cho.resolve_target(arch)
    subgraphs = [f"ming.dec{i}" for i in range(GROUPS)]
    jobs = cho.plan_compile_jobs(src_dir, out_dir, target, subgraphs)
    cho.execute_jobs(
        jobs,
        target,
        src_dir,
        out_dir,
        opt_mode=opt_mode,
        intra_threads=2,
        ir_version=cho.ANDROID_COMPAT_IR_VERSION,
        model_fp=model_fp,
    )
    for grp in range(GROUPS):
        ctx_path = out_dir / f"ming.dec{grp}.ctx.onnx"
        shell = onnx.load(str(ctx_path), load_external_data=False)
        ops = [n.op_type for n in shell.graph.node]
        if ops != ["EPContext"]:
            raise RuntimeError(f"{ctx_path.name}: expected single EPContext partition, got {ops}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--weights", type=Path, help="Ming 0.5B weights dir containing model.safetensors")
    src_group.add_argument("--src-dec-dir", type=Path, help="Dir containing pre-exported dec0..5.fixed.onnx")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dir for ming.dec0..5.onnx")
    parser.add_argument("--fixture-dir", type=Path, help="Fixture dir with check.{x,cache,pos} for calibration")
    parser.add_argument("--flow-onnx", type=Path, help="FP32 flow ONNX for autoregressive calibration")
    parser.add_argument("--agg-onnx", type=Path, help="FP32 agg ONNX for autoregressive calibration")
    parser.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    parser.add_argument("--n-steps", type=int, default=32)
    parser.add_argument("--max-rel-l2", type=float, default=DEFAULT_MAX_REL_L2)
    parser.add_argument("--compile-arch", type=str, help="Optional Hexagon arch (e.g. v79) to compile offline")
    parser.add_argument("--compile-out-dir", type=Path, help="Output dir for compiled HTP bundle")
    parser.add_argument("--model-fp", type=str, default="", help="32-hex QTTS model fingerprint for manifest")
    parser.add_argument("--opt-mode", type=str, default="3")
    args = parser.parse_args()

    validate_capacity(args.capacity)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp32_dir = args.out_dir / "fp32"
    fp32_dir.mkdir(parents=True, exist_ok=True)

    fp32_paths: List[Path] = []
    if args.weights is not None:
        from qtts_packer.safetensors_io import iter_safetensors_file

        layers: List[Dict[str, np.ndarray]] = [{} for _ in range(GROUPS * LAYERS_PER_GROUP)]
        for name, tensor, _ in iter_safetensors_file(args.weights / "model.safetensors"):
            if name.startswith("model.model.layers."):
                idx_str, key = name.removeprefix("model.model.layers.").split(".", 1)
                layers[int(idx_str)][key] = tensor
        for grp in range(GROUPS):
            dst = fp32_dir / f"ming.dec{grp}.fp32.onnx"
            build_decode_shard(
                layers[grp * LAYERS_PER_GROUP : (grp + 1) * LAYERS_PER_GROUP],
                dst,
                capacity=args.capacity,
            )
            fp32_paths.append(dst)
    else:
        for grp in range(GROUPS):
            dst = fp32_dir / f"ming.dec{grp}.fp32.onnx"
            resize_decode_capacity(
                args.src_dec_dir / f"dec{grp}.fixed.onnx",
                dst,
                args.capacity,
                canonical_io=True,
            )
            fp32_paths.append(dst)

    if args.fixture_dir is not None:
        if args.flow_onnx is None or args.agg_onnx is None:
            raise ValueError("--flow-onnx and --agg-onnx are required with --fixture-dir")
        t0 = time.time()
        samples, fp32_ref = collect_calibration_trajectory(
            fp32_paths,
            fixture_dir=args.fixture_dir,
            flow_onnx=args.flow_onnx,
            agg_onnx=args.agg_onnx,
            capacity=args.capacity,
            n_steps=args.n_steps,
        )
        print(f"Collected {args.n_steps} calibration steps in {time.time() - t0:.1f}s")
        qdq_paths: List[Path] = []
        for grp in range(GROUPS):
            dst = args.out_dir / f"ming.dec{grp}.onnx"
            calibrate_and_quantize_shard(fp32_paths[grp], dst, samples[grp])
            qdq_paths.append(dst)
        verify_host_chained(
            qdq_paths,
            args.fixture_dir,
            fp32_ref,
            capacity=args.capacity,
            max_rel_l2=args.max_rel_l2,
        )
    if args.compile_arch:
        if args.compile_out_dir is None or len(args.model_fp) != 32:
            raise ValueError("--compile-out-dir and 32-hex --model-fp are required with --compile-arch")
        compile_decode_bundle(
            args.out_dir,
            args.compile_out_dir,
            arch=args.compile_arch,
            model_fp=args.model_fp,
            opt_mode=args.opt_mode,
        )


if __name__ == "__main__":
    main()
