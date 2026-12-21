"""Shared offline Hexagon HTP ONNX operator primitives for QNN exporters.

Pure NumPy + ONNX (zero PyTorch dependency) so any model exporter can compose
HTP-safe quantized linear layers, RMSNorm with FP16 overflow prescaling, RoPE,
and QNN 2.53 Hexagon v79 prefill-safe 4D residual Add + QDQ blocks identically.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Set, Tuple

import numpy as np
import onnx
from onnx import helper, numpy_helper

from export_common import make_int4_initializer

ActZeroPoint = np.uint8 | np.uint16
ActQParams = Tuple[np.float32, ActZeroPoint]


def compute_act_qparams_from_range(
    rmin: float,
    rmax: float,
    dtype_act: str = "uint16",
) -> ActQParams:
    """Compute unsigned affine activation `(scale, zp)` from an explicit `[rmin, rmax]` range."""
    if dtype_act == "uint16":
        qmax = 65535
        zp_dtype = np.uint16
    elif dtype_act == "uint8":
        qmax = 255
        zp_dtype = np.uint8
    else:
        raise ValueError(f"Unsupported dtype_act: {dtype_act!r}")

    rmin_f = float(rmin)
    rmax_f = float(rmax)
    if not (math.isfinite(rmin_f) and math.isfinite(rmax_f)) or rmax_f < rmin_f:
        raise ValueError(f"Invalid activation range: rmin={rmin!r}, rmax={rmax!r}")

    span = max(rmax_f - rmin_f, 1e-6)
    scale = np.float32(span / float(qmax))
    zp_int = max(0, min(qmax, int(round(-rmin_f / float(scale)))))
    return scale, zp_dtype(zp_int)


def compute_act_qparams(
    arrays: Sequence[np.ndarray],
    dtype_act: str,
    percentile: float | None = None,
    headroom: float = 1.02,
    fixed_range: Tuple[float, float] | None = None,
) -> ActQParams:
    """Compute unsigned affine activation `(scale, zp)` from calibration arrays or fixed bounds."""
    if dtype_act not in ("uint16", "uint8"):
        raise ValueError(f"Unsupported dtype_act: {dtype_act!r}")

    if fixed_range is not None:
        rmin, rmax = fixed_range
    else:
        if not arrays:
            raise ValueError("Calibration arrays must not be empty when fixed_range is None")
        flat = np.concatenate([np.asarray(a, dtype=np.float32).ravel() for a in arrays])
        if flat.size == 0 or not np.all(np.isfinite(flat)):
            raise ValueError("Calibration arrays must be non-empty and contain only finite values")
        if percentile is not None and percentile < 100.0:
            lo = (100.0 - percentile) * 0.5
            hi = 100.0 - lo
            rmin = float(np.percentile(flat, lo))
            rmax = float(np.percentile(flat, hi))
        else:
            rmin = float(flat.min())
            rmax = float(flat.max())
        rmin = min(rmin, 0.0) * headroom
        rmax = max(rmax, 0.0) * headroom

    return compute_act_qparams_from_range(rmin, rmax, dtype_act=dtype_act)


def quantize_weight_per_channel(
    w_nk: np.ndarray,
    bits: int = 8,
    *,
    min_scale: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel symmetric INT4/INT8 quantization for MatMul `[M, K] x [K, N]` (`axis=1`).

    `w_nk`: PyTorch Linear weight `[N, K]` transposed to `[K, N]`.
    Returns `(w_q_i8 [K, N], scales [N], w_zp_i8 [N])`.
    """
    if bits not in (4, 8):
        raise ValueError(f"Unsupported weight bits: {bits!r} (expected 4 or 8)")
    if not (math.isfinite(min_scale) and min_scale > 0.0):
        raise ValueError(f"min_scale must be finite and > 0, got {min_scale!r}")
    w_arr = np.asarray(w_nk)
    if w_arr.ndim != 2 or w_arr.size == 0:
        raise ValueError(f"w_nk must be a non-empty 2D array, got shape {w_arr.shape}")
    if not np.all(np.isfinite(w_arr)):
        raise ValueError("w_nk must contain only finite values")
    w_kn = w_arr.T.astype(np.float32, copy=True)
    qmax = 7.0 if bits == 4 else 127.0
    scales = np.maximum(np.max(np.abs(w_kn), axis=0) / qmax, min_scale).astype(np.float32)
    w_q = np.clip(np.rint(w_kn / scales[None, :]), -qmax, qmax).astype(np.int8)
    w_zp = np.zeros((w_kn.shape[1],), dtype=np.int8)
    return w_q, scales, w_zp


def quantize_weight_int4_block32(
    w_nk: np.ndarray,
    block_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric blockwise INT4 (`axis=0`, `block_size=32`) for Hexagon v73+/v79 native W4A16.

    `w_nk`: PyTorch Linear weight `[N, K]` transposed to `[K, N]`.
    Returns `(w_q_i8 [K, N], scales [K // block_size, N], zp_i8 [K // block_size, N])`.
    """
    if block_size != 32:
        raise ValueError(f"Unsupported block_size: {block_size!r} (expected 32)")
    w_arr = np.asarray(w_nk)
    if w_arr.ndim != 2 or w_arr.size == 0:
        raise ValueError(f"w_nk must be a non-empty 2D array, got shape {w_arr.shape}")
    if not np.all(np.isfinite(w_arr)):
        raise ValueError("w_nk must contain only finite values")
    w_kn = w_arr.T.astype(np.float32, copy=True)
    K, N = w_kn.shape
    if K % block_size != 0:
        raise ValueError(f"K={K} must be divisible by block_size={block_size}")
    nb = K // block_size
    blocks = w_kn.reshape(nb, block_size, N)
    max_abs = np.max(np.abs(blocks), axis=1)
    scales = np.maximum(max_abs / 7.0, 1e-7).astype(np.float32)
    w_q = np.clip(np.rint(blocks / scales[:, None, :]), -7, 7).astype(np.int8).reshape(K, N)
    w_zp = np.zeros((nb, N), dtype=np.int8)
    return w_q, scales, w_zp


def compute_fp16_rmsnorm_prescale(
    input_max: float,
    eps: float,
    *,
    max_safe: float = 180.0,
) -> Tuple[float, float]:
    """Choose the largest power-of-2 prescale `<= 1.0` preventing FP16 `x^2 > 65504` overflow.

    Avoids unnecessary downscaling that flushes small token embeddings to FP16 subnormal zero.
    """
    if not (math.isfinite(input_max) and input_max >= 0.0):
        raise ValueError(f"input_max must be finite and >= 0, got {input_max!r}")
    if not (math.isfinite(eps) and eps >= 0.0):
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
    if not (math.isfinite(max_safe) and max_safe > 0.0):
        raise ValueError(f"max_safe must be finite and > 0, got {max_safe!r}")
    p = 1.0
    while input_max / p > max_safe:
        p *= 2.0
    sc = 1.0 / p
    return sc, eps * sc * sc


class HtpGraphBuilder:
    """Stateful ONNX graph fragment builder emitting Hexagon-HTP-safe QDQ subgraphs."""

    def __init__(self) -> None:
        self.nodes: List[onnx.NodeProto] = []
        self.inits: List[onnx.TensorProto] = []
        self.used_names: Set[str] = set()
        self.idx: int = 0

    def next_id(self) -> int:
        self.idx += 1
        return self.idx

    def add_const(self, name: str, arr: np.ndarray) -> str:
        if name in self.used_names:
            raise ValueError(f"Duplicate initializer name: {name!r}")
        self.used_names.add(name)
        self.inits.append(numpy_helper.from_array(arr, name=name))
        return name

    def _add_int4_const(self, name: str, arr_i8: np.ndarray) -> str:
        if name in self.used_names:
            raise ValueError(f"Duplicate initializer name: {name!r}")
        self.used_names.add(name)
        self.inits.append(make_int4_initializer(name, arr_i8))
        return name

    def qdq(
        self,
        x_name: str,
        scale: np.float32,
        zp: ActZeroPoint,
        tag: str,
        *,
        domain: str | None = None,
    ) -> str:
        cur_idx = self.next_id()
        zp_arr = np.asarray(zp)
        if domain is None:
            domain = "com.microsoft" if zp_arr.dtype == np.uint16 else ""
        sn = self.add_const(f"{tag}_s_{cur_idx}", np.array(scale, dtype=np.float32))
        zn = self.add_const(f"{tag}_z_{cur_idx}", np.array(zp, dtype=zp_arr.dtype))
        q = f"{tag}_q_{cur_idx}"
        dq = f"{tag}_dq_{cur_idx}"
        self.nodes.append(helper.make_node("QuantizeLinear", [x_name, sn, zn], [q], domain=domain))
        self.nodes.append(helper.make_node("DequantizeLinear", [q, sn, zn], [dq], domain=domain))
        return dq

    def float_linear(
        self,
        x_in: str,
        w_nk: np.ndarray,
        tag: str,
        *,
        bias: np.ndarray | None = None,
        weight_scale: float = 1.0,
    ) -> str:
        """Pure FP32/FP16 linear (no per-channel DQ) so QNN HTP runs it natively in FP16."""
        cur_idx = self.next_id()
        w_np = (w_nk.astype(np.float32) * float(weight_scale)).T.copy()
        wn = self.add_const(f"{tag}_wf_{cur_idx}", w_np)
        mm = f"{tag}_mmf_{cur_idx}"
        self.nodes.append(helper.make_node("MatMul", [x_in, wn], [mm]))
        if bias is not None:
            bn = self.add_const(f"{tag}_bf_{cur_idx}", bias.astype(np.float32))
            out_n = f"{tag}_addbf_{cur_idx}"
            self.nodes.append(helper.make_node("Add", [mm, bn], [out_n]))
            return out_n
        return mm

    def qlinear(
        self,
        x_dq: str,
        w_nk: np.ndarray,
        tag: str,
        *,
        bits: int = 8,
        block_size: int | None = None,
        min_scale: float = 1e-7,
        bias: np.ndarray | None = None,
        out_qparams: ActQParams | None = None,
    ) -> str:
        """Quantized linear (`DequantizeLinear -> MatMul -> optional Add -> optional QDQ`)."""
        if bits not in (4, 8):
            raise ValueError(f"Unsupported weight bits: {bits!r} (expected 4 or 8)")
        if block_size not in (None, 32):
            raise ValueError(f"Unsupported block_size: {block_size!r} (expected None or 32)")
        if block_size is not None and bits != 4:
            raise ValueError(f"block_size={block_size} is only supported for bits=4, got bits={bits}")

        cur_idx = self.next_id()
        wn = f"{tag}_w_{cur_idx}"
        wz = f"{tag}_wz_{cur_idx}"
        wdq = f"{tag}_wdq_{cur_idx}"

        if block_size == 32:
            w_q, w_s, w_z = quantize_weight_int4_block32(w_nk, block_size=32)
            wn = self._add_int4_const(wn, w_q)
            ws = self.add_const(f"{tag}_ws_{cur_idx}", w_s)
            wz = self._add_int4_const(wz, w_z)
            self.nodes.append(
                helper.make_node("DequantizeLinear", [wn, ws, wz], [wdq], axis=0, block_size=32)
            )
        else:
            w_q, w_s, w_z = quantize_weight_per_channel(w_nk, bits=bits, min_scale=min_scale)
            if bits == 4:
                wn = self._add_int4_const(wn, w_q)
                wz = self._add_int4_const(wz, w_z)
                ws = self.add_const(f"{tag}_ws_{cur_idx}", w_s)
            else:
                wn = self.add_const(wn, w_q)
                ws = self.add_const(f"{tag}_ws_{cur_idx}", w_s)
                wz = self.add_const(wz, w_z)
            self.nodes.append(helper.make_node("DequantizeLinear", [wn, ws, wz], [wdq], axis=1))

        mm = f"{tag}_mm_{cur_idx}"
        self.nodes.append(helper.make_node("MatMul", [x_dq, wdq], [mm]))
        cur_out = mm
        if bias is not None:
            bn = self.add_const(f"{tag}_b_{cur_idx}", bias.astype(np.float32))
            add_out = f"{tag}_addb_{cur_idx}"
            self.nodes.append(helper.make_node("Add", [mm, bn], [add_out]))
            cur_out = add_out
        if out_qparams is not None:
            return self.qdq(cur_out, out_qparams[0], out_qparams[1], f"{tag}_out")
        return cur_out

    def rmsnorm(
        self,
        x_in: str,
        weight: np.ndarray,
        tag: str,
        *,
        eps_const: str,
        axes_const: str | None = None,
        prescale: Tuple[float, float] | None = None,
        out_qparams: ActQParams | None = None,
    ) -> str:
        """HTP-safe RMSNorm supporting opset-17 (`axes_const=None`) and opset-18+/21 (`axes_const`)."""
        cur_idx = self.next_id()
        g = self.add_const(f"{tag}_g_{cur_idx}", weight.astype(np.float32))
        if prescale is not None and prescale[0] != 1.0:
            sc, ep = prescale
            sc_c = self.add_const(f"{tag}_sc_{cur_idx}", np.array(sc, dtype=np.float32))
            ep_c = self.add_const(f"{tag}_ep_{cur_idx}", np.array(ep, dtype=np.float32))
            xs = f"{tag}_xs_{cur_idx}"
            self.nodes.append(helper.make_node("Mul", [x_in, sc_c], [xs]))
        else:
            xs = x_in
            ep_c = eps_const

        sq = f"{tag}_sq_{cur_idx}"
        mean = f"{tag}_mean_{cur_idx}"
        add = f"{tag}_add_{cur_idx}"
        rs = f"{tag}_sqrt_{cur_idx}"
        norm = f"{tag}_norm_{cur_idx}"
        out = f"{tag}_rn_{cur_idx}"
        self.nodes.append(helper.make_node("Mul", [xs, xs], [sq]))
        if axes_const is not None:
            self.nodes.append(helper.make_node("ReduceMean", [sq, axes_const], [mean], keepdims=1))
        else:
            self.nodes.append(helper.make_node("ReduceMean", [sq], [mean], axes=[-1], keepdims=1))
        self.nodes.append(helper.make_node("Add", [mean, ep_c], [add]))
        self.nodes.append(helper.make_node("Sqrt", [add], [rs]))
        self.nodes.append(helper.make_node("Div", [xs, rs], [norm]))
        self.nodes.append(helper.make_node("Mul", [norm, g], [out]))
        if out_qparams is not None:
            return self.qdq(out, out_qparams[0], out_qparams[1], f"{tag}_rnq")
        return out

    def apply_rope(
        self,
        x_4d: str,
        cos_name: str,
        sin_name: str,
        tag: str,
        *,
        sl_0: str,
        sl_half: str,
        sl_hd: str,
        sl_ax3: str,
        neg_one: str,
        out_qparams: ActQParams | None = None,
    ) -> str:
        """Half-split RoPE (`Slice -> Slice -> Mul(-1) -> Concat(axis=3) -> Mul(cos)+Mul(sin)`)."""
        cur_idx = self.next_id()
        x1 = f"{tag}_x1_{cur_idx}"
        x2 = f"{tag}_x2_{cur_idx}"
        nx2 = f"{tag}_nx2_{cur_idx}"
        rot = f"{tag}_rot_{cur_idx}"
        mc = f"{tag}_mc_{cur_idx}"
        ms = f"{tag}_ms_{cur_idx}"
        out = f"{tag}_out_{cur_idx}"
        self.nodes.append(helper.make_node("Slice", [x_4d, sl_0, sl_half, sl_ax3], [x1]))
        self.nodes.append(helper.make_node("Slice", [x_4d, sl_half, sl_hd, sl_ax3], [x2]))
        self.nodes.append(helper.make_node("Mul", [x2, neg_one], [nx2]))
        self.nodes.append(helper.make_node("Concat", [nx2, x1], [rot], axis=3))
        self.nodes.append(helper.make_node("Mul", [x_4d, cos_name], [mc]))
        self.nodes.append(helper.make_node("Mul", [rot, sin_name], [ms]))
        self.nodes.append(helper.make_node("Add", [mc, ms], [out]))
        if out_qparams is not None:
            return self.qdq(out, out_qparams[0], out_qparams[1], f"{tag}_q")
        return out

    def residual_add_qdq(
        self,
        lhs: str,
        rhs: str,
        raw_name: str,
        q_tag: str,
        *,
        out_qparams: ActQParams,
        shape_4d: str | None = None,
        shape_2d: str | None = None,
    ) -> str:
        """Residual `Add -> QDQ`, using `[S, 1, 1, H]` for prefill to avoid QNN 2.53 v79 NaN.

        On Hexagon v79 with QNN 2.53, 2D `[S, H]` quantized prefill residual `Add + QDQ` emits
        non-finite values; wrapping with `Reshape` to 4D `[S, 1, 1, H]` avoids the bug while
        staying numerically identical on CPU ORT, QNN 2.48, and QNN 2.53.
        """
        if (shape_4d is None) != (shape_2d is None):
            raise ValueError("shape_4d and shape_2d must both be provided or both be None")
        if shape_4d is None:
            self.nodes.append(helper.make_node("Add", [lhs, rhs], [raw_name]))
            return self.qdq(raw_name, out_qparams[0], out_qparams[1], q_tag)
        lhs_4d = f"{raw_name}_lhs_4d"
        rhs_4d = f"{raw_name}_rhs_4d"
        self.nodes.append(helper.make_node("Reshape", [lhs, shape_4d], [lhs_4d]))
        self.nodes.append(helper.make_node("Reshape", [rhs, shape_4d], [rhs_4d]))
        self.nodes.append(helper.make_node("Add", [lhs_4d, rhs_4d], [raw_name]))
        dq_4d = self.qdq(raw_name, out_qparams[0], out_qparams[1], q_tag)
        dq_2d = f"{raw_name}_dq_2d"
        self.nodes.append(helper.make_node("Reshape", [dq_4d, shape_2d], [dq_2d]))
        return dq_2d


def quantize_block_w8a16_qdq(
    model: onnx.ModelProto,
    *,
    block_op_count: int,
    core_node_count: int,
    input_peaks: dict[str, float],
    node_peaks: dict[str, float],
    fp16_slots: Sequence[int] = (),
    unsigned_slots: Sequence[int] = (),
    fixed_unit_slots: Sequence[int] = (),
    headroom: float = 1.25,
    min_int8_dim: int = 128,
) -> onnx.ModelProto:
    """Rewrite a Transformer ONNX graph into block-wise W8A16 QDQ in-place.

    - 2D float32 weights with ``min(shape) >= min_int8_dim`` become symmetric per-output-channel
      INT8 (``axis=1`` standard ONNX ``DequantizeLinear``).
    - Smaller float32 constants (norms, biases, RoPE matrices) become UINT16
      ``com.microsoft.DequantizeLinear``.
    - Listed continuous inputs in ``input_peaks`` and all core node outputs outside
      ``fp16_slots`` receive UINT16 ``com.microsoft`` ``QuantizeLinear -> DequantizeLinear``.
      Attention score/mask ops in ``fp16_slots`` stay floating-point so HTP executes them in FP16.
    """
    if block_op_count <= 0:
        raise ValueError(f"block_op_count must be > 0, got {block_op_count}")
    if core_node_count <= 0 or core_node_count > len(model.graph.node):
        raise ValueError(
            f"core_node_count={core_node_count} out of range for {len(model.graph.node)} nodes"
        )
    if core_node_count % block_op_count != 0:
        raise ValueError(
            f"core_node_count={core_node_count} is not divisible by block_op_count={block_op_count}"
        )
    if not (math.isfinite(headroom) and headroom >= 1.0):
        raise ValueError(f"headroom must be finite and >= 1.0, got {headroom!r}")

    fp16_set = set(fp16_slots)
    unsigned_set = set(unsigned_slots)
    unit_set = set(fixed_unit_slots)

    g = model.graph
    weights = {w.name: numpy_helper.to_array(w) for w in g.initializer}
    core = list(g.node[:core_node_count])
    tail = list(g.node[core_node_count:])
    nodes: List[onnx.NodeProto] = []
    removed: Set[str] = set()

    def add_const(name: str, value: np.ndarray | np.number) -> str:
        g.initializer.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def add_weight_dq(name: str, arr: np.ndarray) -> None:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"non-finite float32 initializer: {name}")
        if arr.ndim == 2 and min(arr.shape) >= min_int8_dim:
            scale = np.maximum(np.abs(arr).max(axis=0) / 127.0, 1e-8).astype(np.float32)
            q = np.rint(arr / scale).clip(-127, 127).astype(np.int8)
            zero = np.zeros_like(scale, dtype=np.int8)
            nodes.append(
                helper.make_node(
                    "DequantizeLinear",
                    [
                        add_const(name + "_q", q),
                        add_const(name + "_s", scale),
                        add_const(name + "_z", zero),
                    ],
                    [name + "_dq"],
                    axis=1,
                )
            )
        else:
            scale = np.float32(max(float(np.abs(arr).max()), 1e-12) / 32767.0)
            q = (np.rint(arr / scale).clip(-32767, 32767) + 32768).astype(np.uint16)
            zero = np.uint16(32768)
            nodes.append(
                helper.make_node(
                    "DequantizeLinear",
                    [
                        add_const(name + "_q", q),
                        add_const(name + "_s", scale),
                        add_const(name + "_z", zero),
                    ],
                    [name + "_dq"],
                    domain="com.microsoft",
                )
            )

    def add_act_qdq(src: str, dst: str, peak: float, unsigned: bool = False) -> None:
        if not (math.isfinite(peak) and peak >= 0.0):
            raise ValueError(f"invalid activation peak for {dst}: {peak!r}")
        qmax = 65535.0 if unsigned else 32767.0
        scale = add_const(dst + "_s", np.float32(max(peak, 1e-6) / qmax))
        zero = add_const(dst + "_z", np.uint16(0 if unsigned else 32768))
        nodes.append(
            helper.make_node(
                "QuantizeLinear", [src, scale, zero], [dst + "_q"], domain="com.microsoft"
            )
        )
        nodes.append(
            helper.make_node(
                "DequantizeLinear", [dst + "_q", scale, zero], [dst], domain="com.microsoft"
            )
        )

    in_remap: dict[str, str] = {}
    for inp_name, peak in input_peaks.items():
        dst = f"{inp_name}_dq"
        add_act_qdq(inp_name, dst, peak, unsigned=False)
        in_remap[inp_name] = dst

    for idx, node in enumerate(core):
        slot = idx % block_op_count
        if slot in fp16_set:
            nodes.append(node)
            continue
        for j, ref in enumerate(node.input):
            if ref in in_remap:
                node.input[j] = in_remap[ref]
            elif ref in weights and weights[ref].dtype == np.float32:
                if ref not in removed:
                    add_weight_dq(ref, weights[ref])
                    removed.add(ref)
                node.input[j] = ref + "_dq"
        out_name = node.output[0]
        if out_name not in node_peaks and slot not in unit_set:
            raise ValueError(f"missing activation calibration peak for node output {out_name!r}")
        node.output[0] = out_name + "_raw"
        nodes.append(node)
        peak = 1.0 if slot in unit_set else float(node_peaks[out_name]) * headroom
        add_act_qdq(out_name + "_raw", out_name, peak, unsigned=(slot in unsigned_set))

    nodes.extend(tail)
    kept = [init for init in g.initializer if init.name not in removed]
    del g.initializer[:]
    g.initializer.extend(kept)
    del g.node[:]
    g.node.extend(nodes)
    if not any(opset.domain == "com.microsoft" for opset in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    return model
