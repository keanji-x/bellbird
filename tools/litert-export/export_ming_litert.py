#!/usr/bin/env python3
"""Convert Ming 3.0 TTS 0.5B canonical ONNX subgraphs into pure-builtin LiteRT (.tflite) graphs.

Design principles:
- Zero TensorFlow dependency: uses `onnx`, `numpy`, `flatbuffers`, and `ai_edge_litert`'s schema.
- 100% standard TFLite v3 builtin operators (zero CUSTOM / FLEX / SELECT_TF_OPS nodes) so
  MediaTek NeuroPilot, Google Tensor, ML Drift GPU, and XNNPACK CPU can delegate cleanly.
- Eliminates QDQ (`QuantizeLinear` / `DequantizeLinear`), `Identity`, `Cast(to=FLOAT)`,
  `Constant`, and static shape/position subgraphs via deterministic numpy constant folding.
- Preserves exact signature input/output names and float32 tensor shapes required by
  `crates/voice-ming/`.
- For litert:npu, ming.dit accepts only the discrete Euler times from voice-ming
  (step / flow_steps for 1 to 16 steps). Other targets retain continuous time.
- Verifies every emitted `.tflite` against ONNX Runtime reference (`max_abs_err`, `rel_l2`,
  `snr_db >= 25 dB` default gate, builtin-only opcode audit).
- Emits `accel_bundle_manifest.json` compatible with Bellbird ABI v3 (`runtime_abi = 3`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import flatbuffers
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

from ai_edge_litert import schema_py_generated as tfl_schema

CORE_SUBGRAPHS = (
    "ming.dit",
    "ming.feedback",
    "ming.wave0",
    "ming.wave1",
    "ming.wave2",
    "ming.wave3",
    "ming.wave4",
    "ming.wave5",
)
PREFILL_SUBGRAPHS = (
    "ming.prefill0",
    "ming.prefill1",
    "ming.prefill2",
    "ming.prefill3",
    "ming.prefill4",
    "ming.prefill5",
)
DECODE_SUBGRAPHS = tuple(f"ming.dec{i}" for i in range(6))
ALL_SUBGRAPHS = CORE_SUBGRAPHS + PREFILL_SUBGRAPHS + DECODE_SUBGRAPHS

EXPECTED_SIGNATURES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "ming.dit": (("latent", "time", "condition", "previous", "guidance"), ("velocity",)),
    "ming.feedback": (("latent",), ("embedding",)),
    **{f"ming.wave{i}": (("input",), ("output",)) for i in range(6)},
    **{f"ming.prefill{i}": (("input", "past"), ("hidden", "kv")) for i in range(6)},
    **{
        f"ming.dec{i}": (("x", "past", "cos", "sin", "mask"), ("hidden", "kv"))
        for i in range(6)
    },
}

# Exact tensor shapes matching crates/voice-ming/ (`lib.rs`, `wave.rs`, `prefill.rs`, `decode.rs`).
EXPECTED_SHAPES: Dict[str, Tuple[Dict[str, Tuple[int, ...]], Dict[str, Tuple[int, ...]]]] = {
    "ming.dit": (
        {
            "latent": (1, 1, 64),
            "time": (1,),
            "condition": (1, 1, 896),
            "previous": (1, 1, 64),
            "guidance": (1,),
        },
        {"velocity": (1, 1, 64)},
    ),
    "ming.feedback": (
        {"latent": (1, 1, 64)},
        {"embedding": (1, 1, 896)},
    ),
    **{
        f"ming.wave{i}": ({"input": (160, 896)}, {"output": (160, 896)})
        for i in range(5)
    },
    "ming.wave5": ({"input": (160, 896)}, {"output": (160, 3530)}),
    **{
        f"ming.prefill{i}": (
            {"input": (128, 896), "past": (1, 16, 40, 64)},
            {"hidden": (128, 896), "kv": (1, 16, 128, 64)},
        )
        for i in range(6)
    },
    **{
        f"ming.dec{i}": (
            {
                "x": (1, 896),
                "past": (1, 16, 383, 64),
                "cos": (1, 64),
                "sin": (1, 64),
                "mask": (1, 1, 1, 384),
            },
            {"hidden": (1, 896), "kv": (1, 16, 1, 64)},
        )
        for i in range(6)
    },
}

# TFLite BuiltinOperator codes that are valid for standard delegation (no CUSTOM/FLEX).
BUILTIN_OP_NAMES: Dict[int, str] = {
    getattr(tfl_schema.BuiltinOperator, name): name
    for name in dir(tfl_schema.BuiltinOperator)
    if name.isupper() and isinstance(getattr(tfl_schema.BuiltinOperator, name), int)
}

NP_TO_TFL_TYPE: Dict[np.dtype, int] = {
    np.dtype(np.float32): tfl_schema.TensorType.FLOAT32,
    np.dtype(np.float16): tfl_schema.TensorType.FLOAT16,
    np.dtype(np.int32): tfl_schema.TensorType.INT32,
    np.dtype(np.int64): tfl_schema.TensorType.INT64,
    np.dtype(np.int8): tfl_schema.TensorType.INT8,
    np.dtype(np.uint8): tfl_schema.TensorType.UINT8,
    np.dtype(np.int16): tfl_schema.TensorType.INT16,
    np.dtype(np.bool_): tfl_schema.TensorType.BOOL,
}

# Standard numpy elementwise helpers for constant folding.
_BINARY_FOLD_OPS: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "Add": np.add,
    "Sub": np.subtract,
    "Mul": np.multiply,
    "Div": np.divide,
    "Pow": np.power,
}
_UNARY_FOLD_OPS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "Sin": np.sin,
    "Cos": np.cos,
    "Sqrt": np.sqrt,
    "Tanh": np.tanh,
    "Sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x.astype(np.float64))).astype(x.dtype),
}

_SAFE_SUBGRAPH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MODEL_FP_RE = re.compile(r"^[0-9a-f]{32}$")

_TOOLS_DIR = str(Path(__file__).resolve().parents[1])
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
from bellbird_tools.qtts_header import read_qtts_header as _read_qtts_header  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def read_qtts_model_fp(qtts_path: Path) -> str:
    info = _read_qtts_header(qtts_path, verify_crc=True)
    return info["model_fp_hex"]


def get_node_attr(node: onnx.NodeProto, name: str, default: Any = None) -> Any:
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def dequantize_np(x: np.ndarray, scale: np.ndarray, zp: np.ndarray, axis: Optional[int] = None) -> np.ndarray:
    """Exact ONNX DequantizeLinear semantics returning float32."""
    x_f = x.astype(np.float32)
    s_f = scale.astype(np.float32)
    z_f = zp.astype(np.float32)
    if s_f.ndim == 0 or s_f.size == 1:
        return (x_f - z_f.reshape(-1)[0]) * s_f.reshape(-1)[0]
    if axis is None:
        axis = 1
    if axis < 0:
        axis += x_f.ndim
    shape = [1] * x_f.ndim
    shape[axis] = s_f.size
    return (x_f - z_f.reshape(shape)) * s_f.reshape(shape)


def _eval_einsum_bij(a: np.ndarray, b: np.ndarray, eq: str) -> np.ndarray:
    norm = eq.replace(" ", "")
    if norm == "bi,j->bij":
        return (a[:, :, None] * b[None, None, :]).astype(np.float32)
    return np.einsum(eq, a, b)


def _eval_slice(
    data: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    axes: Optional[np.ndarray],
    steps: Optional[np.ndarray],
) -> np.ndarray:
    ndim = data.ndim
    if axes is None:
        axes_l = list(range(len(starts)))
    else:
        axes_l = [int(a) + ndim if int(a) < 0 else int(a) for a in axes.reshape(-1)]
    steps_l = [1] * len(axes_l) if steps is None else [int(s) for s in steps.reshape(-1)]
    slices = [slice(None)] * ndim
    for ax, st, en, sp in zip(axes_l, starts.reshape(-1), ends.reshape(-1), steps_l):
        dim = data.shape[ax]
        st_i = int(st)
        en_i = int(en)
        if st_i < 0:
            st_i += dim
        if en_i < 0:
            en_i += dim
        st_i = max(0, min(dim if sp > 0 else dim - 1, st_i))
        en_i = max(-1 if sp < 0 else 0, min(dim, en_i))
        slices[ax] = slice(st_i, en_i, sp)
    return np.ascontiguousarray(data[tuple(slices)])


def _normalize_slice_bounds(
    shape: Sequence[int],
    starts: np.ndarray,
    ends: np.ndarray,
    axes: Optional[np.ndarray],
    steps: Optional[np.ndarray],
) -> Tuple[List[int], List[int]]:
    """Convert ONNX Slice parameters (with positive step=1) to TFLite SLICE (begin, size)."""
    ndim = len(shape)
    begin = [0] * ndim
    size = [int(d) for d in shape]
    if axes is None:
        axes_l = list(range(len(starts)))
    else:
        axes_l = [int(a) + ndim if int(a) < 0 else int(a) for a in axes.reshape(-1)]
    steps_l = [1] * len(axes_l) if steps is None else [int(s) for s in steps.reshape(-1)]
    for ax, st, en, sp in zip(axes_l, starts.reshape(-1), ends.reshape(-1), steps_l):
        if sp != 1:
            raise NotImplementedError(f"Non-unit Slice step={sp} requires STRIDED_SLICE")
        dim = int(shape[ax])
        st_i = int(st)
        en_i = int(en)
        if st_i < 0:
            st_i += dim
        if en_i < 0:
            en_i += dim
        st_i = max(0, min(dim, st_i))
        en_i = max(0, min(dim, en_i))
        begin[ax] = st_i
        size[ax] = max(0, en_i - st_i)
    return begin, size


def _compute_broadcast_shape(shapes: Sequence[Sequence[int]]) -> List[int]:
    max_rank = max(len(s) for s in shapes)
    out = [1] * max_rank
    for s in shapes:
        offset = max_rank - len(s)
        for i, d in enumerate(s):
            if out[offset + i] == 1:
                out[offset + i] = int(d)
            elif int(d) != 1 and int(d) != out[offset + i]:
                raise ValueError(f"Incompatible broadcast shapes: {shapes}")
    return out


def _onnx_elem_type_to_np(elem_type: int) -> np.dtype:
    mapping = {
        onnx.TensorProto.FLOAT: np.float32,
        onnx.TensorProto.FLOAT16: np.float16,
        onnx.TensorProto.INT32: np.int32,
        onnx.TensorProto.INT64: np.int64,
        onnx.TensorProto.INT8: np.int8,
        onnx.TensorProto.UINT8: np.uint8,
        onnx.TensorProto.INT16: np.int16,
        onnx.TensorProto.UINT16: np.uint16,
        onnx.TensorProto.BOOL: np.bool_,
        onnx.TensorProto.DOUBLE: np.float64,
    }
    if elem_type not in mapping:
        raise ValueError(f"Unsupported ONNX elem_type={elem_type}")
    return np.dtype(mapping[elem_type])


def _extract_value_info_shapes(model: onnx.ModelProto) -> Dict[str, List[int]]:
    shapes: Dict[str, List[int]] = {}
    for vi in (*model.graph.input, *model.graph.output, *model.graph.value_info):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            continue
        dims = [int(d.dim_value) for d in tt.shape.dim]
        if dims and all(d > 0 for d in dims):
            shapes[vi.name] = dims
        elif len(tt.shape.dim) == 0:
            shapes[vi.name] = []
    return shapes


@dataclass
class TflTensor:
    name: str
    shape: List[int]
    tfl_type: int
    buffer_idx: int = 0
    quant_scale: Optional[np.ndarray] = None
    quant_zp: Optional[np.ndarray] = None
    quant_axis: Optional[int] = None


@dataclass
class TflOp:
    opcode: int
    inputs: List[int]
    outputs: List[int]
    options_type: int = tfl_schema.BuiltinOptions.NONE
    options_builder: Optional[Callable[[flatbuffers.Builder], int]] = None
    version: int = 1


class TflGraphBuilder:
    """Minimal, self-contained TFLite v3 FlatBuffer serializer (builtin ops only)."""

    def __init__(self, description: str = "Bellbird Ming LiteRT v1") -> None:
        self.description = description
        self.tensors: List[TflTensor] = []
        self.tensor_by_name: Dict[str, int] = {}
        self.buffers: List[bytes] = [b""]  # buffer 0 is reserved empty per TFLite spec
        self.ops: List[TflOp] = []
        self.opcode_map: Dict[Tuple[int, int], int] = {}
        self.opcode_list: List[Tuple[int, int]] = []
        self.inputs: List[int] = []
        self.outputs: List[int] = []
        self.input_names: List[str] = []
        self.output_names: List[str] = []
        self.metadata: List[Tuple[str, int]] = []
        self._dequant_cache: Dict[int, int] = {}
        self._name_counter = 0

    def _unique_name(self, base: str) -> str:
        name = base if base else f"t_{self._name_counter}"
        if name not in self.tensor_by_name:
            return name
        self._name_counter += 1
        return f"{name}__{self._name_counter}"

    def add_buffer(self, data: bytes) -> int:
        idx = len(self.buffers)
        self.buffers.append(data)
        return idx

    def add_metadata(self, name: str, data: bytes) -> None:
        if any(existing == name for existing, _ in self.metadata):
            raise ValueError(f"Duplicate TFLite metadata key: {name!r}")
        buf_idx = self.add_buffer(bytes(data))
        self.metadata.append((name, buf_idx))

    def add_tensor(
        self,
        name: str,
        shape: Sequence[int],
        tfl_type: int,
        buffer_idx: int = 0,
        quant_scale: Optional[np.ndarray] = None,
        quant_zp: Optional[np.ndarray] = None,
        quant_axis: Optional[int] = None,
    ) -> int:
        uname = self._unique_name(name)
        idx = len(self.tensors)
        self.tensors.append(
            TflTensor(
                name=uname,
                shape=[int(d) for d in shape],
                tfl_type=tfl_type,
                buffer_idx=buffer_idx,
                quant_scale=quant_scale,
                quant_zp=quant_zp,
                quant_axis=quant_axis,
            )
        )
        self.tensor_by_name[uname] = idx
        return idx

    def add_const(
        self,
        name: str,
        arr: np.ndarray,
        *,
        weight_dtype: str = "fp32",
        allow_compress: bool = False,
    ) -> int:
        """Add a constant tensor, optionally compressing large FP32 weights via FP16/INT8 + DEQUANTIZE."""
        arr_c = np.ascontiguousarray(arr)
        if allow_compress and arr_c.dtype == np.float32 and arr_c.size >= 64:
            if weight_dtype == "fp16":
                arr_fp16 = np.ascontiguousarray(arr_c.astype(np.float16))
                buf_idx = self.add_buffer(arr_fp16.tobytes())
                q_idx = self.add_tensor(
                    f"{name}_fp16",
                    arr_fp16.shape,
                    tfl_schema.TensorType.FLOAT16,
                    buffer_idx=buf_idx,
                )
                out_idx = self.add_tensor(name, arr_c.shape, tfl_schema.TensorType.FLOAT32)
                self.add_op(
                    tfl_schema.BuiltinOperator.DEQUANTIZE,
                    [q_idx],
                    [out_idx],
                    version=1,
                )
                return out_idx
            if weight_dtype == "int8":
                # Per-channel symmetric INT8 along axis 0 (matching TFLite FULLY_CONNECTED layout).
                if arr_c.ndim >= 2:
                    axis = 0
                    flat = arr_c.reshape(arr_c.shape[0], -1)
                    max_abs = np.max(np.abs(flat), axis=1)
                    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
                    bshape = [arr_c.shape[0]] + [1] * (arr_c.ndim - 1)
                    q = np.clip(np.round(arr_c / scales.reshape(bshape)), -127, 127).astype(np.int8)
                    zps = np.zeros(arr_c.shape[0], dtype=np.int64)
                else:
                    axis = 0
                    max_abs = float(np.max(np.abs(arr_c)))
                    s = max_abs / 127.0 if max_abs > 0.0 else 1.0
                    scales = np.array([s], dtype=np.float32)
                    q = np.clip(np.round(arr_c / s), -127, 127).astype(np.int8)
                    zps = np.zeros(1, dtype=np.int64)
                q_c = np.ascontiguousarray(q)
                buf_idx = self.add_buffer(q_c.tobytes())
                q_idx = self.add_tensor(
                    f"{name}_i8",
                    q_c.shape,
                    tfl_schema.TensorType.INT8,
                    buffer_idx=buf_idx,
                    quant_scale=scales,
                    quant_zp=zps,
                    quant_axis=axis,
                )
                out_idx = self.add_tensor(name, arr_c.shape, tfl_schema.TensorType.FLOAT32)
                self.add_op(
                    tfl_schema.BuiltinOperator.DEQUANTIZE,
                    [q_idx],
                    [out_idx],
                    version=2,
                )
                return out_idx
        tfl_type = NP_TO_TFL_TYPE[arr_c.dtype]
        buf_idx = self.add_buffer(arr_c.tobytes())
        return self.add_tensor(name, arr_c.shape, tfl_type, buffer_idx=buf_idx)

    def add_op(
        self,
        builtin_code: int,
        inputs: Sequence[int],
        outputs: Sequence[int],
        *,
        options_type: int = tfl_schema.BuiltinOptions.NONE,
        options_builder: Optional[Callable[[flatbuffers.Builder], int]] = None,
        version: int = 1,
    ) -> None:
        key = (builtin_code, version)
        if key not in self.opcode_map:
            self.opcode_map[key] = len(self.opcode_list)
            self.opcode_list.append(key)
        opcode_idx = self.opcode_map[key]
        self.ops.append(
            TflOp(
                opcode=opcode_idx,
                inputs=list(inputs),
                outputs=list(outputs),
                options_type=options_type,
                options_builder=options_builder,
                version=version,
            )
        )

    def finish(self) -> bytes:
        # Allocate generous initial builder size for large models without repeated reallocs.
        est_bytes = sum(len(b) for b in self.buffers) + len(self.tensors) * 256 + 65536
        builder = flatbuffers.Builder(min(est_bytes, 16 * 1024 * 1024))

        # 1. Buffers (with 16-byte alignment for zero-copy mmap/XNNPACK friendliness).
        buf_offsets: List[int] = []
        for raw in self.buffers:
            if raw:
                data_vec = builder.CreateByteVector(raw)
                tfl_schema.BufferStart(builder)
                tfl_schema.BufferAddData(builder, data_vec)
                buf_offsets.append(tfl_schema.BufferEnd(builder))
            else:
                tfl_schema.BufferStart(builder)
                buf_offsets.append(tfl_schema.BufferEnd(builder))
        tfl_schema.ModelStartBuffersVector(builder, len(buf_offsets))
        for off in reversed(buf_offsets):
            builder.PrependUOffsetTRelative(off)
        buffers_vec = builder.EndVector()

        # 2. Operator codes.
        op_code_offsets: List[int] = []
        for builtin_code, ver in self.opcode_list:
            deprecated = builtin_code if builtin_code < 127 else 127
            tfl_schema.OperatorCodeStart(builder)
            tfl_schema.OperatorCodeAddDeprecatedBuiltinCode(builder, deprecated)
            tfl_schema.OperatorCodeAddVersion(builder, ver)
            tfl_schema.OperatorCodeAddBuiltinCode(builder, builtin_code)
            op_code_offsets.append(tfl_schema.OperatorCodeEnd(builder))
        tfl_schema.ModelStartOperatorCodesVector(builder, len(op_code_offsets))
        for off in reversed(op_code_offsets):
            builder.PrependUOffsetTRelative(off)
        op_codes_vec = builder.EndVector()

        # 3. Tensors.
        tensor_offsets: List[int] = []
        for t in self.tensors:
            name_off = builder.CreateString(t.name)
            tfl_schema.TensorStartShapeVector(builder, len(t.shape))
            for d in reversed(t.shape):
                builder.PrependInt32(int(d))
            shape_vec = builder.EndVector()
            quant_off = 0
            if t.quant_scale is not None:
                tfl_schema.QuantizationParametersStartScaleVector(builder, len(t.quant_scale))
                for s in reversed(t.quant_scale.astype(np.float32)):
                    builder.PrependFloat32(float(s))
                scale_vec = builder.EndVector()
                zp_vec = 0
                if t.quant_zp is not None:
                    tfl_schema.QuantizationParametersStartZeroPointVector(builder, len(t.quant_zp))
                    for z in reversed(t.quant_zp.astype(np.int64)):
                        builder.PrependInt64(int(z))
                    zp_vec = builder.EndVector()
                tfl_schema.QuantizationParametersStart(builder)
                tfl_schema.QuantizationParametersAddScale(builder, scale_vec)
                if zp_vec:
                    tfl_schema.QuantizationParametersAddZeroPoint(builder, zp_vec)
                if t.quant_axis is not None:
                    tfl_schema.QuantizationParametersAddQuantizedDimension(builder, int(t.quant_axis))
                quant_off = tfl_schema.QuantizationParametersEnd(builder)
            tfl_schema.TensorStart(builder)
            tfl_schema.TensorAddShape(builder, shape_vec)
            tfl_schema.TensorAddType(builder, t.tfl_type)
            tfl_schema.TensorAddBuffer(builder, t.buffer_idx)
            tfl_schema.TensorAddName(builder, name_off)
            if quant_off:
                tfl_schema.TensorAddQuantization(builder, quant_off)
            tensor_offsets.append(tfl_schema.TensorEnd(builder))
        tfl_schema.SubGraphStartTensorsVector(builder, len(tensor_offsets))
        for off in reversed(tensor_offsets):
            builder.PrependUOffsetTRelative(off)
        tensors_vec = builder.EndVector()

        # 4. Operators.
        op_offsets: List[int] = []
        for op in self.ops:
            tfl_schema.OperatorStartInputsVector(builder, len(op.inputs))
            for idx in reversed(op.inputs):
                builder.PrependInt32(int(idx))
            in_vec = builder.EndVector()
            tfl_schema.OperatorStartOutputsVector(builder, len(op.outputs))
            for idx in reversed(op.outputs):
                builder.PrependInt32(int(idx))
            out_vec = builder.EndVector()
            opt_off = op.options_builder(builder) if op.options_builder is not None else 0
            tfl_schema.OperatorStart(builder)
            tfl_schema.OperatorAddOpcodeIndex(builder, op.opcode)
            tfl_schema.OperatorAddInputs(builder, in_vec)
            tfl_schema.OperatorAddOutputs(builder, out_vec)
            if opt_off:
                tfl_schema.OperatorAddBuiltinOptionsType(builder, op.options_type)
                tfl_schema.OperatorAddBuiltinOptions(builder, opt_off)
            op_offsets.append(tfl_schema.OperatorEnd(builder))
        tfl_schema.SubGraphStartOperatorsVector(builder, len(op_offsets))
        for off in reversed(op_offsets):
            builder.PrependUOffsetTRelative(off)
        ops_vec = builder.EndVector()

        # 5. SubGraph inputs/outputs/name.
        tfl_schema.SubGraphStartInputsVector(builder, len(self.inputs))
        for idx in reversed(self.inputs):
            builder.PrependInt32(int(idx))
        sg_in_vec = builder.EndVector()
        tfl_schema.SubGraphStartOutputsVector(builder, len(self.outputs))
        for idx in reversed(self.outputs):
            builder.PrependInt32(int(idx))
        sg_out_vec = builder.EndVector()
        sg_name = builder.CreateString("main")

        tfl_schema.SubGraphStart(builder)
        tfl_schema.SubGraphAddTensors(builder, tensors_vec)
        tfl_schema.SubGraphAddInputs(builder, sg_in_vec)
        tfl_schema.SubGraphAddOutputs(builder, sg_out_vec)
        tfl_schema.SubGraphAddOperators(builder, ops_vec)
        tfl_schema.SubGraphAddName(builder, sg_name)
        sg_off = tfl_schema.SubGraphEnd(builder)

        tfl_schema.ModelStartSubgraphsVector(builder, 1)
        builder.PrependUOffsetTRelative(sg_off)
        sgs_vec = builder.EndVector()

        # 6. SignatureDef ("serving_default") preserving exact input/output names.
        sig_in_offs: List[int] = []
        for sname, tidx in zip(self.input_names, self.inputs):
            k_off = builder.CreateString(sname)
            tfl_schema.TensorMapStart(builder)
            tfl_schema.TensorMapAddName(builder, k_off)
            tfl_schema.TensorMapAddTensorIndex(builder, tidx)
            sig_in_offs.append(tfl_schema.TensorMapEnd(builder))
        tfl_schema.SignatureDefStartInputsVector(builder, len(sig_in_offs))
        for off in reversed(sig_in_offs):
            builder.PrependUOffsetTRelative(off)
        sig_in_vec = builder.EndVector()

        sig_out_offs: List[int] = []
        for sname, tidx in zip(self.output_names, self.outputs):
            k_off = builder.CreateString(sname)
            tfl_schema.TensorMapStart(builder)
            tfl_schema.TensorMapAddName(builder, k_off)
            tfl_schema.TensorMapAddTensorIndex(builder, tidx)
            sig_out_offs.append(tfl_schema.TensorMapEnd(builder))
        tfl_schema.SignatureDefStartOutputsVector(builder, len(sig_out_offs))
        for off in reversed(sig_out_offs):
            builder.PrependUOffsetTRelative(off)
        sig_out_vec = builder.EndVector()

        sig_key = builder.CreateString("serving_default")
        tfl_schema.SignatureDefStart(builder)
        tfl_schema.SignatureDefAddInputs(builder, sig_in_vec)
        tfl_schema.SignatureDefAddOutputs(builder, sig_out_vec)
        tfl_schema.SignatureDefAddSignatureKey(builder, sig_key)
        tfl_schema.SignatureDefAddSubgraphIndex(builder, 0)
        sig_off = tfl_schema.SignatureDefEnd(builder)

        tfl_schema.ModelStartSignatureDefsVector(builder, 1)
        builder.PrependUOffsetTRelative(sig_off)
        sigs_vec = builder.EndVector()

        metadata_vec = 0
        if self.metadata:
            md_offs: List[int] = []
            for mname, mbuf in self.metadata:
                mk_off = builder.CreateString(mname)
                tfl_schema.MetadataStart(builder)
                tfl_schema.MetadataAddName(builder, mk_off)
                tfl_schema.MetadataAddBuffer(builder, mbuf)
                md_offs.append(tfl_schema.MetadataEnd(builder))
            tfl_schema.ModelStartMetadataVector(builder, len(md_offs))
            for off in reversed(md_offs):
                builder.PrependUOffsetTRelative(off)
            metadata_vec = builder.EndVector()

        # 7. Root Model ("TFL3").
        desc_off = builder.CreateString(self.description)
        tfl_schema.ModelStart(builder)
        tfl_schema.ModelAddVersion(builder, 3)
        tfl_schema.ModelAddOperatorCodes(builder, op_codes_vec)
        tfl_schema.ModelAddSubgraphs(builder, sgs_vec)
        tfl_schema.ModelAddDescription(builder, desc_off)
        tfl_schema.ModelAddBuffers(builder, buffers_vec)
        if metadata_vec:
            tfl_schema.ModelAddMetadata(builder, metadata_vec)
        tfl_schema.ModelAddSignatureDefs(builder, sigs_vec)
        model_off = tfl_schema.ModelEnd(builder)
        builder.Finish(model_off, file_identifier=b"TFL3")
        return bytes(builder.Output())


# --- Option builders ---
def _opt_add(b: flatbuffers.Builder) -> int:
    tfl_schema.AddOptionsStart(b)
    tfl_schema.AddOptionsAddFusedActivationFunction(b, tfl_schema.ActivationFunctionType.NONE)
    return tfl_schema.AddOptionsEnd(b)


def _opt_sub(b: flatbuffers.Builder, activation: int = tfl_schema.ActivationFunctionType.NONE) -> int:
    tfl_schema.SubOptionsStart(b)
    tfl_schema.SubOptionsAddFusedActivationFunction(b, activation)
    return tfl_schema.SubOptionsEnd(b)


def _opt_mul(b: flatbuffers.Builder) -> int:
    tfl_schema.MulOptionsStart(b)
    tfl_schema.MulOptionsAddFusedActivationFunction(b, tfl_schema.ActivationFunctionType.NONE)
    return tfl_schema.MulOptionsEnd(b)


def _opt_div(b: flatbuffers.Builder) -> int:
    tfl_schema.DivOptionsStart(b)
    tfl_schema.DivOptionsAddFusedActivationFunction(b, tfl_schema.ActivationFunctionType.NONE)
    return tfl_schema.DivOptionsEnd(b)


def _opt_reducer(keep_dims: bool) -> Callable[[flatbuffers.Builder], int]:
    def _build(b: flatbuffers.Builder) -> int:
        tfl_schema.ReducerOptionsStart(b)
        tfl_schema.ReducerOptionsAddKeepDims(b, bool(keep_dims))
        return tfl_schema.ReducerOptionsEnd(b)
    return _build


def _opt_softmax(beta: float = 1.0) -> Callable[[flatbuffers.Builder], int]:
    def _build(b: flatbuffers.Builder) -> int:
        tfl_schema.SoftmaxOptionsStart(b)
        tfl_schema.SoftmaxOptionsAddBeta(b, float(beta))
        return tfl_schema.SoftmaxOptionsEnd(b)
    return _build


def _opt_reshape(new_shape: Sequence[int]) -> Callable[[flatbuffers.Builder], int]:
    def _build(b: flatbuffers.Builder) -> int:
        tfl_schema.ReshapeOptionsStartNewShapeVector(b, len(new_shape))
        for d in reversed(new_shape):
            b.PrependInt32(int(d))
        svec = b.EndVector()
        tfl_schema.ReshapeOptionsStart(b)
        tfl_schema.ReshapeOptionsAddNewShape(b, svec)
        return tfl_schema.ReshapeOptionsEnd(b)
    return _build


def _opt_concat(axis: int) -> Callable[[flatbuffers.Builder], int]:
    def _build(b: flatbuffers.Builder) -> int:
        tfl_schema.ConcatenationOptionsStart(b)
        tfl_schema.ConcatenationOptionsAddAxis(b, int(axis))
        tfl_schema.ConcatenationOptionsAddFusedActivationFunction(
            b, tfl_schema.ActivationFunctionType.NONE
        )
        return tfl_schema.ConcatenationOptionsEnd(b)
    return _build


def _opt_fully_connected(keep_num_dims: bool = True) -> Callable[[flatbuffers.Builder], int]:
    def _build(b: flatbuffers.Builder) -> int:
        tfl_schema.FullyConnectedOptionsStart(b)
        tfl_schema.FullyConnectedOptionsAddFusedActivationFunction(
            b, tfl_schema.ActivationFunctionType.NONE
        )
        tfl_schema.FullyConnectedOptionsAddWeightsFormat(
            b, tfl_schema.FullyConnectedOptionsWeightsFormat.DEFAULT
        )
        tfl_schema.FullyConnectedOptionsAddKeepNumDims(b, bool(keep_num_dims))
        tfl_schema.FullyConnectedOptionsAddAsymmetricQuantizeInputs(b, False)
        return tfl_schema.FullyConnectedOptionsEnd(b)
    return _build


def _opt_batch_matmul(adj_x: bool = False, adj_y: bool = False) -> Callable[[flatbuffers.Builder], int]:
    def _build(b: flatbuffers.Builder) -> int:
        tfl_schema.BatchMatMulOptionsStart(b)
        tfl_schema.BatchMatMulOptionsAddAdjX(b, bool(adj_x))
        tfl_schema.BatchMatMulOptionsAddAdjY(b, bool(adj_y))
        tfl_schema.BatchMatMulOptionsAddAsymmetricQuantizeInputs(b, False)
        return tfl_schema.BatchMatMulOptionsEnd(b)
    return _build


MING_DIT_TIME_FREQS_METADATA_KEY = "bellbird.ming.dit.time_freqs"

# Mirrors the Euler loop in crates/voice-ming/src/lib.rs.
_MAX_FLOW_STEPS = 16
_MING_TIMES = np.array(
    sorted({j / n for n in range(1, _MAX_FLOW_STEPS + 1) for j in range(n)}), dtype=np.float32,
)


def _ming_time_table(
    nodes: Sequence[onnx.NodeProto], consts: Mapping[str, np.ndarray],
) -> Tuple[set[int], str, np.ndarray, np.ndarray]:
    """Fold only the time -> Concat(Sin, Cos) branch, using the source graph's frequencies."""
    branch: Dict[str, int] = {}
    for i, node in enumerate(nodes):
        if not any(x == "time" or x in branch for x in node.input):
            continue
        if any(x and x != "time" and x not in branch and x not in consts for x in node.input):
            raise ValueError("Ming DiT time embedding depends on a second input")
        branch[node.output[0]] = i
        if node.op_type == "Concat" and len(node.input) == 2 and all(x in branch for x in node.input):
            if {nodes[branch[x]].op_type for x in node.input} == {"Sin", "Cos"}:
                output = node.output[0]
                break
    else:
        raise ValueError("Expected Ming DiT sinusoidal time embedding")

    if [nodes[branch[x]].op_type for x in node.input] != ["Sin", "Cos"]:
        raise ValueError("Expected Ming DiT time Concat inputs in exact [Sin, Cos] order")
    sin_node = nodes[branch[node.input[0]]]
    cos_node = nodes[branch[node.input[1]]]
    if (
        len(sin_node.input) != 1
        or len(cos_node.input) != 1
        or sin_node.input[0] != cos_node.input[0]
    ):
        raise ValueError("Expected Ming DiT Sin and Cos nodes to share the same phase tensor")
    phase_name = sin_node.input[0]

    internal = (set(branch) | {"time"}) - {output}
    if any(internal.intersection(n.input) for n in nodes[i + 1:]):
        raise ValueError("Ming DiT time embedding has shared intermediate tensors")

    ancestor_indices: set[int] = set()
    pending: List[str] = [phase_name]
    while pending:
        tensor_name = pending.pop()
        src_idx = branch.get(tensor_name)
        if src_idx is None or src_idx in ancestor_indices:
            continue
        ancestor_indices.add(src_idx)
        pending.extend(nodes[src_idx].input)

    freq_candidates: List[np.ndarray] = []
    for idx in sorted(ancestor_indices):
        op = nodes[idx]
        if op.op_type != "Mul":
            continue
        for inp in op.input:
            if inp not in consts:
                continue
            arr = np.asarray(consts[inp])
            if arr.shape != (1, 128):
                continue
            if arr.dtype != np.float32:
                raise ValueError(
                    f"Ming DiT time_freqs Mul constant must be float32, got {arr.dtype}"
                )
            if not np.isfinite(arr).all():
                raise ValueError("Ming DiT time_freqs Mul constant contains non-finite values")
            freq_candidates.append(np.ascontiguousarray(arr, dtype=np.float32))
    if len(freq_candidates) != 1:
        raise ValueError(
            f"Expected exactly 1 (1, 128) time_freqs Mul constant on Ming DiT shared phase "
            f"ancestor path, got {len(freq_candidates)}"
        )
    time_freqs = freq_candidates[0]

    rows = []
    for t in _MING_TIMES:
        values = dict(consts, time=np.array([t], dtype=np.float32))
        for name, idx in branch.items():
            op = nodes[idx]
            value = _fold_const_node(op, op.input, values)
            if value is None:
                raise ValueError(f"Cannot fold Ming DiT time op {op.op_type}")
            values[name] = value
        pair = values[output]
        if pair.shape != (2, 256) or not np.isfinite(pair).all() or not np.array_equal(pair[0], pair[1]):
            raise ValueError("Expected two identical Ming DiT time embeddings")
        rows.append(pair[0])
    rows_arr = np.asarray(rows, dtype=np.float32)
    expected_rows = np.asarray(
        [
            np.concatenate(
                [np.sin(t * 1000.0 * time_freqs), np.cos(t * 1000.0 * time_freqs)],
                axis=1,
            ).reshape(256)
            for t in _MING_TIMES
        ],
        dtype=np.float32,
    )
    if not np.allclose(rows_arr, expected_rows, rtol=1e-5, atol=1e-5):
        raise ValueError(
            "Ming DiT time embedding does not match sin/cos(t * 1000.0 * time_freqs)"
        )
    return set(branch.values()), output, rows_arr, time_freqs


def _emit_ming_time(fb: TflGraphBuilder, time: int, table: np.ndarray, name: str) -> int:
    """Neuron rejects the scalar RESHAPE and does not delegate SIN/COS (#47)."""
    op, opt = tfl_schema.BuiltinOperator, tfl_schema.BuiltinOptions
    shape = [1, len(_MING_TIMES)]

    def binary(label, code, left, right, options, build):
        out = fb.add_tensor(label, shape, tfl_schema.TensorType.FLOAT32)
        fb.add_op(code, [left, right], [out], options_type=options, options_builder=build)
        return out

    # The two fused ReLUs form a one-hot selector. Adjacent times are >= 1/240
    # apart, so q >= (128/240)^2 > 1/8 off the selected row. The plateau
    # at q <= 1/16 tolerates FP16 rounding on the selected row.
    times = fb.add_const("time_grid", _MING_TIMES[None, :])
    delta = binary("delta", op.SUB, time, times, opt.SubOptions, _opt_sub)
    scale = fb.add_const("scale", np.array([128], np.float32))
    x = binary("scaled", op.MUL, delta, scale, opt.MulOptions, _opt_mul)
    q = binary("square", op.MUL, x, x, opt.MulOptions, _opt_mul)

    def ramp(height):
        h = fb.add_const("height", np.array([height], np.float32))
        return binary("ramp", op.SUB, h, q, opt.SubOptions,
                      lambda b: _opt_sub(b, tfl_schema.ActivationFunctionType.RELU))

    w = binary("selected", op.SUB, ramp(0.125), ramp(0.0625), opt.SubOptions, _opt_sub)
    norm = fb.add_const("norm", np.array([16], np.float32))
    hot = binary("one_hot", op.MUL, w, norm, opt.MulOptions, _opt_mul)
    weights = fb.add_const("time_table", table.T)
    bias = fb.add_const("time_bias", np.zeros(256, np.float32))
    row = fb.add_tensor("time_row", [1, 256], tfl_schema.TensorType.FLOAT32)
    fb.add_op(op.FULLY_CONNECTED, [hot, weights, bias], [row], options_type=opt.FullyConnectedOptions,
              options_builder=_opt_fully_connected(), version=9)
    out = fb.add_tensor(name, [2, 256], tfl_schema.TensorType.FLOAT32)
    fb.add_op(op.CONCATENATION, [row, row], [out], options_type=opt.ConcatenationOptions,
              options_builder=_opt_concat(0))
    return out


def convert_onnx_to_tflite(
    onnx_model: onnx.ModelProto,
    *,
    expected_inputs: Optional[Sequence[str]] = None,
    expected_outputs: Optional[Sequence[str]] = None,
    expected_input_shapes: Optional[Dict[str, Sequence[int]]] = None,
    expected_output_shapes: Optional[Dict[str, Sequence[int]]] = None,
    weight_dtype: str = "fp16",
    description: str = "Bellbird Ming LiteRT v1",
    ming_dit_time_lut: bool = False,
) -> Tuple[bytes, Dict[str, Any]]:
    """Convert an ONNX model to a pure-builtin TFLite FlatBuffer.

    Returns `(tflite_bytes, metadata)` where `metadata` reports input/output shapes,
    node count, and builtin op histogram.
    """
    if weight_dtype not in ("fp32", "fp16", "int8"):
        raise ValueError(f"Unsupported weight_dtype: {weight_dtype!r}")

    inferred = shape_inference.infer_shapes(onnx_model)
    shapes = _extract_value_info_shapes(inferred)

    init_names = {t.name for t in inferred.graph.initializer}
    consts: Dict[str, np.ndarray] = {
        t.name: np.ascontiguousarray(numpy_helper.to_array(t))
        for t in inferred.graph.initializer
    }

    graph_inputs = [
        i.name for i in inferred.graph.input if i.name not in init_names
    ]
    graph_outputs = [o.name for o in inferred.graph.output]
    if expected_inputs is not None and tuple(graph_inputs) != tuple(expected_inputs):
        raise ValueError(f"Input mismatch: got {graph_inputs}, expected {list(expected_inputs)}")
    if expected_outputs is not None and tuple(graph_outputs) != tuple(expected_outputs):
        raise ValueError(f"Output mismatch: got {graph_outputs}, expected {list(expected_outputs)}")
    if expected_input_shapes is not None:
        for name, exp_shape in expected_input_shapes.items():
            got_shape = tuple(shapes.get(name, ()))
            if got_shape != tuple(exp_shape):
                raise ValueError(
                    f"Input '{name}' shape mismatch: got {list(got_shape)}, expected {list(exp_shape)}"
                )
    if expected_output_shapes is not None:
        for name, exp_shape in expected_output_shapes.items():
            got_shape = tuple(shapes.get(name, ()))
            if got_shape != tuple(exp_shape):
                raise ValueError(
                    f"Output '{name}' shape mismatch: got {list(got_shape)}, expected {list(exp_shape)}"
                )

    # Pass 1: Eliminate QDQ & fold all constant subgraphs into `consts`.
    # Track activation alias mapping for eliminated nodes (`Identity`, `Cast(to=FLOAT)`, QDQ).
    aliases: Dict[str, str] = {}

    def resolve(name: str) -> str:
        while name in aliases:
            name = aliases[name]
        return name

    runtime_nodes: List[onnx.NodeProto] = []
    for node in inferred.graph.node:
        op = node.op_type
        ins = [resolve(x) if x else "" for x in node.input]
        out0 = node.output[0]

        if op == "Constant":
            val = numpy_helper.to_array(get_node_attr(node, "value"))
            consts[out0] = np.ascontiguousarray(val)
            shapes[out0] = list(val.shape)
            continue

        if op == "Identity":
            if ins[0] in consts:
                consts[out0] = consts[ins[0]]
                shapes[out0] = list(consts[out0].shape)
            else:
                aliases[out0] = ins[0]
            continue

        if op == "Cast":
            to_type = int(get_node_attr(node, "to"))
            np_dt = _onnx_elem_type_to_np(to_type)
            if ins[0] in consts:
                arr = np.ascontiguousarray(consts[ins[0]].astype(np_dt))
                consts[out0] = arr
                shapes[out0] = list(arr.shape)
                continue
            if to_type == onnx.TensorProto.FLOAT:
                # All runtime activations are float32 in our Ming graphs.
                aliases[out0] = ins[0]
                continue
            raise NotImplementedError(f"Unsupported runtime Cast to {to_type} on {node.name}")

        if op == "QuantizeLinear":
            # Strip activation QDQ pair (paired DequantizeLinear will alias past it).
            if ins[0] in consts:
                # Rare constant Q: keep computed dequantized value via downstream DQ.
                scale = consts[ins[1]]
                zp = consts[ins[2]] if len(ins) > 2 and ins[2] else np.zeros((), dtype=np.int8)
                s_f = scale.astype(np.float32)
                z_f = zp.astype(np.float32)
                q = np.round(consts[ins[0]].astype(np.float32) / s_f + z_f).astype(zp.dtype)
                consts[out0] = np.ascontiguousarray(q)
                shapes[out0] = list(q.shape)
            else:
                aliases[out0] = ins[0]
            continue

        if op == "DequantizeLinear":
            if ins[0] in consts:
                scale = consts[ins[1]]
                zp = consts[ins[2]] if len(ins) > 2 and ins[2] else np.zeros((), dtype=consts[ins[0]].dtype)
                axis = get_node_attr(node, "axis", None)
                arr = np.ascontiguousarray(dequantize_np(consts[ins[0]], scale, zp, axis=axis))
                consts[out0] = arr
                shapes[out0] = list(arr.shape)
            else:
                aliases[out0] = ins[0]
            continue

        # Constant-fold any op whose inputs are all known constants.
        non_empty_ins = [x for x in ins if x]
        if non_empty_ins and all(x in consts for x in non_empty_ins):
            try:
                folded = _fold_const_node(node, ins, consts)
                if folded is not None:
                    consts[out0] = np.ascontiguousarray(folded)
                    shapes[out0] = list(folded.shape)
                    continue
            except Exception:
                pass

        if op == "Shape":
            src_shape = shapes.get(ins[0])
            if src_shape is None:
                raise ValueError(f"Missing static shape for Shape op {node.name} input {ins[0]}")
            arr = np.array(src_shape, dtype=np.int64)
            consts[out0] = arr
            shapes[out0] = list(arr.shape)
            continue

        if op == "ConstantOfShape":
            target_shape = [int(d) for d in consts[ins[0]].reshape(-1)]
            val_attr = get_node_attr(node, "value", None)
            fill = numpy_helper.to_array(val_attr).reshape(-1)[0] if val_attr is not None else np.float32(0.0)
            arr = np.full(target_shape, fill, dtype=fill.dtype)
            consts[out0] = np.ascontiguousarray(arr)
            shapes[out0] = list(arr.shape)
            continue

        # Clone node with resolved input names.
        new_node = onnx.NodeProto()
        new_node.CopyFrom(node)
        del new_node.input[:]
        new_node.input.extend(ins)
        runtime_nodes.append(new_node)

    # Pass 2: Build TFLite graph with live-value tracking and lazy constant materialization.
    # Also fuse `MatMul(x, const_2d) + const_1d_bias` into a single `FULLY_CONNECTED` op!
    consumers: Dict[str, List[int]] = {}
    for idx, n in enumerate(runtime_nodes):
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(idx)

    fb = TflGraphBuilder(description=description)
    tensor_ids: Dict[str, int] = {}
    tensor_shapes: Dict[str, List[int]] = {}

    for in_name in graph_inputs:
        if in_name not in shapes:
            raise ValueError(f"Graph input {in_name!r} lacks static shape")
        sh = shapes[in_name]
        tid = fb.add_tensor(in_name, sh, tfl_schema.TensorType.FLOAT32)
        tensor_ids[in_name] = tid
        tensor_shapes[in_name] = list(sh)
        fb.inputs.append(tid)
        fb.input_names.append(in_name)

    def get_tensor(name: str, *, allow_compress: bool = False) -> Tuple[int, List[int]]:
        name = resolve(name)
        if name in tensor_ids:
            return tensor_ids[name], tensor_shapes[name]
        if name in consts:
            arr = consts[name]
            if arr.dtype == np.float64:
                arr = arr.astype(np.float32)
            tid = fb.add_const(
                name,
                arr,
                weight_dtype=weight_dtype,
                allow_compress=allow_compress,
            )
            tensor_ids[name] = tid
            tensor_shapes[name] = list(arr.shape)
            return tid, list(arr.shape)
        raise KeyError(f"Unresolved tensor: {name!r}")

    # Track optional pre-transposed/compressed weight cache for FULLY_CONNECTED.
    fc_weight_cache: Dict[str, int] = {}

    def get_fc_weight(name: str, w_2d: np.ndarray) -> int:
        if name in fc_weight_cache:
            return fc_weight_cache[name]
        wt = np.ascontiguousarray(w_2d.T.astype(np.float32))  # [N, K]
        tid = fb.add_const(
            f"{name}_t",
            wt,
            weight_dtype=weight_dtype,
            allow_compress=True,
        )
        fc_weight_cache[name] = tid
        return tid

    resolved_outputs = {resolve(o) for o in graph_outputs}
    skip_indices: set[int] = set()
    if ming_dit_time_lut:
        skip_indices, name, table, time_freqs = _ming_time_table(runtime_nodes, consts)
        tensor_ids[name] = _emit_ming_time(fb, tensor_ids["time"], table, name)
        tensor_shapes[name] = [2, 256]
        fb.add_metadata(
            MING_DIT_TIME_FREQS_METADATA_KEY,
            np.ascontiguousarray(time_freqs, dtype="<f4").tobytes(),
        )

    for idx, node in enumerate(runtime_nodes):
        if idx in skip_indices:
            continue
        op = node.op_type
        ins = list(node.input)
        out0 = node.output[0]
        # Skip dead nodes (not used anywhere and not a graph output)
        if out0 not in consumers and out0 not in resolved_outputs:
            continue

        def emit_out(shape: Sequence[int], tfl_type: int = tfl_schema.TensorType.FLOAT32) -> int:
            sh = [int(d) for d in shape]
            tid = fb.add_tensor(out0, sh, tfl_type)
            tensor_ids[out0] = tid
            tensor_shapes[out0] = sh
            return tid

        if op in ("Add", "Sub", "Mul", "Div"):
            a_tid, a_sh = get_tensor(ins[0], allow_compress=True)
            b_tid, b_sh = get_tensor(ins[1], allow_compress=True)
            out_sh = _compute_broadcast_shape([a_sh, b_sh])
            o_tid = emit_out(out_sh)
            bcode, opt_t, opt_fn = {
                "Add": (tfl_schema.BuiltinOperator.ADD, tfl_schema.BuiltinOptions.AddOptions, _opt_add),
                "Sub": (tfl_schema.BuiltinOperator.SUB, tfl_schema.BuiltinOptions.SubOptions, _opt_sub),
                "Mul": (tfl_schema.BuiltinOperator.MUL, tfl_schema.BuiltinOptions.MulOptions, _opt_mul),
                "Div": (tfl_schema.BuiltinOperator.DIV, tfl_schema.BuiltinOptions.DivOptions, _opt_div),
            }[op]
            fb.add_op(bcode, [a_tid, b_tid], [o_tid], options_type=opt_t, options_builder=opt_fn, version=1)

        elif op == "Pow":
            a_tid, a_sh = get_tensor(ins[0])
            if ins[1] in consts and consts[ins[1]].size == 1 and float(consts[ins[1]].reshape(-1)[0]) == 2.0:
                o_tid = emit_out(a_sh)
                fb.add_op(
                    tfl_schema.BuiltinOperator.MUL,
                    [a_tid, a_tid],
                    [o_tid],
                    options_type=tfl_schema.BuiltinOptions.MulOptions,
                    options_builder=_opt_mul,
                    version=1,
                )
            else:
                b_tid, b_sh = get_tensor(ins[1])
                out_sh = _compute_broadcast_shape([a_sh, b_sh])
                o_tid = emit_out(out_sh)
                fb.add_op(tfl_schema.BuiltinOperator.POW, [a_tid, b_tid], [o_tid], version=1)

        elif op in ("Sqrt", "Sin", "Cos", "Tanh", "Sigmoid"):
            a_tid, a_sh = get_tensor(ins[0])
            o_tid = emit_out(a_sh)
            bcode = {
                "Sqrt": tfl_schema.BuiltinOperator.SQRT,
                "Sin": tfl_schema.BuiltinOperator.SIN,
                "Cos": tfl_schema.BuiltinOperator.COS,
                "Tanh": tfl_schema.BuiltinOperator.TANH,
                "Sigmoid": tfl_schema.BuiltinOperator.LOGISTIC,
            }[op]
            fb.add_op(bcode, [a_tid], [o_tid], version=1)

        elif op == "Softmax":
            axis = int(get_node_attr(node, "axis", -1))
            a_tid, a_sh = get_tensor(ins[0])
            if axis != -1 and axis != len(a_sh) - 1:
                raise NotImplementedError(f"Non-last-axis Softmax axis={axis} on {node.name}")
            o_tid = emit_out(a_sh)
            fb.add_op(
                tfl_schema.BuiltinOperator.SOFTMAX,
                [a_tid],
                [o_tid],
                options_type=tfl_schema.BuiltinOptions.SoftmaxOptions,
                options_builder=_opt_softmax(1.0),
                version=1,
            )

        elif op == "ReduceMean":
            keepdims = bool(get_node_attr(node, "keepdims", 1))
            axes_attr = get_node_attr(node, "axes", None)
            if axes_attr is None and len(ins) > 1 and ins[1] in consts:
                axes_l = [int(x) for x in consts[ins[1]].reshape(-1)]
            elif axes_attr is not None:
                axes_l = [int(x) for x in axes_attr]
            else:
                raise ValueError(f"ReduceMean missing constant axes on {node.name}")
            a_tid, a_sh = get_tensor(ins[0])
            norm_axes = [ax + len(a_sh) if ax < 0 else ax for ax in axes_l]
            if keepdims:
                out_sh = [1 if i in norm_axes else d for i, d in enumerate(a_sh)]
            else:
                out_sh = [d for i, d in enumerate(a_sh) if i not in norm_axes]
            axes_tid = fb.add_const(f"{out0}_axes", np.array(norm_axes, dtype=np.int32))
            o_tid = emit_out(out_sh)
            fb.add_op(
                tfl_schema.BuiltinOperator.MEAN,
                [a_tid, axes_tid],
                [o_tid],
                options_type=tfl_schema.BuiltinOptions.ReducerOptions,
                options_builder=_opt_reducer(keepdims),
                version=1,
            )

        elif op == "Reshape":
            a_tid, a_sh = get_tensor(ins[0])
            raw_shape = [int(x) for x in consts[ins[1]].reshape(-1)]
            # Resolve 0 and -1 statically using input shape.
            total = int(np.prod(a_sh)) if a_sh else 1
            resolved_sh = list(raw_shape)
            for i, d in enumerate(resolved_sh):
                if d == 0:
                    resolved_sh[i] = int(a_sh[i])
            if -1 in resolved_sh:
                neg_idx = resolved_sh.index(-1)
                known = int(np.prod([d for i, d in enumerate(resolved_sh) if i != neg_idx])) or 1
                resolved_sh[neg_idx] = total // known
            sh_tid = fb.add_const(f"{out0}_shape", np.array(resolved_sh, dtype=np.int32))
            o_tid = emit_out(resolved_sh)
            fb.add_op(
                tfl_schema.BuiltinOperator.RESHAPE,
                [a_tid, sh_tid],
                [o_tid],
                options_type=tfl_schema.BuiltinOptions.ReshapeOptions,
                options_builder=_opt_reshape(resolved_sh),
                version=1,
            )

        elif op in ("Squeeze", "Unsqueeze"):
            a_tid, a_sh = get_tensor(ins[0])
            if op == "Squeeze":
                axes_attr = get_node_attr(node, "axes", None)
                if axes_attr is not None:
                    ax_set = {int(a) + len(a_sh) if int(a) < 0 else int(a) for a in axes_attr}
                elif len(ins) > 1 and ins[1] in consts:
                    ax_set = {int(a) + len(a_sh) if int(a) < 0 else int(a) for a in consts[ins[1]].reshape(-1)}
                else:
                    ax_set = {i for i, d in enumerate(a_sh) if d == 1}
                out_sh = [d for i, d in enumerate(a_sh) if i not in ax_set]
            else:
                axes_attr = get_node_attr(node, "axes", None)
                if axes_attr is not None:
                    raw_ax = [int(a) for a in axes_attr]
                elif len(ins) > 1 and ins[1] in consts:
                    raw_ax = [int(a) for a in consts[ins[1]].reshape(-1)]
                else:
                    raise ValueError(f"Unsqueeze missing axes on {node.name}")
                out_rank = len(a_sh) + len(raw_ax)
                ax_set = sorted(a + out_rank if a < 0 else a for a in raw_ax)
                out_sh = list(a_sh)
                for a in ax_set:
                    out_sh.insert(a, 1)
            sh_tid = fb.add_const(f"{out0}_shape", np.array(out_sh, dtype=np.int32))
            o_tid = emit_out(out_sh)
            fb.add_op(
                tfl_schema.BuiltinOperator.RESHAPE,
                [a_tid, sh_tid],
                [o_tid],
                options_type=tfl_schema.BuiltinOptions.ReshapeOptions,
                options_builder=_opt_reshape(out_sh),
                version=1,
            )

        elif op == "Transpose":
            perm = [int(p) for p in get_node_attr(node, "perm")]
            a_tid, a_sh = get_tensor(ins[0])
            out_sh = [a_sh[p] for p in perm]
            perm_tid = fb.add_const(f"{out0}_perm", np.array(perm, dtype=np.int32))
            o_tid = emit_out(out_sh)
            fb.add_op(tfl_schema.BuiltinOperator.TRANSPOSE, [a_tid, perm_tid], [o_tid], version=1)

        elif op == "Concat":
            axis = int(get_node_attr(node, "axis"))
            in_tids: List[int] = []
            in_shs: List[List[int]] = []
            for inp in ins:
                t_id, t_sh = get_tensor(inp)
                in_tids.append(t_id)
                in_shs.append(t_sh)
            rank = len(in_shs[0])
            if axis < 0:
                axis += rank
            out_sh = list(in_shs[0])
            out_sh[axis] = sum(sh[axis] for sh in in_shs)
            o_tid = emit_out(out_sh)
            fb.add_op(
                tfl_schema.BuiltinOperator.CONCATENATION,
                in_tids,
                [o_tid],
                options_type=tfl_schema.BuiltinOptions.ConcatenationOptions,
                options_builder=_opt_concat(axis),
                version=1,
            )

        elif op == "Slice":
            a_tid, a_sh = get_tensor(ins[0])
            starts = consts[ins[1]]
            ends = consts[ins[2]]
            axes = consts[ins[3]] if len(ins) > 3 and ins[3] else None
            steps = consts[ins[4]] if len(ins) > 4 and ins[4] else None
            begin, size = _normalize_slice_bounds(a_sh, starts, ends, axes, steps)
            begin_tid = fb.add_const(f"{out0}_begin", np.array(begin, dtype=np.int32))
            size_tid = fb.add_const(f"{out0}_size", np.array(size, dtype=np.int32))
            o_tid = emit_out(size)
            fb.add_op(tfl_schema.BuiltinOperator.SLICE, [a_tid, begin_tid, size_tid], [o_tid], version=1)

        elif op == "Tile":
            a_tid, a_sh = get_tensor(ins[0])
            reps = [int(r) for r in consts[ins[1]].reshape(-1)]
            out_sh = [d * r for d, r in zip(a_sh, reps)]
            reps_tid = fb.add_const(f"{out0}_reps", np.array(reps, dtype=np.int32))
            o_tid = emit_out(out_sh)
            fb.add_op(tfl_schema.BuiltinOperator.TILE, [a_tid, reps_tid], [o_tid], version=1)

        elif op == "Expand":
            a_tid, a_sh = get_tensor(ins[0])
            target_sh = [int(d) for d in consts[ins[1]].reshape(-1)]
            out_sh = _compute_broadcast_shape([a_sh, target_sh])
            zeros_tid = fb.add_const(f"{out0}_zeros", np.zeros(out_sh, dtype=np.float32))
            o_tid = emit_out(out_sh)
            fb.add_op(
                tfl_schema.BuiltinOperator.ADD,
                [a_tid, zeros_tid],
                [o_tid],
                options_type=tfl_schema.BuiltinOptions.AddOptions,
                options_builder=_opt_add,
                version=1,
            )

        elif op == "Gemm":
            alpha = float(get_node_attr(node, "alpha", 1.0))
            beta = float(get_node_attr(node, "beta", 1.0))
            trans_a = int(get_node_attr(node, "transA", 0))
            trans_b = int(get_node_attr(node, "transB", 0))
            if alpha != 1.0 or beta != 1.0 or trans_a != 0:
                raise NotImplementedError(f"Unsupported Gemm attrs on {node.name}")
            a_tid, a_sh = get_tensor(ins[0])
            w_raw = consts[ins[1]]
            w_t = np.ascontiguousarray(w_raw.astype(np.float32) if trans_b == 1 else w_raw.T.astype(np.float32))
            w_tid = fb.add_const(
                f"{ins[1]}_fc",
                w_t,
                weight_dtype=weight_dtype,
                allow_compress=True,
            )
            fc_in = [a_tid, w_tid]
            if len(ins) > 2 and ins[2]:
                b_arr = np.ascontiguousarray(consts[ins[2]].astype(np.float32).reshape(-1))
                fc_in.append(fb.add_const(f"{ins[2]}_bias", b_arr))
            out_sh = list(a_sh[:-1]) + [int(w_t.shape[0])]
            o_tid = emit_out(out_sh)
            fb.add_op(
                tfl_schema.BuiltinOperator.FULLY_CONNECTED,
                fc_in,
                [o_tid],
                options_type=tfl_schema.BuiltinOptions.FullyConnectedOptions,
                options_builder=_opt_fully_connected(keep_num_dims=True),
                version=9,
            )

        elif op == "MatMul":
            a_tid, a_sh = get_tensor(ins[0])
            if ins[1] in consts and consts[ins[1]].ndim == 2:
                w = consts[ins[1]]
                k_dim, n_dim = int(w.shape[0]), int(w.shape[1])
                w_tid = get_fc_weight(ins[1], w)
                fc_in = [a_tid, w_tid]
                out_sh = list(a_sh[:-1]) + [n_dim]
                # Fuse trailing `Add(matmul_out, const_1d_bias)` when single consumer.
                bias_fused = False
                c_list = consumers.get(out0, [])
                if len(c_list) == 1 and out0 not in resolved_outputs:
                    nxt = runtime_nodes[c_list[0]]
                    if nxt.op_type == "Add":
                        other = nxt.input[1] if nxt.input[0] == out0 else nxt.input[0]
                        if other in consts and consts[other].ndim == 1 and consts[other].size == n_dim:
                            b_arr = np.ascontiguousarray(consts[other].astype(np.float32))
                            fc_in.append(fb.add_const(f"{other}_bias", b_arr))
                            out0 = nxt.output[0]
                            skip_indices.add(c_list[0])
                            bias_fused = True
                _ = k_dim, bias_fused
                o_tid = fb.add_tensor(out0, out_sh, tfl_schema.TensorType.FLOAT32)
                tensor_ids[out0] = o_tid
                tensor_shapes[out0] = out_sh
                fb.add_op(
                    tfl_schema.BuiltinOperator.FULLY_CONNECTED,
                    fc_in,
                    [o_tid],
                    options_type=tfl_schema.BuiltinOptions.FullyConnectedOptions,
                    options_builder=_opt_fully_connected(keep_num_dims=True),
                    version=9,
                )
            else:
                b_tid, b_sh = get_tensor(ins[1], allow_compress=True)
                # BatchMatMul supports broadcasting batch dims in TFLite v2+.
                batch_sh = _compute_broadcast_shape([a_sh[:-2], b_sh[:-2]]) if (len(a_sh) > 2 or len(b_sh) > 2) else []
                out_sh = batch_sh + [int(a_sh[-2]), int(b_sh[-1])]
                o_tid = emit_out(out_sh)
                fb.add_op(
                    tfl_schema.BuiltinOperator.BATCH_MATMUL,
                    [a_tid, b_tid],
                    [o_tid],
                    options_type=tfl_schema.BuiltinOptions.BatchMatMulOptions,
                    options_builder=_opt_batch_matmul(False, False),
                    version=1,
                )

        else:
            raise NotImplementedError(f"Unsupported ONNX op {op!r} in node {node.name!r}")

    for out_name in graph_outputs:
        tid, _ = get_tensor(out_name)
        fb.outputs.append(tid)
        fb.output_names.append(out_name)

    tflite_bytes = fb.finish()
    op_hist: Dict[str, int] = {}
    for op in fb.ops:
        bcode, _ver = fb.opcode_list[op.opcode]
        name = BUILTIN_OP_NAMES.get(bcode, f"OP_{bcode}")
        op_hist[name] = op_hist.get(name, 0) + 1
    meta = {
        "inputs": {n: tensor_shapes[n] for n in graph_inputs},
        "outputs": {n: tensor_shapes[resolve(n)] for n in graph_outputs},
        "num_tensors": len(fb.tensors),
        "num_ops": len(fb.ops),
        "op_histogram": dict(sorted(op_hist.items())),
        "weight_dtype": weight_dtype,
    }
    return tflite_bytes, meta


def _fold_const_node(
    node: onnx.NodeProto, ins: Sequence[str], consts: Mapping[str, np.ndarray]
) -> Optional[np.ndarray]:
    op = node.op_type
    if op in _BINARY_FOLD_OPS:
        return _BINARY_FOLD_OPS[op](consts[ins[0]], consts[ins[1]])
    if op in _UNARY_FOLD_OPS:
        return _UNARY_FOLD_OPS[op](consts[ins[0]])
    if op == "Reshape":
        target = [int(d) for d in consts[ins[1]].reshape(-1)]
        return np.reshape(consts[ins[0]], target)
    if op == "Transpose":
        perm = [int(p) for p in get_node_attr(node, "perm")]
        return np.transpose(consts[ins[0]], perm)
    if op == "Unsqueeze":
        axes = get_node_attr(node, "axes", None)
        ax = [int(a) for a in (axes if axes is not None else consts[ins[1]].reshape(-1))]
        return np.expand_dims(consts[ins[0]], axis=tuple(ax))
    if op == "Squeeze":
        axes = get_node_attr(node, "axes", None)
        if axes is not None:
            return np.squeeze(consts[ins[0]], axis=tuple(int(a) for a in axes))
        if len(ins) > 1 and ins[1]:
            return np.squeeze(consts[ins[0]], axis=tuple(int(a) for a in consts[ins[1]].reshape(-1)))
        return np.squeeze(consts[ins[0]])
    if op == "Concat":
        axis = int(get_node_attr(node, "axis"))
        return np.concatenate([consts[x] for x in ins], axis=axis)
    if op == "Slice":
        return _eval_slice(
            consts[ins[0]],
            consts[ins[1]],
            consts[ins[2]],
            consts[ins[3]] if len(ins) > 3 and ins[3] else None,
            consts[ins[4]] if len(ins) > 4 and ins[4] else None,
        )
    if op == "Gather":
        axis = int(get_node_attr(node, "axis", 0))
        return np.take(consts[ins[0]], consts[ins[1]], axis=axis)
    if op == "Einsum":
        eq = get_node_attr(node, "equation")
        if isinstance(eq, bytes):
            eq = eq.decode("utf-8")
        return _eval_einsum_bij(consts[ins[0]], consts[ins[1]], eq)
    if op == "Tile":
        return np.tile(consts[ins[0]], tuple(int(r) for r in consts[ins[1]].reshape(-1)))
    if op == "Expand":
        return np.broadcast_to(consts[ins[0]], tuple(int(d) for d in consts[ins[1]].reshape(-1))).copy()
    if op == "MatMul":
        return np.matmul(consts[ins[0]], consts[ins[1]])
    return None


def audit_tflite_builtin_only(tflite_path: Path) -> Dict[str, Any]:
    """Parse emitted TFLite FlatBuffer and reject any CUSTOM / FLEX / unknown operator."""
    buf = tflite_path.read_bytes()
    model = tfl_schema.Model.GetRootAs(buf, 0)
    if model.SubgraphsLength() != 1:
        raise ValueError(f"{tflite_path.name}: expected 1 subgraph, got {model.SubgraphsLength()}")
    custom_ops: List[str] = []
    op_names: List[str] = []
    for i in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(i)
        code = oc.BuiltinCode() if oc.BuiltinCode() != 0 or oc.DeprecatedBuiltinCode() == 0 else oc.DeprecatedBuiltinCode()
        cname = oc.CustomCode()
        if code == tfl_schema.BuiltinOperator.CUSTOM or cname:
            custom_ops.append(cname.decode("utf-8", errors="replace") if cname else "CUSTOM")
        elif code not in BUILTIN_OP_NAMES:
            raise ValueError(f"{tflite_path.name}: unknown builtin opcode {code}")
        else:
            op_names.append(BUILTIN_OP_NAMES[code])
    if custom_ops:
        raise ValueError(f"{tflite_path.name}: forbidden CUSTOM/FLEX ops found: {custom_ops}")
    if model.SignatureDefsLength() < 1:
        raise ValueError(f"{tflite_path.name}: missing SignatureDef")
    sig = model.SignatureDefs(0)
    sig_in = [sig.Inputs(i).Name().decode("utf-8") for i in range(sig.InputsLength())]
    sig_out = [sig.Outputs(i).Name().decode("utf-8") for i in range(sig.OutputsLength())]
    return {
        "builtin_ops": sorted(set(op_names)),
        "custom_ops": custom_ops,
        "signature_inputs": sig_in,
        "signature_outputs": sig_out,
    }


def compute_parity_metrics(ref: np.ndarray, got: np.ndarray) -> Dict[str, float]:
    ref_f = ref.astype(np.float64)
    got_f = got.astype(np.float64)
    if not np.all(np.isfinite(ref_f)):
        raise ValueError("Non-finite output detected in ONNX reference inference")
    if not np.all(np.isfinite(got_f)):
        raise ValueError("Non-finite output detected in TFLite inference")
    diff = got_f - ref_f
    max_abs = float(np.max(np.abs(diff)))
    ref_norm = float(np.linalg.norm(ref_f))
    err_norm = float(np.linalg.norm(diff))
    rel_l2 = err_norm / max(ref_norm, 1e-12)
    if err_norm <= 0.0:
        snr_db = 999.0
    else:
        snr_db = float(20.0 * np.log10(max(ref_norm, 1e-12) / err_norm))
    if not np.isfinite(snr_db) or not np.isfinite(rel_l2) or not np.isfinite(max_abs):
        raise ValueError("Non-finite parity metric computed")
    return {"max_abs_err": max_abs, "rel_l2": rel_l2, "snr_db": snr_db}


def verify_tflite_against_onnx(
    onnx_path: Path,
    tflite_path: Path,
    *,
    sg_name: str,
    samples: int = 2,
    min_snr_db: float = 25.0,
    ming_dit_time_lut: bool = False,
) -> Dict[str, Any]:
    if samples < 1:
        raise ValueError(f"samples must be >= 1, got {samples}")
    import onnxruntime as ort
    from ai_edge_litert.interpreter import Interpreter

    audit = audit_tflite_builtin_only(tflite_path)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    interp = Interpreter(model_path=str(tflite_path), num_threads=4)
    runner = interp.get_signature_runner("serving_default")

    in_meta = sess.get_inputs()
    out_meta = sess.get_outputs()
    rng = np.random.default_rng(20261221 + sum(ord(c) for c in sg_name))

    worst_snr = 999.0
    worst_rel_l2 = 0.0
    worst_max_abs = 0.0
    per_output: Dict[str, Dict[str, float]] = {}

    for s_idx in range(samples):
        feeds: Dict[str, np.ndarray] = {}
        for inp in in_meta:
            shape = [int(d) for d in inp.shape]
            if inp.name == "time":
                t = s_idx / samples
                if ming_dit_time_lut and samples > _MAX_FLOW_STEPS:
                    t = _MING_TIMES[s_idx * len(_MING_TIMES) // samples]
                feeds[inp.name] = np.array([t], dtype=np.float32)
            elif inp.name == "guidance":
                feeds[inp.name] = np.array([1.0], dtype=np.float32)
            elif inp.name == "mask":
                feeds[inp.name] = _make_causal_mask(shape, s_idx)
            else:
                feeds[inp.name] = (rng.standard_normal(shape) * 0.5).astype(np.float32)
        onnx_outs = sess.run([o.name for o in out_meta], feeds)
        tfl_outs = runner(**feeds)
        for o_meta, ref_arr in zip(out_meta, onnx_outs):
            got_arr = tfl_outs[o_meta.name]
            if list(got_arr.shape) != list(ref_arr.shape):
                raise ValueError(
                    f"{sg_name}.{o_meta.name}: shape mismatch ref={ref_arr.shape} got={got_arr.shape}"
                )
            m = compute_parity_metrics(ref_arr, got_arr)
            prev = per_output.get(o_meta.name)
            if prev is None or m["snr_db"] < prev["snr_db"]:
                per_output[o_meta.name] = m
            worst_snr = min(worst_snr, m["snr_db"])
            worst_rel_l2 = max(worst_rel_l2, m["rel_l2"])
            worst_max_abs = max(worst_max_abs, m["max_abs_err"])

    if worst_snr < min_snr_db:
        raise ValueError(
            f"{sg_name}: SNR {worst_snr:.2f} dB < threshold {min_snr_db:.2f} dB "
            f"(rel_l2={worst_rel_l2:.3e}, max_abs={worst_max_abs:.3e})"
        )
    return {
        "audit": audit,
        "worst_snr_db": worst_snr,
        "worst_rel_l2": worst_rel_l2,
        "worst_max_abs_err": worst_max_abs,
        "outputs": per_output,
    }


def emit_bundle_manifest(
    bundle_dir: Path,
    *,
    target_tag: str,
    model_fp: str,
    subgraphs: Sequence[str],
    litert_version: str = "2.5.0",
) -> Path:
    if not _MODEL_FP_RE.fullmatch(model_fp):
        raise ValueError(f"Invalid model_fp: {model_fp!r}")
    if not target_tag.startswith("litert:"):
        raise ValueError(f"Invalid LiteRT target_tag: {target_tag!r}")
    sg_map: Dict[str, Any] = {}
    for sg in subgraphs:
        if not _SAFE_SUBGRAPH_RE.fullmatch(sg):
            raise ValueError(f"Unsafe subgraph id: {sg!r}")
        fpath = bundle_dir / f"{sg}.tflite"
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing emitted graph: {fpath}")
        sg_map[sg] = {"files": {fpath.name: sha256_file(fpath)}}
    manifest = {
        "schema_version": 1,
        "runtime_abi": 3,
        "backend_id": "litert",
        "target_tag": target_tag,
        "model_fp": model_fp,
        "runtime_compat": {"litert_version": litert_version},
        "subgraphs": sg_map,
    }
    out = bundle_dir / "accel_bundle_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def _make_causal_mask(shape: Sequence[int], sample_idx: int) -> np.ndarray:
    """Build causal attention mask matching `tools/ming-export/decode.py` (`0.0` active, `-10000.0` masked)."""
    if not shape or shape[-1] < 2:
        raise ValueError(f"Invalid causal attention mask shape: {list(shape)}")
    cap = int(shape[-1]) - 1
    pos = min(max(1, 40 + sample_idx * 16), cap - 1) if cap > 1 else 0
    mask = np.zeros(shape, dtype=np.float32)
    mask[..., pos:cap] = -10000.0
    return mask


def resolve_onnx_source(
    sg: str,
    core_src_dir: Path,
    prefill_src_dir: Optional[Path],
    decode_src_dir: Optional[Path] = None,
) -> Path:
    if sg.startswith("ming.prefill"):
        if prefill_src_dir is None:
            raise FileNotFoundError(f"{sg} requested but --prefill-src-dir not supplied")
        p = prefill_src_dir / f"{sg}.onnx"
    elif sg.startswith("ming.dec"):
        src_dir = decode_src_dir if decode_src_dir is not None else core_src_dir
        p = src_dir / f"{sg}.onnx"
    else:
        p = core_src_dir / f"{sg}.onnx"
    if not p.is_file():
        raise FileNotFoundError(f"Source ONNX not found: {p}")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export Ming 3.0 TTS 0.5B ONNX subgraphs to LiteRT (.tflite).")
    p.add_argument("--core-src-dir", type=Path, required=True, help="Dir containing ming.dit/feedback/wave0..5.onnx")
    p.add_argument("--prefill-src-dir", type=Path, default=None, help="Dir containing ming.prefill0..5.onnx")
    p.add_argument(
        "--decode-src-dir",
        type=Path,
        default=None,
        help="Dir containing ming.dec0..5.onnx (defaults to --core-src-dir if omitted)",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for .tflite files and manifest")
    p.add_argument("--subgraphs", nargs="+", default=list(ALL_SUBGRAPHS), help="Subgraphs to export")
    p.add_argument("--qtts", type=Path, default=None, help="Optional .qtts file to read model_fp from header")
    p.add_argument("--model-fp", default=None, help="32-hex model fingerprint (if --qtts not supplied)")
    p.add_argument("--target-tag", default="litert:npu", help="Manifest target_tag (default: litert:npu)")
    p.add_argument("--weight-dtype", choices=("fp32", "fp16", "int8"), default="fp16", help="Weight storage precision")
    p.add_argument("--litert-version", default="2.5.0", help="LiteRT version recorded in manifest")
    p.add_argument("--verify-samples", type=int, default=2, help="Random test samples per subgraph")
    p.add_argument("--min-snr-db", type=float, default=25.0, help="Fail if any subgraph SNR falls below threshold")
    p.add_argument("--skip-verify", action="store_true", help="Skip ONNX vs TFLite numerical verification")
    p.add_argument("--report-json", type=Path, default=None, help="Optional path to write JSON conversion report")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.qtts is not None:
        model_fp = read_qtts_model_fp(args.qtts)
    elif args.model_fp is not None:
        model_fp = args.model_fp.strip().lower()
    else:
        raise ValueError("Specify either --qtts or --model-fp")
    if not _MODEL_FP_RE.fullmatch(model_fp):
        raise ValueError(f"Invalid model_fp: {model_fp!r}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "model_fp": model_fp,
        "target_tag": args.target_tag,
        "weight_dtype": args.weight_dtype,
        "litert_version": args.litert_version,
        "subgraphs": {},
    }

    for sg in args.subgraphs:
        t0 = time.monotonic()
        onnx_path = resolve_onnx_source(
            sg, args.core_src_dir, args.prefill_src_dir, args.decode_src_dir
        )
        exp_in, exp_out = EXPECTED_SIGNATURES.get(sg, (None, None))
        exp_in_shapes, exp_out_shapes = EXPECTED_SHAPES.get(sg, (None, None))
        print(f"==> Converting {sg} ({onnx_path.stat().st_size / (1024**2):.1f} MiB ONNX, weights={args.weight_dtype})...", flush=True)
        model = onnx.load(str(onnx_path))
        use_time_lut = sg == "ming.dit" and args.target_tag == "litert:npu"
        tfl_bytes, meta = convert_onnx_to_tflite(
            model,
            expected_inputs=exp_in,
            expected_outputs=exp_out,
            expected_input_shapes=exp_in_shapes,
            expected_output_shapes=exp_out_shapes,
            weight_dtype=args.weight_dtype,
            description=f"Bellbird {sg} ({args.weight_dtype})",
            ming_dit_time_lut=use_time_lut,
        )
        out_path = args.out_dir / f"{sg}.tflite"
        out_path.write_bytes(tfl_bytes)
        entry: Dict[str, Any] = {
            "onnx_bytes": onnx_path.stat().st_size,
            "tflite_bytes": len(tfl_bytes),
            "sha256": sha256_file(out_path),
            "meta": meta,
            "convert_sec": round(time.monotonic() - t0, 2),
        }
        if not args.skip_verify:
            v = verify_tflite_against_onnx(
                onnx_path,
                out_path,
                sg_name=sg,
                samples=args.verify_samples,
                min_snr_db=args.min_snr_db,
                ming_dit_time_lut=use_time_lut,
            )
            entry["verify"] = v
            print(
                f"    OK {sg}: {len(tfl_bytes) / (1024**2):.1f} MiB, "
                f"ops={meta['num_ops']}, custom=0, "
                f"SNR={v['worst_snr_db']:.2f} dB, rel_l2={v['worst_rel_l2']:.2e}, "
                f"max_abs={v['worst_max_abs_err']:.2e} ({entry['convert_sec']}s)",
                flush=True,
            )
        else:
            audit = audit_tflite_builtin_only(out_path)
            entry["verify"] = {"audit": audit}
            print(
                f"    OK {sg}: {len(tfl_bytes) / (1024**2):.1f} MiB, ops={meta['num_ops']}, custom=0",
                flush=True,
            )
        report["subgraphs"][sg] = entry

    manifest_path = emit_bundle_manifest(
        args.out_dir,
        target_tag=args.target_tag,
        model_fp=model_fp,
        subgraphs=args.subgraphs,
        litert_version=args.litert_version,
    )
    total_bytes = sum(v["tflite_bytes"] for v in report["subgraphs"].values())
    report["total_tflite_bytes"] = total_bytes
    report["manifest_path"] = str(manifest_path)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"==> Done: {len(args.subgraphs)} subgraphs, total={total_bytes / (1024**2):.1f} MiB, manifest={manifest_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
