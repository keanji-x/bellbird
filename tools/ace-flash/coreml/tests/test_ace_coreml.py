"""Pure-Linux zero-torch unit tests for Apple ANE Bug #10 pure-4D fix and MIL lint gates."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ACE_FLASH_DIR = HERE.parent
if str(ACE_FLASH_DIR) not in sys.path:
    sys.path.insert(0, str(ACE_FLASH_DIR))

from coreml import compat_gate  # noqa: E402
from coreml import quant_rules as qr  # noqa: E402


def _make_var(shape=None, val=None):
    return SimpleNamespace(shape=shape, val=val)


def _make_transpose_op(name: str, shape: tuple[int, ...], perm: tuple[int, ...] | list[int]):
    return SimpleNamespace(
        op_type="transpose",
        name=name,
        inputs={"x": _make_var(shape=shape), "perm": _make_var(shape=(len(perm),), val=np.array(perm, dtype=np.int32))},
        outputs=[_make_var(shape=shape)],
        blocks=(),
    )


@pytest.mark.parametrize(
    "perm",
    [
        [1, 0, 2],
        [1, -3, -1],
        [-2, 0, 2],
        [-2, -3, -1],
    ],
)
def test_bug10_lint_mil_ops_and_validate_program_reject_equal_dim_transpose(perm: list[int]):
    # Direct dict form to lint_mil_ops
    issues = qr.lint_mil_ops([{"op_type": "transpose", "name": "q_t", "shape": [8, 8, 256], "perm": perm}])
    assert any("Bug #10" in msg for msg in issues), f"expected Bug #10 rejection for perm={perm}, got {issues}"

    # Non-dict Operation object via validate_mil_program
    prog = SimpleNamespace(
        functions={"verify_8": SimpleNamespace(operations=[_make_transpose_op("q_t", (8, 8, 256), perm)])}
    )
    op_count, errs = qr.validate_mil_program("music0", prog, num_layers=4)
    assert op_count == 1
    assert any("Bug #10" in msg for msg in errs), f"expected Bug #10 rejection for perm={perm}, got {errs}"

    # Dict Operation inside a nested MIL block
    nested_dict_prog = {
        "functions": {
            "prefill_16": {
                "operations": [
                    {
                        "op_type": "cond",
                        "name": "c0",
                        "blocks": [
                            {
                                "operations": [
                                    {
                                        "op_type": "transpose",
                                        "name": "gdn_q_t",
                                        "outputs": [{"shape": [16, 16, 128]}],
                                        "inputs": {"perm": {"val": perm}},
                                    }
                                ]
                            }
                        ],
                    }
                ]
            }
        }
    }
    n_ops, nested_errs = qr.validate_mil_program("music0", nested_dict_prog, num_layers=4)
    assert n_ops == 2
    assert any("Bug #10" in msg for msg in nested_errs), f"expected nested Bug #10 rejection for perm={perm}"

    # Non-dict Operation inside a nested MIL block
    nested_obj_prog = SimpleNamespace(
        functions={
            "prefill_16": SimpleNamespace(
                operations=[
                    SimpleNamespace(
                        op_type="while_loop",
                        name="loop0",
                        inputs={},
                        outputs=[],
                        blocks=[SimpleNamespace(operations=[_make_transpose_op("q0_t", (16, 16, 128), perm)])],
                    )
                ]
            )
        }
    )
    n_ops_obj, nested_obj_errs = qr.validate_mil_program("music0", nested_obj_prog, num_layers=4)
    assert n_ops_obj == 2
    assert any("Bug #10" in msg for msg in nested_obj_errs)


@pytest.mark.parametrize(
    ("shape", "perm"),
    [
        ([8, 8, 256], [0, 2, 1]),
        ([2, 8, 256], [1, 0, 2]),
        ([2, 8, 256], [1, -3, -1]),
        ([1, 1, 256], [1, 0, 2]),
        ([1, 8, 256], [1, 0, 2]),
        ([8, 16, 128], [1, 0, 2]),
        ([8, 8, 256], [4, 0, 2]),  # out-of-range axis must not wrap
    ],
)
def test_bug10_lint_mil_ops_and_validate_program_accept_safe_transposes(shape: list[int], perm: list[int]):
    assert qr.lint_mil_ops([{"op_type": "transpose", "name": "ok_t", "shape": shape, "perm": perm}]) == []
    prog = SimpleNamespace(
        functions={"main": SimpleNamespace(operations=[_make_transpose_op("ok_t", tuple(shape), perm)])}
    )
    op_count, errs = qr.validate_mil_program("music0", prog, num_layers=4)
    assert op_count == 1
    assert errs == []


def test_compat_gate_lint_mlmodelc_mil_bug10_per_function_scope(tmp_path: Path):
    def _write_mlc(name: str, mil_text: str) -> Path:
        mlc = tmp_path / f"{name}.mlmodelc"
        mlc.mkdir()
        (mlc / "model.mil").write_text(mil_text, encoding="utf-8")
        return mlc

    # Reject Bug #10 with positive and negative perm consts.
    bad_pos = _write_mlc(
        "bad_pos",
        """program(1.3) {
            func verify_8<ios18>(tensor<fp16, [1, 4096, 1, 8]> x) {
                block b0() {
                    tensor<int32, [3]> p0 = const()[name = string("p0"), val = tensor<int32, [3]>([1, 0, 2])];
                    tensor<fp16, [8, 8, 256]> q_t = transpose(perm = p0, x = q_raw)[name = string("q_t")];
                } -> (q_t);
            }
        }
        """,
    )
    errs_pos = compat_gate._lint_mlmodelc_mil(bad_pos)
    assert len(errs_pos) == 1
    assert "Bug #10" in errs_pos[0] and "verify_8" in errs_pos[0] and "q_t" in errs_pos[0]

    bad_neg = _write_mlc(
        "bad_neg",
        """program(1.3) {
            func prefill_16<ios18>(tensor<fp16, [1, 6144, 1, 16]> x) {
                block b0() {
                    tensor<int32, [3]> p_neg = const()[name = string("p_neg"), val = tensor<int32, [3]>([1, -3, -1])];
                    tensor<fp16, [16, 16, 128]> k0 = transpose(x = k_raw, perm = p_neg)[name = string("k0")];
                } -> (k0);
            }
        }
        """,
    )
    errs_neg = compat_gate._lint_mlmodelc_mil(bad_neg)
    assert len(errs_neg) == 1
    assert "Bug #10" in errs_neg[0] and "prefill_16" in errs_neg[0]

    # Per-function scoping: `shared_p = [1, 0, 2]` defined in fn_a MUST NOT leak into fn_b!
    scoped = _write_mlc(
        "scoped",
        """program(1.3) {
            func fn_a<ios18>(tensor<fp16, [2, 8, 256]> x) {
                block b0() {
                    tensor<int32, [3]> shared_p = const()[name = string("shared_p"), val = tensor<int32, [3]>([1, 0, 2])];
                    tensor<fp16, [2, 8, 256]> ok_a = transpose(perm = shared_p, x = x)[name = string("ok_a")];
                } -> (ok_a);
            }
            func fn_b<ios18>(tensor<fp16, [8, 8, 256]> y) {
                block b0() {
                    tensor<fp16, [8, 8, 256]> no_leak = transpose(perm = shared_p, x = y)[name = string("no_leak")];
                } -> (no_leak);
            }
        }
        """,
    )
    assert compat_gate._lint_mlmodelc_mil(scoped) == []

    # Same variable name redefined safely inside fn_b while fn_a is [1, -3, -1] on [2, 8, 256].
    redef_safe = _write_mlc(
        "redef_safe",
        """program(1.3) {
            func fn_a<ios18>(tensor<fp16, [2, 8, 256]> x) {
                block b0() {
                    tensor<int32, [3]> p = const()[name = string("p"), val = tensor<int32, [3]>([1, -3, -1])];
                    tensor<fp16, [2, 8, 256]> ok_1 = transpose(perm = p, x = x)[name = string("ok_1")];
                } -> (ok_1);
            }
            func fn_b<ios18>(tensor<fp16, [8, 8, 256]> y) {
                block b0() {
                    tensor<int32, [3]> p = const()[name = string("p"), val = tensor<int32, [3]>([0, 2, 1])];
                    tensor<fp16, [8, 8, 256]> ok_2 = transpose(perm = p, x = y)[name = string("ok_2")];
                } -> (ok_2);
            }
        }
        """,
    )
    assert compat_gate._lint_mlmodelc_mil(redef_safe) == []

    # Single-dim [1, 1, 256] with [1, 0, 2] is accepted.
    dim1 = _write_mlc(
        "dim1",
        """program(1.3) {
            func decode_1<ios18>(tensor<fp16, [1, 1, 256]> x) {
                block b0() {
                    tensor<int32, [3]> p = const()[name = string("p"), val = tensor<int32, [3]>([1, 0, 2])];
                    tensor<fp16, [1, 1, 256]> ok_d1 = transpose(perm = p, x = x)[name = string("ok_d1")];
                } -> (ok_d1);
            }
        }
        """,
    )
    assert compat_gate._lint_mlmodelc_mil(dim1) == []

    # Bug #10 inside the second function only reports the second function.
    second_only = _write_mlc(
        "second_only",
        """program(1.3) {
            func fn_ok<ios18>(tensor<fp16, [2, 8, 256]> x) {
                block b0() {
                    tensor<int32, [3]> p = const()[name = string("p"), val = tensor<int32, [3]>([0, 2, 1])];
                    tensor<fp16, [8, 8, 256]> ok = transpose(perm = p, x = x)[name = string("ok")];
                } -> (ok);
            }
            func fn_bad<ios18>(tensor<fp16, [8, 8, 256]> y) {
                block b0() {
                    tensor<int32, [3]> p = const()[name = string("p"), val = tensor<int32, [3]>([-2, 0, 2])];
                    tensor<fp16, [8, 8, 256]> bad = transpose(perm = p, x = y)[name = string("bad")];
                } -> (bad);
            }
        }
        """,
    )
    errs_second = compat_gate._lint_mlmodelc_mil(second_only)
    assert len(errs_second) == 1
    assert "fn_bad" in errs_second[0] and "fn_ok" not in errs_second[0]


def _sigmoid_fast_np(x: np.ndarray) -> np.ndarray:
    ax = np.maximum(x, -x)
    e_neg = np.exp(np.clip(-ax, -14.0, 0.0))
    num = np.exp(np.clip(x, -14.0, 0.0))
    return num / (1.0 + e_neg)


@pytest.mark.parametrize("seq_n", [1, 8, 16])
def test_bug10_pure4d_numpy_bit_equivalence(seq_n: int):
    rng = np.random.default_rng(2026 + seq_n)

    # 1. _LmShard4 Layer 3: q, gate_4d, att_4d and gated output
    q_proj_out = rng.standard_normal((1, 4096, 1, seq_n)).astype(np.float32)
    att_raw = rng.standard_normal((2, 4 * seq_n, 256)).astype(np.float32)

    qg_old = q_proj_out.squeeze(0).squeeze(1).transpose(1, 0).reshape(seq_n, 8, 512)
    q_old = qg_old[:, :, :256].transpose(1, 0, 2)
    gate_old = qg_old[:, :, 256:].transpose(1, 0, 2)
    att_old = att_raw.reshape(8, seq_n, 256)
    gated_old = (att_old * _sigmoid_fast_np(gate_old)).transpose(0, 2, 1).reshape(1, 2048, 1, seq_n)

    qg_split = q_proj_out.reshape(1, 8, 512, seq_n)
    q_new = qg_split[:, :, :256, :].squeeze(0).transpose(0, 2, 1)
    gate_4d = qg_split[:, :, 256:, :].reshape(1, 2048, 1, seq_n)
    att_4d = att_raw.reshape(1, 8, seq_n, 256).transpose(0, 1, 3, 2).reshape(1, 2048, 1, seq_n)
    gated_new = att_4d * _sigmoid_fast_np(gate_4d)

    assert np.array_equal(q_new, q_old)
    assert np.array_equal(gate_4d, gate_old.transpose(0, 2, 1).reshape(1, 2048, 1, seq_n))
    assert np.array_equal(att_4d, att_old.transpose(0, 2, 1).reshape(1, 2048, 1, seq_n))
    assert np.array_equal(gated_new, gated_old)

    # 2. _LmShard4 GDN: q0, k0, v
    mixed = rng.standard_normal((1, 6144, 1, seq_n)).astype(np.float32)
    m_seq = mixed.squeeze(0).squeeze(1).transpose(1, 0)
    q0_old = m_seq[:, 0:2048].reshape(seq_n, 16, 128).transpose(1, 0, 2)
    k0_old = m_seq[:, 2048:4096].reshape(seq_n, 16, 128).transpose(1, 0, 2)
    v_old = m_seq[:, 4096:6144].reshape(seq_n, 16, 128).transpose(1, 0, 2)

    q0_new = mixed[:, 0:2048, 0, :].reshape(16, 128, seq_n).transpose(0, 2, 1)
    k0_new = mixed[:, 2048:4096, 0, :].reshape(16, 128, seq_n).transpose(0, 2, 1)
    v_new = mixed[:, 4096:6144, 0, :].reshape(16, 128, seq_n).transpose(0, 2, 1)

    assert np.array_equal(q0_new, q0_old)
    assert np.array_equal(k0_new, k0_old)
    assert np.array_equal(v_new, v_old)

    # 3. DsparkDraft: q
    dq_out = rng.standard_normal((1, 2048, 1, seq_n)).astype(np.float32)
    dq_old = dq_out.squeeze(0).squeeze(1).transpose(1, 0).reshape(seq_n, 8, 256).transpose(1, 0, 2)
    dq_new = dq_out.reshape(1, 8, 256, seq_n).squeeze(0).transpose(0, 2, 1)
    assert np.array_equal(dq_new, dq_old)
