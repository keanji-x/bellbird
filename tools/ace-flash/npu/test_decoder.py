"""Fast tests independent of the licensed weights or a connected device."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from export_decoder import STRIDES, DecoderGraph
from onnx import TensorProto
from onnx import helper as h


@pytest.mark.parametrize("i", [1, 3, 5])
def test_phase_layout(i):
    # Deliberately distinct phase filters expose swapped axes or off-by-one crops.
    st, sf = STRIDES[i]
    t, f = 3, 4
    kt = 2 if st == 2 else 3
    prefix = f"block.{i}."
    rand = np.random.default_rng(42)
    kernels = rand.normal(size=(st * sf, 1, kt, 2)).astype("f")
    weights = {
        prefix + "alpha": np.zeros(f, "f"),
        prefix + "inverse_beta": np.ones(f, "f"),
        prefix + "bias": np.zeros(1, "f"),
        prefix + "conv1.weight": np.zeros((1, 1, 3, 3), "f"),
        prefix + "shortcut.weight": np.ones((1, 1, 1, 1), "f"),
        prefix + "upsample.weight": kernels,
    }
    weights[prefix + "conv1.weight"][:, :, 1, 1] = 1
    g = DecoderGraph(weights)
    output = g.block("input", i, t, f)
    x = rand.normal(size=(2, 1, t, f)).astype("f")
    graph = h.make_graph(
        g.nodes,
        "test",
        [h.make_tensor_value_info("input", TensorProto.FLOAT, list(x.shape))],
        [h.make_tensor_value_info(output, TensorProto.FLOAT, [2, 1, t * st, f * sf])],
        list(g.init.values()),
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, {"input": x})
    expected = x.repeat(st, 2).repeat(sf, 3)
    padded = np.pad(x[:, 0], ((0, 0), (1, 1), (1, 1)))
    for a, b in np.ndindex(t * st, f * sf):
        row, ph = divmod(a + st // 2, st)
        col, pw = divmod(b + sf // 2, sf)
        values = padded[:, row : row + kt, col : col + 2] * kernels[ph * sf + pw, 0]
        expected[:, 0, a, b] += values.sum((1, 2))
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_pack_decoder_vk_layout_and_alignment():
    from pack_decoder_vk import ALIGN, pack_conv_weight, pack_linear_weight, pack_weights_dict, read_toc

    rng = np.random.default_rng(7)
    w = rng.normal(size=(16, 8, 3, 2)).astype(np.float32)
    packed = pack_conv_weight(w)
    assert packed.dtype == np.float16
    assert packed.shape == (3, 2, 2, 4, 4, 4)
    # Verify exact element correspondence: [OC, CI, kH, kW] -> [kH, kW, CI/4, 4_ci, OC/4, 4_oc]
    flat = packed.reshape(3, 2, 8, 4, 4)
    for kh in range(3):
        for kw in range(2):
            for ci in range(8):
                for oc in range(16):
                    assert flat[kh, kw, ci, oc // 4, oc % 4] == np.float16(w[oc, ci, kh, kw])

    lin = rng.normal(size=(16, 8)).astype(np.float32)
    lin_p = pack_linear_weight(lin)
    assert lin_p.shape == (8, 4, 4)

    # Synthetic miniature 68-tensor weight set to test full ACEDEC01 TOC + 256B alignment
    mini = {
        "bottleneck.act.alpha": np.ones(8, "f"),
        "bottleneck.act.inverse_beta": np.ones(8, "f"),
        "bottleneck.act2.alpha": np.ones(16, "f"),
        "bottleneck.act2.inverse_beta": np.ones(16, "f"),
        "bottleneck.conv1.bias": np.zeros(16, "f"),
        "bottleneck.conv2.bias": np.zeros(16, "f"),
        "bottleneck.shortcut.bias": np.zeros(16, "f"),
        "bottleneck.conv1.weight": np.zeros((16, 8), "f"),
        "bottleneck.conv2.weight": np.zeros((16, 16), "f"),
        "bottleneck.shortcut.weight": np.zeros((16, 8), "f"),
        "output.weight": np.zeros((2, 8, 7, 7), "f"),
        "output.bias": np.zeros(2, "f"),
    }
    for i in range(8):
        p = f"block.{i}"
        mini[f"{p}.alpha"] = np.ones(4, "f")
        mini[f"{p}.inverse_beta"] = np.ones(4, "f")
        mini[f"{p}.conv1.bias"] = np.zeros(8, "f")
        mini[f"{p}.bias"] = np.zeros(8, "f")
        mini[f"{p}.shortcut.weight"] = np.zeros((8, 8, 1, 1), "f")
        mini[f"{p}.conv1.weight"] = np.zeros((8, 8, 3, 3), "f")
        mini[f"{p}.upsample.weight"] = np.zeros((16, 8, 3, 2), "f")

    blob = pack_weights_dict(mini)
    toc = read_toc(blob)
    assert len(toc) == 68
    for name, (off, nbytes) in toc.items():
        assert off % ALIGN == 0, f"{name} offset {off} not {ALIGN}-byte aligned"
        assert off + nbytes <= len(blob)


def test_vk_decoder_two_tile_receptive_field():
    # block.3..7 each have st=1 with conv1(3x3, r=1) + upsample(3x2, r=1) => r=2 per block;
    # plus out_conv7x7 (r=3) => total exact time-axis receptive field = 5*2 + 3 = 13.
    full_t = 512
    tile_t = 272
    halo_t = 16
    exact_rf = 5 * 2 + 3
    assert halo_t >= exact_rf
    tiles = [(0, 0, 256, 0), (240, 16, 272, 256)]
    covered = np.zeros(full_t, dtype=np.int32)
    for start, keep_l, keep_r, dst_row0 in tiles:
        assert start + tile_t <= full_t
        if start > 0:
            assert keep_l >= exact_rf
        if start + tile_t < full_t:
            assert tile_t - keep_r >= exact_rf
        n = keep_r - keep_l
        covered[dst_row0 : dst_row0 + n] += 1
    assert np.all(covered == 1)

