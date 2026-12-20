import numpy as np
import pytest
from qtts_packer.format import QuantDType
from qtts_packer.packer import encode_tensor_payload


def test_row_q8_canonical_layout():
    x = np.array([[127, -2, 0], [0, 0, 0], [2, -254, -4]], dtype=np.float32)
    payload = encode_tensor_payload(x, QuantDType.Q8_ROW, 0)
    np.testing.assert_array_equal(
        np.frombuffer(payload, "<f4", 3), np.array([1, 1e-9, 2], "<f4")
    )
    assert list(np.frombuffer(payload, "i1", offset=12)) == [
        127,
        -2,
        0,
        0,
        0,
        0,
        1,
        -127,
        -2,
    ]
    with pytest.raises(ValueError):
        encode_tensor_payload(x, QuantDType.Q8_ROW, 32)
    x[1, 0] = np.nan
    with pytest.raises(ValueError):
        encode_tensor_payload(x, QuantDType.Q8_ROW, 0)


def test_row_q8_k_limit():
    ok = np.zeros((1, 131071), dtype=np.float32)
    payload = encode_tensor_payload(ok, QuantDType.Q8_ROW, 0)
    assert len(payload) == 4 + 131071
    too_wide = np.zeros((1, 131072), dtype=np.float32)
    with pytest.raises(ValueError):
        encode_tensor_payload(too_wide, QuantDType.Q8_ROW, 0)
