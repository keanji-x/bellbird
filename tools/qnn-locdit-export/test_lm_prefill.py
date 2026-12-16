import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_real_lm as lm


@pytest.mark.parametrize("fault", [None, "hidden", "kv", "decode", "nan", "missing", "short"])
def test_prefill_vs_decode(monkeypatch, tmp_path, fault):
    calls = []

    class Session:
        def __init__(self, path, **kwargs):
            self.name = Path(path).name
            self.prefill = ".pf16." in self.name
            if fault == "missing" and self.prefill:
                raise FileNotFoundError(path)

        def run(self, names, feed):
            calls.append(self.name)
            x = feed["x_in"].copy()
            size = 16 if self.prefill else 1
            assert x.shape[1] == size
            pos = int(x[0, 0, 0]) - 1
            mask = feed["attn_mask"][0, 0]
            assert np.array_equal(mask[:, 64:] == 0, np.tri(size, dtype=bool))
            assert np.all(mask[:, :pos] == 0) and np.all(mask[:, pos:64] < 0)
            assert ("cos_t" in feed) == ("res_lm" not in self.name)
            assert np.all(feed["k_in_0"][:, :, :pos] == 1)
            kv = [np.ones((1, 2, size, 128), np.float32)
                  for key in feed if key.startswith(("k_in_", "v_in_"))]
            if self.prefill:
                if fault == "hidden":
                    x[:, 7] *= 2
                if fault == "kv":
                    kv[-1][:, 1, 5] = 0
                if fault == "nan":
                    kv[-1][0, 0, 0, 0] = np.nan
            elif pos == 16 and fault == "decode" and any(".pf16." in c for c in calls):
                x *= 2
            return [x, *kv]

    monkeypatch.setattr(ort, "InferenceSession", Session)
    steps = []
    for i in range(16 if fault == "short" else 17):
        x = np.full((1, 1, 4), i + 1, np.float32)
        steps.append(dict(pos=i, base_x_in=x, res_x_in=x))
    rope = np.ones((1, 1, 64, 128), np.float32)
    if fault:
        with pytest.raises(FileNotFoundError if fault == "missing" else ValueError):
            lm.verify_prefill(tmp_path, steps, rope, rope, 64, 16)
    else:
        lm.verify_prefill(tmp_path, steps, rope, rope, 64, 16)
        for shard in ("base_lm.p0", "base_lm.p1", "res_lm"):
            assert calls.count(f"voxcpm2.{shard}.onnx") == 18
            assert calls.count(f"voxcpm2.{shard}.pf16.onnx") == 1
