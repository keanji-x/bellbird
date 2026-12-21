# `tools/litert-export/`

Pure-Python ONNX → LiteRT (`.tflite`) converter and parity verifier for Bellbird's experimental LiteRT ABI v3 backend (`plugins/voice-plugin-litert/`).

## Features

- **Zero TensorFlow dependency**: uses `onnx`, `numpy`, `flatbuffers`, and `ai_edge_litert`'s FlatBuffer schema (`schema_py_generated`).
- **100% standard TFLite v3 builtin operators**: fails closed on any `CUSTOM`, `FLEX`, or unknown opcode so MediaTek NeuroPilot, Google Tensor, ML Drift GPU, and XNNPACK CPU can delegate cleanly.
- **QDQ elimination & static constant folding**: strips `QuantizeLinear`/`DequantizeLinear`, `Identity`, `Cast(to=FLOAT)`, `Constant`, `Shape`, `ConstantOfShape`, and constant `Einsum`/`Gather`/`Slice` subgraphs.
- **Linear fusion & weight compression**: lowers constant-RHS `MatMul` + `Add` bias into `FULLY_CONNECTED`, and supports `--weight-dtype fp32|fp16|int8` (default `fp16`, ~2× smaller with >50 dB SNR).
- **Exact ABI v3 manifest generation**: writes `accel_bundle_manifest.json` (`schema_version = 1`, `runtime_abi = 3`, `backend_id = "litert"`, per-file SHA-256).

## Usage

```bash
python3 tools/litert-export/export_ming_litert.py \
  --core-src-dir /path/to/ming/src \
  --prefill-src-dir /path/to/prefill3/src \
  --decode-src-dir /path/to/decode/src \
  --qtts /path/to/ming.qtts \
  --out-dir /path/to/ming-litert-bundle \
  --target-tag litert:npu \
  --weight-dtype fp16
```

## Subgraph Signatures (Ming 3.0 TTS 0.5B)

| Subgraph | Inputs (`float32`) | Outputs (`float32`) |
| :--- | :--- | :--- |
| `ming.dit` | `latent [1,1,64]`, `time [1]`, `condition [1,1,896]`, `previous [1,1,64]`, `guidance [1]` | `velocity [1,1,64]` |
| `ming.feedback` | `latent [1,1,64]` | `embedding [1,1,896]` |
| `ming.wave0..4` | `input [160,896]` | `output [160,896]` |
| `ming.wave5` | `input [160,896]` | `output [160,3530]` |
| `ming.prefill0..5` | `input [128,896]`, `past [1,16,40,64]` | `hidden [128,896]`, `kv [1,16,128,64]` |
| `ming.dec0..5` | `x [1,896]`, `past [1,16,383,64]`, `cos [1,64]`, `sin [1,64]`, `mask [1,1,1,384]` | `hidden [1,896]`, `kv [1,16,1,64]` |

## Tests

```bash
pytest -q tools/litert-export/test_export_ming_litert.py
```
