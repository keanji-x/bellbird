# Ming 3.0 TTS 0.5B — Apple Silicon CoreML ANE Exporter

Turnkey weight extraction, 4D FP16 CoreML ANE export, manifest generation, and cross-generation
compatibility gating matching `crates/voice-apple-coreml/src/ming/{bundle.rs,backend.rs}` 1:1.

## Files

| File | Dependencies | Role |
| :--- | :--- | :--- |
| `extract_weights.py` | `numpy` (deferred `ai_edge_litert`) | Extracts all 20 official `ming.*.tflite` subgraphs to `.npz` (`dec0..5`, `prefill0..5`, `dit`, `feedback`, `wave0..5`) and verifies `dec{i}`/`prefill{i}` weight parity. |
| `ane_layers.py` | `numpy` (deferred `torch`) | Enforces the 8 Apple ANE iron rules (4D `1x1 Conv2d`, FP16 I/O, negative-exp `sigmoid_fast`/`silu_fast`, `fix_dead_zero_rows`, banned-op & `<= 5500` ops MIL gate). |
| `export_ming_coreml.py` | `numpy`, `qtts-packer` (deferred `torch`/`coremltools`/`ai_edge_litert`) | Exports default MultiFunction 14-dir (`ming.lm0..5` with `decode` + `prefill`) or `--standalone-lm` 20-dir CoreML bundle with `INT8_ch` (default) or `FP16`, safe staging, backup-swap publishing, and `accel_bundle_manifest.json`. |
| `compat_gate.py` | stdlib + `qtts-packer` (optional macOS `coreml_audit`) | Static manifest/tree/budget validator (Linux & macOS) + optional two-round runtime `ANE >= 95%`, `GPU == 0%`, warm load `< 500 ms`, E5RT cache delta `<= 40` gate. |
| `tests/test_ming_coreml.py` | `pytest` + `numpy` + `qtts-packer` | Pure-Linux unit tests requiring zero `torch`, `coremltools`, or `ai_edge_litert`. |

## Usage

### 1. Export on macOS (from official LiteRT `.tflite` directory)

```bash
python3 tools/ming-export/coreml/export_ming_coreml.py \
  --from-litert-dir <ming_litert_dir> \
  --qtts <ming.qtts> \
  --out-dir <out>/accel_coreml_ming
```

Or extract weights once and export from `.npz`:

```bash
python3 tools/ming-export/coreml/extract_weights.py \
  --litert-dir <ming_litert_dir> \
  --out-dir <out>/ming_weights

python3 tools/ming-export/coreml/export_ming_coreml.py \
  --weights-dir <out>/ming_weights \
  --qtts <ming.qtts> \
  --out-dir <out>/accel_coreml_ming
```

Pass `--standalone-lm` to emit 20 standalone `.mlmodelc` directories instead of the default
weight-shared MultiFunction 14-dir layout. Pass `--quant fp16` to disable `INT8_ch` linear
symmetric per-channel weight quantization.

### 2. Validate with `compat_gate.py`

```bash
# Static check (Linux or macOS)
python3 tools/ming-export/coreml/compat_gate.py <out>/accel_coreml_ming --qtts <ming.qtts>

# Full two-round runtime check on macOS (M3 Pro / M4 Pro)
python3 tools/ming-export/coreml/compat_gate.py <out>/accel_coreml_ming \
  --qtts <ming.qtts> \
  --audit-bin <coreml_audit> \
  --cache-dir <e5bundlecache_dir> \
  --report <out>/compat_report.json
```

## Pure-Linux Tests

```bash
PYTHONPATH=tools/qtts-packer pytest -q tools/ming-export/coreml/tests/test_ming_coreml.py
```
