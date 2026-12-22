# `tools/` — Offline Export, Packaging & Device Tooling

This directory holds host-side export pipelines, container packers, shared Python helpers, and standalone device/evaluation tools. Top-level directory names are kept stable for existing CLI invocations and `build/profiles/`.

## Export Pipelines

| Directory | Purpose |
| :--- | :--- |
| [`qnn-locdit-export/`](qnn-locdit-export/) | **VoxCPM2** ONNX/QDQ export **and** the shared Qualcomm Hexagon HTP offline compiler (`compile_htp_offline.py`, `htp_manifest.py`, `htp_runner.py`, `htp_ops.py`, `qnn_targets.py`). |
| [`ming-export/`](ming-export/) | **Ming 3.0 TTS 0.5B** ONNX/QDQ export (backbone, AudioVAE, prefill, decode). |
| [`litert-export/`](litert-export/) | **LiteRT (`.tflite`)** conversion pipeline for Ming 3.0 (`export_ming_litert.py`, builtin-only TFLite v3 verification, ABI v3 bundle manifest). |
| [`ace-flash/npu/`](ace-flash/npu/) | **ACE Music Flash** varlen HTP export, DSpark draft export, `.qtts` packer, bundle builder, unit tests (`tests/`), and the standalone Vulkan 1.2 decoder (`vk_decoder/`). |

## Packaging & Shared Libraries

| Directory | Purpose |
| :--- | :--- |
| [`qtts-packer/`](qtts-packer/) | Canonical `QTTS0001` container format, zero-copy header parser (`qtts_packer/header.py`), quantizers, and `.qtts` packer CLI. |
| [`bellbird_tools/`](bellbird_tools/) | Stdlib-only shared helpers (`qtts_header.py`, `soc_registry.py`, `fs_safe.py`) reused by `scripts/` and export tools without importing `numpy`. |

## Device & Evaluation Tooling

| Directory | Purpose |
| :--- | :--- |
| [`detect-app/`](detect-app/) | Zero-permission `Bellbird-Detect.apk` hardware profiler (`tools/detect-app/build.sh`, Rust native probe). |
| [`eval-bench/`](eval-bench/) | Offline speech quality, SenseVoice blind intelligibility, and tokenizer diff evaluation scripts. |
| [`resident/`](resident/) | On-device resident/soak benchmarking helpers. |

## Quick Test Commands

```bash
# Shared packer & QNN HTP compiler tests
PYTHONPATH=tools/qtts-packer pytest -q \
  tools/qtts-packer/tests \
  tools/qnn-locdit-export/test_compile_htp_offline.py \
  tools/qnn-locdit-export/test_model_recipe.py \
  tools/qnn-locdit-export/test_lm_prefill.py \
  tools/qnn-locdit-export/test_export_common.py

# ACE Music Flash pure-host tests (test_cache/dspark/tower/varlen_pack also require gguf + onnx)
PYTHONPATH=tools/qtts-packer pytest -q \
  tools/ace-flash/npu/tests/test_pack_ace_qtts.py \
  tools/ace-flash/npu/tests/test_vk_decoder.py

# Script & docs link checks
PYTHONPATH=tools/qtts-packer pytest -q scripts/tests
```
