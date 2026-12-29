# ACE Music Flash — Apple Silicon 16-Slot CoreML Exporter

This directory provides the turnkey **16-slot hybrid CoreML ANE + pure-Rust CPU** export,
packing, manifest generation, and cross-generation compatibility gate toolchain matching
`crates/voice-apple-coreml/`.

## Layout

| File | Dependencies | Role |
| :--- | :--- | :--- |
| `pack_cpu_stages.py` | stdlib + `numpy` + `qtts-packer` | Packs the 8 CPU-hosted subgraphs (`write`, `front_cond`, `front_step`, `tail`, `prompt0/1`, `lyrics0/1`) into `cpu_stages.qtts`, strongly pinned to parent `ace_flash.qtts` `model_fp`. |
| `quant_rules.py` | stdlib + `numpy` | Enforces the 8 empirically verified Apple ANE iron rules, safe-envelope limits, MIL linter, and 16-slot quantization recipe table. |
| `manifest_gen.py` | stdlib | Generates `accel_bundle_manifest.json` (`coreml:ane`) and all 20 `<id>.audit.json` files matching `bundle.rs` / `config.rs` / `manifest.rs`. |
| `ane_layers.py` | deferred `torch` / `coremltools` | Clean 4D FP16 ANE PyTorch/CoreML builders (`dit{0,1,2}_{a,b}`, `music0..5`, `head`/`head_raw`, `dspark_draft`/`dspark_append`). |
| `export_vocoder_256_ab.py` | deferred `torch` / `coremltools` | Pure-FP16 two-shard 8GB-safe vocoder exporter (`vocoder_256_a.mlmodelc` + `vocoder_256_b.mlmodelc`, default `T=160, halo=16`, pure 4D with zero `depth_to_space` / 5D ops). |
| `export_16slot_bundle.py` | deferred `torch` / `coremltools` | One-click CLI exporting core ANE `.mlmodelc` models (+ lazy `head`, `dspark_markov.bin`, `cpu_stages.qtts`, manifest/audits). Supports `--reuse-coreml-dir` and `--vocoder-256-a/--vocoder-256-b`. |
| `compat_gate.py` | stdlib + `qtts-packer` (optional macOS `coreml_audit`) | Static 16-slot bundle validator (Linux/macOS) + optional runtime `ANE >= 95%` / warm-load / E5RT cache delta gate. |

## 16-Slot Hybrid Architecture

- **16 steady-state core ANE functions (`32` E5RT bundles)**:
  - `music0..5` (`LUT6_g32`, multi-fn `decode_1` / `verify_8` / `prefill_16`)
  - `dspark_draft` (`LUT6_g32`, 5L bidirectional block `n=8`)
  - `dspark_append` (`FP16`, multi-fn `n1` / `n4` / `n16`)
  - `head_raw` (`W8`, multi-fn `n1` / `n8`)
  - `dit0_a/b`, `dit1_a/b`, `dit2_a/b` (`INT8_ch`, 6 × 4L)
  - `vocoder_256_a` + `vocoder_256_b` (`FP16`, 8GB-safe two-shard ANE strip decoder, default `T=160, halo=16`, **17 steady-state functions / 34 E5RT bundles**); legacy monolithic `vocoder_256` (**16 / 32**) remains supported for backward compatibility.
- **Lazy fallback**: `head.mlmodelc` (`W8`), opened only if needed.
- **CPU-hosted (`cpu_stages.qtts`)**: `write`, `front_cond`, `front_step`, `tail` (`f16` weights + `f32` bias/norm/scale; `step_target_proj.bias` forbidden) and 24L `prompt` / `lyrics` encoders (`q4_0_g32` default, `q8_0_g32`, or `f16`).
- **Forbidden**: `vocoder_128.mlmodelc`, single-shard `dit{0,1,2}.mlmodelc`, and any `.mlmodelc` for the 8 CPU-hosted subgraphs.

## Usage

### 1. Pack Apple-slim `ace_flash.qtts` (saves ~345 MiB)

```bash
python3 tools/ace-flash/npu/pack_ace_qtts.py \
  <ace-music-v1-flash-q4_0.gguf> \
  <out>/ace_flash.qtts \
  --capacity 1152 --frames 256 \
  --dspark-markov <dspark_markov.bin> \
  --omit-vk-blob
```

### 2. Assemble a 16-slot CoreML bundle (fast reuse mode)

```bash
python3 tools/ace-flash/coreml/export_16slot_bundle.py \
  <ace-music-v1-flash-q4_0.gguf> \
  <out>/accel_coreml \
  --qtts <out>/ace_flash.qtts \
  --reuse-coreml-dir <existing_clean_bundle> \
  --text-quant q4_0_g32
```

### 3. Run the fresh export on macOS (requires `torch`, `coremltools`, `safetensors`, Xcode)

```bash
python3 tools/ace-flash/coreml/export_16slot_bundle.py \
  <ace-music-v1-flash-q4_0.gguf> \
  <out>/accel_coreml \
  --qtts <out>/ace_flash.qtts \
  --drafter <drafter_model.safetensors> \
  --dspark-markov <dspark_markov.bin> \
  --vocoder-256 <vocoder_256.mlmodelc> \
  --text-quant q4_0_g32
```

### 4. Validate with `compat_gate.py`

```bash
# Static check (Linux or macOS)
python3 tools/ace-flash/coreml/compat_gate.py <out>/accel_coreml

# Full runtime check on macOS
python3 tools/ace-flash/coreml/compat_gate.py <out>/accel_coreml \
  --audit-bin <coreml_audit> \
  --e5rt-cache-dir <app_e5rt_cache_dir> \
  --report-out <out>/compat_report.json
```

## Tests

```bash
pytest -q tools/ace-flash/coreml/tests tools/ace-flash/npu/tests
```
