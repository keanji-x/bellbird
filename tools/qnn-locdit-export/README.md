# VoxCPM2 QNN HTP Export & Multi-SoC Offline Compilation

This directory contains the reproducible offline toolchain for exporting and compiling
`VoxCPM2` static subgraphs for Qualcomm Hexagon HTP buckets (`v69` / `v73` / `v75` / `v79` / `v81`).

## Architecture-Bucket Policy (Zero Per-Phone Hacks)

Do **not** maintain per-phone model folders. Compile once per Hexagon architecture bucket
(aligned with `HexagonCapabilities` in `crates/voice-hal/src/topology.rs`):

| Bucket | Example SoCs | Native W4A16 | Recommended Offload |
| :--- | :--- | :---: | :--- |
| `v73` / `v75` / `v79` / `v81` | Snapdragon 8 Gen 2 / 8 Gen 3 / 8 Elite / 8 Elite Gen 5 | Yes | Full-NPU: `base_lm.{p0,p1}` + `res_lm` (1x weight-shared `m=1`/`m=16`) + `locdit.b1` + `locenc.b1` |
| `v69` | Snapdragon 8+ Gen 1 | No | Hybrid W8A16: `locdit.b1` + `locenc.b1` only (CPU fallback for LM) |
| Non-Qualcomm / older ARM64 | Dimensity / Exynos / older Snapdragon | — | Built-in pure CPU KleidiAI (`i8mm` / `SME2`) — zero vendor NPU SDK required |

## Reproducible 3-Step Pipeline (Linux x86_64)

1. **Export quantized ONNX graphs** (producer-first calibration workflow: all three exporters default to `--out-dir ./out/htp-onnx`; run `export_real_locdit.py` first to generate `./out/htp-onnx/_calib_v2_cache.npz`, which `export_real_locenc.py` and cold `export_real_lm.py` consume — or pass `--calib-npz <path>` explicitly when running `export_real_lm.py` without `_lm_calib_cache.npz`; once `_lm_calib_cache.npz` exists, `export_real_lm.py` uses pure NumPy streaming export):
   ```bash
   python3 tools/qnn-locdit-export/export_real_locdit.py --out-dir ./out/htp-onnx ...
   python3 tools/qnn-locdit-export/export_real_locenc.py --out-dir ./out/htp-onnx ...
   python3 tools/qnn-locdit-export/export_real_lm.py --seq-len 1 --out-dir ./out/htp-onnx ...
   python3 tools/qnn-locdit-export/export_real_lm.py --seq-len 16 --out-dir ./out/htp-onnx ...
   ```
2. **Offline compile with pinned QNN SDK (`onnxruntime-qnn==2.4.0` / QNN `2.48.x`) and model fingerprint binding**:
   ```bash
   python3 tools/qnn-locdit-export/compile_htp_offline.py \
     --arch v79 \
     --in-dir /path/to/exported-onnx \
     --out-dir /path/to/v79-ctx \
     --model-fp <32-hex-qtts-model-fingerprint>
   ```
   Use `--dry-run` to inspect the resolved compilation plan without QNN installed.
   To migrate an already-compiled legacy `assets/htp/` directory for ABI v3 without recompiling, run:
   ```bash
   python3 tools/qnn-locdit-export/compile_htp_offline.py \
     --arch v79 \
     --in-dir /path/to/exported-onnx \
     --out-dir /path/to/existing-v79-ctx \
     --model-fp <32-hex-qtts-model-fingerprint> \
     --emit-bundle-manifest-only
   ```
3. **Stage compiled `.ctx.onnx`, `.ctx_qnn.bin`, and `accel_bundle_manifest.json`** into
   `assets/accel/qnn/` (legacy `assets/htp/` is still accepted by `HtpAssetStaging.kt` when
   `accel_bundle_manifest.json` is present) alongside `libvoice_plugin_qnn.so` (ABI v3) and
   `QNN 2.48.0` arm64-v8a runtime libraries.

## Hard-Won Invariants (Do Not Break)

- **Pin `onnxruntime-qnn==2.4.0` (QNN `2.48.x`) for `m=16` LM graphs**:
  `onnxruntime-qnn==2.9.0` (QNN `2.53.0`) causes silent numerical drift/NaN on `v79` `m=16`
  LM graphs. `compile_htp_offline.py` actively blocks `2.53.*` unless `--allow-untested-qnn`
  is explicitly passed.
- **Keep `ir_version = 10` on `.ctx.onnx` shells**:
  Host ORT `1.32+` emits `ir_version = 14` wrappers which Android ORT `1.29.0` rejects.
  `compile_htp_offline.py` downgrades only the tiny wrapper shells automatically.
- **Weight sharing requires x86_64 offline compilation**:
  Android ORT QNN EP forbids on-device weight sharing; compiling `(m=1, m=16)` offline yields
  exact `1.00x` shared `.ctx_qnn.bin` payloads (~1.07 GiB instead of 2.17 GiB).

## Experimental QAIRT 2.53 upgrade

See [the v79 investigation](QNN_253.md) for the PF16 residual layout experiment,
synthetic reproduction and on-device timing data. Release builds retain the SDK guard.
