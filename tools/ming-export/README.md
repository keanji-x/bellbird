# Ming 3.0 TTS 0.5B dense, B=1

Ming uses a single canonical **20-graph Full-NPU bundle** (`ming.dit`,
`ming.feedback`, `ming.wave0..5`, `ming.prefill0..5`, and block-wise W8A16
`ming.dec0..5` at `capacity=383`). The CPU runs only the cached 40-position
FP32 prompt prefix (avoiding the first-token residual outlier in FP16), stop
head, wave `fc1` / ISTFT, and an emergency sequential fallback only if a rare
chunk exceeds `capacity=383`. It supports one or more built-in Mandarin IP
voices (default `lingxiaorou`) and streams PCM per 40-frame AudioVAE window. It
does not advertise custom voices, batch synthesis or style control.

## Build the CPU package and canonical 20-graph Full-NPU bundle

`pack.py` is self-contained and builds the Ming 3.0 TTS 0.5B dense IP prompt
templates directly from `tokenizer.json` without an external upstream checkout.
Point it at the matching 0.5B weights directory (`config.json`,
`model.safetensors`, and `tokenizer.json`). Pass repeatable `--voice
id:display_name[:ip_name]` flags to pack multiple built-in IP voices and
optional `--seed <u64>` to set the default RNG seed. It exports the full BF16
vocabulary and converts the 24-layer LM to canonical `Q8_ROW` matrices.

```bash
set -euo pipefail
mkdir -p "$OUT/src"
PYTHONPATH=tools/qtts-packer python3 tools/ming-export/pack.py \
    "$WEIGHTS" "$OUT/ming.qtts" >"$OUT/package.fp"
python3 tools/ming-export/frame.py "$FLOW" "$OUT/src" >"$OUT/frame.fp"
python3 tools/ming-export/wave.py "$WAVE" "$OUT/src"
PYTHONPATH=tools/qtts-packer:tools/qnn-locdit-export python3 tools/ming-export/prefill.py \
    "$WEIGHTS" "$OUT/src"
PYTHONPATH=tools/qtts-packer:tools/qnn-locdit-export python3 tools/ming-export/decode.py \
    --weights "$WEIGHTS" \
    --out-dir "$OUT/src" \
    --fixture-dir "$FIXTURE" \
    --flow-onnx "$FLOW/guided.fixed.onnx" \
    --agg-onnx "$FLOW/agg.fixed.onnx" \
    --capacity 383
python3 tools/qnn-locdit-export/compile_htp_offline.py --arch v79 \
    --in-dir "$OUT/src" --out-dir "$OUT/bundle" --opt-mode 3 \
    --model-fp "$(cat "$OUT/package.fp")" \
    --subgraphs ming.dit ming.feedback ming.wave{0..5} ming.prefill{0..5} ming.dec{0..5}
PYTHONPATH=tools/qtts-packer:tools/qnn-locdit-export python3 tools/ming-export/decode.py \
    --verify-compiled-bundle "$OUT/bundle"
cargo build --release --target aarch64-linux-android -p voice-ming --example ming_read
```

The graph inputs to `frame.py` and `wave.py` remain pre-exported ONNX graphs
(`guided.fixed.onnx`, `agg.fixed.onnx`, and `block0..5.fixed.onnx`), while
`prefill.py` and `decode.py` export the six causal FP16 prefill graphs and six
block-wise W8A16 decode graphs directly from `model.safetensors`. If exporting
from pre-existing `dec0..5.fixed.onnx` via `--src-dec-dir`, also pass `--qtts
"$OUT/ming.qtts"` so calibration loads `model.model.norm.weight` matching
production RMSNorm conditioning. To compile `ming.dec0..5` directly from
pre-validated W8A16 QDQ graphs with built-in single-`EPContext` enforcement,
pass `--compile-arch v79 --compile-out-dir "$OUT/dec-bundle" --model-fp
"$(cat "$OUT/package.fp")" --compile-existing-qdq`.

For Hexagon **v85**, use `--arch v85` in the full bundle command above, or
`--compile-arch v85` for decode-only compilation. The offline compiler keeps
the attention probabilities in FP16 through Softmax and the GQA reshape
(decode slots 38–39). This avoids a corrupt probability × value product on
v85 with QAIRT 2.53 ([#325](https://github.com/keanji-x/bellbird/issues/325)).
The linear weights stay INT8. The compiler works on an in-memory copy, so
the same W8A16 QDQ files can still be compiled for other targets.

To update an existing v85 pack, rebuild `ming.dec0..5` and include each
`.ctx.onnx` wrapper and its external `.ctx_qnn.bin` file. Regenerate the
manifest and re-sign the pack. The original prefill and acoustic graphs
can be reused with the matching model fingerprint and SDK.

At runtime, `ming.dec0..5` execute with `low_balanced` (`PerfHint::Eco`) while
`ming.dit`, `ming.feedback`, `ming.prefill0..5`, and `ming.wave0..5` run at
`balanced`. Partial bundles fail closed. To package a signed `.bbpack` archive
for Android, use `scripts/build-apk.py --profile ming-npu-v79 --mode bbpack`.

With the standard audited ABI v3 QNN plugin and runtime libraries in PLUGIN_DIR,
and the verified compiled bundle in GRAPH_DIR, run on the phone with the
loader and DSP search paths set to the plugin directory. Use a new PCM file.

```sh
./ming_read "$PLUGIN_DIR" "$GRAPH_DIR" ming.qtts sample.pcm "$(printf '\345\260\217\347\261\263\346\211\213\346\234\272\346\255\243\345\234\250\346\234\227\350\257\273\350\277\231\346\256\265\346\226\260\346\226\207\345\255\227\343\200\202')" # "Xiaomi phone is reading this new text."
```

The example requests 24 kHz mono PCM16, verifies exclusive ownership and
pre-cancellation, reads to EOF, then parks and unloads the model. The native
output mode uses 44.1 kHz. For service builds enable kleidiai-backend. Android
auto-discovery requires the normal closed generation directory and staging
manifests. No APK profile is provided here. The phone's HAL must authorize the
backend. Loading fails on missing or mismatched graphs or CPU-only policy.

## Optional numerical checks

Use the separate two-graph bundle in a dedicated test directory only.
Compile ming.dit and ming.feedback with the same compiler options and
frame.fp. Run fixture.py SRC "$OUT/src" "$OUT/fixture" with a captured
directory containing decode/check.y, stop.onnx, policy24-book0.latent
and longnoise.bin. Copy condition, previous and noise into the test
directory beside the plugin/runtime files and the two-graph bundle/
subdirectory. The ming_frame example takes the frame fingerprint.
It checks cancellation and repeatability across reopens. Pull latent.bin
and feedback.bin into "$OUT/fixture" and run verify.py "$OUT/fixture".
Its 1% relative L2 criterion is specific to that fixture.

The ming_lm example uses ming.qtts plus check.x, check.pos and check.cache
from a CPU/HTP replay fixture. It writes a raw little-endian float array
with 896 LM values, 24 K/V rows of 256 values each, then the prompt
embeddings. The diagnostic examples require their own fixtures and never
participate in production synthesis.
