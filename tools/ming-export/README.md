# Ming 3.0 TTS 0.5B dense, B=1

The hybrid pipeline uses the shared CPU backend for prompt processing and
autoregressive decoding. It requires a compatible accelerator for three
linear Euler steps, feedback and six AudioVAE stages. It supports one or more
built-in Mandarin IP voices (default `lingxiaorou`) and streams PCM per 40-frame
AudioVAE window. It does not advertise custom voices, batch synthesis or style
control.

## Build the CPU package and accelerator bundle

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
python3 tools/qnn-locdit-export/compile_htp_offline.py --arch v79 \
    --in-dir "$OUT/src" --out-dir "$OUT/bundle" --opt-mode 3 \
    --model-fp "$(cat "$OUT/package.fp")" \
    --subgraphs ming.dit ming.feedback ming.wave{0..5}
cargo build --release --target aarch64-linux-android -p voice-models --example ming_read
```

The graph inputs to `frame.py` and `wave.py` remain pre-exported ONNX graphs
(`guided.fixed.onnx`, `agg.fixed.onnx`, and `block0..5.fixed.onnx`), while
`prefill.py` exports all six causal FP16 prefill graphs directly from
`model.safetensors`. To package a signed `.bbpack` archive for Android, use
`scripts/build-apk.py --profile ming-npu-v79 --mode bbpack`.

With the standard audited ABI v3 QNN plugin and runtime libraries in PLUGIN_DIR,
and the verified compiled bundle in GRAPH_DIR, run on the phone with the
loader and DSP search paths set to the plugin directory. Use a new PCM file.

```sh
./ming_read "$PLUGIN_DIR" "$GRAPH_DIR" ming.qtts sample.pcm '小米手机正在朗读这段新文字。'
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

## Optional accelerated prompt processing

The original eight-graph bundle stays supported. To include prompt graphs,
run the following after exporting the eight sources above. Use a separate
output directory and deploy the complete resulting manifest and its files.

```bash
PYTHONPATH=tools/qtts-packer:tools/qnn-locdit-export python tools/ming-export/prefill.py \
    "$WEIGHTS" "$OUT/src"
python tools/qnn-locdit-export/compile_htp_offline.py --arch v79 \
    --in-dir "$OUT/src" --out-dir "$OUT/with-prefill" --opt-mode 3 \
    --model-fp "$(cat "$OUT/package.fp")" \
    --subgraphs ming.dit ming.feedback ming.wave{0..5} ming.prefill{0..5}
```

Only the first 40 fixed prompt positions run once on the CPU and their KV
is cached for the lifetime of the resident model. This keeps the first
token's out-of-range residual away from the FP16 graphs. Each graph
accepts the actual prefix KV and processes up to 128 further positions.
Only valid KV rows are committed. The CPU processes any remaining tokens.
Partial bundles fail closed. The six additional contexts cost about 722 MB
on SM8750. Compare loaded-model latency separately from cold startup.
