# On-Device TTS Drop-Word & Playback Audit <a name="&#x7AEF;&#x4FA7;-tts-&#x541E;&#x5B57;&#x4E0E;&#x64AD;&#x653E;&#x5BA1;&#x8BA1;"></a>

Use Python 3.11+ and `uv`. Run the following local checks from the repository root.

```bash
cd tools/eval-bench
uv sync --locked
uv run pytest
uv run python -m eval_bench.runner tokenizer-diff
uv run python -m eval_bench.runner audit-wavs
```

- By default, reads `target/models/Qwen3-TTS-12Hz-1.7B-CustomVoice/{vocab.json,merges.txt}` and `target/models/qwen3_tts_1.7b_customvoice.qtts` under the repository root. Override with `tokenizer-diff --hf-dir DIR --qtts PATH`.
- On first recognition run, downloads the pinned model and vocabulary from the [SenseVoice ONNX repo](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17), verifies SHA-256, and caches them in `target/eval-models/sensevoice/`. When a valid cache already exists, everything runs locally. Audio and source text never leave the machine.
- `audit-wavs` defaults to the ten regression files and reference texts in [audit.py](eval_bench/audit.py); missing files fail. Integration tests skip only corresponding items when local historical WAVs or Qwen assets are absent. The recognizer never sees annotations. Supports 8/16/24/32-bit integer PCM WAV, multi-channel, and arbitrary sample rates.
- Outputs go to `target/eval-reports/`, overwriting reports of the same name. Check Markdown and JSON for `tokenizer_diff`, `wav_audit`, `logcat_audit`, and `ablation_report`. JSON retains per-item data.

## Extra Audio & Logs <a name="&#x989D;&#x5916;&#x97F3;&#x9891;&#x4E0E;&#x65E5;&#x5FD7;"></a>

Run inside this directory. Inputs can be a single file, multiple files, or a directory containing WAVs. Filenames may use the corpus ID or `<corpus_id>_125x.wav`, or you can supply sibling `.txt` references or an explicit JSON mapping. Missing reference text fails.

```bash
uv run python -m eval_bench.runner audit-wavs ../../target/m72_autumn_125x.wav
uv run python -m eval_bench.runner audit-wavs /path/to/wavs --manifest /path/to/refs.json --numbers zh
uv run python -m eval_bench.runner audit-logcat --file ../../target/eval-reports/playback.log
```

`refs.json` looks up by filename. A 1× file sharing the same `id`, `group`, and reference text serves as the baseline for duration and deletion deltas; `group` should distinguish model, voice, version, inference path, and sampling settings.

```json
{
  "base.wav": {"id":"a", "group":"qwen_m72", "rate":1, "text":"\u98ce\u5439\u8fc7\u8001\u5c4b\u3002"},
  "fast.wav": {"id":"a", "group":"qwen_m72", "rate":1.5, "text":"\u98ce\u5439\u8fc7\u8001\u5c4b\u3002"},
  "example.wav": "\u7a97\u5916\u7684\u94f6\u674f\u53f6\u53c8\u843d\u4e86\u4e00\u5c42"
}
```

`--numbers zh` converts Arabic numerals to Chinese by default, `arabic` converts the reverse direction, and `keep` preserves the original numeral system. Logs accept epoch or standard `threadtime` lines. If `AudioTrack` lines omit package names, provide a sibling `playback.pids.json` shaped like `{"123":"io.bellbird.tts"}`.

## Host Synthesis & Device Acceptance <a name="&#x672C;&#x673A;&#x5408;&#x6210;&#x4E0E;&#x8BBE;&#x5907;&#x9A8C;&#x6536;"></a>

```bash
uv run python -m eval_bench.runner ablation --target host --quick
```

Host mode defaults to building Release `voice-cli` in `.venv/host-check` with Cargo locked dependencies. Pass `--cli /path/to/voice-cli` to reuse a prebuilt binary. Requires both real model packs, including `target/models/voxcpm_1.5.qtts`. Scalar x86 inference can be very slow; `--timeout` sets per-process seconds (default 1800). Host mode evaluates simulated local timing only and never touches a device.

Only after connecting and authorizing the test phone, run `./scripts/eval-xiaomi15.sh --full` from the repository root (use `--quick` for a quick run). When prompted, manually trigger Bellbird and Legado playback in turn; the script only collects logs and never drives the app UI. When the device is already prepared, you can also invoke the commands below directly from this directory.

```bash
uv run python -m eval_bench.runner ablation --target adb --adb-cmd 'adb -s SERIAL' --full
uv run python -m eval_bench.runner audit-logcat --live-seconds 90 --adb-cmd 'adb -s SERIAL'
```

Exit code `0` means the tested scope passed, `1` means gate failure or execution error, and `2` means incomplete evidence or invalid arguments. Quick and host runs never issue a Release PASS. See the [five-layer design and runbook](../../docs/BENCHMARK_DESIGN.md).
