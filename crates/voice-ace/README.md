# voice-ace

Standalone ACE Music Flash runtime crate built on Bellbird's `EngineRuntime`, exclusive
NPU lease, `PluginAccelBackend`, and ABI v3 `CompiledSubgraph::run_guarded`. No vendor SDK
dependencies, no dependency on `voice-models`, and `crates/voice-contract/` is untouched.

## Modules

- `src/config.rs`: `AceConfig` deserialized from `bundle_manifest.json` (any Hexagon target
  bucket `v<arch>` from `crates/voice-hal/soc_registry.toml`, `capacity` in `8..=24576`,
  arbitrary `frames`, `prefill` `8|16`, dynamic `prompt_len`/`lyrics_len`/`dit_seq`).
  Exports `ctrl_width`, `pack_recurrent_seq_pos`, and `expected_condition_floats`.
- `src/lib.rs`: `Flash` (`LoadedModel`) adapter validating `audit.json` (including `pf_*`
  and `pf8_*` sibling shapes). `run_recurrent_slot` packs `(slot, pos)` per
  `plugins/voice-plugin-qnn/graph_plan.h` and checks tensor sizes and capacity.
- `src/music.rs`: `ExecMode::RecurrentStateful` Music LM only (`loop_depth` 1 or 2 with
  CPU FP32 orthogonal injection, dynamic `control_rows_direct`, inferred prefix length,
  sampling and deterministic replay).
- `src/main.rs`: Manifest-driven CLI (`text`, `music`, `replay`, `flow`, `decode`, `probe`,
  `song`) with optional NPU decoding or Vulkan hand-off (`latent.out`).

## Usage

```bash
# 1. Build a multi-SoC bundle (single graph: tools/ace-flash/npu/compile_htp.py)
python3 tools/ace-flash/npu/build_fast_bundle.py \
  <model.gguf> <ref_dir> <calib.json> <out_root> \
  --target <vNN> --capacity <cap> --frames <frames> --prefill <8|16>

# 2. Optional Vulkan 1.2 FP16/FP32-acc decoder (when decoder_backend == "vulkan")
#    Build: tools/ace-flash/npu/vk_decoder/build.sh
#    Pack:  tools/ace-flash/npu/pack_decoder_vk.py

# 3. Run via voice-ace CLI
voice-ace song --manifest <out_root>/bundle_manifest.json \
  --data-dir <ref_dir> --out-dir <run_out> \
  --depth 2 --dit-steps 15 --dit-cache 0
```

Flags: `--compiled-dir`, `--arch`, `--tokens`, `--seed`, `--replay-ids`.

## Tests

```bash
cargo test -p voice-ace
cargo clippy --workspace --all-targets -- -D warnings
```
