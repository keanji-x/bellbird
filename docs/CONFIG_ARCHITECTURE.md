# Bellbird Configuration Architecture

Bellbird separates configuration into **three orthogonal layers** so hardware facts, APK packaging, and runtime offload decisions never duplicate or contradict each other.

```text
Layer 1: Hardware Truth          Layer 2: Build & Staging            Layer 3: Runtime Resolution
─────────────────────────        ────────────────────────────        ───────────────────────────────
crates/voice-hal/                build/profiles/*.toml               crates/voice-runtime/src/
  soc_registry.toml                (_base -> _voxcpm2_qnn_full       ModelLoadConfig {
  - [[hexagon_arch]]                 -> voxcpm2-npu-v{69,75,79,81,85}) vocoder_precision,
  - [[soc]]                        scripts/build-apk.py                accel: AccelOffloadConfig {
                                   -> accel_bundle_manifest.json         policy: AccelPolicy,
                                   -> Android .accel_staged_manifest     plugin_dir, graph_dir,
                                                                         initial_perf_hint,
                                                                       }
                                                                     }
                                                                     -> ExecutionProfile
                                                                        (CpuOnly | HybridAccel | FullAccel)
```

---

## 1. Layer 1 — Hardware Truth (`crates/voice-hal/soc_registry.toml`)

**Single Source of Truth** for SoC identity, Hexagon ISA tier, `native_w4a16` capability, and `target_tag`:

- **Rust HAL** (`crates/voice-hal/build.rs`): code-generates `soc_registry_gen.rs` for runtime `DeviceProfile` classification and fail-closed `AccelAuthPolicy` (`Authoritative` / `AllowSelfProbe` / `Denied`).
- **C++ / Kotlin / Dart Generated SoC Tables**: `scripts/gen_soc_arches_header.py --check` keeps all 3 targets in lockstep from `soc_registry.toml`: `crates/voice-hal/include/voice_soc_arches.h` (C++), `SocGuideSpecsGen.kt` (Android Kotlin), and `soc_arches_gen.dart` (Flutter Dart).
- **Offline HTP Compiler** (`tools/qnn-locdit-export/compile_htp_offline.py`): resolves QNN `soc_model` and `native_w4a16` guards.
- **APK Builder** (`scripts/build-apk.py`): requires a registered `accel.hexagon_arch` for `backend = "qnn"`, auto-derives `target_tag` (e.g. `qnn:v79`) and validates that `required_runtime_libs` includes all 5 baseline arch-matched QNN libraries (`libonnxruntime.so`, `libQnnHtp.so`, `libQnnHtpV<N>Skel.so`, `libQnnHtpV<N>Stub.so`, `libQnnSystem.so`, allowing extra libs while rejecting empty lists or mismatched generations), and fails fast if `slim_npu = true` is paired with `native_w4a16 = false` or missing any of the **5** Full-NPU subgraphs (`base_lm.p0`, `base_lm.p1`, `res_lm`, `locdit.b1`, `locenc.b1`, all stripped from CPU weights by `prune_npu_slim.py`).

---

## 2. Layer 2 — Composable Build Profiles & Bundle Manifest

### Composable TOML Profiles (`build/profiles/`)

- Internal shared templates start with `_` and are hidden from `--list-profiles` (and rejected if passed to `--profile`):
  - `_base.toml` *(model-agnostic & backend-agnostic base)*: `schema_version = 1`, `[native]` (`kleidiai-backend`, API 31), `[signing]`, `[audit]` (`16 KB` alignment + forbidden `QUERY_ALL_PACKAGES`; main app allows `INTERNET` strictly for model catalog/download with 100% offline inference, while custom TOMLs may opt-in to forbidding `INTERNET` and `--mode bbpack` emits signed pure-data `.bbpack` archives). Inherit from `_base` for CPU-only shells, non-QNN backends, non-`native_w4a16` hybrid targets (e.g. `v69`), or Hybrid `B=4` profiles (`slim_npu = false`).
  - `_voxcpm2_qnn_full.toml` *(VoxCPM2 2.0B Full-NPU QNN template)*: `extends = "_base"`, shared 5-subgraph Full-NPU VoxCPM2 (`base_lm.p0`, `base_lm.p1`, `res_lm`, `locdit.b1`, `locenc.b1`) + `slim_npu = true` + `quantize_embed_q8 = true` + QNN ORT settings. Inherit from `_voxcpm2_qnn_full` only for `native_w4a16 = true` Qualcomm Hexagon Full-NPU buckets (`v73`/`v75`/`v79`/`v81`/`v85`).
  - `_ming_qnn.toml` *(Ming 3.0 QNN template)*: `extends = "_base"`, shared Ming 3.0 QNN configuration inherited by `ming-npu-v79`.
  - `_ace_qnn.toml` *(ACE Music Flash QNN template)*: `extends = "_base"`, shared ACE varlen HTP configuration inherited by `ace-npu-v79`.
- Selectable profiles: `shell`, `voxcpm2-core-qcom`, `voxcpm2-core-litert`, `voxcpm2-litert-hybrid`, `voxcpm2-npu-v69`, `voxcpm2-npu-v75`, `voxcpm2-npu-v79`, `voxcpm2-npu-v81`, `voxcpm2-npu-v85`, `ming-npu-v79`, `ming-litert-npu`, and `ace-npu-v79`. Profiles inherit via `extends` and declare only their delta (`hexagon_arch`, `graph_dirs`, `runtime_libs_dir`, or LiteRT backend config).
- Path & security guards in `scripts/build-apk.py`: `--config <path>` resolves relative to `Path.cwd()`; `extends` accepts only a single `[A-Za-z0-9_-]+` stem inside `build/profiles/` (no `/`, `\`, `..`); lexical symlink checks walk from `REPO_ROOT` through `build/` and `build/profiles/` before `.resolve()`; enforces cycle detection and `depth <= 4`, and always retains `DEFAULT_FORBID_PERMISSIONS`.
- Optional machine-local overrides live in gitignored `build/local.toml` (`CLI > local.toml by_profile > local.toml global > profile TOML`).

### Staged Runtime Contract (`accel_bundle_manifest.json`)

- Emitted by `compile_htp_offline.py` and verified by Android `HtpAssetStaging.kt` before publishing an immutable generation directory (`cache_dir/accel/<backend>/gen_<16hex>/`).
- Declares `subgraphs` alongside per-file SHA-256 digests and compatibility metadata (`runtime_abi`, `target_tag`, `model_fp`).
- At runtime, `read_bundle_manifest_subgraphs(backend_cache_dir)` reads only the active backend's isolated `backend_cache_dir` (never the outer CPU `repack_dir`), bounding reads to `<= 64 KiB`. If a valid manifest is present and omits required `locdit.b1`, that candidate plugin is skipped before calling `open`; if absent, resolution falls back to local `<sg>.ctx.onnx` / `<sg>.onnx` probes. Opening `locdit.b4` / `locenc.b4` also requires plugin capability `AccelInfo.max_batch >= 4`.

---

## 3. Layer 3 — Typed Runtime Offload (`AccelPolicy` & `ExecutionProfile`)

All runtime pipelines accept typed `ModelLoadConfig { vocoder_precision, accel: AccelOffloadConfig }` (with `HtpOffloadConfig` retained as a type alias) as the primary control path. A small set of narrow diagnostic/override environment variables remains in model crates and runtime diagnostics (never part of the public C-ABI): e.g. `ACE_DECODER_BACKEND`, `ACE_PERF_HINT`, `ACE_FLOW_PERF_HINT`, `ACE_DEC_PERF_HINT` (`voice-ace`), `VOICE_VOX_HTP_VOC_THREADS` (`voice-voxcpm`), `VOICE_MING_CPU_LM`, `VOICE_MING_STEADY_WAVE`, `VOICE_MING_DECODE_PERF` (`voice-ming`), and `VOICE_PROFILE` (`voice-runtime`):

| `AccelPolicy` | CLI `--accel-policy` | Runtime Resolution Behavior |
| :--- | :--- | :--- |
| `Auto` *(default)* | `auto` | Manifest/bundle-driven best effort: **FullAccel** (`base_lm.p0/p1 + res_lm + locdit.b1 + locenc.b1`, when `is_v2 && native_w4a16`) → **Hybrid B4** (`locdit.b4 + locenc.b4`, when `locdit.b4` in bundle) → **Hybrid B1** (`locdit.b1 + optional locenc.b1`) → **CpuOnly**. If FullAccel LM open fails, falls back cleanly to Hybrid (B4 if present, else B1). |
| `CpuOnly` | `cpu` / `cpu-only` | Never touches plugins or staged manifests; immediately returns `ExecutionProfile::CpuOnly`. |
| `Hybrid { prefer_batch4, offload_encoder }` | `hybrid` / `hybrid-b1` / `hybrid-b4` | Never loads LM shards; opens `locdit.b1`, optional `locdit.b4`, optional `locenc.b1`, and optional `locenc.b4` (only when both `locdit.b4` and `locenc.b1` opened). |
| `FullAccel` | `full` / `full-accel` | Attempts Full-Accel (`base_lm.p0/p1 + res_lm + locdit.b1 + locenc.b1`, never opening `b4`); falls back to Hybrid B1 / CpuOnly if unavailable. |

### Unified `voice-cli` Accelerator Flags & Per-Subcommand Defaults

`synth`, `stream-sim`, `bench-stage`, `bench-vox2-batch`, and `render-demo` share one parser (`parse_accel_offload_config`):

- Preferred flags: `--plugin-dir <dir>`, `--graph-dir <dir>`, `--accel-policy auto|cpu|hybrid|hybrid-b4|full`, `--accel-perf burst|sustained|balanced|eco`.
- Backward-compatible legacy shims (`--htp-perf`, `--no-htp-lm`, `--htp-lm`, `--no-locenc-htp`) remain accepted, but contradictory combinations (e.g. mixing `--accel-policy` with `--no-htp-lm`, `--accel-perf` with `--htp-perf`, or `bench-vox2-batch --batch-size > 1` with `--accel-policy full` / `--htp-lm`) fail fast with an explicit error before loading any model.

| `voice-cli` Subcommand | Default `AccelPolicy` | Default `PerfHint` | Notes |
| :--- | :--- | :--- | :--- |
| `synth` | `Auto` | `Sustained` | Full unified flags supported. |
| `stream-sim` | `Auto` | `Balanced` | Exercises production 6-API streaming pipeline. |
| `bench-vox2-batch` | `Hybrid { prefer_batch4: batch_size > 1, offload_encoder: true }` *(default `--batch-size 4` → `hybrid-b4`; `--batch-size 1` → `hybrid-b1`)* | `Sustained` | Rejects `--batch-size > 1` + `--accel-policy full`/`--htp-lm`. Under `--accel-policy auto`, if `FullAccel` activates, runs `effective_batch=1` and reports both `requested_batch` and `effective_batch` plus actual `htp_lm`. |
| `bench-stage --stage locdit` | `Hybrid { prefer_batch4: false, offload_encoder: false }` | `Sustained` | Only `bench-stage` stage supporting accelerator offload. |
| `bench-stage` *(all other stages: `frontend`, `qwen-ar`, `vox-ar`, `code2wav`, `audiovae`, `resample`, `sonic`)* | `CpuOnly` | `Sustained` | Fixed CPU-only stages; explicitly reject `--plugin-dir`, `--graph-dir`, `--accel-perf`/`--htp-perf`, legacy HTP flags, and any `--accel-policy` other than `cpu`. |
| `render-demo` | `FullAccel` when `--plugin-dir` is passed, else `CpuOnly` | `Sustained` | Explicit `--accel-policy` (including `cpu` with `--plugin-dir`), `--graph-dir`, and `--accel-perf` always override defaults. |

---

## 4. 10-Line Recipes

### Recipe A — Add a New Qualcomm SoC / Hexagon Arch Bucket

1. Add `[[soc]]` (and `[[hexagon_arch]]` if a new ISA generation) to `crates/voice-hal/soc_registry.toml`.
2. Sync C++ header: `python3 scripts/gen_soc_arches_header.py --write` (CI enforces `--check`).
3. Create `build/profiles/voxcpm2-npu-vXX.toml` (~15 lines):
   ```toml
   extends = "_voxcpm2_qnn_full"   # or "_base" for non-W4A16 hybrid targets
   [profile]
   id = "voxcpm2-npu-vXX"
   name = "VoxCPM2 2.0B Full-NPU (Hexagon vXX)"
   version_suffix = "voxcpm2-fullnpu-vXX"
   artifact_stem = "VoxCPM2-FullNPU-vXX"
   [accel]
   hexagon_arch = "vXX"
   graph_dirs = ["target/htp/vXX"]
   runtime_libs_dir = "target/qnn-runtime/vXX"
   ```
4. `target_tag` and `required_runtime_libs` derive automatically from `soc_registry.toml`. Verify with `python3 scripts/build-apk.py --profile voxcpm2-npu-vXX --doctor`.

### Recipe B — Add a New NPU Backend Plugin (e.g. LiteRT / Vulkan / CoreML)

1. Implement the frozen 6-symbol `voice_accel_v3` C-ABI (`crates/voice-hal/include/voice_accel_plugin.h`) as `libvoice_plugin_<backend>.so`.
2. Register `<backend>` in `DEFAULT_PLUGIN_BACKENDS` (`crates/voice-hal/src/abi/plugin_abi.rs`) and authorize target SoCs in `soc_registry.toml` (or `AllowSelfProbe`).
3. Backend-specific graph staging & manifest emission live in `scripts/build_apk/` (QNN `.ctx.onnx` / `.onnx` artifacts via `compile_htp_offline.py`; **LiteRT `.tflite` staging and manifest emission are implemented** via `find_litert_subgraph_artifacts` and `emit_litert_bundle_manifest` in `scripts/build_apk/doctor.py`). New backends add a matching staging branch that packages their native graph format and writes `accel_bundle_manifest.json`.
4. Add a build profile with `extends = "_base"` and `[accel] backend = "<backend>"`, `target_tag = "<backend>:<subtag>"`, `subgraphs = [...]`, `required_runtime_libs = [...]`.
5. Once `accel_bundle_manifest.json` declares the backend's `subgraphs`, `AccelPolicy::Auto` discovers and selects the active profile with zero changes to `voice-service` or `voice-contract`.

### Recipe C — Add a New Model Variant (Hybrid `B=4` Today, Full-NPU `B=4` / 2-Step MeanFlow)

- **Current Hybrid `B=4` (CPU `Batch=4` LM + NPU `locdit.b4`/`locenc.b4`)**:
  1. Export and compile `voxcpm2.locdit.b1`, `voxcpm2.locdit.b4`, `voxcpm2.locenc.b1`, and `voxcpm2.locenc.b4` and list them in `accel_bundle_manifest.json` (ensure the plugin reports `max_batch >= 4`).
  2. Add a profile with `extends = "_base"` (NOT `_voxcpm2_qnn_full`), setting **`slim_npu = false`** so full CPU LM weights remain in the `.qtts` package, `[accel] backend = "qnn"`, `hexagon_arch = "vXX"`, and `subgraphs = ["voxcpm2.locdit.b1", "voxcpm2.locdit.b4", "voxcpm2.locenc.b1", "voxcpm2.locenc.b4"]`.
  3. `AccelPolicy::Auto` reads `accel_bundle_manifest.json` inside `backend_cache_dir`, detects `b4` without LM shards, and binds Hybrid `B=4` automatically (or force via `--accel-policy hybrid-b4`).
- **2-Step MeanFlow (`dit_mean_mode = true`)**:
  1. Pack the distilled `.qtts` (`dit_mean_mode = true`) and matching 5 Full-NPU subgraphs, then add a profile inheriting from `_voxcpm2_qnn_full` overriding `[model]` and `graph_dirs`.
- **Full-NPU `B=4` (implemented in runtime)**:
  - `crates/voice-voxcpm/src/accel/plugin/bundle.rs` supports Full-NPU `B=4` when the plugin reports `max_batch >= 4`, `PluginLmBackbone::batch4_ready` holds, and the `.b4` bundle subgraphs are present (`voxcpm2.base_lm.p0.b4`, `voxcpm2.base_lm.p1.b4`, `voxcpm2.res_lm.b4`, `locdit.b4`, `locenc.b4`), pairing batched LM decoding (`BatchDecodeCtx`) with `.b4.ctx.onnx` graphs. When `.b4` shards are absent, Full-NPU runs `B=1`.
- Validate any new variant with `cargo test --workspace` and `pytest scripts/tests/test_build_apk.py`.
