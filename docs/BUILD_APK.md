# Building a Bellbird Android APK (Config-Driven)

[简体中文](BUILD_APK.zh-CN.md) · **English**

Bellbird uses a single config-driven entrypoint — **`scripts/build-apk.py`** + declarative TOML profiles in **`build/profiles/`** — to build, verify, sign, and optionally push arm64-v8a Android APKs (Hexagon NPU or lightweight dev shell).

---

## Pipeline Overview

```text
build/profiles/<profile>.toml   (+ optional gitignored build/local.toml  + CLI overrides)
              │
              ▼  python3 scripts/build-apk.py --profile <id> ...
  [0] Preflight --doctor        Verify SDK/NDK/Flutter/JDK, keystore, .qtts fp/encoder, HTP IR, ADB
  [1] Native Core               libvoice_engine.so + libvoice_jni.so (16 KB aligned, frozen C-ABI)
  [2] ABI v3 NPU Plugin         plugins/voice-plugin-qnn/build.sh + voice-cli verify-plugin
  [3] HTP Manifest Binding      Auto-extract .qtts model_fp -> emit accel_bundle_manifest.json
  [4] Atomic Staging            Stage assets/voxcpm2.qtts + assets/accel/qnn/* + jniLibs (auto-cleanup)
  [5] Flutter Release Build     flutter build apk --release --target-platform android-arm64
  [6] Hard Release Gates        zipalign -P 16 · apksigner (no debug) · aapt2 (0 QUERY_ALL_PACKAGES) · SHA256
  [7] Optional --push           Push APK to /sdcard/Download/
```

---

## Available Profiles (`build/profiles/`)

| Profile ID | Target Hardware | Offload Mode | Bundled Artifacts |
| :--- | :--- | :--- | :--- |
| `voxcpm2-core-qcom` | Supported Qualcomm native `W4A16` NPU tiers (`v73`/`v75`/`v79`/`v81`/`v85`) | Qualcomm Multi-Arch Core (defaults to `--mode core`, `--release-naming`) | Single `~35–65 MB` Qualcomm Core APK (`bellbird-<ver>-qcom-arm64.apk`): ABI v3 QNN plugin + `libvk_ace_decoder.so` + common QNN/ORT libs + present multi-arch Hexagon Stub/Skel pairs; zero `.qtts` / `.ctx.onnx`, pairs with Ed25519-signed `.bbpack` model archives |
| `voxcpm2-core-xiaomi18` | SM8950 / `qnn:v85` | Xiaomi 18 Core | Uses the original Flutter interface from local Git revision `2b80659`.  Private Xiaomi 18 upgrade with V85 runtime libraries only. Accepts signed .bbpack files from the official and legacy Xiaomi 18 model keys. In-place updates require the same Android signing certificate. |
| `voxcpm2-npu-v79` (**default**) | Snapdragon 8 Elite (`SM8750` / Hexagon `v79`) | Full-NPU Slim (`slim_npu=true`, 5 subgraphs) | Slim `voxcpm2.qtts` (`~490 MiB`, keeps voice cloning, strips 1.41 GiB duplicate CPU weights) + compressed `v79` graphs + ABI v3 QNN plugin (`~1.72 GiB`) |
| `voxcpm2-npu-v75` | Snapdragon 8 Gen 3 (`SM8650` / Hexagon `v75`) | Full-NPU Slim (`slim_npu=true`) | Slim `voxcpm2.qtts` + compressed `v75` graphs + ABI v3 QNN plugin |
| `voxcpm2-npu-v81` | Snapdragon 8 Elite Gen 5 (`SM8850` / Hexagon `v81`) | Full-NPU Slim (`slim_npu=true`) | Slim `voxcpm2.qtts` + compressed `v81` graphs + ABI v3 QNN plugin |
| `voxcpm2-npu-v85` | Snapdragon 8 Elite Gen 6 / Extreme Gen 6 (`SM8950`/`SM8975` / Hexagon `v85`) | Full-NPU Slim (`slim_npu=true`, 8 MB VTCM target) | Slim `voxcpm2.qtts` + compressed `v85` graphs + ABI v3 QNN plugin |
| `voxcpm2-core-litert` (**experimental**) | MediaTek / Google Tensor / GPU (`arm64-v8a`) | LiteRT Core (defaults to `--mode core`, `--release-naming`) | Experimental LiteRT 2.5.0 Core APK bundling `libvoice_plugin_litert.so` + LiteRT runtime libs; zero `.qtts` / `.tflite` |
| `voxcpm2-litert-hybrid` (**experimental**) | MediaTek / Google Tensor / GPU (`litert:npu`) | LiteRT Hybrid (`LocDiT` + `LocEnc` `.tflite`) | Full `voxcpm2.qtts` + stateless `.tflite` subgraphs via ABI v3 LiteRT plugin |
| `ming-npu-v79` | Snapdragon 8 Elite (`SM8750` / Hexagon `v79`) | Full-NPU 20-subgraph HTP (`ming.dit`, `ming.feedback`, 6-stage AudioVAE, 6-stage prefill, 6-stage decode via `_ming_qnn.toml`) | `ming.qtts` + compressed `v79` Ming graphs (`--mode bbpack` emits slug `ming-sd8elite-v79` unless overridden) |
| `ming-litert-npu` (**experimental**) | MediaTek Dimensity / Google Pixel Tensor (`litert:npu`) | Full-NPU 20 stateless LiteRT `.tflite` subgraphs (defaults to `--mode bbpack`, `--release-naming`) | `ming.qtts` + 20 `.tflite` subgraphs (DiT, feedback, 6-stage AudioVAE, 6-stage prefill, 6-stage W8A16 decode) |
| `ace-npu-v79` | Snapdragon 8 Elite (`SM8750` / Hexagon `v79`) | ACE Music Flash 18-subgraph varlen HTP (defaults to `--mode bbpack`, `--release-naming`) | `ace_flash.qtts` + flat `accel_qnn/` bundle with `accel_bundle_manifest.json` (`--mode bbpack` emits slug `ace-sd8elite-v79`); runtime supports both the V79 NPU FP16 vocoder (All-NPU cool radio, `#235`/`#240`) and the Vulkan 256f vocoder (`#234`) |
| `voxcpm2-npu-v69` (**legacy/experimental**) | Snapdragon 8+ Gen 1 (`SM8475` / Hexagon `v69`) | Hybrid W8A16 (`LocDiT`+`LocEnc`; lacks native `W4A16`) | Full `voxcpm2.qtts` (LM runs on CPU) + compressed `v69` graphs; **excluded from official releases** |
| `shell` | Any arm64-v8a Android (local UI/Kotlin dev only) | None (~19 MB dev shell) | Loads `.qtts` externally from app storage; **not a generic CPU release track** |

> **Size Options**:
> - Default Full-NPU Slim APK is **`~1.72 GiB`** (`< 2 GiB`).
> - To keep duplicate CPU fallback weights inside a Full-NPU APK, pass `--no-slim-npu`.

List profiles anytime:

```bash
python3 scripts/build-apk.py --list-profiles
```

---

## Quick Start (Humans · 3 Steps)

### 1. Configure Local Machine Paths Once

Copy [`build/local.toml.example`](../build/local.toml.example) to `build/local.toml` (gitignored so personal paths and ADB serials are never committed):

```bash
cp build/local.toml.example build/local.toml
# Edit build/local.toml with your Android SDK, NDK, Flutter, JDK, .qtts, HTP graphs, and QNN runtime paths
```

Generate a local release signing keystore once if you don't have `app/android/key.properties`:

```bash
./scripts/gen-release-keystore.sh
```

### 2. Run Preflight Doctor (Zero Side Effects)

```bash
python3 scripts/build-apk.py --profile voxcpm2-npu-v79 --doctor
```

Every missing prerequisite prints an exact `fix:` command. If your `.ctx.onnx` graphs were exported with `ir_version > 10` (for example `ir=13`), pass `--auto-cap-ir` to cap staged copies to `10` without modifying your source files. If you don't have local ONNX Runtime Android headers yet, pass `--fetch-ort-headers` to download them automatically from Maven Central.

### 3. Build, Verify & Push to Phone in One Command

```bash
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v79 \
  --version v1.0.0-beta.7 \
  --build-number 7 \
  --auto-cap-ir \
  --push
```

Outputs are written to `dist/release/<version>-<profile>/`:
- `Bellbird-<version>-<stem>-arm64.apk` (16 KB aligned, release-signed, 0 `QUERY_ALL_PACKAGES`; `INTERNET` used only for model catalog/download, 100% offline inference)
- `SHA256SUMS.txt`
- `build-receipt.json` (git commit, `model_fp`, certificate SHA-256, permissions, bundled subgraphs)

---

## Three-Track Tiered Release (Core APKs + `.bbpack` + Detect)

Official `v0.4.0+` releases split distribution cleanly across three channels (legacy dual-APK ModelPack flows and pure-CPU generic distribution buckets are retired):

- **GitHub Releases (APKs only)**: 1 Qualcomm multi-arch Core APK (`bellbird-<ver>-qcom-arm64.apk`) + `Bellbird-Detect.apk` + `SHA256SUMS.txt`.
- **GitHub Pages**: Static download/demo pages + lightweight `models.json`.
- **ModelScope (CN) & Hugging Face (Global)**: Ed25519-signed `.bbpack` model archives and matching `models.json` ([ModelScope](https://modelscope.cn/models/KeanjiX/bellbird) · [Hugging Face](https://huggingface.co/xiejiann/bellbird)).

| Track | Standardized Asset Name (`--release-naming`) | Typical Size | Permissions & Release Gates | Role |
| :--- | :--- | :--- | :--- | :--- |
| **1. Detect (Hardware Probe)** | `Bellbird-Detect.apk` | `~2.6 MB` | `0` permissions, 16 KB aligned, signed (configure `tools/detect-app/android/key.properties` for release signing) | Identifies SoC / `soc_id` and Hexagon ISA (`v73`/`v75`/`v79`/`v81`/`v85`; flags `v69` & non-Qualcomm chips) |
| **2. Core (Qualcomm Main App)** | `bellbird-<ver>-qcom-arm64.apk` | `~35–65 MB` | `0` `QUERY_ALL_PACKAGES` (`INTERNET` strictly for `models.json` and `.bbpack` downloads; 100% offline inference, zero telemetry), `0` `.qtts` / `0` `.ctx.onnx`, 16 KB aligned, release-signed | Single Qualcomm arm64-v8a app bundling ABI v3 `libvoice_plugin_qnn.so` + common & multi-arch Hexagon Stub/Skel runtime libs |
| **3. `.bbpack` (Signed Model Archive)** | `bellbird-model-<ver>-<release_slug>.bbpack` (from `build-apk.py --release-naming`; `models.json` may reference hosted filenames such as `bellbird-voxcpm2-v79.bbpack`) | Per-model / SoC tier | Ed25519-signed `pack_manifest.json` + SHA-256 per file, `ZIP_STORED` `.qtts` | Pure-data `.qtts` + `accel/qnn/*` + `accel_bundle_manifest.json` downloaded in-app (ModelScope / HF) or imported via Local Folder |

> **Hardware Support & Platform Roadmap**:
> - **Supported (native `W4A16`)**: `v85` (8 Elite Gen 6 / Extreme Gen 6), `v81` (8 Elite Gen 5), `v79` (8 Elite), `v75` (8 Gen 3), `v73` (8 Gen 2; 8s Gen 3/4 and 7+ Gen 3 are `detect_only` pending real-device `soc_id` verification).
> - **Unsupported**: `v69` (8+/8 Gen 1 and earlier, lacks native `W4A16`) and pure-CPU generic distribution buckets.
> - **MediaTek Dimensity / Google Tensor (experimental LiteRT NPU)**: Supported experimentally via the ABI v3 `libvoice_plugin_litert.so` plugin (`litert:npu`) using profiles `voxcpm2-core-litert`, `voxcpm2-litert-hybrid`, and `ming-litert-npu` (MediaTek Neuron dispatch via `libLiteRtDispatch_MediaTek.so` and Google Tensor dispatch via `libLiteRtDispatch_GoogleTensor.so`; see PR `#231` and `plugins/voice-plugin-litert/`).
> - **ACE Music Decoder Bundling (`libvk_ace_decoder.so`)**: Built and bundled automatically for Universal Core QNN APKs (`--mode core`, including `voxcpm2-core-qcom`) and ACE QNN all-in-one APKs, and omitted for pure VoxCPM2/Ming all-in-one APKs and `.bbpack` builds (`_should_bundle_vk_ace_decoder` in `scripts/build_apk/builders.py`). When V79 NPU FP16 vocoder subgraphs (`dec_pre`/`dec_front`/`dec_tail`) are present, ACE prefers the All-NPU cool-radio path (`#235`/`#240`) with streaming stereo iSTFT, while keeping the Vulkan 256f vocoder (`#234`) available.

### Track 1: Build Hardware Detector (`Bellbird-Detect.apk`)

```bash
# Local testing defaults to debug signing; for official releases configure
# tools/detect-app/android/key.properties and verify non-debug certs with apksigner.
./tools/detect-app/build.sh
```

### Track 2: Build the Qualcomm Multi-Arch Core APK (`voxcpm2-core-qcom`)

Prepare a flat runtime library directory (for example `target/qnn-runtime/qcom/`, regular files only — symlinks are refused):
- **Required common libs** (`required_runtime_libs`): `libonnxruntime.so`, `libQnnHtp.so`, `libQnnSystem.so`
- **Multi-arch optional pairs** (`optional_arch_runtime_libs`): `libQnnHtpV{69,73,75,79,81,85}{Stub,Skel}.so`
  - Every complete `(Stub, Skel)` pair present in `runtime_libs_dir` is safely staged, audited in the final signed Core APK ZIP, and recorded under `bundled_hexagon_arches` in `build-receipt.json`.
  - Half-pairs (Stub without Skel or vice versa), zero present arch pairs, or symlinks fail closed; stray unlisted `.so` files in `runtime_libs_dir` are never staged.
  - Official `v0.4.0+` releases target the supported native `W4A16` tiers (`v73`, `v75`, `v79`, `v81`, `v85`).

**Automatic monotonic `versionCode` derivation (`v0.4.0+`)**:

When `--build-number` is omitted for a release tag (`vM.m.p[-rc.N]`), `scripts/build-apk.py` automatically derives a strictly monotonic Android `versionCode` via `scripts/release_catalog.py:derive_version_code_from_tag()`:
- `vM.m.p-rc.N` (`1 <= N <= 98`) -> `M * 1_000_000 + m * 10_000 + p * 100 + N` (e.g. `v0.4.0-rc.1` -> `40001`)
- `vM.m.p` -> `M * 1_000_000 + m * 10_000 + p * 100 + 99` (e.g. `v0.4.0` -> `40099`)

`--doctor` validates that the build's `versionCode` is at least `max(derived_vc, max_published_core_version_code)` from `build/release-manifest.json` (unless `--allow-downgrade` is passed for local testing).

```bash
# 1. Preflight doctor (defaults to --mode core and --release-naming; omits --build-number to auto-derive 40099)
python3 scripts/build-apk.py \
  --profile voxcpm2-core-qcom \
  --version v0.4.0 \
  --runtime-libs-dir /path/to/qnn-qcom-libs \
  --fetch-ort-headers \
  --doctor

# 2. Build & verify Qualcomm Core APK -> bellbird-v0.4.0-qcom-arm64.apk (versionCode=40099)
python3 scripts/build-apk.py \
  --profile voxcpm2-core-qcom \
  --version v0.4.0 \
  --runtime-libs-dir /path/to/qnn-qcom-libs \
  --fetch-ort-headers
```

### Track 3: Build Per-SoC Signed `.bbpack` Model Archives

Built with pure Python via `scripts/bbpack.py` (no Android SDK, NDK, or Flutter needed). NPU `.bbpack` archives are Ed25519-signed using `--bbpack-signing-key <key.pem>` (or `BELLBIRD_BBPACK_SIGNING_KEY` / `[signing].bbpack_signing_key` in `build/local.toml`). Publish signed archives to ModelScope CN / Hugging Face Global and register their exact filenames, sizes, SHA-256 hashes, `cnPath`/`intlUrl`, and `minAppVersionCode` in `models.json`:

```bash
# VoxCPM2 2.0B (Snapdragon 8 Elite / v79)
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v79 \
  --mode bbpack \
  --release-naming \
  --version v4 \
  --min-app-version-code 40001 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --auto-cap-ir

# Ming 3.0 TTS 0.5B (Snapdragon 8 Elite / v79)
python3 scripts/build-apk.py \
  --profile ming-npu-v79 \
  --mode bbpack \
  --release-naming \
  --version v1 \
  --min-app-version-code 40001 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --auto-cap-ir

# VoxCPM2 2.0B (Snapdragon 8 Gen 3 / v75)
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v75 \
  --mode bbpack \
  --release-naming \
  --version v4 \
  --min-app-version-code 40001 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --auto-cap-ir

# VoxCPM2 2.0B (Snapdragon 8 Elite Gen 5 / v81)
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v81 \
  --mode bbpack \
  --release-naming \
  --version v4 \
  --min-app-version-code 40001 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --auto-cap-ir
```

> **Adding a new Hexagon tier (e.g., `v73` / Snapdragon 8 Gen 2)**: Create a dedicated profile (such as `build/profiles/voxcpm2-npu-v73.toml`) with `hexagon_arch = "v73"` under `[accel]` and `v73`-compiled graphs. Never reuse a `v75` profile with `--release-slug`, because `pack_manifest.json` stamps `[accel].hexagon_arch` into `targetArch` and Android rejects mismatched architectures at install time.

> **Release Naming Flags**:
> - `--release-naming`: enables standardized lowercase hyphenated filenames (default on `voxcpm2-core-qcom`; produces `bellbird-<ver>-qcom-arm64.apk` for Core and `bellbird-model-<ver>-<release_slug>.bbpack` for `.bbpack`).
> - `--release-slug <slug>`: overrides the vendor slug (`qcom`) or chip slug (built-in chip profiles define `[profile].release_chip_slug`: `sd8elite-v79`, `ming-sd8elite-v79`, `sd8gen3-v75`, `sd8eliteg5-v81`; legacy `voxcpm2-npu-v69` defines `sd8g1-v69`).

---

## AI-Agent Workflow (Zero Guesswork)

Hand this prompt to any coding AI (**Claude Code, Codex, Cursor, Antigravity**, etc.):

```text
Please build and push a Bellbird NPU APK for my phone using `scripts/build-apk.py`.
1. Run `python3 scripts/build-apk.py --list-profiles --json` to pick the matching profile.
2. Run `python3 scripts/build-apk.py --profile <id> --doctor --json` to inspect missing prerequisites and exact `fix` hints.
3. Configure `build/local.toml` (gitignored) or CLI overrides until `--doctor --json` returns `"ready": true`.
4. Run the build with `--push` and report the generated `build-receipt.json`.
```

### Key Safety Guarantees Built Into `scripts/build-apk.py`

- **Guaranteed clean workspace**: All staged `.qtts`, `assets/accel/`, and accelerator `.so` files are removed in a `finally:` block even on build failure or `Ctrl-C`.
- **Fail-closed pre-existing assets**: Refuses to overwrite manually placed `.qtts` or `assets/accel/` files.
- **No blind multi-device ADB pushes**: Refuses to guess when 2+ ADB devices are attached — requires `--device <serial>` or `[device].adb_serial` in `build/local.toml`.
- **Upgrade downgrade guard**: Checks installed `versionCode` on the target phone and refuses accidental downgrades unless `--allow-downgrade` is passed.
- **Strict release gates**: Verifies 16 KB alignment (`zipalign -c -P 16 4`), rejects `CN=Android Debug` (unless `--allow-debug-sign`), universally blocks `android.permission.QUERY_ALL_PACKAGES` (while allowing `INTERNET` for model catalog/download; custom TOMLs can still opt-in to `forbid_permissions = ["android.permission.INTERNET"]`), audits Core APKs for zero `.qtts` / `.ctx.onnx` contamination and presence of all staged `.so` libraries, and verifies Ed25519 signatures + per-file SHA-256 + `ZIP_STORED` `.qtts` on `.bbpack` archives.

---

## Creating a Custom Profile

Copy any file in `build/profiles/` (for example `voxcpm2-npu-v79.toml`), adjust `[profile]`, `[model]`, and `[accel]`, then run:

```bash
python3 scripts/build-apk.py --config path/to/my-profile.toml --plan
python3 scripts/build-apk.py --config path/to/my-profile.toml --doctor
python3 scripts/build-apk.py --config path/to/my-profile.toml
```

Precedence order: **CLI flags** > **`build/local.toml`** > **profile TOML**.
