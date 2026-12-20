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
  [7] Optional --push           Push APK (+ optional --with-prosody) to /sdcard/Download/
```

---

## Available Profiles (`build/profiles/`)

| Profile ID | Target Hardware | Offload Mode | Bundled Artifacts |
| :--- | :--- | :--- | :--- |
| `voxcpm2-core-qcom` | All Qualcomm Hexagon NPU generations (`v69`/`v73`/`v75`/`v79`/`v81`) + CPU fallback | Qualcomm Multi-Arch Core (defaults to `--mode core`, `--release-naming`) | Single `~35–65 MB` Qualcomm Core APK (`bellbird-<ver>-qcom-arm64.apk`): ABI v3 QNN plugin + common QNN/ORT libs + present multi-arch Hexagon Stub/Skel pairs; zero `.qtts` / `.ctx.onnx`, pairs with signed per-SoC `.bbpack` archives |
| `voxcpm2-npu-v79` (**default**) | Snapdragon 8 Elite (`SM8750` / Hexagon `v79`) | Full-NPU Slim (`slim_npu=true`, 5 subgraphs) | Slim `voxcpm2.qtts` (`~490 MiB`, keeps voice cloning, strips 1.41 GiB duplicate CPU weights) + compressed `v79` graphs + ABI v3 QNN plugin (`~1.72 GiB`) |
| `voxcpm2-npu-v75` | Snapdragon 8 Gen 3 (`SM8650` / Hexagon `v75`) | Full-NPU Slim (`slim_npu=true`) | Slim `voxcpm2.qtts` + compressed `v75` graphs + ABI v3 QNN plugin |
| `voxcpm2-npu-v81` | Snapdragon 8 Elite Gen 5 (`SM8850` / Hexagon `v81`) | Full-NPU Slim (`slim_npu=true`) | Slim `voxcpm2.qtts` + compressed `v81` graphs + ABI v3 QNN plugin |
| `voxcpm2-npu-v69` | Snapdragon 8+ Gen 1 (`SM8475` / Hexagon `v69`) | Hybrid W8A16 (`LocDiT`+`LocEnc`) | Full `voxcpm2.qtts` (LM runs on CPU) + compressed `v69` graphs + ABI v3 QNN plugin |
| `shell` | Any arm64-v8a Android (UI/Kotlin dev) | None (~19 MB shell) | Loads `.qtts` externally from app storage |

> **System 1 Director (Prosody) & Size Options**:
> - Default Full-NPU Slim APK is **`~1.72 GiB`** (`< 2 GiB`); pass `--push --with-prosody` to side-push the Q8 director (`616 MiB`) for on-device import.
> - For an all-in-one APK with out-of-the-box director seeding, pass **`--bundle-prosody`** (embeds compressed `assets/prosody/*.qtts.bin`, total **`~2.28 GiB`**).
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
  --push --with-prosody
```

Outputs are written to `dist/release/<version>-<profile>/`:
- `Bellbird-<version>-<stem>-arm64.apk` (16 KB aligned, release-signed, 0 `QUERY_ALL_PACKAGES`; `INTERNET` used only for model catalog/download, 100% offline inference)
- `SHA256SUMS.txt`
- `build-receipt.json` (git commit, `model_fp`, certificate SHA-256, permissions, bundled subgraphs)

---

## Three-Track Tiered Release (Qualcomm Core + `.bbpack` + Detect)

To support multiple Qualcomm Hexagon NPU generations without duplicating full app binaries or mixing closed-source vendor SDKs across SoC camps (`-qcom`, with `-cpu` and `-mtk` reserved in parallel), Bellbird provides a **three-track tiered release pipeline**: users install one lightweight vendor Core APK and download/import a signed `.bbpack` model archive matching their SoC tier.

| Track | Standardized Asset Name (`--release-naming`) | Typical Size | Permissions & Release Gates | Role |
| :--- | :--- | :--- | :--- | :--- |
| **1. Detect (Hardware Probe)** | `Bellbird-Detect.apk` | `~2.6 MB` | `0` permissions, 16 KB aligned, release-signed | Identifies SoC / `soc_id` and Hexagon ISA (`v69`/`v73`/`v75`/`v79`/`v81`) |
| **2. Core (Per-Vendor Main App)** | `bellbird-<ver>-qcom-arm64.apk` (`-cpu` / `-mtk` reserved) | `~35–65 MB` | `0` `QUERY_ALL_PACKAGES` (`INTERNET` strictly for model catalog/download; 100% offline inference, zero telemetry), `0` `.qtts` / `0` `.ctx.onnx`, 16 KB aligned, release-signed | Single Qualcomm arm64-v8a app bundling ABI v3 `libvoice_plugin_qnn.so` + common & multi-arch Hexagon Stub/Skel runtime libs |
| **3. `.bbpack` (Signed Model Archive)** | `bellbird-model-<ver>-<chip>-<arch>.bbpack` | Per-SoC tier | Ed25519-signed `pack_manifest.json` + SHA-256 per file, `ZIP_STORED` `.qtts` | Pure-data `.qtts` + `accel/qnn/*` + `accel_bundle_manifest.json` downloaded in-app or imported via SAF into `filesDir/models/` |

### Track 1: Build Hardware Detector (`Bellbird-Detect.apk`)

```bash
./tools/detect-app/build.sh
```

### Track 2: Build the Qualcomm Multi-Arch Core APK (`voxcpm2-core-qcom`)

Prepare a flat runtime library directory (for example `target/qnn-runtime/qcom/`, regular files only — symlinks are refused):
- **Required common libs** (`required_runtime_libs`): `libonnxruntime.so`, `libQnnHtp.so`, `libQnnSystem.so`
- **Multi-arch optional pairs** (`optional_arch_runtime_libs`): `libQnnHtpV{69,73,75,79,81}{Stub,Skel}.so`
  - Every complete `(Stub, Skel)` pair present in `runtime_libs_dir` is safely staged, audited in the final signed Core APK ZIP, and recorded under `bundled_hexagon_arches` in `build-receipt.json`.
  - Half-pairs (Stub without Skel or vice versa), zero present arch pairs, or symlinks fail closed; stray unlisted `.so` files in `runtime_libs_dir` are never staged.

```bash
# 1. Preflight doctor (defaults to --mode core and --release-naming)
python3 scripts/build-apk.py \
  --profile voxcpm2-core-qcom \
  --runtime-libs-dir /path/to/qnn-qcom-libs \
  --fetch-ort-headers \
  --doctor

# 2. Build & verify Qualcomm Core APK -> bellbird-v0.2.0-qcom-arm64.apk
python3 scripts/build-apk.py \
  --profile voxcpm2-core-qcom \
  --version v0.2.0 \
  --build-number 20 \
  --runtime-libs-dir /path/to/qnn-qcom-libs \
  --fetch-ort-headers
```

> Pure CPU Core (`bellbird-<ver>-cpu-arm64.apk`, e.g. `--profile shell --mode core --release-naming`) and future MediaTek Core (`bellbird-<ver>-mtk-arm64.apk`) remain isolated in parallel. Single-chip profiles (`--profile voxcpm2-npu-v79 --mode core`) remain 100% backward compatible; pass `--release-naming` to emit `bellbird-core-<ver>-<chip>-<arch>-arm64.apk`.

### Track 3: Build Per-SoC Signed `.bbpack` Model Archives

Built with pure Python via `scripts/bbpack.py` (no Android SDK, NDK, or Flutter needed). NPU `.bbpack` archives are Ed25519-signed using `--bbpack-signing-key <key.pem>` (or `BELLBIRD_BBPACK_SIGNING_KEY` / `[signing].bbpack_signing_key` in `build/local.toml`), replacing legacy Companion ModelPack APKs:

```bash
# Snapdragon 8 Elite (v79) .bbpack -> bellbird-model-v4-sd8elite-v79.bbpack
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v79 \
  --mode bbpack \
  --release-naming \
  --version v4 \
  --build-number 40 \
  --min-app-version-code 40 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --auto-cap-ir

# Snapdragon 8 Gen 3 (v75) .bbpack -> bellbird-model-v4-sd8gen3-v75.bbpack
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v75 \
  --mode bbpack \
  --release-naming \
  --version v4 \
  --build-number 40 \
  --min-app-version-code 40 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --auto-cap-ir

# Custom chip slug override (e.g. Snapdragon 8 Gen 2 v73) -> bellbird-model-v4-sd8gen2-v73.bbpack
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v75 \
  --mode bbpack \
  --release-naming \
  --release-slug sd8gen2-v73 \
  --version v4 \
  --build-number 40 \
  --min-app-version-code 40 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --auto-cap-ir
```

> **Release Naming Flags**:
> - `--release-naming`: enables standardized lowercase hyphenated filenames (default on `voxcpm2-core-qcom`; pass `--no-release-naming` to opt out to legacy PascalCase names).
> - `--release-slug <slug>`: overrides the vendor slug (`qcom`/`cpu`/`mtk`) or chip slug (built-in chip profiles define `[profile].release_chip_slug`: `sd8elite-v79`, `sd8gen3-v75`, `sd8g1-v69`, `sd8eliteg5-v81`).
> - Existing single-chip profiles retain legacy naming (`Bellbird-<ver>-<stem>-arm64.apk`, `Bellbird-Core-...`, `Bellbird-ModelPack-...`) when `--release-naming` is omitted.

---

## AI-Agent Workflow (Zero Guesswork)

Hand this prompt to any coding AI (**Claude Code, Codex, Cursor, Antigravity**, etc.):

```text
Please build and push a Bellbird NPU APK for my phone using `scripts/build-apk.py`.
1. Run `python3 scripts/build-apk.py --list-profiles --json` to pick the matching profile.
2. Run `python3 scripts/build-apk.py --profile <id> --doctor --json` to inspect missing prerequisites and exact `fix` hints.
3. Configure `build/local.toml` (gitignored) or CLI overrides until `--doctor --json` returns `"ready": true`.
4. Run the build with `--push` (and `--with-prosody` if requested) and report the generated `build-receipt.json`.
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
