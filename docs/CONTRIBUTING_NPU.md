# Contributing NPU & Device Support to Bellbird

[简体中文](CONTRIBUTING_NPU.zh-CN.md) · **English**

Bellbird focuses exclusively on on-device NPU optimization for the **2.0B VoxCPM2 (48 kHz)** speech model while keeping its core engine `libvoice_engine.so` (`~1.8 MB`) strictly free of vendor NPU SDKs.
Community hardware support is organized into **three progressive contribution levels** so anyone can help—even without a PC or ADB.

> **🤖 AI Copilot Mode (Zero Guesswork):** Prefer to let an AI walk you through downloading tools, enabling ADB, running `Bellbird-Detect.apk`, or drafting the Issue/PR? Hand [`docs/AI_ONBOARDING.md`](AI_ONBOARDING.md) (raw URL: `https://raw.githubusercontent.com/keanji-x/bellbird/main/docs/AI_ONBOARDING.md`) to any AI (ChatGPT, Claude, Cursor, Claude Code, Codex, Antigravity, etc.). If your AI cannot fetch the URL, click **Copy raw file** and paste it directly.

---

## Quick Decision Guide: Issue or PR?

Bellbird matches devices by **SoC chipset** (`crates/voice-hal/soc_registry.toml`), not by individual phone model. Run `Bellbird-Detect.apk` first and check the `Registry Match` and `Qualcomm FastRPC` rows:

| What `Bellbird-Detect.apk` shows | What to do | Effort |
| :--- | :--- | :--- |
| `matched_id` already hit & `dlopen(libcdsprpc.so)=ok` | Open a **[Device Hardware Report Issue](../.github/ISSUE_TEMPLATE/device_report.yml)** (no code needed — confirms your OEM ROM didn't block FastRPC) | ~1 min, phone only |
| `matched_id=none`, or `soc0/soc_id` missing from registry | Open a Device Hardware Report Issue, **or** open a 1-file PR adding ~12 lines to `crates/voice-hal/soc_registry.toml` | ~3 min, 1 file |
| `status=detect_only` / `compat` and you want to promote to `verified` | Run Level 1 (`scripts/contrib-npu-verify.sh`) and open a PR updating `status = "verified"` | PC + ADB + bundle |

---

## Level 0 · Zero-PC Device Profile Contribution (`Bellbird-Detect.apk`)

**Best for:** Anyone with an Android phone (Snapdragon 8/8s/7, Dimensity, Exynos, Tensor, Kirin, etc.).
**Requirements:** Phone only (no PC, no ADB, no model weights, **0 network permissions**).

1. Download and install **[`Bellbird-Detect.apk` (v0.2.0 direct download)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)** ([Release notes & SHA-256](https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0), or build locally below). Its package ID is `io.bellbird.detect` — completely separate from the main `io.bellbird.tts` app, so it will never overwrite your Bellbird installation.
2. Tap **Run Hardware Detect** (~2 seconds). Risky native driver probes (`dlopen(libcdsprpc.so)`, `ANeuralNetworks`, `Vulkan`, and the 2-second KleidiAI microbenchmark) run inside a same-UID, non-exported `:probe` worker process with an in-process hang kill watchdog so buggy OEM drivers cannot crash or wedge the UI. Seeing `denied` or `not_found` in the output is completely normal (not an error) — copy it as-is.
3. Review the sanitized preview (zero IMEI, Android ID, serial number, MAC, or private paths).
4. Tap **Copy MD** (or **Save JSON** for `bellbird-device-report.json`) and submit it via the **[Device Hardware Report](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml)** form.

### Building `Bellbird-Detect.apk` from source

```bash
export ANDROID_SDK_ROOT=/path/to/android-sdk
export ANDROID_NDK_HOME=/path/to/android-ndk-r29
export JAVA_HOME=/path/to/jdk-17
./tools/detect-app/build.sh
# Output: target/detect-dist/Bellbird-Detect.apk (<= 5 MiB, 0 permissions, 16 KB aligned)
```

> Local builds sign with the Android debug keystore for testing; official community releases should be signed with the release keystore.

---

## Adding a New SoC in 3 Minutes (`crates/voice-hal/soc_registry.toml`)

Newly added SoCs enter `crates/voice-hal/soc_registry.toml` as `status = "detect_only"`. They are immediately recognized by `Bellbird-Detect.apk` and `voice-cli probe-device`, while the runtime engine stays fail-closed on `CpuOnly` until Level 1 verification passes.

### Copy-Paste Templates

**Example A — New Qualcomm Snapdragon SoC (`detect_only`):**

```toml
[[soc]]
id = "sm8735"
vendor = "qualcomm"
marketing_name = "Snapdragon 8s Gen 4"
model_tokens = ["SM8735"]      # uppercase ASCII word-boundary tokens from ro.soc.model / soc0/machine
soc_ids = []                   # ONLY fill numbers verified via Bellbird-Detect or Linux qcom,ids.h; else []
qnn_soc_model = 0              # QNN offline compiler soc_model (0 if not yet registered)
backend = "qnn"
target_tag = "qnn:v73"         # must match an existing [[hexagon_arch]] entry
hexagon_arch = 73
status = "detect_only"
```

**Example B — New Non-Qualcomm SoC (MediaTek Dimensity / Exynos / Tensor, `detect_only`):**

```toml
[[soc]]
id = "mt6991"
vendor = "mediatek"
marketing_name = "Dimensity 9400"
model_tokens = ["MT6991"]      # uppercase ASCII token from ro.soc.model
soc_ids = []                   # non-Qualcomm MUST stay [] until a vendor numeric resolver exists
qnn_soc_model = 0              # MUST be 0 for non-qnn backends
backend = "litert"             # lowercase ASCII backend identifier
target_tag = "litert:npu"      # lowercase ASCII <backend>:<tag>
hexagon_arch = 0               # MUST be 0 for non-qnn backends
status = "detect_only"
```

### Local Check Before Opening Your PR

```bash
# Only needed if you added a brand-new [[hexagon_arch]] (e.g. v83):
# python3 scripts/gen_soc_arches_header.py --write

python3 scripts/gen_soc_arches_header.py --check
cargo test -p voice-hal --features device-probe
```

---

## Level 1 · Full Device NPU Verification (`scripts/contrib-npu-verify.sh`)

**Best for:** Contributors with a PC + ADB + compiled subgraph bundle who want to verify a `compat` SoC or test a candidate branch promoting a `detect_only` SoC to `status = "verified"`.

> **Promotion discipline:** On `main`, `detect_only` SoCs stay on `CpuOnly`. To verify a new SoC on a candidate PR branch, temporarily set its status to `compat` / `verified` in your local branch, build `voice-cli`, and run `scripts/contrib-npu-verify.sh`. The script strictly rejects silent `CpuOnly` fallbacks and refuses to emit a promotion summary unless an accelerated profile actually executed.

1. Run the verification script against your connected arm64-v8a device:
   ```bash
   ./scripts/contrib-npu-verify.sh \
     --qtts /path/to/voxcpm2.qtts \
     --plugin-dir /path/to/plugin_and_graphs_dir \
     --out-dir ./npu-verify-out
   ```
2. Attach to your PR:
   - `Bellbird-Detect.apk` report (real `untrusted_app` sandbox)
   - `./npu-verify-out/verify-summary.md` & `device-report-shell.json` (`TTFA / RTF / Peak RSS / SNR vs CPU / SenseVoice CER`)
3. Update your SoC entry in `crates/voice-hal/soc_registry.toml` (only include `soc_ids` backed by real-device output or Linux `qcom,ids.h`) and run:
   ```bash
   python3 scripts/gen_soc_arches_header.py --check
   cargo test -p voice-hal --features device-probe
   ```

> **Troubleshooting (Android 17 & HyperOS):**
> - **Android 17 (API 37) NPU scheduling:** On Android 17 devices, invoking QNN NPU directly from `adb shell` (`voice-cli`) can be rejected by the OS NPU scheduler (e.g., `QNN_DEVICE_ERROR_INVALID_CONFIG`), which does not by itself imply incompatible graphs or plugins. Compare against a foreground Activity context (an installed APK or foreground test harness) to separate scheduler rejection from graph/plugin faults; adding a foreground verification mode to `scripts/contrib-npu-verify.sh` is planned as follow-up work.
> - **HyperOS background freezing (`PowerKeeper`):** If system TTS stalls a few seconds after switching to a reader app and `logcat` shows `freezeUid SUCCESS ... reason=tobg` for the `io.bellbird.tts` UID, the process was likely frozen by HyperOS rather than crashing in the engine or NPU. Enable **Autostart** and set **Battery saver → No restrictions** under **App Info → Bellbird**, then retest.

---

## Level 2 · Standalone Accelerator Backend Plugin PR (ABI v3)

**Best for:** Contributors implementing a new vendor/runtime accelerator backend (`libvoice_plugin_<backend>.so`) in a single self-contained directory without touching core engine code.

### Hard Architectural Rules
1. **Frozen Core Contract:** `crates/voice-contract/` (6-API, 11 `voice_*` C-ABI symbols + `bellbird_stream_enable_audiobook`) MUST NOT be modified.
2. **Zero Vendor SDK Pollution:** Core `libvoice_engine.so` MUST only depend on Bionic system libraries (`DT_NEEDED`), stay 16 KB page-aligned (`0x4000`), and lazily `dlopen` plugins via `crates/voice-hal/include/voice_accel_plugin.h` (ABI v3, all 5+1 entry points versioned `*_v3` with same-DSO `dladdr` provenance checks).
3. **Pure Single-Step Static Graph Executor:** Diffusion scheduling (`Sway / CFG-Zero* / Euler`) lives exclusively in Rust (`voice-models`). Plugins execute one static tensor graph call synchronously (`x_in`, `mu_in`, `cond_in`, `sin_t`, `sin_dt` -> `vel_out`).
4. **Fail-Closed Always:** Unknown/conflicting hardware signals, mismatched `target_tag`, invalid tensors, missing/mismatched `accel_bundle_manifest.json` on precompiled contexts, or runtime faults MUST cleanly fail and let the host fall back to CPU.

### Compliance Workflow
1. Copy `plugins/voice-plugin-template/` (`<= 200` lines C++17) into `plugins/voice-plugin-<backend>/` (`-Wall -Wextra -Werror`, `-fvisibility=hidden`, 16 KB `PT_LOAD` alignment).
2. Run static ELF64 / 16 KB / ABI v3 symbol audit first (zero code execution):
   ```bash
   cargo run -p voice-cli -- verify-plugin /path/to/libvoice_plugin_<backend>.so
   ```
3. Run isolated per-case dynamic & numerical verification (`--execute`) **only** inside a credential-free, network-isolated environment (or target device):
   ```bash
   cargo run -p voice-cli -- verify-plugin /path/to/libvoice_plugin_<backend>.so --execute
   ```
4. Pass all workspace gates (`cargo clippy --workspace --all-targets -- -D warnings`, `kleidiai-backend`, `device-probe`, `cargo test`, `scripts/build-android.sh`, Android Kotlin unit tests, and `python3 scripts/gen_soc_arches_header.py --check`).
