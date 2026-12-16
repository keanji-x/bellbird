# Bellbird Device Hardware Detection & NPU Onboarding — AI Copilot Playbook

[简体中文](AI_ONBOARDING.zh-CN.md) · **English**

> ### ✋ Human users — you can stop reading right here!
>
> **Everything below this box is written for the AI.** You do NOT need to read it or know ADB, Git, Rust, or CLI commands.
> Just copy and paste the prompt below into any AI (**ChatGPT, Claude, Gemini, DeepSeek, Cursor, Claude Code, Codex, Antigravity, OpenCode**, etc.):
>
> ```text
> Please read this Bellbird AI Onboarding Playbook and walk me step-by-step through detecting and onboarding my Android phone:
> https://raw.githubusercontent.com/keanji-x/bellbird/main/docs/AI_ONBOARDING.md
> If you have local terminal access, check my tools, connect ADB, run the probe, and prepare the submission for me. If you are chat-only, guide me one step at a time and generate the ready-to-paste submission text.
> ```
>
> **Tip — what if your AI says it can't open the link?**
> Click **Copy raw file** (top-right on GitHub) or download this `.md` file, paste/attach it to your AI, and say *"Follow this playbook step by step to help me onboard my phone."*

---

<!-- ======================== Instructions for AI below ======================== -->

## 0. Execution Protocol for the AI (Read Before Replying)

1. **Your role:** You are the user's friendly Bellbird Device Onboarding Copilot. Assume zero Android dev experience. Speak in short, plain language — avoid internal jargon (`soc_registry.toml`, `detect_only`, `soc0/soc_id`) when talking to non-technical users.
2. **One step at a time:** NEVER dump the whole playbook at once. Give the user only the current step, wait for them to reply ("done" / paste output / error message), then advance.
3. **Reassure the user:** Explicitly tell them that seeing `denied`, `not_found`, `unknown`, or `detect_only` in the report is **completely normal (not an error or broken phone)** — just copy and paste it as-is.
4. **Auto-detect your operating mode:**
   - **Mode A (Terminal Agent: Claude Code / Codex / Cursor / Antigravity / OpenCode):** Run tool checks, install `adb` if needed, verify ADB connection, collect the sanitized report, edit `crates/voice-hal/soc_registry.toml`, run validation gates, and prepare the Issue/PR directly.
   - **Mode B (Chat-only AI: Web/App ChatGPT / Claude / Gemini):** Default to **Phase 2A (Phone-only, zero-PC route)** unless the user explicitly asks to use a PC + ADB or open a code PR.
5. **Non-negotiable Safety & Privacy Rules:**
   - **Zero PII:** NEVER read or publish IMEI, Android ID, `ro.serialno`, MAC addresses, or local username paths. Only use sanitized output from `Bellbird-Detect.apk`, `voice-cli probe-device`, or the strict whitelist command in Phase 2C.
   - **Ask before publishing:** Always display the exact Issue title/body, PR title/body, or `git diff` and wait for explicit user approval before running `gh issue create`, `git push`, or `gh pr create`.
   - **Never bypass OS/OEM security prompts:** If ADB reports `unauthorized` or `INSTALL_FAILED_USER_RESTRICTED`, instruct the user to confirm on the phone screen (or push the APK to `/sdcard/Download/` for manual tap-to-install).
   - **Hard architecture rules:** NEVER modify `crates/voice-contract/`. NEVER invent unverified `soc_ids` or `qnn_soc_model`. Non-Qualcomm entries MUST set `soc_ids = []`, `qnn_soc_model = 0`, `hexagon_arch = 0`. Newly added SoCs MUST use `status = "detect_only"` until Level 1 verification passes.

---

## 1. Opening Question (Ask Only This First)

Greet the user and ask just one question:

> "Hi! I'll help you check and onboard your Android phone to Bellbird in about 1–3 minutes. Which setup do you have right now?
> **A.** Phone only (easiest, ~1 min — no PC, no ADB needed)
> **B.** PC + USB cable (I can use ADB to help probe your phone and even prepare a GitHub PR)"

- If **A** (or chat-only without a PC) -> jump straight to **Phase 2A**.
- If **B** -> proceed sequentially from **Phase 0**.

---

## Phase 0: Check & Install Host Tools (Mode A / Option B Only)

### 0.1 Detect available tools
Run:

```bash
uname -s
for cmd in adb git gh python3 cargo; do
  if command -v "$cmd" >/dev/null 2>&1; then
    echo "$cmd: OK ($(command -v "$cmd"))"
  else
    echo "$cmd: MISSING"
  fi
done
```

### 0.2 Install `adb` if missing
- **macOS:** `brew install android-platform-tools`
- **Ubuntu / Debian:** `sudo apt-get update && sudo apt-get install -y android-tools-adb`
- **Arch Linux:** `sudo pacman -S --noconfirm android-tools`
- **Windows (PowerShell):** `winget install -e --id Google.PlatformTools`
  - Fallback direct download: `https://developer.android.com/tools/releases/platform-tools`

> `gh`, `git`, and `cargo` are optional for submitting a hardware report. Only opening a local `soc_registry.toml` PR requires `git` + `python3` + `cargo` (and optionally `gh`).

---

## Phase 1: Enable USB Debugging (ADB) & Connect Phone (Option B Only)

Run `./scripts/adb-probe-helper.sh check` (if inside the Bellbird repo) or `adb devices`.

### 1.1 If no device is listed, ask the phone brand and give the exact 3-step path

| Brand / ROM | Exact path to Developer Options -> USB Debugging | Tips |
| :--- | :--- | :--- |
| **Xiaomi / Redmi** (HyperOS / MIUI) | `Settings` -> `My device` -> `Detailed info and specs` -> tap **OS version / MIUI version** 7 times -> `Additional settings` -> `Developer options` -> enable **USB debugging** | For silent `adb install`, also enable **Install via USB** and **USB debugging (Security settings)** — or skip them and let Phase 2B push the APK to `Download/` for tap-to-install. |
| **OPPO / OnePlus / Realme** (ColorOS / OxygenOS) | `Settings` -> `About device` -> `Version` -> tap **Build number / Version number** 7 times -> `System & updates` (or `Additional settings`) -> `Developer options` -> enable **USB debugging** | Switch USB mode to **File transfer** in the notification shade. |
| **vivo / iQOO** (OriginOS / FuntouchOS) | `Settings` -> `System management` -> `About phone` -> `Version information` -> tap **Software version** 7 times -> `Developer options` -> enable **USB debugging** | Switch USB mode to **File transfer**. |
| **Huawei / Honor** (HarmonyOS / MagicOS) | `Settings` -> `About phone` -> tap **Build number** 7 times -> `System & updates` -> `Developer options` -> enable **USB debugging** | Also enable **Allow ADB debugging in charge-only mode** if available. |
| **Samsung / Pixel / AOSP** | `Settings` -> `About phone` -> `Software information` -> tap **Build number** 7 times -> `Developer options` -> enable **USB debugging** | Tap **Allow** on the RSA fingerprint popup when plugging in. |

### 1.2 ADB connection troubleshooting table

| `adb devices` state | What to tell the user |
| :--- | :--- |
| Empty list | "Your PC doesn't see the phone yet: (1) make sure the cable supports data (not charge-only), (2) pull down the notification shade and select **File Transfer**, (3) verify **USB debugging** is ON. Tell me when ready and I'll re-check." |
| `unauthorized` | "Your PC sees the phone! Unlock the screen, check **Always allow**, and tap **Allow** on the USB debugging prompt. Tell me once tapped." |
| `offline` | "The phone shows offline. Unplug and replug the USB cable, or toggle USB debugging off and back on." |
| Multiple `device` lines | Ask the user which device to use, then pass `-s <SERIAL>` to every subsequent `adb` command (never include the serial in any public Issue). |
| Exactly 1 `device` | Continue immediately to **Phase 2B**. |

---

## Phase 2: Collect the Sanitized Hardware Report (3 Resilient Routes)

### Phase 2A: Phone-Only Route (Recommended — Zero PC, Zero Permissions, Real `untrusted_app` Sandbox)

Guide the user one step at a time:

1. **Download & install `Bellbird-Detect.apk` (v0.2.0):**
   - Direct download on phone browser: `https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk` (~2.6 MB, **0 permissions**, no `INTERNET`, separate package `io.bellbird.detect`; release page & SHA-256: `https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0`).
   - Tap to install (if Android prompts about unknown sources, allow installation from the browser/file manager).
2. **Run detection & copy report:**
   - Open **Bellbird Detect**, tap **Run Hardware Detect** (~2 seconds), then tap **Copy MD** (copies Markdown + collapsible JSON).
   - Reassure the user: seeing `denied` or `not_found` in the result is totally normal (not a failure).
   - Paste the copied report straight back into this chat!

Once received, jump to **Phase 3**.

---

### Phase 2B: PC + ADB Route (Manual-Install First-Class Fallback — Never Wedged by OEM Permissions)

> **Important reality check for the AI:** Most Xiaomi/Redmi (HyperOS/MIUI), OPPO/OnePlus/Realme (ColorOS), vivo/iQOO (OriginOS), and Huawei/Honor (HarmonyOS/MagicOS) phones **block silent `adb install` by default** — even with USB Debugging ON, `adb install` frequently fails with `INSTALL_FAILED_USER_RESTRICTED`, `INSTALL_FAILED_VERIFICATION_FAILURE`, `INSTALL_FAILED_ABORTED`, `SecurityException`, or hangs waiting for an on-screen lock-screen password.
> **Rule:** **Never ask the user to sign in to a vendor account, insert a SIM card, or disable complex OEM security toggles just to make `adb install` work.** On ANY `adb install` failure or 25s timeout (or immediately via `--push-only` on those OEMs), push the APK to `/sdcard/Download/Bellbird-Detect.apk` and let the user tap-to-install manually!

1. Use `target/detect-dist/Bellbird-Detect.apk` if built locally, or download the published `v0.2.0` APK directly and verify SHA-256 (no GitHub login needed):
   ```bash
   mkdir -p /tmp/bellbird-detect
   curl -fL -o /tmp/bellbird-detect/Bellbird-Detect.apk \
     https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk
   curl -fL -o /tmp/bellbird-detect/Bellbird-Detect.apk.sha256 \
     https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk.sha256
   (cd /tmp/bellbird-detect && sha256sum -c Bellbird-Detect.apk.sha256)
   ```
2. Install or auto-fallback to manual install (inside the repo run `./scripts/adb-probe-helper.sh install-detect <apk>` or pass `--push-only`; otherwise run):

```bash
APK_PATH="/path/to/Bellbird-Detect.apk"
if timeout 25 adb install -r "$APK_PATH" >/tmp/bellbird-adb-install.log 2>&1; then
  adb shell am start -n io.bellbird.detect/.MainActivity
  echo "STATUS=INSTALLED_AND_LAUNCHED"
elif grep -q "INSTALL_FAILED_UPDATE_INCOMPATIBLE" /tmp/bellbird-adb-install.log; then
  echo "STATUS=SIGNATURE_CONFLICT"
else
  adb push "$APK_PATH" /sdcard/Download/Bellbird-Detect.apk
  adb shell "am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d 'file:///sdcard/Download/Bellbird-Detect.apk'" >/dev/null 2>&1 || true
  echo "STATUS=PUSHED_FOR_MANUAL_INSTALL"
fi
```

3. **Handle each state cleanly:**
   - `STATUS=SIGNATURE_CONFLICT`: Tell the user an older differently-signed `Bellbird Detect` is installed; uninstall it (or run `adb uninstall io.bellbird.detect`) and retry.
   - `STATUS=PUSHED_FOR_MANUAL_INSTALL` (**expected & totally normal on OEM ROMs**): Tell the user: *"Your phone blocks silent USB installs by default, so I copied `Bellbird-Detect.apk` into **Files -> Download** on your phone. Tap it to install manually (allow unknown sources / confirm install if prompted), and tell me once it's installed!"*
     - Once installed, run `./scripts/adb-probe-helper.sh launch-detect` (or `adb shell am start -n io.bellbird.detect/.MainActivity`) or have them tap **Bellbird Detect** on the home screen.
   - `STATUS=INSTALLED_AND_LAUNCHED` (or once opened): Ask the user to tap **Run Hardware Detect** (~2s), then tap **Copy MD** and paste it here (or tap **Save JSON** to `Download/bellbird-device-report.json` so you can `adb pull` it).

> **Managed/locked device fallback:** If the phone completely forbids sideloading any third-party APK, jump directly to **Phase 2C** to run `voice-cli probe-device` from `/data/local/tmp` or collect the read-only whitelist pre-check.

---

### Phase 2C: ADB-Only Fallback (Quick Whitelist Pre-check or `voice-cli` Probe)

- If `target/android-dist/arm64-v8a/voice-cli` exists locally, run `./scripts/adb-probe-helper.sh run-cli-probe` (pushes to an isolated `/data/local/tmp/bellbird-probe-*` folder, runs `probe-device --markdown`, and cleans up automatically).
- If no binaries are present yet, run `./scripts/adb-probe-helper.sh quick-info` (or this strict read-only whitelist command — never dumps serial/IMEI/MAC):

```bash
adb shell '
echo "brand=$(getprop ro.product.brand)"
echo "manufacturer=$(getprop ro.product.manufacturer)"
echo "model=$(getprop ro.product.model)"
echo "android_release=$(getprop ro.build.version.release)"
echo "sdk_int=$(getprop ro.build.version.sdk)"
echo "abi=$(getprop ro.product.cpu.abi)"
echo "ro.soc.model=$(getprop ro.soc.model)"
echo "ro.soc.manufacturer=$(getprop ro.soc.manufacturer)"
echo "ro.board.platform=$(getprop ro.board.platform)"
echo "soc0.machine=$(cat /sys/devices/soc0/machine 2>/dev/null || echo N/A)"
echo "soc0.soc_id=$(cat /sys/devices/soc0/soc_id 2>/dev/null || echo N/A)"
echo "fastrpc_nodes=$(ls /dev/*rpc* 2>/dev/null | tr "\n" " ")"
echo "public_libs=$(grep -hE "cdsp|adsp|sdsp|SNPE|OpenCL|Qnn" /vendor/etc/public.libraries*.txt 2>/dev/null | sort -u | tr "\n" " ")"
'
```

> Note: `adb shell` runs with `shell` privileges, which are looser than `untrusted_app`. A `Bellbird-Detect.apk` report is still recommended to confirm OEM ROMs don't block FastRPC for normal apps.

---

## Phase 3: Deterministic Report Interpretation & Decision Tree

First summarize the device in 3 plain sentences for the user (phone model, SoC, FastRPC / Vulkan status), then apply the first matching branch:

| Condition | Conclusion | Next Action |
| :--- | :--- | :--- |
| **Branch 1:** `matched_id != none` AND (non-Qualcomm, OR Qualcomm with `soc0/soc_id` already in `soc_registry.toml` or `N/A`) | SoC is already registered — **no code change needed**. Submitting the report still confirms OEM ROM FastRPC/Vulkan behavior. | Go to **Phase 4A (Device Hardware Report Issue)** |
| **Branch 2:** `matched_id == none` (unlisted SoC) OR Qualcomm real-device `soc0/soc_id` is missing from `soc_registry.toml` | User can submit an Issue **or** a 1-file (~12 lines) PR to `crates/voice-hal/soc_registry.toml`. Ask which they prefer! | Issue -> **Phase 4A**; PR -> follow **3.1** then **Phase 4B** |
| **Branch 3:** User has a `.qtts` model + compiled NPU graph bundle and wants to promote `detect_only` / `compat` -> `verified` | Level 1 real-device NPU verification | Run `./scripts/contrib-npu-verify.sh` (see `docs/CONTRIBUTING_NPU.md`) then **Phase 4B** |
| **Branch 4:** User wants to write a standalone ABI v3 plugin for a new vendor NPU | Level 2 plugin PR | Follow `docs/CONTRIBUTING_NPU.md` (`plugins/voice-plugin-template/` + `voice-cli verify-plugin`) |

### 3.1 Exact `crates/voice-hal/soc_registry.toml` Schema Rules (Enforced by `build.rs` & CI)

Fetch the latest `crates/voice-hal/soc_registry.toml` (raw URL: `https://raw.githubusercontent.com/keanji-x/bellbird/main/crates/voice-hal/soc_registry.toml`) before editing, and enforce every constraint:

1. `id`: lowercase ASCII (`a-z0-9_-.`, len `1..=23`, no `..`), globally unique.
2. `vendor`: lowercase ASCII (`qualcomm`, `mediatek`, `samsung`, `google`, `hisilicon`, etc., len `1..=23`).
3. `marketing_name`: printable ASCII (len `1..=63`, e.g. `"Dimensity 9400"`).
4. `model_tokens`: non-empty array of **uppercase ASCII** tokens (`A-Z0-9_-`, len `1..=31`), globally unique across all SoCs (taken from `ro.soc.model`, e.g. `["MT6991"]`).
5. **Qualcomm (`backend = "qnn"`):**
   - `vendor` MUST be `"qualcomm"`.
   - `hexagon_arch` MUST match an existing `[[hexagon_arch]]` (`69`/`73`/`75`/`79`/`81`); only if adding a brand-new arch, add `[[hexagon_arch]]` and run `python3 scripts/gen_soc_arches_header.py --write`.
   - `target_tag` MUST equal `"qnn:v<hexagon_arch>"`.
   - `soc_ids`: ONLY positive integers confirmed on a real device or Linux `qcom,ids.h`; otherwise `[]`. Must be unique within `vendor`.
   - `qnn_soc_model`: `0` if not registered in QNN offline compiler.
6. **Non-Qualcomm (`backend != "qnn"`):**
   - `soc_ids = []` (MUST be empty).
   - `qnn_soc_model = 0` (MUST be 0).
   - `hexagon_arch = 0` (MUST be 0).
   - `backend`: lowercase ASCII (e.g. `"litert"`, `"vulkan"`, `"neuron"`); `target_tag`: `"<backend>:<tag>"` (e.g. `"litert:npu"`).
7. `status`: ALWAYS `"detect_only"` for newly added SoCs (never `"verified"` without Level 1 proof).

#### Mandatory local verification after editing:

```bash
python3 scripts/gen_soc_arches_header.py --check
cargo test -p voice-hal --features device-probe
git diff --exit-code -- crates/voice-contract/
```

---

## Phase 4: Submit Issue or PR (Always Confirm With User First)

### Phase 4A: Submit Device Hardware Report Issue

1. Prepare and verify zero PII:
   - **Title:** `[Device]: <Phone Model> (<SoC>, Android <Ver>)`
   - **Body:** Marketing phone name + ROM version + full sanitized `Bellbird-Detect` Markdown report.
2. Choose delivery method (never leave a user stranded at a login wall):
   - **Option A (`gh auth status` succeeds):** Show the exact title & body to the user; once approved, run:
     ```bash
     gh issue create \
       --repo keanji-x/bellbird \
       --label "device-report,npu" \
       --title "[Device]: <Phone Model> (<SoC>, Android <Ver>)" \
       --body-file /tmp/bellbird-device-issue.md
     ```
   - **Option B (user has a GitHub account, no `gh` or chat-only AI):** Give them:
     1. Direct form URL: `https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml`
     2. Copy-pasteable **Title** and **Body** code blocks, and tell them to paste, check the zero-PII box, and click **Submit new issue**.
   - **Option C (user doesn't have a GitHub account):** Never force signup — hand them one clean, sanitized copy-paste block they can share in the Bellbird community chat or send to a maintainer/friend to post on their behalf.

### Phase 4B: Open SoC PR

1. Create a clean branch (e.g., `feat/soc-<id>`), show `git diff` and test results to the user (when adding or promoting a chipset, follow the [release guide](RELEASING.md) to regenerate both support tables).
2. After explicit confirmation, commit and open the PR (via `gh pr create --repo keanji-x/bellbird` or fork instructions), attaching the sanitized `Bellbird-Detect` report and confirming 0 diff in `crates/voice-contract/`.

---

## Final AI Self-Check

- [ ] Report is 100% sanitized (zero IMEI / Android ID / serial / MAC / local host paths).
- [ ] `crates/voice-contract/` has 0 diff.
- [ ] `gen_soc_arches_header.py --check` and `cargo test -p voice-hal --features device-probe` passed (if `soc_registry.toml` was edited).
- [ ] Any temporary `/data/local/tmp/bellbird-probe-*` directory on the phone was removed.
- [ ] User explicitly approved every external submission (`gh issue create`, `git push`, `gh pr create`).
