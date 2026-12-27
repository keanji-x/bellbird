https://github.com/user-attachments/assets/a63f6170-7b56-42dd-850b-a4f812aa3a52

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/en.html"><strong>Live Listening Demo ↗</strong></a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/en.html#ios-waitlist">iOS Waitlist ↗</a> &nbsp;|&nbsp; <a href="https://qm.qq.com/q/mgUYvN2wpi">QQ Group (CN): 1011740043 ↗</a>
</p>

# Bellbird

**Frontier AI audio models, right on your phone.**

Bellbird is a fast, open-source offline AI audio engine for Android. It runs multiple neural audio models natively on your phone's NPU, so you can mix speech, voice cloning, and music freely with instant, studio-grade playback.

| Model | Capability | Highlights |
|---|---|---|
| **VoxCPM2 2.0B** | Speech · Voice cloning | 48 kHz expressive narration, multilingual |
| **Ming 3.0 TTS 0.5B** | Speech | `< 2W` ultra-low-power all-day listening |
| **ACE Flash** | Music | Songwriting & offline radio (Infinity FM) |

*More models on the way.*

Wrapped in a calm, Braun-inspired interface that adapts to each model — a reader for speech, a pocket radio for music:

- **Read in any app.** Works as Android system TTS in Reed, Legado, or Moon+ Reader, even with the screen off.
- **Clone a voice.** Create voices from a short recording or a text description.
- **Write & play offline music.** Open Infinity FM to write lyrics and hear your phone sing them locally.

[▶ Listen to Harbor Dawn](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen)

## Download and install

<!-- support:start -->
Supports 5 generations of Qualcomm Snapdragon flagships (v85 / v81 / v79 / v75 / v73, Snapdragon 8 Gen 2+, QAIRT 2.53.0) plus experimental MediaTek Dimensity & Google Tensor NPU via bundled LiteRT v2.5.0; v69 (8+/8 Gen 1 and earlier) and pure-CPU builds are unsupported. [Installation guide ↗](https://keanji-x.github.io/bellbird/download.html?lang=en)

1. **Install 1 Qualcomm multi-arch Core APK.** [Download latest APK ↗](https://github.com/keanji-x/bellbird/releases/latest)
2. **Open Bellbird and download `.bbpack` in-app.** Choose [ModelScope (CN)](https://modelscope.cn/models/KeanjiX/bellbird), [Hugging Face (Global)](https://huggingface.co/xiejiann/bellbird), or Local Folder.

| Chipset | Arch | Device history | Model status |
|---|---|---|---|
| Snapdragon 8 Elite Gen 6 / Snapdragon 8 Elite Extreme Gen 6 | `v85` |  | In-app .bbpack |
| Snapdragon 8 Elite Gen 5 | `v81` |  | In-app .bbpack |
| Snapdragon 8 Elite | `v79` | 🟢 Xiaomi 15 | In-app .bbpack |
| Snapdragon 8 Gen 3 | `v75` | 🟢 Xiaomi 14 Pro / Lenovo TB710FU | In-app .bbpack |
| Snapdragon 8 Gen 2 | `v73` |  | In-app .bbpack |

🟢 Project test · 🟡 Community report
<!-- support:end -->

**Quick start** — Install the Core APK, open Bellbird to download a signed `.bbpack` model in-app (ModelScope CN, Hugging Face Global, or local file/folder import), and switch models in-app without restarting. To read in your reader, set Bellbird as your preferred Android text-to-speech engine and choose system TTS.

Using an iPhone? [Join the iOS TestFlight waitlist ↗](https://keanji-x.github.io/bellbird/en.html#ios-waitlist).

## Audio samples

These recordings were generated offline on a Xiaomi 15. Open a sample to follow along with the text.

[Harbor Dawn](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen) · [Autumn Letters](https://keanji-x.github.io/bellbird/?lang=en&track=1#listen) · [Midnight Call](https://keanji-x.github.io/bellbird/?lang=en&track=2#listen) · [Chinese samples](https://keanji-x.github.io/bellbird/)

**Voice permissions** — Use your own recordings or voices you have permission to use. Avoid imitating identifiable people. Check rights to the text and voice before sharing recordings or using them commercially.

## Feedback and device support

For playback or loading problems, include your device model, Android version, Core APK version, `.bbpack` model ID/version, reader and playback speed. Remove personal details and private text before submitting.

[Report a problem](https://github.com/keanji-x/bellbird/issues/new?template=bug_report.yml) · [Contribute a device report](docs/AI_ONBOARDING.md) · [QQ Group (CN): 1011740043 ↗](https://qm.qq.com/q/mgUYvN2wpi)

<details>
<summary>Hardware compatibility &amp; permission notes</summary>

- **Qualcomm Snapdragon (bundled QAIRT `2.53.0`):** Supports 5 generations of flagships with native `W4A16` — `v85` (8 Elite Gen 6 / Extreme, e.g. Xiaomi 18 series `SM8950`/`SM8975`), `v81` (8 Elite Gen 5), `v79` (8 Elite, verified), `v75` (8 Gen 3, verified), and `v73` (8 Gen 2). Snapdragon 8s Gen 3/4 and 7+ Gen 3 remain `detect_only` because their `v73` HTP lacks native FP16 support (error `3110`). `v69` (8+/8 Gen 1 and earlier) and pure-CPU generic builds are unsupported.
- **MediaTek Dimensity &amp; Google Tensor (experimental):** Bundled **LiteRT `v2.5.0`** ABI v3 plugin provides verified non-CPU NPU inference for **Ming 3.0 TTS 0.5B** (e.g. Dimensity 9400+ `MT6991` and Pixel Tensor).
- **Network &amp; privacy:** `INTERNET` is used strictly for fetching `models.json` and downloading Ed25519-signed `.bbpack` models; your text and audio stay on device. `Bellbird-Detect.apk` remains 0-permission (no `INTERNET`).

</details>

## Development and license

The Android service connects readers to the Rust audio engine, and optional ABI v3 plugins provide NPU acceleration. GitHub Releases ships **APKs only** (1 Qualcomm multi-arch Core APK + `Bellbird-Detect.apk` + `SHA256SUMS.txt`), GitHub Pages hosts static pages and `models.json`, and Ed25519-signed `.bbpack` models + `models.json` are distributed from [ModelScope (CN)](https://modelscope.cn/models/KeanjiX/bellbird) and [Hugging Face (Global)](https://huggingface.co/xiejiann/bellbird).

[Build from source](docs/BUILD_APK.md) · [Engine architecture](docs/HETEROGENEOUS_ARCHITECTURE.md) · [Add a chipset](docs/CONTRIBUTING_NPU.md)

Thanks to [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM), [InclusionAI Ming](https://github.com/inclusionAI/Ming), [ACE-Step](https://github.com/ace-step/ACE-Step), and [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai).

**Licensing:** The core Rust engine (including Apple CoreML/ANE crates `voice-apple-coreml` and `voice-ios`), ABI v3 NPU plugins, tooling, and scripts (`crates/`, `plugins/`, `tools/`, `scripts/`) are licensed under the [Apache License 2.0](LICENSE). The Bellbird Android/Flutter client application (`app/`) is source-available under the [PolyForm Noncommercial License 1.0.0](app/LICENSE) ([app/NOTICE](app/NOTICE)): personal study and building APK binaries for your own noncommercial use are permitted, while commercial use or publishing builds to app stores requires separate permission. Native Apple (macOS/iOS) client applications are maintained separately under proprietary terms. Brand names and icons are governed by [TRADEMARKS.md](TRADEMARKS.md). (Historical commits prior to adding `app/LICENSE` remain under their original license.)
