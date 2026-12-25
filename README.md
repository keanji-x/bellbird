https://github.com/user-attachments/assets/37e2e178-ed76-4656-8d41-ede3e35868dd

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/en.html"><strong>Live Listening Demo ↗</strong></a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/?lang=en#ios-waitlist">iOS Waitlist ↗</a>
</p>

# Bellbird

**Give every book a voice.**

Bellbird is an open-source text-to-speech engine for Android with 100% offline NPU inference. It supports **VoxCPM2 2.0B** (48 kHz expressive TTS with zero-shot voice cloning) and **`< 2W` ultra-low-power Ming 3.0 TTS 0.5B** (20-graph Full-NPU, measured `1.81–1.95 W` on Xiaomi 15 speaker playback) directly on your phone, with instant no-restart hot-reload switching and an in-app NPU benchmark. `INTERNET` is used strictly for fetching the lightweight model catalog (`models.json`) and downloading Ed25519-signed `.bbpack` models — zero telemetry, and your text and audio never leave the device. (`Bellbird-Detect.apk` remains 0-permission / no `INTERNET`.)

- **Dual-model NPU ecosystem.** Switch seamlessly without restarting between **VoxCPM2 2.0B** (48 kHz narration & zero-shot voice cloning) and **Ming 3.0 TTS 0.5B** (`< 2W` 20-graph Full-NPU for cool, all-day audiobook listening).
- **Listen in your reader.** Select Android system TTS in apps such as Reed, Legado or Moon+ Reader. Keep listening with the screen off.
- **Create a voice & benchmark your NPU.** Clone your own recording or describe a voice in words, and run the built-in per-model **NPU Benchmark** (RTF, TTFB, throughput, peak memory).
- **Single Core APK + signed `.bbpack`.** One universal Core APK auto-detects your SoC and downloads Ed25519-verified `.bbpack` archives in-app with foreground HTTP `Range` resume or single-file local import.

[▶ Listen to Harbor Dawn](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen)

## Download and install

<!-- support:start -->
Supports 5 generations of Qualcomm Snapdragon flagships (v85 / v81 / v79 / v75 / v73, Snapdragon 8 Gen 2+, QAIRT 2.53.0) plus experimental MediaTek Dimensity & Google Tensor NPU via bundled LiteRT v2.5.0; v69 (8+/8 Gen 1 and earlier) and pure-CPU builds are unsupported. [Installation guide ↗](https://keanji-x.github.io/bellbird/download.html?lang=en)

1. **Install 1 Qualcomm multi-arch Core APK.** [Download 61.4 MB APK](https://github.com/keanji-x/bellbird/releases/download/v0.4.1/bellbird-v0.4.1-qcom-arm64.apk)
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

**Start listening** — Install the `v0.4.0` Core APK, open Bellbird to download a signed `.bbpack` model in-app (ModelScope CN, Hugging Face Global, or Local File/Folder import), set Bellbird as your preferred Android text-to-speech engine, and select system TTS in your reader.

Using an iPhone? [Join the iOS TestFlight waitlist ↗](https://keanji-x.github.io/bellbird/?lang=en#ios-waitlist).

## Audio samples

These recordings were generated offline on a Xiaomi 15. Open a sample to follow along with the text.

[Harbor Dawn](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen) · [Autumn Letters](https://keanji-x.github.io/bellbird/?lang=en&track=1#listen) · [Midnight Call](https://keanji-x.github.io/bellbird/?lang=en&track=2#listen) · [Chinese samples](https://keanji-x.github.io/bellbird/)

**Voice permissions** — Use your own recordings or voices you have permission to use. Avoid imitating identifiable people. Check rights to the text and voice before sharing recordings or using them commercially.

## Feedback and device support

For playback or loading problems, include your device model, Android version, Core APK version, `.bbpack` model ID/version, reader and playback speed. Remove personal details and private text before submitting.

[Report a problem](https://github.com/keanji-x/bellbird/issues/new?template=bug_report.yml) · [Contribute a device report](docs/AI_ONBOARDING.md)

Supported hardware covers 5 generations of Qualcomm Snapdragon flagships with native `W4A16` (bundled **QAIRT `2.53.0`**): **`v85`** (8 Elite Gen 6 / Extreme, e.g. Xiaomi 18 series `SM8950`/`SM8975`), **`v81`** (8 Elite Gen 5), **`v79`** (8 Elite, verified), **`v75`** (8 Gen 3, verified on real silicon), and **`v73`** (8 Gen 2; Snapdragon 8s Gen 3/4 and 7+ Gen 3 remain `detect_only` because QAIRT 2.53.0 confirms their `v73` HTP lacks native FP16 support—error `3110`—so they cannot load current FP16/mixed-FP16 `v73` packs without a future integer-only QDQ export). **`v69`** (Snapdragon 8+/8 Gen 1 and earlier, lacking native `W4A16`) and pure-CPU generic builds are not supported. For **MediaTek Dimensity** (e.g. Dimensity 9400+ `MT6991`) and **Google Tensor**, `v0.4.0` bundles Google's **LiteRT `v2.5.0`** ABI v3 plugin for experimental on-device NPU inference of **Ming 3.0 TTS 0.5B** (strictly verified non-CPU; community testing welcome). See [v0.4.0 Release Notes](docs/releases/v0.4.0.md) for full details.

## Development and license

The Android service connects readers to the Rust speech engine, and optional ABI v3 plugins provide NPU acceleration. GitHub Releases ships **APKs only** (1 Qualcomm multi-arch Core APK + `Bellbird-Detect.apk` + `SHA256SUMS.txt`), GitHub Pages hosts static pages and `models.json`, and Ed25519-signed `.bbpack` models + `models.json` are distributed from [ModelScope (CN)](https://modelscope.cn/models/KeanjiX/bellbird) and [Hugging Face (Global)](https://huggingface.co/xiejiann/bellbird).

[Build from source](docs/BUILD_APK.md) · [Engine architecture](docs/HETEROGENEOUS_ARCHITECTURE.md) · [Add a chipset](docs/CONTRIBUTING_NPU.md)

Thanks to [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) and [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai).

**Licensing:** The core Rust engine, ABI v3 NPU plugins, tooling, and scripts (`crates/`, `plugins/`, `tools/`, `scripts/`) are licensed under the [Apache License 2.0](LICENSE). The Bellbird client application (`app/`, including Flutter UI, Android shell, and future iOS shell) is source-available under the [PolyForm Noncommercial License 1.0.0](app/LICENSE) ([app/NOTICE](app/NOTICE)): personal study and building APK/IPA binaries for your own noncommercial use are permitted, while commercial use or publishing builds to app stores requires separate permission. Brand names and icons are governed by [TRADEMARKS.md](TRADEMARKS.md). (Historical commits prior to adding `app/LICENSE` remain under their original license.)
