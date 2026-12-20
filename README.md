https://github.com/user-attachments/assets/37e2e178-ed76-4656-8d41-ede3e35868dd

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/en.html"><strong>Live Listening Demo ↗</strong></a>
</p>

# Bellbird

**Give every book a voice.**

Bellbird is an open-source text-to-speech engine for Android with 100% offline inference. It uses VoxCPM2 to narrate books on your phone. `INTERNET` is used strictly for fetching the model catalog (`models.json`) and downloading signed `.bbpack` models — zero telemetry, and your text and audio never leave the device. (`Bellbird-Detect.apk` remains 0-permission / no `INTERNET`.)

- **Expressive narration.** A two-billion-parameter speech model brings pauses and changes of tone to dialogue and prose.
- **Listen in your reader.** Select Android system TTS in apps such as Reed, Legado or Moon+ Reader. Keep listening with the screen off.
- **Create a voice.** Clone your own recording or describe the voice you want in words, such as “a warm voice reading a bedtime story at a gentle pace.”

[▶ Listen to Harbor Dawn](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen)

## Download and install

<!-- support:start -->
Supports Qualcomm Snapdragon flagships with native W4A16 (v81 / v79 / v75 / v73, Snapdragon 8 Gen 2 and newer). v69 (8+/8 Gen 1 and earlier) and pure-CPU builds are unsupported; Dimensity is planned separately via Vulkan GPU. [Installation guide ↗](https://keanji-x.github.io/bellbird/download.html?lang=en)

1. **Install 1 Qualcomm multi-arch Core APK.** [Download 44.5 MB APK](https://github.com/keanji-x/bellbird/releases/download/v0.3.0-rc.2/bellbird-v0.3.0-rc.2-qcom-arm64.apk)
2. **Open Bellbird and download `.bbpack` in-app.** Choose [ModelScope (CN)](https://modelscope.cn/models/KeanjiX/bellbird), [Hugging Face (Global)](https://huggingface.co/xiejiann/bellbird), or Local Folder.

| Chipset | Arch | Device history | Model delivery |
|---|---|---|---|
| Snapdragon 8 Elite Gen 5 | `v81` |  | In-app .bbpack |
| Snapdragon 8 Elite | `v79` | 🟢 Xiaomi 15 | In-app .bbpack |
| Snapdragon 8 Gen 3 | `v75` | 🟡 Lenovo TB710FU | In-app .bbpack |
| Snapdragon 8 Gen 2 | `v73` |  | In-app .bbpack |

🟢 Project test · 🟡 Community report · Current build awaiting device tests
<!-- support:end -->

**Start listening** — Open Bellbird, make it your preferred Android text-to-speech engine and select system TTS in your reader.

## Audio samples

These recordings were generated offline on a Xiaomi 15. Open a sample to follow along with the text.

[Harbor Dawn](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen) · [Autumn Letters](https://keanji-x.github.io/bellbird/?lang=en&track=1#listen) · [Midnight Call](https://keanji-x.github.io/bellbird/?lang=en&track=2#listen) · [Chinese samples](https://keanji-x.github.io/bellbird/)

**Voice permissions** — Use your own recordings or voices you have permission to use. Avoid imitating identifiable people. Check rights to the text and voice before sharing recordings or using them commercially.

## Feedback and device support

For playback or loading problems, include your device model, Android version, Core and model pack versions, reader and playback speed. Remove personal details and private text before submitting.

[Report a problem](https://github.com/keanji-x/bellbird/issues/new?template=bug_report.yml) · [Contribute a device report](docs/AI_ONBOARDING.md)

Our next priority is continuous playback on Snapdragon 8 Elite Gen 5. Dimensity 9400+ support is under investigation. No model pack is available yet.

## Development and license

The Android service connects readers to the Rust speech engine. Optional plugins provide NPU acceleration. Core and model packs are built independently.

[Build from source](docs/BUILD_APK.md) · [Engine architecture](docs/HETEROGENEOUS_ARCHITECTURE.md) · [Add a chipset](docs/CONTRIBUTING_NPU.md)

Thanks to [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) and [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai). Bellbird code is available under the [Apache License 2.0](LICENSE).
