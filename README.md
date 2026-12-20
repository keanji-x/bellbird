https://github.com/user-attachments/assets/37e2e178-ed76-4656-8d41-ede3e35868dd

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/en.html"><strong>Live Listening Demo ↗</strong></a>
</p>

# Bellbird

**Give every book a voice.**

Bellbird is an open-source text-to-speech engine for Android with 100% offline inference. It uses VoxCPM2 to narrate books on your phone. `INTERNET` is used strictly for fetching the model catalog (`models.json`) and downloading models — zero telemetry, and your text and audio never leave the device. (`Bellbird-Detect.apk` and pure-data ModelPack APKs remain 0-permission / no `INTERNET`.)

- **Expressive narration.** A two-billion-parameter speech model brings pauses and changes of tone to dialogue and prose.
- **Listen in your reader.** Select Android system TTS in apps such as Reed, Legado or Moon+ Reader. Keep listening with the screen off.
- **Create a voice.** Clone your own recording or describe the voice you want in words, such as “a warm voice reading a bedtime story at a gentle pace.”

[▶ Listen to Harbor Dawn](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen)

## Download and install

<!-- support:start -->
Support starts with Snapdragon 8 Gen 3 (Xiaomi 14). Earlier chips are unsupported. [Installation guide ↗](https://keanji-x.github.io/bellbird/download.html?lang=en)

1. **Install the Android app.** [Download 44.5 MB APK](https://github.com/keanji-x/bellbird/releases/download/v0.3.0-rc.2/bellbird-v0.3.0-rc.2-qcom-arm64.apk)
2. **Install one model pack for your chipset.**

| Chipset | Device history | Model pack |
|---|---|---|
| Snapdragon 8 Gen 3 | 🟡 Lenovo TB710FU | [↓ 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8gen3-v75.apk) |
| Snapdragon 8 Elite | 🟢 Xiaomi 15 | [↓ 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8elite-v79.apk) |
| Snapdragon 8 Elite Gen 5 |  | [↓ 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8eliteg5-v81.apk) |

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
