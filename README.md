<p align="center">
  <img src="docs/assets/bellbird_hero.png" alt="Bellbird — On-Device Neural Voice Engine & Offline Android System TTS" width="100%">
</p>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/en.html"><strong>Live Listening Demo ↗</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="Apache 2.0"></a>
  <a href="https://keanji-x.github.io/bellbird/en.html"><img src="https://img.shields.io/badge/Audio_Demo-Listen_Online-E7C29A.svg?style=flat-square&labelColor=1E242B" alt="Live Audio Demo"></a>
  <img src="https://img.shields.io/badge/Model-VoxCPM2_2.0B_(48kHz)-1E242B.svg?style=flat-square" alt="VoxCPM2 2.0B (48 kHz)">
  <img src="https://img.shields.io/badge/Core-Rust_%2B_KleidiAI_%2B_NPU_ABI_v3-1E242B.svg?style=flat-square" alt="Rust + KleidiAI + NPU ABI v3">
  <img src="https://img.shields.io/badge/Runtime-~1.8_MB_.so-9A6357.svg?style=flat-square" alt="~1.8 MB .so">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_Ready-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB Ready">
</p>

---

# Bellbird

> **Give every book a voice.**

Bellbird is an open-source, 100% offline Android AI reading engine built around **2.0B [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (native 48 kHz)** with on-device NPU acceleration. It requires **zero `INTERNET` permission** and integrates directly as an Android system TTS engine for Moon+ Reader, ReadEra, Librera, Legado, and any reader app.

**[Listen online](https://keanji-x.github.io/bellbird/en.html) · [Device support and installation](#device-support-and-installation) · [Release history](https://github.com/keanji-x/bellbird/releases)**

---

## Real-Device Audio Samples (Click to Play)

> Synthesized **100% offline on a real Xiaomi 15** running **VoxCPM2 2.0B (native 48 kHz Full-NPU)** — no cloud, no downsampling, and no dynamic compression:

| Sample | Voice Persona | Character & Acoustic Notes | Listen |
| :--- | :--- | :--- | :--- |
| **Harbor Dawn** (30s, EN) | Warm Male Studio | Rich 48 kHz air, effortless audiobook pacing | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/en-harbor.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen) |
| **Autumn Letters** (35s, EN) | Gentle Female Memoir | Crisp close-mic intimacy, natural warmth | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/en-autumn.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?lang=en&track=1#listen) |
| **Midnight Call** (27s, EN) | Deep Male Noir | Measured documentary tone, clean studio detail | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/en-midnight.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?lang=en&track=2#listen) |
| **《秋风旧信》 Autumn Letter** (38s, ZH) | Warm Female Audiobook | Close-mic warmth, steady timbre, natural nuance | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/autumn_letter.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?track=0#listen) |
| **《夜色青石街》 Rainy Alley** (37s, ZH) | Deep Male Suspense | Grounded baritone, rock-steady tone, zero drift | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/rainy_alley.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?track=1#listen) |
| **《云海剑鸣》 Cloud Sword** (45s, ZH) | Crisp Young Wuxia | Clean diction, lively cadence, vivid storytelling | [▶ Play MP3](https://keanji-x.github.io/bellbird/audio/cloud_sword.mp3) · [🎬 Synced Player](https://keanji-x.github.io/bellbird/?track=2#listen) |

---

## Device support and installation

<!-- support:start -->
Only the listed Snapdragon chips are supported, starting with 8 Gen 3 (Xiaomi 14 generation). Snapdragon 8 Gen 2 and earlier are unsupported.

Download Core and one matching pack from the same column. Preview upgrades may prevent downgrade. [Install guide](https://keanji-x.github.io/bellbird/download.html?lang=en)

| Download | Device history | [Stable](https://github.com/keanji-x/bellbird/releases/tag/v0.2.2) | [Preview](https://github.com/keanji-x/bellbird/releases/tag/v0.3.0-rc.1) |
|---|---|---|---|
| Qualcomm Core |  | [↓ v0.2.2 · 44.44 MB](https://github.com/keanji-x/bellbird/releases/download/v0.2.2/bellbird-v0.2.2-qcom-arm64.apk) | [↓ v0.3.0-rc.1 · 44.53 MB](https://github.com/keanji-x/bellbird/releases/download/v0.3.0-rc.1/bellbird-v0.3.0-rc.1-qcom-arm64.apk) |
| Snapdragon 8 Gen 3 (SM8650 / SM8650Q) | [Lenovo TB710FU](https://github.com/keanji-x/bellbird/issues/17) | [↓ v1 · 1.61 GB](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8gen3-v75.apk) | [↓ v4-rc.1 · 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8gen3-v75.apk) |
| Snapdragon 8 Elite (SM8750) | Xiaomi 15 ✓ | [↓ v1 · 1.68 GB](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8elite-v79.apk) | [↓ v4-rc.1 · 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8elite-v79.apk) |
| Snapdragon 8 Elite Gen 5 (SM8850) |  |  | [↓ v4-rc.1 · 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8eliteg5-v81.apk) |

✓ marks a previously verified device. All preview builds await device testing.
<!-- support:end -->

### Quick start

1. Install Core first, then the model pack. The pack has no launcher icon.
2. Open Bellbird and select it as the preferred text-to-speech engine in Android settings.
3. Choose system narration in your reader and play a book.

## Why Bellbird

- **Studio-grade native 48 kHz voices.** A `2.0B` speech language model renders crisp, expressive 48 kHz narration directly on your phone with steady timbre and natural breathing pauses for hours of effortless listening.
- **Zero-shot voice cloning & voice design.** Drop in a few seconds of audio to clone any voice locally, or describe a new character voice with plain text and save it to your personal voice library.
- **Rock-solid background reading, 100% offline.** Pure native Kotlin Android TTS service runs silently with the screen off, drops straight back to `0.15 W` when paused (zero background leak), and requests **zero `INTERNET` permission**.

---

## Real-Device Performance (Xiaomi 15 · Historical test `B=1` Full-NPU)

| Metric | Unplugged Real-Device Result |
| :--- | :--- |
| **Speed & First Audio** | **`1.60×` real-time** (`RTF 0.625`) · **`232 ms`** TTFA |
| **Peak Memory** | **`717 MB` Peak RSS** for the complete 2.0B model (Slim W4 + in-place KV prefix cache) |
| **Speech Quality** | **`0.00%` CER / `0.00%` SER** (SenseVoice blind ASR, `DEL=0`, 48 kHz, 0 underruns) |
| **Reading Power** | **`3.6–4.4 W`** in continuous screen-off Legado `1.2×` reading (`~21%/h`) · **`0.15 W`** idle (zero leak) |


[Benchmark conditions and experimental results](docs/BENCHMARKS.md). Power varies with software, speech rate and device.

## Roadmap

- Prioritize offline NPU synthesis and continuous playback on Snapdragon 8 Elite Gen 5.
- Investigate full-sentence NPU synthesis on Dimensity 9400+. No release date is scheduled.

## Contributing

See the [device verification guide](docs/AI_ONBOARDING.md) to contribute hardware results and the [release guide](docs/RELEASING.md) to maintain downloads.

## Architecture & Build from Source

```text
app/  (Quiet Flutter UI  +  Native Kotlin BellbirdTtsService · Zero Flutter wakeup in background)
  │
  ▼  Frozen 6-API C-ABI (crates/voice-contract/include/voice_engine.h)
libvoice_engine.so  (~1.8 MB arm64-v8a · Bionic-only · Android 15+ 16KB Aligned)
  ├── voice-service   Resident lifecycle, thermal hook, cancellation safety, C-ABI FFI
  ├── voice-models    VoxCPM2 2.0B .qtts loader, 48 kHz AudioVAE, Rust CFM/Euler diffusion,
  │                   in-place KV prefix cache, zero-shot voice cloning & style presets
  └── voice-hal       soc_registry.toml, Arm KleidiAI (SME2/i8mm/DotProd), ADPF/core_ctl,
                      ABI v3 multi-plugin discovery (libvoice_plugin_<backend>.so)
```

| Directory | Role |
| :--- | :--- |
| `crates/` | Rust workspace (`voice-contract`, `voice-hal`, `voice-models`, `voice-service`, `voice-cli`) |
| `plugins/` | Optional standalone ABI v3 NPU plugins (`voice-plugin-qnn/`, `voice-plugin-template/`) |
| `tools/detect-app/` | Zero-permission `Bellbird-Detect.apk` (`io.bellbird.detect`) for zero-PC hardware profiling |
| `tools/qtts-packer/` | Packs official VoxCPM2 HuggingFace checkpoints into compact `.qtts` files |
| `tools/qnn-locdit-export/` | Exports & offline-compiles VoxCPM2 NPU subgraphs (`accel_bundle_manifest.json` SHA-256 bound) |
| `tools/eval-bench/` | Five-layer blind SenseVoice ASR & live Android playback benchmark |
| `app/` | Single-page Flutter UI, native Android `BellbirdTtsService` (`io.bellbird.tts`), and C-JNI bridge |
| `site/` | Live bilingual listening demo published at [keanji-x.github.io/bellbird](https://keanji-x.github.io/bellbird/en.html) |
| [`docs/`](docs/README.md) | [Benchmarks](docs/BENCHMARKS.md), [APK build guide](docs/BUILD_APK.md), [Config architecture](docs/CONFIG_ARCHITECTURE.md), [NPU contributor guide](docs/CONTRIBUTING_NPU.md), [Heterogeneous runtime](docs/HETEROGENEOUS_ARCHITECTURE.md), [QTTS format](docs/QTTS_FORMAT.md) |

```bash
# 1. Run packer & Rust tests and cross-compile libvoice_engine.so (arm64-v8a, KleidiAI)
VOICE_BACKEND=kleidiai-backend ./scripts/verify-all.sh

# 2. Pack official VoxCPM2 (2.0B) weights into a canonical .qtts container
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli pack \
  --input /path/to/VoxCPM2 \
  --output target/models/voxcpm2.qtts

# 3. Check environment & build config-driven Full-NPU Slim APK (see docs/BUILD_APK.md)
python3 scripts/build-apk.py --profile voxcpm2-npu-v79 --doctor
python3 scripts/build-apk.py --profile voxcpm2-npu-v79

# 4. Build zero-permission Bellbird-Detect.apk or verify a standalone ABI v3 NPU plugin
./tools/detect-app/build.sh
cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --execute
```

<details>
<summary><strong>For Developers & AI Agents</strong>: NPU contribution workflow, SoC registry, and repo rules</summary>

- Full contributor & plugin guide: [`docs/CONTRIBUTING_NPU.md`](docs/CONTRIBUTING_NPU.md) ([简体中文](docs/CONTRIBUTING_NPU.zh-CN.md))
- Single source of truth SoC registry: [`crates/voice-hal/soc_registry.toml`](crates/voice-hal/soc_registry.toml)
- Repository AI agent instructions: [`AGENTS.md`](AGENTS.md)

</details>

---

## Acknowledgments & License

Built on top of open research and libraries: [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) and [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai).

Licensed under the [Apache License 2.0](LICENSE).
