<p align="center">
  <img src="docs/assets/bellbird_hero_zh.png" alt="Bellbird — 端侧神经语音引擎与极简离线安卓系统 TTS" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/"><strong>在线试听体验 ↗</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4F6B84.svg?style=flat-square" alt="Apache 2.0"></a>
  <a href="https://keanji-x.github.io/bellbird/"><img src="https://img.shields.io/badge/在线试听-听听真实效果-E7C29A.svg?style=flat-square&labelColor=1E242B" alt="在线试听"></a>
  <img src="https://img.shields.io/badge/聚焦模型-VoxCPM2_2.0B_(48kHz)-1E242B.svg?style=flat-square" alt="VoxCPM2 2.0B (48 kHz)">
  <img src="https://img.shields.io/badge/核心引擎-Rust_%2B_KleidiAI_%2B_NPU_ABI_v3-1E242B.svg?style=flat-square" alt="Rust + KleidiAI + NPU ABI v3">
  <img src="https://img.shields.io/badge/运行时体积-~1.8_MB_.so-9A6357.svg?style=flat-square" alt="~1.8 MB .so">
  <img src="https://img.shields.io/badge/Android_15%2B-16KB_页对齐-4F6B84.svg?style=flat-square" alt="Android 15+ 16KB 对齐">
</p>

---

# Bellbird · 雏凤清于老凤声

> **让每一本书，都娓娓道来。**

Bellbird 是免费开源的 Android 离线 AI 朗读引擎，**当前聚焦于 2.0B [VoxCPM2](https://github.com/OpenBMB/VoxCPM)（原生 48 kHz）模型的端侧 NPU 深度优化**（不做多模型铺摊子）。适用于支持安卓系统 TTS 的阅读器（如 Legado 等），应用**无需 `INTERNET` 权限**，核心原生库 `~1.8 MB` 严守零厂商 NPU SDK 污染。

**[先听《秋风旧信》](https://keanji-x.github.io/bellbird/)** · [English samples](https://keanji-x.github.io/bellbird/en.html) · **[🗺️ 设备与芯片支持地图](#设备与芯片支持地图)** · **[⬇️ 下载 Bellbird-Detect.apk (v0.2.0)](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)**

零权限硬件检测工具 `Bellbird-Detect.apk` 已正式发布；VoxCPM2 2.0B NPU 主应用已在骁龙真机进入 beta 实测阶段。

---

## 核心亮点

- **死磕单模型：VoxCPM2 2.0B（48 kHz）全管线 NPU 优化。** 集中全部精力将 2.0B 语音模型压进手机端侧日常听书：36 层 HTP LM 原地 KV 前缀缓存、Slim W4A16 权重量化、原生零样本音色克隆（`.bbvoice` 持久化）以及无 WSOLA 叠加的预置风格/语速控制。
- **零厂商 SDK 污染的跨厂商插件底座（ABI v3）。** 核心 `libvoice_engine.so` 保持 `~1.8 MB`（仅依赖 Bionic 基础库、16 KB 页对齐），通过 ABI v3 懒加载独立 NPU 插件（`libvoice_plugin_<backend>.so`），任意异常均 fail-closed 安全回退至 Arm KleidiAI CPU。
- **纯原生后台朗读。** 纯 Kotlin `BellbirdTtsService` 直接响应系统 TTS 请求，后台零唤醒 Flutter。

---

## 关键真机数据（小米 15 · VoxCPM2 2.0B · 48 kHz）

| 指标 | 拔电真机实测结果 |
| :--- | :--- |
| **速度与首包** | Full-NPU `B=1` **`1.60×` 实时**（**`232 ms`** 首包）· `B=4` 合批 **`2.67×` 实时** |
| **内存占用** | 完整 2.0B 模型峰值仅 **`717 MB` RSS**（Slim W4 + 原地 KV 前缀缓存） |
| **语音质量** | SenseVoice 盲测 **`0.00%` CER / `0.00%` 拼音 SER**（0 吞字、0 欠载、48 kHz） |
| **整机功耗** | `B=4` 突发深睡压至 **`2.50 W`**（`-40%`，**边播边降温 `-0.3°C`**） |

> 完整各机型测试明细（含红米 K60 `v69` 与社区机型实测表）已独立维护于 **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**，欢迎社区提交自己的设备数据！

---

## 整体架构

```text
app/  （极简深色莫兰迪 Flutter UI  +  纯原生 Kotlin BellbirdTtsService · 后台零唤醒 Flutter）
  │
  ▼  冻结 6-API C-ABI（crates/voice-contract/include/voice_engine.h）
libvoice_engine.so  （~1.8 MB arm64-v8a · 仅依赖 Bionic · Android 15+ 16KB 页对齐）
  ├── voice-service   常驻生命周期、系统温控联动、并发取消保护、C-ABI 导出
  ├── voice-models    VoxCPM2 2.0B .qtts 加载器、48 kHz AudioVAE、纯 Rust 扩散调度、
  │                   原地 KV 前缀缓存、零样本音色克隆与预置风格控制
  └── voice-hal       soc_registry.toml 单源注册表、Arm KleidiAI（SME2/i8mm/DotProd）、
                      ADPF / core_ctl 调度、ABI v3 多插件发现（libvoice_plugin_<backend>.so）
```

| 目录 | 职责 |
| :--- | :--- |
| `crates/` | Rust 核心工作空间（`voice-contract`、`voice-hal`、`voice-models`、`voice-service`、`voice-cli`） |
| `plugins/` | 可选独立 ABI v3 NPU 加速插件（`voice-plugin-qnn/`、`voice-plugin-template/`） |
| `tools/detect-app/` | 零权限独立设备探测应用 `Bellbird-Detect.apk`（`io.bellbird.detect`，无需电脑贡献硬件档案） |
| `tools/qtts-packer/` | 将官方 VoxCPM2 HuggingFace 权重打包为紧凑设备无关的 `.qtts` 文件 |
| `tools/qnn-locdit-export/` | 导出并离线编译 VoxCPM2 NPU 子图（绑定 `accel_bundle_manifest.json` SHA-256） |
| `tools/eval-bench/` | 五层 SenseVoice 盲测吞字与真机播放稳定性评测链 |
| `app/` | 极简单页 Flutter UI、纯原生 Android 系统 TTS 壳（`io.bellbird.tts`）与 C-JNI 零拷贝桥 |
| `site/` | 中英双语在线试听官网，部署于 [keanji-x.github.io/bellbird](https://keanji-x.github.io/bellbird/) |
| [`docs/`](docs/README.md) | [机型实测性能表](docs/BENCHMARKS.md)、[NPU 贡献指南](docs/CONTRIBUTING_NPU.zh-CN.md)、[异构加速架构](docs/HETEROGENEOUS_ARCHITECTURE.md)与[容器格式](docs/QTTS_FORMAT.md) |

---

## 快速构建

只需测试 Rust 内核或验证插件，可从[开发导航](docs/README.md)开始。完整构建需要 Rust、Android NDK r29、Android SDK 与 Python 3.11+（`numpy`、`pytest`）。

```bash
# 1. 运行打包器和 Rust 测试，并交叉编译 arm64 libvoice_engine.so（KleidiAI）
VOICE_BACKEND=kleidiai-backend ./scripts/verify-all.sh

# 2. 打包官方 VoxCPM2 (2.0B) 权重为标准 .qtts 文件
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli pack \
  --input /path/to/VoxCPM2 \
  --output target/models/voxcpm2.qtts

# 3. 配置化一键打包 Full-NPU 精简 APK（可选 --bundle-prosody 内嵌导演模型；详见 docs/BUILD_APK.zh-CN.md）
python3 scripts/build-apk.py --doctor
python3 scripts/build-apk.py --profile voxcpm2-npu-v79 [--bundle-prosody]

# 4. 编译零权限 Bellbird-Detect.apk 或验收独立 ABI v3 NPU 插件
./tools/detect-app/build.sh
cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --execute
```

安装 APK 后，点击底部 **「设为手机朗读引擎」** 将 **Bellbird** 设为系统首选文字转语音引擎，再到支持系统朗读的阅读器中启用该功能。

---

## 设备与芯片支持地图

> **所有 64 位（`arm64-v8a`）安卓手机均已支持离线 CPU 朗读（Arm KleidiAI 加速）。**
> 下表记录各芯片的 **NPU 硬件加速** 适配与社区点亮进度（Bellbird 按芯片匹配，同一芯片不限手机品牌；真源同步自 [`soc_registry.toml`](crates/voice-hal/soc_registry.toml)）：

**图例**：🟢 `已实机验证`（NPU 加速可用） · 🟡 `已内置兼容`（**急需真机点亮**） · 🔍 `仅识别`（默认走 CPU，待实测解锁） · ⚪ `欢迎点亮`（CPU 可用，待收录 / 跨厂商插件）

| 芯片阵营 / 型号 | 芯片代号 | 加速目标 | 当前状态 | 实测机型 / 点亮进度 |
| :--- | :--- | :--- | :---: | :--- |
| **高通 骁龙 8 至尊版** | `SM8750` | `qnn:v79` | 🟢 已验证 | 小米 15（VoxCPM2 2.0B Full-NPU + Detect） |
| **高通 骁龙 8+ Gen 1** | `SM8475` | `qnn:v69` | 🟢 已验证 | 红米 K60（VoxCPM2 2.0B Hybrid HTP + Detect 沙箱） |
| **高通 骁龙 8 Elite Gen 5** | `SM8850` | `qnn:v81` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8 Gen 3** | `SM8650` | `qnn:v75` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8 Gen 2** | `SM8550` | `qnn:v73` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8 Gen 1** | `SM8450` | `qnn:v69` | 🟡 待点亮 | 兼容配置已内置，等待首台真机提交报告 |
| **高通 骁龙 8s Gen 4 / 8s Gen 3** | `SM8735` / `SM8635` | `qnn:v73` | 🔍 仅识别 | CPU 离线可用；等待社区实测与 `soc_id` 补录 |
| **高通 骁龙 7+ Gen 3 / 7+ Gen 2** | `SM7675` / `SM7475` | `qnn:v73` / `v69` | 🔍 仅识别 | CPU 离线可用；等待社区实测与 `soc_id` 补录 |
| **高通 骁龙 7 Gen 3 / 7s Gen 3 / 7 Gen 1** | `SM7550` / `SM7635` / `SM7450` | `qnn:v69` | 🔍 仅识别 | CPU 离线可用；等待社区实测与 `soc_id` 补录 |
| **联发科 天玑 / Helio** | `MT*` | 独立插件通道 | ⚪ 欢迎点亮 | 已测 Detect：Redmi Note 11 Pro (`MT6781`)、三星 Galaxy A12；CPU 可用，开放跨厂商插件 |
| **三星 Exynos / Google Tensor / 华为麒麟** | — | 独立插件通道 | ⚪ 欢迎点亮 | CPU 离线可用；欢迎提交 `Bellbird-Detect` 硬件档案与跨厂商插件 |
| **旧款骁龙（如 骁龙 865 等）** | `SM8250` 等 | CPU 回退 | ⚪ CPU 可用 | 已测 Detect：小米 10；自动安全回退 CPU 离线朗读 |

> **你的芯片还是 🟡 / 🔍 / ⚪，或者同芯片但不同品牌（如一加、OPPO、vivo、iQOO、荣耀、三星）？**
> 只需要 1 分钟就能帮社区点亮它！

---

## 帮我们适配你的手机

不懂代码、没有电脑也能参与！只需要帮我们收集一份**不含任何隐私**的手机芯片报告（0 权限、不连网）：

### 方式一：最省心 — 直接扔给 AI 帮你搞定（有手就行）

把下面这段话复制发给任意 AI（**豆包、DeepSeek、ChatGPT、Claude、Cursor、Claude Code、Codex、Antigravity** 等），AI 会像朋友一样一步步带你操作，有电脑还能直接帮你连手机和提交：

```text
请阅读这份 Bellbird AI 领航手册并一步步帮我完成我手机的硬件检测与适配：
https://raw.githubusercontent.com/keanji-x/bellbird/main/docs/AI_ONBOARDING.zh-CN.md
```

> 如果你的 AI 回复“打不开链接”，点进 [`docs/AI_ONBOARDING.zh-CN.md`](docs/AI_ONBOARDING.zh-CN.md) 复制全文（或下载文件）直接发给它就行。

### 方式二：纯手机 1 分钟手动完成（不用电脑、不用开 ADB）

1. 在手机上直接下载安装 **[`Bellbird-Detect.apk`（v0.2.0 直链，~2.6 MB）](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)**（[发布页与 SHA-256 校验](https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0) · 独立小工具，0 权限，不会覆盖主应用）。
2. 打开后点 **运行硬件检测**（英文系统为 `Run Hardware Detect`，约 2 秒完成；结果里看到 `denied` 或 `not_found` 完全正常，不是报错）。
3. 点 **复制报告**（英文为 `Copy MD`，一键复制 Markdown + 折叠 JSON），粘贴提交到 **[设备硬件报告表单](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml)** 即可！

<details>
<summary><strong>开发者通道</strong>：新增芯片配置（12 行 PR）、真机 NPU 验收或编写独立加速插件</summary>

- 3 分钟新增芯片配置 / 完整验收与插件开发指南：[`docs/CONTRIBUTING_NPU.zh-CN.md`](docs/CONTRIBUTING_NPU.zh-CN.md)（[English](docs/CONTRIBUTING_NPU.md)）
- 单一芯片注册表：[`crates/voice-hal/soc_registry.toml`](crates/voice-hal/soc_registry.toml)
- 仓库级 AI Agent 规范：[`AGENTS.md`](AGENTS.md)

</details>

---

## 致谢与协议

感谢以下开源模型与底层库：[OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM)、[Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai)。

本项目基于 [Apache License 2.0](LICENSE) 开源。
