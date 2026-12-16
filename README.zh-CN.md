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

Bellbird 是免费开源的安卓离线 AI 听书引擎，聚焦 **2.0B [VoxCPM2](https://github.com/OpenBMB/VoxCPM)（原生 48 kHz）** 手机端侧 NPU 极致优化。无需联网、零 `INTERNET` 权限，直接接入阅读（Legado）、静读天下、微信读书等支持系统朗读的阅读器。

**[在线试听](https://keanji-x.github.io/bellbird/) · [设备支持与安装](#设备支持与安装) · [历史版本](https://github.com/keanji-x/bellbird/releases)**

---

## 真机试听（小米 15 原生 48 kHz Full-NPU 直出 · 点击即听）

> 以下全部试听音频均在 **小米 15（VoxCPM2 2.0B · 原生 48 kHz Full-NPU）** 离线直出，零云端、零降采样、零动态压缩，展现 2.0B 语音大模型原生音色锁定与自然叙事张力：

| 试听片段 | 音色与场景 | 风格与听感特点 | 点击即听 |
| :--- | :--- | :--- | :--- |
| **《秋风旧信》**（38s） | 温润女播音 · 深夜有声书 | 贴耳自然、呼吸松弛、情感细腻连贯 | [▶ 浏览器直听](https://keanji-x.github.io/bellbird/audio/autumn_letter.mp3) · [🎬 同步字幕](https://keanji-x.github.io/bellbird/?track=0#listen) |
| **《夜色青石街》**（37s） | 磁性男旁白 · 悬疑有声剧 | 低沉克制、句间音色零飘移、沉浸感强 | [▶ 浏览器直听](https://keanji-x.github.io/bellbird/audio/rainy_alley.mp3) · [🎬 同步字幕](https://keanji-x.github.io/bellbird/?track=1#listen) |
| **《云海剑鸣》**（45s） | 清朗男播音 · 东方武侠 | 咬字利落、气口明快、画面感十足 | [▶ 浏览器直听](https://keanji-x.github.io/bellbird/audio/cloud_sword.mp3) · [🎬 同步字幕](https://keanji-x.github.io/bellbird/?track=2#listen) |
| **Harbor Dawn / Autumn Letters / Midnight Call** | 英文原声 · 48 kHz Studio | 48 kHz 高频空气感清晰、长句自然 | [▶ Harbor](https://keanji-x.github.io/bellbird/audio/en-harbor.mp3) · [▶ Autumn](https://keanji-x.github.io/bellbird/audio/en-autumn.mp3) · [▶ Midnight](https://keanji-x.github.io/bellbird/audio/en-midnight.mp3) · [🎬 EN](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen) |

---

## 设备支持与安装

<!-- support:start -->
仅支持下表列出的骁龙芯片，从小米 14 同代的骁龙 8 Gen 3 起。骁龙 8 Gen 2 及更早型号不支持。

先下载主程序，再从同一列选一个模型包。测试版可能无法直接降级。 [安装指南](https://keanji-x.github.io/bellbird/download.html?lang=zh)

| 下载 | 实测机型 | [稳定版](https://github.com/keanji-x/bellbird/releases/tag/v0.2.2) | [测试版](https://github.com/keanji-x/bellbird/releases/tag/v0.3.0-rc.1) |
|---|---|---|---|
| 高通主程序 |  | [↓ v0.2.2 · 44.44 MB](https://github.com/keanji-x/bellbird/releases/download/v0.2.2/bellbird-v0.2.2-qcom-arm64.apk) | [↓ v0.3.0-rc.1 · 44.53 MB](https://github.com/keanji-x/bellbird/releases/download/v0.3.0-rc.1/bellbird-v0.3.0-rc.1-qcom-arm64.apk) |
| Snapdragon 8 Gen 3 (SM8650 / SM8650Q) | [联想 TB710FU](https://github.com/keanji-x/bellbird/issues/17) | [↓ v1 · 1.61 GB](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8gen3-v75.apk) | [↓ v4-rc.1 · 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8gen3-v75.apk) |
| Snapdragon 8 Elite (SM8750) | 小米 15 ✓ | [↓ v1 · 1.68 GB](https://github.com/keanji-x/bellbird/releases/download/model-v1/bellbird-model-v1-sd8elite-v79.apk) | [↓ v4-rc.1 · 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8elite-v79.apk) |
| Snapdragon 8 Elite Gen 5 (SM8850) |  |  | [↓ v4-rc.1 · 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8eliteg5-v81.apk) |

✓ 仅表示该机型有历史验证记录。测试版均待真机验证。
<!-- support:end -->

### 快速开始

1. 先装主程序，再装模型包。模型包没有桌面图标。
2. 打开 Bellbird，在 Android 系统设置里将它设为首选文字转语音引擎。
3. 在阅读器里选择系统朗读，打开一本书试听。

## 核心亮点

- **极致自然的 48 kHz 广播级人声。** 告别机械电子音——`2.0B` 语音大模型原生理解语境，端侧直出 48 kHz 高解析度人声，音色稳如磐石、气口停顿自然，听长篇小说久听不累。
- **随心克隆与创建角色。** 导入几秒钟参考音频即可在手机本地克隆任意声音，也可以直接用文字描述“捏”出新声线并保存到专属角色库，给不同的书配上最贴合的播讲声音。
- **后台稳播、零泄漏、100% 离线。** 纯原生 Kotlin 服务在后台静默接管安卓系统朗读（阅读/Legado、静读天下等），息屏连听 2 小时零卡顿，停播即回落至 `0.15 W` 零后台耗电；全程 **100% 离线、零 `INTERNET` 权限**。

---

## 关键真机数据（小米 15 · 历史测试 `B=1` Full-NPU）

| 指标 | 拔电真机实测结果 |
| :--- | :--- |
| **速度与首包** | **`1.60×` 实时**（`RTF 0.625`）· **`232 ms`** 首包延迟 |
| **内存占用** | 完整 2.0B 模型峰值仅 **`717 MB` RSS**（Slim W4 + 原地 KV 前缀缓存） |
| **语音质量** | SenseVoice 盲测 **`0.00%` CER / `0.00%` 拼音 SER**（0 吞字、0 欠载、48 kHz） |
| **听书功耗** | 阅读（Legado）`1.2×` 熄屏实测 **`3.6–4.4 W`**（约 `21%/h`）· 停播 **`0.15 W`**（零后台泄漏） |


[完整测试条件与实验数据](docs/BENCHMARKS.md) · 不同版本、语速及机型的功耗会有差异。

## 适配计划

- 优先验证骁龙 8 Elite Gen 5 的 NPU 离线朗读与连续播放。
- 调研天玑 9400+ 的 NPU 整句合成可行性。尚未确定发布时间。

## 参与贡献

欢迎按[设备验证指南](docs/AI_ONBOARDING.zh-CN.md)提交真机记录。维护者请参阅[发布规范](docs/RELEASING.md)。

## 整体架构与源码构建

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
| [`docs/`](docs/README.md) | [机型性能表](docs/BENCHMARKS.md)、[APK 打包指南](docs/BUILD_APK.zh-CN.md)、[配置架构](docs/CONFIG_ARCHITECTURE.md)、[NPU 贡献指南](docs/CONTRIBUTING_NPU.zh-CN.md)、[异构架构](docs/HETEROGENEOUS_ARCHITECTURE.md)、[容器格式](docs/QTTS_FORMAT.md) |

```bash
# 1. 运行打包器和 Rust 测试，并交叉编译 arm64 libvoice_engine.so（KleidiAI）
VOICE_BACKEND=kleidiai-backend ./scripts/verify-all.sh

# 2. 打包官方 VoxCPM2 (2.0B) 权重为标准 .qtts 文件
PYTHONPATH=tools/qtts-packer python3 -m qtts_packer.cli pack \
  --input /path/to/VoxCPM2 \
  --output target/models/voxcpm2.qtts

# 3. 环境体检并配置化一键打包 Full-NPU 精简 APK（详见 docs/BUILD_APK.zh-CN.md）
python3 scripts/build-apk.py --profile voxcpm2-npu-v79 --doctor
python3 scripts/build-apk.py --profile voxcpm2-npu-v79

# 4. 编译零权限 Bellbird-Detect.apk 或验收独立 ABI v3 NPU 插件
./tools/detect-app/build.sh
cargo run -p voice-cli -- verify-plugin target/plugins/host/libvoice_plugin_template.so --execute
```

<details>
<summary><strong>开发者与 AI Agent 入口</strong>：新增芯片配置（12 行 PR）、真机 NPU 验收或编写独立加速插件</summary>

- 3 分钟新增芯片配置 / 完整验收与插件开发指南：[`docs/CONTRIBUTING_NPU.zh-CN.md`](docs/CONTRIBUTING_NPU.zh-CN.md)（[English](docs/CONTRIBUTING_NPU.md)）
- 单一芯片注册表：[`crates/voice-hal/soc_registry.toml`](crates/voice-hal/soc_registry.toml)
- 仓库级 AI Agent 规范：[`AGENTS.md`](AGENTS.md)

</details>

---

## 致谢与协议

感谢以下开源模型与底层库：[OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM)、[Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai)。

本项目基于 [Apache License 2.0](LICENSE) 开源。
