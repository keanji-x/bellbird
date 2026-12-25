https://github.com/user-attachments/assets/77ac439b-33ad-436b-aca7-c312dbc2bb0a

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/"><strong>在线试听体验 ↗</strong></a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/#ios-waitlist">iOS 版预约 ↗</a>
</p>

# Bellbird

**让每一本书，都娓娓道来。**

Bellbird 是一款开源的 Android 朗读引擎，语音推理 100% 离线运行于手机 NPU，支持 **VoxCPM2 2.0B**（48 kHz 高表现力朗读与零样本音色克隆）和 **`< 2W` 超低功耗 Ming 3.0 TTS 0.5B**（20 子图全 NPU，小米 15 外放实测整机功耗低至 `1.81–1.95 W`），支持应用内免重启热重载切换与端侧 NPU 跑分。主程序的 `INTERNET` 权限仅用于拉取轻量模型清单（`models.json`）和下载 Ed25519 签名 `.bbpack` 模型，零遥测，正文与音频永不离开设备。（`Bellbird-Detect.apk` 保持 0 权限 / 无 `INTERNET`。）

- **旗舰质感 + `< 2W` 超低功耗双模型。** 可在应用内免重启一键切换 **VoxCPM2 2.0B**（48 kHz 旁白、对白与音色克隆）与 **Ming 3.0 TTS 0.5B**（20 子图全 NPU，长时听书不发烫）。
- **在熟悉的阅读器里听小说。** 支持 Android 系统 TTS，可接入 Reed、阅读（Legado）、静读天下等阅读器，熄屏也能接着听。
- **克隆音色，还能「不服跑个分」。** 用自己的录音克隆声音或用文字描述捏音色，并内置模型级端侧 **NPU 跑分**（实测 RTF、TTFB、吞吐速率与峰值内存）。
- **单 Core APK + 应用内直下签名 `.bbpack`。** 只需装 1 个主程序，自动识别芯片匹配模型，支持国内 ModelScope / 国际 Hugging Face 前台断点续传，以及 Android 11+ 单文件本地导入。

[▶ 试听《秋风旧信》](https://keanji-x.github.io/bellbird/?track=0#listen)

## 下载与安装

<!-- support:start -->
支持高通骁龙 5 代旗舰（v85 / v81 / v79 / v75 / v73，骁龙 8 Gen 2 及以上，QAIRT 2.53.0），并通过内置 LiteRT v2.5.0 实验性支持联发科天玑 / Google Tensor NPU；不支持 v69（8+/8 Gen 1 及更早）与纯 CPU 通用包。 [安装指南 ↗](https://keanji-x.github.io/bellbird/download.html?lang=zh)

1. **安装 1 个高通多架构主程序 APK。** [下载 61.4 MB APK](https://github.com/keanji-x/bellbird/releases/download/v0.4.1/bellbird-v0.4.1-qcom-arm64.apk)
2. **打开 Bellbird，在全屏模型页选源直下 `.bbpack`。** 支持 [国内站 ModelScope](https://modelscope.cn/models/KeanjiX/bellbird)、[国际站 Hugging Face](https://huggingface.co/xiejiann/bellbird) 或本地文件夹导入。

| 芯片 | 架构 | 机型记录 | 模型状态 |
|---|---|---|---|
| 骁龙 8 Elite Gen 6 / 骁龙 8 Elite Extreme Gen 6 | `v85` |  | 应用内直下 .bbpack |
| 骁龙 8 Elite Gen 5 | `v81` |  | 应用内直下 .bbpack |
| 骁龙 8 至尊版 | `v79` | 🟢 小米 15 | 应用内直下 .bbpack |
| 骁龙 8 Gen 3 | `v75` | 🟢 小米 14 Pro / 联想 TB710FU | 应用内直下 .bbpack |
| 骁龙 8 Gen 2 | `v73` |  | 应用内直下 .bbpack |

🟢 项目实测　🟡 社区反馈
<!-- support:end -->

**开始听书**　安装 `v0.4.0` 主程序 APK，打开 Bellbird 在应用内选源下载 `.bbpack` 模型（国内站 ModelScope / 国际站 Hugging Face / 本地单文件或文件夹导入），将 Bellbird 设为系统首选朗读引擎，再到阅读器里选择「系统朗读」。

正在用 iPhone？[预约 iOS TestFlight 体验 ↗](https://keanji-x.github.io/bellbird/#ios-waitlist)。

## 试听

以下片段由小米 15 在本地生成，点击可听原声并查看同步字幕。

[秋风旧信 · 温柔旁白](https://keanji-x.github.io/bellbird/?track=0#listen)　·　[夜色青石街 · 悬疑](https://keanji-x.github.io/bellbird/?track=1#listen)　·　[云海剑鸣 · 武侠](https://keanji-x.github.io/bellbird/?track=2#listen)　·　[英文试听](https://keanji-x.github.io/bellbird/en.html)

**音色使用提示**　请使用自己的录音或已获授权的声音，避免模仿可识别的真人。分享或商用前，请确认作品和音色的授权范围。

## 反馈与适配

遇到断音、加载失败或朗读异常时，请注明手机型号、系统版本、Core 主程序版本、`.bbpack` 模型 ID 与版本，以及使用的阅读器和倍速。提交前请移除个人信息和私人书稿。

[反馈问题](https://github.com/keanji-x/bellbird/issues/new?template=bug_report.yml)　·　[提交设备记录](https://github.com/keanji-x/bellbird/blob/main/docs/AI_ONBOARDING.zh-CN.md)

当前支持具备原生 `W4A16` 的高通骁龙 5 代旗舰芯片（内置 **QAIRT `2.53.0`**）：**`v85`**（骁龙 8 Elite Gen 6 / Extreme，如小米 18 系列 `SM8950`/`SM8975`）、**`v81`**（骁龙 8 Elite Gen 5）、**`v79`**（骁龙 8 至尊版，已验证）、**`v75`**（骁龙 8 Gen 3，已双真机验证）与 **`v73`**（骁龙 8 Gen 2；骁龙 8s Gen 3/4 与 7+ Gen 3 仍保持 `detect_only`——经 QAIRT 2.53.0 实证其 `v73` HTP 缺少原生 FP16 支持，报 `3110` 错误，无法加载当前 FP16/混合精度 `v73` 模型包，需后续独立纯整数 QDQ 导出）。明确不支持 **`v69`**（骁龙 8+/8 Gen 1 及更早，缺少原生 `W4A16`）与纯 CPU 通用分发包。针对 **联发科天玑**（如天玑 9400+ `MT6991`）与 **Google Pixel Tensor**，`v0.4.0` 首次同包集成 Google **LiteRT `v2.5.0`** ABI v3 插件，提供 **Ming 3.0 TTS 0.5B 实验性端侧 NPU 推理**（强校验绝不静默退回 CPU，欢迎机友众测反馈）。完整版本说明见 [v0.4.0 发版档案](docs/releases/v0.4.0.md)。

## 开发与许可

Android 服务接入系统朗读，Rust 引擎负责语音合成，可选 ABI v3 插件提供 NPU 加速。GitHub Releases **仅分发 APK**（1 个高通多架构 Core APK + `Bellbird-Detect.apk` + `SHA256SUMS.txt`），GitHub Pages 托管静态站点与轻量 `models.json`，Ed25519 签名 `.bbpack` 模型与 `models.json` 由 [国内站 ModelScope](https://modelscope.cn/models/KeanjiX/bellbird) 和 [国际站 Hugging Face](https://huggingface.co/xiejiann/bellbird) 分发。

[从源码构建](https://github.com/keanji-x/bellbird/blob/main/docs/BUILD_APK.zh-CN.md)　·　[引擎架构](https://github.com/keanji-x/bellbird/blob/main/docs/HETEROGENEOUS_ARCHITECTURE.md)　·　[适配新芯片](https://github.com/keanji-x/bellbird/blob/main/docs/CONTRIBUTING_NPU.zh-CN.md)

感谢 [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) 和 [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai)。

**许可说明：** 底层 Rust 推理引擎、ABI v3 NPU 插件、工具链与脚本（`crates/`、`plugins/`、`tools/`、`scripts/`）采用 [Apache 2.0](https://github.com/keanji-x/bellbird/blob/main/LICENSE) 开源许可；Bellbird 客户端应用（`app/`，含 Flutter 界面、Android 壳及后续 iOS 壳）采用 [PolyForm Noncommercial 1.0.0](https://github.com/keanji-x/bellbird/blob/main/app/LICENSE)（见 [app/NOTICE](https://github.com/keanji-x/bellbird/blob/main/app/NOTICE)）——欢迎个人学习、修改及自行编译 APK/IPA 在本人设备上使用，但未经许可不得用于商业用途或重新打包上架应用商店。品牌名称与图标版权见 [TRADEMARKS.md](https://github.com/keanji-x/bellbird/blob/main/TRADEMARKS.md)。（添加 `app/LICENSE` 之前的历史提交保持原有许可不变。）
