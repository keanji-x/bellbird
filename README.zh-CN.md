https://github.com/user-attachments/assets/8f326193-6045-4f1c-9a50-25696c115630

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/"><strong>在线试听体验 ↗</strong></a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/#ios-waitlist">iOS 版预约 ↗</a> &nbsp;|&nbsp; <a href="https://qm.qq.com/q/mgUYvN2wpi">QQ 交流群：1011740043 ↗</a>
</p>

# Bellbird

**把最好的 AI 音频大模型，装进你的手机。**

Bellbird 是一款开源、极速的 Android 离线 AI 音频引擎，让多款前沿音频大模型在手机 NPU 上原生流畅运行，自由组合朗读、克隆与音乐等极致声音体验。

| 模型 | 能力 | 特点 |
|---|---|---|
| **VoxCPM2 2.0B** | 语音朗读 · 声音克隆 | 48 kHz 高表现力、多语言 |
| **Ming 3.0 TTS 0.5B** | 语音朗读 | `< 2W` 超低功耗，长时听书 |
| **ACE Flash** | 音乐生成 | 写词成歌与离线电台（Infinity FM） |

*更多模型正在路上。*

配上一套致敬博朗工业美学的极简界面——随当前模型自然变形，切到朗读就是听书机，切到音乐就是口袋收音机：

- **在熟悉的阅读器里听书**：接入 Android 系统朗读，适配 Reed、阅读（Legado）、静读天下，熄屏照常听。
- **自由创造音色**：几秒录音克隆声音，或用文字描述捏出新角色。
- **写词就能唱的离线音乐**：切到 Infinity FM，写几句词，手机本地就能直接唱给你听。

[▶ 试听《秋风旧信》](https://keanji-x.github.io/bellbird/?track=0#listen)

## 下载与安装

<!-- support:start -->
支持高通骁龙 5 代旗舰（v85 / v81 / v79 / v75 / v73，骁龙 8 Gen 2 及以上，QAIRT 2.53.0），并通过内置 LiteRT v2.5.0 实验性支持联发科天玑 / Google Tensor NPU；不支持 v69（8+/8 Gen 1 及更早）与纯 CPU 通用包。 [安装指南 ↗](https://keanji-x.github.io/bellbird/download.html?lang=zh)

1. **安装 1 个高通多架构主程序 APK。** [下载最新版 APK ↗](https://github.com/keanji-x/bellbird/releases/latest)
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

**快速上手**　安装主程序 APK，打开 Bellbird 在应用内选源下载或本地导入签名 `.bbpack` 模型，随时免重启切换不同音频模型；听书时将 Bellbird 设为系统首选朗读引擎，再到阅读器里选择「系统朗读」即可。

正在用 iPhone？[预约 iOS TestFlight 体验 ↗](https://keanji-x.github.io/bellbird/#ios-waitlist)。

## 试听

以下片段由小米 15 在本地生成，点击可听原声并查看同步字幕。

[秋风旧信 · 温柔旁白](https://keanji-x.github.io/bellbird/?track=0#listen)　·　[夜色青石街 · 悬疑](https://keanji-x.github.io/bellbird/?track=1#listen)　·　[云海剑鸣 · 武侠](https://keanji-x.github.io/bellbird/?track=2#listen)　·　[英文试听](https://keanji-x.github.io/bellbird/en.html)

**音色使用提示**　请使用自己的录音或已获授权的声音，避免模仿可识别的真人。分享或商用前，请确认作品和音色的授权范围。

## 反馈与适配

遇到断音、加载失败或朗读异常时，请注明手机型号、系统版本、Core 主程序版本、`.bbpack` 模型 ID 与版本，以及使用的阅读器和倍速。提交前请移除个人信息和私人书稿。

[反馈问题](https://github.com/keanji-x/bellbird/issues/new?template=bug_report.yml)　·　[提交设备记录](https://github.com/keanji-x/bellbird/blob/main/docs/AI_ONBOARDING.zh-CN.md)　·　[QQ 交流群：1011740043 ↗](https://qm.qq.com/q/mgUYvN2wpi)

<details>
<summary>硬件兼容与权限说明</summary>

- **高通骁龙（内置 QAIRT `2.53.0`）**：支持具备原生 `W4A16` 的 5 代旗舰——`v85`（骁龙 8 Elite Gen 6 / Extreme，如小米 18 系列 `SM8950`/`SM8975`）、`v81`（骁龙 8 Elite Gen 5）、`v79`（骁龙 8 至尊版，已验证）、`v75`（骁龙 8 Gen 3，已双真机验证）与 `v73`（骁龙 8 Gen 2）。骁龙 8s Gen 3/4 与 7+ Gen 3 因 `v73` HTP 缺原生 FP16（报 `3110`）维持 `detect_only`；不支持 `v69`（骁龙 8+/8 Gen 1 及更早）与纯 CPU 通用包。
- **联发科天玑 / Google Tensor（实验性）**：同包集成 Google **LiteRT `v2.5.0`** ABI v3 插件，为 **Ming 3.0 TTS 0.5B** 提供强校验端侧 NPU 推理（如天玑 9400+ `MT6991` 与 Pixel Tensor，绝不静默回退 CPU）。
- **网络与隐私**：主程序 `INTERNET` 权限仅用于拉取 `models.json` 与下载 Ed25519 签名 `.bbpack` 模型，文本与音频留在设备本地；`Bellbird-Detect.apk` 保持 0 权限（无 `INTERNET`）。

</details>

## 开发与许可

Android 服务接入系统朗读，Rust 引擎负责端侧音频推理，可选 ABI v3 插件提供 NPU 加速。GitHub Releases **仅分发 APK**（1 个高通多架构 Core APK + `Bellbird-Detect.apk` + `SHA256SUMS.txt`），GitHub Pages 托管静态站点与轻量 `models.json`，Ed25519 签名 `.bbpack` 模型与 `models.json` 由 [国内站 ModelScope](https://modelscope.cn/models/KeanjiX/bellbird) 和 [国际站 Hugging Face](https://huggingface.co/xiejiann/bellbird) 分发。

[从源码构建](https://github.com/keanji-x/bellbird/blob/main/docs/BUILD_APK.zh-CN.md)　·　[引擎架构](https://github.com/keanji-x/bellbird/blob/main/docs/HETEROGENEOUS_ARCHITECTURE.md)　·　[适配新芯片](https://github.com/keanji-x/bellbird/blob/main/docs/CONTRIBUTING_NPU.zh-CN.md)

感谢 [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM)、[InclusionAI Ming](https://github.com/inclusionAI/Ming)、[ACE-Step](https://github.com/ace-step/ACE-Step) 和 [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai)。

**许可说明：** 底层 Rust 推理引擎（含 Apple CoreML/ANE 核心 `voice-apple-coreml` 与 `voice-ios`）、ABI v3 NPU 插件、工具链与脚本（`crates/`、`plugins/`、`tools/`、`scripts/`）采用 [Apache 2.0](https://github.com/keanji-x/bellbird/blob/main/LICENSE) 开源许可；Bellbird Android/Flutter 客户端应用（`app/`）采用 [PolyForm Noncommercial 1.0.0](https://github.com/keanji-x/bellbird/blob/main/app/LICENSE)（见 [app/NOTICE](https://github.com/keanji-x/bellbird/blob/main/app/NOTICE)）——欢迎个人学习、修改及自行编译 APK 在本人设备上使用，但未经许可不得用于商业用途或重新打包上架应用商店。原生 Apple（macOS/iOS）商业客户端在独立私有仓库维护。品牌名称与图标版权见 [TRADEMARKS.md](https://github.com/keanji-x/bellbird/blob/main/TRADEMARKS.md)。（添加 `app/LICENSE` 之前的历史提交保持原有许可不变。）
