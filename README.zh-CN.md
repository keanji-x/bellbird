https://github.com/user-attachments/assets/77ac439b-33ad-436b-aca7-c312dbc2bb0a

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/"><strong>在线试听体验 ↗</strong></a>
</p>

# Bellbird

**让每一本书，都娓娓道来。**

Bellbird 是一款开源的 Android 朗读引擎，语音推理 100% 离线运行，用 VoxCPM2 在手机上合成语音。主程序的 `INTERNET` 权限仅用于拉取模型清单（`models.json`）和下载模型，零遥测，正文与音频永不离开设备。（`Bellbird-Detect.apk` 与纯数据模型包仍保持 0 权限 / 无 `INTERNET`。）

- **自然流畅的旁白与对白。** VoxCPM2 拥有 20 亿参数，能读出叙述中的停顿和对话里的语气变化。
- **在熟悉的阅读器里听小说。** Bellbird 支持 Android 系统 TTS，可接入 Reed、阅读（Legado）、静读天下等阅读器，熄屏也能接着听。
- **克隆音色，或用文字捏音色。** 用自己的录音克隆声音，也可以写一句「温暖的女声，语速稍慢，像在讲睡前故事」，设计喜欢的音色。

[▶ 试听《秋风旧信》](https://keanji-x.github.io/bellbird/?track=0#listen)

## 下载与安装

<!-- support:start -->
支持下表芯片，从骁龙 8 Gen 3（小米 14）起。更早型号暂不支持。 [安装指南 ↗](https://keanji-x.github.io/bellbird/download.html?lang=zh)

1. **安装 Android 主程序。** [下载 44.5 MB APK](https://github.com/keanji-x/bellbird/releases/download/v0.3.0-rc.2/bellbird-v0.3.0-rc.2-qcom-arm64.apk)
2. **按芯片安装一个模型包。**

| 芯片 | 机型记录 | 模型包 |
|---|---|---|
| 骁龙 8 Gen 3 | 🟡 联想 TB710FU | [↓ 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8gen3-v75.apk) |
| 骁龙 8 至尊版 | 🟢 小米 15 | [↓ 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8elite-v79.apk) |
| 骁龙 8 Elite Gen 5 |  | [↓ 1.62 GB](https://github.com/keanji-x/bellbird/releases/download/model-v4-rc.1/bellbird-model-v4-rc.1-sd8eliteg5-v81.apk) |

🟢 项目实测　🟡 社区反馈　·　当前版本待验证
<!-- support:end -->

**开始听书**　打开 Bellbird，将它设为系统首选朗读引擎，再到阅读器里选择「系统朗读」。

## 试听

以下片段由小米 15 在本地生成，点击可听原声并查看同步字幕。

[秋风旧信 · 温柔旁白](https://keanji-x.github.io/bellbird/?track=0#listen)　·　[夜色青石街 · 悬疑](https://keanji-x.github.io/bellbird/?track=1#listen)　·　[云海剑鸣 · 武侠](https://keanji-x.github.io/bellbird/?track=2#listen)　·　[英文试听](https://keanji-x.github.io/bellbird/en.html)

**音色使用提示**　请使用自己的录音或已获授权的声音，避免模仿可识别的真人。分享或商用前，请确认作品和音色的授权范围。

## 反馈与适配

遇到断音、加载失败或朗读异常时，请注明手机型号、系统版本、主程序和模型包版本，以及使用的阅读器和倍速。提交前请移除个人信息和私人书稿。

[反馈问题](https://github.com/keanji-x/bellbird/issues/new?template=bug_report.yml)　·　[提交设备记录](https://github.com/keanji-x/bellbird/blob/main/docs/AI_ONBOARDING.zh-CN.md)

近期优先验证骁龙 8 Elite Gen 5 的连续朗读。天玑 9400+ 仍在调研，暂无可用模型包。

## 开发与许可

Android 服务接入系统朗读，Rust 引擎负责语音合成，可选插件提供 NPU 加速。主程序和模型包独立构建。

[从源码构建](https://github.com/keanji-x/bellbird/blob/main/docs/BUILD_APK.zh-CN.md)　·　[引擎架构](https://github.com/keanji-x/bellbird/blob/main/docs/HETEROGENEOUS_ARCHITECTURE.md)　·　[适配新芯片](https://github.com/keanji-x/bellbird/blob/main/docs/CONTRIBUTING_NPU.zh-CN.md)

感谢 [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) 和 [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai)。Bellbird 代码采用 [Apache 2.0](https://github.com/keanji-x/bellbird/blob/main/LICENSE) 许可。
