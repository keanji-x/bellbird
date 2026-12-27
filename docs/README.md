# Bellbird 开发文档导航

Bellbird 当前聚焦于 **VoxCPM2 2.0B（48 kHz）**、**Ming 3.0 TTS 0.5B**、**ACE Music Flash** 与可选 **0.6B 情感导演模型**的端侧 NPU 离线推理优化，核心原生库 `libvoice_engine.so`（`~1.8 MB`）严守零厂商 SDK 污染，通过 ABI v3 按需加载独立加速器插件，异常时 fail-closed 回退至 Arm KleidiAI CPU。

## 文档索引

| 主题 | 文档 | 说明 |
| :--- | :--- | :--- |
| **目录与分层导航** | [Rust Crates 说明](../crates/README.md) · [离线工具说明](../tools/README.md) | 14-crate 沙漏分层职责，以及导出/打包/探测/评测工具目录地图 |
| **手机适配（AI 领航 / 小白向）** | [AI 领航手册（中文）](AI_ONBOARDING.zh-CN.md) · [AI Playbook (EN)](AI_ONBOARDING.md) | 直接交给任意 AI，一步步完成手机检测、ADB 排障、硬件上报或 12 行 SoC PR |
| **NPU 贡献与插件开发** | [NPU 贡献指南（中文）](CONTRIBUTING_NPU.zh-CN.md) · [Contributing NPU (EN)](CONTRIBUTING_NPU.md) | Level 0 硬件报告、Level 1 真机升格（`scripts/contrib-npu-verify.sh`）、Level 2 ABI v3 独立插件与 `verify-plugin` |
| **配置化打包 APK** | [APK 打包指南（中文）](BUILD_APK.zh-CN.md) · [APK Build Guide (EN)](BUILD_APK.md) | `scripts/build-apk.py` + `build/profiles/`，默认 Full-NPU 精简打包，支持 `--bundle-prosody` 内嵌导演 |
| **真机性能与功耗实测** | [真机基准表](BENCHMARKS.md) · [盲测吞字评测手册](BENCHMARK_DESIGN.md) | 小米 15 / 红米 K60 实测数据与 32 句 SenseVoice 零脑补盲测门禁 |
| **异构 NPU 加速架构** | [异构加速架构](HETEROGENEOUS_ARCHITECTURE.md) | 粗粒度 Stage Trait、ABI v3 契约、`ExecutionProfile`、故障隔离与功耗策略 |
| **端侧工程 Know-How 与避坑录** | [工程 Know-How 与芯片避坑录](ENGINEERING_KNOWHOW.md) · [Apple Silicon / ANE 避坑录](APPLE_ANE_KNOWHOW.md) | 移动 GPU/NPU+GPU 反直觉调优、UMA 内存墙检查单、高通 QNN/ORT 与 Apple Silicon CoreML ANE 实战避坑录 |
| **配置架构与构建档位** | [配置架构文档](CONFIG_ARCHITECTURE.md) | `soc_registry.toml` 真源、`build/profiles/` 分层配置与运行时 `ExecutionProfile` |
| **模型容器与打包规范** | [`.qtts` 容器规范](QTTS_FORMAT.md) · [打包器说明](../tools/qtts-packer/README.md) | 设备无关量化权重布局、64 B 对齐零拷贝 `mmap` 与本机 `.repack` 缓存 |
| **发布与签名流程** | [发布指南](RELEASING.md) | Core APK + 签名 `.bbpack` 发布、`release_catalog.py` 校验与回滚策略 |
| **诊断与回放** | [诊断 v2 规范](DIAGNOSTICS_V2.md) · [播放收口文档](VOICE_CONSOLIDATION.md) | 脱敏诊断报告、自检协议、24/48 kHz 输出与 AIDL 契约 |
| **产品与 UI/UX 架构** | [产品与交互设计](PRODUCT_UX_ARCHITECTURE.md) | 功能主导 UI/UX、能力驱动插槽与分阶段落地计划 |
| **Android 应用与 C-ABI 契约** | [Android 应用说明](../app/README.md) · [冻结 C 头文件](../crates/voice-contract/include/voice_engine.h) | 纯原生 `BellbirdTtsService`、单页 Flutter 界面、角色编辑器与冻结 6-API 契约 |
| **Apple（macOS → iOS）SwiftUI 架构** | [Apple SwiftUI 架构宪法](APPLE_SWIFT_ARCHITECTURE.md) | 原生 Swift/SwiftUI Infinity FM 架构、红线 A1–A8、`apple/` 目录拓扑与 PR-0–PR-4 交付路线图 |

## 无模型权重快速本地检查

在仓库根目录执行以下命令即可验证 Rust 内核、芯片注册表同步与最小 ABI v3 模板插件（无需下载大模型权重）：

```bash
git diff --exit-code -- crates/voice-contract/
python3 scripts/gen_soc_arches_header.py --check
python3 scripts/release_catalog.py --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p voice-probe
PYTHONPATH=tools/qtts-packer pytest -q \
  tools/qtts-packer/tests \
  tools/qnn-locdit-export/test_compile_htp_offline.py \
  tools/qnn-locdit-export/test_model_recipe.py \
  tools/qnn-locdit-export/test_lm_prefill.py \
  tools/qnn-locdit-export/test_export_common.py \
  scripts/tests \
  tools/ming-export/test_ming_export.py \
  tools/litert-export/test_export_ming_litert.py \
  tools/ace-flash/npu/tests/test_pack_ace_qtts.py \
  tools/ace-flash/npu/tests/test_vk_decoder.py
```

交叉编译 Android `arm64-v8a` 真实推理库（需提前安装 Rust `aarch64-linux-android` 目标与 Android NDK r29）：

```bash
VOICE_BACKEND=kleidiai-backend bash scripts/build-android.sh
```
