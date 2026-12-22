# 手机硬件适配与 NPU 贡献指南

**简体中文** · [English](CONTRIBUTING_NPU.md)

Bellbird 当前聚焦于 **2.0B VoxCPM2（48 kHz）** 模型的端侧 NPU 深度优化，核心引擎 `libvoice_engine.so`（`~1.8 MB`）严守**零厂商 NPU SDK 污染**原则，将多设备与跨厂商加速支持拆分为**三级渐进式贡献通道**——即使没有电脑或 ADB，只要有一台安卓手机就能参与贡献。

> **🤖 懒人模式（直接扔给 AI 帮你做）：** 不想自己翻教程、装 ADB 或研究配置？直接把 [`docs/AI_ONBOARDING.zh-CN.md`](AI_ONBOARDING.zh-CN.md)（raw 链接：`https://raw.githubusercontent.com/keanji-x/bellbird/main/docs/AI_ONBOARDING.zh-CN.md`）扔给任意 AI（豆包 / DeepSeek / ChatGPT / Claude / Cursor / Claude Code / Codex / Antigravity），AI 会全程带你一步步做完！如果 AI 打不开链接，点开手册复制全文发给它即可。

---

## 30 秒判断：我的手机需要提 Issue 还是提 PR？

Bellbird 按 **SoC 芯片型号**（`crates/voice-hal/soc_registry.toml`）而非单个手机型号匹配。先在手机上运行 `Bellbird-Detect.apk`，对照表格中的 `Registry Match` 与 `Qualcomm FastRPC` 两行即可：

| `Bellbird-Detect.apk` 显示结果 | 推荐操作 | 所需成本 |
| :--- | :--- | :--- |
| `matched_id` 已命中，且 `dlopen(libcdsprpc.so)=ok` | 提一个 **[设备硬件报告 Issue](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml)** 即可（无需改代码，帮我们确认该品牌 ROM 未封禁 FastRPC） | ~1 分钟，仅需手机 |
| `matched_id=none`，或 `soc0/soc_id` 尚未补全 | 提设备硬件报告 Issue，**或**直接提 1 个文件、约 12 行的 `soc_registry.toml` PR | ~3 分钟，改 1 个文件 |
| `status=detect_only` / `compat`，想升格为 `verified` | 按下方 Level 1 跑通 `scripts/contrib-npu-verify.sh` 并附实机报告提 PR | 需电脑 + ADB + 编译图包 |

---

## Level 0 · 零电脑提交设备档案（`Bellbird-Detect.apk`）

**适合人群：** 任意安卓手机用户（骁龙 8/8s/7 系、天玑、Exynos、Tensor、麒麟等均可）。
**硬性保障：** 仅需手机（无需电脑/ADB、不内置模型、**0 权限 / 无 `INTERNET` 权限**、不采集 IMEI / Android ID / 序列号 / MAC）。

1. 直接下载安装 **[`Bellbird-Detect.apk`（v0.2.0 直链）](https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk)**（[发布页与 SHA-256](https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0)，或按下方命令自行编译）。它的独立包名是 `io.bellbird.detect`，不会覆盖你手机上原有的 Bellbird 主应用（`io.bellbird.tts`）。
2. 点击 **运行硬件检测**（英文系统为 `Run Hardware Detect`，约 2 秒完成）。所有原生驱动探测（`dlopen(libcdsprpc.so)`、`ANeuralNetworks`、`Vulkan` 及 2 秒 KleidiAI 微基准）均运行在独立的 `:probe` 同 UID 隔离进程中并配看门狗，即使 OEM 驱动异常也不会拖崩界面。结果中出现 `denied` 或 `not_found` 完全正常（不是报错），原样复制即可。
3. 核对页面上的脱敏预览确认无隐私信息。
4. 点击 **复制报告**（`Copy MD`，含 Markdown + 折叠 JSON；或点 **导出 JSON** 保存 `bellbird-device-report.json`），打开 **[Device Hardware Report](https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml)** 表单直接粘贴提交。

### 从源码构建 `Bellbird-Detect.apk`

```bash
export ANDROID_SDK_ROOT=/path/to/android-sdk
export ANDROID_NDK_HOME=/path/to/android-ndk-r29
export JAVA_HOME=/path/to/jdk-17
./tools/detect-app/build.sh
# 产物：target/detect-dist/Bellbird-Detect.apk (<= 5 MiB, 0 权限, 16 KB 页对齐)
```

---

## 3 分钟新增一款芯片配置（抄作业 PR 模板）

新增未收录的 SoC 只需编辑 **`crates/voice-hal/soc_registry.toml`** 这 **1 个文件**。新条目默认以 `status = "detect_only"` 入库：`Bellbird-Detect.apk` 和 `voice-cli probe-device` 会立刻识别它，但运行时引擎保持安全 fail-closed 回退 CPU，直到通过 Level 1 实机验证再升格为 `verified`。

### 示例 A：新增高通骁龙芯片（`detect_only`）

```toml
[[soc]]
id = "sm8735"
vendor = "qualcomm"
marketing_name = "Snapdragon 8s Gen 4"
model_tokens = ["SM8735"]      # 取自报告里的 ro.soc.model / soc0/machine，必须全大写 ASCII
soc_ids = []                   # 仅填写经真机 Bellbird-Detect 或 Linux qcom,ids.h 核实的数字，否则留空 []
qnn_soc_model = 0              # QNN 离线编译器 soc_model，未登记填 0
backend = "qnn"
target_tag = "qnn:v73"         # 必须对应文件中已有的 [[hexagon_arch]]
hexagon_arch = 73
status = "detect_only"
```

### 示例 B：新增非高通芯片（联发科天玑 / Exynos / Tensor，`detect_only`）

```toml
[[soc]]
id = "mt6991"
vendor = "mediatek"
marketing_name = "Dimensity 9400"
model_tokens = ["MT6991"]      # 取自报告里的 ro.soc.model，必须全大写 ASCII
soc_ids = []                   # 非高通芯片必须留空 []（待对应厂商数字 ID 解析器就绪后开放）
qnn_soc_model = 0              # 非 qnn 后端必须填 0
backend = "litert"             # 小写 ASCII 后端名（如 litert / vulkan / neuron）
target_tag = "litert:npu"      # 小写 ASCII <backend>:<tag>
hexagon_arch = 0               # 非 qnn 后端必须填 0
status = "detect_only"
```

### 提 PR 前本地一键校验

```bash
# 仅当你新增了全新的 [[hexagon_arch]]（例如 v83）时，才需要先运行 --write 同步 C 头文件：
# python3 scripts/gen_soc_arches_header.py --write

python3 scripts/gen_soc_arches_header.py --check
cargo test -p voice-hal --features device-probe
```

提 PR 时 GitHub Actions CI 会自动复检上述门禁以及 `crates/voice-contract/` 零改动红线。

---

## Level 1 · 真机 NPU 完整验证与升格（`scripts/contrib-npu-verify.sh`）

**适合人群：** 有电脑 + ADB + 离线编译子图包，希望将 `detect_only` / `compat` 芯片实测升格为 `verified` 的贡献者。

1. 连接 arm64-v8a 手机并运行自动化验证脚本（脚本严拒静默回退 `CpuOnly`）：
   ```bash
   ./scripts/contrib-npu-verify.sh \
     --qtts /path/to/voxcpm2.qtts \
     --plugin-dir /path/to/plugin_and_graphs_dir \
     --out-dir ./npu-verify-out
   ```
2. 在 PR 中附上：
   - 手机实跑的 `Bellbird-Detect.apk` 报告（真实 `untrusted_app` 沙箱）
   - `./npu-verify-out/verify-summary.md` 与 `device-report-shell.json`（含 `TTFA / RTF / Peak RSS / SNR vs CPU / SenseVoice CER`）
3. 将 `crates/voice-hal/soc_registry.toml` 对应条目的 `status` 升格为 `"verified"`（并补录真机核实的 `soc_ids`），跑完本地校验即可提交 PR。

> **排障提示（Android 17 与 HyperOS）：**
> - **Android 17（API 37）NPU 调度限制**：在 Android 17 设备上，直接通过 `adb shell` 运行 `voice-cli` 调用 QNN NPU 可能被系统 NPU 调度器拒绝（如报 `QNN_DEVICE_ERROR_INVALID_CONFIG`），不一定意味着图或插件不兼容。建议在前台 Activity 语境（正式安装的 App 或带前台 Activity 的测试探针）下交叉验证以区分调度限制与图/插件问题；后续 `scripts/contrib-npu-verify.sh` 计划补充前台验证模式。
> - **HyperOS 后台冻结（`PowerKeeper`）**：若切到阅读器后台朗读数秒后停止推进，且 `logcat` 中对应 `io.bellbird.tts` 进程出现 `freezeUid SUCCESS ... reason=tobg`，通常属于 HyperOS 后台冻结而非模型或 NPU 崩溃。请在系统「应用信息 → Bellbird」中开启 **自启动**，并将 **省电策略 / 后台运行** 设为 **无限制** 后复测。

---

## Level 2 · 独立 NPU 后端插件 PR（ABI v3）

**适合人群：** 希望零侵入新增跨厂商加速后端（`libvoice_plugin_<backend>.so`，如 LiteRT / Vulkan / 联发科 Neuron / 华为等）的开发者。

### 4 条不可突破的架构红线
1. **冻结核心契约**：`crates/voice-contract/`（6-API、11 个 `voice_*` C-ABI 符号 + `bellbird_stream_enable_audiobook`）**0 行改动**。
2. **核心库零厂商 SDK 污染**：`libvoice_engine.so` 仅依赖 Bionic 系统库，保持 16 KB 页对齐，通过 `crates/voice-hal/include/voice_accel_plugin.h`（ABI v3，`*_v3` 六符号 + `dladdr` 同 DSO 归属校验）懒加载插件。
3. **纯单步静态张量图执行器**：扩散调度（`Sway / CFG-Zero* / Euler`）全部收口在 Rust，插件只同步执行单步静态图计算。
4. **始终 fail-closed**：未知/冲突硬件信号、错配 `target_tag`、缺失/错配 `accel_bundle_manifest.json` 或运行期异常一律安全失败，交由宿主回退 CPU。

### 开发与合规验收流程
1. 复制 `plugins/voice-plugin-template/`（≤200 行 C++17 最小可编译模板）到 `plugins/voice-plugin-<backend>/`（开启 `-Wall -Wextra -Werror`、`-fvisibility=hidden`、16 KB 页对齐）。
2. 先执行零代码执行的静态 ELF64 / 16 KB / ABI v3 符号审计：
   ```bash
   cargo run -p voice-cli -- verify-plugin /path/to/libvoice_plugin_<backend>.so
   ```
3. 在无凭据、断网的隔离环境或目标设备上执行逐用例独立进程动态验收（`--execute`）：
   ```bash
   cargo run -p voice-cli -- verify-plugin /path/to/libvoice_plugin_<backend>.so --execute
   ```
4. 通过工作区全部门禁（`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test`、`python3 scripts/gen_soc_arches_header.py --check`、Android 构建与 Kotlin 单测）。
