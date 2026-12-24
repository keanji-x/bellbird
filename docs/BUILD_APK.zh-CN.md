# 配置化打包 Bellbird Android APK 指南

**简体中文** · [English](BUILD_APK.md)

Bellbird 提供统一的**配置驱动打包工具 `scripts/build-apk.py`** 与声明式 TOML 配置（`build/profiles/*.toml`），支持人类开发者和 AI Agent 一条命令完成编译、ABI v3 插件审计、清单绑定、签名、16 KB 校验与推机。

---

## 打包全链路总览

```text
build/profiles/<profile>.toml   （+ 可选本机 build/local.toml [gitignored] + CLI 覆盖）
              │
              ▼  python3 scripts/build-apk.py --profile <id> ...
  [0] 体检 --doctor             零副作用检查 SDK/NDK/Flutter/JDK、签名、.qtts 指纹/克隆能力、HTP IR、ADB
  [1] 核心原生引擎              libvoice_engine.so + libvoice_jni.so（16 KB 对齐、冻结 C-ABI）
  [2] ABI v3 NPU 插件           自动编译 plugins/voice-plugin-qnn/build.sh + voice-cli verify-plugin 审计
  [3] HTP 身份清单绑定          自动读取 .qtts 指纹 -> 生成 accel_bundle_manifest.json（可选自动降 IR<=10）
  [4] 原子化临时暂存            暂存 assets/voxcpm2.qtts + assets/accel/qnn/* + jniLibs（finally 必清理）
  [5] Flutter Release 打包      flutter build apk --release --target-platform android-arm64
  [6] 硬发布门禁                zipalign -P 16 · apksigner（拒 debug 签名）· aapt2（禁 QUERY_ALL_PACKAGES）· SHA256
  [7] 可选 --push               安全推送 APK 到手机 /sdcard/Download/
```

---

## 内置打包配置（`build/profiles/`）

| Profile ID | 目标芯片档位 | 加速策略 | 打包内容 |
| :--- | :--- | :--- | :--- |
| `voxcpm2-core-qcom` | 支持原生 `W4A16` 的高通芯片档位（`v73`/`v75`/`v79`/`v81`/`v85`） | Qualcomm Multi-Arch Core（默认 `--mode core`、`--release-naming`） | 约 `35–65 MB` 高通全系 Core APK（`bellbird-<ver>-qcom-arm64.apk`）：ABI v3 QNN 插件 + `libvk_ace_decoder.so` + 通用高通/ORT 库 + 同目录多架构 Stub/Skel 库；零 `.qtts`、零 `.ctx.onnx`，搭配 Ed25519 签名的 `.bbpack` 模型归档使用 |
| `voxcpm2-core-xiaomi18` | SM8950 / `qnn:v85` | Xiaomi 18 Core | 保留原版主页及操作界面，构建时需本地 Git 历史包含 `2b80659`。 小米 18 专用升级版，仅含 V85 运行库。同时信任官方及小米 18 旧模型公钥，支持导入原版签名的 .bbpack。APK 覆盖安装仍需匹配原应用的签名证书。 |
| `voxcpm2-npu-v79`（**默认**） | 骁龙 8 Elite（`SM8750` / Hexagon `v79`） | Full-NPU 精简（`slim_npu=true`，5 子图全上 NPU） | 精简 `voxcpm2.qtts`（`~490 MiB`，保留克隆，裁 1.41 GiB 冗余 CPU 权重）+ 压缩 `v79` 图 + ABI v3 QNN 插件（约 `1.72 GiB`） |
| `voxcpm2-npu-v75` | 骁龙 8 Gen 3（`SM8650` / Hexagon `v75`） | Full-NPU 精简（`slim_npu=true`） | 精简 `voxcpm2.qtts` + 压缩 `v75` 图 + ABI v3 QNN 插件 |
| `voxcpm2-npu-v81` | 骁龙 8 Elite Gen 5（`SM8850` / Hexagon `v81`） | Full-NPU 精简（`slim_npu=true`） | 精简 `voxcpm2.qtts` + 压缩 `v81` 图 + ABI v3 QNN 插件 |
| `voxcpm2-npu-v85` | 骁龙 8 Elite Gen 6 / Extreme Gen 6（`SM8950`/`SM8975` / Hexagon `v85`） | Full-NPU 精简（`slim_npu=true`，8 MB VTCM 目标） | 精简 `voxcpm2.qtts` + 压缩 `v85` 图 + ABI v3 QNN 插件 |
| `voxcpm2-core-litert`（**实验性**） | 联发科天玑 / Google Tensor / GPU（`arm64-v8a`） | LiteRT Core（默认 `--mode core`、`--release-naming`） | 实验性 LiteRT 2.5.0 Core APK（`libvoice_plugin_litert.so` + LiteRT 运行时）；零 `.qtts` / `.tflite` |
| `voxcpm2-litert-hybrid`（**实验性**） | 联发科天玑 / Google Tensor / GPU（`litert:npu`） | LiteRT Hybrid（`LocDiT` + `LocEnc` `.tflite`） | 完整 `voxcpm2.qtts` + 无状态 `.tflite` 子图（经 ABI v3 LiteRT 插件） |
| `ming-npu-v79` | 骁龙 8 Elite（`SM8750` / Hexagon `v79`） | Full-NPU 20 子图 HTP（`ming.dit`、`ming.feedback`、6 段 AudioVAE、6 段 prefill、6 段 decode，见 `_ming_qnn.toml`） | `ming.qtts` + 压缩 `v79` Ming 图（`--mode bbpack` 默认芯片 slug 为 `ming-sd8elite-v79`） |
| `ming-litert-npu`（**实验性**） | 联发科天玑 / Google Pixel Tensor（`litert:npu`） | Full-NPU 20 子图无状态 LiteRT `.tflite`（默认 `--mode bbpack`、`--release-naming`） | `ming.qtts` + 20 个 `.tflite` 子图（DiT、feedback、6 段 AudioVAE、6 段 prefill、6 段 W8A16 decode） |
| `ace-npu-v79` | 骁龙 8 Elite（`SM8750` / Hexagon `v79`） | ACE Music Flash 18 子图 varlen HTP（默认 `--mode bbpack`、`--release-naming`） | `ace_flash.qtts` + flat `accel_qnn/` 包与 `accel_bundle_manifest.json`（`--mode bbpack` 默认芯片 slug 为 `ace-sd8elite-v79`）；运行时同时支持 V79 NPU FP16 声码器（All-NPU 低功耗电台，`#235`/`#240`）与 Vulkan 256f 声码器（`#234`） |
| `voxcpm2-npu-v69`（**旧版 / 实验性**） | 骁龙 8+ Gen 1（`SM8475` / Hexagon `v69`） | Hybrid W8A16（`LocDiT`+`LocEnc`；缺少原生 `W4A16`） | 完整 `voxcpm2.qtts`（LM 走 CPU）+ 压缩 `v69` 图；**不纳入正式发版** |
| `shell` | 任意 arm64-v8a（仅限本地 UI/Kotlin 调试） | 无（约 19 MB 轻壳） | 从应用外部目录加载 `.qtts`；**不作为通用纯 CPU 分发轨道** |

> **体积选项**：
> - 默认 Full-NPU 精简 APK 仅约 **`1.72 GiB`**（`< 2 GiB`）；
> - 如需在 Full-NPU 包中保留完整 CPU 回退权重，传 `--no-slim-npu`。

随时查看全部可用配置：

```bash
python3 scripts/build-apk.py --list-profiles
```

---

## 人类开发者 3 步上手

### 1. 一次性配置本机路径

复制 [`build/local.toml.example`](../build/local.toml.example) 为 `build/local.toml`（已加入 `.gitignore`，绝不泄露个人目录或设备序列号）：

```bash
cp build/local.toml.example build/local.toml
# 在 build/local.toml 中填入本机 Android SDK / NDK / Flutter / JDK / 模型 / HTP 图 / QNN 库路径
```

如果尚未配置正式签名密钥（`app/android/key.properties`），运行一次：

```bash
./scripts/gen-release-keystore.sh
```

### 2. 先跑体检（零副作用，缺什么直接给修复命令）

```bash
python3 scripts/build-apk.py --profile voxcpm2-npu-v79 --doctor
```

- 如果旧版 `.ctx.onnx` 头部 `ir_version > 10`（例如 `ir=13`），加 `--auto-cap-ir` 即可只对临时副本降级到 `10`（不改原文件）；
- 如果本机还没有 ONNX Runtime Android C/C++ 头文件，加 `--fetch-ort-headers` 自动从 Maven Central 拉取对应版本头文件。

### 3. 一条命令完成编译、门禁校验并推送到手机

```bash
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v79 \
  --version v1.0.0-beta.7 \
  --build-number 7 \
  --auto-cap-ir \
  --push
```

产物输出在 `dist/release/<version>-<profile>/`：
- `Bellbird-<version>-<stem>-arm64.apk`（16 KB 对齐、正式签名、禁 `QUERY_ALL_PACKAGES`；`INTERNET` 仅用于模型清单与下载，推理 100% 离线）
- `SHA256SUMS.txt`
- `build-receipt.json`（含 git commit、`model_fp`、证书 SHA-256、权限列表、打包子图清单与推送路径）

---

## 三轨道分级发版（Core APK + `.bbpack` + Detect）

`v0.4.0+` 正式版按三渠道清晰分工（已彻底移除旧版双 APK ModelPack 与纯 CPU 通用分发桶）：

- **GitHub Releases（仅分发 APK）**：1 个高通多架构 Core APK（`bellbird-<ver>-qcom-arm64.apk`）+ `Bellbird-Detect.apk` + `SHA256SUMS.txt`。
- **GitHub Pages**：静态官网页面 + 轻量 `models.json`。
- **国内站 ModelScope 与国际站 Hugging Face**：Ed25519 签名 `.bbpack` 模型归档与同步 `models.json`（[ModelScope](https://modelscope.cn/models/KeanjiX/bellbird) · [Hugging Face](https://huggingface.co/xiejiann/bellbird)）。

| 轨道 | 产物命名规范（`--release-naming`） | 典型体积 | 权限与安全门禁 | 作用 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Detect（硬件检测）** | `Bellbird-Detect.apk` | `~2.6 MB` | `0` 权限、16 KB 对齐、已签名（正式发布需配置 `tools/detect-app/android/key.properties` 正式签名） | 安装前识别 SoC / `soc_id` 与 Hexagon 档位（`v73`/`v75`/`v79`/`v81`/`v85`；标记 `v69` 与非高通芯片） |
| **2. Core（高通主程序）** | `bellbird-<ver>-qcom-arm64.apk` | `~35–65 MB` | 禁 `QUERY_ALL_PACKAGES`（`INTERNET` 仅用于拉取 `models.json` 与下载 `.bbpack`，推理 100% 离线、零遥测）、零 `.qtts` / 零 `.ctx.onnx`、16 KB 对齐、正式签名 | 高通全系唯一主应用，内置 ABI v3 `libvoice_plugin_qnn.so` 与多代 Hexagon Stub/Skel 运行时 |
| **3. `.bbpack`（签名模型归档）** | `bellbird-model-<ver>-<release_slug>.bbpack`（由 `build-apk.py --release-naming` 产出；`models.json` 可登记镜像仓内实际文件名如 `bellbird-voxcpm2-v79.bbpack`） | 按模型 / 芯片档位 | Ed25519 签名 `pack_manifest.json` + 逐文件 SHA-256、`.qtts` `ZIP_STORED` | 纯数据 `.qtts` + `accel/qnn/*` + `accel_bundle_manifest.json`，应用内直下（ModelScope / HF）或本地文件夹导入 |

> **硬件支持范围与平台规划**：
> - **正式支持（原生 `W4A16`）**：`v85`（骁龙 8 Elite Gen 6 / Extreme Gen 6）、`v81`（骁龙 8 Elite Gen 5）、`v79`（骁龙 8 至尊版）、`v75`（骁龙 8 Gen 3）、`v73`（骁龙 8 Gen 2；骁龙 8s Gen 3/4 与 7+ Gen 3 为 `detect_only`，待实机验证 `soc_id`）。
> - **明确不支持**：`v69`（骁龙 8+/8 Gen 1 及更早，缺少原生 `W4A16`）与纯 CPU 通用分发包。
> - **联发科天玑 / Google Tensor（实验性 LiteRT NPU）**：通过 ABI v3 `libvoice_plugin_litert.so` 插件（`litert:npu`）与 `voxcpm2-core-litert`、`voxcpm2-litert-hybrid`、`ming-litert-npu` 配置提供实验性支持（分别由 `libLiteRtDispatch_MediaTek.so` 与 `libLiteRtDispatch_GoogleTensor.so` 承担天玑 Neuron 与 Tensor NPU 分发，见 PR `#231` 与 `plugins/voice-plugin-litert/`）。
> - **ACE 音乐声码器打包规则（`libvk_ace_decoder.so`）**：仅对通用 Core QNN APK（`--mode core`，如 `voxcpm2-core-qcom`）与 ACE QNN 一体包自动编译并打包，纯 VoxCPM2/Ming 一体包与 `.bbpack` 构建会自动跳过（见 `scripts/build_apk/builders.py` 的 `_should_bundle_vk_ace_decoder`）。当模型包包含 V79 NPU FP16 声码器子图（`dec_pre`/`dec_front`/`dec_tail`）时，ACE 优先走 All-NPU 低功耗电台路径（`#235`/`#240`）配合流式立体声 iSTFT，同时保留 Vulkan 256f 声码器（`#234`）。

### 轨道 1：构建硬件检测工具 `Bellbird-Detect.apk`

```bash
# 本地构建默认使用 debug 签名；正式发版前请配置 tools/detect-app/android/key.properties 并用 apksigner 复核正式证书
./tools/detect-app/build.sh
```

### 轨道 2：构建高通多架构 Core APK（`voxcpm2-core-qcom`）

准备多架构运行库目录（例如 `target/qnn-runtime/qcom/`，严禁使用符号链接）：
- **必选通用库**（`required_runtime_libs`）：`libonnxruntime.so`、`libQnnHtp.so`、`libQnnSystem.so`
- **按目录实有成对打包的多架构高通库**（`optional_arch_runtime_libs`）：`libQnnHtpV{69,73,75,79,81,85}{Stub,Skel}.so`
  - 目录中存在哪些完整的 `(Stub, Skel)` 架构对，就会安全打包哪些架构，并在 `build-receipt.json` 的 `bundled_hexagon_arches` 中记录；
  - 仅在目录放半对（缺 Stub 或缺 Skel）、未放任何架构对、或出现 symlink 均会触发 fail-closed 报错拦截；未在白名单中的杂散 `.so` 绝不会被带入 APK；
  - `v0.4.0+` 正式版聚焦支持原生 `W4A16` 的 `v73`、`v75`、`v79`、`v81`、`v85` 档位。

**自动单调递增 `versionCode` 派生规则（`v0.4.0+`）**：

传入规范发版标签 `vM.m.p[-rc.N]` 且省略 `--build-number` 时，`scripts/build-apk.py` 会通过 `scripts/release_catalog.py:derive_version_code_from_tag()` 自动派生严格单调递增的 Android `versionCode`：
- `vM.m.p-rc.N`（`1 <= N <= 98`）→ `M * 1_000_000 + m * 10_000 + p * 100 + N`（如 `v0.4.0-rc.1` → `40001`）
- `vM.m.p` → `M * 1_000_000 + m * 10_000 + p * 100 + 99`（如 `v0.4.0` → `40099`）

`--doctor` 会自动校验 `versionCode >= max(derived_vc, max_published_core_version_code)`（取自 `build/release-manifest.json`，仅本地调试允许显式 `--allow-downgrade`）。

```bash
# 1. 体检（默认 --mode core 与 --release-naming；省略 --build-number 自动派生为 40099）
python3 scripts/build-apk.py \
  --profile voxcpm2-core-qcom \
  --version v0.4.0 \
  --runtime-libs-dir /path/to/qnn-qcom-libs \
  --fetch-ort-headers \
  --doctor

# 2. 构建并验证高通多架构 Core APK -> bellbird-v0.4.0-qcom-arm64.apk (versionCode=40099)
python3 scripts/build-apk.py \
  --profile voxcpm2-core-qcom \
  --version v0.4.0 \
  --runtime-libs-dir /path/to/qnn-qcom-libs \
  --fetch-ort-headers
```

### 轨道 3：按芯片构建 Ed25519 签名 `.bbpack` 模型归档包

纯 Python 经由 `scripts/bbpack.py` 打包（无需 Android SDK、NDK 与 Flutter）。含 NPU 加速图的 `.bbpack` 必须通过 `--bbpack-signing-key <key.pem>`（或环境变量 `BELLBIRD_BBPACK_SIGNING_KEY` / `build/local.toml` 中的 `[signing].bbpack_signing_key`）签名，上传至 ModelScope CN / Hugging Face Global，并在 `models.json` 中登记文件名、字节数、SHA-256、`cnPath`/`intlUrl` 与 `minAppVersionCode`：

```bash
# VoxCPM2 2.0B（骁龙 8 Elite / v79）
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v79 \
  --mode bbpack \
  --release-naming \
  --version v4 \
  --min-app-version-code 40001 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --auto-cap-ir

# Ming 3.0 TTS 0.5B（骁龙 8 Elite / v79）
python3 scripts/build-apk.py \
  --profile ming-npu-v79 \
  --mode bbpack \
  --release-naming \
  --version v1 \
  --min-app-version-code 40001 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --auto-cap-ir

# VoxCPM2 2.0B（骁龙 8 Gen 3 / v75）
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v75 \
  --mode bbpack \
  --release-naming \
  --version v4 \
  --min-app-version-code 40001 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --auto-cap-ir

# VoxCPM2 2.0B（骁龙 8 Elite Gen 5 / v81）
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v81 \
  --mode bbpack \
  --release-naming \
  --version v4 \
  --min-app-version-code 40001 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --auto-cap-ir
```

> **新增芯片档位（如 `v73` / 骁龙 8 Gen 2）**：需新建独立 profile（如 `build/profiles/voxcpm2-npu-v73.toml`），在 `[accel]` 下显式设置 `hexagon_arch = "v73"` 并指向 `v73` 编译图；切勿借用 `v75` profile 仅改 `--release-slug`，否则 `pack_manifest.json` 的 `targetArch` 仍会写入 `[accel].hexagon_arch`（`v75`），导致 `v73` 设备拒绝安装。

> **规范命名参数说明**：
> - `--release-naming`：启用小写连字符资产命名（`voxcpm2-core-qcom` 默认开启，Core 产出 `bellbird-<ver>-qcom-arm64.apk`，`.bbpack` 产出 `bellbird-model-<ver>-<release_slug>.bbpack`）；
> - `--release-slug <slug>`：覆盖阵营 slug（`qcom`）或芯片 slug（各芯片 profile 默认通过 `[profile].release_chip_slug` 提供 `sd8elite-v79`、`ming-sd8elite-v79`、`sd8gen3-v75`、`sd8eliteg5-v81`；旧版 `voxcpm2-npu-v69` 为 `sd8g1-v69`）。

---

## AI Agent 协作模式（结构化零猜测）

直接把下面这段话发给任意编程 AI（**Claude Code、Codex、Cursor、Antigravity** 等）：

```text
请使用 `scripts/build-apk.py` 为我的手机构建并推送最新版 Bellbird NPU APK：
1. 先运行 `python3 scripts/build-apk.py --list-profiles --json` 选定匹配的芯片 profile；
2. 运行 `python3 scripts/build-apk.py --profile <id> --doctor --json` 检查所有依赖，按返回 JSON 里的 `fix` 逐项补齐（写入 gitignored 的 `build/local.toml` 或传命令行参数）；
3. 待 `--doctor --json` 返回 `"ready": true` 后，执行构建并带 `--push`；
4. 完成后汇报 `build-receipt.json` 中的版本、SHA-256、签名与推送路径。
```

### 工具内置的安全防呆机制

- **强制工作区洁净**：所有临时暂存的 `.qtts`、`assets/accel/` 与加速库 `.so` 都在 `finally:` 中无条件清理，构建中断也不会弄脏 git。
- **拒绝覆盖已有资产**：若 `app/android/app/src/main/assets/` 下已存在手动放置的 `.qtts` 或 `accel/`，工具直接报错拒绝覆盖。
- **多设备绝不盲推**：检测到 2 台及以上在线 ADB 设备时拒绝自动猜测，必须通过 `--device <serial>` 或 `build/local.toml` 显式指定目标手机。
- **防降级保护**：推机前自动查询目标手机当前已安装的 `io.bellbird.tts` `versionCode`，低于现有版本时提前报错拦截（除非显式 `--allow-downgrade`）。
- **硬发布门禁**：强制验证 `zipalign -c -P 16 4`、拒绝 `CN=Android Debug`（除非 `--allow-debug-sign`）、强制校验无 `android.permission.QUERY_ALL_PACKAGES`（主程序允许 `INTERNET` 仅用于模型清单与下载，自定义 TOML 仍可按需加入 `forbid_permissions = ["android.permission.INTERNET"]`）；Core APK 强制审计零 `.qtts` / 零 `.ctx.onnx` / 零模型图污染且必需 `.so` 齐全；`.bbpack` 归档强制校验 Ed25519 签名、逐文件 SHA-256 与 `.qtts` `ZIP_STORED` 未压缩存储。

---

## 自定义 Profile 配置

复制 `build/profiles/` 下任意模板（如 `voxcpm2-npu-v79.toml`），按需修改 `[profile]`、`[model]`、`[accel]` 后即可直接运行：

```bash
python3 scripts/build-apk.py --config path/to/my-profile.toml --plan
python3 scripts/build-apk.py --config path/to/my-profile.toml --doctor
python3 scripts/build-apk.py --config path/to/my-profile.toml
```

参数优先级：**命令行参数** > **`build/local.toml`** > **Profile TOML**。
