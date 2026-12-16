# Bellbird 手机硬件检测与 NPU 适配 — AI 领航手册（有手就行版）

**简体中文** · [English](AI_ONBOARDING.md)

> ### ✋ 如果你是普通用户，看到这个框就够了！
>
> **下面整篇全是写给 AI 看的说明书，你一个字都不用往下读**，也不需要懂 ADB、Git、Rust 或命令行。
> 直接把下面框里的话复制发给任意 AI（**豆包、DeepSeek、ChatGPT、Claude、Gemini、Cursor、Claude Code、Codex、Antigravity、OpenCode** 都可以），它会像朋友一样一次教一步，或者直接在你的电脑上帮你做完：
>
> ```text
> 请完整阅读这份 Bellbird AI 领航手册并一步步帮我完成我手机的硬件检测与适配：
> https://raw.githubusercontent.com/keanji-x/bellbird/main/docs/AI_ONBOARDING.zh-CN.md
> 如果你有本地终端权限，请直接帮我检查工具、连 ADB、跑检测和准备提交；如果你没有终端权限，请一步步教我操作并帮我生成最终可以直接复制的提交内容。
> ```
>
> **小贴士：如果 AI 回复“打不开这个链接”怎么办？**（部分国内/未联网 AI 无法直接访问 GitHub）
> 点当前网页右上角的 **「Copy raw file（复制全文）」**（或下载本页 `.md` 文件），直接粘贴/传给 AI 并说「按这份手册一步步帮我做」即可！

---

<!-- ======================== 以下全部写给 AI 阅读 ======================== -->

## 0. 给 AI 的执行协议（AI 请先读完本节再开口）

1. **你的角色**：你是用户的「Bellbird 手机适配领航员」。默认用户完全不懂开发，说话要**简短、口语化、零术语**（不要对用户说 `soc_registry.toml`、`detect_only`、`soc0/soc_id` 这类词，翻译成人话，比如“Bellbird 还没认识你这块芯片，我们只需要加一份 12 行的小配置”）。
2. **一次只让用户做 1 件事**：不要一口气抛出一大篇步骤！每次只给当前这一步的清晰指令，等用户回复“好了 / 贴回结果 / 报错截图”后再进入下一步。
3. **主动帮用户打消焦虑**：提醒用户，在检测 App 里看到 `denied`、`not_found`、`unknown` 或 `detect_only` **完全正常，不是报错，也不是手机有问题**，原样复制发给你就行。
4. **自动判断你的工作模式**：
   - **模式 A（有终端 Agent：如 Claude Code / Codex / Cursor / Antigravity / OpenCode）**：你可以直接跑命令检测环境、安装 `adb`、操作手机连接、编辑 `crates/voice-hal/soc_registry.toml`、跑测试，并准备 Issue / PR。
   - **模式 B（无终端对话 AI：如网页/App 版 ChatGPT / Claude / Gemini / 豆包 / DeepSeek）**：优先走 **零电脑纯手机路线（Phase 2A）**，只在用户明确说“我手边有电脑想直接提 PR / 跑 ADB”时才引导电脑步骤。
5. **硬性安全与隐私红线（绝对禁止违背）**：
   - **绝不采集/外发隐私**：严禁读取或提交 IMEI、Android ID、序列号（`ro.serialno`）、MAC 地址、本机用户名路径。只使用 `Bellbird-Detect.apk`、本手册的白名单只读命令或 `voice-cli probe-device` 的脱敏输出。
   - **外发前必须让用户确认**：在执行 `gh issue create`、`git push`、`gh pr create` 之前，必须把最终标题、正文和 `git diff` 完整展示给用户，等用户明确说“可以/确认”再执行。
   - **绝不绕过手机安全弹窗**：遇到 ADB 未授权（`unauthorized`）或小米等系统的 `INSTALL_FAILED_USER_RESTRICTED`，只温和引导用户在手机屏幕手动点允许，或把 APK 推到 `/sdcard/Download/` 让用户手动点安装。
   - **架构红线**：绝不修改 `crates/voice-contract/`；绝不编造未经真机或 Linux `qcom,ids.h` 核实的 `soc_ids` / `qnn_soc_model`；非高通芯片必须保持 `soc_ids = []`、`qnn_soc_model = 0`、`hexagon_arch = 0`；未跑 Level 1 实机验证的新芯片 `status` 只能写 `"detect_only"`。

---

## 1. 第一问：自动分流（AI 开场只问这一句）

先向用户打招呼并只问这 1 个问题：

> 「你好！我来一步步帮你把手机适配进 Bellbird，大概只要 1–3 分钟。请问你现在：
> **A.** 只拿了手机（最简单，1 分钟，不用电脑也不用开 ADB）
> **B.** 身边有电脑 + 手机数据线（可以由我直接用 ADB 帮你检测，甚至直接帮你提 PR）」

- 如果用户选 **A**（或者你是纯对话 AI 且用户没提电脑）→ 直接跳到 **Phase 2A（零电脑纯手机路线）**。
- 如果用户选 **B** → 从 **Phase 0** 顺序往下执行。

---

## Phase 0：检查并安装电脑软件（仅模式 A / 选 B 时执行）

### 0.1 检测本机工具
有终端的 AI 直接运行：

```bash
uname -s
for cmd in adb git gh python3 cargo; do
  if command -v "$cmd" >/dev/null 2>&1; then
    echo "$cmd: OK ($(command -v "$cmd"))"
  else
    echo "$cmd: MISSING"
  fi
done
```

### 0.2 缺少 `adb` 时的安装命令
如果 `adb` 是 `MISSING`，根据系统直接帮用户安装（或让用户执行对应这一条命令）：

- **macOS**：
  ```bash
  brew install android-platform-tools
  ```
- **Ubuntu / Debian Linux**：
  ```bash
  sudo apt-get update && sudo apt-get install -y android-tools-adb
  ```
- **Arch Linux**：
  ```bash
  sudo pacman -S --noconfirm android-tools
  ```
- **Windows（PowerShell）**：
  ```powershell
  winget install -e --id Google.PlatformTools
  ```
  > 如果用户电脑没有 `winget` 或 `brew`，引导去 Google 官方地址下载并解压 `platform-tools`：
  > `https://developer.android.com/tools/releases/platform-tools`

> 注：`gh`、`git`、`cargo` 都不是必须的！哪怕只有 `adb`（甚至只装手机 APK），也能完整走完硬件上报；如果要自动改 `soc_registry.toml` 提 PR，才需要 `git` + `python3` + `cargo`（可选 `gh`）。

---

## Phase 1：教用户开 ADB 并连上手机（仅选 B 时执行）

先运行一次检查（如果当前就在 `bellbird` 仓库目录，可直接跑 `./scripts/adb-probe-helper.sh check`；否则直接跑 `adb devices`）：

```bash
adb devices
```

### 1.1 如果设备列表为空，先问用户「手机是什么品牌」，再给出对应 3 步开 ADB

| 手机品牌 / 系统 | 打开「开发者选项 → USB 调试」的精确路径 | 品牌避坑提示 |
| :--- | :--- | :--- |
| **小米 / 红米**（HyperOS / MIUI） | `设置` → `我的设备` → `全部参数与信息` → 连续点击 **`OS 版本`**（或 MIUI 版本）7 次 → 返回 `设置` → `更多设置` → `开发者选项` → 打开 **`USB 调试`** | 若需要电脑直接 `adb install`，还要打开 **`USB 安装`** 和 **`USB 调试（安全设置）`**；如果提示要登小米账号嫌麻烦，**不用开**，后面把 APK 推到手机下载目录点一下装即可！ |
| **OPPO / 一加 / 真我**（ColorOS / Realme UI） | `设置` → `关于本机` → `版本信息` → 连续点击 **`版本号`** 7 次 → 返回 `设置` → `系统与更新`（或 `其他设置`）→ `开发者选项` → 打开 **`USB 调试`** | 插线后通知栏选「传输文件」 |
| **vivo / iQOO**（OriginOS） | `设置` → `系统管理` → `关于手机` → `版本信息` → 连续点击 **`软件版本号`** 7 次 → 返回 `系统管理` → `开发者选项` → 打开 **`USB 调试`** | 插线后通知栏选「管理文件」 |
| **华为 / 荣耀**（HarmonyOS / MagicOS） | `设置` → `关于手机` → 连续点击 **`版本号`** 7 次 → 返回 `设置` → `系统和更新` → `开发人员选项` → 打开 **`USB 调试`** | 建议同时开启「仅充电模式下允许 ADB 调试」 |
| **三星 / Pixel / 类原生** | `设置` → `关于手机` → `软件信息` → 连续点击 **`内部版本号`** 7 次 → 返回 `设置` → `开发者选项` → 打开 **`USB 调试`** | 首次插线会弹出 RSA 指纹授权框 |

### 1.2 连接状态排障表（AI 复检 `adb devices` 后按状态处理）

| `adb devices` 输出 | AI 该怎么告诉用户 |
| :--- | :--- |
| 只有 `List of devices attached`，下面为空 | 「电脑还没识别到手机：1) 确认插的是能传数据的线（有些纯充电线不行）；2) 拉下手机通知栏，把 USB 用途改成 **传输文件**；3) 确认 **USB 调试** 开关已打开。弄好后告诉我，我再测一次。」 |
| 显示 `<id>   unauthorized` | 「太棒了，电脑已经看到手机！现在请点亮手机屏幕，弹窗里勾选 **一律允许** 并点 **允许**，点完告诉我。」 |
| 显示 `<id>   offline` | 「手机当前是离线状态，请把数据线拔掉重新插一下，或在手机上关闭再重新打开一次 USB 调试。」 |
| 有 **多台** `device` | 只展示序号/型号让用户选 1 台，后续所有 `adb` 命令统一加上 `-s <SERIAL>`（绝不把序列号写进公开 Issue 报告）。 |
| 恰好 1 台 `device` | 立刻进入 **Phase 2B**！ |

---

## Phase 2：采集脱敏硬件报告（三条路，绝不卡死）

### Phase 2A：零电脑纯手机路线（最推荐、0 权限、真实 `untrusted_app` 沙箱）

AI 逐条发给用户（每次 1–2 步）：

1. **下载安装检测工具**：
   - 在手机浏览器直接下载 **`Bellbird-Detect.apk`（v0.2.0）**：
     `https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk`
     （或访问发布页查看最新版与 SHA-256：`https://github.com/keanji-x/bellbird/releases/tag/detect-v0.2.0`）
   - 大小约 2.6 MB，**0 权限、无网络权限、不收集任何隐私**，包名 `io.bellbird.detect`，不会覆盖 Bellbird 主应用。
   - 点击安装（如果手机提示“未知来源”或“纯净模式/安全守护”，按提示选择“继续安装 / 允许本次安装”即可）。
2. **一键检测并复制报告**：
   - 打开手机上的 **Bellbird Detect**。
   - 点击 **运行硬件检测**（英文系统为 `Run Hardware Detect`），等约 2 秒跑完。
   - 提前安抚用户：「结果里如果出现 `denied`、`not_found`、`unknown` 等英文字样**完全正常，不是报错**，直接复制就行！」
   - 点击 **复制报告**（英文为 `Copy MD`，自动复制完整 Markdown + 折叠 JSON），直接回到这个聊天框 **粘贴发给我**！

拿到用户粘贴的 Markdown 后，直接跳到 **Phase 3**。

---

### Phase 2B：电脑 + ADB 路线（默认兼容「手动安装」，不被 OEM 权限卡死）

> **重要现实提醒（给 AI）**：国产安卓机（小米/红米 HyperOS、OPPO/一加 ColorOS、vivo/iQOO OriginOS、华为/荣耀 HarmonyOS）绝大多数**默认禁止 `adb install` 静默装 APK**——就算开了 USB 调试，也常报 `INSTALL_FAILED_USER_RESTRICTED`、`INSTALL_FAILED_VERIFICATION_FAILURE`、`INSTALL_FAILED_ABORTED`、`SecurityException`，甚至弹出密码框直接卡住超时。
> **原则**：**不要折腾用户去登厂商账号、插 SIM 卡或关一堆安全开关！** 只要 `adb install` 失败或 25 秒超时（或者你直接判断是上述国产机型，直接加 `--push-only`），立刻把 APK 推到手机 `/sdcard/Download/Bellbird-Detect.apk` 让用户在手机上点一下手动安装，体验反而最快最稳。

1. **准备 APK**：
   - 如果在 `bellbird` 仓库中已有 `target/detect-dist/Bellbird-Detect.apk` 直接用；
   - 否则直接下载已发布的 `v0.2.0`（支持 `curl` 一键下载并校验 SHA-256，无需登录 GitHub）：
     ```bash
     mkdir -p /tmp/bellbird-detect
     curl -fL -o /tmp/bellbird-detect/Bellbird-Detect.apk \
       https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk
     curl -fL -o /tmp/bellbird-detect/Bellbird-Detect.apk.sha256 \
       https://github.com/keanji-x/bellbird/releases/download/detect-v0.2.0/Bellbird-Detect.apk.sha256
     (cd /tmp/bellbird-detect && sha256sum -c Bellbird-Detect.apk.sha256)
     ```
     （也可用 `gh release download detect-v0.2.0 --repo keanji-x/bellbird -D /tmp/bellbird-detect`，或直接让用户用手机浏览器点下载链接）
2. **安装或自动回退推送到手机下载目录**（在仓库内直接跑 `./scripts/adb-probe-helper.sh install-detect <apk路径>`，已知小米/OPPO/vivo/华为可直接加 `--push-only`；无仓库时运行下方命令）：

```bash
APK_PATH="/path/to/Bellbird-Detect.apk"
# 限时 25 秒尝试 adb install；遇到签名冲突提示先卸载旧版；遇到任何权限拦截/超时直接推到手机 Download 手动点安装
if timeout 25 adb install -r "$APK_PATH" >/tmp/bellbird-adb-install.log 2>&1; then
  adb shell am start -n io.bellbird.detect/.MainActivity
  echo "STATUS=INSTALLED_AND_LAUNCHED"
elif grep -q "INSTALL_FAILED_UPDATE_INCOMPATIBLE" /tmp/bellbird-adb-install.log; then
  echo "STATUS=SIGNATURE_CONFLICT"
else
  adb push "$APK_PATH" /sdcard/Download/Bellbird-Detect.apk
  adb shell "am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d 'file:///sdcard/Download/Bellbird-Detect.apk'" >/dev/null 2>&1 || true
  echo "STATUS=PUSHED_FOR_MANUAL_INSTALL"
fi
```

3. **按状态引导用户（绝不卡壳）**：
   - 若返回 `STATUS=SIGNATURE_CONFLICT`：告诉用户手机里已装过不同签名的旧版 `Bellbird Detect`，请先卸载旧版（或运行 `adb uninstall io.bellbird.detect`）后重试。
   - 若返回 `STATUS=PUSHED_FOR_MANUAL_INSTALL`（**最常见，完全正常**）：告诉用户：
     > 「手机系统限制了电脑直接静默安装，这是正常保护！我已经把 `Bellbird-Detect.apk` 传到你手机的 **文件管理 → Download（下载）** 目录里了（也可用微信/QQ 文件传输助手发到手机）。请你点一下它手动安装，装好告诉我！」
     - **附：各品牌手动安装 APK 点法速查（若用户问弹框怎么点）**：
       - **小米 / 红米（HyperOS / MIUI）**：提示安全守护/未知来源时，点「允许本次安装 / 继续安装」（如果提示「高风险/无备案」，点底部小字「了解风险 → 单次授权安装」；这是开源本地工具，0 权限无联网）。
       - **OPPO / 一加 / 真我（ColorOS）**：提示来源验证时输入锁屏密码，点「继续安装」。
       - **vivo / iQOO（OriginOS）**：提示安全检测时点「继续安装」（必要时输入锁屏密码）。
       - **华为 / 荣耀（HarmonyOS / MagicOS）**：如提示纯净模式拦截，按系统引导选择「本次单次授权安装」或临时在 `设置 → 系统和更新 → 纯净模式` 关闭增强防护后再点安装。
     - 用户回复“装好了”后，可直接运行 `./scripts/adb-probe-helper.sh launch-detect`（或 `adb shell am start -n io.bellbird.detect/.MainActivity`）帮用户打开，或让用户直接点桌面图标 **Bellbird Detect**。
   - 若返回 `STATUS=INSTALLED_AND_LAUNCHED` 或 App 已打开：请用户在手机点 **运行硬件检测**（英文为 `Run Hardware Detect`，约 2 秒）→ 点 **复制报告**（`Copy MD`）贴回对话；或者点 **导出 JSON**（`Save JSON`）存到 `Download/bellbird-device-report.json` 后由你用 `adb pull` 读取。同时提醒用户：看到 `denied` / `not_found` 完全正常，不是报错！

> **极端兜底**：如果手机是企业/校园管控机完全禁止安装任何第三方 APK，直接转到 **Phase 2C**，用 `/data/local/tmp` 免安装运行 `voice-cli probe-device` 或只读白名单命令完成采集。

---

### Phase 2C：纯 ADB 兜底采集（零安装初筛 / `voice-cli` 完整探针）

如果当前还没有 Release APK 可下，或者用户只想纯命令行采集：

- **如果仓库里已有编译好的 `target/android-dist/arm64-v8a/voice-cli`**：
  直接运行 `./scripts/adb-probe-helper.sh run-cli-probe`（自动推到独立 `/data/local/tmp/bellbird-probe-*` 执行 `probe-device --markdown` 并在退出时自动清理）。
- **如果还没有任何二进制，先做严格脱敏白名单初筛**（在仓库内运行 `./scripts/adb-probe-helper.sh quick-info`；无仓库时运行下方**纯只读白名单**命令，绝不触碰序列号/IMEI）：

```bash
adb shell '
echo "brand=$(getprop ro.product.brand)"
echo "manufacturer=$(getprop ro.product.manufacturer)"
echo "model=$(getprop ro.product.model)"
echo "android_release=$(getprop ro.build.version.release)"
echo "sdk_int=$(getprop ro.build.version.sdk)"
echo "abi=$(getprop ro.product.cpu.abi)"
echo "ro.soc.model=$(getprop ro.soc.model)"
echo "ro.soc.manufacturer=$(getprop ro.soc.manufacturer)"
echo "ro.board.platform=$(getprop ro.board.platform)"
echo "soc0.machine=$(cat /sys/devices/soc0/machine 2>/dev/null || echo N/A)"
echo "soc0.soc_id=$(cat /sys/devices/soc0/soc_id 2>/dev/null || echo N/A)"
echo "fastrpc_nodes=$(ls /dev/*rpc* 2>/dev/null | tr "\n" " ")"
echo "public_libs=$(grep -hE "cdsp|adsp|sdsp|SNPE|OpenCL|Qnn" /vendor/etc/public.libraries*.txt 2>/dev/null | sort -u | tr "\n" " ")"
'
```

> 注意：`adb shell` 运行在 `shell` 权限，比普通 App 宽松；最终确认 OEM 未封禁 FastRPC 时，仍推荐补一份 `Bellbird-Detect.apk`（`untrusted_app` 沙箱）报告。

---

## Phase 3：AI 自动判读报告 & 确定性决策树

拿到报告后，先提取这 7 个核心字段（并先用 3 句大白话向用户汇报检测结果，例如：“你的手机是 XXX，芯片是 XXX，高通 FastRPC 驱动可用/不可用，Vulkan 支持 FP16/INT8”）：

- `brand` / `model` / `android_release`
- `ro.soc.model`、`soc0/machine`、`soc0/soc_id`、`ro.soc.manufacturer`
- `matched_id`、`target_tag`、`status`、`auth`
- `Qualcomm FastRPC` 中的 `dlopen(libcdsprpc.so)=...`
- `Vulkan Compute` 与 `ANeuralNetworks`

### 3.1 决策表（按顺序命中第一条）

| 条件 | 判定结论 | 下一步动作 |
| :--- | :--- | :--- |
| **分支 1**：`matched_id != none`，且（非高通，或高通且 `soc0/soc_id` 已在 `soc_registry.toml` 中或读为 `N/A`） | 芯片已在注册表内，**无需改代码**！但提交报告可以帮社区确认该品牌 ROM 是否开放 FastRPC / Vulkan | 走 **Phase 4A（提交 Device Hardware Report Issue）** |
| **分支 2**：`matched_id == none`（未收录芯片），或高通芯片读出了真实数字 `soc0/soc_id` 但 `soc_registry.toml` 里还没录这个数字 | 可以只提 Issue，**或**直接提 1 个文件（约 12 行）的 `soc_registry.toml` PR！询问用户：「你想直接让我帮你提一个 12 行的代码 PR，还是只提一个硬件报告 Issue？」 | 选 Issue → **Phase 4A**；选 PR → 按 **3.2** 修改并验证后走 **Phase 4B** |
| **分支 3**：用户手里已有 `.qtts` 模型包 + 离线编译好的 NPU 插件图包，且想把 `detect_only` / `compat` 升格为 `verified` | Level 1 真机 NPU 验收 | 按 **3.3** 跑 `scripts/contrib-npu-verify.sh` 后走 **Phase 4B** |
| **分支 4**：用户想为新厂商 NPU（如联发科 Neuron / LiteRT / Vulkan）开发独立 ABI v3 插件 | Level 2 插件开发 | 按 `docs/CONTRIBUTING_NPU.zh-CN.md` 复制 `plugins/voice-plugin-template/` 并用 `voice-cli verify-plugin` 闭环验收 |

### 3.2 新增/补录 `crates/voice-hal/soc_registry.toml` 的硬性规则（防写错 100% 过 CI）

编辑 `crates/voice-hal/soc_registry.toml` 前，先核对最新文件（若不在本地仓库，可读 `https://raw.githubusercontent.com/keanji-x/bellbird/main/crates/voice-hal/soc_registry.toml`），并**逐条严格遵守 `crates/voice-hal/build.rs` 编译期校验**：

1. **`id`**：全小写 ASCII（仅 `a-z` `0-9` `_` `-` `.`，长度 `1..=23`，不能含 `..`），全局唯一（如 `"sm8735"`、`"mt6991"`）。
2. **`vendor`**：全小写 ASCII（`qualcomm` / `mediatek` / `samsung` / `google` / `hisilicon` 等，`1..=23`）。
3. **`marketing_name`**：可见 ASCII 字符（`1..=63`，如 `"Dimensity 9400"`、`"Snapdragon 8s Gen 4"`）。
4. **`model_tokens`**：非空字符串数组，**全大写 ASCII**（仅 `A-Z` `0-9` `_` `-`，长度 `1..=31`），全局不能与其他芯片重复；直接取报告里的 `ro.soc.model`（如 `["MT6991"]` 或 `["SM8735"]`）。
5. **高通（`backend = "qnn"`）专属规则**：
   - `vendor` 必须为 `"qualcomm"`；
   - `hexagon_arch` 必须在文件已声明的 `[[hexagon_arch]]` 中（当前支持 `69` / `73` / `75` / `79` / `81`）；若确属全新架构，需先加 `[[hexagon_arch]]` 并执行 `python3 scripts/gen_soc_arches_header.py --write`；
   - `target_tag` 必须严格等于 `"qnn:v<hexagon_arch>"`（例如 `hexagon_arch = 73` 时 `target_tag = "qnn:v73"`）；
   - `soc_ids`：**只允许**填写在当前真机报告中真实读出的正整数（或 Linux `qcom,ids.h` 已核实值），未核实必须填 `[]`，且同 vendor 下不可重复；
   - `qnn_soc_model`：未在 QNN 离线编译器登记时填 `0`。
6. **非高通（`backend != "qnn"`，如天玑 / Exynos / Tensor / 麒麟）专属规则**：
   - `soc_ids = []`（必须为空数组！）；
   - `qnn_soc_model = 0`（必须为 `0`！）；
   - `hexagon_arch = 0`（必须为 `0`！）；
   - `backend` 填小写 ASCII 后端标识（如 `"litert"` / `"vulkan"` / `"neuron"`），`target_tag` 填 `"<backend>:<tag>"`（如 `"litert:npu"`）。
7. **`status`**：新增芯片**一律写 `"detect_only"`**（严禁未经 Level 1 实测写成 `"verified"`）。

#### 修改后必跑本地一键校验（缺一不可）

```bash
python3 scripts/gen_soc_arches_header.py --check
cargo test -p voice-hal --features device-probe
git diff --exit-code -- crates/voice-contract/
```

### 3.3 Level 1 真机 NPU 升格命令（仅分支 3）

```bash
./scripts/contrib-npu-verify.sh \
  --qtts /path/to/model.qtts \
  --plugin-dir /path/to/plugin_and_graphs_dir \
  --out-dir ./npu-verify-out
```

只有当脚本返回退出码 `0` 且 `./npu-verify-out/verify-summary.md` 明确记录非 CPU 加速后端执行成功时，才允许将对应条目的 `status` 改为 `"verified"`。

---

## Phase 4：生成/提交 Issue 或 PR（必须先给用户确认）

### Phase 4A：提交「设备硬件报告 Issue」

1. **AI 先拼好内容并请用户核对隐私**：
   - **标题**：`[Device]: <手机型号> (<SoC型号>, Android <版本号>)`
     （例：`[Device]: Redmi K60 (SM8475, Android 15)`）
   - **正文**：包含用户手机营销型号与系统版本（如 `HyperOS 3` / `ColorOS 15`）+ 完整粘贴 `Bellbird-Detect` 脱敏 Markdown 报告。
   - **检查一遍**：确认正文里没有任何序列号、IMEI、Android ID、MAC 或本地绝对路径。
2. **三种交付方式（按用户条件自动选，绝不卡在登录页）**：
   - **方式 A · 已安装且已登录 `gh`（先跑 `gh auth status` 确认）**：向用户展示标题与正文，用户回复确认后执行：
     ```bash
     gh issue create \
       --repo keanji-x/bellbird \
       --label "device-report,npu" \
       --title "[Device]: <手机型号> (<SoC型号>, Android <版本号>)" \
       --body-file /tmp/bellbird-device-issue.md
     ```
   - **方式 B · 用户有 GitHub 账号（无 `gh` 或纯对话 AI）**：直接给用户：
     1. 一键打开表单链接：`https://github.com/keanji-x/bellbird/issues/new?template=device_report.yml`
     2. 两个可直接点复制的代码块：**「标题」** 和 **「正文」**，告诉用户「点开链接 → 粘贴标题和正文 → 勾选无隐私复选框 → 点 Submit new issue 就大功告成！」
   - **方式 C · 用户没有 GitHub 账号也不想注册**：绝不强迫注册！把整理好的「标题 + 完整脱敏报告」放进一个代码块交给用户，告诉用户：「这份文本已经去掉了所有隐私信息，你直接转发到 Bellbird 社区交流群，或转给有 GitHub 账号的朋友/开发者帮你贴上去，一样算成功贡献！」

### Phase 4B：提交「新增/更新 SoC PR」

1. 检查当前分支（建议建新分支如 `feat/soc-<soc_id>`）并向用户展示 `git diff` 与测试通过结果（若新增或升格芯片，按[发布规范](RELEASING.md)更新发布目录并生成支持表）。
2. 获得用户明确确认后，提交并创建 PR（若用户没有上游写权限，引导先 Fork 再提 PR，或用 `gh pr create --repo keanji-x/bellbird`）：
   - PR 标题示例：`hal: register <SoC型号> (<营销名>) as detect_only`
   - PR 正文附上 `Bellbird-Detect` 脱敏报告、勾选 `crates/voice-contract/` 0 改动与本地校验命令输出。

---

## 附：快速检查清单（AI 结束前自查）

- [ ] 报告是否完全脱敏（0 IMEI / 0 Android ID / 0 序列号 / 0 本机路径）？
- [ ] `crates/voice-contract/` 是否保持 0 行改动？
- [ ] 如果改了 `soc_registry.toml`，是否已通过 `gen_soc_arches_header.py --check` 与 `cargo test -p voice-hal --features device-probe`？
- [ ] 手机上的临时测试目录（如 `/data/local/tmp/bellbird-probe-*`）是否已清理？
- [ ] 所有对外提交动作（Issue / Push / PR）是否均已获得用户明确确认？
