# Bellbird 产品架构与功能主导 UI/UX 设计文档

> **视角**：用户（User）+ 导演（Director）
> **基线版本**：`v0.5.0` 架构演进期（已同步至 Wave 6A–6C：10 元素博朗设计系统、唯一 8 色 OKLCH 单表与 8 色孪生海报）
> **核心准则**：功能主导 UI/UX（Function-Driven UI/UX）——先定义用户目标、完整功能树与运行时能力契约，再决定每一幕画面的主注意力分配与组件形态；绝不为旧界面硬塞按钮，也绝不在前端写死模型 ID 分支。
> **适用范围**：Bellbird Android App（Flutter 表现层 + Kotlin 7 子包桥接层 + Rust 端侧推理引擎），覆盖 TTS 家族（VoxCPM2、Ming 3.0）与端侧无尽音乐电台（ACE Flash / Infinity FM）。

---

## 1. 产品定位与导演总纲

Bellbird 不是一个“参数面板堆砌的 AI Demo”，而是一台**装在手机里的离线个人声音与音乐终端**（视觉语言致敬 Dieter Rams / Braun 功能主义工业设计与 Giorgio Morandi 低饱和建筑色板）。

用**导演思维**设计每一幕界面，必须回答三个问题：
1. **入场动机（Why is the user here?）**：用户点开图标这一秒，心里最想做成哪一件事？
2. **主注意力预算（What is the ONLY lead actor on screen?）**：同一帧画面只允许一个绝对主角（占 60–70% 视觉权重），其余元素要么服务主角，要么收进二级抽屉。
3. **能力诚实性（What can the active model ACTUALLY do?）**：界面上出现的每一个控件都必须绑定到当前活跃模型的真实能力；不能做的事不放假按钮，正在干重活（下载、导入、解压、验签、唤醒 NPU）必须坦诚播报进度。

### 1.1 四类典型用户入场意图

| 剧本角色 | 触发场景 | 核心心理诉求 | 10 秒内最怕遇到什么 |
| :--- | :--- | :--- | :--- |
| **首次体验者** | 刚装好 Core APK，机内无模型 | 迅速知道自己手机支不支持；一键装好模型听到第一句真人朗读或第一段音乐 | 白耗 1.7–4+ GB 流量；下载/导入 100% 卡死以为崩了 |
| **日常听书用户** | 准备用微信读书/阅读 App 听书 | 听两句确认音色顺耳、系统 TTS 已挂好，立刻切后台闭眼听书 | 打开 App 只见转圈不知道在干嘛；设置入口换了模型就找不到位置 |
| **声音/音乐创作者与听众** | 克隆新角色，或打开 Infinity FM 离线听歌/收藏神仙片段 | 低阻力进入（零 Prompt 一键开播 / 10 秒录音克隆），快速听到结果并保存 WAV | 必须先写复杂 Prompt；TTS 与音乐控件互相打架 |
| **极客/尝鲜用户** | 切换新模型（Ming 3.0 / ACE Flash）或新芯片 | 跑个分看真实 RTF / TTFA，确认确实跑在 NPU 上而非回退 CPU | 跑分报错失败；明跑在 NPU 却误显 CPU；长模型名溢出 |

---

## 2. 完整功能树（Function Tree）

所有界面结构、导航层级与组件插槽均由以下功能树派生。括号内标注该分支的**运行时能力前置条件（Capability Gate）**与**注意力层级**（`L1 主舞台` / `L2 快捷抽屉` / `L3 管理与工具页`）。

```mermaid
flowchart LR
    Root["Bellbird 端侧音频终端"]

    Root --> F1["F1. 启动、准入与安装"]
    Root --> F2["F2. 语音朗读与试听<br/>(modality: tts)"]
    Root --> F3["F3. 声音工坊<br/>(voiceCloning / styleControl)"]
    Root --> F4["F4. 系统朗读托管<br/>(systemTtsEligible)"]
    Root --> F5["F5. 无尽端侧音乐 · Infinity FM<br/>(modality: music)"]
    Root --> F6["F6. 模型、算力与自证<br/>(全模态通用)"]

    F1 --> F1a["F1.1 芯片探测与准入分流<br/>(支持 / 不支持防白下 / 待适配上报)"]
    F1 --> F1b["F1.2 模型获取与本地导入<br/>(在线源 / 单文件 SAF / ZIP64 >4 GiB)"]
    F1 --> F1c["F1.3 三段式安装透明反馈<br/>(下载/导入 → 解压校验 → 装载 NPU)"]
    F1 --> F1d["F1.4 冷启动校准唤醒<br/>(280ms 防闪烁 · RT 20 线性刻度表 · UiAppearance 模态直达)"]

    F2 --> F2a["F2.1 流式试听与跟读<br/>(无外圈裸 48px 主键 / 跳行 / 玻璃游标)"]
    F2 --> F2b["F2.2 试听文本管理<br/>(v4 细线抽屉 · 多语范文 / 自定义文本)"]
    F2 --> F2c["F2.3 音色/角色切换与热切<br/>(进程内跨采样率热切 / 单音色透明说明)"]

    F3 --> F3a["F3.1 文字捏音色<br/>(Voice Design 试听与固化)"]
    F3 --> F3b["F3.2 零样本音色克隆<br/>(10s 内联录音 / 音频导入剪辑)"]
    F3 --> F3c["F3.3 角色资产管理<br/>(编辑/复制/删除/WAV 锚点导出)"]

    F4 --> F4a["F4.1 系统默认 TTS 挂载引导"]
    F4 --> F4b["F4.2 息屏与后台保活引导<br/>(电池无限制 / HyperOS 自启)"]
    F4 --> F4c["F4.3 零 Flutter 纯原生后台合成"]

    F5 --> F5a["F5.1 零 Prompt 频率预设与拟物创作台<br/>(可编辑官方 7 台 + 自建 FM · 256f/10.24s 试测 · 零括号信纸写词)"]
    F5 --> F5b["F5.2 NPU‖GPU 并发、双过渡与续播<br/>(MusicSessionHost · 5 首 LRU · ALBUM_BREATHING_GAP / ROLLING_SHORT_SPLICE · ∞ 时间码)"]
    F5 --> F5c["F5.3 收藏库、随身听与穿孔分享海报<br/>(歌曲|词稿双页收藏 · MediaSession · 温控退让 · 零二维码光学还原)"]

    F6 --> F6a["F6.1 本地模型仓库与 1C 眉标<br/>(已安装/可获取互斥 / 双层防溢出 / 一键热切)"]
    F6 --> F6b["F6.2 算力真相徽标<br/>(单闪电 NPU / 芯片 CPU · 未知不伪装)"]
    F6 --> F6c["F6.3 双模态性能跑分<br/>(TTS RTF & Music RTF · 分享)"]
    F6 --> F6d["F6.4 本地自检与隐私诊断<br/>(WAV 自检导出 / 脱敏报告)"]
    F6 --> F6e["F6.5 应用语言与无障碍<br/>(系统/中/英/西/泰 · 统一 1.5px 图标 · 触觉)"]
```

### 2.1 功能节点到交互落点详表（对齐 `origin/main` `fe5f288` + R1–R3）

| 编号 | 功能模块 | 能力前置条件 | 落点层级 | 主注意力定位 | 当前落地状态 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **F1.1** | 芯片准入分流 | 启动即探测（`soc_registry.toml` 单一真源生成 Kotlin/Dart 表） | L1 全屏引导 | 阻止不支持芯片白耗流量 | **已落地** |
| **F1.2** | 模型获取与导入 | 在线镜像 / 本地单文件 SAF / ZIP64（支持 >4 GiB `.bbpack`，跳过回收站/隐藏 SAF 文档） | L1 / L3 页面 | 一条龙单飞安装管线（`ModelStoreController`） | **已落地** |
| **F1.3** | 三段式安装进度 | 在线下载或本地 SAF 导入 | L1 / L3 页脚 | 消除 100% 假卡死焦虑（下载/导入 → 解压校验 → 装载） | **已落地**（#108 / #165 / #168） |
| **F1.4** | 冷启动校准唤醒 | 机内已有模型 | L1 主舞台 | `TerminalBootWorkspace` + `BraunLinearScale`（280ms 防闪烁、`UiAppearance`/`sourceKey` 模态直达，消除冷启闪 TTS 朗读窗） | **已落地**（Wave 1 / #236） |
| **F2.1** | 朗读窗与游标 | `modality == tts` | L1 主舞台中心 | 绝对主角（60%+ 视觉权重） | **已落地** |
| **F2.2** | 试听文本抽屉 | `modality == tts` | L2 抽屉 | v4 无卡片 0.8px 细线输入区与范文列表 + 1.5px 几何对勾 | **已落地**（Wave A） |
| **F2.3** | 音色切换与进程内热切 | `modality == tts` | L1 顶栏 + 底栏 + L2 抽屉 | 支持跨采样率进程内热重载切换（保留必要时的重启兜底路径）；单只读音色（`!hasVoiceListAction`）右下角改「模型/音色信息」抽屉；v4 细线音色行 + 左侧激活条 | **已落地**（#110 / Wave A） |
| **F3.\*** | 声音工坊 | `canCreateRole`（`roleCatalogAvailable && (voiceCloning \|\| styleControl)`） | L1 顶栏 `+` → 二级页 | 仅支持模型显露，零噪音 | **已落地**（VoxCPM2 启用，Ming 自动隐藏） |
| **F4.\*** | 系统 TTS 与保活 | `systemTtsEligible` | L1 胶囊 + L2 设置分组 | 音乐模型下自动彻底隐藏；v4 无卡片细线设置页 | **已落地**（#110 / #121） |
| **F5.\*** | Infinity FM 无尽电台 | `modality == music`（需通过远端目录或本地导入安装兼容音乐包，如 ACE Flash `.bbpack`；APK 内置默认 `app/assets/models.json` 仍标 `music_gen` 为 `coming_soon`） | L1 主舞台 + L2 创作/电台库/海报抽屉 | 零 Prompt 一键开播；拟物创作台（`256f/10.24s` 试测、零括号信纸写词、可编辑官方 7 台 + 自建 FM、`歌曲 \| 词稿` 双页收藏）；进程级 `MusicSessionHost` 续播、5 首 LRU `MusicSessionCache`、`34ms` 穿孔点阵波拖拽、FM 刻度尺与对称 5 键；`ALBUM_BREATHING_GAP` / `ROLLING_SHORT_SPLICE` 双过渡分离、`02:14 ∞` 连续时间码与可轻触 `Up Next` 预热条；零二维码手提收音机光学分享海报 | **已落地**（#145–#177 + Wave 1–5） |
| **F6.1** | 模型仓库与 1C 眉标 | 全模态 | L1 顶栏眉标 + L3 页面 | 方案 1C 一步切模型；已安装/可获取严格互斥；双层防溢出；轻量化底部导入链 | **已落地**（#114 / #115 / #121 / #161） |
| **F6.2** | NPU/CPU 徽标 | 全模态 | L1 模型眉标尾缀 | 单闪电 `⚡`（NPU）/ 芯片图标（CPU）；`null` 时不伪装 | **已落地**（#106 / #115） |
| **F6.3** | 双模态性能跑分 | 由 `ModelCapabilities.benchmarkKind`（`none` / `ttsRtf` / `musicRtf`）描述当前活跃模型跑分能力与模态（设置页/模型管理页入口本身不以该字段做显隐门控） | L2 设置 / L3 模型行 → `BenchmarkPage` | 实测 RTF / TTFA 大字结论（已跑分直接作行尾 `RTF x.xxx ›`），支持 TTS RTF 与 Music RTF | **已落地**（#106 / #146 / #161） |
| **F6.4–6.5** | 本地自检诊断 / 多语 / 图标 | 全模态（其中自检 WAV 导出面向 TTS `PublicSelfCheck.run` 链路） | L2 设置 → `DiagnosticsPage` | 100% 本地零隐私泄露；统一 24u / 1.5px 几何图标家族 | **已落地**（#121 / Wave A） |

> [!NOTE]
> **关于 `Prosody` 的移除边界**：`PR #185`（`ef560eb`）移除了 Flutter `prosody_models.dart` 与 Android `ProsodyChannelHandler.kt` 死路径；`PR #244`（`35af394`）进一步移除了未使用的 `voice-prosody` 导演 crate、相关 `voice-service` 韵律模块及 `ProsodyModelManager.kt`（`-6.8k LOC`）；同时按兼容性约束保留了冻结 C-ABI `bellbird_stream_enable_audiobook`、`crates/voice-models/src/text_frontend/prosody.rs` 文本韵律标点处理、`crates/voice-contract/` 既有类型注释，以及 `BbpackInstaller` 对旧包路径 `prosody/*` 的兼容逻辑与备份规则对 `prosody_models/` 目录的排除声明。Flutter UI 层（`app/lib/`）零 `prosody` 残留，由 `app/test/architecture_boundaries_test.dart`（Layer 4）与 CI 门禁共同守卫。

---

## 3. 导演分幕剧本：用户进入软件的注意力调度

### 第一幕：首次进入（机内无模型）
- **镜头目标**：3 秒内看懂“本机芯片能不能跑 → 选哪个模型 → 从哪下/导入”。
- **注意力规则**：
  - 屏上**零空壳播放控件**、**零无效顶栏**，整屏只给 `ModelSelectionPage`。
  - 双层稳定防溢出布局：第 1 行模型名独享全宽（最多 2 行折行）+ 右侧轻操作；第 2 行下沉体积与去冗余副标（模态已由左侧播音/音符图标表达，不再重复写“文字转语音”）。
  - 支持在线获取及本地单文件 SAF / ZIP64（>4 GiB `.bbpack`）导入；芯片不支持或待适配时禁用在线下载 CTA，改为说明原因 + 脱敏硬件简报复制。

### 第二幕：下载与安装（在线获取 & 本地导入单飞管线）
- **心理洞察**：用户能忍受慢，但不能忍受**停在 100% 不动**——那在大脑里等于“程序卡死了”。
- **注意力规则（三段式透明化）**：
  - 在线下载与本地 SAF 导入统一收敛为三阶段状态条：`① 下载/读取模型包` → `② 解压与校验` → `③ 装载引擎`。
  - **阶段 1**：在线下载显示实时百分比 + 已传/总大小 + 传输速率（`MB/s` / `KB/s` / `B/s`）；本地 SAF 导入显示阶段与已读取字节进度（不展示网络速率，`bytesPerSecond = 0`），二者均支持随时「取消」。
  - **阶段 2**：在线整包验签（`verifying`）为不定长细进度条（本地导入验签在有进度上报时显示百分比），进入解压（`extracting`）阶段后切换为真实解压字节百分比，依然支持「取消」。
  - **阶段 3（`initializing`）**：原子落盘后切换为不定长装载 NPU 进度条并禁用取消，避免半初始化状态。
  - 后台切回前台后自动重附着活跃下载/导入进度，保留 `ModelSelectionPage` 不丢失上下文。

### 第三幕：日常冷启动与热切换（Braun RT 20 校准刻度表舞台）
- **注意力规则（柔和过渡、模态直达、零闪烁错觉）**：
  - **0–280ms**（热启动或极快返回）：`TerminalBootWorkspace` 受 280ms 防闪烁门控抑制（`showLoadingHint == false`），保持安静背景不弹多余文字。
  - **>280ms**（冷启动加载，或热切换返回首页后状态刷新耗时 >280ms）：
    - 基于持久化原子 `UiAppearance`（`modality` / `sourceKey` / 调色板）直达对应模态的冷启动校准舞台，**彻底消除冷启时先闪 TTS 朗读窗再跳音乐的视觉割裂**。
    - 中央呈现致敬 **Braun RT 20 的线性校准刻度表（`BraunLinearScale`）** 与对称模态图标，实时播报初始化阶段（扫包 → 验签缓存 → 装载 NPU），**冷启动校准阶段不渲染播放键**（`showControls == false`）。
    - 顶栏眉标同步呈现柔和胶囊 `校准中`（`engineCalibrationBadge`，就绪后原地平滑切换为单闪电 `⚡` 或 CPU 芯片图标），底部提供 `切换模型 ›` 兜底入口。

### 第四幕：语音主舞台（TTS 就绪态 — VoxCPM2 / Ming 3.0）
- **顶栏方案 1C 精修（安静底座眉标 + 主角体验标题）**：
  - **左上双层层级**：上行眉标（点击直达 `ModelSelectionPage` 切换模型，支持进程内热重载并保留重启兜底）展示 `[播音/🎵 模态图标] + 隐私安全短名 + 单闪电 ⚡ / 芯片图标 + ›`；下行大字保留当前音色/角色主角标题（`hasVoiceListAction` 时带 `▾`）。
  - **右上动作区极致纯粹**：仅保留 `+`（`canCreateRole`）与**常驻 `⚙` 设置按钮**，为长模型名与多语标题释放最大横向空间。
- **底部操控台**：
  - 中央严格保持**无外圈裸 48px 主播放键**（绝不套多余边框或圆环），配合 `HapticFeedback.mediumImpact()` 触感反馈。
  - 左右切换音色键严格受 `supportsVoiceSwitching`（`!isMusic && voices.length > 1`）门控：多音色时完整呈现 `[编辑文本]` `[上一音色]` `[▶ 播放]` `[下一音色]` `[音色/角色列表]`；单音色时隐藏左右切换键以保持对称。
  - 右下角槽位受 `hasVoiceListAction`（`supportsVoiceSwitching || canCreateRole`）门控：即使当前仅 1 个音色但 `canCreateRole == true`，右下角仍展示角色列表入口以便新建角色；仅当单只读音色且不支持克隆/建角色（`!hasVoiceListAction`）时，才切换为「模型/音色信息」抽屉（一键跳转「切换模型」），不再伪装成设置齿轮。
- **全套二级抽屉视觉统一（v4 无卡片细线 + 1.5px 统一图标）**：
  - `ReadingSettingsSheet`、`ExcerptEditorSheet`、`VoiceListSheet` 统一采用 `0.8px` 细线分割行、无厚重圆角卡片、`>= 44dp` 热区（行 `>= 48dp` / `56dp`）与 24u / 1.5px Braun 几何细线图标。
  - 音色列表选中行使用左侧 `2.5px × 20px` 圆头激活条 + 极淡 `accent` 底色 + `accent` 标题色；试听范文选中行保持同一视觉语法并配 1.5px 几何对勾，清晰区分「当前激活项」与「点击切换/试听」。

### 第五幕：Infinity FM 音乐主舞台（ACE Flash · Wave 1–5 已落地）
- **核心隐喻**：同一台 Braun 离线终端从「朗读机」变形为**「口袋里的无限电台 + 本地随身听 + 便携光学分享收音机」**——零 Prompt 打开即听，绝不让用户对着空白输入框发呆。
- **四段式插槽与用户锁定审美铁律**：
  1. **Header Slot**：上行 `🎵 ACE Flash ⚡ ›`（一步切回朗读模型）；下行大字当前频率名（如 `深夜微醺 · Lo-Fi ▾`，点击直达可编辑官方 7 台 + 自建 FM 频点目录）。自动隐藏 `+` 角色创建。
  2. **Canvas Slot（`InfinityFmCanvas`）**：
     - **`34ms` 低功耗 Braun 穿孔点阵波（`BraunDotMatrixWave`）**，支持直接拖拽 Seek（节流 `<= 30 fps`）。
     - **FM 刻度尺 + 等宽时间码**：Rolling 连续会话显示累积时间码（如 `02:14 ∞`）；收藏心形按钮 **`♡`** 移至时间码旁，释放底部五键对称空间。
     - **可轻触 `Up Next` 预热条**：实时展示预缓冲状态与 `LM 编曲 → DiT 渲染 → 解码` 阶段反馈。
     - **严格遵守已锁定红线**：主屏不放冗余 `[纯器乐 | 人声]` 二选一开关，也不放无语义小圆点。
  3. **Bottom Control Deck（`InfinityFmControls`）**：
     - 中央严守**无外圈裸 48px `▶ / ⏸` 主播放键**。
     - **对称 5 键语义**：`[调频 / 拟物创作台]` `[⏮ 回听上一首]` `[▶ / ⏸ 无尽流]` `[⏭ 换一段 / 切下一首]` `[电台与收藏库]`（`♡` 收藏已收至时间码旁）。
  4. **拟物创作台与纯档案双页收藏（Wave 2）**：
     - **统一 FM 频点模型（`FmStation`）**：可编辑官方 7 台 + `[+]` 自建 FM 频点（`language: 'auto'` 自动识别中文/英文歌词）。
     - **`256f / 10.24s` 单窗口试测**：创作台内实测本机各档位速度，避免短窗失真。
     - **零括号信纸写词（`LyricStationerySheet`）** + **`歌曲 | 词稿` 双页收藏（`RadioLibrarySheet`）**，维护 `1 词稿 → N 首作品` 溯源关系。
  5. **会话续播、双过渡分离与双声码器后端（Wave 3–4）**：
     - **进程级 `MusicSessionHost` + 5 首 LRU `MusicSessionCache`**：退出页面或切回前台无缝续播并支持回听最近 5 首。
     - **双过渡模式严格分离**：不同曲目/非 Rolling 切换走 `ALBUM_BREATHING_GAP`（1.2s 淡出 + 0.6s 呼吸静默 + 0.15s 柔入）；同 Rolling 会话内衔接走 `ROLLING_SHORT_SPLICE`（0.2s 短相位衔接）并持续累加 `02:14 ∞` 时间码；**手动切歌走 0.25s 短交叉淡化（`MANUAL_SKIP_FADE_FRAMES`）**。
     - **NPU‖GPU 并发与双声码器后端**：通过 `npuReleased` 提前释放 NPU 许可触发下一段预生成；声码器同时支持 V79 **All-NPU FP16 声码器**（`dec_pre`/`dec_front`/`dec_tail` 配合流式立体声 iSTFT，`#235`/`#240`）与 **Vulkan 256f 声码器**（`libvk_ace_decoder.so`，`#234`）。
     - **锁屏随身听与温控退让**：Android `MediaSession` 前台服务（`MusicPlaybackService`）承接锁屏/蓝牙线控切歌，高热温控降档由 `StereoMusicPlayer` / `MusicThermalPolicy` 结合系统与电池温度策略统一管理。
  6. **Braun 手提袖珍收音机实体分享海报（Wave 5, `#254`）**：
     - **零二维码光学乐谱**：将电台频点/风格/歌词/Seed 编码进收音机穿孔网罩点阵（`BraunPunchCodec`），导出实体海报 PNG；在 App 内通过零权限系统选图即可**离线光学识图还原**（不挂全域 `ACTION_SEND image/*`，零新增敏感权限）。

### 第六幕：跑分与排障（信任闭环）
- **不服跑个分（`BenchmarkPage`）**：`ModelCapabilities.benchmarkKind`（`none` / `ttsRtf` / `musicRtf`）用于描述当前活跃模型的跑分能力与模态（设置页/模型管理页的跑分入口本身不以 `benchmarkKind` 做显隐门控）；TTS（`BenchmarkKind.ttsRtf`，`PublicSelfCheck.run`）与 Music（`BenchmarkKind.musicRtf`，`PublicSelfCheck.runMusic`）均已实现真实自检、RTF / TTFA 汇报及真实后端（`NPU`/`CPU`）标识；当前通道层（`DiagnosticsChannelHandler.runModelBenchmark`）统一返回状态码 `OK`、`BUSY`、`CANCELLED`、`ENGINE_NOT_READY` 或 `FAILED`。
- **本地诊断自检（`DiagnosticsPage`）**：面向 TTS 自检链路（`PublicSelfCheck.run`）提供自检 WAV 导出与脱敏报告，100% 本地运行、零隐私字段、绝不暴露私有 `.qtts` 或 WAV 绝对路径。

---

## 4. 能力驱动 UI 契约（`ModelCapabilities`）

为贯彻沙漏架构（禁止在 Flutter 层硬编码模型 ID，也禁止动冻结的 `crates/voice-contract/` C-ABI），能力信息沿 `Rust Pipeline Trait -> Kotlin EngineBridge.getEngineStatus() -> Flutter EngineStatus / ModelCapabilities` 单向流动：

```dart
enum ModelModality { tts, music }

enum BenchmarkKind { none, ttsRtf, musicRtf }

/// 由活跃模型运行时能力与已加载音色共同决定的只读 UI 契约。
class ModelCapabilities {
  const ModelCapabilities({
    this.modality = ModelModality.tts,
    this.supportsVoiceSwitching = false,
    this.supportsVoiceCloning = false,
    this.supportsStyleControl = false,
    this.roleCatalogAvailable = false,
    this.systemTtsEligible = true,
    this.benchmarkKind = BenchmarkKind.ttsRtf,
  });

  final ModelModality modality;
  final bool supportsVoiceSwitching; // !isMusic && voiceCount > 1
  final bool supportsVoiceCloning;   // !isMusic && status.supportsVoiceCloning
  final bool supportsStyleControl;   // !isMusic && status.supportsStyleControl
  final bool roleCatalogAvailable;   // !isMusic && role catalog available
  final bool systemTtsEligible;      // modality == tts
  final BenchmarkKind benchmarkKind; // !ready ? none : (isMusic ? musicRtf : ttsRtf)

  bool get canCreateRole =>
      roleCatalogAvailable && (supportsVoiceCloning || supportsStyleControl);
  bool get hasVoiceListAction => supportsVoiceSwitching || canCreateRole;
}
```

### 组件显隐单一真源矩阵

| UI 组件 / 槽位 | 决策依据（`ModelCapabilities`） | 禁止的反模式 |
| :--- | :--- | :--- |
| 顶栏 `⚙` 设置按钮 | **永远显示**（固定右上角） | 禁止在单音色时移到右下角 |
| 顶栏 `+` 新建角色 | `canCreateRole` | 禁止用 `modelName.contains('voxcpm')` |
| 顶栏标题下拉 `▾` | `hasVoiceListAction \|\| modality == music` | 禁止无交互却显示箭头 |
| 模型眉标加速图标 | 按 `htpActive` 显示单闪电 `⚡` / 芯片图标（`null` 时不显示） | 禁止把未知 `null` 强转 `CPU`，禁止占右上角重复写文字 |
| 模型列表行布局 | 第 1 行独占模型名（最多 2 行）+ 右侧轻操作；第 2 行体积与去冗余副标，已跑分直接显示可点击 `RTF x.xxx ›` | 禁止把长模型名、体积与多段跑分文案挤在同一行 |
| 中心主画布 | `modality`（`tts -> ReadingWindow`, `music -> InfinityFmCanvas`） | 禁止在同一页面堆叠两套画布；禁止音乐主屏堆 `[纯器乐\|人声]` 或无语义小圆点 |
| 中央主播放键 | **无外圈裸 48px** 图标按钮（全模态统一） | 禁止给播放键套多余圆圈边框 |
| 系统朗读引导与保活组 | `systemTtsEligible` | 禁止在音乐模型下提示挂载系统 TTS |
| 底栏左右切音色键 | `modality == tts && supportsVoiceSwitching` | 禁止单音色显示无效灰按钮 |
| 底栏右下角槽位 | TTS 多音色/可建角色 → 角色列表；TTS 单只读音色 → 模型/音色信息；Music → 电台与收藏库 | 禁止按钮无解释消失或变成设置 |

---

## 5. Bellbird UI/UX 六条铁律（Design Doctrine）

1. **状态可见性铁律**：任何耗时超过 300ms 的本地 I/O、校验、解压、NPU 装载或推理准备，必须有明确阶段名称与进度反馈，严禁静默转圈或卡在 100%。
2. **一屏一主角铁律**：遵循 Braun 减法美学与 v4 无卡片细线语言，每屏只保留一个视觉焦点，不为低频选项增加重卡片或额外弹窗；全模态统一无外圈裸 48px 主播放键。
3. **能力驱动铁律**：所有控件的显隐、文案与底部操控台语义必须由 `ModelCapabilities` 驱动，禁止模型名硬编码，禁止保留无 UI 表现的幽灵开关。
4. **导航锚点稳定铁律**：全局高频入口（如顶栏 `⚙` 设置）空间位置恒定，不因模型能力差异而瞬移。
5. **硬件真值铁律**：NPU/CPU 徽标、RTF、解压字节数必须来自底层真实回调；拿不到真值就留空或标注“未知”，绝不伪造。
6. **去冗余信息铁律（Zero Information Redundancy）**：同一模型或功能实体在同一视图中只出现一次——「已安装」与「可获取」严格互斥，不重复堆砌已拥有的选项与次级技术标识；删除本地模型后自动回流至「可获取」列表。

---

## 6. 已落地里程碑与「架构即功能」演进蓝图

### 6.1 已落地里程碑（`origin/main` `fe5f288` + Flutter R1–R3）

| 里程碑 | 代表 PR / 提交 | 核心交付 |
| :--- | :--- | :--- |
| **UX 基础与能力契约** | `#106` / `#108` / `#109` / `#110` | Ming `PipelineDiagnostics` 修复、三段式下载进度、防闪烁冷启动反馈、`ModelCapabilities` 四段式插槽与单音色信息抽屉 |
| **去冗余与 1C 顶栏精修** | `#114` / `#115` / `#121` | 模型互斥列表 + 播音/音乐双模态图标、方案 1C 眉标直切 + 双层防溢出、v4 无卡片细线设置页 + 1.5px 统一图标家族 + 无外圈裸 48px 触感 |
| **Infinity FM 端侧无尽音乐全栈** | `#145`–`#148` / `#152`–`#155` / `#164` / `#170` / `#172` / `#177` / `#234` / `#235` / `#240` | 16 KB 对齐进程内 Vulkan / V79 All-NPU FP16 双声码器、`bellbird_music_*` C-ABI/JNI（零改动冻结 ABI）、48 kHz 立体声、NPU‖GPU 并发流、Rolling Latent 续写、锁屏 `MediaSession` 与温控退让 |
| **单飞安装管线、工程分层与去幽灵** | `#150` / `#156` / `#161` / `#165` / `#168` / `#176` / `#178` / `#179` / `#244` | `soc_registry.toml` 生成 Kotlin/Dart 表、单文件 SAF 与 ZIP64、`ModelStoreController` 上提、Android 7 子包治理、物理移除 `voice-prosody`（`-6.8k LOC`） |
| **Wave A 表现层收口** | `#182` | `ExcerptEditorSheet` 与 `VoiceListSheet` 全面收口至 v4 无卡片 `0.8px` 细线 + 1.5px 统一几何图标 + 左侧激活指示条 |
| **音乐体验 Wave 1–5** | `#236` / `#242` / `#247` / `#248` / `#254` | RT 20 线性校准刻度表冷启、拟物创作台与信纸写词、`MusicSessionHost` 5 首 LRU + `34ms` 穿孔点阵波拖拽、双过渡分离与 `02:14 ∞` 时间码、Braun 手提收音机零二维码光学分享海报 |
| **Flutter 架构重构 R1–R3** | `76f151a` / `2627e75` | 抽出模态流程 Coordinator 瘦身主壳、`infinity_fm/` 拆 4 子包、拆出 `MusicStudioController` 与 `MusicBenchmarkTracker`、清零全部 11 处 `core -> features` 倒挂与全部 Feature 循环依赖（严格 DAG）、落地 `app/test/architecture_boundaries_test.dart` 自动守卫 |
| **Wave 6A–6C 统一设计系统与 8 色 OKLCH** | `#268` / `#271` / Wave 6C-1 / Wave 6C-2 | 收敛 10 元素博朗设计系统（`BraunTerminalStage` / `BraunFullPage` / `BraunSheetScaffold` / `BraunScriptStage` / `BraunAcousticGrille` / `BraunCrystalProgressBar` / `BraunLinearScale` / `BraunSignalTriad` / `BraunPrimaryButton` / `BraunEtched*`）；零后台动画；全抽屉与二级页适配暗/浅双壳；物理合并唯一 8 色 OKLCH 单表 `MorandiPalette.allPalettes`（兼容旧海报 `0..4`，索引 `3` 升级为经典浅铝 `oatKhaki`、`6` 为浅瓷 `celadonPorcelain`、`5/7` 为焦糖陶土/黛青墨）；7 个官方电台一机一色（`1/4/3/6/0/2/5`）；Dart & Kotlin 分享海报 `MAX_PALETTE_INDEX = 7` 由 OKLCH 单源派生并严守光学明度不变量 |

### 6.2 已落地的「架构即功能」Flutter 严格 DAG 目录结构（`app/lib/`）

在 Android 侧完成 7 子包治理（`#179`）与 Flutter **R1–R3** 分层收口后，`app/lib/` 目录树直接镜像产品功能树，且由 `app/test/architecture_boundaries_test.dart` 随每次 `flutter test` 自动强制守卫：

```text
app/lib/
├── main.dart                     # 薄入口（启动与主题装配）
├── core/                         # 跨模态中性底座（严格禁止 import shell/ 或 features/）
│   ├── capabilities/             # ModelCapabilities + TerminalWorkspace 四插槽接口
│   ├── platform/                 # 按域拆分 Bridge（engine / model_store / tts / music / diagnostics）
│   │   └── models/               # 纯平台传输 DTO（diagnostic_snapshot / model_benchmark / model_guide_info / soc_arches_gen / reading_setup / music_playback_state / music_platform_models）
│   ├── design/                   # 10 元素博朗/OKLCH 视觉原语（braun_crystal_progress_bar / braun_linear_scale / braun_primitives / braun_script_stage / braun_signal_triad / braun_play_button / braun_speaker_grille / morandi_palettes / sheet_container / player_symbol / voice_ribbon）
│   └── l10n/                     # 多语种文案（en / zh / es / th）
├── shell/                        # Braun 四段式薄外壳（禁止直接 import 二级抽屉/编解码器）
│   ├── braun_voice_home.dart     # 主壳（通过 Coordinator 编排弹窗，经 onOpenBenchmark 注入跑分导航）
│   ├── voice_header.dart         # 方案 1C 双层顶栏
│   ├── reading_settings_sheet.dart # 设置抽屉（受 systemTtsEligible 门控）
│   └── terminal_boot_workspace.dart # 模态中性 RT 20 启动校准页（Wave 1, #236）
└── features/                     # 1:1 镜像功能树的严格无环 DAG（0 循环依赖）
    ├── models/                   # F1 + F6.1 模型探测、三段式下载/导入与本地仓库（零依赖 diagnostics/）
    ├── tts_reading/              # F2 朗读窗、游标、试听文本抽屉、音色列表、TtsReadingCoordinator、HomePlaybackController
    ├── voice_studio/             # F3 声音工坊（RoleEditor / Trim / InlineRecorder / RoleApi，零依赖 tts_reading/）
    ├── infinity_fm/              # F5 无尽电台（已细分为 4 个清晰子包）
    │   ├── player/               # 主舞台画布、34ms 穿孔点阵波、对称 5 键、Coordinator、播放/续播/预缓冲/Rolling 状态机
    │   ├── studio/               # 拟物创作台、触觉控件、FM 频点存储、零括号信纸写词、256f 试测与 MusicStudioController
    │   ├── library/              # 歌曲|词稿双页收藏抽屉与收藏控制器
    │   └── poster/               # Braun 手提收音机海报绘制、穿孔编解码与离线光学导入抽屉
    └── diagnostics/              # F6.3–6.4 双模态跑分与隐私自检
```

- **自动化架构边界守卫**（`app/test/architecture_boundaries_test.dart`）：
  1. **Layer 1**：`core/` 严禁 import/export `shell/` 或 `features/`；
  2. **Layer 2**：`features/` 域间依赖 DFS 检测 **0 个循环依赖**，且显式禁止 `models -> diagnostics`、`voice_studio -> tts_reading`；
  3. **Layer 3**：`shell/braun_voice_home.dart` 严禁直接 import 二级抽屉或编解码实现；
  4. **Layer 4**：`app/lib/` 全文件零 `prosody` 幽灵残留；
  5. **纯 Dart 接缝**：`music_playback_state.dart`、`music_radio_policy.dart`、`music_continuation_state.dart` 零 `package:flutter`、`dart:ui`、`music_radio_models` 导入。
- **远期演进备注**：`HomePlaybackController` 目前暂留 `features/tts_reading/` 兼管引擎冷启动、语言偏好与崩溃恢复会话，待未来接入第 3 模态（如实时对话/ASR）时再抽出中性 `core/engine/engine_session_controller.dart`。

> 注：设计评审阶段的 Morandi 视觉示意图保存在本地评审工作区（不入库二进制大图），所有正式视觉规范以上述文字与能力契约为单一真源。
