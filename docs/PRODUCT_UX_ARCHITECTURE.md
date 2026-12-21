# Bellbird 产品架构与功能主导 UI/UX 设计文档

> **视角**：用户（User）+ 导演（Director）
> **核心准则**：功能主导 UI/UX（Function-Driven UI/UX）——先定义用户目标、完整功能树与运行时能力契约，再决定每一幕画面的主注意力分配与组件形态；绝不为旧界面硬塞按钮，也绝不在前端写死模型 ID 分支。
> **适用范围**：Bellbird Android App（Flutter 表现层 + Kotlin 桥接层 + Rust 端侧推理引擎），覆盖当前 TTS 家族（VoxCPM2、Ming 3.0）及未来端侧音乐模型（ACE Flash）。

---

## 1. 产品定位与导演总纲

Bellbird 不是一个“参数面板堆砌的 AI Demo”，而是一台**装在手机里的离线个人声音与音乐终端**（视觉语言致敬 Dieter Rams / Braun 功能主义工业设计与 Giorgio Morandi 低饱和建筑色板）。

用**导演思维**设计每一幕界面，必须回答三个问题：
1. **入场动机（Why is the user here?）**：用户点开图标这一秒，心里最想做成哪一件事？
2. **主注意力预算（What is the ONLY lead actor on screen?）**：同一帧画面只允许一个绝对主角（占 60–70% 视觉权重），其余元素要么服务主角，要么收进二级抽屉。
3. **能力诚实性（What can the active model ACTUALLY do?）**：界面上出现的每一个控件都必须绑定到当前活跃模型的真实能力；不能做的事不放假按钮，正在干重活（下载、解压、验签、唤醒 NPU）必须坦诚播报进度。

### 1.1 四类典型用户入场意图

| 剧本角色 | 触发场景 | 核心心理诉求 | 10 秒内最怕遇到什么 |
| :--- | :--- | :--- | :--- |
| **首次体验者** | 刚装好 Core APK，机内无模型 | 迅速知道自己手机支不支持；一键装好模型听到第一句真人朗读 | 白耗 1.7 GB 流量；下载 100% 卡死以为崩了 |
| **日常听书用户** | 准备用微信读书/阅读 App 听书 | 听两句确认音色顺耳、系统 TTS 已挂好，立刻切后台闭眼听书 | 打开 App 只见转圈不知道在干嘛；设置入口换了模型就找不到位置 |
| **声音/音乐创作者** | 想克隆新角色或离线生成配乐 | 低阻力进入创作流（录 10 秒声音 / 写几句风格词），快速听到结果并导出 | 功能入口藏太深，或 TTS/音乐两套不相关控件互相打架 |
| **极客/尝鲜用户** | 切换新模型（如 Ming 3.0）或新芯片 | 跑个分看真实 RTF / TTFA，确认确实跑在 NPU 上而非回退 CPU | 跑分直接报错失败；明跑在 NPU 却误显 CPU |

---

## 2. 完整功能树（Function Tree）

所有界面结构、导航层级与组件插槽均由以下功能树派生。括号内标注该分支的**运行时能力前置条件（Capability Gate）**与**注意力层级**（`L1 主舞台` / `L2 快捷抽屉` / `L3 管理与工具页`）。

```mermaid
flowchart LR
    Root["Bellbird 端侧音频终端"]

    Root --> F1["F1. 启动与就绪链路"]
    Root --> F2["F2. 语音朗读与试听<br/>(modality: tts)"]
    Root --> F3["F3. 声音工坊<br/>(voiceCloning / styleControl)"]
    Root --> F4["F4. 系统朗读托管<br/>(systemTtsEligible)"]
    Root --> F5["F5. 音乐创作<br/>(modality: music · 规划)"]
    Root --> F6["F6. 模型、算力与自证<br/>(全模态通用)"]

    F1 --> F1a["F1.1 芯片探测与准入分流<br/>(支持 / 不支持防白下 / 待适配上报)"]
    F1 --> F1b["F1.2 首次模型获取<br/>(国内站 / 国际站 / 本地文件夹)"]
    F1 --> F1c["F1.3 三段式安装透明反馈<br/>(下载 → 解压校验 → 装载 NPU)"]
    F1 --> F1d["F1.4 冷启动分阶段唤醒<br/>(扫包 → 验签缓存 → 唤醒 NPU)"]

    F2 --> F2a["F2.1 流式试听与跟读<br/>(播放/暂停/跳行/玻璃游标)"]
    F2 --> F2b["F2.2 试听文本管理<br/>(多语精选范文 / 自定义文本)"]
    F2 --> F2c["F2.3 音色/角色切换<br/>(多音色切换 / 单音色透明说明)"]

    F3 --> F3a["F3.1 文字捏音色<br/>(Voice Design 试听与固化)"]
    F3 --> F3b["F3.2 零样本音色克隆<br/>(10s 内联录音 / 音频导入剪辑)"]
    F3 --> F3c["F3.3 角色资产管理<br/>(编辑/复制/删除/WAV 锚点导出)"]

    F4 --> F4a["F4.1 系统默认 TTS 挂载引导"]
    F4 --> F4b["F4.2 息屏与后台保活引导<br/>(电池无限制 / HyperOS 自启)"]
    F4 --> F4c["F4.3 零 Flutter 纯原生后台合成"]

    F5 --> F5a["F5.1 风格与词曲编排<br/>(Prompt / 预设 / 纯音乐or人声 / 歌词 / 时长)"]
    F5 --> F5b["F5.2 分阶段生成反馈<br/>(LM 编曲 → DiT 去噪 → 音频解码)"]
    F5 --> F5c["F5.3 波形回放、变体与导出<br/>(Seed 重抽 / 游标定位 / WAV 导出 / 作品库)"]

    F6 --> F6a["F6.1 本地模型仓库<br/>(切换 / 新增下载 / 本地导入 / 删除)"]
    F6 --> F6b["F6.2 算力真相徽标<br/>(NPU / GPU / CPU · 未知不伪装)"]
    F6 --> F6c["F6.3 单模型性能跑分<br/>(不服跑个分 · RTF/TTFA/分享)"]
    F6 --> F6d["F6.4 本地自检与隐私诊断<br/>(WAV 自检导出 / 脱敏报告)"]
    F6 --> F6e["F6.5 应用语言与无障碍<br/>(系统/中/英/西 · 触觉与读屏)"]
```

### 2.1 功能节点到交互落点详表

| 编号 | 功能模块 | 能力前置条件 | 落点层级 | 主注意力定位 | 当前状态与缺口 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **F1.1** | 芯片准入分流 | 无（启动即探测） | L1 全屏引导 | 阻止不支持芯片白耗流量 | 已实现（v4 无卡片芯片指引） |
| **F1.3** | 下载/安装进度 | 在线获取 `.bbpack` | L1/L3 页脚 | **消除 100% 假卡死焦虑** | **缺口**：解压/校验/初始化未上报进度 |
| **F1.4** | 冷启动加载反馈 | 机内已有模型 | L1 主舞台 | **取代沉默转圈，建立预期** | **缺口**：`PreviewPhase.loading` 无文案与阶段 |
| **F2.1** | 朗读窗与游标 | `modality == tts` | L1 主舞台中心 | 绝对主角（60%+ 视觉权重） | 已实现 |
| **F2.3** | 音色/角色切换 | `modality == tts` | L1 顶栏 + 底栏 | 高频次焦点 | **缺口**：单音色时右下角变设置齿轮，造成入口漂移与困惑 |
| **F3.\*** | 声音工坊 | `voiceCloning \|\| styleControl` | L1 顶栏 `+` → 二级页 | 仅支持模型显露，零噪音 | 已实现（VoxCPM2 启用，Ming 自动隐藏） |
| **F4.1** | 系统 TTS 引导 | `systemTtsEligible` | L1 操控台上方 | 未开启时轻胶囊，开启后自动隐退 | 需绑定 `systemTtsEligible`，未来音乐模型自动隐藏 |
| **F5.\*** | 音乐创作画布 | `modality == music` | L1 主舞台中心 | 波形 + 元数据条 + 词曲预览 | 规划态（随 ACE Flash 落地，先建插槽架构） |
| **F6.1** | 模型管理 | 全模态 | L2 设置 → L3 页面 | 一键切换与获取模型 | 已实现（可从单音色底栏增加快捷直达） |
| **F6.2** | NPU/CPU 徽标 | 全模态 | L1 顶栏右侧 | 常驻可信度背书 | 已修复（PR 1 已落地 `MingPipeline::diagnostics()`） |
| **F6.3** | 不服跑个分 | `supportsBenchmark` | L2 设置 / L3 模型行 | 实测 RTF 大字结论 | 已修复（PR 1 已落地 `public_self_check`） |

---

## 3. 导演分幕剧本：用户进入软件的注意力调度

### 第一幕：首次进入（机内无模型）
- **镜头目标**：3 秒内看懂“本机芯片能不能跑 → 选哪个模型 → 从哪下”。
- **注意力规则**：
  - 屏上**零空壳播放控件**、**零无效顶栏**，整屏只给 `ModelSelectionPage`（已做到）。
  - 模型行用最小信息密度呈现：`模型名 + 体积 + 能力标签`（例如 `VoxCPM2 2.0B · 1.57 GB · 文字转语音 · 音色克隆`；`Ming 3.0 TTS 0.5B · 1.72 GB · 文字转语音`）。
  - 芯片不支持或待适配时，禁用在线下载 CTA，改为说明原因 + 脱敏硬件简报复制。

### 第二幕：下载与安装（最容易引发烦躁的 15–60 秒）
- **心理洞察**：用户能忍受慢，但不能忍受**停在 100% 不动**——那在大脑里等于“程序卡死了”。
- **注意力规则（三段式透明化）**：
  - 页脚进度区改为显式的三阶段状态条：`① 下载模型包` → `② 解压与校验` → `③ 装载引擎`。
  - **阶段 1（`downloading`）**：显示实时百分比 + 已下/总大小 + 速度（如 `正在下载模型包 (1/3) · 68% · 1.17 / 1.72 GB · 18.4 MB/s`），支持随时「取消」。
  - **阶段 2（`verifying` / `extracting`）**：下载到达最后字节后**立即切换文案**为 `正在校验并解压模型包 (2/3)`，进度条归零后按真实解压字节从 0% 走到 100%（带 `1.10 / 1.72 GB`），依然支持「取消」。
  - **阶段 3（`initializing`）**：原子落盘后切换为 `正在装载并唤醒 NPU 引擎 (3/3)` + 流动细进度条，完成后无缝进入主舞台。

### 第三幕：日常冷启动（已有模型，等待 3–10 秒唤醒 NPU）
- **心理洞察**：老用户一进来看到熟悉的莫兰迪背景和朗读文本，会下意识去点播放；如果只看到一个无说明的圆圈在转，用户无法判断是在“生成语音”还是“模型坏了”。
- **注意力规则（柔和过渡、真实播报）**：
  - 0–300ms（热启动/极快设备）：不弹额外提示，保持无闪烁极简体验。
  - >300ms（真实冷加载）：
    - 顶栏模型眉标右侧呈现柔和胶囊 `装载中`（就绪后原地平滑切换为单闪电 `⚡` 或 CPU 芯片图标，不再占用右上角独立徽标位）。
    - 中心朗读窗口降低至 ~45% 不透明度，视觉上明确“舞台正在点亮、尚未就绪”。
    - 底部操控台上方浮现轻盈的三步微指示器：`校验模型 → 装载 NPU → 就绪` + 单行说明（如 `正在唤醒 Hexagon NPU 引擎…`）。
    - 若用户在加载期提前点了播放键（`PreviewPhase.queued`），文案即时切为 `引擎就绪后将自动开始朗读…`，把焦虑转化为“已帮你排队”的安心感。

### 第四幕：语音主舞台（TTS 就绪态 — VoxCPM2 vs Ming 3.0）
- **主焦点**：居中朗读窗口（`ReadingWindow`）+ 底部居中的播放键（`TransportKey`）。
- **顶栏方案 1C 精修（安静底座眉标 + 主角体验标题）**：
  - 模型是安静的底层底座，音色/曲风才是主角。
  - **左上双层层级**：上行眉标（点击直达 `ModelSelectionPage` 切换模型）展示 `[播音/🎵 模态图标] + 隐私安全模型名 + 加速极简图标（NPU 仅闪电 ⚡ / CPU 仅芯片图标，零冗余文字）+ ›`；下行大字保留当前音色/角色主角标题（多音色/可建角色带 `▾`）。
  - **右上动作区极致纯粹**：移除独立的 `NPU/CPU` 徽标，仅保留 `+`（`canCreateRole`）与**常驻 `⚙` 设置按钮**，为长模型名与多语标题释放最大横向空间。
- **导航稳定性铁律（解决“右下角按钮消失/漂移”）**：
  - **顶栏右上角永远保留 `⚙` 设置按钮**，不随单音色/多音色切换而搬家。
  - **顶栏 `+` 按钮**：仅由 `capabilities.canCreateRole`（`voiceCloning || styleControl`）控制显隐。
  - **底部五键槽位保持语义清晰**：
    - 当 `voices.length > 1` 或 `canCreateRole == true`：`[编辑文本]` `[上一音色]` `[▶ 播放]` `[下一音色]` `[音色/角色列表]`。
    - 当模型仅含 1 个只读内置音色且不支持克隆（如当前单音色 Ming 包）：隐藏左右切音色键保持对称，**右下角不再伪装成设置齿轮**，改为「模型/音色信息」入口（点开轻量 Sheet 明确告知：“当前模型内置 1 个音色（灵小柔），不支持克隆”，并提供一键跳转「切换模型」）。
- **关于 Ming 3.0 官方内置音色的核实结论**：
  - 上游 InclusionAI Ming 3.0 TTS 官方存在多个预设 IP 音色（旗舰包括中文女声「灵小柔」、中文男声「灵楷」，以及英文 `US_Emma`、`UK_George`、`UK_Charlotte` 等），且本仓库 `tools/ming-export/pack.py` 已支持多 `--voice` 打包。
  - 但重打并重签发布 1.72 GB `.bbpack` 属于模型发布工程，**本阶段按决策暂不做重打包**，先通过上述 UI 一致性规则让单音色模式体验清晰无困惑；未来重打多 IP 包时，UI 将自动点亮多音色切换。

### 第五幕：音乐主舞台（面向未来 ACE Flash 的能力自适应）
- **核心原则**：用户切换到音乐模型时，**不是换一个 App**，而是同一台 Braun 音频终端从「朗读机」自然变形为「离线音乐创作台」。
- **四段式外壳保持不变，插槽按 `ModelCapabilities` 切换**：
  1. **Header Slot**：左标题显示当前曲风预设/模型名（带 `▾`），右区显示 `[NPU]`（或 `[NPU · GPU]`）+ 常驻 `⚙` 设置，自动隐藏 `+` 角色创建。
  2. **Canvas Slot**：`ReadingWindow` 替换为 `MusicCanvas`——上部 Braun 极简几何频谱波形 + 等宽时间码；中部无卡片细线参数条（风格标签 · BPM · 时长 · `[纯音乐 | 人声]`）；下部紧凑词曲/提示词预览；右侧复用 `VerticalGlassVernier` 做时间轴拖拽。
  3. **Status Slot**：彻底隐藏「设为系统默认朗读引擎」胶囊（因为音乐模型 `systemTtsEligible == false`）；生成时复用该槽位播报 `LM 编曲 → DiT 渲染 → 音频解码` 阶段进度。
  4. **Bottom Control Deck**：五键语义映射为 `[编辑提示词/歌词]` `[重抽变体]` `[▶ 生成 / 播放]` `[导出 WAV]` `[曲风/作品库]`。
  5. **Settings Sheet**：`systemTtsEligible == false` 时自动折叠或灰显系统 TTS 与息屏朗读保活项，保留模型管理、跑分、诊断、语言。

### 第六幕：跑分与排障（信任闭环）
- **不服跑个分（Benchmark）**：任何声称支持自检的模型（包括 Ming 3.0）必须实现 `PipelineDiagnostics`，产出真实 RTF、TTFA 与真实后端（`NPU`/`CPU`）。若某模型确未实现自检，必须返回显式 `UNSUPPORTED_MODEL` 提示，而非笼统报错 `FAILED`。
- **本地诊断**：保持 100% 本地运行、零隐私字段、用户主动复制或导出。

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
    this.systemTtsEligible = true,
    this.benchmarkKind = BenchmarkKind.ttsRtf,
  });

  final ModelModality modality;
  final bool supportsVoiceSwitching; // voices.length > 1
  final bool supportsVoiceCloning;   // VoiceAnchorStore::supports_voice_cloning
  final bool supportsStyleControl;   // StyleControlPipeline present
  final bool systemTtsEligible;      // modality == tts
  final BenchmarkKind benchmarkKind;

  bool get canCreateRole => supportsVoiceCloning || supportsStyleControl;
  bool get hasVoiceListAction => supportsVoiceSwitching || canCreateRole;
}
```

### 组件显隐单一真源矩阵

| UI 组件 / 槽位 | 决策依据（`ModelCapabilities`） | 禁止的反模式 |
| :--- | :--- | :--- |
| 顶栏 `⚙` 设置按钮 | **永远显示**（固定右上角） | 禁止在单音色时移到右下角 |
| 顶栏 `+` 新建角色 | `canCreateRole` | 禁止用 `modelName.contains('voxcpm')` |
| 顶栏标题下拉 `▾` | `hasVoiceListAction \|\| modality == music` | 禁止无交互却显示箭头 |
| 顶栏 `NPU / CPU` 徽标 | 模型眉标尾缀按 `htpActive` 显示单闪电 / 芯片图标（`null` 时不显示，绝不伪装 CPU） | 禁止把未知 `null` 强转 `CPU`，禁止占右上角重复写文字 |
| 模型列表行布局（防溢出） | 第 1 行独占模型名（最多 2 行折行）+ 右侧轻操作；第 2 行下沉体积与去冗余副标，已跑分直接显示可点击 `RTF x.xxx ›` | 禁止把长模型名、体积与多段跑分文案挤在同一行 |
| 中心主画布 | `modality`（`tts -> ReadingWindow`, `music -> MusicCanvas`） | 禁止在同一页面堆叠两套画布 |
| 系统朗读引导胶囊 | `systemTtsEligible && ready` | 禁止在音乐模型下提示挂载系统 TTS |
| 底栏左右切音色键 | `modality == tts && supportsVoiceSwitching` | 禁止单音色显示无效灰按钮 |
| 底栏右下角槽位 | TTS 多音色/可建角色 → 角色列表；TTS 单只读音色 → 模型/音色信息；Music → 曲风/作品库 | 禁止按钮无解释消失或变成设置 |

---

## 5. Bellbird UI/UX 六条铁律（Design Doctrine）

1. **状态可见性铁律**：任何耗时可能超过 300ms 的本地 I/O、校验、解压、NPU 装载或推理准备，必须有明确阶段名称与进度反馈，严禁静默转圈或卡在 100%。
2. **一屏一主角铁律**：遵循 Braun 减法美学与 v4 无卡片细线语言，每屏只保留一个视觉焦点，不为低频选项增加重卡片或额外弹窗。
3. **能力驱动铁律**：所有控件的显隐、文案与底部操控台语义必须由 `ModelCapabilities` 驱动，禁止模型名硬编码。
4. **导航锚点稳定铁律**：全局高频入口（如顶栏 `⚙` 设置）空间位置恒定，不因模型能力差异而瞬移。
5. **硬件真值铁律**：NPU/CPU 徽标、RTF、解压字节数必须来自底层真实回调；拿不到真值就留空或标注“未知”，绝不伪造。
6. **去冗余信息铁律（Zero Information Redundancy）**：同一模型或功能实体在同一视图中只出现一次——「已安装」与「可获取」严格互斥，不重复堆砌已拥有的选项与次级技术标识；删除本地模型后自动回流至「可获取」列表。

---

## 6. 分阶段工程落地计划（单 PR 单主题）

结合仓库协作交付规范（`acp:antigravity@b` 实现 + `astra` 正确性审查 + Lead 品味把关），按优先级拆分为 4 个独立、可验证的小 PR：

1. **✅ PR 1（P0 · Rust Bug 修复，已合入）**：`fix(ming): implement PipelineDiagnostics for MingPipeline`
   - 已补齐 `MingPipeline::diagnostics()`（`is_htp_active` + `public_self_check`），修复 Ming 模型下 Benchmark / 自检失败与 NPU 徽标误报 CPU 问题，并补足 Rust 单测（见 `crates/voice-ming/src/pipeline.rs`）。
2. **PR 2（P1 · 下载三段式进度）**：`feat(models): emit staged download/verify/extract/init progress`
   - 打通 `BbpackInstaller` 解压字节回调、`ModelDownloadManager` 阶段事件（`downloading` / `verifying` / `extracting` / `initializing`）与 `ModelSelectionPage` 三段式进度页脚（含下载速率与真实字节进度）。
3. **PR 3（P1 · 冷启动分阶段反馈）**：`feat(startup): show staged engine loading feedback on home screen`
   - 打通 `EngineBridge` 初始化阶段事件流（`discovering` / `verifying` / `loading_npu` / `ready`），在 `BraunVoiceHome` / `PlayerControls` / `VoiceHeader` 实现 300ms 延迟淡入的三步微进度与顶栏装载状态胶囊。
4. **PR 4（P2 · 能力驱动插槽与导航稳定化）**：`refactor(app): introduce ModelCapabilities and stable slot-based home shell`
   - 落地 `ModelCapabilities` 契约，固定顶栏 `⚙` 设置位置，优化单只读音色右下角「音色/模型信息」Sheet，解耦 `BraunVoiceHome` 为四段式插槽结构，为后续 ACE Flash 音乐模型接入零返工铺平道路。

> 注：设计评审阶段的 Morandi 视觉示意图保存在本地评审工作区（不入库二进制大图），所有正式视觉规范以上述文字与能力契约为单一真源。
