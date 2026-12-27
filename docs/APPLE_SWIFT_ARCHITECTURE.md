# Bellbird Apple（macOS → iOS）SwiftUI 架构与工程实施宪法

> **文档状态**：定稿（2026-12-27）｜**基线**：`origin/main @ 9d3d82c`（已合入 `#352` Apple HAL/runtime/ACE 底座、`#353` `voice-apple-coreml` + `voice-ios` + `build-ios-xcframework.sh`、`#354` `bellbird_apple.h` + `--with-macos`、`#359` 16-slot 纯 Rust `cpu_stages`、`#357` PR-1A `music_dsp` 与 `#360` PR-1B `voice-service` C-ABI / `--macos-only`）
> **产品路径**：将 **Infinity FM（端侧无尽音乐）** 迁移至原生 **Swift / SwiftUI 框架**，**先交付 macOS（Apple Silicon 15+）全链路闭环**，再复用 ~90% 共享 Swift Package 代码极速切出 **iOS（18+）**。
> **治理规程**：本架构文档为 Apple 端唯一架构真源（SSOT）。所有 Apple 相关 PR 开单后须由 **Bellbird 总架构师先通读本文档与全仓架构宪法 R1–R8，再逐项对照 diff 审批合入**。

---

## 1. 顶层架构哲学：薄 SwiftUI 壳 × 共享 Swift Package × 纯净 Rust/CoreML 核

### 1.1 四条立项原则
1. **macOS 先行，一套代码覆盖 macOS + iOS**：把全部领域逻辑（`BellbirdCore`）与 ~85% Braun/Morandi v4 SwiftUI 界面（`BellbirdUI`）收口到单一 Swift Package（`apple/Package.swift`，`Swift 6.0+` / `// swift-tools-version: 6.0`、Xcode 16+，最低目标 `.macOS(.v15)` / `.iOS(.v18)`，与 `macos-15` CI runner 对齐）。macOS 端无签名/真机审核阻滞，可第一时间在 Apple Silicon（M3 Pro 等）上直跑 Full-ANE 真机渲染与听感闭环；Phase 2 切 iOS 仅补 ~400 行原生壳（Core Haptics / `AVAudioSession` / 灵动岛）。
2. **零第三方 Swift 依赖（Zero-Bloat）**：`apple/` 100% 基于 Apple 原生框架（`SwiftUI`、`AVFoundation`、`MediaPlayer`、`CryptoKit`、`CoreML`、`CoreHaptics`、`ActivityKit`、`UniformTypeIdentifiers`），严禁引入重型 CocoaPods/SPM 第三方音频或网络框架。
3. **单一 C-ABI 零分叉**：直接链接已合入主干的 `crates/voice-ios`（`BellbirdEngine.xcframework` / `libvoice_ios.a`），Swift 原生 `import BellbirdEngine` 调用 [voice_engine.h](../crates/voice-contract/include/voice_engine.h) 与 [bellbird_bridge.h](../crates/voice-service/include/bellbird_bridge.h)，**严禁造第二套平行 C-ABI**，**严禁改动三处冻结契约**。
4. **绝不重抄 Android 25 个历史 `music/` 文件**：不搬运双槽 Rolling 遗留、光学穿孔海报（`BraunPunchCodec`）、系统 TTS 或高通芯片导购；纯 PCM 数学（等功率叠化/淡入淡出/`PcmHealth`）与 WAV 原子落盘通过 `bellbird_bridge.h` 薄 C-ABI 辅助函数下沉零依赖 Rust（`Cargo.lock` +0 包），产品交互与调性对齐 [PRODUCT_UX_ARCHITECTURE.md](PRODUCT_UX_ARCHITECTURE.md) 与 `app/lib/features/infinity_fm/`（如 `player/music_prompt_compiler.dart`、`player/endless_radio_scheduler.dart`、`studio/fm_station_store.dart`、`studio/lyrics_notebook.dart`、`library/radio_library_sheet.dart`、`studio/fm_station_onboarding_page.dart`），Swift 侧只保留极干净的现代原生实现。

### 1.2 全栈分层拓扑

```mermaid
flowchart TB
    subgraph SHELL["L5 平台极薄壳（仅放 OS 差异 · 每端 ≤ 450 LOC）"]
        MAC["BellbirdMac (macOS 15+)<br/>WindowGroup · 快捷键 Space/←/→ · 拖拽 .bbpack · AirPlay"]
        IOS["BellbirdiOS (iOS 18+ · Phase 2)<br/>Core Haptics 棘轮 · AVAudioSession 后台 · Dynamic Island"]
    end

    subgraph PKG["L4 共享 Swift Package · apple/Package.swift（macOS & iOS 共用 ~90%）"]
        UI["BellbirdUI (SwiftUI)<br/>BraunTheme v4 · RadioStage · BraunDial · DotMatrixWave · Tune/Lyrics/Library Sheets · Onboarding"]
        CORE["BellbirdCore (纯 Swift · 0 AppKit/UIKit · swift test 可测)<br/>BellbirdEngineClient · AppleAudioHost(5 原语) · EndlessRadioScheduler(H-EARS)<br/>MusicPromptCompiler · AppleTrackStore · AppleModelStore(CryptoKit + 串行预热)"]
        UI --> CORE
    end

    subgraph RUST["L3–L0 共享 Rust 算力与 DSP 核（0 业务杂物 · 0 新 Cargo 依赖）"]
        VIOS["crates/voice-ios (staticlib · +load 自动注册 AppleAceModelFactory)"]
        VSVC["crates/voice-service (bellbird_bridge.h + 零依赖 render_to_wav / music_dsp 桥接)"]
        VACE["crates/voice-ace (AceMusicPipeline · coreml:ane 顺序调度)"]
        VML["crates/voice-apple-coreml (CoreMlAccelBackend + CoreMlLatentDecoder)"]
        VDSP["crates/voice-dsp (iSTFT + music_dsp: crossfade/fade/WAV/PcmHealth)"]
        VHAL["crates/voice-hal (独占 ARM64 NEON / fcvtl·fcvtn / 4×4 转置)"]
        VIOS --> VSVC --> VACE --> VDSP --> VHAL
        VIOS --> VML --> VACE & VHAL
    end

    MAC & IOS --> UI
    MAC & IOS --> CORE
    CORE -->|"import BellbirdEngine (-ObjC)"| VIOS
    VML -->|"ObjC++ MLModel + 预分配 FP16 状态缓冲 (.cpuAndNeuralEngine)"| ANE["Apple Neural Engine (P3: 629.5 MiB / 禁 GPU 推理 · GPU 1.9–2.9 J)"]
```

---

## 2. 不可违背的架构红线（审批逐条核对清单）

总架构师在审阅 Apple 端任何 PR 前，必须先对照以下 8 条硬红线：

| # | 红线 | 强制校验标准 |
| :-: | :--- | :--- |
| **A1** | **冻结 C-ABI 零改动（R1）** | `crates/voice-contract/`、`crates/voice-hal/include/voice_accel_plugin.h`、`tools/ace-flash/npu/vk_decoder/vk_ace_decoder.h` 必须 **0 diff**。`bellbird_register_apple_backends()` 已在 `#354` 中作为 0 参数幂等注册钩子独立声明于 [bellbird_apple.h](../crates/voice-ios/include/bellbird_apple.h) 并纳入 `module BellbirdEngine`（见 [lib.rs](../crates/voice-ios/src/lib.rs) 与 [ios_init.m](../crates/voice-ios/objc/ios_init.m)），不写入三处冻结公共头文件，也不是平行推理 C-ABI。 |
| **A2** | **SIMD 独占 `voice-hal`（R2）** | `crates/voice-hal/` 之外任何 Rust crate 保持 **0 处 `core::arch` / `std::arch`**（NEON `fcvtl`/`fcvtn` 与 4×4 转置独占 `crates/voice-hal/src/cpu/quant.rs` 等内核）。 |
| **A3** | **Android / Flutter 零污染** | 不破坏 `app/lib/`、`app/android/` 任何既有行为与 CI 门禁；`apple/` 物理隔离在仓库顶层独立目录，不混入 Flutter `app/`。 |
| **A4** | **核心模块与 UI 严格分层** | `BellbirdCore` **严禁** `import SwiftUI` / `import AppKit` / `import UIKit`，确保全部调度/存储/引擎包装可在无头 `swift test` 下秒级单测；`BellbirdUI` 只允许通过极薄条件编译处理 macOS/iOS 交互差异（如窗口 vs Sheet），禁止把业务状态机写进 `View` body。 |
| **A5** | **零膨胀依赖与 `Cargo.lock` 洁癖（R5）** | `apple/Package.swift` **0 第三方外部依赖**；Rust 侧下沉 DSP/WAV 保持 **`Cargo.lock` +0 新外部 crate**；不把 `.bbpack` ZIP64/Ed25519 搬进 Rust（Apple 端直接用原生 `CryptoKit` 验签）。 |
| **A6** | **Full-ANE 硬件与运行态不变量** | ① 宿主 Xcode 目标链接 `BellbirdEngine.xcframework` / `libvoice_ios.a` **必传 `-ObjC`（或 `-force_load`）**，确保链接器保留 `BellbirdAppleBackendLoader` 并在首调 `voice_init_from_path` 前执行 `+load` → 内部 `bellbird_register_apple_backends()` 注册 `AppleAceModelFactory`，并可同时在启动时显式调用 [bellbird_apple.h](../crates/voice-ios/include/bellbird_apple.h) 声明的幂等 0 参数钩子 `bellbird_register_apple_backends()` 形成双保险（若经 Rust `rlib` 直接链接，则调用 `voice_ios::register_apple_backends()`）；② 全部 CoreML 子图锁定 `CoreMlComputeUnits::CpuAndNeuralEngine`（`.cpuAndNeuralEngine`，严禁 `.all` 或 GPU 回退，规避锁屏 Metal 强杀），多函数变体（`decode_1`/`verify_8`、`n8`、`n4`、`head`）经 `LazyCoreMlFn` 惰性打开以保护 `com.apple.e5rt.e5bundlecache` LRU 预算；③ `.bbpack` 首次下载/导入后必须**逐张 `.mlmodelc` 串行打开→编译缓存→释放**（在独立 `autoreleasepool` 中），严禁并发打开全量图集触发 `anecompilerd` 峰值 OOM。 |
| **A7** | **短锁与单点 ANE 准入不变量** | `BellbirdEngineClient` 维护单一串行 ANE 调度队列 + 单调 `generation` + `VoiceCancelToken`；严禁持任何锁跨越 `bellbird_init_native`、`bellbird_music_open_stream`、`bellbird_music_read_pcm_into`、磁盘 I/O 或音频设备操作。 |
| **A8** | **CI 路径分流不拖慢主干** | `macos-15` Swift 编译/测试 Job 必须接入 [scripts/ci_changes.py](../scripts/ci_changes.py) 路径分流（当前已定义 `full`、`rust_cpp`、`python_heavy`、`flutter`、`android` 五条车道且未知路径 fail-closed，PR-2 扩充 Apple 车道）：仅改动 `apple/`、`crates/voice-ios/`、`crates/voice-apple-coreml/`、`scripts/build-ios-xcframework.sh` 时触发，**不增加纯 Android / Flutter / Linux PR 的等待时间**。 |

---

## 3. 目录即架构：`apple/` 标准布局

```text
apple/
├── Package.swift                             # Swift 6.0+ (swift-tools-version: 6.0 · Xcode 16+) · targets: BellbirdCore, BellbirdUI, BellbirdCoreTests
├── Sources/
│   ├── BellbirdCore/                         # 纯 Swift（0 SwiftUI/AppKit/UIKit）
│   │   ├── Models/
│   │   │   ├── StationModels.swift           # 7 预设台 + 自定义台 + 频道参数（与 Flutter 语义对齐）
│   │   │   ├── PlaybackModels.swift          # MusicPlaybackState / Stage / ThermalLevel / MusicCapabilities
│   │   │   └── TrackModels.swift             # CachedTrack / FavoriteTrack / LyricDraft（保留完整参数不截断）
│   │   ├── Engine/
│   │   │   ├── BellbirdEngineProtocol.swift  # 抽象协议（支持 FakeEngine 注入单测与 UI Preview）
│   │   │   └── BellbirdEngineClient.swift    # 直调 BellbirdEngine C-ABI + 单点串行 ANE 队列 + generation 守卫
│   │   ├── Scheduler/
│   │   │   └── EndlessRadioScheduler.swift   # H-EARS 纯函数调度器（热能探索率 + 冷启动孵化 + 冷却窗 + 收藏 3× 加权）
│   │   ├── Prompt/
│   │   │   └── MusicPromptCompiler.swift     # 确定性 Prompt/歌词 JSON 组装（支持 en-US 默认过滤中文内置词）
│   │   ├── Audio/
│   │   │   └── AppleAudioHost.swift          # 5 原语哑巴音箱（AVAudioEngine + MPNowPlaying + 1 格无缝槽 + 中断恢复）
│   │   └── Store/
│   │       ├── AppleTrackStore.swift         # 24 首/130MB 缓存池 + 收藏 WAV/JSON 原子落盘（Play Again / More Like This）
│   │       └── AppleModelStore.swift         # .bbpack 下载/导入 + CryptoKit Ed25519 验签 + ZIP64 + 逐图串行预热
│   └── BellbirdUI/                           # 跨 macOS + iOS 共享 SwiftUI（Braun/Morandi v4）
│       ├── Theme/
│       │   ├── BraunTheme.swift              # 莫兰迪双色板（Dusty Rose / Sage / Charcoal 等）、0.8pt 细线、排版层级
│       │   └── BraunIcons.swift              # 1.5pt 统一几何矢量图标（播放/暂停/调频/收藏/歌单/词稿）
│       ├── Radio/
│       │   ├── RadioRootView.swift           # 顶层单模态音乐舞台容器（响应 ModelState：未就绪引导 ↔ 主收音机）
│       │   ├── RadioStageView.swift          # 主舞台（1C 眉标、台位/曲目、3 步编曲进度、歌词区、裸 48pt 播放键）
│       │   ├── BraunDialView.swift           # 博朗旋钮/游标调频器（支持拖拽/滚轮/键盘，快拨防抖仅停稳台生成）
│       │   └── DotMatrixWaveView.swift       # 点阵波形进度条（支持拖拽 seek + VoiceOver 增减语义）
│       ├── Sheets/
│       │   ├── StationTuneSheet.swift        # 调频/台位选择与自定义风格台
│       │   ├── LyricsSheet.swift             # 写歌/词稿本与默认锁定开关
│       │   └── LibrarySheet.swift            # 本台播放历史 + 收藏（明确提供 Play Again 原声重听 / More Like This）
│       └── Onboarding/
│           └── ModelSetupView.swift          # 首启 3 台预录试听（标注 Preview）+ Wi-Fi 下载/导入 .bbpack + 逐图预热进度
├── BellbirdMac/                              # 极薄 macOS 15+ App 目标（~250–350 LOC）
│   ├── BellbirdMacApp.swift                  # WindowGroup（固定优雅桌面比例 + 透明标题栏）、菜单栏命令
│   ├── MacPlatformServices.swift             # 键盘快捷键（Space/←/→）、拖拽/NSOpenPanel 导入 .bbpack、原生分享
│   └── Resources/                            # Info.plist / Entitlements（沙盒/网络/音频）/ AppIcon
├── BellbirdiOS/                              # Phase 2：极薄 iOS 18+ App 目标（~350–450 LOC）
│   ├── BellbirdiOSApp.swift                  # AVAudioSession(.playback) + increased-memory-limit
│   ├── IosCraftBridge.swift                  # Core Haptics 物理棘轮 + AVRoutePickerView + Dynamic Island 桥接
│   └── BellbirdLiveActivity/                 # WidgetKit Extension（~150 LOC）
└── Tests/
    └── BellbirdCoreTests/                    # XCTest / Swift Testing（H-EARS、Prompt、TrackStore、FakeEngine 播放流）
```

---

## 4. Rust 底座扩展与共享契约（最小增量）

`origin/main @ bf0b5cd`（历史底座基线，后续演进至 `#354` `bellbird_apple.h`、`#359` 16-slot `cpu_stages`、`#357` PR-1A、`#360` PR-1B 与 PR-1C）已就位 `crates/voice-apple-coreml`（[backend.rs](../crates/voice-apple-coreml/src/backend.rs) / [bundle.rs](../crates/voice-apple-coreml/src/bundle.rs)：`backend_id = "coreml"`、`target_tag = "coreml:ane"`、`backend_name = "AppleANE"`、`accel_bundle_manifest.json` 纯只读校验，M3 Pro Full-ANE P3 实测 `629.5 MiB` 峰值 footprint、Fast 档 `RTF 1.033`、Balanced 档 `RTF 1.206`、`368.2 J`、禁止 GPU 推理且 GPU 耗能近零 `1.9–2.9 J`）与 `crates/voice-ios`（经 `module BellbirdEngine` 原样重导出 `voice_engine.h` 与 `bellbird_bridge.h`）。为支撑 macOS 先行 + 低维护税，本阶段已完成 **3 处极小、零依赖增量**：

1. **macOS Slice 支持（[scripts/build-ios-xcframework.sh](../scripts/build-ios-xcframework.sh)）**：
   - `#354` 已支持 `--with-sim`、`--with-macos`、`--out-dir <dir>`（默认 `build/ios`）、`--profile release|debug`（禁用 LTO/strip，经 `nm -gU` 校验 `_voice_init_from_path` 与 `_bellbird_register_apple_backends`），并将 [bellbird_apple.h](../crates/voice-ios/include/bellbird_apple.h) 纳入 `module BellbirdEngine`，可产出 `ios-arm64`、可选 `ios-arm64-simulator` 及 `macos-arm64` 切片。
   - **已落地（`#360` · PR-1B）**：补充 `--macos-only` 开关，仅检查并编出 `aarch64-apple-darwin` 静态库打入 `BellbirdEngine.xcframework`（禁止与 `--with-sim` 组合），保留默认行为及 `--with-sim` / `--with-macos` 100% 兼容。
2. **`.bbpack` CoreML 纯数据打包（[scripts/bbpack.py](../scripts/bbpack.py)）**：
   - 目标格式：`accelBackend = "coreml"`、`targetArch = "ane"`、`accel/coreml/accel_bundle_manifest.json`（要求 `schema_version = 1`、`backend_id = "coreml"`、`target_tag = "coreml:ane"`、`varlen = true`、无 `short_dit`，且清单 `model_fp` 须与 `.qtts` 头部配对校验一致，见 `AceConfig::verify_against_assets`）以及 `.mlmodelc/` 纯数据后缀白名单（`.mil`/`.bin`/`.json`/`.plist`/`.espresso.*`，严禁任何可执行文件/动态库，满足 App Store 2.5.2），裁剪 Android 345 MB `vk_blob`。
   - **CoreML 清单与物理目录边界（[bundle.rs](../crates/voice-apple-coreml/src/bundle.rs)）**：完整 DSpark CoreML 包的清单必需声明 **20 个逻辑子图**（18 个基础逻辑子图 + `dspark_draft` + `head_raw`），另有 `dspark_append.mlmodelc` 作为独立校验的单目录物理资产（非清单逻辑子图，并按需校验 `dspark_markov.bin` / `markov_asset`）；仅 **8 个子图**（`prompt0`、`prompt1`、`lyrics0`、`lyrics1`、`dit0`、`dit1`、`dit2`、`tail`）允许精确的 `_a`/`_b` 两片物理链式切分；经典布局声码器须至少包含 `vocoder_256.mlmodelc` 或 `vocoder_128.mlmodelc` 之一；单 `.mlmodelc` 目录校验上限为 `MAX_MLMODELC_DEPTH = 8`、`MAX_MLMODELC_ENTRIES = 2048`。
   - **16-slot `cpu_stages.qtts` 混合布局（`#359` · [cpu_stages/mod.rs](../crates/voice-apple-coreml/src/cpu_stages/mod.rs)）**：当可选顶层资产 `accel/coreml/cpu_stages.qtts` 存在时（以 `ZIP_STORED` 打包，严禁可执行权限位与 Mach-O/ELF/shebang 魔数，并经 QTTS0001 CRC32 与 `model_fp == manifest["modelFp"]` 双端校验），8 个辅助/文本塔逻辑子图（`write`、`front_cond`、`front_step`、`tail`、`prompt0`、`prompt1`、`lyrics0`、`lyrics1`）由纯 Rust CPU 执行（`subgraphs` 与 `<id>.audit.json` 仍必需，`.mlmodelc/` 允许省略），稳态活跃 ANE 槽位锁定 **16 functions / 32 E5RT bundles**（极端长尾 `decode_1` 峰值 22 / 44）；混合模式强制要求 `dspark` 元数据（完整 20 逻辑子图 + 单目录 `dspark_append.mlmodelc`）、`dit0..2` 精确两片 `_a`/`_b` 切分，且仅允许 `vocoder_256.mlmodelc`（严禁共存 `vocoder_128.mlmodelc`）。
   - **已落地对齐状态（PR-1C）**：[scripts/bbpack.py](../scripts/bbpack.py) 已同步支持数组与对象字典两种 `"subgraphs"` 形式、可选 `accel/coreml/cpu_stages.qtts` 16-slot 混合布局双端校验与经典 Full-ANE 兼容、嵌套 `.mlmodelc/` 纯数据后缀白名单（含禁用可执行后缀、可执行权限位与 Mach-O/FAT/FAT64/ELF/shebang 魔数）、18/20 个必需逻辑子图 + `<id>.audit.json`（常规非空 JSON 对象 `<= 64 KiB`）校验、`model_fp` 与 `AceConfig::validate` 维度/运行参数校验、`accelBackend == "coreml"` 下拒绝 `voices/` 与 `prosody/` 条目（纯数据覆盖 100% 归档载荷），并将 CoreML 包条目上限单独设为 `MAX_COREML_ZIP_ENTRIES = 4096`（Android `qnn`/`litert` 仍保持 `MAX_ZIP_ENTRIES = 512`），配套单测见 [test_bbpack.py](../scripts/tests/test_bbpack.py)。
3. **零依赖音乐 DSP 与原子 WAV 落盘下沉（已落地：`#357` PR-1A / `#360` PR-1B）**：
   - `crates/voice-dsp/src/music_dsp.rs`（**0 新外部依赖**，`voice-dsp` 仅保留既有 `rustfft`）：等功率叠化（1.5s equal-power crossfade）、淡入淡出（1.2s + 0.6s 呼吸间隔）、44B 立体声 WAV 读写封装与 `PcmHealth`（静音/削波/NaN 校验）；
   - `crates/voice-service/include/bellbird_bridge.h` 在保留冻结 `voice_engine.h` 0 diff 的前提下，同步暴露极薄的纯数值/文件 C-ABI 辅助函数包装 `voice-dsp::music_dsp`（0 新外部依赖）：① 后台离线落盘原语 `bellbird_music_render_to_wav`（流式读 ANE PCM 并原子写出完整 48kHz 立体声 WAV 到指定路径，支持 `VoiceCancelToken` 与进度查询）；② 供 Swift 复用的等功率叠化 / 淡入淡出过渡辅助、`PcmHealth` 校验以及 48kHz 立体声 WAV 原子落盘辅助——让 `playStream`、`playWavFile` 与 `stageNextWav` 统一复用同一套 Rust DSP/WAV 内核，彻底消除双端封装与音质漂移。

---

## 5. `AppleAudioHost` 5 原语契约（哑巴音箱）

`AppleAudioHost` 严禁理解“探索率、收藏权重、歌词版本”等产品规则，只暴露 5 个稳定音频原语：
1. `playStream(requestJson, segmentId, saveWavPath?)`：**同流归档不变量**——仅在串行 ANE 队列执行**单次**流式推理（拉取 `bellbird_music_read_pcm_into` 48kHz 立体声 PCM16），一边将同一份 PCM 经双环形缓冲投喂 `AVAudioPlayerNode` 实时出声，一边缓冲/写入 `<saveWavPath>.tmp`；仅当同时满足 ① 同一生成流正常到达 **EOF（`is_final == 1`）**、② 完整 48kHz 立体声 WAV 已封口写入 `<saveWavPath>.tmp`、③ 收听达标（播满 `>= 10s` 或 `>= 50%`）、④ 经 `bellbird_bridge.h` 暴露的 `PcmHealth` 校验通过、⑤ 当前 `generation` 仍有效时，才原子 rename 发布至 `saveWavPath`；若在 EOF 前取消/切歌、异常、`PcmHealth` 不通过或 `generation` 失效，则立即清理 `<saveWavPath>.tmp`，绝不发布半截 WAV，也**严禁为落盘触发第二次推理**。
2. `playWavFile(url, transitionStyle)`：播放本地已缓存/收藏 WAV，调用 `bellbird_bridge.h` 暴露的 `voice-dsp::music_dsp` 过渡辅助应用等功率叠化或专辑呼吸间隔（淡入淡出）。
3. `stageNextWav(url, transitionStyle)`：锁外校验路径与 `<= 24 MiB` 读盘，按过渡样式复用 `music_dsp` 叠化/淡入淡出辅助准备接力缓冲后挂入单一 `stagedNext` 槽位；自然 EOF 时 **0ms 无缝接力**，并立即发射事件由 `EndlessRadioScheduler` 补塞下一格。
4. `pause() / resume() / seek(ms) / stop()`：运控 + 自动同步 `MPNowPlayingInfoCenter` / `MPRemoteCommandCenter` + 监听音频中断/拔耳机暂停。
5. `renderToWav(requestJson, outUrl)`：后台串行 ANE 队列直接调 `bellbird_music_render_to_wav` 落盘，完成后回报事件交由上层入池。

---

## 6. 分阶段 PR 交付路线图与总架构师审批机制

### 6.1 单 PR 单主题推进序列（先 macOS 全通，后切 iOS）

| PR 阶段 | 主题与范围 | 核心验收门禁 |
| :---: | :--- | :--- |
| **PR-0** | **架构沉淀**：合入定稿 `docs/APPLE_SWIFT_ARCHITECTURE.md`（同步 `docs/README.md`） | `test_docs_links.py` 绿 + 总架构师对照宪法审批 |
| **PR-1A/1B/1C** | **已落盘（`#357` / `#360` / PR-1C）**：`voice-dsp/src/music_dsp.rs`、`bellbird_music_render_to_wav` 及 DSP/WAV C-ABI 辅助、`build-ios-xcframework.sh --macos-only`、`scripts/bbpack.py` CoreML 纯数据与 16-slot `cpu_stages.qtts` 混合布局对齐 | `Cargo.lock` 0 新增 + 冻结 ABI 0 diff + Rust/Python CI 全绿 |
| **PR-2** | **`apple/Package.swift` + `BellbirdCore` 全套核心 + `macos-15` 分流 CI**：`BellbirdEngineClient`、`AppleAudioHost`（5 原语）、`EndlessRadioScheduler`、`MusicPromptCompiler`、`AppleTrackStore`、`AppleModelStore` + `BellbirdCoreTests` + `scripts/ci_changes.py` | `swift test` 全绿 + `BellbirdCore` 0 SwiftUI/AppKit/UIKit 导入 + 纯 Android/Flutter PR 不触发 macOS CI |
| **PR-3** | **`BellbirdUI`（Braun/Morandi v4 共享 SwiftUI）+ `BellbirdMac` 桌面 App**：主电台舞台、Braun 旋钮、点阵波形、调频/词稿/收藏历史抽屉、首启引导与本地 `.bbpack` 拖拽导入 | macOS 15+ 编译通过 + `BellbirdCore` / `BellbirdUI` 清晰边界 + Apple Silicon 真机 Full-ANE 端到端出歌与原声回放实测 |
| **PR-4** | **`BellbirdiOS` 极薄 iOS 壳 + 苹果体验 4 件套**：`AVAudioSession` 后台锁屏、Core Haptics 物理旋钮、原生 AirPlay、Dynamic Island WidgetKit + 美区 Today 验收项 | 运行 iOS 18+ 的受支持 iPhone 真机飞行模式生成、30 分钟锁屏、杀进程原声重听与峰值 footprint 达标 |

### 6.2 开源协作与强制审批闭环（每 PR 必走）
1. **单 PR 单主题推进**：实现变更 → 跑通本地与对应 CI 门禁（冻结契约 0 diff、零多余依赖、单测全绿）；
2. **独立只读代码审查**：经独立只读审查者对照 diff、红线与测试证据给出明确 `APPROVE`；
3. **提交 PR 并等待 CI 全绿**：发起 GitHub Pull Request，确认所有关联 CI 检查项（含路径分流后的门禁）全部通过；
4. **总架构师终审合入**：由 **Bellbird 总架构师对照本文档与全仓架构宪法 R1–R8** 逐项核验红线 A1–A8 与代码品味后，执行 Squash 合入 `main` 并放行下一阶段 PR。
