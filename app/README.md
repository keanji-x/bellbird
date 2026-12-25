# Bellbird (`app/`) — 极简单页 Flutter UI + 纯原生 Android TTS 壳

本目录承载 Bellbird 应用侧全部代码，严格遵循 [冻结 6-API 契约](../crates/voice-contract/include/voice_engine.h)：

- **后台纯原生铁律**：`BellbirdTtsService`（[BellbirdTtsService.kt](android/app/src/main/kotlin/io/bellbird/tts/BellbirdTtsService.kt)）在息屏听书时**绝不拉起 Flutter Engine**，直接通过 `EngineBridge` + `libvoice_jni.so`（9.6KB `DirectByteBuffer` 零拷贝）调用 Rust `libvoice_engine.so`。
- **单页试听**采用深色莫兰迪配色。首页左右滑动或点击前后切换键会保存音色。点标题打开列表，轻点任意一行即可切换、保存并播放。再点当前行暂停或继续。收起面板保留当前选择和播放状态。
- **零拷贝模型发现**：`build.gradle.kts` 已配置 `androidResources { noCompress += "qtts" }`，纯 CPU 变体使用 `useLegacyPackaging = false`、含加速插件变体启用解包以发现 `libvoice_plugin_*.so`（均 16 KB 页对齐）。`EngineBridge` 优先通过 `AssetFileDescriptor` 零拷贝 `mmap` 挂载 APK 内置 `assets/*.qtts`（VoxCPM2 2.0B），次选外部私有目录 `getExternalFilesDir("models")/*.qtts`。配置化打包请运行仓库根目录 `python3 scripts/build-apk.py`（见 [APK 打包指南](../docs/BUILD_APK.zh-CN.md)）。

## 构建与校验

```bash
# 1. 编译 arm64-v8a Rust libvoice_engine.so + C JNI libvoice_jni.so（16KB 页对齐）
./scripts/build_native.sh

# 2. 静态分析与 Widget 单元测试
flutter analyze
flutter test

# 3. 构建 arm64-v8a Android APK
flutter build apk --debug --target-platform android-arm64
```

## Android 朗读文本

系统 TTS 与应用试听在进入 JNI 前共用 [spokenText](android/app/src/main/kotlin/io/bellbird/tts/speech/SpokenText.kt)。Android 侧只负责按 UTF-16 字素簇边界安全切片（若起点落在组合字符或代理对内部则跳到下一个完整字符）与纯符号/纯表情/纯键帽快速短路（与 Rust UAX #44 `Letter|Number` 对齐，不触发 1.5 GB 模型初始化）；所有文本预处理（Emoji、不可见字符、网址、Markdown、四级停顿规范化与口语化）统一收敛在 Rust `voice-models::text_frontend`，JNI 桥接层通过 UTF-16 转标准 UTF-8 确保辅助平面字符安全透传，预览播放器也将纯网址等零字节正常 EOF 视为正常完成。

[设备回归用例](../tools/resident/DeviceSpokenText.kt) 与 Android 壳的 Kotlin 源文件一起编译，用 `app_process` 和独立的 mock 引擎验证切片偏移、空请求回调和标准 UTF-8 JNI 透传。该用例不播放声音。请勿将测试用的 mock 动态库打入发布包。

## 维护试听页

- [BraunVoiceHome](lib/shell/braun_voice_home.dart) 管理平台事件、前后台切换、音色和播放状态。[VoiceHeader](lib/shell/voice_header.dart) 与 [PlayerControls](lib/features/tts_reading/player_controls.dart) 通过回调传递操作。切换音色沿用原有 Android 存储键，不改变系统朗读引擎。
- [PassageTimeline](lib/features/tts_reading/passage_timeline.dart) 在选段变化时缓存每行的 UTF-16 起点。游标按行等分，Android 试听按全文字符比例定位。变更分行方式时，需同时检查 [进度换算测试](test/passage_timeline_test.dart) 和 [PreviewPlayer](android/app/src/main/kotlin/io/bellbird/tts/speech/PreviewPlayer.kt) 的截取逻辑。
- [音色列表](lib/features/tts_reading/voice_list_sheet.dart)、[文本编辑](lib/features/tts_reading/excerpt_editor_sheet.dart) 和 [朗读设置](lib/shell/reading_settings_sheet.dart) 共用 [SheetContainer](lib/core/design/sheet_container.dart)。[音色切换测试](test/voice_selection_test.dart) 覆盖首次加载、保存回调顺序和小屏大字号。
- [ReadingWindow](lib/features/tts_reading/reading_window.dart) 负责高亮、滚动和渐隐。界面使用引擎返回的估算进度，实际朗读节奏可能与高亮略有偏差。

在 `app/` 下执行 `flutter test test/stories/smoke_stories_test.dart` 会以无落盘模式跑完冷启导购、TTS 朗读与 Infinity FM 三条主干冒烟（零磁盘写入）；需出图复核时设置 `BELLBIRD_STORY_SHOTS=1`（可选 `BELLBIRD_STORY_OUT_DIR=<dir>`，默认写入 `build/stories/`），会在真实 `BellbirdApp` 上输出 2.0x PNG、`index.json` 与静态 `storyboard.html`。测试覆盖 392 × 872 dp 标准屏与 320 × 640 dp / 1.35x 窄屏，在 Linux 上优先加载 `/usr/share/fonts/opentype/noto/` 下的 Noto Sans CJK 常规体和粗体（缺字体时优雅降级）。

## 试听与单音色预览

首页右上角显示全局引擎状态，实心闪电搭配 NPU，方形芯片搭配 CPU，轻点可查看说明。状态来自原生 `htpActive`，在初始化、应用回到前台和首页试听事件中刷新。模型未就绪或旧接口缺少该字段时隐藏。NPU 加速允许 CPU 同时参与，标签不表示硬件利用率或每个算子的执行位置。

首页试听始终使用原速，忽略旧版保存的倍速。单音色时底部显示编辑、播放和设置。多音色和角色模式的设置在右上角。

[播放状态测试](test/preview_phase_test.dart) 覆盖等待、取消、失败重试及旧请求回调。每次试听都有独立的 `requestId`。准备期间再次点击可取消。Android 预缓冲后调用 `AudioTrack.play()` 并确认播放状态，Flutter 才展示暂停和声孔动效。该信号无法确认设备是否静音或扬声器实际出声。

需出图复核状态时，运行 `BELLBIRD_STORY_SHOTS=1 flutter test test/stories/smoke_stories_test.dart` 并打开生成的 `storyboard.html`。

## 系统朗读启用

[ReadingSetupState](lib/core/platform/models/reading_setup.dart) 区分系统默认引擎、上次设置跳转与短暂的成功提示。Android 仅在实际打开设置时记住引导已完成。正常恢复前台会刷新状态，只有主动配置后复查到 Bellbird 且模型可用才显示成功。阅读应用是否使用系统朗读仍需真机验证。

[流程测试](test/reading_setup_test.dart) 模拟系统设置直达、手动搜索、跳转失败、读取异常及外部切换。设备验证时还要确认 ROM 的页面名称、后台设置入口和第三方应用的实际发声。

## 声音笔记与角色

支持原生风格控制的 VoxCPM2 使用[角色列表](lib/features/tts_reading/voice_list_sheet.dart)。点整行切换、保存并朗读，右上角「新建」进入[声音笔记](lib/features/voice_studio/role_editor.dart)。当前模型不支持风格时沿用音色列表。只有具备音频编码能力的模型才显示导入入口。

- [RoleApi](lib/features/voice_studio/role_api.dart) 将预设 ID 与用于合成的声音 ID 分开。角色可包含文字、参考声音或两者。编辑页用独立的负请求编号试听，点击句子可换词，点击整条波形控制播放。草稿不会切换当前角色。保存新角色后自动使用，未命名时生成名称。修改其他角色时维持原选择。
- [RoleMedia](android/app/src/main/kotlin/io/bellbird/tts/roles/RoleMedia.kt) 使用 Android 系统文件选择器读取视频或音频，提取首条受支持音轨。长素材按约 30 秒窗口定位，解码精度与格式由设备决定。Flutter 仅接收文件名、时间和波形峰值。截取时必须确认授权；底层仍会筛选有效人声。导入不需要录音权限。
- 确认截取后，原生层先创建可试听的本地声音。编辑器关闭和启动时回收不再被引用的编辑器声音。复制角色共用同一声音。保存后只保留声音特征和风格，不复制完整源文件；要重新截取已保存角色，请重新选择素材。
- [VoicePreferences](android/app/src/main/kotlin/io/bellbird/tts/speech/VoicePreferences.kt) 将当前角色及其声音一并保存。用户角色最多 24 个，不自动淘汰。命名上限 24 个 Unicode 码点、描述上限 64 个码点，模型仍有独立的分词预算。删除当前角色切回「标准自然」。
- 运行 `flutter test` 可执行角色与导入回归测试；测试使用模拟平台事件与参考音轨，覆盖导入授权、失败重试、复制与删除、草稿回退、窄屏和长素材选段。实机需另验音轨解码、克隆质量、重启恢复、系统服务发声与不同模型兼容性。

## 许可与分发边界

本目录（`app/`）代码采用 [PolyForm Noncommercial License 1.0.0](LICENSE)（详见 [NOTICE](NOTICE) 与根目录 [TRADEMARKS.md](../TRADEMARKS.md)）：允许个人学习、修改及自行编译 APK/IPA 用于本人非商业用途；未经维护者书面许可，不得用于商业用途或打包上架商业应用商店（如 Apple App Store、Google Play）。向本目录提交 Pull Request 的授权条款见根目录 [CONTRIBUTING.md](../CONTRIBUTING.md)。
