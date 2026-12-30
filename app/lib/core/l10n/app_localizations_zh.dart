// ignore: unused_import
import 'package:intl/intl.dart' as intl;

import 'app_localizations.dart';

// ignore_for_file: type=lint

/// The translations for Chinese (`zh`).
class AppLocalizationsZh extends AppLocalizations {
  AppLocalizationsZh([String locale = 'zh']) : super(locale);

  @override
  String get voiceTitleNatural => '标准自然';

  @override
  String get voiceTitleBrisk => '轻快流畅';

  @override
  String get voiceTitleFastCrisp => '紧凑利落';

  @override
  String get voiceTitleCalmLow => '沉稳低声';

  @override
  String get voiceTitleWarmGentle => '温暖舒缓';

  @override
  String copyRoleName(String name) {
    return '$name 副本';
  }

  @override
  String newRoleName(int index) {
    return '新角色 $index';
  }

  @override
  String get customPassageTitle => '自定义试听';

  @override
  String get npuActiveTooltip => '当前引擎使用 NPU 加速';

  @override
  String get cpuActiveTooltip => '当前引擎使用 CPU';

  @override
  String get systemSettingsTooltip => '系统语音与息屏设置';

  @override
  String get modelInfoTooltip => '音色与模型信息';

  @override
  String get modelInfoTitle => '音色与模型信息';

  @override
  String get modelInfoActiveVoiceLabel => '当前音色';

  @override
  String get modelInfoActiveModelLabel => '当前模型';

  @override
  String get modelInfoLocalModelFallback => '本地模型';

  @override
  String get modelInfoBackendLabel => '计算后端';

  @override
  String get modelInfoSingleVoiceNote =>
      '当前模型内置 1 个音色，不支持音色克隆。可切换至其他模型体验多角色与克隆。';

  @override
  String get modelInfoSingleVoiceCloningUnavailableNote =>
      '当前模型内置 1 个音色，当前会话暂不可管理自定义角色。可切换模型或稍后重试。';

  @override
  String get modelInfoMusicNote => '当前模型用于离线音乐生成，不支持设为系统朗读引擎。';

  @override
  String get modelInfoSwitchModelBtn => '切换模型';

  @override
  String get chooseRoleHint => '选择角色';

  @override
  String get chooseVoiceHint => '选择音色';

  @override
  String get missingModelDefaultError => '未找到内置模型文件（.qtts）';

  @override
  String missingModelNotice(String msg) {
    return '$msg · 请安装含模型版本或放入 models/ 目录';
  }

  @override
  String get modelSelectTitle => '选择模型';

  @override
  String get modelSelectSubtitle => '本机尚未安装模型，选好后即可开始使用。';

  @override
  String get modelManageSubtitle => '切换或获取本地模型。';

  @override
  String get modelInstalledSection => '已安装';

  @override
  String get modelAvailableSection => '可获取';

  @override
  String get modelCapVoiceClone => '音色克隆';

  @override
  String get modelCapMusicGen => '音乐生成';

  @override
  String get modelComingSoon => '即将支持';

  @override
  String get modelInstalledTag => '已安装';

  @override
  String get modelActiveTag => '当前使用';

  @override
  String get modelPendingRestartTag => '重启生效';

  @override
  String get modelGetAction => '获取';

  @override
  String get modelSourceTitle => '获取方式';

  @override
  String get modelSourceCn => '国内站';

  @override
  String get modelSourceIntl => '国际站';

  @override
  String get modelSourceLocal => '本地文件';

  @override
  String get modelSourceCnHint => '魔搭中国版 modelscope.cn';

  @override
  String get modelSourceIntlHint => 'Hugging Face · huggingface.co';

  @override
  String get modelSourceLocalHint =>
      '直接选择手机中的 .bbpack / .qtts 文件（支持 Download 目录），或从文件夹导入';

  @override
  String get modelCtaCn => '从国内站下载';

  @override
  String get modelCtaIntl => '从国际站下载';

  @override
  String get modelCtaLocal => '选择模型文件 (.bbpack / .qtts)';

  @override
  String get modelImportFileBtn => '导入模型文件 (.bbpack / .qtts)';

  @override
  String get modelImportFolderSecondaryBtn => '或从文件夹批量导入';

  @override
  String get modelImportFolderBtn => '从本地文件夹导入模型';

  @override
  String get modelRecheckLink => '已安装模型包？重新检测';

  @override
  String get modelRecheckingLabel => '正在检测…';

  @override
  String get modelStageDownload => '下载';

  @override
  String get modelStageExtractVerify => '解压校验';

  @override
  String get modelStageInit => '装载引擎';

  @override
  String get modelStageDownloadingStatus => '正在下载模型包 (1/3)';

  @override
  String get modelStageVerifyingStatus => '正在校验完整性… (2/3)';

  @override
  String get modelStageExtractingStatus => '正在解压并校验 (2/3)';

  @override
  String get modelStageInitializingStatus => '正在装载引擎… (3/3)';

  @override
  String get modelStageCompletedStatus => '已完成';

  @override
  String get modelStageInitFailedStatus => '引擎装载失败';

  @override
  String get modelStageFailedStatus => '下载失败';

  @override
  String get modelStageCancelledStatus => '已取消下载';

  @override
  String get modelCancelDownloadBtn => '取消下载';

  @override
  String get modelImportStageRead => '读取导入';

  @override
  String get modelImportStageVerifyExtract => '校验解压';

  @override
  String get modelImportFailedStatus => '导入失败';

  @override
  String get modelImportCancelledStatus => '已取消导入';

  @override
  String get modelCancelImportBtn => '取消导入';

  @override
  String get modelImportingLabel => '正在导入…';

  @override
  String get modelImportCopyingLabel => '正在读取模型文件…';

  @override
  String get modelImportVerifyingLabel => '正在校验模型包…';

  @override
  String get modelImportInstallingLabel => '正在解压安装…';

  @override
  String get modelImportInitializingLabel => '正在装载引擎…';

  @override
  String modelImportSuccessSnack(int count) {
    return '已导入 $count 个模型';
  }

  @override
  String get modelImportEmptySnack => '文件夹中未找到可用的 .bbpack 或 .qtts 模型';

  @override
  String get modelImportFailedSnack => '导入模型失败，请确认文件完整后重试';

  @override
  String get modelUpdateRequiredNotice => '需更新 bellbird 主程序后使用';

  @override
  String get modelVersionUnknownNotice => '无法确认当前应用版本，请重新检测或升级 bellbird 主程序';

  @override
  String get modelVersionRecheckBtn => '重新检测版本';

  @override
  String get modelSourceUnpublishedNotice => '该来源暂未发布，请切换来源或本地导入 .bbpack';

  @override
  String get modelDeleteTooltip => '删除模型';

  @override
  String get modelDeleteConfirmTitle => '删除模型？';

  @override
  String modelDeleteConfirmBody(String name) {
    return '将从本机存储删除「$name」以释放空间。';
  }

  @override
  String get modelDeleteActiveWarning => '该模型当前正在使用，删除将在切换模型或重启后生效。';

  @override
  String get modelDeleteConfirmBtn => '删除';

  @override
  String get modelDeletedSnack => '已删除模型';

  @override
  String get modelDeleteFailedSnack => '删除模型失败';

  @override
  String get modelIncompatibleUpdateRequired => '需更新主程序';

  @override
  String get modelIncompatibleArch => '芯片不匹配';

  @override
  String get modelIncompatibleUntrustedSignature => '签名不可信';

  @override
  String get modelIncompatibleGeneric => '不兼容';

  @override
  String get modelErrorArchIncompatible => '该模型与本机芯片架构不匹配';

  @override
  String get modelErrorUntrustedSignature => '模型包签名校验未通过';

  @override
  String get modelErrorInsufficientStorage => '存储空间不足，请清理空间后重试';

  @override
  String get modelErrorFileTooLarge => '模型文件超出大小上限';

  @override
  String get modelErrorSha256Mismatch => '文件完整性校验（SHA-256）失败，请重试';

  @override
  String get modelErrorConflictWithFile => '已存在同名冲突模型文件，请先删除后重试';

  @override
  String get modelDownloadSuccessSnack => '模型下载完成';

  @override
  String get modelUpdateAction => '更新';

  @override
  String get modelUpdateSuccessSnack => '模型已更新';

  @override
  String get modelDownloadFailedSnack => '下载失败，请稍后重试或切换来源';

  @override
  String get modelSavedNeedsRestartSnack => '模型文件已保存，请重启或检查芯片匹配';

  @override
  String get modelSelectedRestartSnack => '已设为默认模型，重启应用后生效';

  @override
  String get modelSelectedActiveSnack => '已切换模型';

  @override
  String get modelSelectFailedSnack => '无法切换该模型，请确认文件存在';

  @override
  String get modelGuideStillMissingSnack => '仍未检测到可用模型，请确认已完成安装';

  @override
  String get chipUnknownFallbackName => '当前设备芯片';

  @override
  String get chipUnsupportedTitle => '暂不支持此芯片';

  @override
  String chipUnsupportedV69NoW4a16(String chip) {
    return '当前芯片（$chip）缺少原生 W4A16 NPU 指令，暂不支持运行端侧语音模型。已禁用下载，避免白耗 1.6 GB 流量与空间。';
  }

  @override
  String chipUnsupportedMediatekNpuClosed(String chip) {
    return '当前芯片（$chip）的 NPU 暂未向第三方应用开放，目前无法启用 NPU 加速。我们计划后续通过 Vulkan GPU 后端支持天玑旗舰芯片。';
  }

  @override
  String chipUnsupportedGeneric(String chip) {
    return 'bellbird 当前仅支持具备原生 W4A16 加速的高通骁龙 NPU，暂不支持 $chip。已禁用下载，避免白耗 1.6 GB 流量与空间。';
  }

  @override
  String get chipDetectedLabel => '本机芯片';

  @override
  String get chipSupportedRangeLabel => '当前支持范围';

  @override
  String get chipSupportedRangeValue =>
      '骁龙 8 Elite Gen 6 (v85) · 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)';

  @override
  String get chipViewSupportedDevicesBtn => '查看支持机型与适配进度';

  @override
  String get chipRequestDeviceBtn => '反馈机型需求';

  @override
  String get chipDetectOnlyTitle => '芯片待适配验证';

  @override
  String get chipUnknownTitle => '暂未识别本机芯片';

  @override
  String chipDetectOnlyBody(String chip) {
    return '已识别到 $chip，尚未完成实机 soc_id 与 NPU 验证。可复制下方脱敏硬件简报，或用零权限 Bellbird-Detect.apk 生成完整探测报告后前往 GitHub 提交。';
  }

  @override
  String get chipUnknownBody =>
      '未能将本机芯片匹配到已适配列表。可复制下方脱敏硬件简报，或用零权限 Bellbird-Detect.apk 生成完整探测报告后前往 GitHub 提交。';

  @override
  String get chipSanitizedInfoLabel => '脱敏硬件信息（无 IMEI / 设备 ID / 序列号）';

  @override
  String get chipCopyHardwareBtn => '复制脱敏硬件信息';

  @override
  String get chipHardwareCopiedSnack => '已复制脱敏硬件信息';

  @override
  String get chipSubmitReportBtn => '前往 GitHub 提交设备报告';

  @override
  String get chipDownloadDetectBtn => '下载 Bellbird-Detect.apk';

  @override
  String get chipLinkCopiedSnack => '未能打开系统浏览器，已复制链接';

  @override
  String get chipManageUnsupportedV69NoW4a16 =>
      '当前芯片缺少原生 W4A16 NPU 指令，已禁用在线下载模型包。';

  @override
  String get chipManageUnsupportedMediatekNpuClosed =>
      '天玑芯片 NPU 暂未向第三方应用开放，已禁用在线下载模型包。';

  @override
  String get chipManageUnsupportedGeneric => '当前芯片暂不支持 NPU 加速，已禁用在线下载模型包。';

  @override
  String get chipManageNeedsAdaptationNotice => '当前芯片尚未完成适配验证，已禁用在线下载模型包。';

  @override
  String get chipManageViewDevicesLink => '查看支持机型 ›';

  @override
  String get chipManageCopyHardwareLink => '复制脱敏硬件信息 ›';

  @override
  String get settingsModelsTitle => '选择模型';

  @override
  String get settingsModelsSubtitle => '切换、下载或导入本地模型';

  @override
  String get settingsModelsUpdateAvailable => '有更新';

  @override
  String get settingsBenchmarkTitle => '不服跑个分';

  @override
  String get settingsBenchmarkSubtitle => '测测当前模型在本机的生成速度';

  @override
  String get benchmarkTitle => '不服跑个分';

  @override
  String get benchmarkIdleHeading => '测试该模型在本机的速度';

  @override
  String get benchmarkRtfDefinition =>
      'RTF（实时率）：生成 1 秒语音需要多少秒，越小越快。复用 5 秒标准自检，结果仅代表当前模型。';

  @override
  String get benchmarkIdleMeta => '预计耗时约 5 秒 · 仅本机运行';

  @override
  String get benchmarkStartBtn => '开始测试';

  @override
  String get benchmarkRunning => '正在测试…';

  @override
  String get benchmarkRerunBtn => '再测一次';

  @override
  String get benchmarkCopyBtn => '复制结果';

  @override
  String get benchmarkCopiedSnack => '已复制跑分结果';

  @override
  String get benchmarkTierSmooth => '流畅';

  @override
  String get benchmarkTierMarginal => '勉强';

  @override
  String get benchmarkTierSlow => '跟不上';

  @override
  String get benchmarkTierSmoothDesc => '生成快于播放';

  @override
  String get benchmarkTierMarginalDesc => '接近实时速度';

  @override
  String get benchmarkTierSlowDesc => '可能出现卡顿';

  @override
  String benchmarkResultExplain(String rtfText) {
    return '生成 1 秒语音仅需 $rtfText 秒，越小越快。';
  }

  @override
  String get benchmarkTtfaLabel => '首包延迟（TTFA）';

  @override
  String get benchmarkBackendLabel => '加速后端';

  @override
  String get benchmarkBackendNpu => 'NPU 已启用';

  @override
  String get benchmarkBackendCpu => '仅 CPU';

  @override
  String get benchmarkBackendUnknown => '未知';

  @override
  String get benchmarkNoModelLabel => '当前模型';

  @override
  String get benchmarkNotTested => '未跑分';

  @override
  String get benchmarkTriggerAction => '跑分';

  @override
  String get benchmarkSwitchToModelBtn => '切换此模型以跑分';

  @override
  String get benchmarkSwitchPickerTitle => '选择要测试的模型';

  @override
  String get benchmarkInactiveHint => '当前正在运行其他模型，需先切换到此模型才能实测。';

  @override
  String get benchmarkBusyError => '正在执行自检或跑分，请稍候再试。';

  @override
  String get benchmarkNotReadyError => '当前没有可测试的就绪模型。';

  @override
  String get benchmarkCancelledError => '测试已取消。';

  @override
  String get benchmarkFailedError => '测试失败，请重试。';

  @override
  String get preparingVoice => '正在准备声音';

  @override
  String get engineLoadingBadge => '装载中';

  @override
  String get engineCalibrationBadge => '校准中';

  @override
  String get bootSwitchModelAction => '切换其他模型';

  @override
  String get engineStepVerify => '校验模型';

  @override
  String get engineStepLoad => '装载引擎';

  @override
  String get engineStepReady => '就绪';

  @override
  String get engineStatusDiscovering => '正在扫描本地模型…';

  @override
  String get engineStatusVerifying => '正在校验模型…';

  @override
  String engineStatusVerifyingModel(String modelName) {
    return '正在校验模型…（$modelName）';
  }

  @override
  String get engineStatusLoadingEngine => '正在装载模型引擎…';

  @override
  String engineStatusLoadingEngineModel(String modelName) {
    return '正在装载模型引擎…（$modelName）';
  }

  @override
  String get engineStatusCompilingNpu => '正在为本机芯片首次编译加速图，可能需要数十秒，完成后会自动缓存…';

  @override
  String engineStatusCompilingNpuModel(String modelName) {
    return '正在为本机芯片首次编译加速图，可能需要数十秒，完成后会自动缓存…（$modelName）';
  }

  @override
  String get engineStatusReady => '引擎已就绪';

  @override
  String get queuedPlaybackHint => '引擎就绪后将自动开始朗读…';

  @override
  String get playbackFailed => '暂时无法播放';

  @override
  String get diagnostics => '诊断报告';

  @override
  String get diagnosticsHint => '先预览，再决定是否分享';

  @override
  String get localOnly => '仅在本机生成';

  @override
  String get diagnosticsPrivacy => '仅含状态和统计，无正文、音频、音色名或设备标识。不会自动上传。';

  @override
  String get diagnosticsClipboard => '复制会写入系统剪贴板。打开 GitHub 不会自动填写报告。';

  @override
  String get runSelfCheck => '运行 5 秒标准自检';

  @override
  String get selfCheckRunning => '正在自检…';

  @override
  String get selfCheckSummaryHealthy => '标准自检通过';

  @override
  String get selfCheckSummarySubgraphAnomaly => '模型计算异常';

  @override
  String get selfCheckSummaryAnchorIssue => '音色锚点异常';

  @override
  String get selfCheckSummaryStreamBoundaryArtifact => '检测到音频接缝突变';

  @override
  String get selfCheckSummaryPcmAnomaly => '输出音频异常';

  @override
  String get selfCheckSummarySlowOrFallback => '合成较慢或使用了回退路径';

  @override
  String get selfCheckSummaryEngineNotReady => '引擎尚未就绪';

  @override
  String get selfCheckHint => '固定公开文本和内置音色。可单独导出自检音频。';

  @override
  String get selfCheckFailed => '自检未完成，请稍后重试';

  @override
  String get exportSelfCheck => '导出自检 WAV';

  @override
  String get selfCheckSaved => '已保存自检 WAV';

  @override
  String get selfCheckSaveFailed => '无法保存自检 WAV';

  @override
  String get exportReport => '导出报告 .txt';

  @override
  String get reportSaved => '已保存诊断报告';

  @override
  String get reportSaveFailed => '无法保存诊断报告';

  @override
  String get copyReport => '复制报告';

  @override
  String get openIssue => '打开 GitHub 议题页';

  @override
  String get reportCopied => '报告已复制';

  @override
  String get reportFailed => '暂时无法生成报告';

  @override
  String get copyFailed => '复制失败，请重试';

  @override
  String get issueFailed => '无法打开 GitHub';

  @override
  String get voicesUnavailable => '暂时无法加载音色';

  @override
  String get retry => '重试';

  @override
  String get systemTtsEnabledShort => '已设置';

  @override
  String get systemTtsEnabledSemantics => '已将 bellbird 设为手机朗读引擎';

  @override
  String get setupPromptEnable => '设为手机朗读引擎';

  @override
  String get setupPromptResume => '继续设置朗读引擎';

  @override
  String get setupPromptUnknown => '未能确认 · 重新检测';

  @override
  String get editAuditionTextTooltip => '编辑试听文本';

  @override
  String get cancelPreviewLabel => '取消试听';

  @override
  String get pausePreviewLabel => '暂停试听';

  @override
  String get startPreviewLabel => '开始试听';

  @override
  String get prevRoleLabel => '上一个角色';

  @override
  String get prevVoiceLabel => '上一个音色';

  @override
  String get nextRoleLabel => '下一个角色';

  @override
  String get nextVoiceLabel => '下一个音色';

  @override
  String get switchRoleTooltip => '切换角色';

  @override
  String get switchVoiceTooltip => '切换音色';

  @override
  String get switchVoiceFailedSnack => '未能切换音色，请重试';

  @override
  String get updateRoleFailedSnack => '角色更新失败，请重试';

  @override
  String get voiceSettingsTitle => '语音设置';

  @override
  String get settingsEngineSectionTitle => '引擎与算力';

  @override
  String get settingsSystemReadingSectionTitle => '系统朗读托管';

  @override
  String get settingsGeneralSectionTitle => '通用与支持';

  @override
  String get openAppInfoFallbackSnack => '无法打开，请在系统设置中查找 bellbird 的应用信息';

  @override
  String get systemTtsEngineTitle => '手机朗读引擎';

  @override
  String get systemTtsSelectAction => '选择引擎';

  @override
  String get systemTtsRecheckAction => '重新检测';

  @override
  String get systemTtsSubtitleEnabled => '当前使用 bellbird';

  @override
  String get systemTtsSubtitleDisabled => '选择 bellbird，在阅读应用中听书';

  @override
  String get systemTtsSubtitleUnknown => '暂时无法确认系统使用的朗读引擎';

  @override
  String get viewSetupSteps => '查看设置步骤';

  @override
  String get lockScreenSectionTitle => '锁屏后朗读中断？';

  @override
  String get batterySettingsTitle => '电池设置';

  @override
  String get batterySettingsSubtitle => '检查 bellbird 的后台耗电限制';

  @override
  String get autoStartTitle => '后台自启动';

  @override
  String get autoStartSubtitle => '允许阅读应用唤醒 bellbird';

  @override
  String get languageSectionTitle => '界面语言';

  @override
  String get languageSystemLabel => '跟随系统';

  @override
  String get guideTitleFailed => '无法打开设置';

  @override
  String get guideTitleManual => '手动查找朗读设置';

  @override
  String get guideTitleDefault => '让手机用 bellbird 朗读';

  @override
  String get guideSubtitleFailed => '可以按以下步骤手动设置，或重新尝试。';

  @override
  String get guideSubtitleManual => '未能直达朗读设置，请在系统设置中搜索。';

  @override
  String get guideSubtitleDefault => '支持系统语音的应用可使用当前音色。';

  @override
  String get guideStepSearchTitle => '搜索「文字转语音」';

  @override
  String get guideStepSearchDesc => '打开手机设置，在搜索框输入关键词';

  @override
  String get guideStepPreferredTitle => '找到「首选引擎」';

  @override
  String get guideStepPreferredDesc => '在手机的「文字转语音」设置中查找';

  @override
  String get guideStepSelectTitle => '选择 bellbird';

  @override
  String get guideStepSelectDesc => '按系统提示确认，返回这里查看结果';

  @override
  String get guideStepReaderTitle => '回到阅读应用';

  @override
  String get guideStepReaderDesc => '在朗读设置中选择系统语音';

  @override
  String get guideActionManual => '打开系统设置首页';

  @override
  String get guideActionDefault => '前往系统设置';

  @override
  String get excerptSheetTitle => '试听文本';

  @override
  String get excerptInputHint => '输入或粘贴文字';

  @override
  String get excerptPreviewAction => '试听';

  @override
  String get curatedPassagesTitle => '精选片段';

  @override
  String get selectVoiceTitle => '选择音色';

  @override
  String get selectRoleTitle => '选择角色';

  @override
  String get createRoleAction => '新建';

  @override
  String get myRolesSection => '我的角色';

  @override
  String get builtinStylesSection => '内置风格';

  @override
  String manageRoleTooltip(String title) {
    return '管理$title';
  }

  @override
  String get voiceRowPauseHint => '暂停';

  @override
  String get voiceRowPlayHint => '播放';

  @override
  String get voiceRowSwitchAndPlayHint => '切换并播放';

  @override
  String get roleLockedTimbre => '已锁定专属音色';

  @override
  String get roleLinkedReference => '已绑定参考声音';

  @override
  String get roleOriginalVoice => '沿用原声';

  @override
  String get roleActionEdit => '编辑角色';

  @override
  String get roleActionDuplicate => '复制为新角色';

  @override
  String get roleActionDelete => '删除角色';

  @override
  String deleteRoleConfirmTitle(String title) {
    return '删除「$title」？';
  }

  @override
  String get deleteAction => '删除';

  @override
  String get cancelAction => '取消';

  @override
  String get backTooltip => '返回';

  @override
  String get editRoleTitle => '编辑角色';

  @override
  String get newRoleTitle => '新建角色';

  @override
  String get savingSemantics => '保存中';

  @override
  String get saveAction => '保存';

  @override
  String get roleNameHint => '名称';

  @override
  String get rolePromptDesignHint => '描述声音、情绪或语速';

  @override
  String get rolePromptCloneHint => '补充语气或语速（可选）';

  @override
  String get roleGuideDesignFormula => '音色 · 情绪 · 语速';

  @override
  String get roleGuideCloneFormula => '原声已锁定 · 轻点微调腔调';

  @override
  String get roleValidationInvalidPrompt => '请用文字描述说话风格';

  @override
  String roleValidationNameTooLong(int max) {
    return '名称最多 $max 个字';
  }

  @override
  String roleValidationPromptTooLong(int max) {
    return '说话风格最多 $max 个字';
  }

  @override
  String get roleValidationDuplicateName => '这个名称已被使用';

  @override
  String roleValidationMaxRoles(int max) {
    return '已保存 $max 个角色，请先删除不再使用的角色';
  }

  @override
  String get discardChangesTitle => '放弃修改？';

  @override
  String get discardChangesDetail => '未保存的内容会丢失。';

  @override
  String get discardAction => '放弃';

  @override
  String get saveRoleFailedError => '没有保存成功，内容已保留，请重试';

  @override
  String get editLineTitle => '换一句';

  @override
  String get editLineHint => '输入朗读句子';

  @override
  String get doneAction => '完成';

  @override
  String get referenceAudioTitle => '参考声音';

  @override
  String get retrimAction => '重新截取';

  @override
  String get replaceFileAction => '更换文件';

  @override
  String get importAnchorAction => '导入标准音源';

  @override
  String get importAnchorFailedError => '无法导入：仅支持单声道 16-bit、≤10 秒的标准 WAV 音源。';

  @override
  String get roleActionExportAnchor => '导出标准音源 (.wav)';

  @override
  String get exportAnchorSuccessSnack => '标准音源 (.wav) 已导出。';

  @override
  String get exportAnchorFailedSnack => '导出标准音源失败，请稍后重试。';

  @override
  String get recordVoiceAction => '录制声音';

  @override
  String get rerecordVoiceAction => '重新录制';

  @override
  String get recordingInProgressLabel => '正在录音';

  @override
  String get recordingHintLine => '自然读 3–10 秒：「今天风很轻，适合慢慢读完一本书。」';

  @override
  String get recordingConsentNote => '本地离线 · 仅限本人或已授权声音';

  @override
  String get recordingMinDurationHint => '再说一会儿…';

  @override
  String get recordingFinishAndCloneAction => '完成并克隆';

  @override
  String get recordingCloningLabel => '正在提取音色…';

  @override
  String get recordingDefaultClipName => '本地录音';

  @override
  String get recordingPermissionDeniedError => '需要麦克风权限才能录制声音';

  @override
  String get openSettingsAction => '前往设置';

  @override
  String get recordingNoSpeechError => '声音太短或太轻，请靠近麦克风重试';

  @override
  String get recordingFailedError => '录音失败，请检查麦克风后重试';

  @override
  String get importLoadingLabel => '正在读取…';

  @override
  String get importAudioVideoLabel => '导入视频或音频';

  @override
  String get replaceReferenceLabel => '更换参考声音';

  @override
  String get savedVoiceLabel => '已保存的声音';

  @override
  String clipDurationLabel(String seconds) {
    return '  $seconds 秒';
  }

  @override
  String get removeReferenceTooltip => '移除参考声音';

  @override
  String get removeReferenceTitle => '移除参考声音？';

  @override
  String get removeReferenceDetail => '保留名称和描述，改用内置音色。';

  @override
  String get removeAction => '移除';

  @override
  String get importNoSpeechError => '请选一段更长、更清晰的人声';

  @override
  String get importReadFailedError => '无法读取声音，请选择带声音的视频或音频';

  @override
  String get rolePreviewFailedHint => '暂时无法播放，轻点波形重试';

  @override
  String get cancelGenerationLabel => '取消生成';

  @override
  String get pausePlaybackLabel => '暂停播放';

  @override
  String get playThisLineLabel => '播放这句话';

  @override
  String get cloningVoiceTitle => '克隆声音';

  @override
  String get trimVoiceTitle => '截取人声';

  @override
  String get cancelProcessingAction => '取消处理';

  @override
  String get trimHeading => '选一段清晰的独白';

  @override
  String get trimSubheading => '拖动两端，选取清晰的单人独白。最多取其中 4.8 秒作为参考。';

  @override
  String get trimStartLabel => '起点';

  @override
  String get trimEndLabel => '终点';

  @override
  String get trimEarlierTooltip => '提前 0.1 秒';

  @override
  String get trimLaterTooltip => '延后 0.1 秒';

  @override
  String get trimPrevSegmentTooltip => '上一段';

  @override
  String get trimNextSegmentTooltip => '下一段';

  @override
  String trimSelectedDuration(String seconds) {
    return '已选 $seconds 秒';
  }

  @override
  String get stopOriginalTooltip => '停止原声';

  @override
  String get playOriginalTooltip => '播放原声';

  @override
  String get voiceConsentLabel => '这是我的声音，或已获本人授权';

  @override
  String get useThisClipAction => '使用这段声音';

  @override
  String get trimPlayError => '原声播放失败，请重新选择片段';

  @override
  String get trimSeekError => '无法读取这一段，请换一个位置';

  @override
  String get trimEnrollError => '未能提取声音，请换一段清晰的独白';

  @override
  String engineStatusCheckFailed(String error) {
    return '引擎状态检查失败：$error';
  }

  @override
  String get radioPresetLofiPiano => '深夜钢琴 · Lo-Fi';

  @override
  String get radioPresetRainyJazz => '雨夜爵士 · Jazz';

  @override
  String get radioPresetMorningFolk => '晨光木吉他 · Folk';

  @override
  String get radioPresetFocusAmbient => '专注白噪 · Ambient';

  @override
  String get radioPresetCityPop => '日落合成器 · City Pop';

  @override
  String get radioPresetTeaChamber => '茶室弦乐 · Chamber';

  @override
  String get radioPresetIndieVocal => '轻吟民谣 · Vocal';

  @override
  String get radioPresetDefault => 'Infinity FM';

  @override
  String get radioChooseChannelHint => '选择电台频道或收藏';

  @override
  String get radioStageArrange => '编曲';

  @override
  String get radioStageRender => '渲染';

  @override
  String get radioStageDecode => '解码';

  @override
  String get radioStatusIdle => '轻触播放 · 开启无尽电台';

  @override
  String get radioStatusPaused => '已暂停 · 点击继续';

  @override
  String get radioStatusPlayingPreparing => '电台播放中';

  @override
  String get radioStatusPlayingFavorite => '正在播放本地收藏片段';

  @override
  String get radioStatusLockedPlaying => '单曲演唱中';

  @override
  String get radioStatusLockedCompleted => '这一版已完成';

  @override
  String get radioStatusSavedClip => '已收藏至本地 WAV';

  @override
  String get radioStatusSaveFailed => '暂无可收藏的音频缓冲';

  @override
  String get radioStatusError => '生成异常 · 点击播放重试';

  @override
  String get radioTuneTooltip => '调频';

  @override
  String get radioSkipTooltip => '换一段';

  @override
  String get radioPlayTooltip => '播放电台';

  @override
  String get radioPauseTooltip => '暂停电台';

  @override
  String get radioStopGeneratingTooltip => '取消生成';

  @override
  String get radioFavoriteTooltip => '收藏当下 30s';

  @override
  String get radioLibraryTooltip => '收藏与电台';

  @override
  String get radioTunePromptLabel => '声音描述';

  @override
  String get radioTunePromptHint => '留空沿用当前频道精选提示词';

  @override
  String get radioTuneBpmLabel => '速度（BPM）';

  @override
  String get radioComposerTitle => '创作台';

  @override
  String get radioComposerGenerate => '应用并播放';

  @override
  String get radioComposerPlaybackSection => '音质';

  @override
  String get radioStationCreateShort => '刻录';

  @override
  String get radioBpmShortLabel => '速度';

  @override
  String get radioBpmResetShort => '恢复';

  @override
  String get radioFmFrequencyLabel => '电台频率';

  @override
  String get radioBpmAutoTag => '自动';

  @override
  String get radioBpmResetDefault => '恢复默认';

  @override
  String get radioQualityI => 'I 极速';

  @override
  String get radioQualityII => 'II 均衡';

  @override
  String get radioQualityIII => 'III 录音室';

  @override
  String get radioWriteLyricsEntry => '写一段歌词';

  @override
  String get radioStationCreateTitle => '刻录新电台';

  @override
  String get radioStationEditTitle => '编辑电台';

  @override
  String get radioStationCommitAction => '刻录';

  @override
  String get radioStationSaveAction => '保存';

  @override
  String get radioStationPickFreeFreq => '选定空闲频点';

  @override
  String get radioStationPickFreeFreqHint => '左右滑动标尺挑一个空频点 · 已有圆点自动避让';

  @override
  String get radioStationNameLabel => '电台名称';

  @override
  String get radioStationPaletteLabel => '氛围色板';

  @override
  String get radioStationDescAndBpmLabel => '声音描述与默认节拍';

  @override
  String get radioStationRestoreDefault => '恢复默认';

  @override
  String get radioStationDelete => '删除电台';

  @override
  String get radioStationCreateFooterHint => '刻录后将在 FM 刻度尺上以双环 ◉ 显示，长按可编辑或删除';

  @override
  String get radioPaletteDustyRose => '暮玫瑰';

  @override
  String get radioPaletteSlateMist => '雾海蓝';

  @override
  String get radioPaletteSageAsh => '松石绿';

  @override
  String get radioPaletteOatKhaki => '暖檀褐';

  @override
  String get radioPaletteLilacSmoke => '暮烟紫';

  @override
  String get radioPaletteTerracotta => '焦糖陶土';

  @override
  String get radioPaletteCeladonPorcelain => '陶瓷青白';

  @override
  String get radioPaletteIndigoInk => '黛青墨';

  @override
  String get radioStationeryTitleHint => '给这首词起个标题';

  @override
  String get radioStationeryPlaceholder => '像写信一样自由空行 · 轻点左侧竖线可标结构';

  @override
  String get radioSectionIntro => '前奏';

  @override
  String get radioSectionVerse => '主歌';

  @override
  String get radioSectionPreChorus => '预副歌';

  @override
  String get radioSectionChorus => '副歌';

  @override
  String get radioSectionBridge => '桥段';

  @override
  String get radioSectionOutro => '尾声';

  @override
  String get radioSectionInterlude => '间奏';

  @override
  String get radioRemoveBlock => '移除此段';

  @override
  String get radioLibraryArchiveTitle => '收藏';

  @override
  String get radioTabSongs => '歌曲';

  @override
  String get radioTabLyrics => '词稿';

  @override
  String get radioSongsEmptyTitle => '还没有收藏的歌曲';

  @override
  String get radioSongsEmptyHint => '听歌时轻触爱心，即可把音频存为本地 48 kHz WAV。';

  @override
  String get radioLyricsEmptyTitle => '还没有自建词稿';

  @override
  String get radioLyricsEmptyHint => '在创作台点击「写一段歌词」，或点右上角 + 新建。';

  @override
  String radioLyricSongCount(int count) {
    return '$count 首曲';
  }

  @override
  String get radioLyricNoSongsYet => '未成曲';

  @override
  String get radioLyricBuiltinHint => '内置示例词稿 · 轻触直接开唱';

  @override
  String radioLyricOriginTag(String title) {
    return '词《$title》';
  }

  @override
  String get radioBackToInstrumental => '切回纯器乐（保留以上词稿）';

  @override
  String get radioShowAllSongs => '显示全部';

  @override
  String get radioPlayingTag => '播放中';

  @override
  String get radioStudioSaveFailed => '保存失败，已恢复之前内容';

  @override
  String get radioThermalSevereHint => '机身偏热 · 已放缓下一段预缓冲';

  @override
  String get radioThermalCriticalHint => '机身过热 · 已暂停自动预缓冲以散热';

  @override
  String get radioDeleteFavoriteTooltip => '删除收藏片段';

  @override
  String get radioFavoritePlayFailed => '无法播放该收藏片段';

  @override
  String get benchmarkMusicIdleHeading => '测试端侧音乐续写速度';

  @override
  String get benchmarkMusicRtfDefinition =>
      '音乐 RTF（实时率）：生成 1 秒 48 kHz 立体声音频耗时。配合 30% 双缓冲策略，≤ 0.70 即可在本机无极无缝续写。';

  @override
  String get benchmarkMusicIdleMeta => '采用公开 10 秒纯器乐测试预设 · 仅本机运行';

  @override
  String get benchmarkMusicTierSmoothDesc => '端侧无极无缝续写';

  @override
  String get benchmarkMusicTierMarginalDesc => '实时可生成';

  @override
  String get benchmarkMusicTierSlowDesc => '离线生成';

  @override
  String get deleteRoleConfirmDetailActive => '将切回「标准自然」。删除后无法恢复。';

  @override
  String get deleteRoleConfirmDetail => '删除后无法恢复。';

  @override
  String get roleDesignExample1 => '年轻甜美少女，嗓音清脆软萌，轻快俏皮';

  @override
  String get roleDesignExample2 => '沉稳中年男声，低沉磁性，语速舒缓';

  @override
  String get roleDesignExample3 => '青年女声，清亮自然，语速偏快利落';

  @override
  String get roleDesignExample4 => '温润青年男声，吐字柔和，停顿自然';

  @override
  String get roleDesignExample5 => '低沉女声，语速缓慢，带一点悬疑感';

  @override
  String get roleDesignExample6 => '年长男声，略带沙哑，像在讲旧故事';

  @override
  String get roleDesignExample7 => '明亮男声，节奏轻快，略带笑意';

  @override
  String get roleDesignExample8 => '中年女声，温暖沉静，像深夜电台主持人';

  @override
  String get roleDesignExample9 => '清冷女声，吐字干净，情绪克制';

  @override
  String get roleCloneExample1 => '语速很快，紧凑利落';

  @override
  String get roleCloneExample2 => '语速偏快，语调轻快上扬';

  @override
  String get roleCloneExample3 => '温柔舒缓，娓娓道来';

  @override
  String benchmarkMusicResultExplainSmooth(String rtfText) {
    return '生成 1 秒立体声音乐仅需 $rtfText 秒，配合 30% 双缓冲可在本机无极无缝续写。';
  }

  @override
  String benchmarkMusicResultExplainMarginal(String rtfText) {
    return '生成 1 秒立体声音乐需 $rtfText 秒，实时可生成，段间可能出现轻微等待。';
  }

  @override
  String benchmarkMusicResultExplainSlow(String rtfText) {
    return '生成 1 秒立体声音乐需 $rtfText 秒，适合离线生成（段间需等待缓冲）。';
  }

  @override
  String get crashLoopRecoveryTitle => '上次初始化异常中断，已暂停自动加载';

  @override
  String get crashLoopCopyReport => '查看诊断报告';

  @override
  String get crashLoopRetryInit => '重新尝试初始化';

  @override
  String get radioPrevTooltip => '上一首';

  @override
  String get radioResumeLastHint => '上次听到 · 轻触原地秒续播';

  @override
  String radioResumeCacheSubhint(int count) {
    return '已缓存最近 $count 首 · 拖动点阵可任意回听';
  }

  @override
  String radioRecentCacheEntry(int count) {
    return '最近播放热缓存（$count 首 · 随时补收藏）';
  }

  @override
  String get radioPromoteFavoriteTooltip => '补点收藏';

  @override
  String radioUpNextPreparingPct(int pct) {
    return '正在编曲下一首 · $pct%';
  }

  @override
  String radioUpNextPreparingStage(String stage) {
    return '正在编曲下一首 · $stage';
  }

  @override
  String get radioUpNextReadyTap => '下一首已就绪 · 轻触切入 ›';

  @override
  String get radioSharePosterTooltip => '分享收音机海报';

  @override
  String get radioImportPosterTooltip => '导入海报';

  @override
  String get radioShareTrackTitle => '送出一台收音机';

  @override
  String get radioShareStationTitle => '分享自建收音机';

  @override
  String get radioShareActionPoster => '分享海报';

  @override
  String get radioShareActionSaveGallery => '保存相册';

  @override
  String get radioShareActionWav => '分享 .wav';

  @override
  String get radioShareDecoderHint => '对方用 bellbird 识图，即可在本机 NPU 离线还原此电台并重唱';

  @override
  String get radioShareOverCapacityTitle => '词稿超出穿孔网罩容量';

  @override
  String radioShareOverCapacityDetail(int requiredBytes, int maxBytes) {
    return '压缩后需 $requiredBytes B（T2 88×40 上限 $maxBytes B）。不缩孔糊图，也绝不悄悄截断歌词。';
  }

  @override
  String get radioShareFieldTooLongTitle => '字段超出字符上限';

  @override
  String radioShareFieldTooLongDetail(
    String fieldName,
    int actualChars,
    int maxChars,
  ) {
    return '$fieldName 当前 $actualChars 字符（上限 $maxChars）。请精简后重试，绝不悄悄截断。';
  }

  @override
  String get radioShareFieldTitle => '曲名';

  @override
  String get radioShareFieldStationName => '电台名';

  @override
  String get radioShareFieldCaption => '画面描述';

  @override
  String get radioShareFieldLyrics => '词稿';

  @override
  String get radioShareWithoutLyricsAction => '不含歌词，仅生成电台收音机';

  @override
  String get radioShareRestoreLyricsAction => '包含歌词';

  @override
  String get radioShareSavedGallerySnack => '收音机海报已存入相册 Pictures/Bellbird';

  @override
  String get radioShareSavedFallbackSnack => '已打开分享面板以便保存海报';

  @override
  String get radioShareFailedSnack => '导出收音机海报失败';

  @override
  String get radioShareWavFailedSnack => '分享 .wav 音频失败';

  @override
  String get radioImportFailedSnack => '未在该图片中识别到有效的 bellbird 穿孔配方';

  @override
  String get radioImportQueueBusySnack => '导入队列繁忙，请稍后再试';

  @override
  String get radioImportConfirmTitle => '已读取穿孔配方';

  @override
  String radioImportFreqAvailable(String freq) {
    return 'FM $freq · 空闲频点';
  }

  @override
  String radioImportFreqRelocated(String origFreq, String nextFreq) {
    return 'FM $origFreq 已有电台 · 自动避让至 FM $nextFreq';
  }

  @override
  String get radioImportPlayNowAction => '导入并立即在 NPU 重新生成';

  @override
  String get radioImportSaveOnlyAction => '仅收藏电台与词稿到曲库';

  @override
  String get radioImportSavedSnack => '已收入你的 FM 频段与词稿本';

  @override
  String get radioImportStationSavedLyricsFailedSnack =>
      '电台已导入，但词稿本已满或写入失败，未能保存词稿';

  @override
  String get radioImportLyricsLabel => '词稿';

  @override
  String get radioImportNoLyricsHint => '纯器乐电台配方';

  @override
  String radioImportTierBadge(int tier, int cols, int rows) {
    return 'T$tier · $cols×$rows · RS-ECC';
  }

  @override
  String get radioPosterScanCaption => '识图还原同款';

  @override
  String get radioPosterScanStationCaption => 'PUNCH MATRIX · RS-ECC';

  @override
  String get radioPosterOnAirBadge => 'ON AIR';

  @override
  String get settingsImportPosterTitle => '导入收音机海报';

  @override
  String get settingsImportPosterSubtitle => '从系统相册识图还原';

  @override
  String get radioWriteSongTitle => '写一首歌';

  @override
  String get radioStartSingingAction => '开始唱';

  @override
  String get radioGuideVerseHint => '铺陈画面与情绪…';

  @override
  String get radioGuideChorusHint => '最想唱出的高潮…';

  @override
  String get radioAddIntroAction => '+ 前奏';

  @override
  String get radioAddVerseAction => '+ 主歌';

  @override
  String get radioAddPreChorusAction => '+ 预副歌';

  @override
  String get radioAddChorusAction => '+ 副歌';

  @override
  String get radioAddBridgeAction => '+ 桥段';

  @override
  String get radioAddInterludeAction => '+ 间奏';

  @override
  String get radioAddOutroAction => '+ 尾声';

  @override
  String get radioOnboardingPickTitle => '先挑一个频段';

  @override
  String get radioOnboardingSelectedTag => '已选';

  @override
  String get radioOnboardingLoadStation => '加载频段';

  @override
  String get radioThermalCooldownBlocked => '机身偏热 · 等待降温';

  @override
  String get radioThermalSwitchCached => '切换到本地有曲频段';

  @override
  String radioLyricEstimateDuration(String duration) {
    return '约 $duration';
  }

  @override
  String radioLyricEstimateOverCapacity(String duration) {
    return '约 $duration · 词量偏长';
  }

  @override
  String radioLyricEstimateOverCombinedBudget(String duration) {
    return '约 $duration · 描述与词量偏长';
  }

  @override
  String get radioPromptBudgetOverWarning => '声音描述偏长，生成时可能被截断';

  @override
  String get radioCombinedTextBudgetWarning => '描述与歌词合计偏长，生成时可能被截断';

  @override
  String radioLyricLiveAudioPlayingHint(String station) {
    return '$station 已出声 · 继续写词不打断';
  }

  @override
  String get radioPinLyricResingTooltip => '固定此词重唱';

  @override
  String get radioLockLyricTooltip => '锁定此曲';

  @override
  String get radioUnlockLyricTooltip => '解锁回自由电台';

  @override
  String get radioLyricDraftTag => '草稿';

  @override
  String get radioLyricCloseDialogTitle => '保存为草稿？';

  @override
  String get radioLyricCloseDialogHint => '草稿仅保存在词本中，不会在电台里随机演唱';

  @override
  String get radioLyricSaveAsDraft => '存为草稿';

  @override
  String get radioLyricDiscardAction => '删除';

  @override
  String get closeTooltip => '关闭';

  @override
  String get radioDeleteLyricTooltip => '删除词稿';

  @override
  String get radioWaveformSemantics => '音频波形';

  @override
  String get readingLanguageSheetTitle => '朗读语言';

  @override
  String get readingLanguageTooltip => '切换朗读语言';

  @override
  String readingLanguageFallbackNotice(
    String unsupportedLang,
    String fallbackLang,
  ) {
    return '当前模型不支持 $unsupportedLang，已自动切换为 $fallbackLang 试听';
  }

  @override
  String get modelInfoLanguagesLabel => '支持语言';

  @override
  String modelLanguageCount(int count) {
    return '$count 种语言';
  }

  @override
  String readingLanguageCountSummary(int count) {
    return '当前模型支持 $count 种语言';
  }

  @override
  String unlistedLanguageCustomHint(String language) {
    return '暂无 $language 内置例句，请输入自定义文本试听';
  }

  @override
  String get unlistedLanguageCustomAction => '输入试听文本';

  @override
  String get radioMyFavoritesTitle => '我的收藏';

  @override
  String get radioStationPlaylistSection => '本台播放列表';

  @override
  String get radioNowPlayingBadge => '正在播放';

  @override
  String get radioPlaylistPausedBadge => '已暂停';

  @override
  String get radioPlaylistLiveTag => '刚刚';

  @override
  String get radioPlaylistCacheNote => '未收藏曲目按最近 24 首自动滚动缓存';

  @override
  String get radioPlaylistEmptyHint => '本频段还没有播放记录';

  @override
  String get radioPlaylistBackTooltip => '返回播放列表';

  @override
  String get radioUnfavoriteTrackTooltip => '取消收藏';

  @override
  String radioPlaylistTrackCount(int count) {
    return '$count 首';
  }
}
