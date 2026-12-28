import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

import '../platform/models/diagnostic_snapshot.dart';
import '../platform/voice_models.dart';
import 'app_localizations.dart';
import 'app_localizations_en.dart';
import 'app_localizations_es.dart';
import 'app_localizations_th.dart';
import 'app_localizations_zh.dart';

/// User-selectable UI language preference persisted in platform preferences.
enum AppLanguage {
  system('system'),
  en('en'),
  es('es'),
  zh('zh'),
  th('th');

  const AppLanguage(this.storageKey);

  final String storageKey;

  static AppLanguage fromStorageKey(String? raw) =>
      switch (raw?.trim().toLowerCase()) {
        'en' => AppLanguage.en,
        'es' => AppLanguage.es,
        'zh' => AppLanguage.zh,
        'th' => AppLanguage.th,
        _ => AppLanguage.system,
      };
}

/// Reactive controller holding the user's selected UI language preference.
class AppLanguageController extends ChangeNotifier {
  AppLanguageController([AppLanguage initial = AppLanguage.system])
    : _preference = initial;

  AppLanguage _preference;

  AppLanguage get preference => _preference;

  Locale? get localeOverride => switch (_preference) {
    AppLanguage.en => const Locale('en'),
    AppLanguage.es => const Locale('es'),
    AppLanguage.zh => const Locale('zh'),
    AppLanguage.th => const Locale('th'),
    AppLanguage.system => null,
  };

  void setPreference(AppLanguage next) {
    if (_preference == next) return;
    _preference = next;
    notifyListeners();
  }
}

/// Propagates [AppLanguageController] to pages, sheets, and pushed routes.
class AppLanguageScope extends InheritedNotifier<AppLanguageController> {
  const AppLanguageScope({
    super.key,
    required AppLanguageController controller,
    required super.child,
  }) : super(notifier: controller);

  static AppLanguageController? maybeOf(BuildContext context) => context
      .dependOnInheritedWidgetOfExactType<AppLanguageScope>()
      ?.notifier;

  static AppLanguageController of(BuildContext context) {
    final controller = maybeOf(context);
    assert(controller != null, 'No AppLanguageScope found in context');
    return controller!;
  }
}

class _AppStringsDelegate extends LocalizationsDelegate<AppStrings> {
  const _AppStringsDelegate();

  @override
  bool isSupported(Locale locale) {
    final code = locale.languageCode.toLowerCase();
    return code == 'en' || code == 'es' || code == 'zh' || code == 'th';
  }

  @override
  Future<AppStrings> load(Locale locale) =>
      SynchronousFuture<AppStrings>(AppStrings.forLocale(locale));

  @override
  bool shouldReload(_AppStringsDelegate old) => false;
}

/// Thin facade over official Flutter `gen-l10n` [AppLocalizations].
///
/// Primary `zh*` system locales resolve to Simplified Chinese, primary `es*`
/// locales (e.g. `es_ES`, `es_MX`, `es_419`) resolve to Spanish, primary `th*`
/// locales resolve to Thai, and all other locales resolve to English by default.
class AppStrings {
  const AppStrings._({required this.languageCode});

  static const AppStrings en = AppStrings._(languageCode: 'en');
  static const AppStrings es = AppStrings._(languageCode: 'es');
  static const AppStrings zh = AppStrings._(languageCode: 'zh');
  static const AppStrings th = AppStrings._(languageCode: 'th');

  static final AppLocalizations _l10nEn = AppLocalizationsEn();
  static final AppLocalizations _l10nEs = AppLocalizationsEs();
  static final AppLocalizations _l10nZh = AppLocalizationsZh();
  static final AppLocalizations _l10nTh = AppLocalizationsTh();

  static const List<Locale> supportedLocales = [
    Locale('en'),
    Locale('es'),
    Locale('zh'),
    Locale('th'),
  ];

  static const LocalizationsDelegate<AppStrings> delegate =
      _AppStringsDelegate();

  static List<LocalizationsDelegate<dynamic>> get localizationsDelegates => [
    AppLocalizations.delegate,
    delegate,
    ...GlobalMaterialLocalizations.delegates,
  ];

  final String languageCode;

  AppLocalizations get _l10n => switch (languageCode) {
    'zh' => _l10nZh,
    'es' => _l10nEs,
    'th' => _l10nTh,
    _ => _l10nEn,
  };

  bool get isZh => languageCode == 'zh';
  bool get isEs => languageCode == 'es';
  bool get isTh => languageCode == 'th';

  static bool isChineseLocale(Locale? locale) =>
      locale != null && locale.languageCode.toLowerCase() == 'zh';

  static bool isSpanishLocale(Locale? locale) =>
      locale != null && locale.languageCode.toLowerCase() == 'es';

  static bool isThaiLocale(Locale? locale) =>
      locale != null && locale.languageCode.toLowerCase() == 'th';

  static AppStrings forLocale(Locale? locale) {
    if (isChineseLocale(locale)) return zh;
    if (isSpanishLocale(locale)) return es;
    if (isThaiLocale(locale)) return th;
    return en;
  }

  /// Resolve system locale list: primary `zh*` -> Simplified Chinese;
  /// primary `es*` -> Spanish; primary `th*` -> Thai; everything else -> English.
  static Locale resolveLocale(
    List<Locale>? locales,
    Iterable<Locale> supported,
  ) {
    final primary = (locales != null && locales.isNotEmpty)
        ? locales.first
        : null;
    if (isChineseLocale(primary)) return const Locale('zh');
    if (isSpanishLocale(primary)) return const Locale('es');
    if (isThaiLocale(primary)) return const Locale('th');
    return const Locale('en');
  }

  static AppStrings fromPreference(
    AppLanguage preference, {
    Locale? systemLocale,
  }) => switch (preference) {
    AppLanguage.zh => zh,
    AppLanguage.es => es,
    AppLanguage.th => th,
    AppLanguage.en => en,
    AppLanguage.system => forLocale(systemLocale),
  };

  static AppStrings of(BuildContext context) {
    final controller = AppLanguageScope.maybeOf(context);
    final pref = controller?.preference ?? AppLanguage.system;
    if (pref == AppLanguage.zh) return zh;
    if (pref == AppLanguage.es) return es;
    if (pref == AppLanguage.th) return th;
    if (pref == AppLanguage.en) return en;

    final localized = Localizations.of<AppStrings>(context, AppStrings);
    if (localized != null) return localized;

    final locale = Localizations.maybeLocaleOf(context);
    if (isChineseLocale(locale)) return zh;
    if (isSpanishLocale(locale)) return es;
    if (isThaiLocale(locale)) return th;

    final platformLocale = View.maybeOf(context)?.platformDispatcher.locale;
    return forLocale(platformLocale);
  }

  /// Localized display title for built-in voices and style presets.
  /// Custom user-named roles always preserve the user's exact name.
  String voiceTitle(VoiceItem voice) {
    if (voice.isPlaceholder || voice.style?.custom == true) return voice.title;
    if (isZh) return voice.title;
    return switch (voice.voiceId) {
      'natural' => _l10n.voiceTitleNatural,
      'brisk' => _l10n.voiceTitleBrisk,
      'fast_crisp' => _l10n.voiceTitleFastCrisp,
      'calm_low' => _l10n.voiceTitleCalmLow,
      'warm_gentle' => _l10n.voiceTitleWarmGentle,
      _ => voice.title,
    };
  }

  String copyRoleName(String original) {
    final suffixRunes = _l10n.copyRoleName('').runes.length;
    final maxOriginalRunes = (RoleLimits.maxNameChars - suffixRunes).clamp(
      1,
      RoleLimits.maxNameChars,
    );
    final buf = StringBuffer();
    var usedRunes = 0;
    for (final grapheme in original.characters) {
      final graphemeRunes = grapheme.runes.length;
      if (usedRunes + graphemeRunes > maxOriginalRunes) break;
      buf.write(grapheme);
      usedRunes += graphemeRunes;
    }
    return _l10n.copyRoleName(buf.toString());
  }

  String localizeEngineError(String? raw) {
    final trimmed = raw?.trim() ?? '';
    if (trimmed.isEmpty) return missingModelDefaultError;
    if (isZh) return trimmed;
    if (trimmed.contains('未找到内置模型文件') || trimmed.contains('未找到模型文件')) {
      return missingModelDefaultError;
    }
    return trimmed;
  }

  String missingModelNotice(String? rawError) =>
      _l10n.missingModelNotice(localizeEngineError(rawError));

  String modelIncompatibleTag(String? reason) => switch (reason) {
    'APP_UPDATE_REQUIRED' => _l10n.modelIncompatibleUpdateRequired,
    'ARCH_INCOMPATIBLE' => _l10n.modelIncompatibleArch,
    'UNTRUSTED_SIGNATURE' => _l10n.modelIncompatibleUntrustedSignature,
    _ => _l10n.modelIncompatibleGeneric,
  };

  String modelErrorMessage(String? code, {bool isImport = false}) =>
      switch (code) {
        'APP_UPDATE_REQUIRED' => modelUpdateRequiredNotice,
        'ARCH_INCOMPATIBLE' => _l10n.modelErrorArchIncompatible,
        'UNTRUSTED_SIGNATURE' => _l10n.modelErrorUntrustedSignature,
        'INSUFFICIENT_STORAGE' => _l10n.modelErrorInsufficientStorage,
        'FILE_TOO_LARGE' => _l10n.modelErrorFileTooLarge,
        'SHA256_MISMATCH' => _l10n.modelErrorSha256Mismatch,
        'CONFLICT_WITH_FILE' => _l10n.modelErrorConflictWithFile,
        'NO_QTTS_FOUND' => modelImportEmptySnack,
        _ => isImport ? modelImportFailedSnack : modelDownloadFailedSnack,
      };

  String chipUnsupportedBody(String reason, String chip) => switch (reason) {
    'v69_no_w4a16' => _l10n.chipUnsupportedV69NoW4a16(chip),
    'mediatek_npu_closed' => _l10n.chipUnsupportedMediatekNpuClosed(chip),
    _ => _l10n.chipUnsupportedGeneric(chip),
  };

  String chipManageUnsupportedNotice(String reason) => switch (reason) {
    'v69_no_w4a16' => _l10n.chipManageUnsupportedV69NoW4a16,
    'mediatek_npu_closed' => _l10n.chipManageUnsupportedMediatekNpuClosed,
    _ => _l10n.chipManageUnsupportedGeneric,
  };

  String engineStatusVerifying(String modelName) => modelName.isEmpty
      ? _l10n.engineStatusVerifying
      : _l10n.engineStatusVerifyingModel(modelName);

  String engineStatusLoadingEngine(String modelName) => modelName.isEmpty
      ? _l10n.engineStatusLoadingEngine
      : _l10n.engineStatusLoadingEngineModel(modelName);

  String engineStatusCompilingNpu(String modelName) => modelName.isEmpty
      ? _l10n.engineStatusCompilingNpu
      : _l10n.engineStatusCompilingNpuModel(modelName);

  String selfCheckSummary(SelfCheckVerdict verdict) => switch (verdict) {
    SelfCheckVerdict.healthy => _l10n.selfCheckSummaryHealthy,
    SelfCheckVerdict.subgraphAnomaly => _l10n.selfCheckSummarySubgraphAnomaly,
    SelfCheckVerdict.anchorFailed ||
    SelfCheckVerdict.anchorContaminated => _l10n.selfCheckSummaryAnchorIssue,
    SelfCheckVerdict.streamBoundaryArtifact =>
      _l10n.selfCheckSummaryStreamBoundaryArtifact,
    SelfCheckVerdict.pcmAnomaly => _l10n.selfCheckSummaryPcmAnomaly,
    SelfCheckVerdict.slowOrFallback => _l10n.selfCheckSummarySlowOrFallback,
    SelfCheckVerdict.engineNotReady => _l10n.selfCheckSummaryEngineNotReady,
    SelfCheckVerdict.synthesisFailed ||
    SelfCheckVerdict.incomplete => selfCheckFailed,
  };

  String deleteRoleConfirmDetail(bool active) => active
      ? _l10n.deleteRoleConfirmDetailActive
      : _l10n.deleteRoleConfirmDetail;

  List<String> get roleDesignExamples => [
    _l10n.roleDesignExample1,
    _l10n.roleDesignExample2,
    _l10n.roleDesignExample3,
    _l10n.roleDesignExample4,
    _l10n.roleDesignExample5,
    _l10n.roleDesignExample6,
    _l10n.roleDesignExample7,
    _l10n.roleDesignExample8,
    _l10n.roleDesignExample9,
  ];

  List<String> get roleCloneExamples => [
    _l10n.roleCloneExample1,
    _l10n.roleCloneExample2,
    _l10n.roleCloneExample3,
  ];

  String radioPresetName(String id) => switch (id) {
    'lofi_piano' => _l10n.radioPresetLofiPiano,
    'rainy_jazz' => _l10n.radioPresetRainyJazz,
    'morning_folk' => _l10n.radioPresetMorningFolk,
    'focus_ambient' => _l10n.radioPresetFocusAmbient,
    'city_pop' => _l10n.radioPresetCityPop,
    'tea_chamber' => _l10n.radioPresetTeaChamber,
    'indie_vocal' => _l10n.radioPresetIndieVocal,
    _ => _l10n.radioPresetDefault,
  };

  String benchmarkMusicResultExplain(String rtfText, double rtf) =>
      rtf <= 0.70
      ? _l10n.benchmarkMusicResultExplainSmooth(rtfText)
      : rtf <= 1.0
      ? _l10n.benchmarkMusicResultExplainMarginal(rtfText)
      : _l10n.benchmarkMusicResultExplainSlow(rtfText);

  String newRoleName(int index) => _l10n.newRoleName(index);
  String get customPassageTitle => _l10n.customPassageTitle;
  String get npuActiveTooltip => _l10n.npuActiveTooltip;
  String get cpuActiveTooltip => _l10n.cpuActiveTooltip;
  String get systemSettingsTooltip => _l10n.systemSettingsTooltip;
  String get modelInfoTooltip => _l10n.modelInfoTooltip;
  String get modelInfoTitle => _l10n.modelInfoTitle;
  String get modelInfoActiveVoiceLabel => _l10n.modelInfoActiveVoiceLabel;
  String get modelInfoActiveModelLabel => _l10n.modelInfoActiveModelLabel;
  String get modelInfoLocalModelFallback => _l10n.modelInfoLocalModelFallback;
  String get modelInfoBackendLabel => _l10n.modelInfoBackendLabel;
  String get modelInfoSingleVoiceNote => _l10n.modelInfoSingleVoiceNote;
  String get modelInfoSingleVoiceCloningUnavailableNote => _l10n.modelInfoSingleVoiceCloningUnavailableNote;
  String get modelInfoMusicNote => _l10n.modelInfoMusicNote;
  String get modelInfoSwitchModelBtn => _l10n.modelInfoSwitchModelBtn;
  String get chooseRoleHint => _l10n.chooseRoleHint;
  String get chooseVoiceHint => _l10n.chooseVoiceHint;
  String get missingModelDefaultError => _l10n.missingModelDefaultError;
  String get modelSelectTitle => _l10n.modelSelectTitle;
  String get modelSelectSubtitle => _l10n.modelSelectSubtitle;
  String get modelManageSubtitle => _l10n.modelManageSubtitle;
  String get modelInstalledSection => _l10n.modelInstalledSection;
  String get modelAvailableSection => _l10n.modelAvailableSection;
  String get modelCapVoiceClone => _l10n.modelCapVoiceClone;
  String get modelCapMusicGen => _l10n.modelCapMusicGen;
  String get modelComingSoon => _l10n.modelComingSoon;
  String get modelInstalledTag => _l10n.modelInstalledTag;
  String get modelActiveTag => _l10n.modelActiveTag;
  String get modelPendingRestartTag => _l10n.modelPendingRestartTag;
  String get modelGetAction => _l10n.modelGetAction;
  String get modelSourceTitle => _l10n.modelSourceTitle;
  String get modelSourceCn => _l10n.modelSourceCn;
  String get modelSourceIntl => _l10n.modelSourceIntl;
  String get modelSourceLocal => _l10n.modelSourceLocal;
  String get modelSourceCnHint => _l10n.modelSourceCnHint;
  String get modelSourceIntlHint => _l10n.modelSourceIntlHint;
  String get modelSourceLocalHint => _l10n.modelSourceLocalHint;
  String get modelCtaCn => _l10n.modelCtaCn;
  String get modelCtaIntl => _l10n.modelCtaIntl;
  String get modelCtaLocal => _l10n.modelCtaLocal;
  String get modelImportFileBtn => _l10n.modelImportFileBtn;
  String get modelImportFolderSecondaryBtn => _l10n.modelImportFolderSecondaryBtn;
  String get modelImportFolderBtn => _l10n.modelImportFolderBtn;
  String get modelRecheckLink => _l10n.modelRecheckLink;
  String get modelRecheckingLabel => _l10n.modelRecheckingLabel;
  String get modelStageDownload => _l10n.modelStageDownload;
  String get modelStageExtractVerify => _l10n.modelStageExtractVerify;
  String get modelStageInit => _l10n.modelStageInit;
  String get modelStageDownloadingStatus => _l10n.modelStageDownloadingStatus;
  String get modelStageVerifyingStatus => _l10n.modelStageVerifyingStatus;
  String get modelStageExtractingStatus => _l10n.modelStageExtractingStatus;
  String get modelStageInitializingStatus => _l10n.modelStageInitializingStatus;
  String get modelStageCompletedStatus => _l10n.modelStageCompletedStatus;
  String get modelStageInitFailedStatus => _l10n.modelStageInitFailedStatus;
  String get modelStageFailedStatus => _l10n.modelStageFailedStatus;
  String get modelStageCancelledStatus => _l10n.modelStageCancelledStatus;
  String get modelCancelDownloadBtn => _l10n.modelCancelDownloadBtn;
  String get modelImportStageRead => _l10n.modelImportStageRead;
  String get modelImportStageVerifyExtract => _l10n.modelImportStageVerifyExtract;
  String get modelImportFailedStatus => _l10n.modelImportFailedStatus;
  String get modelImportCancelledStatus => _l10n.modelImportCancelledStatus;
  String get modelCancelImportBtn => _l10n.modelCancelImportBtn;
  String get modelImportingLabel => _l10n.modelImportingLabel;
  String get modelImportCopyingLabel => _l10n.modelImportCopyingLabel;
  String get modelImportVerifyingLabel => _l10n.modelImportVerifyingLabel;
  String get modelImportInstallingLabel => _l10n.modelImportInstallingLabel;
  String get modelImportInitializingLabel => _l10n.modelImportInitializingLabel;
  String modelImportSuccessSnack(int count) => _l10n.modelImportSuccessSnack(count);
  String get modelImportEmptySnack => _l10n.modelImportEmptySnack;
  String get modelImportFailedSnack => _l10n.modelImportFailedSnack;
  String get modelUpdateRequiredNotice => _l10n.modelUpdateRequiredNotice;
  String get modelVersionUnknownNotice => _l10n.modelVersionUnknownNotice;
  String get modelVersionRecheckBtn => _l10n.modelVersionRecheckBtn;
  String get modelSourceUnpublishedNotice => _l10n.modelSourceUnpublishedNotice;
  String get modelDeleteTooltip => _l10n.modelDeleteTooltip;
  String get modelDeleteConfirmTitle => _l10n.modelDeleteConfirmTitle;
  String modelDeleteConfirmBody(String name) => _l10n.modelDeleteConfirmBody(name);
  String get modelDeleteActiveWarning => _l10n.modelDeleteActiveWarning;
  String get modelDeleteConfirmBtn => _l10n.modelDeleteConfirmBtn;
  String get modelDeletedSnack => _l10n.modelDeletedSnack;
  String get modelDeleteFailedSnack => _l10n.modelDeleteFailedSnack;
  String get modelDownloadSuccessSnack => _l10n.modelDownloadSuccessSnack;
  String get modelUpdateAction => _l10n.modelUpdateAction;
  String get modelUpdateSuccessSnack => _l10n.modelUpdateSuccessSnack;
  String get modelDownloadFailedSnack => _l10n.modelDownloadFailedSnack;
  String get modelSavedNeedsRestartSnack => _l10n.modelSavedNeedsRestartSnack;
  String get modelSelectedRestartSnack => _l10n.modelSelectedRestartSnack;
  String get modelSelectedActiveSnack => _l10n.modelSelectedActiveSnack;
  String get modelSelectFailedSnack => _l10n.modelSelectFailedSnack;
  String get modelGuideStillMissingSnack => _l10n.modelGuideStillMissingSnack;
  String get chipUnknownFallbackName => _l10n.chipUnknownFallbackName;
  String get chipUnsupportedTitle => _l10n.chipUnsupportedTitle;
  String get chipDetectedLabel => _l10n.chipDetectedLabel;
  String get chipSupportedRangeLabel => _l10n.chipSupportedRangeLabel;
  String get chipSupportedRangeValue => _l10n.chipSupportedRangeValue;
  String get chipViewSupportedDevicesBtn => _l10n.chipViewSupportedDevicesBtn;
  String get chipRequestDeviceBtn => _l10n.chipRequestDeviceBtn;
  String get chipDetectOnlyTitle => _l10n.chipDetectOnlyTitle;
  String get chipUnknownTitle => _l10n.chipUnknownTitle;
  String chipDetectOnlyBody(String chip) => _l10n.chipDetectOnlyBody(chip);
  String get chipUnknownBody => _l10n.chipUnknownBody;
  String get chipSanitizedInfoLabel => _l10n.chipSanitizedInfoLabel;
  String get chipCopyHardwareBtn => _l10n.chipCopyHardwareBtn;
  String get chipHardwareCopiedSnack => _l10n.chipHardwareCopiedSnack;
  String get chipSubmitReportBtn => _l10n.chipSubmitReportBtn;
  String get chipDownloadDetectBtn => _l10n.chipDownloadDetectBtn;
  String get chipLinkCopiedSnack => _l10n.chipLinkCopiedSnack;
  String get chipManageNeedsAdaptationNotice => _l10n.chipManageNeedsAdaptationNotice;
  String get chipManageViewDevicesLink => _l10n.chipManageViewDevicesLink;
  String get chipManageCopyHardwareLink => _l10n.chipManageCopyHardwareLink;
  String get settingsModelsTitle => _l10n.settingsModelsTitle;
  String get settingsModelsSubtitle => _l10n.settingsModelsSubtitle;
  String get settingsModelsUpdateAvailable => _l10n.settingsModelsUpdateAvailable;
  String get settingsBenchmarkTitle => _l10n.settingsBenchmarkTitle;
  String get settingsBenchmarkSubtitle => _l10n.settingsBenchmarkSubtitle;
  String get settingsImportPosterTitle => _l10n.settingsImportPosterTitle;
  String get settingsImportPosterSubtitle => _l10n.settingsImportPosterSubtitle;
  String get benchmarkTitle => _l10n.benchmarkTitle;
  String get benchmarkIdleHeading => _l10n.benchmarkIdleHeading;
  String get benchmarkRtfDefinition => _l10n.benchmarkRtfDefinition;
  String get benchmarkIdleMeta => _l10n.benchmarkIdleMeta;
  String get benchmarkStartBtn => _l10n.benchmarkStartBtn;
  String get benchmarkRunning => _l10n.benchmarkRunning;
  String get benchmarkRerunBtn => _l10n.benchmarkRerunBtn;
  String get benchmarkCopyBtn => _l10n.benchmarkCopyBtn;
  String get benchmarkCopiedSnack => _l10n.benchmarkCopiedSnack;
  String get benchmarkTierSmooth => _l10n.benchmarkTierSmooth;
  String get benchmarkTierMarginal => _l10n.benchmarkTierMarginal;
  String get benchmarkTierSlow => _l10n.benchmarkTierSlow;
  String get benchmarkTierSmoothDesc => _l10n.benchmarkTierSmoothDesc;
  String get benchmarkTierMarginalDesc => _l10n.benchmarkTierMarginalDesc;
  String get benchmarkTierSlowDesc => _l10n.benchmarkTierSlowDesc;
  String benchmarkResultExplain(String rtfText) => _l10n.benchmarkResultExplain(rtfText);
  String get benchmarkTtfaLabel => _l10n.benchmarkTtfaLabel;
  String get benchmarkBackendLabel => _l10n.benchmarkBackendLabel;
  String get benchmarkBackendNpu => _l10n.benchmarkBackendNpu;
  String get benchmarkBackendCpu => _l10n.benchmarkBackendCpu;
  String get benchmarkBackendUnknown => _l10n.benchmarkBackendUnknown;
  String get benchmarkNoModelLabel => _l10n.benchmarkNoModelLabel;
  String get benchmarkNotTested => _l10n.benchmarkNotTested;
  String get benchmarkTriggerAction => _l10n.benchmarkTriggerAction;
  String get benchmarkSwitchToModelBtn => _l10n.benchmarkSwitchToModelBtn;
  String get benchmarkSwitchPickerTitle => _l10n.benchmarkSwitchPickerTitle;
  String get benchmarkInactiveHint => _l10n.benchmarkInactiveHint;
  String get benchmarkBusyError => _l10n.benchmarkBusyError;
  String get benchmarkNotReadyError => _l10n.benchmarkNotReadyError;
  String get benchmarkCancelledError => _l10n.benchmarkCancelledError;
  String get benchmarkFailedError => _l10n.benchmarkFailedError;
  String get preparingVoice => _l10n.preparingVoice;
  String get engineLoadingBadge => _l10n.engineLoadingBadge;
  String get engineCalibrationBadge => _l10n.engineCalibrationBadge;
  String get bootSwitchModelAction => _l10n.bootSwitchModelAction;
  String get engineStepVerify => _l10n.engineStepVerify;
  String get engineStepLoad => _l10n.engineStepLoad;
  String get engineStepReady => _l10n.engineStepReady;
  String get engineStatusDiscovering => _l10n.engineStatusDiscovering;
  String get engineStatusReady => _l10n.engineStatusReady;
  String get queuedPlaybackHint => _l10n.queuedPlaybackHint;
  String get playbackFailed => _l10n.playbackFailed;
  String get diagnostics => _l10n.diagnostics;
  String get diagnosticsHint => _l10n.diagnosticsHint;
  String get localOnly => _l10n.localOnly;
  String get diagnosticsPrivacy => _l10n.diagnosticsPrivacy;
  String get diagnosticsClipboard => _l10n.diagnosticsClipboard;
  String get runSelfCheck => _l10n.runSelfCheck;
  String get selfCheckRunning => _l10n.selfCheckRunning;
  String get selfCheckHint => _l10n.selfCheckHint;
  String get selfCheckFailed => _l10n.selfCheckFailed;
  String get exportSelfCheck => _l10n.exportSelfCheck;
  String get selfCheckSaved => _l10n.selfCheckSaved;
  String get selfCheckSaveFailed => _l10n.selfCheckSaveFailed;
  String get exportReport => _l10n.exportReport;
  String get reportSaved => _l10n.reportSaved;
  String get reportSaveFailed => _l10n.reportSaveFailed;
  String get copyReport => _l10n.copyReport;
  String get openIssue => _l10n.openIssue;
  String get reportCopied => _l10n.reportCopied;
  String get reportFailed => _l10n.reportFailed;
  String get copyFailed => _l10n.copyFailed;
  String get issueFailed => _l10n.issueFailed;
  String get voicesUnavailable => _l10n.voicesUnavailable;
  String get retry => _l10n.retry;
  String get systemTtsEnabledShort => _l10n.systemTtsEnabledShort;
  String get systemTtsEnabledSemantics => _l10n.systemTtsEnabledSemantics;
  String get setupPromptEnable => _l10n.setupPromptEnable;
  String get setupPromptResume => _l10n.setupPromptResume;
  String get setupPromptUnknown => _l10n.setupPromptUnknown;
  String get editAuditionTextTooltip => _l10n.editAuditionTextTooltip;
  String get cancelPreviewLabel => _l10n.cancelPreviewLabel;
  String get pausePreviewLabel => _l10n.pausePreviewLabel;
  String get startPreviewLabel => _l10n.startPreviewLabel;
  String get prevRoleLabel => _l10n.prevRoleLabel;
  String get prevVoiceLabel => _l10n.prevVoiceLabel;
  String get nextRoleLabel => _l10n.nextRoleLabel;
  String get nextVoiceLabel => _l10n.nextVoiceLabel;
  String get switchRoleTooltip => _l10n.switchRoleTooltip;
  String get switchVoiceTooltip => _l10n.switchVoiceTooltip;
  String get switchVoiceFailedSnack => _l10n.switchVoiceFailedSnack;
  String get updateRoleFailedSnack => _l10n.updateRoleFailedSnack;
  String get voiceSettingsTitle => _l10n.voiceSettingsTitle;
  String get settingsEngineSectionTitle => _l10n.settingsEngineSectionTitle;
  String get settingsSystemReadingSectionTitle => _l10n.settingsSystemReadingSectionTitle;
  String get settingsGeneralSectionTitle => _l10n.settingsGeneralSectionTitle;
  String get openAppInfoFallbackSnack => _l10n.openAppInfoFallbackSnack;
  String get systemTtsEngineTitle => _l10n.systemTtsEngineTitle;
  String get systemTtsSelectAction => _l10n.systemTtsSelectAction;
  String get systemTtsRecheckAction => _l10n.systemTtsRecheckAction;
  String get systemTtsSubtitleEnabled => _l10n.systemTtsSubtitleEnabled;
  String get systemTtsSubtitleDisabled => _l10n.systemTtsSubtitleDisabled;
  String get systemTtsSubtitleUnknown => _l10n.systemTtsSubtitleUnknown;
  String get viewSetupSteps => _l10n.viewSetupSteps;
  String get lockScreenSectionTitle => _l10n.lockScreenSectionTitle;
  String get batterySettingsTitle => _l10n.batterySettingsTitle;
  String get batterySettingsSubtitle => _l10n.batterySettingsSubtitle;
  String get autoStartTitle => _l10n.autoStartTitle;
  String get autoStartSubtitle => _l10n.autoStartSubtitle;
  String get languageSectionTitle => _l10n.languageSectionTitle;
  String get languageSystemLabel => _l10n.languageSystemLabel;
  String get guideTitleFailed => _l10n.guideTitleFailed;
  String get guideTitleManual => _l10n.guideTitleManual;
  String get guideTitleDefault => _l10n.guideTitleDefault;
  String get guideSubtitleFailed => _l10n.guideSubtitleFailed;
  String get guideSubtitleManual => _l10n.guideSubtitleManual;
  String get guideSubtitleDefault => _l10n.guideSubtitleDefault;
  String get guideStepSearchTitle => _l10n.guideStepSearchTitle;
  String get guideStepSearchDesc => _l10n.guideStepSearchDesc;
  String get guideStepPreferredTitle => _l10n.guideStepPreferredTitle;
  String get guideStepPreferredDesc => _l10n.guideStepPreferredDesc;
  String get guideStepSelectTitle => _l10n.guideStepSelectTitle;
  String get guideStepSelectDesc => _l10n.guideStepSelectDesc;
  String get guideStepReaderTitle => _l10n.guideStepReaderTitle;
  String get guideStepReaderDesc => _l10n.guideStepReaderDesc;
  String get guideActionManual => _l10n.guideActionManual;
  String get guideActionDefault => _l10n.guideActionDefault;
  String get excerptSheetTitle => _l10n.excerptSheetTitle;
  String get excerptInputHint => _l10n.excerptInputHint;
  String get excerptPreviewAction => _l10n.excerptPreviewAction;
  String get curatedPassagesTitle => _l10n.curatedPassagesTitle;
  String get selectVoiceTitle => _l10n.selectVoiceTitle;
  String get selectRoleTitle => _l10n.selectRoleTitle;
  String get createRoleAction => _l10n.createRoleAction;
  String get myRolesSection => _l10n.myRolesSection;
  String get builtinStylesSection => _l10n.builtinStylesSection;
  String manageRoleTooltip(String title) => _l10n.manageRoleTooltip(title);
  String get voiceRowPauseHint => _l10n.voiceRowPauseHint;
  String get voiceRowPlayHint => _l10n.voiceRowPlayHint;
  String get voiceRowSwitchAndPlayHint => _l10n.voiceRowSwitchAndPlayHint;
  String get roleLockedTimbre => _l10n.roleLockedTimbre;
  String get roleLinkedReference => _l10n.roleLinkedReference;
  String get roleOriginalVoice => _l10n.roleOriginalVoice;
  String get roleActionEdit => _l10n.roleActionEdit;
  String get roleActionDuplicate => _l10n.roleActionDuplicate;
  String get roleActionDelete => _l10n.roleActionDelete;
  String deleteRoleConfirmTitle(String title) => _l10n.deleteRoleConfirmTitle(title);
  String get deleteAction => _l10n.deleteAction;
  String get cancelAction => _l10n.cancelAction;
  String get closeTooltip => _l10n.closeTooltip;
  String get backTooltip => _l10n.backTooltip;
  String get editRoleTitle => _l10n.editRoleTitle;
  String get newRoleTitle => _l10n.newRoleTitle;
  String get savingSemantics => _l10n.savingSemantics;
  String get saveAction => _l10n.saveAction;
  String get roleNameHint => _l10n.roleNameHint;
  String get rolePromptDesignHint => _l10n.rolePromptDesignHint;
  String get rolePromptCloneHint => _l10n.rolePromptCloneHint;
  String get roleGuideDesignFormula => _l10n.roleGuideDesignFormula;
  String get roleGuideCloneFormula => _l10n.roleGuideCloneFormula;
  String get roleValidationInvalidPrompt => _l10n.roleValidationInvalidPrompt;
  String get roleValidationNameTooLong => _l10n.roleValidationNameTooLong(RoleLimits.maxNameChars);
  String get roleValidationPromptTooLong => _l10n.roleValidationPromptTooLong(RoleLimits.maxPromptChars);
  String get roleValidationDuplicateName => _l10n.roleValidationDuplicateName;
  String get roleValidationMaxRoles => _l10n.roleValidationMaxRoles(RoleLimits.maxCustomRoles);
  String get discardChangesTitle => _l10n.discardChangesTitle;
  String get discardChangesDetail => _l10n.discardChangesDetail;
  String get discardAction => _l10n.discardAction;
  String get saveRoleFailedError => _l10n.saveRoleFailedError;
  String get editLineTitle => _l10n.editLineTitle;
  String get editLineHint => _l10n.editLineHint;
  String get doneAction => _l10n.doneAction;
  String get referenceAudioTitle => _l10n.referenceAudioTitle;
  String get retrimAction => _l10n.retrimAction;
  String get replaceFileAction => _l10n.replaceFileAction;
  String get importAnchorAction => _l10n.importAnchorAction;
  String get importAnchorFailedError => _l10n.importAnchorFailedError;
  String get roleActionExportAnchor => _l10n.roleActionExportAnchor;
  String get exportAnchorSuccessSnack => _l10n.exportAnchorSuccessSnack;
  String get exportAnchorFailedSnack => _l10n.exportAnchorFailedSnack;
  String get recordVoiceAction => _l10n.recordVoiceAction;
  String get rerecordVoiceAction => _l10n.rerecordVoiceAction;
  String get recordingInProgressLabel => _l10n.recordingInProgressLabel;
  String get recordingHintLine => _l10n.recordingHintLine;
  String get recordingConsentNote => _l10n.recordingConsentNote;
  String get recordingMinDurationHint => _l10n.recordingMinDurationHint;
  String get recordingFinishAndCloneAction => _l10n.recordingFinishAndCloneAction;
  String get recordingCloningLabel => _l10n.recordingCloningLabel;
  String get recordingDefaultClipName => _l10n.recordingDefaultClipName;
  String get recordingPermissionDeniedError => _l10n.recordingPermissionDeniedError;
  String get openSettingsAction => _l10n.openSettingsAction;
  String get recordingNoSpeechError => _l10n.recordingNoSpeechError;
  String get recordingFailedError => _l10n.recordingFailedError;
  String get importLoadingLabel => _l10n.importLoadingLabel;
  String get importAudioVideoLabel => _l10n.importAudioVideoLabel;
  String get replaceReferenceLabel => _l10n.replaceReferenceLabel;
  String get savedVoiceLabel => _l10n.savedVoiceLabel;
  String clipDurationLabel(String seconds) => _l10n.clipDurationLabel(seconds);
  String get removeReferenceTooltip => _l10n.removeReferenceTooltip;
  String get removeReferenceTitle => _l10n.removeReferenceTitle;
  String get removeReferenceDetail => _l10n.removeReferenceDetail;
  String get removeAction => _l10n.removeAction;
  String get importNoSpeechError => _l10n.importNoSpeechError;
  String get importReadFailedError => _l10n.importReadFailedError;
  String get rolePreviewFailedHint => _l10n.rolePreviewFailedHint;
  String get cancelGenerationLabel => _l10n.cancelGenerationLabel;
  String get pausePlaybackLabel => _l10n.pausePlaybackLabel;
  String get playThisLineLabel => _l10n.playThisLineLabel;
  String get cloningVoiceTitle => _l10n.cloningVoiceTitle;
  String get trimVoiceTitle => _l10n.trimVoiceTitle;
  String get cancelProcessingAction => _l10n.cancelProcessingAction;
  String get trimHeading => _l10n.trimHeading;
  String get trimSubheading => _l10n.trimSubheading;
  String get trimStartLabel => _l10n.trimStartLabel;
  String get trimEndLabel => _l10n.trimEndLabel;
  String get trimEarlierTooltip => _l10n.trimEarlierTooltip;
  String get trimLaterTooltip => _l10n.trimLaterTooltip;
  String get trimPrevSegmentTooltip => _l10n.trimPrevSegmentTooltip;
  String get trimNextSegmentTooltip => _l10n.trimNextSegmentTooltip;
  String trimSelectedDuration(String seconds) => _l10n.trimSelectedDuration(seconds);
  String get stopOriginalTooltip => _l10n.stopOriginalTooltip;
  String get playOriginalTooltip => _l10n.playOriginalTooltip;
  String get voiceConsentLabel => _l10n.voiceConsentLabel;
  String get useThisClipAction => _l10n.useThisClipAction;
  String get trimPlayError => _l10n.trimPlayError;
  String get trimSeekError => _l10n.trimSeekError;
  String get trimEnrollError => _l10n.trimEnrollError;
  String engineStatusCheckFailed(Object error) => _l10n.engineStatusCheckFailed(error.toString());
  String get crashLoopRecoveryTitle => _l10n.crashLoopRecoveryTitle;
  String get crashLoopCopyReport => _l10n.crashLoopCopyReport;
  String get crashLoopRetryInit => _l10n.crashLoopRetryInit;
  String get radioChooseChannelHint => _l10n.radioChooseChannelHint;
  String get radioStageArrange => _l10n.radioStageArrange;
  String get radioStageRender => _l10n.radioStageRender;
  String get radioStageDecode => _l10n.radioStageDecode;
  String get radioStatusIdle => _l10n.radioStatusIdle;
  String get radioStatusPaused => _l10n.radioStatusPaused;
  String get radioStatusPlayingPreparing => _l10n.radioStatusPlayingPreparing;
  String get radioStatusPlayingFavorite => _l10n.radioStatusPlayingFavorite;
  String get radioStatusLockedPlaying => _l10n.radioStatusLockedPlaying;
  String get radioStatusLockedCompleted => _l10n.radioStatusLockedCompleted;
  String get radioStatusSavedClip => _l10n.radioStatusSavedClip;
  String get radioStatusSaveFailed => _l10n.radioStatusSaveFailed;
  String get radioStatusError => _l10n.radioStatusError;
  String get radioTuneTooltip => _l10n.radioTuneTooltip;
  String get radioSkipTooltip => _l10n.radioSkipTooltip;
  String get radioPlayTooltip => _l10n.radioPlayTooltip;
  String get radioPauseTooltip => _l10n.radioPauseTooltip;
  String get radioStopGeneratingTooltip => _l10n.radioStopGeneratingTooltip;
  String get radioFavoriteTooltip => _l10n.radioFavoriteTooltip;
  String get radioLibraryTooltip => _l10n.radioLibraryTooltip;
  String get radioTunePromptLabel => _l10n.radioTunePromptLabel;
  String get radioTunePromptHint => _l10n.radioTunePromptHint;
  String get radioTuneBpmLabel => _l10n.radioTuneBpmLabel;
  String get radioComposerTitle => _l10n.radioComposerTitle;
  String get radioComposerGenerate => _l10n.radioComposerGenerate;
  String get radioComposerPlaybackSection => _l10n.radioComposerPlaybackSection;
  String get radioStationCreateShort => _l10n.radioStationCreateShort;
  String get radioBpmShortLabel => _l10n.radioBpmShortLabel;
  String get radioBpmResetShort => _l10n.radioBpmResetShort;
  String get radioFmFrequencyLabel => _l10n.radioFmFrequencyLabel;
  String get radioBpmAutoTag => _l10n.radioBpmAutoTag;
  String get radioBpmResetDefault => _l10n.radioBpmResetDefault;
  String get radioQualityI => _l10n.radioQualityI;
  String get radioQualityII => _l10n.radioQualityII;
  String get radioQualityIII => _l10n.radioQualityIII;
  String get radioWriteLyricsEntry => _l10n.radioWriteLyricsEntry;
  String get radioStationCreateTitle => _l10n.radioStationCreateTitle;
  String get radioStationEditTitle => _l10n.radioStationEditTitle;
  String get radioStationCommitAction => _l10n.radioStationCommitAction;
  String get radioStationSaveAction => _l10n.radioStationSaveAction;
  String get radioStationPickFreeFreq => _l10n.radioStationPickFreeFreq;
  String get radioStationPickFreeFreqHint => _l10n.radioStationPickFreeFreqHint;
  String get radioStationNameLabel => _l10n.radioStationNameLabel;
  String get radioStationPaletteLabel => _l10n.radioStationPaletteLabel;
  String get radioStationDescAndBpmLabel => _l10n.radioStationDescAndBpmLabel;
  String get radioStationRestoreDefault => _l10n.radioStationRestoreDefault;
  String get radioStationDelete => _l10n.radioStationDelete;
  String get radioStationCreateFooterHint => _l10n.radioStationCreateFooterHint;
  String get radioPaletteDustyRose => _l10n.radioPaletteDustyRose;
  String get radioPaletteSlateMist => _l10n.radioPaletteSlateMist;
  String get radioPaletteSageAsh => _l10n.radioPaletteSageAsh;
  String get radioPaletteOatKhaki => _l10n.radioPaletteOatKhaki;
  String get radioPaletteLilacSmoke => _l10n.radioPaletteLilacSmoke;
  String get radioPaletteTerracotta => _l10n.radioPaletteTerracotta;
  String get radioPaletteCeladonPorcelain => _l10n.radioPaletteCeladonPorcelain;
  String get radioPaletteIndigoInk => _l10n.radioPaletteIndigoInk;
  String get radioWriteSongTitle => _l10n.radioWriteSongTitle;
  String get radioStartSingingAction => _l10n.radioStartSingingAction;
  String get radioGuideVerseHint => _l10n.radioGuideVerseHint;
  String get radioGuideChorusHint => _l10n.radioGuideChorusHint;
  String get radioAddIntroAction => _l10n.radioAddIntroAction;
  String get radioAddVerseAction => _l10n.radioAddVerseAction;
  String get radioAddPreChorusAction => _l10n.radioAddPreChorusAction;
  String get radioAddChorusAction => _l10n.radioAddChorusAction;
  String get radioAddBridgeAction => _l10n.radioAddBridgeAction;
  String get radioAddInterludeAction => _l10n.radioAddInterludeAction;
  String get radioAddOutroAction => _l10n.radioAddOutroAction;
  String get radioOnboardingPickTitle => _l10n.radioOnboardingPickTitle;
  String get radioOnboardingSelectedTag => _l10n.radioOnboardingSelectedTag;
  String get radioOnboardingLoadStation => _l10n.radioOnboardingLoadStation;
  String get radioThermalCooldownBlocked => _l10n.radioThermalCooldownBlocked;
  String get radioThermalSwitchCached => _l10n.radioThermalSwitchCached;
  String radioLyricEstimateDuration(String duration) =>
      _l10n.radioLyricEstimateDuration(duration);
  String radioLyricEstimateOverCapacity(String duration) =>
      _l10n.radioLyricEstimateOverCapacity(duration);
  String radioLyricEstimateOverCombinedBudget(String duration) =>
      _l10n.radioLyricEstimateOverCombinedBudget(duration);
  String get radioPromptBudgetOverWarning => _l10n.radioPromptBudgetOverWarning;
  String get radioCombinedTextBudgetWarning =>
      _l10n.radioCombinedTextBudgetWarning;
  String radioLyricLiveAudioPlayingHint(String station) =>
      _l10n.radioLyricLiveAudioPlayingHint(station);
  String get radioPinLyricResingTooltip => _l10n.radioPinLyricResingTooltip;
  String get radioLockLyricTooltip => _l10n.radioLockLyricTooltip;
  String get radioUnlockLyricTooltip => _l10n.radioUnlockLyricTooltip;
  String get radioLyricDraftTag => _l10n.radioLyricDraftTag;
  String get radioLyricCloseDialogTitle => _l10n.radioLyricCloseDialogTitle;
  String get radioLyricCloseDialogHint => _l10n.radioLyricCloseDialogHint;
  String get radioLyricSaveAsDraft => _l10n.radioLyricSaveAsDraft;
  String get radioLyricDiscardAction => _l10n.radioLyricDiscardAction;
  String get radioStationeryTitleHint => _l10n.radioStationeryTitleHint;
  String get radioStationeryPlaceholder => _l10n.radioStationeryPlaceholder;
  String get radioSectionIntro => _l10n.radioSectionIntro;
  String get radioSectionVerse => _l10n.radioSectionVerse;
  String get radioSectionPreChorus => _l10n.radioSectionPreChorus;
  String get radioSectionChorus => _l10n.radioSectionChorus;
  String get radioSectionBridge => _l10n.radioSectionBridge;
  String get radioSectionOutro => _l10n.radioSectionOutro;
  String get radioSectionInterlude => _l10n.radioSectionInterlude;
  String get radioRemoveBlock => _l10n.radioRemoveBlock;
  String get radioLibraryArchiveTitle => _l10n.radioLibraryArchiveTitle;
  String get radioTabSongs => _l10n.radioTabSongs;
  String get radioTabLyrics => _l10n.radioTabLyrics;
  String get radioSongsEmptyTitle => _l10n.radioSongsEmptyTitle;
  String get radioSongsEmptyHint => _l10n.radioSongsEmptyHint;
  String get radioLyricsEmptyTitle => _l10n.radioLyricsEmptyTitle;
  String get radioLyricsEmptyHint => _l10n.radioLyricsEmptyHint;
  String radioLyricSongCount(int count) => _l10n.radioLyricSongCount(count);
  String get radioLyricNoSongsYet => _l10n.radioLyricNoSongsYet;
  String get radioLyricBuiltinHint => _l10n.radioLyricBuiltinHint;
  String radioLyricOriginTag(String title) => _l10n.radioLyricOriginTag(title);
  String get radioBackToInstrumental => _l10n.radioBackToInstrumental;
  String get radioShowAllSongs => _l10n.radioShowAllSongs;
  String get radioPlayingTag => _l10n.radioPlayingTag;
  String get radioStudioSaveFailed => _l10n.radioStudioSaveFailed;
  String get radioThermalSevereHint => _l10n.radioThermalSevereHint;
  String get radioThermalCriticalHint => _l10n.radioThermalCriticalHint;
  String get radioDeleteFavoriteTooltip => _l10n.radioDeleteFavoriteTooltip;
  String get radioDeleteLyricTooltip => _l10n.radioDeleteLyricTooltip;
  String get radioWaveformSemantics => _l10n.radioWaveformSemantics;
  String get radioFavoritePlayFailed => _l10n.radioFavoritePlayFailed;
  String get benchmarkMusicIdleHeading => _l10n.benchmarkMusicIdleHeading;
  String get benchmarkMusicRtfDefinition => _l10n.benchmarkMusicRtfDefinition;
  String get benchmarkMusicIdleMeta => _l10n.benchmarkMusicIdleMeta;
  String get benchmarkMusicTierSmoothDesc => _l10n.benchmarkMusicTierSmoothDesc;
  String get benchmarkMusicTierMarginalDesc => _l10n.benchmarkMusicTierMarginalDesc;
  String get benchmarkMusicTierSlowDesc => _l10n.benchmarkMusicTierSlowDesc;
  String get radioPrevTooltip => _l10n.radioPrevTooltip;
  String get radioResumeLastHint => _l10n.radioResumeLastHint;
  String radioResumeCacheSubhint(int count) => _l10n.radioResumeCacheSubhint(count);
  String radioRecentCacheEntry(int count) => _l10n.radioRecentCacheEntry(count);
  String get radioPromoteFavoriteTooltip => _l10n.radioPromoteFavoriteTooltip;
  String radioUpNextPreparingPct(int pct) => _l10n.radioUpNextPreparingPct(pct);
  String radioUpNextPreparingStage(String stage) => _l10n.radioUpNextPreparingStage(stage);
  String get radioUpNextReadyTap => _l10n.radioUpNextReadyTap;
  String get radioSharePosterTooltip => _l10n.radioSharePosterTooltip;
  String get radioImportPosterTooltip => _l10n.radioImportPosterTooltip;
  String get radioShareTrackTitle => _l10n.radioShareTrackTitle;
  String get radioShareStationTitle => _l10n.radioShareStationTitle;
  String get radioShareActionPoster => _l10n.radioShareActionPoster;
  String get radioShareActionSaveGallery => _l10n.radioShareActionSaveGallery;
  String get radioShareActionWav => _l10n.radioShareActionWav;
  String get radioShareDecoderHint => _l10n.radioShareDecoderHint;
  String get radioShareOverCapacityTitle => _l10n.radioShareOverCapacityTitle;
  String radioShareOverCapacityDetail(int requiredBytes, int maxBytes) =>
      _l10n.radioShareOverCapacityDetail(requiredBytes, maxBytes);
  String get radioShareFieldTooLongTitle => _l10n.radioShareFieldTooLongTitle;
  String radioShareFieldTooLongDetail(
    String fieldName,
    int actualChars,
    int maxChars,
  ) => _l10n.radioShareFieldTooLongDetail(fieldName, actualChars, maxChars);
  String get radioShareFieldTitle => _l10n.radioShareFieldTitle;
  String get radioShareFieldStationName => _l10n.radioShareFieldStationName;
  String get radioShareFieldCaption => _l10n.radioShareFieldCaption;
  String get radioShareFieldLyrics => _l10n.radioShareFieldLyrics;
  String get radioShareWithoutLyricsAction => _l10n.radioShareWithoutLyricsAction;
  String get radioShareRestoreLyricsAction => _l10n.radioShareRestoreLyricsAction;
  String get radioShareSavedGallerySnack => _l10n.radioShareSavedGallerySnack;
  String get radioShareSavedFallbackSnack => _l10n.radioShareSavedFallbackSnack;
  String get radioShareFailedSnack => _l10n.radioShareFailedSnack;
  String get radioShareWavFailedSnack => _l10n.radioShareWavFailedSnack;
  String get radioImportFailedSnack => _l10n.radioImportFailedSnack;
  String get radioImportQueueBusySnack => _l10n.radioImportQueueBusySnack;
  String get radioImportConfirmTitle => _l10n.radioImportConfirmTitle;
  String radioImportFreqAvailable(String freq) => _l10n.radioImportFreqAvailable(freq);
  String radioImportFreqRelocated(String origFreq, String nextFreq) =>
      _l10n.radioImportFreqRelocated(origFreq, nextFreq);
  String get radioImportPlayNowAction => _l10n.radioImportPlayNowAction;
  String get radioImportSaveOnlyAction => _l10n.radioImportSaveOnlyAction;
  String get radioImportSavedSnack => _l10n.radioImportSavedSnack;
  String get radioImportStationSavedLyricsFailedSnack =>
      _l10n.radioImportStationSavedLyricsFailedSnack;
  String get radioImportLyricsLabel => _l10n.radioImportLyricsLabel;
  String get radioImportNoLyricsHint => _l10n.radioImportNoLyricsHint;
  String radioImportTierBadge(int tier, int cols, int rows) =>
      _l10n.radioImportTierBadge(tier, cols, rows);
  String get radioPosterScanCaption => _l10n.radioPosterScanCaption;
  String get radioPosterScanStationCaption => _l10n.radioPosterScanStationCaption;
  String get radioPosterOnAirBadge => _l10n.radioPosterOnAirBadge;
  String get readingLanguageSheetTitle => _l10n.readingLanguageSheetTitle;
  String get readingLanguageTooltip => _l10n.readingLanguageTooltip;
  String readingLanguageFallbackNotice(
    String unsupportedLang,
    String fallbackLang,
  ) => _l10n.readingLanguageFallbackNotice(unsupportedLang, fallbackLang);
  String get modelInfoLanguagesLabel => _l10n.modelInfoLanguagesLabel;
  String modelLanguageCount(int count) => _l10n.modelLanguageCount(count);
  String readingLanguageCountSummary(int count) =>
      _l10n.readingLanguageCountSummary(count);
  String unlistedLanguageCustomHint(String language) =>
      _l10n.unlistedLanguageCustomHint(language);
  String get unlistedLanguageCustomAction => _l10n.unlistedLanguageCustomAction;
  String get radioMyFavoritesTitle => _l10n.radioMyFavoritesTitle;
  String get radioStationPlaylistSection => _l10n.radioStationPlaylistSection;
  String get radioNowPlayingBadge => _l10n.radioNowPlayingBadge;
  String get radioPlaylistPausedBadge => _l10n.radioPlaylistPausedBadge;
  String get radioPlaylistLiveTag => _l10n.radioPlaylistLiveTag;
  String get radioPlaylistCacheNote => _l10n.radioPlaylistCacheNote;
  String get radioPlaylistEmptyHint => _l10n.radioPlaylistEmptyHint;
  String get radioPlaylistBackTooltip => _l10n.radioPlaylistBackTooltip;
  String get radioUnfavoriteTrackTooltip => _l10n.radioUnfavoriteTrackTooltip;
  String radioPlaylistTrackCount(int count) =>
      _l10n.radioPlaylistTrackCount(count);
}
