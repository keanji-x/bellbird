// ignore: unused_import
import 'package:intl/intl.dart' as intl;

import 'app_localizations.dart';

// ignore_for_file: type=lint

/// The translations for English (`en`).
class AppLocalizationsEn extends AppLocalizations {
  AppLocalizationsEn([String locale = 'en']) : super(locale);

  @override
  String get voiceTitleNatural => 'Natural';

  @override
  String get voiceTitleBrisk => 'Brisk';

  @override
  String get voiceTitleFastCrisp => 'Fast & Crisp';

  @override
  String get voiceTitleCalmLow => 'Calm & Deep';

  @override
  String get voiceTitleWarmGentle => 'Warm & Gentle';

  @override
  String copyRoleName(String name) {
    return '$name Copy';
  }

  @override
  String newRoleName(int index) {
    return 'New Role $index';
  }

  @override
  String get customPassageTitle => 'Custom Excerpt';

  @override
  String get npuActiveTooltip => 'Engine accelerated by NPU';

  @override
  String get cpuActiveTooltip => 'Engine running on CPU';

  @override
  String get systemSettingsTooltip => 'Voice & system settings';

  @override
  String get modelInfoTooltip => 'Voice & model info';

  @override
  String get modelInfoTitle => 'Voice & Model Info';

  @override
  String get modelInfoActiveVoiceLabel => 'Active voice';

  @override
  String get modelInfoActiveModelLabel => 'Active model';

  @override
  String get modelInfoLocalModelFallback => 'Local model';

  @override
  String get modelInfoBackendLabel => 'Compute backend';

  @override
  String get modelInfoSingleVoiceNote =>
      'This model includes 1 built-in voice and does not support voice cloning. Switch to another model for multiple roles and cloning.';

  @override
  String get modelInfoSingleVoiceCloningUnavailableNote =>
      'This model includes 1 built-in voice. Role management is currently unavailable for this session; switch models or retry later.';

  @override
  String get modelInfoMusicNote =>
      'This model generates music offline and cannot be set as a system TTS engine.';

  @override
  String get modelInfoSwitchModelBtn => 'Switch Model';

  @override
  String get chooseRoleHint => 'Choose role';

  @override
  String get chooseVoiceHint => 'Choose voice';

  @override
  String get missingModelDefaultError => 'No built-in model (.qtts) found';

  @override
  String missingModelNotice(String msg) {
    return '$msg · Install a model build or place .qtts in models/';
  }

  @override
  String get modelSelectTitle => 'Select Model';

  @override
  String get modelSelectSubtitle =>
      'No model installed yet. Pick one to get started.';

  @override
  String get modelManageSubtitle => 'Switch or get on-device models.';

  @override
  String get modelInstalledSection => 'Installed';

  @override
  String get modelAvailableSection => 'Available';

  @override
  String get modelCapVoiceClone => 'Voice cloning';

  @override
  String get modelCapMusicGen => 'Music generation';

  @override
  String get modelComingSoon => 'Coming soon';

  @override
  String get modelInstalledTag => 'Installed';

  @override
  String get modelActiveTag => 'Active';

  @override
  String get modelPendingRestartTag => 'Applies on restart';

  @override
  String get modelGetAction => 'Get';

  @override
  String get modelSourceTitle => 'Source';

  @override
  String get modelSourceCn => 'CN Mirror';

  @override
  String get modelSourceIntl => 'Global';

  @override
  String get modelSourceLocal => 'Local File';

  @override
  String get modelSourceCnHint => 'ModelScope China · modelscope.cn';

  @override
  String get modelSourceIntlHint => 'Hugging Face · huggingface.co';

  @override
  String get modelSourceLocalHint =>
      'Pick a .bbpack or .qtts file (including Downloads), or batch import a folder';

  @override
  String get modelCtaCn => 'Download from CN Mirror';

  @override
  String get modelCtaIntl => 'Download from Global';

  @override
  String get modelCtaLocal => 'Choose Model File (.bbpack / .qtts)';

  @override
  String get modelImportFileBtn => 'Import Model File (.bbpack / .qtts)';

  @override
  String get modelImportFolderSecondaryBtn => 'Or batch import from folder';

  @override
  String get modelImportFolderBtn => 'Import Model from Folder';

  @override
  String get modelRecheckLink => 'Already installed? Recheck';

  @override
  String get modelRecheckingLabel => 'Checking…';

  @override
  String get modelStageDownload => 'Download';

  @override
  String get modelStageExtractVerify => 'Verify & Extract';

  @override
  String get modelStageInit => 'Load Engine';

  @override
  String get modelStageDownloadingStatus => 'Downloading package (1/3)';

  @override
  String get modelStageVerifyingStatus => 'Verifying integrity… (2/3)';

  @override
  String get modelStageExtractingStatus => 'Extracting & verifying (2/3)';

  @override
  String get modelStageInitializingStatus => 'Loading engine… (3/3)';

  @override
  String get modelStageCompletedStatus => 'Completed';

  @override
  String get modelStageInitFailedStatus => 'Engine load failed';

  @override
  String get modelStageFailedStatus => 'Download failed';

  @override
  String get modelStageCancelledStatus => 'Download cancelled';

  @override
  String get modelCancelDownloadBtn => 'Cancel';

  @override
  String get modelImportStageRead => 'Read Import';

  @override
  String get modelImportStageVerifyExtract => 'Verify & Extract';

  @override
  String get modelImportFailedStatus => 'Import failed';

  @override
  String get modelImportCancelledStatus => 'Import cancelled';

  @override
  String get modelCancelImportBtn => 'Cancel Import';

  @override
  String get modelImportingLabel => 'Importing…';

  @override
  String get modelImportCopyingLabel => 'Reading package…';

  @override
  String get modelImportVerifyingLabel => 'Verifying package…';

  @override
  String get modelImportInstallingLabel => 'Installing model…';

  @override
  String get modelImportInitializingLabel => 'Loading engine…';

  @override
  String modelImportSuccessSnack(int count) {
    return 'Imported $count model(s)';
  }

  @override
  String get modelImportEmptySnack =>
      'No valid .bbpack or .qtts model found in that folder';

  @override
  String get modelImportFailedSnack =>
      'Model import failed. Check the file and retry.';

  @override
  String get modelUpdateRequiredNotice =>
      'Update Bellbird app to use this model';

  @override
  String get modelVersionUnknownNotice =>
      'Unable to verify app version. Recheck or update Bellbird.';

  @override
  String get modelVersionRecheckBtn => 'Recheck app version';

  @override
  String get modelSourceUnpublishedNotice =>
      'Not published for this source yet. Switch source or import a local .bbpack.';

  @override
  String get modelDeleteTooltip => 'Delete model';

  @override
  String get modelDeleteConfirmTitle => 'Delete model?';

  @override
  String modelDeleteConfirmBody(String name) {
    return 'Remove \"$name\" from device storage to free space.';
  }

  @override
  String get modelDeleteActiveWarning =>
      'This model is currently active. Removal takes effect after switching models or restarting.';

  @override
  String get modelDeleteConfirmBtn => 'Delete';

  @override
  String get modelDeletedSnack => 'Model deleted';

  @override
  String get modelDeleteFailedSnack => 'Failed to delete model';

  @override
  String get modelIncompatibleUpdateRequired => 'App update required';

  @override
  String get modelIncompatibleArch => 'Chip incompatible';

  @override
  String get modelIncompatibleUntrustedSignature => 'Untrusted signature';

  @override
  String get modelIncompatibleGeneric => 'Incompatible';

  @override
  String get modelErrorArchIncompatible =>
      'This model does not match your device chip architecture.';

  @override
  String get modelErrorUntrustedSignature =>
      'Model package signature verification failed.';

  @override
  String get modelErrorInsufficientStorage =>
      'Not enough storage space to install this model.';

  @override
  String get modelErrorFileTooLarge =>
      'Model file exceeds the allowed size limit.';

  @override
  String get modelErrorSha256Mismatch =>
      'Model integrity check (SHA-256) failed. Please retry.';

  @override
  String get modelErrorConflictWithFile =>
      'A conflicting model file with the same name already exists.';

  @override
  String get modelDownloadSuccessSnack => 'Model downloaded';

  @override
  String get modelUpdateAction => 'Update';

  @override
  String get modelUpdateSuccessSnack => 'Model updated';

  @override
  String get modelDownloadFailedSnack =>
      'Download failed. Retry or switch source.';

  @override
  String get modelSavedNeedsRestartSnack =>
      'Model file saved; restart or check chip compatibility';

  @override
  String get modelSelectedRestartSnack =>
      'Selected as default model; restart app to switch';

  @override
  String get modelSelectedActiveSnack => 'Model switched';

  @override
  String get modelSelectFailedSnack =>
      'Could not select model. Check that the file exists.';

  @override
  String get modelGuideStillMissingSnack =>
      'No compatible model found yet. Check your installation.';

  @override
  String get chipUnknownFallbackName => 'this chipset';

  @override
  String get chipUnsupportedTitle => 'Chipset not yet supported';

  @override
  String chipUnsupportedV69NoW4a16(String chip) {
    return 'This chipset ($chip) lacks native W4A16 NPU instructions required for on-device speech models. Downloads are disabled to avoid wasting 1.6 GB of data and storage.';
  }

  @override
  String chipUnsupportedMediatekNpuClosed(String chip) {
    return 'The NPU on this chipset ($chip) is not open to third-party apps yet, so NPU acceleration cannot be enabled. We plan to support Dimensity flagships via a Vulkan GPU backend later.';
  }

  @override
  String chipUnsupportedGeneric(String chip) {
    return 'Bellbird currently supports only Qualcomm Snapdragon NPUs with native W4A16 acceleration, not $chip. Downloads are disabled to avoid wasting 1.6 GB of data and storage.';
  }

  @override
  String get chipDetectedLabel => 'Detected chip';

  @override
  String get chipSupportedRangeLabel => 'Supported range';

  @override
  String get chipSupportedRangeValue =>
      'Snapdragon 8 Elite Gen 6 (v85) · 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)';

  @override
  String get chipViewSupportedDevicesBtn => 'View supported devices & progress';

  @override
  String get chipRequestDeviceBtn => 'Request device support';

  @override
  String get chipDetectOnlyTitle => 'Chipset awaiting verification';

  @override
  String get chipUnknownTitle => 'Unrecognized chipset';

  @override
  String chipDetectOnlyBody(String chip) {
    return 'Detected $chip, pending real-device soc_id and NPU verification. Copy the brief hardware summary below, or run zero-permission Bellbird-Detect.apk to generate the full device report for GitHub.';
  }

  @override
  String get chipUnknownBody =>
      'Could not match this chipset to the supported list. Copy the brief hardware summary below, or run zero-permission Bellbird-Detect.apk to generate the full device report for GitHub.';

  @override
  String get chipSanitizedInfoLabel =>
      'Sanitized hardware info (no IMEI / device ID / serial)';

  @override
  String get chipCopyHardwareBtn => 'Copy sanitized hardware info';

  @override
  String get chipHardwareCopiedSnack => 'Sanitized hardware info copied';

  @override
  String get chipSubmitReportBtn => 'Submit device report on GitHub';

  @override
  String get chipDownloadDetectBtn => 'Download Bellbird-Detect.apk';

  @override
  String get chipLinkCopiedSnack => 'Couldn\'t open browser — link copied';

  @override
  String get chipManageUnsupportedV69NoW4a16 =>
      'This chipset lacks native W4A16 NPU instructions. Online model downloads are disabled.';

  @override
  String get chipManageUnsupportedMediatekNpuClosed =>
      'MediaTek NPU is not open to third-party apps yet. Online model downloads are disabled.';

  @override
  String get chipManageUnsupportedGeneric =>
      'This chipset is not yet supported for NPU acceleration. Online downloads are disabled.';

  @override
  String get chipManageNeedsAdaptationNotice =>
      'This chipset is awaiting verification. Online model downloads are disabled.';

  @override
  String get chipManageViewDevicesLink => 'Supported devices ›';

  @override
  String get chipManageCopyHardwareLink => 'Copy hardware info ›';

  @override
  String get settingsModelsTitle => 'Models';

  @override
  String get settingsModelsSubtitle =>
      'Switch, download, or import local models';

  @override
  String get settingsModelsUpdateAvailable => 'Update';

  @override
  String get settingsBenchmarkTitle => 'Benchmark';

  @override
  String get settingsBenchmarkSubtitle => 'Measure speed for the active model';

  @override
  String get benchmarkTitle => 'Benchmark';

  @override
  String get benchmarkIdleHeading => 'Measure this model on device';

  @override
  String get benchmarkRtfDefinition =>
      'RTF (Real-Time Factor): seconds to generate 1 second of speech. Lower is faster. Uses the 5-second self-check for the current model only.';

  @override
  String get benchmarkIdleMeta => 'Takes about 5 seconds · Runs locally';

  @override
  String get benchmarkStartBtn => 'Start Benchmark';

  @override
  String get benchmarkRunning => 'Testing…';

  @override
  String get benchmarkRerunBtn => 'Run Again';

  @override
  String get benchmarkCopyBtn => 'Copy Result';

  @override
  String get benchmarkCopiedSnack => 'Benchmark summary copied';

  @override
  String get benchmarkTierSmooth => 'Smooth';

  @override
  String get benchmarkTierMarginal => 'Marginal';

  @override
  String get benchmarkTierSlow => 'Too slow';

  @override
  String get benchmarkTierSmoothDesc => 'Faster than playback';

  @override
  String get benchmarkTierMarginalDesc => 'Close to real time';

  @override
  String get benchmarkTierSlowDesc => 'May stall during playback';

  @override
  String benchmarkResultExplain(String rtfText) {
    return 'Generates 1 second of speech in $rtfText seconds. Lower is faster.';
  }

  @override
  String get benchmarkTtfaLabel => 'First Audio (TTFA)';

  @override
  String get benchmarkBackendLabel => 'Acceleration Backend';

  @override
  String get benchmarkBackendNpu => 'NPU Enabled';

  @override
  String get benchmarkBackendCpu => 'CPU Only';

  @override
  String get benchmarkBackendUnknown => 'Unknown';

  @override
  String get benchmarkNoModelLabel => 'Current model';

  @override
  String get benchmarkNotTested => 'Not tested';

  @override
  String get benchmarkTriggerAction => 'Benchmark';

  @override
  String get benchmarkSwitchToModelBtn => 'Switch to this model to benchmark';

  @override
  String get benchmarkSwitchPickerTitle => 'Select model to benchmark';

  @override
  String get benchmarkInactiveHint =>
      'Currently running a different model. Switch to this model first to run a live benchmark.';

  @override
  String get benchmarkBusyError =>
      'A self-check or benchmark is already running.';

  @override
  String get benchmarkNotReadyError => 'No ready model to benchmark.';

  @override
  String get benchmarkCancelledError => 'Benchmark cancelled.';

  @override
  String get benchmarkFailedError => 'Benchmark failed. Please try again.';

  @override
  String get preparingVoice => 'Preparing voice';

  @override
  String get engineLoadingBadge => 'Loading';

  @override
  String get engineCalibrationBadge => 'Calibrating';

  @override
  String get bootSwitchModelAction => 'Switch model';

  @override
  String get engineStepVerify => 'Verify';

  @override
  String get engineStepLoad => 'Load';

  @override
  String get engineStepReady => 'Ready';

  @override
  String get engineStatusDiscovering => 'Scanning local models…';

  @override
  String get engineStatusVerifying => 'Verifying model…';

  @override
  String engineStatusVerifyingModel(String modelName) {
    return 'Verifying model… ($modelName)';
  }

  @override
  String get engineStatusLoadingEngine => 'Loading model engine…';

  @override
  String engineStatusLoadingEngineModel(String modelName) {
    return 'Loading model engine… ($modelName)';
  }

  @override
  String get engineStatusCompilingNpu =>
      'Compiling accelerator graphs for your chip (first run only, may take ~30–60s)…';

  @override
  String engineStatusCompilingNpuModel(String modelName) {
    return 'Compiling accelerator graphs for your chip (first run only, may take ~30–60s)… ($modelName)';
  }

  @override
  String get engineStatusReady => 'Engine ready';

  @override
  String get queuedPlaybackHint => 'Will start playing once engine is ready…';

  @override
  String get playbackFailed => 'Playback failed';

  @override
  String get diagnostics => 'Diagnostics';

  @override
  String get diagnosticsHint => 'Review before sharing';

  @override
  String get localOnly => 'Generated on this device';

  @override
  String get diagnosticsPrivacy =>
      'Stats only. No text, audio, voice names or device IDs. No uploads.';

  @override
  String get diagnosticsClipboard =>
      'Copy uses your clipboard. GitHub opens a blank issue. You choose what to paste.';

  @override
  String get runSelfCheck => 'Run 5s Self-Check';

  @override
  String get selfCheckRunning => 'Running…';

  @override
  String get selfCheckSummaryHealthy => 'Self-check passed';

  @override
  String get selfCheckSummarySubgraphAnomaly => 'Model computation anomaly';

  @override
  String get selfCheckSummaryAnchorIssue => 'Voice anchor issue';

  @override
  String get selfCheckSummaryStreamBoundaryArtifact =>
      'Audio jump at a block boundary';

  @override
  String get selfCheckSummaryPcmAnomaly => 'Audio output anomaly';

  @override
  String get selfCheckSummarySlowOrFallback => 'Slow synthesis or fallback';

  @override
  String get selfCheckSummaryEngineNotReady => 'Engine unavailable';

  @override
  String get selfCheckHint =>
      'Fixed public text and built-in voice. Only the test clip can be saved.';

  @override
  String get selfCheckFailed => 'Check incomplete. Try again later.';

  @override
  String get exportSelfCheck => 'Save test WAV';

  @override
  String get selfCheckSaved => 'Test WAV saved';

  @override
  String get selfCheckSaveFailed => 'Could not save test WAV';

  @override
  String get exportReport => 'Save report .txt';

  @override
  String get reportSaved => 'Report saved';

  @override
  String get reportSaveFailed => 'Could not save report';

  @override
  String get copyReport => 'Copy report';

  @override
  String get openIssue => 'Open GitHub Issues';

  @override
  String get reportCopied => 'Report copied';

  @override
  String get reportFailed => 'Report unavailable';

  @override
  String get copyFailed => 'Could not copy the report';

  @override
  String get issueFailed => 'Could not open GitHub';

  @override
  String get voicesUnavailable => 'Could not load voices.';

  @override
  String get retry => 'Retry';

  @override
  String get systemTtsEnabledShort => 'Enabled';

  @override
  String get systemTtsEnabledSemantics =>
      'Bellbird is set as system TTS engine';

  @override
  String get setupPromptEnable => 'Set as system TTS';

  @override
  String get setupPromptResume => 'Finish TTS setup';

  @override
  String get setupPromptUnknown => 'Not verified · Recheck';

  @override
  String get editAuditionTextTooltip => 'Edit audition text';

  @override
  String get cancelPreviewLabel => 'Cancel preview';

  @override
  String get pausePreviewLabel => 'Pause preview';

  @override
  String get startPreviewLabel => 'Play preview';

  @override
  String get prevRoleLabel => 'Previous role';

  @override
  String get prevVoiceLabel => 'Previous voice';

  @override
  String get nextRoleLabel => 'Next role';

  @override
  String get nextVoiceLabel => 'Next voice';

  @override
  String get switchRoleTooltip => 'Switch role';

  @override
  String get switchVoiceTooltip => 'Switch voice';

  @override
  String get switchVoiceFailedSnack => 'Couldn\'t switch voice. Please retry.';

  @override
  String get updateRoleFailedSnack => 'Couldn\'t update role. Please retry.';

  @override
  String get voiceSettingsTitle => 'Voice Settings';

  @override
  String get settingsEngineSectionTitle => 'Engine & Compute';

  @override
  String get settingsSystemReadingSectionTitle => 'System Reading';

  @override
  String get settingsGeneralSectionTitle => 'General & Support';

  @override
  String get openAppInfoFallbackSnack =>
      'Couldn\'t open settings. Find Bellbird in system App Info.';

  @override
  String get systemTtsEngineTitle => 'System TTS Engine';

  @override
  String get systemTtsSelectAction => 'Select';

  @override
  String get systemTtsRecheckAction => 'Recheck';

  @override
  String get systemTtsSubtitleEnabled => 'Currently using Bellbird';

  @override
  String get systemTtsSubtitleDisabled =>
      'Select Bellbird to read in reader apps';

  @override
  String get systemTtsSubtitleUnknown =>
      'Unable to verify the active system TTS engine';

  @override
  String get viewSetupSteps => 'View setup steps';

  @override
  String get lockScreenSectionTitle => 'Playback stops when screen locks?';

  @override
  String get batterySettingsTitle => 'Battery settings';

  @override
  String get batterySettingsSubtitle => 'Unrestrict background battery usage';

  @override
  String get autoStartTitle => 'Background autostart';

  @override
  String get autoStartSubtitle => 'Allow reader apps to wake Bellbird';

  @override
  String get languageSectionTitle => 'Language';

  @override
  String get languageSystemLabel => 'System';

  @override
  String get guideTitleFailed => 'Couldn\'t open settings';

  @override
  String get guideTitleManual => 'Find TTS settings manually';

  @override
  String get guideTitleDefault => 'Use Bellbird for system TTS';

  @override
  String get guideSubtitleFailed =>
      'Follow the steps below manually, or try again.';

  @override
  String get guideSubtitleManual =>
      'Couldn\'t open TTS settings directly. Search in Settings.';

  @override
  String get guideSubtitleDefault =>
      'Apps using system TTS will read with the selected voice.';

  @override
  String get guideStepSearchTitle => 'Search \"Text-to-speech\"';

  @override
  String get guideStepSearchDesc => 'Open system Settings and search for it';

  @override
  String get guideStepPreferredTitle => 'Tap \"Preferred engine\"';

  @override
  String get guideStepPreferredDesc =>
      'In your phone\'s Text-to-speech settings';

  @override
  String get guideStepSelectTitle => 'Select Bellbird';

  @override
  String get guideStepSelectDesc => 'Confirm the prompt, then return here';

  @override
  String get guideStepReaderTitle => 'Return to your reader app';

  @override
  String get guideStepReaderDesc =>
      'Choose system TTS in its read-aloud settings';

  @override
  String get guideActionManual => 'Open System Settings';

  @override
  String get guideActionDefault => 'Open TTS Settings';

  @override
  String get excerptSheetTitle => 'Audition Text';

  @override
  String get excerptInputHint => 'Type or paste text';

  @override
  String get excerptPreviewAction => 'Preview';

  @override
  String get curatedPassagesTitle => 'Curated Passages';

  @override
  String get selectVoiceTitle => 'Select Voice';

  @override
  String get selectRoleTitle => 'Select Role';

  @override
  String get createRoleAction => 'New';

  @override
  String get myRolesSection => 'My Roles';

  @override
  String get builtinStylesSection => 'Built-in Styles';

  @override
  String manageRoleTooltip(String title) {
    return 'Manage $title';
  }

  @override
  String get voiceRowPauseHint => 'Pause';

  @override
  String get voiceRowPlayHint => 'Play';

  @override
  String get voiceRowSwitchAndPlayHint => 'Select and play';

  @override
  String get roleLockedTimbre => 'Locked custom timbre';

  @override
  String get roleLinkedReference => 'Reference voice linked';

  @override
  String get roleOriginalVoice => 'Original voice';

  @override
  String get roleActionEdit => 'Edit role';

  @override
  String get roleActionDuplicate => 'Duplicate role';

  @override
  String get roleActionDelete => 'Delete role';

  @override
  String deleteRoleConfirmTitle(String title) {
    return 'Delete \"$title\"?';
  }

  @override
  String get deleteAction => 'Delete';

  @override
  String get cancelAction => 'Cancel';

  @override
  String get backTooltip => 'Back';

  @override
  String get editRoleTitle => 'Edit Role';

  @override
  String get newRoleTitle => 'New Role';

  @override
  String get savingSemantics => 'Saving';

  @override
  String get saveAction => 'Save';

  @override
  String get roleNameHint => 'Name';

  @override
  String get rolePromptDesignHint => 'Describe voice, mood, or pace';

  @override
  String get rolePromptCloneHint => 'Add tone or pace (optional)';

  @override
  String get roleGuideDesignFormula => 'Voice · mood · pace';

  @override
  String get roleGuideCloneFormula => 'Voice locked · tap to adjust tone';

  @override
  String get roleValidationInvalidPrompt =>
      'Describe the speaking style in words';

  @override
  String roleValidationNameTooLong(int max) {
    return 'Name can be at most $max characters';
  }

  @override
  String roleValidationPromptTooLong(int max) {
    return 'Style prompt can be at most $max characters';
  }

  @override
  String get roleValidationDuplicateName => 'This name is already in use';

  @override
  String roleValidationMaxRoles(int max) {
    return 'Limit of $max roles reached. Delete one first.';
  }

  @override
  String get discardChangesTitle => 'Discard changes?';

  @override
  String get discardChangesDetail => 'Unsaved changes will be lost.';

  @override
  String get discardAction => 'Discard';

  @override
  String get saveRoleFailedError =>
      'Couldn\'t save. Your edits are kept — please retry.';

  @override
  String get editLineTitle => 'Edit Line';

  @override
  String get editLineHint => 'Enter a line to preview';

  @override
  String get doneAction => 'Done';

  @override
  String get referenceAudioTitle => 'Reference Audio';

  @override
  String get retrimAction => 'Trim again';

  @override
  String get replaceFileAction => 'Choose another file';

  @override
  String get importAnchorAction => 'Import WAV anchor';

  @override
  String get importAnchorFailedError =>
      'Invalid WAV anchor (requires mono 16-bit WAV ≤10 s).';

  @override
  String get roleActionExportAnchor => 'Export WAV anchor';

  @override
  String get exportAnchorSuccessSnack => 'WAV voice anchor exported.';

  @override
  String get exportAnchorFailedSnack => 'Failed to export WAV anchor.';

  @override
  String get recordVoiceAction => 'Record voice';

  @override
  String get rerecordVoiceAction => 'Record again';

  @override
  String get recordingInProgressLabel => 'Recording';

  @override
  String get recordingHintLine =>
      'Read for 3–10 s: “The evening breeze feels calm and clear.”';

  @override
  String get recordingConsentNote => 'Offline · Own or authorized voice only';

  @override
  String get recordingMinDurationHint => 'Keep speaking…';

  @override
  String get recordingFinishAndCloneAction => 'Done & clone';

  @override
  String get recordingCloningLabel => 'Cloning your voice…';

  @override
  String get recordingDefaultClipName => 'Local recording';

  @override
  String get recordingPermissionDeniedError =>
      'Microphone permission is required to record your voice.';

  @override
  String get openSettingsAction => 'Open Settings';

  @override
  String get recordingNoSpeechError =>
      'Recording is too short or quiet. Move closer and try again.';

  @override
  String get recordingFailedError =>
      'Could not record audio. Check microphone access and try again.';

  @override
  String get importLoadingLabel => 'Loading…';

  @override
  String get importAudioVideoLabel => 'Import video or audio';

  @override
  String get replaceReferenceLabel => 'Replace reference audio';

  @override
  String get savedVoiceLabel => 'Saved voice';

  @override
  String clipDurationLabel(String seconds) {
    return '  ${seconds}s';
  }

  @override
  String get removeReferenceTooltip => 'Remove reference audio';

  @override
  String get removeReferenceTitle => 'Remove reference audio?';

  @override
  String get removeReferenceDetail =>
      'Keep name & style and switch to the built-in voice.';

  @override
  String get removeAction => 'Remove';

  @override
  String get importNoSpeechError => 'Choose a longer, clearer speech clip';

  @override
  String get importReadFailedError =>
      'Couldn\'t read audio. Pick an audio or video file with speech.';

  @override
  String get rolePreviewFailedHint => 'Playback failed — tap waveform to retry';

  @override
  String get cancelGenerationLabel => 'Cancel generation';

  @override
  String get pausePlaybackLabel => 'Pause playback';

  @override
  String get playThisLineLabel => 'Play this line';

  @override
  String get cloningVoiceTitle => 'Cloning Voice';

  @override
  String get trimVoiceTitle => 'Trim Voice';

  @override
  String get cancelProcessingAction => 'Cancel';

  @override
  String get trimHeading => 'Select a clear speech clip';

  @override
  String get trimSubheading =>
      'Select one clear speaker. Up to 4.8 s of the clip is used as reference.';

  @override
  String get trimStartLabel => 'Start';

  @override
  String get trimEndLabel => 'End';

  @override
  String get trimEarlierTooltip => 'Earlier 0.1s';

  @override
  String get trimLaterTooltip => 'Later 0.1s';

  @override
  String get trimPrevSegmentTooltip => 'Previous segment';

  @override
  String get trimNextSegmentTooltip => 'Next segment';

  @override
  String trimSelectedDuration(String seconds) {
    return 'Selected ${seconds}s';
  }

  @override
  String get stopOriginalTooltip => 'Stop original';

  @override
  String get playOriginalTooltip => 'Play original';

  @override
  String get voiceConsentLabel =>
      'This is my voice, or I have permission to use it';

  @override
  String get useThisClipAction => 'Use this clip';

  @override
  String get trimPlayError => 'Playback failed. Please select another clip.';

  @override
  String get trimSeekError =>
      'Couldn\'t load this segment. Try another position.';

  @override
  String get trimEnrollError =>
      'Couldn\'t extract voice. Try a clearer solo speech clip.';

  @override
  String engineStatusCheckFailed(String error) {
    return 'Engine status check failed: $error';
  }

  @override
  String get radioPresetLofiPiano => 'Late-Night Piano · Lo-Fi';

  @override
  String get radioPresetRainyJazz => 'Rainy Night Jazz · Jazz';

  @override
  String get radioPresetMorningFolk => 'Morning Guitar · Folk';

  @override
  String get radioPresetFocusAmbient => 'Deep Focus · Ambient';

  @override
  String get radioPresetCityPop => 'Sunset Synth · City Pop';

  @override
  String get radioPresetTeaChamber => 'Tea Room Strings · Chamber';

  @override
  String get radioPresetIndieVocal => 'Twilight Hum · Vocal';

  @override
  String get radioPresetDefault => 'Infinity FM';

  @override
  String get radioChooseChannelHint => 'Choose radio channel or favorites';

  @override
  String get radioStageArrange => 'Arrange';

  @override
  String get radioStageRender => 'Render';

  @override
  String get radioStageDecode => 'Decode';

  @override
  String get radioStatusIdle => 'Tap play to start endless radio';

  @override
  String get radioStatusPaused => 'Paused · tap to resume';

  @override
  String get radioStatusPlayingPreparing => 'Radio playing';

  @override
  String get radioStatusPlayingFavorite => 'Playing saved WAV clip';

  @override
  String get radioStatusLockedPlaying => 'Playing pinned song';

  @override
  String get radioStatusLockedCompleted => 'This take finished';

  @override
  String get radioStatusSavedClip => 'Saved to local WAV';

  @override
  String get radioStatusSaveFailed => 'No audio buffered to save yet';

  @override
  String get radioStatusError => 'Generation paused · tap play to retry';

  @override
  String get radioTuneTooltip => 'Tune frequency';

  @override
  String get radioSkipTooltip => 'Next segment';

  @override
  String get radioPlayTooltip => 'Play radio';

  @override
  String get radioPauseTooltip => 'Pause radio';

  @override
  String get radioStopGeneratingTooltip => 'Cancel generation';

  @override
  String get radioFavoriteTooltip => 'Save last 30s as WAV';

  @override
  String get radioLibraryTooltip => 'Stations & favorites';

  @override
  String get radioTunePromptLabel => 'Sound prompt';

  @override
  String get radioTunePromptHint => 'Leave blank to use channel curation';

  @override
  String get radioTuneBpmLabel => 'Tempo (BPM)';

  @override
  String get radioComposerTitle => 'Composer';

  @override
  String get radioComposerGenerate => 'Apply & Play';

  @override
  String get radioComposerPlaybackSection => 'Quality';

  @override
  String get radioStationCreateShort => 'New';

  @override
  String get radioBpmShortLabel => 'Tempo';

  @override
  String get radioBpmResetShort => 'Reset';

  @override
  String get radioFmFrequencyLabel => 'Frequency';

  @override
  String get radioBpmAutoTag => 'Auto';

  @override
  String get radioBpmResetDefault => 'Reset default';

  @override
  String get radioQualityI => 'I Fast';

  @override
  String get radioQualityII => 'II Balanced';

  @override
  String get radioQualityIII => 'III Studio';

  @override
  String get radioWriteLyricsEntry => 'Write lyrics';

  @override
  String get radioStationCreateTitle => 'New Station';

  @override
  String get radioStationEditTitle => 'Edit Station';

  @override
  String get radioStationCommitAction => 'Save';

  @override
  String get radioStationSaveAction => 'Save';

  @override
  String get radioStationPickFreeFreq => 'Open frequency';

  @override
  String get radioStationPickFreeFreqHint =>
      'Slide to pick a free slot · Occupied dots skipped';

  @override
  String get radioStationNameLabel => 'Station name';

  @override
  String get radioStationPaletteLabel => 'Palette';

  @override
  String get radioStationDescAndBpmLabel => 'Sound prompt & tempo';

  @override
  String get radioStationRestoreDefault => 'Restore default';

  @override
  String get radioStationDelete => 'Delete station';

  @override
  String get radioStationCreateFooterHint =>
      'Custom stations appear as ◉ on the FM dial. Long-press to edit or delete.';

  @override
  String get radioPaletteDustyRose => 'Dusty Rose';

  @override
  String get radioPaletteSlateMist => 'Slate Mist';

  @override
  String get radioPaletteSageAsh => 'Sage Ash';

  @override
  String get radioPaletteOatKhaki => 'Oat Khaki';

  @override
  String get radioPaletteLilacSmoke => 'Lilac Smoke';

  @override
  String get radioPaletteTerracotta => 'Terracotta';

  @override
  String get radioPaletteCeladonPorcelain => 'Celadon Porcelain';

  @override
  String get radioPaletteIndigoInk => 'Indigo Ink';

  @override
  String get radioStationeryTitleHint => 'Title this lyric';

  @override
  String get radioStationeryPlaceholder =>
      'Leave blank lines naturally · Tap margin line to tag structure';

  @override
  String get radioSectionIntro => 'Intro';

  @override
  String get radioSectionVerse => 'Verse';

  @override
  String get radioSectionPreChorus => 'Pre-chorus';

  @override
  String get radioSectionChorus => 'Chorus';

  @override
  String get radioSectionBridge => 'Bridge';

  @override
  String get radioSectionOutro => 'Outro';

  @override
  String get radioSectionInterlude => 'Interlude';

  @override
  String get radioRemoveBlock => 'Remove section';

  @override
  String get radioLibraryArchiveTitle => 'Archive';

  @override
  String get radioTabSongs => 'Songs';

  @override
  String get radioTabLyrics => 'Lyrics';

  @override
  String get radioSongsEmptyTitle => 'No saved songs yet';

  @override
  String get radioSongsEmptyHint =>
      'Tap the heart while listening to save local 48 kHz WAV audio.';

  @override
  String get radioLyricsEmptyTitle => 'No lyric drafts yet';

  @override
  String get radioLyricsEmptyHint =>
      'Open Write lyrics in Composer or tap + above.';

  @override
  String radioLyricSongCount(int count) {
    return '$count songs';
  }

  @override
  String get radioLyricNoSongsYet => 'Unrecorded';

  @override
  String get radioLyricBuiltinHint => 'Starter draft · Tap to sing';

  @override
  String radioLyricOriginTag(String title) {
    return '“$title”';
  }

  @override
  String get radioBackToInstrumental => 'Back to instrumental (keep drafts)';

  @override
  String get radioShowAllSongs => 'Show all';

  @override
  String get radioPlayingTag => 'Playing';

  @override
  String get radioStudioSaveFailed => 'Could not save; previous state restored';

  @override
  String get radioThermalSevereHint =>
      'Device warm · pacing next segment gently';

  @override
  String get radioThermalCriticalHint =>
      'Device hot · prebuffer paused to cool down';

  @override
  String get radioDeleteFavoriteTooltip => 'Delete saved clip';

  @override
  String get radioFavoritePlayFailed => 'Could not play saved clip';

  @override
  String get benchmarkMusicIdleHeading => 'Measure music flow on device';

  @override
  String get benchmarkMusicRtfDefinition =>
      'Music RTF: seconds to generate 1 second of 48 kHz stereo audio. With 30% double-buffering, ≤ 0.70 enables seamless endless radio playback on this device.';

  @override
  String get benchmarkMusicIdleMeta =>
      'Runs a public 10s instrumental preset · Offline';

  @override
  String get benchmarkMusicTierSmoothDesc => 'Seamless endless radio';

  @override
  String get benchmarkMusicTierMarginalDesc => 'Real-time capable';

  @override
  String get benchmarkMusicTierSlowDesc => 'Offline generation';

  @override
  String get deleteRoleConfirmDetailActive =>
      'Will switch back to \"Natural\". This cannot be undone.';

  @override
  String get deleteRoleConfirmDetail => 'This cannot be undone.';

  @override
  String get roleDesignExample1 => 'Young female, bright, playful';

  @override
  String get roleDesignExample2 => 'Mature male, deep, calm pace';

  @override
  String get roleDesignExample3 => 'Crisp female, brisk, clear';

  @override
  String get roleDesignExample4 => 'Young man, soft with gentle pauses';

  @override
  String get roleDesignExample5 => 'Deep female voice, slow and mysterious';

  @override
  String get roleDesignExample6 => 'Older storyteller, slightly raspy';

  @override
  String get roleDesignExample7 => 'Bright male voice, playful rhythm';

  @override
  String get roleDesignExample8 => 'Warm female late-night radio host';

  @override
  String get roleDesignExample9 => 'Cool female voice, measured diction';

  @override
  String get roleCloneExample1 => 'Fast pace, crisp and tight';

  @override
  String get roleCloneExample2 => 'Slightly brisk, bright tone';

  @override
  String get roleCloneExample3 => 'Warm, gentle, unhurried';

  @override
  String benchmarkMusicResultExplainSmooth(String rtfText) {
    return 'Generates 1 second of stereo music in $rtfText seconds. Ready for seamless endless radio with 30% prebuffering.';
  }

  @override
  String benchmarkMusicResultExplainMarginal(String rtfText) {
    return 'Generates 1 second of stereo music in $rtfText seconds. Real-time capable; brief waits may occur between segments.';
  }

  @override
  String benchmarkMusicResultExplainSlow(String rtfText) {
    return 'Generates 1 second of stereo music in $rtfText seconds. Best suited for offline generation with prebuffer pauses.';
  }

  @override
  String get crashLoopRecoveryTitle =>
      'Initialization stopped unexpectedly last time. Auto-loading is paused.';

  @override
  String get crashLoopCopyReport => 'Open diagnostics';

  @override
  String get crashLoopRetryInit => 'Retry loading';

  @override
  String get radioPrevTooltip => 'Previous';

  @override
  String get radioResumeLastHint => 'Last heard · Tap to resume instantly';

  @override
  String radioResumeCacheSubhint(int count) {
    return 'Cached $count recent · Drag dot matrix to seek';
  }

  @override
  String radioRecentCacheEntry(int count) {
    return 'Recent cache ($count · tap to favorite)';
  }

  @override
  String get radioPromoteFavoriteTooltip => 'Save to favorites';

  @override
  String radioUpNextPreparingPct(int pct) {
    return 'Arranging next · $pct%';
  }

  @override
  String radioUpNextPreparingStage(String stage) {
    return 'Arranging next · $stage';
  }

  @override
  String get radioUpNextReadyTap => 'Next track ready · Tap to play ›';

  @override
  String get radioSharePosterTooltip => 'Share radio poster';

  @override
  String get radioImportPosterTooltip => 'Import radio poster';

  @override
  String get radioShareTrackTitle => 'Send a Portable Radio';

  @override
  String get radioShareStationTitle => 'Share Custom Radio';

  @override
  String get radioShareActionPoster => 'Share poster';

  @override
  String get radioShareActionSaveGallery => 'Save to gallery';

  @override
  String get radioShareActionWav => 'Share .wav';

  @override
  String get radioShareDecoderHint =>
      'Recipients can open this image in Bellbird to replay the exact recipe offline on NPU.';

  @override
  String get radioShareOverCapacityTitle =>
      'Lyrics exceed the perforated grille capacity';

  @override
  String radioShareOverCapacityDetail(int requiredBytes, int maxBytes) {
    return 'Compressed payload needs $requiredBytes B (limit $maxBytes B at T2 88×40). No dots are shrunk and nothing is silently truncated.';
  }

  @override
  String get radioShareFieldTooLongTitle => 'Field exceeds character limit';

  @override
  String radioShareFieldTooLongDetail(
    String fieldName,
    int actualChars,
    int maxChars,
  ) {
    return '$fieldName has $actualChars characters (limit $maxChars). Shorten it and try again — nothing is silently truncated.';
  }

  @override
  String get radioShareFieldTitle => 'Title';

  @override
  String get radioShareFieldStationName => 'Station name';

  @override
  String get radioShareFieldCaption => 'Description';

  @override
  String get radioShareFieldLyrics => 'Lyrics';

  @override
  String get radioShareWithoutLyricsAction =>
      'Share station recipe without lyrics';

  @override
  String get radioShareRestoreLyricsAction => 'Include lyrics';

  @override
  String get radioShareSavedGallerySnack =>
      'Radio poster saved to Pictures/Bellbird';

  @override
  String get radioShareSavedFallbackSnack =>
      'Opened share sheet to save poster';

  @override
  String get radioShareFailedSnack => 'Could not export radio poster';

  @override
  String get radioShareWavFailedSnack => 'Could not share .wav clip';

  @override
  String get radioImportFailedSnack =>
      'No valid Bellbird radio grille found in that image';

  @override
  String get radioImportQueueBusySnack =>
      'Import queue is busy — please try again in a moment';

  @override
  String get radioImportConfirmTitle => 'Punch Recipe Decoded';

  @override
  String radioImportFreqAvailable(String freq) {
    return 'FM $freq · Ready to save';
  }

  @override
  String radioImportFreqRelocated(String origFreq, String nextFreq) {
    return 'FM $origFreq busy · Auto-placed at FM $nextFreq';
  }

  @override
  String get radioImportPlayNowAction => 'Import & regenerate on NPU';

  @override
  String get radioImportSaveOnlyAction => 'Save station & lyrics only';

  @override
  String get radioImportSavedSnack =>
      'Imported into your radio dial and lyric notebook';

  @override
  String get radioImportStationSavedLyricsFailedSnack =>
      'Station imported, but lyrics could not be saved (notebook full or write failed)';

  @override
  String get radioImportLyricsLabel => 'Lyrics';

  @override
  String get radioImportNoLyricsHint => 'Instrumental station recipe';

  @override
  String radioImportTierBadge(int tier, int cols, int rows) {
    return 'T$tier · $cols×$rows · RS-ECC';
  }

  @override
  String get radioPosterScanCaption => 'OFFLINE NPU · SCAN TO REPLAY';

  @override
  String get radioPosterScanStationCaption => 'PUNCH MATRIX · RS-ECC';

  @override
  String get radioPosterOnAirBadge => 'ON AIR';

  @override
  String get settingsImportPosterTitle => 'Import Radio Poster';

  @override
  String get settingsImportPosterSubtitle => 'Decode recipe from photo library';

  @override
  String get radioWriteSongTitle => 'Write a song';

  @override
  String get radioStartSingingAction => 'Start singing';

  @override
  String get radioGuideVerseHint => 'Set the scene and mood…';

  @override
  String get radioGuideChorusHint => 'The hook you want sung…';

  @override
  String get radioAddIntroAction => '+ Intro';

  @override
  String get radioAddVerseAction => '+ Verse';

  @override
  String get radioAddPreChorusAction => '+ Pre-chorus';

  @override
  String get radioAddChorusAction => '+ Chorus';

  @override
  String get radioAddBridgeAction => '+ Bridge';

  @override
  String get radioAddInterludeAction => '+ Interlude';

  @override
  String get radioAddOutroAction => '+ Outro';

  @override
  String get radioOnboardingPickTitle => 'Pick a station first';

  @override
  String get radioOnboardingSelectedTag => 'Selected';

  @override
  String get radioOnboardingLoadStation => 'Load station';

  @override
  String get radioThermalCooldownBlocked => 'Device warm · Cooling down';

  @override
  String get radioThermalSwitchCached => 'Switch to cached station';

  @override
  String radioLyricEstimateDuration(String duration) {
    return '~$duration';
  }

  @override
  String radioLyricEstimateOverCapacity(String duration) {
    return '~$duration · lyrics too long';
  }

  @override
  String radioLyricEstimateOverCombinedBudget(String duration) {
    return '~$duration · prompt + lyrics too long';
  }

  @override
  String get radioPromptBudgetOverWarning =>
      'Sound description is long and may be trimmed';

  @override
  String get radioCombinedTextBudgetWarning =>
      'Description and lyrics exceed the combined limit and may be trimmed';

  @override
  String radioLyricLiveAudioPlayingHint(String station) {
    return '$station playing · keep writing';
  }

  @override
  String get radioPinLyricResingTooltip => 'Pin lyric to re-sing';

  @override
  String get radioLockLyricTooltip => 'Lock this song';

  @override
  String get radioUnlockLyricTooltip => 'Unlock to radio';

  @override
  String get radioLyricDraftTag => 'Draft';

  @override
  String get radioLyricCloseDialogTitle => 'Save as draft?';

  @override
  String get radioLyricCloseDialogHint =>
      'Drafts stay private in your notebook and won\'t play on radio';

  @override
  String get radioLyricSaveAsDraft => 'Save as Draft';

  @override
  String get radioLyricDiscardAction => 'Delete';

  @override
  String get closeTooltip => 'Close';

  @override
  String get radioDeleteLyricTooltip => 'Delete lyrics';

  @override
  String get radioWaveformSemantics => 'Audio waveform';

  @override
  String get readingLanguageSheetTitle => 'Reading Language';

  @override
  String get readingLanguageTooltip => 'Switch reading language';

  @override
  String readingLanguageFallbackNotice(
    String unsupportedLang,
    String fallbackLang,
  ) {
    return 'Current model doesn\'t support $unsupportedLang. Switched to $fallbackLang.';
  }

  @override
  String get modelInfoLanguagesLabel => 'Languages';

  @override
  String modelLanguageCount(int count) {
    return '$count languages';
  }

  @override
  String readingLanguageCountSummary(int count) {
    return 'Current model supports $count languages';
  }

  @override
  String unlistedLanguageCustomHint(String language) {
    return 'No built-in sample for $language yet. Enter custom text to preview.';
  }

  @override
  String get unlistedLanguageCustomAction => 'Enter text';

  @override
  String get radioMyFavoritesTitle => 'My Favorites';

  @override
  String get radioStationPlaylistSection => 'Station playlist';

  @override
  String get radioNowPlayingBadge => 'Now playing';

  @override
  String get radioPlaylistPausedBadge => 'Paused';

  @override
  String get radioPlaylistLiveTag => 'Just now';

  @override
  String get radioPlaylistCacheNote =>
      'Unsaved tracks auto-cache up to the latest 24';

  @override
  String get radioPlaylistEmptyHint => 'No tracks played on this station yet';

  @override
  String get radioPlaylistBackTooltip => 'Back to playlist';

  @override
  String get radioUnfavoriteTrackTooltip => 'Remove favorite';

  @override
  String radioPlaylistTrackCount(int count) {
    return '$count tracks';
  }
}
