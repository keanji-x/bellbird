import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart';
import 'package:material_ui/material_ui.dart' show GlobalMaterialLocalizations;
import 'package:intl/intl.dart' as intl;

import 'app_localizations_en.dart';
import 'app_localizations_es.dart';
import 'app_localizations_th.dart';
import 'app_localizations_zh.dart';

// ignore_for_file: type=lint

/// Callers can lookup localized strings with an instance of AppLocalizations
/// returned by `AppLocalizations.of(context)`.
///
/// Applications need to include `AppLocalizations.delegate()` in their app's
/// `localizationDelegates` list, and the locales they support in the app's
/// `supportedLocales` list. For example:
///
/// ```dart
/// import 'l10n/app_localizations.dart';
///
/// return MaterialApp(
///   localizationsDelegates: AppLocalizations.localizationsDelegates,
///   supportedLocales: AppLocalizations.supportedLocales,
///   home: MyApplicationHome(),
/// );
/// ```
///
/// ## Update pubspec.yaml
///
/// Please make sure to update your pubspec.yaml to include the following
/// packages:
///
/// ```yaml
/// dependencies:
///   # Internationalization support.
///   flutter_localizations:
///     sdk: flutter
///   intl: any # Use the pinned version from flutter_localizations
///
///   # Rest of dependencies
/// ```
///
/// ## iOS Applications
///
/// iOS applications define key application metadata, including supported
/// locales, in an Info.plist file that is built into the application bundle.
/// To configure the locales supported by your app, you’ll need to edit this
/// file.
///
/// First, open your project’s ios/Runner.xcworkspace Xcode workspace file.
/// Then, in the Project Navigator, open the Info.plist file under the Runner
/// project’s Runner folder.
///
/// Next, select the Information Property List item, select Add Item from the
/// Editor menu, then select Localizations from the pop-up menu.
///
/// Select and expand the newly-created Localizations item then, for each
/// locale your application supports, add a new item and select the locale
/// you wish to add from the pop-up menu in the Value field. This list should
/// be consistent with the languages listed in the AppLocalizations.supportedLocales
/// property.
abstract class AppLocalizations {
  AppLocalizations(String locale)
    : localeName = intl.Intl.canonicalizedLocale(locale.toString());

  final String localeName;

  static AppLocalizations of(BuildContext context) {
    return Localizations.of<AppLocalizations>(context, AppLocalizations)!;
  }

  static const LocalizationsDelegate<AppLocalizations> delegate =
      _AppLocalizationsDelegate();

  /// A list of this localizations delegate along with the default localizations
  /// delegates.
  ///
  /// Returns a list of localizations delegates containing this delegate along with
  /// GlobalMaterialLocalizations.delegates.
  ///
  /// Additional delegates can be added by appending to this list in
  /// MaterialApp. This list does not have to be used at all if a custom list
  /// of delegates is preferred or required.
  static const List<LocalizationsDelegate<dynamic>> localizationsDelegates =
      <LocalizationsDelegate<dynamic>>[
        delegate,
        ...GlobalMaterialLocalizations.delegates,
      ];

  /// A list of this localizations delegate's supported locales.
  static const List<Locale> supportedLocales = <Locale>[
    Locale('en'),
    Locale('es'),
    Locale('th'),
    Locale('zh'),
  ];

  /// No description provided for @voiceTitleNatural.
  ///
  /// In en, this message translates to:
  /// **'Natural'**
  String get voiceTitleNatural;

  /// No description provided for @voiceTitleBrisk.
  ///
  /// In en, this message translates to:
  /// **'Brisk'**
  String get voiceTitleBrisk;

  /// No description provided for @voiceTitleFastCrisp.
  ///
  /// In en, this message translates to:
  /// **'Fast & Crisp'**
  String get voiceTitleFastCrisp;

  /// No description provided for @voiceTitleCalmLow.
  ///
  /// In en, this message translates to:
  /// **'Calm & Deep'**
  String get voiceTitleCalmLow;

  /// No description provided for @voiceTitleWarmGentle.
  ///
  /// In en, this message translates to:
  /// **'Warm & Gentle'**
  String get voiceTitleWarmGentle;

  /// No description provided for @copyRoleName.
  ///
  /// In en, this message translates to:
  /// **'{name} Copy'**
  String copyRoleName(String name);

  /// No description provided for @newRoleName.
  ///
  /// In en, this message translates to:
  /// **'New Role {index}'**
  String newRoleName(int index);

  /// No description provided for @customPassageTitle.
  ///
  /// In en, this message translates to:
  /// **'Custom Excerpt'**
  String get customPassageTitle;

  /// No description provided for @npuActiveTooltip.
  ///
  /// In en, this message translates to:
  /// **'Engine accelerated by NPU'**
  String get npuActiveTooltip;

  /// No description provided for @cpuActiveTooltip.
  ///
  /// In en, this message translates to:
  /// **'Engine running on CPU'**
  String get cpuActiveTooltip;

  /// No description provided for @systemSettingsTooltip.
  ///
  /// In en, this message translates to:
  /// **'Voice & system settings'**
  String get systemSettingsTooltip;

  /// No description provided for @modelInfoTooltip.
  ///
  /// In en, this message translates to:
  /// **'Voice & model info'**
  String get modelInfoTooltip;

  /// No description provided for @modelInfoTitle.
  ///
  /// In en, this message translates to:
  /// **'Voice & Model Info'**
  String get modelInfoTitle;

  /// No description provided for @modelInfoActiveVoiceLabel.
  ///
  /// In en, this message translates to:
  /// **'Active voice'**
  String get modelInfoActiveVoiceLabel;

  /// No description provided for @modelInfoActiveModelLabel.
  ///
  /// In en, this message translates to:
  /// **'Active model'**
  String get modelInfoActiveModelLabel;

  /// No description provided for @modelInfoLocalModelFallback.
  ///
  /// In en, this message translates to:
  /// **'Local model'**
  String get modelInfoLocalModelFallback;

  /// No description provided for @modelInfoBackendLabel.
  ///
  /// In en, this message translates to:
  /// **'Compute backend'**
  String get modelInfoBackendLabel;

  /// No description provided for @modelInfoSingleVoiceNote.
  ///
  /// In en, this message translates to:
  /// **'This model includes 1 built-in voice and does not support voice cloning. Switch to another model for multiple roles and cloning.'**
  String get modelInfoSingleVoiceNote;

  /// No description provided for @modelInfoSingleVoiceCloningUnavailableNote.
  ///
  /// In en, this message translates to:
  /// **'This model includes 1 built-in voice. Role management is currently unavailable for this session; switch models or retry later.'**
  String get modelInfoSingleVoiceCloningUnavailableNote;

  /// No description provided for @modelInfoMusicNote.
  ///
  /// In en, this message translates to:
  /// **'This model generates music offline and cannot be set as a system TTS engine.'**
  String get modelInfoMusicNote;

  /// No description provided for @modelInfoSwitchModelBtn.
  ///
  /// In en, this message translates to:
  /// **'Switch Model'**
  String get modelInfoSwitchModelBtn;

  /// No description provided for @chooseRoleHint.
  ///
  /// In en, this message translates to:
  /// **'Choose role'**
  String get chooseRoleHint;

  /// No description provided for @chooseVoiceHint.
  ///
  /// In en, this message translates to:
  /// **'Choose voice'**
  String get chooseVoiceHint;

  /// No description provided for @missingModelDefaultError.
  ///
  /// In en, this message translates to:
  /// **'No built-in model (.qtts) found'**
  String get missingModelDefaultError;

  /// No description provided for @missingModelNotice.
  ///
  /// In en, this message translates to:
  /// **'{msg} · Install a model build or place .qtts in models/'**
  String missingModelNotice(String msg);

  /// No description provided for @modelSelectTitle.
  ///
  /// In en, this message translates to:
  /// **'Select Model'**
  String get modelSelectTitle;

  /// No description provided for @modelSelectSubtitle.
  ///
  /// In en, this message translates to:
  /// **'No model installed yet. Pick one to get started.'**
  String get modelSelectSubtitle;

  /// No description provided for @modelManageSubtitle.
  ///
  /// In en, this message translates to:
  /// **'Switch or get on-device models.'**
  String get modelManageSubtitle;

  /// No description provided for @modelInstalledSection.
  ///
  /// In en, this message translates to:
  /// **'Installed'**
  String get modelInstalledSection;

  /// No description provided for @modelAvailableSection.
  ///
  /// In en, this message translates to:
  /// **'Available'**
  String get modelAvailableSection;

  /// No description provided for @modelCapVoiceClone.
  ///
  /// In en, this message translates to:
  /// **'Voice cloning'**
  String get modelCapVoiceClone;

  /// No description provided for @modelCapMusicGen.
  ///
  /// In en, this message translates to:
  /// **'Music generation'**
  String get modelCapMusicGen;

  /// No description provided for @modelComingSoon.
  ///
  /// In en, this message translates to:
  /// **'Coming soon'**
  String get modelComingSoon;

  /// No description provided for @modelInstalledTag.
  ///
  /// In en, this message translates to:
  /// **'Installed'**
  String get modelInstalledTag;

  /// No description provided for @modelActiveTag.
  ///
  /// In en, this message translates to:
  /// **'Active'**
  String get modelActiveTag;

  /// No description provided for @modelPendingRestartTag.
  ///
  /// In en, this message translates to:
  /// **'Applies on restart'**
  String get modelPendingRestartTag;

  /// No description provided for @modelGetAction.
  ///
  /// In en, this message translates to:
  /// **'Get'**
  String get modelGetAction;

  /// No description provided for @modelSourceTitle.
  ///
  /// In en, this message translates to:
  /// **'Source'**
  String get modelSourceTitle;

  /// No description provided for @modelSourceCn.
  ///
  /// In en, this message translates to:
  /// **'CN Mirror'**
  String get modelSourceCn;

  /// No description provided for @modelSourceIntl.
  ///
  /// In en, this message translates to:
  /// **'Global'**
  String get modelSourceIntl;

  /// No description provided for @modelSourceLocal.
  ///
  /// In en, this message translates to:
  /// **'Local File'**
  String get modelSourceLocal;

  /// No description provided for @modelSourceCnHint.
  ///
  /// In en, this message translates to:
  /// **'ModelScope China · modelscope.cn'**
  String get modelSourceCnHint;

  /// No description provided for @modelSourceIntlHint.
  ///
  /// In en, this message translates to:
  /// **'Hugging Face · huggingface.co'**
  String get modelSourceIntlHint;

  /// No description provided for @modelSourceLocalHint.
  ///
  /// In en, this message translates to:
  /// **'Pick a .bbpack or .qtts file (including Downloads), or batch import a folder'**
  String get modelSourceLocalHint;

  /// No description provided for @modelCtaCn.
  ///
  /// In en, this message translates to:
  /// **'Download from CN Mirror'**
  String get modelCtaCn;

  /// No description provided for @modelCtaIntl.
  ///
  /// In en, this message translates to:
  /// **'Download from Global'**
  String get modelCtaIntl;

  /// No description provided for @modelCtaLocal.
  ///
  /// In en, this message translates to:
  /// **'Choose Model File (.bbpack / .qtts)'**
  String get modelCtaLocal;

  /// No description provided for @modelImportFileBtn.
  ///
  /// In en, this message translates to:
  /// **'Import Model File (.bbpack / .qtts)'**
  String get modelImportFileBtn;

  /// No description provided for @modelImportFolderSecondaryBtn.
  ///
  /// In en, this message translates to:
  /// **'Or batch import from folder'**
  String get modelImportFolderSecondaryBtn;

  /// No description provided for @modelImportFolderBtn.
  ///
  /// In en, this message translates to:
  /// **'Import Model from Folder'**
  String get modelImportFolderBtn;

  /// No description provided for @modelRecheckLink.
  ///
  /// In en, this message translates to:
  /// **'Already installed? Recheck'**
  String get modelRecheckLink;

  /// No description provided for @modelRecheckingLabel.
  ///
  /// In en, this message translates to:
  /// **'Checking…'**
  String get modelRecheckingLabel;

  /// No description provided for @modelStageDownload.
  ///
  /// In en, this message translates to:
  /// **'Download'**
  String get modelStageDownload;

  /// No description provided for @modelStageExtractVerify.
  ///
  /// In en, this message translates to:
  /// **'Verify & Extract'**
  String get modelStageExtractVerify;

  /// No description provided for @modelStageInit.
  ///
  /// In en, this message translates to:
  /// **'Load Engine'**
  String get modelStageInit;

  /// No description provided for @modelStageDownloadingStatus.
  ///
  /// In en, this message translates to:
  /// **'Downloading package (1/3)'**
  String get modelStageDownloadingStatus;

  /// No description provided for @modelStageVerifyingStatus.
  ///
  /// In en, this message translates to:
  /// **'Verifying integrity… (2/3)'**
  String get modelStageVerifyingStatus;

  /// No description provided for @modelStageExtractingStatus.
  ///
  /// In en, this message translates to:
  /// **'Extracting & verifying (2/3)'**
  String get modelStageExtractingStatus;

  /// No description provided for @modelStageInitializingStatus.
  ///
  /// In en, this message translates to:
  /// **'Loading engine… (3/3)'**
  String get modelStageInitializingStatus;

  /// No description provided for @modelStageCompletedStatus.
  ///
  /// In en, this message translates to:
  /// **'Completed'**
  String get modelStageCompletedStatus;

  /// No description provided for @modelStageInitFailedStatus.
  ///
  /// In en, this message translates to:
  /// **'Engine load failed'**
  String get modelStageInitFailedStatus;

  /// No description provided for @modelStageFailedStatus.
  ///
  /// In en, this message translates to:
  /// **'Download failed'**
  String get modelStageFailedStatus;

  /// No description provided for @modelStageCancelledStatus.
  ///
  /// In en, this message translates to:
  /// **'Download cancelled'**
  String get modelStageCancelledStatus;

  /// No description provided for @modelCancelDownloadBtn.
  ///
  /// In en, this message translates to:
  /// **'Cancel'**
  String get modelCancelDownloadBtn;

  /// No description provided for @modelImportStageRead.
  ///
  /// In en, this message translates to:
  /// **'Read Import'**
  String get modelImportStageRead;

  /// No description provided for @modelImportStageVerifyExtract.
  ///
  /// In en, this message translates to:
  /// **'Verify & Extract'**
  String get modelImportStageVerifyExtract;

  /// No description provided for @modelImportFailedStatus.
  ///
  /// In en, this message translates to:
  /// **'Import failed'**
  String get modelImportFailedStatus;

  /// No description provided for @modelImportCancelledStatus.
  ///
  /// In en, this message translates to:
  /// **'Import cancelled'**
  String get modelImportCancelledStatus;

  /// No description provided for @modelCancelImportBtn.
  ///
  /// In en, this message translates to:
  /// **'Cancel Import'**
  String get modelCancelImportBtn;

  /// No description provided for @modelImportingLabel.
  ///
  /// In en, this message translates to:
  /// **'Importing…'**
  String get modelImportingLabel;

  /// No description provided for @modelImportCopyingLabel.
  ///
  /// In en, this message translates to:
  /// **'Reading package…'**
  String get modelImportCopyingLabel;

  /// No description provided for @modelImportVerifyingLabel.
  ///
  /// In en, this message translates to:
  /// **'Verifying package…'**
  String get modelImportVerifyingLabel;

  /// No description provided for @modelImportInstallingLabel.
  ///
  /// In en, this message translates to:
  /// **'Installing model…'**
  String get modelImportInstallingLabel;

  /// No description provided for @modelImportInitializingLabel.
  ///
  /// In en, this message translates to:
  /// **'Loading engine…'**
  String get modelImportInitializingLabel;

  /// No description provided for @modelImportSuccessSnack.
  ///
  /// In en, this message translates to:
  /// **'Imported {count} model(s)'**
  String modelImportSuccessSnack(int count);

  /// No description provided for @modelImportEmptySnack.
  ///
  /// In en, this message translates to:
  /// **'No valid .bbpack or .qtts model found in that folder'**
  String get modelImportEmptySnack;

  /// No description provided for @modelImportFailedSnack.
  ///
  /// In en, this message translates to:
  /// **'Model import failed. Check the file and retry.'**
  String get modelImportFailedSnack;

  /// No description provided for @modelUpdateRequiredNotice.
  ///
  /// In en, this message translates to:
  /// **'Update Bellbird app to use this model'**
  String get modelUpdateRequiredNotice;

  /// No description provided for @modelVersionUnknownNotice.
  ///
  /// In en, this message translates to:
  /// **'Unable to verify app version. Recheck or update Bellbird.'**
  String get modelVersionUnknownNotice;

  /// No description provided for @modelVersionRecheckBtn.
  ///
  /// In en, this message translates to:
  /// **'Recheck app version'**
  String get modelVersionRecheckBtn;

  /// No description provided for @modelSourceUnpublishedNotice.
  ///
  /// In en, this message translates to:
  /// **'Not published for this source yet. Switch source or import a local .bbpack.'**
  String get modelSourceUnpublishedNotice;

  /// No description provided for @modelDeleteTooltip.
  ///
  /// In en, this message translates to:
  /// **'Delete model'**
  String get modelDeleteTooltip;

  /// No description provided for @modelDeleteConfirmTitle.
  ///
  /// In en, this message translates to:
  /// **'Delete model?'**
  String get modelDeleteConfirmTitle;

  /// No description provided for @modelDeleteConfirmBody.
  ///
  /// In en, this message translates to:
  /// **'Remove \"{name}\" from device storage to free space.'**
  String modelDeleteConfirmBody(String name);

  /// No description provided for @modelDeleteActiveWarning.
  ///
  /// In en, this message translates to:
  /// **'This model is currently active. Removal takes effect after switching models or restarting.'**
  String get modelDeleteActiveWarning;

  /// No description provided for @modelDeleteConfirmBtn.
  ///
  /// In en, this message translates to:
  /// **'Delete'**
  String get modelDeleteConfirmBtn;

  /// No description provided for @modelDeletedSnack.
  ///
  /// In en, this message translates to:
  /// **'Model deleted'**
  String get modelDeletedSnack;

  /// No description provided for @modelDeleteFailedSnack.
  ///
  /// In en, this message translates to:
  /// **'Failed to delete model'**
  String get modelDeleteFailedSnack;

  /// No description provided for @modelIncompatibleUpdateRequired.
  ///
  /// In en, this message translates to:
  /// **'App update required'**
  String get modelIncompatibleUpdateRequired;

  /// No description provided for @modelIncompatibleArch.
  ///
  /// In en, this message translates to:
  /// **'Chip incompatible'**
  String get modelIncompatibleArch;

  /// No description provided for @modelIncompatibleUntrustedSignature.
  ///
  /// In en, this message translates to:
  /// **'Untrusted signature'**
  String get modelIncompatibleUntrustedSignature;

  /// No description provided for @modelIncompatibleGeneric.
  ///
  /// In en, this message translates to:
  /// **'Incompatible'**
  String get modelIncompatibleGeneric;

  /// No description provided for @modelErrorArchIncompatible.
  ///
  /// In en, this message translates to:
  /// **'This model does not match your device chip architecture.'**
  String get modelErrorArchIncompatible;

  /// No description provided for @modelErrorUntrustedSignature.
  ///
  /// In en, this message translates to:
  /// **'Model package signature verification failed.'**
  String get modelErrorUntrustedSignature;

  /// No description provided for @modelErrorInsufficientStorage.
  ///
  /// In en, this message translates to:
  /// **'Not enough storage space to install this model.'**
  String get modelErrorInsufficientStorage;

  /// No description provided for @modelErrorFileTooLarge.
  ///
  /// In en, this message translates to:
  /// **'Model file exceeds the allowed size limit.'**
  String get modelErrorFileTooLarge;

  /// No description provided for @modelErrorSha256Mismatch.
  ///
  /// In en, this message translates to:
  /// **'Model integrity check (SHA-256) failed. Please retry.'**
  String get modelErrorSha256Mismatch;

  /// No description provided for @modelErrorConflictWithFile.
  ///
  /// In en, this message translates to:
  /// **'A conflicting model file with the same name already exists.'**
  String get modelErrorConflictWithFile;

  /// No description provided for @modelDownloadSuccessSnack.
  ///
  /// In en, this message translates to:
  /// **'Model downloaded'**
  String get modelDownloadSuccessSnack;

  /// No description provided for @modelUpdateAction.
  ///
  /// In en, this message translates to:
  /// **'Update'**
  String get modelUpdateAction;

  /// No description provided for @modelUpdateSuccessSnack.
  ///
  /// In en, this message translates to:
  /// **'Model updated'**
  String get modelUpdateSuccessSnack;

  /// No description provided for @modelDownloadFailedSnack.
  ///
  /// In en, this message translates to:
  /// **'Download failed. Retry or switch source.'**
  String get modelDownloadFailedSnack;

  /// No description provided for @modelSavedNeedsRestartSnack.
  ///
  /// In en, this message translates to:
  /// **'Model file saved; restart or check chip compatibility'**
  String get modelSavedNeedsRestartSnack;

  /// No description provided for @modelSelectedRestartSnack.
  ///
  /// In en, this message translates to:
  /// **'Selected as default model; restart app to switch'**
  String get modelSelectedRestartSnack;

  /// No description provided for @modelSelectedActiveSnack.
  ///
  /// In en, this message translates to:
  /// **'Model switched'**
  String get modelSelectedActiveSnack;

  /// No description provided for @modelSelectFailedSnack.
  ///
  /// In en, this message translates to:
  /// **'Could not select model. Check that the file exists.'**
  String get modelSelectFailedSnack;

  /// No description provided for @modelGuideStillMissingSnack.
  ///
  /// In en, this message translates to:
  /// **'No compatible model found yet. Check your installation.'**
  String get modelGuideStillMissingSnack;

  /// No description provided for @chipUnknownFallbackName.
  ///
  /// In en, this message translates to:
  /// **'this chipset'**
  String get chipUnknownFallbackName;

  /// No description provided for @chipUnsupportedTitle.
  ///
  /// In en, this message translates to:
  /// **'Chipset not yet supported'**
  String get chipUnsupportedTitle;

  /// No description provided for @chipUnsupportedV69NoW4a16.
  ///
  /// In en, this message translates to:
  /// **'This chipset ({chip}) lacks native W4A16 NPU instructions required for on-device speech models. Downloads are disabled to avoid wasting 1.6 GB of data and storage.'**
  String chipUnsupportedV69NoW4a16(String chip);

  /// No description provided for @chipUnsupportedMediatekNpuClosed.
  ///
  /// In en, this message translates to:
  /// **'The NPU on this chipset ({chip}) is not open to third-party apps yet, so NPU acceleration cannot be enabled. We plan to support Dimensity flagships via a Vulkan GPU backend later.'**
  String chipUnsupportedMediatekNpuClosed(String chip);

  /// No description provided for @chipUnsupportedGeneric.
  ///
  /// In en, this message translates to:
  /// **'Bellbird currently supports only Qualcomm Snapdragon NPUs with native W4A16 acceleration, not {chip}. Downloads are disabled to avoid wasting 1.6 GB of data and storage.'**
  String chipUnsupportedGeneric(String chip);

  /// No description provided for @chipDetectedLabel.
  ///
  /// In en, this message translates to:
  /// **'Detected chip'**
  String get chipDetectedLabel;

  /// No description provided for @chipSupportedRangeLabel.
  ///
  /// In en, this message translates to:
  /// **'Supported range'**
  String get chipSupportedRangeLabel;

  /// No description provided for @chipSupportedRangeValue.
  ///
  /// In en, this message translates to:
  /// **'Snapdragon 8 Elite Gen 6 (v85) · 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)'**
  String get chipSupportedRangeValue;

  /// No description provided for @chipViewSupportedDevicesBtn.
  ///
  /// In en, this message translates to:
  /// **'View supported devices & progress'**
  String get chipViewSupportedDevicesBtn;

  /// No description provided for @chipRequestDeviceBtn.
  ///
  /// In en, this message translates to:
  /// **'Request device support'**
  String get chipRequestDeviceBtn;

  /// No description provided for @chipDetectOnlyTitle.
  ///
  /// In en, this message translates to:
  /// **'Chipset awaiting verification'**
  String get chipDetectOnlyTitle;

  /// No description provided for @chipUnknownTitle.
  ///
  /// In en, this message translates to:
  /// **'Unrecognized chipset'**
  String get chipUnknownTitle;

  /// No description provided for @chipDetectOnlyBody.
  ///
  /// In en, this message translates to:
  /// **'Detected {chip}, pending real-device soc_id and NPU verification. Copy the brief hardware summary below, or run zero-permission Bellbird-Detect.apk to generate the full device report for GitHub.'**
  String chipDetectOnlyBody(String chip);

  /// No description provided for @chipUnknownBody.
  ///
  /// In en, this message translates to:
  /// **'Could not match this chipset to the supported list. Copy the brief hardware summary below, or run zero-permission Bellbird-Detect.apk to generate the full device report for GitHub.'**
  String get chipUnknownBody;

  /// No description provided for @chipSanitizedInfoLabel.
  ///
  /// In en, this message translates to:
  /// **'Sanitized hardware info (no IMEI / device ID / serial)'**
  String get chipSanitizedInfoLabel;

  /// No description provided for @chipCopyHardwareBtn.
  ///
  /// In en, this message translates to:
  /// **'Copy sanitized hardware info'**
  String get chipCopyHardwareBtn;

  /// No description provided for @chipHardwareCopiedSnack.
  ///
  /// In en, this message translates to:
  /// **'Sanitized hardware info copied'**
  String get chipHardwareCopiedSnack;

  /// No description provided for @chipSubmitReportBtn.
  ///
  /// In en, this message translates to:
  /// **'Submit device report on GitHub'**
  String get chipSubmitReportBtn;

  /// No description provided for @chipDownloadDetectBtn.
  ///
  /// In en, this message translates to:
  /// **'Download Bellbird-Detect.apk'**
  String get chipDownloadDetectBtn;

  /// No description provided for @chipLinkCopiedSnack.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t open browser — link copied'**
  String get chipLinkCopiedSnack;

  /// No description provided for @chipManageUnsupportedV69NoW4a16.
  ///
  /// In en, this message translates to:
  /// **'This chipset lacks native W4A16 NPU instructions. Online model downloads are disabled.'**
  String get chipManageUnsupportedV69NoW4a16;

  /// No description provided for @chipManageUnsupportedMediatekNpuClosed.
  ///
  /// In en, this message translates to:
  /// **'MediaTek NPU is not open to third-party apps yet. Online model downloads are disabled.'**
  String get chipManageUnsupportedMediatekNpuClosed;

  /// No description provided for @chipManageUnsupportedGeneric.
  ///
  /// In en, this message translates to:
  /// **'This chipset is not yet supported for NPU acceleration. Online downloads are disabled.'**
  String get chipManageUnsupportedGeneric;

  /// No description provided for @chipManageNeedsAdaptationNotice.
  ///
  /// In en, this message translates to:
  /// **'This chipset is awaiting verification. Online model downloads are disabled.'**
  String get chipManageNeedsAdaptationNotice;

  /// No description provided for @chipManageViewDevicesLink.
  ///
  /// In en, this message translates to:
  /// **'Supported devices ›'**
  String get chipManageViewDevicesLink;

  /// No description provided for @chipManageCopyHardwareLink.
  ///
  /// In en, this message translates to:
  /// **'Copy hardware info ›'**
  String get chipManageCopyHardwareLink;

  /// No description provided for @settingsModelsTitle.
  ///
  /// In en, this message translates to:
  /// **'Models'**
  String get settingsModelsTitle;

  /// No description provided for @settingsModelsSubtitle.
  ///
  /// In en, this message translates to:
  /// **'Switch, download, or import local models'**
  String get settingsModelsSubtitle;

  /// No description provided for @settingsModelsUpdateAvailable.
  ///
  /// In en, this message translates to:
  /// **'Update'**
  String get settingsModelsUpdateAvailable;

  /// No description provided for @settingsBenchmarkTitle.
  ///
  /// In en, this message translates to:
  /// **'Benchmark'**
  String get settingsBenchmarkTitle;

  /// No description provided for @settingsBenchmarkSubtitle.
  ///
  /// In en, this message translates to:
  /// **'Measure speed for the active model'**
  String get settingsBenchmarkSubtitle;

  /// No description provided for @benchmarkTitle.
  ///
  /// In en, this message translates to:
  /// **'Benchmark'**
  String get benchmarkTitle;

  /// No description provided for @benchmarkIdleHeading.
  ///
  /// In en, this message translates to:
  /// **'Measure this model on device'**
  String get benchmarkIdleHeading;

  /// No description provided for @benchmarkRtfDefinition.
  ///
  /// In en, this message translates to:
  /// **'RTF (Real-Time Factor): seconds to generate 1 second of speech. Lower is faster. Uses the 5-second self-check for the current model only.'**
  String get benchmarkRtfDefinition;

  /// No description provided for @benchmarkIdleMeta.
  ///
  /// In en, this message translates to:
  /// **'Takes about 5 seconds · Runs locally'**
  String get benchmarkIdleMeta;

  /// No description provided for @benchmarkStartBtn.
  ///
  /// In en, this message translates to:
  /// **'Start Benchmark'**
  String get benchmarkStartBtn;

  /// No description provided for @benchmarkRunning.
  ///
  /// In en, this message translates to:
  /// **'Testing…'**
  String get benchmarkRunning;

  /// No description provided for @benchmarkRerunBtn.
  ///
  /// In en, this message translates to:
  /// **'Run Again'**
  String get benchmarkRerunBtn;

  /// No description provided for @benchmarkCopyBtn.
  ///
  /// In en, this message translates to:
  /// **'Copy Result'**
  String get benchmarkCopyBtn;

  /// No description provided for @benchmarkCopiedSnack.
  ///
  /// In en, this message translates to:
  /// **'Benchmark summary copied'**
  String get benchmarkCopiedSnack;

  /// No description provided for @benchmarkTierSmooth.
  ///
  /// In en, this message translates to:
  /// **'Smooth'**
  String get benchmarkTierSmooth;

  /// No description provided for @benchmarkTierMarginal.
  ///
  /// In en, this message translates to:
  /// **'Marginal'**
  String get benchmarkTierMarginal;

  /// No description provided for @benchmarkTierSlow.
  ///
  /// In en, this message translates to:
  /// **'Too slow'**
  String get benchmarkTierSlow;

  /// No description provided for @benchmarkTierSmoothDesc.
  ///
  /// In en, this message translates to:
  /// **'Faster than playback'**
  String get benchmarkTierSmoothDesc;

  /// No description provided for @benchmarkTierMarginalDesc.
  ///
  /// In en, this message translates to:
  /// **'Close to real time'**
  String get benchmarkTierMarginalDesc;

  /// No description provided for @benchmarkTierSlowDesc.
  ///
  /// In en, this message translates to:
  /// **'May stall during playback'**
  String get benchmarkTierSlowDesc;

  /// No description provided for @benchmarkResultExplain.
  ///
  /// In en, this message translates to:
  /// **'Generates 1 second of speech in {rtfText} seconds. Lower is faster.'**
  String benchmarkResultExplain(String rtfText);

  /// No description provided for @benchmarkTtfaLabel.
  ///
  /// In en, this message translates to:
  /// **'First Audio (TTFA)'**
  String get benchmarkTtfaLabel;

  /// No description provided for @benchmarkBackendLabel.
  ///
  /// In en, this message translates to:
  /// **'Acceleration Backend'**
  String get benchmarkBackendLabel;

  /// No description provided for @benchmarkBackendNpu.
  ///
  /// In en, this message translates to:
  /// **'NPU Enabled'**
  String get benchmarkBackendNpu;

  /// No description provided for @benchmarkBackendCpu.
  ///
  /// In en, this message translates to:
  /// **'CPU Only'**
  String get benchmarkBackendCpu;

  /// No description provided for @benchmarkBackendUnknown.
  ///
  /// In en, this message translates to:
  /// **'Unknown'**
  String get benchmarkBackendUnknown;

  /// No description provided for @benchmarkNoModelLabel.
  ///
  /// In en, this message translates to:
  /// **'Current model'**
  String get benchmarkNoModelLabel;

  /// No description provided for @benchmarkNotTested.
  ///
  /// In en, this message translates to:
  /// **'Not tested'**
  String get benchmarkNotTested;

  /// No description provided for @benchmarkTriggerAction.
  ///
  /// In en, this message translates to:
  /// **'Benchmark'**
  String get benchmarkTriggerAction;

  /// No description provided for @benchmarkSwitchToModelBtn.
  ///
  /// In en, this message translates to:
  /// **'Switch to this model to benchmark'**
  String get benchmarkSwitchToModelBtn;

  /// No description provided for @benchmarkSwitchPickerTitle.
  ///
  /// In en, this message translates to:
  /// **'Select model to benchmark'**
  String get benchmarkSwitchPickerTitle;

  /// No description provided for @benchmarkInactiveHint.
  ///
  /// In en, this message translates to:
  /// **'Currently running a different model. Switch to this model first to run a live benchmark.'**
  String get benchmarkInactiveHint;

  /// No description provided for @benchmarkBusyError.
  ///
  /// In en, this message translates to:
  /// **'A self-check or benchmark is already running.'**
  String get benchmarkBusyError;

  /// No description provided for @benchmarkNotReadyError.
  ///
  /// In en, this message translates to:
  /// **'No ready model to benchmark.'**
  String get benchmarkNotReadyError;

  /// No description provided for @benchmarkCancelledError.
  ///
  /// In en, this message translates to:
  /// **'Benchmark cancelled.'**
  String get benchmarkCancelledError;

  /// No description provided for @benchmarkFailedError.
  ///
  /// In en, this message translates to:
  /// **'Benchmark failed. Please try again.'**
  String get benchmarkFailedError;

  /// No description provided for @preparingVoice.
  ///
  /// In en, this message translates to:
  /// **'Preparing voice'**
  String get preparingVoice;

  /// No description provided for @engineLoadingBadge.
  ///
  /// In en, this message translates to:
  /// **'Loading'**
  String get engineLoadingBadge;

  /// No description provided for @engineCalibrationBadge.
  ///
  /// In en, this message translates to:
  /// **'Calibrating'**
  String get engineCalibrationBadge;

  /// No description provided for @bootSwitchModelAction.
  ///
  /// In en, this message translates to:
  /// **'Switch model'**
  String get bootSwitchModelAction;

  /// No description provided for @engineStepVerify.
  ///
  /// In en, this message translates to:
  /// **'Verify'**
  String get engineStepVerify;

  /// No description provided for @engineStepLoad.
  ///
  /// In en, this message translates to:
  /// **'Load'**
  String get engineStepLoad;

  /// No description provided for @engineStepReady.
  ///
  /// In en, this message translates to:
  /// **'Ready'**
  String get engineStepReady;

  /// No description provided for @engineStatusDiscovering.
  ///
  /// In en, this message translates to:
  /// **'Scanning local models…'**
  String get engineStatusDiscovering;

  /// No description provided for @engineStatusVerifying.
  ///
  /// In en, this message translates to:
  /// **'Verifying model…'**
  String get engineStatusVerifying;

  /// No description provided for @engineStatusVerifyingModel.
  ///
  /// In en, this message translates to:
  /// **'Verifying model… ({modelName})'**
  String engineStatusVerifyingModel(String modelName);

  /// No description provided for @engineStatusLoadingEngine.
  ///
  /// In en, this message translates to:
  /// **'Loading model engine…'**
  String get engineStatusLoadingEngine;

  /// No description provided for @engineStatusLoadingEngineModel.
  ///
  /// In en, this message translates to:
  /// **'Loading model engine… ({modelName})'**
  String engineStatusLoadingEngineModel(String modelName);

  /// No description provided for @engineStatusCompilingNpu.
  ///
  /// In en, this message translates to:
  /// **'Compiling accelerator graphs for your chip (first run only, may take ~30–60s)…'**
  String get engineStatusCompilingNpu;

  /// No description provided for @engineStatusCompilingNpuModel.
  ///
  /// In en, this message translates to:
  /// **'Compiling accelerator graphs for your chip (first run only, may take ~30–60s)… ({modelName})'**
  String engineStatusCompilingNpuModel(String modelName);

  /// No description provided for @engineStatusReady.
  ///
  /// In en, this message translates to:
  /// **'Engine ready'**
  String get engineStatusReady;

  /// No description provided for @queuedPlaybackHint.
  ///
  /// In en, this message translates to:
  /// **'Will start playing once engine is ready…'**
  String get queuedPlaybackHint;

  /// No description provided for @playbackFailed.
  ///
  /// In en, this message translates to:
  /// **'Playback failed'**
  String get playbackFailed;

  /// No description provided for @diagnostics.
  ///
  /// In en, this message translates to:
  /// **'Diagnostics'**
  String get diagnostics;

  /// No description provided for @diagnosticsHint.
  ///
  /// In en, this message translates to:
  /// **'Review before sharing'**
  String get diagnosticsHint;

  /// No description provided for @localOnly.
  ///
  /// In en, this message translates to:
  /// **'Generated on this device'**
  String get localOnly;

  /// No description provided for @diagnosticsPrivacy.
  ///
  /// In en, this message translates to:
  /// **'Stats only. No text, audio, voice names or device IDs. No uploads.'**
  String get diagnosticsPrivacy;

  /// No description provided for @diagnosticsClipboard.
  ///
  /// In en, this message translates to:
  /// **'Copy uses your clipboard. GitHub opens a blank issue. You choose what to paste.'**
  String get diagnosticsClipboard;

  /// No description provided for @runSelfCheck.
  ///
  /// In en, this message translates to:
  /// **'Run 5s Self-Check'**
  String get runSelfCheck;

  /// No description provided for @selfCheckRunning.
  ///
  /// In en, this message translates to:
  /// **'Running…'**
  String get selfCheckRunning;

  /// No description provided for @selfCheckSummaryHealthy.
  ///
  /// In en, this message translates to:
  /// **'Self-check passed'**
  String get selfCheckSummaryHealthy;

  /// No description provided for @selfCheckSummarySubgraphAnomaly.
  ///
  /// In en, this message translates to:
  /// **'Model computation anomaly'**
  String get selfCheckSummarySubgraphAnomaly;

  /// No description provided for @selfCheckSummaryAnchorIssue.
  ///
  /// In en, this message translates to:
  /// **'Voice anchor issue'**
  String get selfCheckSummaryAnchorIssue;

  /// No description provided for @selfCheckSummaryStreamBoundaryArtifact.
  ///
  /// In en, this message translates to:
  /// **'Audio jump at a block boundary'**
  String get selfCheckSummaryStreamBoundaryArtifact;

  /// No description provided for @selfCheckSummaryPcmAnomaly.
  ///
  /// In en, this message translates to:
  /// **'Audio output anomaly'**
  String get selfCheckSummaryPcmAnomaly;

  /// No description provided for @selfCheckSummarySlowOrFallback.
  ///
  /// In en, this message translates to:
  /// **'Slow synthesis or fallback'**
  String get selfCheckSummarySlowOrFallback;

  /// No description provided for @selfCheckSummaryEngineNotReady.
  ///
  /// In en, this message translates to:
  /// **'Engine unavailable'**
  String get selfCheckSummaryEngineNotReady;

  /// No description provided for @selfCheckHint.
  ///
  /// In en, this message translates to:
  /// **'Fixed public text and built-in voice. Only the test clip can be saved.'**
  String get selfCheckHint;

  /// No description provided for @selfCheckFailed.
  ///
  /// In en, this message translates to:
  /// **'Check incomplete. Try again later.'**
  String get selfCheckFailed;

  /// No description provided for @exportSelfCheck.
  ///
  /// In en, this message translates to:
  /// **'Save test WAV'**
  String get exportSelfCheck;

  /// No description provided for @selfCheckSaved.
  ///
  /// In en, this message translates to:
  /// **'Test WAV saved'**
  String get selfCheckSaved;

  /// No description provided for @selfCheckSaveFailed.
  ///
  /// In en, this message translates to:
  /// **'Could not save test WAV'**
  String get selfCheckSaveFailed;

  /// No description provided for @exportReport.
  ///
  /// In en, this message translates to:
  /// **'Save report .txt'**
  String get exportReport;

  /// No description provided for @reportSaved.
  ///
  /// In en, this message translates to:
  /// **'Report saved'**
  String get reportSaved;

  /// No description provided for @reportSaveFailed.
  ///
  /// In en, this message translates to:
  /// **'Could not save report'**
  String get reportSaveFailed;

  /// No description provided for @copyReport.
  ///
  /// In en, this message translates to:
  /// **'Copy report'**
  String get copyReport;

  /// No description provided for @openIssue.
  ///
  /// In en, this message translates to:
  /// **'Open GitHub Issues'**
  String get openIssue;

  /// No description provided for @reportCopied.
  ///
  /// In en, this message translates to:
  /// **'Report copied'**
  String get reportCopied;

  /// No description provided for @reportFailed.
  ///
  /// In en, this message translates to:
  /// **'Report unavailable'**
  String get reportFailed;

  /// No description provided for @copyFailed.
  ///
  /// In en, this message translates to:
  /// **'Could not copy the report'**
  String get copyFailed;

  /// No description provided for @issueFailed.
  ///
  /// In en, this message translates to:
  /// **'Could not open GitHub'**
  String get issueFailed;

  /// No description provided for @voicesUnavailable.
  ///
  /// In en, this message translates to:
  /// **'Could not load voices.'**
  String get voicesUnavailable;

  /// No description provided for @retry.
  ///
  /// In en, this message translates to:
  /// **'Retry'**
  String get retry;

  /// No description provided for @systemTtsEnabledShort.
  ///
  /// In en, this message translates to:
  /// **'Enabled'**
  String get systemTtsEnabledShort;

  /// No description provided for @systemTtsEnabledSemantics.
  ///
  /// In en, this message translates to:
  /// **'Bellbird is set as system TTS engine'**
  String get systemTtsEnabledSemantics;

  /// No description provided for @setupPromptEnable.
  ///
  /// In en, this message translates to:
  /// **'Set as system TTS'**
  String get setupPromptEnable;

  /// No description provided for @setupPromptResume.
  ///
  /// In en, this message translates to:
  /// **'Finish TTS setup'**
  String get setupPromptResume;

  /// No description provided for @setupPromptUnknown.
  ///
  /// In en, this message translates to:
  /// **'Not verified · Recheck'**
  String get setupPromptUnknown;

  /// No description provided for @editAuditionTextTooltip.
  ///
  /// In en, this message translates to:
  /// **'Edit audition text'**
  String get editAuditionTextTooltip;

  /// No description provided for @cancelPreviewLabel.
  ///
  /// In en, this message translates to:
  /// **'Cancel preview'**
  String get cancelPreviewLabel;

  /// No description provided for @pausePreviewLabel.
  ///
  /// In en, this message translates to:
  /// **'Pause preview'**
  String get pausePreviewLabel;

  /// No description provided for @startPreviewLabel.
  ///
  /// In en, this message translates to:
  /// **'Play preview'**
  String get startPreviewLabel;

  /// No description provided for @prevRoleLabel.
  ///
  /// In en, this message translates to:
  /// **'Previous role'**
  String get prevRoleLabel;

  /// No description provided for @prevVoiceLabel.
  ///
  /// In en, this message translates to:
  /// **'Previous voice'**
  String get prevVoiceLabel;

  /// No description provided for @nextRoleLabel.
  ///
  /// In en, this message translates to:
  /// **'Next role'**
  String get nextRoleLabel;

  /// No description provided for @nextVoiceLabel.
  ///
  /// In en, this message translates to:
  /// **'Next voice'**
  String get nextVoiceLabel;

  /// No description provided for @switchRoleTooltip.
  ///
  /// In en, this message translates to:
  /// **'Switch role'**
  String get switchRoleTooltip;

  /// No description provided for @switchVoiceTooltip.
  ///
  /// In en, this message translates to:
  /// **'Switch voice'**
  String get switchVoiceTooltip;

  /// No description provided for @switchVoiceFailedSnack.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t switch voice. Please retry.'**
  String get switchVoiceFailedSnack;

  /// No description provided for @updateRoleFailedSnack.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t update role. Please retry.'**
  String get updateRoleFailedSnack;

  /// No description provided for @voiceSettingsTitle.
  ///
  /// In en, this message translates to:
  /// **'Voice Settings'**
  String get voiceSettingsTitle;

  /// No description provided for @settingsEngineSectionTitle.
  ///
  /// In en, this message translates to:
  /// **'Engine & Compute'**
  String get settingsEngineSectionTitle;

  /// No description provided for @settingsSystemReadingSectionTitle.
  ///
  /// In en, this message translates to:
  /// **'System Reading'**
  String get settingsSystemReadingSectionTitle;

  /// No description provided for @settingsGeneralSectionTitle.
  ///
  /// In en, this message translates to:
  /// **'General & Support'**
  String get settingsGeneralSectionTitle;

  /// No description provided for @openAppInfoFallbackSnack.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t open settings. Find Bellbird in system App Info.'**
  String get openAppInfoFallbackSnack;

  /// No description provided for @systemTtsEngineTitle.
  ///
  /// In en, this message translates to:
  /// **'System TTS Engine'**
  String get systemTtsEngineTitle;

  /// No description provided for @systemTtsSelectAction.
  ///
  /// In en, this message translates to:
  /// **'Select'**
  String get systemTtsSelectAction;

  /// No description provided for @systemTtsRecheckAction.
  ///
  /// In en, this message translates to:
  /// **'Recheck'**
  String get systemTtsRecheckAction;

  /// No description provided for @systemTtsSubtitleEnabled.
  ///
  /// In en, this message translates to:
  /// **'Currently using Bellbird'**
  String get systemTtsSubtitleEnabled;

  /// No description provided for @systemTtsSubtitleDisabled.
  ///
  /// In en, this message translates to:
  /// **'Select Bellbird to read in reader apps'**
  String get systemTtsSubtitleDisabled;

  /// No description provided for @systemTtsSubtitleUnknown.
  ///
  /// In en, this message translates to:
  /// **'Unable to verify the active system TTS engine'**
  String get systemTtsSubtitleUnknown;

  /// No description provided for @viewSetupSteps.
  ///
  /// In en, this message translates to:
  /// **'View setup steps'**
  String get viewSetupSteps;

  /// No description provided for @lockScreenSectionTitle.
  ///
  /// In en, this message translates to:
  /// **'Playback stops when screen locks?'**
  String get lockScreenSectionTitle;

  /// No description provided for @batterySettingsTitle.
  ///
  /// In en, this message translates to:
  /// **'Battery settings'**
  String get batterySettingsTitle;

  /// No description provided for @batterySettingsSubtitle.
  ///
  /// In en, this message translates to:
  /// **'Unrestrict background battery usage'**
  String get batterySettingsSubtitle;

  /// No description provided for @autoStartTitle.
  ///
  /// In en, this message translates to:
  /// **'Background autostart'**
  String get autoStartTitle;

  /// No description provided for @autoStartSubtitle.
  ///
  /// In en, this message translates to:
  /// **'Allow reader apps to wake Bellbird'**
  String get autoStartSubtitle;

  /// No description provided for @languageSectionTitle.
  ///
  /// In en, this message translates to:
  /// **'Language'**
  String get languageSectionTitle;

  /// No description provided for @languageSystemLabel.
  ///
  /// In en, this message translates to:
  /// **'System'**
  String get languageSystemLabel;

  /// No description provided for @guideTitleFailed.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t open settings'**
  String get guideTitleFailed;

  /// No description provided for @guideTitleManual.
  ///
  /// In en, this message translates to:
  /// **'Find TTS settings manually'**
  String get guideTitleManual;

  /// No description provided for @guideTitleDefault.
  ///
  /// In en, this message translates to:
  /// **'Use Bellbird for system TTS'**
  String get guideTitleDefault;

  /// No description provided for @guideSubtitleFailed.
  ///
  /// In en, this message translates to:
  /// **'Follow the steps below manually, or try again.'**
  String get guideSubtitleFailed;

  /// No description provided for @guideSubtitleManual.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t open TTS settings directly. Search in Settings.'**
  String get guideSubtitleManual;

  /// No description provided for @guideSubtitleDefault.
  ///
  /// In en, this message translates to:
  /// **'Apps using system TTS will read with the selected voice.'**
  String get guideSubtitleDefault;

  /// No description provided for @guideStepSearchTitle.
  ///
  /// In en, this message translates to:
  /// **'Search \"Text-to-speech\"'**
  String get guideStepSearchTitle;

  /// No description provided for @guideStepSearchDesc.
  ///
  /// In en, this message translates to:
  /// **'Open system Settings and search for it'**
  String get guideStepSearchDesc;

  /// No description provided for @guideStepPreferredTitle.
  ///
  /// In en, this message translates to:
  /// **'Tap \"Preferred engine\"'**
  String get guideStepPreferredTitle;

  /// No description provided for @guideStepPreferredDesc.
  ///
  /// In en, this message translates to:
  /// **'In your phone\'s Text-to-speech settings'**
  String get guideStepPreferredDesc;

  /// No description provided for @guideStepSelectTitle.
  ///
  /// In en, this message translates to:
  /// **'Select Bellbird'**
  String get guideStepSelectTitle;

  /// No description provided for @guideStepSelectDesc.
  ///
  /// In en, this message translates to:
  /// **'Confirm the prompt, then return here'**
  String get guideStepSelectDesc;

  /// No description provided for @guideStepReaderTitle.
  ///
  /// In en, this message translates to:
  /// **'Return to your reader app'**
  String get guideStepReaderTitle;

  /// No description provided for @guideStepReaderDesc.
  ///
  /// In en, this message translates to:
  /// **'Choose system TTS in its read-aloud settings'**
  String get guideStepReaderDesc;

  /// No description provided for @guideActionManual.
  ///
  /// In en, this message translates to:
  /// **'Open System Settings'**
  String get guideActionManual;

  /// No description provided for @guideActionDefault.
  ///
  /// In en, this message translates to:
  /// **'Open TTS Settings'**
  String get guideActionDefault;

  /// No description provided for @excerptSheetTitle.
  ///
  /// In en, this message translates to:
  /// **'Audition Text'**
  String get excerptSheetTitle;

  /// No description provided for @excerptInputHint.
  ///
  /// In en, this message translates to:
  /// **'Type or paste text'**
  String get excerptInputHint;

  /// No description provided for @excerptPreviewAction.
  ///
  /// In en, this message translates to:
  /// **'Preview'**
  String get excerptPreviewAction;

  /// No description provided for @curatedPassagesTitle.
  ///
  /// In en, this message translates to:
  /// **'Curated Passages'**
  String get curatedPassagesTitle;

  /// No description provided for @selectVoiceTitle.
  ///
  /// In en, this message translates to:
  /// **'Select Voice'**
  String get selectVoiceTitle;

  /// No description provided for @selectRoleTitle.
  ///
  /// In en, this message translates to:
  /// **'Select Role'**
  String get selectRoleTitle;

  /// No description provided for @createRoleAction.
  ///
  /// In en, this message translates to:
  /// **'New'**
  String get createRoleAction;

  /// No description provided for @myRolesSection.
  ///
  /// In en, this message translates to:
  /// **'My Roles'**
  String get myRolesSection;

  /// No description provided for @builtinStylesSection.
  ///
  /// In en, this message translates to:
  /// **'Built-in Styles'**
  String get builtinStylesSection;

  /// No description provided for @manageRoleTooltip.
  ///
  /// In en, this message translates to:
  /// **'Manage {title}'**
  String manageRoleTooltip(String title);

  /// No description provided for @voiceRowPauseHint.
  ///
  /// In en, this message translates to:
  /// **'Pause'**
  String get voiceRowPauseHint;

  /// No description provided for @voiceRowPlayHint.
  ///
  /// In en, this message translates to:
  /// **'Play'**
  String get voiceRowPlayHint;

  /// No description provided for @voiceRowSwitchAndPlayHint.
  ///
  /// In en, this message translates to:
  /// **'Select and play'**
  String get voiceRowSwitchAndPlayHint;

  /// No description provided for @roleLockedTimbre.
  ///
  /// In en, this message translates to:
  /// **'Locked custom timbre'**
  String get roleLockedTimbre;

  /// No description provided for @roleLinkedReference.
  ///
  /// In en, this message translates to:
  /// **'Reference voice linked'**
  String get roleLinkedReference;

  /// No description provided for @roleOriginalVoice.
  ///
  /// In en, this message translates to:
  /// **'Original voice'**
  String get roleOriginalVoice;

  /// No description provided for @roleActionEdit.
  ///
  /// In en, this message translates to:
  /// **'Edit role'**
  String get roleActionEdit;

  /// No description provided for @roleActionDuplicate.
  ///
  /// In en, this message translates to:
  /// **'Duplicate role'**
  String get roleActionDuplicate;

  /// No description provided for @roleActionDelete.
  ///
  /// In en, this message translates to:
  /// **'Delete role'**
  String get roleActionDelete;

  /// No description provided for @deleteRoleConfirmTitle.
  ///
  /// In en, this message translates to:
  /// **'Delete \"{title}\"?'**
  String deleteRoleConfirmTitle(String title);

  /// No description provided for @deleteAction.
  ///
  /// In en, this message translates to:
  /// **'Delete'**
  String get deleteAction;

  /// No description provided for @cancelAction.
  ///
  /// In en, this message translates to:
  /// **'Cancel'**
  String get cancelAction;

  /// No description provided for @backTooltip.
  ///
  /// In en, this message translates to:
  /// **'Back'**
  String get backTooltip;

  /// No description provided for @editRoleTitle.
  ///
  /// In en, this message translates to:
  /// **'Edit Role'**
  String get editRoleTitle;

  /// No description provided for @newRoleTitle.
  ///
  /// In en, this message translates to:
  /// **'New Role'**
  String get newRoleTitle;

  /// No description provided for @savingSemantics.
  ///
  /// In en, this message translates to:
  /// **'Saving'**
  String get savingSemantics;

  /// No description provided for @saveAction.
  ///
  /// In en, this message translates to:
  /// **'Save'**
  String get saveAction;

  /// No description provided for @roleNameHint.
  ///
  /// In en, this message translates to:
  /// **'Name'**
  String get roleNameHint;

  /// No description provided for @rolePromptDesignHint.
  ///
  /// In en, this message translates to:
  /// **'Describe voice, mood, or pace'**
  String get rolePromptDesignHint;

  /// No description provided for @rolePromptCloneHint.
  ///
  /// In en, this message translates to:
  /// **'Add tone or pace (optional)'**
  String get rolePromptCloneHint;

  /// No description provided for @roleGuideDesignFormula.
  ///
  /// In en, this message translates to:
  /// **'Voice · mood · pace'**
  String get roleGuideDesignFormula;

  /// No description provided for @roleGuideCloneFormula.
  ///
  /// In en, this message translates to:
  /// **'Voice locked · tap to adjust tone'**
  String get roleGuideCloneFormula;

  /// No description provided for @roleValidationInvalidPrompt.
  ///
  /// In en, this message translates to:
  /// **'Describe the speaking style in words'**
  String get roleValidationInvalidPrompt;

  /// No description provided for @roleValidationNameTooLong.
  ///
  /// In en, this message translates to:
  /// **'Name can be at most {max} characters'**
  String roleValidationNameTooLong(int max);

  /// No description provided for @roleValidationPromptTooLong.
  ///
  /// In en, this message translates to:
  /// **'Style prompt can be at most {max} characters'**
  String roleValidationPromptTooLong(int max);

  /// No description provided for @roleValidationDuplicateName.
  ///
  /// In en, this message translates to:
  /// **'This name is already in use'**
  String get roleValidationDuplicateName;

  /// No description provided for @roleValidationMaxRoles.
  ///
  /// In en, this message translates to:
  /// **'Limit of {max} roles reached. Delete one first.'**
  String roleValidationMaxRoles(int max);

  /// No description provided for @discardChangesTitle.
  ///
  /// In en, this message translates to:
  /// **'Discard changes?'**
  String get discardChangesTitle;

  /// No description provided for @discardChangesDetail.
  ///
  /// In en, this message translates to:
  /// **'Unsaved changes will be lost.'**
  String get discardChangesDetail;

  /// No description provided for @discardAction.
  ///
  /// In en, this message translates to:
  /// **'Discard'**
  String get discardAction;

  /// No description provided for @saveRoleFailedError.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t save. Your edits are kept — please retry.'**
  String get saveRoleFailedError;

  /// No description provided for @editLineTitle.
  ///
  /// In en, this message translates to:
  /// **'Edit Line'**
  String get editLineTitle;

  /// No description provided for @editLineHint.
  ///
  /// In en, this message translates to:
  /// **'Enter a line to preview'**
  String get editLineHint;

  /// No description provided for @doneAction.
  ///
  /// In en, this message translates to:
  /// **'Done'**
  String get doneAction;

  /// No description provided for @referenceAudioTitle.
  ///
  /// In en, this message translates to:
  /// **'Reference Audio'**
  String get referenceAudioTitle;

  /// No description provided for @retrimAction.
  ///
  /// In en, this message translates to:
  /// **'Trim again'**
  String get retrimAction;

  /// No description provided for @replaceFileAction.
  ///
  /// In en, this message translates to:
  /// **'Choose another file'**
  String get replaceFileAction;

  /// No description provided for @importAnchorAction.
  ///
  /// In en, this message translates to:
  /// **'Import WAV anchor'**
  String get importAnchorAction;

  /// No description provided for @importAnchorFailedError.
  ///
  /// In en, this message translates to:
  /// **'Invalid WAV anchor (requires mono 16-bit WAV ≤10 s).'**
  String get importAnchorFailedError;

  /// No description provided for @roleActionExportAnchor.
  ///
  /// In en, this message translates to:
  /// **'Export WAV anchor'**
  String get roleActionExportAnchor;

  /// No description provided for @exportAnchorSuccessSnack.
  ///
  /// In en, this message translates to:
  /// **'WAV voice anchor exported.'**
  String get exportAnchorSuccessSnack;

  /// No description provided for @exportAnchorFailedSnack.
  ///
  /// In en, this message translates to:
  /// **'Failed to export WAV anchor.'**
  String get exportAnchorFailedSnack;

  /// No description provided for @recordVoiceAction.
  ///
  /// In en, this message translates to:
  /// **'Record voice'**
  String get recordVoiceAction;

  /// No description provided for @rerecordVoiceAction.
  ///
  /// In en, this message translates to:
  /// **'Record again'**
  String get rerecordVoiceAction;

  /// No description provided for @recordingInProgressLabel.
  ///
  /// In en, this message translates to:
  /// **'Recording'**
  String get recordingInProgressLabel;

  /// No description provided for @recordingHintLine.
  ///
  /// In en, this message translates to:
  /// **'Read for 3–10 s: “The evening breeze feels calm and clear.”'**
  String get recordingHintLine;

  /// No description provided for @recordingConsentNote.
  ///
  /// In en, this message translates to:
  /// **'Offline · Own or authorized voice only'**
  String get recordingConsentNote;

  /// No description provided for @recordingMinDurationHint.
  ///
  /// In en, this message translates to:
  /// **'Keep speaking…'**
  String get recordingMinDurationHint;

  /// No description provided for @recordingFinishAndCloneAction.
  ///
  /// In en, this message translates to:
  /// **'Done & clone'**
  String get recordingFinishAndCloneAction;

  /// No description provided for @recordingCloningLabel.
  ///
  /// In en, this message translates to:
  /// **'Cloning your voice…'**
  String get recordingCloningLabel;

  /// No description provided for @recordingDefaultClipName.
  ///
  /// In en, this message translates to:
  /// **'Local recording'**
  String get recordingDefaultClipName;

  /// No description provided for @recordingPermissionDeniedError.
  ///
  /// In en, this message translates to:
  /// **'Microphone permission is required to record your voice.'**
  String get recordingPermissionDeniedError;

  /// No description provided for @openSettingsAction.
  ///
  /// In en, this message translates to:
  /// **'Open Settings'**
  String get openSettingsAction;

  /// No description provided for @recordingNoSpeechError.
  ///
  /// In en, this message translates to:
  /// **'Recording is too short or quiet. Move closer and try again.'**
  String get recordingNoSpeechError;

  /// No description provided for @recordingFailedError.
  ///
  /// In en, this message translates to:
  /// **'Could not record audio. Check microphone access and try again.'**
  String get recordingFailedError;

  /// No description provided for @importLoadingLabel.
  ///
  /// In en, this message translates to:
  /// **'Loading…'**
  String get importLoadingLabel;

  /// No description provided for @importAudioVideoLabel.
  ///
  /// In en, this message translates to:
  /// **'Import video or audio'**
  String get importAudioVideoLabel;

  /// No description provided for @replaceReferenceLabel.
  ///
  /// In en, this message translates to:
  /// **'Replace reference audio'**
  String get replaceReferenceLabel;

  /// No description provided for @savedVoiceLabel.
  ///
  /// In en, this message translates to:
  /// **'Saved voice'**
  String get savedVoiceLabel;

  /// No description provided for @clipDurationLabel.
  ///
  /// In en, this message translates to:
  /// **'  {seconds}s'**
  String clipDurationLabel(String seconds);

  /// No description provided for @removeReferenceTooltip.
  ///
  /// In en, this message translates to:
  /// **'Remove reference audio'**
  String get removeReferenceTooltip;

  /// No description provided for @removeReferenceTitle.
  ///
  /// In en, this message translates to:
  /// **'Remove reference audio?'**
  String get removeReferenceTitle;

  /// No description provided for @removeReferenceDetail.
  ///
  /// In en, this message translates to:
  /// **'Keep name & style and switch to the built-in voice.'**
  String get removeReferenceDetail;

  /// No description provided for @removeAction.
  ///
  /// In en, this message translates to:
  /// **'Remove'**
  String get removeAction;

  /// No description provided for @importNoSpeechError.
  ///
  /// In en, this message translates to:
  /// **'Choose a longer, clearer speech clip'**
  String get importNoSpeechError;

  /// No description provided for @importReadFailedError.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t read audio. Pick an audio or video file with speech.'**
  String get importReadFailedError;

  /// No description provided for @rolePreviewFailedHint.
  ///
  /// In en, this message translates to:
  /// **'Playback failed — tap waveform to retry'**
  String get rolePreviewFailedHint;

  /// No description provided for @cancelGenerationLabel.
  ///
  /// In en, this message translates to:
  /// **'Cancel generation'**
  String get cancelGenerationLabel;

  /// No description provided for @pausePlaybackLabel.
  ///
  /// In en, this message translates to:
  /// **'Pause playback'**
  String get pausePlaybackLabel;

  /// No description provided for @playThisLineLabel.
  ///
  /// In en, this message translates to:
  /// **'Play this line'**
  String get playThisLineLabel;

  /// No description provided for @cloningVoiceTitle.
  ///
  /// In en, this message translates to:
  /// **'Cloning Voice'**
  String get cloningVoiceTitle;

  /// No description provided for @trimVoiceTitle.
  ///
  /// In en, this message translates to:
  /// **'Trim Voice'**
  String get trimVoiceTitle;

  /// No description provided for @cancelProcessingAction.
  ///
  /// In en, this message translates to:
  /// **'Cancel'**
  String get cancelProcessingAction;

  /// No description provided for @trimHeading.
  ///
  /// In en, this message translates to:
  /// **'Select a clear speech clip'**
  String get trimHeading;

  /// No description provided for @trimSubheading.
  ///
  /// In en, this message translates to:
  /// **'Select one clear speaker. Up to 4.8 s of the clip is used as reference.'**
  String get trimSubheading;

  /// No description provided for @trimStartLabel.
  ///
  /// In en, this message translates to:
  /// **'Start'**
  String get trimStartLabel;

  /// No description provided for @trimEndLabel.
  ///
  /// In en, this message translates to:
  /// **'End'**
  String get trimEndLabel;

  /// No description provided for @trimEarlierTooltip.
  ///
  /// In en, this message translates to:
  /// **'Earlier 0.1s'**
  String get trimEarlierTooltip;

  /// No description provided for @trimLaterTooltip.
  ///
  /// In en, this message translates to:
  /// **'Later 0.1s'**
  String get trimLaterTooltip;

  /// No description provided for @trimPrevSegmentTooltip.
  ///
  /// In en, this message translates to:
  /// **'Previous segment'**
  String get trimPrevSegmentTooltip;

  /// No description provided for @trimNextSegmentTooltip.
  ///
  /// In en, this message translates to:
  /// **'Next segment'**
  String get trimNextSegmentTooltip;

  /// No description provided for @trimSelectedDuration.
  ///
  /// In en, this message translates to:
  /// **'Selected {seconds}s'**
  String trimSelectedDuration(String seconds);

  /// No description provided for @stopOriginalTooltip.
  ///
  /// In en, this message translates to:
  /// **'Stop original'**
  String get stopOriginalTooltip;

  /// No description provided for @playOriginalTooltip.
  ///
  /// In en, this message translates to:
  /// **'Play original'**
  String get playOriginalTooltip;

  /// No description provided for @voiceConsentLabel.
  ///
  /// In en, this message translates to:
  /// **'This is my voice, or I have permission to use it'**
  String get voiceConsentLabel;

  /// No description provided for @useThisClipAction.
  ///
  /// In en, this message translates to:
  /// **'Use this clip'**
  String get useThisClipAction;

  /// No description provided for @trimPlayError.
  ///
  /// In en, this message translates to:
  /// **'Playback failed. Please select another clip.'**
  String get trimPlayError;

  /// No description provided for @trimSeekError.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t load this segment. Try another position.'**
  String get trimSeekError;

  /// No description provided for @trimEnrollError.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t extract voice. Try a clearer solo speech clip.'**
  String get trimEnrollError;

  /// No description provided for @engineStatusCheckFailed.
  ///
  /// In en, this message translates to:
  /// **'Engine status check failed: {error}'**
  String engineStatusCheckFailed(String error);

  /// No description provided for @radioPresetLofiPiano.
  ///
  /// In en, this message translates to:
  /// **'Late-Night Piano · Lo-Fi'**
  String get radioPresetLofiPiano;

  /// No description provided for @radioPresetRainyJazz.
  ///
  /// In en, this message translates to:
  /// **'Rainy Night Jazz · Jazz'**
  String get radioPresetRainyJazz;

  /// No description provided for @radioPresetMorningFolk.
  ///
  /// In en, this message translates to:
  /// **'Morning Guitar · Folk'**
  String get radioPresetMorningFolk;

  /// No description provided for @radioPresetFocusAmbient.
  ///
  /// In en, this message translates to:
  /// **'Deep Focus · Ambient'**
  String get radioPresetFocusAmbient;

  /// No description provided for @radioPresetCityPop.
  ///
  /// In en, this message translates to:
  /// **'Sunset Synth · City Pop'**
  String get radioPresetCityPop;

  /// No description provided for @radioPresetTeaChamber.
  ///
  /// In en, this message translates to:
  /// **'Tea Room Strings · Chamber'**
  String get radioPresetTeaChamber;

  /// No description provided for @radioPresetIndieVocal.
  ///
  /// In en, this message translates to:
  /// **'Twilight Hum · Vocal'**
  String get radioPresetIndieVocal;

  /// No description provided for @radioPresetDefault.
  ///
  /// In en, this message translates to:
  /// **'Infinity FM'**
  String get radioPresetDefault;

  /// No description provided for @radioChooseChannelHint.
  ///
  /// In en, this message translates to:
  /// **'Choose radio channel or favorites'**
  String get radioChooseChannelHint;

  /// No description provided for @radioStageArrange.
  ///
  /// In en, this message translates to:
  /// **'Arrange'**
  String get radioStageArrange;

  /// No description provided for @radioStageRender.
  ///
  /// In en, this message translates to:
  /// **'Render'**
  String get radioStageRender;

  /// No description provided for @radioStageDecode.
  ///
  /// In en, this message translates to:
  /// **'Decode'**
  String get radioStageDecode;

  /// No description provided for @radioStatusIdle.
  ///
  /// In en, this message translates to:
  /// **'Tap play to start endless radio'**
  String get radioStatusIdle;

  /// No description provided for @radioStatusPaused.
  ///
  /// In en, this message translates to:
  /// **'Paused · tap to resume'**
  String get radioStatusPaused;

  /// No description provided for @radioStatusPlayingPreparing.
  ///
  /// In en, this message translates to:
  /// **'Radio playing'**
  String get radioStatusPlayingPreparing;

  /// No description provided for @radioStatusPlayingFavorite.
  ///
  /// In en, this message translates to:
  /// **'Playing saved WAV clip'**
  String get radioStatusPlayingFavorite;

  /// No description provided for @radioStatusLockedPlaying.
  ///
  /// In en, this message translates to:
  /// **'Playing pinned song'**
  String get radioStatusLockedPlaying;

  /// No description provided for @radioStatusLockedCompleted.
  ///
  /// In en, this message translates to:
  /// **'This take finished'**
  String get radioStatusLockedCompleted;

  /// No description provided for @radioStatusSavedClip.
  ///
  /// In en, this message translates to:
  /// **'Saved to local WAV'**
  String get radioStatusSavedClip;

  /// No description provided for @radioStatusSaveFailed.
  ///
  /// In en, this message translates to:
  /// **'No audio buffered to save yet'**
  String get radioStatusSaveFailed;

  /// No description provided for @radioStatusError.
  ///
  /// In en, this message translates to:
  /// **'Generation paused · tap play to retry'**
  String get radioStatusError;

  /// No description provided for @radioTuneTooltip.
  ///
  /// In en, this message translates to:
  /// **'Tune frequency'**
  String get radioTuneTooltip;

  /// No description provided for @radioSkipTooltip.
  ///
  /// In en, this message translates to:
  /// **'Next segment'**
  String get radioSkipTooltip;

  /// No description provided for @radioPlayTooltip.
  ///
  /// In en, this message translates to:
  /// **'Play radio'**
  String get radioPlayTooltip;

  /// No description provided for @radioPauseTooltip.
  ///
  /// In en, this message translates to:
  /// **'Pause radio'**
  String get radioPauseTooltip;

  /// No description provided for @radioStopGeneratingTooltip.
  ///
  /// In en, this message translates to:
  /// **'Cancel generation'**
  String get radioStopGeneratingTooltip;

  /// No description provided for @radioFavoriteTooltip.
  ///
  /// In en, this message translates to:
  /// **'Save last 30s as WAV'**
  String get radioFavoriteTooltip;

  /// No description provided for @radioLibraryTooltip.
  ///
  /// In en, this message translates to:
  /// **'Stations & favorites'**
  String get radioLibraryTooltip;

  /// No description provided for @radioTunePromptLabel.
  ///
  /// In en, this message translates to:
  /// **'Sound prompt'**
  String get radioTunePromptLabel;

  /// No description provided for @radioTunePromptHint.
  ///
  /// In en, this message translates to:
  /// **'Leave blank to use channel curation'**
  String get radioTunePromptHint;

  /// No description provided for @radioTuneBpmLabel.
  ///
  /// In en, this message translates to:
  /// **'Tempo (BPM)'**
  String get radioTuneBpmLabel;

  /// No description provided for @radioComposerTitle.
  ///
  /// In en, this message translates to:
  /// **'Composer'**
  String get radioComposerTitle;

  /// No description provided for @radioComposerGenerate.
  ///
  /// In en, this message translates to:
  /// **'Apply & Play'**
  String get radioComposerGenerate;

  /// No description provided for @radioComposerPlaybackSection.
  ///
  /// In en, this message translates to:
  /// **'Quality'**
  String get radioComposerPlaybackSection;

  /// No description provided for @radioStationCreateShort.
  ///
  /// In en, this message translates to:
  /// **'New'**
  String get radioStationCreateShort;

  /// No description provided for @radioBpmShortLabel.
  ///
  /// In en, this message translates to:
  /// **'Tempo'**
  String get radioBpmShortLabel;

  /// No description provided for @radioBpmResetShort.
  ///
  /// In en, this message translates to:
  /// **'Reset'**
  String get radioBpmResetShort;

  /// No description provided for @radioFmFrequencyLabel.
  ///
  /// In en, this message translates to:
  /// **'Frequency'**
  String get radioFmFrequencyLabel;

  /// No description provided for @radioBpmAutoTag.
  ///
  /// In en, this message translates to:
  /// **'Auto'**
  String get radioBpmAutoTag;

  /// No description provided for @radioBpmResetDefault.
  ///
  /// In en, this message translates to:
  /// **'Reset default'**
  String get radioBpmResetDefault;

  /// No description provided for @radioQualityI.
  ///
  /// In en, this message translates to:
  /// **'I Fast'**
  String get radioQualityI;

  /// No description provided for @radioQualityII.
  ///
  /// In en, this message translates to:
  /// **'II Balanced'**
  String get radioQualityII;

  /// No description provided for @radioQualityIII.
  ///
  /// In en, this message translates to:
  /// **'III Studio'**
  String get radioQualityIII;

  /// No description provided for @radioWriteLyricsEntry.
  ///
  /// In en, this message translates to:
  /// **'Write lyrics'**
  String get radioWriteLyricsEntry;

  /// No description provided for @radioStationCreateTitle.
  ///
  /// In en, this message translates to:
  /// **'New Station'**
  String get radioStationCreateTitle;

  /// No description provided for @radioStationEditTitle.
  ///
  /// In en, this message translates to:
  /// **'Edit Station'**
  String get radioStationEditTitle;

  /// No description provided for @radioStationCommitAction.
  ///
  /// In en, this message translates to:
  /// **'Save'**
  String get radioStationCommitAction;

  /// No description provided for @radioStationSaveAction.
  ///
  /// In en, this message translates to:
  /// **'Save'**
  String get radioStationSaveAction;

  /// No description provided for @radioStationPickFreeFreq.
  ///
  /// In en, this message translates to:
  /// **'Open frequency'**
  String get radioStationPickFreeFreq;

  /// No description provided for @radioStationPickFreeFreqHint.
  ///
  /// In en, this message translates to:
  /// **'Slide to pick a free slot · Occupied dots skipped'**
  String get radioStationPickFreeFreqHint;

  /// No description provided for @radioStationNameLabel.
  ///
  /// In en, this message translates to:
  /// **'Station name'**
  String get radioStationNameLabel;

  /// No description provided for @radioStationPaletteLabel.
  ///
  /// In en, this message translates to:
  /// **'Palette'**
  String get radioStationPaletteLabel;

  /// No description provided for @radioStationDescAndBpmLabel.
  ///
  /// In en, this message translates to:
  /// **'Sound prompt & tempo'**
  String get radioStationDescAndBpmLabel;

  /// No description provided for @radioStationRestoreDefault.
  ///
  /// In en, this message translates to:
  /// **'Restore default'**
  String get radioStationRestoreDefault;

  /// No description provided for @radioStationDelete.
  ///
  /// In en, this message translates to:
  /// **'Delete station'**
  String get radioStationDelete;

  /// No description provided for @radioStationCreateFooterHint.
  ///
  /// In en, this message translates to:
  /// **'Custom stations appear as ◉ on the FM dial. Long-press to edit or delete.'**
  String get radioStationCreateFooterHint;

  /// No description provided for @radioPaletteDustyRose.
  ///
  /// In en, this message translates to:
  /// **'Dusty Rose'**
  String get radioPaletteDustyRose;

  /// No description provided for @radioPaletteSlateMist.
  ///
  /// In en, this message translates to:
  /// **'Slate Mist'**
  String get radioPaletteSlateMist;

  /// No description provided for @radioPaletteSageAsh.
  ///
  /// In en, this message translates to:
  /// **'Sage Ash'**
  String get radioPaletteSageAsh;

  /// No description provided for @radioPaletteOatKhaki.
  ///
  /// In en, this message translates to:
  /// **'Oat Khaki'**
  String get radioPaletteOatKhaki;

  /// No description provided for @radioPaletteLilacSmoke.
  ///
  /// In en, this message translates to:
  /// **'Lilac Smoke'**
  String get radioPaletteLilacSmoke;

  /// No description provided for @radioPaletteTerracotta.
  ///
  /// In en, this message translates to:
  /// **'Terracotta'**
  String get radioPaletteTerracotta;

  /// No description provided for @radioPaletteCeladonPorcelain.
  ///
  /// In en, this message translates to:
  /// **'Celadon Porcelain'**
  String get radioPaletteCeladonPorcelain;

  /// No description provided for @radioPaletteIndigoInk.
  ///
  /// In en, this message translates to:
  /// **'Indigo Ink'**
  String get radioPaletteIndigoInk;

  /// No description provided for @radioStationeryTitleHint.
  ///
  /// In en, this message translates to:
  /// **'Title this lyric'**
  String get radioStationeryTitleHint;

  /// No description provided for @radioStationeryPlaceholder.
  ///
  /// In en, this message translates to:
  /// **'Leave blank lines naturally · Tap margin line to tag structure'**
  String get radioStationeryPlaceholder;

  /// No description provided for @radioSectionIntro.
  ///
  /// In en, this message translates to:
  /// **'Intro'**
  String get radioSectionIntro;

  /// No description provided for @radioSectionVerse.
  ///
  /// In en, this message translates to:
  /// **'Verse'**
  String get radioSectionVerse;

  /// No description provided for @radioSectionPreChorus.
  ///
  /// In en, this message translates to:
  /// **'Pre-chorus'**
  String get radioSectionPreChorus;

  /// No description provided for @radioSectionChorus.
  ///
  /// In en, this message translates to:
  /// **'Chorus'**
  String get radioSectionChorus;

  /// No description provided for @radioSectionBridge.
  ///
  /// In en, this message translates to:
  /// **'Bridge'**
  String get radioSectionBridge;

  /// No description provided for @radioSectionOutro.
  ///
  /// In en, this message translates to:
  /// **'Outro'**
  String get radioSectionOutro;

  /// No description provided for @radioSectionInterlude.
  ///
  /// In en, this message translates to:
  /// **'Interlude'**
  String get radioSectionInterlude;

  /// No description provided for @radioRemoveBlock.
  ///
  /// In en, this message translates to:
  /// **'Remove section'**
  String get radioRemoveBlock;

  /// No description provided for @radioLibraryArchiveTitle.
  ///
  /// In en, this message translates to:
  /// **'Archive'**
  String get radioLibraryArchiveTitle;

  /// No description provided for @radioTabSongs.
  ///
  /// In en, this message translates to:
  /// **'Songs'**
  String get radioTabSongs;

  /// No description provided for @radioTabLyrics.
  ///
  /// In en, this message translates to:
  /// **'Lyrics'**
  String get radioTabLyrics;

  /// No description provided for @radioSongsEmptyTitle.
  ///
  /// In en, this message translates to:
  /// **'No saved songs yet'**
  String get radioSongsEmptyTitle;

  /// No description provided for @radioSongsEmptyHint.
  ///
  /// In en, this message translates to:
  /// **'Tap the heart while listening to save local 48 kHz WAV audio.'**
  String get radioSongsEmptyHint;

  /// No description provided for @radioLyricsEmptyTitle.
  ///
  /// In en, this message translates to:
  /// **'No lyric drafts yet'**
  String get radioLyricsEmptyTitle;

  /// No description provided for @radioLyricsEmptyHint.
  ///
  /// In en, this message translates to:
  /// **'Open Write lyrics in Composer or tap + above.'**
  String get radioLyricsEmptyHint;

  /// No description provided for @radioLyricSongCount.
  ///
  /// In en, this message translates to:
  /// **'{count} songs'**
  String radioLyricSongCount(int count);

  /// No description provided for @radioLyricNoSongsYet.
  ///
  /// In en, this message translates to:
  /// **'Unrecorded'**
  String get radioLyricNoSongsYet;

  /// No description provided for @radioLyricBuiltinHint.
  ///
  /// In en, this message translates to:
  /// **'Starter draft · Tap to sing'**
  String get radioLyricBuiltinHint;

  /// No description provided for @radioLyricOriginTag.
  ///
  /// In en, this message translates to:
  /// **'“{title}”'**
  String radioLyricOriginTag(String title);

  /// No description provided for @radioBackToInstrumental.
  ///
  /// In en, this message translates to:
  /// **'Back to instrumental (keep drafts)'**
  String get radioBackToInstrumental;

  /// No description provided for @radioShowAllSongs.
  ///
  /// In en, this message translates to:
  /// **'Show all'**
  String get radioShowAllSongs;

  /// No description provided for @radioPlayingTag.
  ///
  /// In en, this message translates to:
  /// **'Playing'**
  String get radioPlayingTag;

  /// No description provided for @radioStudioSaveFailed.
  ///
  /// In en, this message translates to:
  /// **'Could not save; previous state restored'**
  String get radioStudioSaveFailed;

  /// No description provided for @radioThermalSevereHint.
  ///
  /// In en, this message translates to:
  /// **'Device warm · pacing next segment gently'**
  String get radioThermalSevereHint;

  /// No description provided for @radioThermalCriticalHint.
  ///
  /// In en, this message translates to:
  /// **'Device hot · prebuffer paused to cool down'**
  String get radioThermalCriticalHint;

  /// No description provided for @radioDeleteFavoriteTooltip.
  ///
  /// In en, this message translates to:
  /// **'Delete saved clip'**
  String get radioDeleteFavoriteTooltip;

  /// No description provided for @radioFavoritePlayFailed.
  ///
  /// In en, this message translates to:
  /// **'Could not play saved clip'**
  String get radioFavoritePlayFailed;

  /// No description provided for @benchmarkMusicIdleHeading.
  ///
  /// In en, this message translates to:
  /// **'Measure music flow on device'**
  String get benchmarkMusicIdleHeading;

  /// No description provided for @benchmarkMusicRtfDefinition.
  ///
  /// In en, this message translates to:
  /// **'Music RTF: seconds to generate 1 second of 48 kHz stereo audio. With 30% double-buffering, ≤ 0.70 enables seamless endless radio playback on this device.'**
  String get benchmarkMusicRtfDefinition;

  /// No description provided for @benchmarkMusicIdleMeta.
  ///
  /// In en, this message translates to:
  /// **'Runs a public 10s instrumental preset · Offline'**
  String get benchmarkMusicIdleMeta;

  /// No description provided for @benchmarkMusicTierSmoothDesc.
  ///
  /// In en, this message translates to:
  /// **'Seamless endless radio'**
  String get benchmarkMusicTierSmoothDesc;

  /// No description provided for @benchmarkMusicTierMarginalDesc.
  ///
  /// In en, this message translates to:
  /// **'Real-time capable'**
  String get benchmarkMusicTierMarginalDesc;

  /// No description provided for @benchmarkMusicTierSlowDesc.
  ///
  /// In en, this message translates to:
  /// **'Offline generation'**
  String get benchmarkMusicTierSlowDesc;

  /// No description provided for @deleteRoleConfirmDetailActive.
  ///
  /// In en, this message translates to:
  /// **'Will switch back to \"Natural\". This cannot be undone.'**
  String get deleteRoleConfirmDetailActive;

  /// No description provided for @deleteRoleConfirmDetail.
  ///
  /// In en, this message translates to:
  /// **'This cannot be undone.'**
  String get deleteRoleConfirmDetail;

  /// No description provided for @roleDesignExample1.
  ///
  /// In en, this message translates to:
  /// **'Young female, bright, playful'**
  String get roleDesignExample1;

  /// No description provided for @roleDesignExample2.
  ///
  /// In en, this message translates to:
  /// **'Mature male, deep, calm pace'**
  String get roleDesignExample2;

  /// No description provided for @roleDesignExample3.
  ///
  /// In en, this message translates to:
  /// **'Crisp female, brisk, clear'**
  String get roleDesignExample3;

  /// No description provided for @roleDesignExample4.
  ///
  /// In en, this message translates to:
  /// **'Young man, soft with gentle pauses'**
  String get roleDesignExample4;

  /// No description provided for @roleDesignExample5.
  ///
  /// In en, this message translates to:
  /// **'Deep female voice, slow and mysterious'**
  String get roleDesignExample5;

  /// No description provided for @roleDesignExample6.
  ///
  /// In en, this message translates to:
  /// **'Older storyteller, slightly raspy'**
  String get roleDesignExample6;

  /// No description provided for @roleDesignExample7.
  ///
  /// In en, this message translates to:
  /// **'Bright male voice, playful rhythm'**
  String get roleDesignExample7;

  /// No description provided for @roleDesignExample8.
  ///
  /// In en, this message translates to:
  /// **'Warm female late-night radio host'**
  String get roleDesignExample8;

  /// No description provided for @roleDesignExample9.
  ///
  /// In en, this message translates to:
  /// **'Cool female voice, measured diction'**
  String get roleDesignExample9;

  /// No description provided for @roleCloneExample1.
  ///
  /// In en, this message translates to:
  /// **'Fast pace, crisp and tight'**
  String get roleCloneExample1;

  /// No description provided for @roleCloneExample2.
  ///
  /// In en, this message translates to:
  /// **'Slightly brisk, bright tone'**
  String get roleCloneExample2;

  /// No description provided for @roleCloneExample3.
  ///
  /// In en, this message translates to:
  /// **'Warm, gentle, unhurried'**
  String get roleCloneExample3;

  /// No description provided for @benchmarkMusicResultExplainSmooth.
  ///
  /// In en, this message translates to:
  /// **'Generates 1 second of stereo music in {rtfText} seconds. Ready for seamless endless radio with 30% prebuffering.'**
  String benchmarkMusicResultExplainSmooth(String rtfText);

  /// No description provided for @benchmarkMusicResultExplainMarginal.
  ///
  /// In en, this message translates to:
  /// **'Generates 1 second of stereo music in {rtfText} seconds. Real-time capable; brief waits may occur between segments.'**
  String benchmarkMusicResultExplainMarginal(String rtfText);

  /// No description provided for @benchmarkMusicResultExplainSlow.
  ///
  /// In en, this message translates to:
  /// **'Generates 1 second of stereo music in {rtfText} seconds. Best suited for offline generation with prebuffer pauses.'**
  String benchmarkMusicResultExplainSlow(String rtfText);

  /// No description provided for @crashLoopRecoveryTitle.
  ///
  /// In en, this message translates to:
  /// **'Initialization stopped unexpectedly last time. Auto-loading is paused.'**
  String get crashLoopRecoveryTitle;

  /// No description provided for @crashLoopCopyReport.
  ///
  /// In en, this message translates to:
  /// **'Open diagnostics'**
  String get crashLoopCopyReport;

  /// No description provided for @crashLoopRetryInit.
  ///
  /// In en, this message translates to:
  /// **'Retry loading'**
  String get crashLoopRetryInit;

  /// No description provided for @radioPrevTooltip.
  ///
  /// In en, this message translates to:
  /// **'Previous'**
  String get radioPrevTooltip;

  /// No description provided for @radioResumeLastHint.
  ///
  /// In en, this message translates to:
  /// **'Last heard · Tap to resume instantly'**
  String get radioResumeLastHint;

  /// No description provided for @radioResumeCacheSubhint.
  ///
  /// In en, this message translates to:
  /// **'Cached {count} recent · Drag dot matrix to seek'**
  String radioResumeCacheSubhint(int count);

  /// No description provided for @radioRecentCacheEntry.
  ///
  /// In en, this message translates to:
  /// **'Recent cache ({count} · tap to favorite)'**
  String radioRecentCacheEntry(int count);

  /// No description provided for @radioPromoteFavoriteTooltip.
  ///
  /// In en, this message translates to:
  /// **'Save to favorites'**
  String get radioPromoteFavoriteTooltip;

  /// No description provided for @radioUpNextPreparingPct.
  ///
  /// In en, this message translates to:
  /// **'Arranging next · {pct}%'**
  String radioUpNextPreparingPct(int pct);

  /// No description provided for @radioUpNextPreparingStage.
  ///
  /// In en, this message translates to:
  /// **'Arranging next · {stage}'**
  String radioUpNextPreparingStage(String stage);

  /// No description provided for @radioUpNextReadyTap.
  ///
  /// In en, this message translates to:
  /// **'Next track ready · Tap to play ›'**
  String get radioUpNextReadyTap;

  /// No description provided for @radioSharePosterTooltip.
  ///
  /// In en, this message translates to:
  /// **'Share radio poster'**
  String get radioSharePosterTooltip;

  /// No description provided for @radioImportPosterTooltip.
  ///
  /// In en, this message translates to:
  /// **'Import radio poster'**
  String get radioImportPosterTooltip;

  /// No description provided for @radioShareTrackTitle.
  ///
  /// In en, this message translates to:
  /// **'Send a Portable Radio'**
  String get radioShareTrackTitle;

  /// No description provided for @radioShareStationTitle.
  ///
  /// In en, this message translates to:
  /// **'Share Custom Radio'**
  String get radioShareStationTitle;

  /// No description provided for @radioShareActionPoster.
  ///
  /// In en, this message translates to:
  /// **'Share poster'**
  String get radioShareActionPoster;

  /// No description provided for @radioShareActionSaveGallery.
  ///
  /// In en, this message translates to:
  /// **'Save to gallery'**
  String get radioShareActionSaveGallery;

  /// No description provided for @radioShareActionWav.
  ///
  /// In en, this message translates to:
  /// **'Share .wav'**
  String get radioShareActionWav;

  /// No description provided for @radioShareDecoderHint.
  ///
  /// In en, this message translates to:
  /// **'Recipients can open this image in Bellbird to replay the exact recipe offline on NPU.'**
  String get radioShareDecoderHint;

  /// No description provided for @radioShareOverCapacityTitle.
  ///
  /// In en, this message translates to:
  /// **'Lyrics exceed the perforated grille capacity'**
  String get radioShareOverCapacityTitle;

  /// No description provided for @radioShareOverCapacityDetail.
  ///
  /// In en, this message translates to:
  /// **'Compressed payload needs {requiredBytes} B (limit {maxBytes} B at T2 88×40). No dots are shrunk and nothing is silently truncated.'**
  String radioShareOverCapacityDetail(int requiredBytes, int maxBytes);

  /// No description provided for @radioShareFieldTooLongTitle.
  ///
  /// In en, this message translates to:
  /// **'Field exceeds character limit'**
  String get radioShareFieldTooLongTitle;

  /// No description provided for @radioShareFieldTooLongDetail.
  ///
  /// In en, this message translates to:
  /// **'{fieldName} has {actualChars} characters (limit {maxChars}). Shorten it and try again — nothing is silently truncated.'**
  String radioShareFieldTooLongDetail(
    String fieldName,
    int actualChars,
    int maxChars,
  );

  /// No description provided for @radioShareFieldTitle.
  ///
  /// In en, this message translates to:
  /// **'Title'**
  String get radioShareFieldTitle;

  /// No description provided for @radioShareFieldStationName.
  ///
  /// In en, this message translates to:
  /// **'Station name'**
  String get radioShareFieldStationName;

  /// No description provided for @radioShareFieldCaption.
  ///
  /// In en, this message translates to:
  /// **'Description'**
  String get radioShareFieldCaption;

  /// No description provided for @radioShareFieldLyrics.
  ///
  /// In en, this message translates to:
  /// **'Lyrics'**
  String get radioShareFieldLyrics;

  /// No description provided for @radioShareWithoutLyricsAction.
  ///
  /// In en, this message translates to:
  /// **'Share station recipe without lyrics'**
  String get radioShareWithoutLyricsAction;

  /// No description provided for @radioShareRestoreLyricsAction.
  ///
  /// In en, this message translates to:
  /// **'Include lyrics'**
  String get radioShareRestoreLyricsAction;

  /// No description provided for @radioShareSavedGallerySnack.
  ///
  /// In en, this message translates to:
  /// **'Radio poster saved to Pictures/Bellbird'**
  String get radioShareSavedGallerySnack;

  /// No description provided for @radioShareSavedFallbackSnack.
  ///
  /// In en, this message translates to:
  /// **'Opened share sheet to save poster'**
  String get radioShareSavedFallbackSnack;

  /// No description provided for @radioShareFailedSnack.
  ///
  /// In en, this message translates to:
  /// **'Could not export radio poster'**
  String get radioShareFailedSnack;

  /// No description provided for @radioShareWavFailedSnack.
  ///
  /// In en, this message translates to:
  /// **'Could not share .wav clip'**
  String get radioShareWavFailedSnack;

  /// No description provided for @radioImportFailedSnack.
  ///
  /// In en, this message translates to:
  /// **'No valid Bellbird radio grille found in that image'**
  String get radioImportFailedSnack;

  /// No description provided for @radioImportQueueBusySnack.
  ///
  /// In en, this message translates to:
  /// **'Import queue is busy — please try again in a moment'**
  String get radioImportQueueBusySnack;

  /// No description provided for @radioImportConfirmTitle.
  ///
  /// In en, this message translates to:
  /// **'Punch Recipe Decoded'**
  String get radioImportConfirmTitle;

  /// No description provided for @radioImportFreqAvailable.
  ///
  /// In en, this message translates to:
  /// **'FM {freq} · Ready to save'**
  String radioImportFreqAvailable(String freq);

  /// No description provided for @radioImportFreqRelocated.
  ///
  /// In en, this message translates to:
  /// **'FM {origFreq} busy · Auto-placed at FM {nextFreq}'**
  String radioImportFreqRelocated(String origFreq, String nextFreq);

  /// No description provided for @radioImportPlayNowAction.
  ///
  /// In en, this message translates to:
  /// **'Import & regenerate on NPU'**
  String get radioImportPlayNowAction;

  /// No description provided for @radioImportSaveOnlyAction.
  ///
  /// In en, this message translates to:
  /// **'Save station & lyrics only'**
  String get radioImportSaveOnlyAction;

  /// No description provided for @radioImportSavedSnack.
  ///
  /// In en, this message translates to:
  /// **'Imported into your radio dial and lyric notebook'**
  String get radioImportSavedSnack;

  /// No description provided for @radioImportStationSavedLyricsFailedSnack.
  ///
  /// In en, this message translates to:
  /// **'Station imported, but lyrics could not be saved (notebook full or write failed)'**
  String get radioImportStationSavedLyricsFailedSnack;

  /// No description provided for @radioImportLyricsLabel.
  ///
  /// In en, this message translates to:
  /// **'Lyrics'**
  String get radioImportLyricsLabel;

  /// No description provided for @radioImportNoLyricsHint.
  ///
  /// In en, this message translates to:
  /// **'Instrumental station recipe'**
  String get radioImportNoLyricsHint;

  /// No description provided for @radioImportTierBadge.
  ///
  /// In en, this message translates to:
  /// **'T{tier} · {cols}×{rows} · RS-ECC'**
  String radioImportTierBadge(int tier, int cols, int rows);

  /// No description provided for @radioPosterScanCaption.
  ///
  /// In en, this message translates to:
  /// **'OFFLINE NPU · SCAN TO REPLAY'**
  String get radioPosterScanCaption;

  /// No description provided for @radioPosterScanStationCaption.
  ///
  /// In en, this message translates to:
  /// **'PUNCH MATRIX · RS-ECC'**
  String get radioPosterScanStationCaption;

  /// No description provided for @radioPosterOnAirBadge.
  ///
  /// In en, this message translates to:
  /// **'ON AIR'**
  String get radioPosterOnAirBadge;

  /// No description provided for @settingsImportPosterTitle.
  ///
  /// In en, this message translates to:
  /// **'Import Radio Poster'**
  String get settingsImportPosterTitle;

  /// No description provided for @settingsImportPosterSubtitle.
  ///
  /// In en, this message translates to:
  /// **'Decode recipe from photo library'**
  String get settingsImportPosterSubtitle;

  /// No description provided for @radioWriteSongTitle.
  ///
  /// In en, this message translates to:
  /// **'Write a song'**
  String get radioWriteSongTitle;

  /// No description provided for @radioStartSingingAction.
  ///
  /// In en, this message translates to:
  /// **'Start singing'**
  String get radioStartSingingAction;

  /// No description provided for @radioGuideVerseHint.
  ///
  /// In en, this message translates to:
  /// **'Set the scene and mood…'**
  String get radioGuideVerseHint;

  /// No description provided for @radioGuideChorusHint.
  ///
  /// In en, this message translates to:
  /// **'The hook you want sung…'**
  String get radioGuideChorusHint;

  /// No description provided for @radioAddIntroAction.
  ///
  /// In en, this message translates to:
  /// **'+ Intro'**
  String get radioAddIntroAction;

  /// No description provided for @radioAddVerseAction.
  ///
  /// In en, this message translates to:
  /// **'+ Verse'**
  String get radioAddVerseAction;

  /// No description provided for @radioAddPreChorusAction.
  ///
  /// In en, this message translates to:
  /// **'+ Pre-chorus'**
  String get radioAddPreChorusAction;

  /// No description provided for @radioAddChorusAction.
  ///
  /// In en, this message translates to:
  /// **'+ Chorus'**
  String get radioAddChorusAction;

  /// No description provided for @radioAddBridgeAction.
  ///
  /// In en, this message translates to:
  /// **'+ Bridge'**
  String get radioAddBridgeAction;

  /// No description provided for @radioAddInterludeAction.
  ///
  /// In en, this message translates to:
  /// **'+ Interlude'**
  String get radioAddInterludeAction;

  /// No description provided for @radioAddOutroAction.
  ///
  /// In en, this message translates to:
  /// **'+ Outro'**
  String get radioAddOutroAction;

  /// No description provided for @radioOnboardingPickTitle.
  ///
  /// In en, this message translates to:
  /// **'Pick a station first'**
  String get radioOnboardingPickTitle;

  /// No description provided for @radioOnboardingSelectedTag.
  ///
  /// In en, this message translates to:
  /// **'Selected'**
  String get radioOnboardingSelectedTag;

  /// No description provided for @radioOnboardingLoadStation.
  ///
  /// In en, this message translates to:
  /// **'Load station'**
  String get radioOnboardingLoadStation;

  /// No description provided for @radioThermalCooldownBlocked.
  ///
  /// In en, this message translates to:
  /// **'Device warm · Cooling down'**
  String get radioThermalCooldownBlocked;

  /// No description provided for @radioThermalSwitchCached.
  ///
  /// In en, this message translates to:
  /// **'Switch to cached station'**
  String get radioThermalSwitchCached;

  /// No description provided for @radioLyricEstimateDuration.
  ///
  /// In en, this message translates to:
  /// **'~{duration}'**
  String radioLyricEstimateDuration(String duration);

  /// No description provided for @radioLyricEstimateOverCapacity.
  ///
  /// In en, this message translates to:
  /// **'~{duration} · lyrics too long'**
  String radioLyricEstimateOverCapacity(String duration);

  /// No description provided for @radioLyricEstimateOverCombinedBudget.
  ///
  /// In en, this message translates to:
  /// **'~{duration} · prompt + lyrics too long'**
  String radioLyricEstimateOverCombinedBudget(String duration);

  /// No description provided for @radioPromptBudgetOverWarning.
  ///
  /// In en, this message translates to:
  /// **'Sound description is long and may be trimmed'**
  String get radioPromptBudgetOverWarning;

  /// No description provided for @radioCombinedTextBudgetWarning.
  ///
  /// In en, this message translates to:
  /// **'Description and lyrics exceed the combined limit and may be trimmed'**
  String get radioCombinedTextBudgetWarning;

  /// No description provided for @radioLyricLiveAudioPlayingHint.
  ///
  /// In en, this message translates to:
  /// **'{station} playing · keep writing'**
  String radioLyricLiveAudioPlayingHint(String station);

  /// No description provided for @radioPinLyricResingTooltip.
  ///
  /// In en, this message translates to:
  /// **'Pin lyric to re-sing'**
  String get radioPinLyricResingTooltip;

  /// No description provided for @radioLockLyricTooltip.
  ///
  /// In en, this message translates to:
  /// **'Lock this song'**
  String get radioLockLyricTooltip;

  /// No description provided for @radioUnlockLyricTooltip.
  ///
  /// In en, this message translates to:
  /// **'Unlock to radio'**
  String get radioUnlockLyricTooltip;

  /// No description provided for @radioLyricDraftTag.
  ///
  /// In en, this message translates to:
  /// **'Draft'**
  String get radioLyricDraftTag;

  /// No description provided for @radioLyricCloseDialogTitle.
  ///
  /// In en, this message translates to:
  /// **'Save as draft?'**
  String get radioLyricCloseDialogTitle;

  /// No description provided for @radioLyricCloseDialogHint.
  ///
  /// In en, this message translates to:
  /// **'Drafts stay private in your notebook and won\'t play on radio'**
  String get radioLyricCloseDialogHint;

  /// No description provided for @radioLyricSaveAsDraft.
  ///
  /// In en, this message translates to:
  /// **'Save as Draft'**
  String get radioLyricSaveAsDraft;

  /// No description provided for @radioLyricDiscardAction.
  ///
  /// In en, this message translates to:
  /// **'Delete'**
  String get radioLyricDiscardAction;

  /// No description provided for @closeTooltip.
  ///
  /// In en, this message translates to:
  /// **'Close'**
  String get closeTooltip;

  /// No description provided for @radioDeleteLyricTooltip.
  ///
  /// In en, this message translates to:
  /// **'Delete lyrics'**
  String get radioDeleteLyricTooltip;

  /// No description provided for @radioWaveformSemantics.
  ///
  /// In en, this message translates to:
  /// **'Audio waveform'**
  String get radioWaveformSemantics;

  /// No description provided for @readingLanguageSheetTitle.
  ///
  /// In en, this message translates to:
  /// **'Reading Language'**
  String get readingLanguageSheetTitle;

  /// No description provided for @readingLanguageTooltip.
  ///
  /// In en, this message translates to:
  /// **'Switch reading language'**
  String get readingLanguageTooltip;

  /// No description provided for @readingLanguageFallbackNotice.
  ///
  /// In en, this message translates to:
  /// **'Current model doesn\'t support {unsupportedLang}. Switched to {fallbackLang}.'**
  String readingLanguageFallbackNotice(
    String unsupportedLang,
    String fallbackLang,
  );

  /// No description provided for @modelInfoLanguagesLabel.
  ///
  /// In en, this message translates to:
  /// **'Languages'**
  String get modelInfoLanguagesLabel;

  /// No description provided for @modelLanguageCount.
  ///
  /// In en, this message translates to:
  /// **'{count} languages'**
  String modelLanguageCount(int count);

  /// No description provided for @readingLanguageCountSummary.
  ///
  /// In en, this message translates to:
  /// **'Current model supports {count} languages'**
  String readingLanguageCountSummary(int count);

  /// No description provided for @unlistedLanguageCustomHint.
  ///
  /// In en, this message translates to:
  /// **'No built-in sample for {language} yet. Enter custom text to preview.'**
  String unlistedLanguageCustomHint(String language);

  /// No description provided for @unlistedLanguageCustomAction.
  ///
  /// In en, this message translates to:
  /// **'Enter text'**
  String get unlistedLanguageCustomAction;

  /// No description provided for @radioMyFavoritesTitle.
  ///
  /// In en, this message translates to:
  /// **'My Favorites'**
  String get radioMyFavoritesTitle;

  /// No description provided for @radioStationPlaylistSection.
  ///
  /// In en, this message translates to:
  /// **'Station playlist'**
  String get radioStationPlaylistSection;

  /// No description provided for @radioNowPlayingBadge.
  ///
  /// In en, this message translates to:
  /// **'Now playing'**
  String get radioNowPlayingBadge;

  /// No description provided for @radioPlaylistPausedBadge.
  ///
  /// In en, this message translates to:
  /// **'Paused'**
  String get radioPlaylistPausedBadge;

  /// No description provided for @radioPlaylistLiveTag.
  ///
  /// In en, this message translates to:
  /// **'Just now'**
  String get radioPlaylistLiveTag;

  /// No description provided for @radioPlaylistCacheNote.
  ///
  /// In en, this message translates to:
  /// **'Unsaved tracks auto-cache up to the latest 24'**
  String get radioPlaylistCacheNote;

  /// No description provided for @radioPlaylistEmptyHint.
  ///
  /// In en, this message translates to:
  /// **'No tracks played on this station yet'**
  String get radioPlaylistEmptyHint;

  /// No description provided for @radioPlaylistBackTooltip.
  ///
  /// In en, this message translates to:
  /// **'Back to playlist'**
  String get radioPlaylistBackTooltip;

  /// No description provided for @radioUnfavoriteTrackTooltip.
  ///
  /// In en, this message translates to:
  /// **'Remove favorite'**
  String get radioUnfavoriteTrackTooltip;

  /// No description provided for @radioPlaylistTrackCount.
  ///
  /// In en, this message translates to:
  /// **'{count} tracks'**
  String radioPlaylistTrackCount(int count);
}

class _AppLocalizationsDelegate
    extends LocalizationsDelegate<AppLocalizations> {
  const _AppLocalizationsDelegate();

  @override
  Future<AppLocalizations> load(Locale locale) {
    return SynchronousFuture<AppLocalizations>(lookupAppLocalizations(locale));
  }

  @override
  bool isSupported(Locale locale) =>
      <String>['en', 'es', 'th', 'zh'].contains(locale.languageCode);

  @override
  bool shouldReload(_AppLocalizationsDelegate old) => false;
}

AppLocalizations lookupAppLocalizations(Locale locale) {
  // Lookup logic when only language code is specified.
  switch (locale.languageCode) {
    case 'en':
      return AppLocalizationsEn();
    case 'es':
      return AppLocalizationsEs();
    case 'th':
      return AppLocalizationsTh();
    case 'zh':
      return AppLocalizationsZh();
  }

  throw FlutterError(
    'AppLocalizations.delegate failed to load unsupported locale "$locale". This is likely '
    'an issue with the localizations generation tool. Please file an issue '
    'on GitHub with a reproducible sample app and the gen-l10n configuration '
    'that was used.',
  );
}
