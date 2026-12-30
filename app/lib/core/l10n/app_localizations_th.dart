// ignore: unused_import
import 'package:intl/intl.dart' as intl;

import 'app_localizations.dart';

// ignore_for_file: type=lint

/// The translations for Thai (`th`).
class AppLocalizationsTh extends AppLocalizations {
  AppLocalizationsTh([String locale = 'th']) : super(locale);

  @override
  String get voiceTitleNatural => 'ธรรมชาติ';

  @override
  String get voiceTitleBrisk => 'กระฉับกระเฉง';

  @override
  String get voiceTitleFastCrisp => 'เร็วและชัดเจน';

  @override
  String get voiceTitleCalmLow => 'สงบทุ้มลึก';

  @override
  String get voiceTitleWarmGentle => 'อบอุ่นอ่อนโยน';

  @override
  String copyRoleName(String name) {
    return '$name (สำเนา)';
  }

  @override
  String newRoleName(int index) {
    return 'บทบาทใหม่ $index';
  }

  @override
  String get customPassageTitle => 'ข้อความกำหนดเอง';

  @override
  String get npuActiveTooltip => 'เร่งความเร็วด้วย NPU';

  @override
  String get cpuActiveTooltip => 'ทำงานบน CPU';

  @override
  String get systemSettingsTooltip => 'ตั้งค่าเสียงและระบบ';

  @override
  String get modelInfoTooltip => 'ข้อมูลเสียงและโมเดล';

  @override
  String get modelInfoTitle => 'ข้อมูลเสียงและโมเดล';

  @override
  String get modelInfoActiveVoiceLabel => 'เสียงที่ใช้อยู่';

  @override
  String get modelInfoActiveModelLabel => 'โมเดลที่ใช้อยู่';

  @override
  String get modelInfoLocalModelFallback => 'โมเดลในเครื่อง';

  @override
  String get modelInfoBackendLabel => 'หน่วยประมวลผล';

  @override
  String get modelInfoSingleVoiceNote =>
      'โมเดลนี้มีเสียงในตัว 1 เสียงและไม่รองรับการโคลนเสียง เปลี่ยนเป็นโมเดลอื่นเพื่อใช้หลายบทบาทและการโคลนเสียง';

  @override
  String get modelInfoSingleVoiceCloningUnavailableNote =>
      'โมเดลนี้มีเสียงในตัว 1 เสียง ขณะนี้ยังไม่สามารถจัดการบทบาทในเซสชันนี้ได้ กรุณาเปลี่ยนโมเดลหรือลองอีกครั้งภายหลัง';

  @override
  String get modelInfoMusicNote =>
      'โมเดลนี้สร้างเพลงแบบออฟไลน์และไม่สามารถตั้งเป็นเอนจินอ่านออกเสียง (TTS) ของระบบได้';

  @override
  String get modelInfoSwitchModelBtn => 'เปลี่ยนโมเดล';

  @override
  String get chooseRoleHint => 'เลือกบทบาท';

  @override
  String get chooseVoiceHint => 'เลือกเสียง';

  @override
  String get missingModelDefaultError => 'ไม่พบโมเดลในตัว (.qtts)';

  @override
  String missingModelNotice(String msg) {
    return '$msg · ติดตั้งแพ็กเกจโมเดลหรือวางไฟล์ .qtts ในโฟลเดอร์ models/';
  }

  @override
  String get modelSelectTitle => 'เลือกโมเดล';

  @override
  String get modelSelectSubtitle =>
      'ยังไม่ได้ติดตั้งโมเดล เลือกหนึ่งรายการเพื่อเริ่มต้น';

  @override
  String get modelManageSubtitle => 'สลับหรือดาวน์โหลดโมเดลบนอุปกรณ์';

  @override
  String get modelInstalledSection => 'ติดตั้งแล้ว';

  @override
  String get modelAvailableSection => 'พร้อมดาวน์โหลด';

  @override
  String get modelCapVoiceClone => 'โคลนเสียง';

  @override
  String get modelCapMusicGen => 'สร้างดนตรี';

  @override
  String get modelComingSoon => 'เร็ว ๆ นี้';

  @override
  String get modelInstalledTag => 'ติดตั้งแล้ว';

  @override
  String get modelActiveTag => 'กำลังใช้งาน';

  @override
  String get modelPendingRestartTag => 'มีผลเมื่อรีสตาร์ท';

  @override
  String get modelGetAction => 'รับ';

  @override
  String get modelSourceTitle => 'แหล่งดาวน์โหลด';

  @override
  String get modelSourceCn => 'มิเรอร์จีน';

  @override
  String get modelSourceIntl => 'สากล';

  @override
  String get modelSourceLocal => 'ไฟล์ในเครื่อง';

  @override
  String get modelSourceCnHint => 'ModelScope China · modelscope.cn';

  @override
  String get modelSourceIntlHint => 'Hugging Face · huggingface.co';

  @override
  String get modelSourceLocalHint =>
      'เลือกไฟล์ .bbpack หรือ .qtts (รวมถึงโฟลเดอร์ Downloads) หรือนำเข้าทั้งโฟลเดอร์';

  @override
  String get modelCtaCn => 'ดาวน์โหลดจากมิเรอร์จีน';

  @override
  String get modelCtaIntl => 'ดาวน์โหลดจากแหล่งสากล';

  @override
  String get modelCtaLocal => 'เลือกไฟล์โมเดล (.bbpack / .qtts)';

  @override
  String get modelImportFileBtn => 'นำเข้าไฟล์โมเดล (.bbpack / .qtts)';

  @override
  String get modelImportFolderSecondaryBtn => 'หรือนำเข้าทั้งโฟลเดอร์';

  @override
  String get modelImportFolderBtn => 'นำเข้าโมเดลจากโฟลเดอร์';

  @override
  String get modelRecheckLink => 'ติดตั้งแล้ว? ตรวจสอบอีกครั้ง';

  @override
  String get modelRecheckingLabel => 'กำลังตรวจสอบ…';

  @override
  String get modelStageDownload => 'ดาวน์โหลด';

  @override
  String get modelStageExtractVerify => 'ตรวจสอบและแตกไฟล์';

  @override
  String get modelStageInit => 'โหลดเอนจิน';

  @override
  String get modelStageDownloadingStatus => 'กำลังดาวน์โหลดแพ็กเกจ (1/3)';

  @override
  String get modelStageVerifyingStatus => 'กำลังตรวจสอบความถูกต้อง… (2/3)';

  @override
  String get modelStageExtractingStatus => 'กำลังแตกไฟล์และตรวจสอบ (2/3)';

  @override
  String get modelStageInitializingStatus => 'กำลังโหลดเอนจิน… (3/3)';

  @override
  String get modelStageCompletedStatus => 'เสร็จสมบูรณ์';

  @override
  String get modelStageInitFailedStatus => 'โหลดเอนจินไม่สำเร็จ';

  @override
  String get modelStageFailedStatus => 'ดาวน์โหลดไม่สำเร็จ';

  @override
  String get modelStageCancelledStatus => 'ยกเลิกการดาวน์โหลดแล้ว';

  @override
  String get modelCancelDownloadBtn => 'ยกเลิก';

  @override
  String get modelImportStageRead => 'อ่านไฟล์นำเข้า';

  @override
  String get modelImportStageVerifyExtract => 'ตรวจสอบและแตกไฟล์';

  @override
  String get modelImportFailedStatus => 'นำเข้าไม่สำเร็จ';

  @override
  String get modelImportCancelledStatus => 'ยกเลิกการนำเข้าแล้ว';

  @override
  String get modelCancelImportBtn => 'ยกเลิกการนำเข้า';

  @override
  String get modelImportingLabel => 'กำลังนำเข้า…';

  @override
  String get modelImportCopyingLabel => 'กำลังอ่านแพ็กเกจ…';

  @override
  String get modelImportVerifyingLabel => 'กำลังตรวจสอบแพ็กเกจ…';

  @override
  String get modelImportInstallingLabel => 'กำลังติดตั้งโมเดล…';

  @override
  String get modelImportInitializingLabel => 'กำลังโหลดเอนจิน…';

  @override
  String modelImportSuccessSnack(int count) {
    return 'นำเข้าแล้ว $count โมเดล';
  }

  @override
  String get modelImportEmptySnack =>
      'ไม่พบโมเดล .bbpack หรือ .qtts ที่ถูกต้องในโฟลเดอร์นั้น';

  @override
  String get modelImportFailedSnack =>
      'นำเข้าโมเดลไม่สำเร็จ กรุณาตรวจสอบไฟล์แล้วลองใหม่';

  @override
  String get modelUpdateRequiredNotice =>
      'อัปเดตแอป bellbird เพื่อใช้งานโมเดลนี้';

  @override
  String get modelVersionUnknownNotice =>
      'ไม่สามารถตรวจสอบเวอร์ชันแอปได้ กรุณาตรวจสอบใหม่หรืออัปเดต bellbird';

  @override
  String get modelVersionRecheckBtn => 'ตรวจสอบเวอร์ชันแอปอีกครั้ง';

  @override
  String get modelSourceUnpublishedNotice =>
      'ยังไม่เผยแพร่บนแหล่งนี้ กรุณาเปลี่ยนแหล่งหรือนำเข้าไฟล์ .bbpack ในเครื่อง';

  @override
  String get modelDeleteTooltip => 'ลบโมเดล';

  @override
  String get modelDeleteConfirmTitle => 'ลบโมเดลนี้หรือไม่?';

  @override
  String modelDeleteConfirmBody(String name) {
    return 'ลบ \"$name\" ออกจากพื้นที่จัดเก็บเพื่อคืนพื้นที่ว่าง';
  }

  @override
  String get modelDeleteActiveWarning =>
      'โมเดลนี้กำลังใช้งานอยู่ การลบจะมีผลหลังจากเปลี่ยนโมเดลหรือรีสตาร์ทแอป';

  @override
  String get modelDeleteConfirmBtn => 'ลบ';

  @override
  String get modelDeletedSnack => 'ลบโมเดลแล้ว';

  @override
  String get modelDeleteFailedSnack => 'ลบโมเดลไม่สำเร็จ';

  @override
  String get modelIncompatibleUpdateRequired => 'ต้องอัปเดตแอป';

  @override
  String get modelIncompatibleArch => 'ชิปไม่รองรับ';

  @override
  String get modelIncompatibleUntrustedSignature => 'ลายเซ็นไม่น่าเชื่อถือ';

  @override
  String get modelIncompatibleGeneric => 'ไม่รองรับ';

  @override
  String get modelErrorArchIncompatible =>
      'โมเดลนี้ไม่ตรงกับสถาปัตยกรรมชิปของอุปกรณ์คุณ';

  @override
  String get modelErrorUntrustedSignature =>
      'ตรวจสอบลายเซ็นแพ็กเกจโมเดลไม่ผ่าน';

  @override
  String get modelErrorInsufficientStorage =>
      'พื้นที่จัดเก็บไม่เพียงพอสำหรับติดตั้งโมเดลนี้';

  @override
  String get modelErrorFileTooLarge => 'ไฟล์โมเดลมีขนาดเกินขีดจำกัดที่อนุญาต';

  @override
  String get modelErrorSha256Mismatch =>
      'ตรวจสอบความถูกต้องของโมเดล (SHA-256) ไม่ผ่าน กรุณาลองใหม่';

  @override
  String get modelErrorConflictWithFile => 'มีไฟล์โมเดลชื่อซ้ำอยู่แล้ว';

  @override
  String get modelDownloadSuccessSnack => 'ดาวน์โหลดโมเดลเสร็จแล้ว';

  @override
  String get modelUpdateAction => 'อัปเดต';

  @override
  String get modelUpdateSuccessSnack => 'อัปเดตโมเดลแล้ว';

  @override
  String get modelDownloadFailedSnack =>
      'ดาวน์โหลดไม่สำเร็จ กรุณาลองใหม่หรือเปลี่ยนแหล่งดาวน์โหลด';

  @override
  String get modelSavedNeedsRestartSnack =>
      'บันทึกไฟล์โมเดลแล้ว กรุณารีสตาร์ทหรือตรวจสอบความเข้ากันได้ของชิป';

  @override
  String get modelSelectedRestartSnack =>
      'เลือกเป็นโมเดลเริ่มต้นแล้ว รีสตาร์ทแอปเพื่อสลับใช้งาน';

  @override
  String get modelSelectedActiveSnack => 'เปลี่ยนโมเดลแล้ว';

  @override
  String get modelSelectFailedSnack =>
      'ไม่สามารถเลือกโมเดลได้ กรุณาตรวจสอบว่าไฟล์ยังมีอยู่';

  @override
  String get modelGuideStillMissingSnack =>
      'ยังไม่พบโมเดลที่รองรับ กรุณาตรวจสอบการติดตั้ง';

  @override
  String get chipUnknownFallbackName => 'ชิปเซ็ตนี้';

  @override
  String get chipUnsupportedTitle => 'ยังไม่รองรับชิปเซ็ตนี้';

  @override
  String chipUnsupportedV69NoW4a16(String chip) {
    return 'ชิปเซ็ตนี้ ($chip) ไม่มีคำสั่ง NPU แบบ W4A16 ที่จำเป็นสำหรับโมเดลเสียงบนอุปกรณ์ จึงปิดการดาวน์โหลดเพื่อป้องกันการเปลืองอินเทอร์เน็ตและพื้นที่ 1.6 GB';
  }

  @override
  String chipUnsupportedMediatekNpuClosed(String chip) {
    return 'NPU ของชิปเซ็ตนี้ ($chip) ยังไม่เปิดให้แอปภายนอกใช้งาน จึงไม่สามารถเปิดการเร่งความเร็ว NPU ได้ เราวางแผนจะรองรับชิป Dimensity รุ่นเรือธงผ่าน Vulkan GPU ในภายหลัง';
  }

  @override
  String chipUnsupportedGeneric(String chip) {
    return 'ขณะนี้ bellbird รองรับเฉพาะ Qualcomm Snapdragon NPU ที่เร่งความเร็ว W4A16 ในตัวเท่านั้น ไม่รองรับ $chip จึงปิดการดาวน์โหลดเพื่อป้องกันการเปลืองอินเทอร์เน็ตและพื้นที่ 1.6 GB';
  }

  @override
  String get chipDetectedLabel => 'ชิปที่ตรวจพบ';

  @override
  String get chipSupportedRangeLabel => 'รุ่นที่รองรับ';

  @override
  String get chipSupportedRangeValue =>
      'Snapdragon 8 Elite Gen 6 (v85) · 8 Elite Gen 5 (v81) · 8 Elite (v79) · 8 Gen 3 (v75) · 8 Gen 2 (v73)';

  @override
  String get chipViewSupportedDevicesBtn => 'ดูอุปกรณ์ที่รองรับและความคืบหน้า';

  @override
  String get chipRequestDeviceBtn => 'ส่งคำขอรองรับอุปกรณ์';

  @override
  String get chipDetectOnlyTitle => 'ชิปเซ็ตรอการตรวจสอบ';

  @override
  String get chipUnknownTitle => 'ไม่รู้จักชิปเซ็ต';

  @override
  String chipDetectOnlyBody(String chip) {
    return 'ตรวจพบ $chip กำลังรอการตรวจสอบ soc_id และ NPU บนเครื่องจริง คัดลอกสรุปฮาร์ดแวร์ด้านล่าง หรือใช้ Bellbird-Detect.apk (ไม่ขอสิทธิ์) เพื่อสร้างรายงานอุปกรณ์ฉบับเต็มสำหรับ GitHub';
  }

  @override
  String get chipUnknownBody =>
      'ไม่พบชิปเซ็ตนี้ในรายการที่รองรับ คัดลอกสรุปฮาร์ดแวร์ด้านล่าง หรือใช้ Bellbird-Detect.apk (ไม่ขอสิทธิ์) เพื่อสร้างรายงานอุปกรณ์ฉบับเต็มสำหรับ GitHub';

  @override
  String get chipSanitizedInfoLabel =>
      'ข้อมูลฮาร์ดแวร์ที่ไม่ระบุตัวตน (ไม่มี IMEI / ID อุปกรณ์ / ซีเรียล)';

  @override
  String get chipCopyHardwareBtn => 'คัดลอกข้อมูลฮาร์ดแวร์';

  @override
  String get chipHardwareCopiedSnack => 'คัดลอกข้อมูลฮาร์ดแวร์แล้ว';

  @override
  String get chipSubmitReportBtn => 'ส่งรายงานอุปกรณ์บน GitHub';

  @override
  String get chipDownloadDetectBtn => 'ดาวน์โหลด Bellbird-Detect.apk';

  @override
  String get chipLinkCopiedSnack => 'เปิดเบราว์เซอร์ไม่ได้ — คัดลอกลิงก์แล้ว';

  @override
  String get chipManageUnsupportedV69NoW4a16 =>
      'ชิปเซ็ตนี้ไม่มีคำสั่ง NPU แบบ W4A16 จึงปิดการดาวน์โหลดโมเดลออนไลน์';

  @override
  String get chipManageUnsupportedMediatekNpuClosed =>
      'NPU ของ MediaTek ยังไม่เปิดให้แอปภายนอกใช้งาน จึงปิดการดาวน์โหลดโมเดลออนไลน์';

  @override
  String get chipManageUnsupportedGeneric =>
      'ชิปเซ็ตนี้ยังไม่รองรับการเร่งความเร็ว NPU จึงปิดการดาวน์โหลดออนไลน์';

  @override
  String get chipManageNeedsAdaptationNotice =>
      'ชิปเซ็ตนี้กำลังรอการตรวจสอบ จึงปิดการดาวน์โหลดโมเดลออนไลน์';

  @override
  String get chipManageViewDevicesLink => 'อุปกรณ์ที่รองรับ ›';

  @override
  String get chipManageCopyHardwareLink => 'คัดลอกข้อมูลฮาร์ดแวร์ ›';

  @override
  String get settingsModelsTitle => 'โมเดล';

  @override
  String get settingsModelsSubtitle =>
      'สลับ ดาวน์โหลด หรือนำเข้าโมเดลในเครื่อง';

  @override
  String get settingsModelsUpdateAvailable => 'มีอัปเดต';

  @override
  String get settingsBenchmarkTitle => 'ทดสอบประสิทธิภาพ';

  @override
  String get settingsBenchmarkSubtitle => 'วัดความเร็วของโมเดลที่ใช้อยู่';

  @override
  String get benchmarkTitle => 'ทดสอบประสิทธิภาพ';

  @override
  String get benchmarkIdleHeading => 'วัดความเร็วโมเดลนี้บนอุปกรณ์';

  @override
  String get benchmarkRtfDefinition =>
      'RTF (Real-Time Factor): เวลาเป็นวินาทีที่ใช้สร้างเสียงพูด 1 วินาที ยิ่งน้อยยิ่งเร็ว ใช้การทดสอบ 5 วินาทีกับโมเดลปัจจุบันเท่านั้น';

  @override
  String get benchmarkIdleMeta => 'ใช้เวลาประมาณ 5 วินาที · ทำงานในเครื่อง';

  @override
  String get benchmarkStartBtn => 'เริ่มทดสอบ';

  @override
  String get benchmarkRunning => 'กำลังทดสอบ…';

  @override
  String get benchmarkRerunBtn => 'ทดสอบอีกครั้ง';

  @override
  String get benchmarkCopyBtn => 'คัดลอกผลลัพธ์';

  @override
  String get benchmarkCopiedSnack => 'คัดลอกสรุปผลทดสอบแล้ว';

  @override
  String get benchmarkTierSmooth => 'ลื่นไหล';

  @override
  String get benchmarkTierMarginal => 'พอใช้';

  @override
  String get benchmarkTierSlow => 'ช้าเกินไป';

  @override
  String get benchmarkTierSmoothDesc => 'เร็วกว่าความเร็วจริง';

  @override
  String get benchmarkTierMarginalDesc => 'ใกล้เคียงความเร็วจริง';

  @override
  String get benchmarkTierSlowDesc => 'อาจสะดุดขณะเล่น';

  @override
  String benchmarkResultExplain(String rtfText) {
    return 'สร้างเสียงพูด 1 วินาทีใน $rtfText วินาที ยิ่งน้อยยิ่งเร็ว';
  }

  @override
  String get benchmarkTtfaLabel => 'เสียงแรก (TTFA)';

  @override
  String get benchmarkBackendLabel => 'หน่วยเร่งความเร็ว';

  @override
  String get benchmarkBackendNpu => 'เปิดใช้ NPU';

  @override
  String get benchmarkBackendCpu => 'CPU เท่านั้น';

  @override
  String get benchmarkBackendUnknown => 'ไม่ทราบ';

  @override
  String get benchmarkNoModelLabel => 'โมเดลปัจจุบัน';

  @override
  String get benchmarkNotTested => 'ยังไม่เคยทดสอบ';

  @override
  String get benchmarkTriggerAction => 'ทดสอบ';

  @override
  String get benchmarkSwitchToModelBtn => 'เปลี่ยนเป็นโมเดลนี้เพื่อทดสอบ';

  @override
  String get benchmarkSwitchPickerTitle => 'เลือกโมเดลที่ต้องการทดสอบ';

  @override
  String get benchmarkInactiveHint =>
      'ขณะนี้กำลังใช้งานโมเดลอื่น เปลี่ยนเป็นโมเดลนี้ก่อนเพื่อทำการทดสอบสด';

  @override
  String get benchmarkBusyError =>
      'กำลังตรวจสอบตัวเองหรือทดสอบประสิทธิภาพอยู่แล้ว';

  @override
  String get benchmarkNotReadyError => 'ไม่มีโมเดลที่พร้อมทดสอบ';

  @override
  String get benchmarkCancelledError => 'ยกเลิกการทดสอบแล้ว';

  @override
  String get benchmarkFailedError => 'ทดสอบไม่สำเร็จ กรุณาลองอีกครั้ง';

  @override
  String get preparingVoice => 'กำลังเตรียมเสียง';

  @override
  String get engineLoadingBadge => 'กำลังโหลด';

  @override
  String get engineCalibrationBadge => 'กำลังปรับเทียบ';

  @override
  String get bootSwitchModelAction => 'เปลี่ยนโมเดล';

  @override
  String get engineStepVerify => 'ตรวจสอบ';

  @override
  String get engineStepLoad => 'โหลด';

  @override
  String get engineStepReady => 'พร้อม';

  @override
  String get engineStatusDiscovering => 'กำลังสแกนโมเดลในเครื่อง…';

  @override
  String get engineStatusVerifying => 'กำลังตรวจสอบโมเดล…';

  @override
  String engineStatusVerifyingModel(String modelName) {
    return 'กำลังตรวจสอบโมเดล… ($modelName)';
  }

  @override
  String get engineStatusLoadingEngine => 'กำลังโหลดเอนจินโมเดล…';

  @override
  String engineStatusLoadingEngineModel(String modelName) {
    return 'กำลังโหลดเอนจินโมเดล… ($modelName)';
  }

  @override
  String get engineStatusCompilingNpu =>
      'กำลังคอมไพล์กราฟเร่งความเร็วสำหรับชิปของคุณ (เฉพาะครั้งแรก อาจใช้เวลา ~30–60 วินาที)…';

  @override
  String engineStatusCompilingNpuModel(String modelName) {
    return 'กำลังคอมไพล์กราฟเร่งความเร็วสำหรับชิปของคุณ (เฉพาะครั้งแรก อาจใช้เวลา ~30–60 วินาที)… ($modelName)';
  }

  @override
  String get engineStatusReady => 'เอนจินพร้อมแล้ว';

  @override
  String get queuedPlaybackHint => 'จะเริ่มเล่นเมื่อเอนจินพร้อม…';

  @override
  String get playbackFailed => 'เล่นไม่สำเร็จ';

  @override
  String get diagnostics => 'รายงานวินิจฉัย';

  @override
  String get diagnosticsHint => 'ตรวจสอบก่อนแชร์';

  @override
  String get localOnly => 'สร้างบนอุปกรณ์นี้';

  @override
  String get diagnosticsPrivacy =>
      'มีเฉพาะสถิติเท่านั้น ไม่มีข้อความ เสียง ชื่อเสียง หรือ ID อุปกรณ์ และไม่อัปโหลดใด ๆ';

  @override
  String get diagnosticsClipboard =>
      'การคัดลอกจะใช้คลิปบอร์ดของคุณ และ GitHub จะเปิดรายงานเปล่า คุณเลือกข้อความที่จะวางเอง';

  @override
  String get runSelfCheck => 'ตรวจสอบตัวเอง 5 วินาที';

  @override
  String get selfCheckRunning => 'กำลังทำงาน…';

  @override
  String get selfCheckSummaryHealthy => 'ผ่านการตรวจสอบ';

  @override
  String get selfCheckSummarySubgraphAnomaly => 'พบความผิดปกติของการคำนวณโมเดล';

  @override
  String get selfCheckSummaryAnchorIssue => 'พบปัญหาจุดยึดเสียง';

  @override
  String get selfCheckSummaryStreamBoundaryArtifact =>
      'เสียงกระโดดตรงรอยต่อบล็อก';

  @override
  String get selfCheckSummaryPcmAnomaly => 'พบความผิดปกติของสัญญาณเสียงออก';

  @override
  String get selfCheckSummarySlowOrFallback =>
      'สังเคราะห์เสียงช้าหรือสลับไปใช้โหมดสำรอง';

  @override
  String get selfCheckSummaryEngineNotReady => 'เอนจินไม่พร้อมใช้งาน';

  @override
  String get selfCheckHint =>
      'ใช้ข้อความสาธารณะคงที่และเสียงในตัว บันทึกได้เฉพาะคลิปทดสอบเท่านั้น';

  @override
  String get selfCheckFailed => 'ตรวจสอบไม่สมบูรณ์ กรุณาลองใหม่อีกครั้ง';

  @override
  String get exportSelfCheck => 'บันทึกไฟล์ WAV ทดสอบ';

  @override
  String get selfCheckSaved => 'บันทึกไฟล์ WAV ทดสอบแล้ว';

  @override
  String get selfCheckSaveFailed => 'ไม่สามารถบันทึกไฟล์ WAV ทดสอบได้';

  @override
  String get exportReport => 'บันทึกรายงาน .txt';

  @override
  String get reportSaved => 'บันทึกรายงานแล้ว';

  @override
  String get reportSaveFailed => 'ไม่สามารถบันทึกรายงานได้';

  @override
  String get copyReport => 'คัดลอกรายงาน';

  @override
  String get openIssue => 'เปิด GitHub Issues';

  @override
  String get reportCopied => 'คัดลอกรายงานแล้ว';

  @override
  String get reportFailed => 'ไม่สามารถสร้างรายงานได้';

  @override
  String get copyFailed => 'ไม่สามารถคัดลอกรายงานได้';

  @override
  String get issueFailed => 'ไม่สามารถเปิด GitHub ได้';

  @override
  String get voicesUnavailable => 'ไม่สามารถโหลดเสียงได้';

  @override
  String get retry => 'ลองใหม่';

  @override
  String get systemTtsEnabledShort => 'เปิดใช้แล้ว';

  @override
  String get systemTtsEnabledSemantics =>
      'ตั้งค่า bellbird เป็นเอนจิน TTS ของระบบแล้ว';

  @override
  String get setupPromptEnable => 'ตั้งเป็น TTS ของระบบ';

  @override
  String get setupPromptResume => 'ตั้งค่า TTS ให้เสร็จ';

  @override
  String get setupPromptUnknown => 'ยังไม่ยืนยัน · ตรวจสอบใหม่';

  @override
  String get editAuditionTextTooltip => 'แก้ไขข้อความทดลองฟัง';

  @override
  String get cancelPreviewLabel => 'ยกเลิกการเล่นตัวอย่าง';

  @override
  String get pausePreviewLabel => 'หยุดตัวอย่างชั่วคราว';

  @override
  String get startPreviewLabel => 'เล่นตัวอย่าง';

  @override
  String get prevRoleLabel => 'บทบาทก่อนหน้า';

  @override
  String get prevVoiceLabel => 'เสียงก่อนหน้า';

  @override
  String get nextRoleLabel => 'บทบาทถัดไป';

  @override
  String get nextVoiceLabel => 'เสียงถัดไป';

  @override
  String get switchRoleTooltip => 'เปลี่ยนบทบาท';

  @override
  String get switchVoiceTooltip => 'เปลี่ยนเสียง';

  @override
  String get switchVoiceFailedSnack => 'เปลี่ยนเสียงไม่สำเร็จ กรุณาลองใหม่';

  @override
  String get updateRoleFailedSnack => 'อัปเดตบทบาทไม่สำเร็จ กรุณาลองใหม่';

  @override
  String get voiceSettingsTitle => 'ตั้งค่าเสียง';

  @override
  String get settingsEngineSectionTitle => 'เอนจินและการประมวลผล';

  @override
  String get settingsSystemReadingSectionTitle => 'การอ่านของระบบ';

  @override
  String get settingsGeneralSectionTitle => 'ทั่วไปและการสนับสนุน';

  @override
  String get openAppInfoFallbackSnack =>
      'เปิดการตั้งค่าไม่ได้ กรุณาค้นหา bellbird ในข้อมูลแอปของระบบ';

  @override
  String get systemTtsEngineTitle => 'เอนจิน TTS ของระบบ';

  @override
  String get systemTtsSelectAction => 'เลือก';

  @override
  String get systemTtsRecheckAction => 'ตรวจสอบใหม่';

  @override
  String get systemTtsSubtitleEnabled => 'กำลังใช้งาน bellbird';

  @override
  String get systemTtsSubtitleDisabled =>
      'เลือก bellbird เพื่ออ่านออกเสียงในแอปอ่านหนังสือ';

  @override
  String get systemTtsSubtitleUnknown =>
      'ไม่สามารถตรวจสอบเอนจิน TTS ที่ใช้อยู่ได้';

  @override
  String get viewSetupSteps => 'ดูขั้นตอนการตั้งค่า';

  @override
  String get lockScreenSectionTitle => 'เสียงหยุดเมื่อหน้าจอล็อกหรือไม่?';

  @override
  String get batterySettingsTitle => 'ตั้งค่าแบตเตอรี่';

  @override
  String get batterySettingsSubtitle =>
      'ปิดการจำกัดการใช้งานแบตเตอรี่เบื้องหลัง';

  @override
  String get autoStartTitle => 'เริ่มทำงานอัตโนมัติ';

  @override
  String get autoStartSubtitle => 'อนุญาตให้แอปอ่านหนังสือปลุก bellbird';

  @override
  String get languageSectionTitle => 'ภาษา';

  @override
  String get languageSystemLabel => 'ตามระบบ';

  @override
  String get guideTitleFailed => 'ไม่สามารถเปิดการตั้งค่าได้';

  @override
  String get guideTitleManual => 'ค้นหาตั้งค่า TTS ด้วยตนเอง';

  @override
  String get guideTitleDefault => 'ใช้ bellbird เป็น TTS ของระบบ';

  @override
  String get guideSubtitleFailed =>
      'ทำตามขั้นตอนด้านล่างด้วยตนเอง หรือลองใหม่อีกครั้ง';

  @override
  String get guideSubtitleManual =>
      'เปิดหน้าตั้งค่า TTS โดยตรงไม่ได้ กรุณาค้นหาในการตั้งค่า';

  @override
  String get guideSubtitleDefault =>
      'แอปที่ใช้ TTS ของระบบจะอ่านด้วยเสียงที่คุณเลือก';

  @override
  String get guideStepSearchTitle => 'ค้นหา \"ข้อความเป็นเสียงพูด\"';

  @override
  String get guideStepSearchDesc => 'เปิดการตั้งค่าระบบแล้วค้นหาคำนี้';

  @override
  String get guideStepPreferredTitle => 'แตะ \"เอนจินที่ต้องการ\"';

  @override
  String get guideStepPreferredDesc =>
      'ในการตั้งค่าข้อความเป็นเสียงพูดของโทรศัพท์';

  @override
  String get guideStepSelectTitle => 'เลือก bellbird';

  @override
  String get guideStepSelectDesc => 'ยืนยันคำถามที่ปรากฏ แล้วกลับมาที่นี่';

  @override
  String get guideStepReaderTitle => 'กลับไปยังแอปอ่านหนังสือ';

  @override
  String get guideStepReaderDesc =>
      'เลือกใช้ TTS ของระบบในการตั้งค่าการอ่านออกเสียง';

  @override
  String get guideActionManual => 'เปิดการตั้งค่าระบบ';

  @override
  String get guideActionDefault => 'เปิดการตั้งค่า TTS';

  @override
  String get excerptSheetTitle => 'ข้อความทดลองฟัง';

  @override
  String get excerptInputHint => 'พิมพ์หรือวางข้อความ';

  @override
  String get excerptPreviewAction => 'ทดลองฟัง';

  @override
  String get curatedPassagesTitle => 'บทความคัดสรร';

  @override
  String get selectVoiceTitle => 'เลือกเสียง';

  @override
  String get selectRoleTitle => 'เลือกบทบาท';

  @override
  String get createRoleAction => 'สร้างใหม่';

  @override
  String get myRolesSection => 'บทบาทของฉัน';

  @override
  String get builtinStylesSection => 'สไตล์ในตัว';

  @override
  String manageRoleTooltip(String title) {
    return 'จัดการ $title';
  }

  @override
  String get voiceRowPauseHint => 'หยุดชั่วคราว';

  @override
  String get voiceRowPlayHint => 'เล่น';

  @override
  String get voiceRowSwitchAndPlayHint => 'เลือกและเล่น';

  @override
  String get roleLockedTimbre => 'ล็อกเนื้อเสียงเฉพาะตัว';

  @override
  String get roleLinkedReference => 'เชื่อมโยงเสียงอ้างอิงแล้ว';

  @override
  String get roleOriginalVoice => 'เสียงต้นฉบับ';

  @override
  String get roleActionEdit => 'แก้ไขบทบาท';

  @override
  String get roleActionDuplicate => 'ทำซ้ำบทบาท';

  @override
  String get roleActionDelete => 'ลบบทบาท';

  @override
  String deleteRoleConfirmTitle(String title) {
    return 'ลบ \"$title\" หรือไม่?';
  }

  @override
  String get deleteAction => 'ลบ';

  @override
  String get cancelAction => 'ยกเลิก';

  @override
  String get backTooltip => 'ย้อนกลับ';

  @override
  String get editRoleTitle => 'แก้ไขบทบาท';

  @override
  String get newRoleTitle => 'บทบาทใหม่';

  @override
  String get savingSemantics => 'กำลังบันทึก';

  @override
  String get saveAction => 'บันทึก';

  @override
  String get roleNameHint => 'ชื่อ';

  @override
  String get rolePromptDesignHint => 'บรรยายน้ำเสียง อารมณ์ หรือจังหวะ';

  @override
  String get rolePromptCloneHint => 'เพิ่มน้ำเสียงหรือจังหวะ (ไม่บังคับ)';

  @override
  String get roleGuideDesignFormula => 'น้ำเสียง · อารมณ์ · จังหวะ';

  @override
  String get roleGuideCloneFormula => 'ล็อกเสียงแล้ว · แตะเพื่อปรับน้ำเสียง';

  @override
  String get roleValidationInvalidPrompt => 'กรุณาบรรยายสไตล์การพูดเป็นคำ';

  @override
  String roleValidationNameTooLong(int max) {
    return 'ชื่อยาวได้ไม่เกิน $max ตัวอักษร';
  }

  @override
  String roleValidationPromptTooLong(int max) {
    return 'คำอธิบายสไตล์ยาวได้ไม่เกิน $max ตัวอักษร';
  }

  @override
  String get roleValidationDuplicateName => 'ชื่อนี้ถูกใช้งานแล้ว';

  @override
  String roleValidationMaxRoles(int max) {
    return 'ครบจำนวนสูงสุด $max บทบาทแล้ว กรุณาลบออกก่อน';
  }

  @override
  String get discardChangesTitle => 'ละทิ้งการเปลี่ยนแปลงหรือไม่?';

  @override
  String get discardChangesDetail => 'การเปลี่ยนแปลงที่ยังไม่ได้บันทึกจะหายไป';

  @override
  String get discardAction => 'ละทิ้ง';

  @override
  String get saveRoleFailedError =>
      'บันทึกไม่สำเร็จ แก้ไขของคุณยังอยู่ — กรุณาลองใหม่';

  @override
  String get editLineTitle => 'แก้ไขประโยค';

  @override
  String get editLineHint => 'ป้อนประโยคสำหรับทดลองฟัง';

  @override
  String get doneAction => 'เสร็จสิ้น';

  @override
  String get referenceAudioTitle => 'เสียงอ้างอิง';

  @override
  String get retrimAction => 'ตัดใหม่';

  @override
  String get replaceFileAction => 'เลือกไฟล์อื่น';

  @override
  String get importAnchorAction => 'นำเข้าจุดยึด WAV';

  @override
  String get importAnchorFailedError =>
      'จุดยึด WAV ไม่ถูกต้อง (ต้องเป็น WAV โมโน 16 บิต ไม่เกิน 10 วินาที)';

  @override
  String get roleActionExportAnchor => 'ส่งออกจุดยึด WAV';

  @override
  String get exportAnchorSuccessSnack => 'ส่งออกจุดยึดเสียง WAV แล้ว';

  @override
  String get exportAnchorFailedSnack => 'ส่งออกจุดยึดเสียง WAV ไม่สำเร็จ';

  @override
  String get recordVoiceAction => 'บันทึกเสียง';

  @override
  String get rerecordVoiceAction => 'บันทึกใหม่';

  @override
  String get recordingInProgressLabel => 'กำลังบันทึก';

  @override
  String get recordingHintLine =>
      'อ่าน 3–10 วินาที: “สายลมยามเย็นพัดผ่านอย่างสงบและโปร่งสบาย”';

  @override
  String get recordingConsentNote =>
      'ออฟไลน์ · เฉพาะเสียงของตนเองหรือได้รับอนุญาต';

  @override
  String get recordingMinDurationHint => 'พูดต่อไปอีกนิด…';

  @override
  String get recordingFinishAndCloneAction => 'เสร็จแล้วโคลน';

  @override
  String get recordingCloningLabel => 'กำลังโคลนเสียงของคุณ…';

  @override
  String get recordingDefaultClipName => 'ไฟล์บันทึกในเครื่อง';

  @override
  String get recordingPermissionDeniedError =>
      'ต้องได้รับสิทธิ์ไมโครโฟนเพื่อบันทึกเสียงของคุณ';

  @override
  String get openSettingsAction => 'เปิดการตั้งค่า';

  @override
  String get recordingNoSpeechError =>
      'เสียงบันทึกสั้นหรือเบาเกินไป กรุณาขยับเข้าใกล้แล้วลองใหม่';

  @override
  String get recordingFailedError =>
      'ไม่สามารถบันทึกเสียงได้ กรุณาตรวจสอบสิทธิ์ไมโครโฟนแล้วลองใหม่';

  @override
  String get importLoadingLabel => 'กำลังโหลด…';

  @override
  String get importAudioVideoLabel => 'นำเข้าวิดีโอหรือเสียง';

  @override
  String get replaceReferenceLabel => 'เปลี่ยนเสียงอ้างอิง';

  @override
  String get savedVoiceLabel => 'เสียงที่บันทึกไว้';

  @override
  String clipDurationLabel(String seconds) {
    return '  $seconds วินาที';
  }

  @override
  String get removeReferenceTooltip => 'นำเสียงอ้างอิงออก';

  @override
  String get removeReferenceTitle => 'นำเสียงอ้างอิงออกหรือไม่?';

  @override
  String get removeReferenceDetail =>
      'เก็บชื่อและสไตล์ไว้แล้วสลับกลับไปใช้เสียงในตัว';

  @override
  String get removeAction => 'นำออก';

  @override
  String get importNoSpeechError => 'กรุณาเลือกคลิปเสียงพูดที่ยาวและชัดเจนขึ้น';

  @override
  String get importReadFailedError =>
      'อ่านเสียงไม่ได้ กรุณาเลือกไฟล์เสียงหรือวิดีโอที่มีเสียงพูด';

  @override
  String get rolePreviewFailedHint => 'เล่นไม่สำเร็จ — แตะรูปคลื่นเพื่อลองใหม่';

  @override
  String get cancelGenerationLabel => 'ยกเลิกการสร้าง';

  @override
  String get pausePlaybackLabel => 'หยุดเล่นชั่วคราว';

  @override
  String get playThisLineLabel => 'เล่นประโยคนี้';

  @override
  String get cloningVoiceTitle => 'กำลังโคลนเสียง';

  @override
  String get trimVoiceTitle => 'ตัดเสียง';

  @override
  String get cancelProcessingAction => 'ยกเลิก';

  @override
  String get trimHeading => 'เลือกช่วงเสียงพูดที่ชัดเจน';

  @override
  String get trimSubheading =>
      'เลือกผู้พูดคนเดียวที่เสียงชัด ใช้ความยาวสูงสุด 4.8 วินาทีเป็นเสียงอ้างอิง';

  @override
  String get trimStartLabel => 'เริ่ม';

  @override
  String get trimEndLabel => 'สิ้นสุด';

  @override
  String get trimEarlierTooltip => 'เร็วขึ้น 0.1 วินาที';

  @override
  String get trimLaterTooltip => 'ช้าลง 0.1 วินาที';

  @override
  String get trimPrevSegmentTooltip => 'ช่วงก่อนหน้า';

  @override
  String get trimNextSegmentTooltip => 'ช่วงถัดไป';

  @override
  String trimSelectedDuration(String seconds) {
    return 'เลือกแล้ว $seconds วินาที';
  }

  @override
  String get stopOriginalTooltip => 'หยุดเสียงต้นฉบับ';

  @override
  String get playOriginalTooltip => 'เล่นเสียงต้นฉบับ';

  @override
  String get voiceConsentLabel =>
      'นี่คือเสียงของฉัน หรือฉันได้รับอนุญาตให้นำมาใช้';

  @override
  String get useThisClipAction => 'ใช้คลิปนี้';

  @override
  String get trimPlayError => 'เล่นไม่สำเร็จ กรุณาเลือกคลิปอื่น';

  @override
  String get trimSeekError => 'โหลดช่วงนี้ไม่ได้ กรุณาลองตำแหน่งอื่น';

  @override
  String get trimEnrollError =>
      'ไม่สามารถดึงเสียงได้ กรุณาเลือกคลิปเสียงพูดเดี่ยวที่ชัดขึ้น';

  @override
  String engineStatusCheckFailed(String error) {
    return 'ตรวจสอบสถานะเอนจินไม่สำเร็จ: $error';
  }

  @override
  String get radioPresetLofiPiano => 'เปียโนยามดึก · Lo-Fi';

  @override
  String get radioPresetRainyJazz => 'แจ๊สคืนฝนพรำ · Jazz';

  @override
  String get radioPresetMorningFolk => 'กีตาร์ยามเช้า · Folk';

  @override
  String get radioPresetFocusAmbient => 'สมาธิลึก · Ambient';

  @override
  String get radioPresetCityPop => 'ซินธ์ยามเย็น · City Pop';

  @override
  String get radioPresetTeaChamber => 'เครื่องสายห้องชา · Chamber';

  @override
  String get radioPresetIndieVocal => 'ฮัมเพลงพลบค่ำ · Vocal';

  @override
  String get radioPresetDefault => 'Infinity FM';

  @override
  String get radioChooseChannelHint => 'เลือกสถานีวิทยุหรือรายการโปรด';

  @override
  String get radioStageArrange => 'เรียบเรียง';

  @override
  String get radioStageRender => 'สังเคราะห์';

  @override
  String get radioStageDecode => 'ถอดรหัส';

  @override
  String get radioStatusIdle => 'แตะเล่นเพื่อเริ่มวิทยุต่อเนื่อง';

  @override
  String get radioStatusPaused => 'หยุดชั่วคราว · แตะเพื่อเล่นต่อ';

  @override
  String get radioStatusPlayingPreparing => 'กำลังเล่นวิทยุ';

  @override
  String get radioStatusPlayingFavorite => 'กำลังเล่นคลิป WAV ที่บันทึกไว้';

  @override
  String get radioStatusLockedPlaying => 'กำลังเล่นเพลงที่ปักหมุด';

  @override
  String get radioStatusLockedCompleted => 'เวอร์ชันนี้เสร็จสิ้นแล้ว';

  @override
  String get radioStatusSavedClip => 'บันทึกเป็นไฟล์ WAV ในเครื่องแล้ว';

  @override
  String get radioStatusSaveFailed => 'ยังไม่มีเสียงในบัฟเฟอร์ให้บันทึก';

  @override
  String get radioStatusError => 'หยุดการสร้างชั่วคราว · แตะเล่นเพื่อลองใหม่';

  @override
  String get radioTuneTooltip => 'ปรับคลื่นความถี่';

  @override
  String get radioSkipTooltip => 'ช่วงถัดไป';

  @override
  String get radioPlayTooltip => 'เล่นวิทยุ';

  @override
  String get radioPauseTooltip => 'หยุดวิทยุชั่วคราว';

  @override
  String get radioStopGeneratingTooltip => 'ยกเลิกการสร้าง';

  @override
  String get radioFavoriteTooltip => 'บันทึก 30 วินาทีล่าสุดเป็น WAV';

  @override
  String get radioLibraryTooltip => 'สถานีและรายการโปรด';

  @override
  String get radioTunePromptLabel => 'คำอธิบายเสียง';

  @override
  String get radioTunePromptHint => 'เว้นว่างเพื่อใช้สไตล์ที่สถานีจัดไว้';

  @override
  String get radioTuneBpmLabel => 'จังหวะ (BPM)';

  @override
  String get radioComposerTitle => 'สตูดิโอ';

  @override
  String get radioComposerGenerate => 'ใช้และเล่น';

  @override
  String get radioComposerPlaybackSection => 'คุณภาพ';

  @override
  String get radioStationCreateShort => 'สร้าง';

  @override
  String get radioBpmShortLabel => 'จังหวะ';

  @override
  String get radioBpmResetShort => 'รีเซ็ต';

  @override
  String get radioFmFrequencyLabel => 'ความถี่ FM';

  @override
  String get radioBpmAutoTag => 'อัตโนมัติ';

  @override
  String get radioBpmResetDefault => 'รีเซ็ตค่าเริ่มต้น';

  @override
  String get radioQualityI => 'I เร็ว';

  @override
  String get radioQualityII => 'II สมดุล';

  @override
  String get radioQualityIII => 'III สตูดิโอ';

  @override
  String get radioWriteLyricsEntry => 'เขียนเนื้อเพลง';

  @override
  String get radioStationCreateTitle => 'สร้างสถานีใหม่';

  @override
  String get radioStationEditTitle => 'แก้ไขสถานี';

  @override
  String get radioStationCommitAction => 'บันทึก';

  @override
  String get radioStationSaveAction => 'บันทึก';

  @override
  String get radioStationPickFreeFreq => 'เลือกคลื่นว่าง';

  @override
  String get radioStationPickFreeFreqHint =>
      'เลื่อนเพื่อเลือกคลื่นที่ยังไม่ถูกใช้';

  @override
  String get radioStationNameLabel => 'ชื่อสถานี';

  @override
  String get radioStationPaletteLabel => 'โทนสี';

  @override
  String get radioStationDescAndBpmLabel => 'คำอธิบายเสียงและจังหวะ';

  @override
  String get radioStationRestoreDefault => 'คืนค่าเริ่มต้น';

  @override
  String get radioStationDelete => 'ลบสถานี';

  @override
  String get radioStationCreateFooterHint =>
      'สถานีที่สร้างจะแสดงเป็น ◉ บนแถบ FM';

  @override
  String get radioPaletteDustyRose => 'กุหลาบหม่น';

  @override
  String get radioPaletteSlateMist => 'ฟ้าหมอก';

  @override
  String get radioPaletteSageAsh => 'เขียวเสจ';

  @override
  String get radioPaletteOatKhaki => 'น้ำตาลอ่อน';

  @override
  String get radioPaletteLilacSmoke => 'ม่วงควัน';

  @override
  String get radioPaletteTerracotta => 'ดินเผาคาราเมล';

  @override
  String get radioPaletteCeladonPorcelain => 'กระเบื้องศิลาดล';

  @override
  String get radioPaletteIndigoInk => 'หมึกคราม';

  @override
  String get radioStationeryTitleHint => 'ตั้งชื่อเนื้อเพลง';

  @override
  String get radioStationeryPlaceholder =>
      'เว้นบรรทัดตามสบาย · แตะเส้นข้างเพื่อเลือกท่อน';

  @override
  String get radioSectionIntro => 'อินโทร';

  @override
  String get radioSectionVerse => 'เวิร์ส';

  @override
  String get radioSectionPreChorus => 'พรีคอรัส';

  @override
  String get radioSectionChorus => 'ฮุก';

  @override
  String get radioSectionBridge => 'บริดจ์';

  @override
  String get radioSectionOutro => 'เอาต์โทร';

  @override
  String get radioSectionInterlude => 'อินเทอร์ลูด';

  @override
  String get radioRemoveBlock => 'ลบท่อนนี้';

  @override
  String get radioLibraryArchiveTitle => 'คลัง';

  @override
  String get radioTabSongs => 'เพลง';

  @override
  String get radioTabLyrics => 'เนื้อเพลง';

  @override
  String get radioSongsEmptyTitle => 'ยังไม่มีเพลงที่บันทึก';

  @override
  String get radioSongsEmptyHint => 'แตะหัวใจขณะฟังเพื่อบันทึกเป็น WAV 48 kHz';

  @override
  String get radioLyricsEmptyTitle => 'ยังไม่มีฉบับร่างเนื้อเพลง';

  @override
  String get radioLyricsEmptyHint => 'เปิดเขียนเนื้อเพลงในสตูดิโอ หรือแตะ +';

  @override
  String radioLyricSongCount(int count) {
    return '$count เพลง';
  }

  @override
  String get radioLyricNoSongsYet => 'ยังไม่มีเพลง';

  @override
  String get radioLyricBuiltinHint => 'ตัวอย่าง · แตะเพื่อร้อง';

  @override
  String radioLyricOriginTag(String title) {
    return '“$title”';
  }

  @override
  String get radioBackToInstrumental => 'กลับเป็นเพลงบรรเลง (เก็บเนื้อเพลงไว้)';

  @override
  String get radioShowAllSongs => 'ทั้งหมด';

  @override
  String get radioPlayingTag => 'กำลังเล่น';

  @override
  String get radioStudioSaveFailed => 'บันทึกไม่สำเร็จ กู้คืนค่าเดิมแล้ว';

  @override
  String get radioThermalSevereHint =>
      'เครื่องเริ่มอุ่น · ชะลอจังหวะช่วงถัดไปเล็กน้อย';

  @override
  String get radioThermalCriticalHint =>
      'เครื่องร้อน · หยุดบัฟเฟอร์ล่วงหน้าเพื่อลดอุณหภูมิ';

  @override
  String get radioDeleteFavoriteTooltip => 'ลบคลิปที่บันทึก';

  @override
  String get radioFavoritePlayFailed => 'ไม่สามารถเล่นคลิปที่บันทึกได้';

  @override
  String get benchmarkMusicIdleHeading => 'วัดความลื่นไหลของดนตรีบนอุปกรณ์';

  @override
  String get benchmarkMusicRtfDefinition =>
      'Music RTF: เวลาเป็นวินาทีที่ใช้สร้างเสียงสเตอริโอ 48 kHz ยาว 1 วินาที ด้วยบัฟเฟอร์คู่ 30% ค่า ≤ 0.70 จะเล่นวิทยุต่อเนื่องได้ไร้รอยต่อบนอุปกรณ์นี้';

  @override
  String get benchmarkMusicIdleMeta =>
      'ใช้เพลงบรรเลงสาธารณะ 10 วินาที · ออฟไลน์';

  @override
  String get benchmarkMusicTierSmoothDesc => 'วิทยุต่อเนื่องไร้รอยต่อ';

  @override
  String get benchmarkMusicTierMarginalDesc => 'รองรับแบบเรียลไทม์';

  @override
  String get benchmarkMusicTierSlowDesc => 'เหมาะสำหรับสร้างแบบออฟไลน์';

  @override
  String get deleteRoleConfirmDetailActive =>
      'จะเปลี่ยนกลับเป็น \"ธรรมชาติ\" การกระทำนี้ไม่สามารถย้อนกลับได้';

  @override
  String get deleteRoleConfirmDetail => 'การกระทำนี้ไม่สามารถย้อนกลับได้';

  @override
  String get roleDesignExample1 => 'หญิงสาว น้ำเสียงสดใส ขี้เล่น';

  @override
  String get roleDesignExample2 => 'ชายวัยกลางคน ทุ้มลึก จังหวะสงบ';

  @override
  String get roleDesignExample3 => 'หญิงน้ำเสียงคมชัด กระฉับกระเฉง';

  @override
  String get roleDesignExample4 => 'ชายหนุ่ม น้ำเสียงนุ่ม เว้นจังหวะอ่อนโยน';

  @override
  String get roleDesignExample5 => 'หญิงเสียงทุ้ม ช้า ลึกลับ';

  @override
  String get roleDesignExample6 => 'นักเล่านิทานสูงวัย เสียงแหบเล็กน้อย';

  @override
  String get roleDesignExample7 => 'ชายเสียงใส จังหวะสนุกสนาน';

  @override
  String get roleDesignExample8 => 'ดีเจหญิงรายการดึก น้ำเสียงอบอุ่น';

  @override
  String get roleDesignExample9 => 'หญิงเสียงสุขุม ออกเสียงชัดเจน';

  @override
  String get roleCloneExample1 => 'จังหวะเร็ว คมชัด กระชับ';

  @override
  String get roleCloneExample2 => 'กระฉับกระเฉงเล็กน้อย โทนสดใส';

  @override
  String get roleCloneExample3 => 'อบอุ่น อ่อนโยน ไม่เร่งรีบ';

  @override
  String benchmarkMusicResultExplainSmooth(String rtfText) {
    return 'สร้างเสียงเพลงสเตอริโอ 1 วินาทีใน $rtfText วินาที พร้อมสำหรับวิทยุต่อเนื่องไร้รอยต่อด้วยบัฟเฟอร์ล่วงหน้า 30%';
  }

  @override
  String benchmarkMusicResultExplainMarginal(String rtfText) {
    return 'สร้างเสียงเพลงสเตอริโอ 1 วินาทีใน $rtfText วินาที รองรับแบบเรียลไทม์ อาจมีช่วงรอสั้น ๆ ระหว่างตอน';
  }

  @override
  String benchmarkMusicResultExplainSlow(String rtfText) {
    return 'สร้างเสียงเพลงสเตอริโอ 1 วินาทีใน $rtfText วินาที เหมาะที่สุดสำหรับการสร้างแบบออฟไลน์ที่มีช่วงพักบัฟเฟอร์';
  }

  @override
  String get crashLoopRecoveryTitle =>
      'การเริ่มต้นครั้งก่อนหยุดกะทันหัน ระบบหยุดการโหลดอัตโนมัติชั่วคราว';

  @override
  String get crashLoopCopyReport => 'เปิดรายงานวินิจฉัย';

  @override
  String get crashLoopRetryInit => 'ลองเริ่มต้นใหม่';

  @override
  String get radioPrevTooltip => 'ก่อนหน้า';

  @override
  String get radioResumeLastHint => 'ฟังล่าสุด · แตะเพื่อเล่นต่อทันที';

  @override
  String radioResumeCacheSubhint(int count) {
    return 'แคชล่าสุด $count เพลง · ลากจุดเพื่อเลื่อน';
  }

  @override
  String radioRecentCacheEntry(int count) {
    return 'แคชล่าสุด ($count เพลง · บันทึกเพิ่ม)';
  }

  @override
  String get radioPromoteFavoriteTooltip => 'บันทึกเป็นรายการโปรด';

  @override
  String radioUpNextPreparingPct(int pct) {
    return 'กำลังเรียบเรียงเพลงถัดไป · $pct%';
  }

  @override
  String radioUpNextPreparingStage(String stage) {
    return 'กำลังเรียบเรียงเพลงถัดไป · $stage';
  }

  @override
  String get radioUpNextReadyTap => 'เพลงถัดไปพร้อมแล้ว · แตะเพื่อเล่น ›';

  @override
  String get radioSharePosterTooltip => 'แชร์โปสเตอร์วิทยุ';

  @override
  String get radioImportPosterTooltip => 'นำเข้าโปสเตอร์';

  @override
  String get radioShareTrackTitle => 'ส่งมอบวิทยุพกพา';

  @override
  String get radioShareStationTitle => 'แชร์คลื่นวิทยุที่สร้างเอง';

  @override
  String get radioShareActionPoster => 'แชร์โปสเตอร์';

  @override
  String get radioShareActionSaveGallery => 'บันทึกไปยังอัลบั้ม';

  @override
  String get radioShareActionWav => 'แชร์ .wav';

  @override
  String get radioShareDecoderHint =>
      'ผู้รับสามารถเปิดภาพนี้ใน bellbird เพื่อสร้างเพลงเดิมแบบออฟไลน์บน NPU';

  @override
  String get radioShareOverCapacityTitle =>
      'เนื้อร้องเกินความจุของตะแกรงรูเจาะ';

  @override
  String radioShareOverCapacityDetail(int requiredBytes, int maxBytes) {
    return 'ขนาดบีบอัด $requiredBytes B (ขีดจำกัด $maxBytes B ที่ T2 88×40) ไม่ย่อขนาดรูและไม่ตัดข้อความเงียบๆ';
  }

  @override
  String get radioShareFieldTooLongTitle => 'ข้อความเกินจำนวนอักขระที่กำหนด';

  @override
  String radioShareFieldTooLongDetail(
    String fieldName,
    int actualChars,
    int maxChars,
  ) {
    return '$fieldName มี $actualChars อักขระ (ขีดจำกัด $maxChars) โปรดย่อให้สั้นลงแล้วลองใหม่ ไม่มีการตัดข้อความเงียบๆ';
  }

  @override
  String get radioShareFieldTitle => 'ชื่อเพลง';

  @override
  String get radioShareFieldStationName => 'ชื่อคลื่น';

  @override
  String get radioShareFieldCaption => 'คำอธิบาย';

  @override
  String get radioShareFieldLyrics => 'เนื้อร้อง';

  @override
  String get radioShareWithoutLyricsAction =>
      'แชร์เฉพาะสูตรคลื่นวิทยุโดยไม่มีเนื้อร้อง';

  @override
  String get radioShareRestoreLyricsAction => 'รวมเนื้อร้อง';

  @override
  String get radioShareSavedGallerySnack =>
      'บันทึกโปสเตอร์ไว้ที่ Pictures/Bellbird แล้ว';

  @override
  String get radioShareSavedFallbackSnack =>
      'เปิดหน้าต่างแชร์เพื่อบันทึกโปสเตอร์แล้ว';

  @override
  String get radioShareFailedSnack => 'ไม่สามารถส่งออกโปสเตอร์ได้';

  @override
  String get radioShareWavFailedSnack => 'ไม่สามารถแชร์ไฟล์ .wav ได้';

  @override
  String get radioImportFailedSnack =>
      'ไม่พบสูตรคลื่นวิทยุ bellbird ที่ถูกต้องในภาพนี้';

  @override
  String get radioImportQueueBusySnack =>
      'คิวนำเข้าไม่ว่าง กรุณาลองอีกครั้งในอีกสักครู่';

  @override
  String get radioImportConfirmTitle => 'อ่านสูตรรูเจาะสำเร็จ';

  @override
  String radioImportFreqAvailable(String freq) {
    return 'FM $freq · คลื่นว่าง';
  }

  @override
  String radioImportFreqRelocated(String origFreq, String nextFreq) {
    return 'FM $origFreq ไม่ว่าง · ย้ายอัตโนมัติไปที่ FM $nextFreq';
  }

  @override
  String get radioImportPlayNowAction => 'นำเข้าและสร้างใหม่บน NPU';

  @override
  String get radioImportSaveOnlyAction => 'บันทึกเฉพาะคลื่นและเนื้อร้อง';

  @override
  String get radioImportSavedSnack =>
      'เพิ่มลงในหน้าปัด FM และสมุดเนื้อร้องแล้ว';

  @override
  String get radioImportStationSavedLyricsFailedSnack =>
      'นำเข้าคลื่นแล้ว แต่บันทึกเนื้อร้องไม่สำเร็จ (สมุดเต็มหรือเขียนไม่ได้)';

  @override
  String get radioImportLyricsLabel => 'เนื้อร้อง';

  @override
  String get radioImportNoLyricsHint => 'สูตรดนตรีบรรเลง';

  @override
  String radioImportTierBadge(int tier, int cols, int rows) {
    return 'T$tier · $cols×$rows · RS-ECC';
  }

  @override
  String get radioPosterScanCaption => 'OFFLINE NPU · สแกนเพื่อเล่นซ้ำ';

  @override
  String get radioPosterScanStationCaption => 'PUNCH MATRIX · RS-ECC';

  @override
  String get radioPosterOnAirBadge => 'ON AIR';

  @override
  String get settingsImportPosterTitle => 'นำเข้าโปสเตอร์วิทยุ';

  @override
  String get settingsImportPosterSubtitle => 'ถอดรหัสสูตรจากคลังรูปภาพ';

  @override
  String get radioWriteSongTitle => 'แต่งเพลง';

  @override
  String get radioStartSingingAction => 'เริ่มร้อง';

  @override
  String get radioGuideVerseHint => 'วางฉากและอารมณ์…';

  @override
  String get radioGuideChorusHint => 'ท่อนเด่นที่อยากให้ร้อง…';

  @override
  String get radioAddIntroAction => '+ อินโทร';

  @override
  String get radioAddVerseAction => '+ เวิร์ส';

  @override
  String get radioAddPreChorusAction => '+ พรีคอรัส';

  @override
  String get radioAddChorusAction => '+ ฮุก';

  @override
  String get radioAddBridgeAction => '+ บริดจ์';

  @override
  String get radioAddInterludeAction => '+ อินเทอร์ลูด';

  @override
  String get radioAddOutroAction => '+ เอาต์โทร';

  @override
  String get radioOnboardingPickTitle => 'เลือกคลื่นก่อน';

  @override
  String get radioOnboardingSelectedTag => 'เลือกแล้ว';

  @override
  String get radioOnboardingLoadStation => 'โหลดคลื่น';

  @override
  String get radioThermalCooldownBlocked => 'เครื่องร้อน · รอให้เย็นลง';

  @override
  String get radioThermalSwitchCached => 'สลับไปคลื่นที่มีเพลงในเครื่อง';

  @override
  String radioLyricEstimateDuration(String duration) {
    return '~$duration';
  }

  @override
  String radioLyricEstimateOverCapacity(String duration) {
    return '~$duration · เนื้อเพลงยาวเกินไป';
  }

  @override
  String radioLyricEstimateOverCombinedBudget(String duration) {
    return '~$duration · คำอธิบายและคำร้องยาว';
  }

  @override
  String get radioPromptBudgetOverWarning =>
      'คำอธิบายเสียงยาวเกินไป อาจถูกตัดทอน';

  @override
  String get radioCombinedTextBudgetWarning =>
      'คำอธิบายและเนื้อเพลงรวมกันยาวเกินไป อาจถูกตัดทอน';

  @override
  String radioLyricLiveAudioPlayingHint(String station) {
    return '$station กำลังเล่น · เขียนต่อได้เลย';
  }

  @override
  String get radioPinLyricResingTooltip => 'ปักหมุดเนื้อเพลงเพื่อร้องใหม่';

  @override
  String get radioLockLyricTooltip => 'ล็อกเพลงนี้';

  @override
  String get radioUnlockLyricTooltip => 'ปลดล็อกกลับเป็นวิทยุอิสระ';

  @override
  String get radioLyricDraftTag => 'ฉบับร่าง';

  @override
  String get radioLyricCloseDialogTitle => 'บันทึกเป็นฉบับร่างไหม?';

  @override
  String get radioLyricCloseDialogHint =>
      'ฉบับร่างจะเก็บไว้ส่วนตัวและจะไม่ถูกสุ่มเล่นในวิทยุ';

  @override
  String get radioLyricSaveAsDraft => 'บันทึกเป็นฉบับร่าง';

  @override
  String get radioLyricDiscardAction => 'ลบ';

  @override
  String get closeTooltip => 'ปิด';

  @override
  String get radioDeleteLyricTooltip => 'ลบเนื้อเพลง';

  @override
  String get radioWaveformSemantics => 'คลื่นเสียง';

  @override
  String get readingLanguageSheetTitle => 'ภาษาสำหรับอ่าน';

  @override
  String get readingLanguageTooltip => 'เปลี่ยนภาษาสำหรับอ่าน';

  @override
  String readingLanguageFallbackNotice(
    String unsupportedLang,
    String fallbackLang,
  ) {
    return 'โมเดลปัจจุบันไม่รองรับ $unsupportedLang เปลี่ยนเป็น $fallbackLang แล้ว';
  }

  @override
  String get modelInfoLanguagesLabel => 'ภาษาที่รองรับ';

  @override
  String modelLanguageCount(int count) {
    return '$count ภาษา';
  }

  @override
  String readingLanguageCountSummary(int count) {
    return 'โมเดลปัจจุบันรองรับ $count ภาษา';
  }

  @override
  String unlistedLanguageCustomHint(String language) {
    return 'ยังไม่มีตัวอย่างในตัวสำหรับ $language กรุณาพิมพ์ข้อความเพื่อทดลองฟัง';
  }

  @override
  String get unlistedLanguageCustomAction => 'พิมพ์ข้อความ';

  @override
  String get radioMyFavoritesTitle => 'รายการโปรด';

  @override
  String get radioStationPlaylistSection => 'เพลย์ลิสต์ของคลื่น';

  @override
  String get radioNowPlayingBadge => 'กำลังเล่น';

  @override
  String get radioPlaylistPausedBadge => 'หยุดชั่วคราว';

  @override
  String get radioPlaylistLiveTag => 'เมื่อสักครู่';

  @override
  String get radioPlaylistCacheNote =>
      'เพลงที่ไม่ได้บันทึกจะแคชอัตโนมัติสูงสุด 24 เพลงล่าสุด';

  @override
  String get radioPlaylistEmptyHint => 'ยังไม่มีเพลงที่เล่นในคลื่นนี้';

  @override
  String get radioPlaylistBackTooltip => 'กลับไปเพลย์ลิสต์';

  @override
  String get radioUnfavoriteTrackTooltip => 'นำออกจากรายการโปรด';

  @override
  String radioPlaylistTrackCount(int count) {
    return '$count เพลง';
  }
}
