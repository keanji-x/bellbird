/// Read-only device SoC identification and Model Pack setup recommendation
/// returned by the Android shell over `MethodChannel('io.bellbird.tts/tts')`.
class DeviceModelGuideInfo {
  const DeviceModelGuideInfo({
    this.socModel = '',
    this.hardware = '',
    this.board = '',
    this.displaySocCode = '',
    this.chipNameZh = '',
    this.chipNameEn = '',
    this.targetTag = 'unknown',
    this.hexagonArch = '',
    this.supportTier = 'unknown',
    this.recommendedPackFilename = detectApkFilename,
    this.downloadUrl = defaultDownloadUrl,
    this.installedPackCount = 0,
    this.engineReady = false,
    this.appVersionCode = 0,
  });

  static const String defaultDownloadUrl =
      'https://keanji-x.github.io/bellbird/download.html?chip=other';
  static const String detectApkFilename = 'Bellbird-Detect.apk';

  final String socModel;
  final String hardware;
  final String board;
  final String displaySocCode;
  final String chipNameZh;
  final String chipNameEn;
  final String targetTag;
  final String hexagonArch;
  final String supportTier;
  final String recommendedPackFilename;
  final String downloadUrl;
  final int installedPackCount;
  final bool engineReady;
  final int appVersionCode;

  /// True when this device maps to a verified or compat NPU Model Pack target.
  bool get isNpuPackRecommended =>
      supportTier == 'verified' || supportTier == 'compat';

  /// True when the SoC was matched to a known marketing name.
  bool get isChipRecognized =>
      chipNameZh.trim().isNotEmpty || chipNameEn.trim().isNotEmpty;

  /// Friendly bilingual chip summary, e.g. `骁龙 8 至尊版 (SM8750 · v79)` or
  /// `Snapdragon 8 Gen 3 (SM8650Q · v75)`.
  String localizedChipLabel({
    required bool isZh,
    required String unknownLabel,
  }) {
    final name = (isZh ? chipNameZh : chipNameEn).trim();
    final code = displaySocCode.trim();
    final arch = hexagonArch.trim();
    if (name.isNotEmpty) {
      final details = [
        if (code.isNotEmpty) code,
        if (arch.isNotEmpty) arch,
      ].join(' · ');
      return details.isEmpty ? name : '$name ($details)';
    }
    return code.isEmpty ? unknownLabel : '$unknownLabel ($code)';
  }

  factory DeviceModelGuideInfo.fallback() => const DeviceModelGuideInfo();

  factory DeviceModelGuideInfo.fromMap(Map<dynamic, dynamic> map) {
    final url = (map['downloadUrl'] as String?)?.trim() ?? '';
    final pack = (map['recommendedPackFilename'] as String?)?.trim() ?? '';
    final tag = (map['targetTag'] as String?)?.trim() ?? '';
    final tier = (map['supportTier'] as String?)?.trim() ?? '';
    return DeviceModelGuideInfo(
      socModel: (map['socModel'] as String?) ?? '',
      hardware: (map['hardware'] as String?) ?? '',
      board: (map['board'] as String?) ?? '',
      displaySocCode: (map['displaySocCode'] as String?) ?? '',
      chipNameZh: (map['chipNameZh'] as String?) ?? '',
      chipNameEn: (map['chipNameEn'] as String?) ?? '',
      targetTag: tag.isEmpty ? 'unknown' : tag,
      hexagonArch: (map['hexagonArch'] as String?) ?? '',
      supportTier: tier.isEmpty ? 'unknown' : tier,
      recommendedPackFilename: pack.isEmpty ? detectApkFilename : pack,
      downloadUrl: url.isEmpty ? defaultDownloadUrl : url,
      installedPackCount: (map['installedPackCount'] as num?)?.toInt() ?? 0,
      engineReady: map['engineReady'] == true,
      appVersionCode: switch (map['appVersionCode']) {
        final int v when v >= 0 => v,
        _ => 0,
      },
    );
  }
}
