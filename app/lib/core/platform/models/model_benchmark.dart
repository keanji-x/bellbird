/// Performance tier derived from measured Real-Time Factor (`RTF = elapsed / audio`).
enum BenchmarkTier {
  smooth,
  marginal,
  slow;

  /// Exact v4 thresholds:
  /// - `< 0.8` -> [smooth]
  /// - `0.8 <= rtf <= 1.0` -> [marginal]
  /// - `> 1.0` -> [slow]
  static BenchmarkTier fromRtf(double rtf) {
    if (rtf < 0.8) return BenchmarkTier.smooth;
    if (rtf <= 1.0) return BenchmarkTier.marginal;
    return BenchmarkTier.slow;
  }
}

/// Persisted benchmark snapshot bound to a single installed model on this device.
class ModelBenchmarkRecord {
  const ModelBenchmarkRecord({
    required this.modelKey,
    required this.modelName,
    required this.modelSourceKey,
    required this.rtf,
    this.firstPcmMs,
    this.htpActive,
    this.chipCode = '',
    this.hexagonArch = '',
    this.testedAtMs = 0,
  });

  final String modelKey;
  final String modelName;
  final String modelSourceKey;
  final double rtf;
  final int? firstPcmMs;

  /// Unknown acceleration MUST remain `null` and never be coerced to `false` (CPU).
  final bool? htpActive;
  final String chipCode;
  final String hexagonArch;
  final int testedAtMs;

  BenchmarkTier get tier => BenchmarkTier.fromRtf(rtf);

  static String recordKey(String modelSourceKey, String modelName) {
    final source = modelSourceKey.trim();
    final name = modelName.trim();
    return source.isEmpty ? name : '$source:$name';
  }

  static ModelBenchmarkRecord? tryFromMap(Object? raw) {
    if (raw is! Map) return null;
    final rawName = raw['modelName'];
    if (rawName is! String) return null;
    final modelName = rawName.trim();
    if (modelName.isEmpty) return null;

    final rawSource = raw['modelSourceKey'];
    final String modelSourceKey;
    if (rawSource == null) {
      modelSourceKey = '';
    } else if (rawSource is String) {
      modelSourceKey = rawSource.trim();
    } else {
      return null;
    }

    final rawRtf = raw['rtf'];
    if (rawRtf is! num) return null;
    final rtf = rawRtf.toDouble();
    if (!rtf.isFinite || rtf <= 0.0) return null;

    final rawFirstPcm = raw['firstPcmMs'];
    final int? firstPcmMs;
    if (rawFirstPcm == null) {
      firstPcmMs = null;
    } else if (rawFirstPcm is num &&
        rawFirstPcm.isFinite &&
        rawFirstPcm >= 0 &&
        rawFirstPcm == rawFirstPcm.roundToDouble()) {
      firstPcmMs = rawFirstPcm.toInt();
    } else {
      return null;
    }

    final rawHtp = raw['htpActive'];
    final bool? htpActive;
    if (rawHtp == null) {
      htpActive = null;
    } else if (rawHtp is bool) {
      htpActive = rawHtp;
    } else {
      return null;
    }

    final rawChip = raw['chipCode'];
    final String chipCode;
    if (rawChip == null) {
      chipCode = '';
    } else if (rawChip is String) {
      chipCode = rawChip.trim();
    } else {
      return null;
    }

    final rawArch = raw['hexagonArch'];
    final String hexagonArch;
    if (rawArch == null) {
      hexagonArch = '';
    } else if (rawArch is String) {
      hexagonArch = rawArch.trim();
    } else {
      return null;
    }

    final rawTested = raw['testedAtMs'];
    final int testedAtMs;
    if (rawTested == null) {
      testedAtMs = 0;
    } else if (rawTested is num && rawTested.isFinite && rawTested >= 0) {
      testedAtMs = rawTested.toInt();
    } else {
      return null;
    }

    final expectedKey = recordKey(modelSourceKey, modelName);
    final rawKey = raw['modelKey'];
    final String modelKey;
    if (rawKey == null) {
      modelKey = expectedKey;
    } else if (rawKey is String) {
      final trimmed = rawKey.trim();
      if (trimmed.isEmpty) {
        modelKey = expectedKey;
      } else if (trimmed == expectedKey) {
        modelKey = trimmed;
      } else {
        return null;
      }
    } else {
      return null;
    }

    return ModelBenchmarkRecord(
      modelKey: modelKey,
      modelName: modelName,
      modelSourceKey: modelSourceKey,
      rtf: rtf,
      firstPcmMs: firstPcmMs,
      htpActive: htpActive,
      chipCode: chipCode,
      hexagonArch: hexagonArch,
      testedAtMs: testedAtMs,
    );
  }

  /// Crisp single-line summary for clipboard sharing across community devices.
  String formatCopySummary({required bool isZh}) {
    final chipParts = [
      if (chipCode.trim().isNotEmpty) chipCode.trim(),
      if (hexagonArch.trim().isNotEmpty) hexagonArch.trim(),
    ];
    final chipLabel = chipParts.isEmpty
        ? (isZh ? '未知芯片' : 'Unknown chip')
        : chipParts.join(' ');
    final tierLabel = switch (tier) {
      BenchmarkTier.smooth => isZh ? '流畅' : 'Smooth',
      BenchmarkTier.marginal => isZh ? '勉强' : 'Marginal',
      BenchmarkTier.slow => isZh ? '跟不上' : 'Too slow',
    };
    final ttfaLabel = firstPcmMs != null ? '$firstPcmMs ms' : '--';
    final backendLabel = switch (htpActive) {
      true => 'NPU',
      false => 'CPU',
      null => isZh ? '未知' : 'Unknown',
    };
    final rtfText = rtf.toStringAsFixed(3);
    return isZh
        ? 'Bellbird 跑分 | $modelName | $chipLabel | RTF $rtfText（$tierLabel）| TTFA $ttfaLabel | $backendLabel'
        : 'Bellbird Benchmark | $modelName | $chipLabel | RTF $rtfText ($tierLabel) | TTFA $ttfaLabel | $backendLabel';
  }
}

/// Result envelope returned by `runModelBenchmark()`.
class ModelBenchmarkRunResult {
  const ModelBenchmarkRunResult({
    required this.ok,
    this.code,
    this.record,
  });

  final bool ok;
  final String? code;
  final ModelBenchmarkRecord? record;

  factory ModelBenchmarkRunResult.fromMap(Map<dynamic, dynamic>? map) {
    if (map == null) {
      return const ModelBenchmarkRunResult(ok: false, code: 'NO_RESULT');
    }
    final ok = map['ok'] == true;
    final rawCode = map['code'];
    final code = rawCode is String ? rawCode : null;
    final record = ok ? ModelBenchmarkRecord.tryFromMap(map) : null;
    if (ok && record == null) {
      return const ModelBenchmarkRunResult(ok: false, code: 'INVALID_RESULT');
    }
    return ModelBenchmarkRunResult(ok: ok, code: code, record: record);
  }
}
