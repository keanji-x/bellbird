/// Pure-Dart prompt compiler, playback mode enum, and immutable track plan
/// for Infinity FM. Zero Flutter UI dependencies.
library;

import 'dart:convert';
import 'dart:math' as math;

import '../../../core/platform/models/music_platform_models.dart';

/// Explicit playback mode governing rolling continuation and lifecycle rules.
enum MusicPlaybackMode {
  radio,
  lockedOneShot,
  localPreview,
}

/// Immutable compiled track generation plan ready for serialization to Rust
/// `MusicRequestParams`.
class MusicTrackPlan {
  const MusicTrackPlan({
    required this.planId,
    required this.mode,
    required this.stationId,
    required this.stationRevision,
    required this.compiledCaption,
    required this.compiledLyrics,
    required this.durationSecs,
    required this.bpm,
    required this.keyscale,
    required this.timesignature,
    required this.seed,
    required this.renderMode,
    required this.allowRolling,
    this.lyricId,
    this.lyricRevision,
    this.lyricTitleSnapshot,
    this.lyricsSnapshot,
    required this.isVocal,
    required this.estimatedLyricTokens,
    required this.lyricTokenLimit,
    required this.exceedsLyricCapacity,
  });

  final String planId;
  final MusicPlaybackMode mode;
  final String stationId;
  final int stationRevision;
  final String compiledCaption;
  final String compiledLyrics;
  final double durationSecs;
  final int bpm;
  final String keyscale;
  final String timesignature;
  final int seed;
  final MusicRenderMode renderMode;
  final bool allowRolling;
  final String? lyricId;
  final int? lyricRevision;
  final String? lyricTitleSnapshot;
  final String? lyricsSnapshot;
  final bool isVocal;
  final int estimatedLyricTokens;
  final int lyricTokenLimit;
  final bool exceedsLyricCapacity;

  /// Serializes this plan to Rust `MusicRequestParams` JSON.
  /// Always sends `'language': 'auto'` so multilingual lyrics auto-detect.
  String toRequestJson({
    String? rollingSessionId,
    bool? continueRolling,
    bool warmupOnly = false,
  }) {
    final sid = rollingSessionId?.trim() ?? '';
    final shouldContinue =
        allowRolling && (continueRolling ?? allowRolling) && sid.isNotEmpty;
    final payload = <String, Object?>{
      'caption': compiledCaption,
      'lyrics': compiledLyrics,
      'duration_secs': durationSecs,
      'quality_profile': renderMode.qualityProfile,
      'bpm': bpm,
      'keyscale': keyscale,
      'timesignature': timesignature,
      'language': 'auto',
      'seed': seed < 0 ? 0 : seed,
      'continue_rolling': shouldContinue,
      if (sid.isNotEmpty) 'rolling_session_id': sid,
      if (warmupOnly) 'warmup_only': true,
    };
    return jsonEncode(payload);
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is MusicTrackPlan &&
          other.planId == planId &&
          other.mode == mode &&
          other.stationId == stationId &&
          other.stationRevision == stationRevision &&
          other.compiledCaption == compiledCaption &&
          other.compiledLyrics == compiledLyrics &&
          other.durationSecs == durationSecs &&
          other.bpm == bpm &&
          other.keyscale == keyscale &&
          other.timesignature == timesignature &&
          other.seed == seed &&
          other.renderMode == renderMode &&
          other.allowRolling == allowRolling &&
          other.lyricId == lyricId &&
          other.lyricRevision == lyricRevision &&
          other.lyricTitleSnapshot == lyricTitleSnapshot &&
          other.lyricsSnapshot == lyricsSnapshot &&
          other.isVocal == isVocal &&
          other.estimatedLyricTokens == estimatedLyricTokens &&
          other.lyricTokenLimit == lyricTokenLimit &&
          other.exceedsLyricCapacity == exceedsLyricCapacity;

  @override
  int get hashCode => Object.hashAll([
    planId,
    mode,
    stationId,
    stationRevision,
    compiledCaption,
    compiledLyrics,
    durationSecs,
    bpm,
    keyscale,
    timesignature,
    seed,
    renderMode,
    allowRolling,
    lyricId,
    lyricRevision,
    lyricTitleSnapshot,
    lyricsSnapshot,
    isVocal,
    estimatedLyricTokens,
    lyricTokenLimit,
    exceedsLyricCapacity,
  ]);
}

/// Pure, stateless compiler translating neutral station acoustics + optional
/// lyrics + dynamic [MusicCapabilities] into an immutable [MusicTrackPlan].
class MusicPromptCompiler {
  const MusicPromptCompiler._();

  static const double framesPerSecond = 25.0;
  static const int defaultWindowFrames = 256;
  static const int defaultWindowStrideFrames = 240;
  static const double defaultInstrumentalDurationSecs = 28.16;
  static const double defaultMinVocalWindowSecs = 29.44;
  static const double defaultMaxVocalDurationSecs = 106.24;
  static const int defaultLyricsMaxTokens = 384;

  static final RegExp _multiSpaceRe = RegExp(r'\s+');
  static final RegExp _trailingClausePunctRe = RegExp(r'[,;\s]+$');
  static final RegExp _standaloneInstrumentalClauseRe = RegExp(
    r'^(?:(?:purely|strictly|entirely|fully|100%|all)\s+)?instrumental(?:\s+(?:only|track|version))?\.?$|'
    r'^(?:no|without)\s+vocals?\.?$|'
    r'^vocal[\s-]?free\.?$|'
    r'^no\s+singing\.?$',
    caseSensitive: false,
  );
  static final RegExp _trailingInstrumentalPolarityRe = RegExp(
    r'(?:^|[,;(]\s*)(?:(?:(?:purely|strictly|entirely|fully|100%|all)\s+)?instrumental(?:\s+(?:only|track|version))?|(?:no|without)\s+vocals?|vocal[\s-]?free|no\s+singing)[.)\s]*$',
    caseSensitive: false,
  );
  static final RegExp _hasVocalCueRe = RegExp(
    r'\b(?:vocals?|singing|singer|sung|voice|choir|rap|rapping|rapper|vocalist)\b',
    caseSensitive: false,
  );

  static final RegExp _sectionTagLineRe = RegExp(
    r'^\s*\[(verse|chorus|bridge|outro|instrumental)\]\s*$',
    caseSensitive: false,
  );
  static final RegExp _inlineSectionTagRe = RegExp(
    r'\[(verse|chorus|bridge|outro|instrumental)\]',
    caseSensitive: false,
  );
  static final RegExp _unicodeLetterOrNumberRe = RegExp(
    r'[\p{L}\p{N}]',
    unicode: true,
  );
  static final RegExp _cjkAndKanaCharRe = RegExp(
    r'[\u3040-\u309F\u30A0-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uFF66-\uFF9D]',
  );
  static final RegExp _seaScriptRunRe = RegExp(
    r'[\u0E00-\u0EFF\u1000-\u109F\u1780-\u17FF]+',
  );
  static final RegExp _unicodeWordRe = RegExp(
    r"[\p{L}]+(?:['-][\p{L}]+)*",
    unicode: true,
  );
  static final RegExp _unicodeTokenWordRe = RegExp(
    r"[\p{L}\p{N}]+(?:['-][\p{L}\p{N}]+)*",
    unicode: true,
  );
  static final RegExp _digitRunRe = RegExp(r'[\p{N}]+', unicode: true);
  static final RegExp _vowelGroupRe = RegExp(
    r'[aeiouyàáâãäåèéêëìíîïòóôõöøùúûüýÿāăąēĕėęěīĭįōŏőūŭůűаеёиоуыэюяαεηιουωάέήίόύώ]+',
    caseSensitive: false,
  );
  static final RegExp _latinOrCyrillicOrGreekRe = RegExp(
    r'[\u0041-\u024F\u0370-\u03FF\u0400-\u04FF]',
  );
  static final RegExp _punctRe = RegExp(
    r'[^\s\p{L}\p{N}\p{M}]',
    unicode: true,
  );

  static bool _isOpenParen(String ch) => ch == '(' || ch == '\uFF08';
  static bool _isCloseParen(String ch) => ch == ')' || ch == '\uFF09';
  static bool _isClauseSep(String ch) =>
      ch == ',' || ch == ';' || ch == '\uFF0C' || ch == '\uFF1B';

  /// Strips only standalone instrumental polarity clauses, recursively
  /// handling arbitrarily nested `(...)` and `（...）` groups.
  static String stripInstrumentalPolarity(String rawCaption) {
    final trimmed = rawCaption.trim();
    if (trimmed.isEmpty) return '';
    return _stripPolarityClauses(trimmed);
  }

  static String _stripPolarityClauses(String text) {
    final clauses = <String>[];
    final buf = StringBuffer();
    int depth = 0;
    for (var i = 0; i < text.length; i++) {
      final ch = text[i];
      if (_isOpenParen(ch)) {
        depth++;
        buf.write(ch);
      } else if (_isCloseParen(ch)) {
        if (depth > 0) depth--;
        buf.write(ch);
      } else if (depth == 0 && _isClauseSep(ch)) {
        clauses.add(buf.toString());
        buf.clear();
      } else {
        buf.write(ch);
      }
    }
    clauses.add(buf.toString());

    final kept = <String>[];
    for (final rawClause in clauses) {
      final cleaned = _cleanBalancedParens(rawClause)
          .replaceAll(_multiSpaceRe, ' ')
          .trim();
      if (cleaned.isEmpty || _standaloneInstrumentalClauseRe.hasMatch(cleaned)) {
        continue;
      }
      kept.add(cleaned);
    }
    return kept.join(', ');
  }

  static String _cleanBalancedParens(String clause) {
    final out = StringBuffer();
    var i = 0;
    while (i < clause.length) {
      final ch = clause[i];
      if (_isOpenParen(ch)) {
        final closeIdx = _findMatchingCloseParen(clause, i);
        if (closeIdx > i) {
          final inner = clause.substring(i + 1, closeIdx);
          final cleanedInner = _stripPolarityClauses(inner);
          if (cleanedInner.isNotEmpty) {
            out
              ..write(ch)
              ..write(cleanedInner)
              ..write(clause[closeIdx]);
          }
          i = closeIdx + 1;
          continue;
        }
      }
      out.write(ch);
      i++;
    }
    return out.toString();
  }

  static int _findMatchingCloseParen(String text, int openIndex) {
    int depth = 1;
    for (var j = openIndex + 1; j < text.length; j++) {
      final ch = text[j];
      if (_isOpenParen(ch)) {
        depth++;
      } else if (_isCloseParen(ch)) {
        depth--;
        if (depth == 0) return j;
      }
    }
    return -1;
  }

  /// Compiles a base style caption with exact instrumental or vocal polarity.
  static String compileCaption({
    required String baseCaption,
    required bool isVocal,
  }) {
    final trimmed = baseCaption.trim();
    if (!isVocal) {
      if (trimmed.isEmpty) return 'instrumental';
      if (_trailingInstrumentalPolarityRe.hasMatch(trimmed)) {
        return trimmed;
      }
      final base = trimmed.replaceAll(_trailingClausePunctRe, '');
      return base.isEmpty ? 'instrumental' : '$base, instrumental';
    }

    final cleaned = stripInstrumentalPolarity(trimmed);
    if (cleaned.isEmpty) {
      return 'expressive lead vocal, clear singing';
    }
    if (_hasVocalCueRe.hasMatch(cleaned)) {
      return cleaned;
    }
    return '$cleaned, expressive lead vocal, clear singing';
  }

  /// Analyzes normalized lyrics for singing syllables, structural cues, and
  /// whether any actual vocal text exists beyond section tags.
  static ({
    bool hasVocalText,
    double syllables,
    int lines,
    int vocalSections,
    int instrumentalBreaks,
    int tags,
    int newlines,
    int punctuation,
  })
  _analyzeLyrics(String normalizedLyrics) {
    if (normalizedLyrics.isEmpty) {
      return (
        hasVocalText: false,
        syllables: 0.0,
        lines: 0,
        vocalSections: 0,
        instrumentalBreaks: 0,
        tags: 0,
        newlines: 0,
        punctuation: 0,
      );
    }
    final expanded = normalizedLyrics
        .replaceAllMapped(
          _inlineSectionTagRe,
          (m) => '\n[${m.group(1)!.toLowerCase()}]\n',
        )
        .trim();
    final rawLines = expanded.split('\n');
    int vocalLines = 0;
    int vocalSections = 0;
    int instrumentalBreaks = 0;
    int tags = 0;
    int punctuation = 0;
    double syllables = 0.0;
    bool hasVocalChar = false;
    bool openSectionHasText = false;
    bool currentTagIsVocal = false;

    void closeVocalSectionIfPopulated() {
      if (openSectionHasText) {
        vocalSections++;
        openSectionHasText = false;
      }
    }

    for (final line in rawLines) {
      final tagMatch = _sectionTagLineRe.firstMatch(line);
      if (tagMatch != null) {
        closeVocalSectionIfPopulated();
        tags++;
        final tag = tagMatch.group(1)!.toLowerCase();
        if (tag == 'instrumental') {
          instrumentalBreaks++;
          currentTagIsVocal = false;
        } else {
          currentTagIsVocal = true;
        }
        continue;
      }
      final trimmedLine = line.trim();
      if (trimmedLine.isEmpty) {
        if (!currentTagIsVocal) {
          closeVocalSectionIfPopulated();
        }
        continue;
      }
      if (!_unicodeLetterOrNumberRe.hasMatch(trimmedLine)) {
        punctuation += _punctRe.allMatches(trimmedLine).length;
        continue;
      }
      vocalLines++;
      hasVocalChar = true;
      openSectionHasText = true;
      currentTagIsVocal = false;
      syllables += _estimateLineSyllables(trimmedLine);
      punctuation += _punctRe.allMatches(trimmedLine).length;
    }
    closeVocalSectionIfPopulated();

    final hasVocalText = vocalLines > 0 && hasVocalChar;
    final effectiveSyllables =
        hasVocalText && syllables <= 0.0 ? vocalLines.toDouble() : syllables;
    return (
      hasVocalText: hasVocalText,
      syllables: effectiveSyllables,
      lines: vocalLines,
      vocalSections: vocalSections,
      instrumentalBreaks: instrumentalBreaks,
      tags: tags,
      newlines: '\n'.allMatches(normalizedLyrics).length,
      punctuation: punctuation,
    );
  }

  static double _estimateLineSyllables(String line) {
    double count = 0.0;
    // Count CJK, Hiragana, Katakana, halfwidth Katakana, and Hangul once each.
    count += _cjkAndKanaCharRe.allMatches(line).length;
    var rest = line.replaceAll(_cjkAndKanaCharRe, ' ');

    // Southeast Asian scripts (Thai, Lao, Myanmar, Khmer): estimate by base
    // letter count excluding combining marks.
    rest = rest.replaceAllMapped(_seaScriptRunRe, (match) {
      final baseChars = match
          .group(0)!
          .replaceAll(RegExp(r'\p{M}', unicode: true), '')
          .length;
      count += math.max(1, (baseChars / 2.0).ceil());
      return ' ';
    });

    // Remaining Unicode words (Latin + accents, Cyrillic/Russian, Greek,
    // Arabic, Hebrew, Devanagari, etc.).
    for (final match in _unicodeWordRe.allMatches(rest)) {
      count += _estimateWordSyllables(match.group(0)!);
    }
    rest = rest.replaceAll(_unicodeWordRe, ' ');

    // Digit runs (including non-ASCII Unicode digits).
    for (final match in _digitRunRe.allMatches(rest)) {
      final len = match.group(0)!.length;
      count += math.max(1, (len + 1) ~/ 2);
    }
    return count;
  }

  static int _estimateWordSyllables(String word) {
    final lower = word.toLowerCase();
    if (_latinOrCyrillicOrGreekRe.hasMatch(lower)) {
      if (lower.length <= 3) return 1;
      var groups = _vowelGroupRe.allMatches(lower).length;
      if (groups == 0) return math.max(1, (lower.length / 2.5).ceil());
      if (lower.endsWith('e') && !lower.endsWith('le') && groups > 1) {
        groups--;
      }
      return math.max(1, groups);
    }
    // Abjads / other scripts without explicit vowels (e.g. Arabic, Hebrew).
    return math.max(1, (lower.length / 2.5).ceil());
  }

  /// Conservative token estimate aligned against native tokenizer bounds so
  /// callers can warn before hitting `lyricsMaxTokens` without truncating text.
  static int estimateLyricTokens(String rawLyrics) {
    final normalized = _normalizeLyrics(rawLyrics);
    if (normalized.isEmpty) return 0;
    final analysis = _analyzeLyrics(normalized);
    if (!analysis.hasVocalText && analysis.tags == 0) return 0;

    final bodyWithoutTags = normalized
        .replaceAll(_inlineSectionTagRe, ' ')
        .trim();
    final cjkCount = _cjkAndKanaCharRe.allMatches(bodyWithoutTags).length;
    var rest = bodyWithoutTags.replaceAll(_cjkAndKanaCharRe, ' ');

    int seaTokens = 0;
    rest = rest.replaceAllMapped(_seaScriptRunRe, (match) {
      seaTokens += match.group(0)!.length;
      return ' ';
    });

    int wordTokens = 0;
    for (final match in _unicodeTokenWordRe.allMatches(rest)) {
      wordTokens += math.max(1, (match.group(0)!.length / 4.0).ceil());
    }
    const framingOverheadTokens = 16;
    return framingOverheadTokens +
        (analysis.tags * 3) +
        cjkCount +
        seaTokens +
        wordTokens +
        (analysis.newlines / 2.0).ceil() +
        (analysis.punctuation / 3.0).ceil();
  }

  /// Continuously estimates a legal window-aligned vocal duration in seconds
  /// from lyric syllables, line/section pacing, BPM, and model capabilities.
  static double estimateVocalDurationSecs({
    required String rawLyrics,
    required int bpm,
    MusicCapabilities? capabilities,
  }) {
    final (windowFrames, strideFrames) = _resolveWindowGeometry(capabilities);
    final maxCapSecs = _resolveMaxVocalDurationSecs(capabilities);
    final minWindowSecs = math.min(
      _resolveMinVocalWindowSecs(capabilities, windowFrames, strideFrames),
      maxCapSecs,
    );

    final normalized = _normalizeLyrics(rawLyrics);
    final analysis = _analyzeLyrics(normalized);
    if (!analysis.hasVocalText) {
      return _roundHundredths(
        _snapToWindowSecs(
          minWindowSecs,
          windowFrames: windowFrames,
          strideFrames: strideFrames,
          maxSecs: maxCapSecs,
        ),
      );
    }

    final clampedBpm = bpm.clamp(60, 160);
    final bpmFactor = (96.0 / clampedBpm).clamp(0.78, 1.32);
    final singingRateSylPerSec = 3.0 / bpmFactor;
    final breathSecs =
        math.max(0, analysis.lines - 1) * 0.55 +
        math.max(0, analysis.vocalSections - 1) * 1.4 +
        analysis.instrumentalBreaks * 4.0;
    const introOutroSecs = 6.0;
    final rawSecs =
        introOutroSecs +
        (analysis.syllables / singingRateSylPerSec) +
        breathSecs;
    final clampedTarget = rawSecs.clamp(minWindowSecs, maxCapSecs);
    return _roundHundredths(
      _snapToWindowSecs(
        clampedTarget,
        windowFrames: windowFrames,
        strideFrames: strideFrames,
        maxSecs: maxCapSecs,
      ),
    );
  }

  static (int, int) _resolveWindowGeometry(MusicCapabilities? capabilities) {
    if (capabilities != null &&
        capabilities.windowFrames > 0 &&
        capabilities.windowStrideFrames > 0) {
      return (capabilities.windowFrames, capabilities.windowStrideFrames);
    }
    return (defaultWindowFrames, defaultWindowStrideFrames);
  }

  static double _resolveMaxVocalDurationSecs(MusicCapabilities? capabilities) {
    if (capabilities != null && capabilities.maxDurationMs > 0) {
      return math.min(
        defaultMaxVocalDurationSecs,
        capabilities.maxDurationMs / 1000.0,
      );
    }
    return defaultMaxVocalDurationSecs;
  }

  static double _resolveMinVocalWindowSecs(
    MusicCapabilities? capabilities,
    int windowFrames,
    int strideFrames,
  ) {
    if (capabilities != null && capabilities.recommendedSegmentMs > 0) {
      return capabilities.recommendedSegmentMs / 1000.0;
    }
    if (windowFrames == defaultWindowFrames &&
        strideFrames == defaultWindowStrideFrames) {
      return defaultMinVocalWindowSecs;
    }
    return defaultInstrumentalDurationSecs;
  }

  static double _snapToWindowSecs(
    double targetSecs, {
    required int windowFrames,
    required int strideFrames,
    required double maxSecs,
  }) {
    final targetFrames = targetSecs * framesPerSecond;
    final k = targetFrames <= windowFrames + 1e-6
        ? 1
        : 1 + ((targetFrames - windowFrames - 1e-6) / strideFrames).ceil();
    final candidateFrames = windowFrames + (k - 1) * strideFrames;
    final candidateSecs = candidateFrames / framesPerSecond;
    if (candidateSecs <= maxSecs + 1e-6) {
      return candidateSecs;
    }
    if (k > 1) {
      final prevFrames = windowFrames + (k - 2) * strideFrames;
      final prevSecs = prevFrames / framesPerSecond;
      if (prevSecs <= maxSecs + 1e-6 && prevSecs > 0.0) {
        return prevSecs;
      }
    }
    return maxSecs;
  }

  static double _roundHundredths(double value) =>
      double.parse(value.toStringAsFixed(2));

  static String _normalizeLyrics(String? raw) =>
      (raw ?? '').replaceAll('\r\n', '\n').replaceAll('\r', '\n').trim();

  /// Single entry point compiling station acoustics, optional lyrics, playback
  /// mode, and dynamic model capabilities into an immutable [MusicTrackPlan].
  static MusicTrackPlan compile({
    String? planId,
    required String stationId,
    int stationRevision = 1,
    required String baseCaption,
    required int bpm,
    String keyscale = 'C minor',
    String timesignature = '4',
    required int seed,
    MusicRenderMode renderMode = MusicRenderMode.extreme,
    MusicPlaybackMode mode = MusicPlaybackMode.radio,
    bool rollingRequested = false,
    String? lyrics,
    String? lyricId,
    int? lyricRevision,
    String? lyricTitleSnapshot,
    MusicCapabilities? capabilities,
    double? durationSecsOverride,
  }) {
    final safeRevision = stationRevision < 1 ? 1 : stationRevision;
    final safeBpm = bpm.clamp(40, 240);
    final safeSeed = seed < 0 ? 0 : seed;
    final safeKeyscale = keyscale.trim().isNotEmpty ? keyscale.trim() : 'C minor';
    final safeTimeSig =
        timesignature.trim().isNotEmpty ? timesignature.trim() : '4';

    final normalizedLyrics = _normalizeLyrics(lyrics);
    final analysis = _analyzeLyrics(normalizedLyrics);
    final isVocal = analysis.hasVocalText;
    final compiledLyrics = isVocal ? normalizedLyrics : '';
    final compiledCaption = compileCaption(
      baseCaption: baseCaption,
      isVocal: isVocal,
    );

    final double durationSecs;
    if (durationSecsOverride != null && durationSecsOverride.isFinite) {
      durationSecs = durationSecsOverride.clamp(2.0, 120.0);
    } else if (isVocal) {
      durationSecs = estimateVocalDurationSecs(
        rawLyrics: compiledLyrics,
        bpm: safeBpm,
        capabilities: capabilities,
      );
    } else if (capabilities != null && capabilities.recommendedSegmentMs > 0) {
      durationSecs = _roundHundredths(
        (capabilities.recommendedSegmentMs / 1000.0).clamp(2.0, 120.0),
      );
    } else {
      durationSecs = defaultInstrumentalDurationSecs;
    }

    final allowRolling =
        mode == MusicPlaybackMode.radio && !isVocal && rollingRequested;
    final tokenLimit =
        (capabilities != null && capabilities.lyricsMaxTokens > 0)
            ? capabilities.lyricsMaxTokens
            : defaultLyricsMaxTokens;
    final estimatedTokens = isVocal ? estimateLyricTokens(compiledLyrics) : 0;
    final exceedsCapacity = isVocal && estimatedTokens > tokenLimit;

    final cleanLyricId = (isVocal && lyricId != null && lyricId.trim().isNotEmpty)
        ? lyricId.trim()
        : null;
    final cleanLyricRevision = isVocal && cleanLyricId != null
        ? ((lyricRevision != null && lyricRevision >= 1) ? lyricRevision : 1)
        : null;
    final cleanTitleSnapshot =
        (isVocal &&
                lyricTitleSnapshot != null &&
                lyricTitleSnapshot.trim().isNotEmpty)
            ? lyricTitleSnapshot.trim()
            : null;
    final resolvedPlanId = (planId != null && planId.trim().isNotEmpty)
        ? planId.trim()
        : '$stationId:r$safeRevision:${mode.name}:'
              '${cleanLyricId ?? "inst"}:r${cleanLyricRevision ?? 0}:s$safeSeed';

    return MusicTrackPlan(
      planId: resolvedPlanId,
      mode: mode,
      stationId: stationId,
      stationRevision: safeRevision,
      compiledCaption: compiledCaption,
      compiledLyrics: compiledLyrics,
      durationSecs: durationSecs,
      bpm: safeBpm,
      keyscale: safeKeyscale,
      timesignature: safeTimeSig,
      seed: safeSeed,
      renderMode: renderMode,
      allowRolling: allowRolling,
      lyricId: cleanLyricId,
      lyricRevision: cleanLyricRevision,
      lyricTitleSnapshot: cleanTitleSnapshot,
      lyricsSnapshot: isVocal ? compiledLyrics : null,
      isVocal: isVocal,
      estimatedLyricTokens: estimatedTokens,
      lyricTokenLimit: tokenLimit,
      exceedsLyricCapacity: exceedsCapacity,
    );
  }
}
