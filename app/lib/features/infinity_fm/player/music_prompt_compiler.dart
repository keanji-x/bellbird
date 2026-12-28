/// Pure-Dart prompt compiler, playback mode enum, and immutable track plan
/// for Infinity FM. Zero Flutter UI dependencies.
library;

import 'dart:convert';
import 'dart:math' as math;

import '../../../core/platform/models/music_platform_models.dart';

/// Explicit playback mode governing song lifecycle rules.
enum MusicPlaybackMode { radio, lockedOneShot, localPreview }

/// Immutable compiled track generation plan ready for Rust `MusicRequestParams`.
class MusicTrackPlan {
  const MusicTrackPlan({
    required this.planId,
    required this.mode,
    required this.stationId,
    required this.stationRevision,
    required this.compiledCaption,
    required this.compiledLyrics,
    required this.durationSecs,
    this.maxDurationSecs,
    required this.bpm,
    required this.keyscale,
    required this.timesignature,
    required this.seed,
    required this.renderMode,
    this.lyricId,
    this.lyricRevision,
    this.lyricTitleSnapshot,
    this.lyricsSnapshot,
    required this.isVocal,
    required this.estimatedLyricTokens,
    required this.lyricTokenLimit,
    required this.exceedsLyricCapacity,
    this.estimatedPromptTokens = 0,
    this.promptTokenLimit = MusicPromptCompiler.defaultPromptMaxTokens,
    this.exceedsPromptCapacity = false,
    this.combinedTextTokens = 0,
    this.textBudgetLimit = MusicPromptCompiler.defaultTextBudgetTokens,
    this.exceedsTextBudget = false,
  });

  final String planId, stationId, compiledCaption, compiledLyrics;
  final String keyscale, timesignature;
  final MusicPlaybackMode mode;
  final MusicRenderMode renderMode;
  final int stationRevision,
      bpm,
      seed,
      estimatedLyricTokens,
      lyricTokenLimit,
      estimatedPromptTokens,
      promptTokenLimit,
      combinedTextTokens,
      textBudgetLimit;
  final double durationSecs;
  final double? maxDurationSecs;
  final bool isVocal,
      exceedsLyricCapacity,
      exceedsPromptCapacity,
      exceedsTextBudget;
  final String? lyricId, lyricTitleSnapshot, lyricsSnapshot;
  final int? lyricRevision;

  List<Object?> get _props => [
    planId, mode, stationId, stationRevision, compiledCaption, compiledLyrics,
    durationSecs, maxDurationSecs, bpm, keyscale, timesignature, seed, renderMode,
    lyricId, lyricRevision, lyricTitleSnapshot, lyricsSnapshot, isVocal,
    estimatedLyricTokens, lyricTokenLimit, exceedsLyricCapacity,
    estimatedPromptTokens, promptTokenLimit, exceedsPromptCapacity,
    combinedTextTokens, textBudgetLimit, exceedsTextBudget,
  ];

  /// Serializes this plan to Rust `MusicRequestParams` JSON (`language=auto`).
  String toRequestJson({bool warmupOnly = false}) {
    return jsonEncode(<String, Object?>{
      'caption': compiledCaption,
      'lyrics': compiledLyrics,
      'duration_secs': durationSecs,
      if (!warmupOnly && maxDurationSecs != null)
        'max_duration_secs': maxDurationSecs,
      'quality_profile': renderMode.qualityProfile,
      'bpm': bpm,
      'keyscale': keyscale,
      'timesignature': timesignature,
      'language': 'auto',
      'seed': seed < 0 ? 0 : seed,
      'continue_rolling': false,
      if (warmupOnly) 'warmup_only': true,
    });
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) return true;
    if (other is! MusicTrackPlan) return false;
    final a = _props, b = other._props;
    for (var i = 0; i < a.length; i++) {
      if (a[i] != b[i]) return false;
    }
    return true;
  }

  @override
  int get hashCode => Object.hashAll(_props);
}

/// Pure, stateless compiler translating neutral station acoustics + optional
/// lyrics + dynamic [MusicCapabilities] into an immutable [MusicTrackPlan].
class MusicPromptCompiler {
  const MusicPromptCompiler._();

  static const double framesPerSecond = 25.0;
  /// Protocol-level duration safety envelope (matching Rust `voice-ace` / `voice-service`).
  static const double protocolMinDurationSecs = 2.0;
  static const double protocolMaxDurationSecs = 600.0;
  /// Conservative fallback ceiling used ONLY when dynamic [MusicCapabilities] are unavailable.
  static const double defaultFallbackMaxDurationSecs = 120.0;
  static const int defaultWindowFrames = 256;
  static const int defaultWindowStrideFrames = 240;
  static const double defaultInstrumentalDurationSecs = 28.16;
  /// Full multi-window instrumental phrase length (6 windows on `cap=3072` models).
  static const double defaultFullInstrumentalDurationSecs = 58.24;
  static const double defaultMinVocalWindowSecs = 29.44;
  static const double defaultMaxVocalDurationSecs = 106.24;
  /// Headroom added to vocal requests (`3 × 240f` windows) so LM can emit natural EOS.
  static const double defaultVocalEosHeadroomSecs = 28.8;

  /// Dynamic maximum duration derived from loaded model [capabilities] (bounded only by the
  /// protocol envelope `[protocolMinDurationSecs, protocolMaxDurationSecs]`), falling back to
  /// [defaultFallbackMaxDurationSecs] when capabilities have not been queried yet.
  static double effectiveMaxDurationSecs(MusicCapabilities? capabilities) {
    if (capabilities != null && capabilities.maxDurationMs > 0) {
      return (capabilities.maxDurationMs / 1000.0)
          .clamp(protocolMinDurationSecs, protocolMaxDurationSecs);
    }
    return defaultFallbackMaxDurationSecs;
  }

  /// Dynamic vocal ceiling: trusts the engine-reported [capabilities.maxDurationMs] when loaded
  /// (the engine's per-prompt resolver enforces exact prefix + audio capacity), falling back to
  /// [defaultMaxVocalDurationSecs] when capabilities are unavailable.
  static double effectiveVocalMaxDurationSecs(MusicCapabilities? capabilities) {
    if (capabilities != null && capabilities.maxDurationMs > 0) {
      return effectiveMaxDurationSecs(capabilities);
    }
    return defaultMaxVocalDurationSecs;
  }
  static const int defaultPromptMaxTokens = 256;
  static const int defaultLyricsMaxTokens = 384;
  static const int defaultTextBudgetTokens = 510;
  /// Conservative token footprint for Rust `prepare_song`'s instrumental
  /// lyrics block (`# Languages\nunknown\n\n# Lyric\n[Instrumental]` + `eos\n`).
  static const int defaultInstrumentalLyricTokens = 14;
  static const int _promptTemplateEnvelopeTokens = 48;
  /// Trailing suffix (`eos + "\n"`, 2 tokens) + at least 1 body token.
  static const int _minSideTokens = 3;

  static final _multiSpaceRe = RegExp(r'\s+');
  static final _trailingClausePunctRe = RegExp(r'[,;\s]+$');
  static final _standalonePolarityRe = RegExp(
    r'^(?:(?:purely|strictly|entirely|fully|100%|all)\s+)?instrumental(?:\s+(?:only|track|version))?\.?$|'
    r'^(?:no|without)\s+vocals?\.?$|'
    r'^vocal[\s-]?free\.?$|'
    r'^no\s+singing\.?$',
    caseSensitive: false,
  );
  static final _trailingPolarityRe = RegExp(
    r'(?:^|[,;(]\s*)(?:(?:(?:purely|strictly|entirely|fully|100%|all)\s+)?instrumental(?:\s+(?:only|track|version))?|(?:no|without)\s+vocals?|vocal[\s-]?free|no\s+singing)[.)\s]*$',
    caseSensitive: false,
  );
  static final _hasVocalCueRe = RegExp(
    r'\b(?:vocals?|singing|singer|sung|voice|choir|rap|rapping|rapper|vocalist)\b',
    caseSensitive: false,
  );
  static final _sectionTagLineRe = RegExp(
    r'^\s*\[(intro|verse|pre[-_]?chorus|chorus|bridge|outro|instrumental)\]\s*$',
    caseSensitive: false,
  );
  static final _inlineSectionTagRe = RegExp(
    r'\[(intro|verse|pre[-_]?chorus|chorus|bridge|outro|instrumental)\]',
    caseSensitive: false,
  );
  static final _letterOrNumRe = RegExp(r'[\p{L}\p{N}]', unicode: true);
  static final _cjkKanaRe = RegExp(
    r'[\u3040-\u309F\u30A0-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uFF66-\uFF9D]',
  );
  static final _seaScriptRe = RegExp(r'[\u0E00-\u0EFF\u1000-\u109F\u1780-\u17FF]+');
  static final _combiningMarkRe = RegExp(r'\p{M}', unicode: true);
  static final _unicodeWordRe = RegExp(r"[\p{L}]+(?:['-][\p{L}]+)*", unicode: true);
  static final _unicodeTokenWordRe = RegExp(
    r"[\p{L}\p{N}]+(?:['-][\p{L}\p{N}]+)*",
    unicode: true,
  );
  static final _digitRunRe = RegExp(r'[\p{N}]+', unicode: true);
  static final _vowelGroupRe = RegExp(
    r'[aeiouyàáâãäåèéêëìíîïòóôõöøùúûüýÿāăąēĕėęěīĭįōŏőūŭůűаеёиоуыэюяαεηιουωάέήίόύώ]+',
    caseSensitive: false,
  );
  static final _vowelScriptRe = RegExp(r'[\u0041-\u024F\u0370-\u03FF\u0400-\u04FF]');
  static final _punctRe = RegExp(r'[^\s\p{L}\p{N}\p{M}]', unicode: true);

  static bool _isOpenParen(String ch) => ch == '(' || ch == '\uFF08';
  static bool _isCloseParen(String ch) => ch == ')' || ch == '\uFF09';
  static bool _isClauseSep(String ch) =>
      ch == ',' || ch == ';' || ch == '\uFF0C' || ch == '\uFF1B';

  /// Strips only standalone instrumental polarity clauses, recursively
  /// handling arbitrarily nested `(...)` and `（...）` groups.
  static String stripInstrumentalPolarity(String rawCaption) {
    final trimmed = rawCaption.trim();
    return trimmed.isEmpty ? '' : _stripPolarityClauses(trimmed);
  }

  static String _stripPolarityClauses(String text) {
    final clauses = <String>[];
    final buf = StringBuffer();
    var depth = 0;
    for (var i = 0; i < text.length; i++) {
      final ch = text[i];
      if (_isOpenParen(ch)) {
        depth++;
      } else if (_isCloseParen(ch) && depth > 0) {
        depth--;
      } else if (depth == 0 && _isClauseSep(ch)) {
        clauses.add(buf.toString());
        buf.clear();
        continue;
      }
      buf.write(ch);
    }
    clauses.add(buf.toString());

    final kept = <String>[];
    for (final raw in clauses) {
      final cleaned = _cleanBalancedParens(raw).replaceAll(_multiSpaceRe, ' ').trim();
      if (cleaned.isNotEmpty && !_standalonePolarityRe.hasMatch(cleaned)) {
        kept.add(cleaned);
      }
    }
    return kept.join(', ');
  }

  static String _cleanBalancedParens(String clause) {
    final out = StringBuffer();
    for (var i = 0; i < clause.length;) {
      final ch = clause[i];
      if (_isOpenParen(ch)) {
        final closeIdx = _findMatchingCloseParen(clause, i);
        if (closeIdx > i) {
          final inner = _stripPolarityClauses(clause.substring(i + 1, closeIdx));
          if (inner.isNotEmpty) {
            out
              ..write(ch)
              ..write(inner)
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
    var depth = 1;
    for (var j = openIndex + 1; j < text.length; j++) {
      if (_isOpenParen(text[j])) {
        depth++;
      } else if (_isCloseParen(text[j]) && --depth == 0) {
        return j;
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
      if (_trailingPolarityRe.hasMatch(trimmed)) return trimmed;
      final base = trimmed.replaceAll(_trailingClausePunctRe, '');
      return base.isEmpty ? 'instrumental' : '$base, instrumental';
    }
    final cleaned = stripInstrumentalPolarity(trimmed);
    if (cleaned.isEmpty) return 'expressive lead vocal, clear singing';
    return _hasVocalCueRe.hasMatch(cleaned)
        ? cleaned
        : '$cleaned, expressive lead vocal, clear singing';
  }

  /// Single-pass script scanner producing both singing syllables and
  /// conservative token counts without duplicate regex passes.
  static ({double syllables, int tokens}) _scanScriptMetrics(String text) {
    var syllables = 0.0;
    var tokens = 0;
    var rest = text.replaceAllMapped(_cjkKanaRe, (_) {
      syllables += 1.0;
      tokens += 1;
      return ' ';
    });
    rest = rest.replaceAllMapped(_seaScriptRe, (m) {
      final run = m.group(0)!;
      final base = run.replaceAll(_combiningMarkRe, '').length;
      syllables += math.max(1, (base / 2.0).ceil());
      tokens += run.length;
      return ' ';
    });
    for (final m in _unicodeTokenWordRe.allMatches(rest)) {
      final tok = m.group(0)!;
      tokens += math.max(1, (tok.length / 4.0).ceil());
      for (final w in _unicodeWordRe.allMatches(tok)) {
        syllables += _estimateWordSyllables(w.group(0)!);
      }
      for (final d in _digitRunRe.allMatches(tok)) {
        syllables += math.max(1, (d.group(0)!.length + 1) ~/ 2);
      }
    }
    return (syllables: syllables, tokens: tokens);
  }

  static int _estimateWordSyllables(String word) {
    final lower = word.toLowerCase();
    if (!_vowelScriptRe.hasMatch(lower)) {
      return math.max(1, (lower.length / 2.5).ceil());
    }
    if (lower.length <= 3) return 1;
    var groups = _vowelGroupRe.allMatches(lower).length;
    if (groups == 0) return math.max(1, (lower.length / 2.5).ceil());
    if (lower.endsWith('e') && !lower.endsWith('le') && groups > 1) groups--;
    return math.max(1, groups);
  }

  static ({
    bool hasVocalText,
    double syllables,
    int bodyTokens,
    int lines,
    int vocalSections,
    int instrumentalBreaks,
    int tags,
    int newlines,
    int punctuation,
  })
  _analyzeLyrics(String normalized) {
    if (normalized.isEmpty) {
      return (
        hasVocalText: false, syllables: 0.0, bodyTokens: 0, lines: 0,
        vocalSections: 0, instrumentalBreaks: 0, tags: 0,
        newlines: 0, punctuation: 0,
      );
    }
    final expanded = normalized
        .replaceAllMapped(_inlineSectionTagRe, (m) => '\n[${m[1]!.toLowerCase()}]\n')
        .trim();
    int lines = 0, sections = 0, breaks = 0, tags = 0, punct = 0, bodyTokens = 0;
    var syllables = 0.0;
    bool openText = false, tagOpen = false;
    void closeSection() {
      if (openText) {
        sections++;
        openText = false;
      }
    }

    for (final line in expanded.split('\n')) {
      final tagMatch = _sectionTagLineRe.firstMatch(line);
      if (tagMatch != null) {
        closeSection();
        tags++;
        if (tagMatch[1]!.toLowerCase() == 'instrumental') {
          breaks++;
          tagOpen = false;
        } else {
          tagOpen = true;
        }
        continue;
      }
      final trimmed = line.trim();
      if (trimmed.isEmpty) {
        if (!tagOpen) closeSection();
        continue;
      }
      punct += _punctRe.allMatches(trimmed).length;
      final m = _scanScriptMetrics(trimmed);
      bodyTokens += m.tokens;
      if (!_letterOrNumRe.hasMatch(trimmed)) continue;
      lines++;
      openText = true;
      tagOpen = false;
      syllables += m.syllables;
    }
    closeSection();
    final hasVocal = lines > 0;
    return (
      hasVocalText: hasVocal,
      syllables: hasVocal && syllables <= 0.0 ? lines.toDouble() : syllables,
      bodyTokens: bodyTokens,
      lines: lines,
      vocalSections: sections,
      instrumentalBreaks: breaks,
      tags: tags,
      newlines: '\n'.allMatches(normalized).length,
      punctuation: punct,
    );
  }

  /// Conservative token estimate aligned against native `prepare_song` prompt
  /// template bounds so callers can warn before hitting `promptMaxTokens` or
  /// `textBudgetTokens` without truncating text.
  static int estimatePromptTokens(String compiledCaption) {
    final trimmed = _normalizeLyrics(compiledCaption);
    if (trimmed.isEmpty) return 0;
    final a = _analyzeLyrics(trimmed);
    return _promptTemplateEnvelopeTokens +
        (a.tags * 3) +
        a.bodyTokens +
        (a.newlines / 2.0).ceil() +
        (a.punctuation / 3.0).ceil();
  }

  /// Conservative token estimate aligned against native tokenizer bounds so
  /// callers can warn before hitting `lyricsMaxTokens` without truncating text.
  static int estimateLyricTokens(String rawLyrics) {
    final normalized = _normalizeLyrics(rawLyrics);
    if (normalized.isEmpty) return 0;
    final a = _analyzeLyrics(normalized);
    if (!a.hasVocalText && a.tags == 0) return 0;
    return 16 +
        (a.tags * 3) +
        a.bodyTokens +
        (a.newlines / 2.0).ceil() +
        (a.punctuation / 3.0).ceil();
  }

  /// Continuously estimates a legal window-aligned vocal duration in seconds.
  static double estimateVocalDurationSecs({
    required String rawLyrics,
    required int bpm,
    MusicCapabilities? capabilities,
  }) {
    final hasGeom = capabilities != null &&
        capabilities.windowFrames > 0 &&
        capabilities.windowStrideFrames > 0;
    final winF = hasGeom ? capabilities.windowFrames : defaultWindowFrames;
    final strF = hasGeom ? capabilities.windowStrideFrames : defaultWindowStrideFrames;
    final maxSecs = effectiveVocalMaxDurationSecs(capabilities);
    final recSecs = (capabilities != null && capabilities.recommendedSegmentMs > 0)
        ? capabilities.recommendedSegmentMs / 1000.0
        : (winF == defaultWindowFrames && strF == defaultWindowStrideFrames
              ? defaultMinVocalWindowSecs
              : defaultInstrumentalDurationSecs);
    final minSecs = math.min(recSecs, maxSecs);

    final a = _analyzeLyrics(_normalizeLyrics(rawLyrics));
    double target = minSecs;
    if (a.hasVocalText) {
      final rate = 2.1 / (96.0 / bpm.clamp(60, 160)).clamp(0.78, 1.32);
      final breath = math.max(0, a.lines - 1) * 0.55 +
          math.max(0, a.vocalSections - 1) * 1.4 +
          a.instrumentalBreaks * 4.0;
      target = (8.0 + (a.syllables / rate) + breath).clamp(minSecs, maxSecs);
    }
    return _roundHundredths(_snapToWindowSecs(target, winF, strF, maxSecs));
  }

  static double _snapToWindowSecs(double target, int winF, int strF, double maxSecs) {
    final tf = target * framesPerSecond;
    final k = tf <= winF + 1e-6 ? 1 : 1 + ((tf - winF - 1e-6) / strF).ceil();
    final cand = (winF + (k - 1) * strF) / framesPerSecond;
    if (cand <= maxSecs + 1e-6) return cand;
    final prev = k > 1 ? (winF + (k - 2) * strF) / framesPerSecond : 0.0;
    return (prev > 0.0 && prev <= maxSecs + 1e-6) ? prev : maxSecs;
  }

  static double _roundHundredths(double v) => double.parse(v.toStringAsFixed(2));
  static String _normalizeLyrics(String? raw) =>
      (raw ?? '').replaceAll('\r\n', '\n').replaceAll('\r', '\n').trim();

  /// Single entry point compiling neutral station acoustics, optional lyrics,
  /// playback mode, and dynamic capabilities into an immutable [MusicTrackPlan].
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
    String? lyrics,
    String? lyricId,
    int? lyricRevision,
    String? lyricTitleSnapshot,
    MusicCapabilities? capabilities,
    double? durationSecsOverride,
  }) {
    final safeRev = stationRevision < 1 ? 1 : stationRevision;
    final safeBpm = bpm.clamp(40, 240);
    final safeSeed = seed < 0 ? 0 : seed;
    final normLyrics = _normalizeLyrics(lyrics);
    final analysis = _analyzeLyrics(normLyrics);
    final isVocal = analysis.hasVocalText;
    final compiledLyrics = isVocal ? normLyrics : '';
    final maxAllowedSecs = effectiveMaxDurationSecs(capabilities);
    final vocalMaxSecs = effectiveVocalMaxDurationSecs(capabilities);
    final winF = (capabilities != null && capabilities.windowFrames > 0)
        ? capabilities.windowFrames
        : defaultWindowFrames;
    final strF = (capabilities != null && capabilities.windowStrideFrames > 0)
        ? capabilities.windowStrideFrames
        : defaultWindowStrideFrames;
    final durationSecs = (durationSecsOverride != null && durationSecsOverride.isFinite)
        ? durationSecsOverride.clamp(protocolMinDurationSecs, maxAllowedSecs)
        : isVocal
        ? estimateVocalDurationSecs(
            rawLyrics: compiledLyrics,
            bpm: safeBpm,
            capabilities: capabilities,
          )
        : (capabilities != null &&
              capabilities.maxDurationMs >=
                  defaultFullInstrumentalDurationSecs * 1000)
        ? _roundHundredths(
            _snapToWindowSecs(
              defaultFullInstrumentalDurationSecs,
              winF,
              strF,
              maxAllowedSecs,
            ),
          )
        : (capabilities != null && capabilities.recommendedSegmentMs > 0)
        ? _roundHundredths(
            (capabilities.recommendedSegmentMs / 1000.0).clamp(
              2.0,
              maxAllowedSecs,
            ),
          )
        : math.min(defaultInstrumentalDurationSecs, maxAllowedSecs);
    double? maxDurationSecs;
    if (isVocal) {
      final vocalCeilingCap = math.max(
        durationSecs,
        math.min(vocalMaxSecs, maxAllowedSecs),
      );
      final snapped = _snapToWindowSecs(
        math.min(vocalCeilingCap, durationSecs + defaultVocalEosHeadroomSecs),
        winF,
        strF,
        vocalCeilingCap,
      );
      if (snapped > durationSecs + 0.01) {
        maxDurationSecs = _roundHundredths(snapped);
      }
    }
    final compiledCaption = compileCaption(
      baseCaption: baseCaption,
      isVocal: isVocal,
    );
    final promptLimit =
        (capabilities != null && capabilities.promptMaxTokens > 0)
        ? capabilities.promptMaxTokens
        : defaultPromptMaxTokens;
    final textBudgetLimit =
        (capabilities != null && capabilities.textBudgetTokens > 0)
        ? capabilities.textBudgetTokens
        : defaultTextBudgetTokens;
    final estPromptTokens = estimatePromptTokens(compiledCaption);
    final tokenLimit = (capabilities != null && capabilities.lyricsMaxTokens > 0)
        ? capabilities.lyricsMaxTokens
        : defaultLyricsMaxTokens;
    final estTokens = isVocal
        ? 16 +
              (analysis.tags * 3) +
              analysis.bodyTokens +
              (analysis.newlines / 2.0).ceil() +
              (analysis.punctuation / 3.0).ceil()
        : 0;
    final effectiveLyricBudgetTokens = isVocal
        ? estTokens
        : defaultInstrumentalLyricTokens;
    final effectivePromptLimit = math.min(
      promptLimit,
      math.max(1, textBudgetLimit - _minSideTokens),
    );
    final cappedPrompt = math.min(estPromptTokens, promptLimit);
    final cappedLyrics = math.min(effectiveLyricBudgetTokens, tokenLimit);
    final combinedTextTokens = cappedPrompt + cappedLyrics;
    final cleanLyricId = (isVocal && lyricId != null && lyricId.trim().isNotEmpty)
        ? lyricId.trim()
        : null;
    final cleanLyricRev = (isVocal && cleanLyricId != null)
        ? ((lyricRevision != null && lyricRevision >= 1) ? lyricRevision : 1)
        : null;
    final cleanTitle = (isVocal && lyricTitleSnapshot != null && lyricTitleSnapshot.trim().isNotEmpty)
        ? lyricTitleSnapshot.trim()
        : null;
    return MusicTrackPlan(
      planId: (planId != null && planId.trim().isNotEmpty)
          ? planId.trim()
          : '$stationId:r$safeRev:${mode.name}:${cleanLyricId ?? "inst"}:r${cleanLyricRev ?? 0}:s$safeSeed',
      mode: mode,
      stationId: stationId,
      stationRevision: safeRev,
      compiledCaption: compiledCaption,
      compiledLyrics: compiledLyrics,
      durationSecs: durationSecs,
      maxDurationSecs: maxDurationSecs,
      bpm: safeBpm,
      keyscale: keyscale.trim().isNotEmpty ? keyscale.trim() : 'C minor',
      timesignature: timesignature.trim().isNotEmpty ? timesignature.trim() : '4',
      seed: safeSeed,
      renderMode: renderMode,
      lyricId: cleanLyricId,
      lyricRevision: cleanLyricRev,
      lyricTitleSnapshot: cleanTitle,
      lyricsSnapshot: isVocal ? compiledLyrics : null,
      isVocal: isVocal,
      estimatedLyricTokens: estTokens,
      lyricTokenLimit: tokenLimit,
      exceedsLyricCapacity: isVocal && estTokens > tokenLimit,
      estimatedPromptTokens: estPromptTokens,
      promptTokenLimit: promptLimit,
      exceedsPromptCapacity: estPromptTokens > effectivePromptLimit,
      combinedTextTokens: combinedTextTokens,
      textBudgetLimit: textBudgetLimit,
      exceedsTextBudget: combinedTextTokens > textBudgetLimit,
    );
  }
}
