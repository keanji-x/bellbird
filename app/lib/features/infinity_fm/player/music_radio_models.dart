import '../../../core/design/morandi_palettes.dart';
import '../../../core/l10n/app_strings.dart';
import '../../../core/platform/models/music_platform_models.dart';
import 'endless_radio_scheduler.dart';
import 'music_prompt_compiler.dart';

export '../../../core/platform/models/music_platform_models.dart';
export 'music_prompt_compiler.dart';

/// UI step mapping for the 3-step generation indicator (`Arrange -> Render -> Decode`).
extension MusicGenStageUi on MusicGenStage {
  /// Maps backend stages onto the clean 3-step UI progress indicator:
  /// 0 = Arrange (encoding_text / composing_lm), 1 = Render (rendering_flow),
  /// 2 = Decode (decoding_audio), 3 = Done.
  int get uiStepIndex => switch (this) {
    MusicGenStage.none ||
    MusicGenStage.encodingText ||
    MusicGenStage.composingLm => 0,
    MusicGenStage.renderingFlow => 1,
    MusicGenStage.decodingAudio => 2,
    MusicGenStage.done => 3,
  };
}

/// Formats milliseconds as `MM:SS` with zero-padding for tabular numerals.
String formatRadioTimecode(int ms) {
  final totalSecs = (ms / 1000).floor().clamp(0, 35999);
  final mins = totalSecs ~/ 60;
  final secs = totalSecs % 60;
  return '${mins.toString().padLeft(2, '0')}:${secs.toString().padLeft(2, '0')}';
}

/// Display formatting and catalog mapping helpers for [MusicCachedTrack].
extension MusicCachedTrackFormatting on MusicCachedTrack {
  String get formattedDuration => formatRadioTimecode(durationMs);

  RadioCatalogTrack toCatalogTrack() => RadioCatalogTrack(
    id: id,
    canonicalId: canonicalId.isNotEmpty
        ? canonicalId
        : computeCanonicalTrackId(
            presetId: presetId,
            seed: seed,
            lyricId: lyricId,
          ),
    source: RadioSlotSource.cached,
    presetId: presetId,
    seed: seed,
    bpm: bpm,
    keyscale: keyscale,
    isVocal: isVocal,
    durationMs: durationMs,
    createdAtMs: createdAtMs,
    lastAccessedAtMs: lastAccessedAtMs > 0 ? lastAccessedAtMs : createdAtMs,
    lyricId: lyricId,
    stats: RadioTrackStats(
      completeCount: stats.completeCount,
      replayCount: stats.replayCount,
      earlySkipCount: stats.earlySkipCount,
      lastPlayedAtMs: stats.lastPlayedAtMs,
    ),
  );
}

/// Display formatting and catalog mapping helpers for [MusicFavorite].
extension MusicFavoriteFormatting on MusicFavorite {
  String get formattedDuration => formatRadioTimecode(durationMs);

  String get formattedSize {
    if (sizeBytes < 1024) return '$sizeBytes B';
    if (sizeBytes < 1024 * 1024) {
      return '${(sizeBytes / 1024).toStringAsFixed(0)} KB';
    }
    return '${(sizeBytes / (1024 * 1024)).toStringAsFixed(1)} MB';
  }

  RadioCatalogTrack toCatalogTrack({
    required bool fallbackIsVocal,
  }) => RadioCatalogTrack(
    id: id,
    canonicalId: canonicalId.isNotEmpty
        ? canonicalId
        : computeCanonicalTrackId(
            presetId: presetId,
            seed: seed,
            lyricId: lyricId,
          ),
    source: RadioSlotSource.favorite,
    presetId: presetId,
    seed: seed,
    bpm: bpm,
    keyscale: keyscale,
    isVocal: isVocal ??
        ((lyricId != null && lyricId!.isNotEmpty) ? true : fallbackIsVocal),
    durationMs: durationMs,
    createdAtMs: createdAtMs,
    lastAccessedAtMs: createdAtMs,
    lyricId: lyricId,
    stats: RadioTrackStats(
      completeCount: stats.completeCount,
      replayCount: stats.replayCount,
      earlySkipCount: stats.earlySkipCount,
      lastPlayedAtMs: stats.lastPlayedAtMs,
    ),
  );
}

/// Unified FM radio station model for both the 7 built-in frequencies and
/// user-authored custom stations (`◉`). Zero parallel preset/station classes.
class FmStation {
  const FmStation({
    required this.id,
    required this.frequencyMhz,
    required this.caption,
    required this.bpm,
    required this.keyscale,
    this.timesignature = '4',
    this.defaultLyrics = '',
    required this.paletteIndex,
    this.language = 'auto',
    this.isBuiltIn = true,
    this.customName,
    this.allowsRandomVocals = true,
    this.stationRevision = 1,
  });

  final String id;
  final double frequencyMhz;
  final String caption;
  final int bpm;
  final String keyscale;
  final String timesignature;
  final String defaultLyrics;
  final int paletteIndex;
  final String language;
  final bool isBuiltIn;
  final String? customName;
  final bool allowsRandomVocals;
  final int stationRevision;

  String get formattedFrequency => frequencyMhz.toStringAsFixed(1);

  MorandiPalette get palette => MorandiPalette.byIndex(paletteIndex);

  String displayName(AppStrings s) {
    final override = customName?.trim();
    if (override != null && override.isNotEmpty) return override;
    return s.radioPresetName(id);
  }

  /// Concise stage title for the 2-line header, dropping trailing ` · Genre`
  /// suffixes on built-in stations while preserving custom station names verbatim.
  String shortDisplayName(AppStrings s) {
    final full = displayName(s);
    if (!isBuiltIn) return full;
    final sep = full.indexOf(' · ');
    return sep > 0 ? full.substring(0, sep).trim() : full;
  }

  /// 7 curated official frequencies spanning 88.4–107.4 MHz.
  /// Captions are polarity-neutral acoustic style descriptions; instrumental
  /// vs vocal directives are injected exclusively by [MusicPromptCompiler].
  static const List<FmStation> defaultStations = [
    FmStation(
      id: 'lofi_piano',
      frequencyMhz: 88.4,
      caption:
          'warm mellow lofi felt piano, soft vinyl crackle, dusty brushed drums, cozy late night study ambience, gentle tape saturation',
      bpm: 84,
      keyscale: 'C minor',
      timesignature: '4',
      paletteIndex: 1, // slateMist
    ),
    FmStation(
      id: 'rainy_jazz',
      frequencyMhz: 91.8,
      caption:
          'intimate rainy night jazz trio, smoky Rhodes electric piano, warm upright bass, delicate ride cymbal brush groove, relaxed nocturnal lounge mood',
      bpm: 92,
      keyscale: 'F major',
      timesignature: '4',
      paletteIndex: 4, // lilacSmoke
    ),
    FmStation(
      id: 'morning_folk',
      frequencyMhz: 95.2,
      caption:
          'sunlit acoustic fingerstyle folk guitar, soft shaker percussion, warm mellow cello pad, peaceful morning coffee breeze, organic studio recording',
      bpm: 102,
      keyscale: 'G major',
      timesignature: '4',
      paletteIndex: 3, // oatKhaki (light aluminum)
    ),
    FmStation(
      id: 'focus_ambient',
      frequencyMhz: 98.6,
      caption:
          'minimalist warm analog ambient drone, soft evolving glass synthesizer chords, subtle distant rain texture, deep calm concentration atmosphere, slow breathing rhythm',
      bpm: 72,
      keyscale: 'D minor',
      timesignature: '4',
      paletteIndex: 6, // celadonPorcelain (light ceramic)
      allowsRandomVocals: false,
    ),
    FmStation(
      id: 'city_pop',
      frequencyMhz: 102.0,
      caption:
          'nostalgic sunset city pop groove, silky FM synth chords, funky slap bassline, crisp vintage drum machine, shimmering electric guitar rhythm, breezy Tokyo evening vibe',
      bpm: 112,
      keyscale: 'A minor',
      timesignature: '4',
      paletteIndex: 0, // dustyRose
    ),
    FmStation(
      id: 'tea_chamber',
      frequencyMhz: 104.8,
      caption:
          'serene minimalist chamber ensemble, delicate pizzicato strings, lyrical solo cello and warm viola harmony, quiet wooden tea room acoustics, refined contemplative waltz feel',
      bpm: 78,
      keyscale: 'E minor',
      timesignature: '3',
      paletteIndex: 2, // sageAsh
      allowsRandomVocals: false,
    ),
    FmStation(
      id: 'indie_vocal',
      frequencyMhz: 107.4,
      caption:
          'soft indie acoustic ballad, gentle strummed acoustic guitar, subtle warm upright bass, delicate room reverb, dreamy twilight atmosphere',
      bpm: 96,
      keyscale: 'D major',
      timesignature: '4',
      paletteIndex: 5, // terracotta
    ),
  ];

  static FmStation byId(String? id) {
    if (id == null || id.isEmpty) return defaultStations.first;
    for (final station in defaultStations) {
      if (station.id == id) return station;
    }
    return defaultStations.first;
  }

  FmStation copyWith({
    String? id,
    double? frequencyMhz,
    String? caption,
    int? bpm,
    String? keyscale,
    String? timesignature,
    String? defaultLyrics,
    int? paletteIndex,
    String? language,
    bool? isBuiltIn,
    String? customName,
    bool clearCustomName = false,
    bool? allowsRandomVocals,
    int? stationRevision,
  }) => FmStation(
    id: id ?? this.id,
    frequencyMhz: frequencyMhz ?? this.frequencyMhz,
    caption: caption ?? this.caption,
    bpm: bpm ?? this.bpm,
    keyscale: keyscale ?? this.keyscale,
    timesignature: timesignature ?? this.timesignature,
    defaultLyrics: defaultLyrics ?? this.defaultLyrics,
    paletteIndex: paletteIndex ?? this.paletteIndex,
    language: language ?? this.language,
    isBuiltIn: isBuiltIn ?? this.isBuiltIn,
    customName: clearCustomName ? null : (customName ?? this.customName),
    allowsRandomVocals: allowsRandomVocals ?? this.allowsRandomVocals,
    stationRevision: stationRevision ?? this.stationRevision,
  );

  Map<String, Object?> toJson() => <String, Object?>{
    'id': id,
    'frequencyMhz': frequencyMhz,
    'caption': caption,
    'bpm': bpm,
    'keyscale': keyscale,
    'timesignature': timesignature,
    'defaultLyrics': defaultLyrics,
    'paletteIndex': paletteIndex,
    'allowsRandomVocals': allowsRandomVocals,
    'stationRevision': stationRevision,
    if (customName != null && customName!.trim().isNotEmpty)
      'customName': customName!.trim(),
  };

  static final RegExp _legacyTrailingInstrumentalRe = RegExp(
    r',\s*instrumental$',
    caseSensitive: false,
  );
  static const String _legacyIndieVocalCaption =
      'soft indie acoustic ballad with breathy intimate vocal hum, gentle strummed acoustic guitar, subtle warm upright bass, delicate room reverb, dreamy twilight atmosphere';
  static const String _legacyIndieVocalDefaultLyrics =
      '[verse]\nSoft light falls across the quiet floor\nEvening drifts outside the open door';

  static FmStation? fromJson(
    Map<dynamic, dynamic> map, {
    FmStation? fallback,
    required bool isBuiltIn,
  }) {
    final id = (map['id'] as String?)?.trim() ?? fallback?.id ?? '';
    if (id.isEmpty) return null;
    final rawFreq = map['frequencyMhz'];
    final double? freq;
    if (rawFreq is num && rawFreq.isFinite) {
      final d = rawFreq.toDouble();
      if (!isBuiltIn && (d < 88.0 || d > 108.0)) return null;
      freq = d.clamp(88.0, 108.0);
    } else {
      freq = fallback?.frequencyMhz;
    }
    if (freq == null) return null;
    final rawBpm = map['bpm'];
    final bpm = rawBpm is num && rawBpm.isFinite
        ? rawBpm.toInt().clamp(40, 240)
        : (fallback?.bpm ?? 90);
    final rawPal = map['paletteIndex'];
    final paletteIndex = rawPal is num && rawPal.isFinite
        ? rawPal.toInt().abs() % MorandiPalette.allPalettes.length
        : (fallback?.paletteIndex ?? 1);
    final customName = (map['customName'] as String?)?.trim();
    if (!isBuiltIn && (customName == null || customName.isEmpty)) return null;
    final rawCaption = (map['caption'] as String?)?.trim() ?? '';
    if (!isBuiltIn && rawCaption.isEmpty) return null;
    final isLegacySchema =
        !map.containsKey('stationRevision') &&
        !map.containsKey('allowsRandomVocals');
    String caption = rawCaption.isNotEmpty
        ? rawCaption
        : (fallback?.caption ?? '');
    if (isBuiltIn &&
        isLegacySchema &&
        fallback != null &&
        _legacyTrailingInstrumentalRe.hasMatch(caption)) {
      final stripped = caption.replaceFirst(_legacyTrailingInstrumentalRe, '').trim();
      if (stripped == fallback.caption) {
        caption = fallback.caption;
      }
    }
    if (isBuiltIn &&
        isLegacySchema &&
        fallback != null &&
        fallback.id == 'indie_vocal' &&
        caption == _legacyIndieVocalCaption) {
      caption = fallback.caption;
    }
    final rawAllowsVocals = map['allowsRandomVocals'];
    final allowsRandomVocals = rawAllowsVocals is bool
        ? rawAllowsVocals
        : (isBuiltIn && fallback != null ? fallback.allowsRandomVocals : true);
    final rawRevision = map['stationRevision'];
    final stationRevision =
        rawRevision is num && rawRevision.isFinite && rawRevision.toInt() >= 1
            ? rawRevision.toInt()
            : 1;
    var defaultLyrics =
        (map['defaultLyrics'] as String?)?.trim() ??
        fallback?.defaultLyrics ??
        '';
    if (isBuiltIn &&
        isLegacySchema &&
        fallback != null &&
        fallback.id == 'indie_vocal' &&
        defaultLyrics == _legacyIndieVocalDefaultLyrics) {
      defaultLyrics = '';
    }
    return FmStation(
      id: id,
      frequencyMhz: isBuiltIn && fallback != null
          ? fallback.frequencyMhz
          : double.parse(freq.toStringAsFixed(1)),
      caption: caption,
      bpm: bpm,
      keyscale:
          ((map['keyscale'] as String?)?.trim().isNotEmpty == true)
              ? (map['keyscale'] as String).trim()
              : (fallback?.keyscale ?? 'C minor'),
      timesignature:
          ((map['timesignature'] as String?)?.trim().isNotEmpty == true)
              ? (map['timesignature'] as String).trim()
              : (fallback?.timesignature ?? '4'),
      defaultLyrics: defaultLyrics,
      paletteIndex: paletteIndex,
      language: 'auto',
      isBuiltIn: isBuiltIn,
      customName:
          (customName != null && customName.isNotEmpty) ? customName : null,
      allowsRandomVocals: allowsRandomVocals,
      stationRevision: stationRevision,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FmStation &&
          other.id == id &&
          other.frequencyMhz == frequencyMhz &&
          other.caption == caption &&
          other.bpm == bpm &&
          other.keyscale == keyscale &&
          other.timesignature == timesignature &&
          other.defaultLyrics == defaultLyrics &&
          other.paletteIndex == paletteIndex &&
          other.language == language &&
          other.isBuiltIn == isBuiltIn &&
          other.customName == customName &&
          other.allowsRandomVocals == allowsRandomVocals &&
          other.stationRevision == stationRevision;

  @override
  int get hashCode => Object.hash(
    id,
    frequencyMhz,
    caption,
    bpm,
    keyscale,
    timesignature,
    defaultLyrics,
    paletteIndex,
    language,
    isBuiltIn,
    customName,
    allowsRandomVocals,
    stationRevision,
  );
}

/// Default segment length aligned to exact 3×256f DiT windows (256+224+224 = 704f)
/// and exact Vulkan vocoder blocks, eliminating wasted tail work.
const double kDefaultMusicSegmentDurationSecs = 28.16;

/// On-device quality probe length matching exactly 1×256f DiT window +
/// 1×256f Vulkan block (10.24s) to avoid the 2× RTF distortion of 128f (5.12s).
const double kProbeSegmentDurationSecs = 10.24;

/// Active radio tuning parameters serialized to `MusicRequestParams` JSON.
class MusicTuneConfig {
  const MusicTuneConfig({
    this.presetId = 'lofi_piano',
    this.stationSnapshot,
    this.customCaption = '',
    this.customLyrics,
    this.activeLyricId,
    this.bpm,
    this.keyscale,
    this.durationSecs = kDefaultMusicSegmentDurationSecs,
    this.rollingContinuation = false,
    this.renderMode = MusicRenderMode.extreme,
  });

  final String presetId;

  /// Optional resolved station snapshot (e.g. edited built-in or custom FM
  /// station from [FmStationStore]). When null, falls back to [FmStation.byId].
  final FmStation? stationSnapshot;
  final String customCaption;

  /// `null` keeps the active station's default lyrics; explicit empty string
  /// (`""`) overrides even vocal stations to pure instrumental.
  final String? customLyrics;

  /// Optional ID of the [LyricDraft] currently loaded into this tune so saved
  /// audio favorites preserve the `1 lyric → N songs` lineage.
  final String? activeLyricId;
  final int? bpm;
  final String? keyscale;
  final double durationSecs;

  /// When enabled, carries trailing latent motifs across segments in the same
  /// channel session (`continue_rolling` + `rolling_session_id`).
  final bool rollingContinuation;

  /// Semantic render profile (`extreme`/`turbo`/`studio`).
  final MusicRenderMode renderMode;

  FmStation get station => stationSnapshot ?? FmStation.byId(presetId);

  String get effectiveCaption {
    final trimmed = customCaption.trim();
    return trimmed.isNotEmpty ? trimmed : station.caption;
  }

  String get effectiveLyrics {
    final override = customLyrics;
    if (override == null) return station.defaultLyrics;
    return override.trim();
  }

  int get effectiveBpm => (bpm ?? station.bpm).clamp(40, 240);

  String get effectiveKeyscale {
    final trimmed = keyscale?.trim() ?? '';
    return trimmed.isNotEmpty ? trimmed : station.keyscale;
  }

  double get effectiveDurationSecs => durationSecs.clamp(2.0, 120.0);

  bool get hasCustomCaption => customCaption.trim().isNotEmpty;
  bool get hasCustomLyrics =>
      customLyrics != null && customLyrics!.trim().isNotEmpty;
  bool get hasCustomBpm => bpm != null;

  /// Serializes parameters matching Rust `MusicRequestParams` in `voice-service/src/music.rs`.
  /// Delegates polarity stripping/injection to [MusicPromptCompiler.compile] while
  /// preserving [effectiveDurationSecs] unless [durationSecsOverride] is passed.
  String toRequestJson({
    required int seed,
    double? durationSecsOverride,
    bool warmupOnly = false,
  }) {
    final activeStation = station;
    final plan = MusicPromptCompiler.compile(
      stationId: activeStation.id,
      stationRevision: activeStation.stationRevision,
      baseCaption: effectiveCaption,
      bpm: effectiveBpm,
      keyscale: effectiveKeyscale,
      timesignature: activeStation.timesignature,
      seed: seed,
      renderMode: renderMode,
      mode: MusicPlaybackMode.radio,
      rollingRequested: false,
      lyrics: effectiveLyrics,
      lyricId: activeLyricId,
      durationSecsOverride: durationSecsOverride ?? effectiveDurationSecs,
    );
    return plan.toRequestJson(warmupOnly: warmupOnly);
  }

  MusicTuneConfig copyWith({
    String? presetId,
    FmStation? stationSnapshot,
    bool clearStationSnapshot = false,
    String? customCaption,
    String? customLyrics,
    bool clearCustomLyrics = false,
    String? activeLyricId,
    bool clearActiveLyricId = false,
    int? bpm,
    bool clearBpm = false,
    String? keyscale,
    bool clearKeyscale = false,
    double? durationSecs,
    bool? rollingContinuation,
    MusicRenderMode? renderMode,
  }) {
    final nextPresetId = presetId ?? this.presetId;
    final nextSnapshot = clearStationSnapshot
        ? null
        : (stationSnapshot ??
              (presetId != null && presetId != this.presetId
                  ? null
                  : this.stationSnapshot));
    return MusicTuneConfig(
      presetId: nextPresetId,
      stationSnapshot: nextSnapshot,
      customCaption: customCaption ?? this.customCaption,
      customLyrics: clearCustomLyrics
          ? null
          : (customLyrics ?? this.customLyrics),
      activeLyricId: clearActiveLyricId
          ? null
          : (activeLyricId ?? this.activeLyricId),
      bpm: clearBpm ? null : (bpm ?? this.bpm),
      keyscale: clearKeyscale ? null : (keyscale ?? this.keyscale),
      durationSecs: durationSecs ?? this.durationSecs,
      rollingContinuation: rollingContinuation ?? this.rollingContinuation,
      renderMode: renderMode ?? this.renderMode,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is MusicTuneConfig &&
          other.presetId == presetId &&
          other.stationSnapshot == stationSnapshot &&
          other.customCaption == customCaption &&
          other.customLyrics == customLyrics &&
          other.activeLyricId == activeLyricId &&
          other.bpm == bpm &&
          other.keyscale == keyscale &&
          other.durationSecs == durationSecs &&
          other.rollingContinuation == rollingContinuation &&
          other.renderMode == renderMode;

  @override
  int get hashCode => Object.hash(
    presetId,
    stationSnapshot,
    customCaption,
    customLyrics,
    activeLyricId,
    bpm,
    keyscale,
    durationSecs,
    rollingContinuation,
    renderMode,
  );
}

/// Immutable metadata snapshot captured when a segment is queued or started so
/// deleting a playing custom station or lyric draft never misattributes a
/// subsequently saved favorite clip.
class SegmentMetaSnapshot {
  const SegmentMetaSnapshot({
    required this.segmentId,
    required this.presetId,
    required this.stationName,
    required this.caption,
    required this.bpm,
    required this.lyricId,
  });

  factory SegmentMetaSnapshot.fromTune({
    required String segmentId,
    required String presetId,
    required String stationName,
    required String caption,
    required int bpm,
    required String effectiveLyrics,
    required String? activeLyricId,
  }) => SegmentMetaSnapshot(
    segmentId: segmentId,
    presetId: presetId,
    stationName: stationName,
    caption: caption,
    bpm: bpm,
    lyricId: effectiveLyrics.trim().isNotEmpty ? activeLyricId : null,
  );

  final String segmentId;
  final String presetId;
  final String stationName;
  final String caption;
  final int bpm;
  final String? lyricId;

  SegmentMetaSnapshot clearLyricId() => SegmentMetaSnapshot(
    segmentId: segmentId,
    presetId: presetId,
    stationName: stationName,
    caption: caption,
    bpm: bpm,
    lyricId: null,
  );
}

/// 32-bit seed allocator (with pinned-seed deduplication) and segment metadata holder.
class MusicSeedAllocator {
  MusicSeedAllocator({int initialSeed = 1001}) : _nextSeed = initialSeed;

  static const int _maxPinnedSeeds = 64;

  int _currentSeed = 0;
  int _nextSeed;
  final List<int> _pinnedSeedsToSkip = <int>[];
  SegmentMetaSnapshot? _activeMeta;

  int get currentSeed => _currentSeed;
  int get nextSeed => _nextSeed;
  SegmentMetaSnapshot? get activeMeta => _activeMeta;

  void setCurrentSeed(int seed) {
    _currentSeed = seed;
  }

  void setNextSeed(int seed) {
    _nextSeed = seed;
  }

  void setActiveMeta(SegmentMetaSnapshot? meta) {
    _activeMeta = meta;
  }

  void clearMeta() {
    _activeMeta = null;
  }

  void clearLyricId(String lyricId) {
    if (_activeMeta?.lyricId == lyricId) {
      _activeMeta = _activeMeta!.clearLyricId();
    }
  }

  ({
    String title,
    String presetId,
    int bpm,
    String caption,
    String? lyricId,
  })
  resolveFavoriteMetadata({
    required String segmentId,
    required String fallbackTitle,
    required String fallbackPresetId,
    required int fallbackBpm,
    required String fallbackCaption,
    required String? fallbackLyricId,
    required bool Function(String lyricId) lyricExists,
    required bool Function(String presetId) stationExists,
  }) {
    final meta =
        (_activeMeta != null && _activeMeta!.segmentId == segmentId)
        ? _activeMeta
        : null;
    final rawLyricId = meta != null ? meta.lyricId : fallbackLyricId;
    final validLyricId =
        (rawLyricId != null && lyricExists(rawLyricId)) ? rawLyricId : null;
    final stationMissing = meta != null && !stationExists(meta.presetId);
    final resolvedTitle =
        (stationMissing && meta.stationName.isNotEmpty)
        ? meta.stationName
        : fallbackTitle;
    return (
      title: resolvedTitle,
      presetId: meta?.presetId ?? fallbackPresetId,
      bpm: meta?.bpm ?? fallbackBpm,
      caption: meta?.caption ?? fallbackCaption,
      lyricId: validLyricId,
    );
  }

  int allocateSeed({int? preferredSeed}) {
    if (preferredSeed != null) {
      final chosen = preferredSeed & 0xFFFFFFFF;
      _pinnedSeedsToSkip.remove(chosen);
      _pinnedSeedsToSkip.add(chosen);
      if (_pinnedSeedsToSkip.length > _maxPinnedSeeds) {
        _pinnedSeedsToSkip.removeAt(0);
      }
      if ((_nextSeed & 0xFFFFFFFF) == chosen) {
        _nextSeed = (chosen + 1) & 0xFFFFFFFF;
      }
      return chosen;
    }
    while (_pinnedSeedsToSkip.contains(_nextSeed & 0xFFFFFFFF)) {
      _nextSeed = (_nextSeed + 1) & 0xFFFFFFFF;
    }
    final allocated = _nextSeed & 0xFFFFFFFF;
    _nextSeed = (allocated + 1) & 0xFFFFFFFF;
    return allocated;
  }
}
