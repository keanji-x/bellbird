import 'dart:convert';

import '../../../core/design/morandi_palettes.dart';
import '../../../core/l10n/app_strings.dart';
import 'music_playback_state.dart';

export 'music_playback_state.dart';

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

  String get formattedFrequency => frequencyMhz.toStringAsFixed(1);

  MorandiPalette get palette =>
      MorandiPalette.orderedFallbacks[paletteIndex.abs() %
          MorandiPalette.orderedFallbacks.length];

  String displayName(AppStrings s) {
    final override = customName?.trim();
    if (override != null && override.isNotEmpty) return override;
    return s.radioPresetName(id);
  }

  /// 7 curated official frequencies spanning 88.4–107.4 MHz.
  static const List<FmStation> defaultStations = [
    FmStation(
      id: 'lofi_piano',
      frequencyMhz: 88.4,
      caption:
          'warm mellow lofi felt piano, soft vinyl crackle, dusty brushed drums, cozy late night study ambience, gentle tape saturation, instrumental',
      bpm: 84,
      keyscale: 'C minor',
      timesignature: '4',
      paletteIndex: 1, // slateMist
    ),
    FmStation(
      id: 'rainy_jazz',
      frequencyMhz: 91.8,
      caption:
          'intimate rainy night jazz trio, smoky Rhodes electric piano, warm upright bass, delicate ride cymbal brush groove, relaxed nocturnal lounge mood, instrumental',
      bpm: 92,
      keyscale: 'F major',
      timesignature: '4',
      paletteIndex: 4, // lilacSmoke
    ),
    FmStation(
      id: 'morning_folk',
      frequencyMhz: 95.2,
      caption:
          'sunlit acoustic fingerstyle folk guitar, soft shaker percussion, warm mellow cello pad, peaceful morning coffee breeze, organic studio recording, instrumental',
      bpm: 102,
      keyscale: 'G major',
      timesignature: '4',
      paletteIndex: 3, // oatKhaki
    ),
    FmStation(
      id: 'focus_ambient',
      frequencyMhz: 98.6,
      caption:
          'minimalist warm analog ambient drone, soft evolving glass synthesizer chords, subtle distant rain texture, deep calm concentration atmosphere, slow breathing rhythm, instrumental',
      bpm: 72,
      keyscale: 'D minor',
      timesignature: '4',
      paletteIndex: 2, // sageAsh
    ),
    FmStation(
      id: 'city_pop',
      frequencyMhz: 102.0,
      caption:
          'nostalgic sunset city pop groove, silky FM synth chords, funky slap bassline, crisp vintage drum machine, shimmering electric guitar rhythm, breezy Tokyo evening vibe, instrumental',
      bpm: 112,
      keyscale: 'A minor',
      timesignature: '4',
      paletteIndex: 0, // dustyRose
    ),
    FmStation(
      id: 'tea_chamber',
      frequencyMhz: 104.8,
      caption:
          'serene minimalist chamber ensemble, delicate pizzicato strings, lyrical solo cello and warm viola harmony, quiet wooden tea room acoustics, refined contemplative waltz feel, instrumental',
      bpm: 78,
      keyscale: 'E minor',
      timesignature: '3',
      paletteIndex: 2, // sageAsh
    ),
    FmStation(
      id: 'indie_vocal',
      frequencyMhz: 107.4,
      caption:
          'soft indie acoustic ballad with breathy intimate vocal hum, gentle strummed acoustic guitar, subtle warm upright bass, delicate room reverb, dreamy twilight atmosphere',
      bpm: 96,
      keyscale: 'D major',
      timesignature: '4',
      defaultLyrics:
          '[verse]\nSoft light falls across the quiet floor\nEvening drifts outside the open door',
      paletteIndex: 0, // dustyRose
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
    if (customName != null && customName!.trim().isNotEmpty)
      'customName': customName!.trim(),
  };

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
        ? rawPal.toInt().abs() % MorandiPalette.orderedFallbacks.length
        : (fallback?.paletteIndex ?? 1);
    final customName = (map['customName'] as String?)?.trim();
    if (!isBuiltIn && (customName == null || customName.isEmpty)) return null;
    final rawCaption = (map['caption'] as String?)?.trim() ?? '';
    if (!isBuiltIn && rawCaption.isEmpty) return null;
    final caption = rawCaption.isNotEmpty
        ? rawCaption
        : (fallback?.caption ?? '');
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
      defaultLyrics:
          (map['defaultLyrics'] as String?)?.trim() ??
          fallback?.defaultLyrics ??
          '',
      paletteIndex: paletteIndex,
      language: 'auto',
      isBuiltIn: isBuiltIn,
      customName:
          (customName != null && customName.isNotEmpty) ? customName : null,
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
          other.customName == customName;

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
  );
}

/// Semantic quality profile forwarded to `MusicRequestParams` (`quality_profile`).
/// Model-specific solver & caching hyperparameters live in the bundle manifest.
enum MusicRenderMode {
  extreme('fast'),
  turbo('balanced'),
  studio('studio');

  const MusicRenderMode(this.qualityProfile);

  final String qualityProfile;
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
  /// Always sends `'language': 'auto'` so Chinese/English lyrics auto-detect properly.
  String toRequestJson({
    required int seed,
    String? rollingSessionId,
    bool? continueRolling,
    double? durationSecsOverride,
    bool warmupOnly = false,
  }) {
    final sid = rollingSessionId?.trim() ?? '';
    final shouldContinue =
        (continueRolling ?? rollingContinuation) && sid.isNotEmpty;
    final reqDuration = (durationSecsOverride ?? effectiveDurationSecs).clamp(
      2.0,
      120.0,
    );
    final payload = <String, Object?>{
      'caption': effectiveCaption,
      'lyrics': effectiveLyrics,
      'duration_secs': reqDuration,
      'quality_profile': renderMode.qualityProfile,
      'bpm': effectiveBpm,
      'keyscale': effectiveKeyscale,
      'timesignature': station.timesignature,
      'language': 'auto',
      'seed': seed < 0 ? 0 : seed,
      'continue_rolling': shouldContinue,
      if (sid.isNotEmpty) 'rolling_session_id': sid,
      if (warmupOnly) 'warmup_only': true,
    };
    return jsonEncode(payload);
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

enum MusicGenStage {
  none,
  encodingText,
  composingLm,
  renderingFlow,
  decodingAudio,
  done;

  static MusicGenStage fromWire(String? raw) =>
      switch (raw?.trim().toLowerCase()) {
        'encoding_text' || 'encodingtext' => MusicGenStage.encodingText,
        'composing_lm' || 'composinglm' => MusicGenStage.composingLm,
        'rendering_flow' || 'renderingflow' => MusicGenStage.renderingFlow,
        'decoding_audio' || 'decodingaudio' => MusicGenStage.decodingAudio,
        'done' => MusicGenStage.done,
        _ => MusicGenStage.none,
      };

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

/// Snapshot emitted on `io.bellbird.tts/music_events` or returned by `musicGetState`.
class MusicPlaybackEvent {
  const MusicPlaybackEvent({
    this.state = MusicPlaybackState.idle,
    this.stage = MusicGenStage.none,
    this.stageCurrent = 0,
    this.stageTotal = 0,
    this.positionMs = 0,
    this.durationMs = 0,
    this.bufferedNext = false,
    this.bufferedMs = 0,
    this.prebufferStage = MusicGenStage.none,
    this.prebufferStageCurrent = 0,
    this.prebufferStageTotal = 0,
    this.amplitude = 0.0,
    this.segmentId = '',
    this.seed = 0,
    this.presetId = '',
    this.thermalLevel = 'normal',
    this.remoteAction,
    this.remoteHandled = false,
    this.remoteActionSeq = 0,
    this.eventSeq = 0,
    this.prebufferCancelled = false,
    this.prebufferSegmentId = '',
    this.bufferingPaused = false,
    this.promotedBuffering = false,
    this.npuReleased = false,
    this.renderComplete = false,
    this.seekableMs = 0,
    this.waveformPeaks = const [],
    this.rollingSessionId = '',
    this.rollingAccumulatedMs = 0,
    this.rollingSegmentIndex = 0,
    this.hasRollingSnapshot = false,
    this.reason,
    this.error,
  });

  final MusicPlaybackState state;
  final MusicGenStage stage;
  final int stageCurrent;
  final int stageTotal;
  final int positionMs;
  final int durationMs;
  final bool bufferedNext;
  final int bufferedMs;
  final MusicGenStage prebufferStage;
  final int prebufferStageCurrent;
  final int prebufferStageTotal;
  final double amplitude;
  final String segmentId;
  final int seed;
  final String presetId;
  final String thermalLevel;
  final String? remoteAction;
  final bool remoteHandled;
  final int remoteActionSeq;
  final int eventSeq;
  final bool prebufferCancelled;
  final String prebufferSegmentId;
  final bool bufferingPaused;
  final bool promotedBuffering;
  final bool npuReleased;
  final bool renderComplete;
  final int seekableMs;
  final List<double> waveformPeaks;
  final String rollingSessionId;
  final int rollingAccumulatedMs;
  final int rollingSegmentIndex;

  /// True when the snapshot carried authoritative native rolling state
  /// (`rollingSessionId` / `rollingAccumulatedMs` / `rollingSegmentIndex`).
  final bool hasRollingSnapshot;

  bool get hasAuthoritativeRolling =>
      hasRollingSnapshot ||
      rollingSessionId.isNotEmpty ||
      rollingAccumulatedMs > 0 ||
      rollingSegmentIndex > 0;
  final String? reason;
  final String? error;

  factory MusicPlaybackEvent.fromMap(Map<dynamic, dynamic> map) {
    int parseInt(Object? raw) {
      if (raw is num && raw.isFinite) {
        final value = raw.toInt();
        return value < 0 ? 0 : value;
      }
      return 0;
    }

    double parseAmp(Object? raw) {
      if (raw is num && raw.isFinite) {
        return raw.toDouble().clamp(0.0, 1.0);
      }
      return 0.0;
    }

    String parseThermal(Object? raw) =>
        switch ((raw as String?)?.trim().toLowerCase()) {
          'moderate' => 'moderate',
          'severe' => 'severe',
          'critical' => 'critical',
          _ => 'normal',
        };

    String? parseRemoteAction(Object? raw) =>
        switch ((raw as String?)?.trim().toLowerCase()) {
          'skip_next' => 'skip_next',
          'play' => 'play',
          'pause' => 'pause',
          'stop' => 'stop',
          _ => null,
        };

    final rawError = map['error'];
    final error = rawError is String && rawError.trim().isNotEmpty
        ? rawError.trim()
        : null;

    return MusicPlaybackEvent(
      state: MusicPlaybackState.fromWire(map['state'] as String?),
      stage: MusicGenStage.fromWire(map['stage'] as String?),
      stageCurrent: parseInt(map['stageCurrent']),
      stageTotal: parseInt(map['stageTotal']),
      positionMs: parseInt(map['positionMs']),
      durationMs: parseInt(map['durationMs']),
      bufferedNext: map['bufferedNext'] == true,
      bufferedMs: parseInt(map['bufferedMs']),
      prebufferStage: MusicGenStage.fromWire(map['prebufferStage'] as String?),
      prebufferStageCurrent: parseInt(map['prebufferStageCurrent']),
      prebufferStageTotal: parseInt(map['prebufferStageTotal']),
      amplitude: parseAmp(map['amplitude']),
      segmentId: (map['segmentId'] as String?)?.trim() ?? '',
      seed: parseInt(map['seed']),
      presetId: (map['presetId'] as String?)?.trim() ?? '',
      thermalLevel: parseThermal(map['thermalLevel']),
      remoteAction: parseRemoteAction(map['remoteAction']),
      remoteHandled: map['remoteHandled'] == true,
      remoteActionSeq: parseInt(map['remoteActionSeq']),
      eventSeq: parseInt(map['eventSeq']),
      prebufferCancelled: map['prebufferCancelled'] == true,
      prebufferSegmentId: (map['prebufferSegmentId'] as String?)?.trim() ?? '',
      bufferingPaused: map['bufferingPaused'] == true,
      promotedBuffering: map['promotedBuffering'] == true,
      npuReleased: map['npuReleased'] == true,
      renderComplete: map['renderComplete'] == true,
      seekableMs: parseInt(map['seekableMs']),
      waveformPeaks: (map['waveformPeaks'] is List)
          ? (map['waveformPeaks'] as List)
              .whereType<num>()
              .map((v) => v.isFinite ? v.toDouble().clamp(0.0, 1.0) : 0.0)
              .toList(growable: false)
          : const [],
      rollingSessionId: (map['rollingSessionId'] as String?)?.trim() ?? '',
      rollingAccumulatedMs: parseInt(map['rollingAccumulatedMs']),
      rollingSegmentIndex: parseInt(map['rollingSegmentIndex']),
      hasRollingSnapshot:
          map.containsKey('rollingSessionId') ||
          map.containsKey('rollingAccumulatedMs') ||
          map.containsKey('rollingSegmentIndex'),
      reason: (map['reason'] as String?)?.trim(),
      error: error,
    );
  }
}

/// Metadata for a track stored in the local 5-track LRU session ring cache.
/// Never exposes internal absolute filesystem paths to UI layers.
class MusicCachedTrack {
  const MusicCachedTrack({
    required this.id,
    required this.title,
    required this.presetId,
    required this.seed,
    this.bpm,
    required this.caption,
    required this.durationMs,
    required this.sizeBytes,
    required this.createdAtMs,
    this.lyricId,
  });

  final String id;
  final String title;
  final String presetId;
  final int seed;
  final int? bpm;
  final String caption;
  final int durationMs;
  final int sizeBytes;
  final int createdAtMs;
  final String? lyricId;

  String get formattedDuration => formatRadioTimecode(durationMs);

  factory MusicCachedTrack.fromMap(Map<dynamic, dynamic> map) {
    int parseInt(Object? raw) =>
        raw is num && raw.isFinite ? (raw.toInt() < 0 ? 0 : raw.toInt()) : 0;
    int? parseNullableInt(Object? raw) =>
        raw is num && raw.isFinite ? raw.toInt() : null;
    final rawLyricId = (map['lyricId'] as String?)?.trim();
    return MusicCachedTrack(
      id: (map['id'] as String?)?.trim() ?? '',
      title: sanitizeFavoriteTitle((map['title'] as String?) ?? ''),
      presetId: (map['presetId'] as String?)?.trim() ?? '',
      seed: parseInt(map['seed']),
      bpm: parseNullableInt(map['bpm']),
      caption: (map['caption'] as String?)?.trim() ?? '',
      durationMs: parseInt(map['durationMs']),
      sizeBytes: parseInt(map['sizeBytes']),
      createdAtMs: parseInt(map['createdAtMs']),
      lyricId:
          (rawLyricId != null && rawLyricId.isNotEmpty) ? rawLyricId : null,
    );
  }
}

/// Persistent session resume snapshot returned by `musicGetSessionHistory`.
class MusicSessionHistory {
  const MusicSessionHistory({
    this.lastTrackId,
    this.lastPositionMs = 0,
    this.tracks = const [],
  });

  final String? lastTrackId;
  final int lastPositionMs;
  final List<MusicCachedTrack> tracks;

  MusicCachedTrack? get lastTrack {
    final id = lastTrackId;
    if (id == null || id.isEmpty) return null;
    for (final t in tracks) {
      if (t.id == id) return t;
    }
    return null;
  }

  MusicSessionHistory copyWith({
    String? lastTrackId,
    int? lastPositionMs,
    List<MusicCachedTrack>? tracks,
  }) {
    return MusicSessionHistory(
      lastTrackId: lastTrackId ?? this.lastTrackId,
      lastPositionMs: lastPositionMs ?? this.lastPositionMs,
      tracks: tracks ?? this.tracks,
    );
  }

  factory MusicSessionHistory.fromMap(Map<dynamic, dynamic> map) {
    final rawPos = map['lastPositionMs'];
    final pos = rawPos is num && rawPos.isFinite
        ? (rawPos.toInt() < 0 ? 0 : rawPos.toInt())
        : 0;
    final rawTracks = map['tracks'];
    final tracks = rawTracks is List
        ? rawTracks
            .whereType<Map<dynamic, dynamic>>()
            .map(MusicCachedTrack.fromMap)
            .where((t) => t.id.isNotEmpty)
            .toList(growable: false)
        : const <MusicCachedTrack>[];
    final rawLast = (map['lastTrackId'] as String?)?.trim();
    return MusicSessionHistory(
      lastTrackId: (rawLast != null && rawLast.isNotEmpty) ? rawLast : null,
      lastPositionMs: pos,
      tracks: tracks,
    );
  }
}

/// Metadata for a locally saved 48 kHz stereo WAV clip. Never exposes internal
/// absolute filesystem paths to UI layers.
class MusicFavorite {
  const MusicFavorite({
    required this.id,
    required this.title,
    required this.presetId,
    required this.seed,
    this.bpm,
    required this.caption,
    required this.durationMs,
    required this.sizeBytes,
    required this.createdAtMs,
    this.lyricId,
  });

  final String id;
  final String title;
  final String presetId;
  final int seed;
  final int? bpm;
  final String caption;
  final int durationMs;
  final int sizeBytes;
  final int createdAtMs;

  /// Optional originating [LyricDraft.id] linking `1 lyric → N songs`.
  final String? lyricId;

  String get formattedDuration {
    final totalSecs = (durationMs / 1000).round().clamp(0, 35999);
    final mins = totalSecs ~/ 60;
    final secs = totalSecs % 60;
    return '${mins.toString().padLeft(2, '0')}:${secs.toString().padLeft(2, '0')}';
  }

  String get formattedSize {
    if (sizeBytes < 1024) return '$sizeBytes B';
    if (sizeBytes < 1024 * 1024) {
      return '${(sizeBytes / 1024).toStringAsFixed(0)} KB';
    }
    return '${(sizeBytes / (1024 * 1024)).toStringAsFixed(1)} MB';
  }

  factory MusicFavorite.fromMap(Map<dynamic, dynamic> map) {
    int parseInt(Object? raw) {
      if (raw is num && raw.isFinite) {
        final v = raw.toInt();
        return v < 0 ? 0 : v;
      }
      return 0;
    }

    int? parseNullableInt(Object? raw) {
      if (raw is num && raw.isFinite) return raw.toInt();
      return null;
    }

    final rawLyricId = (map['lyricId'] as String?)?.trim();
    return MusicFavorite(
      id: (map['id'] as String?)?.trim() ?? '',
      title: (map['title'] as String?)?.trim() ?? '',
      presetId: (map['presetId'] as String?)?.trim() ?? '',
      seed: parseInt(map['seed']),
      bpm: parseNullableInt(map['bpm']),
      caption: (map['caption'] as String?)?.trim() ?? '',
      durationMs: parseInt(map['durationMs']),
      sizeBytes: parseInt(map['sizeBytes']),
      createdAtMs: parseInt(map['createdAtMs']),
      lyricId: (rawLyricId != null && rawLyricId.isNotEmpty) ? rawLyricId : null,
    );
  }
}

/// Strips path separators, traversal sequences, and control chars so a
/// favorite clip title can never leak a local filesystem path into the UI.
String sanitizeFavoriteTitle(String raw) {
  final cleaned = raw
      .replaceAll(RegExp(r'[\x00-\x1f\x7f]+'), ' ')
      .replaceAll('\\', ' ')
      .trim();
  if (cleaned.isEmpty) return '';
  if (cleaned.contains('/')) {
    return '';
  }
  if (cleaned.contains('..')) {
    return cleaned.replaceAll('..', '').trim();
  }
  return cleaned;
}

/// Formats milliseconds as `MM:SS` with zero-padding for tabular numerals.
String formatRadioTimecode(int ms) {
  final totalSecs = (ms / 1000).floor().clamp(0, 35999);
  final mins = totalSecs ~/ 60;
  final secs = totalSecs % 60;
  return '${mins.toString().padLeft(2, '0')}:${secs.toString().padLeft(2, '0')}';
}
