/// Pure-Dart wire DTOs and security sanitization shared by `MusicBridgeApi`,
/// `AndroidMusicBridge`, `AndroidVoicePlatformBridge`, and Infinity FM models
/// without pulling in Flutter UI dependencies.
///
/// Presentation helpers (`uiStepIndex`, `formatRadioTimecode`,
/// `formattedDuration`, `formattedSize`) live in
/// `features/infinity_fm/player/music_radio_models.dart`.
library;

import 'music_playback_state.dart';

export 'music_playback_state.dart';

/// Read-only capability snapshot reported by the active native music model
/// (`musicGetCapabilities`). Mirrors Android `MusicCapabilities.kt`.
class MusicCapabilities {
  const MusicCapabilities({
    required this.capacity,
    required this.windowFrames,
    required this.windowOverlapFrames,
    required this.windowStrideFrames,
    required this.recommendedSegmentMs,
    required this.maxDurationMs,
    required this.promptMaxTokens,
    required this.lyricsMaxTokens,
    required this.textBudgetTokens,
    this.shortDitTextBudgetTokens,
    required this.usesNpuDecoder,
    required this.supportsIntraSongStreaming,
  });

  final int capacity;
  final int windowFrames;
  final int windowOverlapFrames;
  final int windowStrideFrames;
  final int recommendedSegmentMs;
  final int maxDurationMs;
  final int promptMaxTokens;
  final int lyricsMaxTokens;
  final int textBudgetTokens;
  final int? shortDitTextBudgetTokens;
  final bool usesNpuDecoder;
  final bool supportsIntraSongStreaming;

  static const int _maxInt32 = 0x7FFFFFFF;

  /// Conservative all-NPU fallback capability snapshot used before native
  /// `musicGetCapabilities()` returns or on older hosts.
  static const MusicCapabilities defaultAllNpu = MusicCapabilities(
    capacity: 3072,
    windowFrames: 256,
    windowOverlapFrames: 16,
    windowStrideFrames: 240,
    recommendedSegmentMs: 29440,
    maxDurationMs: 115840,
    promptMaxTokens: 256,
    lyricsMaxTokens: 384,
    textBudgetTokens: 510,
    shortDitTextBudgetTokens: 126,
    usesNpuDecoder: true,
    supportsIntraSongStreaming: true,
  );

  /// Parses a wire map returned by `musicGetCapabilities`.
  ///
  /// Returns `null` when any required field is missing, has an unexpected type,
  /// is non-finite, negative, or exceeds its wire integer bounds.
  static MusicCapabilities? fromMap(Map<dynamic, dynamic>? map) {
    if (map == null) return null;

    int? readNonNegInt32(String key) {
      final raw = map[key];
      if (raw is! int || raw < 0 || raw > _maxInt32) return null;
      return raw;
    }

    int? readNonNegLong(String key) {
      final raw = map[key];
      if (raw is! int || raw < 0) return null;
      return raw;
    }

    bool? readBool(String key) {
      final raw = map[key];
      return raw is bool ? raw : null;
    }

    final shortDitRaw = map['shortDitTextBudgetTokens'];
    final int? shortDitTextBudgetTokens;
    if (shortDitRaw == null) {
      shortDitTextBudgetTokens = null;
    } else if (shortDitRaw is int &&
        shortDitRaw >= 0 &&
        shortDitRaw <= _maxInt32) {
      shortDitTextBudgetTokens = shortDitRaw;
    } else {
      return null;
    }

    final capacity = readNonNegInt32('capacity');
    final windowFrames = readNonNegInt32('windowFrames');
    final windowOverlapFrames = readNonNegInt32('windowOverlapFrames');
    final windowStrideFrames = readNonNegInt32('windowStrideFrames');
    final recommendedSegmentMs = readNonNegLong('recommendedSegmentMs');
    final maxDurationMs = readNonNegLong('maxDurationMs');
    final promptMaxTokens = readNonNegInt32('promptMaxTokens');
    final lyricsMaxTokens = readNonNegInt32('lyricsMaxTokens');
    final textBudgetTokens = readNonNegInt32('textBudgetTokens');
    final usesNpuDecoder = readBool('usesNpuDecoder');
    final supportsIntraSongStreaming = readBool('supportsIntraSongStreaming');

    if (capacity == null ||
        windowFrames == null ||
        windowOverlapFrames == null ||
        windowStrideFrames == null ||
        recommendedSegmentMs == null ||
        maxDurationMs == null ||
        promptMaxTokens == null ||
        lyricsMaxTokens == null ||
        textBudgetTokens == null ||
        usesNpuDecoder == null ||
        supportsIntraSongStreaming == null) {
      return null;
    }

    return MusicCapabilities(
      capacity: capacity,
      windowFrames: windowFrames,
      windowOverlapFrames: windowOverlapFrames,
      windowStrideFrames: windowStrideFrames,
      recommendedSegmentMs: recommendedSegmentMs,
      maxDurationMs: maxDurationMs,
      promptMaxTokens: promptMaxTokens,
      lyricsMaxTokens: lyricsMaxTokens,
      textBudgetTokens: textBudgetTokens,
      shortDitTextBudgetTokens: shortDitTextBudgetTokens,
      usesNpuDecoder: usesNpuDecoder,
      supportsIntraSongStreaming: supportsIntraSongStreaming,
    );
  }

  Map<String, Object?> toMap() => <String, Object?>{
    'capacity': capacity,
    'windowFrames': windowFrames,
    'windowOverlapFrames': windowOverlapFrames,
    'windowStrideFrames': windowStrideFrames,
    'recommendedSegmentMs': recommendedSegmentMs,
    'maxDurationMs': maxDurationMs,
    'promptMaxTokens': promptMaxTokens,
    'lyricsMaxTokens': lyricsMaxTokens,
    'textBudgetTokens': textBudgetTokens,
    'shortDitTextBudgetTokens': shortDitTextBudgetTokens,
    'usesNpuDecoder': usesNpuDecoder,
    'supportsIntraSongStreaming': supportsIntraSongStreaming,
  };

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is MusicCapabilities &&
          other.capacity == capacity &&
          other.windowFrames == windowFrames &&
          other.windowOverlapFrames == windowOverlapFrames &&
          other.windowStrideFrames == windowStrideFrames &&
          other.recommendedSegmentMs == recommendedSegmentMs &&
          other.maxDurationMs == maxDurationMs &&
          other.promptMaxTokens == promptMaxTokens &&
          other.lyricsMaxTokens == lyricsMaxTokens &&
          other.textBudgetTokens == textBudgetTokens &&
          other.shortDitTextBudgetTokens == shortDitTextBudgetTokens &&
          other.usesNpuDecoder == usesNpuDecoder &&
          other.supportsIntraSongStreaming == supportsIntraSongStreaming;

  @override
  int get hashCode => Object.hash(
    capacity,
    windowFrames,
    windowOverlapFrames,
    windowStrideFrames,
    recommendedSegmentMs,
    maxDurationMs,
    promptMaxTokens,
    lyricsMaxTokens,
    textBudgetTokens,
    shortDitTextBudgetTokens,
    usesNpuDecoder,
    supportsIntraSongStreaming,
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
    this.stagedReplayReady = false,
    this.stagedReplayState = 'idle',
    this.stagedReplayGen = 0,
    this.stagedReplaySource = '',
    this.stagedReplayTrackId = '',
    this.stagedReplayHandoff = false,
    this.handoffTargetSegmentId = '',
    this.handoffTargetSource = '',
    this.activeTrackSource = '',
    this.playbackInstanceId = 0,
    this.activeContinuousRadio,
    this.productionJobEvent = false,
    this.productionJobId = '',
    this.productionJobState = '',
    this.productionSessionEpoch = 0,
    this.productionCacheCommitted = false,
    this.productionProducedMs = 0,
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

  /// Read-only H-EARS local replay staging slot snapshot.
  final bool stagedReplayReady;
  final String stagedReplayState;
  final int stagedReplayGen;
  final String stagedReplaySource;
  final String stagedReplayTrackId;
  final bool stagedReplayHandoff;
  final String handoffTargetSegmentId;
  final String handoffTargetSource;
  final String activeTrackSource;
  final int playbackInstanceId;
  final bool? activeContinuousRadio;
  final bool productionJobEvent;
  final String productionJobId;
  final String productionJobState;
  final int productionSessionEpoch;
  final bool productionCacheCommitted;
  final int productionProducedMs;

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
      segmentId: _asTrimmedString(map['segmentId']),
      seed: parseInt(map['seed']),
      presetId: _asTrimmedString(map['presetId']),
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
      stagedReplayReady: map['stagedReplayReady'] == true,
      stagedReplayState:
          (map['stagedReplayState'] as String?)?.trim().toLowerCase() ?? 'idle',
      stagedReplayGen: parseInt(map['stagedReplayGen']),
      stagedReplaySource: (map['stagedReplaySource'] as String?)?.trim() ?? '',
      stagedReplayTrackId:
          (map['stagedReplaySegmentId'] as String?)?.trim().isNotEmpty == true
              ? (map['stagedReplaySegmentId'] as String).trim()
              : (map['stagedReplayTrackId'] as String?)?.trim() ?? '',
      stagedReplayHandoff: map['stagedReplayHandoff'] == true,
      handoffTargetSegmentId:
          (map['handoffTargetSegmentId'] as String?)?.trim() ?? '',
      handoffTargetSource:
          (map['handoffTargetSource'] as String?)?.trim() ?? '',
      activeTrackSource: (map['activeTrackSource'] as String?)?.trim() ?? '',
      playbackInstanceId: parseInt(map['playbackInstanceId']),
      activeContinuousRadio: map['continuousRadioMode'] is bool
          ? map['continuousRadioMode'] as bool
          : (map['activeContinuousRadio'] is bool
                ? map['activeContinuousRadio'] as bool
                : null),
      productionJobEvent: map['productionJobEvent'] == true,
      productionJobId: _asTrimmedString(map['productionJobId']),
      productionJobState: _asTrimmedString(map['productionJobState']).toLowerCase(),
      productionSessionEpoch: parseInt(map['productionSessionEpoch']),
      productionCacheCommitted: map['productionCacheCommitted'] == true,
      productionProducedMs: parseInt(map['productionProducedMs']),
      reason: _asNullableTrimmedString(map['reason']),
      error: error,
    );
  }
}

/// Lightweight track listening feedback counters persisted alongside WAV sidecars.
class MusicTrackStats {
  const MusicTrackStats({
    this.completeCount = 0,
    this.replayCount = 0,
    this.earlySkipCount = 0,
    this.lastPlayedAtMs = 0,
  });

  final int completeCount;
  final int replayCount;
  final int earlySkipCount;
  final int lastPlayedAtMs;

  static const MusicTrackStats empty = MusicTrackStats();

  factory MusicTrackStats.fromMap(Object? raw) {
    if (raw is! Map<dynamic, dynamic>) return empty;
    int parseInt(Object? v) =>
        v is num && v.isFinite ? (v.toInt() < 0 ? 0 : v.toInt()) : 0;
    return MusicTrackStats(
      completeCount: parseInt(raw['completeCount']),
      replayCount: parseInt(raw['replayCount']),
      earlySkipCount: parseInt(raw['earlySkipCount']),
      lastPlayedAtMs: parseInt(raw['lastPlayedAtMs']),
    );
  }
}

/// Metadata for a track stored in the local LRU session ring cache.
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
    this.lastAccessedAtMs = 0,
    this.lyricId,
    this.lyricRevision,
    this.isVocal = false,
    this.keyscale = '',
    this.canonicalId = '',
    this.stats = MusicTrackStats.empty,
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
  final int lastAccessedAtMs;
  final String? lyricId;
  final int? lyricRevision;
  final bool isVocal;
  final String keyscale;
  final String canonicalId;
  final MusicTrackStats stats;

  factory MusicCachedTrack.fromMap(Map<dynamic, dynamic> map) {
    int parseInt(Object? raw) =>
        raw is num && raw.isFinite ? (raw.toInt() < 0 ? 0 : raw.toInt()) : 0;
    int? parseNullableInt(Object? raw) =>
        raw is num && raw.isFinite ? raw.toInt() : null;
    final rawLyricId = (map['lyricId'] as String?)?.trim();
    final hasLyricId = rawLyricId != null && rawLyricId.isNotEmpty;
    final created = parseInt(map['createdAtMs']);
    final lastAccessed = parseInt(map['lastAccessedAtMs']);
    return MusicCachedTrack(
      id: (map['id'] as String?)?.trim() ?? '',
      title: sanitizeFavoriteTitle((map['title'] as String?) ?? ''),
      presetId: (map['presetId'] as String?)?.trim() ?? '',
      seed: parseInt(map['seed']),
      bpm: parseNullableInt(map['bpm']),
      caption: (map['caption'] as String?)?.trim() ?? '',
      durationMs: parseInt(map['durationMs']),
      sizeBytes: parseInt(map['sizeBytes']),
      createdAtMs: created,
      lastAccessedAtMs: lastAccessed > 0 ? lastAccessed : created,
      lyricId: hasLyricId ? rawLyricId : null,
      lyricRevision:
          hasLyricId ? _parsePositiveInt(map['lyricRevision']) : null,
      isVocal: map['isVocal'] == true,
      keyscale: (map['keyscale'] as String?)?.trim() ?? '',
      canonicalId: (map['canonicalId'] as String?)?.trim() ?? '',
      stats: MusicTrackStats.fromMap(map['stats']),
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
    this.lyricRevision,
    this.isVocal,
    this.keyscale = '',
    this.canonicalId = '',
    this.stats = MusicTrackStats.empty,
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
  final int? lyricRevision;

  /// Optional metadata used by H-EARS scheduler; null defaults via station/lyric.
  final bool? isVocal;
  final String keyscale;
  final String canonicalId;
  final MusicTrackStats stats;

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

    final rawLyricId = _asNullableTrimmedString(map['lyricId']);
    final hasLyricId = rawLyricId != null && rawLyricId.isNotEmpty;
    final rawIsVocal = map['isVocal'];
    final bool? isVocal = rawIsVocal is bool
        ? rawIsVocal
        : (hasLyricId ? true : null);
    return MusicFavorite(
      id: _asTrimmedString(map['id']),
      title: _asTrimmedString(map['title']),
      presetId: _asTrimmedString(map['presetId']),
      seed: parseInt(map['seed']),
      bpm: parseNullableInt(map['bpm']),
      caption: _asTrimmedString(map['caption']),
      durationMs: parseInt(map['durationMs']),
      sizeBytes: parseInt(map['sizeBytes']),
      createdAtMs: parseInt(map['createdAtMs']),
      lyricId: hasLyricId ? rawLyricId : null,
      lyricRevision:
          hasLyricId ? _parsePositiveInt(map['lyricRevision']) : null,
      isVocal: isVocal,
      keyscale: _asTrimmedString(map['keyscale']),
      canonicalId: _asTrimmedString(map['canonicalId']),
      stats: MusicTrackStats.fromMap(map['stats']),
    );
  }
}

int? _parsePositiveInt(Object? raw) {
  final int? v = switch (raw) {
    int n => n,
    String s => int.tryParse(s.trim()),
    _ => null,
  };
  return (v != null && v >= 1 && v <= 0x7FFFFFFF) ? v : null;
}

String _asTrimmedString(Object? raw) => raw is String ? raw.trim() : '';

String? _asNullableTrimmedString(Object? raw) =>
    raw is String ? raw.trim() : null;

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
