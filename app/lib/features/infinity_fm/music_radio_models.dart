import 'dart:convert';

import '../../core/l10n/app_strings.dart';
import '../../core/design/morandi_palettes.dart';

/// Curated zero-prompt radio frequency preset for Infinity FM.
class RadioPreset {
  const RadioPreset({
    required this.id,
    required this.caption,
    required this.bpm,
    required this.keyscale,
    this.timesignature = '4',
    this.defaultLyrics = '',
    required this.paletteIndex,
    this.language = 'en',
  });

  final String id;
  final String caption;
  final int bpm;
  final String keyscale;
  final String timesignature;
  final String defaultLyrics;
  final int paletteIndex;
  final String language;

  MorandiPalette get palette =>
      MorandiPalette.orderedFallbacks[paletteIndex.abs() %
          MorandiPalette.orderedFallbacks.length];

  String localizedName(AppStrings s) => s.radioPresetName(id);

  /// 7 curated frequencies covering calm focus, nocturnal jazz, folk, chamber,
  /// retro synth, and gentle vocal moods. Every caption is a rich English prompt
  /// ready for zero-prompt one-tap playback.
  static const List<RadioPreset> defaultPresets = [
    RadioPreset(
      id: 'lofi_piano',
      caption:
          'warm mellow lofi felt piano, soft vinyl crackle, dusty brushed drums, cozy late night study ambience, gentle tape saturation, instrumental',
      bpm: 84,
      keyscale: 'C minor',
      timesignature: '4',
      paletteIndex: 1, // slateMist
    ),
    RadioPreset(
      id: 'rainy_jazz',
      caption:
          'intimate rainy night jazz trio, smoky Rhodes electric piano, warm upright bass, delicate ride cymbal brush groove, relaxed nocturnal lounge mood, instrumental',
      bpm: 92,
      keyscale: 'F major',
      timesignature: '4',
      paletteIndex: 4, // lilacSmoke
    ),
    RadioPreset(
      id: 'morning_folk',
      caption:
          'sunlit acoustic fingerstyle folk guitar, soft shaker percussion, warm mellow cello pad, peaceful morning coffee breeze, organic studio recording, instrumental',
      bpm: 102,
      keyscale: 'G major',
      timesignature: '4',
      paletteIndex: 3, // oatKhaki
    ),
    RadioPreset(
      id: 'focus_ambient',
      caption:
          'minimalist warm analog ambient drone, soft evolving glass synthesizer chords, subtle distant rain texture, deep calm concentration atmosphere, slow breathing rhythm, instrumental',
      bpm: 72,
      keyscale: 'D minor',
      timesignature: '4',
      paletteIndex: 2, // sageAsh
    ),
    RadioPreset(
      id: 'city_pop',
      caption:
          'nostalgic sunset city pop groove, silky FM synth chords, funky slap bassline, crisp vintage drum machine, shimmering electric guitar rhythm, breezy Tokyo evening vibe, instrumental',
      bpm: 112,
      keyscale: 'A minor',
      timesignature: '4',
      paletteIndex: 0, // dustyRose
    ),
    RadioPreset(
      id: 'tea_chamber',
      caption:
          'serene minimalist chamber ensemble, delicate pizzicato strings, lyrical solo cello and warm viola harmony, quiet wooden tea room acoustics, refined contemplative waltz feel, instrumental',
      bpm: 78,
      keyscale: 'E minor',
      timesignature: '3',
      paletteIndex: 2, // sageAsh
    ),
    RadioPreset(
      id: 'indie_vocal',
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

  static RadioPreset byId(String? id) {
    if (id == null || id.isEmpty) return defaultPresets.first;
    for (final preset in defaultPresets) {
      if (preset.id == id) return preset;
    }
    return defaultPresets.first;
  }
}

/// DiT/LM render profile mapping to `MusicRequestParams` (`loop_depth` / `dit_steps` / `dit_cache`).
enum MusicRenderMode {
  extreme(loopDepth: 1, ditSteps: 6, ditCache: 1),
  turbo(loopDepth: 2, ditSteps: 8, ditCache: 1),
  studio(loopDepth: 2, ditSteps: 15, ditCache: 0);

  const MusicRenderMode({
    required this.loopDepth,
    required this.ditSteps,
    required this.ditCache,
  });

  final int loopDepth;
  final int ditSteps;
  final int ditCache;
}

/// Default segment length aligned to exact 3x256f DiT windows (256+224+224 = 704f)
/// and exact 7x128f/96s Vulkan blocks (128+6*96 = 704f), eliminating wasted tail work.
const double kDefaultMusicSegmentDurationSecs = 28.16;

/// Active radio tuning parameters serialized to `MusicRequestParams` JSON.
class MusicTuneConfig {
  static const double fastStartDurationSecs = 5.12;

  const MusicTuneConfig({
    this.presetId = 'lofi_piano',
    this.customCaption = '',
    this.customLyrics,
    this.bpm,
    this.keyscale,
    this.durationSecs = kDefaultMusicSegmentDurationSecs,
    this.rollingContinuation = false,
    this.fastStart = false,
    this.renderMode = MusicRenderMode.extreme,
  });

  final String presetId;
  final String customCaption;

  /// `null` keeps the active preset's default lyrics; explicit empty string
  /// (`""`) overrides even vocal presets to pure instrumental.
  final String? customLyrics;
  final int? bpm;
  final String? keyscale;
  final double durationSecs;

  /// When enabled, carries trailing latent motifs across segments in the same
  /// channel session (`continue_rolling` + `rolling_session_id`).
  final bool rollingContinuation;

  /// When enabled, interactive fresh starts request a short 5.12s (128f) opening
  /// segment while prebuffered and subsequent segments keep full duration.
  final bool fastStart;

  /// LM loop depth + DiT diffusion steps/cache profile (`extreme`/`turbo`/`studio`).
  final MusicRenderMode renderMode;

  RadioPreset get preset => RadioPreset.byId(presetId);

  String get effectiveCaption {
    final trimmed = customCaption.trim();
    return trimmed.isNotEmpty ? trimmed : preset.caption;
  }

  String get effectiveLyrics {
    final override = customLyrics;
    if (override == null) return preset.defaultLyrics;
    return override.trim();
  }

  int get effectiveBpm => (bpm ?? preset.bpm).clamp(40, 240);

  String get effectiveKeyscale {
    final trimmed = keyscale?.trim() ?? '';
    return trimmed.isNotEmpty ? trimmed : preset.keyscale;
  }

  double get effectiveDurationSecs => durationSecs.clamp(2.0, 120.0);

  bool get hasCustomCaption => customCaption.trim().isNotEmpty;
  bool get hasCustomLyrics =>
      customLyrics != null && customLyrics!.trim().isNotEmpty;
  bool get hasCustomBpm => bpm != null;

  /// Serializes parameters matching Rust `MusicRequestParams` in `voice-service/src/music.rs`.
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
      'loop_depth': renderMode.loopDepth,
      'dit_steps': renderMode.ditSteps,
      'dit_cache': renderMode.ditCache,
      'bpm': effectiveBpm,
      'keyscale': effectiveKeyscale,
      'timesignature': preset.timesignature,
      'language': preset.language,
      'seed': seed < 0 ? 0 : seed,
      'continue_rolling': shouldContinue,
      if (sid.isNotEmpty) 'rolling_session_id': sid,
      if (warmupOnly) 'warmup_only': true,
    };
    return jsonEncode(payload);
  }

  MusicTuneConfig copyWith({
    String? presetId,
    String? customCaption,
    String? customLyrics,
    bool clearCustomLyrics = false,
    int? bpm,
    bool clearBpm = false,
    String? keyscale,
    bool clearKeyscale = false,
    double? durationSecs,
    bool? rollingContinuation,
    bool? fastStart,
    MusicRenderMode? renderMode,
  }) {
    return MusicTuneConfig(
      presetId: presetId ?? this.presetId,
      customCaption: customCaption ?? this.customCaption,
      customLyrics: clearCustomLyrics
          ? null
          : (customLyrics ?? this.customLyrics),
      bpm: clearBpm ? null : (bpm ?? this.bpm),
      keyscale: clearKeyscale ? null : (keyscale ?? this.keyscale),
      durationSecs: durationSecs ?? this.durationSecs,
      rollingContinuation: rollingContinuation ?? this.rollingContinuation,
      fastStart: fastStart ?? this.fastStart,
      renderMode: renderMode ?? this.renderMode,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is MusicTuneConfig &&
          other.presetId == presetId &&
          other.customCaption == customCaption &&
          other.customLyrics == customLyrics &&
          other.bpm == bpm &&
          other.keyscale == keyscale &&
          other.durationSecs == durationSecs &&
          other.rollingContinuation == rollingContinuation &&
          other.fastStart == fastStart &&
          other.renderMode == renderMode;

  @override
  int get hashCode => Object.hash(
    presetId,
    customCaption,
    customLyrics,
    bpm,
    keyscale,
    durationSecs,
    rollingContinuation,
    fastStart,
    renderMode,
  );
}

enum MusicPlaybackState {
  idle,
  generating,
  playing,
  paused,
  error;

  static MusicPlaybackState fromWire(String? raw) =>
      switch (raw?.trim().toLowerCase()) {
        'generating' => MusicPlaybackState.generating,
        'playing' => MusicPlaybackState.playing,
        'paused' => MusicPlaybackState.paused,
        'error' => MusicPlaybackState.error,
        _ => MusicPlaybackState.idle,
      };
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
    this.npuReleased = false,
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
  final bool npuReleased;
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

    String parseThermal(Object? raw) => switch ((raw as String?)?.trim().toLowerCase()) {
      'moderate' => 'moderate',
      'severe' => 'severe',
      'critical' => 'critical',
      _ => 'normal',
    };

    String? parseRemoteAction(Object? raw) => switch ((raw as String?)?.trim().toLowerCase()) {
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
      npuReleased: map['npuReleased'] == true,
      reason: (map['reason'] as String?)?.trim(),
      error: error,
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
