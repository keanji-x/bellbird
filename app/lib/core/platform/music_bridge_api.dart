import 'dart:async';

import 'package:flutter/services.dart';

import 'models/music_platform_models.dart';
import 'bellbird_channels.dart';

/// Infinity FM music playback, prebuffering, crossfade, and favorites bridge.
abstract class MusicBridgeApi {
  Stream<MusicPlaybackEvent> musicEvents();
  Future<void> musicWarmup({
    required String requestJson,
    required String presetId,
  });
  Future<({bool ok, bool reloading, bool thermalBlocked})> musicStartSegment({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
  });
  Future<bool> musicPrebufferNext({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
  });
  Future<({bool ok, String code, String jobId, String segmentId, int sessionEpoch})>
  musicRenderToCache({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
    String? jobId,
    int sessionEpoch = 0,
  });
  Future<({bool ok, String code, bool cancelled})> musicCancelBackgroundJob({
    String? jobId,
    int minSessionEpoch = 0,
  });
  Future<({bool ok, String code})> musicCrossfadeToNext({
    bool automatic = false,
  });
  Future<bool> musicStageLocalNext({
    required String id,
    required String source,
    required String presetId,
    String transitionStyle = 'ALBUM_BREATHING_GAP',
  });
  Future<bool> musicRecordTrackFeedback({
    required String id,
    required String source,
    required String event,
  });
  Future<void> musicPause();
  Future<int?> musicResume();
  Future<void> musicStop();
  Future<MusicPlaybackEvent?> musicGetState();
  Future<MusicCapabilities?> musicGetCapabilities();
  Future<bool> musicSeek(int positionMs);
  Future<MusicSessionHistory> musicGetSessionHistory();
  Future<({bool ok, String code})> musicPlayCachedTrack(
    String id, {
    int startPositionMs = 0,
    bool continuousRadio = false,
  });
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicPromoteCachedToFavorite(String id);
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicSaveFavoriteWav({
    required String title,
    required String presetId,
    required int seed,
    int? bpm,
    required String caption,
    int seconds = 30,
    String? lyricId,
    int? lyricRevision,
    bool fullSegment = false,
    String? expectedSegmentId,
  });
  Future<List<MusicFavorite>> musicListFavorites();
  Future<bool> musicDeleteFavorite(String id);
  Future<({bool ok, String code})> musicPlayFavorite(
    String id, {
    String? presetId,
    bool continuousRadio = false,
  });
  Future<String?> musicLoadStudioJson();
  Future<bool> musicSaveStudioJson(String json);
  Future<({bool ok, String code})> musicSharePosterPng(
    Uint8List pngBytes, {
    String fileNameHint = 'bellbird_radio',
  });
  Future<({bool ok, String code})> musicSavePosterToGallery(
    Uint8List pngBytes, {
    String displayName = 'bellbird_radio',
  });
  Future<({bool ok, String code})> musicShareTrackWav({
    required String kind,
    required String id,
    required String displayTitle,
  });
  Future<Map<String, dynamic>?> musicEncodePunchPoster(
    Map<String, Object?> payload,
  );
  Future<({bool ok, String code, int? tier, int? rotationDeg, Map<String, Object?>? payload})>
  musicPickAndDecodePoster();
}

/// Android [MethodChannel]/[EventChannel] implementation of [MusicBridgeApi].
class AndroidMusicBridge implements MusicBridgeApi {
  AndroidMusicBridge({
    this._channel = const MethodChannel(BellbirdChannels.tts),
    this._musicEventChannel = const EventChannel(
      BellbirdChannels.musicEvents,
    ),
  });

  final MethodChannel _channel;
  final EventChannel _musicEventChannel;
  Stream<MusicPlaybackEvent>? _cachedMusicStream;

  @override
  Stream<MusicPlaybackEvent> musicEvents() {
    _cachedMusicStream ??= _musicEventChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => MusicPlaybackEvent.fromMap(event as Map));
    return _cachedMusicStream!;
  }

  @override
  Future<void> musicWarmup({
    required String requestJson,
    required String presetId,
  }) async {
    try {
      await _channel.invokeMethod<void>(
        'musicWarmup',
        {
          'requestJson': requestJson,
          'presetId': presetId,
        },
      );
    } on PlatformException {
      // Best-effort opportunistic warmup.
    } on MissingPluginException {
      // Host build does not expose musicWarmup.
    }
  }

  @override
  Future<({bool ok, bool reloading, bool thermalBlocked})> musicStartSegment({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicStartSegment',
        {
          'requestJson': requestJson,
          'segmentId': segmentId,
          'presetId': presetId,
          'seed': seed,
          if (lyricId != null && lyricId.trim().isNotEmpty)
            'lyricId': lyricId.trim(),
          if (lyricRevision != null && lyricRevision >= 1)
            'lyricRevision': lyricRevision,
        },
      );
      final ok = raw?['ok'] == true;
      final code = raw?['code']?.toString();
      return (
        ok: ok,
        reloading: !ok && code == 'ENGINE_RELOADING',
        thermalBlocked: !ok && code == 'THERMAL_CRITICAL',
      );
    } on Exception {
      return (ok: false, reloading: false, thermalBlocked: false);
    }
  }

  @override
  Future<bool> musicPrebufferNext({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicPrebufferNext',
        {
          'requestJson': requestJson,
          'segmentId': segmentId,
          'presetId': presetId,
          'seed': seed,
          if (lyricId != null && lyricId.trim().isNotEmpty)
            'lyricId': lyricId.trim(),
          if (lyricRevision != null && lyricRevision >= 1)
            'lyricRevision': lyricRevision,
        },
      );
      return raw?['ok'] == true;
    } on Exception {
      return false;
    }
  }

  static String? _asString(Object? raw) => raw is String ? raw.trim() : null;

  @override
  Future<({bool ok, String code, String jobId, String segmentId, int sessionEpoch})>
  musicRenderToCache({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
    String? lyricId,
    int? lyricRevision,
    String? jobId,
    int sessionEpoch = 0,
  }) async {
    if (sessionEpoch < 0) {
      return (ok: false, code: 'INVALID_REQUEST', jobId: '', segmentId: '', sessionEpoch: 0);
    }
    try {
      final raw = await _channel.invokeMethod<Object?>(
        'musicRenderToCache',
        {
          'requestJson': requestJson,
          'segmentId': segmentId,
          'presetId': presetId,
          'seed': seed,
          if (lyricId != null && lyricId.trim().isNotEmpty)
            'lyricId': lyricId.trim(),
          if (lyricRevision != null && lyricRevision >= 1)
            'lyricRevision': lyricRevision,
          if (jobId != null && jobId.trim().isNotEmpty) 'jobId': jobId.trim(),
          'sessionEpoch': sessionEpoch,
        },
      );
      if (raw is! Map) {
        return (ok: false, code: 'NO_RESULT', jobId: '', segmentId: '', sessionEpoch: 0);
      }
      final ok = raw['ok'] == true;
      final resJobId = _asString(raw['jobId']) ?? '';
      final resSegId = _asString(raw['segmentId']) ?? '';
      final rawEpoch = raw['sessionEpoch'];
      final epoch = rawEpoch is int ? rawEpoch : (rawEpoch == null ? 0 : -1);
      if (ok && (resJobId.isEmpty || resSegId.isEmpty || epoch < 0)) {
        return (ok: false, code: 'INVALID_RESPONSE', jobId: '', segmentId: '', sessionEpoch: 0);
      }
      return (
        ok: ok,
        code: _asString(raw['code']) ?? 'UNKNOWN',
        jobId: resJobId,
        segmentId: resSegId,
        sessionEpoch: epoch < 0 ? 0 : epoch,
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR', jobId: '', segmentId: '', sessionEpoch: 0);
    }
  }

  @override
  Future<({bool ok, String code, bool cancelled})> musicCancelBackgroundJob({
    String? jobId,
    int minSessionEpoch = 0,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Object?>(
        'musicCancelBackgroundJob',
        {
          if (jobId != null && jobId.trim().isNotEmpty) 'jobId': jobId.trim(),
          if (minSessionEpoch > 0) 'minSessionEpoch': minSessionEpoch,
        },
      );
      if (raw is! Map) return (ok: false, code: 'NO_RESULT', cancelled: false);
      final rawCancelled = raw['cancelled'];
      if (rawCancelled != null && rawCancelled is! bool) {
        return (ok: false, code: 'INVALID_RESPONSE', cancelled: false);
      }
      return (
        ok: raw['ok'] == true,
        code: _asString(raw['code']) ?? 'UNKNOWN',
        cancelled: rawCancelled == true,
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR', cancelled: false);
    }
  }

  @override
  Future<({bool ok, String code})> musicCrossfadeToNext({
    bool automatic = false,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicCrossfadeToNext',
        automatic ? const {'automatic': true} : null,
      );
      return (
        ok: raw?['ok'] == true,
        code: (raw?['code'] as String?) ?? 'NO_RESULT',
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<bool> musicStageLocalNext({
    required String id,
    required String source,
    required String presetId,
    String transitionStyle = 'ALBUM_BREATHING_GAP',
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicStageLocalNext',
        {
          'id': id,
          'source': source,
          'presetId': presetId,
          'transitionStyle': transitionStyle,
        },
      );
      return raw?['ok'] == true;
    } on Exception {
      return false;
    }
  }

  @override
  Future<bool> musicRecordTrackFeedback({
    required String id,
    required String source,
    required String event,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicRecordTrackFeedback',
        {
          'id': id,
          'source': source,
          'event': event,
        },
      );
      return raw?['ok'] == true;
    } on Exception {
      return false;
    }
  }

  @override
  Future<void> musicPause() async {
    try {
      await _channel.invokeMethod<void>('musicPause');
    } on Exception {
      // Best-effort pause.
    }
  }

  @override
  Future<int?> musicResume() async {
    try {
      final res = await _channel.invokeMethod<dynamic>('musicResume');
      if (res is Map) {
        final raw = res['eventSeq'];
        if (raw is int) return raw;
        if (raw is num) return raw.toInt();
      }
    } on Exception {
      // Best-effort resume.
    }
    return null;
  }

  @override
  Future<void> musicStop() async {
    try {
      await _channel.invokeMethod<void>('musicStop');
    } on Exception {
      // Best-effort stop.
    }
  }

  @override
  Future<MusicPlaybackEvent?> musicGetState() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicGetState',
      );
      return raw == null ? null : MusicPlaybackEvent.fromMap(raw);
    } on Exception {
      return null;
    }
  }

  @override
  Future<MusicCapabilities?> musicGetCapabilities() async {
    try {
      final raw = await _channel.invokeMethod<Object?>('musicGetCapabilities');
      if (raw is! Map) return null;
      return MusicCapabilities.fromMap(raw);
    } on Exception {
      return null;
    }
  }

  @override
  Future<bool> musicSeek(int positionMs) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicSeek',
        {'positionMs': positionMs < 0 ? 0 : positionMs},
      );
      return raw?['ok'] == true;
    } on Exception {
      return false;
    }
  }

  @override
  Future<MusicSessionHistory> musicGetSessionHistory() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicGetSessionHistory',
      );
      return raw == null
          ? const MusicSessionHistory()
          : MusicSessionHistory.fromMap(raw);
    } on Exception {
      return const MusicSessionHistory();
    }
  }

  @override
  Future<({bool ok, String code})> musicPlayCachedTrack(
    String id, {
    int startPositionMs = 0,
    bool continuousRadio = false,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicPlayCachedTrack',
        {
          'id': id,
          'startPositionMs': startPositionMs < 0 ? 0 : startPositionMs,
          if (continuousRadio) 'continuousRadio': true,
        },
      );
      return (
        ok: raw?['ok'] == true,
        code: (raw?['code'] as String?) ?? 'NO_RESULT',
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicPromoteCachedToFavorite(String id) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicPromoteCachedToFavorite',
        {'id': id},
      );
      if (raw == null) {
        return (ok: false, code: 'NO_RESULT', favorite: null);
      }
      final favMap = raw['favorite'];
      final favorite = favMap is Map ? MusicFavorite.fromMap(favMap) : null;
      return (
        ok: raw['ok'] == true,
        code: (raw['code'] as String?) ?? 'UNKNOWN',
        favorite: favorite,
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR', favorite: null);
    }
  }

  @override
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicSaveFavoriteWav({
    required String title,
    required String presetId,
    required int seed,
    int? bpm,
    required String caption,
    int seconds = 30,
    String? lyricId,
    int? lyricRevision,
    bool fullSegment = false,
    String? expectedSegmentId,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Object?>(
        'musicSaveFavoriteWav',
        {
          'title': title,
          'presetId': presetId,
          'seed': seed,
          'bpm': bpm,
          'caption': caption,
          'seconds': seconds.clamp(1, 30),
          if (lyricId != null && lyricId.trim().isNotEmpty)
            'lyricId': lyricId.trim(),
          if (lyricRevision != null && lyricRevision >= 1)
            'lyricRevision': lyricRevision,
          'fullSegment': fullSegment,
          'expectedSegmentId': ?expectedSegmentId,
        },
      );
      if (raw is! Map) {
        return (ok: false, code: 'NO_RESULT', favorite: null);
      }
      final favMap = raw['favorite'];
      final favorite = favMap is Map ? MusicFavorite.fromMap(favMap) : null;
      final ok = raw['ok'] == true;
      if (ok && (favorite == null || favorite.id.isEmpty)) {
        return (ok: false, code: 'INVALID_RESPONSE', favorite: null);
      }
      return (
        ok: ok,
        code: _asString(raw['code']) ?? 'UNKNOWN',
        favorite: favorite,
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR', favorite: null);
    }
  }

  @override
  Future<List<MusicFavorite>> musicListFavorites() async {
    try {
      final raw = await _channel.invokeListMethod<dynamic>(
        'musicListFavorites',
      );
      if (raw == null) return const [];
      return raw
          .whereType<Map<dynamic, dynamic>>()
          .map(MusicFavorite.fromMap)
          .where((fav) => fav.id.isNotEmpty)
          .toList(growable: false);
    } on Exception {
      return const [];
    }
  }

  @override
  Future<bool> musicDeleteFavorite(String id) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicDeleteFavorite',
        {'id': id},
      );
      return raw?['ok'] == true;
    } on Exception {
      return false;
    }
  }

  @override
  Future<({bool ok, String code})> musicPlayFavorite(
    String id, {
    String? presetId,
    bool continuousRadio = false,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicPlayFavorite',
        {
          'id': id,
          if (presetId != null && presetId.trim().isNotEmpty)
            'presetId': presetId.trim(),
          if (continuousRadio) 'continuousRadio': true,
        },
      );
      return (
        ok: raw?['ok'] == true,
        code: (raw?['code'] as String?) ?? 'NO_RESULT',
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<String?> musicLoadStudioJson() async {
    try {
      return await _channel.invokeMethod<String>('musicLoadStudioJson');
    } on Exception {
      return null;
    }
  }

  @override
  Future<bool> musicSaveStudioJson(String json) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicSaveStudioJson',
        {'json': json},
      );
      return raw?['ok'] == true;
    } on Exception {
      return false;
    }
  }

  @override
  Future<({bool ok, String code})> musicSharePosterPng(
    Uint8List pngBytes, {
    String fileNameHint = 'bellbird_radio',
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicSharePosterPng',
        {'pngBytes': pngBytes, 'fileNameHint': fileNameHint},
      );
      return (
        ok: raw?['ok'] == true,
        code: (raw?['code'] as String?) ?? 'NO_RESULT',
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<({bool ok, String code})> musicSavePosterToGallery(
    Uint8List pngBytes, {
    String displayName = 'bellbird_radio',
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicSavePosterToGallery',
        {'pngBytes': pngBytes, 'displayName': displayName},
      );
      return (
        ok: raw?['ok'] == true,
        code: (raw?['code'] as String?) ?? 'NO_RESULT',
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<({bool ok, String code})> musicShareTrackWav({
    required String kind,
    required String id,
    required String displayTitle,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicShareTrackWav',
        {'kind': kind, 'id': id, 'displayTitle': displayTitle},
      );
      return (
        ok: raw?['ok'] == true,
        code: (raw?['code'] as String?) ?? 'NO_RESULT',
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR');
    }
  }

  static ({bool ok, String code, int? tier, int? rotationDeg, Map<String, Object?>? payload})
  _parseDecodeResult(Map<dynamic, dynamic>? raw) {
    if (raw == null) {
      return (ok: false, code: 'NO_RESULT', tier: null, rotationDeg: null, payload: null);
    }
    final payloadRaw = raw['payload'];
    final payload = payloadRaw is Map
        ? payloadRaw.map((k, v) => MapEntry(k.toString(), v))
        : null;
    final tierRaw = raw['tier'];
    final rotRaw = raw['rotationDeg'];
    return (
      ok: raw['ok'] == true,
      code: (raw['code'] as String?) ?? 'UNKNOWN',
      tier: tierRaw is num ? tierRaw.toInt() : null,
      rotationDeg: rotRaw is num ? rotRaw.toInt() : null,
      payload: payload,
    );
  }

  @override
  Future<Map<String, dynamic>?> musicEncodePunchPoster(
    Map<String, Object?> payload,
  ) async {
    try {
      return await _channel.invokeMapMethod<String, dynamic>(
        'musicEncodePunchPoster',
        payload,
      );
    } on Exception {
      return null;
    }
  }

  @override
  Future<({bool ok, String code, int? tier, int? rotationDeg, Map<String, Object?>? payload})>
  musicPickAndDecodePoster() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicPickAndDecodePoster',
      );
      return _parseDecodeResult(raw);
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR', tier: null, rotationDeg: null, payload: null);
    }
  }
}
