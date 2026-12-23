import 'dart:async';

import 'package:flutter/services.dart';

import '../../features/infinity_fm/music_radio_models.dart';
import 'bellbird_channels.dart';

/// Infinity FM music playback, prebuffering, crossfade, and favorites bridge.
abstract class MusicBridgeApi {
  Stream<MusicPlaybackEvent> musicEvents();
  Future<void> musicWarmup({
    required String requestJson,
    required String presetId,
  });
  Future<({bool ok, bool reloading})> musicStartSegment({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
  });
  Future<bool> musicPrebufferNext({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
  });
  Future<({bool ok, String code})> musicCrossfadeToNext({
    bool automatic = false,
  });
  Future<void> musicPause();
  Future<int?> musicResume();
  Future<void> musicStop();
  Future<MusicPlaybackEvent?> musicGetState();
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicSaveFavoriteWav({
    required String title,
    required String presetId,
    required int seed,
    int? bpm,
    required String caption,
    int seconds = 30,
    String? lyricId,
  });
  Future<List<MusicFavorite>> musicListFavorites();
  Future<bool> musicDeleteFavorite(String id);
  Future<int> musicClearFavoriteLyricId(String lyricId);
  Future<({bool ok, String code})> musicPlayFavorite(String id);
  Future<String?> musicLoadStudioJson();
  Future<bool> musicSaveStudioJson(String json);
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
  Future<({bool ok, bool reloading})> musicStartSegment({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicStartSegment',
        {
          'requestJson': requestJson,
          'segmentId': segmentId,
          'presetId': presetId,
          'seed': seed,
        },
      );
      final ok = raw?['ok'] == true;
      final code = raw?['code']?.toString();
      return (ok: ok, reloading: !ok && code == 'ENGINE_RELOADING');
    } on Exception {
      return (ok: false, reloading: false);
    }
  }

  @override
  Future<bool> musicPrebufferNext({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicPrebufferNext',
        {
          'requestJson': requestJson,
          'segmentId': segmentId,
          'presetId': presetId,
          'seed': seed,
        },
      );
      return raw?['ok'] == true;
    } on Exception {
      return false;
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
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicSaveFavoriteWav({
    required String title,
    required String presetId,
    required int seed,
    int? bpm,
    required String caption,
    int seconds = 30,
    String? lyricId,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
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
        },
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
  Future<int> musicClearFavoriteLyricId(String lyricId) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicClearFavoriteLyricId',
        {'lyricId': lyricId},
      );
      final cleared = raw?['cleared'];
      return cleared is num ? cleared.toInt() : 0;
    } on Exception {
      return 0;
    }
  }

  @override
  Future<({bool ok, String code})> musicPlayFavorite(String id) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicPlayFavorite',
        {'id': id},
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
}
