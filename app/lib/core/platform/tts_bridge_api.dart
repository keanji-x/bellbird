import 'dart:async';
import 'dart:convert';

import 'package:flutter/services.dart';

import 'bellbird_channels.dart';
import 'voice_models.dart';

/// TTS voice catalog, speech preferences, and preview playback bridge.
abstract class TtsBridgeApi {
  Future<List<VoiceItem>> listVoices();
  Future<String> getDefaultVoiceId();
  Future<void> setDefaultVoiceId(String voiceId);
  Future<double> getSpeechRate();
  Future<void> setSpeechRate(double rate);
  Future<void> startPreview({
    required int requestId,
    String? controlPrompt,
    bool voiceDesign = false,
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  });
  Future<void> stopPreview();
  Stream<PreviewPlaybackEvent> get playbackEvents;
}

/// Android [MethodChannel]/[EventChannel] implementation of [TtsBridgeApi].
class AndroidTtsBridge implements TtsBridgeApi {
  AndroidTtsBridge({
    this._channel = const MethodChannel(BellbirdChannels.tts),
    this._previewEventChannel = const EventChannel(
      BellbirdChannels.previewEvents,
    ),
  });

  final MethodChannel _channel;
  final EventChannel _previewEventChannel;
  Stream<PreviewPlaybackEvent>? _cachedStream;

  @override
  Future<List<VoiceItem>> listVoices() async {
    try {
      final raw = await _channel.invokeMethod<String>('listVoicesJson');
      if (raw == null || raw.isEmpty) {
        return const [];
      }
      final decoded = jsonDecode(raw) as List<dynamic>;
      return decoded
          .whereType<Map<String, dynamic>>()
          .map(VoiceItem.fromJson)
          .where((v) => !v.isPlaceholder)
          .toList();
    } catch (_) {
      return const [];
    }
  }

  @override
  Future<String> getDefaultVoiceId() async {
    try {
      return (await _channel.invokeMethod<String>('getDefaultVoiceId')) ?? '';
    } on Exception {
      return '';
    }
  }

  @override
  Future<void> setDefaultVoiceId(String voiceId) async {
    try {
      await _channel.invokeMethod<void>('setDefaultVoiceId', {
        'voiceId': voiceId,
      });
    } on MissingPluginException {
      // No-op on non-Android hosts
    }
  }

  @override
  Future<double> getSpeechRate() async {
    try {
      return (await _channel.invokeMethod<double>('getSpeechRate')) ?? 1.0;
    } on Exception {
      return 1.0;
    }
  }

  @override
  Future<void> setSpeechRate(double rate) async {
    try {
      await _channel.invokeMethod<void>('setSpeechRate', {'rate': rate});
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Future<void> startPreview({
    required int requestId,
    String? controlPrompt,
    bool voiceDesign = false,
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  }) async {
    await _channel.invokeMethod<void>('startPreview', {
      'requestId': requestId,
      'controlPrompt': ?controlPrompt,
      if (voiceDesign) 'voiceDesign': true,
      'voiceId': voiceId,
      'text': text,
      'speechRate': speechRate,
      'startProgress': startProgress,
    });
  }

  @override
  Future<void> stopPreview() async {
    try {
      await _channel.invokeMethod<void>('stopPreview');
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Stream<PreviewPlaybackEvent> get playbackEvents {
    _cachedStream ??= _previewEventChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => PreviewPlaybackEvent.fromMap(event as Map));
    return _cachedStream!;
  }
}
