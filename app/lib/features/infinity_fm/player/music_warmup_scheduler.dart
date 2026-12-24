import 'dart:async';

import '../../../core/platform/tts_platform_channel.dart';

/// Debounces and deduplicates opportunistic idle warmup requests sent to the
/// native music host whenever the user browses FM stations while idle.
class MusicWarmupScheduler {
  MusicWarmupScheduler({
    required this.bridge,
    this.debounce = const Duration(milliseconds: 300),
  });

  final VoicePlatformBridge bridge;
  final Duration debounce;

  String? _lastWarmupKey;
  Timer? _debounceTimer;

  void invalidate() {
    _lastWarmupKey = null;
  }

  void cancel() {
    _debounceTimer?.cancel();
    _debounceTimer = null;
  }

  void schedule({
    required bool Function() canRun,
    required String Function() buildRequestJson,
    required String Function() presetId,
  }) {
    cancel();
    if (!canRun()) return;
    if (debounce <= Duration.zero) {
      triggerNow(
        canRun: canRun,
        buildRequestJson: buildRequestJson,
        presetId: presetId,
      );
      return;
    }
    _debounceTimer = Timer(debounce, () {
      _debounceTimer = null;
      triggerNow(
        canRun: canRun,
        buildRequestJson: buildRequestJson,
        presetId: presetId,
      );
    });
  }

  void triggerNow({
    required bool Function() canRun,
    required String Function() buildRequestJson,
    required String Function() presetId,
  }) {
    if (!canRun()) return;
    final requestJson = buildRequestJson();
    if (requestJson == _lastWarmupKey) return;
    _lastWarmupKey = requestJson;
    unawaited(_run(requestJson, presetId()));
  }

  Future<void> _run(String requestJson, String presetId) async {
    try {
      await bridge.musicWarmup(
        requestJson: requestJson,
        presetId: presetId,
      );
    } catch (_) {
      // Best-effort opportunistic warmup must never surface uncaught errors.
    }
  }

  void dispose() {
    cancel();
  }
}
