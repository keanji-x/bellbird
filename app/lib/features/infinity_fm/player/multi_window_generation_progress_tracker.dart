import 'dart:math' as math;

import 'music_radio_models.dart';

/// Monotonic multi-window streaming generation progress synthesizer.
///
/// Tracks high-water progress across all four generation phases for a single
/// active task key (`stationId` + `isLatePrebuffer` + `segmentId`) so that
/// multi-window transitions (e.g. `Win 0 DecodingAudio -> Win 1 ComposingLm`)
/// never regress the displayed percentage.
///
/// Phase weights follow measured Xiaomi 15 full-NPU runtime ratios:
/// - Text encoding: `0.03`
/// - LM composing: `0.55`
/// - Flow rendering: `0.15`
/// - Audio decoding: `0.27`
class MultiWindowGenerationProgressTracker {
  String? _taskKey;
  bool _encoded = false;
  double _lmFrac = 0.0;
  double _flowFrac = 0.0;
  double _decFrac = 0.0;
  double _highWater = 0.0;

  /// Active task identifier, or `null` when reset.
  String? get taskKey => _taskKey;

  /// Whether any encoding/generation stage has started for the active task.
  bool get encoded => _encoded;

  /// High-water LM progress fraction in `[0.0, 1.0]`.
  double get lmFrac => _lmFrac;

  /// High-water Flow progress fraction in `[0.0, 1.0]`.
  double get flowFrac => _flowFrac;

  /// High-water audio decode progress fraction in `[0.0, 1.0]`.
  double get decFrac => _decFrac;

  /// Synthesized monotonic progress in `[0.0, 1.0]`.
  double get value => _highWater;

  /// Rounded display percentage in `[0, 100]` (`<= 99` until `done`).
  int get percentage => (_highWater * 100).round().clamp(0, 100);

  /// Builds a stable task key from station, prebuffer flag, and segment ID.
  static String buildTaskKey({
    required String stationId,
    required bool isLatePrebuffer,
    required String segmentId,
  }) => '$stationId:${isLatePrebuffer ? 'prebuf' : 'gen'}:$segmentId';

  /// Updates the tracker with a new generation stage snapshot and returns the
  /// guaranteed non-decreasing total progress in `[0.0, 1.0]`.
  ///
  /// Automatically calls [reset] when [taskKey] differs from the previous task.
  double update({
    required String taskKey,
    required MusicGenStage stage,
    required int current,
    required int total,
    int bufferedMs = 0,
    int durationMs = 0,
  }) {
    if (_taskKey != taskKey) {
      reset();
      _taskKey = taskKey;
    }

    final frac = (total > 0 && current > 0)
        ? (current / total).clamp(0.0, 1.0)
        : 0.0;

    switch (stage) {
      case MusicGenStage.none:
        break;
      case MusicGenStage.encodingText:
        _encoded = true;
      case MusicGenStage.composingLm:
        _encoded = true;
        if (frac > _lmFrac) _lmFrac = frac;
      case MusicGenStage.renderingFlow:
        _encoded = true;
        if (frac > _flowFrac) _flowFrac = frac;
      case MusicGenStage.decodingAudio:
        _encoded = true;
        if (frac > _decFrac) _decFrac = frac;
      case MusicGenStage.done:
        _encoded = true;
        _lmFrac = 1.0;
        _flowFrac = 1.0;
        _decFrac = 1.0;
    }

    final weighted = stage == MusicGenStage.done
        ? 1.0
        : (0.03 * (_encoded ? 1.0 : 0.0) +
                  0.55 * _lmFrac +
                  0.15 * _flowFrac +
                  0.27 * _decFrac)
              .clamp(0.0, 0.99);

    final bufferedFrac = (bufferedMs > 0 && durationMs > 0)
        ? (bufferedMs / durationMs).clamp(0.0, 0.99)
        : 0.0;

    final candidate = math.max(weighted, bufferedFrac);
    if (candidate > _highWater) {
      _highWater = candidate;
    }
    return _highWater;
  }

  /// Clears all high-water state back to zero.
  void reset() {
    _taskKey = null;
    _encoded = false;
    _lmFrac = 0.0;
    _flowFrac = 0.0;
    _decFrac = 0.0;
    _highWater = 0.0;
  }
}
