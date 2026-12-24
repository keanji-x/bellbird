import '../player/music_radio_models.dart';
import 'fm_station_store.dart';

/// Pure-Dart state machine tracking an isolated on-device `256f (10.24s)`
/// render-mode speed probe.
///
/// Keeps [segmentId] alive even after [recorded] flips to `true` so pause and
/// resume during the remainder of the probe clip never re-enable continuous
/// radio continuation.
class MusicBenchmarkTracker {
  MusicBenchmarkTracker({int Function()? nowMs})
    : _nowMs = nowMs ?? (() => DateTime.now().millisecondsSinceEpoch);

  final int Function() _nowMs;

  MusicRenderMode? _mode;
  String? _segmentId;
  int? _startedAtMs;
  bool _timingFromComposing = false;
  bool _recorded = false;
  String? _probeError;

  MusicRenderMode? get mode => _mode;
  String? get segmentId => _segmentId;
  int? get startedAtMs => _startedAtMs;
  bool get timingFromComposing => _timingFromComposing;
  bool get recorded => _recorded;
  bool get hasActiveSegment => _segmentId != null;
  MusicRenderMode? get probingRenderMode => _recorded ? null : _mode;
  String? get probeError => _probeError;

  /// Returns `true` when [targetSegmentId] matches the currently tracked probe.
  bool isActiveFor(String targetSegmentId) =>
      _segmentId != null && targetSegmentId == _segmentId;

  /// Returns `true` when either [currentSegmentId] or [eventSegmentId] belongs
  /// to the active probe segment (used to isolate it from radio continuation).
  bool matchesEither(String currentSegmentId, String eventSegmentId) =>
      _segmentId != null &&
      (currentSegmentId == _segmentId || eventSegmentId == _segmentId);

  /// Prepares tracking for [nextMode] before its segment ID is allocated.
  void prepareMode(MusicRenderMode nextMode) {
    _mode = nextMode;
    _probeError = null;
    _timingFromComposing = false;
  }

  /// Starts timing for an allocated probe [nextSegmentId].
  void begin(String nextSegmentId, {MusicRenderMode? nextMode}) {
    if (nextMode != null) _mode = nextMode;
    _segmentId = nextSegmentId;
    _startedAtMs = _nowMs();
    _timingFromComposing = false;
    _recorded = false;
  }

  /// Reattaches to an already-running probe segment discovered on activate,
  /// marking it recorded so it remains isolated from endless radio mode.
  void attachRestored(String restoredSegmentId) {
    _segmentId = restoredSegmentId;
    _recorded = true;
  }

  /// Clears probe tracking fields, optionally recording [error].
  void clear({String? error}) {
    _segmentId = null;
    _startedAtMs = null;
    _mode = null;
    _timingFromComposing = false;
    _recorded = false;
    if (error != null) _probeError = error;
  }

  /// Advances probe timing from a native playback event.
  ///
  /// Returns a [MusicQualityProbeRecord] exactly once when rendering completes
  /// cleanly for the active probe segment; otherwise returns `null`.
  MusicQualityProbeRecord? handleRenderStage({
    required String eventSegmentId,
    required MusicPlaybackState state,
    required MusicGenStage stage,
    required bool renderComplete,
    required String? error,
    required bool segmentChanged,
  }) {
    if (state == MusicPlaybackState.error &&
        _segmentId != null &&
        (eventSegmentId.isEmpty || eventSegmentId == _segmentId)) {
      clear(error: error ?? 'PROBE_FAILED');
      return null;
    }
    if (_segmentId == null || eventSegmentId != _segmentId) {
      return null;
    }
    if (state == MusicPlaybackState.generating &&
        stage == MusicGenStage.composingLm &&
        !_timingFromComposing) {
      _startedAtMs = _nowMs();
      _timingFromComposing = true;
      return null;
    }
    if (error == null &&
        renderComplete &&
        !_recorded &&
        _mode != null &&
        _startedAtMs != null) {
      // Mark recorded WITHOUT clearing _segmentId so pause/resume during the
      // remainder of the probe clip never enables radio continuation.
      _recorded = true;
      final now = _nowMs();
      final elapsedMs = (now - _startedAtMs!).clamp(1, 600000);
      _probeError = null;
      return MusicQualityProbeRecord(
        mode: _mode!,
        elapsedMs: elapsedMs,
        rtf: elapsedMs / (kProbeSegmentDurationSecs * 1000.0),
        testedAtMs: now,
      );
    }
    if (segmentChanged || state == MusicPlaybackState.idle) {
      clear();
    }
    return null;
  }
}
