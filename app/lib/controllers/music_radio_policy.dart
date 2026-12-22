/// Pure-Dart event filtering, remote action deduplication, and thermal
/// adaptation policies for [MusicRadioController].
///
/// Intentionally free of Flutter/Widget imports so every invariant can be
/// exercised directly in pure unit tests.
library;

import '../models/music_radio_models.dart';

/// Returns `false` for stale `EventChannel` snapshots belonging to an old
/// segment/favorite or empty-ID `idle` initialization snapshots when a session
/// target is already bound.
bool isMusicEventForCurrentSession({
  required String incomingSegmentId,
  required bool isIdleState,
  required bool prebufferCancelled,
  required String prebufferSegmentId,
  required String? remoteAction,
  required String currentSegmentId,
  required String? prebufferedSegmentId,
  required String? playingFavoriteId,
}) {
  if (prebufferCancelled &&
      prebufferSegmentId.isNotEmpty &&
      prebufferSegmentId == prebufferedSegmentId) {
    return true;
  }
  if (incomingSegmentId.isEmpty) {
    if (remoteAction != null || prebufferCancelled) {
      return true;
    }
    if (isIdleState &&
        (currentSegmentId.isNotEmpty || playingFavoriteId != null)) {
      return false;
    }
    return true;
  }
  if (playingFavoriteId != null && playingFavoriteId.isNotEmpty) {
    return incomingSegmentId == playingFavoriteId;
  }
  if (currentSegmentId.isEmpty && prebufferedSegmentId == null) {
    return true;
  }
  return incomingSegmentId == currentSegmentId ||
      incomingSegmentId == prebufferedSegmentId;
}

/// Progress fraction of the current segment at which automatic background
/// prebuffering begins under the given device [thermalLevel].
double prebufferTriggerRatioForThermal(String thermalLevel) =>
    switch (thermalLevel) {
      'moderate' => 0.50,
      'severe' => 0.70,
      'critical' => 1.0,
      _ => 0.30,
    };

/// Whether background prebuffering and automatic segment continuation are
/// permitted under the given device [thermalLevel].
bool allowsAutoPrebufferForThermal(String thermalLevel) =>
    thermalLevel != 'critical';

/// Whether a segment whose NPU stages have already released ([npuReleased]) may
/// launch background prebuffering immediately to overlap next-segment NPU work
/// with current-segment GPU decoding.
///
/// Only permitted under `'normal'` thermal level while `generating` or
/// `playing`; under `'moderate'`, `'severe'`, or `'critical'`, returns `false`
/// so playback falls back to the 50% / 70% / disabled thermal backoff policy.
bool shouldTriggerEarlyPrebuffer({
  required bool npuReleased,
  required String thermalLevel,
  required MusicPlaybackState state,
}) =>
    npuReleased &&
    thermalLevel == 'normal' &&
    (state == MusicPlaybackState.generating ||
        state == MusicPlaybackState.playing);

/// Stateful gate suppressing duplicate lockscreen / Bluetooth remote actions
/// using monotonic sequence numbers when present, falling back to a 400 ms
/// wall-clock debounce for unsequenced `skip_next` events.
class MusicRemoteActionGate {
  MusicRemoteActionGate({int Function()? nowMs})
    : _nowMs = nowMs ?? _systemNowMs;

  static const int skipDebounceMs = 400;

  final int Function() _nowMs;
  int _lastRemoteActionSeq = 0;
  int _lastRemoteSkipMs = 0;

  int get lastRemoteActionSeq => _lastRemoteActionSeq;
  int get lastRemoteSkipMs => _lastRemoteSkipMs;

  static int _systemNowMs() => DateTime.now().millisecondsSinceEpoch;

  /// Returns `true` when the remote action should be accepted and records its
  /// sequence number or skip timestamp.
  bool accept({required String? remoteAction, required int remoteActionSeq}) {
    if (remoteActionSeq > 0) {
      if (remoteActionSeq <= _lastRemoteActionSeq) {
        return false;
      }
      _lastRemoteActionSeq = remoteActionSeq;
      return true;
    }
    final now = _nowMs();
    if (remoteAction == 'skip_next') {
      if (now - _lastRemoteSkipMs < skipDebounceMs) {
        return false;
      }
      _lastRemoteSkipMs = now;
    }
    return true;
  }
}
