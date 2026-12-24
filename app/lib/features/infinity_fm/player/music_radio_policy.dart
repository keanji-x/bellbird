/// Pure-Dart event filtering, remote action deduplication, and thermal
/// adaptation policies for [MusicRadioController].
///
/// Intentionally free of Flutter/Widget imports so every invariant can be
/// exercised directly in pure unit tests.
library;

import '../../../core/platform/models/music_playback_state.dart';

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
  String incomingRollingSessionId = '',
  String currentRollingSessionId = '',
  String? stagedReplayTrackId,
  String? handoffReplaySegmentId,
  String? handoffTargetSegmentId,
  bool isStrictlyNewerEventSeq = false,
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
  if (isStrictlyNewerEventSeq &&
      incomingRollingSessionId.isNotEmpty &&
      incomingRollingSessionId == currentRollingSessionId) {
    return true;
  }
  return incomingSegmentId == currentSegmentId ||
      incomingSegmentId == prebufferedSegmentId ||
      (stagedReplayTrackId != null &&
          stagedReplayTrackId.isNotEmpty &&
          incomingSegmentId == stagedReplayTrackId) ||
      (handoffReplaySegmentId != null &&
          handoffReplaySegmentId.isNotEmpty &&
          incomingSegmentId == handoffReplaySegmentId) ||
      (handoffTargetSegmentId != null &&
          handoffTargetSegmentId.isNotEmpty &&
          incomingSegmentId == handoffTargetSegmentId);
}

/// Progress fraction of the current segment at which automatic background
/// prebuffering begins under the given device [thermalLevel].
///
/// `'moderate'` keeps the default `0.30` threshold so soft-landing NPU power
/// scaling never stalls segment continuity.
double prebufferTriggerRatioForThermal(String thermalLevel) =>
    switch (thermalLevel) {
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
/// Permitted under `'normal'` and `'moderate'` thermal levels while
/// `generating` or `playing`; only `'severe'` and `'critical'` fall back to
/// backoff / pause so moderate thermal soft-landing never recreates gaps.
bool shouldTriggerEarlyPrebuffer({
  required bool npuReleased,
  required String thermalLevel,
  required MusicPlaybackState state,
}) =>
    npuReleased &&
    (thermalLevel == 'normal' || thermalLevel == 'moderate') &&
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
