/// Pure-Dart event filtering, remote action deduplication, and thermal
/// adaptation policies for [MusicRadioController].
///
/// Intentionally free of Flutter/Widget imports so every invariant can be
/// exercised directly in pure unit tests.
library;

/// Returns `false` for stale `EventChannel` snapshots belonging to an old
/// segment/favorite or empty-ID `idle` initialization snapshots when a session
/// target is already bound.
bool isMusicEventForCurrentSession({
  required String incomingSegmentId,
  required bool isIdleState,
  required String? remoteAction,
  required String currentSegmentId,
  required String? prebufferedSegmentId,
  required String? playingFavoriteId,
  String? stagedReplayTrackId,
  String? handoffReplaySegmentId,
  String? handoffTargetSegmentId,
}) {
  if (incomingSegmentId.isEmpty) {
    if (remoteAction != null) {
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

/// Whether background prebuffering and automatic segment continuation are
/// permitted under the given device [thermalLevel].
bool allowsAutoPrebufferForThermal(String thermalLevel) =>
    thermalLevel != 'critical';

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
