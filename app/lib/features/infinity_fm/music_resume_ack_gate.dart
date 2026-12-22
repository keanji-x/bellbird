/// Pure-Dart sequence-floor gate guarding optimistic resume from
/// `bufferingPaused` against stale pre-resume native snapshots.
///
/// While an in-flight `musicResume()` call has not yet returned its native
/// `eventSeq` floor, ordinary status events are queued (capped at
/// [maxPendingEvents]) while bypass events (`remoteAction`,
/// `prebufferCancelled`, `error`) are processed immediately.
library;

import 'music_radio_models.dart';

class MusicResumeAckGate {
  static const int maxPendingEvents = 64;

  bool _awaitingAck = false;
  bool _awaitingFuture = false;
  int? _seqFloor;
  bool _resolvedWithoutFloor = false;
  final List<MusicPlaybackEvent> _pendingEvents = <MusicPlaybackEvent>[];

  bool get awaitingAck => _awaitingAck;
  bool get awaitingFuture => _awaitingFuture;
  int? get seqFloor => _seqFloor;
  bool get resolvedWithoutFloor => _resolvedWithoutFloor;
  int get pendingCount => _pendingEvents.length;

  /// Enters the awaiting-resume-ack state for a new optimistic resume.
  void begin() {
    _awaitingAck = true;
    _awaitingFuture = true;
    _seqFloor = null;
    _resolvedWithoutFloor = false;
    _pendingEvents.clear();
  }

  /// Clears all pending ack state and discards queued events.
  void clear() {
    _awaitingAck = false;
    _awaitingFuture = false;
    _seqFloor = null;
    _resolvedWithoutFloor = false;
    _pendingEvents.clear();
  }

  /// Discards queued events without modifying ack flags (e.g. stale opGen return).
  void clearPending() {
    _pendingEvents.clear();
  }

  /// Buffers ordinary status events while `musicResume()` is in flight.
  /// Returns `true` if [event] was queued and the caller should defer processing.
  bool bufferIfInFlight(MusicPlaybackEvent event, {required bool fromReplay}) {
    final isBypassEvent =
        event.remoteAction != null ||
        event.prebufferCancelled ||
        event.state == MusicPlaybackState.error;
    if (!fromReplay && _awaitingFuture && !isBypassEvent) {
      if (_pendingEvents.length >= maxPendingEvents) {
        _pendingEvents.removeAt(0);
      }
      _pendingEvents.add(event);
      return true;
    }
    return false;
  }

  /// Completes the in-flight `musicResume()` future, records [floor] (or marks
  /// unresolved if null/non-positive), clears immediately if
  /// [lastStateEventSeq] already reached [floor], and returns queued events to
  /// replay in arrival order.
  List<MusicPlaybackEvent> settle({
    required int? floor,
    required int lastStateEventSeq,
  }) {
    if (!_awaitingAck) {
      _pendingEvents.clear();
      return const <MusicPlaybackEvent>[];
    }
    _awaitingFuture = false;
    final queued = List<MusicPlaybackEvent>.of(_pendingEvents);
    _pendingEvents.clear();
    if (floor != null && floor > 0) {
      _seqFloor = floor;
      _resolvedWithoutFloor = false;
      if (lastStateEventSeq >= floor) {
        clear();
      }
    } else {
      _seqFloor = null;
      _resolvedWithoutFloor = true;
    }
    return queued;
  }

  /// Returns `true` if [event] should be dropped as stale with zero side-effects.
  bool shouldDropEvent(MusicPlaybackEvent event) {
    if (!_awaitingAck) return false;
    final floor = _seqFloor;
    if (floor != null) {
      if (event.eventSeq > 0 && event.eventSeq >= floor) {
        clear();
        return false;
      }
      // Strictly older than the post-resume eventSeq floor: ignore with zero side-effects.
      return true;
    }
    if (_resolvedWithoutFloor) {
      if (event.bufferingPaused) {
        // Stale paused(bufferingPaused=true) snapshot: zero side-effects.
        return true;
      }
      clear();
      return false;
    }
    // Still awaiting musicResume()'s eventSeq floor: drop stale paused(true) with
    // zero side-effects and never clear the guard early on a pre-pause heartbeat.
    return event.bufferingPaused;
  }
}
