import 'dart:async';

import 'music_radio_models.dart';

/// Callback used to emit track listening feedback (`early_skip`, `complete`, etc.)
/// to the native scheduler store without coupling this tracker to the full bridge.
typedef TrackFeedbackRecorder =
    Future<void> Function({
      required String id,
      required String source,
      required String event,
    });

/// Snapshot of a user `skipNext` request waiting for an in-flight prebuffer or
/// staged replay slot to finish loading before executing the handoff.
class PendingSkipRequest {
  const PendingSkipRequest({
    required this.opGen,
    required this.turnId,
    required this.trackId,
    required this.source,
    required this.listenedMs,
  });

  final int opGen;
  final int turnId;
  final String trackId;
  final String source;
  final int listenedMs;
}

/// Tracks pending `skipNext` deferral requests and two-phase `early_skip`
/// feedback settlement (requiring both native handoff confirmation and the
/// target segment actually reaching `playing` on a new turn), plus per-turn
/// feedback deduplication.
class MusicEarlySkipTracker {
  MusicEarlySkipTracker({required this._recordFeedback});

  static const int _maxSettledTurnIds = 64;

  final TrackFeedbackRecorder _recordFeedback;
  PendingSkipRequest? _pendingSkip;
  _PendingEarlySkipFeedback? _pendingEarlySkipFeedback;
  final Set<int> _settledFeedbackTurnIds = <int>{};

  PendingSkipRequest? get pendingSkip => _pendingSkip;

  bool hasPendingSkipFor({required int opGen, required int turnId}) {
    final pending = _pendingSkip;
    return pending != null && pending.opGen == opGen && pending.turnId == turnId;
  }

  void setPendingSkip({
    required int opGen,
    required int turnId,
    required String trackId,
    required String source,
    required int listenedMs,
  }) {
    _pendingSkip = PendingSkipRequest(
      opGen: opGen,
      turnId: turnId,
      trackId: trackId,
      source: source,
      listenedMs: listenedMs,
    );
  }

  void clearPendingSkip() {
    _pendingSkip = null;
  }

  void clearPendingEarlySkip({int? onlyForTurnId, int? onlyForOpGen}) {
    final pending = _pendingEarlySkipFeedback;
    if (pending == null) return;
    final turnMatches =
        onlyForTurnId == null || pending.sourcePlayTurnId == onlyForTurnId;
    final genMatches = onlyForOpGen == null || pending.opGen == onlyForOpGen;
    if (turnMatches && genMatches) {
      _pendingEarlySkipFeedback = null;
    }
  }

  void markTurnFeedbackSettled(int turnId) {
    _settledFeedbackTurnIds.add(turnId);
    if (_settledFeedbackTurnIds.length > _maxSettledTurnIds) {
      _settledFeedbackTurnIds.remove(_settledFeedbackTurnIds.first);
    }
  }

  bool isTurnFeedbackSettled(int turnId) =>
      _settledFeedbackTurnIds.contains(turnId);

  /// Arms two-phase `early_skip` feedback when the user skips before 5 s of
  /// listening on a non-benchmark, not-yet-settled turn.
  void armPendingEarlySkip({
    required int sourcePlayTurnId,
    required String id,
    required String source,
    required int listenedMs,
    required int opGen,
    required bool isBenchmarkActive,
    String targetSegmentId = '',
  }) {
    if (listenedMs < 5000 &&
        id.isNotEmpty &&
        !isBenchmarkActive &&
        !_settledFeedbackTurnIds.contains(sourcePlayTurnId)) {
      _pendingEarlySkipFeedback = _PendingEarlySkipFeedback(
        sourcePlayTurnId: sourcePlayTurnId,
        trackId: id,
        source: source,
        opGen: opGen,
        targetSegmentId: targetSegmentId,
      );
    }
  }

  /// Advances a matching armed feedback entry's `opGen` when a confirmed
  /// prebuffer handoff bumps the controller operation generation.
  void retargetPendingEarlySkipOpGen({
    required int fromOpGen,
    required int toOpGen,
  }) {
    final pending = _pendingEarlySkipFeedback;
    if (pending != null && pending.opGen == fromOpGen) {
      pending.opGen = toOpGen;
    }
  }

  /// Records the concrete target segment ID once `_startNewSegment` allocates
  /// it for the matching operation generation.
  void retargetPendingEarlySkipTarget({
    required int opGen,
    required String targetSegmentId,
  }) {
    final pending = _pendingEarlySkipFeedback;
    if (pending != null && pending.opGen == opGen) {
      pending.targetSegmentId = targetSegmentId;
    }
  }

  void confirmPendingEarlySkipHandoff({int? sourcePlayTurnId, int? opGen}) {
    final pending = _pendingEarlySkipFeedback;
    if (pending == null) return;
    if (sourcePlayTurnId != null &&
        pending.sourcePlayTurnId != sourcePlayTurnId) {
      return;
    }
    if (opGen != null && pending.opGen != opGen) return;
    pending.handoffConfirmed = true;
    _trySettlePendingEarlySkip();
  }

  void onTargetEvent(
    MusicPlaybackEvent event, {
    required int currentOpGen,
    required int currentPlayTurnId,
  }) {
    final pending = _pendingEarlySkipFeedback;
    if (pending == null) return;
    if (pending.opGen != currentOpGen) {
      _pendingEarlySkipFeedback = null;
      return;
    }
    if (event.segmentId.isEmpty) return;
    if (event.segmentId != pending.trackId &&
        pending.targetSegmentId.isNotEmpty &&
        event.segmentId != pending.targetSegmentId) {
      _pendingEarlySkipFeedback = null;
      return;
    }
    if (event.state == MusicPlaybackState.playing &&
        pending.targetSegmentId.isNotEmpty &&
        event.segmentId == pending.targetSegmentId &&
        currentPlayTurnId != pending.sourcePlayTurnId) {
      pending.targetPlayingReached = true;
      _trySettlePendingEarlySkip();
    }
  }

  /// Emits `complete` feedback iff the leaving turn reached >= 85% duration,
  /// has not already been reported or settled, and is not a benchmark segment.
  /// Returns `true` when feedback was emitted.
  bool recordCompleteIfEligible({
    required int turnId,
    required String trackId,
    required String source,
    required int lastObservedPosMs,
    required int durationMs,
    required bool alreadySent,
    required bool isBenchmarkActive,
  }) {
    if (trackId.isEmpty ||
        durationMs <= 0 ||
        lastObservedPosMs < (durationMs * 0.85).round() ||
        alreadySent ||
        _settledFeedbackTurnIds.contains(turnId) ||
        isBenchmarkActive) {
      return false;
    }
    markTurnFeedbackSettled(turnId);
    unawaited(_recordFeedback(id: trackId, source: source, event: 'complete'));
    return true;
  }

  void _trySettlePendingEarlySkip() {
    final pending = _pendingEarlySkipFeedback;
    if (pending == null ||
        !pending.handoffConfirmed ||
        !pending.targetPlayingReached) {
      return;
    }
    _pendingEarlySkipFeedback = null;
    if (!_settledFeedbackTurnIds.contains(pending.sourcePlayTurnId)) {
      markTurnFeedbackSettled(pending.sourcePlayTurnId);
      unawaited(
        _recordFeedback(
          id: pending.trackId,
          source: pending.source,
          event: 'early_skip',
        ),
      );
    }
  }
}

class _PendingEarlySkipFeedback {
  _PendingEarlySkipFeedback({
    required this.sourcePlayTurnId,
    required this.trackId,
    required this.source,
    required this.opGen,
    required this.targetSegmentId,
  });

  final int sourcePlayTurnId;
  final String trackId;
  final String source;
  int opGen;
  String targetSegmentId;
  bool handoffConfirmed = false;
  bool targetPlayingReached = false;
}
