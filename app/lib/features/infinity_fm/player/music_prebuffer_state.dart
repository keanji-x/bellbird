import 'dart:async';

import 'music_radio_models.dart';

/// Encapsulates Infinity FM double-buffered preloading, late-prebuffer wait
/// timers, thermal recovery suppression, and per-segment retry tracking.
class MusicPrebufferState {
  MusicPrebufferState({required this.latePrebufferTimeout});

  static const int maxPrebufferErrorRetries = 1;

  final Duration latePrebufferTimeout;

  /// Monotonic generation scoped strictly to the latest background prebuffer.
  int _prebufferGen = 0;

  bool _prebuffering = false;
  bool _bufferedNext = false;
  int _bufferedMs = 0;
  MusicGenStage _prebufferStage = MusicGenStage.none;
  int _prebufferStageCurrent = 0;
  int _prebufferStageTotal = 0;
  final Map<MusicGenStage, int> _stageHighWater = <MusicGenStage, int>{};

  /// Segment ID allocated for the latest in-flight/ready background prebuffer.
  String? _prebufferedSegmentId;

  /// Specific target segment ID that must emit `playing`/`generating` before
  /// the recovery timeout and continuation dedupe state may be cleared.
  String? _awaitingStartSegmentId;

  /// Segment ID for which an automatic `musicCrossfadeToNext()` is already in
  /// flight / awaiting native start confirmation, preventing duplicate triggers.
  String? _continuingForSegmentId;

  /// True when the active segment reached `idle` while a background prebuffer
  /// was still in flight or while awaiting `playing`/`generating` after
  /// `musicCrossfadeToNext()` returned `ok: true`.
  bool _waitingForLatePrebuffer = false;

  /// True when waiting for thermal recovery from `critical` (R2 P1-4):
  /// suppresses the 45 s stall timer so sustained critical never spawns new generations.
  bool _waitingThermalRecovery = false;

  final Set<String> _prebufferedForSegments = <String>{};
  int? _prebufferedForTurnId;
  final Map<String, int> _prebufferErrorRetries = <String, int>{};
  Timer? _latePrebufferTimer;
  bool _disposed = false;

  int get prebufferGen => _prebufferGen;
  bool get prebuffering => _prebuffering;
  bool get bufferedNext => _bufferedNext;
  int get bufferedMs => _bufferedMs;
  MusicGenStage get prebufferStage => _prebufferStage;
  int get prebufferStageCurrent => _prebufferStageCurrent;
  int get prebufferStageTotal => _prebufferStageTotal;
  String? get prebufferedSegmentId => _prebufferedSegmentId;
  String? get awaitingStartSegmentId => _awaitingStartSegmentId;
  String? get continuingForSegmentId => _continuingForSegmentId;
  bool get waitingForLatePrebuffer => _waitingForLatePrebuffer;
  bool get waitingThermalRecovery => _waitingThermalRecovery;
  bool get hasLatePrebufferTimer => _latePrebufferTimer != null;

  bool hasPrebufferedFor(String segmentId) =>
      _prebufferedForSegments.contains(segmentId);

  int errorRetryCountFor(String segmentId) =>
      _prebufferErrorRetries[segmentId] ?? 0;

  void setAwaitingStartSegmentId(String? segmentId) {
    _awaitingStartSegmentId = segmentId;
  }

  void setContinuingForSegmentId(String? segmentId) {
    _continuingForSegmentId = segmentId;
  }

  void clearThermalRecovery() {
    _waitingThermalRecovery = false;
  }

  void clearErrorRetries() {
    _prebufferErrorRetries.clear();
  }

  void resetPrebufferProgress() {
    _prebufferStage = MusicGenStage.none;
    _prebufferStageCurrent = 0;
    _prebufferStageTotal = 0;
    _stageHighWater.clear();
  }

  /// Records a prebuffer progress heartbeat using an independent high-water mark
  /// per non-idle stage so interleaved multi-window `renderingFlow` and
  /// `decodingAudio` updates both refresh the stall watchdog without masking
  /// each other. Duplicates, regressions, and total-only jitter return `false`.
  bool recordPrebufferProgress({
    required MusicGenStage stage,
    required int current,
    required int total,
  }) {
    if (stage == MusicGenStage.none) {
      return false;
    }
    final prevHigh = _stageHighWater[stage];
    if (prevHigh != null && current <= prevHigh) {
      return false;
    }
    _stageHighWater[stage] = current;
    _prebufferStage = stage;
    _prebufferStageCurrent = current;
    _prebufferStageTotal = total;
    return true;
  }

  void syncBufferedSnapshot({
    required bool bufferedNext,
    required int bufferedMs,
  }) {
    _bufferedNext = bufferedNext;
    _bufferedMs = bufferedMs;
    if (bufferedNext) {
      _prebuffering = false;
      resetPrebufferProgress();
    }
  }

  /// Restores prebuffer identity, ready/in-flight state, and progress when
  /// rebinding a rebuilt controller to a live `MusicSessionHost`.
  void restoreFromSnapshot({
    required String segmentId,
    required bool bufferedNext,
    required int bufferedMs,
    required MusicGenStage stage,
    required int current,
    required int total,
    String? forSegmentId,
  }) {
    final trimmed = segmentId.trim();
    if (trimmed.isNotEmpty) {
      _prebufferedSegmentId = trimmed;
    }
    if (forSegmentId != null && forSegmentId.isNotEmpty) {
      _prebufferedForSegments.add(forSegmentId);
    }
    _bufferedNext = bufferedNext;
    _bufferedMs = bufferedMs;
    if (bufferedNext) {
      _prebuffering = false;
      resetPrebufferProgress();
    } else if (trimmed.isNotEmpty) {
      _prebuffering = true;
      recordPrebufferProgress(
        stage: stage,
        current: current,
        total: total,
      );
    }
  }

  /// Records a ready prebuffer snapshot while paused during late-prebuffer wait.
  void absorbBufferedNext(int bufferedMs) {
    _bufferedNext = true;
    _bufferedMs = bufferedMs;
    _prebuffering = false;
    resetPrebufferProgress();
  }

  /// Begins tracking a new background prebuffer and returns its generation ID.
  int beginPrebuffer({
    required String forSegmentId,
    required String nextSegmentId,
    int? playTurnId,
  }) {
    _prebufferedForSegments.add(forSegmentId);
    if (playTurnId != null) {
      _prebufferedForTurnId = playTurnId;
    }
    _prebuffering = true;
    _prebufferedSegmentId = nextSegmentId;
    resetPrebufferProgress();
    return ++_prebufferGen;
  }

  /// Resets segment-scoped prebuffer tracking when playback advances to a new segment.
  /// Also removes [incomingSegmentId] from `_prebufferedForSegments` so replaying
  /// the same cached/favorite track later in the session triggers a fresh prebuffer.
  void onSegmentChanged(String incomingSegmentId) {
    if (incomingSegmentId == _prebufferedSegmentId) {
      _prebufferedSegmentId = null;
    }
    _prebufferedForSegments.remove(incomingSegmentId);
    _prebufferErrorRetries.clear();
    _prebuffering = false;
    resetPrebufferProgress();
  }

  /// Clears per-segment suppression when explicitly starting a local replay instance.
  void allowPrebufferForSegment(String segmentId) {
    _prebufferedForSegments.remove(segmentId);
  }

  /// True when an automatic crossfade continuation is already waiting for [segmentId].
  bool isContinuingFor(String segmentId) =>
      _continuingForSegmentId == segmentId && _waitingForLatePrebuffer;

  /// True when the active playing segment is eligible to launch an automatic
  /// background prebuffer at the given [triggerRatio].
  bool shouldAutoPrebuffer({
    required String segmentId,
    required int positionMs,
    required int durationMs,
    required double triggerRatio,
    int? playTurnId,
  }) =>
      !_bufferedNext &&
      !_prebuffering &&
      durationMs > 0 &&
      segmentId.isNotEmpty &&
      positionMs >= (durationMs * triggerRatio).round() &&
      (playTurnId != null
          ? _prebufferedForTurnId != playTurnId
          : !_prebufferedForSegments.contains(segmentId));

  /// Marks an in-flight prebuffer request as failed (without advancing gen).
  void failInFlightPrebuffer() {
    _prebuffering = false;
    _prebufferedSegmentId = null;
    resetPrebufferProgress();
  }

  /// Marks that `musicCrossfadeToNext()` returned `ok: true` while intentionally
  /// keeping `_prebufferedSegmentId` and wait tracking alive until target B starts.
  void markCrossfadeStarted() {
    _bufferedNext = false;
    _bufferedMs = 0;
    _prebuffering = false;
    resetPrebufferProgress();
    _prebufferGen++;
  }

  /// Processes a native `prebufferCancelled` notification and returns whether
  /// it matched the pending prebuffer along with the incremented retry count.
  ({bool matchesPending, int retryCount}) handlePrebufferCancelled({
    required String cancelledSegmentId,
    required String currentSegmentId,
    required String? reason,
  }) {
    final matchesPending =
        cancelledSegmentId.isEmpty ||
        cancelledSegmentId == _prebufferedSegmentId;
    var retryCount = 0;
    if (matchesPending) {
      _prebuffering = false;
      _bufferedNext = false;
      _bufferedMs = 0;
      _prebufferGen++;
      _prebufferedSegmentId = null;
      resetPrebufferProgress();
      if (currentSegmentId.isNotEmpty) {
        if (reason == 'error') {
          // R3 P2-2: Allow at most maxPrebufferErrorRetries automatic retry per segment.
          retryCount = (_prebufferErrorRetries[currentSegmentId] ?? 0) + 1;
          _prebufferErrorRetries[currentSegmentId] = retryCount;
          if (retryCount <= maxPrebufferErrorRetries) {
            _prebufferedForSegments.remove(currentSegmentId);
            _prebufferedForTurnId = null;
          }
        } else {
          _prebufferedForSegments.remove(currentSegmentId);
          _prebufferedForTurnId = null;
        }
      }
    }
    return (matchesPending: matchesPending, retryCount: retryCount);
  }

  /// True while awaiting a specific continuation target segment (B) and an
  /// incoming event belongs to a different segment (e.g., ended segment A).
  bool shouldDropStaleSegmentEvent({
    required String incomingSegmentId,
    required bool isActiveOrIdle,
  }) {
    final awaitingId = _awaitingStartSegmentId;
    return awaitingId != null &&
        _continuingForSegmentId != null &&
        _waitingForLatePrebuffer &&
        incomingSegmentId != awaitingId &&
        isActiveOrIdle;
  }

  /// Enters late-prebuffer wait mode. Under critical thermal throttling
  /// (`allowAutoPrebuffer == false`), suppresses the 45 s stall timer and
  /// clears `_awaitingStartSegmentId` (R2 P1-4 / R4 P2-2).
  void enterLateWait({
    required bool allowAutoPrebuffer,
    required void Function() onTimeout,
  }) {
    _waitingForLatePrebuffer = true;
    if (!allowAutoPrebuffer) {
      enterThermalRecoveryWait(clearAwaitingStart: true);
      return;
    }
    _waitingThermalRecovery = false;
    if (_latePrebufferTimer != null) return;
    armTimer(onTimeout);
  }

  /// Suppresses the late-prebuffer timeout during sustained `critical` thermal
  /// throttling (R2 P1-4 / R4 P2-2).
  void enterThermalRecoveryWait({required bool clearAwaitingStart}) {
    if (clearAwaitingStart) {
      _awaitingStartSegmentId = null;
    }
    _waitingThermalRecovery = true;
    cancelTimer();
  }

  /// (Re-)arms the bounded late-prebuffer recovery timer.
  void armTimer(void Function() onTimeout) {
    _latePrebufferTimer?.cancel();
    _latePrebufferTimer = Timer(latePrebufferTimeout, () {
      if (_disposed) return;
      _latePrebufferTimer = null;
      onTimeout();
    });
  }

  void cancelTimer() {
    _latePrebufferTimer?.cancel();
    _latePrebufferTimer = null;
  }

  void cancelWait() {
    _waitingForLatePrebuffer = false;
    _waitingThermalRecovery = false;
    _continuingForSegmentId = null;
    _awaitingStartSegmentId = null;
    _stageHighWater.clear();
    cancelTimer();
  }

  void clearAll() {
    cancelWait();
    _prebufferGen++;
    _bufferedNext = false;
    _bufferedMs = 0;
    _prebuffering = false;
    _prebufferedSegmentId = null;
    resetPrebufferProgress();
    _prebufferedForSegments.clear();
    _prebufferedForTurnId = null;
    _prebufferErrorRetries.clear();
  }

  void dispose() {
    _disposed = true;
    cancelTimer();
  }
}
