/// Pure-Dart endless radio continuation, promoted-buffering, and segment-count
/// reconciliation state machine extracted from [MusicRadioController].
///
/// Intentionally free of Flutter/Widget imports so every invariant can be
/// verified directly in pure Dart unit tests.
library;

import '../../../core/platform/models/music_playback_state.dart';
import 'music_radio_policy.dart';

/// Tracks continuation flags and deduplicated segment counts across native
/// playback snapshots, pause/resume transitions, and thermal recovery waits.
class MusicContinuationState {
  /// True while endless radio playback should continue across segment boundaries.
  bool _continuousRadioActive = false;

  /// True when paused specifically while waiting for a late prebuffer (R2 P1-2)
  /// or an eagerly promoted foreground StartGate wait.
  bool _bufferingPaused = false;

  /// True while the foreground segment entered `generating` via seamless
  /// continuation promotion (rather than cold-start `_startNewSegment`), so
  /// tapping the primary button pauses the buffering wait instead of killing
  /// both the promoted segment and the next background prebuffer.
  bool _isPromotedBuffering = false;

  bool _npuReleased = false;
  bool _explicitlyStopped = false;
  int _segmentsPlayed = 0;
  String _lastCountedSegmentId = '';

  bool get continuousRadioActive => _continuousRadioActive;
  bool get bufferingPaused => _bufferingPaused;
  bool get isPromotedBuffering => _isPromotedBuffering;
  bool get npuReleased => _npuReleased;
  bool get explicitlyStopped => _explicitlyStopped;
  int get segmentsPlayed => _segmentsPlayed;
  String get lastCountedSegmentId => _lastCountedSegmentId;

  /// Records a segment play at most once per unique non-empty [segmentId].
  bool recordSegmentPlayed(String segmentId) {
    if (segmentId.isEmpty || segmentId == _lastCountedSegmentId) {
      return false;
    }
    _segmentsPlayed++;
    _lastCountedSegmentId = segmentId;
    return true;
  }

  /// Reconciles continuation flags against an incoming native playback event.
  void reconcileEvent({
    required MusicPlaybackState state,
    required String incomingSegmentId,
    required bool segmentChanged,
    required bool eventBufferingPaused,
    bool eventPromotedBuffering = false,
    required bool eventNpuReleased,
    required bool isPlayingFavorite,
  }) {
    if (!isPlayingFavorite &&
        state == MusicPlaybackState.playing &&
        incomingSegmentId.isNotEmpty) {
      recordSegmentPlayed(incomingSegmentId);
    }

    if (state == MusicPlaybackState.generating) {
      if ((segmentChanged || eventPromotedBuffering) &&
          !isPlayingFavorite &&
          _continuousRadioActive) {
        _isPromotedBuffering = true;
      }
    } else if (state == MusicPlaybackState.paused && eventBufferingPaused) {
      // Preserve _isPromotedBuffering across pauses during StartGate wait.
    } else {
      _isPromotedBuffering = false;
    }

    _bufferingPaused =
        eventBufferingPaused &&
        state != MusicPlaybackState.error &&
        state != MusicPlaybackState.idle;
    _npuReleased = eventNpuReleased;

    if (state == MusicPlaybackState.error) {
      _npuReleased = false;
      _continuousRadioActive = false;
    }
  }

  /// Evaluates an event arriving while [bufferingPaused] is active.
  ///
  /// Returns `true` when the event is absorbed in paused buffering state
  /// (including expected critical thermal recovery `idle` receipts), or
  /// `false` when an error or non-thermal `idle` terminates the paused wait
  /// and clears [bufferingPaused].
  bool reconcileBufferingPausedEvent({
    required MusicPlaybackState state,
    required String? error,
    required String incomingSegmentId,
    required String currentSegmentId,
    required bool eventNpuReleased,
    required bool waitingThermalRecovery,
    required bool prebuffering,
    required bool bufferedNext,
  }) {
    final isExpectedThermalIdle =
        state == MusicPlaybackState.idle &&
        error == null &&
        waitingThermalRecovery &&
        !prebuffering &&
        !bufferedNext;
    final isExpectedQueuedIdle =
        state == MusicPlaybackState.idle &&
        error == null &&
        (prebuffering || bufferedNext);
    if (state == MusicPlaybackState.error ||
        (state == MusicPlaybackState.idle &&
            !isExpectedThermalIdle &&
            !isExpectedQueuedIdle)) {
      _bufferingPaused = false;
      return false;
    }
    if (isExpectedThermalIdle) {
      onCriticalThermalIdle();
    }
    if (incomingSegmentId.isEmpty || incomingSegmentId == currentSegmentId) {
      _npuReleased = eventNpuReleased;
    }
    return true;
  }

  /// Whether resuming from a [bufferingPaused] wait should start a fresh
  /// segment instead of waiting for a cancelled/absent thermal prebuffer.
  bool shouldStartFreshOnBufferingResume({
    required bool waitingThermalRecovery,
    required bool bufferedNext,
    required bool prebuffering,
    required bool allowAutoPrebuffer,
    required bool isPlayingFavorite,
  }) =>
      waitingThermalRecovery &&
      !bufferedNext &&
      !prebuffering &&
      allowAutoPrebuffer &&
      !isPlayingFavorite;

  /// Whether early NPU->GPU overlap prebuffering may be triggered right now.
  bool canTriggerEarlyPrebuffer({
    required bool allowAutoPrebuffer,
    required bool isPlayingFavorite,
    required String segmentId,
    required String currentSegmentId,
    required bool npuReleased,
    required String thermalLevel,
    required MusicPlaybackState state,
    required bool bufferedNext,
    required bool prebuffering,
    required bool hasPrebufferedForSegment,
  }) {
    if (!allowAutoPrebuffer ||
        isPlayingFavorite ||
        !_continuousRadioActive ||
        _bufferingPaused ||
        segmentId.isEmpty ||
        segmentId != currentSegmentId) {
      return false;
    }
    return shouldTriggerEarlyPrebuffer(
          npuReleased: npuReleased,
          thermalLevel: thermalLevel,
          state: state,
        ) &&
        !bufferedNext &&
        !prebuffering &&
        !hasPrebufferedForSegment;
  }

  void onBeginContinuousPlay() {
    _explicitlyStopped = false;
    _bufferingPaused = false;
    _continuousRadioActive = true;
  }

  /// Restores continuous radio state when a recreated controller rebinds to an
  /// active (playing/paused/generating) process-level session host.
  void onRestoreContinuousSession(
    String segmentId, {
    bool promotedBuffering = false,
  }) {
    _explicitlyStopped = false;
    _continuousRadioActive = true;
    if (promotedBuffering) {
      _isPromotedBuffering = true;
    }
    if (segmentId.isNotEmpty) {
      recordSegmentPlayed(segmentId);
    }
  }

  void onPauseActivePlayback() {
    _bufferingPaused = false;
    _continuousRadioActive = false;
  }

  void onStartNewSegment() {
    _bufferingPaused = false;
    _explicitlyStopped = false;
    _isPromotedBuffering = false;
    _npuReleased = false;
  }

  void onStartSegmentFailed() {
    _continuousRadioActive = false;
  }

  void onPauseBufferingWait() {
    _bufferingPaused = true;
    _continuousRadioActive = false;
  }

  void onResumeBufferingWait() {
    _bufferingPaused = false;
    _continuousRadioActive = true;
  }

  void onResumeActivePlayback({
    required bool isPlayingFavorite,
    bool? authoritativeContinuousRadio,
  }) {
    _explicitlyStopped = false;
    if (isPlayingFavorite) {
      _continuousRadioActive = false;
    } else if (authoritativeContinuousRadio != null) {
      _continuousRadioActive = authoritativeContinuousRadio;
    } else {
      _continuousRadioActive = true;
    }
  }

  void onStop() {
    _explicitlyStopped = true;
    _continuousRadioActive = false;
    onReset();
  }

  void onReset() {
    _bufferingPaused = false;
    _isPromotedBuffering = false;
    _npuReleased = false;
  }

  void onFavoriteStart() {
    _continuousRadioActive = false;
    _bufferingPaused = false;
    _explicitlyStopped = false;
    _isPromotedBuffering = false;
    _npuReleased = false;
  }

  void onCriticalThermalIdle() {
    _bufferingPaused = true;
  }

  void onApplyTune({required bool wasActive}) {
    _bufferingPaused = false;
    _npuReleased = false;
    if (wasActive) {
      _continuousRadioActive = true;
    }
  }

  void onSkipNext() {
    _continuousRadioActive = true;
    _bufferingPaused = false;
  }

  void onRemotePause({required bool bufferingPaused}) {
    _bufferingPaused = bufferingPaused;
    _continuousRadioActive = false;
  }

  void onRemotePlay({
    required bool bufferingPaused,
    required MusicPlaybackState state,
    required bool isPlayingFavorite,
    bool? authoritativeContinuousRadio,
  }) {
    _bufferingPaused = bufferingPaused;
    if (state != MusicPlaybackState.idle) {
      _explicitlyStopped = false;
    }
    if (isPlayingFavorite) {
      _continuousRadioActive = false;
    } else if (authoritativeContinuousRadio != null) {
      _continuousRadioActive = authoritativeContinuousRadio;
    } else {
      _continuousRadioActive = true;
    }
  }

  void clearBufferingPaused() {
    _bufferingPaused = false;
  }

  void clearExplicitlyStopped() {
    _explicitlyStopped = false;
  }

  void clearNpuReleased() {
    _npuReleased = false;
  }

  void disableContinuousRadio() {
    _continuousRadioActive = false;
  }
}
