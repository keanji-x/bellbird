import 'dart:async';

import '../../../core/platform/tts_platform_channel.dart';
import '../studio/music_benchmark_tracker.dart';
import 'music_async_queue_driver.dart';
import 'music_continuation_state.dart';
import 'music_early_skip_tracker.dart';
import 'music_endless_orchestrator.dart';
import 'music_radio_models.dart';
import 'music_radio_playback_snapshot.dart';
import 'music_radio_policy.dart';
import 'music_rolling_state.dart';
import 'music_session_history_state.dart';

/// Coordinates explicit user `skipNext` transitions against the staged disk
/// replay slot and pure async disk-queue producer.
class MusicSkipCoordinator {
  MusicSkipCoordinator({
    required this.bridge,
    required this.asyncQueue,
    required this.continuation,
    required this.history,
    required this.benchmark,
    required this.rolling,
    required this.snap,
    required this.endless,
    required this.earlySkip,
    required this._currentOpGen,
    required this._bumpOpGen,
    required this._isDisposed,
    required this._currentTune,
    required this._onNotify,
    required this._onClearResumeAck,
    required this._onClearLoadingCachedTrack,
    required this._onLoadSessionHistory,
    required this._onStartNewSegment,
    required this._onStopInternal,
    this._isLockedOneShot,
    this._onRerollLockedLyric,
  });

  final VoicePlatformBridge bridge;
  final MusicAsyncQueueDriver asyncQueue;
  final MusicContinuationState continuation;
  final MusicSessionHistoryState history;
  final MusicBenchmarkTracker benchmark;
  final MusicRollingState rolling;
  final MusicRadioPlaybackSnapshot snap;
  final MusicEndlessOrchestrator endless;
  final MusicEarlySkipTracker earlySkip;

  final int Function() _currentOpGen;
  final int Function() _bumpOpGen;
  final bool Function() _isDisposed;
  final MusicTuneConfig Function() _currentTune;
  final void Function() _onNotify;
  final void Function() _onClearResumeAck;
  final void Function() _onClearLoadingCachedTrack;
  final Future<void> Function({int? expectedGen}) _onLoadSessionHistory;
  final Future<void> Function(int gen, {bool continueRolling})
  _onStartNewSegment;
  final Future<void> Function(int gen, {required bool clearError})
  _onStopInternal;
  final bool Function()? _isLockedOneShot;
  final Future<void> Function()? _onRerollLockedLyric;

  bool get _allowAutoPrebuffer =>
      allowsAutoPrebufferForThermal(snap.thermalLevel);

  /// Compatibility delegate: with pure async disk queue, handing off the
  /// ready next track is identical to an explicit skip.
  Future<void> handoffPrebufferedNext() => skipNext();

  void prepareSkipTransitionState() {
    history.recordPreviousTrack(
      snap.playingCachedId ?? (snap.segmentId.isNotEmpty ? snap.segmentId : null),
    );
    benchmark.clear();
    history.clearResumeCandidate();
    snap.playingCachedId = null;
    _onClearLoadingCachedTrack();
    continuation.onSkipNext();
    _onClearResumeAck();
  }

  Future<void> skipNext() async {
    if (_isDisposed()) return;
    if ((_isLockedOneShot?.call() ?? false) && _onRerollLockedLyric != null) {
      await _onRerollLockedLyric();
      return;
    }
    final tune = _currentTune();
    final replay = endless.replay;
    final skipTurnId = endless.tracker.playTurnId;
    final skipId = snap.segmentId;
    final skipSource = replay.activeTrackSource;
    final skipPosMs = snap.positionMs;

    if (replay.ready &&
        replay.trackId != null &&
        snap.playingFavoriteId == null &&
        (!tune.rollingContinuation || !_allowAutoPrebuffer)) {
      earlySkip.clearPendingSkip();
      final targetReplayId = replay.trackId!;
      final gen = _currentOpGen();
      earlySkip.armPendingEarlySkip(
        sourcePlayTurnId: skipTurnId,
        id: skipId,
        source: skipSource,
        listenedMs: skipPosMs,
        opGen: gen,
        isBenchmarkActive: benchmark.isActiveFor(snap.segmentId),
        targetSegmentId: targetReplayId,
      );
      final res = await bridge.musicCrossfadeToNext(automatic: false);
      if (_isDisposed() || gen != _currentOpGen()) return;
      if (res.ok) {
        earlySkip.confirmPendingEarlySkipHandoff(
          sourcePlayTurnId: skipTurnId,
          opGen: gen,
        );
        replay.beginHandoff(targetReplayId);
        if (continuation.continuousRadioActive || snap.isPaused) {
          continuation.onSkipNext();
        }
        _onNotify();
        return;
      }
      earlySkip.clearPendingEarlySkip(onlyForTurnId: skipTurnId);
      if (res.code == 'ALREADY_TRANSITIONING') {
        replay.beginHandoff(targetReplayId);
        if (continuation.continuousRadioActive || snap.isPaused) {
          continuation.onSkipNext();
        }
        _onNotify();
      }
      return;
    }

    if (!_allowAutoPrebuffer && snap.playingFavoriteId == null) {
      earlySkip.clearPendingSkip();
      final localSlot = endless.pickInstantLocalSlot();
      if (localSlot != null && localSlot.track != null) {
        earlySkip.armPendingEarlySkip(
          sourcePlayTurnId: skipTurnId,
          id: skipId,
          source: skipSource,
          listenedMs: skipPosMs,
          opGen: _currentOpGen() + 1,
          isBenchmarkActive: benchmark.isActiveFor(snap.segmentId),
          targetSegmentId: localSlot.track!.id,
        );
        final started = await endless.startLocalRadioSlot(
          localSlot.track!,
          resumeRadioAfter: true,
          expectedGen: _currentOpGen(),
        );
        if (started) {
          earlySkip.confirmPendingEarlySkipHandoff(
            sourcePlayTurnId: skipTurnId,
          );
        } else {
          earlySkip.clearPendingEarlySkip(onlyForTurnId: skipTurnId);
        }
      } else {
        await _onStopInternal(_bumpOpGen(), clearError: true);
        _onNotify();
      }
      return;
    }

    if (snap.playingFavoriteId == null &&
        replay.loading &&
        (!tune.rollingContinuation || !_allowAutoPrebuffer)) {
      earlySkip.setPendingSkip(
        opGen: _currentOpGen(),
        turnId: skipTurnId,
        trackId: skipId,
        source: skipSource,
        listenedMs: skipPosMs,
      );
      return;
    }

    earlySkip.clearPendingSkip();
    prepareSkipTransitionState();
    final gen = _bumpOpGen();
    earlySkip.armPendingEarlySkip(
      sourcePlayTurnId: skipTurnId,
      id: skipId,
      source: skipSource,
      listenedMs: skipPosMs,
      opGen: gen,
      isBenchmarkActive: benchmark.isActiveFor(snap.segmentId),
    );
    rolling.resetSession(enabled: tune.rollingContinuation);
    unawaited(asyncQueue.cancel(reason: 'manual_skip'));
    unawaited(_onLoadSessionHistory(expectedGen: gen));
    await _onStartNewSegment(gen, continueRolling: false);
  }
}
