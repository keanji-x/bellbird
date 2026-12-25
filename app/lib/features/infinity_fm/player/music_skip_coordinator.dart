import 'dart:async';

import '../../../core/platform/tts_platform_channel.dart';
import '../studio/music_benchmark_tracker.dart';
import 'music_continuation_state.dart';
import 'music_early_skip_tracker.dart';
import 'music_endless_orchestrator.dart';
import 'music_prebuffer_state.dart';
import 'music_radio_models.dart';
import 'music_radio_playback_snapshot.dart';
import 'music_radio_policy.dart';
import 'music_rolling_state.dart';
import 'music_session_history_state.dart';

/// Coordinates `skipNext`, prebuffer handoff, and staged-replay handoff
/// transitions for [MusicRadioController] while keeping `opGen` and
/// two-phase `early_skip` settlement strictly aligned.
class MusicSkipCoordinator {
  MusicSkipCoordinator({
    required this.bridge,
    required this.prebuffer,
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
    this._onSelectNextTake,
    this._onRerollLockedLyric,
    this._isRevokedSegmentId,
  });

  final VoicePlatformBridge bridge;
  final MusicPrebufferState prebuffer;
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
  final Future<bool> Function()? _onSelectNextTake;
  final Future<void> Function()? _onRerollLockedLyric;
  final bool Function(String? segmentId)? _isRevokedSegmentId;

  bool get _allowAutoPrebuffer =>
      allowsAutoPrebufferForThermal(snap.thermalLevel);

  Future<void> handoffPrebufferedNext() async {
    if (_isDisposed()) return;
    final replay = endless.replay;
    final tune = _currentTune();
    if (!prebuffer.bufferedNext &&
        replay.ready &&
        replay.trackId != null &&
        snap.playingFavoriteId == null &&
        (!tune.rollingContinuation || !_allowAutoPrebuffer)) {
      final targetReplayId = replay.trackId;
      final gen = _currentOpGen();
      final res = await bridge.musicCrossfadeToNext(automatic: false);
      if (_isDisposed() || gen != _currentOpGen()) return;
      if (res.ok || res.code == 'ALREADY_TRANSITIONING') {
        replay.beginHandoff(targetReplayId);
        if (continuation.continuousRadioActive || snap.isPaused) {
          continuation.onSkipNext();
        }
        _onNotify();
      }
      return;
    }
    await performPrebufferHandoff(fallbackOnMissing: false);
  }

  void prepareSkipTransitionState(String? awaitingPrebufId) {
    history.recordPreviousTrack(
      snap.playingCachedId ?? (snap.segmentId.isNotEmpty ? snap.segmentId : null),
    );
    benchmark.clear();
    history.clearResumeCandidate();
    snap.playingCachedId = null;
    _onClearLoadingCachedTrack();
    continuation.onSkipNext();
    _onClearResumeAck();
    prebuffer.clearErrorRetries();
    prebuffer.cancelWait();
    if (awaitingPrebufId != null) {
      prebuffer.setAwaitingStartSegmentId(awaitingPrebufId);
    }
  }

  Future<void> performPrebufferHandoff({required bool fallbackOnMissing}) async {
    if (_isDisposed() ||
        !prebuffer.bufferedNext ||
        snap.playingFavoriteId != null) {
      return;
    }
    final targetPrebufId = prebuffer.prebufferedSegmentId;
    if (_isRevokedSegmentId?.call(targetPrebufId) ?? false) {
      prebuffer.clearAll();
      if (_allowAutoPrebuffer) {
        await _onStartNewSegment(_bumpOpGen(), continueRolling: false);
      }
      return;
    }
    final gen = fallbackOnMissing ? _bumpOpGen() : _currentOpGen();
    if (fallbackOnMissing) {
      prepareSkipTransitionState(targetPrebufId);
      unawaited(_onLoadSessionHistory(expectedGen: gen));
    }
    final res = await bridge.musicCrossfadeToNext(automatic: false);
    if (_isDisposed() || gen != _currentOpGen()) {
      return;
    }
    if (res.ok) {
      earlySkip.confirmPendingEarlySkipHandoff(opGen: gen);
    } else {
      // ALREADY_TRANSITIONING or any !res.ok: never treat as confirmed skip success.
      earlySkip.clearPendingEarlySkip(onlyForOpGen: gen);
    }
    if (prebuffer.prebufferedSegmentId != targetPrebufId) {
      return;
    }
    if (res.ok || res.code == 'ALREADY_TRANSITIONING') {
      if (!fallbackOnMissing) {
        prepareSkipTransitionState(targetPrebufId);
        final nextGen = _bumpOpGen();
        earlySkip.retargetPendingEarlySkipOpGen(
          fromOpGen: gen,
          toOpGen: nextGen,
        );
        unawaited(_onLoadSessionHistory(expectedGen: nextGen));
      }
      if (res.ok) rolling.promotePrebufferedMeta(targetPrebufId);
      prebuffer.markCrossfadeStarted();
      _onNotify();
      return;
    }
    if (!fallbackOnMissing) {
      prebuffer.setAwaitingStartSegmentId(null);
      prebuffer.syncBufferedSnapshot(bufferedNext: false, bufferedMs: 0);
      _onNotify();
      return;
    }
    prebuffer.setAwaitingStartSegmentId(null);
    await _onStartNewSegment(gen, continueRolling: false);
  }

  Future<void> skipNext() async {
    if (_isDisposed()) return;
    if (_isLockedOneShot?.call() ?? false) {
      if (_onSelectNextTake != null && await _onSelectNextTake()) return;
      if (_onRerollLockedLyric != null) {
        await _onRerollLockedLyric();
        return;
      }
    }
    final tune = _currentTune();
    final replay = endless.replay;
    final skipTurnId = endless.tracker.playTurnId;
    final skipId = snap.segmentId;
    final skipSource = replay.activeTrackSource;
    final skipPosMs = snap.positionMs;
    if (prebuffer.bufferedNext &&
        snap.playingFavoriteId == null &&
        !tune.rollingContinuation) {
      earlySkip.clearPendingSkip();
      earlySkip.armPendingEarlySkip(
        sourcePlayTurnId: skipTurnId,
        id: skipId,
        source: skipSource,
        listenedMs: skipPosMs,
        opGen: _currentOpGen() + 1,
        isBenchmarkActive: benchmark.isActiveFor(snap.segmentId),
        targetSegmentId: prebuffer.prebufferedSegmentId ?? '',
      );
      await performPrebufferHandoff(fallbackOnMissing: true);
      return;
    }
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
        (replay.loading || prebuffer.prebuffering) &&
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
    prepareSkipTransitionState(null);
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
    unawaited(_onLoadSessionHistory(expectedGen: gen));
    await _onStartNewSegment(gen, continueRolling: false);
  }
}
