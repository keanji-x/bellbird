import 'dart:async';

import '../../../core/platform/tts_platform_channel.dart';
import '../studio/lyrics_notebook.dart';
import 'music_continuation_state.dart';
import 'music_event_decisions.dart';
import 'music_prebuffer_state.dart';
import 'music_radio_models.dart';
import 'music_radio_playback_snapshot.dart';
import 'music_radio_policy.dart';
import 'music_rolling_state.dart';

/// Orchestrates Infinity FM background prebuffer triggering, late-prebuffer
/// wait timeouts, thermal deferral, error retries, and automatic crossfades.
class MusicRadioPrebufferDriver {
  MusicRadioPrebufferDriver({
    required this.bridge,
    required this.prebuffer,
    required this.continuation,
    required this.rolling,
    required this.snap,
    required this._onNotify,
    required this._onStartNewSegment,
    required this._currentOpGen,
    required this._bumpOpGen,
    required this._isDisposed,
    required this._currentTune,
    required this._buildMeta,
    required this._currentPlayTurnId,
    required this._onReleaseScheduleTurn,
    required this._onScheduleNextForTurn,
    required this._hasStagedReplay,
    required this._onIdleReplayHandoff,
    required this._onCriticalLocalFallback,
    required this._onRefillReplayIfCritical,
    this._compilePrebufferPlan,
    this._isRevokedSegmentId,
  });

  final VoicePlatformBridge bridge;
  final MusicPrebufferState prebuffer;
  final MusicContinuationState continuation;
  final MusicRollingState rolling;
  final MusicRadioPlaybackSnapshot snap;
  final void Function() _onNotify;
  final Future<void> Function(int gen, {bool continueRolling}) _onStartNewSegment;
  final int Function() _currentOpGen;
  final int Function() _bumpOpGen;
  final bool Function() _isDisposed;
  final MusicTuneConfig Function() _currentTune;
  final SegmentMetaSnapshot Function({
    required String segmentId,
    required String? rollingSessionId,
  })
  _buildMeta;
  final int Function() _currentPlayTurnId;
  final void Function() _onReleaseScheduleTurn;
  final bool Function(String forSegmentId, {String eventPrebufferSegmentId})
  _onScheduleNextForTurn;
  final bool Function() _hasStagedReplay;
  final void Function() _onIdleReplayHandoff;
  final bool Function() _onCriticalLocalFallback;
  final void Function() _onRefillReplayIfCritical;
  final MusicTrackPlan Function({
    required String segmentId,
    required int seed,
    required String? rollingSessionId,
    required bool continueRolling,
  })?
  _compilePrebufferPlan;
  final bool Function(String? segmentId)? _isRevokedSegmentId;

  bool get allowAutoPrebuffer =>
      allowsAutoPrebufferForThermal(snap.thermalLevel);

  double get prebufferTriggerRatio =>
      prebufferTriggerRatioForThermal(snap.thermalLevel);

  void handlePostApplyContinuation(
    MusicPlaybackEvent event, {
    required bool segmentChanged,
    required bool wasThermalWaiting,
    required bool isBenchmarkSegment,
  }) {
    final tune = _currentTune();
    final action = decidePostApplyContinuation(
      isBenchmarkSegment: isBenchmarkSegment,
      allowAutoPrebuffer: allowAutoPrebuffer,
      waitingForLatePrebuffer: prebuffer.waitingForLatePrebuffer,
      wasThermalWaiting: wasThermalWaiting,
      continuousRadioActive: continuation.continuousRadioActive,
      isPlayingFavorite: snap.playingFavoriteId != null,
      bufferedNext: prebuffer.bufferedNext,
      hasStagedReplay: _hasStagedReplay(),
      prebuffering: prebuffer.prebuffering,
      isContinuingForCurrent: prebuffer.isContinuingFor(snap.segmentId),
      state: snap.state,
      currentSegmentId: snap.segmentId,
      bufferingPaused: continuation.bufferingPaused,
    );
    switch (action) {
      case PostApplyContinuationAction.ignore:
        return;
      case PostApplyContinuationAction.notifyOnly:
        if (!isBenchmarkSegment &&
            !allowAutoPrebuffer &&
            snap.playingFavoriteId == null &&
            continuation.continuousRadioActive &&
            !continuation.bufferingPaused &&
            snap.isPlaying) {
          _onRefillReplayIfCritical();
        }
        _onNotify();
        return;
      case PostApplyContinuationAction.enterThermalRecovery:
        prebuffer.enterThermalRecoveryWait(clearAwaitingStart: false);
      case PostApplyContinuationAction.thermalRecoverCrossfade:
        prebuffer.clearThermalRecovery();
        prebuffer.setContinuingForSegmentId(snap.segmentId);
        armTimer();
        unawaited(crossfadeOrRestart(_currentOpGen()));
      case PostApplyContinuationAction.thermalRecoverPrebuffer:
        prebuffer.clearThermalRecovery();
        armTimer();
        triggerPrebuffer(snap.segmentId);
      case PostApplyContinuationAction.thermalRecoverArmTimer:
        prebuffer.clearThermalRecovery();
        armTimer();
      case PostApplyContinuationAction.idleCrossfade:
        prebuffer.setContinuingForSegmentId(snap.segmentId);
        enterLateWait();
        unawaited(crossfadeOrRestart(_currentOpGen()));
      case PostApplyContinuationAction.idleReplayHandoff:
        _onIdleReplayHandoff();
      case PostApplyContinuationAction.idleCriticalLocalFallback:
        if (!_onCriticalLocalFallback()) {
          enterLateWait();
        }
      case PostApplyContinuationAction.idleWait:
        enterLateWait();
      case PostApplyContinuationAction.idleStartNew:
        prebuffer.cancelWait();
        unawaited(
          _onStartNewSegment(
            _bumpOpGen(),
            continueRolling: tune.rollingContinuation,
          ),
        );
      case PostApplyContinuationAction.lateWaitCrossfade:
        prebuffer.setContinuingForSegmentId(snap.segmentId);
        unawaited(crossfadeOrRestart(_currentOpGen()));
      case PostApplyContinuationAction.checkAutoPrebuffer:
        if (event.segmentId.isNotEmpty && event.segmentId == snap.segmentId) {
          final triggeredEarly = maybeTriggerEarly(
            event.segmentId,
            npuReleased: event.npuReleased,
          );
          if (!triggeredEarly &&
              !segmentChanged &&
              snap.isPlaying &&
              prebuffer.shouldAutoPrebuffer(
                segmentId: event.segmentId,
                positionMs: snap.positionMs,
                durationMs: snap.durationMs,
                triggerRatio: prebufferTriggerRatio,
                playTurnId: _currentPlayTurnId(),
              )) {
            _onScheduleNextForTurn(
              event.segmentId,
              eventPrebufferSegmentId: event.prebufferSegmentId,
            );
          }
        }
    }
    if (!allowAutoPrebuffer &&
        snap.playingFavoriteId == null &&
        continuation.continuousRadioActive &&
        !continuation.bufferingPaused &&
        snap.isPlaying) {
      _onRefillReplayIfCritical();
    }
    _onNotify();
  }

  bool matchesPendingHeartbeat(MusicPlaybackEvent event) {
    final expected = prebuffer.prebufferedSegmentId;
    final incoming = event.prebufferSegmentId;
    return !(expected != null &&
        expected.isNotEmpty &&
        incoming.isNotEmpty &&
        incoming != expected);
  }

  void enterLateWait() => prebuffer.enterLateWait(
    allowAutoPrebuffer: allowAutoPrebuffer,
    onTimeout: _onLateTimeout(_currentOpGen()),
  );

  void armTimer() => prebuffer.armTimer(_onLateTimeout(_currentOpGen()));

  void Function() _onLateTimeout(int gen) => () {
    if (_isDisposed() ||
        gen != _currentOpGen() ||
        !prebuffer.waitingForLatePrebuffer ||
        !allowAutoPrebuffer ||
        prebuffer.waitingThermalRecovery ||
        continuation.bufferingPaused) {
      return;
    }
    prebuffer.cancelWait();
    if (continuation.continuousRadioActive && snap.playingFavoriteId == null) {
      unawaited(_onStartNewSegment(_bumpOpGen()));
    }
  };

  void clearHandoffPending() {
    prebuffer.setAwaitingStartSegmentId(null);
    prebuffer.setContinuingForSegmentId(null);
    prebuffer.cancelTimer();
    _onNotify();
  }

  void handleCancelled(MusicPlaybackEvent event) {
    snap.thermalLevel = event.thermalLevel;
    final outcome = prebuffer.handlePrebufferCancelled(
      cancelledSegmentId: event.prebufferSegmentId,
      currentSegmentId: snap.segmentId,
      reason: event.reason,
    );
    if (outcome.matchesPending &&
        (event.reason != 'error' ||
            outcome.retryCount <= MusicPrebufferState.maxPrebufferErrorRetries)) {
      _onReleaseScheduleTurn();
    }
    switch (decidePrebufferCancelAction(
      allowAutoPrebuffer: allowAutoPrebuffer,
      waitingForLatePrebuffer: prebuffer.waitingForLatePrebuffer,
      reason: event.reason,
      matchesPending: outcome.matchesPending,
      continuousRadioActive: continuation.continuousRadioActive,
      bufferingPaused: continuation.bufferingPaused,
      isPlayingFavorite: snap.playingFavoriteId != null,
      state: snap.state,
      retryCount: outcome.retryCount,
      maxRetries: MusicPrebufferState.maxPrebufferErrorRetries,
      currentSegmentId: snap.segmentId,
    )) {
      case PrebufferCancelAction.enterThermalRecovery:
        prebuffer.enterThermalRecoveryWait(clearAwaitingStart: true);
      case PrebufferCancelAction.deferThermalWait:
        prebuffer.setAwaitingStartSegmentId(null);
        enterLateWait();
      case PrebufferCancelAction.retryPrebuffer:
        enterLateWait();
        armTimer();
        triggerPrebuffer(snap.segmentId);
      case PrebufferCancelAction.restartSegment:
        prebuffer.cancelWait();
        unawaited(_onStartNewSegment(_bumpOpGen()));
      case PrebufferCancelAction.none:
        break;
    }
    _onNotify();
  }

  bool maybeTriggerEarly(String segmentId, {required bool npuReleased}) {
    if (!continuation.canTriggerEarlyPrebuffer(
      allowAutoPrebuffer: allowAutoPrebuffer,
      isPlayingFavorite: snap.playingFavoriteId != null,
      segmentId: segmentId,
      currentSegmentId: snap.segmentId,
      npuReleased: npuReleased,
      thermalLevel: snap.thermalLevel,
      state: snap.state,
      bufferedNext: prebuffer.bufferedNext,
      prebuffering: prebuffer.prebuffering,
      hasPrebufferedForSegment: prebuffer.hasPrebufferedFor(segmentId),
    )) {
      return false;
    }
    return _onScheduleNextForTurn(segmentId, eventPrebufferSegmentId: '');
  }

  Future<void> crossfadeOrRestart(int expectedGen) async {
    final targetPrebufId = prebuffer.prebufferedSegmentId;
    if (_isRevokedSegmentId?.call(targetPrebufId) ?? false) {
      prebuffer.clearAll();
      if (allowAutoPrebuffer) await _onStartNewSegment(_bumpOpGen());
      return;
    }
    prebuffer.setAwaitingStartSegmentId(targetPrebufId);
    final res = await bridge.musicCrossfadeToNext(automatic: true);
    if (_isDisposed() || expectedGen != _currentOpGen()) return;
    if (res.ok) {
      rolling.promotePrebufferedMeta(prebuffer.prebufferedSegmentId);
      prebuffer.markCrossfadeStarted();
      _onNotify();
      return;
    }
    switch (classifyCrossfadeFailure(
      code: res.code,
      explicitlyStopped: continuation.explicitlyStopped,
      continuousRadioActive: continuation.continuousRadioActive,
      bufferingPaused: continuation.bufferingPaused,
      state: snap.state,
      waitingForLatePrebuffer: prebuffer.waitingForLatePrebuffer,
      allowAutoPrebuffer: allowAutoPrebuffer,
    )) {
      case CrossfadeFailureAction.clearPending:
        clearHandoffPending();
      case CrossfadeFailureAction.deferThermalWait:
        prebuffer.setAwaitingStartSegmentId(null);
        enterLateWait();
        _onNotify();
      case CrossfadeFailureAction.restartSegment:
        prebuffer.cancelWait();
        await _onStartNewSegment(_bumpOpGen());
    }
  }

  void triggerPrebuffer(String forSegmentId) {
    if (!allowAutoPrebuffer) return;
    final tune = _currentTune();
    final myOpGen = _currentOpGen();
    final nextSeed = rolling.allocateSeed();
    final nextSegId = generateSecureStudioId('seg_');
    final myPrebufGen = prebuffer.beginPrebuffer(
      forSegmentId: forSegmentId,
      nextSegmentId: nextSegId,
      playTurnId: _currentPlayTurnId(),
    );
    if (tune.rollingContinuation && rolling.sessionId == null) {
      rolling.resetSession(enabled: true);
    }
    final activeSid = tune.rollingContinuation ? rolling.sessionId : null;
    final plan = _compilePrebufferPlan?.call(
      segmentId: nextSegId,
      seed: nextSeed,
      rollingSessionId: activeSid,
      continueRolling: activeSid != null,
    );
    final reqRollingSid = plan != null
        ? (plan.allowRolling ? activeSid : null)
        : activeSid;
    final rawMeta = _buildMeta(segmentId: nextSegId, rollingSessionId: reqRollingSid);
    final meta = plan != null
        ? SegmentMetaSnapshot(
            segmentId: nextSegId,
            presetId: plan.stationId,
            stationName: rawMeta.stationName,
            caption: rawMeta.caption,
            bpm: plan.bpm,
            lyricId: plan.lyricId,
            rollingSessionId: reqRollingSid,
          )
        : rawMeta;
    rolling.setPrebufferedMeta(meta);
    unawaited(
      bridge
          .musicPrebufferNext(
            requestJson: plan != null
                ? plan.toRequestJson(
                    rollingSessionId: reqRollingSid,
                    continueRolling: plan.allowRolling && reqRollingSid != null,
                  )
                : tune.toRequestJson(
                    seed: nextSeed,
                    rollingSessionId: activeSid,
                    continueRolling: activeSid != null,
                  ),
            segmentId: nextSegId,
            presetId: plan?.stationId ?? tune.presetId,
            seed: nextSeed,
            lyricId: meta.lyricId,
            lyricRevision: plan?.lyricRevision,
          )
          .then((ok) {
            if (_isDisposed() ||
                myOpGen != _currentOpGen() ||
                myPrebufGen != prebuffer.prebufferGen ||
                prebuffer.prebufferedSegmentId != nextSegId ||
                ok) {
              return;
            }
            prebuffer.failInFlightPrebuffer();
            if (prebuffer.waitingForLatePrebuffer &&
                continuation.continuousRadioActive) {
              if (!allowAutoPrebuffer) {
                enterLateWait();
                _onNotify();
                return;
              }
              prebuffer.cancelWait();
              unawaited(_onStartNewSegment(_bumpOpGen()));
            }
            _onNotify();
          }),
    );
  }
}
