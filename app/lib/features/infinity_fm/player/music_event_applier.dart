import 'dart:async';

import '../../../core/platform/tts_platform_channel.dart';
import '../library/music_favorites_state.dart';
import '../studio/music_benchmark_tracker.dart';
import '../studio/music_studio_controller.dart';
import 'endless_radio_scheduler.dart';
import 'music_async_queue_driver.dart';
import 'music_continuation_state.dart';
import 'music_early_skip_tracker.dart';
import 'music_endless_orchestrator.dart';
import 'music_event_decisions.dart';
import 'music_radio_models.dart';
import 'music_radio_playback_snapshot.dart';
import 'music_radio_policy.dart';
import 'music_resume_ack_gate.dart';
import 'music_rolling_state.dart';
import 'music_session_history_state.dart';
import 'music_session_reattach_tracker.dart';
import 'music_skip_coordinator.dart';

/// Reduces incoming native [MusicPlaybackEvent] streams, remote-control
/// actions, and reattach snapshots into controller state transitions.
///
/// Under the pure decoupled async disk queue, incoming background completion
/// events never cut or interrupt a playing/paused foreground track.
class MusicEventApplier {
  MusicEventApplier({
    required this.bridge,
    required this.asyncQueue,
    required this.remoteActionGate,
    required this.resumeAckGate,
    required this.continuation,
    required this.history,
    required this.reattach,
    required this.snap,
    required this.rolling,
    required this.benchmark,
    required this.favoritesState,
    required this.studioController,
    required this.endless,
    required this.earlySkip,
    required this.skipCoordinator,
    required this._isDisposed,
    required this._isActive,
    required this._currentOpGen,
    required this._bumpOpGen,
    required this._currentTune,
    required this._isStandardRadioMode,
    required this._isRollingRadioSession,
    required this._isBenchmarkSegmentActive,
    required this._onNotify,
    required this._onClearResumeAck,
    required this._onResetToIdleSnapshot,
    required this._onSyncStationPreset,
    required this._onSyncAuthoritativeRolling,
    required this._onLoadSessionHistory,
    required this._onStartNewSegment,
    required this._onStopInternal,
    this._onProductionJobEvent,
    this._onRenderComplete,
    this._onVerifiedRenderComplete,
    this._onThermalRecoveredFromCooldown,
    this._onPlaybackFailed,
    this._onSegmentPlaying,
    this._isLockedOneShot,
    this._onReadinessStateChanged,
    this._onActiveSegmentChanged,
    this._onRevokedSegmentStarted,
    this._onClearPreviousStation,
    this._onLockedTrackCompleted,
    this._onIdleEofHandoff,
  });

  final VoicePlatformBridge bridge;
  final MusicAsyncQueueDriver asyncQueue;
  final MusicRemoteActionGate remoteActionGate;
  final MusicResumeAckGate resumeAckGate;
  final MusicContinuationState continuation;
  final MusicSessionHistoryState history;
  final MusicSessionReattachTracker reattach;
  final MusicRadioPlaybackSnapshot snap;
  final MusicRollingState rolling;
  final MusicBenchmarkTracker benchmark;
  final MusicFavoritesState favoritesState;
  final MusicStudioController studioController;
  final MusicEndlessOrchestrator endless;
  final MusicEarlySkipTracker earlySkip;
  final MusicSkipCoordinator skipCoordinator;

  final bool Function() _isDisposed;
  final bool Function() _isActive;
  final int Function() _currentOpGen;
  final int Function() _bumpOpGen;
  final MusicTuneConfig Function() _currentTune;
  final bool Function() _isStandardRadioMode;
  final bool Function() _isRollingRadioSession;
  final bool Function() _isBenchmarkSegmentActive;
  final void Function() _onNotify;
  final void Function() _onClearResumeAck;
  final void Function({required bool clearError}) _onResetToIdleSnapshot;
  final void Function(String resolvedPresetId) _onSyncStationPreset;
  final void Function(
    MusicPlaybackEvent event, {
    required bool requirePositiveProgressForEnable,
    required bool clearWhenEmpty,
  })
  _onSyncAuthoritativeRolling;
  final Future<void> Function({int? expectedGen}) _onLoadSessionHistory;
  final Future<void> Function(int gen, {bool continueRolling})
  _onStartNewSegment;
  final Future<void> Function(int gen, {required bool clearError})
  _onStopInternal;
  final void Function(MusicPlaybackEvent event)? _onProductionJobEvent;
  final void Function(String segmentId)? _onRenderComplete;
  final void Function(String segmentId)? _onVerifiedRenderComplete;
  final void Function()? _onThermalRecoveredFromCooldown;
  final void Function(String segmentId)? _onPlaybackFailed;
  final void Function(String segmentId)? _onSegmentPlaying;
  final bool Function()? _isLockedOneShot;
  final void Function()? _onReadinessStateChanged;
  final void Function()? _onActiveSegmentChanged;
  final bool Function(String segmentId, String thermalLevel)?
  _onRevokedSegmentStarted;
  final void Function()? _onClearPreviousStation;
  final void Function(String segmentId)? _onLockedTrackCompleted;
  final void Function()? _onIdleEofHandoff;
  bool get _locked => _isLockedOneShot?.call() ?? false;

  String? _awaitingInitialInstanceSegmentId;

  bool get _allowAutoPrebuffer =>
      allowsAutoPrebufferForThermal(snap.thermalLevel);

  void expectInitialInstanceFor(String? segmentId) {
    _awaitingInitialInstanceSegmentId = segmentId;
  }

  void clearAwaitingInitialInstance() {
    _awaitingInitialInstanceSegmentId = null;
  }

  void restoreSessionFromSnapshot(
    MusicPlaybackEvent? snapshot, {
    String? presetIdOverride,
  }) {
    if (snapshot == null || !_isStandardRadioMode() || !snap.isSessionActive) {
      return;
    }
    if (snapshot.segmentId.isNotEmpty &&
        snap.segmentId.isNotEmpty &&
        snapshot.segmentId != snap.segmentId) {
      return;
    }
    final resolvedPresetId = snapshot.presetId.isNotEmpty
        ? snapshot.presetId
        : (presetIdOverride ?? '');
    _onSyncStationPreset(resolvedPresetId);
    final activeSegId = snap.segmentId.isNotEmpty
        ? snap.segmentId
        : snapshot.segmentId;
    final matchesSavedFavorite =
        activeSegId.isNotEmpty &&
        favoritesState.favorites.any((f) => f.id == activeSegId);
    switch (classifyRestoredSession(
      activeSegmentId: activeSegId,
      resolvedPresetId: resolvedPresetId,
      matchesSavedFavorite: matchesSavedFavorite,
      activeTrackSource: snapshot.activeTrackSource,
      activeContinuousRadio: snapshot.activeContinuousRadio,
    )) {
      case RestoredSessionKind.cachedSingle:
        snap.playingCachedId = activeSegId;
        endless.replay.activeTrackSource = 'cached';
        endless.replay.authoritativeContinuousRadio = false;
        rolling.resetCounters();
        continuation.disableContinuousRadio();
      case RestoredSessionKind.favorite:
        snap.playingFavoriteId = activeSegId;
        snap.favoriteHasStartedPlaying = snap.isPlaying;
        rolling.resetCounters();
        continuation.disableContinuousRadio();
      case RestoredSessionKind.probe:
        benchmark.attachRestored(activeSegId);
        rolling.resetCounters();
        continuation.disableContinuousRadio();
      case RestoredSessionKind.continuous:
        continuation.onRestoreContinuousSession(activeSegId);
        if (snapshot.hasAuthoritativeRolling) {
          _onSyncAuthoritativeRolling(
            snapshot,
            requirePositiveProgressForEnable: false,
            clearWhenEmpty: true,
          );
        } else if (_currentTune().rollingContinuation) {
          rolling.ensureSegmentCountAtLeastOne();
        }
      case RestoredSessionKind.none:
        break;
    }
  }

  void processMusicEvent(
    MusicPlaybackEvent event, {
    required bool fromReplay,
  }) {
    if (_isDisposed() || !_isActive()) return;
    if (event.productionJobEvent) {
      _onProductionJobEvent?.call(event);
      return;
    }
    if (resumeAckGate.bufferIfInFlight(event, fromReplay: fromReplay)) return;
    final isOneShot = event.remoteAction != null || event.prebufferCancelled;
    final seqCheck = reattach.acceptLiveEventSeq(
      event.eventSeq,
      isOneShot: isOneShot,
    );
    if (!seqCheck.accepted) return;
    if (!isOneShot &&
        !_locked &&
        snap.playingFavoriteId == null &&
        event.segmentId.isNotEmpty &&
        (event.state == MusicPlaybackState.playing ||
            event.state == MusicPlaybackState.generating) &&
        (_onRevokedSegmentStarted?.call(event.segmentId, event.thermalLevel) ??
            false)) {
      return;
    }
    final replay = endless.replay;
    final forSession =
        ((reattach.awaitingInitialSnapshot ||
                reattach.awaitingActivateFinalize) &&
            !isOneShot &&
            event.state == MusicPlaybackState.playing &&
            seqCheck.strictlyNewer) ||
        isMusicEventForCurrentSession(
          incomingSegmentId: event.segmentId,
          isIdleState: event.state == MusicPlaybackState.idle,
          prebufferCancelled: event.prebufferCancelled,
          prebufferSegmentId: event.prebufferSegmentId,
          remoteAction: event.remoteAction,
          currentSegmentId: snap.segmentId,
          prebufferedSegmentId: asyncQueue.activeSegmentId,
          playingFavoriteId: snap.playingFavoriteId,
          incomingRollingSessionId: event.rollingSessionId,
          currentRollingSessionId: rolling.sessionId ?? '',
          stagedReplayTrackId: replay.trackId,
          handoffReplaySegmentId: replay.handoffSegmentId,
          handoffTargetSegmentId: event.handoffTargetSegmentId.isNotEmpty
              ? event.handoffTargetSegmentId
              : replay.handoffSegmentId,
          isStrictlyNewerEventSeq: seqCheck.strictlyNewer,
        );
    if (!forSession) return;
    if (!isOneShot) reattach.markLiveEventReceived();

    if (event.remoteAction != null && _handleRemoteActionEvent(event)) return;
    if (event.prebufferCancelled) {
      if (event.thermalLevel != snap.thermalLevel) {
        final prevThermal = snap.thermalLevel;
        snap.thermalLevel = event.thermalLevel;
        asyncQueue.onThermalLevelChanged(prevThermal, event.thermalLevel);
        _onNotify();
      }
      return;
    }
    if (continuation.explicitlyStopped) {
      if (event.thermalLevel != snap.thermalLevel) {
        snap.thermalLevel = event.thermalLevel;
        _onNotify();
      }
      return;
    }

    final prevThermal = snap.thermalLevel;
    if (continuation.bufferingPaused) {
      final absorbed = continuation.reconcileBufferingPausedEvent(
        state: event.state,
        error: event.error,
        incomingSegmentId: event.segmentId,
        currentSegmentId: snap.segmentId,
        eventNpuReleased: event.npuReleased,
        waitingThermalRecovery: asyncQueue.waitingThermalRecovery,
        prebuffering: asyncQueue.isProducing,
        bufferedNext:
            replay.ready ||
            replay.loading ||
            asyncQueue.pausedReadySegmentId != null,
      );
      if (absorbed) {
        snap.applyBufferingPausedProgress(event);
        asyncQueue.onThermalLevelChanged(prevThermal, event.thermalLevel);
        _onNotify();
        return;
      }
    }

    if (resumeAckGate.shouldDropEvent(event)) return;

    final wasDetachedIdle =
        !isOneShot &&
        snap.segmentId.isEmpty &&
        _isStandardRadioMode() &&
        !continuation.continuousRadioActive &&
        !continuation.explicitlyStopped;
    final segmentChanged = applyEvent(event);
    if (!isOneShot) {
      reattach.recordActivateEvent(event, eligible: _isStandardRadioMode());
      if (reattach.awaitingActivateFinalize &&
          segmentChanged &&
          _isStandardRadioMode()) {
        _onSyncStationPreset(event.presetId);
      }
      if (reattach.awaitingInitialSnapshot || wasDetachedIdle) {
        if (_isStandardRadioMode()) {
          restoreSessionFromSnapshot(
            event,
            presetIdOverride: reattach.latestActivatePresetId,
          );
        }
      }
      reattach.completeInitialSnapshot();
    }

    if (prevThermal != event.thermalLevel) {
      asyncQueue.onThermalLevelChanged(prevThermal, event.thermalLevel);
    }
    if (prevThermal == 'critical' &&
        allowsAutoPrebufferForThermal(event.thermalLevel)) {
      _onThermalRecoveredFromCooldown?.call();
    }

    final isBench =
        _locked || benchmark.matchesEither(snap.segmentId, event.segmentId);
    if (!isBench &&
        snap.playingFavoriteId == null &&
        continuation.continuousRadioActive &&
        !continuation.bufferingPaused) {
      if (snap.isIdle) {
        _onIdleEofHandoff?.call();
      } else if (!allowsAutoPrebufferForThermal(snap.thermalLevel) &&
          snap.isPlaying) {
        if (!endless.replay.isBusy) {
          unawaited(endless.stageBestReplayIfEligible());
        }
      } else if (snap.isPlaying || (event.npuReleased && snap.isGenerating)) {
        if (event.npuReleased && event.segmentId.isNotEmpty) {
          endless.scheduleNextForCurrentTurn(event.segmentId);
        }
        final isLocalActive =
            snap.playingCachedId != null ||
            replay.activeTrackSource == 'cached' ||
            replay.activeTrackSource == 'favorite';
        if (isLocalActive || event.npuReleased || continuation.npuReleased) {
          asyncQueue.ensureProducing();
        }
      }
    }
    _onNotify();
  }

  bool _handleRemoteActionEvent(MusicPlaybackEvent event) {
    final remote = event.remoteAction;
    if (!remoteActionGate.accept(
      remoteAction: remote,
      remoteActionSeq: event.remoteActionSeq,
    )) {
      return false;
    }
    _onClearResumeAck();
    final prevThermal = snap.thermalLevel;
    snap.thermalLevel = event.thermalLevel;
    if (prevThermal != event.thermalLevel) {
      asyncQueue.onThermalLevelChanged(prevThermal, event.thermalLevel);
    }
    if (remote == 'stop') {
      _bumpOpGen();
      continuation.onStop();
      unawaited(asyncQueue.cancel(reason: 'remote_stop'));
      _onClearPreviousStation?.call();
      _onResetToIdleSnapshot(clearError: false);
      _onNotify();
      return true;
    }
    if (remote == 'pause') {
      _bumpOpGen();
      earlySkip.clearPendingSkip();
      continuation.onRemotePause(bufferingPaused: event.bufferingPaused);
      snap.pauseNow();
      _onNotify();
      return true;
    }
    if (remote == 'play') {
      final playOpGen = _bumpOpGen();
      final locked = _locked;
      continuation.onRemotePlay(
        bufferingPaused: event.bufferingPaused,
        state: event.state,
        isPlayingFavorite:
            locked ||
            snap.playingFavoriteId != null ||
            _isBenchmarkSegmentActive(),
        authoritativeContinuousRadio:
            event.activeContinuousRadio ??
            endless.replay.authoritativeContinuousRadio,
      );
      if (locked || _isBenchmarkSegmentActive()) {
        continuation.disableContinuousRadio();
      }
      applyEvent(event);
      if (!locked &&
          !event.remoteHandled &&
          event.state == MusicPlaybackState.idle &&
          !continuation.explicitlyStopped &&
          snap.playingFavoriteId == null) {
        if (_allowAutoPrebuffer) {
          unawaited(
            _onStartNewSegment(
              playOpGen,
              continueRolling: _currentTune().rollingContinuation,
            ),
          );
        }
      } else if (!locked && continuation.continuousRadioActive) {
        asyncQueue.ensureProducing();
      }
      _onNotify();
      return true;
    }
    if (remote == 'skip_next') {
      if (!event.remoteHandled) {
        unawaited(skipCoordinator.skipNext());
        return true;
      }
      _bumpOpGen();
      return false;
    }
    return false;
  }

  bool applyEvent(MusicPlaybackEvent event) {
    final replay = endless.replay;
    final tracker = endless.tracker;
    final tune = _currentTune();
    final segmentChanged =
        event.segmentId.isNotEmpty &&
        snap.segmentId.isNotEmpty &&
        event.segmentId != snap.segmentId;
    final adoptedInitialInstance =
        !segmentChanged &&
        _awaitingInitialInstanceSegmentId != null &&
        event.segmentId == _awaitingInitialInstanceSegmentId &&
        event.state == MusicPlaybackState.playing &&
        event.playbackInstanceId > 0;
    if (adoptedInitialInstance) {
      replay.playbackInstanceId = event.playbackInstanceId;
      _awaitingInitialInstanceSegmentId = null;
    }
    final turnChanged =
        !adoptedInitialInstance &&
        EndlessRadioScheduler.isNewTurn(
          segmentChanged: segmentChanged,
          incomingInstanceId: event.playbackInstanceId,
          currentInstanceId: replay.playbackInstanceId,
        );
    if (turnChanged) {
      _awaitingInitialInstanceSegmentId = null;
      earlySkip.clearPendingSkip();
    }

    var shouldScheduleAfterReplayTakeover = false;
    if (turnChanged) {
      final leavingTurnId = tracker.playTurnId;
      final leavingId = snap.playingCachedId ?? snap.segmentId;
      final sentComplete = earlySkip.recordCompleteIfEligible(
        turnId: leavingTurnId,
        trackId: leavingId,
        source: replay.activeTrackSource,
        lastObservedPosMs: snap.lastObservedPosMs,
        durationMs: snap.durationMs,
        alreadySent: replay.feedbackSent,
        isBenchmarkActive: benchmark.hasActiveSegment,
      );
      if (sentComplete) replay.feedbackSent = true;
      final isReplayTakeover = replay.isReplayTakeover(
        incomingSegmentId: event.segmentId,
        eventActiveTrackSource: event.activeTrackSource,
      );
      if (isReplayTakeover) {
        replay.onReplayTakeover(event.activeTrackSource);
        final matched = endless
            .buildUnifiedCatalog()
            .where((t) => t.id == event.segmentId)
            .firstOrNull;
        tracker.beginTurn(
          canonicalId: matched?.canonicalId ?? '',
          isReplay: true,
        );
        shouldScheduleAfterReplayTakeover =
            continuation.continuousRadioActive &&
            snap.playingFavoriteId == null &&
            (!tune.rollingContinuation || !_allowAutoPrebuffer);
      } else {
        replay.onFreshTurn();
        final resolvedPreset = event.presetId.isNotEmpty
            ? event.presetId
            : tune.presetId;
        final resolvedSeed = event.seed > 0 ? event.seed : rolling.currentSeed;
        tracker.beginTurn(
          canonicalId: computeCanonicalTrackId(
            presetId: resolvedPreset,
            seed: resolvedSeed,
          ),
          isReplay: false,
        );
      }
      replay.feedbackSent = false;
      history.recordPreviousTrack(leavingId, nextId: event.segmentId);
      final prevRollingSid = rolling.activeMeta?.rollingSessionId;
      if (snap.playingCachedId != null &&
          event.segmentId != snap.playingCachedId) {
        snap.playingCachedId = null;
      }
      rolling.promotePrebufferedMeta(event.segmentId);
      if (event.hasAuthoritativeRolling) {
        final keepRollingAcrossCachedHandoff =
            isReplayTakeover &&
            snap.playingFavoriteId == null &&
            !continuation.explicitlyStopped &&
            continuation.continuousRadioActive &&
            _isRollingRadioSession();
        _onSyncAuthoritativeRolling(
          event,
          requirePositiveProgressForEnable: true,
          clearWhenEmpty: !keepRollingAcrossCachedHandoff,
        );
      } else {
        rolling.reconcileLocalSegmentChange(
          prevRollingSessionId: prevRollingSid,
          isRollingRadioSession: _isRollingRadioSession(),
          lastObservedPosMs: snap.lastObservedPosMs,
          durationMs: snap.durationMs,
        );
      }
      snap.lastObservedPosMs = 0;
      unawaited(_onLoadSessionHistory(expectedGen: _currentOpGen()));
    } else if (event.hasAuthoritativeRolling && _isStandardRadioMode()) {
      final keepRollingAcrossEof =
          event.state == MusicPlaybackState.idle &&
          !continuation.explicitlyStopped &&
          continuation.continuousRadioActive &&
          _isRollingRadioSession();
      _onSyncAuthoritativeRolling(
        event,
        requirePositiveProgressForEnable: true,
        clearWhenEmpty:
            (event.state == MusicPlaybackState.idle &&
                !asyncQueue.isProducing &&
                !keepRollingAcrossEof) ||
            event.state == MusicPlaybackState.error,
      );
    }

    final prevSegId = snap.segmentId;
    final prevState = snap.state;
    continuation.reconcileEvent(
      state: event.state,
      incomingSegmentId: event.segmentId,
      segmentChanged: segmentChanged,
      eventBufferingPaused: event.bufferingPaused,
      eventPromotedBuffering: false,
      eventNpuReleased: event.npuReleased,
      isPlayingFavorite: _locked || snap.playingFavoriteId != null,
    );
    if (_locked) continuation.disableContinuousRadio();
    if (event.seed > 0) rolling.setCurrentSeed(event.seed);
    snap.applyEventTelemetry(event);
    if (prevState != snap.state || segmentChanged) {
      if (segmentChanged) _onActiveSegmentChanged?.call();
      _onReadinessStateChanged?.call();
    }
    final isFreshStageFailure = replay.applySnapshot(
      state: event.state,
      bufferedNext: false,
      stagedReplayReady: event.stagedReplayReady,
      stagedReplayState: event.stagedReplayState,
      stagedReplayGen: event.stagedReplayGen,
      stagedReplayTrackId: event.stagedReplayTrackId,
      stagedReplaySource: event.stagedReplaySource,
      stagedReplayHandoff: event.stagedReplayHandoff,
      handoffTargetSegmentId: event.handoffTargetSegmentId,
      handoffTargetSource: event.handoffTargetSource,
      incomingInstanceId: event.playbackInstanceId,
      incomingContinuousRadio: event.activeContinuousRadio,
    );
    if (shouldScheduleAfterReplayTakeover) {
      endless.scheduleNextForCurrentTurn(event.segmentId);
    }
    earlySkip.onTargetEvent(
      event,
      currentOpGen: _currentOpGen(),
      currentPlayTurnId: tracker.playTurnId,
    );
    _resolvePendingSkipIfReady(isFreshStageFailure: isFreshStageFailure);
    if (event.state == MusicPlaybackState.playing ||
        event.state == MusicPlaybackState.generating) {
      history.clearResumeCandidate();
    }
    if (event.state == MusicPlaybackState.playing &&
        event.segmentId.isNotEmpty) {
      _onSegmentPlaying?.call(event.segmentId);
    }
    if (event.state == MusicPlaybackState.error) {
      _onClearResumeAck();
      _onPlaybackFailed?.call(
        event.segmentId.isNotEmpty ? event.segmentId : prevSegId,
      );
    } else if (event.renderComplete && event.segmentId.isNotEmpty) {
      _onVerifiedRenderComplete?.call(event.segmentId);
      _onRenderComplete?.call(event.segmentId);
    } else if (!continuation.explicitlyStopped &&
        prevSegId.isNotEmpty &&
        (segmentChanged ||
            (event.state == MusicPlaybackState.idle &&
                prevState != MusicPlaybackState.idle &&
                prevState != MusicPlaybackState.error))) {
      _onRenderComplete?.call(prevSegId);
    }
    if (!continuation.explicitlyStopped &&
        _locked &&
        !segmentChanged &&
        prevSegId.isNotEmpty &&
        event.state == MusicPlaybackState.idle &&
        prevState == MusicPlaybackState.playing &&
        event.error == null &&
        !benchmark.isActiveFor(prevSegId)) {
      _onLockedTrackCompleted?.call(prevSegId);
    }
    final recordedProbe = benchmark.handleRenderStage(
      eventSegmentId: event.segmentId,
      state: event.state,
      stage: event.stage,
      renderComplete: event.renderComplete,
      error: event.error,
      segmentChanged: segmentChanged,
    );
    if (recordedProbe != null) {
      unawaited(studioController.commitBenchmarkRecord(recordedProbe));
    }
    return segmentChanged;
  }

  void _resolvePendingSkipIfReady({required bool isFreshStageFailure}) {
    final opGen = _currentOpGen();
    final playTurnId = endless.tracker.playTurnId;
    if (!earlySkip.hasPendingSkipFor(opGen: opGen, turnId: playTurnId)) return;
    final pending = earlySkip.pendingSkip!;
    final replay = endless.replay;
    final isBenchmarkActive = benchmark.isActiveFor(snap.segmentId);
    if (replay.ready && replay.trackId != null) {
      final targetReplayId = replay.trackId!;
      final gen = opGen;
      earlySkip.clearPendingSkip();
      earlySkip.armPendingEarlySkip(
        sourcePlayTurnId: pending.turnId,
        id: pending.trackId,
        source: pending.source,
        listenedMs: pending.listenedMs,
        opGen: gen,
        isBenchmarkActive: isBenchmarkActive,
        targetSegmentId: targetReplayId,
      );
      unawaited(
        bridge.musicCrossfadeToNext(automatic: false).then((res) {
          if (_isDisposed() || gen != _currentOpGen()) return;
          if (res.ok) {
            earlySkip.confirmPendingEarlySkipHandoff(
              sourcePlayTurnId: pending.turnId,
              opGen: gen,
            );
            replay.beginHandoff(targetReplayId);
            if (continuation.continuousRadioActive || snap.isPaused) {
              continuation.onSkipNext();
            }
            _onNotify();
          } else {
            earlySkip.clearPendingEarlySkip(onlyForTurnId: pending.turnId);
          }
        }),
      );
    } else if (isFreshStageFailure && !replay.loading) {
      final nextCandidate = endless.pickInstantLocalSlot(
        extraExcludeId: pending.trackId,
      );
      if (nextCandidate != null && nextCandidate.track != null) {
        unawaited(endless.stageSlot(nextCandidate));
      } else {
        earlySkip.clearPendingSkip();
        if (_allowAutoPrebuffer) {
          final nextGen = _bumpOpGen();
          earlySkip.armPendingEarlySkip(
            sourcePlayTurnId: pending.turnId,
            id: pending.trackId,
            source: pending.source,
            listenedMs: pending.listenedMs,
            opGen: nextGen,
            isBenchmarkActive: isBenchmarkActive,
          );
          unawaited(_onStartNewSegment(nextGen, continueRolling: false));
        } else {
          unawaited(
            _onStopInternal(_bumpOpGen(), clearError: true).then(
              (_) => _onNotify(),
            ),
          );
        }
      }
    }
  }
}
