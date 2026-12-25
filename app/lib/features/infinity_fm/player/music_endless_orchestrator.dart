import 'dart:async';

import '../../../core/platform/tts_platform_channel.dart';
import '../library/music_favorites_state.dart';
import '../studio/music_benchmark_tracker.dart';
import '../studio/music_studio_controller.dart';
import 'endless_radio_scheduler.dart';
import 'music_prebuffer_state.dart';
import 'music_radio_models.dart';
import 'music_radio_playback_snapshot.dart';
import 'music_radio_policy.dart';
import 'music_session_history_state.dart';

/// Orchestrates H-EARS endless radio slot selection, unified catalog assembly,
/// local replay staging, and fallback local-slot startup for [MusicRadioController].
class MusicEndlessOrchestrator {
  MusicEndlessOrchestrator({
    required this.bridge,
    required this.scheduler,
    required this.tracker,
    required this.replay,
    required this.prebuffer,
    required this.snap,
    required this.favoritesState,
    required this.history,
    required this.studioController,
    required this.benchmark,
    required this._nowMs,
    required this._currentTune,
    required this._currentOpGen,
    required this._bumpOpGen,
    required this._isDisposed,
    required this._onTriggerPrebuffer,
    required this._onEnterLateWait,
    required this._onNotify,
    required this._onStartNewSegment,
    required this._onPlayLocalTrack,
    this._isLockedOneShot,
    this._isBufferingUnconfirmed,
    this._allowedPoolLyricIds,
  });

  final VoicePlatformBridge bridge;
  final EndlessRadioScheduler scheduler;
  final RadioPlaybackTracker tracker;
  final ReplaySlotState replay;
  final MusicPrebufferState prebuffer;
  final MusicRadioPlaybackSnapshot snap;
  final MusicFavoritesState favoritesState;
  final MusicSessionHistoryState history;
  final MusicStudioController studioController;
  final MusicBenchmarkTracker benchmark;

  final int Function() _nowMs;
  final MusicTuneConfig Function() _currentTune;
  final int Function() _currentOpGen;
  final int Function() _bumpOpGen;
  final bool Function() _isDisposed;
  final void Function(String forSegmentId) _onTriggerPrebuffer;
  final void Function() _onEnterLateWait;
  final void Function() _onNotify;
  final Future<void> Function(int gen, {bool continueRolling})
  _onStartNewSegment;
  final Future<bool> Function(
    RadioCatalogTrack track, {
    required bool resumeRadioAfter,
  })
  _onPlayLocalTrack;
  final bool Function()? _isLockedOneShot;
  final bool Function()? _isBufferingUnconfirmed;
  final Set<String> Function()? _allowedPoolLyricIds;

  bool get _locked => _isLockedOneShot?.call() ?? false;
  bool get _unconfirmedBuffering => _isBufferingUnconfirmed?.call() ?? false;
  Set<String> _effectivePoolLyricIds(bool wantVocal) =>
      (!_locked && !wantVocal)
      ? (_allowedPoolLyricIds?.call() ?? const <String>{})
      : const <String>{};

  String? lastLocalStartErrorCode;
  bool _npuSleeping = false;
  double _observedRtf = 1.25;
  bool _lastBuildInterludeSuggested = false;

  bool get npuSleeping => _npuSleeping;
  double get observedRtf => _observedRtf;
  bool get lastBuildInterludeSuggested => _lastBuildInterludeSuggested;

  bool consumeBuildInterludeSuggestion() {
    final suggested = _lastBuildInterludeSuggested;
    _lastBuildInterludeSuggested = false;
    return suggested;
  }

  void recordObservedRtf(double rtf) {
    if (rtf.isFinite && rtf >= 0.1) {
      _observedRtf = rtf.clamp(0.5, 4.0);
    }
  }

  void resetRunwayState() {
    _npuSleeping = false;
    _lastBuildInterludeSuggested = false;
  }

  bool get _allowAutoPrebuffer =>
      allowsAutoPrebufferForThermal(snap.thermalLevel);

  List<RadioCatalogTrack> buildUnifiedCatalog() {
    final tune = _currentTune();
    final defaultIsVocal = tune.effectiveLyrics.trim().isNotEmpty;
    return EndlessRadioScheduler.buildUnifiedCatalog(
      favorites: favoritesState.favorites.map(
        (f) => f.toCatalogTrack(
          fallbackIsVocal:
              studioController
                  .findById(f.presetId)
                  ?.defaultLyrics
                  .trim()
                  .isNotEmpty ??
              defaultIsVocal,
        ),
      ),
      history: history.recentTracks.map((c) => c.toCatalogTrack()),
    );
  }

  RadioSchedulerContext schedulerContext({bool forceFreshIntent = false}) {
    final tune = _currentTune();
    final wantVocal = tune.effectiveLyrics.trim().isNotEmpty;
    return tracker.buildContext(
      presetId: tune.presetId,
      wantVocal: wantVocal,
      thermalLevel: snap.thermalLevel,
      targetBpm: tune.effectiveBpm,
      rollingContinuation: tune.rollingContinuation,
      forceFreshIntent: forceFreshIntent,
      allowedPoolLyricIds: _effectivePoolLyricIds(wantVocal),
      nowMs: _nowMs(),
    );
  }

  RadioRunwaySnapshot computeRunwaySnapshot({
    int queuedLocalDurationMs = 0,
    int inFlightBufferedAudioMs = 0,
    double? effectiveRtf,
  }) {
    final tune = _currentTune();
    final catalog = buildUnifiedCatalog();
    final isLocalActive =
        snap.playingCachedId != null || snap.playingFavoriteId != null;
    // R_safe counts ONLY confirmed playable audio (never ungenerated or
    // unconfirmed promoted/paused buffering, nor stale idle/error data).
    final isUnconfirmedLive =
        snap.isIdle ||
        snap.isGenerating ||
        snap.state == MusicPlaybackState.error ||
        (!isLocalActive && _unconfirmedBuffering);
    final int confirmedEndMs;
    if (isUnconfirmedLive) {
      confirmedEndMs = 0;
    } else if (isLocalActive) {
      confirmedEndMs = snap.durationMs > 0 ? snap.durationMs : snap.seekableMs;
    } else {
      confirmedEndMs = snap.seekableMs;
    }
    final remainingMs =
        confirmedEndMs > snap.positionMs ? confirmedEndMs - snap.positionMs : 0;

    // Include confirmed ready staged local track duration in R_safe.
    var readyQueuedMs = queuedLocalDurationMs > 0 ? queuedLocalDurationMs : 0;
    if (replay.ready && replay.trackId != null) {
      final staged = catalog
          .where((t) => t.id == replay.trackId)
          .firstOrNull;
      if (staged != null && staged.durationMs > 0) {
        readyQueuedMs += staged.durationMs;
      }
    }

    // Un-decoded tail of an active live stream belongs in R_forecast, not R_safe.
    final int liveUnbufferedMs;
    if (!isLocalActive &&
        !snap.isIdle &&
        snap.state != MusicPlaybackState.error) {
      liveUnbufferedMs = isUnconfirmedLive
          ? (snap.durationMs > 0 ? snap.durationMs : 0)
          : (snap.durationMs > snap.seekableMs
                ? snap.durationMs - snap.seekableMs
                : 0);
    } else {
      liveUnbufferedMs = 0;
    }
    final forecastExtraMs =
        (inFlightBufferedAudioMs > 0 ? inFlightBufferedAudioMs : 0) +
        liveUnbufferedMs;

    final totalCacheBytes = history.recentTracks.fold<int>(
      0,
      (sum, t) => sum + (t.sizeBytes > 0 ? t.sizeBytes : 0),
    );
    return EndlessRadioScheduler.computeRunway(
      catalog: catalog,
      presetId: tune.presetId,
      remainingCurrentMs: remainingMs,
      queuedLocalDurationMs: readyQueuedMs,
      inFlightBufferedAudioMs: forecastExtraMs,
      hasPendingTransition: replay.ready || prebuffer.bufferedNext,
      voiceSwitch: tune.effectiveLyrics.trim().isNotEmpty,
      effectiveRtf: effectiveRtf ?? _observedRtf,
      thermalLevel: snap.thermalLevel,
      cacheTrackCount: history.recentTracks.length,
      cacheBytes: totalCacheBytes,
    );
  }

  /// Pure deterministic getter (zero RNG): true only when thermal is critical,
  /// nothing is currently playing/paused, and the station has zero eligible
  /// local tracks to loop.
  bool get pausedWaitingCooldown {
    if (_allowAutoPrebuffer || snap.isPlaying || snap.isPaused) return false;
    final tune = _currentTune();
    final wantVocal = tune.effectiveLyrics.trim().isNotEmpty;
    return !EndlessRadioScheduler.hasEligibleLocalForThermal(
      catalog: buildUnifiedCatalog(),
      presetId: tune.presetId,
      wantVocal: wantVocal,
      recentCanonicalIds: tracker.recentCanonicalIds,
      thermalLevel: snap.thermalLevel,
      excludedTrackIds: replay.failedStageTrackIds,
      allowedPoolLyricIds: _effectivePoolLyricIds(wantVocal),
    );
  }

  bool scheduleNextForCurrentTurn(
    String forSegmentId, {
    String eventPrebufferSegmentId = '',
  }) {
    if (_locked || !tracker.tryClaimScheduleTurn()) return false;
    final ctx = schedulerContext();
    final catalog = buildUnifiedCatalog();
    final runway = computeRunwaySnapshot(
      inFlightBufferedAudioMs: prebuffer.bufferedMs,
    );
    final decision = scheduler.evaluateRunway(
      ctx: ctx,
      catalog: catalog,
      runway: runway,
      npuCurrentlySleeping: _npuSleeping,
      excludedTrackIds: replay.failedStageTrackIds,
    );
    _npuSleeping = decision.shouldSleepNpu;
    _lastBuildInterludeSuggested = decision.shouldBuildInterlude;

    if (decision.directive == RunwayThermalDirective.pauseCooldown) {
      tracker.releaseScheduleTurn();
      return false;
    }

    final slot = decision.slot;
    if (slot != null &&
        slot.source != RadioSlotSource.fresh &&
        slot.track != null) {
      if (!replay.canSkipStaging(slot.track!)) {
        unawaited(stageSlot(slot));
      }
      // Honor decision.shouldSleepNpu identically to the simulation: when a
      // local interlude is scheduled with shouldSleepNpu == false (vocal runway
      // overlap), overlap background NPU production during the interlude!
      if (!decision.shouldSleepNpu &&
          _allowAutoPrebuffer &&
          EndlessRadioScheduler.canStartFreshPrebuffer(
            bufferedNext: prebuffer.bufferedNext,
            prebuffering: prebuffer.prebuffering,
            eventPrebufferSegmentId: eventPrebufferSegmentId,
          )) {
        _onTriggerPrebuffer(forSegmentId);
      }
      return true;
    }
    unawaited(stageBestReplayIfEligible());
    if (!decision.shouldSleepNpu &&
        _allowAutoPrebuffer &&
        EndlessRadioScheduler.canStartFreshPrebuffer(
          bufferedNext: prebuffer.bufferedNext,
          prebuffering: prebuffer.prebuffering,
          eventPrebufferSegmentId: eventPrebufferSegmentId,
        )) {
      _onTriggerPrebuffer(forSegmentId);
    }
    return true;
  }

  ScheduledRadioSlot? pickInstantLocalSlot({String? extraExcludeId}) {
    if (_locked ||
        (_currentTune().rollingContinuation &&
            allowsAutoPrebufferForThermal(snap.thermalLevel))) {
      return null;
    }
    final excluded = extraExcludeId != null && extraExcludeId.isNotEmpty
        ? {...replay.failedStageTrackIds, extraExcludeId}
        : replay.failedStageTrackIds;
    return scheduler.pickStageableReplay(
      ctx: schedulerContext(),
      catalog: buildUnifiedCatalog(),
      excludedTrackIds: excluded,
    );
  }

  Future<bool> startLocalRadioSlot(
    RadioCatalogTrack track, {
    required bool resumeRadioAfter,
    int? expectedGen,
  }) async {
    if (_isDisposed() || (expectedGen != null && expectedGen != _currentOpGen())) {
      return false;
    }
    var callGen = _currentOpGen() + 1;
    final ok = await _onPlayLocalTrack(
      track,
      resumeRadioAfter: resumeRadioAfter,
    );
    if (_isDisposed() || _currentOpGen() != callGen) return false;
    if (ok ||
        !resumeRadioAfter ||
        EndlessRadioScheduler.isLocalStartSupersededCode(
          lastLocalStartErrorCode,
        )) {
      return ok;
    }
    final tune = _currentTune();
    final wantVocal = tune.effectiveLyrics.trim().isNotEmpty;
    final remaining = EndlessRadioScheduler.remainingLocalCandidates(
      catalog: buildUnifiedCatalog(),
      presetId: tune.presetId,
      wantVocal: wantVocal,
      excludeId: track.id,
      allowedPoolLyricIds: _effectivePoolLyricIds(wantVocal),
    );
    for (final alt in remaining) {
      if (_isDisposed() || _currentOpGen() != callGen) return false;
      callGen = _currentOpGen() + 1;
      final altOk = await _onPlayLocalTrack(
        alt,
        resumeRadioAfter: resumeRadioAfter,
      );
      if (_isDisposed() || _currentOpGen() != callGen) return false;
      if (altOk ||
          EndlessRadioScheduler.isLocalStartSupersededCode(
            lastLocalStartErrorCode,
          )) {
        return altOk;
      }
    }
    if (_isDisposed() || _currentOpGen() != callGen) return false;
    if (!_allowAutoPrebuffer) {
      snap.state = MusicPlaybackState.idle;
      _onEnterLateWait();
      _onNotify();
      return false;
    }
    await _onStartNewSegment(_bumpOpGen(), continueRolling: false);
    return false;
  }

  Future<void> stageSlot(ScheduledRadioSlot slot) async {
    final track = slot.track;
    if (_isDisposed() ||
        _locked ||
        snap.playingFavoriteId != null ||
        benchmark.hasActiveSegment) {
      return;
    }
    if (track == null || replay.canSkipStaging(track)) return;
    final gen = _currentOpGen();
    replay.beginLoading(track);
    final ok = await bridge.musicStageLocalNext(
      id: track.id,
      source: track.source.wireName,
      presetId: _currentTune().presetId,
      transitionStyle: slot.transitionStyle.wireName,
    );
    if (_isDisposed() || gen != _currentOpGen()) return;
    if (!ok) replay.cancelLoadingIfMatch(track.id);
  }

  Future<void> stageBestReplayIfEligible() async {
    if (_locked || replay.isBusy) return;
    final slot = scheduler.pickStageableReplay(
      ctx: schedulerContext(),
      catalog: buildUnifiedCatalog(),
      excludedTrackIds: replay.failedStageTrackIds,
    );
    if (slot == null) return;
    await stageSlot(slot);
  }
}
