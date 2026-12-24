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

  bool get _locked => _isLockedOneShot?.call() ?? false;

  String? lastLocalStartErrorCode;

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
    return tracker.buildContext(
      presetId: tune.presetId,
      wantVocal: tune.effectiveLyrics.trim().isNotEmpty,
      thermalLevel: snap.thermalLevel,
      targetBpm: tune.effectiveBpm,
      rollingContinuation: tune.rollingContinuation,
      forceFreshIntent: forceFreshIntent,
      nowMs: _nowMs(),
    );
  }

  bool scheduleNextForCurrentTurn(
    String forSegmentId, {
    String eventPrebufferSegmentId = '',
  }) {
    if (_locked || !tracker.tryClaimScheduleTurn()) return false;
    final slot = scheduler.scheduleNext(
      ctx: schedulerContext(),
      catalog: buildUnifiedCatalog(),
      excludedTrackIds: replay.failedStageTrackIds,
    );
    if (slot.source != RadioSlotSource.fresh && slot.track != null) {
      if (!replay.ready &&
          !(replay.loading && replay.trackId == slot.track!.id)) {
        unawaited(stageSlot(slot));
      }
      return true;
    }
    unawaited(stageBestReplayIfEligible());
    if (_allowAutoPrebuffer &&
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
    final remaining = EndlessRadioScheduler.remainingLocalCandidates(
      catalog: buildUnifiedCatalog(),
      presetId: tune.presetId,
      wantVocal: tune.effectiveLyrics.trim().isNotEmpty,
      excludeId: track.id,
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
