import 'dart:async';

import 'package:flutter/foundation.dart';

import '../../../core/design/morandi_palettes.dart';
import '../../../core/platform/tts_platform_channel.dart';
import '../library/music_favorites_controller.dart';
import '../library/music_favorites_state.dart';
import '../studio/fm_station_store.dart';
import '../studio/lyrics_notebook.dart';
import '../studio/music_benchmark_tracker.dart';
import '../studio/music_studio_controller.dart';
import 'endless_radio_scheduler.dart';
import 'music_async_queue_driver.dart';
import 'music_continuation_state.dart';
import 'music_early_skip_tracker.dart';
import 'music_endless_orchestrator.dart';
import 'music_event_applier.dart';
import 'music_playback_intent.dart';
import 'music_radio_models.dart';
import 'music_radio_playback_snapshot.dart';
import 'multi_window_generation_progress_tracker.dart';
import 'music_radio_policy.dart';
import 'music_resume_ack_gate.dart';
import 'music_session_history_state.dart';
import 'music_session_reattach_tracker.dart';
import 'music_skip_coordinator.dart';
import 'music_station_playlist.dart';
import 'music_station_readiness.dart';
import 'music_take_registry.dart';
import 'music_warmup_scheduler.dart';

export 'music_playback_intent.dart';
export 'music_station_playlist.dart';
export 'music_station_readiness.dart';
export 'music_take_registry.dart';

/// Pure [ChangeNotifier] driving Infinity FM endless radio playback,
/// 30%-threshold automatic prebuffering, late-prebuffer continuation,
/// 2 s equal-power crossfade skipping, and local 48 kHz stereo WAV favorites.
///
/// Lazy lifecycle: does NOT subscribe to native event streams in the
/// constructor. Call [activate] when entering music modality and [deactivate]
/// when leaving (only [deactivate] stops native audio so process-level
/// playback survives widget rebuilds).
class MusicRadioController extends ChangeNotifier {
  MusicRadioController({
    required this.bridge,
    int initialSeed = 1001,
    this.savedBannerDuration = const Duration(seconds: 3),
    this.latePrebufferTimeout = const Duration(seconds: 60),
    this.channelWarmupDebounce = const Duration(milliseconds: 300),
    int Function()? nowMs,
    EndlessRadioScheduler? scheduler,
  }) : _nowMs = nowMs ?? (() => DateTime.now().millisecondsSinceEpoch),
       _scheduler = scheduler ?? EndlessRadioScheduler(),
       _favoritesState = MusicFavoritesState(
         savedBannerDuration: savedBannerDuration,
       ),
       _remoteActionGate = MusicRemoteActionGate(nowMs: nowMs),
       _seeds = MusicSeedAllocator(initialSeed: initialSeed),
       _benchmark = MusicBenchmarkTracker(nowMs: nowMs),
       _warmup = MusicWarmupScheduler(
         bridge: bridge,
         debounce: channelWarmupDebounce,
       ) {
    _studioController = MusicStudioController(
      bridge: bridge,
      nowMs: _nowMs,
      onLoaded: _onStudioLoaded,
      onRolledBack: _onStudioRolledBack,
      onStationUpdated: _onStudioStationUpdated,
      onStationDeleted: _onStudioStationDeleted,
      onLyricSaved: _onStudioLyricSaved,
      onLyricDeleted: _onStudioLyricDeleted,
      onBenchmarkCommitted: (_, _) => _notify(),
    );
    _favoritesController = MusicFavoritesController(
      bridge: bridge,
      state: _favoritesState,
      onChanged: _notify,
    );
    _earlySkip = MusicEarlySkipTracker(
      recordFeedback: ({required id, required source, required event}) =>
          bridge.musicRecordTrackFeedback(id: id, source: source, event: event),
    );
    _endless = MusicEndlessOrchestrator(
      bridge: bridge,
      scheduler: _scheduler,
      tracker: _tracker,
      replay: _replay,
      snap: _snap,
      favoritesState: _favoritesState,
      history: _history,
      studioController: _studioController,
      benchmark: _benchmark,
      nowMs: _nowMs,
      currentTune: () => _tune,
      currentOpGen: () => _opGen,
      bumpOpGen: _bumpOpGen,
      isDisposed: () => _disposed,
      onEnsureProducing: (_) =>
          _asyncQueue.ensureProducing(skipSleepCheck: true),
      onEnterThermalWait: _notify,
      onNotify: _notify,
      onStartNewSegment: (gen) => _startNewSegment(gen),
      onPlayLocalTrack: (
        candidate, {
        required resumeRadioAfter,
        preserveBackgroundQueue = false,
      }) =>
          candidate.isFavorite
          ? playFavorite(
              candidate.id,
              resumeRadioAfter: resumeRadioAfter,
              fallbackToFreshOnFailure: false,
              preserveBackgroundQueue: preserveBackgroundQueue,
            )
          : playCachedTrack(
              candidate.id,
              startPositionMs: 0,
              resumeRadioAfter: resumeRadioAfter,
              fallbackToFreshOnFailure: false,
              preserveBackgroundQueue: preserveBackgroundQueue,
            ),
      isLockedOneShot: () => _intent is LockedLyricIntent,
      isBufferingUnconfirmed: () => _continuation.bufferingPaused,
      allowedPoolLyricIds: () =>
          _effectivePoolLyricIdsFor(_studioController.stationById(_tune.presetId)),
    );
    _asyncQueue = MusicAsyncQueueDriver(
      bridge: bridge,
      continuation: _continuation,
      seeds: _seeds,
      replay: _replay,
      snap: _snap,
      isDisposed: () => _disposed,
      isActive: () => _active,
      isLocked: () => _intent is LockedLyricIntent,
      isBenchmarkActive: () => _benchmark.hasActiveSegment,
      currentTune: () => _tune,
      currentSessionEpoch: () => _sessionEpoch,
      bumpSessionEpoch: _bumpSessionEpoch,
      buildMeta: _snapshotMetaForCurrentTune,
      compileNextPlan: ({required segmentId, required seed}) => _compilePlan(
        segmentId: segmentId,
        seed: seed,
        consumeQueuedLyric: true,
        allowInterludeBootstrap: true,
        isBackground: true,
      ),
      shouldSleepNpu: ({required npuCurrentlySleeping}) =>
          _endless.shouldSleepNpuForRunway(
            npuCurrentlySleeping: npuCurrentlySleeping,
          ),
      onLoadSessionHistory: (epoch) =>
          loadSessionHistory(expectedSessionEpoch: epoch),
      onStageTrackIfIdle: _stageCompletedBackgroundTrackIfIdle,
      onPlayCachedIfWaiting: (segId) {
        unawaited(
          playCachedTrack(
            segId,
            startPositionMs: 0,
            resumeRadioAfter: true,
            preserveBackgroundQueue: true,
          ),
        );
      },
      onCommitPendingFavorites: (segId) =>
          _commitPendingFavoritesForSegment(segId, isRetry: true),
      onFailPendingFavorites: _failPendingForSegment,
      onStartForegroundFallback: () {
        if (!_disposed && _active && allowAutoPrebuffer) {
          unawaited(_startNewSegment(_bumpOpGen()));
        }
      },
      onReadinessChanged: _recomputeReadiness,
      onNotify: _notify,
      isRevokedLyricId: _isBackgroundLyricRevoked,
      onObserveSessionEpoch: _observeSessionEpoch,
      onJobStarted: _recordRenderStartTiming,
      onJobCompleted: _settleRenderTimingAndRtf,
      ignoreFavoriteOverride: () => _continueRadio,
    );
    _skipCoordinator = MusicSkipCoordinator(
      bridge: bridge,
      asyncQueue: _asyncQueue,
      continuation: _continuation,
      history: _history,
      benchmark: _benchmark,
      snap: _snap,
      endless: _endless,
      earlySkip: _earlySkip,
      currentOpGen: () => _opGen,
      bumpOpGen: _bumpOpGen,
      isDisposed: () => _disposed,
      onNotify: _notify,
      onClearResumeAck: _clearResumeAck,
      onClearLoadingCachedTrack: () => _loadingCachedTrackOpGen = null,
      onLoadSessionHistory: loadSessionHistory,
      onStartNewSegment: (gen) => _startNewSegment(gen),
      onStopInternal: _stopInternal,
      isLockedOneShot: () => _intent is LockedLyricIntent,
      onRerollLockedLyric: _advanceOrRerollLockedTake,
    );
    _eventApplier = MusicEventApplier(
      bridge: bridge,
      asyncQueue: _asyncQueue,
      remoteActionGate: _remoteActionGate,
      resumeAckGate: _resumeAckGate,
      continuation: _continuation,
      history: _history,
      reattach: _reattach,
      snap: _snap,
      seeds: _seeds,
      benchmark: _benchmark,
      favoritesState: _favoritesState,
      studioController: _studioController,
      endless: _endless,
      earlySkip: _earlySkip,
      skipCoordinator: _skipCoordinator,
      isDisposed: () => _disposed,
      isActive: () => _active,
      currentOpGen: () => _opGen,
      bumpOpGen: _bumpOpGen,
      currentTune: () => _tune,
      isStandardRadioMode: () => _isStandardRadioMode,
      isBenchmarkSegmentActive: () => _isBenchmarkSegmentActive,
      onNotify: _notify,
      onClearResumeAck: _clearResumeAck,
      onResetToIdleSnapshot: _resetToIdleSnapshot,
      onSyncStationPreset: _syncStationPresetIfMatched,
      onLoadSessionHistory: loadSessionHistory,
      onStartNewSegment: (gen) => _startNewSegment(gen),
      onStopInternal: _stopInternal,
      onProductionJobEvent: _onProductionJobEvent,
      onRenderComplete: (segId) {
        _autoPromotedLyricBySegmentId.remove(segId);
        if (segId == _snap.segmentId) _renderCompletedSegmentId = segId;
        _renderTimingBySeg.remove(segId);
        _commitPendingFavoritesForSegment(segId, isRetry: true);
      },
      onVerifiedRenderComplete: _settleRenderTimingAndRtf,
      onThermalRecoveredFromCooldown: _consumePendingStartAfterCooldown,
      onPlaybackFailed: _onSegmentPlaybackFailed,
      onSegmentPlaying: (segId) {
        _autoPromotedLyricBySegmentId.remove(segId);
        _previousStationId = null;
      },
      isLockedOneShot: () => _intent is LockedLyricIntent,
      onReadinessStateChanged: _recomputeReadiness,
      onActiveSegmentChanged: () {
        _activeTakeId = null;
        _setContinueRadio(false);
        _frozenDeletedLyrics = null;
      },
      onRevokedSegmentStarted: _handleRevokedSegmentStarted,
      onClearPreviousStation: () => _previousStationId = null,
      onLockedTrackCompleted: (segId) {
        if (_intent case final LockedLyricIntent l
            when _studioController.lyricById(l.lyricId) != null &&
                !_benchmark.isActiveFor(segId)) {
          _intent = l.withCompleted(true);
          unawaited(loadSessionHistory(expectedGen: _opGen));
        }
      },
      onIdleEofHandoff: _handleIdleEofHandoff,
      onResumePendingWait: _resumePendingOrPausedReady,
      shouldContinueRadioAfterCurrent: () => _continueRadio,
    );
  }

  final VoicePlatformBridge bridge;
  final Duration savedBannerDuration;
  final Duration latePrebufferTimeout;
  final Duration channelWarmupDebounce;
  final int Function() _nowMs;
  final EndlessRadioScheduler _scheduler;
  final RadioPlaybackTracker _tracker = RadioPlaybackTracker();
  final ReplaySlotState _replay = ReplaySlotState();

  late final MusicStudioController _studioController;
  late final MusicFavoritesController _favoritesController;
  late final MusicEarlySkipTracker _earlySkip;
  late final MusicEndlessOrchestrator _endless;
  late final MusicAsyncQueueDriver _asyncQueue;
  late final MusicSkipCoordinator _skipCoordinator;
  late final MusicEventApplier _eventApplier;
  final MusicFavoritesState _favoritesState;
  final MusicRemoteActionGate _remoteActionGate;
  final MusicResumeAckGate _resumeAckGate = MusicResumeAckGate();
  final MusicContinuationState _continuation = MusicContinuationState();
  final MusicSessionHistoryState _history = MusicSessionHistoryState();
  final MusicSessionReattachTracker _reattach = MusicSessionReattachTracker();
  final MusicRadioPlaybackSnapshot _snap = MusicRadioPlaybackSnapshot();
  final MultiWindowGenerationProgressTracker _fgProgressTracker =
      MultiWindowGenerationProgressTracker();
  final MusicSeedAllocator _seeds;
  final MusicBenchmarkTracker _benchmark;
  final MusicWarmupScheduler _warmup;
  final MusicTakeRegistry _takeRegistry = MusicTakeRegistry();
  final MusicStationReadinessIndex _readiness = MusicStationReadinessIndex();

  StreamSubscription<MusicPlaybackEvent>? _eventSub;
  bool _disposed = false;
  bool _active = false;
  int _loadingCachedTrackSeq = 0;
  int? _loadingCachedTrackOpGen;
  static int _globalSessionEpoch = 0;

  int _opGen = 0;
  int _activeEngineGeneration = -1;
  int _sessionEpoch = _globalSessionEpoch;

  int _bumpSessionEpoch() {
    _sessionEpoch = ++_globalSessionEpoch;
    return _sessionEpoch;
  }

  void _observeSessionEpoch(int epoch) {
    if (epoch > _globalSessionEpoch) _globalSessionEpoch = epoch;
    if (epoch > _sessionEpoch) _sessionEpoch = epoch;
  }

  void _recordRenderStartTiming(String segmentId, int plannedDurationMs) {
    if (segmentId.isEmpty || plannedDurationMs <= 0) return;
    if (_renderTimingBySeg.length >= 4) {
      _renderTimingBySeg.remove(_renderTimingBySeg.keys.first);
    }
    _renderTimingBySeg[segmentId] = (
      startedAtMs: _nowMs(),
      plannedDurationMs: plannedDurationMs,
    );
  }

  void _settleRenderTimingAndRtf(String segId, [int actualProducedMs = 0]) {
    final timing = _renderTimingBySeg.remove(segId);
    final denomMs = actualProducedMs > 0
        ? actualProducedMs
        : (timing?.plannedDurationMs ?? 0);
    if (timing != null && denomMs > 0) {
      final elapsedMs = _nowMs() - timing.startedAtMs;
      if (elapsedMs > 0) {
        _endless.recordObservedRtf(elapsedMs / denomMs);
      }
    }
  }

  bool _isBackgroundLyricRevoked(String? lyricId) {
    if (lyricId == null || lyricId.isEmpty) return false;
    if (_intent.explicitInstrumental) return true;
    if (_studioController.lyricById(lyricId) == null) return true;
    if (_pendingPoolDisableTokens[lyricId]?.isNotEmpty ?? false) return true;
    if (_pendingPoolEnableTokens[lyricId]?.isNotEmpty ?? false) return true;
    return !_effectivePoolLyricIdsFor(
      _studioController.stationById(_tune.presetId),
    ).contains(lyricId);
  }
  MusicCapabilities _capabilities = MusicCapabilities.defaultAllNpu;
  MusicPlaybackIntent _intent = const FreeRadioIntent();
  int? _startingOpGen;
  String? _activeTakeId;
  String? _renderCompletedSegmentId;
  int? _pendingStartAfterCooldownOpGen;
  int? _pendingStartAfterCooldownSeedOverride;
  final Map<String, _AutoPromo> _autoPromotedLyricBySegmentId = {};
  final Map<String, ({int startedAtMs, int plannedDurationMs})>
      _renderTimingBySeg = {};
  static const int _maxRevokedSegmentIds = 32;
  static const int _maxFrozenTitleEntries = 64;
  String? _previousStationId;
  final List<String> _recentPoolLyricIds = <String>[];
  final Map<String, Set<int>> _pendingPoolEnableTokens = <String, Set<int>>{};
  final Map<String, Set<int>> _pendingPoolDisableTokens = <String, Set<int>>{};
  final Map<String, int> _poolMutationSeq = <String, int>{};
  int _nextPoolEnableToken = 0;
  final Map<String, String> _revokedSegmentLyricIds = <String, String>{};
  final Map<String, String> _frozenLyricTitlesBySegmentId = <String, String>{};
  ({String segmentId, String lyrics})? _frozenDeletedLyrics;
  final Map<String, LyricDraft> _deletingLyricDraftSnapshots =
      <String, LyricDraft>{};
  bool _lastCompiledWasPoolVocal = false;
  MusicTuneConfig _tune = const MusicTuneConfig();

  bool get _continueRadio => _intent.continueRadioAfterCurrentTrack;
  void _clearCompleted() {
    if (_intent case final LockedLyricIntent l) _intent = l.withCompleted(false);
  }
  void _setContinueRadio(bool value) {
    if (_intent case final FreeRadioIntent f) _intent = f.withContinueRadio(value);
  }
  void _clearQueuedLyric() {
    if (_intent case final FreeRadioIntent f) _intent = f.withoutQueuedLyric();
  }

  void _rememberFrozenLyricTitle(String segmentId, String? title) {
    final seg = segmentId.trim();
    final clean = title?.trim() ?? '';
    if (seg.isEmpty || clean.isEmpty) return;
    _frozenLyricTitlesBySegmentId.remove(seg);
    _frozenLyricTitlesBySegmentId[seg] = clean;
    while (_frozenLyricTitlesBySegmentId.length > _maxFrozenTitleEntries) {
      _frozenLyricTitlesBySegmentId.remove(
        _frozenLyricTitlesBySegmentId.keys.first,
      );
    }
  }

  /// Read-only frozen lyric title for the currently active segment/take when
  /// known (unaffected by later edits or deletion of the lyric draft).
  String? get activeTrackFrozenTitle {
    final segId = _snap.segmentId.trim();
    if (segId.isNotEmpty) {
      final frozen = _frozenLyricTitlesBySegmentId[segId];
      if (frozen != null && frozen.isNotEmpty) return frozen;
    }
    final take = activeTake;
    if (take != null) {
      final byTake = _frozenLyricTitlesBySegmentId[take.segmentId];
      if (byTake != null && byTake.isNotEmpty) return byTake;
    }
    final favId = _snap.playingFavoriteId?.trim() ?? '';
    if (favId.isNotEmpty) {
      final byFav = _frozenLyricTitlesBySegmentId[favId];
      if (byFav != null && byFav.isNotEmpty) return byFav;
    }
    return null;
  }

  // --- Public read-only getters ---
  int get operationGeneration => _opGen;
  bool get explicitInstrumentalMode => _intent.explicitInstrumental;
  bool get lockedTrackCompleted => _intent.lockedTrackCompleted;
  String? get activeTrackLyrics {
    final s = activeTake?.lyricsSnapshot.trim();
    if (s != null && s.isNotEmpty) return activeTake!.lyricsSnapshot;
    final frozen = _frozenDeletedLyrics;
    if (frozen != null &&
        frozen.lyrics.trim().isNotEmpty &&
        frozen.segmentId == _snap.segmentId.trim()) {
      return frozen.lyrics;
    }
    return null;
  }
  MusicCapabilities get capabilities => _capabilities;
  MusicPlaybackMode get playbackMode => _intent.mode;
  String? get pinnedLyricId => _intent.pinnedLyricId;
  LyricDraft? get pinnedLyric =>
      _intent.pinnedLyricId == null ? null : _studioController.lyricById(_intent.pinnedLyricId);
  LyricDraft? get activeTrackLyricDraft {
    final pinned = _intent.pinnedLyricId;
    if (pinned != null) {
      final draft = _studioController.lyricById(pinned);
      if (draft != null) return draft;
    }
    final takeLyricId = activeTake?.lyricId;
    if (takeLyricId != null && takeLyricId.isNotEmpty) {
      final draft = _studioController.lyricById(takeLyricId);
      if (draft != null) return draft;
    }
    final favId = _snap.playingFavoriteId?.trim() ?? '';
    if (favId.isNotEmpty) {
      for (final f in _favoritesState.favorites) {
        if (f.id == favId) {
          final draft = _studioController.lyricById(f.lyricId);
          if (draft != null) return draft;
          break;
        }
      }
    }
    final cachedId = _snap.playingCachedId?.trim() ?? '';
    if (cachedId.isNotEmpty) {
      for (final c in _history.recentTracks) {
        if (c.id == cachedId) {
          final draft = _studioController.lyricById(c.lyricId);
          if (draft != null) return draft;
          break;
        }
      }
    }
    if (_snap.isIdle &&
        _history.resumeCandidate != null &&
        !waitingForLatePrebuffer) {
      final draft = _studioController.lyricById(_history.resumeCandidate!.lyricId);
      if (draft != null) return draft;
    }
    return null;
  }
  MusicTakeRecord? get activeTake {
    final segId = _snap.segmentId;
    final favId = _snap.playingFavoriteId;
    if (_activeTakeId != null) {
      final t = _takeRegistry.takeById(_activeTakeId!);
      if (t != null &&
          (t.segmentId == segId ||
              (t.favoriteId != null &&
                  (t.favoriteId == favId || t.favoriteId == segId)))) {
        return t;
      }
    }
    if (favId != null) {
      final byFav = _takeRegistry.takeByFavoriteId(favId);
      if (byFav != null) return byFav;
    }
    if (segId.isEmpty) return null;
    return _takeRegistry.takeBySegmentId(segId) ??
        _takeRegistry.takeByFavoriteId(segId);
  }
  List<MusicTakeRecord> takesForLyric(String lyricId, {int? revision}) =>
      _takeRegistry.takesForLyric(lyricId, revision: revision);
  TakeFavoriteStatus favoriteStatusFor(String takeId) =>
      _takeRegistry.favoriteStatusFor(takeId);
  StationReadiness stationReadiness(String stationId) =>
      _readiness.readinessFor(stationId);
  Map<String, StationReadiness> get stationReadinessMap => _readiness.snapshot;
  ColdIntroJobState get coldIntroState => _readiness.coldIntroState;
  String? get coldIntroStationId => _readiness.coldIntroStationId;
  String? get previousStationId => _previousStationId;
  String? get queuedNextLyricId => _intent.queuedNextLyricId;
  bool get active => _active;
  bool get continuousRadioActive => _continuation.continuousRadioActive;
  bool get waitingForLatePrebuffer =>
      _snap.isIdle &&
      _continuation.continuousRadioActive &&
      !_continuation.explicitlyStopped &&
      (_asyncQueue.isProducing || _asyncQueue.waitingThermalRecovery);
  bool get isWaitingBackgroundPrebuffer {
    final bgSegId = _asyncQueue.activeSegmentId ?? _asyncQueue.committingSegmentId;
    return waitingForLatePrebuffer ||
        (_snap.isGenerating &&
            (_snap.stage == MusicGenStage.done ||
                _asyncQueue.isWaitingForResume) &&
            _asyncQueue.isProducing &&
            bgSegId != null &&
            bgSegId.isNotEmpty &&
            bgSegId != _snap.segmentId);
  }
  double get generationProgress => _fgProgressTracker.value;
  double get prebufferProgress => _asyncQueue.progress;
  bool get bufferingPaused => _continuation.bufferingPaused;
  bool get isPromotedBuffering => false;
  bool get npuReleased => _continuation.npuReleased;
  bool get waitingThermalRecovery => _asyncQueue.waitingThermalRecovery;
  bool get pausedWaitingCooldown => _endless.pausedWaitingCooldown;
  bool get pendingStartAfterCooldown =>
      _pendingStartAfterCooldownOpGen != null &&
      _pendingStartAfterCooldownOpGen == _opGen;
  double get observedRtf => _endless.observedRtf;
  RadioRunwaySnapshot get runwaySnapshot => _endless.computeRunwaySnapshot();
  FmStationStore get studio => _studioController.store;
  List<FmStation> get stations => _studioController.stations;
  FmStation get station => _studioController.stationById(_tune.presetId);
  List<LyricDraft> get lyricsNotebook => _studioController.allLyrics;
  Map<MusicRenderMode, MusicQualityProbeRecord> get probeRecords =>
      _studioController.probeRecords;
  MusicRenderMode? get probingRenderMode => _benchmark.probingRenderMode;
  String? get probeError => _benchmark.probeError;
  MusicTuneConfig get tune => _tune;
  MusicPlaybackState get state => _snap.state;
  MusicGenStage get stage => _snap.stage;
  int get stageCurrent => _snap.stageCurrent;
  int get stageTotal => _snap.stageTotal;
  int get positionMs => _snap.positionMs;
  int get durationMs => _snap.durationMs;
  bool get bufferedNext => _replay.ready;
  int get bufferedMs {
    if (!_replay.ready) return 0;
    final id = _replay.trackId ?? '';
    if (id.isEmpty) return 0;
    final cached = _history.findById(id);
    if (cached != null) return cached.durationMs;
    final fav = _favoritesState.favorites.where((f) => f.id == id).firstOrNull;
    return fav?.durationMs ?? 0;
  }
  MusicGenStage get prebufferStage => _asyncQueue.stage;
  int get prebufferStageCurrent => _asyncQueue.stageCurrent;
  int get prebufferStageTotal => _asyncQueue.stageTotal;
  double get amplitude => _snap.amplitude;
  String get segmentId => _snap.segmentId;
  String? get prebufferedSegmentId => _asyncQueue.activeSegmentId;
  int get currentSeed => _seeds.currentSeed;
  int get segmentsPlayed => _continuation.segmentsPlayed;
  int get listenedMs => _snap.listenedMs;
  bool get prebuffering => _asyncQueue.isProducing;
  List<MusicFavorite> get favorites => _favoritesState.favorites;
  bool get savingFavorite => _favoritesState.savingFavorite;
  bool get savedBannerActive => _favoritesState.savedBannerActive;
  bool get saveFailedBanner => _favoritesState.saveFailedBanner;
  String? get playingFavoriteId => _snap.playingFavoriteId;
  String? get playingCachedId => _snap.playingCachedId;
  List<MusicCachedTrack> get recentTracks => _history.recentTracks;
  MusicCachedTrack? get resumeCandidate => _history.resumeCandidate;
  int get resumePositionMs => _history.resumePositionMs;
  int get seekableMs => _snap.seekableMs > 0
      ? _snap.seekableMs
      : (_history.resumeCandidate?.durationMs ?? 0);
  List<double> get waveformPeaks => _snap.waveformPeaks;
  String? get errorMessage => _snap.errorMessage;
  String get thermalLevel => _snap.thermalLevel;
  bool get allowAutoPrebuffer =>
      allowsAutoPrebufferForThermal(_snap.thermalLevel);
  bool get isPlaying => _snap.isPlaying;
  bool get isGenerating => _snap.isGenerating;
  bool get isPaused => _snap.isPaused;
  bool get isCurrentSegmentFavorited =>
      _favoritesState.isSegmentFavorited(_snap.segmentId);

  /// Whether native currently holds a confirmed ready local replay track.
  bool get stagedReplayReady => _replay.ready;

  /// True while a `musicStageLocalNext` disk read is still in flight on native.
  bool get stagedReplayLoading => _replay.loading;

  /// Source kind of the currently playing turn (`fresh`/`favorite`/`cached`).
  String get activeTrackSource => _replay.activeTrackSource;

  /// Source kind of the currently ready or staged Up Next slot (`fresh`/`favorite`/`cached`).
  String? get upNextSource => _replay.upNextSource(bufferedNext: false);
  MorandiPalette get palette => (_tune.stationSnapshot ?? station).palette;
  MorandiPalette get fromPalette => _snap.fromPalette;
  int get paletteEpoch => _snap.paletteEpoch;
  bool get isLoadingCachedTrack => _loadingCachedTrackOpGen != null;

  bool get _isStandardRadioMode =>
      _intent is FreeRadioIntent &&
      _snap.hasNoTrackOverride(hasActiveBenchmark: _benchmark.hasActiveSegment);
  bool get _isBenchmarkSegmentActive => _benchmark.isActiveFor(_snap.segmentId);
  bool get _canRunIdleWarmup =>
      !_disposed &&
      _active &&
      _snap.isIdle &&
      !_snap.isSessionActive &&
      !_continuation.continuousRadioActive &&
      !_asyncQueue.isProducing &&
      !waitingForLatePrebuffer &&
      !_replay.ready;

  void _syncForegroundProgress() {
    if (_snap.isGenerating && !isWaitingBackgroundPrebuffer) {
      _fgProgressTracker.update(
        taskKey: MultiWindowGenerationProgressTracker.buildTaskKey(
          stationId: _tune.presetId,
          isLatePrebuffer: false,
          segmentId: _snap.segmentId,
        ),
        stage: _snap.stage,
        current: _snap.stageCurrent,
        total: _snap.stageTotal,
        bufferedMs: _snap.seekableMs,
        durationMs: _snap.durationMs,
      );
    } else if (!_snap.isGenerating) {
      _fgProgressTracker.reset();
    }
  }

  void _notify() {
    _syncForegroundProgress();
    if (!_disposed) notifyListeners();
  }

  int _bumpOpGen() {
    _reattach.clearWindow();
    return ++_opGen;
  }

  void _clearResumeAck() => _resumeAckGate.clear();

  void _clearBufferState({bool clearAsyncQueue = true}) {
    _clearResumeAck();
    _continuation.clearBufferingPaused();
    if (clearAsyncQueue) _asyncQueue.clearLocalStateOnly();
    _replay.clearAll();
  }

  void _recomputeReadiness() {
    _readiness.recompute(
      stations: _studioController.stations,
      favorites: _favoritesState.favorites,
      recentTracks: _history.recentTracks,
      activeGeneratingStationId: _snap.isGenerating ? _tune.presetId : null,
      thermalLevel: _snap.thermalLevel,
      allowedPoolLyricIdsFor: _effectivePoolLyricIdsFor,
    );
  }

  void _hydrateTakesAndReadiness() {
    _takeRegistry.hydrateFromCatalog(
      _favoritesState.favorites,
      _history.recentTracks,
    );
    _recomputeReadiness();
  }

  void _onStudioLoaded() {
    _tune = _tune.copyWith(
      stationSnapshot: _studioController.stationById(_tune.presetId),
    );
    _recomputeReadiness();
    _notify();
  }

  void _onStudioRolledBack() {
    final curId = _tune.presetId;
    if (_studioController.containsStationId(curId)) {
      _tune = _tune.copyWith(
        stationSnapshot: _studioController.stationById(curId),
      );
    } else {
      final fallback = _studioController.stations.first;
      _tune = _tune.copyWith(presetId: fallback.id, stationSnapshot: fallback);
    }
    _recomputeReadiness();
    _notify();
  }

  void _onStudioStationUpdated(FmStation updated) {
    if (_tune.presetId == updated.id) {
      if (_tune.station.stationRevision != updated.stationRevision) _clearCompleted();
      final oldPalette = _tune.station.palette;
      _tune = _tune.copyWith(stationSnapshot: updated);
      _snap.applyPaletteTransition(oldPalette, updated.palette);
      _previousStationId = null;
    }
    _recomputeReadiness();
    _notify();
  }

  void _onStudioStationDeleted(String deletedId, FmStation fallback) {
    if (_tune.presetId == deletedId) {
      _clearPendingStartAfterCooldown();
      _tune = _tune.copyWith(presetId: fallback.id, stationSnapshot: fallback);
    }
    _recomputeReadiness();
    _notify();
  }

  void _onStudioLyricSaved(LyricDraft draft) {
    if (_tune.activeLyricId == draft.id) {
      _tune = _tune.copyWith(customLyrics: draft.rawLyrics);
    }
    if (_intent.pinnedLyricId == draft.id && activeTake?.lyricRevision != draft.revision) {
      _clearCompleted();
    }
    _notify();
  }

  void _onStudioLyricDeleted(String deletedId) {
    final hadActiveOrPinned =
        _tune.activeLyricId == deletedId || _intent.pinnedLyricId == deletedId;
    final curSegId = _snap.segmentId.trim();
    final isActiveSession =
        _snap.isPlaying || _snap.isPaused || _snap.isGenerating;
    final wasPinnedPlayingSession =
        _intent.pinnedLyricId == deletedId && isActiveSession;
    final matchesActiveLocalTrack =
        isActiveSession &&
        (activeTake?.lyricId == deletedId ||
            _favoritesState.favorites.any(
              (f) => f.id == _snap.playingFavoriteId && f.lyricId == deletedId,
            ) ||
            _history.recentTracks.any(
              (c) => c.id == _snap.playingCachedId && c.lyricId == deletedId,
            ));
    if (wasPinnedPlayingSession || matchesActiveLocalTrack) {
      if (curSegId.isNotEmpty) {
        final deletingSnap = _deletingLyricDraftSnapshots[deletedId];
        if (!_frozenLyricTitlesBySegmentId.containsKey(curSegId)) {
          final snapTitle = deletingSnap?.title.trim() ?? '';
          final activeTitle = activeTake?.title.trim() ?? '';
          final fallbackTitle = snapTitle.isNotEmpty
              ? snapTitle
              : activeTitle;
          if (fallbackTitle.isNotEmpty) {
            _rememberFrozenLyricTitle(curSegId, fallbackTitle);
          }
        }
        final existingTakeLyrics = activeTake?.lyricsSnapshot.trim() ?? '';
        final lyricsToFreeze =
            existingTakeLyrics.isNotEmpty
                ? activeTake!.lyricsSnapshot
                : (deletingSnap?.rawLyrics ?? '');
        if (lyricsToFreeze.trim().isNotEmpty) {
          _frozenDeletedLyrics = (segmentId: curSegId, lyrics: lyricsToFreeze);
        }
      }
    }
    if (wasPinnedPlayingSession) {
      _unlockCurrentTrackInPlace(clearActiveTakeIfIdle: false);
    } else if (_intent.pinnedLyricId == deletedId) {
      _activeTakeId = null;
      _intent = const FreeRadioIntent();
    }
    if (_intent.queuedNextLyricId == deletedId) _clearQueuedLyric();
    _poolMutationSeq[deletedId] = (_poolMutationSeq[deletedId] ?? 0) + 1;
    _invalidateQueuedTracksForLyric(deletedId);
    if (hadActiveOrPinned) {
      _clearPendingStartAfterCooldown();
      _tune = _tune.copyWith(customLyrics: '', clearActiveLyricId: true);
      if (!wasPinnedPlayingSession &&
          !matchesActiveLocalTrack &&
          _snap.segmentId.isNotEmpty) {
        _takeRegistry.failPendingForSegment(_snap.segmentId);
      }
    }
    _seeds.clearLyricId(deletedId);
    _recomputeReadiness();
    _notify();
  }

  void _syncStationPresetIfMatched(String resolvedPresetId) {
    if (resolvedPresetId.isEmpty || resolvedPresetId == 'favorite') return;
    final matched = _studioController.findById(resolvedPresetId);
    if (matched != null && matched.id != _tune.presetId) {
      final oldPalette = _tune.station.palette;
      _tune = _tune.copyWith(presetId: matched.id, stationSnapshot: matched);
      _snap.applyPaletteTransition(oldPalette, matched.palette);
    }
  }

  /// Subscribes to native music events, loads saved WAV favorites + session
  /// resume history, and syncs live state from the process-level host.
  Future<void> activate({int engineGeneration = 0}) async {
    if (_disposed || _active) return;
    _active = true;
    _activeEngineGeneration = engineGeneration;
    _warmup.invalidate();
    final activateGen = _reattach.beginActivate();
    _history.resetResumeDismissal();
    _continuation.clearExplicitlyStopped();
    final gen = ++_opGen;
    _eventSub ??= bridge.musicEvents().listen(_onMusicEvent, onError: (_) {});
    try {
      await Future.wait([
        loadStudio(expectedGen: gen),
        loadFavorites(expectedGen: gen),
        loadSessionHistory(expectedGen: gen),
        _loadCapabilities(),
        _syncStateFromNative(gen),
      ]);
    } finally {
      _reattach.finishActivate(activateGen);
    }
    if (_disposed || gen != _opGen) return;
    final captured = _reattach.takeActivateSnapshot();
    _eventApplier.restoreSessionFromSnapshot(
      captured.snapshot,
      presetIdOverride: captured.presetId,
    );
    _applyResumeCandidateIfIdle();
    _warmup.cancel();
    _recomputeReadiness();
    _triggerWarmup();
    _notify();
  }

  Future<void> _loadCapabilities() async {
    final capGen = _activeEngineGeneration;
    MusicCapabilities next = MusicCapabilities.defaultAllNpu;
    try { next = (await bridge.musicGetCapabilities()) ?? MusicCapabilities.defaultAllNpu; } catch (_) {}
    if (_disposed || !_active || capGen != _activeEngineGeneration) return;
    if (next != _capabilities) { _capabilities = next; _notify(); }
  }

  void _reconcileSeedFloor() {
    _seeds.setNextSeed(
      RadioPlaybackTracker.advanceSeedPast(_seeds.nextSeed, [
        ..._favoritesState.favorites.map((f) => f.seed),
        ..._history.recentTracks.map((t) => t.seed),
      ]),
    );
  }

  /// Loads the persistent 5-track LRU session cache & resume cursor.
  Future<void> loadSessionHistory({
    int? expectedGen,
    int? expectedSessionEpoch,
  }) async {
    try {
      final history = await bridge.musicGetSessionHistory();
      if (_disposed ||
          (expectedGen != null && expectedGen != _opGen) ||
          (expectedSessionEpoch != null &&
              expectedSessionEpoch != _sessionEpoch)) {
        return;
      }
      final prevIds = _history.recentTracks.map((t) => t.id).join(',');
      final nextIds = history.tracks.map((t) => t.id).join(',');
      _history.replaceHistory(history);
      if (prevIds != nextIds) _replay.clearFailedStages();
      _hydrateTakesAndReadiness();
      for (final track in history.tracks) {
        _commitPendingFavoritesForSegment(track.id, isRetry: true);
      }
      _reconcileSeedFloor();
      _applyResumeCandidateIfIdle();
      _notify();
    } catch (_) {
      // Best-effort session history read.
    }
  }

  void _applyResumeCandidateIfIdle() {
    final applied = _history.applyResumeCandidateIfIdle(
      isIdle: _snap.isIdle,
      hasActivePlayback:
          _snap.playingFavoriteId != null ||
          _snap.playingCachedId != null ||
          _continuation.continuousRadioActive,
    );
    if (applied == null) return;
    _snap.applyResumeCursor(
      positionMs: applied.positionMs,
      durationMs: applied.track.durationMs,
    );
  }

  void onEngineGenerationChanged(int engineGeneration) {
    if (_disposed || !_active || engineGeneration == _activeEngineGeneration) {
      return;
    }
    _activeEngineGeneration = engineGeneration;
    _capabilities = MusicCapabilities.defaultAllNpu;
    _warmup.invalidate();
    _warmup.cancel();
    _notify();
    unawaited(_loadCapabilities());
    _triggerWarmup();
  }

  Future<void> deactivate() async {
    if (_disposed || !_active) return;
    _active = false;
    _activeEngineGeneration = -1;
    _warmup.invalidate();
    _reattach.resetForDeactivate();
    _history.resetForDeactivate();
    _loadingCachedTrackOpGen = null;
    _warmup.cancel();
    _bumpOpGen();
    _continuation.onStop();
    unawaited(_asyncQueue.cancel(reason: 'deactivate'));
    _favoritesState.clearBanner();
    final sub = _eventSub;
    _eventSub = null;
    if (sub != null) unawaited(sub.cancel());
    if (_intent is FreeRadioIntent) _intent = const FreeRadioIntent();
    _resetToIdleSnapshot(clearError: true);
    _notify();
    await bridge.musicStop();
  }

  Future<void> setActive(bool nextActive) =>
      nextActive ? activate() : deactivate();

  Future<MusicPlaybackEvent?> _syncStateFromNative(int gen) async {
    final snapshot = await bridge.musicGetState();
    if (_disposed || !_active || gen != _opGen || snapshot == null) return null;
    final isOneShot = snapshot.remoteAction != null;
    if (!_reattach.acceptInitialSnapshot(snapshot, isOneShot: isOneShot)) {
      return null;
    }
    _eventApplier.applyEvent(snapshot);
    if (!isOneShot) {
      _reattach.recordActivateEvent(snapshot, eligible: _isStandardRadioMode);
      _reattach.completeInitialSnapshot();
    }
    _notify();
    return snapshot;
  }

  Future<void> loadFavorites({int? expectedGen}) async {
    final prevFavIds = _favoritesState.favorites.map((f) => f.id).join(',');
    await _favoritesController.loadFavorites(
      isStale: expectedGen == null ? null : () => expectedGen != _opGen,
    );
    if (_disposed || (expectedGen != null && expectedGen != _opGen)) return;
    final nextFavIds = _favoritesState.favorites.map((f) => f.id).join(',');
    if (prevFavIds != nextFavIds) _replay.clearFailedStages();
    _hydrateTakesAndReadiness();
    _reconcileSeedFloor();
  }

  Future<void> loadStudio({int? expectedGen}) async {
    await _studioController.loadStudio();
    if (_disposed || (expectedGen != null && expectedGen != _opGen)) return;
  }

  Future<void> _pauseBufferingWait() async {
    final gen = _bumpOpGen();
    _clearResumeAck();
    _continuation.onPauseBufferingWait();
    _snap.pauseNow();
    _earlySkip.clearPendingSkip();
    _notify();
    await bridge.musicPause();
    if (_disposed || gen != _opGen) return;
  }

  void _setPendingStartAfterCooldown(int opGen, {int? seedOverride}) {
    _pendingStartAfterCooldownOpGen = opGen;
    _pendingStartAfterCooldownSeedOverride = seedOverride;
  }

  void _clearPendingStartAfterCooldown() {
    _pendingStartAfterCooldownOpGen = null;
    _pendingStartAfterCooldownSeedOverride = null;
  }

  void _consumePendingStartAfterCooldown() {
    if (_disposed ||
        !_snap.isIdle ||
        _pendingStartAfterCooldownOpGen != _opGen) {
      _clearPendingStartAfterCooldown();
      return;
    }
    final pendingSeed = _pendingStartAfterCooldownSeedOverride;
    _clearPendingStartAfterCooldown();
    final gen = _bumpOpGen();
    _clearResumeAck();
    if (_intent is LockedLyricIntent) {
      _continuation.disableContinuousRadio();
      unawaited(
        _startNewSegment(gen, seedOverride: pendingSeed),
      );
      return;
    }
    _continuation.onBeginContinuousPlay();
    unawaited(_startNewSegment(gen, seedOverride: pendingSeed));
  }

  /// Zero-prompt primary transport toggle.
  Future<void> togglePlayPause() async {
    if (_disposed) return;
    switch (_snap.state) {
      case MusicPlaybackState.idle:
      case MusicPlaybackState.error:
        if (_intent case final LockedLyricIntent l) {
          if (_snap.isIdle && l.completed) {
            var replay = activeTake;
            if (replay != null && !replay.isPlayable) {
              final gen = _opGen;
              await loadSessionHistory(expectedGen: gen);
              if (_disposed || gen != _opGen) return;
              replay = activeTake;
            }
            if (replay != null && replay.isPlayable) {
              _clearPendingStartAfterCooldown();
              _intent = l.withCompleted(false);
              await selectTake(replay.takeId);
              return;
            }
          }
          if (_snap.isIdle && !allowAutoPrebuffer) {
            _setPendingStartAfterCooldown(_bumpOpGen());
            _continuation.clearExplicitlyStopped();
            _notify();
            return;
          }
          _clearPendingStartAfterCooldown();
          _clearCompleted();
          final gen = _bumpOpGen();
          _clearResumeAck();
          _continuation.disableContinuousRadio();
          await _startNewSegment(gen);
          return;
        }
        if (_snap.isIdle && waitingForLatePrebuffer) {
          await _pauseBufferingWait();
          return;
        }
        final resume = _snap.isIdle ? _history.resumeCandidate : null;
        if (resume != null) {
          _clearPendingStartAfterCooldown();
          await playCachedTrack(
            resume.id,
            startPositionMs: _history.resumePositionMs,
            resumeRadioAfter: true,
          );
          return;
        }
        final instantSlot = _snap.isIdle
            ? _endless.pickInstantLocalSlot()
            : null;
        if (instantSlot != null && instantSlot.track != null) {
          _clearPendingStartAfterCooldown();
          await _endless.startLocalRadioSlot(
            instantSlot.track!,
            resumeRadioAfter: true,
          );
          return;
        }
        if (_snap.isIdle && !allowAutoPrebuffer) {
          _setPendingStartAfterCooldown(_bumpOpGen());
          _continuation.clearExplicitlyStopped();
          _notify();
          return;
        }
        _clearPendingStartAfterCooldown();
        final gen = _bumpOpGen();
        _clearResumeAck();
        _continuation.onBeginContinuousPlay();
        await _startNewSegment(gen);
      case MusicPlaybackState.playing:
        final gen = _bumpOpGen();
        _clearResumeAck();
        _continuation.onPauseActivePlayback();
        _snap.pauseNow();
        _notify();
        await bridge.musicPause();
        if (_disposed || gen != _opGen) return;
      case MusicPlaybackState.paused:
        await _resumeFromPaused();
      case MusicPlaybackState.generating:
        final gen = _bumpOpGen();
        _continuation.disableContinuousRadio();
        await _stopInternal(gen, clearError: true);
        if (_disposed || gen != _opGen) return;
        _notify();
    }
  }

  Future<bool> _resumePendingOrPausedReady(
    int gen, {
    required bool isRemotePlay,
  }) async {
    final readyPausedId = _asyncQueue.pausedReadySegmentId;
    if (readyPausedId != null &&
        !_isRevokedSegmentId(readyPausedId) &&
        _snap.playingFavoriteId == null) {
      final readyTrack = _endless
          .buildUnifiedCatalog()
          .where((t) => t.id == readyPausedId)
          .firstOrNull;
      if (readyTrack != null &&
          !_isBackgroundLyricRevoked(readyTrack.lyricId)) {
        _asyncQueue.clearPausedReadySegmentId(readyPausedId);
        _asyncQueue.clearWaitingResumeForCommit();
        _continuation.onBeginContinuousPlay();
        await playCachedTrack(
          readyPausedId,
          startPositionMs: 0,
          resumeRadioAfter: true,
          preserveBackgroundQueue: true,
        );
        return true;
      }
      _asyncQueue.clearPausedReadySegmentId(readyPausedId);
    }
    if (_replay.ready && _snap.playingFavoriteId == null) {
      final stagedId = _replay.trackId;
      if (stagedId != null &&
          stagedId.isNotEmpty &&
          !_isRevokedSegmentId(stagedId)) {
        _asyncQueue.clearWaitingResumeForCommit();
        _continuation.onBeginContinuousPlay();
        await playCachedTrack(
          stagedId,
          startPositionMs: 0,
          resumeRadioAfter: true,
          preserveBackgroundQueue: true,
        );
        return true;
      }
    }
    if (_asyncQueue.isCommitting || _replay.loading) {
      _asyncQueue.markWaitingResumeForCommit();
      _continuation.onResumeBufferingWait();
      _snap.state = MusicPlaybackState.generating;
      _notify();
      return true;
    }
    if (!isRemotePlay) return false;
    if (_asyncQueue.isProducing) {
      _asyncQueue.markWaitingResumeForCommit();
      _continuation.onResumeBufferingWait();
      _snap.state = MusicPlaybackState.generating;
      _notify();
      return true;
    }
    return false;
  }

  Future<void> _resumeFromPaused() async {
    final gen = _bumpOpGen();
    _continuation.clearExplicitlyStopped();
    if (_intent is LockedLyricIntent) {
      _continuation.disableContinuousRadio();
      _snap.state = MusicPlaybackState.playing;
      _notify();
      await bridge.musicResume();
      return;
    }
    if (_continuation.bufferingPaused) {
      if (await _resumePendingOrPausedReady(gen, isRemotePlay: false)) {
        return;
      }
      final isIdleThermalResume =
          _asyncQueue.waitingThermalRecovery &&
          !_replay.ready &&
          !_asyncQueue.isProducing;
      if (_continuation.shouldStartFreshOnBufferingResume(
        waitingThermalRecovery: _asyncQueue.waitingThermalRecovery,
        bufferedNext: _replay.ready,
        prebuffering: _asyncQueue.isProducing,
        allowAutoPrebuffer: allowAutoPrebuffer,
        isPlayingFavorite: _snap.playingFavoriteId != null,
      )) {
        _continuation.onBeginContinuousPlay();
        await _startNewSegment(gen);
        return;
      }
      _resumeAckGate.begin();
      _continuation.onResumeBufferingWait();
      if (_asyncQueue.isProducing) {
        _asyncQueue.markWaitingResumeForCommit();
      }
      _snap.state = isIdleThermalResume
          ? MusicPlaybackState.idle
          : (_replay.ready || _asyncQueue.isProducing)
          ? MusicPlaybackState.generating
          : MusicPlaybackState.playing;
      _notify();
      final floor = await bridge.musicResume();
      if (_disposed || gen != _opGen || !_resumeAckGate.awaitingAck) {
        _resumeAckGate.clearPending();
        return;
      }
      final queued = _resumeAckGate.settle(
        floor: floor,
        lastStateEventSeq: _reattach.lastStateEventSeq,
      );
      for (final queuedEvent in queued) {
        if (_disposed || gen != _opGen) break;
        _eventApplier.processMusicEvent(queuedEvent, fromReplay: true);
      }
      if (!_disposed && gen == _opGen) {
        _asyncQueue.ensureProducing();
        _notify();
      }
      return;
    }
    if (_isBenchmarkSegmentActive) {
      _continuation.disableContinuousRadio();
      _snap.state = MusicPlaybackState.playing;
      _notify();
      await bridge.musicResume();
      return;
    }
    final continueRadio = _continueRadio;
    _continuation.onResumeActivePlayback(
      isPlayingFavorite: !continueRadio && _snap.playingFavoriteId != null,
      authoritativeContinuousRadio: continueRadio
          ? true
          : _replay.authoritativeContinuousRadio,
    );
    _snap.state = MusicPlaybackState.playing;
    _notify();
    await bridge.musicResume();
    if (_disposed || gen != _opGen) return;
    _asyncQueue.ensureProducing();
    _notify();
  }

  Future<bool> seekToMs(int positionMs) async {
    if (_disposed || _snap.isGenerating || isLoadingCachedTrack) return false;
    final maxMs = seekableMs;
    if (maxMs <= 0) return false;
    _reattach.completeInitialSnapshot();
    final clamped = positionMs.clamp(0, maxMs);
    _snap.applySeek(clamped);
    if (_snap.isIdle) _history.updateResumePosition(clamped);
    _notify();
    return bridge.musicSeek(clamped);
  }

  Future<void> skipPrevious() async {
    if (_disposed) return;
    if (_snap.positionMs > 3000) {
      await seekToMs(0);
      return;
    }
    if (_intent is LockedLyricIntent) {
      final gen = _opGen;
      if (!await _refreshTakeCacheIfNeeded() || _disposed || !_active || _opGen != gen) return;
      final prev = _takeRegistry.previousTake(activeTake?.takeId ?? _snap.segmentId);
      if (prev != null) {
        await selectTake(prev.takeId);
      } else if (_snap.positionMs > 0) {
        await seekToMs(0);
      }
      return;
    }
    final gen = _opGen;
    await loadSessionHistory(expectedGen: gen);
    if (_disposed || gen != _opGen) return;
    final curId =
        _snap.playingCachedId ??
        (_snap.isIdle ? _history.resumeCandidate?.id : null) ??
        _snap.segmentId;
    final prevTrack = _history.resolvePreviousTrack(curId);
    if (prevTrack == null) {
      if (_snap.positionMs > 0) await seekToMs(0);
      return;
    }
    unawaited(
      bridge.musicRecordTrackFeedback(
        id: prevTrack.id,
        source: 'cached',
        event: 'replay',
      ),
    );
    await playCachedTrack(prevTrack.id, startPositionMs: 0);
  }

  void _applyLocalStartMode({
    required String nextId,
    required bool resumeRadioAfter,
    required bool preserveLockedMode,
    required String? takeId,
  }) {
    if (_snap.segmentId.isNotEmpty && _snap.segmentId != nextId) {
      _takeRegistry.failPendingForSegment(_snap.segmentId);
    }
    if (resumeRadioAfter) {
      if (_intent is! FreeRadioIntent) _intent = const FreeRadioIntent();
      _activeTakeId = null;
      _continuation.onBeginContinuousPlay();
      return;
    }
    if (!preserveLockedMode) {
      if (_intent is LockedLyricIntent) _tune = _tune.copyWith(customLyrics: '', clearActiveLyricId: true);
      _intent = const LocalPreviewIntent();
    }
    _activeTakeId = takeId;
    _continuation.onFavoriteStart();
  }

  String? get _activeCachedTrackId => _snap.isSessionActive
      ? (_snap.playingCachedId ?? (_replay.activeTrackSource == 'cached' && _snap.segmentId.isNotEmpty ? _snap.segmentId : null))
      : null;

  String? get _activeFavoriteTrackId {
    if (!_snap.isSessionActive) return null;
    final direct = _snap.playingFavoriteId ?? (_replay.activeTrackSource == 'favorite' && _snap.segmentId.isNotEmpty ? _snap.segmentId : null);
    if (direct != null && direct.isNotEmpty) return direct;
    final cid = _activeCachedTrackId;
    return cid == null ? null : _favoritesState.favoriteIdForSegment(cid);
  }

  List<StationPlaylistEntry> stationPlaylistEntries([String? stationId]) {
    final target = (stationId != null && stationId.trim().isNotEmpty) ? stationId.trim() : _tune.presetId;
    final fid = _activeFavoriteTrackId;
    final cid = _activeCachedTrackId;
    final fav = fid == null ? null : _favoritesState.favorites.where((f) => f.id == fid).firstOrNull;
    final cached = cid == null ? null : _history.findById(cid);
    final take = activeTake;
    final lyricId = take?.lyricId ?? activeTrackLyricDraft?.id;
    return buildStationPlaylist(
      stationId: target, favorites: _favoritesState.favorites, recentTracks: _history.recentTracks,
      isUnplayedCached: _asyncQueue.isUnplayedFresh, hasActiveTrack: _snap.isSessionActive,
      activeStationId: fav?.presetId ?? cached?.presetId ?? _tune.presetId, isBenchmarkActive: _isBenchmarkSegmentActive,
      playingFavoriteId: fid, playingCachedId: cid, activeSegmentId: _snap.segmentId,
      activeCanonicalId: take?.canonicalId, activeTitle: activeTrackFrozenTitle ?? take?.title ?? activeTrackLyricDraft?.title,
      activeDurationMs: _snap.durationMs, activeBpm: take?.bpm ?? _tune.effectiveBpm, activeLyricId: lyricId,
      activeIsVocal: (lyricId?.isNotEmpty ?? false) || (activeTrackLyrics?.trim().isNotEmpty ?? false),
      activeIsPlaying: _snap.isPlaying, activeIsGenerating: _snap.isGenerating,
      activeFavoriteStatus: take != null ? favoriteStatusFor(take.takeId) : (isCurrentSegmentFavorited ? TakeFavoriteStatus.saved : TakeFavoriteStatus.notFavorited),
    );
  }

  Future<bool> playOrToggleCachedTrack(String id, {bool resumeRadioAfter = true}) async {
    if (_disposed || id.trim().isEmpty) return false;
    if (_activeCachedTrackId == id && (_snap.isPlaying || _snap.isPaused)) { await togglePlayPause(); return !_disposed; }
    return _history.findById(id) == null ? false : playCachedTrack(id, resumeRadioAfter: resumeRadioAfter, fallbackToFreshOnFailure: false);
  }

  Future<bool> playOrToggleStationEntry(StationPlaylistEntry entry) async {
    if (_disposed) return false;
    final fid = _activeFavoriteTrackId, cid = _activeCachedTrackId, seg = _snap.segmentId;
    final isActive = (entry.favoriteId != null && entry.favoriteId!.isNotEmpty && fid == entry.favoriteId) ||
        (entry.cachedTrackId != null && entry.cachedTrackId!.isNotEmpty && cid == entry.cachedTrackId) ||
        (!_snap.isIdle && fid == null && cid == null && seg.isNotEmpty &&
            (entry.liveSegmentId == seg || entry.cachedTrackId == seg || entry.favoriteId == seg ||
                (entry.canonicalId.isNotEmpty && activeTake?.canonicalId == entry.canonicalId)));
    if (isActive) {
      if (_snap.isGenerating) return true;
      if (_snap.isPlaying || _snap.isPaused) { await togglePlayPause(); return !_disposed; }
    }
    if (entry.favoriteId != null && entry.favoriteId!.isNotEmpty && _favoritesState.favorites.any((f) => f.id == entry.favoriteId)) {
      return playFavorite(entry.favoriteId!, resumeRadioAfter: true, fallbackToFreshOnFailure: false);
    }
    if (entry.cachedTrackId != null && entry.cachedTrackId!.isNotEmpty && _history.findById(entry.cachedTrackId!) != null) {
      return playCachedTrack(entry.cachedTrackId!, resumeRadioAfter: true, fallbackToFreshOnFailure: false);
    }
    return false;
  }

  /// Uses non-blank [fallbackTitle], else non-blank [entry.title], else `_tune.presetId` for untaked live clips.
  Future<bool> toggleStationEntryFavorite(StationPlaylistEntry entry, {String? fallbackTitle}) async {
    if (_disposed) return false;
    final liveFav = _favoritesState.favorites.where((f) =>
      (entry.favoriteId != null && entry.favoriteId!.isNotEmpty && f.id == entry.favoriteId) ||
      (entry.canonicalId.isNotEmpty && f.canonicalId == entry.canonicalId)).firstOrNull;
    if (liveFav != null) return deleteFavorite(liveFav.id);
    if (entry.source == StationPlaylistEntrySource.live) {
      if (entry.liveSegmentId == null || entry.liveSegmentId!.isEmpty || entry.liveSegmentId != _snap.segmentId || _snap.isIdle) return false;
      if (activeTake != null) {
        final st = await requestFavoriteTake(activeTake!.takeId);
        return st == TakeFavoriteStatus.saved || st == TakeFavoriteStatus.pendingEof;
      }
      final t = (fallbackTitle ?? '').trim().isNotEmpty ? fallbackTitle!.trim() : entry.title.trim();
      return saveCurrentClip(title: t.isNotEmpty ? t : _tune.presetId);
    }
    return (entry.cachedTrackId != null && entry.cachedTrackId!.isNotEmpty) ? promoteCachedToFavorite(entry.cachedTrackId!) : false;
  }

  Future<bool> playCachedTrack(
    String id, {
    int startPositionMs = 0,
    bool resumeRadioAfter = false,
    bool fallbackToFreshOnFailure = true,
    bool preserveLockedMode = false,
    String? activeTakeIdOverride,
    bool preserveBackgroundQueue = false,
  }) async {
    if (_disposed || id.trim().isEmpty) return false;
    final cached = _history.findById(id);
    _history.recordPreviousTrack(
      _snap.playingCachedId ?? (!_snap.isIdle ? _snap.segmentId : null),
      nextId: id,
    );
    _benchmark.clear();
    final gen = _bumpOpGen();
    final loadGen = ++_loadingCachedTrackSeq;
    _loadingCachedTrackOpGen = loadGen;
    _warmup.cancel();
    if (!preserveBackgroundQueue) {
      unawaited(_asyncQueue.cancel(reason: 'play_cached'));
    }
    _clearBufferState(clearAsyncQueue: !preserveBackgroundQueue);
    _history.clearResumeCandidate();
    _continuation.clearExplicitlyStopped();
    _applyLocalStartMode(
      nextId: id,
      resumeRadioAfter: resumeRadioAfter,
      preserveLockedMode: preserveLockedMode,
      takeId: activeTakeIdOverride ?? _takeRegistry.takeById(id)?.takeId,
    );
    final clampedStart = cached != null && cached.durationMs > 0
        ? startPositionMs.clamp(0, cached.durationMs)
        : (startPositionMs < 0 ? 0 : startPositionMs);
    _snap.beginCachedTrack(
      id: id,
      startPositionMs: clampedStart,
      cachedDurationMs: cached?.durationMs ?? 0,
    );
    _replay.beginLocalStart('cached');
    _endless.lastLocalStartErrorCode = null;
    _clearCompleted();
    final turnAtStart = _tracker.playTurnId;
    _notify();
    try {
      final res = await bridge.musicPlayCachedTrack(
        id,
        startPositionMs: clampedStart,
        continuousRadio: resumeRadioAfter,
      );
      if (_disposed || gen != _opGen) return false;
      if (!res.ok) {
        _endless.lastLocalStartErrorCode = res.code;
        _continuation.clearNpuReleased();
        _activeTakeId = null;
        if (resumeRadioAfter &&
            fallbackToFreshOnFailure &&
            !EndlessRadioScheduler.isLocalStartSupersededCode(res.code)) {
          _snap.playingCachedId = null;
          if (allowAutoPrebuffer) {
            await _startNewSegment(gen);
          } else {
            _snap.state = MusicPlaybackState.idle;
            _notify();
          }
          return false;
        }
        _snap.applyTrackOpenFailure(code: res.code, isCached: true);
        _notify();
        return false;
      }
      if (cached != null && _tracker.playTurnId == turnAtStart) {
        _eventApplier.expectInitialInstanceFor(id);
        final isFreshProduction = _asyncQueue.consumeUnplayedFresh(id);
        _tracker.beginTurn(
          canonicalId: cached.toCatalogTrack().canonicalId,
          isReplay: !isFreshProduction,
        );
      }
      if (cached != null) {
        _history.promoteTrackToFront(cached, positionMs: clampedStart);
      }
      if (resumeRadioAfter) {
        _asyncQueue.resetForForegroundStart();
        _endless.scheduleNextForCurrentTurn(id);
      }
      return true;
    } finally {
      if (_loadingCachedTrackOpGen == loadGen) _loadingCachedTrackOpGen = null;
    }
  }

  Future<bool> promoteCachedToFavorite(String id) async {
    final ok = await _favoritesController.promoteCached(id);
    if (ok && !_disposed) {
      await loadSessionHistory();
      _reconcileSeedFloor();
    }
    return ok;
  }

  Future<void> handoffPrebufferedNext() =>
      _skipCoordinator.handoffPrebufferedNext();

  Future<void> skipNext() => _skipCoordinator.skipNext();

  Future<void> selectPreset(String presetId) => selectStation(presetId);

  void _onStationSwitching(
    String prevPresetId,
    String nextPresetId, {
    bool recordPreviousStation = true,
  }) {
    if (nextPresetId == prevPresetId) return;
    if (recordPreviousStation) _previousStationId = prevPresetId;
    if (_intent case final FreeRadioIntent f) {
      _intent = FreeRadioIntent(continueRadioAfterCurrentTrack: f.continueRadioAfterCurrentTrack);
    } else {
      _clearCompleted();
    }
    final epoch = _bumpSessionEpoch();
    _clearPendingStartAfterCooldown();
    _lastCompiledWasPoolVocal = false;
    _revokedSegmentLyricIds.clear();
    _endless.resetRunwayState();
    _renderTimingBySeg.clear();
    _asyncQueue.clearLocalStateOnly();
    if (_snap.segmentId.isNotEmpty) {
      _takeRegistry.failPendingForSegment(_snap.segmentId);
    }
    _readiness.clearColdIntro();
    unawaited(bridge.musicCancelBackgroundJob(minSessionEpoch: epoch));
  }

  Future<void> selectStation(
    String stationId, {
    bool? startImmediately,
    bool recordPreviousStation = true,
  }) async {
    if (_disposed) return;
    final nextStation = _studioController.stationById(stationId);
    final isLocked = _intent is LockedLyricIntent;
    final pinned = isLocked ? pinnedLyric : null;
    final keepInst = !isLocked && _intent.explicitInstrumental && nextStation.id == _tune.presetId;
    await applyTune(
      MusicTuneConfig(
        presetId: nextStation.id,
        stationSnapshot: nextStation,
        customLyrics: pinned?.rawLyrics ?? (keepInst ? '' : null),
        activeLyricId: pinned?.id,
        durationSecs: _tune.durationSecs,
        renderMode: _tune.renderMode,
      ),
      startImmediately: startImmediately ?? false,
      allowLocalInstantOpen:
          !isLocked && stationReadiness(nextStation.id) == StationReadiness.ready,
      recordPreviousStation: recordPreviousStation,
    );
  }

  Future<void> lockLyric(
    String lyricId, {
    bool startImmediately = true,
    MusicTuneConfig? baseTune,
    String? requestedLyricId,
  }) async {
    if (_disposed) return;
    final draft = _studioController.lyricById(lyricId);
    if (draft == null) return;
    final src = baseTune ?? _tune;
    if (src.presetId == _tune.presetId) _previousStationId = null;
    _intent = LockedLyricIntent(lyricId: draft.id);
    await applyTune(
      src.copyWith(customLyrics: draft.rawLyrics, activeLyricId: draft.id),
      startImmediately: startImmediately,
      requestedLyricId: requestedLyricId,
    );
  }

  Future<void> switchToInstrumentalRadio({bool startImmediately = false}) =>
      unlockLyricToRadio(startImmediately: startImmediately, explicitInstrumental: true);

  Future<void> unlockLyricToRadio({
    bool startImmediately = false,
    bool explicitInstrumental = false,
  }) async {
    if (_disposed) return;
    _activeTakeId = null;
    _intent = explicitInstrumental
        ? const FreeRadioIntent.instrumental()
        : FreeRadioIntent(queuedNextLyricId: _intent.queuedNextLyricId);
    await applyTune(
      explicitInstrumental
          ? _tune.copyWith(customLyrics: '', clearActiveLyricId: true)
          : _tune.copyWith(clearCustomLyrics: true, clearActiveLyricId: true),
      startImmediately: startImmediately,
    );
  }

  void _unlockCurrentTrackInPlace({required bool clearActiveTakeIfIdle}) {
    final active = _snap.isPlaying || _snap.isPaused || _snap.isGenerating;
    _intent = FreeRadioIntent(continueRadioAfterCurrentTrack: active);
    _tune = _tune.copyWith(clearCustomLyrics: true, clearActiveLyricId: true);
    if (active) {
      _continuation.onBeginContinuousPlay();
      if (_snap.isPlaying &&
          !_snap.isGenerating &&
          !_replay.loading &&
          !_continuation.explicitlyStopped) {
        _asyncQueue.ensureProducing();
      }
    } else if (clearActiveTakeIfIdle) {
      _activeTakeId = null;
    }
  }

  /// Toggles lyric lock for the currently active vocal track in-place without
  /// interrupting playback, stopping audio, or clearing active lyrics.
  Future<void> setCurrentLyricLockInPlace(bool locked) async {
    if (_disposed || _startingOpGen != null) return;
    if (!locked) {
      if (_intent is! LockedLyricIntent) return;
      _unlockCurrentTrackInPlace(clearActiveTakeIfIdle: false);
      _recomputeReadiness();
      _notify();
      return;
    }

    final draft =
        activeTrackLyricDraft ??
        _studioController.lyricById(_tune.activeLyricId);
    if (draft == null) return;
    final curSegId = _snap.segmentId.trim();
    if (curSegId.isNotEmpty &&
        !_frozenLyricTitlesBySegmentId.containsKey(curSegId)) {
      _rememberFrozenLyricTitle(curSegId, draft.title);
    }
    _intent = LockedLyricIntent(lyricId: draft.id);
    _tune = _tune.copyWith(customLyrics: draft.rawLyrics, activeLyricId: draft.id);
    _continuation.disableContinuousRadio();
    _earlySkip.clearPendingSkip();
    _earlySkip.clearPendingEarlySkip();
    _asyncQueue.clearWaitingResumeForCommit();
    if (_asyncQueue.isProducing) {
      unawaited(_asyncQueue.cancel(reason: 'lock_lyric_in_place'));
    }
    if (_replay.ready ||
        _replay.loading ||
        _replay.trackId != null ||
        _replay.handoffSegmentId != null) {
      _replay.cancelPendingStageForLock();
      unawaited(bridge.musicStageLocalNext(id: '', source: '', presetId: ''));
    }
    _recomputeReadiness();
    _notify();
  }

  bool _isRevokedSegmentId(String? segmentId) =>
      segmentId != null &&
      segmentId.isNotEmpty &&
      _revokedSegmentLyricIds.containsKey(segmentId);

  void _recordRevokedSegmentId(String? segmentId, String lyricId) {
    if (segmentId == null || segmentId.isEmpty) return;
    _revokedSegmentLyricIds[segmentId] = lyricId;
    while (_revokedSegmentLyricIds.length > _maxRevokedSegmentIds) {
      _revokedSegmentLyricIds.remove(_revokedSegmentLyricIds.keys.first);
    }
  }

  bool _handleRevokedSegmentStarted(String segId, String eventThermalLevel) {
    if (_revokedSegmentLyricIds.remove(segId) == null) return false;
    if (_intent is! FreeRadioIntent ||
        _snap.playingFavoriteId != null) {
      return false;
    }
    if (eventThermalLevel.isNotEmpty) _snap.thermalLevel = eventThermalLevel;
    if (_snap.isPaused ||
        _continuation.bufferingPaused ||
        _continuation.explicitlyStopped ||
        !_continuation.continuousRadioActive) {
      unawaited(_stopInternal(_bumpOpGen(), clearError: true).then((_) => _notify()));
      return true;
    }
    if (allowAutoPrebuffer) {
      unawaited(_startNewSegment(_bumpOpGen()));
    } else {
      final alt = _endless.pickInstantLocalSlot(extraExcludeId: segId);
      if (alt != null && alt.track != null) {
        unawaited(_endless.startLocalRadioSlot(alt.track!, resumeRadioAfter: true));
      } else {
        unawaited(_stopInternal(_bumpOpGen(), clearError: true).then((_) => _notify()));
      }
    }
    return true;
  }

  void _invalidateQueuedTracksForLyric(String lyricId) {
    _recentPoolLyricIds.remove(lyricId);
    final isActiveFreeRadio =
        _intent is FreeRadioIntent &&
        _snap.isPlaying &&
        _snap.playingFavoriteId == null;
    final catalog = _endless.buildUnifiedCatalog();
    final pausedReadyId = _asyncQueue.pausedReadySegmentId;
    if (pausedReadyId != null && pausedReadyId.isNotEmpty) {
      final t = catalog.where((c) => c.id == pausedReadyId).firstOrNull;
      if (t == null || t.lyricId == lyricId) {
        _recordRevokedSegmentId(pausedReadyId, lyricId);
        _asyncQueue.clearPausedReadySegmentId(pausedReadyId);
      }
    }
    final stagedId = _replay.trackId;
    if (stagedId != null &&
        stagedId.isNotEmpty &&
        (_replay.ready || _replay.loading)) {
      final t = catalog.where((c) => c.id == stagedId).firstOrNull;
      if (t == null || t.lyricId == lyricId) {
        _recordRevokedSegmentId(stagedId, lyricId);
        _replay.clearStagedOnly();
        unawaited(
          bridge.musicStageLocalNext(id: '', source: '', presetId: ''),
        );
        if (isActiveFreeRadio && _replay.handoffSegmentId == null) {
          final gen = _opGen;
          final segId = _snap.segmentId;
          unawaited(
            _endless.stageBestReplayIfEligible().then((staged) {
              if (staged || _disposed || gen != _opGen) return;
              if (_intent is! FreeRadioIntent ||
                  !_snap.isPlaying ||
                  _snap.playingFavoriteId != null ||
                  !_continuation.continuousRadioActive ||
                  _continuation.explicitlyStopped ||
                  _continuation.bufferingPaused ||
                  _replay.isBusy ||
                  _asyncQueue.isProducing ||
                  !allowAutoPrebuffer) {
                return;
              }
              _tracker.releaseScheduleTurn();
              final isLocalActive =
                  _snap.playingCachedId != null ||
                  _replay.activeTrackSource == 'cached' ||
                  _replay.activeTrackSource == 'favorite';
              if ((isLocalActive || _continuation.npuReleased) &&
                  segId.isNotEmpty) {
                _endless.scheduleNextForCurrentTurn(segId);
              }
            }),
          );
        } else if (_intent is FreeRadioIntent &&
            _snap.isPaused &&
            _snap.playingFavoriteId == null &&
            _replay.handoffSegmentId == null) {
          _tracker.releaseScheduleTurn();
        }
      }
    }
    final handoffId = _replay.handoffSegmentId;
    if (handoffId != null && handoffId.isNotEmpty) {
      final t = catalog.where((c) => c.id == handoffId).firstOrNull;
      if (t == null || t.lyricId == lyricId) {
        _recordRevokedSegmentId(handoffId, lyricId);
      }
    }
    if (_asyncQueue.activeJobMeta?.lyricId == lyricId) {
      final wasWaitingResume =
          _asyncQueue.isWaitingForResume && _snap.isGenerating;
      if (wasWaitingResume) {
        _asyncQueue.clearWaitingResumeForCommit();
        _snap.state = MusicPlaybackState.idle;
      }
      _recordRevokedSegmentId(_asyncQueue.activeSegmentId, lyricId);
      unawaited(_asyncQueue.cancel(reason: 'lyric_revoked'));
      final canRescheduleFreeRadio =
          _intent is FreeRadioIntent &&
          _snap.playingFavoriteId == null &&
          _continuation.continuousRadioActive &&
          !_continuation.bufferingPaused &&
          !_continuation.explicitlyStopped &&
          (_snap.isPlaying || _snap.isIdle);
      if (canRescheduleFreeRadio) {
        if (allowAutoPrebuffer) {
          _asyncQueue.ensureProducing(force: wasWaitingResume);
        } else if (_snap.isIdle) {
          final alt = _endless.pickInstantLocalSlot();
          if (alt != null && alt.track != null) {
            unawaited(
              _endless.startLocalRadioSlot(
                alt.track!,
                resumeRadioAfter: true,
                preserveBackgroundQueue: true,
              ),
            );
          } else {
            _asyncQueue.onThermalLevelChanged('normal', _snap.thermalLevel);
          }
        }
      }
    }
  }

  Future<bool> setLyricInRadioPool(String lyricId, bool inRadioPool) async {
    if (_disposed) return false;
    final seq = (_poolMutationSeq[lyricId] ?? 0) + 1;
    _poolMutationSeq[lyricId] = seq;
    final token = ++_nextPoolEnableToken;
    if (inRadioPool) {
      (_pendingPoolEnableTokens[lyricId] ??= <int>{}).add(token);
      var ok = false;
      try {
        ok = await _studioController.setLyricInRadioPool(lyricId, true);
        if (ok &&
            (_poolMutationSeq[lyricId] ?? 0) == seq &&
            !(_pendingPoolDisableTokens[lyricId]?.isNotEmpty ?? false)) {
          _revokedSegmentLyricIds.removeWhere((_, lid) => lid == lyricId);
        }
      } finally {
        final tokens = _pendingPoolEnableTokens[lyricId];
        tokens?.remove(token);
        if (tokens != null && tokens.isEmpty) {
          _pendingPoolEnableTokens.remove(lyricId);
        }
      }
      if (ok && !_disposed) {
        _recomputeReadiness();
        _notify();
      }
      return ok;
    }
    (_pendingPoolDisableTokens[lyricId] ??= <int>{}).add(token);
    _invalidateQueuedTracksForLyric(lyricId);
    var ok = false;
    try {
      ok = await _studioController.setLyricInRadioPool(lyricId, false);
    } finally {
      final tokens = _pendingPoolDisableTokens[lyricId];
      tokens?.remove(token);
      if (tokens != null && tokens.isEmpty) {
        _pendingPoolDisableTokens.remove(lyricId);
      }
      if (!ok &&
          (_pendingPoolDisableTokens[lyricId]?.isEmpty ?? true) &&
          _studioController.lyricById(lyricId)?.inRadioPool == true) {
        _revokedSegmentLyricIds.removeWhere((_, v) => v == lyricId);
      }
    }
    if (ok && !_disposed) {
      _recomputeReadiness();
      _notify();
    }
    return ok;
  }

  Future<bool> _refreshTakeCacheIfNeeded() async {
    final cur = _takeRegistry.takeById(activeTake?.takeId ?? _snap.segmentId);
    if (cur?.lyricId == null ||
        !_takeRegistry.takesForLyric(cur!.lyricId!, revision: cur.lyricRevision).any((t) => t.cachedTrackId == null)) {
      return true;
    }
    final gen = _opGen;
    await loadSessionHistory(expectedGen: gen);
    return !_disposed && _active && gen == _opGen && _intent is LockedLyricIntent;
  }

  Future<void> _advanceOrRerollLockedTake() async {
    if (_disposed || !_active || _intent is! LockedLyricIntent) return;
    final gen = _opGen;
    if (!await _refreshTakeCacheIfNeeded() || _disposed || !_active || _opGen != gen) return;
    var cursor = activeTake?.takeId ?? _snap.segmentId;
    while (true) {
      final next = _takeRegistry.nextTake(cursor);
      if (next == null) {
        await rerollLockedLyric();
        return;
      }
      final beforeGen = _opGen;
      if (await selectTake(next.takeId)) return;
      if (_disposed ||
          !_active ||
          _intent is! LockedLyricIntent ||
          _opGen != beforeGen + 1) {
        return;
      }
      cursor = next.takeId;
    }
  }

  Future<void> rerollLockedLyric() async {
    if (_intent case final LockedLyricIntent l when !_disposed) {
      _previousStationId = null;
      _intent = l.withCompleted(false);
      final gen = _bumpOpGen();
      _continuation.disableContinuousRadio();
      await _startNewSegment(gen);
    }
  }

  Future<bool> selectTake(String takeId) async {
    if (_disposed) return false;
    final take = _takeRegistry.takeById(takeId);
    if (take == null || !take.isPlayable) return false;
    final preserveLocked =
        _intent is LockedLyricIntent &&
        take.lyricId != null &&
        take.lyricId == _intent.pinnedLyricId;
    if (take.favoriteId?.isNotEmpty ?? false) {
      return playFavorite(
        take.favoriteId!,
        resumeRadioAfter: false,
        fallbackToFreshOnFailure: false,
        preserveLockedMode: preserveLocked,
        activeTakeIdOverride: take.takeId,
      );
    }
    return playCachedTrack(
      take.cachedTrackId!,
      startPositionMs: 0,
      resumeRadioAfter: false,
      fallbackToFreshOnFailure: false,
      preserveLockedMode: preserveLocked,
      activeTakeIdOverride: take.takeId,
    );
  }

  void enqueueLyricNext(String lyricId) {
    final trimmed = lyricId.trim();
    if (trimmed.isEmpty || _disposed) return;
    if (_intent case final FreeRadioIntent f) {
      _intent = f.withQueuedLyric(trimmed);
      _notify();
    }
  }

  Future<void> singLyricImmediately(String lyricId, {MusicTuneConfig? tune, bool lock = false}) async {
    if (_disposed) return;
    final initialDraft = _studioController.lyricById(lyricId);
    if (initialDraft == null) return;
    final initialRev = initialDraft.revision;
    final seqBefore = _poolMutationSeq[lyricId] ?? 0;
    final gen = _bumpOpGen();
    await cancelIntroPreparation();
    if (_disposed || gen != _opGen) return;
    final draft = _studioController.lyricById(lyricId);
    if (draft == null || draft.revision != initialRev) return;
    final beforeStartGen = _opGen;
    if (lock) {
      await lockLyric(lyricId, startImmediately: true, baseTune: tune, requestedLyricId: draft.id);
    } else {
      final src = tune ?? _tune;
      if (src.presetId == _tune.presetId) _previousStationId = null;
      _intent = const FreeRadioIntent(continueRadioAfterCurrentTrack: true);
      await applyTune(src.copyWith(clearCustomLyrics: true, clearActiveLyricId: true), startImmediately: true, requestedLyricId: draft.id);
    }
    final segId = _snap.segmentId;
    final latest = _studioController.lyricById(lyricId);
    if (!_disposed && _active && _opGen == beforeStartGen + 1 && _seeds.activeMeta?.lyricId == lyricId && _snap.segmentId == segId && _snap.state != MusicPlaybackState.idle && _snap.state != MusicPlaybackState.error && (_poolMutationSeq[lyricId] ?? 0) == seqBefore && latest != null && !latest.isBuiltIn && !latest.inRadioPool && latest.revision == initialRev) {
      final entry = _AutoPromo(lyricId, (_poolMutationSeq[lyricId] ?? 0) + 1);
      if (segId.isNotEmpty) _autoPromotedLyricBySegmentId[segId] = entry;
      final promoted = await setLyricInRadioPool(lyricId, true);
      entry.persisting = false;
      final owns = !_disposed && (_poolMutationSeq[lyricId] ?? 0) == entry.seq;
      if (!promoted || !owns || entry.failed || (_snap.isPlaying && _snap.segmentId == segId)) {
        if (_autoPromotedLyricBySegmentId[segId] == entry) _autoPromotedLyricBySegmentId.remove(segId);
        if (promoted && owns && entry.failed) unawaited(setLyricInRadioPool(lyricId, false));
      }
    }
  }

  Future<bool> prepareColdStationIntro(String stationId) async {
    if (_disposed || !allowAutoPrebuffer) return false;
    final st = _studioController.findById(stationId);
    if (st == null) return false;
    final epoch = _bumpSessionEpoch();
    final seed = _seeds.allocateSeed();
    final segId = generateSecureStudioId('intro_');
    final jobId = generateSecureStudioId('job_');
    final rawIntroSecs = _capabilities.recommendedSegmentMs > 0
        ? _capabilities.recommendedSegmentMs / 1000.0
        : kDefaultMusicSegmentDurationSecs;
    final maxSecs = _capabilities.maxDurationMs > 0
        ? _capabilities.maxDurationMs / 1000.0
        : 120.0;
    final introDurationSecs = rawIntroSecs.clamp(2.0, maxSecs);
    final plan = MusicPromptCompiler.compile(
      stationId: st.id,
      stationRevision: st.stationRevision,
      baseCaption: st.caption,
      bpm: st.bpm,
      keyscale: st.keyscale,
      timesignature: st.timesignature,
      seed: seed,
      renderMode: _tune.renderMode,
      mode: MusicPlaybackMode.radio,
      capabilities: _capabilities,
      durationSecsOverride: introDurationSecs,
    );
    final res = await bridge.musicRenderToCache(
      requestJson: plan.toRequestJson(),
      segmentId: segId,
      presetId: st.id,
      seed: seed,
      jobId: jobId,
      sessionEpoch: epoch,
    );
    if (res.sessionEpoch > _sessionEpoch) {
      _observeSessionEpoch(res.sessionEpoch);
    }
    if (_disposed || epoch != _sessionEpoch) return false;
    if (!res.ok) {
      if (res.code == 'STALE_EPOCH') _bumpSessionEpoch();
      _readiness.clearColdIntro(state: ColdIntroJobState.failed);
      _recomputeReadiness();
      _notify();
      return false;
    }
    _readiness.beginColdIntro(
      stationId: st.id,
      jobId: res.jobId,
      segmentId: res.segmentId,
    );
    _recomputeReadiness();
    _notify();
    return true;
  }

  Future<void> cancelIntroPreparation() async {
    if (_disposed) return;
    final epoch = _bumpSessionEpoch();
    _readiness.clearColdIntro(state: ColdIntroJobState.cancelled);
    _recomputeReadiness();
    _notify();
    await bridge.musicCancelBackgroundJob(minSessionEpoch: epoch);
  }

  Future<void> returnToPreviousStation() async {
    if (_disposed) return;
    final prev = _previousStationId;
    _previousStationId = null;
    final gen = _bumpOpGen();
    await cancelIntroPreparation();
    if (_disposed || gen != _opGen) return;
    if (prev != null && prev.isNotEmpty) {
      await selectStation(prev, recordPreviousStation: false);
    }
  }

  List<String> get thermalCooldownFallbackStationIds {
    final catalog = _endless.buildUnifiedCatalog();
    final eligible = <String>[
      for (final st in _studioController.stations)
        if (st.id != _tune.presetId &&
            EndlessRadioScheduler.hasEligibleLocalForThermal(
              catalog: catalog,
              presetId: st.id,
              wantVocal: false,
              recentCanonicalIds: _tracker.recentCanonicalIds,
              thermalLevel: _snap.thermalLevel,
              excludedTrackIds: _replay.failedStageTrackIds,
              allowedPoolLyricIds: _effectivePoolLyricIdsFor(st),
            ))
          st.id,
    ];
    final prev = _previousStationId;
    if (prev != null && eligible.remove(prev)) eligible.insert(0, prev);
    return List<String>.unmodifiable(eligible);
  }

  Future<bool> switchToCachedStationForCooldown() async {
    if (_disposed || !pausedWaitingCooldown) return false;
    final candidates = thermalCooldownFallbackStationIds;
    if (candidates.isEmpty) return false;
    final targetId = candidates.first;
    final targetStation = _studioController.stationById(targetId);
    final track = EndlessRadioScheduler.filterEligibleCandidates(
      catalog: _endless.buildUnifiedCatalog(),
      presetId: targetId,
      wantVocal: false,
      recentCanonicalIds: _tracker.recentCanonicalIds,
      thermalLevel: _snap.thermalLevel,
      excludedTrackIds: _replay.failedStageTrackIds,
      allowedPoolLyricIds: _effectivePoolLyricIdsFor(targetStation),
    ).firstOrNull;
    if (track == null) return false;
    final oldPalette = palette;
    _benchmark.clear();
    _activeTakeId = null;
    _intent = const FreeRadioIntent();
    _onStationSwitching(_tune.presetId, targetStation.id);
    _tune = MusicTuneConfig(
      presetId: targetStation.id,
      stationSnapshot: targetStation,
      customLyrics: '',
      durationSecs: _tune.durationSecs,
      renderMode: _tune.renderMode,
    );
    _replay.clearFailedStages();
    _eventApplier.clearAwaitingInitialInstance();
    _earlySkip.clearPendingSkip();
    _earlySkip.clearPendingEarlySkip();
    _snap.applyPaletteTransition(oldPalette, targetStation.palette);
    return track.isFavorite
        ? playFavorite(track.id, resumeRadioAfter: true, fallbackToFreshOnFailure: false)
        : playCachedTrack(track.id, startPositionMs: 0, resumeRadioAfter: true, fallbackToFreshOnFailure: false);
  }

  Future<TakeFavoriteStatus> requestFavoriteTake(
    String takeId, {
    bool isRetry = false,
  }) async {
    if (_disposed) return TakeFavoriteStatus.failed;
    final take = _takeRegistry.takeById(takeId);
    if (take == null) return TakeFavoriteStatus.failed;
    if (_takeRegistry.favoriteStatusFor(takeId) == TakeFavoriteStatus.saving) {
      return TakeFavoriteStatus.saving;
    }
    _takeRegistry.setFavoriteStatus(takeId, TakeFavoriteStatus.saving);
    _notify();
    final safeTitle = sanitizeFavoriteTitle(take.title);
    final res = await bridge.musicSaveFavoriteWav(
      title: safeTitle.isEmpty ? take.stationId : safeTitle,
      presetId: take.stationId,
      seed: take.seed,
      bpm: take.bpm,
      caption: take.caption,
      lyricId: take.lyricId,
      lyricRevision: take.lyricRevision,
      fullSegment: true,
      expectedSegmentId: take.segmentId,
    );
    if (_disposed) return TakeFavoriteStatus.failed;
    if (res.ok && res.favorite != null) {
      _favoritesState.linkSegmentFavorite(take.segmentId, res.favorite!.id);
      _takeRegistry.setFavoriteStatus(
        takeId,
        TakeFavoriteStatus.saved,
        favoriteId: res.favorite!.id,
      );
      await loadFavorites();
      _notify();
      return TakeFavoriteStatus.saved;
    }
    if (!isRetry && res.code == 'NOT_READY') {
      if (_renderCompletedSegmentId == take.segmentId ||
          _history.findById(take.segmentId) != null ||
          (_readiness.coldIntroSegmentId == take.segmentId &&
              _readiness.coldIntroState == ColdIntroJobState.cached)) {
        _takeRegistry.setFavoriteStatus(takeId, TakeFavoriteStatus.notFavorited);
        return requestFavoriteTake(takeId, isRetry: true);
      }
      final stillLive =
          (_snap.segmentId == take.segmentId &&
              !_snap.isIdle &&
              _snap.state != MusicPlaybackState.error) ||
          (_readiness.coldIntroSegmentId == take.segmentId &&
              _readiness.coldIntroState != ColdIntroJobState.failed &&
              _readiness.coldIntroState != ColdIntroJobState.cancelled);
      final status = stillLive
          ? TakeFavoriteStatus.pendingEof
          : TakeFavoriteStatus.failed;
      _takeRegistry.setFavoriteStatus(takeId, status);
      _notify();
      return status;
    }
    _takeRegistry.setFavoriteStatus(takeId, TakeFavoriteStatus.failed);
    _notify();
    return TakeFavoriteStatus.failed;
  }

  void _commitPendingFavoritesForSegment(String segmentId, {bool isRetry = false}) {
    for (final take in _takeRegistry.pendingForSegment(segmentId)) {
      unawaited(requestFavoriteTake(take.takeId, isRetry: isRetry));
    }
  }

  void _failPendingForSegment(String segmentId) {
    if (_takeRegistry.failPendingForSegment(segmentId) > 0) _notify();
  }

  void _onSegmentPlaybackFailed(String segmentId) {
    _failPendingForSegment(segmentId);
    final entry = _autoPromotedLyricBySegmentId[segmentId];
    if (entry == null) return;
    if (entry.persisting) { entry.failed = true; return; }
    _autoPromotedLyricBySegmentId.remove(segmentId);
    if ((_poolMutationSeq[entry.lyricId] ?? 0) == entry.seq) {
      unawaited(setLyricInRadioPool(entry.lyricId, false));
    }
  }

  void _stageCompletedBackgroundTrackIfIdle(String segId, String presetId) {
    if (_disposed ||
        _replay.ready ||
        _replay.loading ||
        _intent is LockedLyricIntent ||
        _snap.playingFavoriteId != null ||
        _benchmark.hasActiveSegment) {
      return;
    }
    final catalog = _endless.buildUnifiedCatalog();
    final matched = catalog.where((t) => t.id == segId).firstOrNull;
    if (matched != null &&
        !_isRevokedSegmentId(segId) &&
        !_isBackgroundLyricRevoked(matched.lyricId)) {
      unawaited(
        _endless.stageSlot(
          ScheduledRadioSlot(source: matched.source, track: matched),
        ),
      );
      return;
    }
    unawaited(_endless.stageBestReplayIfEligible());
  }

  void _handleIdleEofHandoff() {
    final hasFavoriteStopOverride =
        _snap.playingFavoriteId != null && !_continueRadio;
    if (_disposed ||
        !_continuation.continuousRadioActive ||
        _continuation.explicitlyStopped ||
        _continuation.bufferingPaused ||
        _intent is LockedLyricIntent ||
        hasFavoriteStopOverride) {
      return;
    }
    if (_replay.ready && _replay.trackId != null) {
      final targetId = _replay.trackId!;
      final isFav = _replay.source == RadioSlotSource.favorite.wireName;
      unawaited(
        isFav
            ? playFavorite(
                targetId,
                resumeRadioAfter: true,
                fallbackToFreshOnFailure: false,
                preserveBackgroundQueue: true,
              )
            : playCachedTrack(
                targetId,
                startPositionMs: 0,
                resumeRadioAfter: true,
                fallbackToFreshOnFailure: false,
                preserveBackgroundQueue: true,
              ),
      );
      return;
    }
    final localSlot = _endless.pickInstantLocalSlot();
    if (localSlot != null && localSlot.track != null) {
      unawaited(
        _endless.startLocalRadioSlot(
          localSlot.track!,
          resumeRadioAfter: true,
          preserveBackgroundQueue: true,
        ),
      );
      return;
    }
    if (_asyncQueue.isProducing) return;
    if (!allowAutoPrebuffer) {
      _asyncQueue.onThermalLevelChanged('normal', _snap.thermalLevel);
      return;
    }
    unawaited(_startNewSegment(_bumpOpGen()));
  }

  void _onProductionJobEvent(MusicPlaybackEvent event) {
    if (event.productionSessionEpoch > _sessionEpoch) {
      _observeSessionEpoch(event.productionSessionEpoch);
    }
    if (_asyncQueue.matchesEvent(event)) {
      _asyncQueue.handleProductionJobEvent(event);
      return;
    }
    if (!_readiness.applyProductionJobEvent(
      event,
      currentSessionEpoch: _sessionEpoch,
    )) {
      return;
    }
    if (event.productionCacheCommitted) {
      unawaited(loadSessionHistory());
      _commitPendingFavoritesForSegment(event.segmentId, isRetry: true);
    }
    _recomputeReadiness();
    _notify();
  }

  Future<FmStation?> _finalizeCustomStation(
    Future<FmStation?> operation, {
    required bool select,
    required bool notifyIfNotSelected,
  }) async {
    final station = await operation;
    if (station == null || _disposed) return station;
    if (select) {
      await selectPreset(station.id);
    } else if (notifyIfNotSelected) {
      _notify();
    }
    return station;
  }

  Future<FmStation?> createCustomStation({
    required double frequencyMhz,
    required String name,
    required String caption,
    required int bpm,
    required int paletteIndex,
    String keyscale = 'C minor',
    String timesignature = '4',
    String defaultLyrics = '',
    bool select = true,
  }) => _finalizeCustomStation(
    _studioController.createCustomStation(
      frequencyMhz: frequencyMhz,
      name: name,
      caption: caption,
      bpm: bpm,
      paletteIndex: paletteIndex,
      keyscale: keyscale,
      timesignature: timesignature,
      defaultLyrics: defaultLyrics,
    ),
    select: select,
    notifyIfNotSelected: true,
  );

  Future<FmStation?> saveCustomStation({
    String? id,
    required double frequencyMhz,
    required String name,
    required String caption,
    required int bpm,
    required int paletteIndex,
    String? keyscale,
    String? timesignature,
    String defaultLyrics = '',
    bool? allowsRandomVocals,
    bool select = false,
  }) => _finalizeCustomStation(
    _studioController.saveCustomStation(
      id: id,
      frequencyMhz: frequencyMhz,
      name: name,
      caption: caption,
      bpm: bpm,
      paletteIndex: paletteIndex,
      keyscale: keyscale,
      timesignature: timesignature,
      defaultLyrics: defaultLyrics,
      allowsRandomVocals: allowsRandomVocals,
    ),
    select: select,
    notifyIfNotSelected: false,
  );

  Future<FmStation?> saveStationEdit({
    required String id,
    double? frequencyMhz,
    String? customName,
    String? caption,
    int? bpm,
    String? keyscale,
    String? timesignature,
    int? paletteIndex,
    String? defaultLyrics,
    bool? allowsRandomVocals,
  }) => _studioController.saveStationEdit(
    id: id,
    frequencyMhz: frequencyMhz,
    customName: customName,
    caption: caption,
    bpm: bpm,
    keyscale: keyscale,
    timesignature: timesignature,
    paletteIndex: paletteIndex,
    defaultLyrics: defaultLyrics,
    allowsRandomVocals: allowsRandomVocals,
  );

  Future<bool> restoreBuiltInStation(String id) =>
      _studioController.restoreBuiltInStation(id);

  Future<bool> deleteCustomStation(String id) =>
      _studioController.deleteCustomStation(id);

  Future<LyricDraft?> saveLyricDraft({
    String? id,
    required String title,
    required String rawLyrics,
  }) => _studioController.saveLyricDraft(
    id: id,
    title: title,
    rawLyrics: rawLyrics,
  );

  LyricDraft? lyricForFavorite(MusicFavorite fav) =>
      _studioController.lyricById(fav.lyricId);

  Future<bool> deleteLyricDraft(String id) async {
    final snap = _studioController.lyricById(id);
    if (snap != null) {
      _deletingLyricDraftSnapshots[id] = snap;
    }
    try {
      return await _studioController.deleteLyricDraft(id);
    } finally {
      if (snap != null && identical(_deletingLyricDraftSnapshots[id], snap)) {
        _deletingLyricDraftSnapshots.remove(id);
      }
    }
  }

  Future<void> probeRenderMode(
    MusicRenderMode mode, {
    MusicTuneConfig? baseTune,
  }) async {
    if (_disposed) return;
    final source = baseTune ?? _tune;
    final resolved = _studioController.stationById(source.presetId);
    _tune = source.copyWith(stationSnapshot: resolved, renderMode: mode);
    _benchmark.prepareMode(mode);
    final gen = _bumpOpGen();
    _clearBufferState();
    _continuation.disableContinuousRadio();
    _warmup.cancel();
    await _startNewSegment(
      gen,
      durationSecsOverride: kProbeSegmentDurationSecs,
      isProbe: true,
    );
  }

  Future<void> applyTune(
    MusicTuneConfig nextTune, {
    bool startImmediately = false,
    int? seedOverride,
    bool allowLocalInstantOpen = false,
    bool recordPreviousStation = true,
    String? requestedLyricId,
  }) async {
    if (_disposed) return;
    _benchmark.clear();
    final resolvedStation =
        nextTune.stationSnapshot ??
        _studioController.stationById(nextTune.presetId);
    final resolvedTune = nextTune.copyWith(stationSnapshot: resolvedStation);
    _onStationSwitching(
      _tune.presetId,
      resolvedStation.id,
      recordPreviousStation: recordPreviousStation,
    );
    if (resolvedStation.id == _tune.presetId && resolvedTune != _tune) {
      _previousStationId = null;
    }
    _clearCompleted();
    if (_intent is! LockedLyricIntent) _activeTakeId = null;
    final oldPalette = palette;
    final tuneChanged = resolvedTune != _tune;
    _tune = resolvedTune;
    _replay.clearFailedStages();
    _eventApplier.clearAwaitingInitialInstance();
    _earlySkip.clearPendingSkip();
    _earlySkip.clearPendingEarlySkip();
    _snap.applyPaletteTransition(oldPalette, resolvedStation.palette);
    final shouldStart =
        startImmediately ||
        _snap.isSessionActive ||
        _continuation.continuousRadioActive;
    if (shouldStart) {
      _history.recordPreviousTrack(
        _snap.playingCachedId ??
            (_snap.segmentId.isNotEmpty ? _snap.segmentId : null),
      );
    }
    final gen = _bumpOpGen();
    _loadingCachedTrackOpGen = null;
    if (_asyncQueue.isProducing &&
        (!shouldStart || tuneChanged || _intent is LockedLyricIntent)) {
      unawaited(_asyncQueue.cancel(reason: 'apply_tune'));
    }
    _clearBufferState();
    if (shouldStart) {
      if (_intent is LockedLyricIntent) {
        _continuation.disableContinuousRadio();
      } else {
        _continuation.onBeginContinuousPlay();
      }
    } else {
      _continuation.onApplyTune(wasActive: false);
    }
    _snap.clearActiveTrackOverrides();
    _history.clearResumeCandidate(dismiss: true);
    if (!shouldStart) {
      _activeTakeId = null;
      _snap.resetIdleTuneMetrics();
      _recomputeReadiness();
      _scheduleWarmup();
      _notify();
      return;
    }
    _warmup.cancel();
    if (allowLocalInstantOpen && seedOverride == null && !startImmediately) {
      final instantSlot = _endless.pickInstantLocalSlot();
      if (instantSlot != null && instantSlot.track != null) {
        await _endless.startLocalRadioSlot(
          instantSlot.track!,
          resumeRadioAfter: true,
        );
        return;
      }
    }
    await _startNewSegment(
      gen,
      seedOverride: seedOverride,
      requestedLyricId: requestedLyricId,
    );
  }

  void _scheduleWarmup() => _warmup.schedule(
    canRun: () => _canRunIdleWarmup,
    buildRequestJson: () => _tune.toRequestJson(seed: 0, warmupOnly: true),
    presetId: () => _tune.presetId,
  );

  void _triggerWarmup() => _warmup.triggerNow(
    canRun: () => _canRunIdleWarmup,
    buildRequestJson: () => _tune.toRequestJson(seed: 0, warmupOnly: true),
    presetId: () => _tune.presetId,
  );

  Future<bool> saveCurrentClip({required String title}) {
    if (_replay.activeTrackSource == 'cached' && _snap.segmentId.isNotEmpty) {
      return promoteCachedToFavorite(_snap.segmentId);
    }
    final targetSegmentId = _snap.segmentId;
    final meta = _seeds.resolveFavoriteMetadata(
      segmentId: targetSegmentId,
      fallbackTitle: title,
      fallbackPresetId: _tune.presetId,
      fallbackBpm: _tune.effectiveBpm,
      fallbackCaption: _tune.effectiveCaption,
      fallbackLyricId: _tune.effectiveLyrics.trim().isNotEmpty
          ? _tune.activeLyricId
          : null,
      lyricExists: (id) => _studioController.lyricById(id) != null,
      stationExists: (id) => _studioController.findById(id) != null,
    );
    return _favoritesController.saveClip(
      segmentId: targetSegmentId,
      title: meta.title,
      presetId: meta.presetId,
      seed: _seeds.currentSeed,
      bpm: meta.bpm,
      caption: meta.caption,
      lyricId: meta.lyricId,
    );
  }

  Future<bool> playOrToggleFavorite(String id) async {
    if (_disposed || id.trim().isEmpty) return false;
    if (_snap.playingFavoriteId == id) {
      if (_snap.isPlaying) {
        final gen = _bumpOpGen();
        if (_continueRadio) _continuation.onPauseActivePlayback();
        _snap.pauseNow();
        _notify();
        await bridge.musicPause();
        return !_disposed && gen == _opGen;
      }
      if (_snap.isPaused) {
        final gen = _bumpOpGen();
        final continueRadio = _continueRadio;
        if (_intent is LockedLyricIntent) {
          _continuation.disableContinuousRadio();
        } else if (continueRadio) {
          _continuation.onResumeActivePlayback(
            isPlayingFavorite: false,
            authoritativeContinuousRadio: true,
          );
        }
        _snap.state = MusicPlaybackState.playing;
        _notify();
        await bridge.musicResume();
        if (!_disposed && gen == _opGen && continueRadio) {
          _asyncQueue.ensureProducing();
          _notify();
        }
        return !_disposed && gen == _opGen;
      }
    }
    return playFavorite(id);
  }

  Future<bool> playFavorite(
    String id, {
    bool resumeRadioAfter = false,
    bool fallbackToFreshOnFailure = true,
    bool preserveLockedMode = false,
    String? activeTakeIdOverride,
    bool preserveBackgroundQueue = false,
  }) async {
    if (_disposed || id.trim().isEmpty) return false;
    final fav = _favoritesState.favorites.where((f) => f.id == id).firstOrNull;
    _history.recordPreviousTrack(
      _snap.playingCachedId ?? (!_snap.isIdle ? _snap.segmentId : null),
      nextId: id,
    );
    _benchmark.clear();
    final gen = _bumpOpGen();
    _loadingCachedTrackOpGen = null;
    _warmup.cancel();
    if (!preserveBackgroundQueue) {
      unawaited(_asyncQueue.cancel(reason: 'play_favorite'));
    }
    _clearBufferState(clearAsyncQueue: !preserveBackgroundQueue);
    _applyLocalStartMode(
      nextId: id,
      resumeRadioAfter: resumeRadioAfter,
      preserveLockedMode: preserveLockedMode,
      takeId: activeTakeIdOverride ?? _takeRegistry.takeByFavoriteId(id)?.takeId,
    );
    _history.clearResumeCandidate();
    _snap.beginFavorite(id);
    if (resumeRadioAfter) {
      _snap.playingFavoriteId = null;
    }
    if (fav != null && fav.durationMs > 0) {
      _snap.durationMs = fav.durationMs;
      _snap.seekableMs = fav.durationMs;
    }
    _replay.beginLocalStart('favorite');
    _endless.lastLocalStartErrorCode = null;
    _clearCompleted();
    final turnAtStart = _tracker.playTurnId;
    _notify();
    final res = await bridge.musicPlayFavorite(
      id,
      presetId: fav?.presetId ?? _tune.presetId,
      continuousRadio: resumeRadioAfter,
    );
    if (_disposed || gen != _opGen) return false;
    if (!res.ok) {
      _endless.lastLocalStartErrorCode = res.code;
      _continuation.clearNpuReleased();
      _activeTakeId = null;
      if (resumeRadioAfter &&
          fallbackToFreshOnFailure &&
          !EndlessRadioScheduler.isLocalStartSupersededCode(res.code)) {
        _snap.playingFavoriteId = null;
        _snap.favoriteHasStartedPlaying = false;
        if (allowAutoPrebuffer) {
          await _startNewSegment(gen);
        } else {
          _snap.state = MusicPlaybackState.idle;
          _notify();
        }
        return false;
      }
      _snap.applyTrackOpenFailure(code: res.code, isCached: false);
      _notify();
      return false;
    }
    if (fav != null && _tracker.playTurnId == turnAtStart) {
      _eventApplier.expectInitialInstanceFor(id);
      _tracker.beginTurn(
        canonicalId: fav
            .toCatalogTrack(
              fallbackIsVocal: _tune.effectiveLyrics.trim().isNotEmpty,
            )
            .canonicalId,
        isReplay: true,
      );
    }
    if (resumeRadioAfter) {
      _asyncQueue.resetForForegroundStart();
      _endless.scheduleNextForCurrentTurn(id);
    }
    return true;
  }

  Future<bool> deleteFavorite(String id) async {
    final activeSeg = _activeFavoriteTrackId == id ? _snap.segmentId : null;
    final ok = await _favoritesController.deleteFavorite(id, onDeleted: () async {
      _takeRegistry.markFavoriteDeleted(id);
      if (_activeFavoriteTrackId == id || (activeSeg != null && _snap.isSessionActive && _snap.segmentId == activeSeg)) {
        await _stopInternal(_bumpOpGen(), clearError: true);
      }
    });
    if (ok && !_disposed) { _recomputeReadiness(); _notify(); }
    return ok;
  }

  Future<void> stop() async {
    if (_disposed) return;
    final gen = _bumpOpGen();
    _continuation.onStop();
    await _stopInternal(gen, clearError: true);
    if (_disposed || gen != _opGen) return;
    _notify();
  }

  void _resetToIdleSnapshot({required bool clearError}) {
    if (_snap.segmentId.isNotEmpty) {
      _takeRegistry.failPendingForSegment(_snap.segmentId);
    }
    _activeTakeId = null;
    _renderCompletedSegmentId = null;
    _clearCompleted();
    _setContinueRadio(false);
    _frozenDeletedLyrics = null;
    _clearBufferState();
    _continuation.onReset();
    _loadingCachedTrackOpGen = null;
    _seeds.clearMeta();
    _benchmark.clear();
    _fgProgressTracker.reset();
    _snap.resetToIdle(clearError: clearError);
    _recomputeReadiness();
  }

  Set<String> _effectivePoolLyricIdsFor(FmStation station) =>
      _intent.explicitInstrumental
      ? const <String>{}
      : _allowedPoolLyricIdsFor(station);

  Set<String> _allowedPoolLyricIdsFor(FmStation station) {
    if (!station.allowsRandomVocals || _intent is LockedLyricIntent) {
      return const <String>{};
    }
    return _studioController.allLyrics
        .where(
          (d) =>
              d.inRadioPool &&
              !(_pendingPoolEnableTokens[d.id]?.isNotEmpty ?? false) &&
              !(_pendingPoolDisableTokens[d.id]?.isNotEmpty ?? false) &&
              stripLyricStructureTags(d.rawLyrics).trim().isNotEmpty,
        )
        .map((d) => d.id)
        .toSet();
  }

  LyricDraft? _pickPoolLyric(FmStation station, int seed) {
    if (!station.allowsRandomVocals ||
        _intent.explicitInstrumental ||
        _lastCompiledWasPoolVocal) {
      return null;
    }
    final allowedIds = _allowedPoolLyricIdsFor(station);
    if (allowedIds.isEmpty) return null;
    final hasLocalInst = EndlessRadioScheduler.stationPool(
      catalog: _endless.buildUnifiedCatalog(),
      presetId: station.id,
      wantVocal: false,
    ).isNotEmpty;
    if (!hasLocalInst) return null;
    final eligible = _studioController.allLyrics
        .where((d) => allowedIds.contains(d.id))
        .toList(growable: false);
    final userEligible = eligible
        .where((d) => !d.isBuiltIn)
        .toList(growable: false);
    final pool = userEligible.isNotEmpty ? userEligible : eligible;
    var minRank = _recentPoolLyricIds.length;
    for (final d in pool) {
      final rank = _recentPoolLyricIds.indexOf(d.id);
      if (rank < minRank) minRank = rank;
    }
    final tied = pool
        .where((d) => _recentPoolLyricIds.indexOf(d.id) == minRank)
        .toList(growable: false);
    final chosen = tied[(seed < 0 ? 0 : seed) % tied.length];
    _recentPoolLyricIds
      ..remove(chosen.id)
      ..add(chosen.id);
    return chosen;
  }

  MusicTrackPlan _compilePlan({required String segmentId, required int seed, bool consumeQueuedLyric = false, bool allowInterludeBootstrap = false, bool isBackground = false, double? durationSecsOverride, bool isProbe = false, String? requestedLyricId}) {
    final activeStation = _studioController.stationById(_tune.presetId);
    final isLocked = _intent is LockedLyricIntent && !isProbe;
    final effectivePoolIds = isBackground ? _effectivePoolLyricIdsFor(activeStation) : const <String>{};
    final requestedDraft = (!isProbe && !isLocked && requestedLyricId != null) ? _studioController.lyricById(requestedLyricId) : null;
    LyricDraft? queuedDraft;
    if (requestedDraft == null && consumeQueuedLyric && !isLocked && _intent.queuedNextLyricId != null) {
      final candidateId = _intent.queuedNextLyricId!;
      if (!isBackground || effectivePoolIds.contains(candidateId)) {
        queuedDraft = _studioController.lyricById(candidateId);
        _clearQueuedLyric();
      }
    }
    final canUseTuneLyrics = !isBackground && requestedDraft == null;
    final tuneLyricsEmpty =
        !canUseTuneLyrics ||
        ((_tune.customLyrics ?? '').trim().isEmpty &&
            _tune.activeLyricId == null);
    final buildInterlude =
        allowInterludeBootstrap &&
        !isProbe &&
        !isLocked &&
        queuedDraft == null &&
        tuneLyricsEmpty &&
        _endless.consumeBuildInterludeSuggestion();
    // Free-radio pooled vocal songs are ONLY ever generated by the background
    // disk producer (`musicRenderToCache`), so vocals never play until 100%
    // written to disk (zero streaming stutter or mid-song underrun).
    final canSamplePool =
        isBackground &&
        !isProbe &&
        !isLocked &&
        !buildInterlude &&
        queuedDraft == null &&
        tuneLyricsEmpty;
    final sampledPoolDraft =
        canSamplePool ? _pickPoolLyric(activeStation, seed) : null;
    final pinned = isLocked ? pinnedLyric : null;
    final chosenDraft =
        buildInterlude ? null : (requestedDraft ?? queuedDraft ?? pinned ?? sampledPoolDraft);
    final rawLyrics = buildInterlude
        ? ''
        : (chosenDraft?.rawLyrics ??
              (canUseTuneLyrics ? _tune.effectiveLyrics : ''));
    if (!isProbe) _lastCompiledWasPoolVocal = chosenDraft != null || rawLyrics.trim().isNotEmpty;
    final activeLyricId = buildInterlude
        ? null
        : (chosenDraft?.id ?? (canUseTuneLyrics ? _tune.activeLyricId : null));
    final activeLyric = chosenDraft ??
        (activeLyricId != null ? _studioController.lyricById(activeLyricId) : null);
    final isColdStart =
        stationReadiness(activeStation.id) == StationReadiness.cold;
    final rawRecInstSecs = _capabilities.recommendedSegmentMs > 0
        ? _capabilities.recommendedSegmentMs / 1000.0
        : kDefaultMusicSegmentDurationSecs;
    final maxCapSecs = _capabilities.maxDurationMs > 0
        ? _capabilities.maxDurationMs / 1000.0
        : 120.0;
    final recInstSecs = rawRecInstSecs.clamp(2.0, maxCapSecs);
    final hasExplicitDuration =
        (_tune.durationSecs - kDefaultMusicSegmentDurationSecs).abs() > 1e-6;
    final effectiveDurationOverride = isProbe
        ? kProbeSegmentDurationSecs
        : buildInterlude
        ? recInstSecs
        : durationSecsOverride ??
              ((chosenDraft != null || rawLyrics.trim().isNotEmpty)
                  ? null
                  : hasExplicitDuration
                  ? _tune.effectiveDurationSecs
                  : (isColdStart && !allowInterludeBootstrap
                        ? recInstSecs
                        : null));
    final plan = MusicPromptCompiler.compile(
      stationId: activeStation.id,
      stationRevision: activeStation.stationRevision,
      baseCaption: _tune.effectiveCaption,
      bpm: _tune.effectiveBpm,
      keyscale: _tune.effectiveKeyscale,
      timesignature: activeStation.timesignature,
      seed: seed,
      renderMode: _tune.renderMode,
      mode: isLocked ? MusicPlaybackMode.lockedOneShot : MusicPlaybackMode.radio,
      lyrics: rawLyrics,
      lyricId: activeLyricId,
      lyricRevision: activeLyric?.revision,
      lyricTitleSnapshot: activeLyric?.title,
      capabilities: _capabilities,
      durationSecsOverride: effectiveDurationOverride,
    );
    if (!isProbe) {
      if (activeLyric != null) {
        _rememberFrozenLyricTitle(segmentId, activeLyric.title);
      }
      final plannedMs = (plan.durationSecs * 1000).round();
      _recordRenderStartTiming(segmentId, plannedMs);
      _takeRegistry.recordTake(
        takeId: segmentId,
        segmentId: segmentId,
        stationId: plan.stationId,
        stationRevision: plan.stationRevision,
        seed: plan.seed,
        lyricId: plan.lyricId,
        lyricRevision: plan.lyricRevision,
        lyricsSnapshot: plan.lyricsSnapshot ?? '',
        title: plan.lyricTitleSnapshot ?? activeStation.customName ?? activeStation.id,
        bpm: plan.bpm,
        caption: _tune.effectiveCaption,
        durationMs: plannedMs,
        createdAtMs: _nowMs(),
      );
    }
    return plan;
  }

  SegmentMetaSnapshot _snapshotMetaForCurrentTune({
    required String segmentId,
  }) {
    final activeStation = _studioController.stationById(_tune.presetId);
    return SegmentMetaSnapshot.fromTune(
      segmentId: segmentId,
      presetId: activeStation.id,
      stationName: activeStation.customName ?? '',
      caption: _tune.effectiveCaption,
      bpm: _tune.effectiveBpm,
      effectiveLyrics: _tune.effectiveLyrics,
      activeLyricId: _tune.activeLyricId,
    );
  }

  Future<void> _startNewSegment(int gen, {double? durationSecsOverride, bool isProbe = false, int? seedOverride, String? requestedLyricId}) async {
    if (_disposed || gen != _opGen) return;
    if (!isProbe && !allowAutoPrebuffer) {
      _warmup.cancel();
      _clearBufferState();
      _earlySkip.clearPendingSkip();
      _earlySkip.clearPendingEarlySkip();
      _continuation.clearExplicitlyStopped();
      if (_snap.isPlaying ||
          _snap.isPaused ||
          _snap.isGenerating ||
          _snap.state == MusicPlaybackState.error) {
        _resetToIdleSnapshot(clearError: true);
        unawaited(bridge.musicStop());
      } else {
        _activeTakeId = null;
        _snap.resetIdleTuneMetrics();
      }
      if (requestedLyricId != null) {
        _clearPendingStartAfterCooldown();
        _intent = const FreeRadioIntent();
        _tune = _tune.copyWith(clearCustomLyrics: true, clearActiveLyricId: true);
      } else {
        _setPendingStartAfterCooldown(gen, seedOverride: seedOverride);
      }
      _recomputeReadiness();
      _notify();
      return;
    }
    final prevSegId = _snap.segmentId;
    final seed = _seeds.allocateSeed(preferredSeed: seedOverride);
    final segId = generateSecureStudioId(isProbe ? 'probe_' : 'seg_');
    if (prevSegId.isNotEmpty && prevSegId != segId) {
      _takeRegistry.failPendingForSegment(prevSegId);
    }
    _activeTakeId = isProbe ? null : segId;
    _renderCompletedSegmentId = null;
    _clearCompleted();
    final queuedBefore = _intent.queuedNextLyricId;
    final plan = _compilePlan(
      segmentId: segId,
      seed: seed,
      consumeQueuedLyric: !isProbe,
      durationSecsOverride: durationSecsOverride,
      isProbe: isProbe,
      requestedLyricId: requestedLyricId,
    );
    final consumedQueued =
        queuedBefore != null && _intent.queuedNextLyricId == null ? queuedBefore : null;
    final reqDuration = plan.durationSecs;
    if (isProbe) {
      _benchmark.begin(segId);
    } else if (_benchmark.hasActiveSegment) {
      _benchmark.clear();
    }
    _warmup.cancel();
    if (_asyncQueue.isProducing) {
      unawaited(_asyncQueue.cancel(reason: 'foreground_start'));
    }
    _clearBufferState();
    _asyncQueue.resetForForegroundStart();
    _fgProgressTracker.reset();
    _continuation.onStartNewSegment();
    if (isProbe || _intent is LockedLyricIntent) {
      _continuation.disableContinuousRadio();
    }
    _loadingCachedTrackOpGen = null;
    _eventApplier.clearAwaitingInitialInstance();
    _earlySkip.clearPendingSkip();
    _replay.beginLocalStart('fresh');
    _history.clearResumeCandidate();
    final activeStation = _studioController.stationById(plan.stationId);
    final meta = SegmentMetaSnapshot(
      segmentId: segId,
      presetId: plan.stationId,
      stationName: activeStation.customName ?? '',
      caption: _tune.effectiveCaption,
      bpm: plan.bpm,
      lyricId: plan.lyricId,
    );
    _seeds.setActiveMeta(meta);
    _earlySkip.retargetPendingEarlySkipTarget(
      opGen: gen,
      targetSegmentId: segId,
    );
    _seeds.setCurrentSeed(seed);
    _snap.beginGeneratingSegment(segmentId: segId, durationSecs: reqDuration);
    _recomputeReadiness();
    _notify();

    final ({bool ok, bool reloading, bool thermalBlocked}) res;
    _startingOpGen = gen;
    try {
      res = await bridge.musicStartSegment(requestJson: plan.toRequestJson(), segmentId: segId, presetId: plan.stationId, seed: seed, lyricId: meta.lyricId, lyricRevision: plan.lyricRevision);
    } finally {
      if (_startingOpGen == gen) _startingOpGen = null;
    }
    if (!_disposed && res.thermalBlocked) {
      _takeRegistry.removeUnplayedTake(segId);
      _renderTimingBySeg.remove(segId);
    }
    if (_disposed || gen != _opGen) return;
    if (res.ok) {
      if (!isProbe) {
        _continuation.recordSegmentPlayed(segId);
        _tracker.beginTurn(
          canonicalId: computeCanonicalTrackId(
            presetId: _tune.presetId,
            seed: seed,
            lyricId: _seeds.activeMeta?.lyricId,
          ),
          isReplay: false,
        );
        _earlySkip.confirmPendingEarlySkipHandoff(opGen: gen);
        if (_intent is! LockedLyricIntent) {
          unawaited(_endless.stageBestReplayIfEligible());
        }
      }
      _notify();
      return;
    }
    if (res.thermalBlocked && _snap.segmentId == segId) {
      _earlySkip.clearPendingEarlySkip();
      _snap.thermalLevel = 'critical';
      _resetToIdleSnapshot(clearError: true);
      if (requestedLyricId != null) {
        _clearPendingStartAfterCooldown();
        _intent = const FreeRadioIntent();
        _tune = _tune.copyWith(clearCustomLyrics: true, clearActiveLyricId: true);
      } else {
        if (_intent case final FreeRadioIntent f when consumedQueued != null && f.queuedNextLyricId == null) _intent = f.withQueuedLyric(consumedQueued);
        _setPendingStartAfterCooldown(gen, seedOverride: seedOverride);
      }
      unawaited(bridge.musicStop());
      _recomputeReadiness();
      _notify();
      return;
    }
    if (res.reloading && _snap.segmentId == segId) {
      _earlySkip.clearPendingEarlySkip();
      _continuation.onStop();
      _resetToIdleSnapshot(clearError: true);
      _notify();
      return;
    }
    if (_snap.segmentId == segId) {
      _earlySkip.clearPendingEarlySkip();
      _continuation.onStartSegmentFailed();
      if (_benchmark.isActiveFor(segId)) {
        _benchmark.clear(error: 'START_FAILED');
      }
      _snap.state = MusicPlaybackState.error;
      _snap.errorMessage = 'START_FAILED';
      _recomputeReadiness();
      _notify();
    }
  }

  Future<void> _stopInternal(int gen, {required bool clearError}) async {
    _warmup.cancel();
    _previousStationId = null;
    _lastCompiledWasPoolVocal = false;
    _revokedSegmentLyricIds.clear();
    _clearPendingStartAfterCooldown();
    _endless.resetRunwayState();
    _renderTimingBySeg.clear();
    _eventApplier.clearAwaitingInitialInstance();
    _earlySkip.clearPendingSkip();
    _earlySkip.clearPendingEarlySkip();
    _continuation.onStop();
    unawaited(_asyncQueue.cancel(reason: 'stopped'));
    if (_intent is FreeRadioIntent) _intent = const FreeRadioIntent();
    _resetToIdleSnapshot(clearError: clearError);
    await bridge.musicStop();
    if (_disposed || gen != _opGen) return;
  }

  void _onMusicEvent(MusicPlaybackEvent event) =>
      _eventApplier.processMusicEvent(event, fromReplay: false);

  @override
  void dispose() {
    _disposed = true;
    _bumpOpGen();
    _warmup.dispose();
    _clearResumeAck();
    _studioController.dispose();
    _favoritesController.dispose();
    _asyncQueue.clearLocalStateOnly(clearUnplayed: true);
    final sub = _eventSub;
    _eventSub = null;
    if (sub != null) unawaited(sub.cancel());
    // Intentionally do NOT call bridge.musicStop(): MusicSessionHost owns the
    // process-level player across widget/Activity rebuilds. Only explicit
    // deactivate() (switching away to TTS) stops playback.
    super.dispose();
  }
}

class _AutoPromo { _AutoPromo(this.lyricId, this.seq); final String lyricId; final int seq; bool persisting = true, failed = false; }
