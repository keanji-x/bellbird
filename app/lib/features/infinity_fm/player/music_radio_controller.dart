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
import 'music_continuation_state.dart';
import 'music_event_decisions.dart';
import 'music_prebuffer_state.dart';
import 'music_radio_models.dart';
import 'music_radio_playback_snapshot.dart';
import 'music_radio_policy.dart';
import 'music_radio_prebuffer_driver.dart';
import 'music_resume_ack_gate.dart';
import 'music_rolling_state.dart';
import 'music_session_history_state.dart';
import 'music_session_reattach_tracker.dart';
import 'music_warmup_scheduler.dart';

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
  }) : _nowMs = nowMs ?? (() => DateTime.now().millisecondsSinceEpoch),
       _favoritesState = MusicFavoritesState(
         savedBannerDuration: savedBannerDuration,
       ),
       _prebuffer = MusicPrebufferState(
         latePrebufferTimeout: latePrebufferTimeout,
       ),
       _remoteActionGate = MusicRemoteActionGate(nowMs: nowMs),
       _rolling = MusicRollingState(initialSeed: initialSeed),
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
    _prebufferDriver = MusicRadioPrebufferDriver(
      bridge: bridge,
      prebuffer: _prebuffer,
      continuation: _continuation,
      rolling: _rolling,
      snap: _snap,
      onNotify: _notify,
      onStartNewSegment: (gen, {continueRolling = false}) =>
          _startNewSegment(gen, continueRolling: continueRolling),
      currentOpGen: () => _opGen,
      bumpOpGen: _bumpOpGen,
      isDisposed: () => _disposed,
      currentTune: () => _tune,
      buildMeta: _snapshotMetaForCurrentTune,
    );
  }

  static const int maxPrebufferErrorRetries =
      MusicPrebufferState.maxPrebufferErrorRetries;

  final VoicePlatformBridge bridge;
  final Duration savedBannerDuration;
  final Duration latePrebufferTimeout;
  final Duration channelWarmupDebounce;
  final int Function() _nowMs;

  late final MusicStudioController _studioController;
  late final MusicFavoritesController _favoritesController;
  late final MusicRadioPrebufferDriver _prebufferDriver;
  final MusicFavoritesState _favoritesState;
  final MusicPrebufferState _prebuffer;
  final MusicRemoteActionGate _remoteActionGate;
  final MusicResumeAckGate _resumeAckGate = MusicResumeAckGate();
  final MusicContinuationState _continuation = MusicContinuationState();
  final MusicSessionHistoryState _history = MusicSessionHistoryState();
  final MusicSessionReattachTracker _reattach = MusicSessionReattachTracker();
  final MusicRadioPlaybackSnapshot _snap = MusicRadioPlaybackSnapshot();
  final MusicRollingState _rolling;
  final MusicBenchmarkTracker _benchmark;
  final MusicWarmupScheduler _warmup;

  StreamSubscription<MusicPlaybackEvent>? _eventSub;
  bool _disposed = false;
  bool _active = false;
  int _loadingCachedTrackSeq = 0;
  int? _loadingCachedTrackOpGen;
  int _opGen = 0;
  int _activeEngineGeneration = -1;
  MusicTuneConfig _tune = const MusicTuneConfig();

  // --- Public read-only getters ---
  bool get active => _active;
  bool get continuousRadioActive => _continuation.continuousRadioActive;
  bool get waitingForLatePrebuffer => _prebuffer.waitingForLatePrebuffer;
  bool get bufferingPaused => _continuation.bufferingPaused;
  bool get isPromotedBuffering => _continuation.isPromotedBuffering;
  bool get npuReleased => _continuation.npuReleased;
  bool get waitingThermalRecovery => _prebuffer.waitingThermalRecovery;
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
  bool get bufferedNext => _prebuffer.bufferedNext;
  int get bufferedMs => _prebuffer.bufferedMs;
  MusicGenStage get prebufferStage => _prebuffer.prebufferStage;
  int get prebufferStageCurrent => _prebuffer.prebufferStageCurrent;
  int get prebufferStageTotal => _prebuffer.prebufferStageTotal;
  double get amplitude => _snap.amplitude;
  String get segmentId => _snap.segmentId;
  int get currentSeed => _rolling.currentSeed;
  int get segmentsPlayed => _continuation.segmentsPlayed;
  int get listenedMs => _snap.listenedMs;
  bool get prebuffering => _prebuffer.prebuffering;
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
  String? get rollingSessionId => _rolling.sessionId;
  int get rollingAccumulatedMs => _rolling.accumulatedMs;
  int get rollingSegmentCount => _rolling.segmentCount;
  String get thermalLevel => _snap.thermalLevel;
  double get prebufferTriggerRatio =>
      prebufferTriggerRatioForThermal(_snap.thermalLevel);
  bool get allowAutoPrebuffer =>
      allowsAutoPrebufferForThermal(_snap.thermalLevel);
  bool get isPlaying => _snap.isPlaying;
  bool get isGenerating => _snap.isGenerating;
  bool get isPaused => _snap.isPaused;
  bool get isCurrentSegmentFavorited =>
      _favoritesState.isSegmentFavorited(_snap.segmentId);
  MorandiPalette get palette => station.palette;
  MorandiPalette get fromPalette => _snap.fromPalette;
  int get paletteEpoch => _snap.paletteEpoch;
  bool get isLoadingCachedTrack => _loadingCachedTrackOpGen != null;

  bool get _isStandardRadioMode =>
      _snap.hasNoTrackOverride(hasActiveBenchmark: _benchmark.hasActiveSegment);
  bool get _isRollingRadioSession =>
      _tune.rollingContinuation && _isStandardRadioMode;
  bool get _isBenchmarkSegmentActive => _benchmark.isActiveFor(_snap.segmentId);
  bool get _canRunIdleWarmup =>
      !_disposed &&
      _active &&
      _snap.isIdle &&
      !_snap.isSessionActive &&
      !_continuation.continuousRadioActive &&
      !_prebuffer.prebuffering &&
      !_prebuffer.waitingForLatePrebuffer &&
      !_prebuffer.bufferedNext;

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  int _bumpOpGen() {
    _reattach.clearWindow();
    return ++_opGen;
  }

  void _clearResumeAck() => _resumeAckGate.clear();

  void _clearBufferState() {
    _clearResumeAck();
    _continuation.clearBufferingPaused();
    _prebuffer.clearAll();
  }

  void _onStudioLoaded() {
    _tune = _tune.copyWith(
      stationSnapshot: _studioController.stationById(_tune.presetId),
    );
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
    _notify();
  }

  void _onStudioStationUpdated(FmStation updated) {
    if (_tune.presetId == updated.id) {
      final oldPalette = _tune.station.palette;
      _tune = _tune.copyWith(stationSnapshot: updated);
      _snap.applyPaletteTransition(oldPalette, updated.palette);
    }
    _notify();
  }

  void _onStudioStationDeleted(String deletedId, FmStation fallback) {
    if (_tune.presetId == deletedId) {
      _tune = _tune.copyWith(presetId: fallback.id, stationSnapshot: fallback);
    }
    _notify();
  }

  void _onStudioLyricSaved(LyricDraft draft) {
    if (_tune.activeLyricId == draft.id) {
      _tune = _tune.copyWith(customLyrics: draft.rawLyrics);
    }
    _notify();
  }

  void _onStudioLyricDeleted(String deletedId) {
    if (_tune.activeLyricId == deletedId) {
      _tune = _tune.copyWith(clearActiveLyricId: true);
    }
    _rolling.clearLyricId(deletedId);
    _notify();
  }

  void _syncAuthoritativeRolling(
    MusicPlaybackEvent event, {
    required bool requirePositiveProgressForEnable,
    required bool clearWhenEmpty,
  }) {
    final shouldEnable = _rolling.applyAuthoritative(
      rollingSessionId: event.rollingSessionId,
      rollingAccumulatedMs: event.rollingAccumulatedMs,
      rollingSegmentIndex: event.rollingSegmentIndex,
      currentRollingEnabled: _tune.rollingContinuation,
      requirePositiveProgressForEnable: requirePositiveProgressForEnable,
      clearWhenEmpty: clearWhenEmpty,
    );
    if (shouldEnable) _tune = _tune.copyWith(rollingContinuation: true);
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
        _syncStateFromNative(gen),
      ]);
    } finally {
      _reattach.finishActivate(activateGen);
    }
    final captured = _reattach.takeActivateSnapshot();
    if (_disposed || gen != _opGen) return;
    _restoreSessionFromSnapshot(
      captured.snapshot,
      presetIdOverride: captured.presetId,
    );
    _applyResumeCandidateIfIdle();
    _warmup.cancel();
    _triggerWarmup();
    _notify();
  }

  void _restoreSessionFromSnapshot(
    MusicPlaybackEvent? snapshot, {
    String? presetIdOverride,
  }) {
    if (snapshot == null || !_isStandardRadioMode || !_snap.isSessionActive) {
      return;
    }
    if (snapshot.segmentId.isNotEmpty &&
        _snap.segmentId.isNotEmpty &&
        snapshot.segmentId != _snap.segmentId) {
      return;
    }
    final resolvedPresetId = snapshot.presetId.isNotEmpty
        ? snapshot.presetId
        : (presetIdOverride ?? '');
    _syncStationPresetIfMatched(resolvedPresetId);
    final activeSegId = _snap.segmentId.isNotEmpty
        ? _snap.segmentId
        : snapshot.segmentId;
    final matchesSavedFavorite =
        activeSegId.isNotEmpty &&
        _favoritesState.favorites.any((f) => f.id == activeSegId);
    switch (classifyRestoredSession(
      activeSegmentId: activeSegId,
      resolvedPresetId: resolvedPresetId,
      matchesSavedFavorite: matchesSavedFavorite,
    )) {
      case RestoredSessionKind.favorite:
        _snap.playingFavoriteId = activeSegId;
        _snap.favoriteHasStartedPlaying = _snap.isPlaying;
        _rolling.resetCounters();
        _continuation.disableContinuousRadio();
      case RestoredSessionKind.probe:
        _benchmark.attachRestored(activeSegId);
        _rolling.resetCounters();
        _continuation.disableContinuousRadio();
      case RestoredSessionKind.continuous:
        _continuation.onRestoreContinuousSession(
          activeSegId,
          promotedBuffering: snapshot.promotedBuffering && _snap.isGenerating,
        );
        if (snapshot.hasAuthoritativeRolling) {
          _syncAuthoritativeRolling(
            snapshot,
            requirePositiveProgressForEnable: false,
            clearWhenEmpty: true,
          );
        } else if (_tune.rollingContinuation) {
          _rolling.ensureSegmentCountAtLeastOne();
        }
      case RestoredSessionKind.none:
        break;
    }
  }

  /// Loads the persistent 5-track LRU session cache & resume cursor.
  Future<void> loadSessionHistory({int? expectedGen}) async {
    try {
      final history = await bridge.musicGetSessionHistory();
      if (_disposed || (expectedGen != null && expectedGen != _opGen)) return;
      _history.replaceHistory(history);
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
    _warmup.invalidate();
    _warmup.cancel();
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
    _favoritesState.clearBanner();
    final sub = _eventSub;
    _eventSub = null;
    if (sub != null) unawaited(sub.cancel());
    _resetToIdleSnapshot(clearError: true);
    _notify();
    await bridge.musicStop();
  }

  Future<void> setActive(bool nextActive) =>
      nextActive ? activate() : deactivate();

  bool _hydrateReattachedLiveState(
    MusicPlaybackEvent event, {
    required bool segmentChanged,
    required bool isReattachSnapshot,
  }) {
    var prebufferAdvanced = false;
    final incomingPrebufId = event.prebufferSegmentId.trim();
    switch (resolvePrebufferHydration(
      segmentChanged: segmentChanged,
      isReattachSnapshot: isReattachSnapshot,
      eventBufferedNext: event.bufferedNext,
      incomingPrebufferSegmentId: incomingPrebufId,
      localPrebufferSegmentId: _prebuffer.prebufferedSegmentId,
      matchesPendingHeartbeat: _prebufferDriver.matchesPendingHeartbeat(event),
    )) {
      case PrebufferHydrationAction.restore:
        _prebuffer.restoreFromSnapshot(
          segmentId: incomingPrebufId,
          bufferedNext: event.bufferedNext,
          bufferedMs: event.bufferedMs,
          stage: event.prebufferStage,
          current: event.prebufferStageCurrent,
          total: event.prebufferStageTotal,
          forSegmentId: event.segmentId,
        );
        prebufferAdvanced =
            !event.bufferedNext && event.prebufferStage != MusicGenStage.none;
      case PrebufferHydrationAction.recordProgress:
        prebufferAdvanced = _prebuffer.recordPrebufferProgress(
          stage: event.prebufferStage,
          current: event.prebufferStageCurrent,
          total: event.prebufferStageTotal,
        );
      case PrebufferHydrationAction.none:
        break;
    }
    if (isReattachSnapshot && _isStandardRadioMode) {
      _restoreSessionFromSnapshot(
        event,
        presetIdOverride: _reattach.latestActivatePresetId,
      );
    }
    return prebufferAdvanced;
  }

  Future<MusicPlaybackEvent?> _syncStateFromNative(int gen) async {
    final snapshot = await bridge.musicGetState();
    if (_disposed || !_active || gen != _opGen || snapshot == null) return null;
    final isOneShot =
        snapshot.remoteAction != null || snapshot.prebufferCancelled;
    if (!_reattach.acceptInitialSnapshot(snapshot, isOneShot: isOneShot)) {
      return null;
    }
    final segmentChanged = _applyEvent(snapshot);
    if (!isOneShot) {
      _reattach.recordActivateEvent(snapshot, eligible: _isStandardRadioMode);
    }
    _hydrateReattachedLiveState(
      snapshot,
      segmentChanged: segmentChanged,
      isReattachSnapshot: true,
    );
    if (!isOneShot) _reattach.completeInitialSnapshot();
    _notify();
    return snapshot;
  }

  Future<void> loadFavorites({int? expectedGen}) =>
      _favoritesController.loadFavorites(
        isStale: expectedGen == null ? null : () => expectedGen != _opGen,
      );

  Future<void> loadStudio({int? expectedGen}) async {
    await _studioController.loadStudio();
    if (_disposed || (expectedGen != null && expectedGen != _opGen)) return;
  }

  Future<void> _pauseBufferingWait() async {
    final gen = _bumpOpGen();
    _clearResumeAck();
    _continuation.onPauseBufferingWait();
    _prebuffer.cancelTimer();
    _snap.pauseNow();
    _notify();
    await bridge.musicPause();
    if (_disposed || gen != _opGen) return;
  }

  /// Zero-prompt primary transport toggle.
  Future<void> togglePlayPause() async {
    if (_disposed) return;
    switch (_snap.state) {
      case MusicPlaybackState.idle:
      case MusicPlaybackState.error:
        if (_snap.isIdle && waitingForLatePrebuffer) {
          await _pauseBufferingWait();
          return;
        }
        final resume = _snap.isIdle ? _history.resumeCandidate : null;
        if (resume != null) {
          await playCachedTrack(
            resume.id,
            startPositionMs: _history.resumePositionMs,
            resumeRadioAfter: true,
          );
          return;
        }
        final gen = _bumpOpGen();
        _clearResumeAck();
        _continuation.onBeginContinuousPlay();
        await _startNewSegment(gen);
      case MusicPlaybackState.playing:
        final gen = _bumpOpGen();
        _clearResumeAck();
        _continuation.onPauseActivePlayback();
        _prebuffer.cancelWait();
        _snap.pauseNow();
        _notify();
        await bridge.musicPause();
        if (_disposed || gen != _opGen) return;
      case MusicPlaybackState.paused:
        await _resumeFromPaused();
      case MusicPlaybackState.generating:
        if (_continuation.isPromotedBuffering) {
          await _pauseBufferingWait();
          return;
        }
        final gen = _bumpOpGen();
        _continuation.disableContinuousRadio();
        await _stopInternal(gen, clearError: true);
        if (_disposed || gen != _opGen) return;
        _notify();
    }
  }

  Future<void> _resumeFromPaused() async {
    final gen = _bumpOpGen();
    _continuation.clearExplicitlyStopped();
    if (_continuation.bufferingPaused) {
      final isIdleThermalResume =
          _prebuffer.waitingThermalRecovery &&
          !_prebuffer.bufferedNext &&
          !_prebuffer.prebuffering;
      if (_continuation.shouldStartFreshOnBufferingResume(
        waitingThermalRecovery: _prebuffer.waitingThermalRecovery,
        bufferedNext: _prebuffer.bufferedNext,
        prebuffering: _prebuffer.prebuffering,
        allowAutoPrebuffer: allowAutoPrebuffer,
        isPlayingFavorite: _snap.playingFavoriteId != null,
      )) {
        _continuation.onBeginContinuousPlay();
        await _startNewSegment(gen, continueRolling: _tune.rollingContinuation);
        return;
      }
      _resumeAckGate.begin();
      _continuation.onResumeBufferingWait();
      _prebuffer.setAwaitingStartSegmentId(null);
      _enterLatePrebufferWait();
      _snap.state = isIdleThermalResume
          ? MusicPlaybackState.idle
          : (_prebuffer.bufferedNext || _prebuffer.prebuffering)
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
        _processMusicEvent(queuedEvent, fromReplay: true);
      }
      if (!_disposed && gen == _opGen) {
        if (_maybeTriggerEarlyPrebuffer(
          _snap.segmentId,
          npuReleased: _continuation.npuReleased,
        )) {
          _notify();
        }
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
    _continuation.onResumeActivePlayback(
      isPlayingFavorite: _snap.playingFavoriteId != null,
    );
    _snap.state = MusicPlaybackState.playing;
    _notify();
    await bridge.musicResume();
    if (_disposed || gen != _opGen) return;
    if (_maybeTriggerEarlyPrebuffer(
      _snap.segmentId,
      npuReleased: _continuation.npuReleased,
    )) {
      _notify();
    }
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
    await playCachedTrack(prevTrack.id, startPositionMs: 0);
  }

  Future<bool> playCachedTrack(
    String id, {
    int startPositionMs = 0,
    bool resumeRadioAfter = false,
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
    _clearBufferState();
    _history.clearResumeCandidate();
    _rolling.resetCounters();
    _continuation.clearExplicitlyStopped();
    if (resumeRadioAfter) {
      _continuation.onBeginContinuousPlay();
    } else {
      _continuation.onFavoriteStart();
    }
    final clampedStart = cached != null && cached.durationMs > 0
        ? startPositionMs.clamp(0, cached.durationMs)
        : (startPositionMs < 0 ? 0 : startPositionMs);
    _snap.beginCachedTrack(
      id: id,
      startPositionMs: clampedStart,
      cachedDurationMs: cached?.durationMs ?? 0,
    );
    _notify();
    try {
      final res = await bridge.musicPlayCachedTrack(
        id,
        startPositionMs: clampedStart,
      );
      if (_disposed || gen != _opGen) return false;
      if (!res.ok) {
        _continuation.clearNpuReleased();
        _snap.applyTrackOpenFailure(code: res.code, isCached: true);
        _notify();
        return false;
      }
      if (cached != null) {
        _history.promoteTrackToFront(cached, positionMs: clampedStart);
      }
      if (resumeRadioAfter && allowAutoPrebuffer) _triggerPrebuffer(id);
      return true;
    } finally {
      if (_loadingCachedTrackOpGen == loadGen) _loadingCachedTrackOpGen = null;
    }
  }

  Future<bool> promoteCachedToFavorite(String id) =>
      _favoritesController.promoteCached(id);

  Future<void> handoffPrebufferedNext() =>
      _performPrebufferHandoff(fallbackOnMissing: false);

  void _prepareSkipTransitionState(String? awaitingPrebufId) {
    _history.recordPreviousTrack(
      _snap.playingCachedId ??
          (_snap.segmentId.isNotEmpty ? _snap.segmentId : null),
    );
    _benchmark.clear();
    _history.clearResumeCandidate();
    _snap.playingCachedId = null;
    _loadingCachedTrackOpGen = null;
    _continuation.onSkipNext();
    _clearResumeAck();
    _prebuffer.clearErrorRetries();
    _prebuffer.cancelWait();
    if (awaitingPrebufId != null) {
      _prebuffer.setAwaitingStartSegmentId(awaitingPrebufId);
    }
  }

  Future<void> _performPrebufferHandoff({
    required bool fallbackOnMissing,
  }) async {
    if (_disposed ||
        !_prebuffer.bufferedNext ||
        _snap.playingFavoriteId != null) {
      return;
    }
    final targetPrebufId = _prebuffer.prebufferedSegmentId;
    final gen = fallbackOnMissing ? _bumpOpGen() : _opGen;
    if (fallbackOnMissing) {
      _prepareSkipTransitionState(targetPrebufId);
      unawaited(loadSessionHistory(expectedGen: gen));
    }
    final res = await bridge.musicCrossfadeToNext(automatic: false);
    if (_disposed ||
        gen != _opGen ||
        _prebuffer.prebufferedSegmentId != targetPrebufId) {
      return;
    }
    if (res.ok || res.code == 'ALREADY_TRANSITIONING') {
      if (!fallbackOnMissing) {
        _prepareSkipTransitionState(targetPrebufId);
        unawaited(loadSessionHistory(expectedGen: _bumpOpGen()));
      }
      if (res.ok) _rolling.promotePrebufferedMeta(targetPrebufId);
      _prebuffer.markCrossfadeStarted();
      _notify();
      return;
    }
    if (!fallbackOnMissing) {
      _prebuffer.setAwaitingStartSegmentId(null);
      _prebuffer.syncBufferedSnapshot(bufferedNext: false, bufferedMs: 0);
      _notify();
      return;
    }
    _prebuffer.setAwaitingStartSegmentId(null);
    await _startNewSegment(gen, continueRolling: false);
  }

  Future<void> skipNext() async {
    if (_disposed) return;
    if (_prebuffer.bufferedNext &&
        _snap.playingFavoriteId == null &&
        !_tune.rollingContinuation) {
      await _performPrebufferHandoff(fallbackOnMissing: true);
      return;
    }
    _prepareSkipTransitionState(null);
    final gen = _bumpOpGen();
    _rolling.resetSession(enabled: _tune.rollingContinuation);
    unawaited(loadSessionHistory(expectedGen: gen));
    await _startNewSegment(gen, continueRolling: false);
  }

  Future<void> selectPreset(String presetId) {
    final nextStation = _studioController.stationById(presetId);
    return applyTune(
      MusicTuneConfig(
        presetId: nextStation.id,
        stationSnapshot: nextStation,
        durationSecs: _tune.durationSecs,
        rollingContinuation: _tune.rollingContinuation,
        renderMode: _tune.renderMode,
      ),
    );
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
    String keyscale = 'C minor',
    String timesignature = '4',
    String defaultLyrics = '',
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
    int? paletteIndex,
    String? defaultLyrics,
  }) => _studioController.saveStationEdit(
    id: id,
    frequencyMhz: frequencyMhz,
    customName: customName,
    caption: caption,
    bpm: bpm,
    paletteIndex: paletteIndex,
    defaultLyrics: defaultLyrics,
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

  Future<bool> deleteLyricDraft(String id) =>
      _studioController.deleteLyricDraft(id);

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
      continueRolling: false,
      durationSecsOverride: kProbeSegmentDurationSecs,
      isProbe: true,
    );
  }

  Future<void> applyTune(
    MusicTuneConfig nextTune, {
    bool startImmediately = false,
    int? seedOverride,
  }) async {
    if (_disposed) return;
    _benchmark.clear();
    final resolvedStation =
        nextTune.stationSnapshot ??
        _studioController.stationById(nextTune.presetId);
    final resolvedTune = nextTune.copyWith(stationSnapshot: resolvedStation);
    final oldPalette = palette;
    _tune = resolvedTune;
    _rolling.resetSession(enabled: _tune.rollingContinuation);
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
    _clearBufferState();
    if (shouldStart) {
      _continuation.onBeginContinuousPlay();
    } else {
      _continuation.onApplyTune(wasActive: false);
    }
    _snap.clearActiveTrackOverrides();
    _history.clearResumeCandidate(dismiss: true);
    if (!shouldStart) {
      _snap.resetIdleTuneMetrics();
      _scheduleWarmup();
      _notify();
      return;
    }
    _warmup.cancel();
    await _startNewSegment(
      gen,
      continueRolling: false,
      seedOverride: seedOverride,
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
    final targetSegmentId = _snap.segmentId;
    final meta = _rolling.resolveFavoriteMetadata(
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
      seed: _rolling.currentSeed,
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
        _snap.pauseNow();
        _notify();
        await bridge.musicPause();
        return !_disposed && gen == _opGen;
      }
      if (_snap.isPaused) {
        final gen = _bumpOpGen();
        _snap.state = MusicPlaybackState.playing;
        _notify();
        await bridge.musicResume();
        return !_disposed && gen == _opGen;
      }
    }
    return playFavorite(id);
  }

  Future<bool> playFavorite(String id) async {
    if (_disposed || id.trim().isEmpty) return false;
    _history.recordPreviousTrack(
      _snap.playingCachedId ?? (!_snap.isIdle ? _snap.segmentId : null),
      nextId: id,
    );
    _benchmark.clear();
    final gen = _bumpOpGen();
    _loadingCachedTrackOpGen = null;
    _warmup.cancel();
    _clearBufferState();
    _continuation.onFavoriteStart();
    _rolling.resetCounters();
    _history.clearResumeCandidate();
    _snap.beginFavorite(id);
    _notify();
    final res = await bridge.musicPlayFavorite(id);
    if (_disposed || gen != _opGen) return false;
    if (!res.ok) {
      _continuation.clearNpuReleased();
      _snap.applyTrackOpenFailure(code: res.code, isCached: false);
      _notify();
      return false;
    }
    return true;
  }

  Future<bool> deleteFavorite(String id) => _favoritesController.deleteFavorite(
    id,
    onDeleted: () async {
      if (_snap.playingFavoriteId == id) {
        await _stopInternal(_bumpOpGen(), clearError: true);
      }
    },
  );

  Future<void> stop() async {
    if (_disposed) return;
    final gen = _bumpOpGen();
    _continuation.onStop();
    await _stopInternal(gen, clearError: true);
    if (_disposed || gen != _opGen) return;
    _notify();
  }

  void _resetToIdleSnapshot({required bool clearError}) {
    _clearBufferState();
    _continuation.onReset();
    _loadingCachedTrackOpGen = null;
    _rolling.clearMeta();
    _benchmark.clear();
    _rolling.clearSession();
    _snap.resetToIdle(clearError: clearError);
  }

  SegmentMetaSnapshot _snapshotMetaForCurrentTune({
    required String segmentId,
    required String? rollingSessionId,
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
      rollingSessionId: rollingSessionId,
    );
  }

  Future<void> _startNewSegment(
    int gen, {
    bool continueRolling = false,
    double? durationSecsOverride,
    bool isProbe = false,
    int? seedOverride,
  }) async {
    if (_disposed || gen != _opGen) return;
    final seed = _rolling.allocateSeed(preferredSeed: seedOverride);
    final segId = generateSecureStudioId(isProbe ? 'probe_' : 'seg_');
    final rolling = _rolling.prepareForNewSegment(
      isProbe: isProbe,
      rollingEnabled: _tune.rollingContinuation,
      requestedContinue: continueRolling,
      isRollingRadioSession: _isRollingRadioSession,
      lastObservedPosMs: _snap.lastObservedPosMs,
      durationMs: _snap.durationMs,
    );
    final activeSid = rolling.activeSessionId;
    final shouldContinue = rolling.continueRolling;
    final reqDuration = durationSecsOverride ?? _tune.effectiveDurationSecs;
    if (isProbe) {
      _benchmark.begin(segId);
    } else if (_benchmark.hasActiveSegment) {
      _benchmark.clear();
    }
    _rolling.setPrebufferedMeta(null);
    _warmup.cancel();
    _clearBufferState();
    _continuation.onStartNewSegment();
    if (isProbe) _continuation.disableContinuousRadio();
    _loadingCachedTrackOpGen = null;
    _history.clearResumeCandidate();
    final meta = _snapshotMetaForCurrentTune(
      segmentId: segId,
      rollingSessionId: activeSid,
    );
    _rolling.setActiveMeta(meta);
    _prebuffer.setAwaitingStartSegmentId(segId);
    _rolling.setCurrentSeed(seed);
    _snap.beginGeneratingSegment(segmentId: segId, durationSecs: reqDuration);
    _notify();

    final res = await bridge.musicStartSegment(
      requestJson: _tune.toRequestJson(
        seed: seed,
        rollingSessionId: activeSid,
        continueRolling: shouldContinue,
        durationSecsOverride: reqDuration,
      ),
      segmentId: segId,
      presetId: _tune.presetId,
      seed: seed,
      lyricId: meta.lyricId,
    );
    if (_disposed || gen != _opGen) return;
    if (res.ok) {
      if (!isProbe) _continuation.recordSegmentPlayed(segId);
      _notify();
      return;
    }
    if (res.reloading && _snap.segmentId == segId) {
      _continuation.onStop();
      _resetToIdleSnapshot(clearError: true);
      _notify();
      return;
    }
    if (_snap.segmentId == segId) {
      _prebuffer.setAwaitingStartSegmentId(null);
      _continuation.onStartSegmentFailed();
      if (_benchmark.isActiveFor(segId)) {
        _benchmark.clear(error: 'START_FAILED');
      }
      _snap.state = MusicPlaybackState.error;
      _snap.errorMessage = 'START_FAILED';
      _notify();
    }
  }

  Future<void> _stopInternal(int gen, {required bool clearError}) async {
    _warmup.cancel();
    _continuation.onStop();
    _resetToIdleSnapshot(clearError: clearError);
    await bridge.musicStop();
    if (_disposed || gen != _opGen) return;
  }

  void _onMusicEvent(MusicPlaybackEvent event) =>
      _processMusicEvent(event, fromReplay: false);

  void _processMusicEvent(
    MusicPlaybackEvent event, {
    required bool fromReplay,
  }) {
    if (_disposed || !_active) return;
    if (_resumeAckGate.bufferIfInFlight(event, fromReplay: fromReplay)) return;
    final isOneShot = event.remoteAction != null || event.prebufferCancelled;
    final seqCheck = _reattach.acceptLiveEventSeq(
      event.eventSeq,
      isOneShot: isOneShot,
    );
    if (!seqCheck.accepted) return;
    final forSession = isMusicEventForCurrentSession(
      incomingSegmentId: event.segmentId,
      isIdleState: event.state == MusicPlaybackState.idle,
      prebufferCancelled: event.prebufferCancelled,
      prebufferSegmentId: event.prebufferSegmentId,
      remoteAction: event.remoteAction,
      currentSegmentId: _snap.segmentId,
      prebufferedSegmentId: _prebuffer.prebufferedSegmentId,
      playingFavoriteId: _snap.playingFavoriteId,
      incomingRollingSessionId: event.rollingSessionId,
      currentRollingSessionId: _rolling.sessionId ?? '',
      isStrictlyNewerEventSeq: seqCheck.strictlyNewer,
    );
    if (!forSession) return;
    if (!isOneShot) _reattach.markLiveEventReceived();

    if (event.remoteAction != null && _handleRemoteActionEvent(event)) return;
    if (event.prebufferCancelled) {
      _prebufferDriver.handleCancelled(event);
      return;
    }
    if (_continuation.explicitlyStopped) return;

    final prevThermal = _snap.thermalLevel;
    if (_continuation.bufferingPaused) {
      final absorbed = _continuation.reconcileBufferingPausedEvent(
        state: event.state,
        error: event.error,
        incomingSegmentId: event.segmentId,
        currentSegmentId: _snap.segmentId,
        eventNpuReleased: event.npuReleased,
        waitingThermalRecovery: _prebuffer.waitingThermalRecovery,
        prebuffering: _prebuffer.prebuffering,
        bufferedNext: _prebuffer.bufferedNext,
      );
      if (!absorbed) {
        _prebuffer.cancelWait();
      } else {
        if (event.bufferedNext) {
          _prebuffer.absorbBufferedNext(event.bufferedMs);
        } else if (_prebufferDriver.matchesPendingHeartbeat(event)) {
          _prebuffer.recordPrebufferProgress(
            stage: event.prebufferStage,
            current: event.prebufferStageCurrent,
            total: event.prebufferStageTotal,
          );
        }
        _snap.applyBufferingPausedProgress(event);
        _notify();
        return;
      }
    }

    if (_resumeAckGate.shouldDropEvent(event)) return;
    final isActiveOrIdle =
        event.state == MusicPlaybackState.playing ||
        event.state == MusicPlaybackState.generating ||
        event.state == MusicPlaybackState.idle;
    if (_prebuffer.shouldDropStaleSegmentEvent(
      incomingSegmentId: event.segmentId,
      isActiveOrIdle: isActiveOrIdle,
    )) {
      return;
    }

    final wasDetachedIdle =
        !isOneShot &&
        _snap.segmentId.isEmpty &&
        _isStandardRadioMode &&
        !_continuation.continuousRadioActive &&
        !_continuation.explicitlyStopped;
    final segmentChanged = _applyEvent(event);
    if (!isOneShot) {
      _reattach.recordActivateEvent(event, eligible: _isStandardRadioMode);
      if (_reattach.awaitingActivateFinalize &&
          segmentChanged &&
          _isStandardRadioMode) {
        _syncStationPresetIfMatched(event.presetId);
      }
    }
    final prebufferAdvanced = _hydrateReattachedLiveState(
      event,
      segmentChanged: segmentChanged,
      isReattachSnapshot: _reattach.awaitingInitialSnapshot || wasDetachedIdle,
    );
    if (!isOneShot) _reattach.completeInitialSnapshot();
    final wasThermalWaiting =
        _prebuffer.waitingThermalRecovery ||
        (prevThermal == 'critical' && _prebuffer.waitingForLatePrebuffer);
    if (prebufferAdvanced &&
        _prebuffer.waitingForLatePrebuffer &&
        !_continuation.bufferingPaused &&
        allowAutoPrebuffer &&
        !wasThermalWaiting) {
      _armLatePrebufferTimer();
    }
    _prebufferDriver.handlePostApplyContinuation(
      event,
      segmentChanged: segmentChanged,
      wasThermalWaiting: wasThermalWaiting,
      isBenchmarkSegment: _benchmark.matchesEither(
        _snap.segmentId,
        event.segmentId,
      ),
    );
  }

  bool _handleRemoteActionEvent(MusicPlaybackEvent event) {
    final remote = event.remoteAction;
    if (!_remoteActionGate.accept(
      remoteAction: remote,
      remoteActionSeq: event.remoteActionSeq,
    )) {
      return false;
    }
    _clearResumeAck();
    _snap.thermalLevel = event.thermalLevel;
    if (remote == 'stop') {
      _bumpOpGen();
      _continuation.onStop();
      _resetToIdleSnapshot(clearError: false);
      _notify();
      return true;
    }
    if (remote == 'pause') {
      _bumpOpGen();
      _continuation.onRemotePause(bufferingPaused: event.bufferingPaused);
      if (event.bufferingPaused) {
        _prebuffer.cancelTimer();
      } else {
        _prebuffer.cancelWait();
      }
      _snap.pauseNow();
      _notify();
      return true;
    }
    if (remote == 'play') {
      final playOpGen = _bumpOpGen();
      _continuation.onRemotePlay(
        bufferingPaused: event.bufferingPaused,
        state: event.state,
        isPlayingFavorite:
            _snap.playingFavoriteId != null || _isBenchmarkSegmentActive,
      );
      if (_isBenchmarkSegmentActive) _continuation.disableContinuousRadio();
      final recovery = classifyRemotePlay(
        remoteHandled: event.remoteHandled,
        state: event.state,
        eventBufferedNext: event.bufferedNext,
        eventPrebufferSegmentId: event.prebufferSegmentId,
        explicitlyStopped: _continuation.explicitlyStopped,
        isPlayingFavorite: _snap.playingFavoriteId != null,
        localPrebuffering: _prebuffer.prebuffering,
        localBufferedNext: _prebuffer.bufferedNext,
      );
      if (event.state == MusicPlaybackState.playing ||
          event.state == MusicPlaybackState.generating) {
        _prebuffer.cancelWait();
      } else if (recovery == RemotePlayRecovery.resumingIntoWait) {
        _prebuffer.setAwaitingStartSegmentId(null);
      }
      _applyEvent(event);
      if (recovery == RemotePlayRecovery.resumingIntoWait) {
        _enterLatePrebufferWait();
        if (_snap.isIdle) _snap.state = MusicPlaybackState.generating;
      } else if (recovery == RemotePlayRecovery.unhandledIdleRecovery) {
        _prebuffer.failInFlightPrebuffer();
        if (!allowAutoPrebuffer) {
          _prebuffer.setAwaitingStartSegmentId(null);
          _enterLatePrebufferWait();
        } else {
          _prebuffer.cancelWait();
          unawaited(
            _startNewSegment(
              playOpGen,
              continueRolling: _tune.rollingContinuation,
            ),
          );
        }
      } else {
        _maybeTriggerEarlyPrebuffer(
          _snap.segmentId,
          npuReleased: _continuation.npuReleased,
        );
      }
      _notify();
      return true;
    }
    if (remote == 'skip_next') {
      if (!event.remoteHandled) {
        unawaited(skipNext());
        return true;
      }
      _bumpOpGen();
      return false;
    }
    return false;
  }

  bool _maybeTriggerEarlyPrebuffer(
    String segmentId, {
    required bool npuReleased,
  }) => _prebufferDriver.maybeTriggerEarly(segmentId, npuReleased: npuReleased);

  bool _applyEvent(MusicPlaybackEvent event) {
    final segmentChanged =
        event.segmentId.isNotEmpty &&
        _snap.segmentId.isNotEmpty &&
        event.segmentId != _snap.segmentId;
    final awaitingId = _prebuffer.awaitingStartSegmentId;
    final confirmedStart =
        (event.state == MusicPlaybackState.playing ||
            event.state == MusicPlaybackState.generating) &&
        (awaitingId == null || event.segmentId == awaitingId);

    if (segmentChanged) {
      _history.recordPreviousTrack(
        _snap.playingCachedId ?? _snap.segmentId,
        nextId: event.segmentId,
      );
      final prevRollingSid = _rolling.activeMeta?.rollingSessionId;
      if (_snap.playingCachedId != null &&
          event.segmentId != _snap.playingCachedId) {
        _snap.playingCachedId = null;
      }
      _rolling.promotePrebufferedMeta(event.segmentId);
      if (event.hasAuthoritativeRolling) {
        _syncAuthoritativeRolling(
          event,
          requirePositiveProgressForEnable: true,
          clearWhenEmpty: true,
        );
      } else {
        _rolling.reconcileLocalSegmentChange(
          prevRollingSessionId: prevRollingSid,
          isRollingRadioSession: _isRollingRadioSession,
          lastObservedPosMs: _snap.lastObservedPosMs,
          durationMs: _snap.durationMs,
        );
      }
      _prebuffer.onSegmentChanged(event.segmentId);
      _snap.lastObservedPosMs = 0;
      unawaited(loadSessionHistory(expectedGen: _opGen));
    } else if (event.hasAuthoritativeRolling && _isStandardRadioMode) {
      _syncAuthoritativeRolling(
        event,
        requirePositiveProgressForEnable: true,
        clearWhenEmpty:
            (event.state == MusicPlaybackState.idle &&
                !_prebuffer.prebuffering &&
                !_prebuffer.waitingForLatePrebuffer &&
                !_continuation.isPromotedBuffering) ||
            event.state == MusicPlaybackState.error,
      );
    }
    if (confirmedStart) _prebuffer.cancelWait();

    _continuation.reconcileEvent(
      state: event.state,
      incomingSegmentId: event.segmentId,
      segmentChanged: segmentChanged,
      eventBufferingPaused: event.bufferingPaused,
      eventPromotedBuffering: event.promotedBuffering,
      eventNpuReleased: event.npuReleased,
      isPlayingFavorite: _snap.playingFavoriteId != null,
    );
    if (event.seed > 0) _rolling.setCurrentSeed(event.seed);
    _prebuffer.syncBufferedSnapshot(
      bufferedNext: event.bufferedNext,
      bufferedMs: event.bufferedMs,
    );
    _snap.applyEventTelemetry(event);
    if (event.state == MusicPlaybackState.playing ||
        event.state == MusicPlaybackState.generating) {
      _history.clearResumeCandidate();
    }
    if (event.state == MusicPlaybackState.error) {
      _clearResumeAck();
      _prebuffer.cancelWait();
    }
    final recordedProbe = _benchmark.handleRenderStage(
      eventSegmentId: event.segmentId,
      state: event.state,
      stage: event.stage,
      renderComplete: event.renderComplete,
      error: event.error,
      segmentChanged: segmentChanged,
    );
    if (recordedProbe != null) {
      unawaited(_studioController.commitBenchmarkRecord(recordedProbe));
    }
    return segmentChanged;
  }

  void _enterLatePrebufferWait() => _prebufferDriver.enterLateWait();

  void _armLatePrebufferTimer() => _prebufferDriver.armTimer();

  void _triggerPrebuffer(String forSegmentId) =>
      _prebufferDriver.triggerPrebuffer(forSegmentId);

  @override
  void dispose() {
    _disposed = true;
    _bumpOpGen();
    _warmup.dispose();
    _clearResumeAck();
    _studioController.dispose();
    _favoritesController.dispose();
    _prebuffer.dispose();
    final sub = _eventSub;
    _eventSub = null;
    if (sub != null) unawaited(sub.cancel());
    // Intentionally do NOT call bridge.musicStop(): MusicSessionHost owns the
    // process-level player across widget/Activity rebuilds. Only explicit
    // deactivate() (switching away to TTS) stops playback.
    super.dispose();
  }
}
