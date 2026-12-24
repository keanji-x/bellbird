import 'dart:async';

import 'package:flutter/foundation.dart';

import '../studio/fm_station_store.dart';
import '../studio/lyrics_notebook.dart';
import 'music_radio_models.dart';
import '../../../core/platform/tts_platform_channel.dart';
import '../../../core/design/morandi_palettes.dart';
import 'music_continuation_state.dart';
import '../library/music_favorites_state.dart';
import 'music_prebuffer_state.dart';
import 'music_radio_policy.dart';
import 'music_resume_ack_gate.dart';

/// Pure [ChangeNotifier] driving Infinity FM endless radio playback,
/// 30%-threshold automatic prebuffering, late-prebuffer continuation,
/// 2 s equal-power crossfade skipping, and local 48 kHz stereo WAV favorites.
///
/// Lazy lifecycle: does NOT subscribe to native event streams in the
/// constructor. Call [activate] when entering music modality and [deactivate]
/// when leaving (both [deactivate] and [dispose] unsubscribe and stop native
/// audio when active).
class MusicRadioController extends ChangeNotifier {
  MusicRadioController({
    required this.bridge,
    int initialSeed = 1001,
    this.savedBannerDuration = const Duration(seconds: 3),
    this.latePrebufferTimeout = const Duration(seconds: 60),
    this.channelWarmupDebounce = const Duration(milliseconds: 300),
    int Function()? nowMs,
  }) : _nextSeed = initialSeed,
       _nowMs = nowMs ?? (() => DateTime.now().millisecondsSinceEpoch),
       _favoritesState = MusicFavoritesState(
         savedBannerDuration: savedBannerDuration,
       ),
       _prebuffer = MusicPrebufferState(
         latePrebufferTimeout: latePrebufferTimeout,
       ),
       _remoteActionGate = MusicRemoteActionGate(nowMs: nowMs);

  static const int maxPrebufferErrorRetries =
      MusicPrebufferState.maxPrebufferErrorRetries;

  final VoicePlatformBridge bridge;
  final Duration savedBannerDuration;
  final Duration latePrebufferTimeout;
  final Duration channelWarmupDebounce;
  final int Function() _nowMs;

  final FmStationStore _studio = FmStationStore();
  Future<void>? _studioLoadFuture;
  Future<void> _studioWriteQueue = Future<void>.value();
  bool _studioLoaded = false;
  _SegmentMetaSnapshot? _activeSegmentMeta;
  _SegmentMetaSnapshot? _prebufferedSegmentMeta;
  final MusicFavoritesState _favoritesState;
  final MusicPrebufferState _prebuffer;
  final MusicRemoteActionGate _remoteActionGate;
  final MusicResumeAckGate _resumeAckGate = MusicResumeAckGate();
  final MusicContinuationState _continuation = MusicContinuationState();

  StreamSubscription<MusicPlaybackEvent>? _eventSub;
  bool _disposed = false;
  bool _active = false;
  MusicSessionHistory _sessionHistory = const MusicSessionHistory();
  MusicCachedTrack? _resumeCandidate;
  int _resumePositionMs = 0;
  bool _resumeDismissedByUser = false;
  int _seekableMs = 0;
  List<double> _waveformPeaks = const [];
  String? _playingCachedId;
  String? _previousPlayedTrackId;

  /// Independent token for an in-flight `musicPlayCachedTrack` disk load.
  /// Decoupled from [_opGen] so pressing Pause mid-load never prematurely lifts
  /// seek protection before the WAV load settles or is superseded by a new track.
  int _loadingCachedTrackSeq = 0;
  int? _loadingCachedTrackOpGen;

  /// Monotonic operation generation incremented on every user transport/config
  /// change so stale async completions can never overwrite newer state.
  int _opGen = 0;

  /// Highest monotonic native state-snapshot `eventSeq` processed across this
  /// controller's lifetime (one-shot `remoteAction` / `prebufferCancelled`
  /// events are never dropped by this sequence gate).
  int _lastStateEventSeq = 0;

  /// Tracks whether any live non-one-shot event arrived after `activate()`
  /// subscribed to `_eventSub`, so a late stale `musicGetState()` snapshot can
  /// never roll state backwards across an automatic track transition.
  bool _receivedLiveEventSinceActivate = false;
  bool _awaitingInitialSnapshot = false;
  bool _awaitingActivateFinalize = false;
  int _activateGen = 0;
  MusicPlaybackEvent? _latestLiveEventDuringActivate;
  String? _latestActivatePresetId;

  /// Monotonic sequence incremented on every favorites list query and after
  /// successful deletion so late out-of-order responses never revert state.
  int _favoritesLoadSeq = 0;

  /// True only after the active favorite clip has emitted a matching `playing`
  /// event; prevents loading-time/paused `idle` snapshots from clearing it.
  bool _favoriteHasStartedPlaying = false;

  MusicTuneConfig _tune = const MusicTuneConfig();
  MusicPlaybackState _state = MusicPlaybackState.idle;
  MusicGenStage _stage = MusicGenStage.none;
  int _stageCurrent = 0;
  int _stageTotal = 0;
  int _positionMs = 0;
  int _durationMs = 0;
  double _amplitude = 0.0;
  String _segmentId = '';
  int _currentSeed = 0;
  int _nextSeed;
  final List<int> _pinnedSeedsToSkip = [];
  int _lastObservedPosMs = 0;
  int _listenedMs = 0;
  String? _playingFavoriteId;
  String? _errorMessage;
  String? _rollingSessionId;
  int _rollingSeq = 0;
  int _rollingAccumulatedMs = 0;
  int _rollingSegmentCount = 0;
  String _thermalLevel = 'normal';
  String? _lastWarmupKey;
  Timer? _warmupDebounceTimer;
  int _activeEngineGeneration = -1;
  MusicRenderMode? _benchmarkMode;
  String? _benchmarkSegmentId;
  int? _benchmarkStartedAtMs;
  bool _benchmarkTimingFromComposing = false;
  bool _benchmarkRecorded = false;
  String? _probeError;

  MorandiPalette _fromPalette = FmStation.defaultStations.first.palette;
  int _paletteEpoch = 0;

  // --- Public read-only getters ---
  bool get active => _active;
  bool get continuousRadioActive => _continuation.continuousRadioActive;
  bool get waitingForLatePrebuffer => _prebuffer.waitingForLatePrebuffer;
  bool get bufferingPaused => _continuation.bufferingPaused;
  bool get isPromotedBuffering => _continuation.isPromotedBuffering;
  bool get npuReleased => _continuation.npuReleased;
  bool get waitingThermalRecovery => _prebuffer.waitingThermalRecovery;
  FmStationStore get studio => _studio;
  List<FmStation> get stations => _studio.stations;
  FmStation get station => _studio.stationById(_tune.presetId);
  List<LyricDraft> get lyricsNotebook => _studio.allLyrics;
  Map<MusicRenderMode, MusicQualityProbeRecord> get probeRecords =>
      _studio.probeRecords;
  MusicRenderMode? get probingRenderMode =>
      _benchmarkRecorded ? null : _benchmarkMode;
  String? get probeError => _probeError;
  MusicTuneConfig get tune => _tune;
  MusicPlaybackState get state => _state;
  MusicGenStage get stage => _stage;
  int get stageCurrent => _stageCurrent;
  int get stageTotal => _stageTotal;
  int get positionMs => _positionMs;
  int get durationMs => _durationMs;
  bool get bufferedNext => _prebuffer.bufferedNext;
  int get bufferedMs => _prebuffer.bufferedMs;
  MusicGenStage get prebufferStage => _prebuffer.prebufferStage;
  int get prebufferStageCurrent => _prebuffer.prebufferStageCurrent;
  int get prebufferStageTotal => _prebuffer.prebufferStageTotal;
  double get amplitude => _amplitude;
  String get segmentId => _segmentId;
  int get currentSeed => _currentSeed;
  int get segmentsPlayed => _continuation.segmentsPlayed;
  int get listenedMs => _listenedMs;
  bool get prebuffering => _prebuffer.prebuffering;
  List<MusicFavorite> get favorites => _favoritesState.favorites;
  bool get savingFavorite => _favoritesState.savingFavorite;
  bool get savedBannerActive => _favoritesState.savedBannerActive;
  bool get saveFailedBanner => _favoritesState.saveFailedBanner;
  String? get playingFavoriteId => _playingFavoriteId;
  String? get playingCachedId => _playingCachedId;
  List<MusicCachedTrack> get recentTracks => _sessionHistory.tracks;
  MusicCachedTrack? get resumeCandidate => _resumeCandidate;
  int get resumePositionMs => _resumePositionMs;
  int get seekableMs =>
      _seekableMs > 0 ? _seekableMs : (_resumeCandidate?.durationMs ?? 0);
  List<double> get waveformPeaks => _waveformPeaks;
  String? get errorMessage => _errorMessage;
  String? get rollingSessionId => _rollingSessionId;
  int get rollingAccumulatedMs => _rollingAccumulatedMs;
  int get rollingSegmentCount => _rollingSegmentCount;
  String get thermalLevel => _thermalLevel;
  double get prebufferTriggerRatio =>
      prebufferTriggerRatioForThermal(_thermalLevel);
  bool get allowAutoPrebuffer => allowsAutoPrebufferForThermal(_thermalLevel);
  bool get isPlaying => _state == MusicPlaybackState.playing;
  bool get isGenerating => _state == MusicPlaybackState.generating;
  bool get isPaused => _state == MusicPlaybackState.paused;
  bool get isCurrentSegmentFavorited =>
      _favoritesState.isSegmentFavorited(_segmentId);
  MorandiPalette get palette => station.palette;
  MorandiPalette get fromPalette => _fromPalette;
  int get paletteEpoch => _paletteEpoch;

  bool get _isSessionActive =>
      _state == MusicPlaybackState.playing ||
      _state == MusicPlaybackState.paused ||
      _state == MusicPlaybackState.generating;

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  /// Increments [_opGen] and clears any in-flight `activate()` snapshot window
  /// so user or lifecycle operations can never leave `_awaitingInitialSnapshot`
  /// stuck at `true`.
  int _bumpOpGen() {
    _awaitingInitialSnapshot = false;
    _awaitingActivateFinalize = false;
    _latestLiveEventDuringActivate = null;
    _latestActivatePresetId = null;
    return ++_opGen;
  }

  /// Subscribes to native music events, loads saved WAV favorites + session
  /// resume history, and syncs live state from the process-level host.
  Future<void> activate({int engineGeneration = 0}) async {
    if (_disposed || _active) return;
    _active = true;
    _activeEngineGeneration = engineGeneration;
    _lastWarmupKey = null;
    // Reset seq & live-event tracking strictly BEFORE subscribing _eventSub.
    _lastStateEventSeq = 0;
    _receivedLiveEventSinceActivate = false;
    _awaitingInitialSnapshot = true;
    _awaitingActivateFinalize = true;
    _latestLiveEventDuringActivate = null;
    _latestActivatePresetId = null;
    _resumeDismissedByUser = false;
    _continuation.clearExplicitlyStopped();
    final gen = ++_opGen;
    final activateGen = ++_activateGen;
    _eventSub ??= bridge.musicEvents().listen(_onMusicEvent, onError: (_) {});
    try {
      await Future.wait([
        loadStudio(expectedGen: gen),
        loadFavorites(expectedGen: gen),
        loadSessionHistory(expectedGen: gen),
        _syncStateFromNative(gen),
      ]);
    } finally {
      if (activateGen == _activateGen) {
        _awaitingInitialSnapshot = false;
        _awaitingActivateFinalize = false;
      }
    }
    final latestSnapshot = _latestLiveEventDuringActivate;
    final latestPresetId = _latestActivatePresetId;
    _latestLiveEventDuringActivate = null;
    _latestActivatePresetId = null;
    if (_disposed || gen != _opGen) return;
    _restoreSessionFromSnapshot(
      latestSnapshot,
      presetIdOverride: latestPresetId,
    );
    _applyResumeCandidateIfIdle();
    _cancelWarmupDebounce();
    _triggerWarmup();
    _notify();
  }

  /// Tracks the latest accepted state snapshot during `activate()` while
  /// retaining `presetId` only across updates for the same segment ID.
  void _recordLatestActivateEvent(MusicPlaybackEvent event) {
    if (!_awaitingActivateFinalize ||
        _playingCachedId != null ||
        _playingFavoriteId != null ||
        _benchmarkSegmentId != null) {
      return;
    }
    final prev = _latestLiveEventDuringActivate;
    if (event.presetId.isNotEmpty) {
      _latestActivatePresetId = event.presetId;
    } else if (prev != null &&
        event.segmentId.isNotEmpty &&
        prev.segmentId.isNotEmpty &&
        event.segmentId != prev.segmentId) {
      _latestActivatePresetId = null;
    }
    _latestLiveEventDuringActivate = event;
  }

  void _syncStationPresetIfMatched(String resolvedPresetId) {
    if (resolvedPresetId.isEmpty || resolvedPresetId == 'favorite') return;
    final matched = _studio.findById(resolvedPresetId);
    if (matched != null && matched.id != _tune.presetId) {
      final oldPalette = _tune.station.palette;
      _tune = _tune.copyWith(
        presetId: matched.id,
        stationSnapshot: matched,
      );
      if (oldPalette.key != matched.palette.key) {
        _fromPalette = oldPalette;
        _paletteEpoch++;
      }
    }
  }

  /// Restores active continuous radio continuation, station preset, and
  /// favorite/probe classification when rebinding to a live `MusicSessionHost`.
  void _restoreSessionFromSnapshot(
    MusicPlaybackEvent? snapshot, {
    String? presetIdOverride,
  }) {
    if (snapshot == null ||
        _playingCachedId != null ||
        _playingFavoriteId != null ||
        _benchmarkSegmentId != null) {
      return;
    }
    final liveActive =
        _state == MusicPlaybackState.playing ||
        _state == MusicPlaybackState.paused ||
        _state == MusicPlaybackState.generating;
    if (!liveActive) return;
    if (snapshot.segmentId.isNotEmpty &&
        _segmentId.isNotEmpty &&
        snapshot.segmentId != _segmentId) {
      return;
    }
    final resolvedPresetId = snapshot.presetId.isNotEmpty
        ? snapshot.presetId
        : (presetIdOverride ?? '');
    _syncStationPresetIfMatched(resolvedPresetId);
    final activeSegId = _segmentId.isNotEmpty ? _segmentId : snapshot.segmentId;
    final isFavorite =
        resolvedPresetId == 'favorite' ||
        (activeSegId.isNotEmpty &&
            _favoritesState.favorites.any((f) => f.id == activeSegId));
    final isProbe = activeSegId.startsWith('probe_');
    if (isFavorite) {
      _playingFavoriteId = activeSegId;
      _favoriteHasStartedPlaying = _state == MusicPlaybackState.playing;
      _resetRollingCounters();
      _continuation.disableContinuousRadio();
      return;
    }
    if (isProbe) {
      _benchmarkSegmentId = activeSegId;
      _benchmarkRecorded = true;
      _resetRollingCounters();
      _continuation.disableContinuousRadio();
      return;
    }
    if (activeSegId.isNotEmpty) {
      final isPromotedWait =
          snapshot.promotedBuffering &&
          _state == MusicPlaybackState.generating;
      _continuation.onRestoreContinuousSession(
        activeSegId,
        promotedBuffering: isPromotedWait,
      );
      if (snapshot.hasAuthoritativeRolling) {
        if (snapshot.rollingSessionId.isNotEmpty) {
          _rollingSessionId = snapshot.rollingSessionId;
          _rollingAccumulatedMs = snapshot.rollingAccumulatedMs;
          _rollingSegmentCount = snapshot.rollingSegmentIndex;
          if (!_tune.rollingContinuation) {
            _tune = _tune.copyWith(rollingContinuation: true);
          }
        } else {
          _rollingSessionId = null;
          _resetRollingCounters();
        }
      } else if (_tune.rollingContinuation && _rollingSegmentCount <= 0) {
        _rollingSegmentCount = 1;
      }
    }
  }

  /// Loads the persistent 5-track LRU session cache & resume cursor.
  Future<void> loadSessionHistory({int? expectedGen}) async {
    try {
      final history = await bridge.musicGetSessionHistory();
      if (_disposed || (expectedGen != null && expectedGen != _opGen)) return;
      _sessionHistory = history;
      _applyResumeCandidateIfIdle();
      _notify();
    } catch (_) {
      // Best-effort session history read.
    }
  }

  void _applyResumeCandidateIfIdle() {
    if (_resumeDismissedByUser ||
        _state != MusicPlaybackState.idle ||
        _playingFavoriteId != null ||
        _playingCachedId != null ||
        _continuation.continuousRadioActive) {
      return;
    }
    final last = _sessionHistory.lastTrack;
    if (last == null) {
      _resumeCandidate = null;
      _resumePositionMs = 0;
      return;
    }
    _resumeCandidate = last;
    final clamped = last.durationMs > 0
        ? _sessionHistory.lastPositionMs.clamp(0, last.durationMs)
        : _sessionHistory.lastPositionMs;
    _resumePositionMs = clamped;
    _positionMs = clamped;
    _lastObservedPosMs = clamped;
    if (last.durationMs > 0) _durationMs = last.durationMs;
  }

  /// Invalidates cached warmup state when a hot-reload switches to a new
  /// ready music engine generation without deactivating this controller.
  void onEngineGenerationChanged(int engineGeneration) {
    if (_disposed || !_active || engineGeneration == _activeEngineGeneration) {
      return;
    }
    _activeEngineGeneration = engineGeneration;
    _lastWarmupKey = null;
    _cancelWarmupDebounce();
    _triggerWarmup();
  }

  /// Unsubscribes from native music events, cancels timers, and stops native audio.
  Future<void> deactivate() async {
    if (_disposed || !_active) return;
    _active = false;
    _activeEngineGeneration = -1;
    _lastWarmupKey = null;
    _lastStateEventSeq = 0;
    _receivedLiveEventSinceActivate = false;
    _awaitingInitialSnapshot = false;
    _latestLiveEventDuringActivate = null;
    _latestActivatePresetId = null;
    _resumeDismissedByUser = false;
    _previousPlayedTrackId = null;
    _loadingCachedTrackOpGen = null;
    _cancelWarmupDebounce();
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

  /// Convenience wrapper delegating to [activate] / [deactivate].
  Future<void> setActive(bool nextActive) =>
      nextActive ? activate() : deactivate();

  bool _matchesPendingPrebufferHeartbeat(MusicPlaybackEvent event) {
    final expected = _prebuffer.prebufferedSegmentId;
    final incoming = event.prebufferSegmentId;
    if (expected != null &&
        expected.isNotEmpty &&
        incoming.isNotEmpty &&
        incoming != expected) {
      return false;
    }
    return true;
  }

  /// Shared single-source hydration for reattaching to a live
  /// `MusicSessionHost`, whether `musicGetState()` or the first `EventChannel`
  /// frame arrives first. Returns `true` when prebuffer progress advanced.
  bool _hydrateReattachedLiveState(
    MusicPlaybackEvent event, {
    required bool segmentChanged,
    required bool isReattachSnapshot,
  }) {
    var prebufferAdvanced = false;
    final incomingPrebufId = event.prebufferSegmentId.trim();
    final shouldRestorePrebuffer =
        !segmentChanged &&
        (isReattachSnapshot
            ? (event.bufferedNext || incomingPrebufId.isNotEmpty)
            : (_prebuffer.prebufferedSegmentId == null &&
                (incomingPrebufId.isNotEmpty || event.bufferedNext)));
    if (shouldRestorePrebuffer) {
      _prebuffer.restoreFromSnapshot(
        segmentId: incomingPrebufId,
        bufferedNext: event.bufferedNext,
        bufferedMs: event.bufferedMs,
        stage: event.prebufferStage,
        current: event.prebufferStageCurrent,
        total: event.prebufferStageTotal,
        forSegmentId: event.segmentId,
      );
      if (!event.bufferedNext && event.prebufferStage != MusicGenStage.none) {
        prebufferAdvanced = true;
      }
    } else if (!segmentChanged &&
        !event.bufferedNext &&
        _matchesPendingPrebufferHeartbeat(event)) {
      prebufferAdvanced = _prebuffer.recordPrebufferProgress(
        stage: event.prebufferStage,
        current: event.prebufferStageCurrent,
        total: event.prebufferStageTotal,
      );
    }
    if (isReattachSnapshot &&
        _playingCachedId == null &&
        _playingFavoriteId == null &&
        _benchmarkSegmentId == null) {
      _restoreSessionFromSnapshot(
        event,
        presetIdOverride: _latestActivatePresetId,
      );
    }
    return prebufferAdvanced;
  }

  Future<MusicPlaybackEvent?> _syncStateFromNative(int gen) async {
    final snapshot = await bridge.musicGetState();
    if (_disposed || !_active || gen != _opGen || snapshot == null) {
      return null;
    }
    final isOneShot =
        snapshot.remoteAction != null || snapshot.prebufferCancelled;
    if (!isOneShot) {
      if (!_awaitingInitialSnapshot) return null;
      if (snapshot.eventSeq > 0) {
        if (snapshot.eventSeq <= _lastStateEventSeq) return null;
        _lastStateEventSeq = snapshot.eventSeq;
      } else if (_receivedLiveEventSinceActivate) {
        // A live event arrived while musicGetState() was in flight; never roll
        // state back with an unsequenced stale snapshot.
        return null;
      }
    }
    final segmentChanged = _applyEvent(snapshot);
    if (!isOneShot) {
      _recordLatestActivateEvent(snapshot);
    }
    _hydrateReattachedLiveState(
      snapshot,
      segmentChanged: segmentChanged,
      isReattachSnapshot: true,
    );
    if (!isOneShot) {
      _awaitingInitialSnapshot = false;
    }
    _notify();
    return snapshot;
  }

  Future<void> loadFavorites({int? expectedGen}) async {
    final seq = ++_favoritesLoadSeq;
    final list = await bridge.musicListFavorites();
    if (_disposed ||
        seq != _favoritesLoadSeq ||
        (expectedGen != null && expectedGen != _opGen)) {
      return;
    }
    _favoritesState.setFavorites(list);
    _notify();
  }

  Future<void> _ensureStudioLoaded() {
    if (_studioLoaded) return Future<void>.value();
    final inflight = _studioLoadFuture;
    if (inflight != null) return inflight;
    final future = () async {
      try {
        final raw = await bridge.musicLoadStudioJson();
        if (_disposed) return;
        _studio.loadFromJsonString(raw);
        _studioLoaded = true;
        _tune = _tune.copyWith(
          stationSnapshot: _studio.stationById(_tune.presetId),
        );
        _notify();
      } catch (_) {
        // Leave _studioLoaded=false only on hard error so later ops can retry.
      } finally {
        _studioLoadFuture = null;
      }
    }();
    _studioLoadFuture = future;
    return future;
  }

  Future<void> loadStudio({int? expectedGen}) async {
    await _ensureStudioLoaded();
    if (_disposed || (expectedGen != null && expectedGen != _opGen)) return;
  }

  Future<bool> _persistStudioOrRollback(String previousJson) async {
    bool ok = false;
    try {
      ok = await bridge.musicSaveStudioJson(_studio.toJsonString());
    } catch (_) {
      ok = false;
    }
    if (!ok) {
      _studio.loadFromJsonString(previousJson);
      // Never overwrite a concurrent channel switch; fall back only if current ID vanished.
      final curId = _tune.presetId;
      final exists =
          FmStation.defaultStations.any((d) => d.id == curId) ||
          _studio.customStations.any((s) => s.id == curId);
      if (exists) {
        _tune = _tune.copyWith(stationSnapshot: _studio.stationById(curId));
      } else {
        final fallback = _studio.stations.first;
        _tune = _tune.copyWith(presetId: fallback.id, stationSnapshot: fallback);
      }
      if (!_disposed) _notify();
    }
    return ok;
  }

  void _clearBenchmarkTracking({String? error}) {
    _benchmarkSegmentId = null;
    _benchmarkStartedAtMs = null;
    _benchmarkMode = null;
    _benchmarkTimingFromComposing = false;
    _benchmarkRecorded = false;
    if (error != null) _probeError = error;
  }

  bool get _isBenchmarkSegmentActive =>
      _benchmarkSegmentId != null && _segmentId == _benchmarkSegmentId;

  Future<T> _enqueueStudioMutation<T>(Future<T> Function() action) {
    final completer = Completer<T>();
    _studioWriteQueue = _studioWriteQueue.then((_) async {
      try {
        await _ensureStudioLoaded();
        completer.complete(await action());
      } catch (e, st) {
        completer.completeError(e, st);
      }
    });
    return completer.future;
  }

  Future<void> _commitBenchmarkRecord(MusicQualityProbeRecord record) async {
    await _enqueueStudioMutation<bool>(() async {
      if (_disposed) return false;
      final prevJson = _studio.toJsonString();
      _studio.recordProbe(record);
      final ok = await _persistStudioOrRollback(prevJson);
      if (!_disposed) _notify();
      return ok;
    });
  }

  void _clearResumeAck() => _resumeAckGate.clear();

  Future<void> _pauseBufferingWait() async {
    final gen = _bumpOpGen();
    _clearResumeAck();
    _continuation.onPauseBufferingWait();
    _prebuffer.cancelTimer();
    _state = MusicPlaybackState.paused;
    _amplitude = 0.0;
    _notify();
    await bridge.musicPause();
    if (_disposed || gen != _opGen) return;
  }

  /// Zero-prompt primary transport toggle.
  Future<void> togglePlayPause() async {
    if (_disposed) return;
    switch (_state) {
      case MusicPlaybackState.idle:
      case MusicPlaybackState.error:
        if (_state == MusicPlaybackState.idle && waitingForLatePrebuffer) {
          await _pauseBufferingWait();
          return;
        }
        final resume = _state == MusicPlaybackState.idle ? _resumeCandidate : null;
        if (resume != null) {
          await playCachedTrack(
            resume.id,
            startPositionMs: _resumePositionMs,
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
        _state = MusicPlaybackState.paused;
        _amplitude = 0.0;
        _notify();
        await bridge.musicPause();
        if (_disposed || gen != _opGen) return;
      case MusicPlaybackState.paused:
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
            isPlayingFavorite: _playingFavoriteId != null,
          )) {
            _continuation.onBeginContinuousPlay();
            await _startNewSegment(
              gen,
              continueRolling: _tune.rollingContinuation,
            );
            return;
          }
          // R4 P1-1 & P1-2: Unify main-screen resume with Android remote play —
          // clear bufferingPaused natively via musicResume(), exit paused UI,
          // and re-arm the bounded late-prebuffer wait timer (unless critical).
          _resumeAckGate.begin();
          _continuation.onResumeBufferingWait();
          _prebuffer.setAwaitingStartSegmentId(null);
          _enterLatePrebufferWait();
          _state = isIdleThermalResume
              ? MusicPlaybackState.idle
              : (_prebuffer.bufferedNext || _prebuffer.prebuffering)
              ? MusicPlaybackState.generating
              : MusicPlaybackState.playing;
          _notify();
          final floor = await bridge.musicResume();
          if (_disposed || gen != _opGen) {
            _resumeAckGate.clearPending();
            return;
          }
          if (!_resumeAckGate.awaitingAck) {
            _resumeAckGate.clearPending();
            return;
          }
          final queued = _resumeAckGate.settle(
            floor: floor,
            lastStateEventSeq: _lastStateEventSeq,
          );
          for (final queuedEvent in queued) {
            if (_disposed || gen != _opGen) break;
            _processMusicEvent(queuedEvent, fromReplay: true);
          }
          if (!_disposed && gen == _opGen) {
            final triggered = _maybeTriggerEarlyPrebuffer(
              _segmentId,
              npuReleased: _continuation.npuReleased,
            );
            if (triggered) _notify();
          }
          return;
        }
        if (_isBenchmarkSegmentActive) {
          _continuation.clearExplicitlyStopped();
          _continuation.disableContinuousRadio();
          _state = MusicPlaybackState.playing;
          _notify();
          await bridge.musicResume();
          return;
        }
        _continuation.onResumeActivePlayback(
          isPlayingFavorite: _playingFavoriteId != null,
        );
        _state = MusicPlaybackState.playing;
        _notify();
        await bridge.musicResume();
        if (_disposed || gen != _opGen) return;
        if (_maybeTriggerEarlyPrebuffer(
          _segmentId,
          npuReleased: _continuation.npuReleased,
        )) {
          _notify();
        }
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

  void _recordPreviousTrack(String? leavingId, {String? nextId}) {
    final id = leavingId?.trim();
    if (id == null || id.isEmpty) return;
    if (nextId != null && nextId == id) return;
    _previousPlayedTrackId = id;
  }

  /// True while `musicPlayCachedTrack` is still reading WAV bytes off disk.
  /// Remains true across an intervening pause until the load settles or is
  /// superseded by another track-replacing operation.
  bool get isLoadingCachedTrack => _loadingCachedTrackOpGen != null;

  /// Seeks within the active track's seekable PCM buffer (or updates the
  /// idle cold-start resume cursor). Ignored while generating or while a
  /// cached WAV is still loading off disk so seeks never hit a stale track.
  Future<bool> seekToMs(int positionMs) async {
    if (_disposed ||
        _state == MusicPlaybackState.generating ||
        isLoadingCachedTrack) {
      return false;
    }
    final maxMs = seekableMs;
    if (maxMs <= 0) return false;
    _awaitingInitialSnapshot = false;
    final clamped = positionMs.clamp(0, maxMs);
    _positionMs = clamped;
    _lastObservedPosMs = clamped;
    if (_resumeCandidate != null && _state == MusicPlaybackState.idle) {
      _resumePositionMs = clamped;
      _sessionHistory = _sessionHistory.copyWith(lastPositionMs: clamped);
    }
    _notify();
    return bridge.musicSeek(clamped);
  }

  /// Classic Walkman Previous button:
  /// - `positionMs > 3000`: jumps instantaneously to `00:00` of current track.
  /// - `positionMs <= 3000`: refreshes session cache and switches to the
  ///   previous cached track (preferring the exact track transitioned away from,
  ///   never picking the current track).
  Future<void> skipPrevious() async {
    if (_disposed) return;
    if (_positionMs > 3000) {
      await seekToMs(0);
      return;
    }
    final gen = _opGen;
    await loadSessionHistory(expectedGen: gen);
    if (_disposed || gen != _opGen) return;
    final tracks = _sessionHistory.tracks;
    if (tracks.isEmpty) {
      if (_positionMs > 0) await seekToMs(0);
      return;
    }
    final curId =
        _playingCachedId ??
        (_state == MusicPlaybackState.idle ? _resumeCandidate?.id : null) ??
        _segmentId;
    MusicCachedTrack? prevTrack;
    final prevId = _previousPlayedTrackId;
    if (prevId != null && prevId.isNotEmpty && prevId != curId) {
      prevTrack = tracks.where((t) => t.id == prevId).firstOrNull;
    }
    if (prevTrack == null) {
      final idx = tracks.indexWhere((t) => t.id == curId);
      if (idx >= 0) {
        for (int step = 1; step < tracks.length; step++) {
          final candidate = tracks[(idx + step) % tracks.length];
          if (candidate.id != curId) {
            prevTrack = candidate;
            break;
          }
        }
      } else {
        prevTrack = tracks.where((t) => t.id != curId).firstOrNull;
      }
    }
    if (prevTrack == null) {
      if (_positionMs > 0) await seekToMs(0);
      return;
    }
    await playCachedTrack(prevTrack.id, startPositionMs: 0);
  }

  /// Plays a track from the local 5-track LRU cache with 0ms NPU latency.
  Future<bool> playCachedTrack(
    String id, {
    int startPositionMs = 0,
    bool resumeRadioAfter = false,
  }) async {
    if (_disposed || id.trim().isEmpty) return false;
    final cached = _sessionHistory.tracks.where((t) => t.id == id).firstOrNull;
    final leavingId = _playingCachedId ??
        (_state != MusicPlaybackState.idle ? _segmentId : null);
    _recordPreviousTrack(leavingId, nextId: id);
    _clearBenchmarkTracking();
    final gen = _bumpOpGen();
    final loadGen = ++_loadingCachedTrackSeq;
    _loadingCachedTrackOpGen = loadGen;
    _cancelWarmupDebounce();
    _clearBufferState();
    _resumeCandidate = null;
    _resumePositionMs = 0;
    _playingFavoriteId = null;
    _favoriteHasStartedPlaying = false;
    _playingCachedId = id;
    _resetRollingCounters();
    _errorMessage = null;
    _continuation.clearExplicitlyStopped();
    if (resumeRadioAfter) {
      _continuation.onBeginContinuousPlay();
    } else {
      _continuation.onFavoriteStart();
    }
    _state = MusicPlaybackState.playing;
    _segmentId = id;
    final clampedStart = cached != null && cached.durationMs > 0
        ? startPositionMs.clamp(0, cached.durationMs)
        : (startPositionMs < 0 ? 0 : startPositionMs);
    _positionMs = clampedStart;
    _lastObservedPosMs = clampedStart;
    if (cached != null && cached.durationMs > 0) {
      _durationMs = cached.durationMs;
      _seekableMs = cached.durationMs;
    }
    _notify();
    try {
      final res = await bridge.musicPlayCachedTrack(
        id,
        startPositionMs: clampedStart,
      );
      if (_disposed || gen != _opGen) return false;
      if (!res.ok) {
        _playingCachedId = null;
        _continuation.clearNpuReleased();
        _state = res.code == 'SUPERSEDED'
            ? MusicPlaybackState.idle
            : MusicPlaybackState.error;
        if (res.code != 'SUPERSEDED') _errorMessage = res.code;
        _notify();
        return false;
      }
      if (cached != null) {
        final reordered = [
          cached,
          ..._sessionHistory.tracks.where((t) => t.id != id),
        ];
        _sessionHistory = MusicSessionHistory(
          lastTrackId: id,
          lastPositionMs: clampedStart,
          tracks: reordered,
        );
      }
      if (resumeRadioAfter && allowAutoPrebuffer) {
        _triggerPrebuffer(id);
      }
      return true;
    } finally {
      if (_loadingCachedTrackOpGen == loadGen) {
        _loadingCachedTrackOpGen = null;
      }
    }
  }

  /// Promotes a cached recent track straight into permanent WAV favorites.
  Future<bool> promoteCachedToFavorite(String id) async {
    if (_disposed || id.trim().isEmpty || _favoritesState.savingFavorite) {
      return false;
    }
    _favoritesState.beginSave();
    _notify();
    try {
      final res = await bridge.musicPromoteCachedToFavorite(id);
      if (_disposed) return false;
      if (res.ok) {
        _favoritesState.linkSegmentFavorite(id, res.favorite?.id ?? '');
        await loadFavorites();
        if (_disposed) return false;
        _favoritesState.showTransientBanner(failed: false, onExpired: _notify);
        return true;
      }
      _favoritesState.showTransientBanner(failed: true, onExpired: _notify);
      return false;
    } finally {
      _favoritesState.endSave();
      _notify();
    }
  }

  /// Dedicated handoff handler for the `Up Next` light chip (in BOTH radio
  /// and Rolling continuation modes). Calls `musicCrossfadeToNext(automatic: false)`
  /// and NEVER falls back to `_startNewSegment()` on `OK`, `ALREADY_TRANSITIONING`,
  /// `NO_BUFFERED_NEXT`, or `NO_BUFFERED_SEGMENT` so tapping during an automatic
  /// handoff window can never trigger a redundant NPU regeneration.
  Future<void> handoffPrebufferedNext() =>
      _performPrebufferHandoff(fallbackOnMissing: false);

  Future<void> _performPrebufferHandoff({
    required bool fallbackOnMissing,
  }) async {
    if (_disposed) return;
    if (!_prebuffer.bufferedNext || _playingFavoriteId != null) {
      return;
    }
    final targetPrebufId = _prebuffer.prebufferedSegmentId;
    final gen = fallbackOnMissing ? _bumpOpGen() : _opGen;
    if (fallbackOnMissing) {
      _recordPreviousTrack(
        _playingCachedId ?? (_segmentId.isNotEmpty ? _segmentId : null),
      );
      _clearBenchmarkTracking();
      _resumeCandidate = null;
      _resumePositionMs = 0;
      _playingCachedId = null;
      _loadingCachedTrackOpGen = null;
      _continuation.onSkipNext();
      _clearResumeAck();
      _prebuffer.clearErrorRetries();
      _prebuffer.cancelWait();
      _prebuffer.setAwaitingStartSegmentId(targetPrebufId);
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
        _recordPreviousTrack(
          _playingCachedId ?? (_segmentId.isNotEmpty ? _segmentId : null),
        );
        _clearBenchmarkTracking();
        _resumeCandidate = null;
        _resumePositionMs = 0;
        _playingCachedId = null;
        _loadingCachedTrackOpGen = null;
        _continuation.onSkipNext();
        _clearResumeAck();
        _prebuffer.clearErrorRetries();
        _prebuffer.cancelWait();
        _prebuffer.setAwaitingStartSegmentId(targetPrebufId);
        unawaited(loadSessionHistory(expectedGen: _bumpOpGen()));
      }
      if (res.ok &&
          _prebufferedSegmentMeta != null &&
          _prebufferedSegmentMeta!.segmentId == targetPrebufId) {
        _activeSegmentMeta = _prebufferedSegmentMeta;
        _prebufferedSegmentMeta = null;
      }
      // Keep _prebuffer.prebufferedSegmentId until the native `playing` event arrives.
      _prebuffer.markCrossfadeStarted();
      _notify();
      return;
    }
    if (!fallbackOnMissing) {
      // Native already consumed/cleared the prebuffer (e.g. automatic transition
      // window or cancellation): clear the stale chip and wait silently for
      // native events without calling _startNewSegment() or rotating rolling ID.
      _prebuffer.setAwaitingStartSegmentId(null);
      _prebuffer.syncBufferedSnapshot(bufferedNext: false, bufferedMs: 0);
      _notify();
      return;
    }
    _prebuffer.setAwaitingStartSegmentId(null);
    await _startNewSegment(gen, continueRolling: false);
  }

  /// Skips immediately via crossfade when prebuffered in non-rolling radio mode,
  /// else resets rolling session and starts a fresh motif on NPU.
  /// (Never restarts on `ALREADY_TRANSITIONING`; `Up Next` ready chip binds to
  /// [handoffPrebufferedNext] so it never falls back to `_startNewSegment()`.)
  Future<void> skipNext() async {
    if (_disposed) return;
    if (_prebuffer.bufferedNext &&
        _playingFavoriteId == null &&
        !_tune.rollingContinuation) {
      await _performPrebufferHandoff(fallbackOnMissing: true);
      return;
    }
    _recordPreviousTrack(
      _playingCachedId ?? (_segmentId.isNotEmpty ? _segmentId : null),
    );
    _clearBenchmarkTracking();
    _resumeCandidate = null;
    _resumePositionMs = 0;
    _playingCachedId = null;
    _loadingCachedTrackOpGen = null;
    final gen = _bumpOpGen();
    _continuation.onSkipNext();
    _clearResumeAck();
    _prebuffer.clearErrorRetries();
    _prebuffer.cancelWait();
    _resetRollingSession();
    unawaited(loadSessionHistory(expectedGen: gen));
    await _startNewSegment(gen, continueRolling: false);
  }

  /// Switches FM station and restarts immediately if a session is active.
  Future<void> selectPreset(String presetId) {
    final nextStation = _studio.stationById(presetId);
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

  /// Creates a custom FM station on a free frequency and optionally selects it.
  /// Serialized behind [_studioWriteQueue]; rolls back if disk write fails.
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
  }) async {
    final created = await _enqueueStudioMutation<FmStation?>(() async {
      if (_disposed) return null;
      final prevJson = _studio.toJsonString();
      final st = _studio.addCustomStation(
        frequencyMhz: frequencyMhz,
        name: name,
        caption: caption,
        bpm: bpm,
        paletteIndex: paletteIndex,
        keyscale: keyscale,
        timesignature: timesignature,
        defaultLyrics: defaultLyrics,
        nowMs: _nowMs(),
      );
      if (st == null) return null;
      if (!await _persistStudioOrRollback(prevJson)) return null;
      return st;
    });
    if (created == null || _disposed) return created;
    if (select) {
      await selectPreset(created.id);
    } else {
      _notify();
    }
    return created;
  }

  /// Saves a user custom FM station inside [_studioWriteQueue].
  /// Only updates in place if [id] currently exists as a live custom station;
  /// deleted/unknown/built-in IDs always receive a brand-new `Random.secure()` ID.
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
  }) async {
    final saved = await _enqueueStudioMutation<FmStation?>(() async {
      if (_disposed) return null;
      final prevJson = _studio.toJsonString();
      final st = _studio.saveCustomStation(
        id: id,
        frequencyMhz: frequencyMhz,
        name: name,
        caption: caption,
        bpm: bpm,
        paletteIndex: paletteIndex,
        keyscale: keyscale,
        timesignature: timesignature,
        defaultLyrics: defaultLyrics,
        nowMs: _nowMs(),
      );
      if (st == null) return null;
      if (!await _persistStudioOrRollback(prevJson)) return null;
      if (_tune.presetId == st.id) {
        final oldPalette = _tune.station.palette;
        _tune = _tune.copyWith(stationSnapshot: st);
        if (oldPalette.key != st.palette.key) {
          _fromPalette = oldPalette;
          _paletteEpoch++;
        }
      }
      if (!_disposed) _notify();
      return st;
    });
    if (saved == null || _disposed) return saved;
    if (select) await selectPreset(saved.id);
    return saved;
  }

  /// Edits a built-in override or custom FM station and persists atomically.
  Future<FmStation?> saveStationEdit({
    required String id,
    double? frequencyMhz,
    String? customName,
    String? caption,
    int? bpm,
    int? paletteIndex,
    String? defaultLyrics,
  }) {
    return _enqueueStudioMutation<FmStation?>(() async {
      if (_disposed) return null;
      final prevJson = _studio.toJsonString();
      final updated = _studio.updateStation(
        id: id,
        frequencyMhz: frequencyMhz,
        customName: customName,
        caption: caption,
        bpm: bpm,
        paletteIndex: paletteIndex,
        defaultLyrics: defaultLyrics,
      );
      if (updated == null) return null;
      if (!await _persistStudioOrRollback(prevJson)) {
        return null;
      }
      if (_tune.presetId == updated.id) {
        final oldPalette = _tune.station.palette;
        _tune = _tune.copyWith(stationSnapshot: updated);
        if (oldPalette.key != updated.palette.key) {
          _fromPalette = oldPalette;
          _paletteEpoch++;
        }
      }
      if (!_disposed) _notify();
      return updated;
    });
  }

  Future<bool> restoreBuiltInStation(String id) {
    return _enqueueStudioMutation<bool>(() async {
      if (_disposed) return false;
      final prevJson = _studio.toJsonString();
      if (!_studio.restoreDefault(id)) return false;
      if (!await _persistStudioOrRollback(prevJson)) {
        return false;
      }
      final fresh = _studio.stationById(id);
      if (_tune.presetId == id) {
        final oldPalette = _tune.station.palette;
        _tune = _tune.copyWith(stationSnapshot: fresh);
        if (oldPalette.key != fresh.palette.key) {
          _fromPalette = oldPalette;
          _paletteEpoch++;
        }
      }
      if (!_disposed) _notify();
      return true;
    });
  }

  Future<bool> deleteCustomStation(String id) {
    return _enqueueStudioMutation<bool>(() async {
      if (_disposed) return false;
      final prevJson = _studio.toJsonString();
      if (!_studio.deleteCustomStation(id)) return false;
      if (!await _persistStudioOrRollback(prevJson)) {
        return false;
      }
      if (_tune.presetId == id) {
        final fallback = _studio.stations.first;
        _tune = _tune.copyWith(
          presetId: fallback.id,
          stationSnapshot: fallback,
        );
      }
      if (!_disposed) _notify();
      return true;
    });
  }

  /// Saves a lyric draft into the notebook and persists atomically.
  /// Returns `null` when draft limit is reached or disk write fails.
  Future<LyricDraft?> saveLyricDraft({
    String? id,
    required String title,
    required String rawLyrics,
  }) {
    return _enqueueStudioMutation<LyricDraft?>(() async {
      if (_disposed) return null;
      final prevJson = _studio.toJsonString();
      final draft = _studio.saveLyricDraft(
        id: id,
        title: title,
        rawLyrics: rawLyrics,
        nowMs: _nowMs(),
      );
      if (draft == null) return null;
      if (!await _persistStudioOrRollback(prevJson)) {
        return null;
      }
      if (_tune.activeLyricId == draft.id) {
        _tune = _tune.copyWith(customLyrics: draft.rawLyrics);
      }
      if (!_disposed) _notify();
      return draft;
    });
  }

  /// Resolves a favorite's immutable weak `lyricId` against the live notebook.
  /// Returns `null` if the referenced draft has been deleted.
  LyricDraft? lyricForFavorite(MusicFavorite fav) =>
      _studio.lyricById(fav.lyricId);

  Future<bool> deleteLyricDraft(String id) {
    return _enqueueStudioMutation<bool>(() async {
      if (_disposed) return false;
      final nextJson = _studio.jsonWithoutLyricDraft(id);
      if (nextJson == null) return false;

      // Single-point atomic transaction: persist studio JSON first, commit
      // memory only on success. Saved favorites keep `lyricId` as an immutable
      // weak foreign key (symmetric with `presetId`) resolved via `lyricById`.
      bool studioSaved = false;
      try {
        studioSaved = await bridge.musicSaveStudioJson(nextJson);
      } catch (_) {
        studioSaved = false;
      }
      if (!studioSaved) return false;

      _studio.deleteLyricDraft(id);
      if (_tune.activeLyricId == id) {
        _tune = _tune.copyWith(clearActiveLyricId: true);
      }
      if (_activeSegmentMeta?.lyricId == id) {
        _activeSegmentMeta = _activeSegmentMeta!.clearLyricId();
      }
      if (_prebufferedSegmentMeta?.lyricId == id) {
        _prebufferedSegmentMeta = _prebufferedSegmentMeta!.clearLyricId();
      }
      if (!_disposed) _notify();
      return true;
    });
  }

  /// Runs an isolated on-device `256f (10.24s)` speed probe for [mode].
  /// Never enables endless radio continuation or triggers prebuffering.
  Future<void> probeRenderMode(
    MusicRenderMode mode, {
    MusicTuneConfig? baseTune,
  }) async {
    if (_disposed) return;
    final source = baseTune ?? _tune;
    final resolved = _studio.stationById(source.presetId);
    _tune = source.copyWith(stationSnapshot: resolved, renderMode: mode);
    _benchmarkMode = mode;
    _probeError = null;
    _benchmarkTimingFromComposing = false;
    final gen = _bumpOpGen();
    _clearBufferState();
    _continuation.disableContinuousRadio();
    _cancelWarmupDebounce();
    await _startNewSegment(
      gen,
      continueRolling: false,
      durationSecsOverride: kProbeSegmentDurationSecs,
      isProbe: true,
    );
  }

  /// Applies custom tuning (prompt/BPM/lyrics/rolling).
  /// When [startImmediately] is true (e.g. Composer "Generate" / Stationery
  /// "Save & Sing"), starts generating immediately even from `idle`/`paused`.
  Future<void> applyTune(
    MusicTuneConfig nextTune, {
    bool startImmediately = false,
    int? seedOverride,
  }) async {
    if (_disposed) return;
    _clearBenchmarkTracking();
    final resolvedStation =
        nextTune.stationSnapshot ?? _studio.stationById(nextTune.presetId);
    final resolvedTune = nextTune.copyWith(stationSnapshot: resolvedStation);
    final oldPalette = palette;
    _tune = resolvedTune;
    _resetRollingSession();
    if (oldPalette.key != resolvedStation.palette.key) {
      _fromPalette = oldPalette;
      _paletteEpoch++;
    }
    final shouldStart =
        startImmediately || _isSessionActive || _continuation.continuousRadioActive;
    if (shouldStart) {
      _recordPreviousTrack(
        _playingCachedId ?? (_segmentId.isNotEmpty ? _segmentId : null),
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
    _playingFavoriteId = null;
    _favoriteHasStartedPlaying = false;
    _playingCachedId = null;
    _resumeCandidate = null;
    _resumePositionMs = 0;
    _resumeDismissedByUser = true;
    if (!shouldStart) {
      _positionMs = 0;
      _lastObservedPosMs = 0;
      _durationMs = 0;
      _seekableMs = 0;
      _waveformPeaks = const [];
    }
    if (shouldStart) {
      _cancelWarmupDebounce();
      await _startNewSegment(
        gen,
        continueRolling: false,
        seedOverride: seedOverride,
      );
    } else {
      _scheduleWarmup();
      _notify();
    }
  }

  bool get _canRunIdleWarmup =>
      !_disposed &&
      _active &&
      _state == MusicPlaybackState.idle &&
      !_isSessionActive &&
      !_continuation.continuousRadioActive &&
      !_prebuffer.prebuffering &&
      !_prebuffer.waitingForLatePrebuffer &&
      !_prebuffer.bufferedNext;

  void _cancelWarmupDebounce() {
    _warmupDebounceTimer?.cancel();
    _warmupDebounceTimer = null;
  }

  void _scheduleWarmup() {
    _cancelWarmupDebounce();
    if (!_canRunIdleWarmup) return;
    if (channelWarmupDebounce <= Duration.zero) {
      _triggerWarmup();
      return;
    }
    _warmupDebounceTimer = Timer(channelWarmupDebounce, () {
      _warmupDebounceTimer = null;
      _triggerWarmup();
    });
  }

  void _triggerWarmup() {
    if (!_canRunIdleWarmup) return;
    final requestJson = _tune.toRequestJson(seed: 0, warmupOnly: true);
    if (requestJson == _lastWarmupKey) return;
    _lastWarmupKey = requestJson;
    unawaited(_runWarmup(requestJson, _tune.presetId));
  }

  Future<void> _runWarmup(String requestJson, String presetId) async {
    try {
      await bridge.musicWarmup(
        requestJson: requestJson,
        presetId: presetId,
      );
    } catch (_) {
      // Best-effort opportunistic warmup must never surface uncaught errors.
    }
  }

  /// Saves the latest 30 seconds from the native rolling stereo buffer as a WAV clip.
  /// Prefers [_activeSegmentMeta] so deleting a playing custom station never
  /// misattributes the saved favorite, and drops deleted `lyricId` references.
  Future<bool> saveCurrentClip({required String title}) async {
    if (_disposed || _favoritesState.savingFavorite) return false;
    final targetSegmentId = _segmentId;
    final targetSeed = _currentSeed;
    final meta = (_activeSegmentMeta != null &&
            _activeSegmentMeta!.segmentId == targetSegmentId)
        ? _activeSegmentMeta
        : null;
    final targetPresetId = meta?.presetId ?? _tune.presetId;
    final targetBpm = meta?.bpm ?? _tune.effectiveBpm;
    final targetCaption = meta?.caption ?? _tune.effectiveCaption;
    final rawLyricId = meta != null
        ? meta.lyricId
        : (_tune.effectiveLyrics.trim().isNotEmpty ? _tune.activeLyricId : null);
    final targetLyricId =
        (rawLyricId != null && _studio.lyricById(rawLyricId) != null)
            ? rawLyricId
            : null;
    final stationMissing =
        meta != null && _studio.findById(meta.presetId) == null;
    final resolvedTitle = (stationMissing && meta.stationName.isNotEmpty)
        ? meta.stationName
        : title;
    final safeTitle = sanitizeFavoriteTitle(resolvedTitle);

    _favoritesState.beginSave();
    _notify();
    try {
      final res = await bridge.musicSaveFavoriteWav(
        title: safeTitle.isEmpty ? targetPresetId : safeTitle,
        presetId: targetPresetId,
        seed: targetSeed,
        bpm: targetBpm,
        caption: targetCaption,
        seconds: 30,
        lyricId: targetLyricId,
      );
      if (_disposed) return false;
      if (res.ok) {
        _favoritesState.linkSegmentFavorite(
          targetSegmentId,
          res.favorite?.id ?? '',
        );
        await loadFavorites();
        if (_disposed) return false;
        _favoritesState.showTransientBanner(failed: false, onExpired: _notify);
        return true;
      }
      _favoritesState.showTransientBanner(failed: true, onExpired: _notify);
      return false;
    } finally {
      _favoritesState.endSave();
      _notify();
    }
  }

  /// Plays a saved local WAV favorite clip, or toggles pause/resume if already active.
  Future<bool> playOrToggleFavorite(String id) async {
    if (_disposed || id.trim().isEmpty) return false;
    if (_playingFavoriteId == id) {
      if (_state == MusicPlaybackState.playing) {
        final gen = _bumpOpGen();
        _state = MusicPlaybackState.paused;
        _amplitude = 0.0;
        _notify();
        await bridge.musicPause();
        return !_disposed && gen == _opGen;
      }
      if (_state == MusicPlaybackState.paused) {
        final gen = _bumpOpGen();
        _state = MusicPlaybackState.playing;
        _notify();
        await bridge.musicResume();
        return !_disposed && gen == _opGen;
      }
    }
    return playFavorite(id);
  }

  /// Plays a saved local WAV favorite clip from the start.
  Future<bool> playFavorite(String id) async {
    if (_disposed || id.trim().isEmpty) return false;
    _recordPreviousTrack(
      _playingCachedId ?? (_state != MusicPlaybackState.idle ? _segmentId : null),
      nextId: id,
    );
    _clearBenchmarkTracking();
    final gen = _bumpOpGen();
    _loadingCachedTrackOpGen = null;
    _cancelWarmupDebounce();
    _clearBufferState();
    _continuation.onFavoriteStart();
    _playingFavoriteId = id;
    _playingCachedId = null;
    _resetRollingCounters();
    _resumeCandidate = null;
    _resumePositionMs = 0;
    _favoriteHasStartedPlaying = false;
    _errorMessage = null;
    _state = MusicPlaybackState.playing;
    _positionMs = 0;
    _lastObservedPosMs = 0;
    _segmentId = id;
    _notify();
    final res = await bridge.musicPlayFavorite(id);
    if (_disposed || gen != _opGen) return false;
    if (!res.ok) {
      _continuation.clearNpuReleased();
      _playingFavoriteId = null;
      _favoriteHasStartedPlaying = false;
      _state = res.code == 'SUPERSEDED'
          ? MusicPlaybackState.idle
          : MusicPlaybackState.error;
      if (res.code != 'SUPERSEDED') _errorMessage = res.code;
      _notify();
      return false;
    }
    return true;
  }

  /// Deletes a saved local WAV favorite clip and stops playback if it is active.
  Future<bool> deleteFavorite(String id) async {
    if (_disposed || id.trim().isEmpty) return false;
    final deleted = await bridge.musicDeleteFavorite(id);
    if (_disposed || !deleted) return false;
    ++_favoritesLoadSeq;
    _favoritesState.unlinkFavorite(id);
    if (_playingFavoriteId == id) {
      await _stopInternal(_bumpOpGen(), clearError: true);
    }
    await loadFavorites();
    return true;
  }

  Future<void> stop() async {
    if (_disposed) return;
    final gen = _bumpOpGen();
    _continuation.onStop();
    await _stopInternal(gen, clearError: true);
    if (_disposed || gen != _opGen) return;
    _notify();
  }

  void _clearBufferState() {
    _clearResumeAck();
    _continuation.clearBufferingPaused();
    _prebuffer.clearAll();
  }

  void _resetToIdleSnapshot({required bool clearError}) {
    _clearBufferState();
    _continuation.onReset();
    _playingFavoriteId = null;
    _favoriteHasStartedPlaying = false;
    _playingCachedId = null;
    _loadingCachedTrackOpGen = null;
    _segmentId = '';
    _activeSegmentMeta = null;
    _prebufferedSegmentMeta = null;
    _seekableMs = 0;
    _waveformPeaks = const [];
    _clearBenchmarkTracking();
    _state = MusicPlaybackState.idle;
    _stage = MusicGenStage.none;
    _stageCurrent = 0;
    _stageTotal = 0;
    _positionMs = 0;
    _lastObservedPosMs = 0;
    _rollingSessionId = null;
    _resetRollingCounters();
    _amplitude = 0.0;
    if (clearError) _errorMessage = null;
  }

  void _resetRollingCounters() {
    _rollingAccumulatedMs = 0;
    _rollingSegmentCount = 0;
  }

  void _resetRollingSession() {
    _rollingSessionId = _tune.rollingContinuation
        ? 'roll_${++_rollingSeq}'
        : null;
    _resetRollingCounters();
  }

  bool get _isRollingRadioSession =>
      _tune.rollingContinuation &&
      _playingFavoriteId == null &&
      _playingCachedId == null &&
      _benchmarkSegmentId == null;

  void _accumulateRollingSegment() {
    if (!_isRollingRadioSession) return;
    final prevSegMs = _lastObservedPosMs > 0 ? _lastObservedPosMs : _durationMs;
    if (prevSegMs > 0) {
      _rollingAccumulatedMs += prevSegMs;
    }
    _rollingSegmentCount = (_rollingSegmentCount <= 0 ? 1 : _rollingSegmentCount) + 1;
  }

  /// Allocates the next generation seed, honoring explicit [preferredSeed]
  /// values (including valid `0`) and advancing [_nextSeed] / skipping pinned
  /// seeds so subsequent `skipNext()` or prebuffer calls never duplicate them.
  int _allocateSeed({int? preferredSeed}) {
    if (preferredSeed != null) {
      final chosen = preferredSeed & 0xFFFFFFFF;
      _pinnedSeedsToSkip.remove(chosen);
      _pinnedSeedsToSkip.add(chosen);
      if (_pinnedSeedsToSkip.length > 64) {
        _pinnedSeedsToSkip.removeAt(0);
      }
      if ((_nextSeed & 0xFFFFFFFF) == chosen) {
        _nextSeed = (chosen + 1) & 0xFFFFFFFF;
      }
      return chosen;
    }
    while (_pinnedSeedsToSkip.contains(_nextSeed & 0xFFFFFFFF)) {
      _nextSeed = (_nextSeed + 1) & 0xFFFFFFFF;
    }
    final allocated = _nextSeed & 0xFFFFFFFF;
    _nextSeed = (allocated + 1) & 0xFFFFFFFF;
    return allocated;
  }

  Future<void> _startNewSegment(
    int gen, {
    bool continueRolling = false,
    double? durationSecsOverride,
    bool isProbe = false,
    int? seedOverride,
  }) async {
    if (_disposed || gen != _opGen) return;
    final seed = _allocateSeed(preferredSeed: seedOverride);
    final segId = generateSecureStudioId(isProbe ? 'probe_' : 'seg_');
    final continuingSameSession =
        !isProbe &&
        continueRolling &&
        _tune.rollingContinuation &&
        _rollingSessionId != null &&
        _rollingSessionId!.isNotEmpty;
    if (!continuingSameSession) {
      _resetRollingSession();
      if (!isProbe && _tune.rollingContinuation) {
        _rollingSegmentCount = 1;
      }
    } else {
      _accumulateRollingSegment();
    }
    final activeSid = (!isProbe && _tune.rollingContinuation)
        ? _rollingSessionId
        : null;
    final shouldContinue = continuingSameSession && activeSid != null;
    final reqDuration = durationSecsOverride ?? _tune.effectiveDurationSecs;
    if (isProbe) {
      _benchmarkSegmentId = segId;
      _benchmarkStartedAtMs = _nowMs();
      _benchmarkTimingFromComposing = false;
      _benchmarkRecorded = false;
    } else if (_benchmarkSegmentId != null) {
      _clearBenchmarkTracking();
    }
    _prebufferedSegmentMeta = null;
    _cancelWarmupDebounce();
    _clearBufferState();
    _continuation.onStartNewSegment();
    if (isProbe) {
      _continuation.disableContinuousRadio();
    }
    _playingFavoriteId = null;
    _favoriteHasStartedPlaying = false;
    _playingCachedId = null;
    _loadingCachedTrackOpGen = null;
    _resumeCandidate = null;
    _resumePositionMs = 0;
    _errorMessage = null;
    final activeStation = _studio.stationById(_tune.presetId);
    _activeSegmentMeta = _SegmentMetaSnapshot(
      segmentId: segId,
      presetId: activeStation.id,
      stationName: activeStation.customName ?? '',
      caption: _tune.effectiveCaption,
      bpm: _tune.effectiveBpm,
      lyricId:
          _tune.effectiveLyrics.trim().isNotEmpty ? _tune.activeLyricId : null,
      rollingSessionId: activeSid,
    );
    _segmentId = segId;
    _prebuffer.setAwaitingStartSegmentId(segId);
    _currentSeed = seed;
    _state = MusicPlaybackState.generating;
    _stage = MusicGenStage.encodingText;
    _stageCurrent = 0;
    _stageTotal = 0;
    _positionMs = 0;
    _lastObservedPosMs = 0;
    _durationMs = (reqDuration * 1000).round();
    _amplitude = 0.0;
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
      lyricId: _activeSegmentMeta?.lyricId,
    );
    if (_disposed || gen != _opGen) return;
    if (res.ok) {
      if (!isProbe) _continuation.recordSegmentPlayed(segId);
      _notify();
      return;
    }
    if (res.reloading && _segmentId == segId) {
      _continuation.onStop();
      _resetToIdleSnapshot(clearError: true);
      _notify();
      return;
    }
    if (_segmentId == segId) {
      _prebuffer.setAwaitingStartSegmentId(null);
      _continuation.onStartSegmentFailed();
      if (_benchmarkSegmentId == segId) {
        _clearBenchmarkTracking(error: 'START_FAILED');
      }
      _state = MusicPlaybackState.error;
      _errorMessage = 'START_FAILED';
      _notify();
    }
  }

  Future<void> _stopInternal(int gen, {required bool clearError}) async {
    _cancelWarmupDebounce();
    _continuation.onStop();
    _resetToIdleSnapshot(clearError: clearError);
    await bridge.musicStop();
    if (_disposed || gen != _opGen) return;
  }

  void _onMusicEvent(MusicPlaybackEvent event) {
    _processMusicEvent(event, fromReplay: false);
  }

  void _processMusicEvent(MusicPlaybackEvent event, {required bool fromReplay}) {
    if (_disposed || !_active) return;
    // Keep remote commands, prebuffer cancellations, and errors immediate while
    // buffering ordinary status events until in-flight musicResume() returns its seq floor.
    if (_resumeAckGate.bufferIfInFlight(event, fromReplay: fromReplay)) {
      return;
    }
    final isOneShot = event.remoteAction != null || event.prebufferCancelled;
    var isStrictlyNewerEventSeq = false;
    if (!isOneShot && event.eventSeq > 0) {
      if (event.eventSeq <= _lastStateEventSeq) return;
      _lastStateEventSeq = event.eventSeq;
      isStrictlyNewerEventSeq = true;
    }
    final forSession = isMusicEventForCurrentSession(
      incomingSegmentId: event.segmentId,
      isIdleState: event.state == MusicPlaybackState.idle,
      prebufferCancelled: event.prebufferCancelled,
      prebufferSegmentId: event.prebufferSegmentId,
      remoteAction: event.remoteAction,
      currentSegmentId: _segmentId,
      prebufferedSegmentId: _prebuffer.prebufferedSegmentId,
      playingFavoriteId: _playingFavoriteId,
      incomingRollingSessionId: event.rollingSessionId,
      currentRollingSessionId: _rollingSessionId ?? '',
      isStrictlyNewerEventSeq: isStrictlyNewerEventSeq,
    );
    if (!forSession) return;
    if (!isOneShot) {
      _receivedLiveEventSinceActivate = true;
    }

    if (event.remoteAction != null && _handleRemoteActionEvent(event)) return;
    if (event.prebufferCancelled) {
      _handlePrebufferCancelledEvent(event);
      return;
    }
    if (_continuation.explicitlyStopped) {
      return;
    }

    final prevThermal = _thermalLevel;

    // R2 P1-2: While paused during late prebuffer wait (or promoted StartGate
    // wait), absorb bufferedNext and npuReleased without auto-starting.
    // R2 P1-1 / R3 P1: Never swallow foreground error or non-thermal idle
    // termination snapshots (always pair-clear _bufferingPaused and wait state).
    // During critical thermal recovery wait with no active prebuffer/buffer,
    // native pause / cooldown receipts legitimately arrive as state=idle; keep
    // _bufferingPaused so cooldown never auto-resumes and primary tap exits pause.
    if (_continuation.bufferingPaused) {
      final absorbed = _continuation.reconcileBufferingPausedEvent(
        state: event.state,
        error: event.error,
        incomingSegmentId: event.segmentId,
        currentSegmentId: _segmentId,
        eventNpuReleased: event.npuReleased,
        waitingThermalRecovery: _prebuffer.waitingThermalRecovery,
        prebuffering: _prebuffer.prebuffering,
        bufferedNext: _prebuffer.bufferedNext,
      );
      if (!absorbed) {
        _prebuffer.cancelWait();
      } else {
        _thermalLevel = event.thermalLevel;
        if ((event.segmentId.isEmpty || event.segmentId == _segmentId) &&
            event.state == MusicPlaybackState.generating &&
            event.stage != MusicGenStage.none) {
          _stage = event.stage;
          _stageCurrent = event.stageCurrent;
          _stageTotal = event.stageTotal;
        }
        if (event.bufferedNext) {
          _prebuffer.absorbBufferedNext(event.bufferedMs);
        } else if (_matchesPendingPrebufferHeartbeat(event)) {
          _prebuffer.recordPrebufferProgress(
            stage: event.prebufferStage,
            current: event.prebufferStageCurrent,
            total: event.prebufferStageTotal,
          );
        }
        _state = MusicPlaybackState.paused;
        _notify();
        return;
      }
    }

    // Ignore stale pre-resume events (and never emit playback side-effects from
    // dropped stale paused snapshots); fresh remote actions already clear the guard above.
    if (_resumeAckGate.shouldDropEvent(event)) {
      return;
    }

    // P1-1: Drop stale playing/generating/idle events from old ended segment (A) while awaiting (B).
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
        _segmentId.isEmpty &&
        _playingFavoriteId == null &&
        _playingCachedId == null &&
        _benchmarkSegmentId == null &&
        !_continuation.continuousRadioActive &&
        !_continuation.explicitlyStopped;
    final segmentChanged = _applyEvent(event);
    if (!isOneShot) {
      _recordLatestActivateEvent(event);
      if (_awaitingActivateFinalize &&
          segmentChanged &&
          _playingCachedId == null &&
          _playingFavoriteId == null &&
          _benchmarkSegmentId == null) {
        _syncStationPresetIfMatched(event.presetId);
      }
    }
    final prebufferAdvanced = _hydrateReattachedLiveState(
      event,
      segmentChanged: segmentChanged,
      isReattachSnapshot: _awaitingInitialSnapshot || wasDetachedIdle,
    );
    if (!isOneShot) {
      _awaitingInitialSnapshot = false;
    }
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
    _handlePostApplyContinuation(event, segmentChanged, wasThermalWaiting);
  }

  /// Handles lockscreen / Bluetooth headset remote controls. Returns `true` if handled.
  bool _handleRemoteActionEvent(MusicPlaybackEvent event) {
    final remote = event.remoteAction;
    if (!_remoteActionGate.accept(
      remoteAction: remote,
      remoteActionSeq: event.remoteActionSeq,
    )) {
      return false;
    }
    _clearResumeAck();
    _thermalLevel = event.thermalLevel;
    if (remote == 'stop') {
      _bumpOpGen();
      _continuation.onStop();
      _resetToIdleSnapshot(clearError: false);
      _notify();
      return true;
    }
    if (remote == 'pause') {
      _bumpOpGen();
      // R3 P1-3: Trust Android's explicit bufferingPaused flag over local _prebuffering.
      _continuation.onRemotePause(bufferingPaused: event.bufferingPaused);
      if (event.bufferingPaused) {
        _prebuffer.cancelTimer();
      } else {
        _prebuffer.cancelWait();
      }
      _state = MusicPlaybackState.paused;
      _amplitude = 0.0;
      _notify();
      return true;
    }
    if (remote == 'play') {
      final playOpGen = _bumpOpGen();
      // R3 P1-2 & R4 P1-2: Android owns remote play execution (never double-consume bufferedNext).
      // R2 P2-1: If Android returns remoteHandled=false on idle with no buffer to resume
      // (candidate vanished right before remote Play), recover cleanly here while respecting
      // thermal/stop limits.
      _continuation.onRemotePlay(
        bufferingPaused: event.bufferingPaused,
        state: event.state,
        isPlayingFavorite: _playingFavoriteId != null || _isBenchmarkSegmentActive,
      );
      if (_isBenchmarkSegmentActive) {
        _continuation.disableContinuousRadio();
      }
      final unhandledIdleRecovery =
          !event.remoteHandled &&
          event.state == MusicPlaybackState.idle &&
          !event.bufferedNext &&
          event.prebufferSegmentId.isEmpty &&
          !_continuation.explicitlyStopped &&
          _playingFavoriteId == null;
      final resumingIntoWait =
          !unhandledIdleRecovery &&
          _prebuffer.prebuffering &&
          !_prebuffer.bufferedNext &&
          !event.bufferedNext &&
          event.state != MusicPlaybackState.playing;
      if (event.state == MusicPlaybackState.playing ||
          event.state == MusicPlaybackState.generating) {
        _prebuffer.cancelWait();
      } else if (resumingIntoWait) {
        _prebuffer.setAwaitingStartSegmentId(null);
      }
      _applyEvent(event);
      if (resumingIntoWait) {
        _enterLatePrebufferWait();
        if (_state == MusicPlaybackState.idle) {
          _state = MusicPlaybackState.generating;
        }
      } else if (unhandledIdleRecovery) {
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
          _segmentId,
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

  /// Handles native prebuffer cancellation / decline (thermal_critical or error).
  void _handlePrebufferCancelledEvent(MusicPlaybackEvent event) {
    _thermalLevel = event.thermalLevel;
    final outcome = _prebuffer.handlePrebufferCancelled(
      cancelledSegmentId: event.prebufferSegmentId,
      currentSegmentId: _segmentId,
      reason: event.reason,
    );
    if (!allowAutoPrebuffer && _prebuffer.waitingForLatePrebuffer) {
      // R2 P1-4 / R4 P2-2: Suppress 45 s stall timer and clear awaiting segment during critical wait.
      _prebuffer.enterThermalRecoveryWait(clearAwaitingStart: true);
    } else if (event.reason == 'error' &&
        outcome.matchesPending &&
        _continuation.continuousRadioActive &&
        !_continuation.bufferingPaused &&
        _playingFavoriteId == null &&
        (_state == MusicPlaybackState.idle ||
            _prebuffer.waitingForLatePrebuffer)) {
      // R4 P1-2: Recover cleanly when late prebuffer errors while playback is idle/waiting.
      if (!allowAutoPrebuffer) {
        _prebuffer.setAwaitingStartSegmentId(null);
        _enterLatePrebufferWait();
      } else if (outcome.retryCount <= maxPrebufferErrorRetries &&
          _segmentId.isNotEmpty) {
        _enterLatePrebufferWait();
        _armLatePrebufferTimer();
        _triggerPrebuffer(_segmentId);
      } else {
        _prebuffer.cancelWait();
        unawaited(_startNewSegment(_bumpOpGen()));
      }
    }
    _notify();
  }

  void _handlePostApplyContinuation(
    MusicPlaybackEvent event,
    bool segmentChanged,
    bool wasThermalWaiting,
  ) {
    // Isolate active 256f benchmark segments from radio continuation & prebuffer.
    if (_benchmarkSegmentId != null &&
        (_segmentId == _benchmarkSegmentId ||
            event.segmentId == _benchmarkSegmentId)) {
      _notify();
      return;
    }
    // R2 P1-4: Sustained critical thermal throttling suppresses the 45 s stall timeout.
    if (!allowAutoPrebuffer && _prebuffer.waitingForLatePrebuffer) {
      _prebuffer.enterThermalRecoveryWait(clearAwaitingStart: false);
      _notify();
      return;
    }
    // P1-6 / R2 P1-4: Thermal recovered below critical while waiting — retry promptly.
    if (wasThermalWaiting &&
        allowAutoPrebuffer &&
        _continuation.continuousRadioActive &&
        _playingFavoriteId == null) {
      _prebuffer.clearThermalRecovery();
      if (_prebuffer.bufferedNext) {
        _prebuffer.setContinuingForSegmentId(_segmentId);
        _armLatePrebufferTimer();
        unawaited(_crossfadeOrRestart(_opGen));
      } else if (!_prebuffer.prebuffering && _segmentId.isNotEmpty) {
        _armLatePrebufferTimer();
        _triggerPrebuffer(_segmentId);
      } else {
        _armLatePrebufferTimer();
      }
      _notify();
      return;
    }
    // P1-1: Never allow continuous endless radio to stall at idle between segments.
    if (_playingFavoriteId == null &&
        _continuation.continuousRadioActive &&
        _state == MusicPlaybackState.idle) {
      if (_prebuffer.bufferedNext) {
        if (_prebuffer.isContinuingFor(_segmentId)) return;
        _prebuffer.setContinuingForSegmentId(_segmentId);
        _enterLatePrebufferWait();
        unawaited(_crossfadeOrRestart(_opGen));
      } else if (_prebuffer.isContinuingFor(_segmentId)) {
        return;
      } else if (_prebuffer.prebuffering || !allowAutoPrebuffer) {
        _enterLatePrebufferWait();
      } else {
        _prebuffer.cancelWait();
        unawaited(
          _startNewSegment(
            _bumpOpGen(),
            continueRolling: _tune.rollingContinuation,
          ),
        );
      }
      _notify();
      return;
    }
    // Continue seamlessly when a late prebuffer finishes while waiting in idle.
    if (_prebuffer.waitingForLatePrebuffer &&
        _prebuffer.bufferedNext &&
        _continuation.continuousRadioActive) {
      if (_prebuffer.continuingForSegmentId == _segmentId) return;
      _prebuffer.setContinuingForSegmentId(_segmentId);
      unawaited(_crossfadeOrRestart(_opGen));
      _notify();
      return;
    }
    // Trigger early NPU->GPU overlap prebuffer (normal thermal only) — including
    // immediately on the first `playing` event of a promoted streaming segment
    // that already inherited `npuReleased == true` — or fall back to the
    // thermal-adaptive progress-ratio prebuffer on in-segment updates.
    if (allowAutoPrebuffer &&
        _playingFavoriteId == null &&
        _continuation.continuousRadioActive &&
        !_continuation.bufferingPaused &&
        event.segmentId.isNotEmpty &&
        event.segmentId == _segmentId) {
      final triggeredEarly = _maybeTriggerEarlyPrebuffer(
        event.segmentId,
        npuReleased: event.npuReleased,
      );
      if (!triggeredEarly &&
          !segmentChanged &&
          _state == MusicPlaybackState.playing &&
          _prebuffer.shouldAutoPrebuffer(
            segmentId: event.segmentId,
            positionMs: _positionMs,
            durationMs: _durationMs,
            triggerRatio: prebufferTriggerRatio,
          )) {
        _triggerPrebuffer(event.segmentId);
      }
    }
    _notify();
  }

  bool _maybeTriggerEarlyPrebuffer(
    String segmentId, {
    required bool npuReleased,
  }) {
    if (!_continuation.canTriggerEarlyPrebuffer(
      allowAutoPrebuffer: allowAutoPrebuffer,
      isPlayingFavorite: _playingFavoriteId != null,
      segmentId: segmentId,
      currentSegmentId: _segmentId,
      npuReleased: npuReleased,
      thermalLevel: _thermalLevel,
      state: _state,
      bufferedNext: _prebuffer.bufferedNext,
      prebuffering: _prebuffer.prebuffering,
      hasPrebufferedForSegment: _prebuffer.hasPrebufferedFor(segmentId),
    )) {
      return false;
    }
    _triggerPrebuffer(segmentId);
    return true;
  }

  /// Returns `true` when [event] transitioned to a different segment ID.
  bool _applyEvent(MusicPlaybackEvent event) {
    final segmentChanged =
        event.segmentId.isNotEmpty &&
        _segmentId.isNotEmpty &&
        event.segmentId != _segmentId;
    final awaitingId = _prebuffer.awaitingStartSegmentId;
    final confirmedStart =
        (event.state == MusicPlaybackState.playing ||
            event.state == MusicPlaybackState.generating) &&
        (awaitingId == null || event.segmentId == awaitingId);

    if (segmentChanged) {
      _recordPreviousTrack(_playingCachedId ?? _segmentId, nextId: event.segmentId);
      final prevRollingSid = _activeSegmentMeta?.rollingSessionId;
      if (_playingCachedId != null && event.segmentId != _playingCachedId) {
        _playingCachedId = null;
      }
      if (_prebufferedSegmentMeta != null &&
          event.segmentId == _prebufferedSegmentMeta!.segmentId) {
        _activeSegmentMeta = _prebufferedSegmentMeta;
        _prebufferedSegmentMeta = null;
      }
      if (event.hasAuthoritativeRolling) {
        // Native StereoMusicPlayer is the single source of truth — never double-count.
        if (event.rollingSessionId.isNotEmpty) {
          _rollingSessionId = event.rollingSessionId;
          _rollingAccumulatedMs = event.rollingAccumulatedMs;
          _rollingSegmentCount = event.rollingSegmentIndex;
          if (!_tune.rollingContinuation &&
              (event.rollingAccumulatedMs > 0 ||
                  event.rollingSegmentIndex > 1)) {
            _tune = _tune.copyWith(rollingContinuation: true);
          }
        } else {
          _rollingSessionId = null;
          _resetRollingCounters();
        }
      } else {
        final nextRollingSid = _activeSegmentMeta?.rollingSessionId;
        if (_isRollingRadioSession &&
            prevRollingSid != null &&
            prevRollingSid.isNotEmpty &&
            prevRollingSid == nextRollingSid) {
          _accumulateRollingSegment();
        } else if (!_isRollingRadioSession ||
            (prevRollingSid != nextRollingSid)) {
          _resetRollingCounters();
          if (_isRollingRadioSession &&
              nextRollingSid != null &&
              nextRollingSid.isNotEmpty) {
            _rollingSegmentCount = 1;
          }
        }
      }
      _prebuffer.onSegmentChanged(event.segmentId);
      _lastObservedPosMs = 0;
      unawaited(loadSessionHistory(expectedGen: _opGen));
    } else if (event.hasAuthoritativeRolling &&
        _playingFavoriteId == null &&
        _playingCachedId == null &&
        _benchmarkSegmentId == null) {
      if (event.rollingSessionId.isNotEmpty) {
        _rollingSessionId = event.rollingSessionId;
        _rollingAccumulatedMs = event.rollingAccumulatedMs;
        _rollingSegmentCount = event.rollingSegmentIndex;
        if (!_tune.rollingContinuation &&
            (event.rollingAccumulatedMs > 0 ||
                event.rollingSegmentIndex > 1)) {
          _tune = _tune.copyWith(rollingContinuation: true);
        }
      } else if ((event.state == MusicPlaybackState.idle &&
              !_prebuffer.prebuffering &&
              !_prebuffer.waitingForLatePrebuffer &&
              !_continuation.isPromotedBuffering) ||
          event.state == MusicPlaybackState.error) {
        _rollingSessionId = null;
        _resetRollingCounters();
      }
    }
    if (confirmedStart) _prebuffer.cancelWait();

    _continuation.reconcileEvent(
      state: event.state,
      incomingSegmentId: event.segmentId,
      segmentChanged: segmentChanged,
      eventBufferingPaused: event.bufferingPaused,
      eventPromotedBuffering: event.promotedBuffering,
      eventNpuReleased: event.npuReleased,
      isPlayingFavorite: _playingFavoriteId != null,
    );
    if (event.segmentId.isNotEmpty) _segmentId = event.segmentId;
    if (event.seed > 0) _currentSeed = event.seed;

    final prevPos = _lastObservedPosMs;
    _positionMs = event.positionMs;
    if (event.durationMs > 0) _durationMs = event.durationMs;
    if (event.state == MusicPlaybackState.playing &&
        event.positionMs > prevPos &&
        (event.positionMs - prevPos) < 5000) {
      _listenedMs += event.positionMs - prevPos;
    }
    _lastObservedPosMs = event.positionMs;

    _state = event.state;
    _stage = event.stage;
    _stageCurrent = event.stageCurrent;
    _stageTotal = event.stageTotal;
    _prebuffer.syncBufferedSnapshot(
      bufferedNext: event.bufferedNext,
      bufferedMs: event.bufferedMs,
    );
    _amplitude = event.amplitude;
    _thermalLevel = event.thermalLevel;
    _errorMessage = event.error;
    if (event.seekableMs > 0 || event.state == MusicPlaybackState.idle) {
      _seekableMs = event.seekableMs;
    }
    if (event.waveformPeaks.isNotEmpty) {
      _waveformPeaks = event.waveformPeaks;
    }
    if (event.state == MusicPlaybackState.playing ||
        event.state == MusicPlaybackState.generating) {
      _resumeCandidate = null;
      _resumePositionMs = 0;
    }

    if (event.state == MusicPlaybackState.error) {
      _clearResumeAck();
      _prebuffer.cancelWait();
      if (_benchmarkSegmentId != null &&
          (event.segmentId.isEmpty || event.segmentId == _benchmarkSegmentId)) {
        _clearBenchmarkTracking(error: event.error ?? 'PROBE_FAILED');
      }
    }
    if (_benchmarkSegmentId != null && event.segmentId == _benchmarkSegmentId) {
      if (event.state == MusicPlaybackState.generating &&
          event.stage == MusicGenStage.composingLm &&
          !_benchmarkTimingFromComposing) {
        _benchmarkStartedAtMs = _nowMs();
        _benchmarkTimingFromComposing = true;
      } else if (event.error == null &&
          event.renderComplete &&
          !_benchmarkRecorded &&
          _benchmarkMode != null &&
          _benchmarkStartedAtMs != null) {
        // Mark recorded WITHOUT clearing _benchmarkSegmentId so pause/resume
        // during the remainder of the probe clip never enables radio continuation.
        _benchmarkRecorded = true;
        final elapsedMs = (_nowMs() - _benchmarkStartedAtMs!).clamp(1, 600000);
        final record = MusicQualityProbeRecord(
          mode: _benchmarkMode!,
          elapsedMs: elapsedMs,
          rtf: elapsedMs / (kProbeSegmentDurationSecs * 1000.0),
          testedAtMs: _nowMs(),
        );
        _probeError = null;
        unawaited(_commitBenchmarkRecord(record));
      } else if (segmentChanged || event.state == MusicPlaybackState.idle) {
        _clearBenchmarkTracking();
      }
    }
    if (_playingFavoriteId != null && event.segmentId == _playingFavoriteId) {
      if (event.state == MusicPlaybackState.playing) {
        _favoriteHasStartedPlaying = true;
      } else if (event.state == MusicPlaybackState.idle &&
          _favoriteHasStartedPlaying) {
        _playingFavoriteId = null;
        _favoriteHasStartedPlaying = false;
      }
    }
    return segmentChanged;
  }

  void _enterLatePrebufferWait() {
    _prebuffer.enterLateWait(
      allowAutoPrebuffer: allowAutoPrebuffer,
      onTimeout: _onLatePrebufferTimeout(_opGen),
    );
  }

  void _armLatePrebufferTimer() {
    _prebuffer.armTimer(_onLatePrebufferTimeout(_opGen));
  }

  void Function() _onLatePrebufferTimeout(int gen) => () {
    if (_disposed ||
        gen != _opGen ||
        !_prebuffer.waitingForLatePrebuffer ||
        !allowAutoPrebuffer ||
        _prebuffer.waitingThermalRecovery ||
        _continuation.bufferingPaused) {
      return;
    }
    _prebuffer.cancelWait();
    if (_continuation.continuousRadioActive && _playingFavoriteId == null) {
      unawaited(_startNewSegment(_bumpOpGen()));
    }
  };

  Future<void> _crossfadeOrRestart(int expectedGen) async {
    _prebuffer.setAwaitingStartSegmentId(_prebuffer.prebufferedSegmentId);
    final res = await bridge.musicCrossfadeToNext(automatic: true);
    if (_disposed || expectedGen != _opGen) return;
    if (res.ok) {
      // Promote prebuffered metadata snapshot immediately when crossfade commits.
      if (_prebufferedSegmentMeta != null &&
          _prebufferedSegmentMeta!.segmentId == _prebuffer.prebufferedSegmentId) {
        _activeSegmentMeta = _prebufferedSegmentMeta;
        _prebufferedSegmentMeta = null;
      }
      // Keep wait state & prebufferedSegmentId alive until target B emits playing/generating.
      _prebuffer.markCrossfadeStarted();
      _notify();
      return;
    }
    if (res.code == 'STOPPED' ||
        _continuation.explicitlyStopped ||
        !_continuation.continuousRadioActive) {
      // Stop raced ahead of automatic handoff: do NOT restart or prebuffer.
      _prebuffer.setAwaitingStartSegmentId(null);
      _prebuffer.setContinuingForSegmentId(null);
      _prebuffer.cancelTimer();
      _notify();
      return;
    }
    if (res.code == 'PAUSED' ||
        _continuation.bufferingPaused ||
        _state == MusicPlaybackState.paused) {
      // Pause raced ahead of automatic handoff: stay paused and preserve buffered candidate.
      _prebuffer.setAwaitingStartSegmentId(null);
      _prebuffer.setContinuingForSegmentId(null);
      _prebuffer.cancelTimer();
      _notify();
      return;
    }
    if (res.code == 'ALREADY_PLAYING' ||
        res.code == 'ALREADY_TRANSITIONING' ||
        _state == MusicPlaybackState.playing ||
        _state == MusicPlaybackState.generating ||
        !_prebuffer.waitingForLatePrebuffer) {
      // Playback already started/resumed (e.g. remote Play promoted B before its event
      // arrived) or wait was cancelled: never tear down an active segment with _startNewSegment.
      _prebuffer.setAwaitingStartSegmentId(null);
      _prebuffer.setContinuingForSegmentId(null);
      _prebuffer.cancelTimer();
      _notify();
      return;
    }
    if (!allowAutoPrebuffer) {
      // R3 P2-1 / R4 P2-2: Clear awaiting segment and defer fallback under critical thermal throttling.
      _prebuffer.setAwaitingStartSegmentId(null);
      _enterLatePrebufferWait();
      _notify();
      return;
    }
    _prebuffer.cancelWait();
    await _startNewSegment(_bumpOpGen());
  }

  void _triggerPrebuffer(String forSegmentId) {
    if (!allowAutoPrebuffer) return;
    final myOpGen = _opGen;
    final nextSeed = _allocateSeed();
    final nextSegId = generateSecureStudioId('seg_');
    final myPrebufGen = _prebuffer.beginPrebuffer(
      forSegmentId: forSegmentId,
      nextSegmentId: nextSegId,
    );
    final prebufStation = _studio.stationById(_tune.presetId);
    if (_tune.rollingContinuation && _rollingSessionId == null) {
      _resetRollingSession();
    }
    final activeSid = _tune.rollingContinuation ? _rollingSessionId : null;
    _prebufferedSegmentMeta = _SegmentMetaSnapshot(
      segmentId: nextSegId,
      presetId: prebufStation.id,
      stationName: prebufStation.customName ?? '',
      caption: _tune.effectiveCaption,
      bpm: _tune.effectiveBpm,
      lyricId:
          _tune.effectiveLyrics.trim().isNotEmpty ? _tune.activeLyricId : null,
      rollingSessionId: activeSid,
    );
    unawaited(
      bridge
          .musicPrebufferNext(
            requestJson: _tune.toRequestJson(
              seed: nextSeed,
              rollingSessionId: activeSid,
              continueRolling: activeSid != null,
            ),
            segmentId: nextSegId,
            presetId: _tune.presetId,
            seed: nextSeed,
            lyricId: _prebufferedSegmentMeta?.lyricId,
          )
          .then((ok) {
            if (_disposed ||
                myOpGen != _opGen ||
                myPrebufGen != _prebuffer.prebufferGen ||
                _prebuffer.prebufferedSegmentId != nextSegId ||
                ok) {
              return;
            }
            _prebuffer.failInFlightPrebuffer();
            if (_prebuffer.waitingForLatePrebuffer &&
                _continuation.continuousRadioActive) {
              if (!allowAutoPrebuffer) {
                // R3 P2-1: Defer fallback under sustained critical thermal throttling.
                _enterLatePrebufferWait();
                _notify();
                return;
              }
              _prebuffer.cancelWait();
              unawaited(_startNewSegment(_bumpOpGen()));
            }
            _notify();
          }),
    );
  }

  @override
  void dispose() {
    _disposed = true;
    _bumpOpGen();
    _cancelWarmupDebounce();
    _clearResumeAck();
    _favoritesState.dispose();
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

class _SegmentMetaSnapshot {
  const _SegmentMetaSnapshot({
    required this.segmentId,
    required this.presetId,
    required this.stationName,
    required this.caption,
    required this.bpm,
    required this.lyricId,
    this.rollingSessionId,
  });

  final String segmentId;
  final String presetId;
  final String stationName;
  final String caption;
  final int bpm;
  final String? lyricId;
  final String? rollingSessionId;

  _SegmentMetaSnapshot clearLyricId() => _SegmentMetaSnapshot(
    segmentId: segmentId,
    presetId: presetId,
    stationName: stationName,
    caption: caption,
    bpm: bpm,
    lyricId: null,
    rollingSessionId: rollingSessionId,
  );
}
