import 'dart:async';

import 'package:flutter/foundation.dart';

import '../models/music_radio_models.dart';
import '../services/tts_platform_channel.dart';
import '../theme/morandi_palettes.dart';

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
    this.latePrebufferTimeout = const Duration(seconds: 45),
  }) : _nextSeed = initialSeed;

  final VoicePlatformBridge bridge;
  final Duration savedBannerDuration;
  final Duration latePrebufferTimeout;

  StreamSubscription<MusicPlaybackEvent>? _eventSub;
  Timer? _bannerTimer;
  Timer? _latePrebufferTimer;
  bool _disposed = false;
  bool _active = false;
  bool _hasInteractedWithNative = false;

  /// Monotonic operation generation incremented on every user transport/config
  /// change so stale async completions can never overwrite newer state.
  int _opGen = 0;

  /// Monotonic generation scoped strictly to the latest background prebuffer.
  int _prebufferGen = 0;

  /// True while the user expects endless radio playback to continue across
  /// segment boundaries (cleared on pause, stop, cancel, favorite play, or deactivate).
  bool _continuousRadioActive = false;

  /// True when the active segment reached `idle` while a background prebuffer
  /// was still in flight or while awaiting `playing`/`generating` after
  /// `musicCrossfadeToNext()` returned `ok: true`.
  bool _waitingForLatePrebuffer = false;

  /// True when paused specifically while waiting for a late prebuffer (R2 P1-2):
  /// prebuffer may complete and store `bufferedNext`, but MUST stay paused until resumed.
  bool _bufferingPaused = false;

  /// True when waiting for thermal recovery from `critical` (R2 P1-4):
  /// suppresses the 45 s stall timer so sustained critical never spawns new generations.
  bool _waitingThermalRecovery = false;

  /// Segment ID for which an automatic `musicCrossfadeToNext()` is already in
  /// flight / awaiting native start confirmation, preventing duplicate triggers.
  String? _continuingForSegmentId;

  /// Segment ID allocated for the latest in-flight/ready background prebuffer.
  String? _prebufferedSegmentId;

  /// Specific target segment ID that must emit `playing`/`generating` before
  /// the recovery timeout and continuation dedupe state may be cleared.
  String? _awaitingStartSegmentId;

  /// True only after the active favorite clip has actually emitted a matching
  /// `playing` event; prevents loading-time/paused `idle` snapshots from
  /// clearing `_playingFavoriteId`.
  bool _favoriteHasStartedPlaying = false;

  MusicTuneConfig _tune = const MusicTuneConfig();
  MusicPlaybackState _state = MusicPlaybackState.idle;
  MusicGenStage _stage = MusicGenStage.none;
  int _stageCurrent = 0;
  int _stageTotal = 0;
  int _positionMs = 0;
  int _durationMs = 0;
  bool _bufferedNext = false;
  int _bufferedMs = 0;
  double _amplitude = 0.0;
  String _segmentId = '';
  int _currentSeed = 0;
  int _nextSeed;
  int _segmentCounter = 0;
  int _segmentsPlayed = 0;
  int _lastObservedPosMs = 0;
  int _listenedMs = 0;
  bool _prebuffering = false;
  final Set<String> _prebufferedForSegments = <String>{};
  final Map<String, int> _prebufferErrorRetries = <String, int>{};
  static const int maxPrebufferErrorRetries = 1;
  final Map<String, String> _segmentFavoriteIds = <String, String>{};

  List<MusicFavorite> _favorites = const [];
  bool _savingFavorite = false;
  bool _savedBannerActive = false;
  bool _saveFailedBanner = false;
  String? _playingFavoriteId;
  String? _errorMessage;
  String? _rollingSessionId;
  int _rollingSeq = 0;
  String _thermalLevel = 'normal';
  int _lastRemoteActionSeq = 0;
  int _lastRemoteSkipMs = 0;

  MorandiPalette _fromPalette = RadioPreset.defaultPresets.first.palette;
  int _paletteEpoch = 0;

  // --- Public read-only getters ---
  bool get active => _active;
  bool get continuousRadioActive => _continuousRadioActive;
  bool get waitingForLatePrebuffer => _waitingForLatePrebuffer;
  bool get bufferingPaused => _bufferingPaused;
  bool get waitingThermalRecovery => _waitingThermalRecovery;
  RadioPreset get preset => _tune.preset;
  MusicTuneConfig get tune => _tune;
  MusicPlaybackState get state => _state;
  MusicGenStage get stage => _stage;
  int get stageCurrent => _stageCurrent;
  int get stageTotal => _stageTotal;
  int get positionMs => _positionMs;
  int get durationMs => _durationMs;
  bool get bufferedNext => _bufferedNext;
  int get bufferedMs => _bufferedMs;
  double get amplitude => _amplitude;
  String get segmentId => _segmentId;
  int get currentSeed => _currentSeed;
  int get segmentsPlayed => _segmentsPlayed;
  int get listenedMs => _listenedMs;
  bool get prebuffering => _prebuffering;
  List<MusicFavorite> get favorites => _favorites;
  bool get savingFavorite => _savingFavorite;
  bool get savedBannerActive => _savedBannerActive;
  bool get saveFailedBanner => _saveFailedBanner;
  String? get playingFavoriteId => _playingFavoriteId;
  String? get errorMessage => _errorMessage;
  String? get rollingSessionId => _rollingSessionId;
  String get thermalLevel => _thermalLevel;
  double get prebufferTriggerRatio => switch (_thermalLevel) {
    'moderate' => 0.50,
    'severe' => 0.70,
    'critical' => 1.0,
    _ => 0.30,
  };
  bool get allowAutoPrebuffer => _thermalLevel != 'critical';
  bool get isPlaying => _state == MusicPlaybackState.playing;
  bool get isGenerating => _state == MusicPlaybackState.generating;
  bool get isPaused => _state == MusicPlaybackState.paused;
  bool get isCurrentSegmentFavorited =>
      _segmentId.isNotEmpty && _segmentFavoriteIds.containsKey(_segmentId);
  MorandiPalette get palette => _tune.preset.palette;
  MorandiPalette get fromPalette => _fromPalette;
  int get paletteEpoch => _paletteEpoch;

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  /// Subscribes to native music events, loads saved WAV favorites, and syncs state.
  Future<void> activate() async {
    if (_disposed || _active) return;
    _active = true;
    final gen = ++_opGen;
    _eventSub ??= bridge.musicEvents().listen(_onMusicEvent, onError: (_) {});
    await Future.wait([loadFavorites(expectedGen: gen), _syncStateFromNative(gen)]);
    if (_disposed || gen != _opGen) return;
    _notify();
  }

  /// Unsubscribes from native music events, cancels timers, and stops native audio.
  Future<void> deactivate() async {
    if (_disposed || !_active) return;
    _active = false;
    ++_opGen;
    _continuousRadioActive = false;
    _cancelLatePrebufferWait();
    _bannerTimer?.cancel();
    _bannerTimer = null;
    _savedBannerActive = false;
    _saveFailedBanner = false;
    final sub = _eventSub;
    _eventSub = null;
    if (sub != null) {
      unawaited(sub.cancel());
    }
    _clearBufferState();
    _playingFavoriteId = null;
    _favoriteHasStartedPlaying = false;
    _state = MusicPlaybackState.idle;
    _stage = MusicGenStage.none;
    _stageCurrent = 0;
    _stageTotal = 0;
    _positionMs = 0;
    _lastObservedPosMs = 0;
    _amplitude = 0.0;
    _errorMessage = null;
    _hasInteractedWithNative = false;
    _notify();
    await bridge.musicStop();
  }

  /// Convenience wrapper delegating to [activate] / [deactivate].
  Future<void> setActive(bool nextActive) =>
      nextActive ? activate() : deactivate();

  Future<void> _syncStateFromNative(int gen) async {
    final snapshot = await bridge.musicGetState();
    if (_disposed || !_active || gen != _opGen || snapshot == null) return;
    _applyEvent(snapshot);
    _notify();
  }

  Future<void> loadFavorites({int? expectedGen}) async {
    final list = await bridge.musicListFavorites();
    if (_disposed) return;
    if (expectedGen != null && expectedGen != _opGen) return;
    _favorites = list;
    _notify();
  }

  /// Zero-prompt primary transport toggle.
  Future<void> togglePlayPause() async {
    if (_disposed) return;
    switch (_state) {
      case MusicPlaybackState.idle:
      case MusicPlaybackState.error:
        final gen = ++_opGen;
        _bufferingPaused = false;
        _continuousRadioActive = true;
        await _startNewSegment(gen);
      case MusicPlaybackState.playing:
        final gen = ++_opGen;
        _bufferingPaused = false;
        _continuousRadioActive = false;
        _cancelLatePrebufferWait();
        _state = MusicPlaybackState.paused;
        _amplitude = 0.0;
        _notify();
        await bridge.musicPause();
        if (_disposed || gen != _opGen) return;
      case MusicPlaybackState.paused:
        final gen = ++_opGen;
        if (_bufferingPaused) {
          // R4 P1-1 & P1-2: Unify main-screen resume with Android remote play —
          // clear bufferingPaused natively via musicResume(), transition UI out of paused,
          // and re-arm the bounded late-prebuffer wait timer (unless thermal is critical).
          _bufferingPaused = false;
          _continuousRadioActive = true;
          _awaitingStartSegmentId = null;
          _enterLatePrebufferWait();
          _state = (_bufferedNext || _prebuffering)
              ? MusicPlaybackState.generating
              : MusicPlaybackState.playing;
          _notify();
          await bridge.musicResume();
          if (_disposed || gen != _opGen) return;
          return;
        }
        if (_playingFavoriteId == null) {
          _continuousRadioActive = true;
        }
        _state = MusicPlaybackState.playing;
        _notify();
        await bridge.musicResume();
        if (_disposed || gen != _opGen) return;
      case MusicPlaybackState.generating:
        final gen = ++_opGen;
        _continuousRadioActive = false;
        await _stopInternal(gen, clearError: true);
        if (_disposed || gen != _opGen) return;
        _notify();
    }
  }

  /// Skips immediately via 2 s crossfade if prebuffered (non-rolling), else starts a fresh seed.
  /// Always resets [_rollingSessionId] so a manual skip begins a new musical motif.
  Future<void> skipNext() async {
    if (_disposed) return;
    final gen = ++_opGen;
    _continuousRadioActive = true;
    _bufferingPaused = false;
    _prebufferErrorRetries.clear();
    _cancelLatePrebufferWait();
    _resetRollingSession();
    if (_bufferedNext &&
        _playingFavoriteId == null &&
        !_tune.rollingContinuation) {
      final res = await bridge.musicCrossfadeToNext();
      if (_disposed || gen != _opGen) return;
      if (res.ok) {
        _bufferedNext = false;
        _bufferedMs = 0;
        _prebuffering = false;
        _prebufferGen++;
        // Keep _prebufferedSegmentId registered until the native `playing`
        // event arrives so the session event filter accepts it.
        _notify();
        return;
      }
    }
    await _startNewSegment(gen, continueRolling: false);
  }

  /// Switches curated radio channel and restarts immediately if a session is active.
  Future<void> selectPreset(String presetId) async {
    if (_disposed) return;
    final nextPreset = RadioPreset.byId(presetId);
    final oldPalette = palette;
    _tune = MusicTuneConfig(
      presetId: nextPreset.id,
      durationSecs: _tune.durationSecs,
      rollingContinuation: _tune.rollingContinuation,
    );
    _resetRollingSession();
    if (oldPalette.key != nextPreset.palette.key) {
      _fromPalette = oldPalette;
      _paletteEpoch++;
    }
    final wasActive = _isSessionActive || _continuousRadioActive;
    final gen = ++_opGen;
    _clearBufferState();
    _playingFavoriteId = null;
    _favoriteHasStartedPlaying = false;
    if (wasActive) {
      _continuousRadioActive = true;
      await _startNewSegment(gen, continueRolling: false);
    } else {
      _notify();
    }
  }

  /// Applies custom tuning (prompt/BPM/lyrics/rolling) and rearranges if playing/active.
  Future<void> applyTune(MusicTuneConfig nextTune) async {
    if (_disposed) return;
    final oldPalette = palette;
    _tune = nextTune;
    _resetRollingSession();
    if (oldPalette.key != nextTune.preset.palette.key) {
      _fromPalette = oldPalette;
      _paletteEpoch++;
    }
    final wasActive = _isSessionActive || _continuousRadioActive;
    final gen = ++_opGen;
    _clearBufferState();
    _playingFavoriteId = null;
    _favoriteHasStartedPlaying = false;
    if (wasActive) {
      _continuousRadioActive = true;
      await _startNewSegment(gen, continueRolling: false);
    } else {
      _notify();
    }
  }

  /// Saves the latest 30 seconds from the native rolling stereo buffer as a WAV clip.
  /// Captures the originating segment metadata before awaiting so crossfades mid-save
  /// never highlight the wrong segment.
  Future<bool> saveCurrentClip({required String title}) async {
    if (_disposed || _savingFavorite) return false;
    final targetSegmentId = _segmentId;
    final targetSeed = _currentSeed;
    final targetPresetId = _tune.presetId;
    final targetBpm = _tune.effectiveBpm;
    final targetCaption = _tune.effectiveCaption;
    final safeTitle = sanitizeFavoriteTitle(title);

    _savingFavorite = true;
    _saveFailedBanner = false;
    _notify();
    try {
      final res = await bridge.musicSaveFavoriteWav(
        title: safeTitle.isEmpty ? targetPresetId : safeTitle,
        presetId: targetPresetId,
        seed: targetSeed,
        bpm: targetBpm,
        caption: targetCaption,
        seconds: 30,
      );
      if (_disposed) return false;
      if (res.ok) {
        final favId = res.favorite?.id ?? '';
        if (targetSegmentId.isNotEmpty && favId.isNotEmpty) {
          _segmentFavoriteIds[targetSegmentId] = favId;
        }
        await loadFavorites();
        if (_disposed) return false;
        _showTransientBanner(failed: false);
        return true;
      } else {
        _showTransientBanner(failed: true);
        return false;
      }
    } finally {
      _savingFavorite = false;
      _notify();
    }
  }

  /// Plays a saved local WAV favorite clip, or toggles pause/resume if already active.
  Future<bool> playOrToggleFavorite(String id) async {
    if (_disposed || id.trim().isEmpty) return false;
    if (_playingFavoriteId == id) {
      if (_state == MusicPlaybackState.playing) {
        final gen = ++_opGen;
        _state = MusicPlaybackState.paused;
        _amplitude = 0.0;
        _notify();
        await bridge.musicPause();
        return !_disposed && gen == _opGen;
      }
      if (_state == MusicPlaybackState.paused) {
        final gen = ++_opGen;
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
    final gen = ++_opGen;
    _continuousRadioActive = false;
    _clearBufferState();
    _hasInteractedWithNative = true;
    _playingFavoriteId = id;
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
      _playingFavoriteId = null;
      _favoriteHasStartedPlaying = false;
      if (res.code == 'SUPERSEDED') {
        _state = MusicPlaybackState.idle;
      } else {
        _state = MusicPlaybackState.error;
        _errorMessage = res.code;
      }
      _notify();
      return false;
    }
    return true;
  }

  /// Deletes a saved local WAV favorite clip, stops if playing it, and clears
  /// favorite highlight for any segment linked to this clip.
  Future<bool> deleteFavorite(String id) async {
    if (_disposed || id.trim().isEmpty) return false;
    final deleted = await bridge.musicDeleteFavorite(id);
    if (_disposed) return false;
    if (deleted) {
      _segmentFavoriteIds.removeWhere((_, favId) => favId == id);
      if (_playingFavoriteId == id) {
        final gen = ++_opGen;
        await _stopInternal(gen, clearError: true);
      }
      await loadFavorites();
    }
    return deleted;
  }

  Future<void> stop() async {
    if (_disposed) return;
    final gen = ++_opGen;
    _continuousRadioActive = false;
    await _stopInternal(gen, clearError: true);
    if (_disposed || gen != _opGen) return;
    _notify();
  }

  bool get _isSessionActive =>
      _state == MusicPlaybackState.playing ||
      _state == MusicPlaybackState.paused ||
      _state == MusicPlaybackState.generating;

  void _cancelLatePrebufferWait() {
    _waitingForLatePrebuffer = false;
    _waitingThermalRecovery = false;
    _continuingForSegmentId = null;
    _awaitingStartSegmentId = null;
    _latePrebufferTimer?.cancel();
    _latePrebufferTimer = null;
  }

  void _clearBufferState() {
    _cancelLatePrebufferWait();
    _bufferingPaused = false;
    _prebufferGen++;
    _bufferedNext = false;
    _bufferedMs = 0;
    _prebuffering = false;
    _prebufferedSegmentId = null;
    _prebufferedForSegments.clear();
    _prebufferErrorRetries.clear();
  }

  void _resetRollingSession() {
    if (_tune.rollingContinuation) {
      _rollingSessionId = 'roll_${++_rollingSeq}';
    } else {
      _rollingSessionId = null;
    }
  }

  Future<void> _startNewSegment(int gen, {bool continueRolling = false}) async {
    if (_disposed || gen != _opGen) return;
    final seed = _allocateSeed();
    final segId = _allocateSegmentId();
    if (!continueRolling || _rollingSessionId == null) {
      _resetRollingSession();
    }
    final activeSid = _tune.rollingContinuation ? _rollingSessionId : null;
    final shouldContinue = continueRolling && activeSid != null;
    _clearBufferState();
    _hasInteractedWithNative = true;
    _playingFavoriteId = null;
    _favoriteHasStartedPlaying = false;
    _errorMessage = null;
    _segmentId = segId;
    _awaitingStartSegmentId = segId;
    _currentSeed = seed;
    _state = MusicPlaybackState.generating;
    _stage = MusicGenStage.encodingText;
    _stageCurrent = 0;
    _stageTotal = 0;
    _positionMs = 0;
    _lastObservedPosMs = 0;
    _durationMs = (_tune.effectiveDurationSecs * 1000).round();
    _amplitude = 0.0;
    _segmentsPlayed++;
    _notify();

    final ok = await bridge.musicStartSegment(
      requestJson: _tune.toRequestJson(
        seed: seed,
        rollingSessionId: activeSid,
        continueRolling: shouldContinue,
      ),
      segmentId: segId,
      presetId: _tune.presetId,
      seed: seed,
    );
    if (_disposed || gen != _opGen) return;
    if (!ok && _segmentId == segId) {
      _awaitingStartSegmentId = null;
      _continuousRadioActive = false;
      _state = MusicPlaybackState.error;
      _errorMessage = 'START_FAILED';
      _notify();
    }
  }

  Future<void> _stopInternal(int gen, {required bool clearError}) async {
    _clearBufferState();
    _playingFavoriteId = null;
    _favoriteHasStartedPlaying = false;
    _state = MusicPlaybackState.idle;
    _stage = MusicGenStage.none;
    _stageCurrent = 0;
    _stageTotal = 0;
    _positionMs = 0;
    _lastObservedPosMs = 0;
    _amplitude = 0.0;
    if (clearError) _errorMessage = null;
    _hasInteractedWithNative = false;
    await bridge.musicStop();
    if (_disposed || gen != _opGen) return;
  }

  void _showTransientBanner({required bool failed}) {
    _bannerTimer?.cancel();
    _savedBannerActive = !failed;
    _saveFailedBanner = failed;
    _bannerTimer = Timer(savedBannerDuration, () {
      if (_disposed) return;
      _savedBannerActive = false;
      _saveFailedBanner = false;
      _notify();
    });
  }

  int _allocateSeed() => _nextSeed++;

  String _allocateSegmentId() => 'seg_${++_segmentCounter}';

  /// P1-2: Returns `false` for stale `EventChannel` snapshots belonging to an
  /// old segment/favorite or empty-ID `idle` initialization snapshots when a
  /// session target is already bound.
  bool _isEventForCurrentSession(MusicPlaybackEvent event) {
    final incomingId = event.segmentId;
    if (event.prebufferCancelled &&
        event.prebufferSegmentId.isNotEmpty &&
        event.prebufferSegmentId == _prebufferedSegmentId) {
      return true;
    }
    if (incomingId.isEmpty) {
      if (event.remoteAction != null || event.prebufferCancelled) {
        return true;
      }
      if (event.state == MusicPlaybackState.idle &&
          (_segmentId.isNotEmpty || _playingFavoriteId != null)) {
        return false;
      }
      return true;
    }
    final activeFav = _playingFavoriteId;
    if (activeFav != null && activeFav.isNotEmpty) {
      return incomingId == activeFav;
    }
    if (_segmentId.isEmpty && _prebufferedSegmentId == null) {
      return true;
    }
    return incomingId == _segmentId || incomingId == _prebufferedSegmentId;
  }

  bool _acceptRemoteAction(MusicPlaybackEvent event) {
    if (event.remoteActionSeq > 0) {
      if (event.remoteActionSeq <= _lastRemoteActionSeq) {
        return false;
      }
      _lastRemoteActionSeq = event.remoteActionSeq;
      return true;
    }
    final now = DateTime.now().millisecondsSinceEpoch;
    if (event.remoteAction == 'skip_next') {
      if (now - _lastRemoteSkipMs < 400) return false;
      _lastRemoteSkipMs = now;
    }
    return true;
  }

  void _onMusicEvent(MusicPlaybackEvent event) {
    if (_disposed || !_active) return;
    if (!_isEventForCurrentSession(event)) return;

    // P1-1 & P1-7: Explicitly handle ALL lockscreen / Bluetooth headset remote controls.
    final remote = event.remoteAction;
    if (remote != null && _acceptRemoteAction(event)) {
      _thermalLevel = event.thermalLevel;
      if (remote == 'stop') {
        ++_opGen;
        _continuousRadioActive = false;
        _clearBufferState();
        _playingFavoriteId = null;
        _favoriteHasStartedPlaying = false;
        _state = MusicPlaybackState.idle;
        _stage = MusicGenStage.none;
        _stageCurrent = 0;
        _stageTotal = 0;
        _positionMs = 0;
        _lastObservedPosMs = 0;
        _amplitude = 0.0;
        _notify();
        return;
      }
      if (remote == 'pause') {
        // R3 P1-3: Single source of truth — trust Android's explicit bufferingPaused flag
        // rather than inferring it from background _prebuffering during active playback.
        _bufferingPaused = event.bufferingPaused;
        _continuousRadioActive = false;
        if (event.bufferingPaused) {
          _latePrebufferTimer?.cancel();
          _latePrebufferTimer = null;
        } else {
          _cancelLatePrebufferWait();
        }
        _state = MusicPlaybackState.paused;
        _amplitude = 0.0;
        _notify();
        return;
      }
      if (remote == 'play') {
        // R3 P1-2 & R4 P1-2: Android is the single executor of remote play (never double-consume bufferedNext).
        // When resuming while late prebuffer is still running, re-arm the bounded 45 s wait timer
        // (unless thermal is critical, which enters thermal recovery wait instead).
        _bufferingPaused = event.bufferingPaused;
        if (_playingFavoriteId == null) {
          _continuousRadioActive = true;
        }
        final resumingIntoWait =
            _prebuffering &&
            !_bufferedNext &&
            !event.bufferedNext &&
            event.state != MusicPlaybackState.playing;
        if (event.state == MusicPlaybackState.playing) {
          _awaitingStartSegmentId = null;
          _cancelLatePrebufferWait();
        } else if (resumingIntoWait) {
          _awaitingStartSegmentId = null;
        } else if (event.state == MusicPlaybackState.generating) {
          _awaitingStartSegmentId = null;
          _cancelLatePrebufferWait();
        }
        _applyEvent(event);
        if (resumingIntoWait) {
          _enterLatePrebufferWait();
          if (_state == MusicPlaybackState.idle) {
            _state = MusicPlaybackState.generating;
          }
        }
        _notify();
        return;
      }
      if (remote == 'skip_next' && !event.remoteHandled) {
        unawaited(skipNext());
        return;
      }
    }

    // P1-6 / R2 P1-5 / R3 P2-2 / R4 P1-2: Native cancelled or declined prebuffer (thermal_critical or error).
    if (event.prebufferCancelled) {
      _thermalLevel = event.thermalLevel;
      final matchesPending =
          event.prebufferSegmentId.isEmpty ||
          event.prebufferSegmentId == _prebufferedSegmentId;
      var retryCount = 0;
      if (matchesPending) {
        _prebuffering = false;
        _bufferedNext = false;
        _bufferedMs = 0;
        _prebufferGen++;
        _prebufferedSegmentId = null;
        if (_segmentId.isNotEmpty) {
          if (event.reason == 'error') {
            // R3 P2-2: Allow at most maxPrebufferErrorRetries automatic retry per segment.
            retryCount = (_prebufferErrorRetries[_segmentId] ?? 0) + 1;
            _prebufferErrorRetries[_segmentId] = retryCount;
            if (retryCount <= maxPrebufferErrorRetries) {
              _prebufferedForSegments.remove(_segmentId);
            }
          } else {
            _prebufferedForSegments.remove(_segmentId);
          }
        }
      }
      if (!allowAutoPrebuffer && _waitingForLatePrebuffer) {
        // R2 P1-4 / R4 P2-2: Suppress 45 s stall timer and clear awaiting segment during critical wait.
        _awaitingStartSegmentId = null;
        _latePrebufferTimer?.cancel();
        _latePrebufferTimer = null;
        _waitingThermalRecovery = true;
      } else if (event.reason == 'error' &&
          matchesPending &&
          _continuousRadioActive &&
          !_bufferingPaused &&
          _playingFavoriteId == null &&
          _state != MusicPlaybackState.playing &&
          _state != MusicPlaybackState.paused) {
        // R4 P1-2: Recover cleanly when late prebuffer errors while playback is idle/waiting.
        if (!allowAutoPrebuffer) {
          _awaitingStartSegmentId = null;
          _enterLatePrebufferWait();
        } else if (retryCount <= maxPrebufferErrorRetries &&
            _segmentId.isNotEmpty) {
          _enterLatePrebufferWait();
          _armLatePrebufferTimer();
          _triggerPrebuffer(_segmentId);
        } else {
          _cancelLatePrebufferWait();
          final nextGen = ++_opGen;
          unawaited(_startNewSegment(nextGen));
        }
      }
      _notify();
      return;
    }

    final prevThermal = _thermalLevel;

    // R2 P1-2: While paused during late prebuffer wait, absorb bufferedNext without auto-starting.
    if (_bufferingPaused) {
      _thermalLevel = event.thermalLevel;
      if (event.bufferedNext) {
        _bufferedNext = true;
        _bufferedMs = event.bufferedMs;
        _prebuffering = false;
      }
      _state = MusicPlaybackState.paused;
      _notify();
      return;
    }

    // P1-1: While awaiting a specific continuation target segment (B), drop
    // late `playing`/`generating` or duplicate `idle` events from the old
    // ended segment (A) so they neither cancel the timeout nor re-trigger skip.
    final awaitingId = _awaitingStartSegmentId;
    if (awaitingId != null &&
        _continuingForSegmentId != null &&
        _waitingForLatePrebuffer &&
        event.segmentId != awaitingId &&
        (event.state == MusicPlaybackState.playing ||
            event.state == MusicPlaybackState.generating ||
            event.state == MusicPlaybackState.idle)) {
      return;
    }

    final segmentChanged = _applyEvent(event);

    // R2 P1-4: Sustained critical thermal throttling suppresses the 45 s stall timeout.
    if (!allowAutoPrebuffer && _waitingForLatePrebuffer) {
      _latePrebufferTimer?.cancel();
      _latePrebufferTimer = null;
      _waitingThermalRecovery = true;
      _notify();
      return;
    }

    // P1-6 / R2 P1-4: Once thermal recovers below critical while waiting, promptly retry
    // prebuffer/continuation and arm a fresh 45 s wait timer.
    if ((_waitingThermalRecovery ||
            (prevThermal == 'critical' && _waitingForLatePrebuffer)) &&
        allowAutoPrebuffer &&
        _continuousRadioActive &&
        _playingFavoriteId == null) {
      _waitingThermalRecovery = false;
      if (_bufferedNext) {
        _continuingForSegmentId = _segmentId;
        _armLatePrebufferTimer();
        unawaited(_crossfadeOrRestart(_opGen));
      } else if (!_prebuffering && _segmentId.isNotEmpty) {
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
        _continuousRadioActive &&
        _state == MusicPlaybackState.idle) {
      if (_bufferedNext) {
        if (_continuingForSegmentId == _segmentId &&
            _waitingForLatePrebuffer) {
          return;
        }
        _continuingForSegmentId = _segmentId;
        _enterLatePrebufferWait();
        unawaited(_crossfadeOrRestart(_opGen));
      } else if (_continuingForSegmentId == _segmentId &&
          _waitingForLatePrebuffer) {
        // Crossfade already returned ok: true; keep waiting until target B
        // emits `playing`/`generating` or the recovery timer fires fallback.
        return;
      } else if (_prebuffering) {
        _enterLatePrebufferWait();
      } else if (!allowAutoPrebuffer) {
        // Under critical thermal status, hold in late wait rather than spinning up
        // a brand-new back-to-back segment before the device cools down.
        _enterLatePrebufferWait();
      } else {
        _cancelLatePrebufferWait();
        final gen = ++_opGen;
        unawaited(
          _startNewSegment(gen, continueRolling: _tune.rollingContinuation),
        );
      }
      _notify();
      return;
    }

    // If a late prebuffer finishes while waiting in idle, continue seamlessly.
    if (_waitingForLatePrebuffer && _bufferedNext && _continuousRadioActive) {
      if (_continuingForSegmentId == _segmentId) {
        return;
      }
      _continuingForSegmentId = _segmentId;
      unawaited(_crossfadeOrRestart(_opGen));
      _notify();
      return;
    }

    // Trigger thermal-adaptive auto-prebuffer ONLY on an in-segment progress update.
    if (!segmentChanged &&
        allowAutoPrebuffer &&
        _playingFavoriteId == null &&
        _continuousRadioActive &&
        _state == MusicPlaybackState.playing &&
        !_bufferedNext &&
        !_prebuffering &&
        _durationMs > 0 &&
        event.segmentId.isNotEmpty &&
        event.segmentId == _segmentId &&
        _positionMs >= (_durationMs * prebufferTriggerRatio).round() &&
        !_prebufferedForSegments.contains(event.segmentId)) {
      _triggerPrebuffer(event.segmentId);
    }

    _notify();
  }

  /// Returns `true` when [event] transitioned to a different segment ID.
  bool _applyEvent(MusicPlaybackEvent event) {
    final segmentChanged =
        event.segmentId.isNotEmpty &&
        _segmentId.isNotEmpty &&
        event.segmentId != _segmentId;

    final matchesAwaitingTarget =
        _awaitingStartSegmentId == null ||
        event.segmentId == _awaitingStartSegmentId;
    final confirmedStart =
        (event.state == MusicPlaybackState.playing ||
            event.state == MusicPlaybackState.generating) &&
        matchesAwaitingTarget;

    if (segmentChanged) {
      if (_playingFavoriteId == null &&
          event.state == MusicPlaybackState.playing) {
        _segmentsPlayed++;
      }
      if (event.segmentId == _prebufferedSegmentId) {
        _prebufferedSegmentId = null;
      }
      _prebufferErrorRetries.clear();
      _lastObservedPosMs = 0;
      _prebuffering = false;
      if (confirmedStart) {
        _cancelLatePrebufferWait();
      }
    }

    if (confirmedStart) {
      _cancelLatePrebufferWait();
    }

    _bufferingPaused = event.bufferingPaused;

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
    _bufferedNext = event.bufferedNext;
    _bufferedMs = event.bufferedMs;
    _amplitude = event.amplitude;
    _thermalLevel = event.thermalLevel;
    _errorMessage = event.error;

    if (event.bufferedNext) {
      _prebuffering = false;
    }
    if (event.state == MusicPlaybackState.error) {
      _continuousRadioActive = false;
      _cancelLatePrebufferWait();
    }
    if (_playingFavoriteId != null) {
      if (event.state == MusicPlaybackState.playing &&
          event.segmentId == _playingFavoriteId) {
        _favoriteHasStartedPlaying = true;
      } else if (event.state == MusicPlaybackState.idle &&
          _favoriteHasStartedPlaying &&
          event.segmentId == _playingFavoriteId) {
        _playingFavoriteId = null;
        _favoriteHasStartedPlaying = false;
      }
    }
    return segmentChanged;
  }

  void _enterLatePrebufferWait() {
    _waitingForLatePrebuffer = true;
    if (!allowAutoPrebuffer) {
      // R2 P1-4 / R4 P2-2: Suppress 45 s stall timer and clear awaiting segment during critical wait.
      _awaitingStartSegmentId = null;
      _waitingThermalRecovery = true;
      _latePrebufferTimer?.cancel();
      _latePrebufferTimer = null;
      return;
    }
    _waitingThermalRecovery = false;
    if (_latePrebufferTimer != null) return;
    _armLatePrebufferTimer();
  }

  void _armLatePrebufferTimer() {
    _latePrebufferTimer?.cancel();
    final gen = _opGen;
    _latePrebufferTimer = Timer(latePrebufferTimeout, () {
      if (_disposed ||
          gen != _opGen ||
          !_waitingForLatePrebuffer ||
          !allowAutoPrebuffer ||
          _waitingThermalRecovery ||
          _bufferingPaused) {
        return;
      }
      _cancelLatePrebufferWait();
      if (_continuousRadioActive && _playingFavoriteId == null) {
        final nextGen = ++_opGen;
        unawaited(_startNewSegment(nextGen));
      }
    });
  }

  Future<void> _crossfadeOrRestart(int expectedGen) async {
    _awaitingStartSegmentId = _prebufferedSegmentId;
    final res = await bridge.musicCrossfadeToNext();
    if (_disposed || expectedGen != _opGen) return;
    if (res.ok) {
      _bufferedNext = false;
      _bufferedMs = 0;
      _prebuffering = false;
      _prebufferGen++;
      // Keep _waitingForLatePrebuffer, _latePrebufferTimer,
      // _continuingForSegmentId, _awaitingStartSegmentId, and
      // _prebufferedSegmentId alive until target segment B emits
      // `playing`/`generating` or the recovery timer triggers fallback.
      _notify();
      return;
    }
    if (!allowAutoPrebuffer) {
      // R3 P2-1 / R4 P2-2: Clear awaiting segment and defer fallback under sustained critical thermal throttling.
      _awaitingStartSegmentId = null;
      _enterLatePrebufferWait();
      _notify();
      return;
    }
    _cancelLatePrebufferWait();
    final nextGen = ++_opGen;
    await _startNewSegment(nextGen);
  }

  void _triggerPrebuffer(String forSegmentId) {
    if (!allowAutoPrebuffer) return;
    _prebufferedForSegments.add(forSegmentId);
    _prebuffering = true;
    final myOpGen = _opGen;
    final myPrebufGen = ++_prebufferGen;
    final nextSeed = _allocateSeed();
    final nextSegId = _allocateSegmentId();
    _prebufferedSegmentId = nextSegId;
    if (_tune.rollingContinuation && _rollingSessionId == null) {
      _resetRollingSession();
    }
    final activeSid = _tune.rollingContinuation ? _rollingSessionId : null;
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
          )
          .then((ok) {
            if (_disposed ||
                myOpGen != _opGen ||
                myPrebufGen != _prebufferGen) {
              return;
            }
            if (!ok) {
              _prebuffering = false;
              _prebufferedSegmentId = null;
              if (_waitingForLatePrebuffer && _continuousRadioActive) {
                if (!allowAutoPrebuffer) {
                  // R3 P2-1: Defer fallback under sustained critical thermal throttling.
                  _enterLatePrebufferWait();
                  _notify();
                  return;
                }
                _cancelLatePrebufferWait();
                final nextGen = ++_opGen;
                unawaited(_startNewSegment(nextGen));
              }
              _notify();
            }
          }),
    );
  }

  @override
  void dispose() {
    _disposed = true;
    ++_opGen;
    _bannerTimer?.cancel();
    _latePrebufferTimer?.cancel();
    final sub = _eventSub;
    _eventSub = null;
    if (sub != null) {
      unawaited(sub.cancel());
    }
    if (_active || _hasInteractedWithNative) {
      unawaited(bridge.musicStop());
    }
    super.dispose();
  }
}
