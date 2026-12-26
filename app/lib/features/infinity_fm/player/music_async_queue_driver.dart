import 'dart:async';

import '../../../core/platform/tts_platform_channel.dart';
import '../studio/lyrics_notebook.dart';
import 'endless_radio_scheduler.dart';
import 'music_continuation_state.dart';
import 'music_radio_models.dart';
import 'music_radio_playback_snapshot.dart';
import 'music_radio_policy.dart';
import 'multi_window_generation_progress_tracker.dart';

/// Pure decoupled async disk-queue producer for Infinity FM.
///
/// Hard invariants:
/// 1. At most one active background `musicRenderToCache` job at a time.
/// 2. Background NPU ONLY renders 100% complete tracks into `MusicSessionCache`.
/// 3. A completed background job NEVER cuts or interrupts a playing/paused
///    foreground track; it stages the track for zero-gap EOF if the replay slot
///    is empty, then puts NPU to sleep for the rest of the foreground turn.
class MusicAsyncQueueDriver {
  MusicAsyncQueueDriver({
    required this.bridge,
    required this.continuation,
    required this.seeds,
    required this.replay,
    required this.snap,
    required this._isDisposed,
    required this._isActive,
    required this._isLocked,
    required this._isBenchmarkActive,
    required this._currentTune,
    required this._currentSessionEpoch,
    required this._bumpSessionEpoch,
    required this._buildMeta,
    required this._compileNextPlan,
    required this._shouldSleepNpu,
    required this._onLoadSessionHistory,
    required this._onStageTrackIfIdle,
    required this._onPlayCachedIfWaiting,
    required this._onCommitPendingFavorites,
    required this._onFailPendingFavorites,
    required this._onStartForegroundFallback,
    required this._onReadinessChanged,
    required this._onNotify,
    this._isRevokedLyricId,
    this._onObserveSessionEpoch,
    this._onJobStarted,
    this._onJobCompleted,
    this._ignoreFavoriteOverride,
  });

  static const int maxErrorRetries = 1;
  static const int _maxUnplayedFreshIds = 32;

  final VoicePlatformBridge bridge;
  final MusicContinuationState continuation;
  final MusicSeedAllocator seeds;
  final ReplaySlotState replay;
  final MusicRadioPlaybackSnapshot snap;

  final bool Function() _isDisposed;
  final bool Function() _isActive;
  final bool Function() _isLocked;
  final bool Function() _isBenchmarkActive;
  final MusicTuneConfig Function() _currentTune;
  final int Function() _currentSessionEpoch;
  final int Function() _bumpSessionEpoch;
  final SegmentMetaSnapshot Function({
    required String segmentId,
  })
  _buildMeta;
  final MusicTrackPlan Function({
    required String segmentId,
    required int seed,
  })
  _compileNextPlan;
  final bool Function({required bool npuCurrentlySleeping}) _shouldSleepNpu;
  final Future<void> Function(int expectedSessionEpoch) _onLoadSessionHistory;
  final void Function(String segmentId, String presetId) _onStageTrackIfIdle;
  final void Function(String segmentId) _onPlayCachedIfWaiting;
  final void Function(String segmentId) _onCommitPendingFavorites;
  final void Function(String segmentId) _onFailPendingFavorites;
  final void Function() _onStartForegroundFallback;
  final void Function() _onReadinessChanged;
  final void Function() _onNotify;
  final bool Function(String? lyricId)? _isRevokedLyricId;
  final void Function(int epoch)? _onObserveSessionEpoch;
  final void Function(String segmentId, int plannedDurationMs)? _onJobStarted;
  final void Function(String segmentId, int actualProducedMs)? _onJobCompleted;
  final bool Function()? _ignoreFavoriteOverride;

  final Set<String> _unplayedFreshIds = <String>{};
  final MultiWindowGenerationProgressTracker _progressTracker =
      MultiWindowGenerationProgressTracker();
  String? _activeJobId;
  String? _activeSegmentId;
  String? _activePresetId;
  String? _committingSegmentId;
  String? _pausedReadySegmentId;
  bool _waitingResumeForCommit = false;
  int _activeJobEpoch = 0;
  int _nextStartSeq = 0;
  bool _waitingThermalRecovery = false;
  bool _npuSleeping = false;
  int _errorRetries = 0;
  SegmentMetaSnapshot? _activeJobMeta;
  MusicGenStage _stage = MusicGenStage.none;
  int _stageCurrent = 0;
  int _stageTotal = 0;

  bool get isProducing => _activeJobId != null || _committingSegmentId != null;

  void _markUnplayedFresh(String segId) {
    if (segId.isEmpty) return;
    _unplayedFreshIds.remove(segId);
    _unplayedFreshIds.add(segId);
    while (_unplayedFreshIds.length > _maxUnplayedFreshIds) {
      _unplayedFreshIds.remove(_unplayedFreshIds.first);
    }
  }

  /// Returns true once when [segId] was freshly produced in the background and
  /// is now entering foreground playback for the very first time (not a replay).
  bool consumeUnplayedFresh(String segId) =>
      segId.isNotEmpty && _unplayedFreshIds.remove(segId);
  bool isUnplayedFresh(String segId) => segId.isNotEmpty && _unplayedFreshIds.contains(segId);
  bool get isCommitting => _committingSegmentId != null;
  bool get isWaitingForResume => _waitingResumeForCommit;
  String? get pausedReadySegmentId => _pausedReadySegmentId;

  void markWaitingResumeForCommit() {
    _waitingResumeForCommit = true;
  }

  void clearWaitingResumeForCommit() {
    _waitingResumeForCommit = false;
  }

  void clearPausedReadySegmentId([String? segmentId]) {
    if (segmentId == null || _pausedReadySegmentId == segmentId) {
      _pausedReadySegmentId = null;
    }
  }
  String? get activeJobId => _activeJobId;
  String? get activeSegmentId => _activeSegmentId;
  String? get committingSegmentId => _committingSegmentId;
  String? get activePresetId => _activePresetId;
  bool get waitingThermalRecovery => _waitingThermalRecovery;
  bool get npuSleeping => _npuSleeping;
  SegmentMetaSnapshot? get activeJobMeta => _activeJobMeta;
  MusicGenStage get stage => _stage;
  int get stageCurrent => _stageCurrent;
  int get stageTotal => _stageTotal;
  double get progress => _progressTracker.value;
  bool get allowAutoPrebuffer =>
      allowsAutoPrebufferForThermal(snap.thermalLevel);

  bool get _canProduceMode =>
      !_isDisposed() &&
      _isActive() &&
      !_isLocked() &&
      !_isBenchmarkActive() &&
      (snap.playingFavoriteId == null ||
          (_ignoreFavoriteOverride?.call() ?? false)) &&
      continuation.continuousRadioActive &&
      !continuation.explicitlyStopped &&
      !continuation.bufferingPaused;

  bool get _isForegroundNpuBusy {
    if (_snapIsLocal) return false;
    return (snap.isGenerating || snap.isPlaying || snap.isPaused) &&
        !continuation.npuReleased;
  }

  bool get _snapIsLocal =>
      snap.playingCachedId != null ||
      replay.activeTrackSource == 'cached' ||
      replay.activeTrackSource == 'favorite';

  bool matchesEvent(MusicPlaybackEvent event) {
    if (!event.productionJobEvent) return false;
    final jobId = _activeJobId;
    if (jobId == null || jobId.isEmpty) return false;
    return event.productionJobId == jobId &&
        event.productionSessionEpoch >= _activeJobEpoch;
  }

  /// Starts a background `musicRenderToCache` job if radio mode is active,
  /// NPU is free, thermal permits, no job is in flight, and runway needs work.
  void ensureProducing({bool force = false, bool skipSleepCheck = false}) {
    if (!_canProduceMode) return;
    if (!allowAutoPrebuffer) {
      if (snap.isIdle) {
        _waitingThermalRecovery = true;
        _onNotify();
      }
      return;
    }
    _waitingThermalRecovery = false;
    if (isProducing || _isForegroundNpuBusy) return;
    if (!force && _errorRetries > maxErrorRetries) return;
    if (!force &&
        !skipSleepCheck &&
        _shouldSleepNpu(npuCurrentlySleeping: _npuSleeping)) {
      _npuSleeping = true;
      return;
    }
    _npuSleeping = false;
    _launchBackgroundJob();
  }

  void _launchBackgroundJob() {
    final epoch = _currentSessionEpoch();
    final seq = ++_nextStartSeq;
    final seed = seeds.allocateSeed();
    final segId = generateSecureStudioId('seg_');
    final jobId = generateSecureStudioId('job_');
    final plan = _compileNextPlan(
      segmentId: segId,
      seed: seed,
    );
    final rawMeta = _buildMeta(segmentId: segId);
    final meta = SegmentMetaSnapshot(
      segmentId: segId,
      presetId: plan.stationId,
      stationName: rawMeta.stationName,
      caption: rawMeta.caption,
      bpm: plan.bpm,
      lyricId: plan.lyricId,
    );

    _activeJobId = jobId;
    _activeSegmentId = segId;
    _activePresetId = plan.stationId;
    _activeJobEpoch = epoch;
    _activeJobMeta = meta;
    _stage = MusicGenStage.encodingText;
    _stageCurrent = 0;
    _stageTotal = 0;
    _progressTracker.update(
      taskKey: '${plan.stationId}:$segId',
      stage: MusicGenStage.encodingText,
      current: 0,
      total: 0,
    );
    _onJobStarted?.call(segId, (plan.durationSecs * 1000).round());
    _onReadinessChanged();
    _onNotify();

    unawaited(
      bridge
          .musicRenderToCache(
            requestJson: plan.toRequestJson(),
            segmentId: segId,
            presetId: plan.stationId,
            seed: seed,
            lyricId: meta.lyricId,
            lyricRevision: plan.lyricRevision,
            jobId: jobId,
            sessionEpoch: epoch,
          )
          .then((res) {
            if (res.sessionEpoch > _currentSessionEpoch()) {
              _onObserveSessionEpoch?.call(res.sessionEpoch);
            }
            if (_isDisposed() ||
                seq != _nextStartSeq ||
                _activeJobId != jobId ||
                res.ok) {
              return;
            }
            if (res.code == 'STALE_EPOCH') {
              _bumpSessionEpoch();
            }
            _handleJobFailure(segId);
          })
          .catchError((Object _) {
            if (_isDisposed() || seq != _nextStartSeq || _activeJobId != jobId) {
              return;
            }
            _handleJobFailure(segId);
          }),
    );
  }

  void handleProductionJobEvent(MusicPlaybackEvent event) {
    if (event.productionSessionEpoch > _currentSessionEpoch()) {
      _onObserveSessionEpoch?.call(event.productionSessionEpoch);
    }
    if (!matchesEvent(event)) return;
    final segId = event.segmentId.isNotEmpty
        ? event.segmentId
        : (_activeSegmentId ?? '');
    final presetId = event.presetId.isNotEmpty
        ? event.presetId
        : (_activePresetId ?? _currentTune().presetId);
    final meta = _activeJobMeta;

    switch (event.productionJobState) {
      case 'warming':
        _stage = MusicGenStage.encodingText;
        _progressTracker.update(
          taskKey: '$presetId:$segId',
          stage: MusicGenStage.encodingText,
          current: 0,
          total: 0,
        );
        _onNotify();
      case 'generating':
        if (event.stage != MusicGenStage.none &&
            event.stage != MusicGenStage.done) {
          _stage = event.stage;
          _stageCurrent = event.stageCurrent;
          _stageTotal = event.stageTotal;
          _progressTracker.update(
            taskKey: '$presetId:$segId',
            stage: event.stage,
            current: event.stageCurrent,
            total: event.stageTotal,
          );
        }
        _onNotify();
      case 'cached':
        if (!event.productionCacheCommitted) {
          _handleJobFailure(segId);
          return;
        }
        final epoch = _currentSessionEpoch();
        _onJobCompleted?.call(segId, event.productionProducedMs);
        _markUnplayedFresh(segId);
        _committingSegmentId = segId;
        _clearActiveJob();
        _progressTracker.update(
          taskKey: '$presetId:$segId',
          stage: MusicGenStage.done,
          current: 1,
          total: 1,
        );
        _errorRetries = 0;
        _onReadinessChanged();
        _onNotify();
        unawaited(() async {
          try {
            await _onLoadSessionHistory(epoch);
            if (_isDisposed() || epoch != _currentSessionEpoch()) return;
            if (!_isActive() ||
                _isLocked() ||
                _isBenchmarkActive() ||
                (snap.playingFavoriteId != null &&
                    !(_ignoreFavoriteOverride?.call() ?? false)) ||
                presetId != _currentTune().presetId) {
              return;
            }
            if (_committingSegmentId == segId) {
              _committingSegmentId = null;
              if (_activeJobId == null) _progressTracker.reset();
            }
            // Re-verify lyric eligibility AFTER await so revocations/deletions
            // occurring during history reload never stage or play stale audio.
            final revoked = _isRevokedLyricId?.call(meta?.lyricId) ?? false;
            if (!revoked) {
              _onCommitPendingFavorites(segId);
            }
            // Hard invariant: NEVER interrupt a playing or paused foreground track.
            // Produce at most one track per foreground turn, then let NPU sleep at 0 W.
            if (snap.isPlaying || snap.isPaused) {
              if (!revoked) {
                if (snap.isPaused && continuation.bufferingPaused) {
                  _pausedReadySegmentId = segId;
                }
                _onStageTrackIfIdle(segId, presetId);
                _npuSleeping = true;
              } else {
                ensureProducing();
              }
            } else if ((snap.isIdle ||
                    (snap.isGenerating && _waitingResumeForCommit)) &&
                _canProduceMode) {
              final wasWaitingResume =
                  snap.isGenerating && _waitingResumeForCommit;
              _waitingResumeForCommit = false;
              if (!revoked) {
                _onPlayCachedIfWaiting(segId);
              } else {
                if (wasWaitingResume) {
                  snap.state = MusicPlaybackState.idle;
                }
                ensureProducing(force: wasWaitingResume);
              }
            }
            _onReadinessChanged();
            _onNotify();
          } finally {
            if (_committingSegmentId == segId) {
              _committingSegmentId = null;
              if (_activeJobId == null) _progressTracker.reset();
            }
          }
        }());
      case 'failed' || 'error':
        _handleJobFailure(segId);
      case 'cancelled' || 'canceled':
        final wasWaitingResume = _waitingResumeForCommit && snap.isGenerating;
        _clearActiveJob();
        if (wasWaitingResume && !isProducing) {
          _waitingResumeForCommit = false;
          if (!allowAutoPrebuffer) {
            _waitingThermalRecovery = true;
          }
          snap.state = MusicPlaybackState.idle;
        }
        _onReadinessChanged();
        _onNotify();
    }
  }

  void _handleJobFailure(String segId) {
    final wasWaitingResume = _waitingResumeForCommit && snap.isGenerating;
    _clearActiveJob();
    _errorRetries++;
    if (segId.isNotEmpty) _onFailPendingFavorites(segId);
    _onReadinessChanged();
    if ((snap.isIdle || wasWaitingResume) && _canProduceMode) {
      if (wasWaitingResume) _waitingResumeForCommit = false;
      if (!allowAutoPrebuffer) {
        _waitingThermalRecovery = true;
        if (wasWaitingResume) snap.state = MusicPlaybackState.idle;
      } else if (_errorRetries <= maxErrorRetries) {
        _onStartForegroundFallback();
      } else if (wasWaitingResume) {
        snap.state = MusicPlaybackState.idle;
      }
    } else if (wasWaitingResume) {
      _waitingResumeForCommit = false;
      snap.state = MusicPlaybackState.idle;
    }
    _onNotify();
  }

  void onThermalLevelChanged(String prevThermal, String nextThermal) {
    final prevAllowed = allowsAutoPrebufferForThermal(prevThermal);
    final nextAllowed = allowsAutoPrebufferForThermal(nextThermal);
    if (prevAllowed && !nextAllowed) {
      if (isProducing) {
        if (_waitingResumeForCommit && snap.isGenerating) {
          snap.state = MusicPlaybackState.idle;
        }
        unawaited(cancel(reason: 'thermal_critical'));
      }
      if (snap.isIdle && _canProduceMode) {
        _waitingThermalRecovery = true;
        _onNotify();
      }
      return;
    }
    if (!prevAllowed && nextAllowed) {
      _waitingThermalRecovery = false;
      _errorRetries = 0;
      ensureProducing();
      _onNotify();
    }
  }

  void resetForForegroundStart() {
    _errorRetries = 0;
    _npuSleeping = false;
    _waitingThermalRecovery = false;
    _pausedReadySegmentId = null;
    _waitingResumeForCommit = false;
  }

  void clearLocalStateOnly({bool clearUnplayed = false}) {
    _nextStartSeq++;
    if (clearUnplayed) _unplayedFreshIds.clear();
    _committingSegmentId = null;
    _pausedReadySegmentId = null;
    _waitingResumeForCommit = false;
    _clearActiveJob();
    _waitingThermalRecovery = false;
    _npuSleeping = false;
    _errorRetries = 0;
  }

  Future<void> cancel({String reason = 'cancelled'}) async {
    final epoch = _bumpSessionEpoch();
    final jobId = _activeJobId;
    clearLocalStateOnly();
    _onReadinessChanged();
    _onNotify();
    await bridge.musicCancelBackgroundJob(
      jobId: jobId,
      minSessionEpoch: epoch,
    );
  }

  void _clearActiveJob() {
    _activeJobId = null;
    _activeSegmentId = null;
    _activePresetId = null;
    _activeJobEpoch = 0;
    _activeJobMeta = null;
    _stage = MusicGenStage.none;
    _stageCurrent = 0;
    _stageTotal = 0;
    if (_committingSegmentId == null) {
      _progressTracker.reset();
    }
  }
}
