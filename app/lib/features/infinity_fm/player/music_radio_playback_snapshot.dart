/// Pure-Dart playback telemetry, active-track classification, and Morandi
/// palette transition snapshot extracted from `MusicRadioController`.
library;

import '../../../core/design/morandi_palettes.dart';
import 'music_radio_models.dart';

class MusicRadioPlaybackSnapshot {
  MusicPlaybackState state = MusicPlaybackState.idle;
  MusicGenStage stage = MusicGenStage.none;
  int stageCurrent = 0;
  int stageTotal = 0;
  int positionMs = 0;
  int durationMs = 0;
  int lastObservedPosMs = 0;
  int listenedMs = 0;
  double amplitude = 0.0;
  String segmentId = '';
  String? playingFavoriteId;
  bool favoriteHasStartedPlaying = false;
  String? playingCachedId;
  int seekableMs = 0;
  List<double> waveformPeaks = const [];
  String? errorMessage;
  String thermalLevel = 'normal';
  MorandiPalette fromPalette = FmStation.defaultStations.first.palette;
  int paletteEpoch = 0;

  bool get isSessionActive =>
      state == MusicPlaybackState.playing ||
      state == MusicPlaybackState.paused ||
      state == MusicPlaybackState.generating;

  bool get isIdle => state == MusicPlaybackState.idle;
  bool get isPlaying => state == MusicPlaybackState.playing;
  bool get isGenerating => state == MusicPlaybackState.generating;
  bool get isPaused => state == MusicPlaybackState.paused;

  bool hasNoTrackOverride({required bool hasActiveBenchmark}) =>
      playingCachedId == null &&
      playingFavoriteId == null &&
      !hasActiveBenchmark;

  void applyPaletteTransition(
    MorandiPalette oldPalette,
    MorandiPalette nextPalette,
  ) {
    if (oldPalette.key != nextPalette.key) {
      fromPalette = oldPalette;
      paletteEpoch++;
    }
  }

  void applyResumeCursor({required int positionMs, required int durationMs}) {
    this.positionMs = positionMs;
    lastObservedPosMs = positionMs;
    if (durationMs > 0) this.durationMs = durationMs;
  }

  void applySeek(int clampedMs) {
    positionMs = clampedMs;
    lastObservedPosMs = clampedMs;
  }

  void clearActiveTrackOverrides() {
    playingFavoriteId = null;
    favoriteHasStartedPlaying = false;
    playingCachedId = null;
  }

  void beginGeneratingSegment({
    required String segmentId,
    required double durationSecs,
  }) {
    clearActiveTrackOverrides();
    errorMessage = null;
    this.segmentId = segmentId;
    state = MusicPlaybackState.generating;
    stage = MusicGenStage.encodingText;
    stageCurrent = 0;
    stageTotal = 0;
    positionMs = 0;
    lastObservedPosMs = 0;
    seekableMs = 0;
    durationMs = (durationSecs * 1000).round();
    amplitude = 0.0;
  }

  void beginCachedTrack({
    required String id,
    required int startPositionMs,
    required int cachedDurationMs,
  }) {
    playingFavoriteId = null;
    favoriteHasStartedPlaying = false;
    playingCachedId = id;
    errorMessage = null;
    state = MusicPlaybackState.playing;
    segmentId = id;
    positionMs = startPositionMs;
    lastObservedPosMs = startPositionMs;
    if (cachedDurationMs > 0) {
      durationMs = cachedDurationMs;
      seekableMs = cachedDurationMs;
    }
  }

  void beginFavorite(String id) {
    playingFavoriteId = id;
    playingCachedId = null;
    favoriteHasStartedPlaying = false;
    errorMessage = null;
    state = MusicPlaybackState.playing;
    positionMs = 0;
    lastObservedPosMs = 0;
    segmentId = id;
  }

  void resetIdleTuneMetrics() {
    segmentId = '';
    positionMs = 0;
    lastObservedPosMs = 0;
    durationMs = 0;
    seekableMs = 0;
    waveformPeaks = const [];
  }

  void resetToIdle({required bool clearError}) {
    clearActiveTrackOverrides();
    segmentId = '';
    seekableMs = 0;
    waveformPeaks = const [];
    state = MusicPlaybackState.idle;
    stage = MusicGenStage.none;
    stageCurrent = 0;
    stageTotal = 0;
    positionMs = 0;
    lastObservedPosMs = 0;
    amplitude = 0.0;
    if (clearError) errorMessage = null;
  }

  void pauseNow() {
    state = MusicPlaybackState.paused;
    amplitude = 0.0;
  }

  void applyTrackOpenFailure({required String code, required bool isCached}) {
    if (isCached) {
      playingCachedId = null;
    } else {
      playingFavoriteId = null;
      favoriteHasStartedPlaying = false;
    }
    state = code == 'SUPERSEDED'
        ? MusicPlaybackState.idle
        : MusicPlaybackState.error;
    if (code != 'SUPERSEDED') errorMessage = code;
  }

  void applyBufferingPausedProgress(MusicPlaybackEvent event) {
    thermalLevel = event.thermalLevel;
    if ((event.segmentId.isEmpty || event.segmentId == segmentId) &&
        event.state == MusicPlaybackState.generating &&
        event.stage != MusicGenStage.none) {
      stage = event.stage;
      stageCurrent = event.stageCurrent;
      stageTotal = event.stageTotal;
    }
    state = MusicPlaybackState.paused;
  }

  /// Applies telemetry fields from a native [MusicPlaybackEvent] and updates
  /// favorite completion tracking.
  void applyEventTelemetry(MusicPlaybackEvent event) {
    final segChanged =
        event.segmentId.isNotEmpty && event.segmentId != segmentId;
    if (event.segmentId.isNotEmpty) segmentId = event.segmentId;
    final prevPos = lastObservedPosMs;
    positionMs = event.positionMs;
    if (event.durationMs > 0) durationMs = event.durationMs;
    if (event.state == MusicPlaybackState.playing &&
        event.positionMs > prevPos &&
        (event.positionMs - prevPos) < 5000) {
      listenedMs += event.positionMs - prevPos;
    }
    lastObservedPosMs = event.positionMs;

    state = event.state;
    stage = event.stage;
    stageCurrent = event.stageCurrent;
    stageTotal = event.stageTotal;
    amplitude = event.amplitude;
    thermalLevel = event.thermalLevel;
    errorMessage = event.error;
    if (segChanged || event.seekableMs > 0 || event.state == MusicPlaybackState.idle) {
      seekableMs = event.seekableMs;
    }
    if (event.waveformPeaks.isNotEmpty) waveformPeaks = event.waveformPeaks;

    if (playingFavoriteId != null && event.segmentId == playingFavoriteId) {
      if (event.state == MusicPlaybackState.playing) {
        favoriteHasStartedPlaying = true;
      } else if (event.state == MusicPlaybackState.idle &&
          favoriteHasStartedPlaying) {
        playingFavoriteId = null;
        favoriteHasStartedPlaying = false;
      }
    }
  }
}
