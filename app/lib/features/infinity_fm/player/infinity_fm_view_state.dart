import 'music_radio_controller.dart';
import 'music_radio_models.dart';

/// Immutable presentation snapshot consumed by Infinity FM canvas and controls.
class InfinityFmViewState {
  const InfinityFmViewState({
    required this.station,
    required this.tune,
    required this.state,
    this.stations = FmStation.defaultStations,
    this.stage = MusicGenStage.none,
    this.stageCurrent = 0,
    this.stageTotal = 0,
    this.waitingForLatePrebuffer = false,
    this.isPromotedBuffering = false,
    this.prebufferStage = MusicGenStage.none,
    this.prebufferStageCurrent = 0,
    this.prebufferStageTotal = 0,
    this.positionMs = 0,
    this.durationMs = 0,
    this.seekableMs = 0,
    this.waveformPeaks = const [],
    this.bufferedNext = false,
    this.bufferedMs = 0,
    this.stagedReplayReady = false,
    this.upNextSource,
    this.prebuffering = false,
    this.amplitude = 0.0,
    this.playingFavoriteId,
    this.playingCachedId,
    this.resumeCandidate,
    this.recentTrackCount = 0,
    this.savedBannerActive = false,
    this.saveFailedBanner = false,
    this.segmentsPlayed = 0,
    this.errorMessage,
    this.thermalLevel = 'normal',
    this.rollingContinuation = false,
    this.rollingAccumulatedMs = 0,
    this.rollingSegmentCount = 0,
    this.isFavorited = false,
    this.savingFavorite = false,
  });

  /// Builds a lightweight view snapshot from [controller].
  factory InfinityFmViewState.fromController(MusicRadioController controller) {
    return InfinityFmViewState(
      station: controller.station,
      stations: controller.stations,
      tune: controller.tune,
      state: controller.state,
      stage: controller.stage,
      stageCurrent: controller.stageCurrent,
      stageTotal: controller.stageTotal,
      waitingForLatePrebuffer: controller.waitingForLatePrebuffer,
      isPromotedBuffering: controller.isPromotedBuffering,
      prebufferStage: controller.prebufferStage,
      prebufferStageCurrent: controller.prebufferStageCurrent,
      prebufferStageTotal: controller.prebufferStageTotal,
      positionMs: controller.positionMs,
      durationMs: controller.durationMs,
      seekableMs: controller.seekableMs,
      waveformPeaks: controller.waveformPeaks,
      bufferedNext: controller.bufferedNext,
      bufferedMs: controller.bufferedMs,
      stagedReplayReady: controller.stagedReplayReady,
      upNextSource: controller.upNextSource,
      prebuffering: controller.prebuffering,
      amplitude: controller.amplitude,
      playingFavoriteId: controller.playingFavoriteId,
      playingCachedId: controller.playingCachedId,
      resumeCandidate: controller.resumeCandidate,
      recentTrackCount: controller.recentTracks.length,
      savedBannerActive: controller.savedBannerActive,
      saveFailedBanner: controller.saveFailedBanner,
      segmentsPlayed: controller.segmentsPlayed,
      errorMessage: controller.errorMessage,
      thermalLevel: controller.thermalLevel,
      rollingContinuation: controller.tune.rollingContinuation,
      rollingAccumulatedMs: controller.rollingAccumulatedMs,
      rollingSegmentCount: controller.rollingSegmentCount,
      isFavorited: controller.isCurrentSegmentFavorited,
      savingFavorite: controller.savingFavorite,
    );
  }

  final FmStation station;
  final List<FmStation> stations;
  final MusicTuneConfig tune;
  final MusicPlaybackState state;
  final MusicGenStage stage;
  final int stageCurrent;
  final int stageTotal;
  final bool waitingForLatePrebuffer;
  final bool isPromotedBuffering;
  final MusicGenStage prebufferStage;
  final int prebufferStageCurrent;
  final int prebufferStageTotal;
  final int positionMs;
  final int durationMs;
  final int seekableMs;
  final List<double> waveformPeaks;
  final bool bufferedNext;
  final int bufferedMs;
  final bool stagedReplayReady;
  final String? upNextSource;
  final bool prebuffering;
  final double amplitude;
  final String? playingFavoriteId;
  final String? playingCachedId;
  final MusicCachedTrack? resumeCandidate;
  final int recentTrackCount;
  final bool savedBannerActive;
  final bool saveFailedBanner;
  final int segmentsPlayed;
  final String? errorMessage;
  final String thermalLevel;
  final bool rollingContinuation;
  final int rollingAccumulatedMs;
  final int rollingSegmentCount;
  final bool isFavorited;
  final bool savingFavorite;
}
