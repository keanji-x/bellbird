import 'music_radio_controller.dart';
import 'music_radio_models.dart';

String _resolveTrackLyrics({
  required MusicRadioController controller,
  required String? lyricId,
  required bool? isVocal,
  required String presetId,
}) {
  final cleanLyricId = lyricId?.trim() ?? '';
  if (cleanLyricId.isNotEmpty) {
    for (final draft in controller.lyricsNotebook) {
      if (draft.id == cleanLyricId) {
        return draft.rawLyrics;
      }
    }
    return '';
  }
  if (isVocal == true) {
    final cleanPresetId = presetId.trim();
    for (final st in controller.stations) {
      if (st.id == cleanPresetId && st.defaultLyrics.trim().isNotEmpty) {
        return st.defaultLyrics;
      }
    }
  }
  return '';
}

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
    this.pausedWaitingCooldown = false,
    this.rollingContinuation = false,
    this.rollingAccumulatedMs = 0,
    this.rollingSegmentCount = 0,
    this.isFavorited = false,
    this.savingFavorite = false,
    this.segmentId = '',
    this.prebufferedSegmentId,
    this.resumeLyrics = '',
    this.activeTrackLyrics,
    this.isLockedOneShot = false,
    this.lockedTrackCompleted = false,
  });

  /// Builds a lightweight view snapshot from [controller].
  factory InfinityFmViewState.fromController(MusicRadioController controller) {
    String? activeTrackLyrics;
    String resumeLyrics = '';

    final playingFavId = controller.playingFavoriteId?.trim() ?? '';
    final playingCachedId = controller.playingCachedId?.trim() ?? '';
    final activeSource = controller.activeTrackSource;
    final activeSegId = controller.segmentId.trim();
    final frozenLyrics = controller.activeTrackLyrics?.trim();
    if (frozenLyrics != null && frozenLyrics.isNotEmpty) {
      activeTrackLyrics = controller.activeTrackLyrics!;
    } else if (playingFavId.isNotEmpty) {
      MusicFavorite? fav;
      for (final item in controller.favorites) {
        if (item.id == playingFavId) {
          fav = item;
          break;
        }
      }
      if (fav != null) {
        activeTrackLyrics = _resolveTrackLyrics(
          controller: controller,
          lyricId: fav.lyricId,
          isVocal: fav.isVocal,
          presetId: fav.presetId,
        );
      }
    } else if (playingCachedId.isNotEmpty) {
      MusicCachedTrack? cached;
      for (final item in controller.recentTracks) {
        if (item.id == playingCachedId) {
          cached = item;
          break;
        }
      }
      if (cached != null) {
        activeTrackLyrics = _resolveTrackLyrics(
          controller: controller,
          lyricId: cached.lyricId,
          isVocal: cached.isVocal,
          presetId: cached.presetId,
        );
      }
    } else if (controller.state == MusicPlaybackState.idle &&
        controller.resumeCandidate != null &&
        !controller.waitingForLatePrebuffer) {
      final rc = controller.resumeCandidate!;
      resumeLyrics = _resolveTrackLyrics(
        controller: controller,
        lyricId: rc.lyricId,
        isVocal: rc.isVocal,
        presetId: rc.presetId,
      );
      activeTrackLyrics = resumeLyrics;
    } else if (activeSource == 'favorite' && activeSegId.isNotEmpty) {
      MusicFavorite? fav;
      for (final item in controller.favorites) {
        if (item.id == activeSegId) {
          fav = item;
          break;
        }
      }
      if (fav != null) {
        activeTrackLyrics = _resolveTrackLyrics(
          controller: controller,
          lyricId: fav.lyricId,
          isVocal: fav.isVocal,
          presetId: fav.presetId,
        );
      }
    } else if (activeSource == 'cached' && activeSegId.isNotEmpty) {
      MusicCachedTrack? cached;
      for (final item in controller.recentTracks) {
        if (item.id == activeSegId) {
          cached = item;
          break;
        }
      }
      if (cached != null) {
        activeTrackLyrics = _resolveTrackLyrics(
          controller: controller,
          lyricId: cached.lyricId,
          isVocal: cached.isVocal,
          presetId: cached.presetId,
        );
      }
    }

    final activeTake = controller.activeTake;
    final takeFav = activeTake == null
        ? null
        : controller.favoriteStatusFor(activeTake.takeId);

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
      pausedWaitingCooldown: controller.pausedWaitingCooldown,
      rollingContinuation:
          controller.tune.rollingContinuation &&
          controller.playbackMode != MusicPlaybackMode.lockedOneShot,
      rollingAccumulatedMs: controller.rollingAccumulatedMs,
      rollingSegmentCount: controller.rollingSegmentCount,
      isFavorited:
          controller.isCurrentSegmentFavorited ||
          takeFav == TakeFavoriteStatus.saved,
      savingFavorite:
          controller.savingFavorite ||
          takeFav == TakeFavoriteStatus.saving ||
          takeFav == TakeFavoriteStatus.pendingEof,
      segmentId: controller.segmentId,
      prebufferedSegmentId: controller.prebufferedSegmentId,
      resumeLyrics: resumeLyrics,
      activeTrackLyrics: activeTrackLyrics,
      isLockedOneShot:
          controller.playbackMode == MusicPlaybackMode.lockedOneShot,
      lockedTrackCompleted: controller.lockedTrackCompleted,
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
  final bool pausedWaitingCooldown;
  final bool rollingContinuation;
  final int rollingAccumulatedMs;
  final int rollingSegmentCount;
  final bool isFavorited;
  final bool savingFavorite;
  final String segmentId;
  final String? prebufferedSegmentId;
  final String resumeLyrics;
  /// When non-null, overrides [tune.effectiveLyrics] for an active favorite,
  /// playing cached track, frozen take snapshot, or idle resume candidate
  /// (empty string means explicitly instrumental).
  final String? activeTrackLyrics;
  final bool isLockedOneShot;
  final bool lockedTrackCompleted;
}
