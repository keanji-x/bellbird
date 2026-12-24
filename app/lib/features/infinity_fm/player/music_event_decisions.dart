/// Pure-Dart event continuation, prebuffer-cancel, remote-play, and crossfade
/// failure classification helpers extracted from `MusicRadioController`.
library;

import 'music_radio_models.dart';

enum RemotePlayRecovery { normal, resumingIntoWait, unhandledIdleRecovery }

RemotePlayRecovery classifyRemotePlay({
  required bool remoteHandled,
  required MusicPlaybackState state,
  required bool eventBufferedNext,
  required String eventPrebufferSegmentId,
  required bool explicitlyStopped,
  required bool isPlayingFavorite,
  required bool localPrebuffering,
  required bool localBufferedNext,
}) {
  final unhandledIdleRecovery =
      !remoteHandled &&
      state == MusicPlaybackState.idle &&
      !eventBufferedNext &&
      eventPrebufferSegmentId.isEmpty &&
      !explicitlyStopped &&
      !isPlayingFavorite;
  if (unhandledIdleRecovery) {
    return RemotePlayRecovery.unhandledIdleRecovery;
  }
  final resumingIntoWait =
      localPrebuffering &&
      !localBufferedNext &&
      !eventBufferedNext &&
      state != MusicPlaybackState.playing;
  return resumingIntoWait
      ? RemotePlayRecovery.resumingIntoWait
      : RemotePlayRecovery.normal;
}

enum PrebufferCancelAction {
  none,
  enterThermalRecovery,
  deferThermalWait,
  retryPrebuffer,
  restartSegment,
}

PrebufferCancelAction decidePrebufferCancelAction({
  required bool allowAutoPrebuffer,
  required bool waitingForLatePrebuffer,
  required String? reason,
  required bool matchesPending,
  required bool continuousRadioActive,
  required bool bufferingPaused,
  required bool isPlayingFavorite,
  required MusicPlaybackState state,
  required int retryCount,
  required int maxRetries,
  required String currentSegmentId,
}) {
  if (!allowAutoPrebuffer && waitingForLatePrebuffer) {
    return PrebufferCancelAction.enterThermalRecovery;
  }
  if (reason == 'error' &&
      matchesPending &&
      continuousRadioActive &&
      !bufferingPaused &&
      !isPlayingFavorite &&
      (state == MusicPlaybackState.idle || waitingForLatePrebuffer)) {
    if (!allowAutoPrebuffer) {
      return PrebufferCancelAction.deferThermalWait;
    }
    if (retryCount <= maxRetries && currentSegmentId.isNotEmpty) {
      return PrebufferCancelAction.retryPrebuffer;
    }
    return PrebufferCancelAction.restartSegment;
  }
  return PrebufferCancelAction.none;
}

enum PostApplyContinuationAction {
  ignore,
  notifyOnly,
  enterThermalRecovery,
  thermalRecoverCrossfade,
  thermalRecoverPrebuffer,
  thermalRecoverArmTimer,
  idleCrossfade,
  idleReplayHandoff,
  idleCriticalLocalFallback,
  idleWait,
  idleStartNew,
  lateWaitCrossfade,
  checkAutoPrebuffer,
}

PostApplyContinuationAction decidePostApplyContinuation({
  required bool isBenchmarkSegment,
  required bool allowAutoPrebuffer,
  required bool waitingForLatePrebuffer,
  required bool wasThermalWaiting,
  required bool continuousRadioActive,
  required bool isPlayingFavorite,
  required bool bufferedNext,
  bool hasStagedReplay = false,
  required bool prebuffering,
  required bool isContinuingForCurrent,
  required MusicPlaybackState state,
  required String currentSegmentId,
  required bool bufferingPaused,
}) {
  if (isBenchmarkSegment) {
    return PostApplyContinuationAction.notifyOnly;
  }
  if (!allowAutoPrebuffer && waitingForLatePrebuffer) {
    return PostApplyContinuationAction.enterThermalRecovery;
  }
  if (wasThermalWaiting &&
      allowAutoPrebuffer &&
      continuousRadioActive &&
      !isPlayingFavorite) {
    if (bufferedNext) {
      return PostApplyContinuationAction.thermalRecoverCrossfade;
    }
    if (!prebuffering && currentSegmentId.isNotEmpty) {
      return PostApplyContinuationAction.thermalRecoverPrebuffer;
    }
    return PostApplyContinuationAction.thermalRecoverArmTimer;
  }
  if (!isPlayingFavorite &&
      continuousRadioActive &&
      state == MusicPlaybackState.idle) {
    if (bufferedNext) {
      return isContinuingForCurrent
          ? PostApplyContinuationAction.ignore
          : PostApplyContinuationAction.idleCrossfade;
    }
    if (hasStagedReplay) {
      return PostApplyContinuationAction.idleReplayHandoff;
    }
    if (!allowAutoPrebuffer) {
      return PostApplyContinuationAction.idleCriticalLocalFallback;
    }
    if (isContinuingForCurrent) {
      return PostApplyContinuationAction.ignore;
    }
    return prebuffering
        ? PostApplyContinuationAction.idleWait
        : PostApplyContinuationAction.idleStartNew;
  }
  if (waitingForLatePrebuffer && bufferedNext && continuousRadioActive) {
    return isContinuingForCurrent
        ? PostApplyContinuationAction.ignore
        : PostApplyContinuationAction.lateWaitCrossfade;
  }
  if (allowAutoPrebuffer &&
      !isPlayingFavorite &&
      continuousRadioActive &&
      !bufferingPaused) {
    return PostApplyContinuationAction.checkAutoPrebuffer;
  }
  return PostApplyContinuationAction.notifyOnly;
}

enum CrossfadeFailureAction {
  clearPending,
  deferThermalWait,
  restartSegment,
}

CrossfadeFailureAction classifyCrossfadeFailure({
  required String code,
  required bool explicitlyStopped,
  required bool continuousRadioActive,
  required bool bufferingPaused,
  required MusicPlaybackState state,
  required bool waitingForLatePrebuffer,
  required bool allowAutoPrebuffer,
}) {
  if (code == 'STOPPED' || explicitlyStopped || !continuousRadioActive) {
    return CrossfadeFailureAction.clearPending;
  }
  if (code == 'PAUSED' ||
      bufferingPaused ||
      state == MusicPlaybackState.paused) {
    return CrossfadeFailureAction.clearPending;
  }
  if (code == 'ALREADY_PLAYING' ||
      code == 'ALREADY_TRANSITIONING' ||
      state == MusicPlaybackState.playing ||
      state == MusicPlaybackState.generating ||
      !waitingForLatePrebuffer) {
    return CrossfadeFailureAction.clearPending;
  }
  return allowAutoPrebuffer
      ? CrossfadeFailureAction.restartSegment
      : CrossfadeFailureAction.deferThermalWait;
}

enum PrebufferHydrationAction { restore, recordProgress, none }

PrebufferHydrationAction resolvePrebufferHydration({
  required bool segmentChanged,
  required bool isReattachSnapshot,
  required bool eventBufferedNext,
  required String incomingPrebufferSegmentId,
  required String? localPrebufferSegmentId,
  required bool matchesPendingHeartbeat,
}) {
  if (segmentChanged) return PrebufferHydrationAction.none;
  final shouldRestore = isReattachSnapshot
      ? (eventBufferedNext || incomingPrebufferSegmentId.isNotEmpty)
      : (localPrebufferSegmentId == null &&
          (incomingPrebufferSegmentId.isNotEmpty || eventBufferedNext));
  if (shouldRestore) return PrebufferHydrationAction.restore;
  if (!eventBufferedNext && matchesPendingHeartbeat) {
    return PrebufferHydrationAction.recordProgress;
  }
  return PrebufferHydrationAction.none;
}

enum RestoredSessionKind { cachedSingle, favorite, probe, continuous, none }

RestoredSessionKind classifyRestoredSession({
  required String activeSegmentId,
  required String resolvedPresetId,
  required bool matchesSavedFavorite,
  String activeTrackSource = '',
  bool? activeContinuousRadio,
}) {
  final isCachedSingle =
      activeTrackSource == 'cached' && activeContinuousRadio == false;
  if (isCachedSingle) {
    return RestoredSessionKind.cachedSingle;
  }
  final isFavorite =
      (activeTrackSource == 'favorite' && activeContinuousRadio == false) ||
      (activeContinuousRadio != true &&
          (resolvedPresetId == 'favorite' || matchesSavedFavorite));
  if (isFavorite) {
    return RestoredSessionKind.favorite;
  }
  if (activeSegmentId.startsWith('probe_')) {
    return RestoredSessionKind.probe;
  }
  return activeSegmentId.isNotEmpty
      ? RestoredSessionKind.continuous
      : RestoredSessionKind.none;
}
