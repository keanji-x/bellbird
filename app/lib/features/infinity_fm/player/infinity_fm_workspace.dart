import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../../../core/capabilities/model_capabilities.dart';
import '../../../core/capabilities/terminal_workspace.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/l10n/app_strings.dart';
import '../studio/lyrics_notebook.dart';
import 'infinity_fm_canvas.dart';
import 'music_radio_controller.dart';
import 'music_radio_models.dart';

/// Infinity FM music radio adapter implementing the 4-slot [TerminalWorkspace] contract.
class InfinityFmWorkspace extends TerminalWorkspace {
  InfinityFmWorkspace({
    required this.controller,
    required this.onOpenTune,
    required this.onOpenLibrary,
    required this.onOpenBandDirectory,
    required this.onSaveFavorite,
    this.onSharePoster,
    this.previousFrequencyMhz,
    this.pinnedLyricTitle,
    this.pinnedTakeIndex,
    this.onUnpinLyric,
    this.isLyricLocked,
    this.onToggleLyricLock,
    this.thermalCooldownBlocked,
    this.onSwitchToCachedStation,
    this.controlsEnabled = true,
  }) : viewState = InfinityFmViewState.fromController(controller);

  final MusicRadioController controller;
  final InfinityFmViewState viewState;
  final VoidCallback onOpenTune;
  final VoidCallback onOpenLibrary;
  final VoidCallback onOpenBandDirectory;
  final VoidCallback onSaveFavorite;
  final VoidCallback? onSharePoster;
  final double? previousFrequencyMhz;
  final String? pinnedLyricTitle;
  final int? pinnedTakeIndex;
  final VoidCallback? onUnpinLyric;
  final bool? isLyricLocked;
  final ValueChanged<bool>? onToggleLyricLock;
  final bool? thermalCooldownBlocked;
  final VoidCallback? onSwitchToCachedStation;
  final bool controlsEnabled;

  @override
  ModelModality get modality => ModelModality.music;

  @override
  MorandiPalette get targetPalette => controller.palette;

  @override
  MorandiPalette get fromPalette => controller.fromPalette;

  @override
  String get paletteEpoch => 'music_${controller.paletteEpoch}';

  @override
  TerminalWorkspaceHeaderConfig headerConfig(BuildContext context) {
    final s = AppStrings.of(context);
    final station = viewState.station;
    return TerminalWorkspaceHeaderConfig(
      titleOverride: station.shortDisplayName(s),
      eyebrowSuffix: 'FM ${station.formattedFrequency}',
      isMusic: true,
      playing: controller.isPlaying,
      amplitude: viewState.amplitude,
      onSelect: controlsEnabled ? onOpenBandDirectory : null,
      onCreate: null,
      onShare: controlsEnabled ? onSharePoster : null,
      onFavorite: controlsEnabled ? onSaveFavorite : null,
      isFavorited: viewState.isFavorited,
      savingFavorite: viewState.savingFavorite,
    );
  }

  @override
  Widget buildCanvas(BuildContext context, MorandiPalette palette) {
    final resolvedPrevFreq =
        previousFrequencyMhz ??
        _resolveStationFrequency(controller, controller.previousStationId);
    final activeDraft = controller.activeTrackLyricDraft;
    final hasResume =
        viewState.state == MusicPlaybackState.idle &&
        viewState.resumeCandidate != null &&
        !viewState.waitingForLatePrebuffer;
    final fallbackRawLyrics = viewState.activeTrackLyrics != null
        ? viewState.activeTrackLyrics!.trim()
        : (hasResume
              ? viewState.resumeLyrics.trim()
              : viewState.tune.effectiveLyrics);
    final hasVocalLyrics = stripLyricStructureTags(fallbackRawLyrics).isNotEmpty;
    final resolvedTitle =
        pinnedLyricTitle != null
            ? stripOuterGuillemets(pinnedLyricTitle!)
            : _resolveActiveLyricTitle(controller, fallbackRawLyrics);
    final overrideTakeIndex = pinnedTakeIndex;
    final resolvedTakeIndex = resolvedTitle == null
        ? null
        : ((overrideTakeIndex != null && overrideTakeIndex > 0)
              ? overrideTakeIndex
              : _resolveActiveTakeIndex(controller));
    final resolvedIsLocked =
        isLyricLocked ??
        (controller.playbackMode == MusicPlaybackMode.lockedOneShot);
    final ValueChanged<bool>? resolvedOnToggleLock =
        onToggleLyricLock ??
        (onUnpinLyric != null
            ? (nextLocked) {
                if (!nextLocked) onUnpinLyric!();
              }
            : (activeDraft != null && hasVocalLyrics
                  ? (nextLocked) => unawaited(
                      controller.setCurrentLyricLockInPlace(nextLocked),
                    )
                  : null));
    final resolvedThermalBlocked =
        thermalCooldownBlocked ?? viewState.pausedWaitingCooldown;
    final resolvedOnSwitchToCached =
        onSwitchToCachedStation ??
        (resolvedThermalBlocked &&
                controller.thermalCooldownFallbackStationIds.isNotEmpty
            ? () => unawaited(controller.switchToCachedStationForCooldown())
            : null);
    return InfinityFmCanvas(
      palette: palette,
      viewState: viewState,
      onOpenTune: controlsEnabled ? onOpenTune : () {},
      onFavorite: controlsEnabled ? onSaveFavorite : () {},
      onSeekMs: controlsEnabled
          ? (ms) => unawaited(controller.seekToMs(ms))
          : null,
      onSelectStation: controlsEnabled
          ? (station) => unawaited(controller.selectStation(station.id))
          : null,
      onSkip: controlsEnabled
          ? () => unawaited(controller.handoffPrebufferedNext())
          : null,
      previousFrequencyMhz: resolvedPrevFreq,
      pinnedLyricTitle: resolvedTitle,
      pinnedTakeIndex: resolvedTakeIndex,
      isLyricLocked: resolvedIsLocked,
      onToggleLyricLock: controlsEnabled ? resolvedOnToggleLock : null,
      thermalCooldownBlocked: resolvedThermalBlocked,
      onSwitchToCachedStation: controlsEnabled
          ? resolvedOnSwitchToCached
          : null,
    );
  }

  static double? _resolveStationFrequency(
    MusicRadioController controller,
    String? stationId,
  ) {
    final id = stationId?.trim() ?? '';
    if (id.isEmpty) return null;
    for (final st in controller.stations) {
      if (st.id == id) return st.frequencyMhz;
    }
    return null;
  }

  static String? _firstVocalLine(String raw) {
    for (final line in raw.split('\n')) {
      final clean = line.trim();
      if (clean.isNotEmpty && !clean.startsWith('[')) return clean;
    }
    return null;
  }

  static String? _resolveActiveLyricTitle(
    MusicRadioController controller,
    String fallbackRawLyrics,
  ) {
    final frozen = controller.activeTrackFrozenTitle;
    if (frozen != null && frozen.trim().isNotEmpty) {
      final clean = stripOuterGuillemets(frozen);
      if (clean.isNotEmpty) return clean;
    }
    final draft = controller.activeTrackLyricDraft;
    if (draft != null) {
      final clean = stripOuterGuillemets(draft.title);
      if (clean.isNotEmpty) return clean;
      return _firstVocalLine(draft.rawLyrics);
    }
    if (fallbackRawLyrics.isNotEmpty) {
      return _firstVocalLine(fallbackRawLyrics);
    }
    return null;
  }

  static int? _resolveActiveTakeIndex(MusicRadioController controller) {
    final draft = controller.activeTrackLyricDraft;
    final activeTake = controller.activeTake;
    if (draft == null || activeTake == null) return null;
    if (activeTake.lyricId != draft.id ||
        activeTake.lyricRevision != draft.revision) {
      return null;
    }
    final takes = controller.takesForLyric(
      draft.id,
      revision: draft.revision,
    );
    if (takes.length <= 1) return null;
    return activeTake.takeIndex;
  }

  @override
  Widget buildControls(
    BuildContext context,
    MorandiPalette palette,
    bool compact,
  ) {
    return InfinityFmControls(
      palette: palette,
      compact: compact,
      viewState: viewState,
      enabled: controlsEnabled,
      onTune: onOpenTune,
      onPrev: () => unawaited(controller.skipPrevious()),
      onSkip: () => unawaited(controller.skipNext()),
      onPlayPause: () => unawaited(controller.togglePlayPause()),
      onLibrary: onOpenLibrary,
    );
  }
}
