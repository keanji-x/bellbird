import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../../../core/capabilities/model_capabilities.dart';
import '../../../core/capabilities/terminal_workspace.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/l10n/app_strings.dart';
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
    this.onWriteSong,
    this.previousFrequencyMhz,
    this.isFirstTimeTuning = false,
    this.onSkipTuningPrompt,
    this.pinnedLyricTitle,
    this.pinnedTakeIndex,
    this.onUnpinLyric,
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
  final VoidCallback? onWriteSong;
  final double? previousFrequencyMhz;
  final bool isFirstTimeTuning;
  final VoidCallback? onSkipTuningPrompt;
  final String? pinnedLyricTitle;
  final int? pinnedTakeIndex;
  final VoidCallback? onUnpinLyric;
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
    final resolvedPinnedTitle =
        pinnedLyricTitle ?? _resolvePinnedLyricTitle(controller);
    final overrideTakeIndex = pinnedTakeIndex;
    final resolvedPinnedTakeIndex = resolvedPinnedTitle == null
        ? null
        : ((overrideTakeIndex != null && overrideTakeIndex > 0)
              ? overrideTakeIndex
              : _resolvePinnedTakeIndex(controller));
    final resolvedOnUnpin =
        onUnpinLyric ??
        (resolvedPinnedTitle != null
            ? () => unawaited(
                controller.unlockLyricToRadio(startImmediately: false),
              )
            : null);
    final resolvedOnSkipTuning = isFirstTimeTuning
        ? null
        : (onSkipTuningPrompt ??
              _resolveOnSkipTuningPrompt(
                controller,
                isFirstTimeTuning: false,
              ));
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
      onWriteSong: controlsEnabled ? onWriteSong : null,
      isFirstTimeTuning: isFirstTimeTuning,
      onSkipTuningPrompt: controlsEnabled ? resolvedOnSkipTuning : null,
      pinnedLyricTitle: resolvedPinnedTitle,
      pinnedTakeIndex: resolvedPinnedTakeIndex,
      onUnpinLyric: controlsEnabled ? resolvedOnUnpin : null,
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

  static String? _resolvePinnedLyricTitle(MusicRadioController controller) {
    if (controller.playbackMode != MusicPlaybackMode.lockedOneShot) {
      return null;
    }
    final pinned = controller.pinnedLyric;
    if (pinned == null) return null;
    final trimmedTitle = pinned.title.trim();
    if (trimmedTitle.isNotEmpty) return trimmedTitle;
    for (final line in pinned.rawLyrics.split('\n')) {
      final clean = line.trim();
      if (clean.isNotEmpty && !clean.startsWith('[')) return clean;
    }
    return null;
  }

  static int? _resolvePinnedTakeIndex(MusicRadioController controller) {
    if (controller.playbackMode != MusicPlaybackMode.lockedOneShot) {
      return null;
    }
    final pinned = controller.pinnedLyric;
    final activeTake = controller.activeTake;
    if (pinned == null || activeTake == null) return null;
    if (activeTake.lyricId != pinned.id ||
        activeTake.lyricRevision != pinned.revision) {
      return null;
    }
    final takes = controller.takesForLyric(
      pinned.id,
      revision: pinned.revision,
    );
    if (takes.length <= 1) return null;
    return activeTake.takeIndex;
  }

  static VoidCallback? _resolveOnSkipTuningPrompt(
    MusicRadioController controller, {
    required bool isFirstTimeTuning,
  }) {
    if (isFirstTimeTuning) return null;
    final prevId = controller.previousStationId?.trim() ?? '';
    if (prevId.isEmpty || prevId == controller.station.id) return null;
    final exists = controller.stations.any((st) => st.id == prevId);
    if (!exists) return null;
    return () => unawaited(controller.returnToPreviousStation());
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
