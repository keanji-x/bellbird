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
    this.onUnpinLyric,
    this.thermalCooldownBlocked = false,
    this.onSwitchToCachedStation,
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
  final VoidCallback? onUnpinLyric;
  final bool thermalCooldownBlocked;
  final VoidCallback? onSwitchToCachedStation;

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
      onSelect: onOpenBandDirectory,
      onCreate: null,
      onShare: onSharePoster,
      onFavorite: onSaveFavorite,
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
    final resolvedOnUnpin =
        onUnpinLyric ??
        (resolvedPinnedTitle != null
            ? () => unawaited(
                controller.unlockLyricToRadio(startImmediately: false),
              )
            : null);
    return InfinityFmCanvas(
      palette: palette,
      viewState: viewState,
      onOpenTune: onOpenTune,
      onFavorite: onSaveFavorite,
      onSeekMs: (ms) => unawaited(controller.seekToMs(ms)),
      onSelectStation: (station) =>
          unawaited(controller.selectStation(station.id)),
      onSkip: () => unawaited(controller.handoffPrebufferedNext()),
      previousFrequencyMhz: resolvedPrevFreq,
      onWriteSong: onWriteSong,
      isFirstTimeTuning: isFirstTimeTuning,
      onSkipTuningPrompt: onSkipTuningPrompt,
      pinnedLyricTitle: resolvedPinnedTitle,
      onUnpinLyric: resolvedOnUnpin,
      thermalCooldownBlocked: thermalCooldownBlocked,
      onSwitchToCachedStation: onSwitchToCachedStation,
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
      onTune: onOpenTune,
      onPrev: () => unawaited(controller.skipPrevious()),
      onSkip: () => unawaited(controller.skipNext()),
      onPlayPause: () => unawaited(controller.togglePlayPause()),
      onLibrary: onOpenLibrary,
    );
  }
}
