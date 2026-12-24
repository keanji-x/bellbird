import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../../../core/capabilities/model_capabilities.dart';
import '../../../core/capabilities/terminal_workspace.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/l10n/app_strings.dart';
import 'infinity_fm_canvas.dart';
import 'music_radio_controller.dart';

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
    return InfinityFmCanvas(
      palette: palette,
      viewState: viewState,
      onOpenTune: onOpenTune,
      onFavorite: onSaveFavorite,
      onSeekMs: (ms) => unawaited(controller.seekToMs(ms)),
      onSelectStation: (station) => unawaited(controller.selectPreset(station.id)),
      onSkip: () => unawaited(controller.handoffPrebufferedNext()),
      previousFrequencyMhz: previousFrequencyMhz,
      onWriteSong: onWriteSong,
      isFirstTimeTuning: isFirstTimeTuning,
      onSkipTuningPrompt: onSkipTuningPrompt,
      pinnedLyricTitle: pinnedLyricTitle,
      onUnpinLyric: onUnpinLyric,
      thermalCooldownBlocked: thermalCooldownBlocked,
      onSwitchToCachedStation: onSwitchToCachedStation,
    );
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
