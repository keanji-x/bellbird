import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/braun_play_button.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';
import '../../core/l10n/app_strings.dart';
import 'infinity_fm_view_state.dart';
import 'music_radio_models.dart';

/// Strict 5-button Infinity FM bottom transport deck.
/// - All buttons use 1.5px Braun `PlayerIcon` symbols and `>= 48dp` tap targets.
/// - Center primary play/pause reuses naked 48px `TransportKey(primary: true)`
///   with zero outer circle, zero border, and zero filled background.
class InfinityFmControls extends StatelessWidget {
  const InfinityFmControls({
    super.key,
    required this.palette,
    required this.compact,
    required this.viewState,
    required this.onTune,
    required this.onSkip,
    required this.onPlayPause,
    required this.onFavorite,
    required this.onLibrary,
  });

  final MorandiPalette palette;
  final bool compact;
  final InfinityFmViewState viewState;
  final VoidCallback onTune;
  final VoidCallback onSkip;
  final VoidCallback onPlayPause;
  final VoidCallback onFavorite;
  final VoidCallback onLibrary;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final secondaryColor = palette.ink.withValues(alpha: 0.80);
    final state = viewState.state;
    final showPauseForLateWait =
        (state == MusicPlaybackState.idle &&
            viewState.waitingForLatePrebuffer) ||
        (state == MusicPlaybackState.generating &&
            viewState.isPromotedBuffering);
    final playIcon = switch (state) {
      MusicPlaybackState.playing => Icons.pause_rounded,
      MusicPlaybackState.generating => showPauseForLateWait
          ? Icons.pause_rounded
          : Icons.stop_rounded,
      _ => showPauseForLateWait
          ? Icons.pause_rounded
          : Icons.play_arrow_rounded,
    };
    final playLabel = switch (state) {
      MusicPlaybackState.playing => s.radioPauseTooltip,
      MusicPlaybackState.generating => showPauseForLateWait
          ? s.radioPauseTooltip
          : s.radioStopGeneratingTooltip,
      _ => showPauseForLateWait ? s.radioPauseTooltip : s.radioPlayTooltip,
    };

    return Padding(
      key: const Key('music_controls_slot'),
      padding: EdgeInsets.symmetric(
        horizontal: 14,
        vertical: compact ? 8 : 14,
      ),
      child: SizedBox(
        height: 64,
        child: Row(
          children: [
            Expanded(
              child: _SecondaryKey(
                key: const Key('music_tune_btn'),
                label: s.radioTuneTooltip,
                symbol: PlayerSymbol.sliders,
                color: secondaryColor,
                onTap: () {
                  HapticFeedback.selectionClick();
                  onTune();
                },
              ),
            ),
            Expanded(
              child: _SecondaryKey(
                key: const Key('music_skip_btn'),
                label: s.radioSkipTooltip,
                symbol: PlayerSymbol.skipNext,
                color: secondaryColor,
                onTap: () {
                  HapticFeedback.selectionClick();
                  onSkip();
                },
              ),
            ),
            Expanded(
              child: SizedBox(
                height: 64,
                child: TransportKey(
                  key: const Key('music_play_btn'),
                  label: playLabel,
                  icon: playIcon,
                  color: palette.ink,
                  primary: true,
                  busy: state == MusicPlaybackState.generating,
                  onTap: onPlayPause,
                ),
              ),
            ),
            Expanded(
              child: _SecondaryKey(
                key: const Key('music_favorite_btn'),
                label: s.radioFavoriteTooltip,
                symbol: viewState.isFavorited
                    ? PlayerSymbol.heartFilled
                    : PlayerSymbol.heart,
                color: viewState.isFavorited ? palette.accent : secondaryColor,
                onTap: viewState.savingFavorite
                    ? null
                    : () {
                        HapticFeedback.heavyImpact();
                        onFavorite();
                      },
              ),
            ),
            Expanded(
              child: _SecondaryKey(
                key: const Key('music_library_btn'),
                label: s.radioLibraryTooltip,
                symbol: PlayerSymbol.musicList,
                color: secondaryColor,
                onTap: () {
                  HapticFeedback.selectionClick();
                  onLibrary();
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _SecondaryKey extends StatelessWidget {
  const _SecondaryKey({
    super.key,
    required this.label,
    required this.symbol,
    required this.color,
    required this.onTap,
  });

  final String label;
  final PlayerSymbol symbol;
  final Color color;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      enabled: onTap != null,
      label: label,
      child: Tooltip(
        message: label,
        child: InkWell(
          onTap: onTap,
          borderRadius: BorderRadius.circular(14),
          child: ConstrainedBox(
            constraints: const BoxConstraints(minWidth: 48, minHeight: 56),
            child: Center(
              child: PlayerIcon(symbol, size: 22, color: color),
            ),
          ),
        ),
      ),
    );
  }
}
