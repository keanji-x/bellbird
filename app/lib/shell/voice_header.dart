import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../core/l10n/app_strings.dart';
import '../core/platform/voice_models.dart';
import '../core/design/morandi_palettes.dart';
import '../core/design/braun_speaker_grille.dart';
import '../core/design/player_symbol.dart';

class VoiceHeader extends StatelessWidget {
  const VoiceHeader({
    super.key,
    required this.palette,
    required this.voice,
    required this.htpActive,
    required this.compact,
    required this.playing,
    required this.amplitude,
    required this.onSelect,
    required this.onSettings,
    this.onCreate,
    this.onShare,
    this.showLoadingBadge = false,
    this.loadingBadgeLabel,
    this.modelLabel,
    this.isMusic = false,
    this.modalitySymbol,
    this.onSwitchModel,
    this.titleOverride,
  });

  final MorandiPalette palette;
  final VoiceItem voice;
  final bool? htpActive;
  final bool compact;
  final bool playing;
  final double amplitude;
  final VoidCallback? onSelect;
  final VoidCallback? onSettings;
  final VoidCallback? onCreate;
  final VoidCallback? onShare;
  final bool showLoadingBadge;
  final String? loadingBadgeLabel;
  final String? modelLabel;
  final bool isMusic;
  final PlayerSymbol? modalitySymbol;
  final VoidCallback? onSwitchModel;
  final String? titleOverride;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final showSettings = onSettings != null;
    final showCreate = onCreate != null;
    final showShare = onShare != null;
    final showLoading = htpActive == null && showLoadingBadge;
    final hasModelLabel = modelLabel != null && modelLabel!.isNotEmpty;
    final showEyebrow = hasModelLabel || showLoading;
    const leftInset = 22.0;
    const rightInset = 10.0;
    const actionWidth = 48.0;
    final trailingWidth =
        rightInset +
        (showSettings ? actionWidth : 0.0) +
        (showCreate ? actionWidth : 0.0) +
        (showShare ? actionWidth : 0.0);
    final height = compact ? 114.0 : 140.0;
    final bottomInset = compact ? 14.0 : 20.0;
    final settingsTop = height - bottomInset - actionWidth;
    return SizedBox(
      height: height,
      child: Stack(
        fit: StackFit.expand,
        children: [
          if (!isMusic)
            RepaintBoundary(
              child: BraunTopSpeakerGrille(
                palette: palette,
                isPlaying: playing,
                amplitude: amplitude,
                controlBounds: showSettings || showCreate || showShare
                    ? Rect.fromLTRB(
                        rightInset + 12,
                        settingsTop,
                        trailingWidth,
                        settingsTop + actionWidth,
                      )
                    : null,
              ),
            ),
          Positioned(
            left: leftInset,
            right: rightInset,
            top: 8,
            bottom: bottomInset,
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                Expanded(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      if (showEyebrow)
                        _modelEyebrow(
                          s,
                          hasLabel: hasModelLabel,
                          showLoading: showLoading,
                        ),
                      _title(s),
                    ],
                  ),
                ),
                if (showCreate || showShare || showSettings)
                  const SizedBox(width: 6),
                if (showShare)
                  IconButton(
                    key: const Key('header_share_poster_btn'),
                    tooltip: s.radioSharePosterTooltip,
                    onPressed: onShare,
                    padding: EdgeInsets.zero,
                    constraints: const BoxConstraints.tightFor(
                      width: actionWidth,
                      height: actionWidth,
                    ),
                    icon: PlayerIcon(
                      PlayerSymbol.share,
                      size: 20,
                      color: palette.ink.withValues(alpha: 0.84),
                    ),
                  ),
                if (showCreate)
                  IconButton(
                    key: const Key('header_create_role_btn'),
                    tooltip: s.newRoleTitle,
                    onPressed: onCreate,
                    padding: EdgeInsets.zero,
                    constraints: const BoxConstraints.tightFor(
                      width: actionWidth,
                      height: actionWidth,
                    ),
                    icon: PlayerIcon(
                      PlayerSymbol.add,
                      size: 21,
                      color: palette.ink.withValues(alpha: 0.84),
                    ),
                  ),
                if (showSettings)
                  IconButton(
                    key: const Key('system_settings_btn'),
                    tooltip: s.systemSettingsTooltip,
                    onPressed: onSettings,
                    padding: EdgeInsets.zero,
                    constraints: const BoxConstraints.tightFor(
                      width: actionWidth,
                      height: actionWidth,
                    ),
                    icon: PlayerIcon(
                      PlayerSymbol.settings,
                      size: 22,
                      color: palette.ink.withValues(alpha: 0.84),
                    ),
                  ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _modelEyebrow(
    AppStrings s, {
    required bool hasLabel,
    required bool showLoading,
  }) {
    final semanticLabel = hasLabel ? modelLabel! : s.modelSelectTitle;
    return Semantics(
      button: onSwitchModel != null,
      label: semanticLabel,
      child: GestureDetector(
        key: onSwitchModel != null
            ? const Key('header_model_switcher_btn')
            : null,
        behavior: HitTestBehavior.opaque,
        onTap: onSwitchModel == null
            ? null
            : () {
                HapticFeedback.selectionClick();
                onSwitchModel!();
              },
        child: Padding(
          padding: const EdgeInsets.only(top: 6, bottom: 3, right: 6),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              PlayerIcon(
                modalitySymbol ??
                    (isMusic ? PlayerSymbol.music : PlayerSymbol.broadcast),
                key: Key(
                  (modalitySymbol ??
                              (isMusic
                                  ? PlayerSymbol.music
                                  : PlayerSymbol.broadcast)) ==
                          PlayerSymbol.music
                      ? 'header_modality_icon_music'
                      : modalitySymbol == PlayerSymbol.waveform
                      ? 'header_modality_icon_unknown'
                      : 'header_modality_icon_tts',
                ),
                size: 13,
                color: palette.inkSecondary.withValues(alpha: 0.90),
              ),
              if (hasLabel) ...[
                const SizedBox(width: 5),
                Flexible(
                  child: Text(
                    modelLabel!,
                    key: const Key('header_model_label'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      fontSize: 12,
                      fontWeight: FontWeight.w500,
                      letterSpacing: 0.1,
                      color: palette.inkSecondary.withValues(alpha: 0.95),
                    ),
                  ),
                ),
              ],
              Flexible(
                child: AnimatedSwitcher(
                  duration: const Duration(milliseconds: 200),
                  child: htpActive == null
                      ? (showLoading
                            ? Padding(
                                key: const ValueKey('backend_loading'),
                                padding: const EdgeInsets.only(left: 5),
                                child: DecoratedBox(
                                  key: const Key('header_loading_badge'),
                                  decoration: ShapeDecoration(
                                    color: palette.ink.withValues(alpha: 0.08),
                                    shape: StadiumBorder(
                                      side: BorderSide(
                                        color: palette.ink.withValues(
                                          alpha: 0.16,
                                        ),
                                        width: 0.8,
                                      ),
                                    ),
                                  ),
                                  child: Padding(
                                    padding: const EdgeInsets.symmetric(
                                      horizontal: 7,
                                      vertical: 1.5,
                                    ),
                                    child: Text(
                                      loadingBadgeLabel ?? s.engineLoadingBadge,
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: TextStyle(
                                        fontSize: 10,
                                        fontWeight: FontWeight.w500,
                                        letterSpacing: 0.2,
                                        color: palette.inkSecondary.withValues(
                                          alpha: 0.92,
                                        ),
                                      ),
                                    ),
                                  ),
                                ),
                              )
                            : const SizedBox.shrink(
                                key: ValueKey('backend_unknown'),
                              ))
                      : Padding(
                          key: ValueKey('backend_${htpActive!}'),
                          padding: const EdgeInsets.only(left: 4),
                          child: SizedBox(
                            key: const Key('header_backend_badge'),
                            child: Tooltip(
                              message: htpActive!
                                  ? s.npuActiveTooltip
                                  : s.cpuActiveTooltip,
                              triggerMode: TooltipTriggerMode.longPress,
                              child: Padding(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 2,
                                  vertical: 2,
                                ),
                                child: PlayerIcon(
                                  htpActive!
                                      ? PlayerSymbol.npu
                                      : PlayerSymbol.cpu,
                                  key: Key(
                                    htpActive!
                                        ? 'header_backend_npu_icon'
                                        : 'header_backend_cpu_icon',
                                  ),
                                  size: htpActive! ? 12 : 11.5,
                                  color: htpActive!
                                      ? palette.accent
                                      : palette.inkSecondary.withValues(
                                          alpha: 0.72,
                                        ),
                                ),
                              ),
                            ),
                          ),
                        ),
                ),
              ),
              if (onSwitchModel != null) ...[
                const SizedBox(width: 2),
                Icon(
                  Icons.chevron_right_rounded,
                  size: 14.5,
                  color: palette.inkSecondary.withValues(alpha: 0.72),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _title(AppStrings s) {
    if (titleOverride != null && titleOverride!.trim().isEmpty) {
      return const SizedBox.shrink();
    }
    final override = titleOverride?.trim();
    final hasOverride = override != null && override.isNotEmpty;
    final displayTitle = hasOverride ? override : s.voiceTitle(voice);
    return Semantics(
      button: onSelect != null,
      hint: onSelect == null
          ? null
          : isMusic
          ? s.radioChooseChannelHint
          : voice.style != null
          ? s.chooseRoleHint
          : s.chooseVoiceHint,
      child: GestureDetector(
        key: onSelect == null ? null : const Key('voice_title_picker_trigger'),
        behavior: HitTestBehavior.opaque,
        onTap: onSelect == null
            ? null
            : () {
                HapticFeedback.selectionClick();
                onSelect!();
              },
        child: ConstrainedBox(
          constraints: const BoxConstraints(minHeight: 48),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              Flexible(
                child: AnimatedSwitcher(
                  duration: const Duration(milliseconds: 240),
                  child: Text(
                    displayTitle,
                    key: ValueKey(
                      hasOverride
                          ? 'voice_title_override_$override'
                          : 'voice_title_${voice.voiceId}',
                    ),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      color: palette.ink,
                      fontSize: 22,
                      fontWeight: FontWeight.w500,
                      letterSpacing: -0.5,
                    ),
                  ),
                ),
              ),
              if (onSelect != null) ...[
                const SizedBox(width: 5),
                Icon(
                  Icons.keyboard_arrow_down_rounded,
                  size: 20,
                  color: palette.ink.withValues(alpha: 0.70),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
