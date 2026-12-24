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
    this.onFavorite,
    this.isFavorited = false,
    this.savingFavorite = false,
    this.showLoadingBadge = false,
    this.loadingBadgeLabel,
    this.modelLabel,
    this.eyebrowSuffix,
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
  final VoidCallback? onFavorite;
  final bool isFavorited;
  final bool savingFavorite;
  final bool showLoadingBadge;
  final String? loadingBadgeLabel;
  final String? modelLabel;
  final String? eyebrowSuffix;
  final bool isMusic;
  final PlayerSymbol? modalitySymbol;
  final VoidCallback? onSwitchModel;
  final String? titleOverride;

  String? get _semanticEyebrowLabel {
    final model = modelLabel?.trim() ?? '';
    final suffix = eyebrowSuffix?.trim() ?? '';
    if (model.isNotEmpty && suffix.isNotEmpty) return '$model · $suffix';
    if (model.isNotEmpty) return model;
    if (suffix.isNotEmpty) return suffix;
    return null;
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final showSettings = onSettings != null;
    final showCreate = onCreate != null;
    final showShare = onShare != null;
    final showFavorite = onFavorite != null;
    final showLoading = htpActive == null && showLoadingBadge;
    final cleanModel = modelLabel?.trim() ?? '';
    final cleanSuffix = eyebrowSuffix?.trim() ?? '';
    final hasEyebrowText = cleanModel.isNotEmpty || cleanSuffix.isNotEmpty;
    final showEyebrow = hasEyebrowText || showLoading;
    const leftInset = 18.0;
    const rightInset = 6.0;
    const actionWidth = 44.0;
    final trailingWidth =
        rightInset +
        (showFavorite ? actionWidth : 0.0) +
        (showShare ? actionWidth : 0.0) +
        (showCreate ? actionWidth : 0.0) +
        (showSettings ? actionWidth : 0.0);
    final hasAnyAction = showFavorite || showShare || showCreate || showSettings;
    final height = compact ? 108.0 : 128.0;
    final bottomInset = compact ? 12.0 : 16.0;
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
                controlBounds: hasAnyAction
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
            child: Column(
              mainAxisSize: MainAxisSize.min,
              mainAxisAlignment: MainAxisAlignment.end,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (showEyebrow)
                  Padding(
                    padding: EdgeInsets.only(
                      right: isMusic ? 0.0 : (trailingWidth - rightInset),
                    ),
                    child: Align(
                      alignment: Alignment.centerLeft,
                      child: _modelEyebrow(
                        s,
                        modelText: cleanModel,
                        suffixText: cleanSuffix,
                        showLoading: showLoading,
                      ),
                    ),
                  ),
                Row(
                  crossAxisAlignment: CrossAxisAlignment.center,
                  children: [
                    Expanded(child: _title(s)),
                    if (hasAnyAction) const SizedBox(width: 4),
                    if (showFavorite)
                      Semantics(
                        button: true,
                        enabled: !savingFavorite,
                        label: s.radioFavoriteTooltip,
                        child: IconButton(
                          key: const Key('music_favorite_btn'),
                          tooltip: s.radioFavoriteTooltip,
                          onPressed: savingFavorite
                              ? null
                              : () {
                                  HapticFeedback.heavyImpact();
                                  onFavorite!();
                                },
                          padding: EdgeInsets.zero,
                          constraints: const BoxConstraints.tightFor(
                            width: actionWidth,
                            height: actionWidth,
                          ),
                          icon: PlayerIcon(
                            isFavorited
                                ? PlayerSymbol.heartFilled
                                : PlayerSymbol.heart,
                            size: 20,
                            color: isFavorited
                                ? palette.accent
                                : palette.ink.withValues(alpha: 0.84),
                          ),
                        ),
                      ),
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
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _modelEyebrow(
    AppStrings s, {
    required String modelText,
    required String suffixText,
    required bool showLoading,
  }) {
    final semanticLabel = _semanticEyebrowLabel ?? s.modelSelectTitle;
    final symbol =
        modalitySymbol ??
        (isMusic ? PlayerSymbol.music : PlayerSymbol.broadcast);
    final eyebrowStyle = TextStyle(
      fontFamily: 'monospace',
      fontFeatures: const [FontFeature.tabularFigures()],
      fontSize: 11.5,
      fontWeight: FontWeight.w500,
      letterSpacing: 0.1,
      color: palette.inkSecondary.withValues(alpha: 0.95),
    );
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
          padding: const EdgeInsets.only(top: 6, bottom: 2, right: 2),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              PlayerIcon(
                symbol,
                key: Key(
                  symbol == PlayerSymbol.music
                      ? 'header_modality_icon_music'
                      : symbol == PlayerSymbol.waveform
                      ? 'header_modality_icon_unknown'
                      : 'header_modality_icon_tts',
                ),
                size: 12.5,
                color: palette.inkSecondary.withValues(alpha: 0.90),
              ),
              if (modelText.isNotEmpty) ...[
                const SizedBox(width: 4),
                Flexible(
                  child: Text(
                    modelText,
                    key: const Key('header_model_label'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: eyebrowStyle,
                  ),
                ),
              ],
              if (suffixText.isNotEmpty)
                Text(
                  modelText.isNotEmpty ? ' · $suffixText' : ' $suffixText',
                  key: const Key('header_eyebrow_suffix'),
                  maxLines: 1,
                  softWrap: false,
                  style: eyebrowStyle,
                ),
              if (htpActive == null && showLoading)
                Padding(
                  key: const ValueKey('backend_loading'),
                  padding: const EdgeInsets.only(left: 5),
                  child: DecoratedBox(
                    key: const Key('header_loading_badge'),
                    decoration: ShapeDecoration(
                      color: palette.ink.withValues(alpha: 0.08),
                      shape: StadiumBorder(
                        side: BorderSide(
                          color: palette.ink.withValues(alpha: 0.16),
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
                          color: palette.inkSecondary.withValues(alpha: 0.92),
                        ),
                      ),
                    ),
                  ),
                )
              else if (htpActive != null)
                Padding(
                  key: ValueKey('backend_${htpActive!}'),
                  padding: const EdgeInsets.only(left: 3),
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
                          htpActive! ? PlayerSymbol.npu : PlayerSymbol.cpu,
                          key: Key(
                            htpActive!
                                ? 'header_backend_npu_icon'
                                : 'header_backend_cpu_icon',
                          ),
                          size: htpActive! ? 12 : 11.5,
                          color: htpActive!
                              ? palette.accent
                              : palette.inkSecondary.withValues(alpha: 0.72),
                        ),
                      ),
                    ),
                  ),
                ),
              if (onSwitchModel != null) ...[
                const SizedBox(width: 1),
                Icon(
                  Icons.chevron_right_rounded,
                  size: 14,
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
    final titleKey = ValueKey(
      hasOverride
          ? 'voice_title_override_$override'
          : 'voice_title_${voice.voiceId}',
    );
    final baseStyle = TextStyle(
      color: palette.ink,
      fontSize: 22,
      fontWeight: FontWeight.w600,
      letterSpacing: -0.45,
      height: 1.15,
    );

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
          constraints: const BoxConstraints(minHeight: 44),
          child: LayoutBuilder(
            builder: (context, constraints) {
              final chevronSpace = onSelect != null ? 24.0 : 0.0;
              final availableTextWidth =
                  (constraints.maxWidth - chevronSpace).clamp(0.0, double.infinity);
              final scaler = MediaQuery.textScalerOf(context);
              // Step down gracefully to a 16sp floor so 320dp headers keep
              // English channel names untruncated; wrap cleanly to 2 lines if still tight.
              var chosenFontSize = 22.0;
              final painter = TextPainter(
                textDirection: Directionality.of(context),
                textScaler: scaler,
                maxLines: 1,
              );
              for (final candidate in const [22.0, 20.0, 18.0, 16.0]) {
                painter.text = TextSpan(
                  text: displayTitle,
                  style: baseStyle.copyWith(fontSize: candidate),
                );
                painter.layout(maxWidth: availableTextWidth);
                chosenFontSize = candidate;
                if (!painter.didExceedMaxLines) {
                  break;
                }
              }
              painter.dispose();

              return Row(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.center,
                children: [
                  Flexible(
                    child: FittedBox(
                      fit: BoxFit.scaleDown,
                      alignment: Alignment.centerLeft,
                      child: Text(
                        displayTitle,
                        key: titleKey,
                        maxLines: 1,
                        softWrap: false,
                        style: baseStyle.copyWith(fontSize: chosenFontSize),
                      ),
                    ),
                  ),
                  if (onSelect != null) ...[
                    const SizedBox(width: 4),
                    Icon(
                      Icons.keyboard_arrow_down_rounded,
                      size: 20,
                      color: palette.ink.withValues(alpha: 0.70),
                    ),
                  ],
                ],
              );
            },
          ),
        ),
      ),
    );
  }
}
