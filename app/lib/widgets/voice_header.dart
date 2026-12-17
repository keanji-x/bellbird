import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import '../models/voice_models.dart';
import '../theme/morandi_palettes.dart';
import 'braun_speaker_grille.dart';
import 'player_symbol.dart';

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
  });

  final MorandiPalette palette;
  final VoiceItem voice;
  final bool? htpActive;
  final bool compact;
  final bool playing;
  final double amplitude;
  final VoidCallback? onSelect;
  final VoidCallback onSettings;
  final VoidCallback? onCreate;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final showSettings = onSelect != null;
    final showCreate = onCreate != null;
    const leftInset = 22.0;
    const rightInset = 10.0;
    const actionWidth = 48.0;
    const backendWidth = 44.0;
    const backendGap = 4.0;
    final trailingWidth = rightInset +
        (showSettings ? actionWidth : 0.0) +
        (showCreate ? actionWidth : 0.0) +
        (htpActive != null
            ? backendWidth + (showSettings || showCreate ? backendGap : 0.0)
            : 0.0);
    final height = compact ? 106.0 : 134.0;
    final settingsTop = (height - 48) * 0.595;
    return SizedBox(
      height: height,
      child: Stack(
        fit: StackFit.expand,
        children: [
          RepaintBoundary(
            child: BraunTopSpeakerGrille(
              palette: palette,
              isPlaying: playing,
              amplitude: amplitude,
              controlBounds: showSettings || showCreate || htpActive != null
                  ? Rect.fromLTRB(
                      rightInset + 12,
                      settingsTop,
                      trailingWidth,
                      settingsTop + 48,
                    )
                  : null,
            ),
          ),
          Positioned(
            left: leftInset,
            right: rightInset,
            top: settingsTop,
            height: 48,
            child: Row(
              children: [
                Expanded(child: _title(s)),
                if (htpActive != null || showCreate || showSettings)
                  const SizedBox(width: 6),
                AnimatedSwitcher(
                  duration: const Duration(milliseconds: 200),
                  child: htpActive == null
                      ? const SizedBox.shrink(key: ValueKey('backend_unknown'))
                      : Padding(
                          key: ValueKey('backend_${htpActive!}'),
                          padding: EdgeInsets.only(
                            right: showCreate || showSettings ? backendGap : 0,
                          ),
                          child: SizedBox(
                            key: const Key('header_backend_badge'),
                            width: backendWidth,
                            height: 48,
                            child: Tooltip(
                              message: htpActive!
                                  ? s.npuActiveTooltip
                                  : s.cpuActiveTooltip,
                              triggerMode: TooltipTriggerMode.tap,
                              child: Align(
                                alignment: Alignment.centerRight,
                                child: FittedBox(
                                  fit: BoxFit.scaleDown,
                                  child: Row(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      PlayerIcon(
                                        htpActive!
                                            ? PlayerSymbol.npu
                                            : PlayerSymbol.cpu,
                                        size: 13.5,
                                        color:
                                            (htpActive!
                                                    ? palette.accent
                                                    : palette.inkSecondary)
                                                .withValues(alpha: 0.92),
                                      ),
                                      const SizedBox(width: 2.5),
                                      Text(
                                        htpActive! ? 'NPU' : 'CPU',
                                        style: TextStyle(
                                          fontSize: 11,
                                          fontWeight: FontWeight.w500,
                                          letterSpacing: 0.3,
                                          color:
                                              (htpActive!
                                                      ? palette.accent
                                                      : palette.inkSecondary)
                                                  .withValues(alpha: 0.92),
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                              ),
                            ),
                          ),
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
                      height: 48,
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
                      height: 48,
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

  Widget _title(AppStrings s) {
    final displayTitle = s.voiceTitle(voice);
    return Semantics(
      button: onSelect != null,
      hint: onSelect == null
          ? null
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
        child: SizedBox(
          height: 48,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Flexible(
                child: AnimatedSwitcher(
                  duration: const Duration(milliseconds: 240),
                  child: Text(
                    displayTitle,
                    key: ValueKey('voice_title_${voice.voiceId}'),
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
