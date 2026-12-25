import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../../core/capabilities/model_capabilities.dart';
import '../../core/capabilities/terminal_workspace.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';
import 'home_playback_controller.dart';
import 'player_controls.dart';
import 'reading_language_policy.dart';
import 'reading_window.dart';
import 'vertical_glass_vernier.dart';

/// TTS reading adapter implementing the 4-slot [TerminalWorkspace] contract.
class TtsReadingWorkspace extends TerminalWorkspace {
  const TtsReadingWorkspace({
    required this.controller,
    required this.capabilities,
    required this.requestId,
    required this.isMounted,
    required this.onOpenVoiceSheet,
    required this.onCreateRole,
    required this.onOpenExcerptSheet,
    this.onOpenReadingLanguageSheet,
    required this.onOpenSettings,
    required this.onEnableReading,
    required this.onSwitchVoiceByDelta,
    required this.onOpenModelInfoSheet,
    required this.onJumpToLine,
  });

  final HomePlaybackController controller;
  final ModelCapabilities capabilities;
  final int requestId;
  final bool Function() isMounted;
  final VoidCallback onOpenVoiceSheet;
  final VoidCallback onCreateRole;
  final VoidCallback onOpenExcerptSheet;
  final VoidCallback? onOpenReadingLanguageSheet;
  final VoidCallback onOpenSettings;
  final VoidCallback onEnableReading;
  final ValueChanged<int> onSwitchVoiceByDelta;
  final VoidCallback onOpenModelInfoSheet;
  final ValueChanged<int> onJumpToLine;

  @override
  ModelModality get modality => ModelModality.tts;

  @override
  MorandiPalette get targetPalette => controller.currentVoice.palette;

  @override
  MorandiPalette get fromPalette => controller.fromPalette;

  @override
  String get paletteEpoch => 'tts_${controller.paletteEpoch}';

  @override
  bool get showControls => !controller.voicesUnavailable;

  @override
  TerminalWorkspaceHeaderConfig headerConfig(BuildContext context) {
    return TerminalWorkspaceHeaderConfig(
      isMusic: false,
      playing: controller.phase == PreviewPhase.playing,
      amplitude: controller.amplitude,
      onSelect: capabilities.hasVoiceListAction ? onOpenVoiceSheet : null,
      onCreate: null,
    );
  }

  @override
  Widget buildCanvas(BuildContext context, MorandiPalette palette) {
    if (controller.voicesUnavailable) {
      return _buildVoiceLoadError(context, palette);
    }
    return _buildReader(context, palette);
  }

  @override
  Widget buildControls(
    BuildContext context,
    MorandiPalette palette,
    bool compact,
  ) {
    return PlayerControls(
      palette: palette,
      compact: compact,
      phase: controller.phase,
      capabilities: capabilities,
      roleMode: controller.catalog != null,
      showWaitHint: controller.showWaitHint,
      engineStatus: controller.engineStatus,
      prompt: controller.reading.prompt,
      hideMissingModelNotice: false,
      onEdit: onOpenExcerptSheet,
      onSettings: onOpenSettings,
      onEnable: onEnableReading,
      onSkip: onSwitchVoiceByDelta,
      onPlay: () {
        if (isMounted() && requestId == controller.requestId) {
          unawaited(controller.togglePlayPause());
        }
      },
      onVoices: onOpenVoiceSheet,
      onModelInfo: onOpenModelInfoSheet,
    );
  }

  Widget _buildVoiceLoadError(BuildContext context, MorandiPalette palette) {
    final strings = AppStrings.of(context);
    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(strings.voicesUnavailable, style: TextStyle(color: palette.ink)),
          TextButton(
            key: const Key('voice_error_settings_btn'),
            onPressed: onOpenSettings,
            child: Text(
              strings.voiceSettingsTitle,
              style: TextStyle(color: palette.ink),
            ),
          ),
          TextButton(
            key: const Key('retry_voice_load'),
            onPressed: controller.reloadVoices,
            child: Text(strings.retry, style: TextStyle(color: palette.accent)),
          ),
        ],
      ),
    );
  }

  Widget _buildUnlistedLanguageHint(
    BuildContext context,
    MorandiPalette palette,
    String languageCode,
  ) {
    final s = AppStrings.of(context);
    return Center(
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 28),
        child: Column(
          key: const Key('unlisted_language_custom_hint'),
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              s.unlistedLanguageCustomHint(
                readingLanguageEndonym(languageCode),
              ),
              textAlign: TextAlign.center,
              style: TextStyle(
                color: palette.inkSecondary,
                fontSize: 15,
                height: 1.48,
              ),
            ),
            const SizedBox(height: 12),
            TextButton(
              key: const Key('unlisted_language_custom_action'),
              onPressed: onOpenExcerptSheet,
              style: TextButton.styleFrom(
                foregroundColor: palette.accent,
                minimumSize: const Size(44, 44),
              ),
              child: Text(s.unlistedLanguageCustomAction),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildReader(BuildContext context, MorandiPalette palette) {
    final s = AppStrings.of(context);
    final activeLine = controller.activeLineIndex();
    final visualProgress =
        controller.scrubProgress ??
        controller.timeline.sliderAt(activeLine, controller.progress);
    final resolution = controller.readingLanguage;
    final showLangTrigger = capabilities.hasSupportedLanguages;
    final activeEndonym = readingLanguageEndonym(resolution.activeCode);
    final showFallback =
        showLangTrigger &&
        resolution.didFallback &&
        resolution.unsupportedLanguageCode != null;
    final hasPassageContent = controller.passage.hasContent;

    return GestureDetector(
      behavior: HitTestBehavior.translucent,
      onHorizontalDragEnd: !capabilities.supportsVoiceSwitching
          ? null
          : (details) {
              final v = details.primaryVelocity ?? 0;
              if (v.abs() > 260) {
                onSwitchVoiceByDelta(v < 0 ? 1 : -1);
              }
            },
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (showLangTrigger)
            Padding(
              key: const Key('reading_language_bar'),
              padding: const EdgeInsets.fromLTRB(20, 2, 20, 2),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  Semantics(
                    button: true,
                    label: s.readingLanguageTooltip,
                    child: Material(
                      color: Colors.transparent,
                      child: InkWell(
                        key: const Key('reading_language_trigger'),
                        borderRadius: BorderRadius.circular(10),
                        onTap: onOpenReadingLanguageSheet,
                        child: ConstrainedBox(
                          constraints: const BoxConstraints(minHeight: 44),
                          child: Padding(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 6,
                              vertical: 8,
                            ),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                PlayerIcon(
                                  PlayerSymbol.globe,
                                  size: 13,
                                  color: palette.iconMuted,
                                ),
                                const SizedBox(width: 6),
                                Flexible(
                                  child: Text(
                                    activeEndonym,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      color: palette.inkSecondary,
                                      fontSize: 12.5,
                                      fontWeight: FontWeight.w500,
                                      letterSpacing: 0.1,
                                    ),
                                  ),
                                ),
                                const SizedBox(width: 4),
                                Text(
                                  '▾',
                                  style: TextStyle(
                                    color: palette.iconMuted,
                                    fontSize: 11,
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                  if (showFallback)
                    Padding(
                      padding: const EdgeInsets.fromLTRB(6, 0, 0, 4),
                      child: Text(
                        s.readingLanguageFallbackNotice(
                          readingLanguageEndonym(
                            resolution.unsupportedLanguageCode!,
                          ),
                          activeEndonym,
                        ),
                        key: const Key('reading_language_fallback_notice'),
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          color: palette.iconMuted,
                          fontSize: 11.5,
                          height: 1.32,
                        ),
                      ),
                    ),
                ],
              ),
            ),
          Expanded(
            child: Stack(
              fit: StackFit.expand,
              children: [
                if (hasPassageContent)
                  ReadingWindow(
                    key: ObjectKey(controller.passage),
                    lines: controller.passage.lines,
                    activeLine: activeLine,
                    ink: palette.ink,
                    palette: palette,
                    readingLanguageCode: resolution.activeCode,
                    metaTitle: controller.passage.isCustom
                        ? null
                        : controller.passage.title,
                    onSelect: onJumpToLine,
                  )
                else
                  _buildUnlistedLanguageHint(
                    context,
                    palette,
                    resolution.activeCode,
                  ),
                if (hasPassageContent)
                  Positioned(
                    top: 12,
                    bottom: 28,
                    right: 2,
                    width: 48,
                    child: VerticalGlassVernier(
                      key: const Key('vertical_glass_vernier'),
                      palette: palette,
                      progress: visualProgress,
                      totalSeconds: controller.totalSeconds,
                      lineCount: controller.passage.lines.length,
                      onScrubUpdate: controller.updateScrub,
                      onScrubCancel: controller.cancelScrub,
                      onScrubEnd: controller.finishScrub,
                    ),
                  ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
