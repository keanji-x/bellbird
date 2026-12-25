import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../../core/capabilities/model_capabilities.dart';
import '../../core/capabilities/terminal_workspace.dart';
import '../../core/design/morandi_palettes.dart';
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
    String languageCode, {
    required bool showLangTrigger,
    String? fallbackNotice,
  }) {
    final s = AppStrings.of(context);
    final endonym = readingLanguageEndonym(languageCode);
    return Center(
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 28),
        child: Column(
          key: const Key('unlisted_language_custom_hint'),
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              s.unlistedLanguageCustomHint(endonym),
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
            if (showLangTrigger) ...[
              const SizedBox(height: 4),
              Semantics(
                button: onOpenReadingLanguageSheet != null,
                label: s.readingLanguageTooltip,
                child: GestureDetector(
                  key: const Key('reading_language_trigger'),
                  behavior: HitTestBehavior.opaque,
                  onTap: onOpenReadingLanguageSheet,
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(
                      minWidth: 44,
                      minHeight: 44,
                    ),
                    child: Center(
                      widthFactor: 1.0,
                      child: DecoratedBox(
                        decoration: BoxDecoration(
                          border: Border(
                            bottom: BorderSide(
                              color: palette.inkSecondary.withValues(alpha: 0.45),
                              width: 0.9,
                            ),
                          ),
                        ),
                        child: Padding(
                          padding: const EdgeInsets.only(bottom: 1.5),
                          child: Text(
                            endonym,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: palette.inkSecondary,
                              fontSize: 12,
                              fontWeight: FontWeight.w500,
                              letterSpacing: 0.25,
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ],
            if (fallbackNotice != null && fallbackNotice.isNotEmpty) ...[
              const SizedBox(height: 4),
              Text(
                fallbackNotice,
                key: const Key('reading_language_fallback_notice'),
                textAlign: TextAlign.center,
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  color: palette.iconMuted,
                  fontSize: 11.5,
                  height: 1.35,
                ),
              ),
            ],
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
    final fallbackNotice = showFallback
        ? s.readingLanguageFallbackNotice(
            readingLanguageEndonym(resolution.unsupportedLanguageCode!),
            activeEndonym,
          )
        : null;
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
              metaTitle:
                  controller.passage.isCustom ||
                      (showLangTrigger &&
                          controller.passage.title.trim() == activeEndonym)
                  ? null
                  : controller.passage.title,
              metaActionLabel: showLangTrigger ? activeEndonym : null,
              onTapMetaAction: showLangTrigger
                  ? onOpenReadingLanguageSheet
                  : null,
              metaActionKey: showLangTrigger
                  ? const Key('reading_language_trigger')
                  : null,
              metaActionSemanticLabel: showLangTrigger
                  ? s.readingLanguageTooltip
                  : null,
              metaFootnote: fallbackNotice,
              metaFootnoteKey: fallbackNotice != null
                  ? const Key('reading_language_fallback_notice')
                  : null,
              onSelect: onJumpToLine,
            )
          else
            _buildUnlistedLanguageHint(
              context,
              palette,
              resolution.activeCode,
              showLangTrigger: showLangTrigger,
              fallbackNotice: fallbackNotice,
            ),
          if (hasPassageContent)
            Positioned(
              top: 46,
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
    );
  }
}
