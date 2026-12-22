import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../../core/capabilities/model_capabilities.dart';
import '../../core/capabilities/terminal_workspace.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';
import 'home_playback_controller.dart';
import 'player_controls.dart';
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
      onCreate: capabilities.canCreateRole && controller.catalog != null
          ? onCreateRole
          : null,
    );
  }

  @override
  Widget buildCanvas(BuildContext context, MorandiPalette palette) {
    if (controller.voicesUnavailable) {
      return _buildVoiceLoadError(context, palette);
    }
    return AnimatedOpacity(
      opacity: controller.loading && controller.showLoadingHint ? 0.45 : 1.0,
      duration: const Duration(milliseconds: 240),
      child: _buildReader(palette),
    );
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
      initProgress: controller.initProgress,
      showLoadingHint: controller.showLoadingHint,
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

  Widget _buildReader(MorandiPalette palette) {
    final activeLine = controller.activeLineIndex();
    final visualProgress =
        controller.scrubProgress ??
        controller.timeline.sliderAt(activeLine, controller.progress);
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
          ReadingWindow(
            key: ObjectKey(controller.passage),
            lines: controller.passage.lines,
            activeLine: activeLine,
            ink: palette.ink,
            onSelect: onJumpToLine,
          ),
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
