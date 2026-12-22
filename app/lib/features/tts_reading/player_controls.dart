import 'package:material_ui/material_ui.dart';

import '../../core/l10n/app_strings.dart';
import '../../core/capabilities/model_capabilities.dart';
import '../../core/platform/voice_models.dart';
import 'reading_setup.dart';
import '../../core/platform/tts_platform_channel.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/braun_play_button.dart';
import '../../core/design/player_symbol.dart';

class PlayerControls extends StatelessWidget {
  const PlayerControls({
    super.key,
    required this.palette,
    required this.compact,
    required this.phase,
    required this.showWaitHint,
    this.capabilities = const ModelCapabilities(),
    this.singleVoice,
    required this.roleMode,
    required this.engineStatus,
    required this.prompt,
    required this.onEdit,
    this.onSettings,
    required this.onEnable,
    required this.onSkip,
    required this.onPlay,
    required this.onVoices,
    this.onModelInfo,
    this.hideMissingModelNotice = false,
    this.initProgress,
    this.showLoadingHint = false,
  });

  final MorandiPalette palette;
  final bool compact;
  final PreviewPhase phase;
  final bool showWaitHint;
  final ModelCapabilities capabilities;
  final bool? singleVoice;
  final bool roleMode;
  bool get _singleVoice => singleVoice ?? !capabilities.supportsVoiceSwitching;
  bool get _busy => phase == PreviewPhase.loading || phase.waiting;
  final EngineStatus engineStatus;
  final ReadingPrompt prompt;
  final VoidCallback onEdit;
  final VoidCallback? onSettings;
  final VoidCallback onEnable;
  final ValueChanged<int> onSkip;
  final VoidCallback onPlay;
  final VoidCallback onVoices;
  final VoidCallback? onModelInfo;
  final bool hideMissingModelNotice;
  final EngineInitProgress? initProgress;
  final bool showLoadingHint;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final showCardLayout =
        !engineStatus.ready && !_busy && hideMissingModelNotice;
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        if (!engineStatus.ready && !_busy && !hideMissingModelNotice)
          _modelNotice(s),
        SizedBox(
          height: showCardLayout ? (compact ? 6 : 12) : (compact ? 100 : 110),
          child: showCardLayout
              ? const SizedBox.shrink()
              : Center(
                  child: FractionallySizedBox(
                    widthFactor: 0.78,
                    // Never replace a setup tap target with a playback action.
                    child: Column(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        SizedBox(
                          height: 48,
                          child: Center(child: _previewStatus(s)),
                        ),
                        SizedBox(height: 48, child: _setupPrompt(s)),
                      ],
                    ),
                  ),
                ),
        ),
        _buildBottomControlDeck(palette, s),
      ],
    );
  }

  Widget _modelNotice(AppStrings s) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 26),
      child: Text(
        s.missingModelNotice(engineStatus.error),
        key: const Key('missing_model_notice_bar'),
        style: TextStyle(color: palette.ink, fontSize: 12.5),
        maxLines: 2,
        overflow: TextOverflow.ellipsis,
        textAlign: TextAlign.center,
      ),
    );
  }

  Widget _previewStatus(AppStrings s) {
    if (phase == PreviewPhase.queued) {
      return Semantics(
        liveRegion: true,
        child: FittedBox(
          fit: BoxFit.scaleDown,
          child: Text(
            s.queuedPlaybackHint,
            key: const Key('queued_playback_hint'),
            style: TextStyle(
              fontSize: 13,
              color: palette.inkSecondary,
              letterSpacing: 0.4,
            ),
          ),
        ),
      );
    }
    if (phase == PreviewPhase.loading) {
      if (!showLoadingHint) return const SizedBox.shrink();
      if (initProgress?.stage == EngineInitStage.missing ||
          initProgress?.stage == EngineInitStage.failed) {
        return const SizedBox.shrink();
      }
      return _engineLoadingStepper(s);
    }
    if (phase == PreviewPhase.generating) {
      if (!showWaitHint) return const SizedBox.shrink();
      return Semantics(
        liveRegion: true,
        child: FittedBox(
          fit: BoxFit.scaleDown,
          child: Text(
            s.preparingVoice,
            style: TextStyle(
              fontSize: 13,
              color: palette.inkSecondary,
              letterSpacing: 0.6,
            ),
          ),
        ),
      );
    }
    if (phase == PreviewPhase.failed) {
      return TextButton(
        key: const Key('preview_retry'),
        onPressed: onPlay,
        style: TextButton.styleFrom(foregroundColor: palette.ink),
        child: FittedBox(
          fit: BoxFit.scaleDown,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(s.playbackFailed, style: const TextStyle(fontSize: 13)),
              const SizedBox(width: 12),
              Icon(Icons.refresh_rounded, size: 17, color: palette.accent),
              const SizedBox(width: 2),
              Text(
                s.retry,
                style: TextStyle(color: palette.accent, fontSize: 13),
              ),
            ],
          ),
        ),
      );
    }
    return const SizedBox.shrink();
  }

  Widget _engineLoadingStepper(AppStrings s) {
    final stage = initProgress?.stage;
    final modelName = initProgress?.modelName ?? '';
    final isCompilingNpu = stage == EngineInitStage.compilingNpu;
    final (activeStep, caption) = switch (stage) {
      EngineInitStage.verifying => (0, s.engineStatusVerifying(modelName)),
      EngineInitStage.loadingEngine => (
        1,
        s.engineStatusLoadingEngine(modelName),
      ),
      EngineInitStage.compilingNpu => (
        1,
        s.engineStatusCompilingNpu(modelName),
      ),
      EngineInitStage.ready => (2, s.engineStatusReady),
      _ => (0, s.engineStatusDiscovering),
    };
    final steps = [
      s.engineStepVerify,
      s.engineStepLoad,
      s.engineStepReady,
    ];
    return Semantics(
      key: const Key('engine_loading_stepper'),
      liveRegion: true,
      child: LayoutBuilder(
        builder: (context, constraints) => FittedBox(
          fit: BoxFit.scaleDown,
          child: SizedBox(
            width: constraints.hasBoundedWidth ? constraints.maxWidth : null,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                FittedBox(
                  fit: BoxFit.scaleDown,
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      for (var i = 0; i < steps.length; i++) ...[
                        if (i > 0)
                          Container(
                            width: 14,
                            height: 1,
                            margin: const EdgeInsets.symmetric(horizontal: 5),
                            color: i <= activeStep
                                ? palette.accent.withValues(alpha: 0.72)
                                : palette.inkSecondary.withValues(alpha: 0.25),
                          ),
                        _stepperNode(
                          label: steps[i],
                          done: i < activeStep,
                          active: i == activeStep,
                        ),
                      ],
                    ],
                  ),
                ),
                const SizedBox(height: 4),
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 12),
                  child: Text(
                    caption,
                    maxLines: isCompilingNpu ? 2 : 1,
                    textAlign: TextAlign.center,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      fontSize: isCompilingNpu ? 11.5 : 12,
                      color: palette.inkSecondary,
                      letterSpacing: 0.25,
                      height: isCompilingNpu ? 1.25 : null,
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _stepperNode({
    required String label,
    required bool done,
    required bool active,
  }) {
    final color = done || active
        ? (active ? palette.accent : palette.ink.withValues(alpha: 0.78))
        : palette.inkSecondary.withValues(alpha: 0.45);
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: 6,
          height: 6,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: done || active ? color : Colors.transparent,
            border: Border.all(
              color: color,
              width: done || active ? 0 : 1,
            ),
          ),
        ),
        const SizedBox(width: 4),
        Text(
          label,
          style: TextStyle(
            fontSize: 11,
            fontWeight: active ? FontWeight.w600 : FontWeight.w400,
            color: active ? palette.ink.withValues(alpha: 0.92) : color,
          ),
        ),
      ],
    );
  }

  Widget _setupPrompt(AppStrings s) {
    if (!engineStatus.ready ||
        !capabilities.systemTtsEligible ||
        prompt == ReadingPrompt.hidden) {
      return const SizedBox.shrink();
    }
    if (prompt == ReadingPrompt.confirmed) {
      return Semantics(
        liveRegion: true,
        child: FittedBox(
          fit: BoxFit.scaleDown,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(Icons.check_rounded, size: 17, color: palette.accent),
              const SizedBox(width: 4),
              Text(
                s.systemTtsEnabledShort,
                semanticsLabel: s.systemTtsEnabledSemantics,
                style: TextStyle(
                  color: palette.ink,
                  fontSize: 14,
                  fontWeight: FontWeight.w500,
                ),
              ),
            ],
          ),
        ),
      );
    }
    final title = switch (prompt) {
      ReadingPrompt.resume => s.setupPromptResume,
      ReadingPrompt.unknown => s.setupPromptUnknown,
      _ => s.setupPromptEnable,
    };
    return Center(
      key: const Key('enable_system_tts_bar'),
      child: TextButton(
        key: const Key('open_tts_settings_btn'),
        onPressed: onEnable,
        style: TextButton.styleFrom(
          padding: const EdgeInsets.symmetric(horizontal: 4),
          foregroundColor: palette.ink,
          minimumSize: const Size(48, 48),
        ),
        child: DecoratedBox(
          decoration: ShapeDecoration(
            color: palette.accent.withValues(alpha: 0.16),
            shape: StadiumBorder(
              side: BorderSide(
                color: palette.accent.withValues(alpha: 0.38),
                width: 0.8,
              ),
            ),
          ),
          child: Padding(
            padding: const EdgeInsets.fromLTRB(17, 9, 10, 9),
            child: FittedBox(
              fit: BoxFit.scaleDown,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    title,
                    style: const TextStyle(
                      fontSize: 14,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                  const SizedBox(width: 4),
                  Icon(
                    Icons.chevron_right_rounded,
                    size: 17,
                    color: palette.accent,
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _editButton(Color color, AppStrings s) => IconButton(
    key: const Key('excerpt_editor_trigger'),
    tooltip: s.editAuditionTextTooltip,
    onPressed: onEdit,
    icon: PlayerIcon(PlayerSymbol.edit, color: color),
  );

  Widget _buildBottomControlDeck(MorandiPalette pal, AppStrings s) {
    final secondary = pal.ink.withValues(alpha: 0.8);
    final (label, icon) = switch (phase) {
      PreviewPhase.queued ||
      PreviewPhase.generating => (s.cancelPreviewLabel, Icons.stop_rounded),
      PreviewPhase.playing => (s.pausePreviewLabel, Icons.pause_rounded),
      PreviewPhase.failed => (s.retry, Icons.play_arrow_rounded),
      _ => (s.startPreviewLabel, Icons.play_arrow_rounded),
    };
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 12),
      child: SizedBox(
        height: 60,
        child: Row(
          children: [
            Expanded(child: _editButton(pal.inkSecondary, s)),
            if (!_singleVoice)
              Expanded(
                child: TransportKey(
                  key: const Key('prev_voice_btn'),
                  label: roleMode ? s.prevRoleLabel : s.prevVoiceLabel,
                  icon: Icons.skip_previous_rounded,
                  color: secondary,
                  onTap: () => onSkip(-1),
                ),
              ),
            Expanded(
              child: TransportKey(
                key: const Key('play_pause_btn'),
                label: label,
                icon: icon,
                busy: _busy,
                primary: true,
                color: pal.ink,
                onTap: onPlay,
              ),
            ),
            if (!_singleVoice)
              Expanded(
                child: TransportKey(
                  key: const Key('next_voice_btn'),
                  label: roleMode ? s.nextRoleLabel : s.nextVoiceLabel,
                  icon: Icons.skip_next_rounded,
                  color: secondary,
                  onTap: () => onSkip(1),
                ),
              ),
            Expanded(
              child: capabilities.hasVoiceListAction
                  ? IconButton(
                      key: const Key('voice_list_btn'),
                      tooltip: roleMode
                          ? s.switchRoleTooltip
                          : s.switchVoiceTooltip,
                      onPressed: onVoices,
                      icon: PlayerIcon(
                        PlayerSymbol.people,
                        color: pal.inkSecondary,
                      ),
                    )
                  : IconButton(
                      key: const Key('model_info_btn'),
                      tooltip: s.modelInfoTooltip,
                      onPressed: onModelInfo,
                      icon: Icon(
                        Icons.layers_outlined,
                        size: 23,
                        color: pal.inkSecondary,
                      ),
                    ),
            ),
          ],
        ),
      ),
    );
  }
}
