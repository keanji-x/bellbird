import 'package:material_ui/material_ui.dart';

import '../core/capabilities/model_capabilities.dart';
import '../core/capabilities/terminal_workspace.dart';
import '../core/design/braun_calibration_scale.dart';
import '../core/design/morandi_palettes.dart';
import '../core/design/player_symbol.dart';
import '../core/l10n/app_strings.dart';
import '../core/platform/engine_bridge_api.dart';

/// Modality-neutral cold-boot calibration workspace implementing [TerminalWorkspace].
///
/// Quiet backdrop for 0–280 ms ([showLoadingHint] == false), then fades in the
/// symmetric modality icon, [BraunCalibrationScale], live stage caption, and
/// `Switch model ›` footer action. Never renders stale voice/channel titles.
class TerminalBootWorkspace extends TerminalWorkspace {
  const TerminalBootWorkspace({
    required this.knownModality,
    required this.modelLabel,
    required this.palette,
    required this.fromPalette,
    required this.paletteEpoch,
    required this.initProgress,
    required this.showLoadingHint,
    required this.onSwitchModel,
  });

  final ModelModality? knownModality;
  final String? modelLabel;
  final MorandiPalette palette;
  @override
  final MorandiPalette fromPalette;
  @override
  final String paletteEpoch;
  final EngineInitProgress? initProgress;
  final bool showLoadingHint;
  final VoidCallback onSwitchModel;

  static double progressForStage(EngineInitStage? stage) => switch (stage) {
    EngineInitStage.verifying => 0.34,
    EngineInitStage.compilingNpu => 0.62,
    EngineInitStage.loadingEngine => 0.64,
    EngineInitStage.ready => 1.0,
    EngineInitStage.missing ||
    EngineInitStage.failed ||
    EngineInitStage.deferred => 0.0,
    _ => 0.14,
  };

  static PlayerSymbol symbolForModality(ModelModality? modality) =>
      switch (modality) {
        ModelModality.tts => PlayerSymbol.broadcast,
        ModelModality.music => PlayerSymbol.music,
        null => PlayerSymbol.waveform,
      };

  static bool isTerminalStage(EngineInitStage? stage) =>
      stage == EngineInitStage.missing ||
      stage == EngineInitStage.failed ||
      stage == EngineInitStage.deferred;

  bool get _visible => showLoadingHint && !isTerminalStage(initProgress?.stage);

  @override
  ModelModality get modality => knownModality ?? ModelModality.tts;

  @override
  String get stageTransitionKey => 'boot';

  @override
  MorandiPalette get targetPalette => palette;

  @override
  bool get showControls => false;

  @override
  TerminalWorkspaceHeaderConfig headerConfig(BuildContext context) =>
      TerminalWorkspaceHeaderConfig(
        titleOverride: '',
        isMusic: knownModality == ModelModality.music,
        modalitySymbol: symbolForModality(knownModality),
        playing: false,
        amplitude: 0.0,
      );

  String _stageCaption(AppStrings s) {
    final modelName = initProgress?.modelName ?? '';
    return switch (initProgress?.stage) {
      EngineInitStage.verifying => s.engineStatusVerifying(modelName),
      EngineInitStage.loadingEngine => s.engineStatusLoadingEngine(modelName),
      EngineInitStage.compilingNpu => s.engineStatusCompilingNpu(modelName),
      EngineInitStage.ready => s.engineStatusReady,
      _ => s.engineStatusDiscovering,
    };
  }

  Widget _fade(BuildContext context, Widget child) => AnimatedOpacity(
    opacity: _visible ? 1.0 : 0.0,
    duration: MediaQuery.disableAnimationsOf(context)
        ? Duration.zero
        : const Duration(milliseconds: 220),
    curve: Curves.easeOutCubic,
    child: _visible ? child : const SizedBox.shrink(),
  );

  @override
  Widget buildCanvas(BuildContext context, MorandiPalette palette) {
    final s = AppStrings.of(context);
    final isCompiling = initProgress?.stage == EngineInitStage.compilingNpu;
    final iconKey = switch (knownModality) {
      ModelModality.tts => 'boot_modality_icon_tts',
      ModelModality.music => 'boot_modality_icon_music',
      null => 'boot_modality_icon_unknown',
    };
    return _fade(
      context,
      Semantics(
        key: const Key('engine_loading_stepper'),
        liveRegion: true,
        child: LayoutBuilder(
          builder: (context, constraints) {
            final compact = constraints.maxHeight < 420;
            return SingleChildScrollView(
              physics: const NeverScrollableScrollPhysics(),
              padding: const EdgeInsets.symmetric(horizontal: 28),
              child: ConstrainedBox(
                constraints: BoxConstraints(
                  minHeight: constraints.maxHeight,
                  minWidth: (constraints.maxWidth - 56).clamp(
                    0.0,
                    double.infinity,
                  ),
                ),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    PlayerIcon(
                      symbolForModality(knownModality),
                      key: Key(iconKey),
                      size: 36,
                      color: palette.ink.withValues(alpha: 0.88),
                    ),
                    SizedBox(height: compact ? 22 : 34),
                    BraunCalibrationScale(
                      key: const Key('boot_calibration_scale'),
                      palette: palette,
                      targetProgress: progressForStage(initProgress?.stage),
                      eyebrowLabel: s.engineCalibrationBadge,
                      stageLabels: [
                        '01 ${s.engineStepVerify}',
                        '02 ${s.engineStepLoad}',
                        '03 ${s.engineStepReady}',
                      ],
                      compact: compact,
                    ),
                    SizedBox(height: compact ? 16 : 22),
                    ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 320),
                      child: Text(
                        _stageCaption(s),
                        key: const Key('boot_stage_caption'),
                        maxLines: 2,
                        textAlign: TextAlign.center,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          fontSize: isCompiling ? 12.0 : 12.5,
                          height: 1.38,
                          letterSpacing: 0.2,
                          color: palette.inkSecondary.withValues(alpha: 0.90),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            );
          },
        ),
      ),
    );
  }

  @override
  Widget buildControls(
    BuildContext context,
    MorandiPalette palette,
    bool compact,
  ) => const SizedBox.shrink();

  @override
  Widget buildFooter(
    BuildContext context,
    MorandiPalette palette,
    bool compact,
    double maxHeight,
  ) {
    final bottomPadding = compact ? 18.0 : (maxHeight * 0.05).clamp(24.0, 44.0);
    return Padding(
      padding: EdgeInsets.fromLTRB(24, 0, 24, bottomPadding),
      child: SizedBox(
        height: 48,
        child: Center(
          child: _fade(
            context,
            TextButton(
              key: const Key('boot_switch_model_btn'),
              onPressed: onSwitchModel,
              style: TextButton.styleFrom(
                foregroundColor: palette.inkSecondary,
                minimumSize: const Size(48, 48),
                padding: const EdgeInsets.symmetric(horizontal: 14),
              ),
              child: FittedBox(
                fit: BoxFit.scaleDown,
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    DecoratedBox(
                      decoration: BoxDecoration(
                        border: Border(
                          bottom: BorderSide(
                            color: palette.ink.withValues(alpha: 0.24),
                            width: 0.8,
                          ),
                        ),
                      ),
                      child: Padding(
                        padding: const EdgeInsets.only(bottom: 2),
                        child: Text(
                          AppStrings.of(context).bootSwitchModelAction,
                          style: TextStyle(
                            fontSize: 13,
                            fontWeight: FontWeight.w400,
                            letterSpacing: 0.3,
                            color: palette.inkSecondary.withValues(alpha: 0.90),
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 2),
                    Icon(
                      Icons.chevron_right_rounded,
                      size: 16,
                      color: palette.inkSecondary.withValues(alpha: 0.72),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
