import 'package:material_ui/material_ui.dart';

import '../core/capabilities/model_capabilities.dart';
import '../core/capabilities/terminal_workspace.dart';
import '../core/design/braun_linear_scale.dart';
import '../core/design/morandi_palettes.dart';
import '../core/design/player_symbol.dart';
import '../core/l10n/app_strings.dart';
import '../core/platform/engine_bridge_api.dart';

/// Modality-neutral cold-boot calibration workspace implementing [TerminalWorkspace].
///
/// Quiet backdrop for 0–280 ms ([showLoadingHint] == false), then reveals the
/// centered Rev 5 sculptural boot axis: modality icon, model short name,
/// tabular calibration readout, unified [BraunLinearScale] (`01 / 02 / 03`),
/// live stage caption, and un-underlined `Switch model ›` footer link.
/// Never renders stale voice/channel titles, header eyebrow badges, or play keys.
class TerminalBootWorkspace extends TerminalWorkspace {
  const TerminalBootWorkspace({
    required this.knownModality,
    required this.palette,
    required this.fromPalette,
    required this.paletteEpoch,
    required this.initProgress,
    required this.showLoadingHint,
    required this.onSwitchModel,
    this.showSwitchModelAction = true,
    this.modelShortName,
  });

  final ModelModality? knownModality;
  final MorandiPalette palette;
  @override
  final MorandiPalette fromPalette;
  @override
  final String paletteEpoch;
  final EngineInitProgress? initProgress;
  final bool showLoadingHint;
  final VoidCallback onSwitchModel;
  final bool showSwitchModelAction;
  final String? modelShortName;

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

  static int activeAnchorIndexForProgress(double value) =>
      value >= 0.90 ? 2 : (value >= 0.45 ? 1 : 0);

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
    final progress = progressForStage(initProgress?.stage).clamp(0.0, 1.0);
    final shortName = (modelShortName ?? initProgress?.modelName ?? '').trim();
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
                      size: compact ? 38 : 44,
                      color: palette.ink.withValues(alpha: 0.90),
                    ),
                    if (shortName.isNotEmpty) ...[
                      SizedBox(height: compact ? 12 : 16),
                      ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 320),
                        child: Text(
                          shortName,
                          key: const Key('boot_model_short_name'),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          textAlign: TextAlign.center,
                          style: TextStyle(
                            fontSize: compact ? 17 : 19,
                            fontWeight: FontWeight.w600,
                            letterSpacing: -0.2,
                            color: palette.ink,
                          ),
                        ),
                      ),
                    ],
                    SizedBox(height: compact ? 8 : 10),
                    TweenAnimationBuilder<double>(
                      tween: Tween<double>(end: progress),
                      duration: MediaQuery.disableAnimationsOf(context)
                          ? Duration.zero
                          : const Duration(milliseconds: 240),
                      curve: Curves.easeOutCubic,
                      builder: (context, animatedProgress, _) => Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          ConstrainedBox(
                            constraints: const BoxConstraints(maxWidth: 320),
                            child: Text(
                              '${s.engineCalibrationBadge} · ${(animatedProgress * 100).round()}%',
                              key: const Key('boot_calibration_readout'),
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              textAlign: TextAlign.center,
                              style: TextStyle(
                                fontSize: 12,
                                fontWeight: FontWeight.w500,
                                letterSpacing: 1.0,
                                color: palette.inkSecondary.withValues(
                                  alpha: 0.88,
                                ),
                                fontFeatures: const [
                                  FontFeature.tabularFigures(),
                                ],
                              ),
                            ),
                          ),
                          SizedBox(height: compact ? 16 : 22),
                          ConstrainedBox(
                            constraints: const BoxConstraints(maxWidth: 320),
                            child: BraunLinearScale(
                              key: const Key('boot_calibration_scale'),
                              palette: palette,
                              value: animatedProgress,
                              divisions: 40,
                              labels: [
                                '01 ${s.engineStepVerify}',
                                '02 ${s.engineStepLoad}',
                                '03 ${s.engineStepReady}',
                              ],
                              activeLabelIndex: activeAnchorIndexForProgress(
                                animatedProgress,
                              ),
                              height: compact ? 36.0 : 40.0,
                            ),
                          ),
                        ],
                      ),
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
        child: showSwitchModelAction
            ? Center(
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
                          Text(
                            AppStrings.of(context).bootSwitchModelAction,
                            style: TextStyle(
                              fontSize: 13,
                              fontWeight: FontWeight.w500,
                              letterSpacing: 0.25,
                              color: palette.inkSecondary.withValues(
                                alpha: 0.90,
                              ),
                              decoration: TextDecoration.none,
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
              )
            : const SizedBox.shrink(),
      ),
    );
  }
}
