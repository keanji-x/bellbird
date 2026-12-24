import 'package:material_ui/material_ui.dart';

import 'braun_linear_scale.dart';
import 'morandi_palettes.dart';

/// Braun RT 20-inspired linear etched millimeter calibration scale used by
/// `TerminalBootWorkspace`. Thin compatibility wrapper delegating scale
/// rendering to the unified [BraunLinearScale] (Element 7).
class BraunCalibrationScale extends StatelessWidget {
  const BraunCalibrationScale({
    super.key,
    required this.palette,
    required this.targetProgress,
    required this.eyebrowLabel,
    required this.stageLabels,
    this.compact = false,
  }) : assert(stageLabels.length == 3);

  final MorandiPalette palette;
  final double targetProgress;
  final String eyebrowLabel;
  final List<String> stageLabels;
  final bool compact;

  int _activeAnchorIndex(double value) =>
      value >= 0.90 ? 2 : (value >= 0.45 ? 1 : 0);

  @override
  Widget build(BuildContext context) {
    final target = targetProgress.isFinite
        ? targetProgress.clamp(0.0, 1.0)
        : 0.0;
    final duration = MediaQuery.disableAnimationsOf(context)
        ? Duration.zero
        : const Duration(milliseconds: 420);
    final trackHeight = compact ? 36.0 : 40.0;

    return ConstrainedBox(
      constraints: const BoxConstraints(maxWidth: 320),
      child: TweenAnimationBuilder<double>(
        tween: Tween<double>(end: target),
        duration: duration,
        curve: Curves.easeOutCubic,
        builder: (context, rawProgress, _) {
          final progress = rawProgress.clamp(0.0, 1.0);
          return Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                '$eyebrowLabel · ${(progress * 100).round()}%',
                key: const Key('boot_calibration_readout'),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                textAlign: TextAlign.center,
                style: TextStyle(
                  fontSize: 11,
                  fontWeight: FontWeight.w500,
                  letterSpacing: 1.2,
                  color: palette.inkSecondary.withValues(alpha: 0.88),
                  fontFeatures: const [FontFeature.tabularFigures()],
                ),
              ),
              SizedBox(height: compact ? 10 : 14),
              BraunLinearScale(
                palette: palette,
                value: progress,
                divisions: 40,
                labels: stageLabels,
                activeLabelIndex: _activeAnchorIndex(progress),
                height: trackHeight,
              ),
            ],
          );
        },
      ),
    );
  }
}
