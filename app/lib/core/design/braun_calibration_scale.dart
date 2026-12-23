import 'package:material_ui/material_ui.dart';

import 'morandi_palettes.dart';

/// Braun RT 20-inspired linear etched millimeter calibration scale used by
/// `TerminalBootWorkspace`. Renders 40 etched tick divisions between `0.8px`
/// hairline rails and a glowing accent cursor needle tracking [targetProgress].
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
    final target = targetProgress.clamp(0.0, 1.0);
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
          final activeIdx = _activeAnchorIndex(progress);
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
              SizedBox(
                height: trackHeight,
                width: double.infinity,
                child: CustomPaint(
                  painter: _CalibrationScalePainter(
                    palette: palette,
                    progress: progress,
                  ),
                ),
              ),
              const SizedBox(height: 6),
              Row(
                children: [
                  for (var i = 0; i < 3; i++)
                    Expanded(
                      child: Align(
                        alignment: i == 0
                            ? Alignment.centerLeft
                            : i == 1
                            ? Alignment.center
                            : Alignment.centerRight,
                        child: Text(
                          stageLabels[i],
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            fontSize: 10.5,
                            fontWeight: i == activeIdx
                                ? FontWeight.w600
                                : FontWeight.w400,
                            letterSpacing: 0.2,
                            color: i == activeIdx
                                ? palette.ink.withValues(alpha: 0.92)
                                : palette.inkSecondary.withValues(
                                    alpha: i < activeIdx ? 0.80 : 0.48,
                                  ),
                          ),
                        ),
                      ),
                    ),
                ],
              ),
            ],
          );
        },
      ),
    );
  }
}

class _CalibrationScalePainter extends CustomPainter {
  const _CalibrationScalePainter({
    required this.palette,
    required this.progress,
  });

  static const int _divisions = 40;

  final MorandiPalette palette;
  final double progress;

  @override
  void paint(Canvas canvas, Size size) {
    const top = 6.0;
    final bottom = size.height - 2.0;
    final railHeight = bottom - top;
    const left = 4.0;
    final span = size.width - left * 2;
    if (span <= 0 || railHeight <= 0) return;

    final railPaint = Paint()
      ..color = palette.ink.withValues(alpha: 0.24)
      ..strokeWidth = 0.8;
    canvas.drawLine(Offset(left, top), Offset(left + span, top), railPaint);
    canvas.drawLine(
      Offset(left, bottom),
      Offset(left + span, bottom),
      railPaint,
    );

    final yCenter = (top + bottom) * 0.5;
    final tickPaint = Paint()..strokeCap = StrokeCap.round;
    for (var i = 0; i <= _divisions; i++) {
      final t = i / _divisions;
      final x = left + span * t;
      final isMajor = i == 0 || i == 20 || i == _divisions;
      final isMid = !isMajor && i % 5 == 0;
      final lit = t <= progress + 0.0001;
      final h = isMajor
          ? railHeight
          : railHeight * (isMid ? 0.56 : 0.34);
      final alpha = lit
          ? (isMajor ? 0.85 : isMid ? 0.62 : 0.44)
          : (isMajor ? 0.52 : isMid ? 0.30 : 0.19);
      tickPaint
        ..color = palette.ink.withValues(alpha: alpha)
        ..strokeWidth = isMajor ? 1.1 : 0.8;
      canvas.drawLine(
        Offset(x, isMajor ? top : yCenter - h * 0.5),
        Offset(x, isMajor ? bottom : yCenter + h * 0.5),
        tickPaint,
      );
    }

    final needleX = left + span * progress;
    const needleTop = top - 3.0;
    final needleBottom = bottom + 2.0;
    canvas.drawLine(
      Offset(needleX, needleTop),
      Offset(needleX, needleBottom),
      Paint()
        ..color = palette.accent.withValues(alpha: 0.24)
        ..strokeWidth = 4.2
        ..strokeCap = StrokeCap.round,
    );
    canvas.drawLine(
      Offset(needleX, needleTop),
      Offset(needleX, needleBottom),
      Paint()
        ..color = palette.accent
        ..strokeWidth = 1.8
        ..strokeCap = StrokeCap.round,
    );
    const r = 3.2;
    canvas.drawPath(
      Path()
        ..moveTo(needleX, needleTop - r)
        ..lineTo(needleX + r, needleTop)
        ..lineTo(needleX, needleTop + r)
        ..lineTo(needleX - r, needleTop)
        ..close(),
      Paint()..color = palette.accent,
    );
  }

  @override
  bool shouldRepaint(_CalibrationScalePainter oldDelegate) =>
      oldDelegate.progress != progress || oldDelegate.palette != palette;
}
