import 'package:material_ui/material_ui.dart';

import 'morandi_palettes.dart';

/// Braun RT 20-inspired linear etched millimeter calibration scale used by
/// the cold-start boot stage (`TerminalBootWorkspace`).
///
/// Renders upper and lower `0.8px` hairline rails, 40 precision tick divisions
/// (major ticks at 0 / 20 / 40 aligned with the 3 stage anchors), and a glowing
/// accent cursor needle with a top diamond pointer that smoothly tracks
/// [targetProgress] (honoring `MediaQuery.disableAnimationsOf(context)`).
class BraunCalibrationScale extends StatefulWidget {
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

  @override
  State<BraunCalibrationScale> createState() => _BraunCalibrationScaleState();
}

class _BraunCalibrationScaleState extends State<BraunCalibrationScale>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;
  late CurvedAnimation _curve;
  double _from = 0.0;
  double _to = 0.0;

  double get _clampedTarget => widget.targetProgress.clamp(0.0, 1.0);

  @override
  void initState() {
    super.initState();
    _from = _clampedTarget;
    _to = _clampedTarget;
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 420),
      value: 1.0,
    );
    _curve = CurvedAnimation(parent: _controller, curve: Curves.easeOutCubic);
  }

  @override
  void didUpdateWidget(covariant BraunCalibrationScale oldWidget) {
    super.didUpdateWidget(oldWidget);
    final next = _clampedTarget;
    if ((next - _to).abs() < 0.0001) return;
    final current = _from + (_to - _from) * _curve.value;
    _from = current;
    _to = next;
    final disableAnimations = MediaQuery.disableAnimationsOf(context);
    if (disableAnimations) {
      _controller.value = 1.0;
    } else {
      _controller.forward(from: 0.0);
    }
  }

  @override
  void dispose() {
    _curve.dispose();
    _controller.dispose();
    super.dispose();
  }

  int _activeAnchorIndex(double value) {
    if (value >= 0.90) return 2;
    if (value >= 0.45) return 1;
    return 0;
  }

  @override
  Widget build(BuildContext context) {
    final pal = widget.palette;
    final trackHeight = widget.compact ? 28.0 : 32.0;
    return ConstrainedBox(
      constraints: const BoxConstraints(maxWidth: 320),
      child: AnimatedBuilder(
        animation: _curve,
        builder: (context, _) {
          final progress = (_from + (_to - _from) * _curve.value).clamp(
            0.0,
            1.0,
          );
          final percent = (progress * 100).round();
          final activeIdx = _activeAnchorIndex(progress);
          return Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                '${widget.eyebrowLabel} · $percent%',
                key: const Key('boot_calibration_readout'),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                textAlign: TextAlign.center,
                style: TextStyle(
                  fontSize: 11,
                  fontWeight: FontWeight.w500,
                  letterSpacing: 1.2,
                  color: pal.inkSecondary.withValues(alpha: 0.88),
                  fontFeatures: const [FontFeature.tabularFigures()],
                ),
              ),
              SizedBox(height: widget.compact ? 10 : 14),
              SizedBox(
                height: trackHeight + 8,
                width: double.infinity,
                child: CustomPaint(
                  painter: _CalibrationScalePainter(
                    palette: pal,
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
                          widget.stageLabels[i],
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            fontSize: 10.5,
                            fontWeight: i == activeIdx
                                ? FontWeight.w600
                                : FontWeight.w400,
                            letterSpacing: 0.2,
                            color: i == activeIdx
                                ? pal.ink.withValues(alpha: 0.92)
                                : i < activeIdx
                                ? pal.inkSecondary.withValues(alpha: 0.80)
                                : pal.inkSecondary.withValues(alpha: 0.48),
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
    final top = 6.0;
    final bottom = size.height - 2.0;
    final railHeight = bottom - top;
    final left = 4.0;
    final right = size.width - 4.0;
    final span = right - left;
    if (span <= 0 || railHeight <= 0) return;

    final railPaint = Paint()
      ..color = palette.ink.withValues(alpha: 0.24)
      ..strokeWidth = 0.8
      ..style = PaintingStyle.stroke;

    // Upper and lower glass hairline rails.
    canvas.drawLine(Offset(left, top), Offset(right, top), railPaint);
    canvas.drawLine(Offset(left, bottom), Offset(right, bottom), railPaint);

    // 40 etched millimeter divisions (41 ticks from 0..40).
    for (var i = 0; i <= _divisions; i++) {
      final t = i / _divisions;
      final x = left + span * t;
      final isMajor = i == 0 || i == 20 || i == _divisions;
      final isMid = !isMajor && i % 5 == 0;
      final lit = t <= progress + 0.0001;

      final tickHeight = isMajor
          ? railHeight
          : isMid
          ? railHeight * 0.56
          : railHeight * 0.34;
      final yCenter = (top + bottom) * 0.5;
      final y1 = isMajor ? top : yCenter - tickHeight * 0.5;
      final y2 = isMajor ? bottom : yCenter + tickHeight * 0.5;

      final alpha = lit
          ? (isMajor ? 0.85 : isMid ? 0.62 : 0.44)
          : (isMajor ? 0.52 : isMid ? 0.30 : 0.19);
      final tickPaint = Paint()
        ..color = palette.ink.withValues(alpha: alpha)
        ..strokeWidth = isMajor ? 1.1 : 0.8
        ..strokeCap = StrokeCap.round;
      canvas.drawLine(Offset(x, y1), Offset(x, y2), tickPaint);
    }

    // Glowing accent vertical cursor needle + top diamond pointer.
    final needleX = left + span * progress.clamp(0.0, 1.0);
    final needleTop = top - 3.0;
    final needleBottom = bottom + 2.0;

    final glowPaint = Paint()
      ..color = palette.accent.withValues(alpha: 0.24)
      ..strokeWidth = 4.2
      ..strokeCap = StrokeCap.round;
    canvas.drawLine(
      Offset(needleX, needleTop),
      Offset(needleX, needleBottom),
      glowPaint,
    );

    final needlePaint = Paint()
      ..color = palette.accent
      ..strokeWidth = 1.8
      ..strokeCap = StrokeCap.round;
    canvas.drawLine(
      Offset(needleX, needleTop),
      Offset(needleX, needleBottom),
      needlePaint,
    );

    const diamondR = 3.2;
    final diamond = Path()
      ..moveTo(needleX, needleTop - diamondR)
      ..lineTo(needleX + diamondR, needleTop)
      ..lineTo(needleX, needleTop + diamondR)
      ..lineTo(needleX - diamondR, needleTop)
      ..close();
    canvas.drawPath(
      diamond,
      Paint()
        ..color = palette.accent
        ..style = PaintingStyle.fill,
    );
  }

  @override
  bool shouldRepaint(_CalibrationScalePainter oldDelegate) =>
      oldDelegate.progress != progress || oldDelegate.palette != palette;
}
