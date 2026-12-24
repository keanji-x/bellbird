import 'package:material_ui/material_ui.dart';

import 'morandi_palettes.dart';

/// Unified open etched linear scale (Element 7) shared by cold-start
/// calibration, benchmark gauges, FM frequency tuning, and BPM selection.
///
/// Renders `0.8px` hairline rails, etched tick divisions, an accent passed
/// rail segment, and a diamond-headed indicator needle inside a
/// [RepaintBoundary]. Strictly zero background animations.
class BraunLinearScale extends StatefulWidget {
  const BraunLinearScale({
    super.key,
    required this.palette,
    required this.value,
    this.divisions = 40,
    this.labels,
    this.activeLabelIndex,
    this.height = 40.0,
    this.onChanged,
    this.onChangeEnd,
    this.semanticLabel,
  }) : assert(labels == null || labels.length == 3);

  final MorandiPalette palette;
  final double value;
  final int divisions;
  final List<String>? labels;
  final int? activeLabelIndex;
  final double height;
  final ValueChanged<double>? onChanged;
  final ValueChanged<double>? onChangeEnd;
  final String? semanticLabel;

  @override
  State<BraunLinearScale> createState() => _BraunLinearScaleState();
}

class _BraunLinearScaleState extends State<BraunLinearScale> {
  static const double _sideInset = 4.0;
  double? _lastDragValue;
  int? _activePointer;
  bool _isDragging = false;
  bool _pointerCancelled = false;

  double _normalizeValue(double raw) {
    if (!raw.isFinite) return 0.0;
    return raw.clamp(0.0, 1.0);
  }

  double _positionToValue(double dx, double width) {
    final span = width - _sideInset * 2;
    if (span <= 0) return 0.0;
    return ((dx - _sideInset) / span).clamp(0.0, 1.0);
  }

  @override
  Widget build(BuildContext context) {
    final normalized = _normalizeValue(widget.value);
    final safeDivisions = widget.divisions < 2 ? 2 : widget.divisions;
    final interactive = widget.onChanged != null || widget.onChangeEnd != null;

    final baseTrack = SizedBox(
      height: widget.height,
      width: double.infinity,
      child: RepaintBoundary(
        child: CustomPaint(
          painter: _BraunLinearScalePainter(
            palette: widget.palette,
            value: normalized,
            divisions: safeDivisions,
            sideInset: _sideInset,
          ),
        ),
      ),
    );

    final Widget track = interactive
        ? LayoutBuilder(
            builder: (context, constraints) {
              final width = constraints.maxWidth.isFinite
                  ? constraints.maxWidth
                  : 0.0;
              return Listener(
                onPointerDown: (event) {
                  if (!_isDragging) {
                    _activePointer = event.pointer;
                    _pointerCancelled = false;
                  }
                },
                onPointerCancel: (event) {
                  if (event.pointer == _activePointer) {
                    _pointerCancelled = true;
                    _lastDragValue = null;
                  }
                },
                child: GestureDetector(
                  behavior: HitTestBehavior.opaque,
                  onTapUp: (details) {
                    final cancelled = _pointerCancelled;
                    _lastDragValue = null;
                    _isDragging = false;
                    _activePointer = null;
                    _pointerCancelled = false;
                    if (cancelled) return;
                    final next = _positionToValue(details.localPosition.dx, width);
                    widget.onChanged?.call(next);
                    widget.onChangeEnd?.call(next);
                  },
                  onHorizontalDragStart: (details) {
                    if (_pointerCancelled) return;
                    _isDragging = true;
                    final next = _positionToValue(details.localPosition.dx, width);
                    _lastDragValue = next;
                    widget.onChanged?.call(next);
                  },
                  onHorizontalDragUpdate: (details) {
                    if (_pointerCancelled) return;
                    final next = _positionToValue(details.localPosition.dx, width);
                    _lastDragValue = next;
                    widget.onChanged?.call(next);
                  },
                  onHorizontalDragEnd: (_) {
                    final cancelled = _pointerCancelled;
                    final finalValue = _lastDragValue ?? normalized;
                    _lastDragValue = null;
                    _isDragging = false;
                    _activePointer = null;
                    _pointerCancelled = false;
                    if (!cancelled) {
                      widget.onChangeEnd?.call(finalValue);
                    }
                  },
                  onHorizontalDragCancel: () {
                    _lastDragValue = null;
                    _isDragging = false;
                    _activePointer = null;
                    _pointerCancelled = false;
                  },
                  child: baseTrack,
                ),
              );
            },
          )
        : baseTrack;

    final column = Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        track,
        if (widget.labels != null) ...[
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
                      widget.labels![i],
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontSize: 10.5,
                        fontWeight: widget.activeLabelIndex == i
                            ? FontWeight.w600
                            : FontWeight.w400,
                        letterSpacing: 0.2,
                        color: widget.activeLabelIndex == i
                            ? widget.palette.ink.withValues(alpha: 0.92)
                            : widget.palette.iconMuted,
                      ),
                    ),
                  ),
                ),
            ],
          ),
        ],
      ],
    );

    if (widget.semanticLabel == null && !interactive) return column;
    return Semantics(
      label: widget.semanticLabel,
      slider: interactive,
      value: '${(normalized * 100).round()}%',
      child: column,
    );
  }
}

class _BraunLinearScalePainter extends CustomPainter {
  const _BraunLinearScalePainter({
    required this.palette,
    required this.value,
    required this.divisions,
    required this.sideInset,
  });

  final MorandiPalette palette;
  final double value;
  final int divisions;
  final double sideInset;

  @override
  void paint(Canvas canvas, Size size) {
    const top = 6.0;
    final bottom = size.height - 2.0;
    final railHeight = bottom - top;
    final left = sideInset;
    final span = size.width - left * 2;
    if (span <= 0 || railHeight <= 0) return;

    final needleX = left + span * value;
    final railAlpha = palette.isLight ? 0.28 : 0.24;
    final railPaint = Paint()
      ..color = palette.ink.withValues(alpha: railAlpha)
      ..strokeWidth = 0.8;
    canvas.drawLine(Offset(left, top), Offset(left + span, top), railPaint);
    canvas.drawLine(
      Offset(left, bottom),
      Offset(left + span, bottom),
      railPaint,
    );

    if (value > 0.0) {
      final passedPaint = Paint()
        ..color = palette.accent.withValues(alpha: palette.isLight ? 0.72 : 0.65)
        ..strokeWidth = 1.1;
      canvas.drawLine(Offset(left, bottom), Offset(needleX, bottom), passedPaint);
    }

    final yCenter = (top + bottom) * 0.5;
    final midStep = divisions % 8 == 0
        ? divisions ~/ 8
        : (divisions % 5 == 0 ? 5 : (divisions >= 4 ? divisions ~/ 4 : 1));
    final tickPaint = Paint()..strokeCap = StrokeCap.round;

    for (var i = 0; i <= divisions; i++) {
      final t = i / divisions;
      final x = left + span * t;
      final isMajor = i == 0 || i == divisions || i * 2 == divisions;
      final isMid = !isMajor && midStep > 0 && i % midStep == 0;
      final lit = t <= value + 0.0001;
      final h = isMajor ? railHeight : railHeight * (isMid ? 0.56 : 0.34);
      final alpha = lit
          ? (isMajor ? 0.86 : isMid ? 0.62 : 0.44)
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

    const needleTop = top - 3.0;
    final needleBottom = bottom + 2.0;
    canvas.drawLine(
      Offset(needleX, needleTop),
      Offset(needleX, needleBottom),
      Paint()
        ..color = palette.accent.withValues(alpha: 0.22)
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
  bool shouldRepaint(_BraunLinearScalePainter oldDelegate) =>
      oldDelegate.value != value ||
      oldDelegate.palette != palette ||
      oldDelegate.divisions != divisions ||
      oldDelegate.sideInset != sideInset;
}
