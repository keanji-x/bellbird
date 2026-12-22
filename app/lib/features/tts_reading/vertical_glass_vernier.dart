import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/morandi_palettes.dart';

/// Scrub through the passage independently of the scrolling text.
class VerticalGlassVernier extends StatefulWidget {
  const VerticalGlassVernier({
    super.key,
    required this.palette,
    required this.progress,
    required this.totalSeconds,
    required this.lineCount,
    required this.onScrubCancel,
    required this.onScrubUpdate,
    required this.onScrubEnd,
  });

  static const double trackInset = 36;
  static const double minHeight = 2 * trackInset + 40;
  final MorandiPalette palette;
  final double progress;
  final int totalSeconds;
  final int lineCount;
  final VoidCallback onScrubCancel;
  final ValueChanged<double> onScrubUpdate;
  final ValueChanged<double> onScrubEnd;

  @override
  State<VerticalGlassVernier> createState() => _VerticalGlassVernierState();
}

class _VerticalGlassVernierState extends State<VerticalGlassVernier> {
  static const _inset = VerticalGlassVernier.trackInset;
  int _lastHapticLine = -1;
  bool _dragging = false;
  double _lastProgress = 0;

  double _offsetToProgress(double dy, double totalHeight) {
    final trackHeight = (totalHeight - _inset - _inset).clamp(
      40.0,
      double.infinity,
    );
    return ((dy - _inset) / trackHeight).clamp(0.0, 1.0);
  }

  void _cancelDrag() {
    if (!_dragging) return;
    widget.onScrubCancel();
    setState(() => _dragging = false);
  }

  void _emitScrub(double dy, double height) {
    final p = _offsetToProgress(dy, height);
    final lineIdx = (p * (widget.lineCount - 1)).round();
    if (lineIdx != _lastHapticLine) {
      _lastHapticLine = lineIdx;
      HapticFeedback.selectionClick();
    }
    _lastProgress = p;
    widget.onScrubUpdate(p);
  }

  String _formatDuration(int totalSeconds) {
    final s = totalSeconds.clamp(1, 3599);
    final mins = (s ~/ 60).toString().padLeft(2, '0');
    final secs = (s % 60).toString().padLeft(2, '0');
    return '$mins:$secs';
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final h = constraints.maxHeight;
        if (h < VerticalGlassVernier.minHeight) {
          return const SizedBox(width: 48);
        }
        // An accepted drag can end on pointer cancellation. Don't restart audio.
        return Listener(
          onPointerCancel: (_) => _cancelDrag(),
          child: GestureDetector(
            behavior: HitTestBehavior.opaque,
            onTapUp: (details) {
              final p = _offsetToProgress(details.localPosition.dy, h);
              HapticFeedback.selectionClick();
              widget.onScrubEnd(p);
            },
            onVerticalDragStart: (details) {
              _lastHapticLine = -1;
              setState(() => _dragging = true);
              _emitScrub(details.localPosition.dy, h);
            },
            onVerticalDragUpdate: (details) {
              _emitScrub(details.localPosition.dy, h);
            },
            onVerticalDragEnd: (_) {
              if (!_dragging) return;
              setState(() => _dragging = false);
              widget.onScrubEnd(_lastProgress);
            },
            onVerticalDragCancel: _cancelDrag,
            child: SizedBox(
              width: 48,
              height: h,
              child: CustomPaint(
                painter: _ScalePainter(
                  palette: widget.palette,
                  progress: widget.progress.clamp(0.0, 1.0),
                  dragging: _dragging,
                  topLabel: '00:00',
                  bottomLabel: _formatDuration(widget.totalSeconds),
                  topInset: _inset,
                  bottomInset: _inset,
                  fontFamily: Theme.of(context)
                      .textTheme
                      .bodyMedium
                      ?.fontFamily,
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}

class _ScalePainter extends CustomPainter {
  _ScalePainter({
    required this.palette,
    required this.progress,
    required this.dragging,
    required this.topLabel,
    required this.bottomLabel,
    required this.topInset,
    required this.bottomInset,
    this.fontFamily,
  });

  final MorandiPalette palette;
  final double progress;
  final bool dragging;
  final String topLabel;
  final String bottomLabel;
  final double topInset;
  final double bottomInset;
  final String? fontFamily;

  @override
  void paint(Canvas canvas, Size size) {
    // 1. Slotless pure same-tone matte surface: ZERO glass capsule, ZERO recessed box.
    //    Clean 24-tick Braun silkscreen ruler printed directly onto the matte stoneware body.
    final double trackTop = topInset;
    final double trackBottom = size.height - bottomInset;
    final double trackHeight = trackBottom - trackTop;
    final double centerX = size.width / 2.0;

    const int tickCount = 24;
    final majorTickPaint = Paint()
      ..color = palette.ink.withValues(alpha: dragging ? 0.6 : 0.23)
      ..strokeWidth = 1.05
      ..strokeCap = StrokeCap.round;
    final minorTickPaint = Paint()
      ..color = palette.ink.withValues(alpha: dragging ? 0.35 : 0.11)
      ..strokeWidth = 0.8
      ..strokeCap = StrokeCap.round;

    for (int i = 0; i <= tickCount; i++) {
      final y = trackTop + (trackHeight * i / tickCount);
      final isMajor = i % 4 == 0;
      final halfLen = isMajor ? 5.5 : 2.0;
      canvas.drawLine(
        Offset(centerX - halfLen, y),
        Offset(centerX + halfLen, y),
        isMajor ? majorTickPaint : minorTickPaint,
      );
    }

    if (dragging) {
      _drawCenteredText(
        canvas,
        topLabel,
        Offset(centerX, 16.0),
        palette.ink.withValues(alpha: 0.78),
      );
      _drawCenteredText(
        canvas,
        bottomLabel,
        Offset(centerX, size.height - 16.0),
        palette.ink.withValues(alpha: 0.78),
      );
    }
    final y = trackTop + trackHeight * progress;
    final mark = Rect.fromCenter(
      center: Offset(centerX, y),
      width: dragging ? 24 : 16,
      height: dragging ? 4 : 2.5,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(mark, const Radius.circular(2)),
      Paint()..color = dragging ? palette.ink : palette.accent,
    );
  }

  void _drawCenteredText(
    Canvas canvas,
    String text,
    Offset center,
    Color color,
  ) {
    final tp = TextPainter(
      text: TextSpan(
        text: text,
        style: TextStyle(
          color: color,
          fontFamily: fontFamily,
          fontSize: 10,
          fontWeight: FontWeight.w600,
          letterSpacing: 0.2,
          fontFeatures: const [FontFeature.tabularFigures()],
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(
      canvas,
      Offset(center.dx - tp.width / 2, center.dy - tp.height / 2),
    );
  }

  @override
  bool shouldRepaint(covariant _ScalePainter oldDelegate) {
    return oldDelegate.palette != palette ||
        oldDelegate.progress != progress ||
        oldDelegate.dragging != dragging ||
        oldDelegate.bottomLabel != bottomLabel;
  }
}
