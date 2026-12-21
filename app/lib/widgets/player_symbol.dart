import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

enum PlayerSymbol {
  edit,
  settings,
  people,
  add,
  waveform,
  cpu,
  npu,
  broadcast,
  music,
}

/// Secondary controls use a shared 24-unit grid and round stroke ends.
class PlayerIcon extends StatelessWidget {
  const PlayerIcon(
    this.symbol, {
    super.key,
    required this.color,
    this.size = 24,
  });
  final PlayerSymbol symbol;
  final Color color;
  final double size;

  @override
  Widget build(BuildContext context) => CustomPaint(
    size: Size.square(size),
    painter: _SymbolPainter(symbol, color),
  );
}

class _SymbolPainter extends CustomPainter {
  const _SymbolPainter(this.symbol, this.color);
  final PlayerSymbol symbol;
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.save();
    canvas.scale(size.width / 24);
    final stroke = Paint()
      ..color = color
      ..strokeWidth = 1.4
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;
    void line(double x1, double y1, double x2, double y2) =>
        canvas.drawLine(Offset(x1, y1), Offset(x2, y2), stroke);
    switch (symbol) {
      case PlayerSymbol.cpu:
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            const Rect.fromLTWH(4, 4, 16, 16),
            const Radius.circular(3.5),
          ),
          stroke,
        );
        for (final pin in [8.0, 12.0, 16.0]) {
          line(pin, 1.5, pin, 4);
          line(pin, 20, pin, 22.5);
          line(1.5, pin, 4, pin);
          line(20, pin, 22.5, pin);
        }
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            const Rect.fromLTWH(8, 8, 8, 8),
            const Radius.circular(1.5),
          ),
          Paint()..color = color,
        );
      case PlayerSymbol.npu:
        canvas.drawPath(
          Path()
            ..moveTo(14.3, 1.2)
            ..quadraticBezierTo(15.6, 0.4, 15.2, 2.2)
            ..lineTo(13.5, 9.5)
            ..lineTo(19.4, 9.5)
            ..quadraticBezierTo(20.8, 9.5, 19.9, 10.8)
            ..lineTo(9.7, 22.8)
            ..quadraticBezierTo(8.4, 23.6, 8.8, 21.8)
            ..lineTo(10.5, 14.5)
            ..lineTo(4.6, 14.5)
            ..quadraticBezierTo(3.2, 14.5, 4.1, 13.2)
            ..close(),
          Paint()..color = color,
        );
      case PlayerSymbol.edit:
        canvas.drawPath(
          Path()
            ..moveTo(12.5, 4.2)
            ..lineTo(7, 4.2)
            ..quadraticBezierTo(3.5, 4.2, 3.5, 7.7)
            ..lineTo(3.5, 17)
            ..quadraticBezierTo(3.5, 20.5, 7, 20.5)
            ..lineTo(16.3, 20.5)
            ..quadraticBezierTo(19.8, 20.5, 19.8, 17)
            ..lineTo(19.8, 11.5),
          stroke,
        );
        canvas.drawPath(
          Path()
            ..moveTo(9, 15)
            ..lineTo(9.6, 11.9)
            ..lineTo(18.1, 3.4)
            ..quadraticBezierTo(19.4, 2.1, 20.6, 3.4)
            ..quadraticBezierTo(21.9, 4.6, 20.6, 5.9)
            ..lineTo(12.1, 14.4)
            ..close(),
          stroke,
        );
      case PlayerSymbol.settings:
        canvas.translate(12, 12);
        canvas.drawCircle(Offset.zero, 3.1, stroke);
        // Six rounded teeth joined by shallow arcs.
        for (int i = 0; i < 6; i++) {
          canvas.drawPath(
            Path()
              ..moveTo(-4, -6.93)
              ..quadraticBezierTo(-2.5, -7.4, -2.2, -8.6)
              ..quadraticBezierTo(-2, -10, -0.9, -10)
              ..lineTo(0.9, -10)
              ..quadraticBezierTo(2, -10, 2.2, -8.6)
              ..quadraticBezierTo(2.5, -7.4, 4, -6.93),
            stroke,
          );
          canvas.rotate(math.pi / 3);
        }
      case PlayerSymbol.people:
        stroke.strokeWidth = 1.45;
        // Primary foreground person
        canvas.drawCircle(const Offset(8.8, 8.6), 3.1, stroke);
        canvas.drawPath(
          Path()
            ..moveTo(3.0, 19.6)
            ..cubicTo(3.6, 15.5, 5.9, 14.1, 8.8, 14.1)
            ..cubicTo(11.7, 14.1, 14.0, 15.5, 14.6, 19.6),
          stroke,
        );
        // Companion background person with ~1u head clearance
        canvas.drawCircle(const Offset(16.7, 9.4), 2.4, stroke);
        canvas.drawPath(
          Path()
            ..moveTo(15.6, 14.7)
            ..cubicTo(18.0, 14.7, 20.0, 16.0, 20.8, 19.4),
          stroke,
        );
      case PlayerSymbol.add:
        stroke.strokeWidth = 1.55;
        line(12, 5.2, 12, 18.8);
        line(5.2, 12, 18.8, 12);
      case PlayerSymbol.waveform:
        stroke.strokeWidth = 2.4;
        for (final (x, h) in [
          (4.0, 2.0),
          (8.0, 6.0),
          (12.0, 9.0),
          (16.0, 4.0),
          (20.0, 6.5),
        ]) {
          line(x, 12 - h, x, 12 + h);
        }
      case PlayerSymbol.broadcast:
        // Minimalist speaking person (matches PlayerSymbol.people DNA) + 2 waves.
        stroke.strokeWidth = 1.6;
        canvas.drawCircle(const Offset(8.6, 8.2), 3.1, stroke);
        canvas.drawPath(
          Path()
            ..moveTo(3.2, 19.2)
            ..cubicTo(3.8, 15.2, 6.0, 13.8, 8.6, 13.8)
            ..cubicTo(11.2, 13.8, 13.4, 15.2, 14.0, 19.2),
          stroke,
        );
        canvas.drawArc(
          Rect.fromCircle(center: const Offset(13.4, 8.8), radius: 3.4),
          -0.72,
          1.44,
          false,
          stroke,
        );
        canvas.drawArc(
          Rect.fromCircle(center: const Offset(13.4, 8.8), radius: 6.6),
          -0.78,
          1.56,
          false,
          stroke,
        );
      case PlayerSymbol.music:
        // Beamed double eighth note with tilted oval noteheads.
        for (final (cx, cy) in [(7.1, 17.6), (16.9, 15.6)]) {
          canvas.save();
          canvas.translate(cx, cy);
          canvas.rotate(-0.35);
          canvas.drawOval(
            const Rect.fromLTWH(-2.5, -1.8, 5.0, 3.6),
            stroke,
          );
          canvas.restore();
        }
        canvas.drawPath(
          Path()
            ..moveTo(9.53, 17.25)
            ..lineTo(9.53, 6.6)
            ..lineTo(19.33, 4.6)
            ..lineTo(19.33, 15.25),
          stroke,
        );
    }
    canvas.restore();
  }

  @override
  bool shouldRepaint(_SymbolPainter oldDelegate) =>
      oldDelegate.symbol != symbol || oldDelegate.color != color;
}
