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
  layers,
  gauge,
  battery,
  power,
  diagnostics,
  globe,
  back,
  trash,
  sliders,
  skipPrevious,
  skipNext,
  heart,
  heartFilled,
  musicList,
  share,
  importPoster,
  pin,
  lock,
  lockOpen,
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

    switch (symbol) {
      case PlayerSymbol.skipPrevious:
      case PlayerSymbol.skipNext:
      case PlayerSymbol.waveform:
      case PlayerSymbol.heart:
      case PlayerSymbol.heartFilled:
        _paintTransport(canvas, stroke);
      case PlayerSymbol.back:
      case PlayerSymbol.add:
      case PlayerSymbol.edit:
      case PlayerSymbol.trash:
      case PlayerSymbol.globe:
        _paintNavigation(canvas, stroke);
      case PlayerSymbol.people:
      case PlayerSymbol.broadcast:
      case PlayerSymbol.music:
      case PlayerSymbol.musicList:
        _paintModality(canvas, stroke);
      case PlayerSymbol.cpu:
      case PlayerSymbol.npu:
      case PlayerSymbol.settings:
      case PlayerSymbol.layers:
      case PlayerSymbol.gauge:
      case PlayerSymbol.battery:
      case PlayerSymbol.power:
      case PlayerSymbol.diagnostics:
      case PlayerSymbol.sliders:
        _paintControls(canvas, stroke);
      case PlayerSymbol.share:
      case PlayerSymbol.importPoster:
      case PlayerSymbol.pin:
      case PlayerSymbol.lock:
      case PlayerSymbol.lockOpen:
        _paintPosterShare(canvas, stroke);
    }
    canvas.restore();
  }

  void _line(Canvas canvas, Paint stroke, double x1, double y1, double x2, double y2) =>
      canvas.drawLine(Offset(x1, y1), Offset(x2, y2), stroke);

  void _paintTransport(Canvas canvas, Paint stroke) {
    switch (symbol) {
      case PlayerSymbol.waveform:
        stroke.strokeWidth = 2.4;
        for (final (x, h) in [
          (4.0, 2.0),
          (8.0, 6.0),
          (12.0, 9.0),
          (16.0, 4.0),
          (20.0, 6.5),
        ]) {
          _line(canvas, stroke, x, 12 - h, x, 12 + h);
        }
      case PlayerSymbol.skipPrevious:
        stroke.strokeWidth = 1.5;
        _line(canvas, stroke, 5.8, 6.0, 5.8, 18.0);
        canvas.drawPath(
          Path()
            ..moveTo(17.8, 6.0)
            ..quadraticBezierTo(17.8, 4.9, 16.8, 5.5)
            ..lineTo(8.7, 11.1)
            ..quadraticBezierTo(7.9, 12.0, 8.7, 12.9)
            ..lineTo(16.8, 18.5)
            ..quadraticBezierTo(17.8, 19.1, 17.8, 18.0)
            ..close(),
          stroke,
        );
      case PlayerSymbol.skipNext:
        stroke.strokeWidth = 1.5;
        canvas.drawPath(
          Path()
            ..moveTo(6.2, 6.0)
            ..quadraticBezierTo(6.2, 4.9, 7.2, 5.5)
            ..lineTo(15.3, 11.1)
            ..quadraticBezierTo(16.1, 12.0, 15.3, 12.9)
            ..lineTo(7.2, 18.5)
            ..quadraticBezierTo(6.2, 19.1, 6.2, 18.0)
            ..close(),
          stroke,
        );
        _line(canvas, stroke, 18.2, 6.0, 18.2, 18.0);
      case PlayerSymbol.heart:
        stroke.strokeWidth = 1.5;
        canvas.drawPath(_heartPath(), stroke);
      case PlayerSymbol.heartFilled:
        canvas.drawPath(
          _heartPath(),
          Paint()
            ..color = color
            ..style = PaintingStyle.fill,
        );
      default:
        break;
    }
  }

  Path _heartPath() => Path()
    ..moveTo(12.0, 19.5)
    ..cubicTo(6.0, 15.4, 3.6, 12.1, 3.6, 8.7)
    ..cubicTo(3.6, 6.0, 5.7, 4.2, 8.1, 4.2)
    ..cubicTo(9.8, 4.2, 11.2, 5.1, 12.0, 6.4)
    ..cubicTo(12.8, 5.1, 14.2, 4.2, 15.9, 4.2)
    ..cubicTo(18.3, 4.2, 20.4, 6.0, 20.4, 8.7)
    ..cubicTo(20.4, 12.1, 18.0, 15.4, 12.0, 19.5)
    ..close();

  void _paintNavigation(Canvas canvas, Paint stroke) {
    switch (symbol) {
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
      case PlayerSymbol.add:
        stroke.strokeWidth = 1.55;
        _line(canvas, stroke, 12, 5.2, 12, 18.8);
        _line(canvas, stroke, 5.2, 12, 18.8, 12);
      case PlayerSymbol.globe:
        stroke.strokeWidth = 1.5;
        canvas.drawCircle(const Offset(12, 12), 8.2, stroke);
        _line(canvas, stroke, 3.8, 12, 20.2, 12);
        canvas.drawOval(
          Rect.fromCenter(center: const Offset(12, 12), width: 7.4, height: 16.4),
          stroke,
        );
      case PlayerSymbol.back:
        stroke.strokeWidth = 1.5;
        canvas.drawPath(
          Path()
            ..moveTo(14.6, 5.2)
            ..lineTo(7.8, 12.0)
            ..lineTo(14.6, 18.8),
          stroke,
        );
      case PlayerSymbol.trash:
        stroke.strokeWidth = 1.5;
        _line(canvas, stroke, 4.4, 6.8, 19.6, 6.8);
        canvas.drawPath(
          Path()
            ..moveTo(9.1, 6.8)
            ..lineTo(9.5, 4.9)
            ..quadraticBezierTo(9.7, 4.3, 10.4, 4.3)
            ..lineTo(13.6, 4.3)
            ..quadraticBezierTo(14.3, 4.3, 14.5, 4.9)
            ..lineTo(14.9, 6.8),
          stroke,
        );
        canvas.drawPath(
          Path()
            ..moveTo(6.1, 6.8)
            ..lineTo(7.1, 17.8)
            ..quadraticBezierTo(7.25, 19.5, 9.0, 19.5)
            ..lineTo(15.0, 19.5)
            ..quadraticBezierTo(16.75, 19.5, 16.9, 17.8)
            ..lineTo(17.9, 6.8),
          stroke,
        );
        _line(canvas, stroke, 10.2, 10.5, 10.5, 16.1);
        _line(canvas, stroke, 13.8, 10.5, 13.5, 16.1);
      default:
        break;
    }
  }

  void _paintModality(Canvas canvas, Paint stroke) {
    switch (symbol) {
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
      case PlayerSymbol.musicList:
        stroke.strokeWidth = 1.5;
        // Single eighth note on the left
        canvas.save();
        canvas.translate(6.6, 16.5);
        canvas.rotate(-0.32);
        canvas.drawOval(const Rect.fromLTWH(-2.4, -1.7, 4.8, 3.4), stroke);
        canvas.restore();
        canvas.drawPath(
          Path()
            ..moveTo(8.9, 16.2)
            ..lineTo(8.9, 6.5)
            ..lineTo(12.2, 7.6),
          stroke,
        );
        // Three crisp list lines on the right
        _line(canvas, stroke, 13.8, 10.6, 20.4, 10.6);
        _line(canvas, stroke, 13.8, 14.6, 20.4, 14.6);
        _line(canvas, stroke, 13.8, 18.6, 20.4, 18.6);
      default:
        break;
    }
  }

  void _paintControls(Canvas canvas, Paint stroke) {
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
          _line(canvas, stroke, pin, 1.5, pin, 4);
          _line(canvas, stroke, pin, 20, pin, 22.5);
          _line(canvas, stroke, 1.5, pin, 4, pin);
          _line(canvas, stroke, 20, pin, 22.5, pin);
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
      case PlayerSymbol.layers:
        stroke.strokeWidth = 1.5;
        canvas.drawPath(
          Path()
            ..moveTo(12, 3.8)
            ..lineTo(20.2, 8.2)
            ..lineTo(12, 12.6)
            ..lineTo(3.8, 8.2)
            ..close(),
          stroke,
        );
        canvas.drawPath(
          Path()
            ..moveTo(3.8, 12.3)
            ..lineTo(12, 16.7)
            ..lineTo(20.2, 12.3),
          stroke,
        );
        canvas.drawPath(
          Path()
            ..moveTo(3.8, 16.2)
            ..lineTo(12, 20.6)
            ..lineTo(20.2, 16.2),
          stroke,
        );
      case PlayerSymbol.gauge:
        stroke.strokeWidth = 1.5;
        canvas.drawArc(
          Rect.fromCircle(center: const Offset(12, 13.8), radius: 8.2),
          math.pi * 0.80,
          math.pi * 1.40,
          false,
          stroke,
        );
        _line(canvas, stroke, 12, 13.8, 16.4, 9.2);
        canvas.drawCircle(
          const Offset(12, 13.8),
          1.4,
          Paint()..color = color,
        );
      case PlayerSymbol.battery:
        stroke.strokeWidth = 1.5;
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            const Rect.fromLTWH(2.8, 7.2, 16.2, 9.6),
            const Radius.circular(2.2),
          ),
          stroke,
        );
        _line(canvas, stroke, 21.2, 10.3, 21.2, 13.7);
        _line(canvas, stroke, 6.6, 10.1, 6.6, 13.9);
        _line(canvas, stroke, 10.2, 10.1, 10.2, 13.9);
      case PlayerSymbol.power:
        stroke.strokeWidth = 1.5;
        _line(canvas, stroke, 12, 3.6, 12, 11.4);
        canvas.drawArc(
          Rect.fromCircle(center: const Offset(12, 12.6), radius: 7.4),
          -math.pi / 2 + 0.62,
          2 * math.pi - 1.24,
          false,
          stroke,
        );
      case PlayerSymbol.diagnostics:
        stroke.strokeWidth = 1.5;
        canvas.drawPath(
          Path()
            ..moveTo(2.6, 12.6)
            ..lineTo(6.8, 12.6)
            ..lineTo(9.3, 6.2)
            ..lineTo(12.8, 18.2)
            ..lineTo(15.4, 10.0)
            ..lineTo(17.2, 12.6)
            ..lineTo(21.4, 12.6),
          stroke,
        );
      case PlayerSymbol.sliders:
        stroke.strokeWidth = 1.5;
        // Top track + knob
        _line(canvas, stroke, 4.0, 6.5, 7.6, 6.5);
        canvas.drawCircle(const Offset(9.8, 6.5), 2.1, stroke);
        _line(canvas, stroke, 12.0, 6.5, 20.0, 6.5);
        // Middle track + knob
        _line(canvas, stroke, 4.0, 12.0, 12.8, 12.0);
        canvas.drawCircle(const Offset(15.0, 12.0), 2.1, stroke);
        _line(canvas, stroke, 17.2, 12.0, 20.0, 12.0);
        // Bottom track + knob
        _line(canvas, stroke, 4.0, 17.5, 6.3, 17.5);
        canvas.drawCircle(const Offset(8.5, 17.5), 2.1, stroke);
        _line(canvas, stroke, 10.7, 17.5, 20.0, 17.5);
      default:
        break;
    }
  }

  void _paintPosterShare(Canvas canvas, Paint stroke) {
    switch (symbol) {
      case PlayerSymbol.share:
        stroke.strokeWidth = 1.5;
        // Minimal tray + upward arrow (matches Braun hairline DNA)
        _line(canvas, stroke, 12.0, 4.0, 12.0, 14.2);
        canvas.drawPath(
          Path()
            ..moveTo(8.2, 7.6)
            ..lineTo(12.0, 3.8)
            ..lineTo(15.8, 7.6),
          stroke,
        );
        canvas.drawPath(
          Path()
            ..moveTo(5.2, 13.0)
            ..lineTo(5.2, 17.6)
            ..quadraticBezierTo(5.2, 19.6, 7.2, 19.6)
            ..lineTo(16.8, 19.6)
            ..quadraticBezierTo(18.8, 19.6, 18.8, 17.6)
            ..lineTo(18.8, 13.0),
          stroke,
        );
      case PlayerSymbol.importPoster:
        stroke.strokeWidth = 1.5;
        // Four corner reticle brackets + center dot matrix
        _line(canvas, stroke, 4.0, 8.2, 4.0, 5.8);
        _line(canvas, stroke, 4.0, 5.8, 6.4, 5.8);
        _line(canvas, stroke, 17.6, 5.8, 20.0, 5.8);
        _line(canvas, stroke, 20.0, 5.8, 20.0, 8.2);
        _line(canvas, stroke, 4.0, 15.8, 4.0, 18.2);
        _line(canvas, stroke, 4.0, 18.2, 6.4, 18.2);
        _line(canvas, stroke, 17.6, 18.2, 20.0, 18.2);
        _line(canvas, stroke, 20.0, 18.2, 20.0, 15.8);
        final dot = Paint()..color = color;
        for (final py in [9.5, 12.0, 14.5]) {
          for (final px in [9.0, 12.0, 15.0]) {
            canvas.drawCircle(Offset(px, py), 0.9, dot);
          }
        }
      case PlayerSymbol.pin:
        stroke.strokeWidth = 1.5;
        canvas.save();
        canvas.translate(12.0, 12.0);
        canvas.rotate(math.pi / 4);
        // Flat top cap bar
        _line(canvas, stroke, -3.6, -7.8, 3.6, -7.8);
        // Tapered Braun geometric push-pin body and shoulder flange
        canvas.drawPath(
          Path()
            ..moveTo(-2.5, -7.8)
            ..lineTo(-2.1, -1.8)
            ..lineTo(-4.8, 0.9)
            ..lineTo(4.8, 0.9)
            ..lineTo(2.1, -1.8)
            ..lineTo(2.5, -7.8),
          stroke,
        );
        // Pin needle tip
        _line(canvas, stroke, 0.0, 0.9, 0.0, 8.6);
        canvas.restore();
      case PlayerSymbol.lock:
        stroke.strokeWidth = 1.5;
        // Closed geometric padlock shackle seated into body
        _line(canvas, stroke, 8.2, 10.6, 8.2, 7.8);
        canvas.drawArc(
          Rect.fromCircle(center: const Offset(12.0, 7.8), radius: 3.8),
          math.pi,
          math.pi,
          false,
          stroke,
        );
        _line(canvas, stroke, 15.8, 7.8, 15.8, 10.6);
        _paintLockBody(canvas, stroke);
      case PlayerSymbol.lockOpen:
        stroke.strokeWidth = 1.5;
        // Lifted open shackle anchored on left with a wide clear mouth on right
        _line(canvas, stroke, 8.2, 10.6, 8.2, 6.2);
        canvas.drawArc(
          Rect.fromCircle(center: const Offset(12.0, 6.2), radius: 3.8),
          math.pi,
          math.pi * 0.85,
          false,
          stroke,
        );
        _paintLockBody(canvas, stroke);
      default:
        break;
    }
  }

  void _paintLockBody(Canvas canvas, Paint stroke) {
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        const Rect.fromLTWH(5.2, 10.6, 13.6, 9.8),
        const Radius.circular(2.6),
      ),
      stroke,
    );
    canvas.drawCircle(
      const Offset(12.0, 14.8),
      1.15,
      Paint()..color = color,
    );
    _line(canvas, stroke, 12.0, 15.8, 12.0, 17.5);
  }

  @override
  bool shouldRepaint(_SymbolPainter oldDelegate) =>
      oldDelegate.symbol != symbol || oldDelegate.color != color;
}
