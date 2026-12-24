import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import 'morandi_palettes.dart';

/// Static Braun perforated top speaker grille.
///
/// Kept animation-free (zero Ticker / AnimationController / Timer) to avoid
/// waking the raster thread during audio playback.
class BraunTopSpeakerGrille extends StatelessWidget {
  const BraunTopSpeakerGrille({
    super.key,
    required this.palette,
    required this.isPlaying,
    required this.amplitude,
    this.height = 122,
    this.controlBounds,
  });

  final MorandiPalette palette;
  final bool isPlaying;
  final double amplitude;
  final double height;
  // Horizontal coordinates are measured from the right edge of the grille.
  final Rect? controlBounds;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: height,
      width: double.infinity,
      child: CustomPaint(
        painter: _FullWidthWaveGrillePainter(
          palette: palette,
          controlBounds: controlBounds,
        ),
      ),
    );
  }
}

class _FullWidthWaveGrillePainter extends CustomPainter {
  const _FullWidthWaveGrillePainter({
    required this.palette,
    required this.controlBounds,
  });

  final MorandiPalette palette;
  final Rect? controlBounds;

  double _smoothstep(double edge0, double edge1, double x) {
    final t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  }

  double _waveHeight(double nx) {
    double peak(double center, double width, double height) {
      final d = (nx - center) / width;
      return height * math.exp(-d * d);
    }

    // Poised full-width 7-peak negative-space acoustic wave across the top mesh.
    return (0.04 +
            peak(0.10, 0.044, 0.22) +
            peak(0.23, 0.048, 0.42) +
            peak(0.36, 0.046, 0.30) +
            peak(0.50, 0.054, 0.56) +
            peak(0.64, 0.046, 0.34) +
            peak(0.77, 0.048, 0.44) +
            peak(0.90, 0.044, 0.20))
        .clamp(0.0, 0.68);
  }

  @override
  void paint(Canvas canvas, Size size) {
    const double marginH = 26.0;
    const double marginTop = 10.0;
    const double marginBottom = 4.0;
    const double pitch = 5.6;

    final double fieldLeft = marginH;
    final double fieldRight = size.width - marginH;
    final double fieldTop = marginTop;
    final double fieldBottom = (size.height - marginBottom).clamp(
      fieldTop + 20,
      size.height,
    );
    final double fieldW = (fieldRight - fieldLeft).clamp(1.0, double.infinity);
    final double fieldH = (fieldBottom - fieldTop).clamp(1.0, double.infinity);

    final int cols = (fieldW / pitch).floor().clamp(16, 84);
    final int rows = (fieldH / pitch).floor().clamp(8, 30);
    final double stepX = fieldW / (cols - 1);
    final double stepY = fieldH / (rows - 1);
    const double dotRadius = 1.05;

    final dotPaint = Paint()
      ..style = PaintingStyle.fill
      ..isAntiAlias = true;

    for (int c = 0; c < cols; c++) {
      final double nx = c / (cols - 1);
      final double x = fieldLeft + c * stepX;
      final double ceiling = 1.0 - _waveHeight((nx * 1.45) % 1) * 0.76;

      for (int r = 0; r < rows; r++) {
        final double ny = r / (rows - 1);
        final double y = fieldTop + r * stepY;

        if (ny > ceiling + 0.02) continue;
        final double edgeFactor =
            1.0 - _smoothstep(ceiling - 0.07, ceiling + 0.02, ny);
        if (edgeFactor <= 0.14) continue;

        final reveal =
            _smoothstep(0.40, 0.82, nx) +
            (1 - _smoothstep(0.02, 0.28, ny)) * 0.68;
        var opacity = reveal.clamp(0.0, 1.0) * edgeFactor;
        if (controlBounds case final bounds?) {
          final inset = size.width - x;
          final dx = inset - inset.clamp(bounds.left, bounds.right);
          final dy = bounds.center.dy - y;
          opacity *= _smoothstep(18 * 18, 42 * 42, dx * dx + dy * dy);
        }
        if (opacity < 0.015) continue;
        dotPaint.color = palette.surfaceBottom.withValues(
          alpha: opacity * 0.51,
        );
        canvas.drawCircle(
          Offset(x, y),
          dotRadius * (0.84 + 0.16 * edgeFactor),
          dotPaint,
        );
      }
    }
  }

  @override
  bool shouldRepaint(covariant _FullWidthWaveGrillePainter oldDelegate) {
    return oldDelegate.controlBounds != controlBounds ||
        oldDelegate.palette != palette;
  }
}
