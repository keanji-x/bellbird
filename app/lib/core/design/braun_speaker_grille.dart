import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import 'morandi_palettes.dart';

/// The left side fades behind the voice name. The exposed edge reacts to audio.
class BraunTopSpeakerGrille extends StatefulWidget {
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
  State<BraunTopSpeakerGrille> createState() => _BraunTopSpeakerGrilleState();
}

class _BraunTopSpeakerGrilleState extends State<BraunTopSpeakerGrille>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1450),
    );
    if (widget.isPlaying) {
      _controller.repeat();
    }
  }

  @override
  void didUpdateWidget(covariant BraunTopSpeakerGrille oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.isPlaying && !_controller.isAnimating) {
      _controller.repeat();
    } else if (!widget.isPlaying && _controller.isAnimating) {
      _controller.stop();
      _controller.value = 0.0;
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: widget.height,
      width: double.infinity,
      child: AnimatedBuilder(
        animation: _controller,
        builder: (context, _) => CustomPaint(
          painter: _FullWidthWaveGrillePainter(
            palette: widget.palette,
            controlBounds: widget.controlBounds,
            phase: widget.isPlaying ? _controller.value : 0.0,
            isPlaying: widget.isPlaying,
            amplitude: widget.amplitude.clamp(0.0, 1.0),
          ),
        ),
      ),
    );
  }
}

class _FullWidthWaveGrillePainter extends CustomPainter {
  _FullWidthWaveGrillePainter({
    required this.palette,
    required this.phase,
    required this.controlBounds,
    required this.isPlaying,
    required this.amplitude,
  });

  final MorandiPalette palette;
  final double phase;
  final Rect? controlBounds;
  final bool isPlaying;
  final double amplitude;

  double _smoothstep(double edge0, double edge1, double x) {
    final t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  }

  double _waveHeight(double nx) {
    final double t = phase * math.pi * 2.0;

    double peak(double center, double width, double height) {
      final d = (nx - center) / width;
      return height * math.exp(-d * d);
    }

    if (!isPlaying) {
      // Poised full-width 7-peak negative-space acoustic wave across the entire top mesh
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

    // Live audio-reactive 7-peak negative-space soundwave driven by real PCM RMS amplitude
    final double energy = 0.44 + amplitude * 0.56;
    final double p1 = (0.14 + 0.16 * (0.5 + 0.5 * math.sin(t + 0.0))) * energy;
    final double p2 =
        (0.24 + 0.28 * (0.5 + 0.5 * math.sin(t * 1.2 + 0.9))) * energy;
    final double p3 =
        (0.20 + 0.24 * (0.5 + 0.5 * math.sin(t * 1.4 + 1.8))) * energy;
    final double p4 =
        (0.34 + 0.36 * (0.5 + 0.5 * math.sin(t * 1.1 + 2.7))) * energy;
    final double p5 =
        (0.22 + 0.24 * (0.5 + 0.5 * math.sin(t * 1.3 + 3.6))) * energy;
    final double p6 =
        (0.26 + 0.28 * (0.5 + 0.5 * math.sin(t * 1.2 + 4.5))) * energy;
    final double p7 =
        (0.14 + 0.16 * (0.5 + 0.5 * math.sin(t * 1.5 + 5.4))) * energy;
    return (0.04 +
            peak(0.10, 0.044, p1) +
            peak(0.23, 0.048, p2) +
            peak(0.36, 0.046, p3) +
            peak(0.50, 0.054, p4) +
            peak(0.64, 0.046, p5) +
            peak(0.77, 0.048, p6) +
            peak(0.90, 0.044, p7))
        .clamp(0.0, 0.74);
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
        oldDelegate.palette != palette ||
        oldDelegate.phase != phase ||
        oldDelegate.isPlaying != isPlaying ||
        (oldDelegate.amplitude - amplitude).abs() > 0.01;
  }
}
