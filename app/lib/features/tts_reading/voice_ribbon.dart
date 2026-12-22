import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';
import '../../core/design/morandi_palettes.dart';

/// One hit target: the icon and the dots always perform the same action.
class VoiceRibbon extends StatelessWidget {
  const VoiceRibbon({
    super.key,
    required this.palette,
    required this.phase,
    required this.amplitude,
    required this.onTap,
  });
  final MorandiPalette palette;
  final PreviewPhase phase;
  final double amplitude;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final playing = phase == PreviewPhase.playing;
    final label = phase.waiting
        ? s.cancelGenerationLabel
        : playing
        ? s.pausePlaybackLabel
        : s.playThisLineLabel;
    return Semantics(
      label: label,
      button: true,
      enabled: onTap != null,
      child: Opacity(
        opacity: onTap == null ? .4 : 1,
        child: GestureDetector(
          key: const Key('role_wave'),
          behavior: HitTestBehavior.opaque,
          onTap: onTap,
          child: SizedBox(
            height: 86,
            width: double.infinity,
            child: Stack(
              alignment: Alignment.center,
              children: [
                Positioned.fill(
                  child: RepaintBoundary(
                    child: TweenAnimationBuilder<double>(
                      tween: Tween(
                        end: playing ? 0.74 + amplitude.clamp(0, 1) * 0.56 : 1,
                      ),
                      duration: const Duration(milliseconds: 140),
                      builder: (_, scale, child) =>
                          Transform.scale(scaleY: scale, child: child),
                      child: CustomPaint(
                        painter: _RibbonPainter(palette.accent),
                      ),
                    ),
                  ),
                ),
                if (phase.waiting)
                  SizedBox.square(
                    dimension: 32,
                    child: CircularProgressIndicator(
                      strokeWidth: 1.5,
                      color: palette.accent,
                    ),
                  ),
                Icon(
                  phase.waiting
                      ? Icons.stop_rounded
                      : playing
                      ? Icons.pause_rounded
                      : Icons.play_arrow_rounded,
                  color: palette.ink,
                  size: phase.waiting ? 20 : 34,
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _RibbonPainter extends CustomPainter {
  const _RibbonPainter(this.color);
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.save();
    canvas.translate(size.width / 2, size.height / 2);
    final scale = math.min(1.1, size.width / 346);
    canvas.scale(scale);
    final paint = Paint();
    for (var i = 0; i <= 86; i++) {
      final t = i / 86;
      final x = i * 4.0 - 172;
      final w = math.pow(math.sin(math.pi * t), 1.7);
      for (var j = -6; j <= 6; j++) {
        final y =
            w *
            (15 * math.sin(t * 12 + .16 * j) +
                j * 2.45 * (1.3 + .6 * math.cos(t * 17 + j * .09)));
        final distance = math.sqrt(x * x + y * y);
        final fade = ((distance - 12) / 24).clamp(0.0, 1.0);
        final a =
            (1 - j.abs() / 7) * (.28 + .72 * w) * fade * fade * (3 - 2 * fade);
        paint.color = color.withValues(alpha: a.clamp(0.0, 1.0));
        canvas.drawCircle(Offset(x, y), .56 + a * .68, paint);
      }
    }
    canvas.restore();
  }

  @override
  bool shouldRepaint(_RibbonPainter old) => old.color != color;
}
