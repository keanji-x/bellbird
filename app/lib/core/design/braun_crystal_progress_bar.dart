import 'package:material_ui/material_ui.dart';

import 'morandi_palettes.dart';

/// Recessed optical crystal playback progress dial (Element 6).
///
/// Displays a single tabular timecode row above a `44dp` touch target housing
/// a `28dp` recessed mineral-glass slot with micro-arc refraction, 32 fine
/// etched ticks, and a restrained cool/warm chromatic dispersion needle.
///
/// Strictly zero `AnimationController`, `Ticker`, or `Timer`.
class BraunCrystalProgressBar extends StatefulWidget {
  const BraunCrystalProgressBar({
    super.key,
    required this.palette,
    required this.progress,
    required this.currentLabel,
    required this.endLabel,
    this.divisions = 32,
    this.onSeekStart,
    this.onSeekChanged,
    this.onSeekEnd,
    this.onSeekCancel,
    this.seekSessionKey,
    this.semanticLabel,
    this.currentLabelKey,
    this.endLabelKey,
  });

  final MorandiPalette palette;
  final double progress;
  final String currentLabel;
  final String endLabel;
  final int divisions;
  final ValueChanged<double>? onSeekStart;
  final ValueChanged<double>? onSeekChanged;
  final ValueChanged<double>? onSeekEnd;
  final VoidCallback? onSeekCancel;
  /// When this changes (e.g. seamless track transition A → B), the inner
  /// gesture recognizers are disposed and recreated so in-flight taps or drags
  /// from the previous track can never leak a seek onto the new track.
  final Object? seekSessionKey;
  final String? semanticLabel;
  final Key? currentLabelKey;
  final Key? endLabelKey;

  @override
  State<BraunCrystalProgressBar> createState() =>
      _BraunCrystalProgressBarState();
}

class _BraunCrystalProgressBarState extends State<BraunCrystalProgressBar> {
  static const double _slotHeight = 28.0;
  static const double _touchHeight = 44.0;
  static const double _trackInset = 10.0;
  double? _lastDragProgress;
  int? _activePointer;
  bool _isDragging = false;
  bool _pointerCancelled = false;
  bool _cancelNotified = false;

  @override
  void didUpdateWidget(BraunCrystalProgressBar oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.seekSessionKey != widget.seekSessionKey) {
      _lastDragProgress = null;
      _activePointer = null;
      _isDragging = false;
      _pointerCancelled = false;
      _cancelNotified = false;
    }
  }

  void _notifyCancelOnce() {
    if (_cancelNotified) return;
    _cancelNotified = true;
    widget.onSeekCancel?.call();
  }

  double _normalize(double raw) => raw.isFinite ? raw.clamp(0.0, 1.0) : 0.0;

  double _dxToProgress(double dx, double width) {
    final span = width - _trackInset * 2;
    if (span <= 0) return 0.0;
    return ((dx - _trackInset) / span).clamp(0.0, 1.0);
  }

  @override
  Widget build(BuildContext context) {
    final clamped = _normalize(widget.progress);
    final safeDivisions = widget.divisions < 2 ? 2 : widget.divisions;
    final seekEnabled =
        widget.onSeekStart != null ||
        widget.onSeekChanged != null ||
        widget.onSeekEnd != null;

    final timeStyle = TextStyle(
      color: widget.palette.inkSecondary,
      fontSize: 11.5,
      fontWeight: FontWeight.w500,
      letterSpacing: 0.4,
      fontFeatures: const [FontFeature.tabularFigures()],
    );

    final dialPaint = SizedBox(
      height: _touchHeight,
      width: double.infinity,
      child: Center(
        child: SizedBox(
          height: _slotHeight,
          width: double.infinity,
          child: RepaintBoundary(
            child: CustomPaint(
              painter: _CrystalProgressPainter(
                palette: widget.palette,
                progress: clamped,
                divisions: safeDivisions,
                trackInset: _trackInset,
              ),
            ),
          ),
        ),
      ),
    );

    final interactiveDial = seekEnabled
        ? LayoutBuilder(
            builder: (context, constraints) {
              final width = constraints.maxWidth.isFinite
                  ? constraints.maxWidth
                  : 0.0;
              return Listener(
                key: widget.seekSessionKey != null
                    ? ValueKey(widget.seekSessionKey)
                    : null,
                onPointerDown: (event) {
                  if (!_isDragging) {
                    _activePointer = event.pointer;
                    _pointerCancelled = false;
                    _cancelNotified = false;
                  }
                },
                onPointerCancel: (event) {
                  if (event.pointer == _activePointer) {
                    final hadDrag = _isDragging || _lastDragProgress != null;
                    _pointerCancelled = true;
                    _lastDragProgress = null;
                    if (hadDrag) {
                      _notifyCancelOnce();
                    }
                  }
                },
                child: GestureDetector(
                  behavior: HitTestBehavior.opaque,
                  onTapUp: (details) {
                    final cancelled = _pointerCancelled;
                    _lastDragProgress = null;
                    _isDragging = false;
                    _activePointer = null;
                    _pointerCancelled = false;
                    _cancelNotified = false;
                    if (cancelled) return;
                    final next = _dxToProgress(details.localPosition.dx, width);
                    widget.onSeekStart?.call(next);
                    widget.onSeekChanged?.call(next);
                    widget.onSeekEnd?.call(next);
                  },
                  onHorizontalDragStart: (details) {
                    if (_pointerCancelled) return;
                    _isDragging = true;
                    _cancelNotified = false;
                    final next = _dxToProgress(details.localPosition.dx, width);
                    _lastDragProgress = next;
                    widget.onSeekStart?.call(next);
                    widget.onSeekChanged?.call(next);
                  },
                  onHorizontalDragUpdate: (details) {
                    if (_pointerCancelled) return;
                    final next = _dxToProgress(details.localPosition.dx, width);
                    _lastDragProgress = next;
                    widget.onSeekChanged?.call(next);
                  },
                  onHorizontalDragEnd: (_) {
                    final cancelled = _pointerCancelled;
                    final finalProgress = _lastDragProgress ?? clamped;
                    _lastDragProgress = null;
                    _isDragging = false;
                    _activePointer = null;
                    _pointerCancelled = false;
                    if (!cancelled) {
                      widget.onSeekEnd?.call(finalProgress);
                    } else {
                      _notifyCancelOnce();
                    }
                    _cancelNotified = false;
                  },
                  onHorizontalDragCancel: () {
                    final hadDrag = _isDragging || _lastDragProgress != null;
                    _lastDragProgress = null;
                    _isDragging = false;
                    _activePointer = null;
                    _pointerCancelled = false;
                    if (hadDrag) {
                      _notifyCancelOnce();
                    }
                    _cancelNotified = false;
                  },
                  child: dialPaint,
                ),
              );
            },
          )
        : dialPaint;

    return Semantics(
      label: widget.semanticLabel,
      slider: seekEnabled,
      value: '${widget.currentLabel} / ${widget.endLabel}',
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  widget.currentLabel,
                  key: widget.currentLabelKey,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: timeStyle,
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  widget.endLabel,
                  key: widget.endLabelKey,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  textAlign: TextAlign.end,
                  style: timeStyle,
                ),
              ),
            ],
          ),
          const SizedBox(height: 2),
          interactiveDial,
        ],
      ),
    );
  }
}

class _CrystalProgressPainter extends CustomPainter {
  const _CrystalProgressPainter({
    required this.palette,
    required this.progress,
    required this.divisions,
    required this.trackInset,
  });

  final MorandiPalette palette;
  final double progress;
  final int divisions;
  final double trackInset;

  @override
  void paint(Canvas canvas, Size size) {
    if (size.width <= 0 || size.height <= 0) return;

    final rect = Offset.zero & size;
    final rrect = RRect.fromRectAndRadius(rect, const Radius.circular(9));

    canvas.save();
    canvas.clipRRect(rrect);

    // Recessed crystal bed gradient.
    canvas.drawRect(
      rect,
      Paint()
        ..shader = LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [palette.dialBedTop, palette.dialBedMid, palette.dialBedBot],
          stops: const [0.0, 0.52, 1.0],
        ).createShader(rect),
    );

    final span = size.width - trackInset * 2;
    if (span > 0) {
      final needleX = trackInset + span * progress;

      // Subtle passed-zone tint.
      if (progress > 0.0) {
        canvas.drawRect(
          Rect.fromLTRB(0, 0, needleX, size.height),
          Paint()
            ..color = palette.dialNeedle.withValues(
              alpha: palette.isLight ? 0.11 : 0.10,
            ),
        );
      }

      // Horizontal datum hairline.
      final midY = size.height * 0.54;
      canvas.drawLine(
        Offset(trackInset, midY),
        Offset(size.width - trackInset, midY),
        Paint()
          ..color = palette.dialInk.withValues(
            alpha: palette.isLight ? 0.22 : 0.18,
          )
          ..strokeWidth = 0.7,
      );

      // 32 etched crystal divisions.
      final tickPaint = Paint()..strokeCap = StrokeCap.round;
      for (var i = 0; i <= divisions; i++) {
        final t = i / divisions;
        final x = trackInset + span * t;
        final isMajor = i % 8 == 0;
        final isMid = !isMajor && i % 4 == 0;
        final passed = t <= progress + 0.0001;
        final halfH = isMajor ? 7.2 : (isMid ? 4.8 : 2.9);
        final alpha = passed
            ? (isMajor ? 0.78 : (isMid ? 0.54 : 0.34))
            : (isMajor ? 0.42 : (isMid ? 0.26 : 0.15));
        tickPaint
          ..color = palette.dialInk.withValues(alpha: alpha)
          ..strokeWidth = isMajor ? 1.0 : 0.7;
        canvas.drawLine(
          Offset(x, midY - halfH),
          Offset(x, midY + halfH),
          tickPaint,
        );
      }

      // Parallax micro-shadow + restrained 0.7px cool/warm chromatic dispersion.
      canvas.drawLine(
        Offset(needleX + 1.8, 0),
        Offset(needleX + 1.8, size.height),
        Paint()
          ..color = palette.shadowColor.withValues(
            alpha: palette.isLight ? 0.26 : 0.45,
          )
          ..strokeWidth = 2.2,
      );
      canvas.drawLine(
        Offset(needleX - 1.1, 0),
        Offset(needleX - 1.1, size.height),
        Paint()
          ..color = palette.dispCool.withValues(
            alpha: palette.isLight ? 0.42 : 0.52,
          )
          ..strokeWidth = 0.7,
      );
      canvas.drawLine(
        Offset(needleX + 1.1, 0),
        Offset(needleX + 1.1, size.height),
        Paint()
          ..color = palette.dispWarm.withValues(
            alpha: palette.isLight ? 0.38 : 0.46,
          )
          ..strokeWidth = 0.7,
      );

      // Core optical needle + tiny top meniscus dot.
      canvas.drawLine(
        Offset(needleX, 0),
        Offset(needleX, size.height),
        Paint()
          ..color = palette.dialNeedle.withValues(alpha: 0.24)
          ..strokeWidth = 4.0,
      );
      canvas.drawLine(
        Offset(needleX, 0),
        Offset(needleX, size.height),
        Paint()
          ..color = palette.dialNeedle
          ..strokeWidth = 1.6,
      );
      canvas.drawCircle(
        Offset(needleX, midY),
        2.1,
        Paint()..color = palette.dialNeedle,
      );
    }

    // Micro-arc optical refraction reflection (~1.2px sag).
    final refractionPath = Path()
      ..moveTo(0, size.height * 0.28)
      ..quadraticBezierTo(
        size.width * 0.5,
        size.height * 0.28 + 1.2,
        size.width,
        size.height * 0.28,
      );
    canvas.drawPath(
      refractionPath,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 0.9
        ..color = palette.seamLight.withValues(
          alpha: palette.isLight ? 0.55 : 0.32,
        ),
    );

    // Recessed inner bevel shadow (top) & specular edge (bottom).
    canvas.drawLine(
      const Offset(0, 0.5),
      Offset(size.width, 0.5),
      Paint()
        ..color = palette.seamDark.withValues(alpha: palette.isLight ? 0.45 : 0.85)
        ..strokeWidth = 1.0,
    );
    canvas.drawLine(
      Offset(0, size.height - 0.5),
      Offset(size.width, size.height - 0.5),
      Paint()
        ..color = palette.seamLight.withValues(alpha: palette.isLight ? 0.72 : 0.42)
        ..strokeWidth = 0.8,
    );

    canvas.restore();

    // Subtle outer crystal housing hairline.
    canvas.drawRRect(
      rrect.deflate(0.4),
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 0.8
        ..color = palette.hairline,
    );
  }

  @override
  bool shouldRepaint(_CrystalProgressPainter oldDelegate) =>
      oldDelegate.progress != progress ||
      oldDelegate.palette != palette ||
      oldDelegate.divisions != divisions ||
      oldDelegate.trackInset != trackInset;
}
