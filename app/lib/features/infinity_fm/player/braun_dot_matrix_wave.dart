import 'dart:math' as math;

import 'package:flutter/foundation.dart' show listEquals;
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/morandi_palettes.dart';
import '../../../core/l10n/app_strings.dart';
import 'music_radio_models.dart';

/// Static Braun SK 4 / T3 perforated speaker dot-matrix waveform (48 cols × 9 rows)
/// supporting direct horizontal drag/tap scrubbing.
///
/// Animation-free by design (zero Ticker / Timer / amplitude jitter) so
/// `[1.raster]` stays idle while NPU music generation and playback run.
/// Only repaints inside its [RepaintBoundary] on discrete progress, scrub,
/// peaks, state, or palette updates.
class BraunDotMatrixWave extends StatefulWidget {
  const BraunDotMatrixWave({
    super.key,
    required this.palette,
    required this.state,
    required this.progress,
    required this.bufferedProgress,
    required this.amplitude,
    required this.peaks,
    required this.seekableMs,
    this.durationMs = 0,
    this.height = 124,
    this.onScrubPreviewMs,
    this.onSeekMs,
    this.seekSessionKey,
  });

  static const int columns = 48;
  static const int rows = 9;

  final MorandiPalette palette;
  final MusicPlaybackState state;
  final double progress;
  final double bufferedProgress;
  final double amplitude;
  final List<double> peaks;
  final int seekableMs;
  final int durationMs;
  final double height;
  final ValueChanged<int?>? onScrubPreviewMs;
  final ValueChanged<int>? onSeekMs;
  /// When this changes (e.g. seamless track transition A → B), the inner
  /// [GestureDetector] is disposed and recreated so in-flight drags or taps
  /// cannot leak a seek onto the new track.
  final Object? seekSessionKey;

  @override
  State<BraunDotMatrixWave> createState() => BraunDotMatrixWaveState();
}

@visibleForTesting
class BraunDotMatrixWaveState extends State<BraunDotMatrixWave> {
  double? _scrubProgress;
  int _lastHapticCol = -1;

  int get _effectiveTotalMs =>
      widget.durationMs > 0 ? widget.durationMs : widget.seekableMs;

  double get _maxScrubNorm {
    final total = _effectiveTotalMs;
    if (total <= 0 || widget.seekableMs <= 0) return 0.0;
    return (widget.seekableMs / total).clamp(0.0, 1.0);
  }

  bool get _canScrub =>
      widget.onSeekMs != null &&
      widget.seekableMs > 0 &&
      widget.state != MusicPlaybackState.generating;

  @override
  void didUpdateWidget(BraunDotMatrixWave oldWidget) {
    super.didUpdateWidget(oldWidget);
    final sessionChanged = oldWidget.seekSessionKey != widget.seekSessionKey;
    if ((sessionChanged || !_canScrub) && _scrubProgress != null) {
      // Never invoke parent setState callbacks synchronously during build/update.
      _lastHapticCol = -1;
      _scrubProgress = null;
      final previewCb = widget.onScrubPreviewMs;
      if (previewCb != null) {
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (mounted && _scrubProgress == null) {
            previewCb(null);
          }
        });
      }
    }
  }

  double _normForDx(double dx, double width) {
    if (width <= 0) return 0.0;
    final raw = (dx / width).clamp(0.0, 1.0);
    final maxNorm = _maxScrubNorm;
    return maxNorm > 0.0 ? raw.clamp(0.0, maxNorm) : 0.0;
  }

  int _msForNorm(double norm) {
    final total = _effectiveTotalMs;
    if (total <= 0) return 0;
    return (norm * total).round().clamp(0, widget.seekableMs);
  }

  void _updateScrub(double dx, double width) {
    if (!_canScrub) return;
    final next = _normForDx(dx, width);
    final col = (next * (BraunDotMatrixWave.columns - 1)).round();
    if (col != _lastHapticCol) {
      _lastHapticCol = col;
      HapticFeedback.selectionClick();
    }
    setState(() => _scrubProgress = next);
    widget.onScrubPreviewMs?.call(_msForNorm(next));
  }

  void _commitScrub() {
    if (!_canScrub) return;
    final target = _scrubProgress;
    _lastHapticCol = -1;
    setState(() => _scrubProgress = null);
    widget.onScrubPreviewMs?.call(null);
    if (target != null) {
      widget.onSeekMs?.call(_msForNorm(target));
    }
  }

  void _cancelScrub() {
    if (_scrubProgress == null) return;
    _lastHapticCol = -1;
    setState(() => _scrubProgress = null);
    widget.onScrubPreviewMs?.call(null);
  }

  @override
  Widget build(BuildContext context) {
    final displayProgress = (_scrubProgress ?? widget.progress).clamp(0.0, 1.0);
    final buffered = widget.bufferedProgress.clamp(0.0, 1.0);

    return RepaintBoundary(
      key: const Key('music_dot_matrix_boundary'),
      child: LayoutBuilder(
        builder: (context, constraints) {
          final width = math.min(
            constraints.maxWidth.isFinite ? constraints.maxWidth : 300.0,
            312.0,
          );
          return Semantics(
            label: AppStrings.of(context).radioWaveformSemantics,
            slider: _canScrub,
            value: '${(displayProgress * 100).round()}%',
            child: KeyedSubtree(
              key: widget.seekSessionKey != null
                  ? ValueKey(widget.seekSessionKey)
                  : null,
              child: GestureDetector(
                key: const Key('music_dot_matrix_wave'),
                behavior: HitTestBehavior.opaque,
                onTapDown: _canScrub
                    ? (d) => _updateScrub(d.localPosition.dx, width)
                    : null,
                onTapUp: _canScrub ? (_) => _commitScrub() : null,
                onTapCancel: _canScrub ? _cancelScrub : null,
                onHorizontalDragStart: _canScrub
                    ? (d) => _updateScrub(d.localPosition.dx, width)
                    : null,
                onHorizontalDragUpdate: _canScrub
                    ? (d) => _updateScrub(d.localPosition.dx, width)
                    : null,
                onHorizontalDragEnd: _canScrub ? (_) => _commitScrub() : null,
                onHorizontalDragCancel: _canScrub ? _cancelScrub : null,
                child: SizedBox(
                  width: width,
                  height: widget.height,
                  child: CustomPaint(
                    painter: _DotMatrixPainter(
                      palette: widget.palette,
                      progress: displayProgress,
                      bufferedProgress: buffered,
                      state: widget.state,
                      peaks: widget.peaks,
                      isScrubbing: _scrubProgress != null,
                    ),
                  ),
                ),
              ),
            ),
          );
        },
      ),
    );
  }
}

class _DotMatrixPainter extends CustomPainter {
  const _DotMatrixPainter({
    required this.palette,
    required this.progress,
    required this.bufferedProgress,
    required this.state,
    required this.peaks,
    required this.isScrubbing,
  });

  final MorandiPalette palette;
  final double progress;
  final double bufferedProgress;
  final MusicPlaybackState state;
  final List<double> peaks;
  final bool isScrubbing;

  @override
  void paint(Canvas canvas, Size size) {
    const cols = BraunDotMatrixWave.columns;
    const rows = BraunDotMatrixWave.rows;
    const midRow = (rows - 1) / 2.0;

    final padX = 4.0;
    final usableW = (size.width - padX * 2).clamp(1.0, size.width);
    final usableH = size.height * 0.72;
    final topY = (size.height - usableH) / 2.0;
    final colStep = usableW / (cols - 1);
    final rowStep = usableH / (rows - 1);
    final maxDotR = math.min(colStep * 0.34, rowStep * 0.32).clamp(1.4, 2.8);
    final hasPeaks = peaks.length >= 8;

    final activeScale = switch (state) {
      MusicPlaybackState.playing => 0.86,
      MusicPlaybackState.generating => 0.62,
      MusicPlaybackState.paused => 0.80,
      MusicPlaybackState.error => 0.42,
      MusicPlaybackState.idle => 0.76,
    };

    final playedPaint = Paint()..style = PaintingStyle.fill;
    final bufferedPaint = Paint()..style = PaintingStyle.fill;
    final faintPaint = Paint()..style = PaintingStyle.fill;

    for (int c = 0; c < cols; c++) {
      final norm = c / (cols - 1);
      final x = padX + c * colStep;
      final dist = (norm - 0.5).abs() * 2.0;
      final bell = math.pow(1.0 - dist * 0.72, 0.9).toDouble();

      final double energy;
      if (hasPeaks) {
        final idx = (norm * (peaks.length - 1)).round().clamp(
          0,
          peaks.length - 1,
        );
        energy = (peaks[idx].clamp(0.10, 1.0) * activeScale).clamp(0.12, 1.0);
      } else {
        final harmonic =
            0.46 +
            0.28 * math.sin(norm * 12.0 + 0.5) +
            0.16 * math.cos(norm * 21.0 - 0.4);
        energy = (bell * activeScale * harmonic).clamp(0.12, 1.0);
      }

      final activeHalfRows = energy * midRow;
      final isPlayed = norm <= progress;
      final isBuffered = norm <= bufferedProgress;

      for (int r = 0; r < rows; r++) {
        final rowDist = (r - midRow).abs();
        final y = topY + r * rowStep;
        final lit = rowDist <= activeHalfRows + 0.15;

        if (lit) {
          final radius =
              maxDotR * (0.78 + 0.22 * (1.0 - rowDist / (midRow + 0.5)));
          if (state == MusicPlaybackState.generating) {
            playedPaint.color = palette.accent.withValues(alpha: 0.42);
            canvas.drawCircle(Offset(x, y), radius, playedPaint);
          } else if (isPlayed) {
            playedPaint.color = palette.accent.withValues(alpha: 0.94);
            canvas.drawCircle(Offset(x, y), radius, playedPaint);
          } else if (isBuffered || hasPeaks || state == MusicPlaybackState.idle) {
            bufferedPaint.color = palette.ink.withValues(alpha: 0.30);
            canvas.drawCircle(Offset(x, y), radius * 0.92, bufferedPaint);
          } else {
            faintPaint.color = palette.ink.withValues(alpha: 0.16);
            canvas.drawCircle(Offset(x, y), radius * 0.85, faintPaint);
          }
        } else {
          faintPaint.color = palette.ink.withValues(
            alpha: isPlayed ? 0.14 : 0.08,
          );
          canvas.drawCircle(Offset(x, y), maxDotR * 0.58, faintPaint);
        }
      }
    }

    // Crisp vertical playhead cursor matching the Braun mockup.
    if (progress > 0.0 || isScrubbing) {
      final headX = padX + usableW * progress;
      final headColor = isScrubbing
          ? palette.accent
          : palette.ink.withValues(alpha: 0.78);
      canvas.drawLine(
        Offset(headX, topY - 6),
        Offset(headX, topY + usableH + 6),
        Paint()
          ..color = headColor
          ..strokeWidth = isScrubbing ? 1.8 : 1.2
          ..strokeCap = StrokeCap.round,
      );
    }
  }

  @override
  bool shouldRepaint(_DotMatrixPainter old) =>
      old.palette != palette ||
      old.progress != progress ||
      old.bufferedProgress != bufferedProgress ||
      old.state != state ||
      old.isScrubbing != isScrubbing ||
      !listEquals(old.peaks, peaks);
}
