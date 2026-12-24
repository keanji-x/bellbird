import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/scheduler.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/morandi_palettes.dart';
import 'music_radio_models.dart';

/// Braun SK 4 / T3 perforated speaker dot-matrix waveform (48 cols × 9 rows)
/// supporting direct horizontal drag/tap scrubbing.
///
/// Built to satisfy Xiaomi 15 real-device power constraints:
/// 1. Wrapped in its own [RepaintBoundary] so dot updates never repaint parents.
/// 2. Frame-throttled to <=30 fps (`minFrameIntervalMs = 34`, max 29.4 fps) on 60/90/120 Hz.
/// 3. Observes [WidgetsBindingObserver] + [MediaQuery.disableAnimationsOf] so
///    the [Ticker] is 100% stopped while backgrounded, inactive, paused, or idle.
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
  });

  static const int columns = 48;
  static const int rows = 9;

  /// Minimum interval between dot-matrix repaints (`34ms` yields at most
  /// `29.4 fps`, strictly `<=30 fps` across 60/90/120 Hz displays).
  static const int minFrameIntervalMs = 34;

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

  @override
  State<BraunDotMatrixWave> createState() => BraunDotMatrixWaveState();
}

class _DotMatrixRenderState {
  const _DotMatrixRenderState({
    required this.palette,
    required this.phase,
    required this.amplitude,
    required this.progress,
    required this.bufferedProgress,
    required this.state,
    required this.peaks,
    required this.isScrubbing,
  });

  final MorandiPalette palette;
  final double phase;
  final double amplitude;
  final double progress;
  final double bufferedProgress;
  final MusicPlaybackState state;
  final List<double> peaks;
  final bool isScrubbing;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is _DotMatrixRenderState &&
          other.palette == palette &&
          other.phase == phase &&
          other.amplitude == amplitude &&
          other.progress == progress &&
          other.bufferedProgress == bufferedProgress &&
          other.state == state &&
          other.isScrubbing == isScrubbing &&
          identical(other.peaks, peaks);

  @override
  int get hashCode => Object.hash(
    palette,
    phase,
    amplitude,
    progress,
    bufferedProgress,
    state,
    isScrubbing,
    identityHashCode(peaks),
  );
}

@visibleForTesting
class BraunDotMatrixWaveState extends State<BraunDotMatrixWave>
    with SingleTickerProviderStateMixin, WidgetsBindingObserver {
  late final Ticker _ticker;
  late final ValueNotifier<_DotMatrixRenderState> _renderState;
  Timer? _throttleTimer;
  _DotMatrixRenderState? _pendingRenderState;
  double _phaseValue = 0.0;
  int _paintedFrames = 0;
  bool _appResumed = true;
  bool _animationsDisabled = false;
  double? _scrubProgress;
  int _lastHapticCol = -1;

  /// Exposed for unit tests asserting zero idle/background ticker activity.
  @visibleForTesting
  bool get isTickerActive => _ticker.isActive;

  /// Exposed for unit tests asserting unified `<=30 fps` repaint throttling
  /// across both ticker ticks and high-frequency native amplitude/position updates.
  @visibleForTesting
  int get paintedFrameCount => _paintedFrames;

  bool get _canAnimate =>
      _appResumed &&
      !_animationsDisabled &&
      (widget.state == MusicPlaybackState.playing ||
          widget.state == MusicPlaybackState.generating);

  _DotMatrixRenderState _buildRenderState({double? phaseOverride}) =>
      _DotMatrixRenderState(
        palette: widget.palette,
        phase: phaseOverride ?? _phaseValue,
        amplitude: widget.amplitude,
        progress: (_scrubProgress ?? widget.progress).clamp(0.0, 1.0),
        bufferedProgress: widget.bufferedProgress.clamp(0.0, 1.0),
        state: widget.state,
        peaks: widget.peaks,
        isScrubbing: _scrubProgress != null,
      );

  void _cancelThrottle() {
    _throttleTimer?.cancel();
    _throttleTimer = null;
    _pendingRenderState = null;
  }

  void _commitRenderState(_DotMatrixRenderState next) {
    if (_renderState.value == next) return;
    _renderState.value = next;
    _paintedFrames++;
  }

  void _scheduleRender(_DotMatrixRenderState next, {bool immediate = false}) {
    if (immediate) {
      _cancelThrottle();
      _commitRenderState(next);
      return;
    }
    if (_throttleTimer != null) {
      _pendingRenderState = next;
      return;
    }
    if (_renderState.value == next) return;
    _commitRenderState(next);
    _throttleTimer = Timer(
      const Duration(milliseconds: BraunDotMatrixWave.minFrameIntervalMs),
      _flushThrottledRender,
    );
  }

  void _flushThrottledRender() {
    _throttleTimer = null;
    final pending = _pendingRenderState;
    _pendingRenderState = null;
    if (pending == null || !mounted) return;
    if (_renderState.value == pending) return;
    _commitRenderState(pending);
    _throttleTimer = Timer(
      const Duration(milliseconds: BraunDotMatrixWave.minFrameIntervalMs),
      _flushThrottledRender,
    );
  }

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    final lifecycle = WidgetsBinding.instance.lifecycleState;
    _appResumed = lifecycle == null || lifecycle == AppLifecycleState.resumed;
    _renderState = ValueNotifier<_DotMatrixRenderState>(_buildRenderState());
    _ticker = createTicker(_onTick);
  }

  void _onTick(Duration elapsed) {
    _phaseValue = (elapsed.inMilliseconds % 2400) / 2400.0;
    _scheduleRender(_buildRenderState(phaseOverride: _phaseValue));
  }

  void _syncTicker() {
    if (_canAnimate) {
      if (!_ticker.isActive) {
        _ticker.start();
      }
    } else {
      if (_ticker.isActive) {
        _ticker.stop();
      }
      _pendingRenderState = null;
      if (!_appResumed) {
        _cancelThrottle();
      }
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final resumed = state == AppLifecycleState.resumed;
    if (resumed != _appResumed) {
      _appResumed = resumed;
      _syncTicker();
    }
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _animationsDisabled = MediaQuery.disableAnimationsOf(context);
    _syncTicker();
  }

  @override
  void didUpdateWidget(BraunDotMatrixWave oldWidget) {
    super.didUpdateWidget(oldWidget);
    final scrubCancelled = !_canScrub && _scrubProgress != null;
    if (scrubCancelled) {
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
    _syncTicker();
    final discreteChange =
        scrubCancelled ||
        oldWidget.palette != widget.palette ||
        (oldWidget.state != widget.state &&
            widget.state != MusicPlaybackState.playing &&
            widget.state != MusicPlaybackState.generating);
    _scheduleRender(_buildRenderState(), immediate: discreteChange);
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _cancelThrottle();
    _ticker.dispose();
    _renderState.dispose();
    super.dispose();
  }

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
    _scrubProgress = next;
    // Continuous drag shares the exact same 34ms repaint throttle gate (<=30fps)
    // while keeping the timecode preview callback immediately responsive.
    _scheduleRender(_buildRenderState());
    widget.onScrubPreviewMs?.call(_msForNorm(next));
  }

  void _commitScrub() {
    if (!_canScrub) return;
    final target = _scrubProgress;
    _lastHapticCol = -1;
    setState(() => _scrubProgress = null);
    _scheduleRender(_buildRenderState(), immediate: true);
    widget.onScrubPreviewMs?.call(null);
    if (target != null) {
      widget.onSeekMs?.call(_msForNorm(target));
    }
  }

  void _cancelScrub() {
    if (_scrubProgress == null) return;
    _lastHapticCol = -1;
    setState(() => _scrubProgress = null);
    _scheduleRender(_buildRenderState(), immediate: true);
    widget.onScrubPreviewMs?.call(null);
  }

  @override
  Widget build(BuildContext context) {
    final displayProgress = (_scrubProgress ?? widget.progress).clamp(0.0, 1.0);

    return RepaintBoundary(
      key: const Key('music_dot_matrix_boundary'),
      child: LayoutBuilder(
        builder: (context, constraints) {
          final width = math.min(
            constraints.maxWidth.isFinite ? constraints.maxWidth : 300.0,
            312.0,
          );
          return Semantics(
            label: 'Audio waveform',
            slider: _canScrub,
            value: '${(displayProgress * 100).round()}%',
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
                child: ValueListenableBuilder<_DotMatrixRenderState>(
                  valueListenable: _renderState,
                  builder: (context, rs, _) => CustomPaint(
                    painter: _DotMatrixPainter(renderState: rs),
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
  const _DotMatrixPainter({required this.renderState});

  final _DotMatrixRenderState renderState;

  @override
  void paint(Canvas canvas, Size size) {
    final palette = renderState.palette;
    final phase = renderState.phase;
    final amplitude = renderState.amplitude;
    final progress = renderState.progress;
    final bufferedProgress = renderState.bufferedProgress;
    final state = renderState.state;
    final peaks = renderState.peaks;
    final isScrubbing = renderState.isScrubbing;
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
    final theta = phase * math.pi * 2;
    final hasPeaks = peaks.length >= 8;

    final activeScale = switch (state) {
      MusicPlaybackState.playing => 0.74 + amplitude.clamp(0.0, 1.0) * 0.26,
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

      double energy;
      if (hasPeaks) {
        final idx = (norm * (peaks.length - 1)).round().clamp(0, peaks.length - 1);
        final peak = peaks[idx].clamp(0.10, 1.0);
        final breath = state == MusicPlaybackState.playing
            ? (0.90 + 0.10 * math.sin(norm * 14.0 - theta * 2.0))
            : 1.0;
        energy = (peak * activeScale * breath).clamp(0.12, 1.0);
      } else {
        final harmonic = switch (state) {
          MusicPlaybackState.playing =>
            0.54 +
                0.28 * math.sin(norm * 15.0 - theta * 2.0) +
                0.18 * math.cos(norm * 25.0 + theta),
          MusicPlaybackState.generating =>
            0.34 +
                0.48 * math.pow(math.sin(norm * math.pi * 2.0 - theta), 2.0),
          _ =>
            0.46 +
                0.28 * math.sin(norm * 12.0 + 0.5) +
                0.16 * math.cos(norm * 21.0 - 0.4),
        };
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
          final radius = maxDotR * (0.78 + 0.22 * (1.0 - rowDist / (midRow + 0.5)));
          if (state == MusicPlaybackState.generating) {
            final shimmer = 0.28 + 0.52 * (1.0 - (norm - phase).abs().clamp(0.0, 1.0));
            playedPaint.color = palette.accent.withValues(alpha: shimmer);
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
  bool shouldRepaint(_DotMatrixPainter old) => old.renderState != renderState;
}
