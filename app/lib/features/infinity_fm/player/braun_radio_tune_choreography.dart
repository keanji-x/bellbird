import 'dart:math' as math;

import 'package:flutter/scheduler.dart' show Ticker;
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/braun_primitives.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/l10n/app_strings.dart';
import '../studio/fm_station_store.dart';

/// Immutable quantized render frame passed to [BraunRadioTuneChoreographyPainter].
@immutable
class TuneChoreographyFrame {
  const TuneChoreographyFrame({
    required this.introProgress,
    this.breathePhase = 0.0,
  });

  /// One-shot intro timeline in `[0.0, 1.0]`:
  /// - `0.00–0.30`: Act I Band Sweep
  /// - `0.30–0.46`: Act II Damped Lock & Window Fold
  /// - `0.44–0.62`: Act IIb 1.2px Carrier Hairline
  /// - `0.55–1.00`: Act III Monochromatic Radial Bloom
  /// Once this reaches `1.0`, it stays pinned at `1.0` forever during playback hold.
  final double introProgress;

  /// Continuous seamless post-bloom breathing phase wrapping smoothly `0 → 2π`
  /// with zero jump back to Act I/IIb.
  final double breathePhase;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TuneChoreographyFrame &&
          other.introProgress == introProgress &&
          other.breathePhase == breathePhase;

  @override
  int get hashCode => Object.hash(introProgress, breathePhase);
}

/// 4-act continuous analog radio tuning choreography (Wave 7A R1 / Step 2B).
///
/// Strictly lives outside `core/design/` and enforces aggressive power bounds:
/// - Single localized [RepaintBoundary] backed by a strictly quantized `>= 70ms`
///   (`<= 14.3 fps`) `ValueNotifier<TuneChoreographyFrame>` with ZERO bypasses;
/// - One-shot intro `0.0 → 1.0` (~4.8s) followed by continuous seamless radial
///   standing-wave luminance breathing (`breathePhase` `0 → 2π`) so long NPU
///   cold loads never shrink back or flash Act I/IIb again;
/// - Immediately stops ticking (`0 fps`) the millisecond [active] becomes `false`,
///   when `MediaQuery.disableAnimationsOf(context)` is `true`, or on dispose.
class BraunRadioTuneChoreography extends StatefulWidget {
  const BraunRadioTuneChoreography({
    super.key,
    required this.palette,
    required this.targetFrequencyMhz,
    this.fromFrequencyMhz,
    this.active = true,
    this.startInBreathing = false,
    this.height = 156,
    this.onWriteSong,
    this.isFirstTime = false,
    this.onSkip,
    @visibleForTesting this.initialProgress,
    @visibleForTesting this.initialBreathePhase = 0.0,
  });

  /// Duration of the one-shot Act I → Act III bloom intro.
  static const Duration cycleDuration = Duration(milliseconds: 4800);

  /// Period of one seamless post-bloom radial luminance breath cycle (`0 → 2π`).
  static const int breathePeriodMs = 3200;

  /// Strict minimum interval between repaints on every tick in microseconds (`<= 14.3 fps`).
  static const int minFrameIntervalUs = 70000;

  final MorandiPalette palette;
  final double targetFrequencyMhz;
  final double? fromFrequencyMhz;
  final bool active;

  /// When `true`, skips Acts I–IIb and starts directly in continuous calm
  /// Act III monochromatic radial dot-matrix breathing (`introProgress = 1.0`)
  /// using the exact same `>= 70ms` (`<= 14.3fps`) gate and `0fps` stop rules.
  final bool startInBreathing;

  final double height;
  final VoidCallback? onWriteSong;
  final bool isFirstTime;
  final VoidCallback? onSkip;

  /// Optional test hook allowing deterministic static painting at a fixed
  /// `introProgress` in `[0.0, 1.0]`.
  final double? initialProgress;

  /// Optional test hook pairing with [initialProgress] to inspect Act III
  /// post-bloom breathing statically.
  final double initialBreathePhase;

  @override
  State<BraunRadioTuneChoreography> createState() =>
      BraunRadioTuneChoreographyState();
}

@visibleForTesting
class BraunRadioTuneChoreographyState extends State<BraunRadioTuneChoreography>
    with SingleTickerProviderStateMixin {
  late final Ticker _ticker;
  late final ValueNotifier<TuneChoreographyFrame> _frameNotifier;
  int _lastRepaintElapsedUs = -1;
  bool _reduceMotion = false;
  int _repaintCount = 0;

  /// Whether the internal ticker is currently running (`false` guarantees `0 fps`).
  bool get isTicking => _ticker.isActive;

  /// Current quantized intro progress rendered by the painter (`[0.0, 1.0]`).
  double get currentProgress => _frameNotifier.value.introProgress;

  /// Current quantized seamless post-bloom breathing phase (`[0, 2π)`).
  double get currentBreathePhase => _frameNotifier.value.breathePhase;

  /// Total number of quantized repaint frames emitted during the current run.
  int get repaintCount => _repaintCount;

  /// Exposes the quantized frame notifier for strict throttle tests.
  ValueNotifier<TuneChoreographyFrame> get frameNotifier => _frameNotifier;

  double get _resolvedFromFreq {
    final from = widget.fromFrequencyMhz;
    final target = widget.targetFrequencyMhz.clamp(
      FmStationStore.minFrequencyMhz,
      FmStationStore.maxFrequencyMhz,
    );
    if (from != null && (from - target).abs() >= 0.4) {
      return from.clamp(
        FmStationStore.minFrequencyMhz,
        FmStationStore.maxFrequencyMhz,
      );
    }
    return target >= 96.0
        ? (target - 6.8).clamp(
            FmStationStore.minFrequencyMhz,
            FmStationStore.maxFrequencyMhz,
          )
        : (target + 6.8).clamp(
            FmStationStore.minFrequencyMhz,
            FmStationStore.maxFrequencyMhz,
          );
  }

  @override
  void initState() {
    super.initState();
    _frameNotifier = ValueNotifier<TuneChoreographyFrame>(
      TuneChoreographyFrame(
        introProgress: widget.initialProgress != null
            ? widget.initialProgress!.clamp(0.0, 1.0)
            : (widget.startInBreathing ? 1.0 : 0.0),
        breathePhase: widget.initialBreathePhase,
      ),
    );
    _ticker = createTicker(_handleTick);
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _reduceMotion = MediaQuery.disableAnimationsOf(context);
    _syncPlaybackState();
  }

  @override
  void didUpdateWidget(BraunRadioTuneChoreography oldWidget) {
    super.didUpdateWidget(oldWidget);
    if ((widget.initialProgress != oldWidget.initialProgress ||
            widget.initialBreathePhase != oldWidget.initialBreathePhase) &&
        widget.initialProgress != null) {
      _frameNotifier.value = TuneChoreographyFrame(
        introProgress: widget.initialProgress!.clamp(0.0, 1.0),
        breathePhase: widget.initialBreathePhase,
      );
    }
    if (widget.startInBreathing != oldWidget.startInBreathing) {
      _stopTicker();
      _lastRepaintElapsedUs = -1;
      _repaintCount = 0;
      if (widget.initialProgress == null) {
        _frameNotifier.value = TuneChoreographyFrame(
          introProgress: widget.startInBreathing ? 1.0 : 0.0,
          breathePhase: widget.initialBreathePhase,
        );
      }
      _syncPlaybackState();
      return;
    }
    if (widget.targetFrequencyMhz != oldWidget.targetFrequencyMhz ||
        widget.fromFrequencyMhz != oldWidget.fromFrequencyMhz) {
      _stopTicker();
      _lastRepaintElapsedUs = -1;
      _repaintCount = 0;
      if (widget.active && !_reduceMotion && widget.initialProgress == null) {
        _frameNotifier.value = TuneChoreographyFrame(
          introProgress: widget.startInBreathing ? 1.0 : 0.0,
          breathePhase: widget.initialBreathePhase,
        );
        _ticker.start();
      }
      return;
    }
    if (widget.active != oldWidget.active ||
        widget.initialProgress != oldWidget.initialProgress) {
      _syncPlaybackState();
    }
  }

  void _stopTicker() {
    if (_ticker.isActive) {
      _ticker.stop();
    }
  }

  void _syncPlaybackState() {
    final shouldAnimate =
        widget.active && !_reduceMotion && widget.initialProgress == null;
    if (!shouldAnimate) {
      _stopTicker();
      if (_reduceMotion && widget.active && widget.initialProgress == null) {
        _frameNotifier.value = const TuneChoreographyFrame(
          introProgress: 1.0,
          breathePhase: 0.0,
        );
      }
      return;
    }
    if (!_ticker.isActive) {
      _lastRepaintElapsedUs = -1;
      _ticker.start();
    }
  }

  /// Processes a frame tick with a strict, bypass-free `>= 70ms` quantization gate.
  @visibleForTesting
  void handleTickForTest(Duration elapsed) => _handleTick(elapsed);

  void _handleTick(Duration elapsed) {
    if (!widget.active || _reduceMotion || widget.initialProgress != null) {
      _stopTicker();
      return;
    }
    final elapsedUs = elapsed.inMicroseconds;
    // Strict >= 70000us (<= 14.3 fps) quantization gate on EVERY frame — no ms rounding or bypasses.
    if (_lastRepaintElapsedUs >= 0 &&
        elapsedUs - _lastRepaintElapsedUs <
            BraunRadioTuneChoreography.minFrameIntervalUs) {
      return;
    }
    _lastRepaintElapsedUs = elapsedUs;
    _repaintCount++;

    final introUs = BraunRadioTuneChoreography.cycleDuration.inMicroseconds;
    final breathePeriodUs = BraunRadioTuneChoreography.breathePeriodMs * 1000;
    if (widget.startInBreathing) {
      final breathe =
          ((elapsedUs / breathePeriodUs) * (math.pi * 2.0)) % (math.pi * 2.0);
      _frameNotifier.value = TuneChoreographyFrame(
        introProgress: 1.0,
        breathePhase: breathe,
      );
      return;
    }
    final intro = (elapsedUs / introUs).clamp(0.0, 1.0);
    // Keep angular velocity smooth through t = 1.0 into continuous 0 -> 2π breathing.
    final bloomStartUs = introUs * 0.55;
    final double rawPhase = elapsedUs >= bloomStartUs
        ? ((elapsedUs - introUs) / breathePeriodUs) * (math.pi * 2.0)
        : 0.0;
    final breathe = rawPhase >= 0.0
        ? rawPhase % (math.pi * 2.0)
        : ((rawPhase % (math.pi * 2.0)) + math.pi * 2.0) % (math.pi * 2.0);

    _frameNotifier.value = TuneChoreographyFrame(
      introProgress: intro,
      breathePhase: breathe,
    );
  }

  @override
  void dispose() {
    _stopTicker();
    _ticker.dispose();
    _frameNotifier.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final showWriteSong = widget.onWriteSong != null;
    final showSkip = !widget.isFirstTime && widget.onSkip != null;
    final fontFamily = DefaultTextStyle.of(context).style.fontFamily;

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        RepaintBoundary(
          key: const Key('radio_tune_choreography_boundary'),
          child: SizedBox(
            height: widget.height,
            width: double.infinity,
            child: CustomPaint(
              key: const Key('radio_tune_choreography_paint'),
              painter: BraunRadioTuneChoreographyPainter(
                palette: pal,
                fromFrequencyMhz: _resolvedFromFreq,
                targetFrequencyMhz: widget.targetFrequencyMhz.clamp(
                  FmStationStore.minFrequencyMhz,
                  FmStationStore.maxFrequencyMhz,
                ),
                frameListenable: _frameNotifier,
                staticProgress: widget.initialProgress,
                staticBreathePhase: widget.initialBreathePhase,
                fontFamily: fontFamily,
              ),
            ),
          ),
        ),
        if (showWriteSong) ...[
          const SizedBox(height: 18),
          BraunPrimaryButton(
            palette: pal,
            buttonKey: const Key('radio_tuning_write_song_btn'),
            label: s.radioTuningWriteSongAction,
            onPressed: () {
              HapticFeedback.selectionClick();
              widget.onWriteSong!();
            },
            secondaryLinkLabel: showSkip ? '${s.radioTuningSkipAction} ›' : null,
            secondaryLinkKey: showSkip
                ? const Key('radio_tuning_skip_btn')
                : null,
            onSecondaryLink: showSkip
                ? () {
                    HapticFeedback.selectionClick();
                    widget.onSkip!();
                  }
                : null,
          ),
        ] else if (showSkip) ...[
          const SizedBox(height: 10),
          Center(
            child: Semantics(
              button: true,
              label: s.radioTuningSkipAction,
              child: InkWell(
                key: const Key('radio_tuning_skip_btn'),
                borderRadius: BorderRadius.circular(8),
                onTap: () {
                  HapticFeedback.selectionClick();
                  widget.onSkip!();
                },
                child: ConstrainedBox(
                  constraints: const BoxConstraints(minHeight: 44),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 14,
                      vertical: 8,
                    ),
                    child: Center(
                      widthFactor: 1.0,
                      heightFactor: 1.0,
                      child: Text(
                        '${s.radioTuningSkipAction} ›',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          color: pal.iconMuted,
                          fontSize: 13,
                          fontWeight: FontWeight.w500,
                          decoration: TextDecoration.none,
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ],
      ],
    );
  }
}

/// CustomPainter implementing all 4 continuous physical acts of analog tuning:
/// - Act I   (`0.00–0.30`): Band sweep across optical glass vernier window
/// - Act II  (`0.30–0.46`): Damped lock + window fold into `1.2px` hairline
/// - Act IIb (`0.44–0.62`): `1.2px` carrier static filtering into calm sine wave
/// - Act III (`0.55–1.00`): Strictly monochromatic radial acoustic bloom across
///   uniform-diameter `9×25` perforated anodized-aluminum matrix, then pinned
///   at full matrix while [breathePhase] pulses smoothly `0 → 2π`.
class BraunRadioTuneChoreographyPainter extends CustomPainter {
  BraunRadioTuneChoreographyPainter({
    required this.palette,
    required this.fromFrequencyMhz,
    required this.targetFrequencyMhz,
    ValueNotifier<TuneChoreographyFrame>? frameListenable,
    this.staticProgress,
    this.staticBreathePhase = 0.0,
    this.fontFamily,
  }) : _frameListenable = frameListenable,
       super(repaint: frameListenable);

  static const int grilleRows = 9;
  static const int grilleCols = 25;
  static const double carrierStrokeWidth = 1.2;
  static const List<double> _officialFreqs = [
    88.4,
    91.8,
    95.2,
    98.6,
    102.0,
    104.8,
    107.4,
  ];
  static const List<FontFeature> _tabularNums = [FontFeature.tabularFigures()];

  final MorandiPalette palette;
  final double fromFrequencyMhz;
  final double targetFrequencyMhz;
  final ValueNotifier<TuneChoreographyFrame>? _frameListenable;
  final double? staticProgress;
  final double staticBreathePhase;
  final String? fontFamily;

  double get _t =>
      (staticProgress ?? _frameListenable?.value.introProgress ?? 0.0)
          .clamp(0.0, 1.0);

  double get _breathePhase => staticProgress != null
      ? staticBreathePhase
      : (_frameListenable?.value.breathePhase ?? 0.0);

  static double _smoothstep(double edge0, double edge1, double x) {
    final u = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
  }

  /// Damped approach from `0 -> 1` with authentic mechanical overshoot settling.
  static double _dampedLock(double u) {
    final cu = u.clamp(0.0, 1.0);
    if (cu >= 1.0) return 1.0;
    return 1.0 - math.exp(-5.4 * cu) * math.cos(cu * math.pi * 2.6);
  }

  @override
  void paint(Canvas canvas, Size size) {
    if (size.width <= 0 || size.height <= 0) return;
    final t = _t;
    final cx = size.width * 0.5;
    final cy = size.height * 0.56;

    // Act I -> II frequency sweep & damped lock
    final sweepU = (t / 0.34).clamp(0.0, 1.0);
    final lockFactor = t <= 0.34 ? _dampedLock(sweepU) : 1.0;
    final currentFreq =
        (fromFrequencyMhz + (targetFrequencyMhz - fromFrequencyMhz) * lockFactor)
            .clamp(
              FmStationStore.minFrequencyMhz - 0.6,
              FmStationStore.maxFrequencyMhz + 0.6,
            );

    // Window fold visibility (`1.0` open in Act I -> `0.0` hairline at t=0.46)
    final foldU = _smoothstep(0.30, 0.46, t);
    final windowAlpha = 1.0 - _smoothstep(0.42, 0.48, t);
    if (windowAlpha > 0.01) {
      _paintVernierAct(
        canvas,
        size,
        cx: cx,
        cy: cy,
        currentFreq: currentFreq,
        foldU: foldU,
        alpha: windowAlpha,
        sweepGlow: 1.0 - _smoothstep(0.28, 0.40, t),
      );
    }

    // Act IIb 1.2px carrier hairline (`0.41 -> 0.78`, never re-appears once t >= 0.80)
    final carrierIn = _smoothstep(0.41, 0.47, t);
    final carrierOut = 1.0 - _smoothstep(0.64, 0.80, t);
    final carrierAlpha = carrierIn * carrierOut;
    if (carrierAlpha > 0.01) {
      final staticNoiseAmount = 1.0 - _smoothstep(0.45, 0.58, t);
      _paintCarrierWave(
        canvas,
        size,
        cy: cy,
        t: t,
        staticAmount: staticNoiseAmount,
        alpha: carrierAlpha,
      );
    }

    // Act III strictly monochromatic uniform-diameter 9×25 perforated dot matrix
    final bloomIn = _smoothstep(0.55, 0.62, t);
    if (bloomIn > 0.01) {
      _paintAcousticBloom(
        canvas,
        size,
        cx: cx,
        cy: cy,
        t: t,
        breathePhase: _breathePhase,
      );
    }
  }

  void _paintVernierAct(
    Canvas canvas,
    Size size, {
    required double cx,
    required double cy,
    required double currentFreq,
    required double foldU,
    required double alpha,
    required double sweepGlow,
  }) {
    final pal = palette;

    // 1. Big sculptural tabular frequency readout rising & fading out on fold
    final readoutAlpha = (alpha * (1.0 - _smoothstep(0.30, 0.42, _t))).clamp(
      0.0,
      1.0,
    );
    if (readoutAlpha > 0.01) {
      final lift = _smoothstep(0.30, 0.43, _t) * 16.0;
      final label = '${currentFreq.toStringAsFixed(1)} MHz';
      final tp = TextPainter(
        text: TextSpan(
          text: label,
          style: TextStyle(
            color: pal.ink.withValues(alpha: readoutAlpha),
            fontSize: 34,
            fontWeight: FontWeight.w700,
            letterSpacing: -0.8,
            fontFamily: fontFamily,
            fontFeatures: _tabularNums,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      tp.paint(canvas, Offset(cx - tp.width / 2, math.max(2.0, cy - 78.0 - lift)));
    }

    // 2. Recessed optical glass vernier window compressing into a 1.2px hairline
    final winW = math.min(size.width, 312.0) * (1.0 - foldU * 0.06);
    const openH = 52.0;
    final winH = openH + (carrierStrokeWidth - openH) * foldU;
    final rect = Rect.fromCenter(
      center: Offset(cx, cy),
      width: winW,
      height: math.max(carrierStrokeWidth, winH),
    );
    final rrect = RRect.fromRectAndRadius(
      rect,
      Radius.circular(math.max(1.0, 10.0 * (1.0 - foldU))),
    );

    canvas.save();
    canvas.clipRRect(rrect);

    canvas.drawRect(
      rect,
      Paint()
        ..shader = LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [
            pal.dialBedTop.withValues(alpha: alpha),
            pal.dialBedMid.withValues(alpha: alpha),
            pal.dialBedBot.withValues(alpha: alpha),
          ],
        ).createShader(rect),
    );

    if (foldU < 0.88) {
      const pxPerMhz = 24.0;
      final tickAlpha = (alpha * (1.0 - foldU)).clamp(0.0, 1.0);
      final minVis = (currentFreq - winW / (2 * pxPerMhz) - 0.6).floorToDouble();
      final maxVis = (currentFreq + winW / (2 * pxPerMhz) + 0.6).ceilToDouble();

      final tickPaint = Paint()..strokeCap = StrokeCap.round;
      for (var step = (minVis * 5).round(); step <= (maxVis * 5).round(); step++) {
        final f = step / 5.0;
        if (f < FmStationStore.minFrequencyMhz - 0.5 ||
            f > FmStationStore.maxFrequencyMhz + 0.5) {
          continue;
        }
        final x = cx + (f - currentFreq) * pxPerMhz;
        if (x < rect.left - 2 || x > rect.right + 2) continue;
        final isMajor = step % 10 == 0;
        final isMid = !isMajor && step % 5 == 0;
        final hh = (isMajor ? 11.0 : (isMid ? 7.0 : 4.0)) * (1.0 - foldU * 0.7);
        tickPaint
          ..color = pal.dialInk.withValues(
            alpha: (isMajor ? 0.66 : (isMid ? 0.36 : 0.20)) * tickAlpha,
          )
          ..strokeWidth = isMajor ? 1.15 : 0.8;
        canvas.drawLine(Offset(x, cy - hh), Offset(x, cy + hh), tickPaint);
      }

      for (final stFreq in _officialFreqs) {
        final x = cx + (stFreq - currentFreq) * pxPerMhz;
        if (x < rect.left - 6 || x > rect.right + 6) continue;
        final dist = (stFreq - currentFreq).abs();
        final glint = (1.0 - (dist / 0.9).clamp(0.0, 1.0)) * sweepGlow;
        canvas.drawCircle(
          Offset(x, cy + winH * 0.30),
          2.1 + glint * 1.4,
          Paint()
            ..color = Color.lerp(
              pal.dialInk.withValues(alpha: 0.45 * tickAlpha),
              pal.dialNeedle.withValues(alpha: tickAlpha),
              glint,
            )!,
        );
      }

      // Subtle chromatic dispersion behind center needle
      canvas.drawLine(
        Offset(cx - 1.5, rect.top + 3),
        Offset(cx - 1.5, rect.bottom - 3),
        Paint()
          ..color = pal.dispCool.withValues(alpha: 0.38 * tickAlpha)
          ..strokeWidth = 2.6
          ..strokeCap = StrokeCap.round,
      );
      canvas.drawLine(
        Offset(cx + 1.5, rect.top + 3),
        Offset(cx + 1.5, rect.bottom - 3),
        Paint()
          ..color = pal.dispWarm.withValues(alpha: 0.32 * tickAlpha)
          ..strokeWidth = 2.6
          ..strokeCap = StrokeCap.round,
      );

      canvas.drawLine(
        Offset(cx, rect.top + 2),
        Offset(cx, rect.bottom - 2),
        Paint()
          ..color = pal.dialNeedle.withValues(alpha: tickAlpha)
          ..strokeWidth = 1.7
          ..strokeCap = StrokeCap.round,
      );
    } else {
      // Exact 1.2px horizontal seam handoff into Act IIb carrier hairline
      canvas.drawLine(
        Offset(rect.left, cy),
        Offset(rect.right, cy),
        Paint()
          ..color = pal.ink.withValues(alpha: alpha)
          ..strokeWidth = carrierStrokeWidth,
      );
    }

    canvas.restore();

    if (foldU < 0.92) {
      canvas.drawRRect(
        rrect,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 0.9
          ..color = pal.ink.withValues(alpha: (pal.isLight ? 0.24 : 0.20) * alpha),
      );
    }
  }

  void _paintCarrierWave(
    Canvas canvas,
    Size size, {
    required double cy,
    required double t,
    required double staticAmount,
    required double alpha,
  }) {
    final pal = palette;
    final halfW = math.min(size.width, 312.0) * 0.5;
    final left = size.width * 0.5 - halfW;
    final width = halfW * 2.0;
    const samples = 96;
    final path = Path();
    final phase = t * 18.0;

    for (var i = 0; i <= samples; i++) {
      final u = i / samples;
      final x = left + u * width;
      final env = math.sin(u * math.pi);
      final sine =
          math.sin(u * math.pi * 6.0 - phase) *
          8.5 *
          (1.0 - staticAmount * 0.45);
      final noise =
          (math.sin(u * 83.0 + phase * 3.1) * 0.55 +
              math.cos(u * 149.0 - phase * 4.7) * 0.45) *
          10.0 *
          staticAmount;
      final y = cy + (sine + noise) * env;
      if (i == 0) {
        path.moveTo(x, y);
      } else {
        path.lineTo(x, y);
      }
    }

    // Soft monochrome optical glow halo
    canvas.drawPath(
      path,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3.4
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round
        ..color = pal.ink.withValues(alpha: 0.14 * alpha),
    );
    // Crisp exact 1.2px Swiss oscilloscope carrier hairline
    canvas.drawPath(
      path,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = carrierStrokeWidth
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round
        ..color = pal.ink.withValues(alpha: 0.94 * alpha),
    );
  }

  /// Strictly monochromatic uniform-diameter `9×25` perforated anodized-aluminum
  /// acoustic matrix (`pal.ink` luminance wave only — zero dual-color mixing).
  void _paintAcousticBloom(
    Canvas canvas,
    Size size, {
    required double cx,
    required double cy,
    required double t,
    required double breathePhase,
  }) {
    final pal = palette;
    final waveW = math.min(size.width, 312.0);
    final waveH = math.min(size.height * 0.68, 98.0);
    final left = cx - waveW * 0.5;
    final top = cy - waveH * 0.5;
    final colStep = waveW / (grilleCols - 1);
    final rowStep = waveH / (grilleRows - 1);
    // Uniform perforation diameter matching anodized-aluminum Braun hardware
    final dotRadius = math.min(colStep * 0.27, rowStep * 0.27).clamp(1.7, 2.5);

    final bloomU = ((t - 0.55) / 0.45).clamp(0.0, 1.0);
    // Once intro completes (bloomU == 1.0), wavefront stays fully open forever.
    final frontRadius = bloomU >= 1.0 ? 2.0 : bloomU * 1.38;
    final minAlpha = pal.isLight ? 0.12 : 0.10;
    final peakDelta = pal.isLight ? 0.64 : 0.78;

    final paint = Paint()..style = PaintingStyle.fill;
    for (var r = 0; r < grilleRows; r++) {
      final y = top + r * rowStep;
      final ny = ((r / (grilleRows - 1)) - 0.5) * 2.0;
      for (var c = 0; c < grilleCols; c++) {
        final x = left + c * colStep;
        final nx = ((c / (grilleCols - 1)) - 0.5) * 2.0;
        final dist = math.sqrt(nx * nx + ny * ny * 0.72);

        final wake = bloomU >= 1.0
            ? 1.0
            : _smoothstep(frontRadius + 0.08, frontRadius - 0.14, dist);
        if (wake <= 0.01) continue;

        final ringWave = 0.5 + 0.5 * math.cos((dist * 6.4) - breathePhase);
        final falloff = (1.0 - dist * 0.26).clamp(0.32, 1.0);
        final crest = (0.28 + 0.72 * ringWave) * falloff;
        final alpha = (minAlpha + peakDelta * crest) * wake;
        paint.color = pal.ink.withValues(alpha: alpha.clamp(0.0, 0.90));
        canvas.drawCircle(Offset(x, y), dotRadius, paint);
      }
    }
  }

  @override
  bool shouldRepaint(BraunRadioTuneChoreographyPainter old) =>
      old.palette != palette ||
      old.fromFrequencyMhz != fromFrequencyMhz ||
      old.targetFrequencyMhz != targetFrequencyMhz ||
      old.staticProgress != staticProgress ||
      old.staticBreathePhase != staticBreathePhase ||
      old.fontFamily != fontFamily;
}
