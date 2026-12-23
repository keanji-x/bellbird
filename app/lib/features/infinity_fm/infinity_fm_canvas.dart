import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/morandi_palettes.dart';
import '../../core/l10n/app_strings.dart';
import 'infinity_fm_view_state.dart';
import 'lyrics_notebook.dart';
import 'music_radio_models.dart';

export 'infinity_fm_controls.dart';
export 'infinity_fm_view_state.dart';

/// Main Infinity FM stage: geometric Braun fine-line waveform, tabular timecode,
/// concise music theory line, optional lyric preview, and clean single-line
/// playback / 3-step generation status (zero clutter dots, zero mode toggles).
class InfinityFmCanvas extends StatefulWidget {
  const InfinityFmCanvas({
    super.key,
    required this.palette,
    required this.viewState,
    required this.onOpenTune,
  });

  final MorandiPalette palette;
  final InfinityFmViewState viewState;
  final VoidCallback onOpenTune;

  @override
  State<InfinityFmCanvas> createState() => _InfinityFmCanvasState();
}

class _InfinityFmCanvasState extends State<InfinityFmCanvas>
    with SingleTickerProviderStateMixin {
  late final AnimationController _phaseCtrl;

  InfinityFmViewState get _vs => widget.viewState;

  @override
  void initState() {
    super.initState();
    _phaseCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 2400),
    );
  }

  bool get _shouldAnimate =>
      _vs.state == MusicPlaybackState.playing ||
      _vs.state == MusicPlaybackState.generating;

  void _syncTicker(bool animationsDisabled) {
    if (_shouldAnimate && !animationsDisabled) {
      if (!_phaseCtrl.isAnimating) {
        _phaseCtrl.repeat();
      }
    } else if (_phaseCtrl.isAnimating) {
      _phaseCtrl.stop();
    }
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _syncTicker(MediaQuery.disableAnimationsOf(context));
  }

  @override
  void didUpdateWidget(InfinityFmCanvas oldWidget) {
    super.didUpdateWidget(oldWidget);
    _syncTicker(MediaQuery.disableAnimationsOf(context));
  }

  @override
  void dispose() {
    _phaseCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final hasRealDuration = _vs.playingFavoriteId != null && _vs.durationMs > 0;
    final totalMs = hasRealDuration ? _vs.durationMs : 0;
    final waveTotalMs = _vs.durationMs > 0
        ? _vs.durationMs
        : (_vs.tune.effectiveDurationSecs * 1000).round();
    final posMs = waveTotalMs > 0 ? _vs.positionMs.clamp(0, waveTotalMs) : 0;
    final progress = waveTotalMs > 0
        ? (posMs / waveTotalMs).clamp(0.0, 1.0)
        : 0.0;
    final timecodeLabel = hasRealDuration
        ? '${formatRadioTimecode(posMs)} / ${formatRadioTimecode(totalMs)}'
        : formatRadioTimecode(posMs);
    final effectiveLyrics = _vs.tune.effectiveLyrics;
    final showLyrics = effectiveLyrics.isNotEmpty;
    final metaText =
        '${_vs.tune.effectiveBpm} BPM · ${_vs.tune.effectiveKeyscale}'
        '${_vs.segmentsPlayed > 0 && _vs.playingFavoriteId == null ? ' · ${s.radioTotalSegments(_vs.segmentsPlayed)}' : ''}';

    return LayoutBuilder(
      builder: (context, constraints) {
        final compact = constraints.maxHeight < 260;
        final waveHeight = compact ? 84.0 : 124.0;
        return Center(
          key: const Key('music_canvas_slot'),
          child: SingleChildScrollView(
            padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 8),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.center,
              children: [
                // Geometric Braun fine-line waveform
                RepaintBoundary(
                  child: AnimatedBuilder(
                    animation: _phaseCtrl,
                    builder: (context, _) => SizedBox(
                      width: double.infinity,
                      height: waveHeight,
                      child: CustomPaint(
                        painter: _BraunWaveformPainter(
                          palette: pal,
                          phase: _phaseCtrl.value,
                          amplitude: _vs.amplitude,
                          progress: progress,
                          state: _vs.state,
                          bufferedNext: _vs.bufferedNext,
                        ),
                      ),
                    ),
                  ),
                ),
                SizedBox(height: compact ? 14 : 22),
                // Tabular timecode readout (never exposes hardcoded 00:28 total on live radio)
                Text(
                  timecodeLabel,
                  key: const Key('music_timecode_text'),
                  maxLines: 1,
                  style: TextStyle(
                    color: pal.ink,
                    fontSize: compact ? 22 : 28,
                    fontWeight: FontWeight.w400,
                    letterSpacing: 1.2,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
                const SizedBox(height: 6),
                // Concise musical metadata (tappable to tune, >=48dp target)
                GestureDetector(
                  behavior: HitTestBehavior.opaque,
                  onTap: () {
                    HapticFeedback.selectionClick();
                    widget.onOpenTune();
                  },
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(
                      minWidth: 48,
                      minHeight: 48,
                    ),
                    child: Center(
                      child: Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 8),
                        child: Text(
                          metaText,
                          key: const Key('music_meta_text'),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          textAlign: TextAlign.center,
                          style: TextStyle(
                            color: pal.inkSecondary.withValues(alpha: 0.86),
                            fontSize: 12.5,
                            letterSpacing: 0.35,
                            fontFeatures: const [FontFeature.tabularFigures()],
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
                if (showLyrics && !compact) ...[
                  GestureDetector(
                    behavior: HitTestBehavior.opaque,
                    onTap: () {
                      HapticFeedback.selectionClick();
                      widget.onOpenTune();
                    },
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(
                        minWidth: 48,
                        minHeight: 48,
                        maxWidth: 280,
                      ),
                      child: Center(
                        child: Text(
                          stripLyricStructureTags(effectiveLyrics),
                          key: const Key('music_lyrics_preview'),
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          textAlign: TextAlign.center,
                          style: TextStyle(
                            color: pal.inkSecondary.withValues(alpha: 0.68),
                            fontSize: 12.5,
                            height: 1.5,
                            fontStyle: FontStyle.italic,
                          ),
                        ),
                      ),
                    ),
                  ),
                ],
                SizedBox(height: compact ? 14 : 22),
                // Thin architectural hairline above status band
                SizedBox(
                  width: 44,
                  child: Divider(
                    height: 1,
                    thickness: 0.8,
                    color: pal.ink.withValues(alpha: 0.16),
                  ),
                ),
                const SizedBox(height: 12),
                _buildStatusBand(s, pal),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _buildStatusBand(AppStrings s, MorandiPalette pal) {
    if (_vs.savedBannerActive) {
      return Semantics(
        liveRegion: true,
        child: Text(
          s.radioStatusSavedClip,
          key: const Key('music_saved_banner'),
          textAlign: TextAlign.center,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            color: pal.accent,
            fontSize: 12.5,
            fontWeight: FontWeight.w500,
            letterSpacing: 0.2,
          ),
        ),
      );
    }
    if (_vs.saveFailedBanner) {
      return Semantics(
        liveRegion: true,
        child: Text(
          s.radioStatusSaveFailed,
          key: const Key('music_save_failed_banner'),
          textAlign: TextAlign.center,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            color: pal.inkSecondary,
            fontSize: 12.5,
            letterSpacing: 0.2,
          ),
        ),
      );
    }

    final showPrebufferStepper =
        _vs.waitingForLatePrebuffer &&
        (_vs.state == MusicPlaybackState.idle ||
            _vs.state == MusicPlaybackState.generating) &&
        _vs.prebufferStage != MusicGenStage.none;
    if (showPrebufferStepper) {
      return _buildStageStepper(
        s,
        pal,
        stage: _vs.prebufferStage,
        stageCurrent: _vs.prebufferStageCurrent,
        stageTotal: _vs.prebufferStageTotal,
      );
    }

    switch (_vs.state) {
      case MusicPlaybackState.generating:
        return _buildStageStepper(
          s,
          pal,
          stage: _vs.stage,
          stageCurrent: _vs.stageCurrent,
          stageTotal: _vs.stageTotal,
        );
      case MusicPlaybackState.playing:
        final thermalHint = _vs.thermalLevel == 'critical'
            ? s.radioThermalCriticalHint
            : _vs.thermalLevel == 'severe'
            ? s.radioThermalSevereHint
            : null;
        final isThermalDegraded = thermalHint != null && _vs.playingFavoriteId == null;
        final bufferedSecs = (_vs.bufferedMs > 0
                ? _vs.bufferedMs / 1000
                : _vs.tune.effectiveDurationSecs)
            .round();
        final text = _vs.playingFavoriteId != null
            ? s.radioStatusPlayingFavorite
            : isThermalDegraded
            ? thermalHint
            : _vs.bufferedNext
            ? (_vs.rollingContinuation
                  ? s.radioStatusRollingBuffered(bufferedSecs)
                  : s.radioStatusPlayingBuffered(bufferedSecs))
            : (_vs.rollingContinuation
                  ? s.radioStatusRollingPreparing
                  : s.radioStatusPlayingPreparing);
        return Semantics(
          liveRegion: true,
          child: Text(
            text,
            key: Key(
              isThermalDegraded ? 'music_thermal_hint' : 'music_status_text',
            ),
            textAlign: TextAlign.center,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: TextStyle(
              color: isThermalDegraded
                  ? const Color(0xFFF3C99F)
                  : _vs.bufferedNext
                  ? pal.accent.withValues(alpha: 0.94)
                  : pal.inkSecondary.withValues(alpha: 0.90),
              fontSize: 12.5,
              fontWeight: _vs.bufferedNext && !isThermalDegraded
                  ? FontWeight.w500
                  : FontWeight.w400,
              letterSpacing: 0.25,
            ),
          ),
        );
      case MusicPlaybackState.paused:
        return Text(
          s.radioStatusPaused,
          key: const Key('music_status_text'),
          textAlign: TextAlign.center,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            color: pal.inkSecondary.withValues(alpha: 0.84),
            fontSize: 12.5,
            letterSpacing: 0.25,
          ),
        );
      case MusicPlaybackState.error:
        return Text(
          s.radioStatusError,
          key: const Key('music_status_text'),
          textAlign: TextAlign.center,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            color: const Color(0xFFF3B6A5),
            fontSize: 12.5,
            letterSpacing: 0.2,
          ),
        );
      case MusicPlaybackState.idle:
        return Text(
          s.radioStatusIdle,
          key: const Key('music_status_text'),
          textAlign: TextAlign.center,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            color: pal.inkSecondary.withValues(alpha: 0.80),
            fontSize: 12.5,
            letterSpacing: 0.25,
          ),
        );
    }
  }

  Widget _buildStageStepper(
    AppStrings s,
    MorandiPalette pal, {
    required MusicGenStage stage,
    required int stageCurrent,
    required int stageTotal,
  }) {
    final activeStep = stage.uiStepIndex.clamp(0, 2);
    final steps = [
      s.radioStageArrange,
      s.radioStageRender,
      s.radioStageDecode,
    ];
    final int? activePct = stageTotal > 0
        ? ((stageCurrent * 100) ~/ stageTotal).clamp(0, 100)
        : null;
    final showPct = activePct != null && activePct >= 1 && activePct <= 100;
    String stepLabel(int i) =>
        i == activeStep && showPct ? '${steps[i]} $activePct%' : steps[i];
    final labels = [for (int i = 0; i < steps.length; i++) stepLabel(i)];
    return Semantics(
      liveRegion: true,
      label: labels.join(' → '),
      child: FittedBox(
        key: const Key('music_stage_stepper'),
        fit: BoxFit.scaleDown,
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            for (int i = 0; i < steps.length; i++) ...[
              Text(
                labels[i],
                key: Key('music_stage_step_$i'),
                style: TextStyle(
                  fontSize: 12.5,
                  letterSpacing: 0.25,
                  fontFeatures: const [FontFeature.tabularFigures()],
                  fontWeight: i == activeStep
                      ? FontWeight.w600
                      : FontWeight.w400,
                  color: i == activeStep
                      ? pal.accent
                      : i < activeStep
                      ? pal.ink.withValues(alpha: 0.88)
                      : pal.inkSecondary.withValues(alpha: 0.44),
                ),
              ),
              if (i < steps.length - 1)
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 8),
                  child: Text(
                    '→',
                    style: TextStyle(
                      fontSize: 11.5,
                      color: pal.inkSecondary.withValues(alpha: 0.38),
                    ),
                  ),
                ),
            ],
          ],
        ),
      ),
    );
  }
}

class _BraunWaveformPainter extends CustomPainter {
  const _BraunWaveformPainter({
    required this.palette,
    required this.phase,
    required this.amplitude,
    required this.progress,
    required this.state,
    required this.bufferedNext,
  });

  final MorandiPalette palette;
  final double phase;
  final double amplitude;
  final double progress;
  final MusicPlaybackState state;
  final bool bufferedNext;

  static const int _barCount = 31;

  @override
  void paint(Canvas canvas, Size size) {
    final centerY = size.height / 2;
    final usableWidth = math.min(size.width, 300.0);
    final startX = (size.width - usableWidth) / 2;
    final step = usableWidth / (_barCount - 1);
    final maxHalfH = size.height * 0.42;
    final minHalfH = 2.6;

    // Subtle baseline ruler
    canvas.drawLine(
      Offset(startX, centerY),
      Offset(startX + usableWidth, centerY),
      Paint()
        ..color = palette.ink.withValues(alpha: 0.10)
        ..strokeWidth = 0.9,
    );

    final activeAmp = switch (state) {
      MusicPlaybackState.playing => 0.38 + amplitude.clamp(0.0, 1.0) * 0.62,
      MusicPlaybackState.generating => 0.30,
      MusicPlaybackState.paused => 0.22,
      MusicPlaybackState.error => 0.14,
      MusicPlaybackState.idle => 0.20,
    };

    final theta = phase * math.pi * 2;
    final paint = Paint()
      ..strokeWidth = 2.3
      ..strokeCap = StrokeCap.round;

    for (int i = 0; i < _barCount; i++) {
      final norm = i / (_barCount - 1);
      final x = startX + i * step;
      // Bell envelope tapering cleanly at outer edges.
      final distFromCenter = (norm - 0.5).abs() * 2.0;
      final envelope = math.pow(1.0 - distFromCenter * 0.86, 1.35).toDouble();

      // Deterministic multi-harmonic contour inspired by Dieter Rams acoustic grilles.
      final harmonic = switch (state) {
        MusicPlaybackState.playing =>
          0.52 +
              0.28 * math.sin(norm * 13.0 - theta * 2.0) +
              0.20 * math.cos(norm * 23.0 + theta * 1.0),
        MusicPlaybackState.generating =>
          0.35 +
              0.45 * math.pow(math.sin(norm * math.pi * 2.0 - theta), 2.0),
        _ =>
          0.42 +
              0.26 * math.sin(norm * 11.0 + 0.6) +
              0.14 * math.cos(norm * 19.0 - 0.4),
      };

      final halfH =
          (minHalfH + (maxHalfH - minHalfH) * envelope * activeAmp * harmonic)
              .clamp(minHalfH, maxHalfH);

      final isPlayed =
          state == MusicPlaybackState.playing ||
              state == MusicPlaybackState.paused
          ? norm <= progress
          : false;
      paint.color = isPlayed
          ? palette.accent.withValues(alpha: 0.94)
          : state == MusicPlaybackState.generating
          ? palette.accent.withValues(alpha: 0.30 + 0.45 * harmonic)
          : palette.ink.withValues(
              alpha: bufferedNext ? 0.30 : 0.24,
            );

      canvas.drawLine(
        Offset(x, centerY - halfH),
        Offset(x, centerY + halfH),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(_BraunWaveformPainter oldDelegate) =>
      oldDelegate.palette != palette ||
      oldDelegate.phase != phase ||
      oldDelegate.amplitude != amplitude ||
      oldDelegate.progress != progress ||
      oldDelegate.state != state ||
      oldDelegate.bufferedNext != bufferedNext;
}
