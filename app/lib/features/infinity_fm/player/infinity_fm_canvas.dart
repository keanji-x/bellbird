import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/player_symbol.dart';
import '../../../core/l10n/app_strings.dart';
import 'braun_dot_matrix_wave.dart';
import '../studio/braun_tactile_controls.dart';
import 'infinity_fm_view_state.dart';
import '../studio/lyrics_notebook.dart';
import 'music_radio_models.dart';

export 'infinity_fm_controls.dart';
export 'infinity_fm_view_state.dart';

/// Main Infinity FM stage (Wave 3):
/// - Low-power Braun SK 4 / T3 perforated dot-matrix waveform (30 fps, scrubbable)
/// - Tabular timecode readout with adjacent `♡ / ♥` favorite button (`48×48dp`)
/// - Main-stage linear FM tuning dial (`88.0 — 108.0 MHz`, haptic snap)
/// - Quiet resume prompt, lyric preview, and clean 3-step generation status.
class InfinityFmCanvas extends StatefulWidget {
  const InfinityFmCanvas({
    super.key,
    required this.palette,
    required this.viewState,
    required this.onOpenTune,
    required this.onFavorite,
    this.onSeekMs,
    this.onSelectStation,
    this.onSkip,
  });

  final MorandiPalette palette;
  final InfinityFmViewState viewState;
  final VoidCallback onOpenTune;
  final VoidCallback onFavorite;
  final ValueChanged<int>? onSeekMs;
  final ValueChanged<FmStation>? onSelectStation;
  final VoidCallback? onSkip;

  @override
  State<InfinityFmCanvas> createState() => _InfinityFmCanvasState();
}

class _InfinityFmCanvasState extends State<InfinityFmCanvas> {
  int? _scrubPreviewMs;

  InfinityFmViewState get _vs => widget.viewState;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final hasResume =
        _vs.state == MusicPlaybackState.idle &&
        _vs.resumeCandidate != null &&
        !_vs.waitingForLatePrebuffer;
    final hasRealDuration =
        (_vs.playingFavoriteId != null ||
            _vs.playingCachedId != null ||
            hasResume) &&
        _vs.durationMs > 0;
    final waveTotalMs = _vs.durationMs > 0
        ? _vs.durationMs
        : (_vs.seekableMs > 0
              ? _vs.seekableMs
              : (_vs.tune.effectiveDurationSecs * 1000).round());
    final wavePosMs = _scrubPreviewMs ?? _vs.positionMs;
    final posMs = waveTotalMs > 0 ? wavePosMs.clamp(0, waveTotalMs) : 0;
    final progress = waveTotalMs > 0
        ? (posMs / waveTotalMs).clamp(0.0, 1.0)
        : 0.0;
    final bufferedProgress = waveTotalMs > 0
        ? (_vs.seekableMs / waveTotalMs).clamp(0.0, 1.0)
        : 0.0;
    final isRollingWaiting =
        _vs.rollingContinuation &&
        _vs.playingFavoriteId == null &&
        _vs.playingCachedId == null &&
        !hasResume &&
        (_vs.waitingForLatePrebuffer || _vs.isPromotedBuffering);
    final isRollingActive =
        _vs.rollingContinuation &&
        _vs.playingFavoriteId == null &&
        _vs.playingCachedId == null &&
        !hasResume &&
        (_vs.state == MusicPlaybackState.playing ||
            _vs.state == MusicPlaybackState.paused ||
            isRollingWaiting);
    final rollingTotalMs =
        (_vs.rollingAccumulatedMs + _vs.positionMs).clamp(0, 35999000);
    final timecodeLabel = _scrubPreviewMs != null
        ? formatRadioTimecode(posMs)
        : hasRealDuration
        ? '${formatRadioTimecode(posMs)} / ${formatRadioTimecode(_vs.durationMs)}'
        : (isRollingActive
              ? '${formatRadioTimecode(rollingTotalMs)} ∞'
              : formatRadioTimecode(posMs));
    final showRollingExtended =
        isRollingActive && _vs.rollingSegmentCount > 1 && !hasResume;
    final effectiveLyrics = _vs.tune.effectiveLyrics;
    final showLyrics = effectiveLyrics.isNotEmpty && !hasResume;

    return LayoutBuilder(
      builder: (context, constraints) {
        final compact = constraints.maxHeight < 290;
        final waveHeight = compact ? 84.0 : 120.0;
        return Center(
          key: const Key('music_canvas_slot'),
          child: SingleChildScrollView(
            padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 6),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.center,
              children: [
                BraunDotMatrixWave(
                  palette: pal,
                  state: _vs.state,
                  progress: progress,
                  bufferedProgress: bufferedProgress,
                  amplitude: _vs.amplitude,
                  peaks: _vs.waveformPeaks,
                  seekableMs: _vs.seekableMs,
                  durationMs: waveTotalMs,
                  height: waveHeight,
                  onScrubPreviewMs: (ms) {
                    if (mounted && _scrubPreviewMs != ms) {
                      setState(() => _scrubPreviewMs = ms);
                    }
                  },
                  onSeekMs: widget.onSeekMs,
                ),
                SizedBox(height: compact ? 10 : 18),
                // Tabular timecode + adjacent 48×48dp favorite heart
                Row(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.center,
                  children: [
                    // Optical balance spacer matching the heart button width
                    const SizedBox(width: 48),
                    Flexible(
                      child: FittedBox(
                        fit: BoxFit.scaleDown,
                        child: Text(
                          timecodeLabel,
                          key: const Key('music_timecode_text'),
                          maxLines: 1,
                          style: TextStyle(
                            color: _scrubPreviewMs != null
                                ? pal.accent
                                : pal.ink,
                            fontSize: compact ? 22 : 28,
                            fontWeight: FontWeight.w400,
                            letterSpacing: 1.2,
                            fontFeatures: const [FontFeature.tabularFigures()],
                          ),
                        ),
                      ),
                    ),
                    Semantics(
                      button: true,
                      enabled: !_vs.savingFavorite,
                      label: s.radioFavoriteTooltip,
                      child: Tooltip(
                        message: s.radioFavoriteTooltip,
                        child: InkWell(
                          key: const Key('music_favorite_btn'),
                          borderRadius: BorderRadius.circular(24),
                          onTap: _vs.savingFavorite
                              ? null
                              : () {
                                  HapticFeedback.heavyImpact();
                                  widget.onFavorite();
                                },
                          child: SizedBox(
                            width: 48,
                            height: 48,
                            child: Center(
                              child: PlayerIcon(
                                _vs.isFavorited
                                    ? PlayerSymbol.heartFilled
                                    : PlayerSymbol.heart,
                                size: 21,
                                color: _vs.isFavorited
                                    ? pal.accent
                                    : pal.ink.withValues(alpha: 0.72),
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
                SizedBox(height: compact ? 6 : 12),
                // Main-stage Braun FM linear tuning dial (88.0 — 108.0 MHz)
                ConstrainedBox(
                  key: const Key('music_main_fm_dial'),
                  constraints: const BoxConstraints(maxWidth: 312),
                  child: BraunFmRuler(
                    accent: pal.accent,
                    frequencyMhz: _vs.station.frequencyMhz,
                    stations: _vs.stations,
                    activeStationId: _vs.station.id,
                    onSelectStation: widget.onSelectStation,
                    height: 46,
                  ),
                ),
                if (showLyrics && !compact) ...[
                  const SizedBox(height: 6),
                  GestureDetector(
                    behavior: HitTestBehavior.opaque,
                    onTap: () {
                      HapticFeedback.selectionClick();
                      widget.onOpenTune();
                    },
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(
                        minWidth: 48,
                        minHeight: 44,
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
                            color: pal.inkSecondary.withValues(alpha: 0.72),
                            fontSize: 12.5,
                            height: 1.5,
                            fontStyle: FontStyle.italic,
                          ),
                        ),
                      ),
                    ),
                  ),
                ],
                SizedBox(height: compact ? 8 : 14),
                _buildStatusBand(
                  s,
                  pal,
                  hasResume: hasResume,
                  showRollingExtended: showRollingExtended,
                ),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _buildStatusBand(
    AppStrings s,
    MorandiPalette pal, {
    required bool hasResume,
    bool showRollingExtended = false,
  }) {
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
        final isThermalDegraded =
            thermalHint != null && _vs.playingFavoriteId == null;
        final isRadioPlaying =
            _vs.playingFavoriteId == null && _vs.playingCachedId == null;
        final bufferedSecs = (_vs.bufferedMs > 0
                ? _vs.bufferedMs / 1000
                : _vs.tune.effectiveDurationSecs)
            .round();

        Widget statusWidget;
        if (_vs.playingFavoriteId != null) {
          statusWidget = Semantics(
            liveRegion: true,
            child: Text(
              s.radioStatusPlayingFavorite,
              key: const Key('music_status_text'),
              textAlign: TextAlign.center,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: pal.inkSecondary.withValues(alpha: 0.88),
                fontSize: 12.5,
                letterSpacing: 0.25,
              ),
            ),
          );
        } else if (isThermalDegraded) {
          statusWidget = Semantics(
            liveRegion: true,
            child: Text(
              thermalHint,
              key: const Key('music_thermal_hint'),
              textAlign: TextAlign.center,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(
                color: Color(0xFFF3C99F),
                fontSize: 12.5,
                letterSpacing: 0.25,
              ),
            ),
          );
        } else if (isRadioPlaying &&
            (_vs.bufferedNext ||
                (!_vs.prebuffering &&
                    _vs.stagedReplayReady &&
                    (_vs.upNextSource == 'favorite' ||
                        _vs.upNextSource == 'cached')))) {
          final readyLabel = _vs.rollingContinuation
              ? s.radioRollingUpNextReadyTap(bufferedSecs)
              : s.radioUpNextReadyTap;
          final sourceGlyph = switch (_vs.upNextSource) {
            'favorite' => '♥',
            'cached' => '↺',
            'fresh' => '✦',
            _ => null,
          };
          statusWidget = Semantics(
            button: true,
            liveRegion: true,
            label: readyLabel,
            child: Material(
              color: const Color(0x00000000),
              child: InkWell(
                key: const Key('music_up_next_ready_btn'),
                borderRadius: BorderRadius.circular(24),
                onTap: widget.onSkip == null
                    ? null
                    : () {
                        HapticFeedback.selectionClick();
                        widget.onSkip!();
                      },
                child: ConstrainedBox(
                  constraints: const BoxConstraints(
                    minHeight: 48,
                    minWidth: 48,
                    maxWidth: 300,
                  ),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 6,
                    ),
                    child: Center(
                      widthFactor: 1.0,
                      child: sourceGlyph == null
                          ? Text(
                              readyLabel,
                              key: const Key('music_status_text'),
                              textAlign: TextAlign.center,
                              maxLines: 2,
                              overflow: TextOverflow.ellipsis,
                              style: TextStyle(
                                color: pal.accent.withValues(alpha: 0.94),
                                fontSize: 12.5,
                                fontWeight: FontWeight.w500,
                                letterSpacing: 0.25,
                              ),
                            )
                          : Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Text(
                                  sourceGlyph,
                                  key: const Key('music_up_next_source_badge'),
                                  style: TextStyle(
                                    color: pal.accent.withValues(alpha: 0.85),
                                    fontSize: 11.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                                const SizedBox(width: 4),
                                Flexible(
                                  child: Text(
                                    readyLabel,
                                    key: const Key('music_status_text'),
                                    textAlign: TextAlign.center,
                                    maxLines: 2,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      color: pal.accent.withValues(alpha: 0.94),
                                      fontSize: 12.5,
                                      fontWeight: FontWeight.w500,
                                      letterSpacing: 0.25,
                                    ),
                                  ),
                                ),
                              ],
                            ),
                    ),
                  ),
                ),
              ),
            ),
          );
        } else if (isRadioPlaying && _vs.prebuffering) {
          final pct = _vs.prebufferStageTotal > 0
              ? ((_vs.prebufferStageCurrent * 100) ~/ _vs.prebufferStageTotal)
                    .clamp(1, 99)
              : null;
          final stageText = switch (_vs.prebufferStage) {
            MusicGenStage.encodingText ||
            MusicGenStage.composingLm => s.radioStageArrange,
            MusicGenStage.renderingFlow => s.radioStageRender,
            MusicGenStage.decodingAudio => s.radioStageDecode,
            MusicGenStage.none || MusicGenStage.done => null,
          };
          final label = pct != null
              ? s.radioUpNextPreparingPct(pct)
              : stageText != null
              ? s.radioUpNextPreparingStage(stageText)
              : (_vs.rollingContinuation
                    ? s.radioRollingActiveHint
                    : s.radioStatusPlayingPreparing);
          final stagedGlyph = _vs.stagedReplayReady
              ? switch (_vs.upNextSource) {
                  'favorite' => '♥',
                  'cached' => '↺',
                  _ => null,
                }
              : null;
          statusWidget = Semantics(
            liveRegion: true,
            child: stagedGlyph == null
                ? Text(
                    label,
                    key: const Key('music_up_next_preparing_text'),
                    textAlign: TextAlign.center,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      color: pal.inkSecondary.withValues(alpha: 0.88),
                      fontSize: 12.5,
                      letterSpacing: 0.25,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  )
                : Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(
                        stagedGlyph,
                        key: const Key('music_up_next_source_badge'),
                        style: TextStyle(
                          color: pal.accent.withValues(alpha: 0.85),
                          fontSize: 11.5,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      const SizedBox(width: 4),
                      Flexible(
                        child: Text(
                          label,
                          key: const Key('music_up_next_preparing_text'),
                          textAlign: TextAlign.center,
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            color: pal.inkSecondary.withValues(alpha: 0.88),
                            fontSize: 12.5,
                            letterSpacing: 0.25,
                            fontFeatures: const [FontFeature.tabularFigures()],
                          ),
                        ),
                      ),
                    ],
                  ),
          );
        } else {
          final text = _vs.rollingContinuation
              ? s.radioRollingActiveHint
              : s.radioStatusPlayingPreparing;
          statusWidget = Semantics(
            liveRegion: true,
            child: Text(
              text,
              key: const Key('music_status_text'),
              textAlign: TextAlign.center,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: pal.inkSecondary.withValues(alpha: 0.88),
                fontSize: 12.5,
                letterSpacing: 0.25,
              ),
            ),
          );
        }

        if (!showRollingExtended) return statusWidget;
        return Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              s.radioRollingExtendedCount(_vs.rollingSegmentCount),
              key: const Key('music_rolling_extended_text'),
              textAlign: TextAlign.center,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: pal.inkSecondary.withValues(alpha: 0.72),
                fontSize: 11.5,
                letterSpacing: 0.2,
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
            const SizedBox(height: 2),
            statusWidget,
          ],
        );
      case MusicPlaybackState.paused:
        final pausedWidget = Text(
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
        if (!showRollingExtended) return pausedWidget;
        return Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              s.radioRollingExtendedCount(_vs.rollingSegmentCount),
              key: const Key('music_rolling_extended_text'),
              textAlign: TextAlign.center,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: pal.inkSecondary.withValues(alpha: 0.70),
                fontSize: 11.5,
                letterSpacing: 0.2,
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
            const SizedBox(height: 2),
            pausedWidget,
          ],
        );
      case MusicPlaybackState.error:
        return Text(
          s.radioStatusError,
          key: const Key('music_status_text'),
          textAlign: TextAlign.center,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          style: const TextStyle(
            color: Color(0xFFF3B6A5),
            fontSize: 12.5,
            letterSpacing: 0.2,
          ),
        );
      case MusicPlaybackState.idle:
        if (hasResume) {
          return Column(
            key: const Key('music_resume_hint'),
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                s.radioResumeLastHint,
                textAlign: TextAlign.center,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  color: pal.ink.withValues(alpha: 0.90),
                  fontSize: 12.5,
                  fontWeight: FontWeight.w500,
                ),
              ),
              if (_vs.recentTrackCount > 0) ...[
                const SizedBox(height: 3),
                Text(
                  s.radioResumeCacheSubhint(_vs.recentTrackCount),
                  textAlign: TextAlign.center,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    color: pal.inkSecondary.withValues(alpha: 0.72),
                    fontSize: 11.5,
                  ),
                ),
              ],
            ],
          );
        }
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
