import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/braun_crystal_progress_bar.dart';
import '../../../core/design/braun_script_stage.dart';
import '../../../core/design/braun_signal_triad.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/l10n/app_strings.dart';
import '../studio/lyrics_notebook.dart';
import 'braun_dot_matrix_wave.dart';
import 'infinity_fm_view_state.dart';
import 'music_radio_models.dart';

export 'infinity_fm_controls.dart';
export 'infinity_fm_view_state.dart';

/// Main Infinity FM stage (Rev 5 / Wave 6B):
/// - Adaptive single focal hero:
///   - Pure instrumental -> static 9-row [BraunDotMatrixWave] (0 animation, scrubbable)
///   - Vocal / lyrics -> unified Direction-B [BraunScriptStage] (no dot-matrix wave)
/// - Unified recessed [BraunCrystalProgressBar] with 1-line tabular timecode above
/// - Strictly monotonic [BraunSignalTriad] status indicator (`MonotonicProgressLatch`).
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
  final MonotonicProgressLatch _genLatch = MonotonicProgressLatch();
  final MonotonicProgressLatch _prebufferLatch = MonotonicProgressLatch();
  int? _scrubPreviewMs;
  String? _lastStationId;
  String? _lastGenerationKey;
  String? _lastPrebufferKey;
  bool _wasGenerating = false;
  bool _wasPrebuffering = false;

  InfinityFmViewState get _vs => widget.viewState;

  static String _trackKeyFor(InfinityFmViewState vs) => [
    vs.station.id,
    vs.segmentId,
    vs.playingFavoriteId ?? '',
    vs.playingCachedId ?? '',
    vs.resumeCandidate?.id ?? '',
  ].join('|');

  String get _currentTrackKey => _trackKeyFor(_vs);

  @override
  void didUpdateWidget(InfinityFmCanvas oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (_trackKeyFor(oldWidget.viewState) != _currentTrackKey) {
      _scrubPreviewMs = null;
    }
  }

  static double _stageNormalizedProgress(
    MusicGenStage stage,
    int current,
    int total,
  ) {
    final frac = total > 0 ? (current / total).clamp(0.0, 1.0) : 0.0;
    return switch (stage) {
      MusicGenStage.none => 0.0,
      MusicGenStage.encodingText ||
      MusicGenStage.composingLm => 0.05 + 0.24 * frac,
      MusicGenStage.renderingFlow => 0.32 + 0.42 * frac,
      MusicGenStage.decodingAudio => 0.76 + 0.22 * frac,
      MusicGenStage.done => 1.0,
    };
  }

  void _syncLatches() {
    if (_lastStationId != _vs.station.id) {
      _lastStationId = _vs.station.id;
      _genLatch.reset();
      _prebufferLatch.reset();
      _lastGenerationKey = null;
      _lastPrebufferKey = null;
    }

    final isLatePrebuffer =
        _vs.waitingForLatePrebuffer &&
        (_vs.state == MusicPlaybackState.idle ||
            _vs.state == MusicPlaybackState.generating) &&
        _vs.prebufferStage != MusicGenStage.none;
    final isGenerating =
        _vs.state == MusicPlaybackState.generating || isLatePrebuffer;
    if (isGenerating) {
      final rawId = isLatePrebuffer
          ? (_vs.prebufferedSegmentId?.isNotEmpty == true
                ? _vs.prebufferedSegmentId!
                : _vs.segmentId)
          : _vs.segmentId;
      final genKey =
          '${_vs.station.id}:${isLatePrebuffer ? 'prebuf' : 'gen'}:$rawId';
      if (!_wasGenerating || _lastGenerationKey != genKey) {
        _genLatch.reset();
        _lastGenerationKey = genKey;
      }
      final stage = isLatePrebuffer ? _vs.prebufferStage : _vs.stage;
      final cur = isLatePrebuffer ? _vs.prebufferStageCurrent : _vs.stageCurrent;
      final tot = isLatePrebuffer ? _vs.prebufferStageTotal : _vs.stageTotal;
      _genLatch.update(_stageNormalizedProgress(stage, cur, tot));
    } else if (_wasGenerating) {
      _genLatch.reset();
      _lastGenerationKey = null;
    }
    _wasGenerating = isGenerating;

    final isPlayingPrebuffer =
        _vs.state == MusicPlaybackState.playing &&
        _vs.playingFavoriteId == null &&
        _vs.playingCachedId == null &&
        _vs.prebuffering &&
        !_vs.bufferedNext;
    if (isPlayingPrebuffer) {
      final prebufKey =
          '${_vs.station.id}:${_vs.prebufferedSegmentId?.isNotEmpty == true ? _vs.prebufferedSegmentId! : _vs.segmentId}';
      if (!_wasPrebuffering || _lastPrebufferKey != prebufKey) {
        _prebufferLatch.reset();
        _lastPrebufferKey = prebufKey;
      }
      _prebufferLatch.update(
        _stageNormalizedProgress(
          _vs.prebufferStage,
          _vs.prebufferStageCurrent,
          _vs.prebufferStageTotal,
        ),
      );
    } else if (_wasPrebuffering) {
      _prebufferLatch.reset();
      _lastPrebufferKey = null;
    }
    _wasPrebuffering = isPlayingPrebuffer;
  }

  ({
    String? prevLine,
    List<String> heroLines,
    List<String> nextLines,
    String sectionLabel,
  })
  _extractFocalLyrics(String raw, AppStrings s) {
    final blocks = parseLyricsToBlocks(raw);
    final vocalBlocks = [
      for (final b in blocks)
        if (b.kind.isVocal && b.text.trim().isNotEmpty) b,
    ];
    if (vocalBlocks.isEmpty) {
      return (
        prevLine: null,
        heroLines: const [],
        nextLines: const [],
        sectionLabel: '',
      );
    }
    final chorusIdx = vocalBlocks.indexWhere(
      (b) => b.kind == LyricSectionKind.chorus,
    );
    final focalIdx = chorusIdx >= 0 ? chorusIdx : 0;
    final focalBlock = vocalBlocks[focalIdx];
    final focalLines = focalBlock.text
        .split('\n')
        .map((l) => l.trim())
        .where((l) => l.isNotEmpty)
        .toList();

    String? prevLine;
    if (focalIdx > 0) {
      final prevLines = vocalBlocks[focalIdx - 1].text
          .split('\n')
          .map((l) => l.trim())
          .where((l) => l.isNotEmpty)
          .toList();
      if (prevLines.isNotEmpty) prevLine = prevLines.last;
    }

    final heroLines = focalLines.take(2).toList();
    final nextLines = <String>[
      ...focalLines.skip(2),
      if (focalIdx + 1 < vocalBlocks.length)
        ...vocalBlocks[focalIdx + 1].text
            .split('\n')
            .map((l) => l.trim())
            .where((l) => l.isNotEmpty)
            .take(2),
    ];

    final sectionLabel = switch (focalBlock.kind) {
      LyricSectionKind.verse => s.radioSectionVerse,
      LyricSectionKind.chorus => s.radioSectionChorus,
      LyricSectionKind.bridge => s.radioSectionBridge,
      LyricSectionKind.outro => s.radioSectionOutro,
      LyricSectionKind.instrumental => '',
    };

    return (
      prevLine: prevLine,
      heroLines: heroLines,
      nextLines: nextLines,
      sectionLabel: sectionLabel,
    );
  }

  @override
  Widget build(BuildContext context) {
    _syncLatches();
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
    final rollingTotalMs = (_vs.rollingAccumulatedMs + _vs.positionMs).clamp(
      0,
      35999000,
    );
    final showRollingExtended =
        isRollingActive && _vs.rollingSegmentCount > 1 && !hasResume;
    final currentLabel = _scrubPreviewMs != null
        ? formatRadioTimecode(posMs)
        : (isRollingActive
              ? '${formatRadioTimecode(rollingTotalMs)} ∞'
              : formatRadioTimecode(posMs));
    final hasKnownTotal =
        hasRealDuration ||
        _vs.state != MusicPlaybackState.idle ||
        _vs.durationMs > 0 ||
        _vs.seekableMs > 0;
    final endLabel = showRollingExtended
        ? s.radioRollingExtendedCount(_vs.rollingSegmentCount)
        : hasKnownTotal
        ? (hasRealDuration
              ? formatRadioTimecode(_vs.durationMs)
              : formatRadioTimecode(waveTotalMs))
        : '';
    final canSeek =
        widget.onSeekMs != null &&
        _vs.seekableMs > 0 &&
        waveTotalMs > 0 &&
        _vs.state != MusicPlaybackState.generating;

    final effectiveLyrics = _vs.activeTrackLyrics != null
        ? _vs.activeTrackLyrics!.trim()
        : (hasResume ? _vs.resumeLyrics.trim() : _vs.tune.effectiveLyrics);
    final showLyrics = effectiveLyrics.isNotEmpty;

    return LayoutBuilder(
      builder: (context, constraints) {
        final compact = constraints.maxHeight < 290;
        final waveHeight = compact ? 84.0 : 120.0;

        Widget hero;
        if (showLyrics) {
          final focal = _extractFocalLyrics(effectiveLyrics, s);
          final stationShort = _vs.station.shortDisplayName(s);
          final metaLabel = focal.sectionLabel.isNotEmpty
              ? '$stationShort · ${focal.sectionLabel}'
              : stationShort;
          hero = ConstrainedBox(
            key: const Key('music_lyrics_preview'),
            constraints: BoxConstraints(
              minHeight: compact ? 84.0 : 120.0,
              maxHeight: (constraints.maxHeight * 0.56).clamp(120.0, 320.0),
            ),
            child: BraunScriptStage(
              palette: pal,
              metaLabel: metaLabel,
              metaAtTop: true,
              prevLine: focal.prevLine,
              heroLines: focal.heroLines,
              nextLines: focal.nextLines,
              padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 8),
              onTap: () {
                HapticFeedback.selectionClick();
                widget.onOpenTune();
              },
            ),
          );
        } else {
          hero = BraunDotMatrixWave(
            palette: pal,
            state: _vs.state,
            progress: progress,
            bufferedProgress: bufferedProgress,
            amplitude: _vs.amplitude,
            peaks: _vs.waveformPeaks,
            seekableMs: _vs.seekableMs,
            durationMs: waveTotalMs,
            height: waveHeight,
            seekSessionKey: _currentTrackKey,
            onScrubPreviewMs: (ms) {
              if (mounted && _scrubPreviewMs != ms) {
                setState(() => _scrubPreviewMs = ms);
              }
            },
            onSeekMs: widget.onSeekMs,
          );
        }

        return Padding(
          key: const Key('music_canvas_slot'),
          padding: const EdgeInsets.symmetric(horizontal: 22),
          child: Center(
            child: SingleChildScrollView(
              padding: const EdgeInsets.symmetric(vertical: 8),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  hero,
                  SizedBox(height: compact ? 16 : 26),
                  BraunCrystalProgressBar(
                    key: const Key('music_crystal_progress_bar'),
                    palette: pal,
                    progress: progress,
                    currentLabel: currentLabel,
                    endLabel: endLabel,
                    currentLabelKey: const Key('music_timecode_text'),
                    endLabelKey: showRollingExtended
                        ? const Key('music_rolling_extended_text')
                        : null,
                    seekSessionKey: _currentTrackKey,
                    onSeekChanged: canSeek
                        ? (p) {
                            final ms = (p * waveTotalMs)
                                .round()
                                .clamp(0, _vs.seekableMs);
                            if (mounted && _scrubPreviewMs != ms) {
                              setState(() => _scrubPreviewMs = ms);
                            }
                          }
                        : null,
                    onSeekEnd: canSeek
                        ? (p) {
                            if (mounted && _scrubPreviewMs != null) {
                              setState(() => _scrubPreviewMs = null);
                            }
                            final ms = (p * waveTotalMs)
                                .round()
                                .clamp(0, _vs.seekableMs);
                            widget.onSeekMs?.call(ms);
                          }
                        : null,
                    onSeekCancel: canSeek
                        ? () {
                            if (mounted && _scrubPreviewMs != null) {
                              setState(() => _scrubPreviewMs = null);
                            }
                          }
                        : null,
                  ),
                  SizedBox(height: compact ? 10 : 16),
                  Center(
                    child: _buildStatusBand(
                      s,
                      pal,
                      hasResume: hasResume,
                    ),
                  ),
                ],
              ),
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
  }) {
    if (_vs.savedBannerActive) {
      return Semantics(
        liveRegion: true,
        child: BraunSignalTriad(
          palette: pal,
          states: const [
            TriadLedState.done,
            TriadLedState.done,
            TriadLedState.done,
          ],
          label: s.radioStatusSavedClip,
          labelKey: const Key('music_saved_banner'),
          emphasizeLabel: true,
        ),
      );
    }
    if (_vs.saveFailedBanner) {
      return Semantics(
        liveRegion: true,
        child: BraunSignalTriad(
          palette: pal,
          states: const [
            TriadLedState.idle,
            TriadLedState.idle,
            TriadLedState.idle,
          ],
          label: s.radioStatusSaveFailed,
          labelKey: const Key('music_save_failed_banner'),
        ),
      );
    }

    final showPrebufferStepper =
        _vs.waitingForLatePrebuffer &&
        (_vs.state == MusicPlaybackState.idle ||
            _vs.state == MusicPlaybackState.generating) &&
        _vs.prebufferStage != MusicGenStage.none;
    if (showPrebufferStepper) {
      return _buildTriadStepper(
        s,
        pal,
        stage: _vs.prebufferStage,
        stageCurrent: _vs.prebufferStageCurrent,
        stageTotal: _vs.prebufferStageTotal,
        progress: _genLatch.value,
      );
    }

    switch (_vs.state) {
      case MusicPlaybackState.generating:
        return _buildTriadStepper(
          s,
          pal,
          stage: _vs.stage,
          stageCurrent: _vs.stageCurrent,
          stageTotal: _vs.stageTotal,
          progress: _genLatch.value,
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

        if (_vs.playingFavoriteId != null) {
          return Semantics(
            liveRegion: true,
            child: BraunSignalTriad(
              palette: pal,
              states: const [
                TriadLedState.done,
                TriadLedState.done,
                TriadLedState.done,
              ],
              label: s.radioStatusPlayingFavorite,
              labelKey: const Key('music_status_text'),
            ),
          );
        }
        if (isThermalDegraded) {
          return Semantics(
            liveRegion: true,
            child: Text(
              thermalHint,
              key: const Key('music_thermal_hint'),
              textAlign: TextAlign.center,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: pal.isLight
                    ? const Color(0xFF7D3B00)
                    : const Color(0xFFF3C99F),
                fontSize: 12.5,
                letterSpacing: 0.25,
              ),
            ),
          );
        }
        if (isRadioPlaying &&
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
          final displayLabel = sourceGlyph == null
              ? readyLabel
              : '$sourceGlyph $readyLabel';
          return Semantics(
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
                    maxWidth: 320,
                  ),
                  child: Center(
                    widthFactor: 1.0,
                    child: sourceGlyph == null
                        ? BraunSignalTriad(
                            palette: pal,
                            states: triadStatesForProgress(1.0, allReady: true),
                            label: displayLabel,
                            labelKey: const Key('music_status_text'),
                            emphasizeLabel: true,
                          )
                        : Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Text(
                                sourceGlyph,
                                key: const Key('music_up_next_source_badge'),
                                style: TextStyle(
                                  color: pal.accent,
                                  fontSize: 11.5,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                              Flexible(
                                child: BraunSignalTriad(
                                  palette: pal,
                                  states: triadStatesForProgress(
                                    1.0,
                                    allReady: true,
                                  ),
                                  label: readyLabel,
                                  labelKey: const Key('music_status_text'),
                                  emphasizeLabel: true,
                                ),
                              ),
                            ],
                          ),
                  ),
                ),
              ),
            ),
          );
        }
        if (isRadioPlaying && _vs.prebuffering) {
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
          return Semantics(
            liveRegion: true,
            child: stagedGlyph == null
                ? BraunSignalTriad(
                    palette: pal,
                    states: triadStatesForProgress(_prebufferLatch.value),
                    label: label,
                    labelKey: const Key('music_up_next_preparing_text'),
                  )
                : Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(
                        stagedGlyph,
                        key: const Key('music_up_next_source_badge'),
                        style: TextStyle(
                          color: pal.accent,
                          fontSize: 11.5,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      Flexible(
                        child: BraunSignalTriad(
                          palette: pal,
                          states: triadStatesForProgress(_prebufferLatch.value),
                          label: label,
                          labelKey: const Key('music_up_next_preparing_text'),
                        ),
                      ),
                    ],
                  ),
          );
        }
        final text = _vs.rollingContinuation
            ? s.radioRollingActiveHint
            : s.radioStatusPlayingPreparing;
        return Semantics(
          liveRegion: true,
          child: BraunSignalTriad(
            palette: pal,
            states: const [
              TriadLedState.active,
              TriadLedState.idle,
              TriadLedState.idle,
            ],
            label: text,
            labelKey: const Key('music_status_text'),
          ),
        );
      case MusicPlaybackState.paused:
        return BraunSignalTriad(
          palette: pal,
          states: const [
            TriadLedState.idle,
            TriadLedState.idle,
            TriadLedState.idle,
          ],
          label: s.radioStatusPaused,
          labelKey: const Key('music_status_text'),
        );
      case MusicPlaybackState.error:
        return Text(
          s.radioStatusError,
          key: const Key('music_status_text'),
          textAlign: TextAlign.center,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            color: pal.isLight
                ? const Color(0xFF93241E)
                : const Color(0xFFF3B6A5),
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
                  color: pal.ink,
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
                    color: pal.inkSecondary,
                    fontSize: 11.5,
                  ),
                ),
              ],
            ],
          );
        }
        return BraunSignalTriad(
          palette: pal,
          states: const [
            TriadLedState.idle,
            TriadLedState.idle,
            TriadLedState.idle,
          ],
          label: s.radioStatusIdle,
          labelKey: const Key('music_status_text'),
        );
    }
  }

  Widget _buildTriadStepper(
    AppStrings s,
    MorandiPalette pal, {
    required MusicGenStage stage,
    required int stageCurrent,
    required int stageTotal,
    required double progress,
  }) {
    final activeStep = stage.uiStepIndex.clamp(0, 2);
    final stepName = switch (activeStep) {
      0 => s.radioStageArrange,
      1 => s.radioStageRender,
      _ => s.radioStageDecode,
    };
    final int? activePct = stageTotal > 0
        ? ((stageCurrent * 100) ~/ stageTotal).clamp(0, 100)
        : null;
    final showPct = activePct != null && activePct >= 1 && activePct <= 100;
    final label = showPct ? '$stepName $activePct%' : stepName;
    final states = triadStatesForProgress(
      progress,
      allReady: stage == MusicGenStage.done,
    );
    return Semantics(
      liveRegion: true,
      label: label,
      child: BraunSignalTriad(
        key: const Key('music_stage_stepper'),
        palette: pal,
        states: states,
        label: label,
        emphasizeLabel: true,
      ),
    );
  }
}
