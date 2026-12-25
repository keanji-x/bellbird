import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/braun_crystal_progress_bar.dart';
import '../../../core/design/braun_script_stage.dart';
import '../../../core/design/braun_signal_triad.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/player_symbol.dart';
import '../../../core/l10n/app_strings.dart';
import '../studio/lyrics_notebook.dart';
import 'braun_dot_matrix_wave.dart';
import 'braun_radio_tune_choreography.dart';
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
    this.previousFrequencyMhz,
    this.onWriteSong,
    this.isFirstTimeTuning = false,
    this.onSkipTuningPrompt,
    this.pinnedLyricTitle,
    this.pinnedTakeIndex,
    this.onUnpinLyric,
    this.thermalCooldownBlocked = false,
    this.onSwitchToCachedStation,
  });

  final MorandiPalette palette;
  final InfinityFmViewState viewState;
  final VoidCallback onOpenTune;
  final VoidCallback onFavorite;
  final ValueChanged<int>? onSeekMs;
  final ValueChanged<FmStation>? onSelectStation;
  final VoidCallback? onSkip;

  /// Optional starting frequency for Act I of [BraunRadioTuneChoreography].
  final double? previousFrequencyMhz;

  /// Optional CTA inside tuning choreography opening the guided songwriting sheet.
  final VoidCallback? onWriteSong;

  /// When `true`, hides the secondary `跳过 ›` link during first-time tuning.
  final bool isFirstTimeTuning;

  /// Optional skip link callback shown only when `!isFirstTimeTuning`.
  final VoidCallback? onSkipTuningPrompt;

  /// Optional pinned lyric title shown above [BraunScriptStage] as a single Pin chip-free row.
  final String? pinnedLyricTitle;

  /// Optional subtle inline `#N` take index shown when multiple takes exist.
  final int? pinnedTakeIndex;

  /// Invoked when tapping the pinned lyric row to unpin it.
  final VoidCallback? onUnpinLyric;

  /// When `true`, shows quiet muted grille + warning triad + switch-to-cached link.
  final bool thermalCooldownBlocked;

  /// Invoked when tapping `切换到本地有曲频段 ›` during thermal cooldown.
  final VoidCallback? onSwitchToCachedStation;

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
      LyricSectionKind.intro => s.radioSectionIntro,
      LyricSectionKind.verse => s.radioSectionVerse,
      LyricSectionKind.preChorus => s.radioSectionPreChorus,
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
        !widget.thermalCooldownBlocked &&
        widget.onSeekMs != null &&
        _vs.seekableMs > 0 &&
        waveTotalMs > 0 &&
        _vs.state != MusicPlaybackState.generating;

    final showFullTuneChoreography =
        !widget.thermalCooldownBlocked &&
        _vs.state == MusicPlaybackState.generating &&
        !_vs.isPromotedBuffering &&
        !_vs.waitingForLatePrebuffer &&
        _vs.positionMs == 0;
    final showBreathingChoreography =
        !widget.thermalCooldownBlocked &&
        !showFullTuneChoreography &&
        ((_vs.state == MusicPlaybackState.generating &&
                _vs.isPromotedBuffering) ||
            (_vs.waitingForLatePrebuffer &&
                (_vs.state == MusicPlaybackState.idle ||
                    _vs.state == MusicPlaybackState.generating)));

    final effectiveLyrics = _vs.activeTrackLyrics != null
        ? _vs.activeTrackLyrics!.trim()
        : (hasResume ? _vs.resumeLyrics.trim() : _vs.tune.effectiveLyrics);
    final showLyrics =
        !widget.thermalCooldownBlocked &&
        !showFullTuneChoreography &&
        !showBreathingChoreography &&
        effectiveLyrics.isNotEmpty;
    final cleanPinnedTitle = widget.pinnedLyricTitle?.trim() ?? '';

    return LayoutBuilder(
      builder: (context, constraints) {
        final compact = constraints.maxHeight < 290;
        final waveHeight = compact ? 84.0 : 120.0;

        Widget hero;
        if (widget.thermalCooldownBlocked) {
          hero = BraunDotMatrixWave(
            palette: pal,
            state: MusicPlaybackState.paused,
            progress: 0.0,
            bufferedProgress: 0.0,
            amplitude: 0.0,
            peaks: const [],
            seekableMs: 0,
            durationMs: waveTotalMs,
            height: waveHeight,
            seekSessionKey: _currentTrackKey,
          );
        } else if (showFullTuneChoreography) {
          hero = BraunRadioTuneChoreography(
            palette: pal,
            targetFrequencyMhz: _vs.station.frequencyMhz,
            fromFrequencyMhz: widget.previousFrequencyMhz,
            active: true,
            height: compact ? 128.0 : 156.0,
            onWriteSong: widget.onWriteSong,
            isFirstTime: widget.isFirstTimeTuning,
            onSkip: widget.onSkipTuningPrompt,
          );
        } else if (showBreathingChoreography) {
          hero = BraunRadioTuneChoreography(
            palette: pal,
            targetFrequencyMhz: _vs.station.frequencyMhz,
            fromFrequencyMhz: widget.previousFrequencyMhz,
            active: true,
            startInBreathing: true,
            height: waveHeight,
            onWriteSong: null,
            onSkip: null,
          );
        } else if (showLyrics) {
          final focal = _extractFocalLyrics(effectiveLyrics, s);
          final stationShort = _vs.station.shortDisplayName(s);
          final metaLabel = focal.sectionLabel.isNotEmpty
              ? '$stationShort · ${focal.sectionLabel}'
              : stationShort;
          hero = Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (cleanPinnedTitle.isNotEmpty)
                Center(
                  child: Semantics(
                    button: widget.onUnpinLyric != null,
                    label: widget.pinnedTakeIndex != null
                        ? '$cleanPinnedTitle #${widget.pinnedTakeIndex}'
                        : cleanPinnedTitle,
                    child: InkWell(
                      key: const Key('music_pinned_lyric_btn'),
                      borderRadius: BorderRadius.circular(8),
                      onTap: widget.onUnpinLyric == null
                          ? null
                          : () {
                              HapticFeedback.selectionClick();
                              widget.onUnpinLyric!();
                            },
                      child: Padding(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 10,
                          vertical: 6,
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            PlayerIcon(
                              PlayerSymbol.pin,
                              size: 14,
                              color: pal.accent,
                            ),
                            const SizedBox(width: 6),
                            Flexible(
                              child: ExcludeSemantics(
                                child: Text(
                                  widget.pinnedTakeIndex != null
                                      ? '《$cleanPinnedTitle》 · #${widget.pinnedTakeIndex}'
                                      : '《$cleanPinnedTitle》',
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: TextStyle(
                                    color: pal.inkSecondary,
                                    fontSize: 12.5,
                                    fontWeight: FontWeight.w500,
                                    fontFeatures: widget.pinnedTakeIndex != null
                                        ? const [FontFeature.tabularFigures()]
                                        : null,
                                  ),
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
              ConstrainedBox(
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
                  padding: const EdgeInsets.symmetric(
                    horizontal: 6,
                    vertical: 8,
                  ),
                  onTap: () {
                    HapticFeedback.selectionClick();
                    widget.onOpenTune();
                  },
                ),
              ),
            ],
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
                  if (!showFullTuneChoreography) ...[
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
    if (widget.thermalCooldownBlocked) {
      return Column(
        key: const Key('music_thermal_cooldown_blocked'),
        mainAxisSize: MainAxisSize.min,
        children: [
          Semantics(
            liveRegion: true,
            child: BraunSignalTriad(
              palette: pal,
              colorOverride: pal.warning,
              states: const [
                TriadLedState.active,
                TriadLedState.idle,
                TriadLedState.idle,
              ],
              label: s.radioThermalCooldownBlocked,
              emphasizeLabel: true,
            ),
          ),
          if (widget.onSwitchToCachedStation != null) ...[
            const SizedBox(height: 2),
            Semantics(
              button: true,
              label: s.radioThermalSwitchCached,
              child: InkWell(
                key: const Key('music_thermal_switch_cached_btn'),
                borderRadius: BorderRadius.circular(8),
                onTap: () {
                  HapticFeedback.selectionClick();
                  widget.onSwitchToCachedStation!();
                },
                child: ConstrainedBox(
                  constraints: const BoxConstraints(minHeight: 40),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 8,
                    ),
                    child: Text(
                      '${s.radioThermalSwitchCached} ›',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: pal.iconMuted,
                        fontSize: 12.5,
                        fontWeight: FontWeight.w500,
                        decoration: TextDecoration.none,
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

    if (_vs.state == MusicPlaybackState.error &&
        !_vs.savedBannerActive &&
        !_vs.saveFailedBanner &&
        !_showPrebufferStepper) {
      return Text(
        s.radioStatusError,
        key: const Key('music_status_text'),
        textAlign: TextAlign.center,
        maxLines: 2,
        overflow: TextOverflow.ellipsis,
        style: TextStyle(
          color: pal.danger,
          fontSize: 12.5,
          letterSpacing: 0.2,
        ),
      );
    }

    if (!_vs.savedBannerActive &&
        !_vs.saveFailedBanner &&
        !_showPrebufferStepper &&
        _vs.state == MusicPlaybackState.playing &&
        _vs.playingFavoriteId == null) {
      final thermalHint = _thermalHintText(s);
      if (thermalHint != null) {
        return Semantics(
          liveRegion: true,
          child: Text(
            thermalHint,
            key: const Key('music_thermal_hint'),
            textAlign: TextAlign.center,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: TextStyle(
              color: pal.warning,
              fontSize: 12.5,
              letterSpacing: 0.25,
            ),
          ),
        );
      }
    }

    if (!_vs.savedBannerActive &&
        !_vs.saveFailedBanner &&
        !_showPrebufferStepper &&
        _vs.state == MusicPlaybackState.idle &&
        hasResume &&
        !(_vs.isLockedOneShot && _vs.lockedTrackCompleted)) {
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

    final spec = _resolveSignalTriadSpec(s, pal);
    return _buildSignalTriadWidget(spec, pal);
  }

  bool get _showPrebufferStepper =>
      _vs.waitingForLatePrebuffer &&
      (_vs.state == MusicPlaybackState.idle ||
          _vs.state == MusicPlaybackState.generating) &&
      _vs.prebufferStage != MusicGenStage.none;

  String? _thermalHintText(AppStrings s) => switch (_vs.thermalLevel) {
    'critical' => s.radioThermalCriticalHint,
    'severe' => s.radioThermalSevereHint,
    _ => null,
  };

  _SignalTriadSpec _resolveSignalTriadSpec(AppStrings s, MorandiPalette pal) {
    if (_vs.savedBannerActive) {
      return _SignalTriadSpec(
        states: const [
          TriadLedState.done,
          TriadLedState.done,
          TriadLedState.done,
        ],
        label: s.radioStatusSavedClip,
        labelKey: const Key('music_saved_banner'),
        emphasizeLabel: true,
        liveRegion: true,
      );
    }
    if (_vs.saveFailedBanner) {
      return _SignalTriadSpec(
        states: const [
          TriadLedState.active,
          TriadLedState.idle,
          TriadLedState.idle,
        ],
        label: s.radioStatusSaveFailed,
        labelKey: const Key('music_save_failed_banner'),
        emphasizeLabel: true,
        colorOverride: pal.danger,
        liveRegion: true,
      );
    }
    if (_showPrebufferStepper) {
      return _resolveStepperTriadSpec(
        s,
        stage: _vs.prebufferStage,
        stageCurrent: _vs.prebufferStageCurrent,
        stageTotal: _vs.prebufferStageTotal,
        progress: _genLatch.value,
      );
    }

    switch (_vs.state) {
      case MusicPlaybackState.generating:
        return _resolveStepperTriadSpec(
          s,
          stage: _vs.stage,
          stageCurrent: _vs.stageCurrent,
          stageTotal: _vs.stageTotal,
          progress: _genLatch.value,
        );
      case MusicPlaybackState.playing:
        if (_vs.playingFavoriteId != null) {
          return _SignalTriadSpec(
            states: const [
              TriadLedState.done,
              TriadLedState.done,
              TriadLedState.done,
            ],
            label: s.radioStatusPlayingFavorite,
            labelKey: const Key('music_status_text'),
            liveRegion: true,
          );
        }
        if (_vs.isLockedOneShot) {
          return _SignalTriadSpec(
            states: const [
              TriadLedState.done,
              TriadLedState.done,
              TriadLedState.done,
            ],
            label: s.radioStatusLockedPlaying,
            labelKey: const Key('music_status_text'),
            liveRegion: true,
          );
        }
        final isRadioPlaying =
            _vs.playingFavoriteId == null && _vs.playingCachedId == null;
        if (isRadioPlaying &&
            (_vs.bufferedNext ||
                (!_vs.prebuffering &&
                    _vs.stagedReplayReady &&
                    (_vs.upNextSource == 'favorite' ||
                        _vs.upNextSource == 'cached')))) {
          final bufferedSecs =
              (_vs.bufferedMs > 0
                      ? _vs.bufferedMs / 1000
                      : _vs.tune.effectiveDurationSecs)
                  .round();
          final readyLabel = _vs.rollingContinuation
              ? s.radioRollingUpNextReadyTap(bufferedSecs)
              : s.radioUpNextReadyTap;
          final sourceGlyph = switch (_vs.upNextSource) {
            'favorite' => '♥',
            'cached' => '↺',
            'fresh' => '✦',
            _ => null,
          };
          return _SignalTriadSpec(
            states: triadStatesForProgress(1.0, allReady: true),
            label: readyLabel,
            labelKey: const Key('music_status_text'),
            emphasizeLabel: true,
            sourceBadge: sourceGlyph,
            liveRegion: true,
            semanticsLabel: readyLabel,
            interactive: true,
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
          return _SignalTriadSpec(
            states: triadStatesForProgress(_prebufferLatch.value),
            label: label,
            labelKey: const Key('music_up_next_preparing_text'),
            sourceBadge: stagedGlyph,
            liveRegion: true,
          );
        }
        return _SignalTriadSpec(
          states: const [
            TriadLedState.active,
            TriadLedState.idle,
            TriadLedState.idle,
          ],
          label: _vs.rollingContinuation
              ? s.radioRollingActiveHint
              : s.radioStatusPlayingPreparing,
          labelKey: const Key('music_status_text'),
          liveRegion: true,
        );
      case MusicPlaybackState.paused:
        return _SignalTriadSpec(
          states: const [
            TriadLedState.idle,
            TriadLedState.idle,
            TriadLedState.idle,
          ],
          label: s.radioStatusPaused,
          labelKey: const Key('music_status_text'),
        );
      case MusicPlaybackState.error:
      case MusicPlaybackState.idle:
        if (_vs.state == MusicPlaybackState.idle &&
            _vs.isLockedOneShot &&
            _vs.lockedTrackCompleted) {
          return _SignalTriadSpec(
            states: const [
              TriadLedState.done,
              TriadLedState.done,
              TriadLedState.done,
            ],
            label: s.radioStatusLockedCompleted,
            labelKey: const Key('music_status_text'),
            liveRegion: true,
          );
        }
        return _SignalTriadSpec(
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

  _SignalTriadSpec _resolveStepperTriadSpec(
    AppStrings s, {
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
    return _SignalTriadSpec(
      triadKey: const Key('music_stage_stepper'),
      states: triadStatesForProgress(
        progress,
        allReady: stage == MusicGenStage.done,
      ),
      label: label,
      emphasizeLabel: true,
      liveRegion: true,
      semanticsLabel: label,
    );
  }

  Widget _buildSignalTriadWidget(_SignalTriadSpec spec, MorandiPalette pal) {
    final triad = BraunSignalTriad(
      key: spec.triadKey,
      palette: pal,
      states: spec.states,
      label: spec.label,
      labelKey: spec.labelKey,
      emphasizeLabel: spec.emphasizeLabel,
      colorOverride: spec.colorOverride,
    );
    final badge = spec.sourceBadge;
    final content = badge == null
        ? triad
        : Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                badge,
                key: const Key('music_up_next_source_badge'),
                style: TextStyle(
                  color: pal.accent,
                  fontSize: 11.5,
                  fontWeight: FontWeight.w600,
                ),
              ),
              Flexible(child: triad),
            ],
          );

    if (spec.interactive) {
      return Semantics(
        button: true,
        liveRegion: spec.liveRegion,
        label: spec.semanticsLabel ?? spec.label,
        child: Material(
          color: Colors.transparent,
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
              child: Center(widthFactor: 1.0, child: content),
            ),
          ),
        ),
      );
    }

    if (spec.liveRegion) {
      return Semantics(
        liveRegion: true,
        label: spec.semanticsLabel,
        child: content,
      );
    }
    return content;
  }
}

class _SignalTriadSpec {
  const _SignalTriadSpec({
    required this.states,
    required this.label,
    this.triadKey,
    this.labelKey,
    this.emphasizeLabel = false,
    this.colorOverride,
    this.sourceBadge,
    this.liveRegion = false,
    this.semanticsLabel,
    this.interactive = false,
  });

  final List<TriadLedState> states;
  final String label;
  final Key? triadKey;
  final Key? labelKey;
  final bool emphasizeLabel;
  final Color? colorOverride;
  final String? sourceBadge;
  final bool liveRegion;
  final String? semanticsLabel;
  final bool interactive;
}
