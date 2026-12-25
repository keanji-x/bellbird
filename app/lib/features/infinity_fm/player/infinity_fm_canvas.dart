import 'package:flutter/rendering.dart';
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
export 'multi_window_generation_progress_tracker.dart';

/// Strips matching outer Chinese guillemets (`《...》`) for clean title display.
String stripOuterGuillemets(String raw) {
  var value = raw.trim();
  while (value.length >= 2 && value.startsWith('《') && value.endsWith('》')) {
    value = value.substring(1, value.length - 1).trim();
  }
  return value;
}

/// Main Infinity FM stage (Rev 5 / Wave 6B / Wave 8D):
/// - Adaptive single focal hero:
///   - Pure instrumental -> static 9-row [BraunDotMatrixWave] (0 animation, scrubbable)
///   - Vocal / lyrics -> unified Direction-B [BraunScriptStage] (no dot-matrix wave)
/// - Unified recessed [BraunCrystalProgressBar] with 1-line tabular timecode above
/// - Strictly monotonic [BraunSignalTriad] status indicator fed directly from
///   controller single-source-of-truth progress fields.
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
    this.pinnedLyricTitle,
    this.pinnedTakeIndex,
    this.onUnpinLyric,
    this.isLyricLocked,
    this.onToggleLyricLock,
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

  /// Optional clean vocal song title shown above [BraunScriptStage] (no `《》`).
  final String? pinnedLyricTitle;

  /// Optional subtle inline `#N` take index shown beside the title when multiple takes exist.
  final int? pinnedTakeIndex;

  /// Legacy callback invoked when unlocking from the header lock button if [onToggleLyricLock] is null.
  final VoidCallback? onUnpinLyric;

  /// Whether the active vocal lyric is locked in `lockedOneShot` mode.
  final bool? isLyricLocked;

  /// Invoked with the desired next lock state when tapping the top-right `22px` lock toggle icon.
  final ValueChanged<bool>? onToggleLyricLock;

  /// When `true`, shows quiet muted grille + warning triad + switch-to-cached link.
  final bool thermalCooldownBlocked;

  /// Invoked when tapping `切换到本地有曲频段 ›` during thermal cooldown.
  final VoidCallback? onSwitchToCachedStation;

  @override
  State<InfinityFmCanvas> createState() => _InfinityFmCanvasState();
}

class _LyricDisplayLine {
  const _LyricDisplayLine({
    required this.text,
    required this.stanzaIndex,
    required this.weight,
  });

  final String text;
  final int stanzaIndex;
  final double weight;
}

class _InfinityFmCanvasState extends State<InfinityFmCanvas> {
  static const Duration _manualScrollHoldDuration = Duration(seconds: 5);

  int? _scrubPreviewMs;
  final ScrollController _lyricsScrollController = ScrollController();
  final GlobalKey _activeLyricLineKey = GlobalKey();
  int _lastAutoScrolledLineIndex = -1;
  bool _userDraggingLyrics = false;
  DateTime? _lyricsAutoScrollResumeAt;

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
  void dispose() {
    _lyricsScrollController.dispose();
    super.dispose();
  }

  @override
  void didUpdateWidget(InfinityFmCanvas oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (_trackKeyFor(oldWidget.viewState) != _currentTrackKey) {
      _scrubPreviewMs = null;
      _lastAutoScrolledLineIndex = -1;
      _userDraggingLyrics = false;
      _lyricsAutoScrollResumeAt = null;
      if (_lyricsScrollController.hasClients) {
        _lyricsScrollController.jumpTo(0.0);
      }
    }
  }

  bool _onLyricsScrollNotification(UserScrollNotification notification) {
    if (notification.direction == ScrollDirection.forward ||
        notification.direction == ScrollDirection.reverse) {
      _userDraggingLyrics = true;
      _lyricsAutoScrollResumeAt =
          DateTime.now().add(_manualScrollHoldDuration);
    } else if (notification.direction == ScrollDirection.idle) {
      _userDraggingLyrics = false;
      if (_lyricsAutoScrollResumeAt != null) {
        _lyricsAutoScrollResumeAt =
            DateTime.now().add(_manualScrollHoldDuration);
      }
    }
    return false;
  }

  void _maybeAutoScrollLyrics(int activeLineIndex, {required bool isPlaying}) {
    if (!isPlaying || activeLineIndex == _lastAutoScrolledLineIndex) return;
    final resumeAt = _lyricsAutoScrollResumeAt;
    if (_userDraggingLyrics ||
        (resumeAt != null && DateTime.now().isBefore(resumeAt))) {
      return;
    }
    if (activeLineIndex <= 0) {
      if (_lyricsScrollController.hasClients &&
          _lyricsScrollController.offset > 0) {
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (!mounted || !_lyricsScrollController.hasClients) return;
          final resumeAtPost = _lyricsAutoScrollResumeAt;
          if (_userDraggingLyrics ||
              (resumeAtPost != null && DateTime.now().isBefore(resumeAtPost))) {
            return;
          }
          _lyricsScrollController.jumpTo(0.0);
          _lastAutoScrolledLineIndex = 0;
        });
      } else {
        _lastAutoScrolledLineIndex = 0;
      }
      return;
    }
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !_lyricsScrollController.hasClients) return;
      final resumeAtPost = _lyricsAutoScrollResumeAt;
      if (_userDraggingLyrics ||
          (resumeAtPost != null && DateTime.now().isBefore(resumeAtPost))) {
        return;
      }
      final ctx = _activeLyricLineKey.currentContext;
      if (ctx == null || !ctx.mounted) return;
      Scrollable.ensureVisible(
        ctx,
        alignment: 0.28,
        duration: Duration.zero,
      );
      _lastAutoScrolledLineIndex = activeLineIndex;
    });
  }

  List<_LyricDisplayLine> _parseAllVocalLines(String raw) {
    final blocks = parseLyricsToBlocks(raw);
    final lines = <_LyricDisplayLine>[];
    var stanza = 0;
    for (final block in blocks) {
      if (!block.kind.isVocal) continue;
      final blockLines = block.text
          .split('\n')
          .map((l) => l.trim())
          .where((l) => l.isNotEmpty)
          .toList();
      if (blockLines.isEmpty) continue;
      for (final text in blockLines) {
        final weight =
            text.runes.length < 4 ? 4.0 : text.runes.length.toDouble();
        lines.add(_LyricDisplayLine(
          text: text,
          stanzaIndex: stanza,
          weight: weight,
        ));
      }
      stanza++;
    }
    return lines;
  }

  int _activeLyricLineIndex(List<_LyricDisplayLine> lines, double progress) {
    if (lines.length <= 1) return 0;
    final clamped = progress.clamp(0.0, 1.0);
    if (clamped <= 0.0) return 0;
    if (clamped >= 1.0) return lines.length - 1;
    final totalWeight = lines.fold<double>(0.0, (sum, l) => sum + l.weight);
    if (totalWeight <= 0.0) return 0;
    final target = clamped * totalWeight;
    var acc = 0.0;
    for (var i = 0; i < lines.length; i++) {
      acc += lines[i].weight;
      if (target < acc) return i;
    }
    return lines.length - 1;
  }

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
    final currentLabel = formatRadioTimecode(posMs);
    final hasKnownTotal =
        hasRealDuration ||
        _vs.state != MusicPlaybackState.idle ||
        _vs.durationMs > 0 ||
        _vs.seekableMs > 0;
    final endLabel = hasKnownTotal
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

    final isWaitingPrebuffer =
        _vs.waitingForLatePrebuffer || _vs.isWaitingBackgroundPrebuffer;
    final showFullTuneChoreography =
        !widget.thermalCooldownBlocked &&
        _vs.state == MusicPlaybackState.generating &&
        !_vs.isPromotedBuffering &&
        !isWaitingPrebuffer &&
        _vs.positionMs == 0;
    final showBreathingChoreography =
        !widget.thermalCooldownBlocked &&
        !showFullTuneChoreography &&
        ((_vs.state == MusicPlaybackState.generating &&
                _vs.isPromotedBuffering) ||
            (isWaitingPrebuffer &&
                (_vs.state == MusicPlaybackState.idle ||
                    _vs.state == MusicPlaybackState.generating)));

    final effectiveLyrics = _vs.activeTrackLyrics != null
        ? _vs.activeTrackLyrics!.trim()
        : (hasResume ? _vs.resumeLyrics.trim() : _vs.tune.effectiveLyrics);
    final allLines =
        (!widget.thermalCooldownBlocked &&
                !showFullTuneChoreography &&
                !showBreathingChoreography &&
                effectiveLyrics.isNotEmpty)
            ? _parseAllVocalLines(effectiveLyrics)
            : const <_LyricDisplayLine>[];
    final showLyrics = allLines.isNotEmpty;
    final cleanPinnedTitle = stripOuterGuillemets(widget.pinnedLyricTitle ?? '');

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
          final genProgress = _vs.generationProgress;
          final stageLabel = _stageStepName(s, _vs.stage);
          final stageTriad = triadStatesForProgress(
            genProgress,
            allReady: _vs.stage == MusicGenStage.done,
          );
          hero = BraunRadioTuneChoreography(
            palette: pal,
            targetFrequencyMhz: _vs.station.frequencyMhz,
            fromFrequencyMhz: widget.previousFrequencyMhz,
            sessionKey: '${_vs.station.id}:${_vs.segmentId}',
            active: true,
            height: compact ? 128.0 : 156.0,
            generationProgress: genProgress,
            statusLabel: stageLabel,
            triadStates: stageTriad,
          );
        } else if (showBreathingChoreography) {
          hero = BraunRadioTuneChoreography(
            palette: pal,
            targetFrequencyMhz: _vs.station.frequencyMhz,
            fromFrequencyMhz: widget.previousFrequencyMhz,
            active: true,
            startInBreathing: true,
            height: waveHeight,
          );
        } else if (showLyrics) {
          final lyricProgress = hasRealDuration || _vs.durationMs > 0
              ? progress
              : 0.0;
          final activeIdx = _activeLyricLineIndex(allLines, lyricProgress);
          _maybeAutoScrollLyrics(
            activeIdx,
            isPlaying: _vs.state == MusicPlaybackState.playing,
          );

          final prevLines = <String>[];
          final prevStanzaBreaks = <int>{};
          for (var i = 0; i < activeIdx && i < allLines.length; i++) {
            if (i > 0 &&
                allLines[i].stanzaIndex != allLines[i - 1].stanzaIndex) {
              prevStanzaBreaks.add(i);
            }
            prevLines.add(allLines[i].text);
          }

          final heroLines = <String>[allLines[activeIdx].text];

          final nextLines = <String>[];
          final nextStanzaBreaks = <int>{};
          for (var i = activeIdx + 1; i < allLines.length; i++) {
            final nextPos = i - (activeIdx + 1);
            if (nextPos > 0 &&
                allLines[i].stanzaIndex != allLines[i - 1].stanzaIndex) {
              nextStanzaBreaks.add(nextPos);
            }
            nextLines.add(allLines[i].text);
          }

          final prevToHeroGap =
              (activeIdx > 0 &&
                      activeIdx < allLines.length &&
                      allLines[activeIdx].stanzaIndex !=
                          allLines[activeIdx - 1].stanzaIndex)
                  ? 18.0
                  : 10.0;
          final heroToNextGap =
              (activeIdx + 1 < allLines.length &&
                      allLines[activeIdx + 1].stanzaIndex !=
                          allLines[activeIdx].stanzaIndex)
                  ? 18.0
                  : 10.0;

          final isLocked = widget.isLyricLocked ?? _vs.isLockedOneShot;
          final effectiveOnToggleLock =
              widget.onToggleLyricLock ??
              (widget.onUnpinLyric != null
                  ? (nextLocked) {
                      if (!nextLocked) widget.onUnpinLyric!();
                    }
                  : null);
          final displayTakeIndex =
              (widget.pinnedTakeIndex != null && widget.pinnedTakeIndex! > 0)
                  ? widget.pinnedTakeIndex
                  : null;
          final showHeader =
              cleanPinnedTitle.isNotEmpty || effectiveOnToggleLock != null;

          hero = Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (showHeader) ...[
                Padding(
                  padding: const EdgeInsetsDirectional.only(
                    start: 18,
                    end: 6,
                  ),
                  child: Row(
                    key: const Key('music_lyric_header'),
                    crossAxisAlignment: CrossAxisAlignment.center,
                    children: [
                      Expanded(
                        child: GestureDetector(
                          behavior: HitTestBehavior.opaque,
                          onTap: () {
                            HapticFeedback.selectionClick();
                            widget.onOpenTune();
                          },
                          child: Padding(
                            padding: const EdgeInsets.symmetric(vertical: 8),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              crossAxisAlignment: CrossAxisAlignment.baseline,
                              textBaseline: TextBaseline.alphabetic,
                              children: [
                                if (cleanPinnedTitle.isNotEmpty)
                                  Flexible(
                                    child: Text(
                                      cleanPinnedTitle,
                                      key: const Key('music_lyric_title_text'),
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: TextStyle(
                                        color: pal.ink,
                                        fontSize: 17,
                                        fontWeight: FontWeight.w600,
                                        letterSpacing: -0.2,
                                      ),
                                    ),
                                  ),
                                if (displayTakeIndex != null) ...[
                                  const SizedBox(width: 8),
                                  Text(
                                    '#$displayTakeIndex',
                                    key: const Key(
                                      'music_lyric_take_index_text',
                                    ),
                                    maxLines: 1,
                                    style: TextStyle(
                                      color: pal.iconMuted,
                                      fontSize: 13.5,
                                      fontWeight: FontWeight.w500,
                                      fontFeatures: const [
                                        FontFeature.tabularFigures(),
                                      ],
                                    ),
                                  ),
                                ],
                              ],
                            ),
                          ),
                        ),
                      ),
                      if (effectiveOnToggleLock != null) ...[
                        const SizedBox(width: 4),
                        Semantics(
                          button: true,
                          toggled: isLocked,
                          label: isLocked
                              ? s.radioUnlockLyricTooltip
                              : s.radioLockLyricTooltip,
                          child: GestureDetector(
                            key: const Key('music_lyric_lock_btn'),
                            behavior: HitTestBehavior.opaque,
                            onTap: () {
                              HapticFeedback.selectionClick();
                              effectiveOnToggleLock(!isLocked);
                            },
                            child: SizedBox(
                              width: 48,
                              height: 44,
                              child: Center(
                                child: PlayerIcon(
                                  isLocked
                                      ? PlayerSymbol.lock
                                      : PlayerSymbol.lockOpen,
                                  size: 22,
                                  color: isLocked ? pal.ink : pal.iconMuted,
                                ),
                              ),
                            ),
                          ),
                        ),
                      ],
                    ],
                  ),
                ),
                const SizedBox(height: 12),
              ],
              Padding(
                padding: const EdgeInsetsDirectional.only(
                  start: 18,
                  end: 22,
                ),
                child: ConstrainedBox(
                  key: const Key('music_lyrics_preview'),
                  constraints: BoxConstraints(
                    minHeight: compact ? 84.0 : 120.0,
                    maxHeight: (constraints.maxHeight * 0.56).clamp(
                      120.0,
                      340.0,
                    ),
                  ),
                  child: NotificationListener<UserScrollNotification>(
                    onNotification: _onLyricsScrollNotification,
                    child: BraunScriptStage(
                      palette: pal,
                      metaLabel: null,
                      prevLines: prevLines,
                      prevStanzaBreaks: prevStanzaBreaks,
                      prevLineAlpha: 0.72,
                      prevToHeroGap: prevToHeroGap,
                      heroLines: heroLines,
                      heroToNextGap: heroToNextGap,
                      nextLines: nextLines,
                      nextStanzaBreaks: nextStanzaBreaks,
                      nextLineAlpha: 0.72,
                      activeHeroKey: _activeLyricLineKey,
                      scrollController: _lyricsScrollController,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 0,
                        vertical: 6,
                      ),
                      onTap: () {
                        HapticFeedback.selectionClick();
                        widget.onOpenTune();
                      },
                    ),
                  ),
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

        return SizedBox(
          key: const Key('music_canvas_slot'),
          child: Center(
            child: SingleChildScrollView(
              padding: const EdgeInsets.symmetric(vertical: 8),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  if (showLyrics)
                    hero
                  else
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 22),
                      child: hero,
                    ),
                  if (!showFullTuneChoreography) ...[
                    SizedBox(height: compact ? 16 : 26),
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 22),
                      child: BraunCrystalProgressBar(
                        key: const Key('music_crystal_progress_bar'),
                        palette: pal,
                        progress: progress,
                        currentLabel: currentLabel,
                        endLabel: endLabel,
                        currentLabelKey: const Key('music_timecode_text'),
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
                    ),
                    SizedBox(height: compact ? 10 : 16),
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 22),
                      child: Center(
                        child: _buildStatusBand(
                          s,
                          pal,
                          hasResume: hasResume,
                        ),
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
      (_vs.waitingForLatePrebuffer || _vs.isWaitingBackgroundPrebuffer) &&
      (_vs.state == MusicPlaybackState.idle ||
          _vs.state == MusicPlaybackState.generating) &&
      (_vs.prebufferStage != MusicGenStage.none || _vs.prebufferProgress > 0);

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
      final effectiveStage = _vs.prebufferStage != MusicGenStage.none
          ? _vs.prebufferStage
          : (_vs.prebufferProgress >= 1.0
                ? MusicGenStage.done
                : MusicGenStage.encodingText);
      return _resolveStepperTriadSpec(
        s,
        stage: effectiveStage,
        progress: _vs.prebufferProgress,
      );
    }

    switch (_vs.state) {
      case MusicPlaybackState.generating:
        return _resolveStepperTriadSpec(
          s,
          stage: _vs.stage,
          progress: _vs.generationProgress,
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
          final readyLabel = s.radioUpNextReadyTap;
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
          final pct = _vs.prebufferProgress > 0
              ? (_vs.prebufferProgress * 100).round().clamp(1, 99)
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
              : s.radioStatusPlayingPreparing;
          final stagedGlyph = _vs.stagedReplayReady
              ? switch (_vs.upNextSource) {
                  'favorite' => '♥',
                  'cached' => '↺',
                  _ => null,
                }
              : null;
          return _SignalTriadSpec(
            states: triadStatesForProgress(_vs.prebufferProgress),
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
          label: s.radioStatusPlayingPreparing,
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

  static String _stageStepName(AppStrings s, MusicGenStage stage) =>
      switch (stage.uiStepIndex.clamp(0, 2)) {
        0 => s.radioStageArrange,
        1 => s.radioStageRender,
        _ => s.radioStageDecode,
      };

  _SignalTriadSpec _resolveStepperTriadSpec(
    AppStrings s, {
    required MusicGenStage stage,
    required double progress,
  }) {
    final stepName = _stageStepName(s, stage);
    final allReady = stage == MusicGenStage.done;
    final pct = allReady ? 100 : (progress * 100).round().clamp(0, 99);
    final label = pct > 0 ? '$stepName $pct%' : stepName;
    return _SignalTriadSpec(
      triadKey: const Key('music_stage_stepper'),
      states: triadStatesForProgress(progress, allReady: allReady),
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
