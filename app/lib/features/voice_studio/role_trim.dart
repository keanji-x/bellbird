import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/morandi_palettes.dart';
import '../../core/l10n/app_strings.dart';
import 'role_api.dart';

typedef ImportedVoice = ({String source, VoiceRegion region});

class RoleTrim extends StatefulWidget {
  const RoleTrim({
    super.key,
    required this.clip,
    required this.palette,
    required this.api,
    required this.name,
    this.initial,
  });
  final ReferenceClip clip;
  final VoiceRegion? initial;
  final String name;
  final RoleApi api;
  final MorandiPalette palette;
  @override
  State<RoleTrim> createState() => _RoleTrimState();
}

class _RoleTrimState extends State<RoleTrim> with WidgetsBindingObserver {
  static const int _minSelectionMs = 1000;
  static const int _defaultSelectionMs = 5000;
  static const int _maxSelectionMs = 10000;

  late ReferenceClip clip = widget.clip;
  double? _seekPosition;
  bool applied = false;
  bool loading = false;
  late int start = (widget.initial?.startMs ?? 0).clamp(0, clip.durationMs);
  late int end = (widget.initial?.endMs ?? (start + _defaultSelectionMs)).clamp(
    start,
    (start + _maxSelectionMs).clamp(0, clip.durationMs),
  );
  bool authorized = false, playing = false, busy = false;
  String? error;
  int revision = 0;
  VoiceRegion get region => VoiceRegion(clip, start, end);

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused && playing) _stop();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    if (playing) unawaited(widget.api.stop());
    if (!applied && clip != widget.clip) unawaited(widget.api.release(clip));
    if (busy) unawaited(widget.api.cancel());
    super.dispose();
  }

  void _stop() {
    revision++;
    if (playing) {
      setState(() => playing = false);
      unawaited(widget.api.stop());
    }
  }

  Future<void> _play() async {
    if (playing) {
      _stop();
      return;
    }
    final token = ++revision;
    setState(() {
      playing = true;
      error = null;
    });
    try {
      await widget.api.play(region);
      if (mounted && token == revision) setState(() => playing = false);
    } on Exception {
      if (mounted && token == revision) {
        setState(() {
          playing = false;
          error = AppStrings.of(context).trimPlayError;
        });
      }
    }
  }

  Future<void> _seek(int offsetMs) async {
    _stop();
    setState(() {
      loading = true;
      error = null;
    });
    try {
      final next = await widget.api.seek(clip, offsetMs);
      if (!mounted || ModalRoute.of(context)?.isCurrent != true) {
        await widget.api.release(next);
        return;
      }
      if (clip != widget.clip) unawaited(widget.api.release(clip));
      setState(() {
        clip = next;
        start = 0;
        end = clip.durationMs.clamp(0, _defaultSelectionMs);
        authorized = false;
      });
    } on Exception {
      if (mounted) {
        setState(() => error = AppStrings.of(context).trimSeekError);
      }
    } finally {
      if (mounted) setState(() => loading = false);
    }
  }

  Future<void> _use() async {
    if (busy || loading || !authorized) return;
    _stop();
    setState(() {
      busy = true;
      error = null;
    });
    try {
      final source = await widget.api.enroll(region, widget.name);
      if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
      applied = true;
      busy = false;
      Navigator.of(
        context,
      ).pop<ImportedVoice>((source: source, region: region));
    } on Exception {
      if (mounted) {
        setState(() {
          busy = false;
          error = AppStrings.of(context).trimEnrollError;
        });
      }
    }
  }

  void _set(int a, int b) {
    _stop();
    var nextStart = a.clamp(0, clip.durationMs);
    var nextEnd = b.clamp(0, clip.durationMs);
    final movingStart = a != start && b == end;
    if (movingStart) {
      nextStart = nextStart.clamp(
        0,
        (nextEnd - _minSelectionMs).clamp(0, clip.durationMs),
      );
      if (nextEnd - nextStart > _maxSelectionMs) {
        nextEnd = (nextStart + _maxSelectionMs).clamp(0, clip.durationMs);
      }
    } else {
      nextEnd = nextEnd.clamp(
        (nextStart + _minSelectionMs).clamp(0, clip.durationMs),
        clip.durationMs,
      );
      if (nextEnd - nextStart > _maxSelectionMs) {
        nextStart = (nextEnd - _maxSelectionMs).clamp(0, clip.durationMs);
      }
    }
    setState(() {
      start = nextStart;
      end = nextEnd;
      error = null;
    });
  }

  String _time(int ms) =>
      '${(ms ~/ 60000).toString().padLeft(2, '0')}:${((ms ~/ 1000) % 60).toString().padLeft(2, '0')}.${ms ~/ 100 % 10}';

  Widget _edge(bool left, AppStrings s, MorandiPalette p) {
    void nudge(int delta) =>
        left ? _set(start + delta, end) : _set(start, end + delta);
    return Column(
      children: [
        Text(
          left ? s.trimStartLabel : s.trimEndLabel,
          style: TextStyle(color: p.inkSecondary, fontSize: 12),
        ),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            IconButton(
              tooltip: s.trimEarlierTooltip,
              onPressed: () => nudge(-100),
              icon: Icon(Icons.remove, size: 16, color: p.ink),
            ),
            Text(
              _time(clip.offsetMs + (left ? start : end)),
              style: TextStyle(
                color: p.ink,
                fontSize: 14,
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
            IconButton(
              tooltip: s.trimLaterTooltip,
              onPressed: () => nudge(100),
              icon: Icon(Icons.add, size: 16, color: p.ink),
            ),
          ],
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final p = widget.palette;
    final length = clip.durationMs;
    final errorColor = p.danger;
    final overlayBrightness = p.isLight ? Brightness.dark : Brightness.light;

    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: SystemUiOverlayStyle(
        statusBarColor: Colors.transparent,
        statusBarIconBrightness: overlayBrightness,
        systemNavigationBarColor: Colors.transparent,
        systemNavigationBarIconBrightness: overlayBrightness,
      ),
      child: Scaffold(
        backgroundColor: p.surfaceBottom,
        extendBodyBehindAppBar: true,
        appBar: AppBar(
          backgroundColor: Colors.transparent,
          centerTitle: true,
          leading: IconButton(
            tooltip: s.backTooltip,
            icon: Icon(
              Icons.arrow_back_ios_new_rounded,
              size: 19,
              color: p.ink,
            ),
            onPressed: () => Navigator.maybePop(context),
          ),
          foregroundColor: p.ink,
          surfaceTintColor: Colors.transparent,
          title: Text(
            busy ? s.cloningVoiceTitle : s.trimVoiceTitle,
            style: TextStyle(fontSize: 16, color: p.ink),
          ),
        ),
        body: DecoratedBox(
          decoration: BoxDecoration(gradient: p.editorGradient),
          child: SafeArea(
            child: loading
                ? Center(child: CircularProgressIndicator(color: p.accent))
                : busy
                ? Center(
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        CircularProgressIndicator(
                          color: p.accent,
                          strokeWidth: 2,
                        ),
                        const SizedBox(height: 22),
                        Text(
                          s.preparingVoice,
                          style: TextStyle(color: p.ink),
                        ),
                        TextButton(
                          onPressed: () => Navigator.pop(context),
                          style: TextButton.styleFrom(
                            foregroundColor: p.inkSecondary,
                          ),
                          child: Text(s.cancelProcessingAction),
                        ),
                      ],
                    ),
                  )
                : LayoutBuilder(
                    builder: (context, bounds) => SingleChildScrollView(
                      padding: const EdgeInsets.fromLTRB(25, 38, 25, 22),
                      child: ConstrainedBox(
                        constraints: BoxConstraints(
                          minHeight: (bounds.maxHeight - 60).clamp(
                            0.0,
                            double.infinity,
                          ),
                        ),
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            Column(
                              crossAxisAlignment: CrossAxisAlignment.stretch,
                              children: [
                                Text(
                                  s.trimHeading,
                                  style: TextStyle(
                                    color: p.ink,
                                    fontSize: 23,
                                    fontWeight: FontWeight.w500,
                                  ),
                                ),
                                const SizedBox(height: 10),
                                Text(
                                  s.trimSubheading,
                                  style: TextStyle(
                                    color: p.inkSecondary,
                                    height: 1.6,
                                  ),
                                ),
                                const SizedBox(height: 24),
                                Row(
                                  children: [
                                    Icon(
                                      Icons.graphic_eq_rounded,
                                      color: p.accent,
                                    ),
                                    const SizedBox(width: 10),
                                    Expanded(
                                      child: Text(
                                        clip.name,
                                        maxLines: 1,
                                        overflow: TextOverflow.ellipsis,
                                        style: TextStyle(color: p.ink),
                                      ),
                                    ),
                                    Text(
                                      _time(
                                        clip.totalMs > 0
                                            ? clip.totalMs
                                            : length,
                                      ),
                                      style: TextStyle(
                                        fontSize: 12,
                                        color: p.inkSecondary,
                                      ),
                                    ),
                                  ],
                                ),
                                if (clip.totalMs > 30000)
                                  Row(
                                    children: [
                                      IconButton(
                                        tooltip: s.trimPrevSegmentTooltip,
                                        onPressed: clip.offsetMs > 100
                                            ? () => _seek(
                                                (clip.offsetMs - 25000).clamp(
                                                  0,
                                                  clip.totalMs,
                                                ),
                                              )
                                            : null,
                                        icon: Icon(
                                          Icons.chevron_left,
                                          color: clip.offsetMs > 100
                                              ? p.ink
                                              : p.iconMuted.withValues(
                                                  alpha: 0.45,
                                                ),
                                        ),
                                      ),
                                      Expanded(
                                        child: Slider(
                                          value:
                                              _seekPosition ??
                                              clip.offsetMs.toDouble().clamp(
                                                0.0,
                                                (clip.totalMs - 30000)
                                                    .toDouble(),
                                              ),
                                          max: (clip.totalMs - 30000)
                                              .toDouble(),
                                          onChanged: (v) =>
                                              setState(() => _seekPosition = v),
                                          onChangeEnd: (v) {
                                            _seekPosition = null;
                                            _seek(v.round());
                                          },
                                          activeColor: p.accent,
                                          inactiveColor: p.hairline,
                                        ),
                                      ),
                                      IconButton(
                                        tooltip: s.trimNextSegmentTooltip,
                                        onPressed:
                                            clip.offsetMs + length <
                                                clip.totalMs - 100
                                            ? () => _seek(
                                                (clip.offsetMs + 25000).clamp(
                                                  0,
                                                  clip.totalMs - 30000,
                                                ),
                                              )
                                            : null,
                                        icon: Icon(
                                          Icons.chevron_right,
                                          color:
                                              clip.offsetMs + length <
                                                  clip.totalMs - 100
                                              ? p.ink
                                              : p.iconMuted.withValues(
                                                  alpha: 0.45,
                                                ),
                                        ),
                                      ),
                                    ],
                                  ),
                                const SizedBox(height: 28),
                                Text(
                                  s.trimSelectedDuration(
                                    (region.duration / 1000).toStringAsFixed(1),
                                  ),
                                  style: TextStyle(fontSize: 15, color: p.ink),
                                ),
                                const SizedBox(height: 18),
                                SizedBox(
                                  height: 116,
                                  child: Stack(
                                    fit: StackFit.expand,
                                    children: [
                                      Padding(
                                        padding: const EdgeInsets.symmetric(
                                          horizontal: 16,
                                        ),
                                        child: CustomPaint(
                                          painter: _Peaks(
                                            clip.peaks,
                                            start / length,
                                            end / length,
                                            p.accent,
                                          ),
                                        ),
                                      ),
                                      SliderTheme(
                                        data: SliderTheme.of(context).copyWith(
                                          trackHeight: 1,
                                          trackShape:
                                              const RectangularSliderTrackShape(),
                                          rangeTrackShape:
                                              const RectangularRangeSliderTrackShape(),
                                          activeTrackColor: Colors.transparent,
                                          inactiveTrackColor:
                                              Colors.transparent,
                                          thumbColor: p.accent,
                                          overlayShape:
                                              const RoundSliderOverlayShape(
                                                overlayRadius: 16,
                                              ),
                                          rangeThumbShape:
                                              const RoundRangeSliderThumbShape(
                                                enabledThumbRadius: 7,
                                              ),
                                        ),
                                        child: RangeSlider(
                                          key: const Key('voice_region'),
                                          min: 0,
                                          max: length.toDouble(),
                                          values: RangeValues(
                                            start.toDouble(),
                                            end.toDouble(),
                                          ),
                                          semanticFormatterCallback: (v) =>
                                              _time(clip.offsetMs + v.round()),
                                          onChanged: (v) => _set(
                                            v.start.round(),
                                            v.end.round(),
                                          ),
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                                const SizedBox(height: 15),
                                Row(
                                  children: [
                                    Expanded(
                                      child: FittedBox(
                                        fit: BoxFit.scaleDown,
                                        child: _edge(true, s, p),
                                      ),
                                    ),
                                    IconButton.filledTonal(
                                      key: const Key('raw_play'),
                                      tooltip: playing
                                          ? s.stopOriginalTooltip
                                          : s.playOriginalTooltip,
                                      style: IconButton.styleFrom(
                                        backgroundColor: p.accent.withValues(
                                          alpha: .16,
                                        ),
                                        foregroundColor: p.accent,
                                      ),
                                      onPressed: _play,
                                      icon: Icon(
                                        playing
                                            ? Icons.pause_rounded
                                            : Icons.play_arrow_rounded,
                                        size: 30,
                                      ),
                                    ),
                                    Expanded(
                                      child: FittedBox(
                                        fit: BoxFit.scaleDown,
                                        child: _edge(false, s, p),
                                      ),
                                    ),
                                  ],
                                ),
                                const SizedBox(height: 46),
                              ],
                            ),
                            Column(
                              crossAxisAlignment: CrossAxisAlignment.stretch,
                              children: [
                                if (error != null)
                                  Padding(
                                    padding: const EdgeInsets.only(bottom: 8),
                                    child: Text(
                                      error!,
                                      style: TextStyle(color: errorColor),
                                    ),
                                  ),
                                CheckboxListTile(
                                  key: const Key('voice_consent'),
                                  controlAffinity:
                                      ListTileControlAffinity.leading,
                                  contentPadding: EdgeInsets.zero,
                                  activeColor: p.accent,
                                  checkColor: p.sheetBackground,
                                  side: BorderSide(
                                    color: p.inkSecondary,
                                    width: 1.5,
                                  ),
                                  title: Text(
                                    s.voiceConsentLabel,
                                    style: TextStyle(
                                      fontSize: 13,
                                      color: p.inkSecondary,
                                    ),
                                  ),
                                  value: authorized,
                                  onChanged: (v) =>
                                      setState(() => authorized = v == true),
                                ),
                                FilledButton(
                                  key: const Key('use_clip'),
                                  onPressed: authorized ? _use : null,
                                  style: FilledButton.styleFrom(
                                    backgroundColor: p.ctaFill,
                                    foregroundColor: p.ctaInk,
                                    disabledBackgroundColor: p.ctaFill
                                        .withValues(alpha: 0.42),
                                    disabledForegroundColor: p.ctaInk
                                        .withValues(alpha: 0.72),
                                    shape: RoundedRectangleBorder(
                                      borderRadius: BorderRadius.circular(12),
                                    ),
                                    minimumSize: const Size.fromHeight(48),
                                  ),
                                  child: Text(s.useThisClipAction),
                                ),
                              ],
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
          ),
        ),
      ),
    );
  }
}

class _Peaks extends CustomPainter {
  const _Peaks(this.values, this.start, this.end, this.color);
  final List<double> values;
  final double start, end;
  final Color color;
  @override
  void paint(Canvas canvas, Size size) {
    final rect = Rect.fromLTRB(
      size.width * start,
      0,
      size.width * end,
      size.height,
    );
    final range = RRect.fromRectAndRadius(rect, const Radius.circular(8));
    final paint = Paint()..color = color.withValues(alpha: .09);
    canvas.drawRRect(range, paint);
    paint
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.3
      ..color = color;
    canvas.drawRRect(range, paint);
    for (var i = 0; i < values.length; i++) {
      final t = (i + .5) / values.length;
      final h = values[i].clamp(.02, 1) * size.height * .44;
      final x = t * size.width;
      paint.color = color.withValues(
        alpha: t >= start && t <= end ? 0.9 : 0.22,
      );
      canvas.drawLine(
        Offset(x, size.height / 2 - h),
        Offset(x, size.height / 2 + h),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(_Peaks old) =>
      old.start != start ||
      old.end != end ||
      old.values != values ||
      old.color != color;
}
