import 'dart:math' as math;

import 'package:flutter/foundation.dart' show mapEquals;
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/morandi_palettes.dart';
import '../../../core/l10n/app_strings.dart';
import '../player/music_radio_models.dart';
import 'fm_station_store.dart';

const List<FontFeature> kTabularNums = [FontFeature.tabularFigures()];

/// Readiness indicator rendered on each station marker along [BraunFmRuler].
///
/// - [ready]: filled dot `●`
/// - [cold]: hollow ring `○`
/// - [loading]: half-filled arc `◐`
enum FmStationReadiness { ready, cold, loading }

void _drawRulerNeedle(
  Canvas canvas,
  double x,
  double top,
  double bottom,
  Color accent,
) {
  canvas.drawLine(
    Offset(x, top),
    Offset(x, bottom),
    Paint()
      ..color = accent.withValues(alpha: 0.24)
      ..strokeWidth = 4.0
      ..strokeCap = StrokeCap.round,
  );
  canvas.drawLine(
    Offset(x, top),
    Offset(x, bottom),
    Paint()
      ..color = accent
      ..strokeWidth = 1.7
      ..strokeCap = StrokeCap.round,
  );
}

void _drawAxisLabels(
  Canvas canvas,
  Size size,
  double left,
  double usable,
  List<int> labels,
  double Function(int) norm,
  double y,
  Color labelColor,
  String? fontFamily,
) {
  for (final v in labels) {
    final tp = TextPainter(
      text: TextSpan(
        text: '$v',
        style: TextStyle(
          color: labelColor,
          fontSize: 10.0,
          fontFamily: fontFamily,
          fontFeatures: kTabularNums,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    final dx = (left + usable * norm(v) - tp.width / 2).clamp(
      0.0,
      size.width - tp.width,
    );
    tp.paint(canvas, Offset(dx, y));
  }
}

/// Linear etched FM ruler (`88.0 — 108.0 MHz`) supporting both station-snapping
/// mode (`◉` custom rings) and free-frequency picker mode (occupied slots skipped).
/// Adapts seamlessly to dark and light [MorandiPalette] shells.
class BraunFmRuler extends StatelessWidget {
  const BraunFmRuler({
    super.key,
    required this.palette,
    required this.frequencyMhz,
    this.stations = const [],
    this.activeStationId,
    this.stationReadiness,
    this.occupiedFrequencies,
    this.onSelectStation,
    this.onLongPressStation,
    this.onPickFrequency,
    this.needleColor,
    this.height = 46,
  });

  final MorandiPalette palette;
  final double frequencyMhz;
  final List<FmStation> stations;
  final String? activeStationId;
  final Map<String, FmStationReadiness>? stationReadiness;
  final List<double>? occupiedFrequencies;
  final ValueChanged<FmStation>? onSelectStation;
  final ValueChanged<FmStation>? onLongPressStation;
  final ValueChanged<double>? onPickFrequency;
  final Color? needleColor;
  final double height;

  static double _norm(double f) =>
      ((f - FmStationStore.minFrequencyMhz) /
              (FmStationStore.maxFrequencyMhz - FmStationStore.minFrequencyMhz))
          .clamp(0.0, 1.0);

  double _freqAt(double dx, double w) =>
      FmStationStore.minFrequencyMhz +
      ((dx - 8.0) / (w - 16.0).clamp(1.0, double.infinity)).clamp(0.0, 1.0) *
          (FmStationStore.maxFrequencyMhz - FmStationStore.minFrequencyMhz);

  /// Shared 2D marker layout used by both [_FmRulerPainter] and tap/drag
  /// hit-testing so every station remains visibly separated (`>= 14.0dp`) and
  /// accurately tappable even when dense 0.2 MHz custom stations cluster on
  /// narrow widths.
  static List<({FmStation station, Offset center})> computeMarkerLayout({
    required List<FmStation> stations,
    required double width,
    String? activeStationId,
    Map<String, FmStationReadiness>? stationReadiness,
  }) {
    const left = 8.0;
    const cy = 16.0;
    const minCenterGap = 14.0;
    const minGapSq = minCenterGap * minCenterGap;
    const tierCandidates = <double>[cy, cy + 7.5, cy - 7.5];

    final usable = (width - left * 2).clamp(1.0, double.infinity);
    final right = left + usable;
    final ordered = List<FmStation>.of(stations)
      ..sort((a, b) {
        final aActive = a.id == activeStationId ? 0 : 1;
        final bActive = b.id == activeStationId ? 0 : 1;
        if (aActive != bActive) return aActive - bActive;
        return a.frequencyMhz.compareTo(b.frequencyMhz);
      });

    final result = <({FmStation station, Offset center})>[];

    bool clearsAll(double cx, double cyCand) {
      for (final item in result) {
        final dx = item.center.dx - cx;
        final dy = item.center.dy - cyCand;
        if (dx * dx + dy * dy < minGapSq) return false;
      }
      return true;
    }

    double minDistSqToAll(double cx, double cyCand) {
      if (result.isEmpty) return double.infinity;
      var best = double.infinity;
      for (final item in result) {
        final dx = item.center.dx - cx;
        final dy = item.center.dy - cyCand;
        final dSq = dx * dx + dy * dy;
        if (dSq < best) best = dSq;
      }
      return best;
    }

    for (final st in ordered) {
      final rawX = (left + usable * _norm(st.frequencyMhz)).clamp(left, right);
      final active = st.id == activeStationId;
      final readiness = stationReadiness?[st.id];

      if (active && readiness != null) {
        // Keep the active readiness badge cleanly above the vertical needle.
        result.add((station: st, center: Offset(rawX, 4.5)));
        continue;
      }

      Offset? chosen;
      // 1. Prefer exact frequency X across the 3 micro-tiers.
      for (final candY in tierCandidates) {
        if (clearsAll(rawX, candY)) {
          chosen = Offset(rawX, candY);
          break;
        }
      }

      // 2. If dense neighbors crowd all 3 tiers at rawX, search outward
      //    horizontally in 1dp steps across all 3 tiers so every rendered
      //    marker stays >= 14.0dp from all previously placed markers.
      if (chosen == null) {
        final maxSteps = usable.ceil();
        outer:
        for (var step = 1; step <= maxSteps; step++) {
          for (final dir in const [1.0, -1.0]) {
            final candX = rawX + dir * step;
            if (candX < left || candX > right) continue;
            for (final candY in tierCandidates) {
              if (clearsAll(candX, candY)) {
                chosen = Offset(candX, candY);
                break outer;
              }
            }
          }
        }
      }

      // 3. Extreme fallback (impossible under 24-station cap on mobile widths).
      if (chosen == null) {
        var best = Offset(rawX, cy);
        var bestDist = -1.0;
        for (final candY in tierCandidates) {
          final d = minDistSqToAll(rawX, candY);
          if (d > bestDist) {
            bestDist = d;
            best = Offset(rawX, candY);
          }
        }
        chosen = best;
      }

      result.add((station: st, center: chosen));
    }

    return result;
  }

  FmStation? _nearest(Offset pos, double w) {
    if (stations.isEmpty) return null;
    final layout = computeMarkerLayout(
      stations: stations,
      width: w,
      activeStationId: activeStationId,
      stationReadiness: stationReadiness,
    );
    var best = layout.first.station;
    var bestD = (layout.first.center - pos).distanceSquared;
    for (final item in layout.skip(1)) {
      final d = (item.center - pos).distanceSquared;
      if (d < bestD) {
        best = item.station;
        bestD = d;
      }
    }
    return best;
  }

  void _handleInput(Offset pos, double w) {
    final dx = pos.dx;
    if (occupiedFrequencies != null) {
      final cb = onPickFrequency;
      if (cb == null) return;
      final occ = occupiedFrequencies!;
      final base = FmStationStore.snapFrequency(_freqAt(dx, w));
      bool taken(double f) => occ.any((o) => (o - f).abs() < 0.15);
      var picked = base;
      if (taken(base)) {
        for (var d = 1; d <= 100; d++) {
          final up = FmStationStore.snapFrequency(base + d * 0.2);
          if (up <= FmStationStore.maxFrequencyMhz && !taken(up)) {
            picked = up;
            break;
          }
          final dn = FmStationStore.snapFrequency(base - d * 0.2);
          if (dn >= FmStationStore.minFrequencyMhz && !taken(dn)) {
            picked = dn;
            break;
          }
        }
      }
      if ((picked - frequencyMhz).abs() >= 0.05) {
        HapticFeedback.selectionClick();
        cb(picked);
      }
      return;
    }
    final hit = _nearest(pos, w);
    if (hit != null && hit.id != activeStationId && onSelectStation != null) {
      HapticFeedback.selectionClick();
      onSelectStation!(hit);
    }
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final isStationMode = occupiedFrequencies == null && stations.isNotEmpty;
    final sortedStations = isStationMode
        ? (List<FmStation>.of(stations)
            ..sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz)))
        : const <FmStation>[];
    final activeIdx = isStationMode
        ? sortedStations.indexWhere((st) => st.id == activeStationId)
        : -1;
    final activeStation = activeIdx >= 0
        ? sortedStations[activeIdx]
        : (sortedStations.isNotEmpty ? sortedStations.first : null);
    final canStepIncrease = isStationMode &&
        onSelectStation != null &&
        activeIdx >= 0 &&
        activeIdx < sortedStations.length - 1;
    final canStepDecrease =
        isStationMode && onSelectStation != null && activeIdx > 0;

    final nextStation = canStepIncrease ? sortedStations[activeIdx + 1] : null;
    final prevStation = canStepDecrease ? sortedStations[activeIdx - 1] : null;
    String describeStation(FmStation st) =>
        'FM ${st.formattedFrequency} · ${st.shortDisplayName(s)}';

    return Semantics(
      slider: isStationMode || onPickFrequency != null,
      label: s.radioFmFrequencyLabel,
      value: activeStation != null
          ? describeStation(activeStation)
          : 'FM ${frequencyMhz.toStringAsFixed(1)} MHz',
      increasedValue: nextStation != null ? describeStation(nextStation) : null,
      decreasedValue: prevStation != null ? describeStation(prevStation) : null,
      onIncrease: nextStation != null
          ? () {
              HapticFeedback.selectionClick();
              onSelectStation!(nextStation);
            }
          : null,
      onDecrease: prevStation != null
          ? () {
              HapticFeedback.selectionClick();
              onSelectStation!(prevStation);
            }
          : null,
      child: LayoutBuilder(
        builder: (_, c) {
          final w = c.maxWidth.isFinite ? c.maxWidth : 260.0;
          return GestureDetector(
            behavior: HitTestBehavior.opaque,
            onTapDown: (d) => _handleInput(d.localPosition, w),
            onHorizontalDragStart: (d) => _handleInput(d.localPosition, w),
            onHorizontalDragUpdate: (d) => _handleInput(d.localPosition, w),
            onLongPressStart:
                onLongPressStation == null || occupiedFrequencies != null
                ? null
                : (d) {
                    final hit = _nearest(d.localPosition, w);
                    if (hit != null &&
                        (hit.frequencyMhz - _freqAt(d.localPosition.dx, w))
                                .abs() <=
                            1.2) {
                      HapticFeedback.mediumImpact();
                      onLongPressStation!(hit);
                    }
                  },
            child: SizedBox(
              width: w,
              height: height,
              child: RepaintBoundary(
                child: CustomPaint(
                  painter: _FmRulerPainter(
                    palette: palette,
                    cursorNorm: _norm(frequencyMhz),
                    stations: stations,
                    activeStationId: activeStationId,
                    stationReadiness: stationReadiness,
                    occupied: occupiedFrequencies,
                    needleColor: needleColor,
                    fontFamily: DefaultTextStyle.of(context).style.fontFamily,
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

class _FmRulerPainter extends CustomPainter {
  const _FmRulerPainter({
    required this.palette,
    required this.cursorNorm,
    required this.stations,
    required this.activeStationId,
    required this.stationReadiness,
    required this.occupied,
    this.needleColor,
    this.fontFamily,
  });

  final MorandiPalette palette;
  final double cursorNorm;
  final List<FmStation> stations;
  final String? activeStationId;
  final Map<String, FmStationReadiness>? stationReadiness;
  final List<double>? occupied;
  final Color? needleColor;
  final String? fontFamily;

  @override
  void paint(Canvas canvas, Size size) {
    const left = 8.0;
    final usable = size.width - left * 2;
    if (usable <= 0) return;
    const cy = 16.0;
    final ink = palette.ink;
    final accent = needleColor ?? palette.accent;
    canvas.drawLine(
      Offset(left, cy),
      Offset(left + usable, cy),
      Paint()
        ..color = ink.withValues(alpha: palette.isLight ? 0.24 : 0.16)
        ..strokeWidth = 0.8,
    );
    final tick = Paint()..strokeCap = StrokeCap.round;
    for (var i = 0; i <= 40; i++) {
      final x = left + usable * (i / 40.0);
      final major = i % 8 == 0;
      final mid = !major && i % 4 == 0;
      final hh = major ? 7.0 : (mid ? 4.5 : 2.6);
      tick
        ..color = ink.withValues(
          alpha: major ? 0.44 : (mid ? 0.26 : 0.16),
        )
        ..strokeWidth = major ? 1.0 : 0.8;
      canvas.drawLine(Offset(x, cy - hh), Offset(x, cy + hh), tick);
    }
    if (occupied != null) {
      for (final f in occupied!) {
        canvas.drawCircle(
          Offset(left + usable * BraunFmRuler._norm(f), cy),
          2.8,
          Paint()..color = ink.withValues(alpha: 0.34),
        );
      }
      _drawRulerNeedle(canvas, left + usable * cursorNorm, 4, 28, accent);
    } else {
      final activeHasReadiness =
          activeStationId != null && stationReadiness?[activeStationId] != null;
      final needleX = left + usable * cursorNorm;
      _drawRulerNeedle(
        canvas,
        needleX,
        activeHasReadiness ? 9.5 : 4,
        28,
        accent,
      );

      // Shared marker layout guarantees >= 14.0dp separation and exact 2D
      // hit-test parity with GestureDetector.
      final layout = BraunFmRuler.computeMarkerLayout(
        stations: stations,
        width: size.width,
        activeStationId: activeStationId,
        stationReadiness: stationReadiness,
      );

      for (final item in layout) {
        final st = item.station;
        final rawX = item.center.dx;
        final markerY = item.center.dy;
        final active = st.id == activeStationId;
        final readiness = stationReadiness?[st.id];
        final dotColor = active
            ? accent
            : ink.withValues(alpha: st.isBuiltIn ? 0.56 : 0.84);
        final r = active ? 3.2 : 2.5;

        if (!st.isBuiltIn && !(active && readiness != null)) {
          canvas.drawCircle(
            Offset(rawX, markerY),
            readiness != null ? 5.6 : 4.8,
            Paint()
              ..style = PaintingStyle.stroke
              ..strokeWidth = 1.1
              ..color = active ? accent : ink.withValues(alpha: 0.72),
          );
        }

        switch (readiness) {
          case null:
            canvas.drawCircle(
              Offset(rawX, markerY),
              active ? 2.8 : 2.0,
              Paint()..color = dotColor,
            );
          case FmStationReadiness.ready:
            canvas.drawCircle(
              Offset(rawX, markerY),
              r,
              Paint()..color = dotColor,
            );
          case FmStationReadiness.cold:
            canvas.drawCircle(
              Offset(rawX, markerY),
              r,
              Paint()..color = palette.sheetBackground,
            );
            canvas.drawCircle(
              Offset(rawX, markerY),
              r,
              Paint()
                ..style = PaintingStyle.stroke
                ..strokeWidth = 1.2
                ..color = dotColor,
            );
          case FmStationReadiness.loading:
            canvas.drawCircle(
              Offset(rawX, markerY),
              r,
              Paint()..color = palette.sheetBackground,
            );
            canvas.drawArc(
              Rect.fromCircle(center: Offset(rawX, markerY), radius: r),
              math.pi / 2,
              math.pi,
              true,
              Paint()..color = dotColor,
            );
            canvas.drawCircle(
              Offset(rawX, markerY),
              r,
              Paint()
                ..style = PaintingStyle.stroke
                ..strokeWidth = 1.2
                ..color = dotColor,
            );
        }
      }
    }
    _drawAxisLabels(
      canvas,
      size,
      left,
      usable,
      const [88, 92, 96, 100, 104, 108],
      (v) => BraunFmRuler._norm(v.toDouble()),
      32,
      palette.iconMuted,
      fontFamily,
    );
  }

  @override
  bool shouldRepaint(_FmRulerPainter old) =>
      old.palette != palette ||
      old.cursorNorm != cursorNorm ||
      old.activeStationId != activeStationId ||
      !mapEquals(old.stationReadiness, stationReadiness) ||
      old.stations != stations ||
      old.occupied != occupied ||
      old.needleColor != needleColor ||
      old.fontFamily != fontFamily;
}

/// Borderless translucent glass band centered behind vertical drum wheels.
///
/// Pure static vertical gradient with zero `Border` and zero `BackdropFilter`
/// so idle frames stay strictly at `0 fps`.
class _WheelGlassBand extends StatelessWidget {
  const _WheelGlassBand({required this.palette, required this.height});

  final MorandiPalette palette;
  final double height;

  @override
  Widget build(BuildContext context) {
    final topColor = palette.isLight
        ? Colors.white.withValues(alpha: 0.72)
        : Colors.white.withValues(alpha: 0.095);
    final bottomColor = palette.isLight
        ? Colors.white.withValues(alpha: 0.58)
        : Colors.white.withValues(alpha: 0.065);
    return IgnorePointer(
      child: Container(
        height: height,
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(11),
          gradient: LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [topColor, bottomColor],
          ),
        ),
      ),
    );
  }
}

/// Borderless Apple-style vertical station drum wheel using native
/// [ListWheelScrollView.useDelegate] with zero `BackdropFilter` and zero custom
/// `Ticker`/`AnimationController` (`0 fps` at rest).
class BraunStationWheel extends StatefulWidget {
  const BraunStationWheel({
    super.key,
    required this.palette,
    required this.stations,
    required this.activeStationId,
    this.stationReadiness,
    this.onSelectStation,
    this.onTapActiveStation,
  });

  static const double wheelHeight = 120.0;
  static const double itemExtent = 40.0;

  final MorandiPalette palette;
  final List<FmStation> stations;
  final String activeStationId;
  final Map<String, FmStationReadiness>? stationReadiness;
  final ValueChanged<FmStation>? onSelectStation;
  final VoidCallback? onTapActiveStation;

  @override
  State<BraunStationWheel> createState() => _BraunStationWheelState();
}

class _BraunStationWheelState extends State<BraunStationWheel> {
  late List<FmStation> _sortedStations;
  late FixedExtentScrollController _controller;
  late String _lastReportedStationId;
  bool _syncingFromWidget = false;
  int _syncGeneration = 0;

  List<FmStation> _sortStations(List<FmStation> list) =>
      List<FmStation>.of(list)
        ..sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz));

  bool _orderChanged(List<FmStation> a, List<FmStation> b) {
    if (a.length != b.length) return true;
    for (var i = 0; i < a.length; i++) {
      if (a[i].id != b[i].id || a[i].frequencyMhz != b[i].frequencyMhz) {
        return true;
      }
    }
    return false;
  }

  int _indexForId(String id) {
    if (_sortedStations.isEmpty) return 0;
    final idx = _sortedStations.indexWhere((st) => st.id == id);
    return idx >= 0 ? idx : 0;
  }

  void _jumpToIndexSafely(int targetIdx) {
    if (!mounted || !_controller.hasClients || _sortedStations.isEmpty) return;
    final clamped = targetIdx.clamp(0, _sortedStations.length - 1);
    if (_controller.selectedItem == clamped) return;
    _syncingFromWidget = true;
    try {
      _controller.jumpToItem(clamped);
    } finally {
      _syncingFromWidget = false;
    }
  }

  @override
  void initState() {
    super.initState();
    _sortedStations = _sortStations(widget.stations);
    _lastReportedStationId = widget.activeStationId;
    _controller = FixedExtentScrollController(
      initialItem: _indexForId(widget.activeStationId),
    );
  }

  @override
  void didUpdateWidget(BraunStationWheel oldWidget) {
    super.didUpdateWidget(oldWidget);
    final nextSorted = _sortStations(widget.stations);
    final orderChanged = _orderChanged(_sortedStations, nextSorted);
    _sortedStations = nextSorted;
    final idChanged = oldWidget.activeStationId != widget.activeStationId;
    if (idChanged) {
      _lastReportedStationId = widget.activeStationId;
    }
    if ((orderChanged || idChanged) && _sortedStations.isNotEmpty) {
      final gen = ++_syncGeneration;
      if (orderChanged) {
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (!mounted || gen != _syncGeneration || _sortedStations.isEmpty) {
            return;
          }
          _jumpToIndexSafely(_indexForId(widget.activeStationId));
        });
      } else {
        _jumpToIndexSafely(_indexForId(widget.activeStationId));
      }
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _handleSelectedItemChanged(int index) {
    if (_syncingFromWidget) return;
    if (index < 0 || index >= _sortedStations.length) return;
    final st = _sortedStations[index];
    if (st.id == _lastReportedStationId) return;
    _lastReportedStationId = st.id;
    HapticFeedback.selectionClick();
    widget.onSelectStation?.call(st);
  }

  void _stepToIndex(int index) {
    if (index < 0 || index >= _sortedStations.length) return;
    final st = _sortedStations[index];
    if (st.id == _lastReportedStationId) return;
    _lastReportedStationId = st.id;
    HapticFeedback.selectionClick();
    widget.onSelectStation?.call(st);
    _jumpToIndexSafely(index);
  }

  String _describeStation(AppStrings s, FmStation st) =>
      'FM ${st.formattedFrequency} ${st.shortDisplayName(s)}';

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    if (_sortedStations.isEmpty) {
      return const SizedBox(height: BraunStationWheel.wheelHeight);
    }
    final activeIdx = _indexForId(widget.activeStationId);
    final activeStation = _sortedStations[activeIdx];
    final nextStation = activeIdx < _sortedStations.length - 1
        ? _sortedStations[activeIdx + 1]
        : null;
    final prevStation = activeIdx > 0 ? _sortedStations[activeIdx - 1] : null;

    return Semantics(
      slider: widget.onSelectStation != null,
      label: s.radioFmFrequencyLabel,
      value: _describeStation(s, activeStation),
      increasedValue: nextStation != null
          ? _describeStation(s, nextStation)
          : null,
      decreasedValue: prevStation != null
          ? _describeStation(s, prevStation)
          : null,
      onIncrease: nextStation != null && widget.onSelectStation != null
          ? () => _stepToIndex(activeIdx + 1)
          : null,
      onDecrease: prevStation != null && widget.onSelectStation != null
          ? () => _stepToIndex(activeIdx - 1)
          : null,
      child: SizedBox(
        height: BraunStationWheel.wheelHeight,
        child: Stack(
          alignment: Alignment.center,
          children: [
            _WheelGlassBand(
              palette: pal,
              height: BraunStationWheel.itemExtent,
            ),
            ListWheelScrollView.useDelegate(
              controller: _controller,
              itemExtent: BraunStationWheel.itemExtent,
              diameterRatio: 1.8,
              perspective: 0.0025,
              overAndUnderCenterOpacity: pal.isLight ? 0.72 : 0.62,
              physics: const FixedExtentScrollPhysics(),
              onSelectedItemChanged: _handleSelectedItemChanged,
              childDelegate: ListWheelChildBuilderDelegate(
                childCount: _sortedStations.length,
                builder: (context, index) {
                  if (index < 0 || index >= _sortedStations.length) return null;
                  final st = _sortedStations[index];
                  final isActive = index == activeIdx;
                  final targetPal = st.palette;
                  final swatchColor = targetPal.isLight && !pal.isLight
                      ? targetPal.surfaceTop
                      : targetPal.accent;

                  final row = Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 10),
                    child: Row(
                      children: [
                        Container(
                          key: isActive
                              ? const Key('radio_station_preview_swatch')
                              : null,
                          width: 9,
                          height: 9,
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            color: swatchColor,
                          ),
                        ),
                        const SizedBox(width: 7),
                        Expanded(
                          child: Text(
                            st.shortDisplayName(s),
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: pal.ink,
                              fontSize: isActive ? 15.0 : 12.5,
                              fontWeight: isActive
                                  ? FontWeight.w600
                                  : FontWeight.w400,
                            ),
                          ),
                        ),
                        const SizedBox(width: 6),
                        Text(
                          st.formattedFrequency,
                          style: TextStyle(
                            color: pal.ink,
                            fontSize: isActive ? 12.5 : 11.5,
                            fontWeight: isActive
                                ? FontWeight.w500
                                : FontWeight.w400,
                            fontFeatures: kTabularNums,
                          ),
                        ),
                        if (isActive) ...[
                          const SizedBox(width: 2),
                          Text(
                            '›',
                            style: TextStyle(
                              color: pal.iconMuted.withValues(alpha: 0.78),
                              fontSize: 15,
                              height: 1.0,
                            ),
                          ),
                        ],
                      ],
                    ),
                  );

                  return GestureDetector(
                    key: isActive
                        ? const Key('radio_band_directory_btn')
                        : null,
                    behavior: HitTestBehavior.opaque,
                    onTap: () {
                      if (isActive) {
                        widget.onTapActiveStation?.call();
                      } else if (_controller.hasClients) {
                        _controller.animateToItem(
                          index,
                          duration: const Duration(milliseconds: 220),
                          curve: Curves.easeOutCubic,
                        );
                      }
                    },
                    child: SizedBox(
                      height: BraunStationWheel.itemExtent,
                      child: Center(child: row),
                    ),
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// Borderless vertical numeric BPM drum wheel (`60 — 160 BPM`) using native
/// [ListWheelScrollView.useDelegate] with zero `BackdropFilter` and zero custom
/// `Ticker`/`AnimationController` (`0 fps` at rest).
class BraunBpmRuler extends StatefulWidget {
  const BraunBpmRuler({
    super.key,
    required this.palette,
    required this.bpm,
    required this.onChanged,
    this.isCustomized = false,
  });

  static const int minBpm = 60;
  static const int maxBpm = 160;
  static const double wheelHeight = 120.0;
  static const double itemExtent = 40.0;

  final MorandiPalette palette;
  final int bpm;
  final ValueChanged<int> onChanged;
  final bool isCustomized;

  @override
  State<BraunBpmRuler> createState() => _BraunBpmRulerState();
}

class _BraunBpmRulerState extends State<BraunBpmRuler> {
  static const int _itemCount = BraunBpmRuler.maxBpm - BraunBpmRuler.minBpm + 1;

  late FixedExtentScrollController _controller;
  late int _lastReportedBpm;
  bool _syncingFromWidget = false;

  int _clampBpm(int bpm) =>
      bpm.clamp(BraunBpmRuler.minBpm, BraunBpmRuler.maxBpm);

  int _indexForBpm(int bpm) => _clampBpm(bpm) - BraunBpmRuler.minBpm;

  void _jumpToIndexSafely(int targetIdx) {
    if (!mounted || !_controller.hasClients) return;
    final clamped = targetIdx.clamp(0, _itemCount - 1);
    if (_controller.selectedItem == clamped) return;
    _syncingFromWidget = true;
    try {
      _controller.jumpToItem(clamped);
    } finally {
      _syncingFromWidget = false;
    }
  }

  @override
  void initState() {
    super.initState();
    _lastReportedBpm = _clampBpm(widget.bpm);
    _controller = FixedExtentScrollController(
      initialItem: _indexForBpm(_lastReportedBpm),
    );
  }

  @override
  void didUpdateWidget(BraunBpmRuler oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.bpm != widget.bpm) {
      _lastReportedBpm = _clampBpm(widget.bpm);
      _jumpToIndexSafely(_indexForBpm(_lastReportedBpm));
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _handleSelectedItemChanged(int index) {
    if (_syncingFromWidget) return;
    final next = _clampBpm(BraunBpmRuler.minBpm + index);
    if (next == _lastReportedBpm) return;
    _lastReportedBpm = next;
    HapticFeedback.selectionClick();
    widget.onChanged(next);
  }

  void _stepTo(int target) {
    final clamped = _clampBpm(target);
    if (clamped == _lastReportedBpm) return;
    _lastReportedBpm = clamped;
    HapticFeedback.selectionClick();
    widget.onChanged(clamped);
    _jumpToIndexSafely(_indexForBpm(clamped));
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final bpm = widget.bpm.clamp(BraunBpmRuler.minBpm, BraunBpmRuler.maxBpm);
    final activeIdx = _indexForBpm(bpm);
    final canInc = bpm < BraunBpmRuler.maxBpm;
    final canDec = bpm > BraunBpmRuler.minBpm;

    return Semantics(
      slider: true,
      label: s.radioTuneBpmLabel,
      value: '$bpm BPM',
      increasedValue: canInc ? '${bpm + 1} BPM' : null,
      decreasedValue: canDec ? '${bpm - 1} BPM' : null,
      onIncrease: canInc ? () => _stepTo(bpm + 1) : null,
      onDecrease: canDec ? () => _stepTo(bpm - 1) : null,
      child: SizedBox(
        height: BraunBpmRuler.wheelHeight,
        child: Stack(
          alignment: Alignment.center,
          children: [
            _WheelGlassBand(
              palette: pal,
              height: BraunBpmRuler.itemExtent,
            ),
            ListWheelScrollView.useDelegate(
              controller: _controller,
              itemExtent: BraunBpmRuler.itemExtent,
              diameterRatio: 1.8,
              perspective: 0.0025,
              overAndUnderCenterOpacity: pal.isLight ? 0.72 : 0.62,
              physics: const FixedExtentScrollPhysics(),
              onSelectedItemChanged: _handleSelectedItemChanged,
              childDelegate: ListWheelChildBuilderDelegate(
                childCount: _itemCount,
                builder: (context, index) {
                  if (index < 0 || index >= _itemCount) return null;
                  final value = BraunBpmRuler.minBpm + index;
                  final isActive = index == activeIdx;
                  final label = isActive
                      ? Padding(
                          padding: const EdgeInsets.symmetric(horizontal: 6),
                          child: FittedBox(
                            fit: BoxFit.scaleDown,
                            child: Text.rich(
                              TextSpan(
                                children: [
                                  TextSpan(
                                    text: '$value',
                                    style: TextStyle(
                                      color: pal.ink,
                                      fontSize: 17.0,
                                      fontWeight: FontWeight.w700,
                                      fontFeatures: kTabularNums,
                                    ),
                                  ),
                                  TextSpan(
                                    text: ' BPM',
                                    style: TextStyle(
                                      color: widget.isCustomized
                                          ? pal.accent
                                          : pal.iconMuted,
                                      fontSize: 9.5,
                                      fontWeight: FontWeight.w600,
                                      letterSpacing: 0.3,
                                    ),
                                  ),
                                ],
                              ),
                              maxLines: 1,
                            ),
                          ),
                        )
                      : Text(
                          '$value',
                          style: TextStyle(
                            color: pal.ink,
                            fontSize: 13.0,
                            fontWeight: FontWeight.w400,
                            fontFeatures: kTabularNums,
                          ),
                        );

                  return GestureDetector(
                    behavior: HitTestBehavior.opaque,
                    onTap: () {
                      if (!isActive && _controller.hasClients) {
                        _controller.animateToItem(
                          index,
                          duration: const Duration(milliseconds: 180),
                          curve: Curves.easeOutCubic,
                        );
                      }
                    },
                    child: SizedBox(
                      height: BraunBpmRuler.itemExtent,
                      child: Center(child: label),
                    ),
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// 8-dot OKLCH chassis palette selector adapted to [MorandiPalette] polarity.
class BraunPaletteDots extends StatelessWidget {
  const BraunPaletteDots({
    super.key,
    required this.palette,
    required this.selectedIndex,
    required this.onSelect,
  });

  final MorandiPalette palette;
  final int selectedIndex;
  final ValueChanged<int> onSelect;

  @override
  Widget build(BuildContext context) {
    final palettes = MorandiPalette.allPalettes;
    const columns = 4;
    final rowCount = (palettes.length + columns - 1) ~/ columns;
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        for (var row = 0; row < rowCount; row++) ...[
          if (row > 0) const SizedBox(height: 4),
          Row(
            children: [
              for (var col = 0; col < columns; col++)
                Expanded(
                  child: () {
                    final i = row * columns + col;
                    if (i >= palettes.length) {
                      return const SizedBox(height: 44);
                    }
                    final selected = i == selectedIndex;
                    return Center(
                      child: InkWell(
                        key: Key('station_palette_dot_$i'),
                        onTap: () {
                          HapticFeedback.selectionClick();
                          onSelect(i);
                        },
                        borderRadius: BorderRadius.circular(999),
                        child: SizedBox(
                          width: 44,
                          height: 44,
                          child: Center(
                            child: Container(
                              width: 30,
                              height: 30,
                              decoration: BoxDecoration(
                                shape: BoxShape.circle,
                                color: palettes[i].surfaceTop,
                                border: Border.all(
                                  color: selected
                                      ? palette.ink
                                      : palette.hairline,
                                  width: selected ? 1.8 : 0.8,
                                ),
                              ),
                            ),
                          ),
                        ),
                      ),
                    );
                  }(),
                ),
            ],
          ),
        ],
      ],
    );
  }
}
