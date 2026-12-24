import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/morandi_palettes.dart';
import '../player/music_radio_models.dart';
import 'fm_station_store.dart';

const List<FontFeature> kTabularNums = [FontFeature.tabularFigures()];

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
    this.occupiedFrequencies,
    this.onSelectStation,
    this.onLongPressStation,
    this.onPickFrequency,
    this.height = 46,
  });

  final MorandiPalette palette;
  final double frequencyMhz;
  final List<FmStation> stations;
  final String? activeStationId;
  final List<double>? occupiedFrequencies;
  final ValueChanged<FmStation>? onSelectStation;
  final ValueChanged<FmStation>? onLongPressStation;
  final ValueChanged<double>? onPickFrequency;
  final double height;

  static double _norm(double f) =>
      ((f - FmStationStore.minFrequencyMhz) /
              (FmStationStore.maxFrequencyMhz - FmStationStore.minFrequencyMhz))
          .clamp(0.0, 1.0);

  double _freqAt(double dx, double w) =>
      FmStationStore.minFrequencyMhz +
      ((dx - 8.0) / (w - 16.0).clamp(1.0, double.infinity)).clamp(0.0, 1.0) *
          (FmStationStore.maxFrequencyMhz - FmStationStore.minFrequencyMhz);

  FmStation? _nearest(double dx, double w) {
    if (stations.isEmpty) return null;
    final target = _freqAt(dx, w);
    var best = stations.first;
    var bestD = (best.frequencyMhz - target).abs();
    for (final st in stations.skip(1)) {
      final d = (st.frequencyMhz - target).abs();
      if (d < bestD) {
        best = st;
        bestD = d;
      }
    }
    return best;
  }

  void _handleInput(double dx, double w) {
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
    final hit = _nearest(dx, w);
    if (hit != null && hit.id != activeStationId && onSelectStation != null) {
      HapticFeedback.selectionClick();
      onSelectStation!(hit);
    }
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (_, c) {
        final w = c.maxWidth.isFinite ? c.maxWidth : 260.0;
        return GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTapDown: (d) => _handleInput(d.localPosition.dx, w),
          onHorizontalDragStart: (d) => _handleInput(d.localPosition.dx, w),
          onHorizontalDragUpdate: (d) => _handleInput(d.localPosition.dx, w),
          onLongPressStart:
              onLongPressStation == null || occupiedFrequencies != null
              ? null
              : (d) {
                  final hit = _nearest(d.localPosition.dx, w);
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
                  occupied: occupiedFrequencies,
                  fontFamily: DefaultTextStyle.of(context).style.fontFamily,
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}

class _FmRulerPainter extends CustomPainter {
  const _FmRulerPainter({
    required this.palette,
    required this.cursorNorm,
    required this.stations,
    required this.activeStationId,
    required this.occupied,
    this.fontFamily,
  });

  final MorandiPalette palette;
  final double cursorNorm;
  final List<FmStation> stations;
  final String? activeStationId;
  final List<double>? occupied;
  final String? fontFamily;

  @override
  void paint(Canvas canvas, Size size) {
    const left = 8.0;
    final usable = size.width - left * 2;
    if (usable <= 0) return;
    const cy = 16.0;
    final ink = palette.ink;
    final accent = palette.accent;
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
    } else {
      for (final st in stations) {
        final x = left + usable * BraunFmRuler._norm(st.frequencyMhz);
        final active = st.id == activeStationId;
        if (!st.isBuiltIn) {
          canvas.drawCircle(
            Offset(x, cy),
            4.8,
            Paint()
              ..style = PaintingStyle.stroke
              ..strokeWidth = 1.1
              ..color = active ? accent : ink.withValues(alpha: 0.72),
          );
        }
        canvas.drawCircle(
          Offset(x, cy),
          active ? 2.8 : 2.0,
          Paint()
            ..color = active
                ? accent
                : ink.withValues(alpha: st.isBuiltIn ? 0.46 : 0.82),
        );
      }
    }
    _drawRulerNeedle(canvas, left + usable * cursorNorm, 4, 28, accent);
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
      old.stations != stations ||
      old.occupied != occupied ||
      old.fontFamily != fontFamily;
}

/// Linear etched tempo ruler (`60 — 160 BPM`).
/// Adapts seamlessly to dark and light [MorandiPalette] shells.
class BraunBpmRuler extends StatelessWidget {
  const BraunBpmRuler({
    super.key,
    required this.palette,
    required this.bpm,
    required this.onChanged,
  });

  static const int minBpm = 60;
  static const int maxBpm = 160;

  final MorandiPalette palette;
  final int bpm;
  final ValueChanged<int> onChanged;

  void _update(double dx, double w) {
    final next =
        (minBpm +
                ((dx - 8.0) / (w - 16.0).clamp(1.0, double.infinity)).clamp(
                      0.0,
                      1.0,
                    ) *
                    (maxBpm - minBpm))
            .round()
            .clamp(minBpm, maxBpm);
    if (next != bpm) {
      if ((next - bpm).abs() >= 2 || next % 5 == 0) {
        HapticFeedback.selectionClick();
      }
      onChanged(next);
    }
  }

  @override
  Widget build(BuildContext context) {
    final norm = (bpm.clamp(minBpm, maxBpm) - minBpm) / (maxBpm - minBpm);
    return LayoutBuilder(
      builder: (_, c) {
        final w = c.maxWidth.isFinite ? c.maxWidth : 280.0;
        return GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTapDown: (d) => _update(d.localPosition.dx, w),
          onHorizontalDragUpdate: (d) => _update(d.localPosition.dx, w),
          child: SizedBox(
            width: w,
            height: 44,
            child: RepaintBoundary(
              child: CustomPaint(
                painter: _BpmRulerPainter(
                  palette: palette,
                  norm: norm,
                  fontFamily: DefaultTextStyle.of(context).style.fontFamily,
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}

class _BpmRulerPainter extends CustomPainter {
  const _BpmRulerPainter({
    required this.palette,
    required this.norm,
    this.fontFamily,
  });
  final MorandiPalette palette;
  final double norm;
  final String? fontFamily;

  @override
  void paint(Canvas canvas, Size size) {
    const left = 8.0;
    final usable = size.width - left * 2;
    if (usable <= 0) return;
    final ink = palette.ink;
    final rail = Paint()
      ..color = ink.withValues(alpha: palette.isLight ? 0.22 : 0.14)
      ..strokeWidth = 0.8;
    canvas.drawLine(Offset(left, 6), Offset(left + usable, 6), rail);
    canvas.drawLine(Offset(left, 24), Offset(left + usable, 24), rail);
    final tick = Paint()..strokeCap = StrokeCap.round;
    for (var i = 0; i <= 20; i++) {
      final x = left + usable * (i / 20.0);
      final major = i % 4 == 0;
      final hh = major ? 8.2 : 4.2;
      tick
        ..color = ink.withValues(alpha: major ? 0.40 : 0.20)
        ..strokeWidth = major ? 1.0 : 0.8;
      canvas.drawLine(Offset(x, 15 - hh), Offset(x, 15 + hh), tick);
    }
    _drawRulerNeedle(canvas, left + usable * norm, 4, 26, palette.accent);
    _drawAxisLabels(
      canvas,
      size,
      left,
      usable,
      const [60, 80, 100, 120, 140, 160],
      (v) =>
          (v - BraunBpmRuler.minBpm) /
          (BraunBpmRuler.maxBpm - BraunBpmRuler.minBpm),
      29,
      palette.iconMuted,
      fontFamily,
    );
  }

  @override
  bool shouldRepaint(_BpmRulerPainter old) =>
      old.palette != palette ||
      old.norm != norm ||
      old.fontFamily != fontFamily;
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
