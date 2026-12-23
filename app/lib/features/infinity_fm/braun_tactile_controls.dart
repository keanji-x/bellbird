import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/morandi_palettes.dart';
import '../../core/design/sheet_container.dart';
import 'fm_station_store.dart';
import 'music_radio_models.dart';

/// Braun RT 20-inspired linear etched FM tuning ruler (`88.0 — 108.0 MHz`).
///
/// Supports two cohesive modes:
/// 1. Station-snapping mode (`stations` non-empty): official stations render as
///    subtle dots, custom stations render as double-ring `◉`, dragging snaps to
///    the nearest station with tactile micro-haptics.
/// 2. Free-frequency picker mode (`occupiedFrequencies` provided): renders
///    occupied slots as muted dots and snaps the needle strictly to the closest
///    unoccupied `0.2 MHz` frequency.
class BraunFmRuler extends StatelessWidget {
  const BraunFmRuler({
    super.key,
    required this.accent,
    required this.frequencyMhz,
    this.stations = const [],
    this.activeStationId,
    this.occupiedFrequencies,
    this.onSelectStation,
    this.onLongPressStation,
    this.onPickFrequency,
    this.height = 48,
  });

  final Color accent;
  final double frequencyMhz;
  final List<FmStation> stations;
  final String? activeStationId;
  final List<double>? occupiedFrequencies;
  final ValueChanged<FmStation>? onSelectStation;
  final ValueChanged<FmStation>? onLongPressStation;
  final ValueChanged<double>? onPickFrequency;
  final double height;

  bool get _isFreeFreqMode => occupiedFrequencies != null;

  static double _normForFreq(double freq) =>
      ((freq - FmStationStore.minFrequencyMhz) /
              (FmStationStore.maxFrequencyMhz - FmStationStore.minFrequencyMhz))
          .clamp(0.0, 1.0);

  double _freqAtLocalX(double localX, double width) {
    final usable = (width - 16.0).clamp(1.0, double.infinity);
    final t = ((localX - 8.0) / usable).clamp(0.0, 1.0);
    return FmStationStore.minFrequencyMhz +
        t * (FmStationStore.maxFrequencyMhz - FmStationStore.minFrequencyMhz);
  }

  void _handleDragOrTap(double localX, double width) {
    final targetFreq = _freqAtLocalX(localX, width);
    if (_isFreeFreqMode) {
      final cb = onPickFrequency;
      if (cb == null) return;
      final snapped = _nearestFree(targetFreq, occupiedFrequencies!);
      if ((snapped - frequencyMhz).abs() >= 0.05) {
        HapticFeedback.selectionClick();
        cb(snapped);
      }
      return;
    }
    if (stations.isEmpty || onSelectStation == null) return;
    FmStation nearest = stations.first;
    double bestDist = (nearest.frequencyMhz - targetFreq).abs();
    for (final st in stations.skip(1)) {
      final d = (st.frequencyMhz - targetFreq).abs();
      if (d < bestDist) {
        bestDist = d;
        nearest = st;
      }
    }
    if (nearest.id != activeStationId) {
      HapticFeedback.selectionClick();
      onSelectStation!(nearest);
    }
  }

  void _handleLongPress(double localX, double width) {
    if (_isFreeFreqMode || stations.isEmpty || onLongPressStation == null) {
      return;
    }
    final targetFreq = _freqAtLocalX(localX, width);
    FmStation nearest = stations.first;
    double bestDist = (nearest.frequencyMhz - targetFreq).abs();
    for (final st in stations.skip(1)) {
      final d = (st.frequencyMhz - targetFreq).abs();
      if (d < bestDist) {
        bestDist = d;
        nearest = st;
      }
    }
    if (bestDist <= 1.2) {
      HapticFeedback.mediumImpact();
      onLongPressStation!(nearest);
    }
  }

  static double _nearestFree(double target, List<double> occupied) {
    final base = FmStationStore.snapFrequency(target);
    bool isTaken(double f) => occupied.any((o) => (o - f).abs() < 0.15);
    if (!isTaken(base)) return base;
    for (int d = 1; d <= 100; d++) {
      final up = FmStationStore.snapFrequency(
        base + d * FmStationStore.frequencyStepMhz,
      );
      if (up <= FmStationStore.maxFrequencyMhz && !isTaken(up)) return up;
      final down = FmStationStore.snapFrequency(
        base - d * FmStationStore.frequencyStepMhz,
      );
      if (down >= FmStationStore.minFrequencyMhz && !isTaken(down)) return down;
    }
    return base;
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final width = constraints.maxWidth.isFinite
            ? constraints.maxWidth
            : 260.0;
        return GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTapDown: (d) => _handleDragOrTap(d.localPosition.dx, width),
          onHorizontalDragStart: (d) =>
              _handleDragOrTap(d.localPosition.dx, width),
          onHorizontalDragUpdate: (d) =>
              _handleDragOrTap(d.localPosition.dx, width),
          onLongPressStart: (d) => _handleLongPress(d.localPosition.dx, width),
          child: ConstrainedBox(
            constraints: BoxConstraints(minHeight: height),
            child: SizedBox(
              width: width,
              height: height,
              child: CustomPaint(
                painter: _FmRulerPainter(
                  accent: accent,
                  cursorNorm: _normForFreq(frequencyMhz),
                  stations: stations,
                  activeStationId: activeStationId,
                  occupiedFrequencies: occupiedFrequencies,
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
    required this.accent,
    required this.cursorNorm,
    required this.stations,
    required this.activeStationId,
    required this.occupiedFrequencies,
  });

  final Color accent;
  final double cursorNorm;
  final List<FmStation> stations;
  final String? activeStationId;
  final List<double>? occupiedFrequencies;

  static const _majorLabels = [88, 92, 96, 100, 104, 108];

  @override
  void paint(Canvas canvas, Size size) {
    const left = 8.0;
    final usable = size.width - left * 2;
    if (usable <= 0) return;

    const centerY = 17.0;
    final tickPaint = Paint()..strokeCap = StrokeCap.round;

    // Hairline horizontal scale spine
    canvas.drawLine(
      Offset(left, centerY),
      Offset(left + usable, centerY),
      Paint()
        ..color = sheetInk.withValues(alpha: 0.16)
        ..strokeWidth = 0.8,
    );

    // 40 etched ticks (0.5 MHz visual cadence)
    for (int i = 0; i <= 40; i++) {
      final t = i / 40.0;
      final x = left + usable * t;
      final isMajor = i % 8 == 0;
      final isMid = !isMajor && i % 4 == 0;
      final halfH = isMajor ? 7.5 : (isMid ? 4.8 : 2.8);
      tickPaint
        ..color = sheetInk.withValues(
          alpha: isMajor ? 0.42 : (isMid ? 0.25 : 0.16),
        )
        ..strokeWidth = isMajor ? 1.0 : 0.8;
      canvas.drawLine(
        Offset(x, centerY - halfH),
        Offset(x, centerY + halfH),
        tickPaint,
      );
    }

    // Station dots or occupied frequency markers
    if (occupiedFrequencies != null) {
      for (final f in occupiedFrequencies!) {
        final x = left + usable * BraunFmRuler._normForFreq(f);
        canvas.drawCircle(
          Offset(x, centerY),
          3.0,
          Paint()..color = sheetInk.withValues(alpha: 0.34),
        );
      }
    } else {
      for (final st in stations) {
        final x = left + usable * BraunFmRuler._normForFreq(st.frequencyMhz);
        final isActive = st.id == activeStationId;
        if (st.isBuiltIn) {
          canvas.drawCircle(
            Offset(x, centerY),
            isActive ? 3.2 : 2.1,
            Paint()
              ..color = isActive
                  ? accent
                  : sheetInk.withValues(alpha: 0.45),
          );
        } else {
          // Double-ring `◉` for custom stations
          canvas.drawCircle(
            Offset(x, centerY),
            5.0,
            Paint()
              ..style = PaintingStyle.stroke
              ..strokeWidth = 1.1
              ..color = isActive ? accent : sheetInk.withValues(alpha: 0.70),
          );
          canvas.drawCircle(
            Offset(x, centerY),
            2.1,
            Paint()
              ..color = isActive ? accent : sheetInk.withValues(alpha: 0.82),
          );
        }
      }
    }

    // Glowing accent tuning cursor needle
    final needleX = left + usable * cursorNorm;
    canvas.drawLine(
      Offset(needleX, 4),
      Offset(needleX, 29),
      Paint()
        ..color = accent.withValues(alpha: 0.24)
        ..strokeWidth = 4.0
        ..strokeCap = StrokeCap.round,
    );
    canvas.drawLine(
      Offset(needleX, 4),
      Offset(needleX, 29),
      Paint()
        ..color = accent
        ..strokeWidth = 1.6
        ..strokeCap = StrokeCap.round,
    );

    // Major frequency numerals
    for (final freq in _majorLabels) {
      final t = BraunFmRuler._normForFreq(freq.toDouble());
      final x = left + usable * t;
      final tp = TextPainter(
        text: TextSpan(
          text: '$freq',
          style: TextStyle(
            color: sheetMuted.withValues(alpha: 0.76),
            fontSize: 10.0,
            fontFeatures: const [FontFeature.tabularFigures()],
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      final dx = (x - tp.width / 2).clamp(0.0, size.width - tp.width);
      tp.paint(canvas, Offset(dx, 33.0));
    }
  }

  @override
  bool shouldRepaint(_FmRulerPainter old) =>
      old.accent != accent ||
      old.cursorNorm != cursorNorm ||
      old.activeStationId != activeStationId ||
      old.stations != stations ||
      old.occupiedFrequencies != occupiedFrequencies;
}

/// Braun linear etched tempo ruler (`60 — 160 BPM`).
class BraunBpmRuler extends StatelessWidget {
  const BraunBpmRuler({
    super.key,
    required this.accent,
    required this.bpm,
    required this.onChanged,
  });

  static const int minBpm = 60;
  static const int maxBpm = 160;

  final Color accent;
  final int bpm;
  final ValueChanged<int> onChanged;

  void _updateFromX(double localX, double width) {
    final usable = (width - 16.0).clamp(1.0, double.infinity);
    final t = ((localX - 8.0) / usable).clamp(0.0, 1.0);
    final next = (minBpm + t * (maxBpm - minBpm)).round().clamp(minBpm, maxBpm);
    if (next != bpm) {
      if ((next - bpm).abs() >= 2 || next % 5 == 0) {
        HapticFeedback.selectionClick();
      }
      onChanged(next);
    }
  }

  @override
  Widget build(BuildContext context) {
    final clamped = bpm.clamp(minBpm, maxBpm);
    final norm = (clamped - minBpm) / (maxBpm - minBpm);
    return LayoutBuilder(
      builder: (context, constraints) {
        final width = constraints.maxWidth.isFinite
            ? constraints.maxWidth
            : 280.0;
        return GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTapDown: (d) => _updateFromX(d.localPosition.dx, width),
          onHorizontalDragUpdate: (d) => _updateFromX(d.localPosition.dx, width),
          child: SizedBox(
            width: width,
            height: 46,
            child: CustomPaint(
              painter: _BpmRulerPainter(accent: accent, norm: norm),
            ),
          ),
        );
      },
    );
  }
}

class _BpmRulerPainter extends CustomPainter {
  const _BpmRulerPainter({required this.accent, required this.norm});

  final Color accent;
  final double norm;

  static const _labels = [60, 80, 100, 120, 140, 160];

  @override
  void paint(Canvas canvas, Size size) {
    const left = 8.0;
    final usable = size.width - left * 2;
    if (usable <= 0) return;

    const top = 7.0;
    const bottom = 25.0;
    const midY = (top + bottom) / 2;

    canvas.drawLine(
      Offset(left, top),
      Offset(left + usable, top),
      Paint()
        ..color = sheetInk.withValues(alpha: 0.14)
        ..strokeWidth = 0.8,
    );
    canvas.drawLine(
      Offset(left, bottom),
      Offset(left + usable, bottom),
      Paint()
        ..color = sheetInk.withValues(alpha: 0.14)
        ..strokeWidth = 0.8,
    );

    final tickPaint = Paint()..strokeCap = StrokeCap.round;
    for (int i = 0; i <= 20; i++) {
      final t = i / 20.0;
      final x = left + usable * t;
      final isMajor = i % 4 == 0;
      final halfH = isMajor ? 8.5 : 4.5;
      tickPaint
        ..color = sheetInk.withValues(alpha: isMajor ? 0.36 : 0.18)
        ..strokeWidth = isMajor ? 1.0 : 0.8;
      canvas.drawLine(
        Offset(x, midY - halfH),
        Offset(x, midY + halfH),
        tickPaint,
      );
    }

    final nx = left + usable * norm;
    canvas.drawLine(
      Offset(nx, top - 2),
      Offset(nx, bottom + 2),
      Paint()
        ..color = accent.withValues(alpha: 0.25)
        ..strokeWidth = 4.0
        ..strokeCap = StrokeCap.round,
    );
    canvas.drawLine(
      Offset(nx, top - 2),
      Offset(nx, bottom + 2),
      Paint()
        ..color = accent
        ..strokeWidth = 1.8
        ..strokeCap = StrokeCap.round,
    );

    for (final val in _labels) {
      final t = (val - BraunBpmRuler.minBpm) /
          (BraunBpmRuler.maxBpm - BraunBpmRuler.minBpm);
      final x = left + usable * t;
      final tp = TextPainter(
        text: TextSpan(
          text: '$val',
          style: TextStyle(
            color: sheetMuted.withValues(alpha: 0.76),
            fontSize: 10.0,
            fontFeatures: const [FontFeature.tabularFigures()],
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      final dx = (x - tp.width / 2).clamp(0.0, size.width - tp.width);
      tp.paint(canvas, Offset(dx, 30.0));
    }
  }

  @override
  bool shouldRepaint(_BpmRulerPainter old) =>
      old.accent != accent || old.norm != norm;
}

/// One stop inside [BraunDetentToggle].
class DetentOption<T> {
  const DetentOption({
    required this.value,
    required this.label,
    this.key,
    this.sublabel,
  });

  final T value;
  final String label;
  final Key? key;
  final String? sublabel;
}

/// Mechanical damped 2-stop or 3-stop sliding detent track inspired by Braun
/// tabletop radios (`0.8px` hairline rail, smooth matte accent capsule thumb).
class BraunDetentToggle<T> extends StatelessWidget {
  const BraunDetentToggle({
    super.key,
    required this.options,
    required this.selected,
    required this.accent,
    required this.onChanged,
  }) : assert(options.length >= 2);

  final List<DetentOption<T>> options;
  final T selected;
  final Color accent;
  final ValueChanged<T> onChanged;

  @override
  Widget build(BuildContext context) {
    final activeIndex = options
        .indexWhere((o) => o.value == selected)
        .clamp(0, options.length - 1);
    final alignmentX = options.length == 1
        ? 0.0
        : -1.0 + (activeIndex * 2.0 / (options.length - 1));
    final duration = MediaQuery.disableAnimationsOf(context)
        ? Duration.zero
        : const Duration(milliseconds: 180);

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // Hairline mechanical track + gliding pill thumb
        SizedBox(
          height: 16,
          child: Stack(
            alignment: Alignment.center,
            children: [
              Container(
                height: 6,
                decoration: BoxDecoration(
                  color: sheetInk.withValues(alpha: 0.08),
                  borderRadius: BorderRadius.circular(999),
                  border: Border.all(
                    color: sheetInk.withValues(alpha: 0.16),
                    width: 0.8,
                  ),
                ),
              ),
              AnimatedAlign(
                duration: duration,
                curve: Curves.easeOutCubic,
                alignment: Alignment(alignmentX, 0),
                child: FractionallySizedBox(
                  widthFactor: 1.0 / options.length,
                  child: Center(
                    child: Container(
                      width: 34,
                      height: 12,
                      decoration: BoxDecoration(
                        color: accent,
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Center(
                        child: Container(
                          width: 1.2,
                          height: 6,
                          decoration: BoxDecoration(
                            color: const Color(0xFF101820).withValues(alpha: 0.58),
                            borderRadius: BorderRadius.circular(1),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
        // >=48dp tappable stop labels beneath the rail
        Row(
          children: [
            for (final opt in options)
              Expanded(
                child: InkWell(
                  key: opt.key,
                  borderRadius: BorderRadius.circular(8),
                  onTap: () {
                    if (opt.value != selected) {
                      HapticFeedback.selectionClick();
                      onChanged(opt.value);
                    }
                  },
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(minHeight: 44),
                    child: Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 2,
                        vertical: 4,
                      ),
                      child: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Text(
                            opt.label,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            textAlign: TextAlign.center,
                            style: TextStyle(
                              color: opt.value == selected ? accent : sheetMuted,
                              fontSize: 12,
                              fontWeight: opt.value == selected
                                  ? FontWeight.w600
                                  : FontWeight.w400,
                            ),
                          ),
                          if (opt.sublabel != null) ...[
                            const SizedBox(height: 1),
                            Text(
                              opt.sublabel!,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: TextStyle(
                                color: sheetMuted.withValues(alpha: 0.68),
                                fontSize: 10.5,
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
              ),
          ],
        ),
      ],
    );
  }
}

/// 5-dot Morandi ambient palette selector used in station creation/editing.
class BraunPaletteDots extends StatelessWidget {
  const BraunPaletteDots({
    super.key,
    required this.selectedIndex,
    required this.onSelect,
  });

  final int selectedIndex;
  final ValueChanged<int> onSelect;

  @override
  Widget build(BuildContext context) {
    final palettes = MorandiPalette.orderedFallbacks;
    return Wrap(
      spacing: 6,
      runSpacing: 4,
      children: [
        for (int i = 0; i < palettes.length; i++)
          InkWell(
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
                      color: i == selectedIndex
                          ? sheetInk
                          : sheetInk.withValues(alpha: 0.14),
                      width: i == selectedIndex ? 1.8 : 0.8,
                    ),
                  ),
                ),
              ),
            ),
          ),
      ],
    );
  }
}
