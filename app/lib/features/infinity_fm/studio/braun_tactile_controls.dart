import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/sheet_container.dart';
import 'fm_station_store.dart';
import '../player/music_radio_models.dart';

/// Shared hairline and typography tokens for Infinity FM Braun drawers.
Color braunHairline([double alpha = 0.14]) => sheetInk.withValues(alpha: alpha);

const TextStyle kBraunSectionLabel = TextStyle(
  color: sheetMuted,
  fontSize: 12,
  fontWeight: FontWeight.w500,
);

const List<FontFeature> kTabularNums = [FontFeature.tabularFigures()];

/// Compact section header row: muted label on the left, optional trailing action/readout.
class BraunSectionRow extends StatelessWidget {
  const BraunSectionRow({
    super.key,
    required this.label,
    this.trailing,
  });

  final String label;
  final Widget? trailing;

  @override
  Widget build(BuildContext context) {
    return Row(
      children: [
        Expanded(
          child: Text(
            label,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: kBraunSectionLabel,
          ),
        ),
        if (trailing != null) ...[
          const SizedBox(width: 8),
          Flexible(
            child: Align(
              alignment: Alignment.centerRight,
              widthFactor: 1.0,
              child: trailing!,
            ),
          ),
        ],
      ],
    );
  }
}

/// Hairline-framed multiline prompt box reused across Composer & Station Editor.
class BraunPromptBox extends StatelessWidget {
  const BraunPromptBox({
    super.key,
    required this.fieldKey,
    required this.controller,
    required this.hintText,
    this.minLines = 2,
    this.maxLines = 3,
    this.onChanged,
  });

  final Key fieldKey;
  final TextEditingController controller;
  final String hintText;
  final int minLines;
  final int maxLines;
  final ValueChanged<String>? onChanged;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 9),
      decoration: BoxDecoration(
        color: sheetInk.withValues(alpha: 0.04),
        borderRadius: BorderRadius.circular(11),
        border: Border.all(color: braunHairline(), width: 0.8),
      ),
      child: TextField(
        key: fieldKey,
        controller: controller,
        onChanged: onChanged,
        minLines: minLines,
        maxLines: maxLines,
        style: const TextStyle(color: sheetInk, fontSize: 13.5, height: 1.45),
        decoration: InputDecoration(
          border: InputBorder.none,
          isDense: true,
          contentPadding: EdgeInsets.zero,
          hintText: hintText,
          hintStyle: TextStyle(color: sheetMuted.withValues(alpha: 0.56)),
        ),
      ),
    );
  }
}

void _drawRulerNeedle(Canvas canvas, double x, double top, double bottom, Color accent) {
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
) {
  for (final v in labels) {
    final tp = TextPainter(
      text: TextSpan(
        text: '$v',
        style: TextStyle(
          color: sheetMuted.withValues(alpha: 0.76),
          fontSize: 10.0,
          fontFeatures: kTabularNums,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    final dx = (left + usable * norm(v) - tp.width / 2).clamp(0.0, size.width - tp.width);
    tp.paint(canvas, Offset(dx, y));
  }
}

/// Linear etched FM ruler (`88.0 — 108.0 MHz`) supporting both station-snapping
/// mode (`◉` custom rings) and free-frequency picker mode (occupied slots skipped).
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
    this.height = 46,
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

  static double _norm(double f) => ((f - FmStationStore.minFrequencyMhz) /
          (FmStationStore.maxFrequencyMhz - FmStationStore.minFrequencyMhz))
      .clamp(0.0, 1.0);

  double _freqAt(double dx, double w) =>
      FmStationStore.minFrequencyMhz +
      ((dx - 8.0) / (w - 16.0).clamp(1.0, double.infinity)).clamp(0.0, 1.0) *
          (FmStationStore.maxFrequencyMhz - FmStationStore.minFrequencyMhz);

  FmStation? _nearest(double dx, double w) {
    if (stations.isEmpty) return null;
    final target = _freqAt(dx, w);
    FmStation best = stations.first;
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
      double picked = base;
      if (taken(base)) {
        for (int d = 1; d <= 100; d++) {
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
          onLongPressStart: onLongPressStation == null || occupiedFrequencies != null
              ? null
              : (d) {
                  final hit = _nearest(d.localPosition.dx, w);
                  if (hit != null && (hit.frequencyMhz - _freqAt(d.localPosition.dx, w)).abs() <= 1.2) {
                    HapticFeedback.mediumImpact();
                    onLongPressStation!(hit);
                  }
                },
          child: SizedBox(
            width: w,
            height: height,
            child: CustomPaint(
              painter: _FmRulerPainter(
                accent: accent,
                cursorNorm: _norm(frequencyMhz),
                stations: stations,
                activeStationId: activeStationId,
                occupied: occupiedFrequencies,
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
    required this.occupied,
  });

  final Color accent;
  final double cursorNorm;
  final List<FmStation> stations;
  final String? activeStationId;
  final List<double>? occupied;

  @override
  void paint(Canvas canvas, Size size) {
    const left = 8.0;
    final usable = size.width - left * 2;
    if (usable <= 0) return;
    const cy = 16.0;
    canvas.drawLine(
      Offset(left, cy),
      Offset(left + usable, cy),
      Paint()
        ..color = sheetInk.withValues(alpha: 0.16)
        ..strokeWidth = 0.8,
    );
    final tick = Paint()..strokeCap = StrokeCap.round;
    for (int i = 0; i <= 40; i++) {
      final x = left + usable * (i / 40.0);
      final major = i % 8 == 0;
      final mid = !major && i % 4 == 0;
      final hh = major ? 7.0 : (mid ? 4.5 : 2.6);
      tick
        ..color = sheetInk.withValues(alpha: major ? 0.40 : (mid ? 0.24 : 0.15))
        ..strokeWidth = major ? 1.0 : 0.8;
      canvas.drawLine(Offset(x, cy - hh), Offset(x, cy + hh), tick);
    }
    if (occupied != null) {
      for (final f in occupied!) {
        canvas.drawCircle(
          Offset(left + usable * BraunFmRuler._norm(f), cy),
          2.8,
          Paint()..color = sheetInk.withValues(alpha: 0.34),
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
              ..color = active ? accent : sheetInk.withValues(alpha: 0.72),
          );
        }
        canvas.drawCircle(
          Offset(x, cy),
          active ? 2.8 : 2.0,
          Paint()..color = active ? accent : sheetInk.withValues(alpha: st.isBuiltIn ? 0.46 : 0.82),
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
    );
  }

  @override
  bool shouldRepaint(_FmRulerPainter old) =>
      old.accent != accent ||
      old.cursorNorm != cursorNorm ||
      old.activeStationId != activeStationId ||
      old.stations != stations ||
      old.occupied != occupied;
}

/// Linear etched tempo ruler (`60 — 160 BPM`).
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

  void _update(double dx, double w) {
    final next = (minBpm + ((dx - 8.0) / (w - 16.0).clamp(1.0, double.infinity)).clamp(0.0, 1.0) * (maxBpm - minBpm))
        .round()
        .clamp(minBpm, maxBpm);
    if (next != bpm) {
      if ((next - bpm).abs() >= 2 || next % 5 == 0) HapticFeedback.selectionClick();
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
          child: SizedBox(width: w, height: 44, child: CustomPaint(painter: _BpmRulerPainter(accent: accent, norm: norm))),
        );
      },
    );
  }
}

class _BpmRulerPainter extends CustomPainter {
  const _BpmRulerPainter({required this.accent, required this.norm});
  final Color accent;
  final double norm;

  @override
  void paint(Canvas canvas, Size size) {
    const left = 8.0;
    final usable = size.width - left * 2;
    if (usable <= 0) return;
    final rail = Paint()
      ..color = sheetInk.withValues(alpha: 0.14)
      ..strokeWidth = 0.8;
    canvas.drawLine(Offset(left, 6), Offset(left + usable, 6), rail);
    canvas.drawLine(Offset(left, 24), Offset(left + usable, 24), rail);
    final tick = Paint()..strokeCap = StrokeCap.round;
    for (int i = 0; i <= 20; i++) {
      final x = left + usable * (i / 20.0);
      final major = i % 4 == 0;
      final hh = major ? 8.2 : 4.2;
      tick
        ..color = sheetInk.withValues(alpha: major ? 0.36 : 0.18)
        ..strokeWidth = major ? 1.0 : 0.8;
      canvas.drawLine(Offset(x, 15 - hh), Offset(x, 15 + hh), tick);
    }
    _drawRulerNeedle(canvas, left + usable * norm, 4, 26, accent);
    _drawAxisLabels(
      canvas,
      size,
      left,
      usable,
      const [60, 80, 100, 120, 140, 160],
      (v) => (v - BraunBpmRuler.minBpm) / (BraunBpmRuler.maxBpm - BraunBpmRuler.minBpm),
      29,
    );
  }

  @override
  bool shouldRepaint(_BpmRulerPainter old) => old.accent != accent || old.norm != norm;
}

class DetentOption<T> {
  const DetentOption({required this.value, required this.label, this.key, this.sublabel});
  final T value;
  final String label;
  final Key? key;
  final String? sublabel;
}

/// Mechanical damped 2-stop or 3-stop sliding detent track.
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
    final idx = options.indexWhere((o) => o.value == selected).clamp(0, options.length - 1);
    final alignX = -1.0 + (idx * 2.0 / (options.length - 1));
    final dur = MediaQuery.disableAnimationsOf(context) ? Duration.zero : const Duration(milliseconds: 180);

    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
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
                  border: Border.all(color: braunHairline(0.16), width: 0.8),
                ),
              ),
              AnimatedAlign(
                duration: dur,
                curve: Curves.easeOutCubic,
                alignment: Alignment(alignX, 0),
                child: FractionallySizedBox(
                  widthFactor: 1.0 / options.length,
                  child: Center(
                    child: Container(
                      width: 34,
                      height: 12,
                      decoration: BoxDecoration(color: accent, borderRadius: BorderRadius.circular(999)),
                      child: Center(
                        child: Container(
                          width: 1.2,
                          height: 6,
                          color: const Color(0xFF101820).withValues(alpha: 0.58),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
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
                      padding: const EdgeInsets.symmetric(horizontal: 2, vertical: 4),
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
                              fontWeight: opt.value == selected ? FontWeight.w600 : FontWeight.w400,
                            ),
                          ),
                          if (opt.sublabel != null)
                            Text(
                              opt.sublabel!,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: TextStyle(
                                color: sheetMuted.withValues(alpha: 0.68),
                                fontSize: 10.5,
                                fontFeatures: kTabularNums,
                              ),
                            ),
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

/// 5-dot Morandi ambient palette selector.
class BraunPaletteDots extends StatelessWidget {
  const BraunPaletteDots({super.key, required this.selectedIndex, required this.onSelect});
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
                      color: i == selectedIndex ? sheetInk : braunHairline(),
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
