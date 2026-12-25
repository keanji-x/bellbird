import 'package:material_ui/material_ui.dart';

import 'morandi_palettes.dart';

/// Illumination state for each lamp in [BraunSignalTriad].
enum TriadLedState { idle, active, done }

/// Strictly monotonic progress latch preventing backward flicker from noisy
/// engine/stream callbacks. Call [reset] only when starting a new track/task.
class MonotonicProgressLatch {
  double _value = 0.0;

  double get value => _value;

  double update(double raw) {
    if (!raw.isFinite) return _value;
    final clamped = raw.clamp(0.0, 1.0);
    if (clamped > _value) {
      _value = clamped;
    }
    return _value;
  }

  void reset() {
    _value = 0.0;
  }
}

/// Pure threshold mapping from normalized progress `[0, 1]` to the 3-LED
/// Braun signal triad (`0..0.30`, `0.30..0.75`, `0.75..0.99`, `ready`).
List<TriadLedState> triadStatesForProgress(
  double progress, {
  bool allReady = false,
}) {
  if (allReady) {
    return const [TriadLedState.done, TriadLedState.done, TriadLedState.done];
  }
  final p = progress.isFinite ? progress.clamp(0.0, 1.0) : 0.0;
  if (p < 0.30) {
    return const [TriadLedState.active, TriadLedState.idle, TriadLedState.idle];
  }
  if (p < 0.75) {
    return const [TriadLedState.done, TriadLedState.active, TriadLedState.idle];
  }
  if (p < 0.99) {
    return const [TriadLedState.done, TriadLedState.done, TriadLedState.active];
  }
  return const [TriadLedState.done, TriadLedState.done, TriadLedState.done];
}

/// Unified 3-LED recessed micro-glow progress & status triad (Element 8).
///
/// Pure `StatelessWidget` with zero background animations.
class BraunSignalTriad extends StatelessWidget {
  const BraunSignalTriad({
    super.key,
    required this.palette,
    required this.states,
    required this.label,
    this.labelKey,
    this.onTap,
    this.emphasizeLabel = false,
    this.colorOverride,
    this.padding = const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
  }) : assert(states.length == 3);

  final MorandiPalette palette;
  final List<TriadLedState> states;
  final String label;
  final Key? labelKey;
  final VoidCallback? onTap;
  final bool emphasizeLabel;
  final Color? colorOverride;
  final EdgeInsetsGeometry padding;

  Widget _buildLed(TriadLedState state) {
    final activeColor = colorOverride ?? palette.accent;
    final Color fill;
    final List<BoxShadow> glow;
    switch (state) {
      case TriadLedState.idle:
        fill = palette.ink.withValues(alpha: palette.isLight ? 0.14 : 0.16);
        glow = const [];
      case TriadLedState.active:
        fill = activeColor.withValues(alpha: 0.72);
        glow = [
          BoxShadow(
            color: activeColor.withValues(alpha: 0.35),
            blurRadius: 4,
            spreadRadius: 0.4,
          ),
        ];
      case TriadLedState.done:
        fill = activeColor;
        glow = [
          BoxShadow(
            color: activeColor.withValues(alpha: 0.45),
            blurRadius: 5,
            spreadRadius: 0.5,
          ),
        ];
    }

    return Container(
      width: 6,
      height: 6,
      decoration: BoxDecoration(
        color: fill,
        shape: BoxShape.circle,
        boxShadow: glow,
        border: state == TriadLedState.idle
            ? Border.all(
                color: palette.seamDark.withValues(alpha: 0.25),
                width: 0.5,
              )
            : null,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final row = Padding(
      padding: padding,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          for (var i = 0; i < 3; i++) ...[
            if (i > 0) const SizedBox(width: 5),
            _buildLed(states[i]),
          ],
          const SizedBox(width: 10),
          Flexible(
            child: Text(
              label,
              key: labelKey,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: emphasizeLabel
                    ? (colorOverride ?? palette.accent)
                    : palette.inkSecondary,
                fontSize: 12.5,
                fontWeight: emphasizeLabel ? FontWeight.w600 : FontWeight.w500,
                fontFeatures: const [FontFeature.tabularFigures()],
                decoration: TextDecoration.none,
              ),
            ),
          ),
        ],
      ),
    );

    if (onTap == null) return row;
    return Semantics(
      button: true,
      label: label,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: onTap,
        child: ConstrainedBox(
          constraints: const BoxConstraints(minHeight: 36),
          child: Center(widthFactor: 1.0, child: row),
        ),
      ),
    );
  }
}
