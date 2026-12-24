import 'package:material_ui/material_ui.dart';

import 'benchmark_controller.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/models/model_benchmark.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';
import '../../core/design/sheet_container.dart';

/// Shared verdict colors used across `BenchmarkPage` and benchmark widgets.
const Color benchmarkSmoothColor = Color(0xFFB4E4C9);
const Color benchmarkMarginalColor = Color(0xFFF0D1A0);
const Color benchmarkSlowColor = Color(0xFFF3B6A5);

/// Pill displaying the selected benchmark model name and modality icon.
class BenchmarkModelPill extends StatelessWidget {
  const BenchmarkModelPill({
    super.key,
    required this.modelName,
    this.symbol = PlayerSymbol.broadcast,
    required this.pal,
    required this.hairline,
    this.onTap,
  });

  final String modelName;
  final PlayerSymbol symbol;
  final MorandiPalette pal;
  final Color hairline;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    final pill = Container(
      key: const Key('benchmark_model_pill'),
      padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 5),
      decoration: BoxDecoration(
        color: pal.ink.withValues(alpha: 0.06),
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: hairline, width: 0.8),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          PlayerIcon(
            symbol,
            key: Key(
              symbol == PlayerSymbol.music
                  ? 'benchmark_model_icon_music'
                  : 'benchmark_model_icon_tts',
            ),
            size: 14,
            color: pal.accent,
          ),
          const SizedBox(width: 6),
          Flexible(
            child: Text(
              modelName,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: pal.ink.withValues(alpha: 0.92),
                fontSize: 12.5,
                fontWeight: FontWeight.w500,
              ),
            ),
          ),
          if (onTap != null) ...[
            const SizedBox(width: 4),
            Icon(
              Icons.keyboard_arrow_down_rounded,
              size: 16,
              color: pal.inkSecondary,
            ),
          ],
        ],
      ),
    );
    if (onTap == null) return pill;
    return InkWell(
      borderRadius: BorderRadius.circular(999),
      onTap: onTap,
      child: pill,
    );
  }
}

/// Hairline-separated tier legend row shown before a benchmark run.
class BenchmarkCriteriaRow extends StatelessWidget {
  const BenchmarkCriteriaRow({
    super.key,
    required this.dotColor,
    required this.label,
    required this.range,
    required this.description,
    required this.pal,
  });

  final Color dotColor;
  final String label;
  final String range;
  final String description;
  final MorandiPalette pal;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 14),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.center,
        children: [
          Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: dotColor,
            ),
          ),
          const SizedBox(width: 12),
          Text(
            label,
            style: TextStyle(
              color: pal.ink,
              fontSize: 15,
              fontWeight: FontWeight.w500,
            ),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              description,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: pal.inkSecondary.withValues(alpha: 0.82),
                fontSize: 12.5,
              ),
            ),
          ),
          const SizedBox(width: 8),
          Text(
            range,
            style: TextStyle(
              color: pal.inkSecondary,
              fontSize: 13,
              fontFeatures: const [FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }
}

/// Horizontal RTF scale showing smooth, marginal, and slow zones plus the pin.
class BenchmarkRtfRuler extends StatelessWidget {
  const BenchmarkRtfRuler({
    super.key,
    required this.rtf,
    this.threshold = 0.8,
    required this.smoothLabel,
    required this.marginalLabel,
    required this.slowLabel,
    required this.pinColor,
    required this.pal,
  });

  static const double _maxScale = 1.5;

  final double rtf;
  final double threshold;
  final String smoothLabel;
  final String marginalLabel;
  final String slowLabel;
  final Color pinColor;
  final MorandiPalette pal;

  @override
  Widget build(BuildContext context) {
    final clamped = rtf.clamp(0.0, _maxScale);
    final fraction = clamped / _maxScale;
    final smoothFlex = (threshold * 10).round();
    final marginalFlex = ((1.0 - threshold) * 10).round();
    final midMarginal = (threshold + 1.0) / 2.0;
    final captionStyle = TextStyle(
      color: pal.inkSecondary.withValues(alpha: 0.85),
      fontSize: 11.5,
      fontFeatures: const [FontFeature.tabularFigures()],
    );

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        LayoutBuilder(
          builder: (context, constraints) {
            final width = constraints.maxWidth;
            final centerMid = width * (midMarginal / _maxScale);
            return SizedBox(
              height: 18,
              child: Stack(
                children: [
                  Positioned(
                    left: 0,
                    child: Text(
                      smoothLabel,
                      style: captionStyle.copyWith(color: benchmarkSmoothColor),
                    ),
                  ),
                  Positioned(
                    left: (centerMid - 40).clamp(0.0, width - 80),
                    width: 80,
                    child: Text(
                      marginalLabel,
                      textAlign: TextAlign.center,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: captionStyle.copyWith(color: benchmarkMarginalColor),
                    ),
                  ),
                  Positioned(
                    right: 0,
                    child: Text(
                      slowLabel,
                      style: captionStyle.copyWith(color: benchmarkSlowColor),
                    ),
                  ),
                ],
              ),
            );
          },
        ),
        const SizedBox(height: 8),
        LayoutBuilder(
          builder: (context, constraints) {
            final width = constraints.maxWidth;
            final pinX = (fraction * width).clamp(6.0, (width - 6.0).clamp(6.0, width));
            return SizedBox(
              height: 22,
              child: Stack(
                alignment: Alignment.centerLeft,
                children: [
                  Row(
                    children: [
                      Expanded(
                        flex: smoothFlex,
                        child: Container(
                          height: 6,
                          decoration: const BoxDecoration(
                            color: Color(0x66B4E4C9),
                            borderRadius: BorderRadius.horizontal(
                              left: Radius.circular(3),
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(width: 1.5),
                      Expanded(
                        flex: marginalFlex,
                        child: Container(
                          height: 6,
                          color: const Color(0x66F0D1A0),
                        ),
                      ),
                      const SizedBox(width: 1.5),
                      Expanded(
                        flex: 5,
                        child: Container(
                          height: 6,
                          decoration: const BoxDecoration(
                            color: Color(0x66F3B6A5),
                            borderRadius: BorderRadius.horizontal(
                              right: Radius.circular(3),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                  Positioned(
                    left: pinX - 6,
                    child: Container(
                      key: const Key('benchmark_ruler_pin'),
                      width: 12,
                      height: 12,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        color: pinColor,
                        border: Border.all(
                          color: pal.surfaceBottom,
                          width: 2,
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            );
          },
        ),
        const SizedBox(height: 4),
        LayoutBuilder(
          builder: (context, constraints) {
            final width = constraints.maxWidth;
            final xThresh = width * (threshold / _maxScale);
            final x10 = width * (1.0 / _maxScale);
            return SizedBox(
              height: 18,
              child: Stack(
                children: [
                  Positioned(
                    left: 0,
                    child: Text('0', style: captionStyle),
                  ),
                  Positioned(
                    left: (xThresh - 10).clamp(0.0, width - 24),
                    child: Text(threshold.toStringAsFixed(1), style: captionStyle),
                  ),
                  Positioned(
                    left: (x10 - 10).clamp(0.0, width - 24),
                    child: Text('1.0', style: captionStyle),
                  ),
                  Positioned(
                    right: 0,
                    child: Text('1.5+', style: captionStyle),
                  ),
                ],
              ),
            );
          },
        ),
      ],
    );
  }
}

/// Label/value metric row used for TTFA and execution backend readouts.
class BenchmarkMetricRow extends StatelessWidget {
  const BenchmarkMetricRow({
    super.key,
    this.rowKey,
    required this.label,
    required this.value,
    required this.pal,
  });

  final Key? rowKey;
  final String label;
  final String value;
  final MorandiPalette pal;

  @override
  Widget build(BuildContext context) {
    return Padding(
      key: rowKey,
      padding: const EdgeInsets.symmetric(vertical: 16),
      child: Row(
        children: [
          Expanded(
            child: Text(
              label,
              style: TextStyle(
                color: pal.inkSecondary,
                fontSize: 14,
              ),
            ),
          ),
          const SizedBox(width: 12),
          Text(
            value,
            style: TextStyle(
              color: pal.ink,
              fontSize: 15,
              fontWeight: FontWeight.w500,
              fontFeatures: const [FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }
}

/// Modal bottom sheet allowing selection between installed benchmark targets.
Future<BenchmarkModelOption?> showBenchmarkModelPickerSheet({
  required BuildContext context,
  required MorandiPalette pal,
  required List<BenchmarkModelOption> options,
  required Map<String, ModelBenchmarkRecord> savedBenchmarks,
  required String selectedIdentityKey,
  required String Function(BenchmarkTier tier, AppStrings s) tierLabel,
}) {
  final s = AppStrings.of(context);
  return showModalBottomSheet<BenchmarkModelOption>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) => SheetContainer(
      tint: pal.surfaceFlat,
      title: s.benchmarkSwitchPickerTitle,
      child: Material(
        type: MaterialType.transparency,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (final opt in options)
              ListTile(
                key: Key('benchmark_picker_option_${opt.identityKey}'),
                contentPadding: const EdgeInsets.symmetric(horizontal: 4),
                title: Text(
                  opt.label,
                  style: const TextStyle(
                    color: sheetInk,
                    fontSize: 15,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                subtitle: Text(
                  '${opt.isActive ? s.modelActiveTag : s.modelInstalledTag} · '
                  '${savedBenchmarks[opt.key] != null ? 'RTF ${savedBenchmarks[opt.key]!.rtf.toStringAsFixed(3)} · ${tierLabel(savedBenchmarks[opt.key]!.tier, s)}' : s.benchmarkNotTested}',
                  style: const TextStyle(color: sheetMuted, fontSize: 12.5),
                ),
                trailing: Icon(
                  opt.identityKey == selectedIdentityKey
                      ? Icons.radio_button_checked_rounded
                      : Icons.radio_button_off_rounded,
                  color: opt.identityKey == selectedIdentityKey
                      ? pal.accent
                      : sheetMuted,
                  size: 20,
                ),
                onTap: () => Navigator.of(ctx).pop(opt),
              ),
          ],
        ),
      ),
    ),
  );
}

/// Action footer bar for starting, rerunning, switching, or copying benchmarks.
class BenchmarkFooter extends StatelessWidget {
  const BenchmarkFooter({
    super.key,
    required this.hasRecord,
    required this.isSelectedActive,
    required this.canSwitch,
    required this.running,
    required this.switching,
    required this.pal,
    required this.hairline,
    required this.onStart,
    required this.onSwitch,
    required this.onCopy,
  });

  final bool hasRecord;
  final bool isSelectedActive;
  final bool canSwitch;
  final bool running;
  final bool switching;
  final MorandiPalette pal;
  final Color hairline;
  final VoidCallback onStart;
  final VoidCallback onSwitch;
  final VoidCallback onCopy;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final busy = switching || running;
    final btnShape = RoundedRectangleBorder(
      borderRadius: BorderRadius.circular(12),
    );
    final filledStyle = FilledButton.styleFrom(
      backgroundColor: pal.accent,
      foregroundColor: pal.surfaceBottom,
      minimumSize: const Size(double.infinity, 48),
      shape: btnShape,
    );
    final outlinedStyle = OutlinedButton.styleFrom(
      foregroundColor: pal.ink,
      side: BorderSide(color: hairline, width: 1.0),
      minimumSize: const Size(0, 48),
      shape: btnShape,
    );

    if (!isSelectedActive && canSwitch) {
      final switchBtn = FilledButton(
        key: const Key('benchmark_switch_model_btn'),
        onPressed: busy ? null : onSwitch,
        style: filledStyle,
        child: Text(
          s.benchmarkSwitchToModelBtn,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: const TextStyle(fontSize: 14.5, fontWeight: FontWeight.w600),
        ),
      );
      if (!hasRecord) {
        return Padding(
          padding: const EdgeInsets.fromLTRB(22, 10, 22, 18),
          child: switchBtn,
        );
      }
      return Padding(
        padding: const EdgeInsets.fromLTRB(22, 10, 22, 18),
        child: Row(
          children: [
            Expanded(child: switchBtn),
            const SizedBox(width: 12),
            Expanded(
              child: OutlinedButton(
                key: const Key('benchmark_copy_btn'),
                onPressed: busy ? null : onCopy,
                style: outlinedStyle,
                child: Text(
                  s.benchmarkCopyBtn,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontSize: 14,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ),
            ),
          ],
        ),
      );
    }

    if (!hasRecord) {
      return Padding(
        padding: const EdgeInsets.fromLTRB(22, 10, 22, 18),
        child: FilledButton(
          key: const Key('benchmark_start_btn'),
          onPressed: running ? null : onStart,
          style: FilledButton.styleFrom(
            backgroundColor: pal.accent,
            foregroundColor: pal.surfaceBottom,
            disabledBackgroundColor: pal.accent.withValues(alpha: 0.45),
            disabledForegroundColor: pal.surfaceBottom.withValues(alpha: 0.85),
            minimumSize: const Size(double.infinity, 48),
            shape: btnShape,
          ),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              if (running) ...[
                SizedBox(
                  width: 16,
                  height: 16,
                  child: CircularProgressIndicator(
                    strokeWidth: 2,
                    color: pal.surfaceBottom,
                  ),
                ),
                const SizedBox(width: 10),
              ],
              Text(
                running ? s.benchmarkRunning : s.benchmarkStartBtn,
                style: const TextStyle(
                  fontSize: 14.5,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
        ),
      );
    }

    return Padding(
      padding: const EdgeInsets.fromLTRB(22, 10, 22, 18),
      child: Row(
        children: [
          Expanded(
            child: OutlinedButton(
              key: const Key('benchmark_rerun_btn'),
              onPressed: running ? null : onStart,
              style: outlinedStyle,
              child: Text(
                running ? s.benchmarkRunning : s.benchmarkRerunBtn,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(
                  fontSize: 14,
                  fontWeight: FontWeight.w500,
                ),
              ),
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: FilledButton(
              key: const Key('benchmark_copy_btn'),
              onPressed: running ? null : onCopy,
              style: filledStyle,
              child: Text(
                s.benchmarkCopyBtn,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(
                  fontSize: 14,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
