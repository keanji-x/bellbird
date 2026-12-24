import 'package:material_ui/material_ui.dart';

import '../../core/design/braun_linear_scale.dart';
import '../../core/design/braun_primitives.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/models/model_benchmark.dart';
import 'benchmark_controller.dart';

/// Semantic verdict color sourced from [MorandiPalette] status tokens so
/// every dark and light shell clears WCAG AA contrast.
Color benchmarkTierColorForPalette(BenchmarkTier tier, MorandiPalette pal) =>
    switch (tier) {
      BenchmarkTier.smooth => pal.success,
      BenchmarkTier.marginal => pal.warning,
      BenchmarkTier.slow => pal.danger,
    };

/// Compact hairline model selector row displaying model name and modality icon.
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
    final content = Container(
      key: const Key('benchmark_model_pill'),
      padding: const EdgeInsets.symmetric(vertical: 8),
      decoration: BoxDecoration(
        border: Border(bottom: BorderSide(color: hairline, width: 0.8)),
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
          const SizedBox(width: 8),
          Flexible(
            child: Text(
              modelName,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: pal.ink,
                fontSize: 13.5,
                fontWeight: FontWeight.w500,
              ),
            ),
          ),
          if (onTap != null) ...[
            const SizedBox(width: 6),
            Text(
              '›',
              style: TextStyle(color: pal.iconMuted, fontSize: 17, height: 1.0),
            ),
          ],
        ],
      ),
    );
    if (onTap == null) return content;
    return InkWell(
      borderRadius: BorderRadius.circular(6),
      onTap: onTap,
      child: content,
    );
  }
}

/// Etched tier legend row shown before a benchmark run.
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
    return BraunEtchedRow(
      palette: pal,
      leadingDotColor: dotColor,
      title: label,
      subtitle: description,
      trailingText: range,
    );
  }
}

/// Unified linear RTF scale built on [BraunLinearScale] (Element 7).
///
/// Aligns tick labels to the exact `4.0dp` side inset used by
/// [BraunLinearScale] and maps active zone highlight directly from
/// [effectiveTier] so boundary values (TTS `0.800`, Music `0.700` / `1.000`)
/// never drift from the verdict headline.
class BenchmarkRtfRuler extends StatelessWidget {
  const BenchmarkRtfRuler({
    super.key,
    required this.rtf,
    this.threshold = 0.8,
    this.effectiveTier,
    required this.smoothLabel,
    required this.marginalLabel,
    required this.slowLabel,
    required this.pinColor,
    required this.pal,
  });

  static const double _maxScale = 1.5;
  static const double _scaleSideInset = 4.0;

  final double rtf;
  final double threshold;
  final BenchmarkTier? effectiveTier;
  final String smoothLabel;
  final String marginalLabel;
  final String slowLabel;
  final Color pinColor;
  final MorandiPalette pal;

  BenchmarkTier _resolveTier() {
    if (effectiveTier != null) return effectiveTier!;
    final isMusic = threshold <= 0.7001;
    if (isMusic) {
      if (rtf <= 0.70) return BenchmarkTier.smooth;
      if (rtf <= 1.0) return BenchmarkTier.marginal;
      return BenchmarkTier.slow;
    }
    return BenchmarkTier.fromRtf(rtf);
  }

  @override
  Widget build(BuildContext context) {
    final normalized = (rtf.clamp(0.0, _maxScale)) / _maxScale;
    final tier = _resolveTier();
    final activeIdx = switch (tier) {
      BenchmarkTier.smooth => 0,
      BenchmarkTier.marginal => 1,
      BenchmarkTier.slow => 2,
    };
    final tickStyle = TextStyle(
      color: pal.iconMuted,
      fontSize: 10.5,
      fontFeatures: const [FontFeature.tabularFigures()],
    );

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        BraunLinearScale(
          key: const Key('benchmark_ruler_pin'),
          palette: pal,
          value: normalized,
          divisions: 30,
          height: 42,
          activeLabelIndex: activeIdx,
          semanticLabel: 'RTF ${rtf.toStringAsFixed(3)}',
        ),
        const SizedBox(height: 4),
        LayoutBuilder(
          builder: (context, constraints) {
            final width = constraints.maxWidth.isFinite
                ? constraints.maxWidth
                : 0.0;
            final span = (width - _scaleSideInset * 2).clamp(
              0.0,
              double.infinity,
            );
            final scaler = MediaQuery.textScalerOf(context);
            final direction = Directionality.of(context);
            final tickLabels = [
              '0',
              threshold.toStringAsFixed(1),
              '1.0',
              '1.5+',
            ];
            final tickKeys = const [
              Key('benchmark_tick_0'),
              Key('benchmark_tick_threshold'),
              Key('benchmark_tick_1_0'),
              Key('benchmark_tick_1_5'),
            ];
            final tickWidths = <double>[];
            var tickRowHeight = 16.0;
            for (final lbl in tickLabels) {
              final tp = TextPainter(
                text: TextSpan(text: lbl, style: tickStyle),
                textDirection: direction,
                textScaler: scaler,
                maxLines: 1,
              )..layout();
              tickWidths.add(tp.width);
              if (tp.height > tickRowHeight) tickRowHeight = tp.height;
              tp.dispose();
            }

            const minTickGap = 4.0;
            final minX = _scaleSideInset;
            final maxX = (width - _scaleSideInset).clamp(minX, double.infinity);
            final avail = (maxX - minX).clamp(0.0, double.infinity);
            final maxTickTotal = (avail - 3 * minTickGap).clamp(
              0.0,
              double.infinity,
            );
            final totalTickW = tickWidths.fold<double>(0.0, (a, b) => a + b);
            late final List<double> tickSlotW;
            late final List<double> tickLefts;
            if (totalTickW > maxTickTotal && totalTickW > 0) {
              final scale = maxTickTotal / totalTickW;
              tickSlotW = [for (final w in tickWidths) w * scale];
              tickLefts = List<double>.filled(4, minX);
              for (var i = 1; i < 4; i++) {
                tickLefts[i] =
                    tickLefts[i - 1] + tickSlotW[i - 1] + minTickGap;
              }
            } else {
              tickSlotW = List<double>.of(tickWidths);
              tickLefts = [
                minX,
                _scaleSideInset +
                    span * (threshold / _maxScale) -
                    tickSlotW[1] * 0.5,
                _scaleSideInset + span * (1.0 / _maxScale) - tickSlotW[2] * 0.5,
                maxX - tickSlotW[3],
              ];
              // Forward pass guarantees left-to-right non-overlap.
              for (var i = 1; i < 4; i++) {
                final minStart = tickLefts[i - 1] + tickSlotW[i - 1] + minTickGap;
                if (tickLefts[i] < minStart) tickLefts[i] = minStart;
              }
              // Backward pass clamps right edge and pulls left without overlapping.
              if (tickLefts[3] + tickSlotW[3] > maxX) {
                tickLefts[3] = maxX - tickSlotW[3];
              }
              for (var i = 2; i >= 0; i--) {
                final maxEnd = tickLefts[i + 1] - minTickGap;
                if (tickLefts[i] + tickSlotW[i] > maxEnd) {
                  tickLefts[i] = (maxEnd - tickSlotW[i]).clamp(
                    minX,
                    double.infinity,
                  );
                }
              }
            }

            final zoneLabels = [smoothLabel, marginalLabel, slowLabel];
            final zoneCenters = [
              _scaleSideInset + span * ((threshold * 0.5) / _maxScale),
              _scaleSideInset +
                  span * (((threshold + 1.0) * 0.5) / _maxScale),
              _scaleSideInset + span * (((1.0 + _maxScale) * 0.5) / _maxScale),
            ];
            final widths = <double>[];
            for (var i = 0; i < 3; i++) {
              final style = TextStyle(
                fontSize: 10.5,
                fontWeight: activeIdx == i ? FontWeight.w600 : FontWeight.w400,
                letterSpacing: 0.2,
              );
              final tp = TextPainter(
                text: TextSpan(text: zoneLabels[i], style: style),
                textDirection: direction,
                textScaler: scaler,
                maxLines: 1,
              )..layout();
              widths.add(tp.width);
              tp.dispose();
            }
            const minGap = 6.0;
            final maxLabelTotal = (avail - 2 * minGap).clamp(
              0.0,
              double.infinity,
            );
            final totalW = widths[0] + widths[1] + widths[2];
            late final List<double> slotW;
            late final List<double> lefts;

            if (totalW > maxLabelTotal && totalW > 0) {
              // Guaranteed non-overlapping proportional slots when natural text
              // widths exceed the track (e.g., 320dp @ 1.35x EN/ES/TH).
              final scale = maxLabelTotal / totalW;
              slotW = [for (var i = 0; i < 3; i++) widths[i] * scale];
              lefts = [
                minX,
                minX + slotW[0] + minGap,
                minX + slotW[0] + minGap + slotW[1] + minGap,
              ];
            } else {
              slotW = List<double>.of(widths);
              lefts = [
                for (var i = 0; i < 3; i++) zoneCenters[i] - slotW[i] * 0.5,
              ];
              // Clamp outer edges inside the ruler bounds first.
              if (lefts[0] < minX) lefts[0] = minX;
              if (lefts[2] + slotW[2] > maxX) lefts[2] = maxX - slotW[2];
              // Resolve left collision (smooth vs marginal).
              if (lefts[1] < lefts[0] + slotW[0] + minGap) {
                final overlap = lefts[0] + slotW[0] + minGap - lefts[1];
                final pullLeft = (lefts[0] - minX).clamp(0.0, overlap);
                lefts[0] -= pullLeft;
                lefts[1] += overlap - pullLeft;
              }
              // Resolve right collision (marginal vs slow), pulling left slack if needed.
              if (lefts[1] + slotW[1] + minGap > lefts[2]) {
                final overlap = lefts[1] + slotW[1] + minGap - lefts[2];
                final pushRight = (maxX - (lefts[2] + slotW[2])).clamp(
                  0.0,
                  overlap,
                );
                lefts[2] += pushRight;
                final rem = overlap - pushRight;
                lefts[1] -= rem;
                if (lefts[0] + slotW[0] + minGap > lefts[1]) {
                  lefts[0] = (lefts[1] - minGap - slotW[0]).clamp(
                    minX,
                    double.infinity,
                  );
                  if (lefts[1] < lefts[0] + slotW[0] + minGap) {
                    lefts[1] = lefts[0] + slotW[0] + minGap;
                  }
                }
              }
            }

            return Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                SizedBox(
                  height: tickRowHeight,
                  child: Stack(
                    children: [
                      for (var i = 0; i < 4; i++)
                        Positioned(
                          left: tickLefts[i],
                          width: tickSlotW[i],
                          child: Align(
                            alignment: i == 0
                                ? Alignment.centerLeft
                                : i == 3
                                ? Alignment.centerRight
                                : Alignment.center,
                            child: FittedBox(
                              fit: BoxFit.scaleDown,
                              child: Text(
                                tickLabels[i],
                                key: tickKeys[i],
                                maxLines: 1,
                                softWrap: false,
                                style: tickStyle,
                              ),
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
                const SizedBox(height: 4),
                SizedBox(
                  height: 18,
                  child: Stack(
                    children: [
                      for (var i = 0; i < 3; i++)
                        Positioned(
                          left: lefts[i],
                          width: slotW[i],
                          child: Align(
                            alignment: i == 0
                                ? Alignment.centerLeft
                                : i == 2
                                ? Alignment.centerRight
                                : Alignment.center,
                            child: FittedBox(
                              fit: BoxFit.scaleDown,
                              child: Text(
                                zoneLabels[i],
                                maxLines: 1,
                                softWrap: false,
                                style: TextStyle(
                                  fontSize: 10.5,
                                  fontWeight: activeIdx == i
                                      ? FontWeight.w600
                                      : FontWeight.w400,
                                  letterSpacing: 0.2,
                                  color: activeIdx == i
                                      ? pal.ink.withValues(alpha: 0.92)
                                      : pal.iconMuted,
                                ),
                              ),
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
              ],
            );
          },
        ),
      ],
    );
  }
}

/// Label/value etched metric row used for TTFA and execution backend readouts.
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
    return KeyedSubtree(
      key: rowKey,
      child: BraunEtchedRow(
        palette: pal,
        title: label,
        trailingText: value,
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
    builder: (ctx) => BraunSheetScaffold(
      palette: pal,
      title: s.benchmarkSwitchPickerTitle,
      child: Material(
        type: MaterialType.transparency,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (final opt in options)
              KeyedSubtree(
                key: Key('benchmark_picker_option_${opt.identityKey}'),
                child: BraunEtchedRow(
                  palette: pal,
                  leadingDotColor: opt.identityKey == selectedIdentityKey
                      ? pal.accent
                      : pal.iconMuted.withValues(alpha: 0.45),
                  title: opt.label,
                  subtitle:
                      '${opt.isActive ? s.modelActiveTag : s.modelInstalledTag} · '
                      '${savedBenchmarks[opt.key] != null ? 'RTF ${savedBenchmarks[opt.key]!.rtf.toStringAsFixed(3)} · ${tierLabel(savedBenchmarks[opt.key]!.tier, s)}' : s.benchmarkNotTested}',
                  showChevron: opt.identityKey != selectedIdentityKey,
                  onTap: () => Navigator.of(ctx).pop(opt),
                ),
              ),
          ],
        ),
      ),
    ),
  );
}

/// Action footer bar built on unified [BraunPrimaryButton] (Element 9).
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

    Widget wrap(Widget child) => Container(
      padding: const EdgeInsets.fromLTRB(22, 12, 22, 16),
      decoration: BoxDecoration(
        border: Border(top: BorderSide(color: hairline, width: 0.8)),
      ),
      child: child,
    );

    if (!isSelectedActive && canSwitch) {
      return wrap(
        BraunPrimaryButton(
          palette: pal,
          buttonKey: const Key('benchmark_switch_model_btn'),
          label: s.benchmarkSwitchToModelBtn,
          enabled: !busy,
          onPressed: busy ? null : onSwitch,
          secondaryLinkLabel: hasRecord ? '${s.benchmarkCopyBtn} ›' : null,
          secondaryLinkKey: hasRecord ? const Key('benchmark_copy_btn') : null,
          onSecondaryLink: hasRecord && !busy ? onCopy : null,
        ),
      );
    }

    if (!hasRecord) {
      return wrap(
        BraunPrimaryButton(
          palette: pal,
          buttonKey: const Key('benchmark_start_btn'),
          label: running ? s.benchmarkRunning : s.benchmarkStartBtn,
          enabled: !running,
          busy: running,
          onPressed: running ? null : onStart,
        ),
      );
    }

    return wrap(
      BraunPrimaryButton(
        palette: pal,
        buttonKey: const Key('benchmark_copy_btn'),
        label: s.benchmarkCopyBtn,
        enabled: !running,
        onPressed: running ? null : onCopy,
        secondaryLinkLabel:
            '${running ? s.benchmarkRunning : s.benchmarkRerunBtn} ›',
        secondaryLinkKey: const Key('benchmark_rerun_btn'),
        onSecondaryLink: running ? null : onStart,
      ),
    );
  }
}
