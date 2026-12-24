import 'package:material_ui/material_ui.dart';

import '../../core/design/braun_linear_scale.dart';
import '../../core/design/braun_primitives.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/models/model_benchmark.dart';
import 'benchmark_controller.dart';

/// Shared verdict colors used across `BenchmarkPage` and benchmark widgets.
const Color benchmarkSmoothColor = Color(0xFFB4E4C9);
const Color benchmarkMarginalColor = Color(0xFFF0D1A0);
const Color benchmarkSlowColor = Color(0xFFF3B6A5);

/// Polarity-aware verdict color preserving strong contrast on light shells.
Color benchmarkTierColorForPalette(BenchmarkTier tier, MorandiPalette pal) {
  if (pal.isLight) {
    return switch (tier) {
      BenchmarkTier.smooth => const Color(0xFF146B43),
      BenchmarkTier.marginal => const Color(0xFF8C5300),
      BenchmarkTier.slow => const Color(0xFFA62F24),
    };
  }
  return switch (tier) {
    BenchmarkTier.smooth => benchmarkSmoothColor,
    BenchmarkTier.marginal => benchmarkMarginalColor,
    BenchmarkTier.slow => benchmarkSlowColor,
  };
}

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
          labels: [smoothLabel, marginalLabel, slowLabel],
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
            const labelBoxW = 36.0;
            double leftFor(double val) {
              final cx = _scaleSideInset + span * (val / _maxScale);
              return (cx - labelBoxW / 2).clamp(
                0.0,
                (width - labelBoxW).clamp(0.0, double.infinity),
              );
            }

            return SizedBox(
              height: 16,
              child: Stack(
                children: [
                  Positioned(
                    left: _scaleSideInset,
                    child: Text(
                      '0',
                      key: const Key('benchmark_tick_0'),
                      style: tickStyle,
                    ),
                  ),
                  Positioned(
                    left: leftFor(threshold),
                    width: labelBoxW,
                    child: Text(
                      threshold.toStringAsFixed(1),
                      key: const Key('benchmark_tick_threshold'),
                      textAlign: TextAlign.center,
                      style: tickStyle,
                    ),
                  ),
                  Positioned(
                    left: leftFor(1.0),
                    width: labelBoxW,
                    child: Text(
                      '1.0',
                      key: const Key('benchmark_tick_1_0'),
                      textAlign: TextAlign.center,
                      style: tickStyle,
                    ),
                  ),
                  Positioned(
                    right: _scaleSideInset,
                    child: Text(
                      '1.5+',
                      key: const Key('benchmark_tick_1_5'),
                      textAlign: TextAlign.right,
                      style: tickStyle,
                    ),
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
