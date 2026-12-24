import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'benchmark_controller.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/models/model_benchmark.dart';
import '../../core/platform/models/model_guide_info.dart';
import '../../core/platform/voice_models.dart';
import '../../core/platform/tts_platform_channel.dart';
import '../../core/design/morandi_palettes.dart';
import 'benchmark_widgets.dart';
import '../../core/design/player_symbol.dart';

/// v4 cardless functionalist per-model benchmark page ("不服跑个分").
///
/// Displays only real device measurements for the selected model:
/// - RTF verdict (`< 0.8` smooth, `0.8–1.0` marginal, `> 1.0` slow)
/// - First-packet latency (`TTFA`)
/// - Execution backend (`NPU` / `CPU` / `Unknown` — never coerces `null` to CPU)
class BenchmarkPage extends StatefulWidget {
  const BenchmarkPage({
    super.key,
    required this.bridge,
    required this.palette,
    required this.engineStatus,
    required this.guide,
    this.initialModelName,
    this.initialModelSourceKey,
    this.initialRecord,
    this.initialTargetLocalFileStamp,
    this.onModelChanged,
  });

  final VoicePlatformBridge bridge;
  final MorandiPalette palette;
  final EngineStatus engineStatus;
  final DeviceModelGuideInfo guide;
  final String? initialModelName;
  final String? initialModelSourceKey;
  final ModelBenchmarkRecord? initialRecord;
  final String? initialTargetLocalFileStamp;
  final Future<void> Function()? onModelChanged;

  @override
  State<BenchmarkPage> createState() => _BenchmarkPageState();
}

class _BenchmarkPageState extends State<BenchmarkPage> {
  late final BenchmarkController _controller;

  @override
  void initState() {
    super.initState();
    _controller = BenchmarkController(
      bridge: widget.bridge,
      guide: widget.guide,
      engineStatus: widget.engineStatus,
      initialModelName: widget.initialModelName,
      initialModelSourceKey: widget.initialModelSourceKey,
      initialRecord: widget.initialRecord,
      initialTargetLocalFileStamp: widget.initialTargetLocalFileStamp,
      onModelChanged: widget.onModelChanged,
    )..startHydration();
  }

  @override
  void didUpdateWidget(covariant BenchmarkPage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!identical(widget.bridge, oldWidget.bridge) ||
        widget.guide != oldWidget.guide ||
        widget.onModelChanged != oldWidget.onModelChanged) {
      _controller.updateWidgetConfig(
        bridge: widget.bridge,
        guide: widget.guide,
        onModelChanged: widget.onModelChanged,
      );
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  Color _tierColor(BenchmarkTier tier) => switch (tier) {
    BenchmarkTier.smooth => benchmarkSmoothColor,
    BenchmarkTier.marginal => benchmarkMarginalColor,
    BenchmarkTier.slow => benchmarkSlowColor,
  };

  String _tierLabel(BenchmarkTier tier, AppStrings s) => switch (tier) {
    BenchmarkTier.smooth => s.benchmarkTierSmooth,
    BenchmarkTier.marginal => s.benchmarkTierMarginal,
    BenchmarkTier.slow => s.benchmarkTierSlow,
  };

  String _backendLabel(bool? htpActive, AppStrings s) => switch (htpActive) {
    true => s.benchmarkBackendNpu,
    false => s.benchmarkBackendCpu,
    null => s.benchmarkBackendUnknown,
  };

  String _errorMessage(String code, AppStrings s) => switch (code) {
    'BUSY' => s.benchmarkBusyError,
    'ENGINE_NOT_READY' => s.benchmarkNotReadyError,
    'CANCELLED' => s.benchmarkCancelledError,
    _ => s.benchmarkFailedError,
  };

  void _showSnack(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  Future<void> _pickModelToBenchmark() async {
    final c = _controller;
    if (c.running || c.switching || c.options.length <= 1) return;
    final picked = await showBenchmarkModelPickerSheet(
      context: context,
      pal: widget.palette,
      options: c.options,
      savedBenchmarks: c.savedBenchmarks,
      selectedIdentityKey: c.selectedIdentityKey,
      tierLabel: _tierLabel,
    );
    if (!mounted || picked == null) return;
    c.selectOption(picked);
  }

  Future<void> _switchToSelectedModel() async {
    HapticFeedback.selectionClick();
    final outcome = await _controller.switchToSelectedModel();
    if (!mounted) return;
    final s = AppStrings.of(context);
    switch (outcome) {
      case BenchmarkSwitchOutcome.readyToBenchmark:
        await _controller.startBenchmark();
      case BenchmarkSwitchOutcome.restartRequired:
        _showSnack(s.modelSelectedRestartSnack);
      case BenchmarkSwitchOutcome.savedNeedsRestart:
        _showSnack(s.modelSavedNeedsRestartSnack);
      case BenchmarkSwitchOutcome.failed:
        _showSnack(s.modelSelectFailedSnack);
      case BenchmarkSwitchOutcome.ignored:
        break;
    }
  }

  Future<void> _startBenchmark() async {
    if (_controller.running || _controller.switching) return;
    HapticFeedback.selectionClick();
    await _controller.startBenchmark();
  }

  Future<void> _copySummary() async {
    final record = _controller.record;
    if (record == null) return;
    final s = AppStrings.of(context);
    await Clipboard.setData(ClipboardData(text: record.formatCopySummary(isZh: s.isZh)));
    _showSnack(s.benchmarkCopiedSnack);
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final hairline = pal.ink.withValues(alpha: 0.12);

    return ListenableBuilder(
      listenable: _controller,
      builder: (context, _) {
        final c = _controller;
        final chip = c.chipMeta();
        final modelName = c.activeModelName(s.benchmarkNoModelLabel);
        final record = c.record;

        return AnnotatedRegion<SystemUiOverlayStyle>(
          value: const SystemUiOverlayStyle(
            statusBarColor: Colors.transparent,
            statusBarIconBrightness: Brightness.light,
            systemNavigationBarColor: Colors.transparent,
            systemNavigationBarIconBrightness: Brightness.light,
          ),
          child: Scaffold(
            key: const Key('benchmark_page'),
            backgroundColor: pal.surfaceBottom,
            body: DecoratedBox(
              decoration: BoxDecoration(
                gradient: LinearGradient(
                  begin: const Alignment(-0.4, -1),
                  end: const Alignment(0.1, 1),
                  colors: [pal.surfaceTop, pal.surfaceBottom],
                ),
              ),
              child: SafeArea(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    _buildTopBar(record, s, pal, chip),
                    Expanded(
                      child: SingleChildScrollView(
                        padding: const EdgeInsets.fromLTRB(22, 6, 22, 16),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            Align(
                              alignment: Alignment.centerLeft,
                              child: BenchmarkModelPill(
                                modelName: modelName,
                                symbol: c.isMusicSelected
                                    ? PlayerSymbol.music
                                    : PlayerSymbol.broadcast,
                                pal: pal,
                                hairline: hairline,
                                onTap: c.options.length > 1
                                    ? _pickModelToBenchmark
                                    : null,
                              ),
                            ),
                            if (!c.isSelectedModelActive &&
                                c.selectedModelName.isNotEmpty) ...[
                              const SizedBox(height: 12),
                              Text(
                                s.benchmarkInactiveHint,
                                key: const Key('benchmark_inactive_hint'),
                                style: TextStyle(
                                  color: pal.inkSecondary.withValues(alpha: 0.85),
                                  fontSize: 12.5,
                                  height: 1.45,
                                ),
                              ),
                            ],
                            const SizedBox(height: 22),
                            if (record == null)
                              _buildIdleBody(c.isMusicSelected, s, pal, hairline)
                            else
                              _buildResultBody(record, c.isMusicSelected, s, pal, hairline),
                            if (c.errorCode != null) ...[
                              const SizedBox(height: 16),
                              Text(
                                _errorMessage(c.errorCode!, s),
                                key: const Key('benchmark_error_text'),
                                style: const TextStyle(
                                  color: benchmarkSlowColor,
                                  fontSize: 13,
                                  height: 1.4,
                                ),
                              ),
                            ],
                          ],
                        ),
                      ),
                    ),
                    BenchmarkFooter(
                      hasRecord: record != null,
                      isSelectedActive: c.isSelectedModelActive,
                      canSwitch: c.selectedSwitchTarget != null,
                      running: c.running,
                      switching: c.switching,
                      pal: pal,
                      hairline: hairline,
                      onStart: _startBenchmark,
                      onSwitch: _switchToSelectedModel,
                      onCopy: _copySummary,
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildTopBar(
    ModelBenchmarkRecord? record,
    AppStrings s,
    MorandiPalette pal,
    String chip,
  ) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(8, 8, 16, 4),
      child: Row(
        children: [
          IconButton(
            key: const Key('benchmark_back_btn'),
            tooltip: s.backTooltip,
            onPressed: () => Navigator.of(context).pop(record),
            icon: Icon(
              Icons.arrow_back_ios_new_rounded,
              color: pal.ink,
              size: 18,
            ),
          ),
          const SizedBox(width: 2),
          Text(
            s.benchmarkTitle,
            style: TextStyle(
              color: pal.ink,
              fontSize: 17,
              fontWeight: FontWeight.w600,
              letterSpacing: 0.1,
            ),
          ),
          const Spacer(),
          if (chip.isNotEmpty)
            Flexible(
              child: Text(
                chip,
                key: const Key('benchmark_chip_meta'),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  color: pal.inkSecondary.withValues(alpha: 0.88),
                  fontSize: 12,
                  fontFeatures: const [FontFeature.tabularFigures()],
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildIdleBody(
    bool isMusic,
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Text(
          isMusic ? s.benchmarkMusicIdleHeading : s.benchmarkIdleHeading,
          style: TextStyle(
            color: pal.ink,
            fontSize: 26,
            fontWeight: FontWeight.w600,
            letterSpacing: -0.5,
            height: 1.2,
          ),
        ),
        const SizedBox(height: 10),
        Text(
          isMusic ? s.benchmarkMusicRtfDefinition : s.benchmarkRtfDefinition,
          style: TextStyle(color: pal.inkSecondary, fontSize: 14, height: 1.5),
        ),
        const SizedBox(height: 28),
        Divider(height: 1, thickness: 0.8, color: hairline),
        BenchmarkCriteriaRow(
          dotColor: benchmarkSmoothColor,
          label: s.benchmarkTierSmooth,
          range: isMusic ? '≤ 0.7' : '< 0.8',
          description: isMusic ? s.benchmarkMusicTierSmoothDesc : s.benchmarkTierSmoothDesc,
          pal: pal,
        ),
        Divider(height: 1, thickness: 0.8, color: hairline),
        BenchmarkCriteriaRow(
          dotColor: benchmarkMarginalColor,
          label: s.benchmarkTierMarginal,
          range: isMusic ? '0.7 – 1.0' : '0.8 – 1.0',
          description: isMusic
              ? s.benchmarkMusicTierMarginalDesc
              : s.benchmarkTierMarginalDesc,
          pal: pal,
        ),
        Divider(height: 1, thickness: 0.8, color: hairline),
        BenchmarkCriteriaRow(
          dotColor: benchmarkSlowColor,
          label: s.benchmarkTierSlow,
          range: '> 1.0',
          description: isMusic ? s.benchmarkMusicTierSlowDesc : s.benchmarkTierSlowDesc,
          pal: pal,
        ),
        Divider(height: 1, thickness: 0.8, color: hairline),
        const SizedBox(height: 18),
        Text(
          isMusic ? s.benchmarkMusicIdleMeta : s.benchmarkIdleMeta,
          style: TextStyle(
            color: pal.inkSecondary.withValues(alpha: 0.78),
            fontSize: 12.5,
          ),
        ),
      ],
    );
  }

  Widget _buildResultBody(
    ModelBenchmarkRecord record,
    bool isMusic,
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final tier = _controller.effectiveTier(record.rtf);
    final verdictColor = _tierColor(tier);
    final rtfText = record.rtf.toStringAsFixed(3);
    final ttfaValue = record.firstPcmMs != null ? '${record.firstPcmMs} ms' : '--';

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Semantics(
          liveRegion: true,
          child: Text(
            _tierLabel(tier, s),
            key: const Key('benchmark_verdict_text'),
            style: TextStyle(
              color: verdictColor,
              fontSize: 40,
              fontWeight: FontWeight.w600,
              letterSpacing: -0.8,
              height: 1.08,
            ),
          ),
        ),
        const SizedBox(height: 8),
        Text(
          'RTF $rtfText',
          key: const Key('benchmark_rtf_value'),
          style: TextStyle(
            color: pal.ink,
            fontSize: 20,
            fontWeight: FontWeight.w500,
            fontFeatures: const [FontFeature.tabularFigures()],
          ),
        ),
        const SizedBox(height: 6),
        Text(
          isMusic
              ? s.benchmarkMusicResultExplain(rtfText, record.rtf)
              : s.benchmarkResultExplain(rtfText),
          style: TextStyle(color: pal.inkSecondary, fontSize: 13.5, height: 1.45),
        ),
        const SizedBox(height: 28),
        BenchmarkRtfRuler(
          rtf: record.rtf,
          threshold: isMusic ? 0.7 : 0.8,
          smoothLabel: s.benchmarkTierSmooth,
          marginalLabel: s.benchmarkTierMarginal,
          slowLabel: s.benchmarkTierSlow,
          pinColor: verdictColor,
          pal: pal,
        ),
        const SizedBox(height: 30),
        Divider(height: 1, thickness: 0.8, color: hairline),
        BenchmarkMetricRow(
          rowKey: const Key('benchmark_ttfa_row'),
          label: s.benchmarkTtfaLabel,
          value: ttfaValue,
          pal: pal,
        ),
        Divider(height: 1, thickness: 0.8, color: hairline),
        BenchmarkMetricRow(
          rowKey: const Key('benchmark_backend_row'),
          label: s.benchmarkBackendLabel,
          value: _backendLabel(record.htpActive, s),
          pal: pal,
        ),
        Divider(height: 1, thickness: 0.8, color: hairline),
      ],
    );
  }
}
