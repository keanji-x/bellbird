import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import '../models/model_benchmark.dart';
import '../models/model_capabilities.dart';
import '../models/model_catalog.dart';
import '../models/model_guide_info.dart';
import '../models/voice_models.dart';
import '../services/tts_platform_channel.dart';
import '../theme/morandi_palettes.dart';
import '../widgets/player_symbol.dart';
import '../widgets/sheet_container.dart';

class _BenchmarkModelOption {
  const _BenchmarkModelOption({
    required this.modelName,
    required this.sourceKey,
    required this.isActive,
    this.localFileStamp,
    this.displayLabel,
    this.selectTarget,
  });

  final String modelName;
  final String sourceKey;
  final bool isActive;
  final String? localFileStamp;
  final String? displayLabel;
  final String? selectTarget;

  String get key => ModelBenchmarkRecord.recordKey(sourceKey, modelName);
  String get identityKey {
    final stamp = localFileStamp?.trim() ?? '';
    if (sourceKey == 'private_files' && stamp.isNotEmpty) {
      return '$key#$stamp';
    }
    return key;
  }
  String get label =>
      (displayLabel != null && displayLabel!.isNotEmpty)
          ? displayLabel!
          : modelName;
}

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
  static const Color _smoothColor = Color(0xFFB4E4C9);
  static const Color _marginalColor = Color(0xFFF0D1A0);
  static const Color _slowColor = Color(0xFFF3B6A5);

  late EngineStatus _engineStatus;
  ModelBenchmarkRecord? _record;
  Map<String, ModelBenchmarkRecord> _savedBenchmarks = const {};
  List<InstalledLocalModel> _localModels = const [];
  List<_BenchmarkModelOption> _options = const [];
  late String _selectedModelName;
  late String _selectedSourceKey;
  String? _selectedLocalFileStamp;
  bool _running = false;
  bool _switching = false;
  String? _errorCode;

  @override
  void initState() {
    super.initState();
    _engineStatus = widget.engineStatus;
    _record = widget.initialRecord;
    _selectedModelName = (widget.initialModelName ??
            widget.initialRecord?.modelName ??
            _engineStatus.modelName)
        .trim();
    _selectedSourceKey = (widget.initialModelSourceKey ??
            widget.initialRecord?.modelSourceKey ??
            _engineStatus.modelSourceKey)
        .trim();
    final explicitStamp = widget.initialTargetLocalFileStamp?.trim();
    if (explicitStamp != null && explicitStamp.isNotEmpty) {
      _selectedLocalFileStamp = explicitStamp;
    } else if (_selectedSourceKey == 'private_files' &&
        _engineStatus.ready &&
        _engineStatus.modelSourceKey.trim() == 'private_files' &&
        _engineStatus.modelName.trim() == _selectedModelName &&
        _engineStatus.localFileStamp.isNotEmpty) {
      _selectedLocalFileStamp = _engineStatus.localFileStamp;
    }
    if (_record != null) {
      _savedBenchmarks = {_record!.modelKey: _record!};
    }
    _options = _buildOptions(const []);
    unawaited(_hydrateModelsAndBenchmarks());
  }

  List<_BenchmarkModelOption> _buildOptions(List<InstalledLocalModel> local) {
    final opts = <_BenchmarkModelOption>[];
    final seen = <String>{};
    final activeName = _engineStatus.modelName.trim();
    final activeSource = _engineStatus.modelSourceKey.trim();

    if (_engineStatus.ready && activeName.isNotEmpty) {
      final matchingPack = local
          .where((item) => item.isBbpack && item.matchesActiveEngine(_engineStatus))
          .firstOrNull;
      final activeOpt = _BenchmarkModelOption(
        modelName: activeName,
        sourceKey: activeSource,
        isActive: true,
        localFileStamp: activeSource == 'private_files' &&
                _engineStatus.localFileStamp.isNotEmpty
            ? _engineStatus.localFileStamp
            : null,
        displayLabel: matchingPack?.packId,
        selectTarget: matchingPack?.fileName,
      );
      opts.add(activeOpt);
      seen.add(activeOpt.identityKey);
    }
    for (final item in local) {
      if (item.isBbpack) {
        if (!item.compatible) continue;
        final exactSource = item.sourceKey?.trim() ?? '';
        if (exactSource.isEmpty) continue;
        final isActive = item.matchesActiveEngine(_engineStatus);
        final opt = _BenchmarkModelOption(
          modelName: item.effectiveModelName,
          sourceKey: exactSource,
          isActive: isActive,
          displayLabel: item.packId,
          selectTarget: item.fileName,
        );
        if (seen.add(opt.identityKey)) {
          opts.add(opt);
        }
      } else {
        final isActive = item.matchesActiveEngine(_engineStatus);
        final opt = _BenchmarkModelOption(
          modelName: item.fileName,
          sourceKey: 'private_files',
          isActive: isActive,
          localFileStamp: item.localFileStamp,
          selectTarget: item.fileName,
        );
        if (seen.add(opt.identityKey)) {
          opts.add(opt);
        }
      }
    }
    if (_selectedModelName.isNotEmpty) {
      final fallbackOpt = _BenchmarkModelOption(
        modelName: _selectedModelName,
        sourceKey: _selectedSourceKey,
        isActive: _isActiveTarget(
          _selectedSourceKey,
          _selectedModelName,
          localFileStamp: _selectedLocalFileStamp,
        ),
        localFileStamp: _selectedLocalFileStamp,
        selectTarget: _selectedSourceKey == 'private_files'
            ? _selectedModelName
            : null,
      );
      if (seen.add(fallbackOpt.identityKey)) {
        opts.add(fallbackOpt);
      }
    }
    return opts;
  }

  bool _isActiveTarget(
    String sourceKey,
    String modelName, {
    String? localFileStamp,
  }) {
    if (!_engineStatus.ready) return false;
    final activeName = _engineStatus.modelName.trim();
    if (activeName.isEmpty || modelName.isEmpty) return false;
    if (_engineStatus.modelSourceKey.trim() != sourceKey.trim() ||
        activeName != modelName.trim()) {
      return false;
    }
    if (sourceKey.trim() == 'private_files') {
      final targetStamp = localFileStamp?.trim() ?? '';
      final activeStamp = _engineStatus.localFileStamp.trim();
      if (targetStamp.isNotEmpty && activeStamp.isNotEmpty) {
        return targetStamp == activeStamp;
      }
    }
    return true;
  }

  String? _selectedSwitchTarget() {
    final selectedKey = ModelBenchmarkRecord.recordKey(
      _selectedSourceKey,
      _selectedModelName,
    );
    for (final opt in _options) {
      if (opt.key == selectedKey && opt.selectTarget != null) {
        return opt.selectTarget;
      }
    }
    if (_selectedSourceKey == 'private_files' &&
        _selectedModelName.isNotEmpty) {
      return _selectedModelName;
    }
    if (_selectedSourceKey.startsWith('bbpack:')) {
      final parts = _selectedSourceKey.split(':');
      if (parts.length >= 2 && parts[1].isNotEmpty) {
        return parts[1];
      }
    }
    return null;
  }

  bool get _isSelectedModelActive =>
      _selectedModelName.isEmpty ||
      _isActiveTarget(
        _selectedSourceKey,
        _selectedModelName,
        localFileStamp: _selectedLocalFileStamp,
      );

  bool get _isMusicSelected {
    if (_isSelectedModelActive) {
      return ModelCapabilities.resolve(
            status: _engineStatus,
            voiceCount: 0,
          ).modality ==
          ModelModality.music;
    }
    // For inactive saved benchmarks, resolve modality strictly via catalog
    // capabilities (zero hardcoded model IDs).
    final catalog = ModelCatalog.active;
    if (catalog.models.isEmpty) return false;
    final candidateIds = <String>{};
    for (final item in _localModels) {
      if (item.isBbpack &&
          item.sourceKey?.trim() == _selectedSourceKey.trim() &&
          item.effectiveModelName == _selectedModelName.trim()) {
        final modelId = item.modelId?.trim();
        if (modelId != null && modelId.isNotEmpty) candidateIds.add(modelId);
        final packId = item.packId?.trim();
        if (packId != null && packId.isNotEmpty) candidateIds.add(packId);
      }
    }
    if (_selectedSourceKey.startsWith('bbpack:')) {
      final parts = _selectedSourceKey.split(':');
      if (parts.length >= 2 && parts[1].isNotEmpty) {
        candidateIds.add(parts[1]);
      }
    }
    for (final entry in catalog.models) {
      if (candidateIds.contains(entry.id) &&
          entry.capabilities.contains(ModelCapability.musicGeneration)) {
        return true;
      }
    }
    return false;
  }

  BenchmarkTier _effectiveTier(double rtf) {
    if (!_isMusicSelected) return BenchmarkTier.fromRtf(rtf);
    if (rtf <= 0.70) return BenchmarkTier.smooth;
    if (rtf <= 1.0) return BenchmarkTier.marginal;
    return BenchmarkTier.slow;
  }

  Future<void> _hydrateModelsAndBenchmarks() async {
    final (local, saved) = await (
      widget.bridge.listInstalledLocalModels(),
      widget.bridge.getModelBenchmarks(),
    ).wait;
    if (!mounted) return;
    final merged = <String, ModelBenchmarkRecord>{
      ...saved,
      ..._savedBenchmarks,
    };
    if (_record != null) {
      merged[_record!.modelKey] = _record!;
    }
    _savedBenchmarks = merged;
    final nextOptions = _buildOptions(local);
    final selectedKey = _selectedModelName.isEmpty
        ? ''
        : ModelBenchmarkRecord.recordKey(_selectedSourceKey, _selectedModelName);
    setState(() {
      _localModels = local;
      _savedBenchmarks = merged;
      _options = nextOptions;
      if (selectedKey.isNotEmpty && merged.containsKey(selectedKey)) {
        _record = merged[selectedKey];
      }
    });
  }

  String _chipMeta() {
    final record = _record;
    final code = (record?.chipCode.isNotEmpty == true)
        ? record!.chipCode
        : widget.guide.displaySocCode.trim();
    final arch = (record?.hexagonArch.isNotEmpty == true)
        ? record!.hexagonArch
        : widget.guide.hexagonArch.trim();
    return [if (code.isNotEmpty) code, if (arch.isNotEmpty) arch].join(' · ');
  }

  String _activeModelName(AppStrings s) {
    final selectedKey = ModelBenchmarkRecord.recordKey(
      _selectedSourceKey,
      _selectedModelName,
    );
    for (final opt in _options) {
      if (opt.key == selectedKey &&
          opt.displayLabel != null &&
          opt.displayLabel!.isNotEmpty) {
        return opt.displayLabel!;
      }
    }
    if (_selectedModelName.isNotEmpty) return _selectedModelName;
    final recName = _record?.modelName.trim();
    if (recName != null && recName.isNotEmpty) return recName;
    final statusName = _engineStatus.modelName.trim();
    if (statusName.isNotEmpty) return statusName;
    return s.benchmarkNoModelLabel;
  }

  Future<void> _pickModelToBenchmark() async {
    if (_running || _switching || _options.length <= 1) return;
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final selectedIdentityKey = _BenchmarkModelOption(
      modelName: _selectedModelName,
      sourceKey: _selectedSourceKey,
      isActive: false,
      localFileStamp: _selectedLocalFileStamp,
    ).identityKey;
    final picked = await showModalBottomSheet<_BenchmarkModelOption>(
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
              for (final opt in _options)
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
                    '${_savedBenchmarks[opt.key] != null ? 'RTF ${_savedBenchmarks[opt.key]!.rtf.toStringAsFixed(3)} · ${_tierLabel(_savedBenchmarks[opt.key]!.tier, s)}' : s.benchmarkNotTested}',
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
    if (!mounted || picked == null) return;
    setState(() {
      _selectedModelName = picked.modelName;
      _selectedSourceKey = picked.sourceKey;
      _selectedLocalFileStamp = picked.localFileStamp;
      _record = _savedBenchmarks[picked.key];
      _errorCode = null;
    });
  }

  Future<void> _switchToSelectedModel() async {
    final switchTarget = _selectedSwitchTarget();
    if (_switching || _running || switchTarget == null || switchTarget.isEmpty) {
      return;
    }
    final targetName = _selectedModelName;
    if (targetName.isEmpty) return;
    final onModelChanged = widget.onModelChanged;
    HapticFeedback.selectionClick();
    setState(() => _switching = true);
    var shouldStartBenchmark = false;
    try {
      ModelSelectResult result;
      try {
        result = await widget.bridge.selectLocalModel(fileName: switchTarget);
      } catch (_) {
        result = const ModelSelectResult(ok: false, code: 'FAILED');
      }
      // Notify parent even if BenchmarkPage was popped while switching or reload fell back.
      await onModelChanged?.call();
      if (!mounted) return;
      final s = AppStrings.of(context);
      final expectedSource = _selectedSourceKey.trim();
      EngineStatus? actualStatus;
      try {
        actualStatus = await widget.bridge.getEngineStatus();
      } catch (_) {
        actualStatus = null;
      }
      if (!mounted) return;
      if (actualStatus != null) {
        final refreshed = actualStatus;
        setState(() {
          _engineStatus = refreshed;
          _options = _buildOptions(_localModels);
        });
      }
      if (result.ok && result.initialized && !result.requiresRestart) {
        final expectedStamp = _selectedLocalFileStamp?.trim() ?? '';
        final actualStamp = actualStatus?.localFileStamp.trim() ?? '';
        final stampOk = expectedSource != 'private_files' ||
            expectedStamp.isEmpty ||
            actualStamp.isEmpty ||
            expectedStamp == actualStamp;
        final verified = actualStatus != null &&
            actualStatus.ready &&
            actualStatus.modelSourceKey.trim() == expectedSource &&
            actualStatus.modelName.trim() == targetName &&
            stampOk;
        if (!verified) {
          ScaffoldMessenger.of(context)
            ..hideCurrentSnackBar()
            ..showSnackBar(SnackBar(content: Text(s.modelSelectedRestartSnack)));
          return;
        }
        shouldStartBenchmark = true;
      } else if (result.ok) {
        ScaffoldMessenger.of(context)
          ..hideCurrentSnackBar()
          ..showSnackBar(
            SnackBar(
              content: Text(
                result.requiresRestart
                    ? s.modelSelectedRestartSnack
                    : s.modelSavedNeedsRestartSnack,
              ),
            ),
          );
      } else {
        ScaffoldMessenger.of(context)
          ..hideCurrentSnackBar()
          ..showSnackBar(SnackBar(content: Text(s.modelSelectFailedSnack)));
      }
    } finally {
      if (mounted) setState(() => _switching = false);
    }
    if (shouldStartBenchmark && mounted) {
      await _startBenchmark();
    }
  }

  Color _tierColor(BenchmarkTier tier) => switch (tier) {
    BenchmarkTier.smooth => _smoothColor,
    BenchmarkTier.marginal => _marginalColor,
    BenchmarkTier.slow => _slowColor,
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

  Future<void> _startBenchmark() async {
    if (_running || _switching) return;
    HapticFeedback.selectionClick();
    setState(() {
      _running = true;
      _errorCode = null;
    });
    ModelBenchmarkRunResult result = const ModelBenchmarkRunResult(
      ok: false,
      code: 'FAILED',
    );
    try {
      result = await widget.bridge.runModelBenchmark();
    } catch (_) {
      result = const ModelBenchmarkRunResult(ok: false, code: 'FAILED');
    } finally {
      if (mounted) {
        setState(() {
          _running = false;
          if (result.ok && result.record != null) {
            final rec = result.record!;
            _record = rec;
            _selectedModelName = rec.modelName;
            _selectedSourceKey = rec.modelSourceKey;
            _savedBenchmarks = {..._savedBenchmarks, rec.modelKey: rec};
            _errorCode = null;
          } else {
            _errorCode = result.code ?? 'FAILED';
          }
        });
      }
    }
  }

  Future<void> _copySummary() async {
    final record = _record;
    if (record == null) return;
    final s = AppStrings.of(context);
    final summary = record.formatCopySummary(isZh: s.isZh);
    await Clipboard.setData(ClipboardData(text: summary));
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(s.benchmarkCopiedSnack)));
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final hairline = pal.ink.withValues(alpha: 0.12);
    final chip = _chipMeta();
    final modelName = _activeModelName(s);
    final record = _record;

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
                _buildTopBar(s, pal, chip),
                Expanded(
                  child: SingleChildScrollView(
                    padding: const EdgeInsets.fromLTRB(22, 6, 22, 16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Align(
                          alignment: Alignment.centerLeft,
                          child: _ModelPill(
                            modelName: modelName,
                            symbol: _isMusicSelected
                                ? PlayerSymbol.music
                                : PlayerSymbol.broadcast,
                            pal: pal,
                            hairline: hairline,
                            onTap: _options.length > 1
                                ? _pickModelToBenchmark
                                : null,
                          ),
                        ),
                        if (!_isSelectedModelActive &&
                            _selectedModelName.isNotEmpty) ...[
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
                          _buildIdleBody(s, pal, hairline)
                        else
                          _buildResultBody(record, s, pal, hairline),
                        if (_errorCode != null) ...[
                          const SizedBox(height: 16),
                          Text(
                            _errorMessage(_errorCode!, s),
                            key: const Key('benchmark_error_text'),
                            style: const TextStyle(
                              color: _slowColor,
                              fontSize: 13,
                              height: 1.4,
                            ),
                          ),
                        ],
                      ],
                    ),
                  ),
                ),
                _buildFooter(record, s, pal, hairline),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildTopBar(AppStrings s, MorandiPalette pal, String chip) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(8, 8, 16, 4),
      child: Row(
        children: [
          IconButton(
            key: const Key('benchmark_back_btn'),
            tooltip: s.backTooltip,
            onPressed: () => Navigator.of(context).pop(_record),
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
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final isMusic = _isMusicSelected;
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
          style: TextStyle(
            color: pal.inkSecondary,
            fontSize: 14,
            height: 1.5,
          ),
        ),
        const SizedBox(height: 28),
        Divider(height: 1, thickness: 0.8, color: hairline),
        _CriteriaRow(
          dotColor: _smoothColor,
          label: s.benchmarkTierSmooth,
          range: isMusic ? '≤ 0.7' : '< 0.8',
          description: isMusic
              ? s.benchmarkMusicTierSmoothDesc
              : s.benchmarkTierSmoothDesc,
          pal: pal,
        ),
        Divider(height: 1, thickness: 0.8, color: hairline),
        _CriteriaRow(
          dotColor: _marginalColor,
          label: s.benchmarkTierMarginal,
          range: isMusic ? '0.7 – 1.0' : '0.8 – 1.0',
          description: isMusic
              ? s.benchmarkMusicTierMarginalDesc
              : s.benchmarkTierMarginalDesc,
          pal: pal,
        ),
        Divider(height: 1, thickness: 0.8, color: hairline),
        _CriteriaRow(
          dotColor: _slowColor,
          label: s.benchmarkTierSlow,
          range: '> 1.0',
          description: isMusic
              ? s.benchmarkMusicTierSlowDesc
              : s.benchmarkTierSlowDesc,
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
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final isMusic = _isMusicSelected;
    final tier = _effectiveTier(record.rtf);
    final verdictColor = _tierColor(tier);
    final verdictLabel = _tierLabel(tier, s);
    final rtfText = record.rtf.toStringAsFixed(3);
    final ttfaValue = record.firstPcmMs != null ? '${record.firstPcmMs} ms' : '--';
    final backendValue = _backendLabel(record.htpActive, s);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Semantics(
          liveRegion: true,
          child: Text(
            verdictLabel,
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
          style: TextStyle(
            color: pal.inkSecondary,
            fontSize: 13.5,
            height: 1.45,
          ),
        ),
        const SizedBox(height: 28),
        _RtfRuler(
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
        _MetricRow(
          rowKey: const Key('benchmark_ttfa_row'),
          label: s.benchmarkTtfaLabel,
          value: ttfaValue,
          pal: pal,
        ),
        Divider(height: 1, thickness: 0.8, color: hairline),
        _MetricRow(
          rowKey: const Key('benchmark_backend_row'),
          label: s.benchmarkBackendLabel,
          value: backendValue,
          pal: pal,
        ),
        Divider(height: 1, thickness: 0.8, color: hairline),
      ],
    );
  }

  Widget _buildFooter(
    ModelBenchmarkRecord? record,
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    if (!_isSelectedModelActive && _selectedSwitchTarget() != null) {
      final switchBtn = FilledButton(
        key: const Key('benchmark_switch_model_btn'),
        onPressed: (_switching || _running) ? null : _switchToSelectedModel,
        style: FilledButton.styleFrom(
          backgroundColor: pal.accent,
          foregroundColor: pal.surfaceBottom,
          minimumSize: const Size(double.infinity, 48),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
          ),
        ),
        child: Text(
          s.benchmarkSwitchToModelBtn,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: const TextStyle(
            fontSize: 14.5,
            fontWeight: FontWeight.w600,
          ),
        ),
      );
      if (record == null) {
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
                onPressed: (_switching || _running) ? null : _copySummary,
                style: OutlinedButton.styleFrom(
                  foregroundColor: pal.ink,
                  side: BorderSide(color: hairline, width: 1.0),
                  minimumSize: const Size(0, 48),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12),
                  ),
                ),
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

    if (record == null) {
      return Padding(
        padding: const EdgeInsets.fromLTRB(22, 10, 22, 18),
        child: FilledButton(
          key: const Key('benchmark_start_btn'),
          onPressed: _running ? null : _startBenchmark,
          style: FilledButton.styleFrom(
            backgroundColor: pal.accent,
            foregroundColor: pal.surfaceBottom,
            disabledBackgroundColor: pal.accent.withValues(alpha: 0.45),
            disabledForegroundColor: pal.surfaceBottom.withValues(alpha: 0.85),
            minimumSize: const Size(double.infinity, 48),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(12),
            ),
          ),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              if (_running) ...[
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
                _running ? s.benchmarkRunning : s.benchmarkStartBtn,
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
              onPressed: _running ? null : _startBenchmark,
              style: OutlinedButton.styleFrom(
                foregroundColor: pal.ink,
                side: BorderSide(color: hairline, width: 1.0),
                minimumSize: const Size(0, 48),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
              ),
              child: Text(
                _running ? s.benchmarkRunning : s.benchmarkRerunBtn,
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
              onPressed: _running ? null : _copySummary,
              style: FilledButton.styleFrom(
                backgroundColor: pal.accent,
                foregroundColor: pal.surfaceBottom,
                minimumSize: const Size(0, 48),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
              ),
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

class _ModelPill extends StatelessWidget {
  const _ModelPill({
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

class _CriteriaRow extends StatelessWidget {
  const _CriteriaRow({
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

class _RtfRuler extends StatelessWidget {
  const _RtfRuler({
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
                      style: captionStyle.copyWith(color: _BenchmarkPageState._smoothColor),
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
                      style: captionStyle.copyWith(color: _BenchmarkPageState._marginalColor),
                    ),
                  ),
                  Positioned(
                    right: 0,
                    child: Text(
                      slowLabel,
                      style: captionStyle.copyWith(color: _BenchmarkPageState._slowColor),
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

class _MetricRow extends StatelessWidget {
  const _MetricRow({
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
