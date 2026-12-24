import 'dart:async';

import 'package:flutter/foundation.dart';

import '../../core/platform/models/model_benchmark.dart';
import '../../core/capabilities/model_capabilities.dart';
import '../models/model_catalog.dart';
import '../../core/platform/models/model_guide_info.dart';
import '../models/model_identity.dart';
import '../../core/platform/voice_models.dart';
import '../../core/platform/tts_platform_channel.dart';

/// Selectable local or active model entry shown on `BenchmarkPage`.
class BenchmarkModelOption {
  const BenchmarkModelOption({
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

  String get identityKey => modelIdentityKey(
    recordKey: key,
    sourceKey: sourceKey,
    localFileStamp: localFileStamp,
  );

  String get label =>
      (displayLabel != null && displayLabel!.isNotEmpty)
          ? displayLabel!
          : modelName;
}

/// Outcome returned by [BenchmarkController.switchToSelectedModel] so the UI
/// layer can present the matching feedback snackbar without embedding switch
/// orchestration in widget state.
enum BenchmarkSwitchOutcome {
  ignored,
  readyToBenchmark,
  restartRequired,
  savedNeedsRestart,
  failed,
}

/// Owns all benchmark page state and asynchronous orchestration: installed
/// model hydration, active/music resolution, model switching, and benchmark
/// execution.
class BenchmarkController extends ChangeNotifier {
  BenchmarkController({
    required this._bridge,
    required this._guide,
    required this._engineStatus,
    this.initialModelName,
    this.initialModelSourceKey,
    this.initialRecord,
    this.initialTargetLocalFileStamp,
    this._onModelChanged,
  }) : _record = initialRecord {
    _selectedModelName = (initialModelName ??
            initialRecord?.modelName ??
            _engineStatus.modelName)
        .trim();
    _selectedSourceKey = (initialModelSourceKey ??
            initialRecord?.modelSourceKey ??
            _engineStatus.modelSourceKey)
        .trim();
    final explicitStamp = initialTargetLocalFileStamp?.trim();
    if (explicitStamp != null && explicitStamp.isNotEmpty) {
      _selectedLocalFileStamp = explicitStamp;
    } else if (_selectedSourceKey == privateFilesSourceKey &&
        _engineStatus.ready &&
        _engineStatus.modelSourceKey.trim() == privateFilesSourceKey &&
        _engineStatus.modelName.trim() == _selectedModelName &&
        _engineStatus.localFileStamp.isNotEmpty) {
      _selectedLocalFileStamp = _engineStatus.localFileStamp;
    }
    if (_record != null) {
      _savedBenchmarks = {_record!.modelKey: _record!};
    }
    _options = _buildOptions(const []);
  }

  VoicePlatformBridge _bridge;
  DeviceModelGuideInfo _guide;
  final String? initialModelName;
  final String? initialModelSourceKey;
  final ModelBenchmarkRecord? initialRecord;
  final String? initialTargetLocalFileStamp;
  Future<void> Function()? _onModelChanged;

  VoicePlatformBridge get bridge => _bridge;
  DeviceModelGuideInfo get guide => _guide;
  Future<void> Function()? get onModelChanged => _onModelChanged;

  EngineStatus _engineStatus;
  ModelBenchmarkRecord? _record;
  Map<String, ModelBenchmarkRecord> _savedBenchmarks = const {};
  List<InstalledLocalModel> _localModels = const [];
  List<BenchmarkModelOption> _options = const [];
  late String _selectedModelName;
  late String _selectedSourceKey;
  String? _selectedLocalFileStamp;
  bool _running = false;
  bool _switching = false;
  String? _errorCode;
  int _hydrateGen = 0;
  bool _disposed = false;

  /// Syncs updated widget parameters (`bridge`, `guide`, `onModelChanged`) from
  /// `didUpdateWidget` so reused page states never keep stale instances.
  void updateWidgetConfig({
    required VoicePlatformBridge bridge,
    required DeviceModelGuideInfo guide,
    required Future<void> Function()? onModelChanged,
  }) {
    final bridgeChanged = !identical(bridge, _bridge);
    final guideChanged = guide != _guide;
    _bridge = bridge;
    _guide = guide;
    _onModelChanged = onModelChanged;
    if (bridgeChanged) {
      unawaited(hydrateModelsAndBenchmarks());
    }
    if (bridgeChanged || guideChanged) {
      _notify();
    }
  }

  EngineStatus get engineStatus => _engineStatus;
  ModelBenchmarkRecord? get record => _record;
  Map<String, ModelBenchmarkRecord> get savedBenchmarks => _savedBenchmarks;
  List<InstalledLocalModel> get localModels => _localModels;
  List<BenchmarkModelOption> get options => _options;
  String get selectedModelName => _selectedModelName;
  String get selectedSourceKey => _selectedSourceKey;
  String? get selectedLocalFileStamp => _selectedLocalFileStamp;
  bool get running => _running;
  bool get switching => _switching;
  String? get errorCode => _errorCode;
  bool get isDisposed => _disposed;

  String get selectedIdentityKey => BenchmarkModelOption(
    modelName: _selectedModelName,
    sourceKey: _selectedSourceKey,
    isActive: false,
    localFileStamp: _selectedLocalFileStamp,
  ).identityKey;

  /// Loads installed local models and persisted benchmark records.
  void startHydration() {
    unawaited(hydrateModelsAndBenchmarks());
  }

  @override
  void dispose() {
    _disposed = true;
    super.dispose();
  }

  void _notify() {
    if (!_disposed) {
      notifyListeners();
    }
  }

  List<BenchmarkModelOption> _buildOptions(List<InstalledLocalModel> local) {
    final opts = <BenchmarkModelOption>[];
    final seen = <String>{};
    final activeName = _engineStatus.modelName.trim();
    final activeSource = _engineStatus.modelSourceKey.trim();

    if (_engineStatus.ready && activeName.isNotEmpty) {
      final matchingPack = local
          .where((item) => item.isBbpack && item.matchesActiveEngine(_engineStatus))
          .firstOrNull;
      final activeOpt = BenchmarkModelOption(
        modelName: activeName,
        sourceKey: activeSource,
        isActive: true,
        localFileStamp: activeSource == privateFilesSourceKey &&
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
        final opt = BenchmarkModelOption(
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
        final opt = BenchmarkModelOption(
          modelName: item.fileName,
          sourceKey: privateFilesSourceKey,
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
      final fallbackOpt = BenchmarkModelOption(
        modelName: _selectedModelName,
        sourceKey: _selectedSourceKey,
        isActive: _isActiveTarget(
          _selectedSourceKey,
          _selectedModelName,
          localFileStamp: _selectedLocalFileStamp,
        ),
        localFileStamp: _selectedLocalFileStamp,
        selectTarget: _selectedSourceKey == privateFilesSourceKey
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
  }) => isSameModelTarget(
    engineReady: _engineStatus.ready,
    activeSourceKey: _engineStatus.modelSourceKey,
    activeModelName: _engineStatus.modelName,
    activeLocalFileStamp: _engineStatus.localFileStamp,
    targetSourceKey: sourceKey,
    targetModelName: modelName,
    targetLocalFileStamp: localFileStamp,
  );

  String? get selectedSwitchTarget {
    final selectedKey = ModelBenchmarkRecord.recordKey(
      _selectedSourceKey,
      _selectedModelName,
    );
    for (final opt in _options) {
      if (opt.key == selectedKey && opt.selectTarget != null) {
        return opt.selectTarget;
      }
    }
    if (_selectedSourceKey == privateFilesSourceKey &&
        _selectedModelName.isNotEmpty) {
      return _selectedModelName;
    }
    return parseBbpackPackId(_selectedSourceKey);
  }

  bool get isSelectedModelActive =>
      _selectedModelName.isEmpty ||
      _isActiveTarget(
        _selectedSourceKey,
        _selectedModelName,
        localFileStamp: _selectedLocalFileStamp,
      );

  bool get isMusicSelected {
    if (isSelectedModelActive) {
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
    final matchingIds = <String?>[];
    for (final item in _localModels) {
      if (item.isBbpack &&
          item.sourceKey?.trim() == _selectedSourceKey.trim() &&
          item.effectiveModelName == _selectedModelName.trim()) {
        matchingIds.add(item.modelId);
        matchingIds.add(item.packId);
      }
    }
    final candidateIds = collectBbpackCandidateIds(
      selectedSourceKey: _selectedSourceKey,
      extraCandidateIds: matchingIds,
    );
    for (final entry in catalog.models) {
      if (candidateIds.contains(entry.id) &&
          entry.capabilities.contains(ModelCapability.musicGeneration)) {
        return true;
      }
    }
    return false;
  }

  BenchmarkTier effectiveTier(double rtf) {
    if (!isMusicSelected) return BenchmarkTier.fromRtf(rtf);
    if (rtf <= 0.70) return BenchmarkTier.smooth;
    if (rtf <= 1.0) return BenchmarkTier.marginal;
    return BenchmarkTier.slow;
  }

  String chipMeta() {
    final record = _record;
    final code = (record?.chipCode.isNotEmpty == true)
        ? record!.chipCode
        : guide.displaySocCode.trim();
    final arch = (record?.hexagonArch.isNotEmpty == true)
        ? record!.hexagonArch
        : guide.hexagonArch.trim();
    return [if (code.isNotEmpty) code, if (arch.isNotEmpty) arch].join(' · ');
  }

  String activeModelName(String fallbackLabel) {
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
    return fallbackLabel;
  }

  void selectOption(BenchmarkModelOption option) {
    if (_disposed) return;
    _selectedModelName = option.modelName;
    _selectedSourceKey = option.sourceKey;
    _selectedLocalFileStamp = option.localFileStamp;
    _record = _savedBenchmarks[option.key];
    _errorCode = null;
    notifyListeners();
  }

  Future<void> hydrateModelsAndBenchmarks() async {
    final gen = ++_hydrateGen;
    final (local, saved) = await (
      bridge.listInstalledLocalModels(),
      bridge.getModelBenchmarks(),
    ).wait;
    if (_disposed || gen != _hydrateGen) return;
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
    _localModels = local;
    _options = nextOptions;
    if (selectedKey.isNotEmpty && merged.containsKey(selectedKey)) {
      _record = merged[selectedKey];
    }
    notifyListeners();
  }

  Future<BenchmarkSwitchOutcome> switchToSelectedModel() async {
    final switchTarget = selectedSwitchTarget;
    if (_switching || _running || switchTarget == null || switchTarget.isEmpty) {
      return BenchmarkSwitchOutcome.ignored;
    }
    final targetName = _selectedModelName;
    if (targetName.isEmpty) return BenchmarkSwitchOutcome.ignored;
    final callback = onModelChanged;
    _switching = true;
    _notify();
    try {
      ModelSelectResult result;
      try {
        result = await bridge.selectLocalModel(fileName: switchTarget);
      } catch (_) {
        result = const ModelSelectResult(ok: false, code: 'FAILED');
      }
      // Notify parent even if BenchmarkPage was popped while switching or reload fell back.
      await callback?.call();
      if (_disposed) return BenchmarkSwitchOutcome.ignored;
      final expectedSource = _selectedSourceKey.trim();
      EngineStatus? actualStatus;
      try {
        actualStatus = await bridge.getEngineStatus();
      } catch (_) {
        actualStatus = null;
      }
      if (_disposed) return BenchmarkSwitchOutcome.ignored;
      if (actualStatus != null) {
        _engineStatus = actualStatus;
        _options = _buildOptions(_localModels);
        notifyListeners();
      }
      if (result.ok && result.initialized && !result.requiresRestart) {
        final verified = actualStatus != null &&
            isSameModelTarget(
              engineReady: actualStatus.ready,
              activeSourceKey: actualStatus.modelSourceKey,
              activeModelName: actualStatus.modelName,
              activeLocalFileStamp: actualStatus.localFileStamp,
              targetSourceKey: expectedSource,
              targetModelName: targetName,
              targetLocalFileStamp: _selectedLocalFileStamp,
            );
        if (!verified) {
          return BenchmarkSwitchOutcome.restartRequired;
        }
        return BenchmarkSwitchOutcome.readyToBenchmark;
      }
      if (result.ok) {
        return result.requiresRestart
            ? BenchmarkSwitchOutcome.restartRequired
            : BenchmarkSwitchOutcome.savedNeedsRestart;
      }
      return BenchmarkSwitchOutcome.failed;
    } finally {
      _switching = false;
      _notify();
    }
  }

  Future<void> startBenchmark() async {
    if (_running || _switching || _disposed) return;
    _running = true;
    _errorCode = null;
    notifyListeners();
    ModelBenchmarkRunResult result = const ModelBenchmarkRunResult(
      ok: false,
      code: 'FAILED',
    );
    try {
      result = await bridge.runModelBenchmark();
    } catch (_) {
      result = const ModelBenchmarkRunResult(ok: false, code: 'FAILED');
    } finally {
      if (!_disposed) {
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
        notifyListeners();
      }
    }
  }
}
