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
import 'benchmark_page.dart';

enum _ModelSource { cn, intl, local }

const String _modelScopeCnResolveBase =
    'https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/';

/// Resolves the best downloadable catalog target for [guide].
///
/// - Qualcomm devices with a non-empty `hexagonArch` strictly match
///   `entry.targets[hexagonArch]` and never fall back to `litert_npu`.
/// - Non-Qualcomm devices eligible for LiteRT (`guide.isLiteRtEligible`) match
///   `entry.targets['litert_npu']`.
@visibleForTesting
ModelTargetArtifact? resolveCatalogTargetForDevice(
  ModelCatalogEntry? entry,
  DeviceModelGuideInfo guide,
) {
  if (entry == null) return null;
  final arch = guide.hexagonArch.trim();
  if (arch.isNotEmpty) {
    return entry.targets[arch];
  }
  if (guide.isLiteRtEligible) {
    return entry.targets['litert_npu'];
  }
  return null;
}

/// v4 cardless functionalist model selection page.
///
/// Serves both:
/// - **Onboarding mode** (`onboarding: true`): full-screen entry when no model
///   is ready (no `VoiceHeader`, no dead `PlayerControls`).
/// - **Manage mode** (`onboarding: false`): opened from `ReadingSettingsSheet`
///   to view/select installed local models, import `.qtts` folders, or acquire models.
class ModelSelectionPage extends StatefulWidget {
  const ModelSelectionPage({
    super.key,
    required this.bridge,
    required this.palette,
    required this.guide,
    required this.engineStatus,
    this.onboarding = true,
    this.rechecking = false,
    this.onRecheck,
    this.onModelReady,
    this.onOpenSettings,
  });

  final VoicePlatformBridge bridge;
  final MorandiPalette palette;
  final DeviceModelGuideInfo guide;
  final EngineStatus engineStatus;
  final bool onboarding;
  final bool rechecking;
  final Future<void> Function()? onRecheck;
  final Future<void> Function()? onModelReady;
  final VoidCallback? onOpenSettings;

  @override
  State<ModelSelectionPage> createState() => _ModelSelectionPageState();

  /// Resets cross-instance download tracking caches for isolated widget tests.
  @visibleForTesting
  static void resetDownloadTrackingForTest() {
    _ModelSelectionPageState._notifiedReadyRequestIds.clear();
    _ModelSelectionPageState._abortedRequestIds.clear();
  }
}

class _ModelSelectionPageState extends State<ModelSelectionPage> {
  // Isolate-wide monotonic request ID so recreated page instances never collide.
  static int _nextDownloadRequestId = 1;
  static const int _maxTrackedDownloadIds = 64;
  static final Set<int> _notifiedReadyRequestIds = <int>{};
  static final Set<int> _abortedRequestIds = <int>{};

  static bool _claimReadyNotification(int? requestId) {
    if (requestId == null) return true;
    if (_abortedRequestIds.contains(requestId) ||
        _notifiedReadyRequestIds.contains(requestId)) {
      return false;
    }
    _notifiedReadyRequestIds.add(requestId);
    while (_notifiedReadyRequestIds.length > _maxTrackedDownloadIds) {
      _notifiedReadyRequestIds.remove(_notifiedReadyRequestIds.first);
    }
    return true;
  }

  static void _recordAbortedRequestId(int requestId) {
    _abortedRequestIds.add(requestId);
    while (_abortedRequestIds.length > _maxTrackedDownloadIds) {
      _abortedRequestIds.remove(_abortedRequestIds.first);
    }
  }

  ModelCatalog _bundledCatalog = ModelCatalog.bundled;
  ModelCatalog _catalog = ModelCatalog.bundled;
  final Map<_ModelSource, ModelCatalog> _remoteCatalogBySource = {};
  late DeviceModelGuideInfo _guide = widget.guide;
  late EngineStatus _engineStatus = widget.engineStatus;
  List<InstalledLocalModel> _installedLocal = const [];
  Map<String, ModelBenchmarkRecord> _benchmarks = const {};
  String _selectedModelId = '';
  String? _selectedLocalFileName;
  _ModelSource _source = _ModelSource.cn;
  bool _sourceExplicitlyChosen = false;
  bool _catalogRefreshed = false;
  int _catalogReqGen = 0;
  int _guideReqGen = 0;
  bool _importing = false;
  ModelDownloadStage? _importStage;
  double? _importProgress;
  int? _activeImportSessionId;
  int _lastCompletedImportSessionId = 0;
  bool _downloading = false;
  bool _ownsActiveDownloadFuture = false;
  bool _cancelling = false;
  int _downloadSessionGen = 0;
  int? _activeDownloadRequestId;
  int _lastSeenDownloadSeq = 0;
  int _selectGen = 0;
  int _engineStatusGen = 0;
  bool _manageShowAcquire = false;
  double _downloadProgress = 0.0;
  ModelDownloadStage _downloadStage = ModelDownloadStage.downloading;
  int _lastActiveDownloadStep = 0;
  int _downloadedBytes = 0;
  int _totalBytes = -1;
  int _bytesPerSecond = 0;
  String? _activeDownloadFileName;
  StreamSubscription<ModelDownloadProgress>? _downloadSub;

  @override
  void initState() {
    super.initState();
    final active = _engineStatus.modelName.trim();
    final activeSource = _engineStatus.modelSourceKey.trim();
    if (_engineStatus.ready &&
        activeSource == 'private_files' &&
        active.isNotEmpty) {
      _selectedLocalFileName = active;
    } else if (_engineStatus.ready && activeSource.startsWith('bbpack:')) {
      final parts = activeSource.split(':');
      if (parts.length >= 2 && parts[1].isNotEmpty) {
        _selectedLocalFileName = parts[1];
      }
    }
    _syncSelectionWithVisibleCatalog();
    _downloadSub = widget.bridge.modelDownloadEvents.listen(_onDownloadEvent);
    unawaited(_syncActiveDownload());
    unawaited(_loadInitialData());
  }

  @override
  void didUpdateWidget(covariant ModelSelectionPage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.guide != oldWidget.guide) {
      final wasSupported = _isChipSupported;
      _guideReqGen++;
      _guide = widget.guide;
      if (!_isChipSupported && _downloading) {
        _abortDownloadForUnsupportedChip();
      } else if (_downloading &&
          !_ownsActiveDownloadFuture &&
          _activeDownloadRequestId != null &&
          _abortedRequestIds.contains(_activeDownloadRequestId)) {
        _downloadSessionGen++;
        _clearDownloadUiState();
      } else if (!wasSupported && _isChipSupported && !_downloading) {
        unawaited(_syncActiveDownload());
      }
    }
    if (widget.engineStatus != oldWidget.engineStatus) {
      _engineStatus = widget.engineStatus;
      _syncSelectionWithVisibleCatalog();
    }
  }

  void _clearDownloadUiState() {
    _downloading = false;
    _ownsActiveDownloadFuture = false;
    _cancelling = false;
    _downloadProgress = 0.0;
    _downloadStage = ModelDownloadStage.downloading;
    _lastActiveDownloadStep = 0;
    _downloadedBytes = 0;
    _totalBytes = -1;
    _bytesPerSecond = 0;
    _activeDownloadRequestId = null;
    _activeDownloadFileName = null;
  }

  bool _isReattachedToRequest(ModelDownloadProgress event) =>
      _downloading &&
      !_ownsActiveDownloadFuture &&
      (_activeDownloadRequestId == event.requestId ||
          (_activeDownloadRequestId == null &&
              _activeDownloadFileName != null &&
              event.fileName.isNotEmpty &&
              _activeDownloadFileName == event.fileName));

  void _abortDownloadForUnsupportedChip() {
    final abortedId = _activeDownloadRequestId;
    if (abortedId != null) {
      _recordAbortedRequestId(abortedId);
    }
    _downloadSessionGen++;
    _clearDownloadUiState();
    unawaited(widget.bridge.cancelModelDownload());
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final autoSource = AppStrings.of(context).isZh
        ? _ModelSource.cn
        : _ModelSource.intl;
    if (!_sourceExplicitlyChosen) {
      final changed = _source != autoSource;
      _source = autoSource;
      if (_catalogRefreshed && changed) {
        _applyCatalog(_remoteCatalogBySource[_source] ?? _bundledCatalog);
        unawaited(_refreshRemoteCatalog());
        return;
      }
    }
    if (!_catalogRefreshed) {
      _catalogRefreshed = true;
      unawaited(_refreshRemoteCatalog());
    }
  }

  @override
  void dispose() {
    _downloadSub?.cancel();
    super.dispose();
  }

  int _stepForActiveStage(ModelDownloadStage stage) => switch (stage) {
    ModelDownloadStage.downloading => 0,
    ModelDownloadStage.verifying ||
    ModelDownloadStage.extracting ||
    ModelDownloadStage.installing => 1,
    ModelDownloadStage.initializing => 2,
    ModelDownloadStage.completed ||
    ModelDownloadStage.failed ||
    ModelDownloadStage.cancelled => _lastActiveDownloadStep,
  };

  void _applyActiveSnapshot(
    ModelDownloadProgress snapshot, {
    required bool reattach,
  }) {
    if (snapshot.seq != null && snapshot.seq! > _lastSeenDownloadSeq) {
      _lastSeenDownloadSeq = snapshot.seq!;
    }
    final stage = snapshot.stage;
    if (reattach) {
      _downloading = true;
      _ownsActiveDownloadFuture = false;
      _cancelling = false;
      _activeDownloadRequestId = snapshot.requestId;
      _activeDownloadFileName = snapshot.fileName.isNotEmpty
          ? snapshot.fileName
          : null;
    }
    _downloadProgress = snapshot.progress;
    _downloadStage = stage;
    _lastActiveDownloadStep = _stepForActiveStage(stage);
    _downloadedBytes = snapshot.downloadedBytes;
    _totalBytes = snapshot.totalBytes;
    _bytesPerSecond = snapshot.bytesPerSecond;
  }

  Future<void> _syncActiveDownload() async {
    if (!_isChipSupported || _ownsActiveDownloadFuture) return;
    final sessionGen = _downloadSessionGen;
    final snapshot = await widget.bridge.getActiveModelDownload();
    if (!mounted ||
        snapshot == null ||
        snapshot.isTerminal ||
        sessionGen != _downloadSessionGen ||
        _ownsActiveDownloadFuture ||
        !_isChipSupported) {
      return;
    }
    final seq = snapshot.seq;
    if (seq != null && seq <= _lastSeenDownloadSeq) return;
    if (snapshot.requestId != null &&
        _abortedRequestIds.contains(snapshot.requestId)) {
      if (_isReattachedToRequest(snapshot)) {
        _downloadSessionGen++;
        setState(_clearDownloadUiState);
      }
      return;
    }
    if (_downloading && seq == null) return;
    setState(() => _applyActiveSnapshot(snapshot, reattach: true));
  }

  Future<void> _finalizeReattachedTerminal(
    ModelDownloadProgress event, {
    required int sessionGen,
    required Future<void> Function()? onModelReady,
    bool showResultSnack = true,
  }) async {
    final stage = event.stage;
    final installSucceededNotActive =
        stage == ModelDownloadStage.failed &&
        event.code == 'OK' &&
        event.initialized == false;
    if (stage == ModelDownloadStage.completed || installSucceededNotActive) {
      if (_claimReadyNotification(event.requestId)) {
        await onModelReady?.call();
      }
      if (!mounted || sessionGen != _downloadSessionGen) {
        return;
      }
      await Future.wait([
        _refreshInstalledLocal(),
        _refreshBenchmarks(),
        _refreshEngineStatus(),
      ]);
      if (!mounted ||
          sessionGen != _downloadSessionGen ||
          _guide.chipSupportState != ChipSupportState.supported ||
          !showResultSnack) {
        return;
      }
      final s = AppStrings.of(context);
      if (stage == ModelDownloadStage.completed) {
        _showSnack(s.modelDownloadSuccessSnack);
      } else {
        _showSnack(
          event.requiresRestart == true
              ? s.modelSelectedRestartSnack
              : s.modelSavedNeedsRestartSnack,
        );
      }
      return;
    }
    if (!mounted || sessionGen != _downloadSessionGen) return;
    await Future.wait([
      _refreshInstalledLocal(),
      _refreshBenchmarks(),
      _refreshEngineStatus(),
    ]);
    if (!mounted || sessionGen != _downloadSessionGen || !showResultSnack) {
      return;
    }
    if (stage == ModelDownloadStage.failed) {
      final s = AppStrings.of(context);
      _showSnack(s.modelErrorMessage(event.code));
    }
  }

  void _onDownloadEvent(ModelDownloadProgress event) {
    if (!mounted) return;
    if (event.isLocalImport) {
      if (!_importing) return;
      final sid = event.sessionId;
      if (sid != null) {
        if (sid <= _lastCompletedImportSessionId) return;
        if (_activeImportSessionId == null) {
          _activeImportSessionId = sid;
        } else if (_activeImportSessionId != sid) {
          return;
        }
      }
      if (event.stage != ModelDownloadStage.verifying &&
          event.stage != ModelDownloadStage.installing &&
          event.stage != ModelDownloadStage.extracting) {
        return;
      }
      setState(() {
        _importStage = event.stage;
        _importProgress = event.progress > 0
            ? event.progress.clamp(0.0, 1.0)
            : null;
      });
      return;
    }
    final seq = event.seq;
    if (seq != null && seq <= _lastSeenDownloadSeq) return;
    if (event.requestId != null &&
        _abortedRequestIds.contains(event.requestId)) {
      if (seq != null) _lastSeenDownloadSeq = seq;
      if (_isReattachedToRequest(event)) {
        _downloadSessionGen++;
        setState(_clearDownloadUiState);
      }
      return;
    }

    if (!_downloading) {
      if (_importing) {
        // Active local import owns the progress footer; never let an online
        // download snapshot hijack or hide local import progress.
        return;
      }
      if (event.isTerminal) {
        // Record terminal seq so an older getActiveModelDownload() response cannot resurrect it.
        if (seq != null) _lastSeenDownloadSeq = seq;
        final stage = event.stage;
        final installSucceededNotActive =
            stage == ModelDownloadStage.failed &&
            event.code == 'OK' &&
            event.initialized == false;
        final sessionGen = _downloadSessionGen;
        final onModelReady = widget.onModelReady;
        if (!widget.onboarding &&
            (stage == ModelDownloadStage.completed ||
                installSucceededNotActive)) {
          setState(() => _manageShowAcquire = false);
        }
        unawaited(
          _finalizeReattachedTerminal(
            event,
            sessionGen: sessionGen,
            onModelReady: onModelReady,
            showResultSnack: _isChipSupported,
          ),
        );
        return;
      }
      if (!_isChipSupported) return;
      setState(() => _applyActiveSnapshot(event, reattach: true));
      return;
    }

    if (_activeDownloadRequestId != null &&
        event.requestId != null &&
        event.requestId != _activeDownloadRequestId) {
      return;
    }
    if (_activeDownloadFileName != null &&
        event.fileName.isNotEmpty &&
        event.fileName != _activeDownloadFileName) {
      return;
    }

    if (_ownsActiveDownloadFuture) {
      // Local `downloadModel()` future owns terminal busy-state reset.
      setState(() => _applyActiveSnapshot(event, reattach: false));
      return;
    }

    if (event.isTerminal) {
      if (seq != null) _lastSeenDownloadSeq = seq;
      final sessionGen = _downloadSessionGen;
      final onModelReady = widget.onModelReady;
      final stage = event.stage;
      final installSucceededNotActive =
          stage == ModelDownloadStage.failed &&
          event.code == 'OK' &&
          event.initialized == false;
      setState(() {
        _downloading = false;
        _ownsActiveDownloadFuture = false;
        _cancelling = false;
        _activeDownloadRequestId = null;
        _activeDownloadFileName = null;
        _downloadStage = stage;
        if (stage == ModelDownloadStage.completed ||
            installSucceededNotActive) {
          _downloadProgress = 1.0;
          if (installSucceededNotActive) _lastActiveDownloadStep = 2;
          if (!widget.onboarding) {
            _manageShowAcquire = false;
          }
        } else {
          _downloadProgress = event.progress;
        }
        _bytesPerSecond = 0;
      });
      unawaited(
        _finalizeReattachedTerminal(
          event,
          sessionGen: sessionGen,
          onModelReady: onModelReady,
        ),
      );
      return;
    }

    setState(() => _applyActiveSnapshot(event, reattach: false));
  }

  Future<void> _loadInitialData() async {
    await Future.wait([
      _loadBundledFallback(),
      _refreshInstalledLocal(),
      if (!widget.onboarding) _refreshBenchmarks(),
      if (!widget.onboarding && _guide.displaySocCode.isEmpty) _refreshGuide(),
    ]);
  }

  Future<void> _refreshBenchmarks() async {
    final records = await widget.bridge.getModelBenchmarks();
    if (!mounted) return;
    setState(() => _benchmarks = records);
  }

  ModelBenchmarkRecord? _benchmarkForModel({
    required String sourceKey,
    required String modelName,
  }) {
    final composite = ModelBenchmarkRecord.recordKey(sourceKey, modelName);
    return _benchmarks[composite];
  }

  ModelBenchmarkRecord? _benchmarkForInstalledItem(InstalledLocalModel item) {
    if (item.isBbpack) {
      final exactSource = item.sourceKey?.trim() ?? '';
      if (exactSource.isEmpty) return null;
      return _benchmarkForModel(
        sourceKey: exactSource,
        modelName: item.effectiveModelName,
      );
    }
    return _benchmarkForModel(
      sourceKey: 'private_files',
      modelName: item.fileName,
    );
  }

  String _benchmarkActionLabel(ModelBenchmarkRecord? record, AppStrings s) {
    if (record == null) return s.benchmarkTriggerAction;
    return 'RTF ${record.rtf.toStringAsFixed(3)}';
  }

  Future<void> _openBenchmark({
    required String modelName,
    required String modelSourceKey,
    ModelBenchmarkRecord? initialRecord,
    String? initialTargetLocalFileStamp,
  }) async {
    final langController = AppLanguageScope.maybeOf(context);
    final onModelReady = widget.onModelReady;
    final page = BenchmarkPage(
      bridge: widget.bridge,
      palette: widget.palette,
      engineStatus: _engineStatus,
      guide: _guide,
      initialModelName: modelName,
      initialModelSourceKey: modelSourceKey,
      initialRecord: initialRecord,
      initialTargetLocalFileStamp: initialTargetLocalFileStamp,
      onModelChanged: () async {
        await onModelReady?.call();
        if (mounted) await _refreshEngineStatus();
      },
    );
    await Navigator.of(context).push<ModelBenchmarkRecord?>(
      MaterialPageRoute(
        builder: (_) => langController == null
            ? page
            : AppLanguageScope(controller: langController, child: page),
      ),
    );
    if (!mounted) return;
    await Future.wait([_refreshBenchmarks(), _refreshEngineStatus()]);
  }

  Future<void> _refreshGuide() async {
    final gen = ++_guideReqGen;
    final wasSupported = _isChipSupported;
    final info = await widget.bridge.getDeviceModelGuideInfo();
    if (!mounted || gen != _guideReqGen) return;
    setState(() {
      _guide = info;
      if (_guide.chipSupportState != ChipSupportState.supported &&
          _downloading) {
        _abortDownloadForUnsupportedChip();
      }
    });
    if (!wasSupported && _isChipSupported && !_downloading) {
      unawaited(_syncActiveDownload());
    }
  }

  Future<void> _loadBundledFallback() async {
    final parsed = await ModelCatalog.ensureBundledLoaded();
    if (!mounted) return;
    _bundledCatalog = parsed;
    if (!_remoteCatalogBySource.containsKey(_source)) {
      _applyCatalog(parsed);
    }
  }

  Future<void> _refreshRemoteCatalog() async {
    if (_source == _ModelSource.local) {
      _catalogReqGen++;
      return;
    }
    final targetSource = _source;
    final gen = ++_catalogReqGen;
    final sourceKey = targetSource == _ModelSource.cn ? 'cn' : 'intl';
    final raw = await widget.bridge.fetchModelCatalog(source: sourceKey);
    if (!mounted || gen != _catalogReqGen) return;
    if (raw == null) {
      // Never bleed a previous source's remote catalog into a failed source.
      _applyCatalog(_remoteCatalogBySource[targetSource] ?? _bundledCatalog);
      return;
    }
    final parsed = ModelCatalog.tryParseJson(raw);
    if (parsed != null) {
      _remoteCatalogBySource[targetSource] = parsed;
      ModelCatalog.updateActive(parsed, isRemote: true);
      _applyCatalog(parsed);
    } else {
      _applyCatalog(_remoteCatalogBySource[targetSource] ?? _bundledCatalog);
    }
  }

  Future<void> _refreshInstalledLocal() async {
    final items = await widget.bridge.listInstalledLocalModels();
    if (!mounted) return;
    setState(() {
      _installedLocal = items;
      _syncSelectionWithVisibleCatalog();
    });
  }

  Future<void> _refreshEngineStatus() async {
    final gen = ++_engineStatusGen;
    final latest = await widget.bridge.getEngineStatus();
    if (!mounted || gen != _engineStatusGen) return;
    setState(() {
      _engineStatus = latest;
      if (latest.ready) {
        final active = latest.modelName.trim();
        final activeSource = latest.modelSourceKey.trim();
        if (activeSource == 'private_files' && active.isNotEmpty) {
          _selectedLocalFileName = active;
        } else if (activeSource.startsWith('bbpack:')) {
          final parts = activeSource.split(':');
          if (parts.length >= 2 && parts[1].isNotEmpty) {
            _selectedLocalFileName = parts[1];
          }
        }
      }
      _syncSelectionWithVisibleCatalog();
    });
  }

  void _applyCatalog(ModelCatalog next) {
    setState(() {
      _catalog = next;
      _syncSelectionWithVisibleCatalog();
    });
  }

  bool get _hasExternalActiveRow {
    final activeName = _engineStatus.modelName.trim();
    final activeSource = _engineStatus.modelSourceKey.trim();
    if (!_engineStatus.ready || activeName.isEmpty) return false;
    // `private_files` and `bbpack:*` live strictly inside `filesDir/models/`,
    // which `_installedLocal` authoritatively enumerates. Once deleted, a
    // stale `engineStatus` snapshot must never resurrect a ghost active row
    // or exclude the catalog entry from Available.
    if (activeSource == 'private_files' || activeSource.startsWith('bbpack:')) {
      return false;
    }
    return !_installedLocal.any(
      (item) => item.matchesActiveEngine(_engineStatus),
    );
  }

  /// True when a `.bbpack` was upgraded in place on disk (same `packId`,
  /// different `sourceKey`) while the previous version stays loaded in memory.
  /// Keeps the running version visibly separate without resurrecting deleted
  /// packs or masking catalog availability.
  bool get _hasSupersededActiveBbpackRow {
    final activeName = _engineStatus.modelName.trim();
    final activeSource = _engineStatus.modelSourceKey.trim();
    if (!_engineStatus.ready ||
        activeName.isEmpty ||
        !activeSource.startsWith('bbpack:')) {
      return false;
    }
    final parts = activeSource.split(':');
    if (parts.length < 2 || parts[1].isEmpty) return false;
    final activePackId = parts[1];
    if (_installedLocal.any(
      (item) => item.matchesActiveEngine(_engineStatus),
    )) {
      return false;
    }
    return _installedLocal.any(
      (item) => item.isBbpack && item.packId == activePackId,
    );
  }

  static String _stemOf(String raw, String extension) {
    final normalized = raw.trim().replaceAll('\\', '/');
    final slash = normalized.lastIndexOf('/');
    var base = slash >= 0 ? normalized.substring(slash + 1) : normalized;
    final lowerExt = extension.toLowerCase();
    if (base.toLowerCase().endsWith(lowerExt)) {
      base = base.substring(0, base.length - lowerExt.length);
    }
    return base.trim().toLowerCase();
  }

  bool _installedItemMatchesCatalogEntry(
    InstalledLocalModel item,
    ModelCatalogEntry entry,
  ) {
    final entryId = entry.id.trim().toLowerCase();
    if (entryId.isEmpty) return false;
    if (item.isBbpack) {
      final modelId = item.modelId?.trim().toLowerCase();
      if (modelId != null && modelId.isNotEmpty && modelId == entryId) {
        return true;
      }
      final packId = item.packId?.trim().toLowerCase();
      if (packId != null && packId.isNotEmpty) {
        for (final target in entry.targets.values) {
          final targetStem = _stemOf(target.fileName, '.bbpack');
          if (targetStem.isNotEmpty && packId == targetStem) {
            return true;
          }
        }
      }
      return false;
    }
    final qttsStem = _stemOf(item.fileName, '.qtts');
    return qttsStem.isNotEmpty && qttsStem == entryId;
  }

  ModelCatalogEntry? _catalogEntryForInstalledItem(InstalledLocalModel item) {
    for (final entry in _catalog.models) {
      if (entry.status == ModelCatalogStatus.comingSoon) continue;
      if (_installedItemMatchesCatalogEntry(item, entry)) {
        return entry;
      }
    }
    return null;
  }

  String _installedDisplayName(InstalledLocalModel item, AppStrings s) {
    if (!item.isBbpack) return item.fileName;
    final match = _catalogEntryForInstalledItem(item);
    return match != null ? _entryName(match, s) : item.packId!;
  }

  bool _isCatalogEntryInstalled(ModelCatalogEntry entry) {
    if (entry.status == ModelCatalogStatus.comingSoon) return false;
    for (final item in _installedLocal) {
      if (!item.compatible) continue;
      if (_installedItemMatchesCatalogEntry(item, entry)) {
        return true;
      }
    }
    if (_hasExternalActiveRow) {
      final activeStem = _stemOf(_engineStatus.modelName, '.qtts');
      final entryId = entry.id.trim().toLowerCase();
      if (activeStem.isNotEmpty && activeStem == entryId) {
        return true;
      }
    }
    return false;
  }

  List<ModelCatalogEntry> get _visibleCatalogModels {
    if (widget.onboarding) return _catalog.models;
    return _catalog.models
        .where((e) => !_isCatalogEntryInstalled(e))
        .toList(growable: false);
  }

  void _syncSelectionWithVisibleCatalog() {
    final available = _visibleCatalogModels
        .where((m) => m.status == ModelCatalogStatus.available)
        .toList(growable: false);
    if (available.isEmpty) {
      _selectedModelId = '';
      if (!widget.onboarding) {
        _manageShowAcquire = false;
      }
    } else if (!available.any((m) => m.id == _selectedModelId)) {
      _selectedModelId = available.first.id;
    }
  }

  void _selectSource(_ModelSource next) {
    if (_source == next) return;
    HapticFeedback.selectionClick();
    final fallbackCatalog = next == _ModelSource.local
        ? _bundledCatalog
        : (_remoteCatalogBySource[next] ?? _bundledCatalog);
    setState(() {
      _source = next;
      _sourceExplicitlyChosen = true;
    });
    _applyCatalog(fallbackCatalog);
    if (next == _ModelSource.local) {
      // Invalidate any in-flight remote catalog response.
      _catalogReqGen++;
    } else {
      unawaited(_refreshRemoteCatalog());
    }
  }

  void _showSnack(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  ModelCatalogEntry? get _selectedEntry {
    for (final entry in _visibleCatalogModels) {
      if (entry.id == _selectedModelId &&
          entry.status == ModelCatalogStatus.available) {
        return entry;
      }
    }
    return null;
  }

  ModelTargetArtifact? _targetForDevice(ModelCatalogEntry? entry) =>
      resolveCatalogTargetForDevice(entry, _guide);

  bool _isTargetAppUpdateRequired(ModelTargetArtifact? target) {
    if (target == null) return false;
    return target.minAppVersionCode > 0 &&
        _guide.appVersionCode > 0 &&
        target.minAppVersionCode > _guide.appVersionCode;
  }

  bool _isAppVersionUnknown(ModelTargetArtifact? target) {
    if (target == null) return false;
    return target.minAppVersionCode > 0 && _guide.appVersionCode <= 0;
  }

  String? _resolveTargetDownloadUrl(
    ModelTargetArtifact? target,
    _ModelSource source,
  ) {
    if (target == null || !target.isDirectDownload) return null;
    return switch (source) {
      _ModelSource.cn =>
        target.cnPath.isNotEmpty
            ? '$_modelScopeCnResolveBase${target.cnPath}'
            : null,
      _ModelSource.intl => target.intlUrl.isNotEmpty ? target.intlUrl : null,
      _ModelSource.local => null,
    };
  }

  Future<void> _selectInstalledModel(String fileName) async {
    if (_downloading || _importing) return;
    final gen = ++_selectGen;
    final onModelReady = widget.onModelReady;
    HapticFeedback.selectionClick();
    final res = await widget.bridge.selectLocalModel(fileName: fileName);
    // Always sync parent/local UI to the actual engine state (covers fallback, unload, and pop-in-flight).
    await onModelReady?.call();
    if (!mounted) return;
    await _refreshEngineStatus();
    if (!mounted || gen != _selectGen) return;
    final s = AppStrings.of(context);
    if (!res.ok) {
      if (res.code == 'CANCELLED') return;
      _showSnack(
        res.code == 'APP_UPDATE_REQUIRED' ||
                res.code == 'ARCH_INCOMPATIBLE' ||
                res.code == 'UNTRUSTED_SIGNATURE'
            ? s.modelErrorMessage(res.code)
            : s.modelSelectFailedSnack,
      );
      return;
    }
    setState(() {
      _selectedLocalFileName = res.selectedFileName ?? fileName;
    });
    if (res.requiresRestart) {
      _showSnack(s.modelSelectedRestartSnack);
    } else if (res.initialized) {
      _showSnack(s.modelSelectedActiveSnack);
    } else {
      _showSnack(s.modelSavedNeedsRestartSnack);
    }
  }

  Future<void> _confirmAndDeleteModel(
    InstalledLocalModel item, {
    required bool isActive,
  }) async {
    if (_downloading || _importing) return;
    final s = AppStrings.of(context);
    final displayName = _installedDisplayName(item, s);
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(s.modelDeleteConfirmTitle),
        content: Text(
          isActive
              ? '${s.modelDeleteConfirmBody(displayName)}\n\n${s.modelDeleteActiveWarning}'
              : s.modelDeleteConfirmBody(displayName),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(false),
            child: Text(MaterialLocalizations.of(ctx).cancelButtonLabel),
          ),
          TextButton(
            key: const Key('confirm_delete_model_btn'),
            onPressed: () => Navigator.of(ctx).pop(true),
            child: Text(s.modelDeleteConfirmBtn),
          ),
        ],
      ),
    );
    if (confirmed != true || !mounted) return;
    final res = await widget.bridge.deleteLocalModel(fileName: item.fileName);
    if (!mounted) return;
    if (res.ok) {
      if (_selectedLocalFileName == item.fileName) {
        setState(() => _selectedLocalFileName = null);
      }
      await Future.wait([
        _refreshInstalledLocal(),
        if (!widget.onboarding) _refreshBenchmarks(),
      ]);
      if (!mounted) return;
      _showSnack(s.modelDeletedSnack);
    } else {
      _showSnack(s.modelDeleteFailedSnack);
    }
  }

  bool get _isChipSupported =>
      _guide.chipSupportState == ChipSupportState.supported;

  String _supportedDevicesUrl(AppStrings s) {
    final lang = s.isZh ? 'zh' : 'en';
    return 'https://keanji-x.github.io/bellbird/download.html?lang=$lang';
  }

  Future<void> _openUrlOrCopy(String url) async {
    final opened = await widget.bridge.openExternalUrl(url);
    if (!mounted) return;
    if (!opened) {
      await Clipboard.setData(ClipboardData(text: url));
      if (!mounted) return;
      _showSnack(AppStrings.of(context).chipLinkCopiedSnack);
    }
  }

  Future<void> _copySanitizedHardware(AppStrings s) async {
    final summary = _guide.sanitizedHardwareSummary();
    await Clipboard.setData(ClipboardData(text: summary));
    if (!mounted) return;
    _showSnack(s.chipHardwareCopiedSnack);
  }

  Future<void> _handlePrimaryAction() async {
    if (_downloading || _importing) return;
    HapticFeedback.selectionClick();
    if (_source == _ModelSource.local) {
      await _importFromFolder();
      return;
    }
    if (!_isChipSupported) {
      return;
    }

    final target = _targetForDevice(_selectedEntry);
    if (_isAppVersionUnknown(target)) {
      _showSnack(AppStrings.of(context).modelVersionUnknownNotice);
      return;
    }
    if (_isTargetAppUpdateRequired(target)) {
      _showSnack(AppStrings.of(context).modelUpdateRequiredNotice);
      return;
    }
    final url = _resolveTargetDownloadUrl(target, _source);
    if (target == null || url == null) {
      _showSnack(AppStrings.of(context).modelSourceUnpublishedNotice);
      return;
    }
    await _downloadModel(
      url: url,
      fileName: target.fileName,
      expectedSha256: target.sha256,
      expectedBytes: target.sizeBytes,
    );
  }

  Future<void> _downloadModel({
    required String url,
    required String fileName,
    required String expectedSha256,
    int? expectedBytes,
  }) async {
    final requestId = _nextDownloadRequestId++;
    final sessionGen = ++_downloadSessionGen;
    final onModelReady = widget.onModelReady;
    setState(() {
      _downloading = true;
      _ownsActiveDownloadFuture = true;
      _cancelling = false;
      _activeDownloadRequestId = requestId;
      _downloadProgress = 0.0;
      _downloadStage = ModelDownloadStage.downloading;
      _lastActiveDownloadStep = 0;
      _downloadedBytes = 0;
      _totalBytes = expectedBytes ?? -1;
      _bytesPerSecond = 0;
      _activeDownloadFileName = fileName;
    });
    try {
      final res = await widget.bridge.downloadModel(
        url: url,
        fileName: fileName,
        expectedSha256: expectedSha256,
        expectedBytes: expectedBytes,
        requestId: requestId,
      );
      if (sessionGen != _downloadSessionGen ||
          _guide.chipSupportState != ChipSupportState.supported) {
        return;
      }
      if (res.ok && _claimReadyNotification(requestId)) {
        await onModelReady?.call();
      }
      if (!mounted ||
          sessionGen != _downloadSessionGen ||
          _guide.chipSupportState != ChipSupportState.supported) {
        return;
      }
      final s = AppStrings.of(context);
      if (res.ok) {
        setState(() {
          if (!res.initialized) _lastActiveDownloadStep = 2;
          _downloadStage = res.initialized
              ? ModelDownloadStage.completed
              : ModelDownloadStage.failed;
          _downloadProgress = 1.0;
          _bytesPerSecond = 0;
          if (!widget.onboarding) {
            _manageShowAcquire = false;
          }
        });
        await Future.wait([
          _refreshInstalledLocal(),
          _refreshBenchmarks(),
          _refreshEngineStatus(),
        ]);
        if (!mounted ||
            sessionGen != _downloadSessionGen ||
            _guide.chipSupportState != ChipSupportState.supported) {
          return;
        }
        if (res.initialized) {
          _showSnack(s.modelDownloadSuccessSnack);
        } else {
          _showSnack(
            res.requiresRestart
                ? s.modelSelectedRestartSnack
                : s.modelSavedNeedsRestartSnack,
          );
        }
        return;
      }
      if (res.code == 'CANCELLED') return;
      _showSnack(s.modelErrorMessage(res.code));
    } finally {
      if (mounted && sessionGen == _downloadSessionGen) {
        setState(() {
          _downloading = false;
          _ownsActiveDownloadFuture = false;
          _cancelling = false;
          _activeDownloadRequestId = null;
          _activeDownloadFileName = null;
        });
      }
    }
  }

  Future<void> _cancelDownload() async {
    if (!_downloading || _cancelling) return;
    setState(() => _cancelling = true);
    await widget.bridge.cancelModelDownload();
  }

  Future<void> _importFromFolder() async {
    final onModelReady = widget.onModelReady;
    setState(() {
      _importing = true;
      _importStage = null;
      _importProgress = null;
      _activeImportSessionId = null;
    });
    try {
      final res = await widget.bridge.importModelFolder();
      if (res.ok && res.initialized) {
        await onModelReady?.call();
      }
      if (!mounted) return;
      final s = AppStrings.of(context);
      if (res.ok) {
        await Future.wait([_refreshInstalledLocal(), _refreshBenchmarks()]);
        if (!mounted) return;
        if (res.initialized) {
          _showSnack(s.modelImportSuccessSnack(res.importedFiles.length));
          await _refreshEngineStatus();
        } else {
          _showSnack(s.modelSavedNeedsRestartSnack);
        }
        return;
      }
      if (res.importedFiles.isNotEmpty) {
        await Future.wait([_refreshInstalledLocal(), _refreshBenchmarks()]);
        if (!mounted) return;
      }
      if (res.code == 'CANCELLED') return;
      _showSnack(s.modelErrorMessage(res.code, isImport: true));
    } finally {
      final finishedSid = _activeImportSessionId;
      if (finishedSid != null && finishedSid > _lastCompletedImportSessionId) {
        _lastCompletedImportSessionId = finishedSid;
      }
      if (mounted) {
        setState(() {
          _importing = false;
          _importStage = null;
          _importProgress = null;
          _activeImportSessionId = null;
        });
      }
    }
  }

  String _formatSize(int bytes) {
    if (bytes <= 0) return '';
    const gib = 1024 * 1024 * 1024;
    const mib = 1024 * 1024;
    if (bytes >= gib) {
      return '${(bytes / gib).toStringAsFixed(2)} GB';
    }
    if (bytes >= mib) {
      return '${(bytes / mib).toStringAsFixed(0)} MB';
    }
    return '${(bytes / 1024).toStringAsFixed(0)} KB';
  }

  String _formatTelemetryBytes(int bytes) {
    const gib = 1024 * 1024 * 1024;
    const mib = 1024 * 1024;
    if (bytes >= gib) {
      return '${(bytes / gib).toStringAsFixed(2)} GB';
    }
    if (bytes >= mib) {
      return '${(bytes / mib).toStringAsFixed(1)} MB';
    }
    if (bytes >= 1024) {
      return '${(bytes / 1024).toStringAsFixed(0)} KB';
    }
    return '$bytes B';
  }

  String _formatBytePair(int processed, int total) {
    if (processed < 0 && total <= 0) return '';
    final safeProcessed = processed < 0 ? 0 : processed;
    if (total <= 0) {
      return safeProcessed > 0 ? _formatTelemetryBytes(safeProcessed) : '';
    }
    const gib = 1024 * 1024 * 1024;
    const mib = 1024 * 1024;
    if (total >= gib) {
      return '${(safeProcessed / gib).toStringAsFixed(2)} / ${(total / gib).toStringAsFixed(2)} GB';
    }
    if (total >= mib) {
      return '${(safeProcessed / mib).toStringAsFixed(1)} / ${(total / mib).toStringAsFixed(1)} MB';
    }
    return '${_formatTelemetryBytes(safeProcessed)} / ${_formatTelemetryBytes(total)}';
  }

  String _formatSpeed(int bytesPerSecond) {
    if (bytesPerSecond <= 0) return '';
    const mib = 1024 * 1024;
    if (bytesPerSecond >= mib) {
      return '${(bytesPerSecond / mib).toStringAsFixed(1)} MB/s';
    }
    if (bytesPerSecond >= 1024) {
      return '${(bytesPerSecond / 1024).toStringAsFixed(0)} KB/s';
    }
    return '$bytesPerSecond B/s';
  }

  Widget _buildImportProgressStrip(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final stageLabel = _importStage == ModelDownloadStage.installing
        ? s.modelImportInstallingLabel
        : s.modelImportVerifyingLabel;
    final pct = _importProgress != null
        ? '${(_importProgress! * 100).round()}%'
        : '';
    return Padding(
      key: const Key('model_import_progress_strip'),
      padding: const EdgeInsets.only(bottom: 10),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  stageLabel,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    color: pal.inkSecondary,
                    fontSize: 12,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ),
              if (pct.isNotEmpty) ...[
                const SizedBox(width: 8),
                Text(
                  pct,
                  key: const Key('model_import_progress_percent'),
                  style: TextStyle(
                    color: pal.ink,
                    fontSize: 12,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
              ],
            ],
          ),
          const SizedBox(height: 6),
          ClipRRect(
            borderRadius: BorderRadius.circular(2),
            child: LinearProgressIndicator(
              key: const Key('model_import_progress_bar'),
              value: _importProgress,
              minHeight: 3,
              backgroundColor: hairline,
              color: pal.accent,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildDownloadProgressFooter(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final activeStep = switch (_downloadStage) {
      ModelDownloadStage.downloading => 0,
      ModelDownloadStage.verifying ||
      ModelDownloadStage.extracting ||
      ModelDownloadStage.installing => 1,
      ModelDownloadStage.initializing => 2,
      ModelDownloadStage.completed => 3,
      ModelDownloadStage.failed ||
      ModelDownloadStage.cancelled => _lastActiveDownloadStep,
    };

    final statusLabel = switch (_downloadStage) {
      ModelDownloadStage.downloading => s.modelStageDownloadingStatus,
      ModelDownloadStage.verifying => s.modelStageVerifyingStatus,
      ModelDownloadStage.extracting ||
      ModelDownloadStage.installing => s.modelStageExtractingStatus,
      ModelDownloadStage.initializing => s.modelStageInitializingStatus,
      ModelDownloadStage.completed => s.modelStageCompletedStatus,
      ModelDownloadStage.failed =>
        _lastActiveDownloadStep >= 2
            ? s.modelStageInitFailedStatus
            : s.modelStageFailedStatus,
      ModelDownloadStage.cancelled => s.modelStageCancelledStatus,
    };

    final progressValue = switch (_downloadStage) {
      ModelDownloadStage.downloading ||
      ModelDownloadStage.extracting ||
      ModelDownloadStage.installing =>
        _downloadProgress > 0 ? _downloadProgress : null,
      ModelDownloadStage.verifying || ModelDownloadStage.initializing => null,
      ModelDownloadStage.completed => 1.0,
      ModelDownloadStage.failed =>
        _lastActiveDownloadStep >= 2 ? 1.0 : _downloadProgress.clamp(0.0, 1.0),
      ModelDownloadStage.cancelled => _downloadProgress.clamp(0.0, 1.0),
    };

    final showCancel =
        _downloadStage == ModelDownloadStage.downloading ||
        _downloadStage == ModelDownloadStage.verifying ||
        _downloadStage == ModelDownloadStage.extracting ||
        _downloadStage == ModelDownloadStage.installing;

    final telemetryParts = <String>[];
    switch (_downloadStage) {
      case ModelDownloadStage.downloading:
        if (_totalBytes > 0 || _downloadProgress > 0 || _downloadedBytes == 0) {
          telemetryParts.add('${(_downloadProgress * 100).round()}%');
        }
        final pair = _formatBytePair(_downloadedBytes, _totalBytes);
        if (pair.isNotEmpty) telemetryParts.add(pair);
        final speed = _formatSpeed(_bytesPerSecond);
        if (speed.isNotEmpty) telemetryParts.add(speed);
      case ModelDownloadStage.extracting:
      case ModelDownloadStage.installing:
        telemetryParts.add('${(_downloadProgress * 100).round()}%');
        final pair = _formatBytePair(_downloadedBytes, _totalBytes);
        if (pair.isNotEmpty) telemetryParts.add(pair);
      case ModelDownloadStage.completed:
        telemetryParts.add('100%');
      case ModelDownloadStage.verifying:
      case ModelDownloadStage.initializing:
      case ModelDownloadStage.cancelled:
      case ModelDownloadStage.failed:
        break;
    }
    final telemetry = telemetryParts.join(' · ');

    final stepLabels = [
      s.modelStageDownload,
      s.modelStageExtractVerify,
      s.modelStageInit,
    ];

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Divider(height: 1, thickness: 0.8, color: hairline),
        const SizedBox(height: 12),
        _DownloadStageBar(
          key: const Key('model_download_stage_bar'),
          labels: stepLabels,
          activeStep: activeStep,
          palette: pal,
          hairline: hairline,
        ),
        const SizedBox(height: 10),
        Wrap(
          alignment: WrapAlignment.spaceBetween,
          crossAxisAlignment: WrapCrossAlignment.center,
          spacing: 8,
          runSpacing: 2,
          children: [
            Text(
              statusLabel,
              style: TextStyle(
                color: pal.inkSecondary,
                fontSize: 12.5,
                fontWeight: FontWeight.w500,
              ),
            ),
            if (telemetry.isNotEmpty)
              Text(
                telemetry,
                key: const Key('model_download_telemetry'),
                style: TextStyle(
                  color: pal.ink,
                  fontSize: 12,
                  fontFeatures: const [FontFeature.tabularFigures()],
                ),
              ),
          ],
        ),
        const SizedBox(height: 8),
        ClipRRect(
          borderRadius: BorderRadius.circular(2),
          child: LinearProgressIndicator(
            key: const Key('model_download_progress'),
            value: progressValue,
            minHeight: 3,
            backgroundColor: hairline,
            color: pal.accent,
          ),
        ),
        if (showCancel) ...[
          const SizedBox(height: 6),
          TextButton(
            key: const Key('model_cancel_download_btn'),
            onPressed: _cancelling ? null : _cancelDownload,
            child: Text(
              s.modelCancelDownloadBtn,
              style: TextStyle(color: pal.inkSecondary),
            ),
          ),
        ] else
          const SizedBox(height: 10),
      ],
    );
  }

  String _entryName(ModelCatalogEntry entry, AppStrings s) {
    if (entry.isComingSoonMusicPlaceholder) return s.modelCapMusicGen;
    return entry.name;
  }

  bool _isMusicEntry(ModelCatalogEntry? entry) =>
      entry != null &&
      entry.capabilities.contains(ModelCapability.musicGeneration);

  bool _isMusicInstalledItem(InstalledLocalModel item) {
    final match = _catalogEntryForInstalledItem(item);
    if (match != null) return _isMusicEntry(match);
    if (item.matchesActiveEngine(_engineStatus)) {
      return ModelModality.fromRaw(_engineStatus.modality) ==
          ModelModality.music;
    }
    return false;
  }

  String _capabilitiesLabel(ModelCatalogEntry entry, AppStrings s) {
    final labels = <String>[];
    for (final cap in entry.capabilities) {
      switch (cap) {
        case ModelCapability.voiceClone:
          labels.add(s.modelCapVoiceClone);
        case ModelCapability.tts:
        case ModelCapability.musicGeneration:
        case ModelCapability.unknown:
          break;
      }
    }
    return labels.join(' · ');
  }

  String _chipBadgeText() {
    final code = _guide.displaySocCode.trim();
    final arch = _guide.hexagonArch.trim();
    return [if (code.isNotEmpty) code, if (arch.isNotEmpty) arch].join(' · ');
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final hairline = pal.ink.withValues(alpha: 0.11);
    final visibleCatalog = _visibleCatalogModels;
    final showInstalledSection =
        !widget.onboarding &&
        (_installedLocal.isNotEmpty || _hasExternalActiveRow);
    final showAvailableSection = widget.onboarding || visibleCatalog.isNotEmpty;
    final body = widget.onboarding && !_isChipSupported
        ? _buildChipGuidanceBody(s, pal, hairline)
        : Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              _buildTopBar(s, pal),
              Expanded(
                child: SingleChildScrollView(
                  padding: const EdgeInsets.fromLTRB(22, 8, 22, 16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Text(
                        s.modelSelectTitle,
                        style: TextStyle(
                          color: pal.ink,
                          fontSize: 28,
                          fontWeight: FontWeight.w600,
                          letterSpacing: -0.6,
                          height: 1.15,
                        ),
                      ),
                      const SizedBox(height: 6),
                      Text(
                        widget.onboarding
                            ? s.modelSelectSubtitle
                            : s.modelManageSubtitle,
                        style: TextStyle(
                          color: pal.inkSecondary,
                          fontSize: 14,
                          height: 1.4,
                        ),
                      ),
                      const SizedBox(height: 22),
                      if (showInstalledSection) ...[
                        _buildSectionLabel(s.modelInstalledSection, pal),
                        const SizedBox(height: 4),
                        Divider(height: 1, thickness: 0.8, color: hairline),
                        ..._buildInstalledRows(s, pal, hairline),
                        if (showAvailableSection) const SizedBox(height: 24),
                      ],
                      if (showInstalledSection && showAvailableSection) ...[
                        _buildSectionLabel(s.modelAvailableSection, pal),
                        const SizedBox(height: 4),
                      ],
                      if (!widget.onboarding && !_isChipSupported) ...[
                        if (!showAvailableSection && showInstalledSection)
                          const SizedBox(height: 24),
                        _buildManageChipNotice(s, pal, hairline),
                        if (showAvailableSection) const SizedBox(height: 16),
                      ],
                      if (showAvailableSection) ...[
                        Divider(height: 1, thickness: 0.8, color: hairline),
                        for (final entry in visibleCatalog) ...[
                          _buildCatalogRow(entry, s, pal),
                          Divider(height: 1, thickness: 0.8, color: hairline),
                        ],
                      ],
                      if (widget.onboarding || _manageShowAcquire) ...[
                        const SizedBox(height: 24),
                        _buildSourceSection(s, pal, hairline),
                      ],
                    ],
                  ),
                ),
              ),
              _buildFooter(s, pal, hairline),
            ],
          );

    if (widget.onboarding) {
      return KeyedSubtree(
        key: const Key('model_selection_page'),
        child: body,
      );
    }

    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: const SystemUiOverlayStyle(
        statusBarColor: Colors.transparent,
        statusBarIconBrightness: Brightness.light,
        systemNavigationBarColor: Colors.transparent,
        systemNavigationBarIconBrightness: Brightness.light,
      ),
      child: Scaffold(
        key: const Key('model_selection_page'),
        backgroundColor: pal.surfaceBottom,
        body: DecoratedBox(
          decoration: BoxDecoration(
            gradient: LinearGradient(
              begin: const Alignment(-0.4, -1),
              end: const Alignment(0.1, 1),
              colors: [pal.surfaceTop, pal.surfaceBottom],
            ),
          ),
          child: SafeArea(child: body),
        ),
      ),
    );
  }

  Widget _buildManageChipNotice(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final isUnsupported =
        _guide.chipSupportState == ChipSupportState.unsupported;
    final message = isUnsupported
        ? s.chipManageUnsupportedNotice(_guide.unsupportedReason)
        : s.chipManageNeedsAdaptationNotice;
    final actionLabel = isUnsupported
        ? s.chipManageViewDevicesLink
        : s.chipManageCopyHardwareLink;
    return KeyedSubtree(
      key: const Key('chip_manage_notice'),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Divider(height: 1, thickness: 0.8, color: hairline),
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  message,
                  style: TextStyle(
                    color: pal.inkSecondary,
                    fontSize: 13,
                    height: 1.4,
                  ),
                ),
                const SizedBox(height: 6),
                TextButton(
                  key: const Key('chip_manage_notice_action'),
                  onPressed: isUnsupported
                      ? () => _openUrlOrCopy(_supportedDevicesUrl(s))
                      : () => _copySanitizedHardware(s),
                  style: TextButton.styleFrom(
                    foregroundColor: pal.accent,
                    padding: EdgeInsets.zero,
                    minimumSize: Size.zero,
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  ),
                  child: Text(
                    actionLabel,
                    style: const TextStyle(
                      fontSize: 13,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ),
              ],
            ),
          ),
          Divider(height: 1, thickness: 0.8, color: hairline),
        ],
      ),
    );
  }

  Widget _buildChipGuidanceBody(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final isUnsupported =
        _guide.chipSupportState == ChipSupportState.unsupported;
    final chipLabel = _guide.localizedChipLabel(
      isZh: s.isZh,
      unknownLabel: s.chipUnknownFallbackName,
    );
    final isDetectOnly = !isUnsupported && _guide.supportTier == 'detect_only';
    final title = isUnsupported
        ? s.chipUnsupportedTitle
        : (isDetectOnly ? s.chipDetectOnlyTitle : s.chipUnknownTitle);
    final subtitle = isUnsupported
        ? s.chipUnsupportedBody(_guide.unsupportedReason, chipLabel)
        : (isDetectOnly
            ? s.chipDetectOnlyBody(chipLabel)
            : s.chipUnknownBody);
    final summary = _guide.sanitizedHardwareSummary();

    return KeyedSubtree(
      key: Key(
        isUnsupported
            ? 'chip_guidance_unsupported'
            : 'chip_guidance_needs_adaptation',
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _buildTopBar(s, pal),
          Expanded(
            child: SingleChildScrollView(
              padding: const EdgeInsets.fromLTRB(22, 16, 22, 16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    title,
                    style: TextStyle(
                      color: pal.ink,
                      fontSize: 28,
                      fontWeight: FontWeight.w600,
                      letterSpacing: -0.6,
                      height: 1.15,
                    ),
                  ),
                  const SizedBox(height: 12),
                  Text(
                    subtitle,
                    style: TextStyle(
                      color: pal.inkSecondary,
                      fontSize: 14.5,
                      height: 1.55,
                    ),
                  ),
                  const SizedBox(height: 28),
                  if (isUnsupported) ...[
                    Divider(height: 1, thickness: 0.8, color: hairline),
                    _buildGuidanceKeyValueRow(
                      label: s.chipDetectedLabel,
                      value: chipLabel,
                      pal: pal,
                    ),
                    Divider(height: 1, thickness: 0.8, color: hairline),
                    _buildGuidanceKeyValueRow(
                      label: s.chipSupportedRangeLabel,
                      value: s.chipSupportedRangeValue,
                      pal: pal,
                    ),
                    Divider(height: 1, thickness: 0.8, color: hairline),
                  ] else ...[
                    Text(
                      s.chipSanitizedInfoLabel,
                      style: TextStyle(
                        color: pal.inkSecondary.withValues(alpha: 0.88),
                        fontSize: 12.5,
                        fontWeight: FontWeight.w500,
                        letterSpacing: 0.1,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Divider(height: 1, thickness: 0.8, color: hairline),
                    Padding(
                      padding: const EdgeInsets.symmetric(vertical: 14),
                      child: SelectableText(
                        summary,
                        key: const Key('chip_sanitized_summary'),
                        style: TextStyle(
                          color: pal.ink,
                          fontSize: 13,
                          height: 1.65,
                          fontFamily: 'monospace',
                          fontFamilyFallback: const [
                            'MiSans',
                            'Noto Sans Mono CJK SC',
                            'Noto Sans CJK SC',
                            'Droid Sans Fallback',
                            'monospace',
                          ],
                          fontFeatures: const [FontFeature.tabularFigures()],
                        ),
                      ),
                    ),
                    Divider(height: 1, thickness: 0.8, color: hairline),
                  ],
                ],
              ),
            ),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(22, 10, 22, 18),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (isUnsupported) ...[
                  FilledButton(
                    key: const Key('chip_primary_btn'),
                    onPressed: () => _openUrlOrCopy(_supportedDevicesUrl(s)),
                    style: FilledButton.styleFrom(
                      backgroundColor: pal.accent,
                      foregroundColor: pal.surfaceBottom,
                      minimumSize: const Size(double.infinity, 48),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Text(
                      s.chipViewSupportedDevicesBtn,
                      style: const TextStyle(
                        fontSize: 14.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  const SizedBox(height: 10),
                  OutlinedButton(
                    key: const Key('chip_secondary_btn'),
                    onPressed: () => _openUrlOrCopy(
                      DeviceModelGuideInfo.deviceReportIssueUrl,
                    ),
                    style: OutlinedButton.styleFrom(
                      foregroundColor: pal.ink,
                      side: BorderSide(color: hairline, width: 1.0),
                      minimumSize: const Size(double.infinity, 48),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Text(
                      s.chipRequestDeviceBtn,
                      style: const TextStyle(
                        fontSize: 14,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                ] else ...[
                  FilledButton(
                    key: const Key('chip_copy_hardware_btn'),
                    onPressed: () => _copySanitizedHardware(s),
                    style: FilledButton.styleFrom(
                      backgroundColor: pal.accent,
                      foregroundColor: pal.surfaceBottom,
                      minimumSize: const Size(double.infinity, 48),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Text(
                      s.chipCopyHardwareBtn,
                      style: const TextStyle(
                        fontSize: 14.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  const SizedBox(height: 10),
                  OutlinedButton(
                    key: const Key('chip_submit_report_btn'),
                    onPressed: () => _openUrlOrCopy(
                      DeviceModelGuideInfo.deviceReportIssueUrl,
                    ),
                    style: OutlinedButton.styleFrom(
                      foregroundColor: pal.ink,
                      side: BorderSide(color: hairline, width: 1.0),
                      minimumSize: const Size(double.infinity, 48),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                    child: Text(
                      s.chipSubmitReportBtn,
                      style: const TextStyle(
                        fontSize: 14,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  const SizedBox(height: 6),
                  TextButton(
                    key: const Key('chip_download_detect_btn'),
                    onPressed: () => _openUrlOrCopy(
                      DeviceModelGuideInfo.detectApkReleaseUrl,
                    ),
                    style: TextButton.styleFrom(
                      foregroundColor: pal.inkSecondary,
                      minimumSize: const Size(double.infinity, 38),
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    ),
                    child: Text(
                      s.chipDownloadDetectBtn,
                      style: const TextStyle(fontSize: 13),
                    ),
                  ),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildGuidanceKeyValueRow({
    required String label,
    required String value,
    required MorandiPalette pal,
  }) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            label,
            style: TextStyle(
              color: pal.inkSecondary.withValues(alpha: 0.85),
              fontSize: 12.5,
            ),
          ),
          const SizedBox(height: 5),
          Text(
            value,
            style: TextStyle(
              color: pal.ink,
              fontSize: 15,
              fontWeight: FontWeight.w500,
              height: 1.4,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildTopBar(AppStrings s, MorandiPalette pal) {
    final chip = _chipBadgeText();
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 4),
      child: Row(
        children: [
          if (!widget.onboarding)
            IconButton(
              key: const Key('model_selection_back_btn'),
              tooltip: s.backTooltip,
              onPressed: () => Navigator.of(context).pop(),
              icon: PlayerIcon(PlayerSymbol.back, color: pal.ink, size: 18),
            )
          else
            Padding(
              padding: const EdgeInsets.only(left: 10),
              child: Text(
                'Bellbird',
                style: TextStyle(
                  color: pal.ink,
                  fontSize: 17,
                  fontWeight: FontWeight.w600,
                  letterSpacing: 0.2,
                ),
              ),
            ),
          const Spacer(),
          if (chip.isNotEmpty)
            Flexible(
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 6),
                child: Text(
                  chip,
                  key: const Key('model_chip_label'),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    color: pal.inkSecondary.withValues(alpha: 0.88),
                    fontSize: 12,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
              ),
            ),
          if (widget.onboarding && widget.onOpenSettings != null)
            IconButton(
              key: const Key('system_settings_btn'),
              tooltip: s.systemSettingsTooltip,
              onPressed: widget.onOpenSettings,
              icon: Icon(
                Icons.tune_rounded,
                color: pal.inkSecondary,
                size: 20,
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildSectionLabel(String label, MorandiPalette pal) {
    return Text(
      label,
      style: TextStyle(
        color: pal.inkSecondary.withValues(alpha: 0.88),
        fontSize: 12.5,
        fontWeight: FontWeight.w500,
        letterSpacing: 0.2,
      ),
    );
  }

  List<Widget> _buildInstalledRows(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final rows = <Widget>[];
    final activeName = _engineStatus.modelName.trim();
    final selectedLocal = _selectedLocalFileName;
    final showExternalActiveRow =
        _hasExternalActiveRow || _hasSupersededActiveBbpackRow;
    if (showExternalActiveRow) {
      final bench = _benchmarkForModel(
        sourceKey: _engineStatus.modelSourceKey,
        modelName: activeName,
      );
      final activeIsMusic =
          ModelModality.fromRaw(_engineStatus.modality) ==
          ModelModality.music;
      rows.add(
        _buildInstalledRow(
          rowKey: const Key('installed_active_pack_row'),
          benchmarkTriggerKey: const Key('model_bench_trigger'),
          title: activeName,
          subtitle: s.modelActiveTag,
          sizeLabel: '',
          selected: selectedLocal == null,
          isMusic: activeIsMusic,
          pal: pal,
          onTap: null,
          benchmarkActionLabel: _benchmarkActionLabel(bench, s),
          onBenchmarkTap: () => _openBenchmark(
            modelName: activeName,
            modelSourceKey: _engineStatus.modelSourceKey,
            initialRecord: bench,
          ),
        ),
      );
      rows.add(Divider(height: 1, thickness: 0.8, color: hairline));
    }
    for (final item in _installedLocal) {
      final isActive = item.matchesActiveEngine(_engineStatus);
      final isSelected = selectedLocal != null
          ? item.fileName == selectedLocal
          : isActive;
      final bench = _benchmarkForInstalledItem(item);
      final benchSourceKey = item.isBbpack
          ? (item.sourceKey?.trim() ?? '')
          : 'private_files';
      final subtitle = !item.compatible
          ? s.modelIncompatibleTag(item.incompatibleReason)
          : isActive
              ? s.modelActiveTag
              : (isSelected && _engineStatus.ready
                    ? s.modelPendingRestartTag
                    : s.modelInstalledTag);
      rows.add(
        _buildInstalledRow(
          rowKey: Key('installed_model_row_${item.fileName}'),
          benchmarkTriggerKey: isActive
              ? const Key('model_bench_trigger')
              : Key('model_bench_trigger_${item.fileName}'),
          deleteButtonKey: Key('delete_model_btn_${item.fileName}'),
          title: _installedDisplayName(item, s),
          subtitle: subtitle,
          sizeLabel: _formatSize(item.sizeBytes),
          selected: isSelected,
          incompatible: !item.compatible,
          isMusic: _isMusicInstalledItem(item),
          pal: pal,
          onTap: item.compatible
              ? () => _selectInstalledModel(item.fileName)
              : null,
          benchmarkActionLabel: item.compatible
              ? _benchmarkActionLabel(bench, s)
              : null,
          onBenchmarkTap: item.compatible
              ? () => _openBenchmark(
                    modelName: item.effectiveModelName,
                    modelSourceKey: benchSourceKey,
                    initialRecord: bench,
                    initialTargetLocalFileStamp: item.localFileStamp,
                  )
              : null,
          deleteTooltip: s.modelDeleteTooltip,
          onDeleteTap: (_downloading || _importing)
              ? null
              : () => _confirmAndDeleteModel(item, isActive: isActive),
        ),
      );
      rows.add(Divider(height: 1, thickness: 0.8, color: hairline));
    }
    return rows;
  }

  Widget _buildInstalledRow({
    Key? rowKey,
    Key? benchmarkTriggerKey,
    Key? deleteButtonKey,
    required String title,
    required String subtitle,
    required String sizeLabel,
    required bool selected,
    bool incompatible = false,
    bool isMusic = false,
    required MorandiPalette pal,
    required VoidCallback? onTap,
    String? benchmarkActionLabel,
    VoidCallback? onBenchmarkTap,
    String? deleteTooltip,
    VoidCallback? onDeleteTap,
  }) {
    final content = Padding(
      padding: const EdgeInsets.symmetric(vertical: 15),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(top: 1),
            child: _ModalityGlyph(
              isMusic: isMusic,
              selected: !incompatible && selected,
              incompatible: incompatible,
              pal: pal,
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Expanded(
                      child: Padding(
                        padding: EdgeInsets.only(
                          top: deleteButtonKey != null ? 3 : 0,
                        ),
                        child: Text(
                          title,
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            color: incompatible ? pal.inkSecondary : pal.ink,
                            fontSize: 15.5,
                            height: 1.28,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ),
                    ),
                    if (deleteButtonKey != null) ...[
                      const SizedBox(width: 4),
                      IconButton(
                        key: deleteButtonKey,
                        tooltip: deleteTooltip,
                        visualDensity: VisualDensity.compact,
                        padding: const EdgeInsets.all(6),
                        constraints: const BoxConstraints(
                          minWidth: 32,
                          minHeight: 32,
                        ),
                        style: const ButtonStyle(
                          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                        ),
                        onPressed: onDeleteTap,
                        icon: PlayerIcon(
                          PlayerSymbol.trash,
                          size: 18,
                          color: pal.inkSecondary.withValues(alpha: 0.72),
                        ),
                      ),
                    ],
                  ],
                ),
                const SizedBox(height: 4),
                Row(
                  crossAxisAlignment: CrossAxisAlignment.center,
                  children: [
                    Expanded(
                      child: Wrap(
                        crossAxisAlignment: WrapCrossAlignment.center,
                        runSpacing: 2,
                        children: [
                          Text(
                            subtitle,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: (!incompatible && selected)
                                  ? pal.accent
                                  : pal.inkSecondary,
                              fontSize: 12.5,
                            ),
                          ),
                          if (sizeLabel.isNotEmpty)
                            Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Text(
                                  ' · ',
                                  style: TextStyle(
                                    color: pal.inkSecondary.withValues(
                                      alpha: 0.55,
                                    ),
                                    fontSize: 12.5,
                                  ),
                                ),
                                Flexible(
                                  child: Text(
                                    sizeLabel,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      color: pal.inkSecondary,
                                      fontSize: 12.5,
                                      fontFeatures: const [
                                        FontFeature.tabularFigures(),
                                      ],
                                    ),
                                  ),
                                ),
                              ],
                            ),
                        ],
                      ),
                    ),
                    if (benchmarkActionLabel != null &&
                        onBenchmarkTap != null) ...[
                      const SizedBox(width: 8),
                      ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 132),
                        child: InkWell(
                          key: benchmarkTriggerKey,
                          borderRadius: BorderRadius.circular(8),
                          onTap: onBenchmarkTap,
                          child: Padding(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 4,
                              vertical: 4,
                            ),
                            child: FittedBox(
                              fit: BoxFit.scaleDown,
                              alignment: Alignment.centerRight,
                              child: Text(
                                '$benchmarkActionLabel ›',
                                maxLines: 1,
                                style: TextStyle(
                                  color: pal.accent,
                                  fontSize: 12.5,
                                  fontWeight: FontWeight.w500,
                                  fontFeatures: const [
                                    FontFeature.tabularFigures(),
                                  ],
                                ),
                              ),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );

    if (onTap == null) {
      return KeyedSubtree(key: rowKey, child: content);
    }

    return Semantics(
      selected: selected,
      button: true,
      child: InkWell(
        key: rowKey,
        onTap: onTap,
        child: content,
      ),
    );
  }

  Widget _buildCatalogRow(
    ModelCatalogEntry entry,
    AppStrings s,
    MorandiPalette pal,
  ) {
    final isComingSoon = entry.status == ModelCatalogStatus.comingSoon;
    final isMusic = _isMusicEntry(entry);
    final isSelected = !isComingSoon && _selectedModelId == entry.id;
    final showSelectedHighlight =
        isSelected && (widget.onboarding || _manageShowAcquire);
    final target = _targetForDevice(entry);
    final displayBytes =
        (target != null && target.sizeBytes > 0) ? target.sizeBytes : entry.sizeBytes;
    final sizeText = isComingSoon ? '' : _formatSize(displayBytes);
    final subtitle = isComingSoon
        ? s.modelComingSoon
        : _capabilitiesLabel(entry, s);
    final titleColor = isComingSoon
        ? pal.inkSecondary.withValues(alpha: 0.48)
        : pal.ink;
    final subColor = isComingSoon
        ? pal.inkSecondary.withValues(alpha: 0.42)
        : pal.inkSecondary;

    final rowContent = Padding(
      padding: const EdgeInsets.symmetric(vertical: 16),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(top: 1),
            child: _ModalityGlyph(
              isMusic: isMusic,
              selected: showSelectedHighlight,
              muted: isComingSoon,
              pal: pal,
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  _entryName(entry, s),
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    color: titleColor,
                    fontSize: 16,
                    height: 1.25,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                if (isComingSoon) ...[
                  const SizedBox(height: 4),
                  Text(
                    s.modelComingSoon,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(color: subColor, fontSize: 13),
                  ),
                ] else if (sizeText.isNotEmpty || subtitle.isNotEmpty) ...[
                  const SizedBox(height: 4),
                  Wrap(
                    crossAxisAlignment: WrapCrossAlignment.center,
                    runSpacing: 2,
                    children: [
                      if (sizeText.isNotEmpty)
                        Text(
                          sizeText,
                          key: Key('model_size_${entry.id}'),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            color: subColor,
                            fontSize: 13,
                            fontFeatures: const [FontFeature.tabularFigures()],
                          ),
                        ),
                      if (subtitle.isNotEmpty)
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            if (sizeText.isNotEmpty)
                              Text(
                                ' · ',
                                style: TextStyle(
                                  color: subColor.withValues(alpha: 0.65),
                                  fontSize: 13,
                                ),
                              ),
                            Flexible(
                              child: Text(
                                subtitle,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: TextStyle(color: subColor, fontSize: 13),
                              ),
                            ),
                          ],
                        ),
                    ],
                  ),
                ],
              ],
            ),
          ),
          const SizedBox(width: 12),
          if (!isComingSoon)
            Padding(
              padding: const EdgeInsets.only(top: 5),
              child: (widget.onboarding || _manageShowAcquire)
                  ? _RadioDot(
                      selected: isSelected,
                      accent: pal.accent,
                      ink: pal.ink,
                    )
                  : ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 96),
                      child: FittedBox(
                        fit: BoxFit.scaleDown,
                        child: Text(
                          '${s.modelGetAction} ›',
                          maxLines: 1,
                          style: TextStyle(
                            color: pal.accent,
                            fontSize: 13.5,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ),
                    ),
            ),
        ],
      ),
    );

    if (isComingSoon) {
      return Semantics(
        key: Key('model_row_${entry.id}'),
        enabled: false,
        child: rowContent,
      );
    }

    return Semantics(
      selected: isSelected,
      button: true,
      child: InkWell(
        key: Key('model_row_${entry.id}'),
        onTap: () {
          HapticFeedback.selectionClick();
          setState(() {
            _selectedModelId = entry.id;
            if (!widget.onboarding) _manageShowAcquire = true;
          });
        },
        child: rowContent,
      ),
    );
  }

  Widget _buildSourceSection(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final options = [
      (_ModelSource.cn, s.modelSourceCn, 'model_source_cn'),
      (_ModelSource.intl, s.modelSourceIntl, 'model_source_intl'),
      (_ModelSource.local, s.modelSourceLocal, 'model_source_local'),
    ];
    final hint = switch (_source) {
      _ModelSource.cn => s.modelSourceCnHint,
      _ModelSource.intl => s.modelSourceIntlHint,
      _ModelSource.local => s.modelSourceLocalHint,
    };

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _buildSectionLabel(s.modelSourceTitle, pal),
        const SizedBox(height: 10),
        DecoratedBox(
          decoration: BoxDecoration(
            border: Border.all(color: hairline, width: 0.9),
            borderRadius: BorderRadius.circular(10),
          ),
          child: Row(
            children: [
              for (var i = 0; i < options.length; i++) ...[
                if (i > 0)
                  Container(width: 0.8, height: 34, color: hairline),
                Expanded(
                  child: Semantics(
                    selected: _source == options[i].$1,
                    button: true,
                    child: InkWell(
                      key: Key(options[i].$3),
                      borderRadius: BorderRadius.horizontal(
                        left: i == 0 ? const Radius.circular(9) : Radius.zero,
                        right: i == options.length - 1
                            ? const Radius.circular(9)
                            : Radius.zero,
                      ),
                      onTap: _downloading
                          ? null
                          : () => _selectSource(options[i].$1),
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 6,
                          vertical: 10,
                        ),
                        decoration: BoxDecoration(
                          color: _source == options[i].$1
                              ? pal.accent.withValues(alpha: 0.18)
                              : Colors.transparent,
                          borderRadius: BorderRadius.horizontal(
                            left: i == 0
                                ? const Radius.circular(9)
                                : Radius.zero,
                            right: i == options.length - 1
                                ? const Radius.circular(9)
                                : Radius.zero,
                          ),
                        ),
                        child: FittedBox(
                          fit: BoxFit.scaleDown,
                          child: Text(
                            options[i].$2,
                            maxLines: 1,
                            style: TextStyle(
                              color: _source == options[i].$1
                                  ? pal.accent
                                  : pal.inkSecondary,
                              fontSize: 13,
                              fontWeight: _source == options[i].$1
                                  ? FontWeight.w600
                                  : FontWeight.w400,
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
        const SizedBox(height: 8),
        Text(
          hint,
          key: const Key('model_source_hint'),
          style: TextStyle(
            color: pal.inkSecondary.withValues(alpha: 0.88),
            fontSize: 12.5,
            height: 1.35,
          ),
        ),
      ],
    );
  }

  Widget _buildFooter(
    AppStrings s,
    MorandiPalette pal,
    Color hairline,
  ) {
    final ctaLabel = switch (_source) {
      _ModelSource.cn => s.modelCtaCn,
      _ModelSource.intl => s.modelCtaIntl,
      _ModelSource.local => s.modelCtaLocal,
    };

    final showPrimaryCta = widget.onboarding || _manageShowAcquire;
    final onlineBlockedByChip =
        _source != _ModelSource.local && !_isChipSupported;
    final selectedTarget = _targetForDevice(_selectedEntry);
    final versionUnknown =
        _source != _ModelSource.local &&
        !onlineBlockedByChip &&
        _isAppVersionUnknown(selectedTarget);
    final updateRequired =
        _source != _ModelSource.local &&
        !onlineBlockedByChip &&
        !versionUnknown &&
        _isTargetAppUpdateRequired(selectedTarget);
    final sourceUnpublished =
        _source != _ModelSource.local &&
        !onlineBlockedByChip &&
        !versionUnknown &&
        !updateRequired &&
        _resolveTargetDownloadUrl(selectedTarget, _source) == null;
    final disablePrimaryCta =
        _importing ||
        onlineBlockedByChip ||
        versionUnknown ||
        updateRequired ||
        sourceUnpublished;

    return Padding(
      padding: const EdgeInsets.fromLTRB(22, 10, 22, 16),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (_downloading)
            _buildDownloadProgressFooter(s, pal, hairline)
          else if (showPrimaryCta) ...[
            if (_importing && _importStage != null)
              _buildImportProgressStrip(s, pal, hairline),
            if (versionUnknown) ...[
              Text(
                s.modelVersionUnknownNotice,
                key: const Key('model_version_unknown_notice'),
                style: TextStyle(
                  color: pal.inkSecondary,
                  fontSize: 12.5,
                  height: 1.35,
                ),
              ),
              Align(
                alignment: Alignment.centerLeft,
                child: TextButton(
                  key: const Key('model_version_recheck_btn'),
                  onPressed: _refreshGuide,
                  style: TextButton.styleFrom(
                    foregroundColor: pal.accent,
                    padding: const EdgeInsets.symmetric(vertical: 4),
                    minimumSize: Size.zero,
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  ),
                  child: Text(
                    s.modelVersionRecheckBtn,
                    style: const TextStyle(fontSize: 12.5),
                  ),
                ),
              ),
              const SizedBox(height: 6),
            ] else if (updateRequired) ...[
              Text(
                s.modelUpdateRequiredNotice,
                key: const Key('model_update_required_notice'),
                style: TextStyle(
                  color: pal.inkSecondary,
                  fontSize: 12.5,
                  height: 1.35,
                ),
              ),
              const SizedBox(height: 8),
            ] else if (sourceUnpublished) ...[
              Text(
                s.modelSourceUnpublishedNotice,
                key: const Key('model_source_unpublished_notice'),
                style: TextStyle(
                  color: pal.inkSecondary,
                  fontSize: 12.5,
                  height: 1.35,
                ),
              ),
              const SizedBox(height: 8),
            ],
            FilledButton(
              key: const Key('model_primary_cta'),
              onPressed: disablePrimaryCta ? null : _handlePrimaryAction,
              style: FilledButton.styleFrom(
                backgroundColor: pal.accent,
                foregroundColor: pal.surfaceBottom,
                disabledBackgroundColor: pal.accent.withValues(alpha: 0.35),
                disabledForegroundColor: pal.surfaceBottom.withValues(alpha: 0.65),
                minimumSize: const Size(double.infinity, 48),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
              ),
              child: Text(
                _importing ? s.modelImportingLabel : ctaLabel,
                style: const TextStyle(
                  fontSize: 14.5,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ] else ...[
            if (_importing && _importStage != null)
              _buildImportProgressStrip(s, pal, hairline),
            Divider(height: 1, thickness: 0.8, color: hairline),
            TextButton(
              key: const Key('model_manage_import_btn'),
              onPressed: _importing ? null : _importFromFolder,
              style: TextButton.styleFrom(
                foregroundColor: pal.inkSecondary,
                disabledForegroundColor: pal.inkSecondary.withValues(alpha: 0.45),
                minimumSize: const Size(double.infinity, 44),
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 10),
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              ),
              child: Text(
                _importing
                    ? s.modelImportingLabel
                    : '${s.modelImportFolderBtn} ›',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(
                  fontSize: 13.5,
                  fontWeight: FontWeight.w400,
                ),
              ),
            ),
          ],
          if (widget.onboarding && widget.onRecheck != null) ...[
            const SizedBox(height: 6),
            TextButton(
              key: const Key('model_recheck_link'),
              onPressed: widget.rechecking ? null : () => widget.onRecheck!(),
              style: TextButton.styleFrom(
                foregroundColor: pal.inkSecondary,
                minimumSize: const Size(double.infinity, 36),
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              ),
              child: Text(
                widget.rechecking
                    ? s.modelRecheckingLabel
                    : s.modelRecheckLink,
                style: const TextStyle(fontSize: 12.5),
              ),
            ),
          ],
        ],
      ),
    );
  }
}

class _DownloadStageBar extends StatelessWidget {
  const _DownloadStageBar({
    super.key,
    required this.labels,
    required this.activeStep,
    required this.palette,
    required this.hairline,
  });

  final List<String> labels;
  final int activeStep;
  final MorandiPalette palette;
  final Color hairline;

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        for (var i = 0; i < labels.length; i++) ...[
          if (i > 0)
            Container(
              width: 14,
              height: 0.8,
              margin: const EdgeInsets.symmetric(horizontal: 5),
              color: i <= activeStep
                  ? palette.accent.withValues(alpha: 0.55)
                  : hairline,
            ),
          Flexible(
            flex: labels[i].length.clamp(4, 24),
            child: FittedBox(
              fit: BoxFit.scaleDown,
              alignment: i == 0
                  ? Alignment.centerLeft
                  : (i == labels.length - 1
                        ? Alignment.centerRight
                        : Alignment.center),
              child: _buildStep(i),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildStep(int index) {
    final completed = index < activeStep;
    final active = index == activeStep;
    final indicator = completed
        ? Icon(
            Icons.check_circle_rounded,
            size: 13,
            color: palette.accent,
          )
        : Container(
            width: active ? 8 : 7,
            height: active ? 8 : 7,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: active ? palette.accent : Colors.transparent,
              border: active
                  ? null
                  : Border.all(
                      color: palette.inkSecondary.withValues(alpha: 0.42),
                      width: 1.1,
                    ),
            ),
          );
    final labelColor = active
        ? palette.ink
        : (completed
              ? palette.inkSecondary
              : palette.inkSecondary.withValues(alpha: 0.55));
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        indicator,
        const SizedBox(width: 4),
        Text(
          labels[index],
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            color: labelColor,
            fontSize: 11.5,
            fontWeight: active ? FontWeight.w600 : FontWeight.w400,
          ),
        ),
      ],
    );
  }
}

class _ModalityGlyph extends StatelessWidget {
  const _ModalityGlyph({
    required this.isMusic,
    required this.pal,
    this.selected = false,
    this.muted = false,
    this.incompatible = false,
  });

  final bool isMusic;
  final MorandiPalette pal;
  final bool selected;
  final bool muted;
  final bool incompatible;

  @override
  Widget build(BuildContext context) {
    final bg = incompatible
        ? pal.ink.withValues(alpha: 0.05)
        : selected
        ? pal.accent.withValues(alpha: 0.14)
        : muted
        ? pal.ink.withValues(alpha: 0.04)
        : pal.ink.withValues(alpha: 0.06);
    final fg = incompatible
        ? pal.inkSecondary.withValues(alpha: 0.72)
        : selected
        ? pal.accent
        : muted
        ? pal.inkSecondary.withValues(alpha: 0.42)
        : pal.inkSecondary;

    return Container(
      width: 30,
      height: 30,
      alignment: Alignment.center,
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(8),
      ),
      child: incompatible
          ? Icon(Icons.error_outline_rounded, size: 17, color: fg)
          : PlayerIcon(
              isMusic ? PlayerSymbol.music : PlayerSymbol.broadcast,
              key: Key(
                isMusic
                    ? 'model_modality_icon_music'
                    : 'model_modality_icon_tts',
              ),
              size: 17,
              color: fg,
            ),
    );
  }
}

class _RadioDot extends StatelessWidget {
  const _RadioDot({
    required this.selected,
    required this.accent,
    required this.ink,
  });

  final bool selected;
  final Color accent;
  final Color ink;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: 19,
      height: 19,
      alignment: Alignment.center,
      decoration: BoxDecoration(
        shape: BoxShape.circle,
        border: Border.all(
          color: selected ? accent : ink.withValues(alpha: 0.36),
          width: selected ? 1.8 : 1.3,
        ),
      ),
      child: selected
          ? Container(
              width: 9,
              height: 9,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: accent,
              ),
            )
          : null,
    );
  }
}
