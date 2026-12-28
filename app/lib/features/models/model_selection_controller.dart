import 'dart:async';

import 'package:flutter/foundation.dart';

import '../../core/platform/models/model_benchmark.dart';
import 'model_catalog.dart';
import '../../core/platform/models/model_guide_info.dart';
import 'model_identity.dart';
import '../../core/platform/voice_models.dart';
import '../../core/platform/tts_platform_channel.dart';
import 'model_store_controller.dart';
import 'model_update.dart';

export 'model_store_controller.dart'
    show ActiveModelTransfer, ModelFeedback, ModelFeedbackKind, ModelStoreController;
export 'model_update.dart'
    show InstalledModelUpdate, resolveCatalogTargetForDevice;

/// Download/import source tab selected on `ModelSelectionPage`.
enum ModelSource { cn, intl, local }

const String _modelScopeCnResolveBase =
    'https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/';

/// Thin view controller for `ModelSelectionPage`.
///
/// Delegates all model inventory, engine status, benchmarks, device guide, and
/// unified single-flight transfer state (download & local import) to
/// [ModelStoreController]. Owns only page-local UI state: catalog selection,
/// source tab, catalog filtering, and version/chip gating.
///
/// When [store] is omitted (e.g. standalone widget tests), this controller
/// creates and disposes its own local [ModelStoreController].
class ModelSelectionController extends ChangeNotifier {
  ModelSelectionController({
    required VoicePlatformBridge bridge,
    required DeviceModelGuideInfo guide,
    required EngineStatus engineStatus,
    required this._onboarding,
    ModelStoreController? store,
    this._onModelReady,
    this.onFeedback,
  }) : _ownsStore = store == null,
       _store =
           store ??
           ModelStoreController(
             bridge: bridge,
             guide: guide,
             engineStatus: engineStatus,
           ) {
    if (_ownsStore) {
      // Initial values already seeded above.
    } else {
      // Avoid overwriting a shared store's richer state with fallback data.
      if (guide.displaySocCode.isNotEmpty ||
          _store.guide.displaySocCode.isEmpty) {
        _store.updateGuide(guide);
      }
      if (!_store.engineStatus.ready && engineStatus.ready) {
        _store.updateEngineStatus(engineStatus);
      }
    }
    _selectedLocalFileName = selectedLocalFileNameFromEngine(
      engineReady: _store.engineStatus.ready,
      activeSourceKey: _store.engineStatus.modelSourceKey,
      activeModelName: _store.engineStatus.modelName,
    );
    _store.addListener(_onStoreChanged);
    _store.addFeedbackListener(_onStoreFeedback);
    if (_onModelReady != null) {
      _store.addActivationListener(_onModelReady!);
    }
    _syncSelectionWithVisibleCatalog();
  }

  /// Resets cross-instance download tracking caches for isolated widget tests.
  @visibleForTesting
  static void resetDownloadTrackingForTest() {
    // ignore: invalid_use_of_visible_for_testing_member
    ModelStoreController.resetDownloadTrackingForTest();
  }

  final Object _origin = Object();
  ModelStoreController _store;
  bool _ownsStore;
  bool _onboarding;
  Future<void> Function()? _onModelReady;
  final void Function(ModelFeedback feedback)? onFeedback;

  ModelCatalog _bundledCatalog = ModelCatalog.bundled;
  ModelCatalog _catalog = ModelCatalog.bundled;
  String _selectedModelId = '';
  String? _selectedLocalFileName;
  ModelSource _source = ModelSource.cn;
  ModelSource _lastOnlineSource = ModelSource.cn;
  bool _sourceExplicitlyChosen = false;
  bool _catalogRefreshed = false;
  int _catalogReqGen = 0;
  int _bridgeGen = 0;
  int _storeGen = 0;
  bool _started = false;
  bool _manageShowAcquire = false;
  bool _disposed = false;

  // Read-only state accessors.
  Object get origin => _origin;
  ModelStoreController get store => _store;
  VoicePlatformBridge get bridge => _store.bridge;
  bool get onboarding => _onboarding;
  Future<void> Function()? get onModelReady => _onModelReady;
  ModelCatalog get catalog => _catalog;
  DeviceModelGuideInfo get guide => _store.guide;
  EngineStatus get engineStatus => _store.engineStatus;
  List<InstalledLocalModel> get installedLocal => _store.installedLocal;
  Map<String, ModelBenchmarkRecord> get benchmarks => _store.benchmarks;
  ActiveModelTransfer? get activeTransfer => _store.activeTransfer;
  String get selectedModelId => _selectedModelId;
  String? get selectedLocalFileName => _selectedLocalFileName;
  ModelSource get source => _source;
  ModelSource get effectiveOnlineSource =>
      _source == ModelSource.local ? _lastOnlineSource : _source;
  bool get importing => _store.importing;
  ModelDownloadStage? get importStage {
    final t = _store.activeTransfer;
    return (t != null && t.isLocalImport) ? t.stage : null;
  }

  double? get importProgress {
    final t = _store.activeTransfer;
    if (t == null || !t.isLocalImport) return null;
    if (t.stage == ModelDownloadStage.initializing) return null;
    return t.progress > 0 ? t.progress.clamp(0.0, 1.0) : null;
  }

  bool get downloading => _store.downloading;
  bool get switching => _store.switching;
  bool get cancelling => _store.cancelling;
  bool get manageShowAcquire => _manageShowAcquire;
  double get downloadProgress {
    final t = _store.activeTransfer;
    return (t != null && !t.isLocalImport) ? t.progress : 0.0;
  }

  ModelDownloadStage get downloadStage {
    final t = _store.activeTransfer;
    return (t != null && !t.isLocalImport)
        ? t.stage
        : ModelDownloadStage.downloading;
  }

  int get lastActiveDownloadStep => _store.activeTransfer?.lastActiveStep ?? 0;
  int get downloadedBytes => _store.activeTransfer?.processedBytes ?? 0;
  int get totalBytes => _store.activeTransfer?.totalBytes ?? -1;
  int get bytesPerSecond => _store.activeTransfer?.bytesPerSecond ?? 0;
  bool get isChipSupported => _store.isChipSupported;
  bool get isDisposed => _disposed;

  /// Ensures the backing store is started and kicks off initial page hydration.
  void start() {
    if (_disposed) return;
    _started = true;
    _store.start();
    if (!_ownsStore) {
      unawaited(_store.syncActiveTransfer());
    }
    unawaited(_loadInitialData());
  }

  @override
  void dispose() {
    _disposed = true;
    _store.removeListener(_onStoreChanged);
    _store.removeFeedbackListener(_onStoreFeedback);
    if (_onModelReady != null) {
      _store.removeActivationListener(_onModelReady!);
    }
    if (_ownsStore) {
      _store.dispose();
    }
    super.dispose();
  }

  void _notify() {
    if (!_disposed) {
      notifyListeners();
    }
  }

  void _onStoreChanged() {
    if (_disposed) return;
    final resolvedLocal = selectedLocalFileNameFromEngine(
      engineReady: _store.engineStatus.ready,
      activeSourceKey: _store.engineStatus.modelSourceKey,
      activeModelName: _store.engineStatus.modelName,
    );
    if (resolvedLocal != null) {
      _selectedLocalFileName = resolvedLocal;
    }
    _syncSelectionWithVisibleCatalog();
    _notify();
  }

  void _exitAcquireMode() {
    _manageShowAcquire = false;
    if (!onboarding && _source == ModelSource.local) {
      _source = _lastOnlineSource;
      _catalog = _fallbackCatalogForSource(_source);
    }
  }

  void _onStoreFeedback(ModelFeedback feedback) {
    if (_disposed) return;
    if (!onboarding &&
        (feedback.activatedModel ||
            feedback.kind == ModelFeedbackKind.downloadSuccess ||
            feedback.kind == ModelFeedbackKind.updateSuccess ||
            feedback.kind == ModelFeedbackKind.importSuccess ||
            ((feedback.kind == ModelFeedbackKind.selectedRestart ||
                    feedback.kind == ModelFeedbackKind.savedNeedsRestart) &&
                feedback.fromTransfer))) {
      _exitAcquireMode();
      _notify();
    }
    onFeedback?.call(feedback);
  }

  /// Replaces the backing store when `widget.store` changes in
  /// `didUpdateWidget`.
  void updateStore(
    ModelStoreController? nextStore, {
    required VoicePlatformBridge bridge,
    required DeviceModelGuideInfo guide,
    required EngineStatus engineStatus,
  }) {
    if (nextStore != null && identical(nextStore, _store)) return;
    if (nextStore == null && _ownsStore) return;
    _store.removeListener(_onStoreChanged);
    _store.removeFeedbackListener(_onStoreFeedback);
    if (_onModelReady != null) {
      _store.removeActivationListener(_onModelReady!);
    }
    if (_ownsStore) {
      _store.dispose();
    }
    _ownsStore = nextStore == null;
    _store =
        nextStore ??
        ModelStoreController(
          bridge: bridge,
          guide: guide,
          engineStatus: engineStatus,
        );
    _storeGen++;
    _bridgeGen++;
    _catalogReqGen++;
    _selectedLocalFileName = selectedLocalFileNameFromEngine(
      engineReady: _store.engineStatus.ready,
      activeSourceKey: _store.engineStatus.modelSourceKey,
      activeModelName: _store.engineStatus.modelName,
    );
    _store.addListener(_onStoreChanged);
    _store.addFeedbackListener(_onStoreFeedback);
    if (_onModelReady != null) {
      _store.addActivationListener(_onModelReady!);
    }
    _store.start();
    if (_started && !_disposed) {
      if (!_ownsStore) {
        unawaited(_store.syncActiveTransfer());
      }
      unawaited(_loadInitialData());
      if (_catalogRefreshed && _source != ModelSource.local) {
        unawaited(_refreshRemoteCatalog());
      }
    }
    _onStoreChanged();
  }

  /// Updates the active platform bridge when the parent widget rebuilds with a
  /// new instance.
  void updateBridge(VoicePlatformBridge nextBridge) {
    if (identical(nextBridge, _store.bridge)) return;
    _storeGen++;
    _bridgeGen++;
    _catalogReqGen++;
    _store.updateBridge(nextBridge);
    _notify();
  }

  /// Syncs `widget.onboarding` from `didUpdateWidget` so reused page states
  /// keep catalog filtering and acquire controls consistent.
  void updateWidgetConfig({required bool onboarding}) {
    if (onboarding == _onboarding) return;
    _onboarding = onboarding;
    _syncSelectionWithVisibleCatalog();
    _notify();
  }

  /// Updates the `onModelReady` callback when the parent widget rebuilds.
  void updateOnModelReady(Future<void> Function()? nextCallback) {
    if (identical(nextCallback, _onModelReady)) return;
    if (_onModelReady != null) {
      _store.removeActivationListener(_onModelReady!);
    }
    _onModelReady = nextCallback;
    if (_onModelReady != null) {
      _store.addActivationListener(_onModelReady!);
    }
  }

  /// Syncs updated `widget.guide` from `didUpdateWidget`.
  void updateGuide(DeviceModelGuideInfo nextGuide) {
    _store.updateGuide(nextGuide);
  }

  /// Syncs updated `widget.engineStatus` from `didUpdateWidget`.
  void updateEngineStatus(EngineStatus nextStatus) {
    _store.updateEngineStatus(nextStatus);
  }

  ModelCatalog _fallbackCatalogForSource(ModelSource source) {
    if (source == ModelSource.local) return _bundledCatalog;
    final sourceKey = source == ModelSource.cn ? 'cn' : 'intl';
    return _store.cachedRemoteCatalog(sourceKey) ?? _bundledCatalog;
  }

  /// Syncs the locale-derived default download source from
  /// `didChangeDependencies`.
  void syncAutoSource(ModelSource autoSource) {
    if (!_sourceExplicitlyChosen) {
      final changed = _source != autoSource;
      _source = autoSource;
      if (autoSource != ModelSource.local) {
        _lastOnlineSource = autoSource;
      }
      if (_catalogRefreshed && changed) {
        _applyCatalog(_fallbackCatalogForSource(_source));
        unawaited(_refreshRemoteCatalog());
        return;
      }
    }
    if (!_catalogRefreshed) {
      _catalogRefreshed = true;
      unawaited(_refreshRemoteCatalog());
    }
  }

  void selectCatalogModel(String modelId) {
    if (_disposed) return;
    _selectedModelId = modelId;
    if (!onboarding) {
      _manageShowAcquire = true;
    }
    notifyListeners();
  }

  void selectSource(ModelSource next) {
    if (_source == next || _disposed) return;
    final fallbackCatalog = _fallbackCatalogForSource(next);
    _source = next;
    if (next != ModelSource.local) {
      _lastOnlineSource = next;
    }
    _sourceExplicitlyChosen = true;
    _catalog = fallbackCatalog;
    _syncSelectionWithVisibleCatalog();
    notifyListeners();
    if (next == ModelSource.local) {
      // Invalidate any in-flight remote catalog response across controllers.
      _catalogReqGen++;
      _store.invalidateRemoteCatalogFetches();
    } else {
      unawaited(_refreshRemoteCatalog());
    }
  }

  Future<void> _loadInitialData() async {
    await Future.wait([
      _loadBundledFallback(),
      refreshInstalledLocal(),
      if (!onboarding) refreshBenchmarks(),
      if (!onboarding && guide.displaySocCode.isEmpty) refreshGuide(),
    ]);
  }

  Future<void> refreshBenchmarks() => _store.refreshBenchmarks();

  ModelBenchmarkRecord? benchmarkForModel({
    required String sourceKey,
    required String modelName,
  }) {
    final composite = ModelBenchmarkRecord.recordKey(sourceKey, modelName);
    return _store.benchmarks[composite];
  }

  ModelBenchmarkRecord? benchmarkForInstalledItem(InstalledLocalModel item) {
    if (item.isBbpack) {
      final exactSource = item.sourceKey?.trim() ?? '';
      if (exactSource.isEmpty) return null;
      return benchmarkForModel(
        sourceKey: exactSource,
        modelName: item.effectiveModelName,
      );
    }
    return benchmarkForModel(
      sourceKey: privateFilesSourceKey,
      modelName: item.fileName,
    );
  }

  Future<void> refreshGuide() => _store.refreshGuide();

  Future<void> _loadBundledFallback() async {
    final parsed = await ModelCatalog.ensureBundledLoaded();
    if (_disposed) return;
    _bundledCatalog = parsed;
    if (_source == ModelSource.local ||
        _store.cachedRemoteCatalog(
              _source == ModelSource.cn ? 'cn' : 'intl',
            ) ==
            null) {
      _applyCatalog(parsed);
    }
  }

  Future<void> _refreshRemoteCatalog() async {
    if (_source == ModelSource.local) {
      _catalogReqGen++;
      _store.invalidateRemoteCatalogFetches();
      return;
    }
    final currentStore = _store;
    final currentBridge = _store.bridge;
    final storeGen = _storeGen;
    final bridgeGen = _bridgeGen;
    final targetSource = _source;
    final gen = ++_catalogReqGen;
    final sourceKey = targetSource == ModelSource.cn ? 'cn' : 'intl';
    final parsed = await currentStore.fetchRemoteCatalog(
      source: sourceKey,
      force: true,
    );
    if (_disposed ||
        storeGen != _storeGen ||
        bridgeGen != _bridgeGen ||
        gen != _catalogReqGen ||
        !identical(_store, currentStore) ||
        !identical(_store.bridge, currentBridge)) {
      return;
    }
    if (parsed != null) {
      _applyCatalog(parsed);
    } else {
      // Never bleed a previous source's remote catalog into a failed source.
      _applyCatalog(
        currentStore.cachedRemoteCatalog(sourceKey) ?? _bundledCatalog,
      );
    }
  }

  Future<void> refreshInstalledLocal() => _store.refreshInstalledLocal();

  Future<void> refreshEngineStatus() => _store.refreshEngineStatus();

  void _applyCatalog(ModelCatalog next) {
    _catalog = next;
    _syncSelectionWithVisibleCatalog();
    _notify();
  }

  bool get hasExternalActiveRow => isExternalActiveSource(
    engineReady: engineStatus.ready,
    activeSourceKey: engineStatus.modelSourceKey,
    activeModelName: engineStatus.modelName,
    hasInstalledMatch: installedLocal.any(
      (item) => item.matchesActiveEngine(engineStatus),
    ),
  );

  /// True when a `.bbpack` was upgraded in place on disk (same `packId`,
  /// different `sourceKey`) while the previous version stays loaded in memory.
  bool get hasSupersededActiveBbpackRow => isSupersededActiveBbpack(
    engineReady: engineStatus.ready,
    activeSourceKey: engineStatus.modelSourceKey,
    activeModelName: engineStatus.modelName,
    hasExactInstalledMatch: installedLocal.any(
      (item) => item.matchesActiveEngine(engineStatus),
    ),
    installedBbpackPackIds: installedLocal
        .where((item) => item.isBbpack)
        .map((item) => item.packId),
  );

  bool _installedItemMatchesEntry(
    InstalledLocalModel item,
    ModelCatalogEntry entry,
  ) => installedModelMatchesCatalogEntry(
    isBbpack: item.isBbpack,
    fileName: item.fileName,
    modelId: item.modelId,
    packId: item.packId,
    entryId: entry.id,
    targetFileNames: entry.targets.values.map((t) => t.fileName),
  );

  ModelCatalogEntry? catalogEntryForInstalledItem(InstalledLocalModel item) {
    for (final entry in _catalog.models) {
      if (entry.status == ModelCatalogStatus.comingSoon) continue;
      if (_installedItemMatchesEntry(item, entry)) {
        return entry;
      }
    }
    return null;
  }

  bool isCatalogEntryInstalled(ModelCatalogEntry entry) {
    if (entry.status == ModelCatalogStatus.comingSoon) return false;
    for (final item in installedLocal) {
      if (!item.compatible) continue;
      if (_installedItemMatchesEntry(item, entry)) {
        return true;
      }
    }
    if (hasExternalActiveRow) {
      final activeStem = modelFileStem(engineStatus.modelName, '.qtts');
      final entryId = entry.id.trim().toLowerCase();
      if (activeStem.isNotEmpty && activeStem == entryId) {
        return true;
      }
    }
    return false;
  }

  List<ModelCatalogEntry> get visibleCatalogModels {
    if (onboarding) return _catalog.models;
    return _catalog.models
        .where((e) => !isCatalogEntryInstalled(e))
        .toList(growable: false);
  }

  void _syncSelectionWithVisibleCatalog() {
    final available = visibleCatalogModels
        .where((m) => m.status == ModelCatalogStatus.available)
        .toList(growable: false);
    if (available.isEmpty) {
      _selectedModelId = '';
      if (!onboarding) {
        _exitAcquireMode();
      }
    } else if (!available.any((m) => m.id == _selectedModelId)) {
      _selectedModelId = available.first.id;
    }
  }

  ModelCatalogEntry? get selectedEntry {
    for (final entry in visibleCatalogModels) {
      if (entry.id == _selectedModelId &&
          entry.status == ModelCatalogStatus.available) {
        return entry;
      }
    }
    return null;
  }

  ModelTargetArtifact? targetForDevice(ModelCatalogEntry? entry) =>
      resolveCatalogTargetForDevice(entry, guide);

  /// Returns an available update for [item] against the page's current catalog.
  InstalledModelUpdate? availableUpdateForInstalledItem(
    InstalledLocalModel item,
  ) => resolveAvailableModelUpdate(
    item: item,
    catalog: _catalog,
    guide: guide,
  );

  /// True when any installed model has a newer compatible update in [_catalog].
  bool get hasAvailableUpdates {
    for (final item in installedLocal) {
      if (availableUpdateForInstalledItem(item) != null) return true;
    }
    return false;
  }

  /// True when the active catalog OR any cached online source catalog (`cn` /
  /// `intl`) has an available update for currently installed models.
  ///
  /// Keeps the online source selector visible after switching to a mirror that
  /// is offline or has no newer artifact so the user can switch back freely.
  bool get hasAnyCachedAvailableUpdates {
    if (hasAvailableUpdates) return true;
    for (final sourceKey in const ['cn', 'intl']) {
      final cached = _store.cachedRemoteCatalog(sourceKey);
      if (cached == null) continue;
      for (final item in installedLocal) {
        if (resolveAvailableModelUpdate(
              item: item,
              catalog: cached,
              guide: guide,
            ) !=
            null) {
          return true;
        }
      }
    }
    return false;
  }

  /// Downloads and installs a verified update for an installed `.bbpack` model.
  ///
  /// Enforces the same app-version and source gates as fresh downloads.
  /// Active models (or any install when the engine is not ready) hot-reload;
  /// inactive models update on disk without interrupting playback.
  Future<void> updateInstalledModel(InstalledLocalModel item) async {
    if (_source == ModelSource.local ||
        _store.hasActiveTransfer ||
        _store.switching ||
        !isChipSupported) {
      return;
    }
    final update = availableUpdateForInstalledItem(item);
    if (update == null) return;
    final target = update.target;
    if (guide.appVersionCode <= 0 || isAppVersionUnknown(target)) {
      _store.emitFeedback(
        const ModelFeedback(ModelFeedbackKind.versionUnknown),
      );
      return;
    }
    if (isTargetAppUpdateRequired(target)) {
      _store.emitFeedback(
        const ModelFeedback(ModelFeedbackKind.updateRequired),
      );
      return;
    }
    final url = resolveTargetDownloadUrl(target, _source);
    if (url == null) {
      _store.emitFeedback(
        const ModelFeedback(ModelFeedbackKind.sourceUnpublished),
      );
      return;
    }
    final activePackId = parseBbpackPackId(engineStatus.modelSourceKey);
    final isTargetActive =
        item.matchesActiveEngine(engineStatus) ||
        (item.packId != null &&
            item.packId!.isNotEmpty &&
            activePackId == item.packId);
    await _store.downloadModel(
      url: url,
      fileName: target.fileName,
      expectedSha256: target.sha256,
      expectedBytes: target.sizeBytes,
      origin: _origin,
      activate: isTargetActive || !engineStatus.ready,
      isUpdate: true,
    );
  }

  bool isTargetAppUpdateRequired(ModelTargetArtifact? target) {
    if (target == null) return false;
    return target.minAppVersionCode > 0 &&
        guide.appVersionCode > 0 &&
        target.minAppVersionCode > guide.appVersionCode;
  }

  bool isAppVersionUnknown(ModelTargetArtifact? target) {
    if (target == null) return false;
    return target.minAppVersionCode > 0 && guide.appVersionCode <= 0;
  }

  String? resolveTargetDownloadUrl(
    ModelTargetArtifact? target,
    ModelSource source,
  ) {
    if (target == null || !target.isDirectDownload) return null;
    return switch (source) {
      ModelSource.cn =>
        target.cnPath.isNotEmpty
            ? '$_modelScopeCnResolveBase${target.cnPath}'
            : null,
      ModelSource.intl => target.intlUrl.isNotEmpty ? target.intlUrl : null,
      ModelSource.local => null,
    };
  }

  String chipBadgeText() {
    final code = guide.displaySocCode.trim();
    final arch = guide.hexagonArch.trim();
    return [if (code.isNotEmpty) code, if (arch.isNotEmpty) arch].join(' · ');
  }

  Future<void> selectInstalledModel(String fileName) async {
    if (_store.hasActiveTransfer || _store.switching) return;
    final currentStore = _store;
    final currentBridge = _store.bridge;
    final storeGen = _storeGen;
    final bridgeGen = _bridgeGen;
    final selected = await currentStore.selectInstalledModel(
      fileName,
      origin: _origin,
    );
    if (_disposed ||
        selected == null ||
        storeGen != _storeGen ||
        bridgeGen != _bridgeGen ||
        !identical(_store, currentStore) ||
        !identical(_store.bridge, currentBridge)) {
      return;
    }
    _selectedLocalFileName = selected;
    _notify();
  }

  Future<void> deleteInstalledModel(InstalledLocalModel item) async {
    if (_store.hasActiveTransfer || _store.switching || _disposed) return;
    final currentStore = _store;
    final currentBridge = _store.bridge;
    final storeGen = _storeGen;
    final bridgeGen = _bridgeGen;
    final ok = await currentStore.deleteInstalledModel(
      item,
      refreshBenchmarksAfter: !onboarding,
    );
    if (_disposed ||
        !ok ||
        storeGen != _storeGen ||
        bridgeGen != _bridgeGen ||
        !identical(_store, currentStore) ||
        !identical(_store.bridge, currentBridge)) {
      return;
    }
    if (_selectedLocalFileName == item.fileName) {
      _selectedLocalFileName = null;
      _notify();
    }
  }

  Future<void> handlePrimaryAction() async {
    if (_store.hasActiveTransfer || _store.switching) return;
    if (_source == ModelSource.local) {
      await importFromFile();
      return;
    }
    if (!isChipSupported) {
      return;
    }
    final target = targetForDevice(selectedEntry);
    if (isAppVersionUnknown(target)) {
      _store.emitFeedback(
        const ModelFeedback(ModelFeedbackKind.versionUnknown),
      );
      return;
    }
    if (isTargetAppUpdateRequired(target)) {
      _store.emitFeedback(
        const ModelFeedback(ModelFeedbackKind.updateRequired),
      );
      return;
    }
    final url = resolveTargetDownloadUrl(target, _source);
    if (target == null || url == null) {
      _store.emitFeedback(
        const ModelFeedback(ModelFeedbackKind.sourceUnpublished),
      );
      return;
    }
    await _store.downloadModel(
      url: url,
      fileName: target.fileName,
      expectedSha256: target.sha256,
      expectedBytes: target.sizeBytes,
      origin: _origin,
    );
  }

  Future<void> cancelDownload() => _store.cancelActiveTransfer();

  Future<void> cancelActiveTransfer() => _store.cancelActiveTransfer();

  Future<void> importFromFile() => _store.importFromFile(origin: _origin);

  Future<void> importFromFolder() => _store.importFromFolder(origin: _origin);

  Future<void> notifyEngineChanged() => _store.notifyEngineChanged();
}
