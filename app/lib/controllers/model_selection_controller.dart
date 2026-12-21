import 'dart:async';

import 'package:flutter/foundation.dart';

import '../models/model_benchmark.dart';
import '../models/model_catalog.dart';
import '../models/model_guide_info.dart';
import '../models/model_identity.dart';
import '../models/voice_models.dart';
import '../services/tts_platform_channel.dart';

/// Download/import source tab selected on `ModelSelectionPage`.
enum ModelSource { cn, intl, local }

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

/// Typed feedback emitted by [ModelSelectionController] so the UI layer maps
/// outcomes to localized snackbars without holding a `BuildContext` inside the
/// controller.
enum ModelFeedbackKind {
  downloadSuccess,
  selectedRestart,
  savedNeedsRestart,
  selectedActive,
  selectFailed,
  deleted,
  deleteFailed,
  importSuccess,
  errorMessage,
  versionUnknown,
  updateRequired,
  sourceUnpublished,
}

class ModelFeedback {
  const ModelFeedback(
    this.kind, {
    this.code,
    this.count = 0,
    this.isImport = false,
  });

  final ModelFeedbackKind kind;
  final String? code;
  final int count;
  final bool isImport;
}

/// Owns all state, catalog/local hydration, chip-support gating, and background
/// download reattachment/lifecycle logic for `ModelSelectionPage`.
class ModelSelectionController extends ChangeNotifier {
  ModelSelectionController({
    required this._bridge,
    required this._guide,
    required this._engineStatus,
    required this._onboarding,
    this._onModelReady,
    this.onFeedback,
  }) {
    _selectedLocalFileName = selectedLocalFileNameFromEngine(
      engineReady: _engineStatus.ready,
      activeSourceKey: _engineStatus.modelSourceKey,
      activeModelName: _engineStatus.modelName,
    );
    _syncSelectionWithVisibleCatalog();
  }

  // Isolate-wide monotonic IDs so recreated page instances never collide.
  static int _nextDownloadRequestId = 1;
  static int _nextImportSessionSeq = 1;
  static const int _maxTrackedDownloadIds = 64;
  static final Set<int> _notifiedReadyRequestIds = <int>{};
  static final Set<String> _notifiedReadyImportSessionIds = <String>{};
  static final Set<int> _abortedRequestIds = <int>{};

  /// Resets cross-instance download tracking caches for isolated widget tests.
  @visibleForTesting
  static void resetDownloadTrackingForTest() {
    _notifiedReadyRequestIds.clear();
    _notifiedReadyImportSessionIds.clear();
    _abortedRequestIds.clear();
  }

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

  static bool _claimImportReadyNotification(int? requestId, String? sessionId) {
    if (!_claimReadyNotification(requestId)) return false;
    final sid = sessionId?.trim();
    if (sid == null || sid.isEmpty) return true;
    if (_notifiedReadyImportSessionIds.contains(sid)) return false;
    _notifiedReadyImportSessionIds.add(sid);
    while (_notifiedReadyImportSessionIds.length > _maxTrackedDownloadIds) {
      _notifiedReadyImportSessionIds.remove(
        _notifiedReadyImportSessionIds.first,
      );
    }
    return true;
  }

  static void _recordAbortedRequestId(int requestId) {
    _abortedRequestIds.add(requestId);
    while (_abortedRequestIds.length > _maxTrackedDownloadIds) {
      _abortedRequestIds.remove(_abortedRequestIds.first);
    }
  }

  VoicePlatformBridge _bridge;
  bool _onboarding;
  Future<void> Function()? _onModelReady;
  final void Function(ModelFeedback feedback)? onFeedback;

  VoicePlatformBridge get bridge => _bridge;
  bool get onboarding => _onboarding;
  Future<void> Function()? get onModelReady => _onModelReady;

  /// Updates the active platform bridge when the parent widget rebuilds with a
  /// new instance, isolating any in-flight download or local import session and
  /// sequence numbers from the previous bridge.
  void updateBridge(VoicePlatformBridge nextBridge) {
    if (identical(nextBridge, _bridge)) return;
    final wasSubscribed = _downloadSub != null;
    _bridge = nextBridge;
    _bridgeGen++;
    _downloadSessionGen++;
    _engineStatusGen++;
    _guideReqGen++;
    _catalogReqGen++;
    _lastSeenDownloadSeq = 0;
    _clearDownloadUiState();
    _clearImportUiState();
    _downloadSub?.cancel();
    _downloadSub = null;
    if (wasSubscribed && !_disposed) {
      _downloadSub = _bridge.modelDownloadEvents.listen(_onDownloadEvent);
      unawaited(_syncActiveDownload());
    }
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
    _onModelReady = nextCallback;
  }

  ModelCatalog _bundledCatalog = ModelCatalog.bundled;
  ModelCatalog _catalog = ModelCatalog.bundled;
  final Map<ModelSource, ModelCatalog> _remoteCatalogBySource = {};
  DeviceModelGuideInfo _guide;
  EngineStatus _engineStatus;
  List<InstalledLocalModel> _installedLocal = const [];
  Map<String, ModelBenchmarkRecord> _benchmarks = const {};
  String _selectedModelId = '';
  String? _selectedLocalFileName;
  ModelSource _source = ModelSource.cn;
  bool _sourceExplicitlyChosen = false;
  bool _catalogRefreshed = false;
  int _catalogReqGen = 0;
  int _guideReqGen = 0;
  bool _importing = false;
  bool _ownsActiveImportFuture = false;
  ModelDownloadStage? _importStage;
  double? _importProgress;
  String? _activeImportSessionId;
  bool _downloading = false;
  bool _ownsActiveDownloadFuture = false;
  bool _cancelling = false;
  int _bridgeGen = 0;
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
  bool _disposed = false;

  // Read-only state accessors.
  ModelCatalog get catalog => _catalog;
  DeviceModelGuideInfo get guide => _guide;
  EngineStatus get engineStatus => _engineStatus;
  List<InstalledLocalModel> get installedLocal => _installedLocal;
  Map<String, ModelBenchmarkRecord> get benchmarks => _benchmarks;
  String get selectedModelId => _selectedModelId;
  String? get selectedLocalFileName => _selectedLocalFileName;
  ModelSource get source => _source;
  bool get importing => _importing;
  ModelDownloadStage? get importStage => _importStage;
  double? get importProgress => _importProgress;
  bool get downloading => _downloading;
  bool get cancelling => _cancelling;
  bool get manageShowAcquire => _manageShowAcquire;
  double get downloadProgress => _downloadProgress;
  ModelDownloadStage get downloadStage => _downloadStage;
  int get lastActiveDownloadStep => _lastActiveDownloadStep;
  int get downloadedBytes => _downloadedBytes;
  int get totalBytes => _totalBytes;
  int get bytesPerSecond => _bytesPerSecond;
  bool get isChipSupported =>
      _guide.chipSupportState == ChipSupportState.supported;
  bool get isDisposed => _disposed;

  /// Subscribes to native download events, reattaches to any in-flight
  /// download, and kicks off initial catalog/local/benchmark hydration.
  void start() {
    _downloadSub = bridge.modelDownloadEvents.listen(_onDownloadEvent);
    unawaited(_syncActiveDownload());
    unawaited(_loadInitialData());
  }

  @override
  void dispose() {
    _disposed = true;
    _downloadSub?.cancel();
    super.dispose();
  }

  void _notify() {
    if (!_disposed) {
      notifyListeners();
    }
  }

  void _emitFeedback(ModelFeedback feedback) {
    if (!_disposed) {
      onFeedback?.call(feedback);
    }
  }

  /// Syncs updated `widget.guide` from `didUpdateWidget`.
  void updateGuide(DeviceModelGuideInfo nextGuide) {
    if (nextGuide == _guide) return;
    final wasSupported = isChipSupported;
    _guideReqGen++;
    _guide = nextGuide;
    if (!isChipSupported && _downloading) {
      _abortDownloadForUnsupportedChip();
      _notify();
    } else if (_downloading &&
        !_ownsActiveDownloadFuture &&
        _activeDownloadRequestId != null &&
        _abortedRequestIds.contains(_activeDownloadRequestId)) {
      _downloadSessionGen++;
      _clearDownloadUiState();
      _notify();
    } else if (!wasSupported && isChipSupported && !_downloading) {
      unawaited(_syncActiveDownload());
      _notify();
    } else {
      _notify();
    }
  }

  /// Syncs updated `widget.engineStatus` from `didUpdateWidget`.
  void updateEngineStatus(EngineStatus nextStatus) {
    if (nextStatus == _engineStatus) return;
    _engineStatus = nextStatus;
    _syncSelectionWithVisibleCatalog();
    _notify();
  }

  /// Syncs the locale-derived default download source from
  /// `didChangeDependencies`.
  void syncAutoSource(ModelSource autoSource) {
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
    final fallbackCatalog = next == ModelSource.local
        ? _bundledCatalog
        : (_remoteCatalogBySource[next] ?? _bundledCatalog);
    _source = next;
    _sourceExplicitlyChosen = true;
    _catalog = fallbackCatalog;
    _syncSelectionWithVisibleCatalog();
    notifyListeners();
    if (next == ModelSource.local) {
      // Invalidate any in-flight remote catalog response.
      _catalogReqGen++;
    } else {
      unawaited(_refreshRemoteCatalog());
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

  void _clearImportUiState() {
    _importing = false;
    _ownsActiveImportFuture = false;
    _importStage = null;
    _importProgress = null;
    _activeImportSessionId = null;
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
    unawaited(bridge.cancelModelDownload());
  }

  int _stepForActiveStage(ModelDownloadStage stage) => switch (stage) {
    ModelDownloadStage.downloading || ModelDownloadStage.copying => 0,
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

  void _applyActiveLocalImport(
    ModelDownloadProgress snapshot, {
    required bool reattach,
  }) {
    if (snapshot.seq != null && snapshot.seq! > _lastSeenDownloadSeq) {
      _lastSeenDownloadSeq = snapshot.seq!;
    }
    if (reattach) {
      _importing = true;
      _ownsActiveImportFuture = false;
      _activeImportSessionId = snapshot.sessionId;
    }
    _importStage = snapshot.stage;
    _importProgress = snapshot.stage == ModelDownloadStage.initializing
        ? null
        : (snapshot.progress > 0 ? snapshot.progress.clamp(0.0, 1.0) : null);
  }

  Future<void> _finalizeReattachedLocalImportTerminal(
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
      if (_claimImportReadyNotification(event.requestId, event.sessionId)) {
        await onModelReady?.call();
      }
      if (_disposed || sessionGen != _downloadSessionGen) return;
      await Future.wait([
        refreshInstalledLocal(),
        refreshBenchmarks(),
        refreshEngineStatus(),
      ]);
      if (_disposed || sessionGen != _downloadSessionGen || !showResultSnack) {
        return;
      }
      if (stage == ModelDownloadStage.completed) {
        _emitFeedback(
          ModelFeedback(
            ModelFeedbackKind.importSuccess,
            count: event.importedCount ?? event.totalFiles ?? 1,
          ),
        );
      } else {
        _emitFeedback(
          ModelFeedback(
            event.requiresRestart == true
                ? ModelFeedbackKind.selectedRestart
                : ModelFeedbackKind.savedNeedsRestart,
          ),
        );
      }
      return;
    }
    if (_disposed || sessionGen != _downloadSessionGen) return;
    await Future.wait([
      refreshInstalledLocal(),
      refreshBenchmarks(),
      refreshEngineStatus(),
    ]);
    if (_disposed || sessionGen != _downloadSessionGen || !showResultSnack) {
      return;
    }
    if (stage == ModelDownloadStage.failed) {
      _emitFeedback(
        ModelFeedback(
          ModelFeedbackKind.errorMessage,
          code: event.code,
          isImport: true,
        ),
      );
    }
  }

  Future<void> _syncActiveDownload() async {
    if (_ownsActiveDownloadFuture || _ownsActiveImportFuture) return;
    final sessionGen = _downloadSessionGen;
    final snapshot = await bridge.getActiveModelDownload();
    if (_disposed ||
        snapshot == null ||
        snapshot.isTerminal ||
        sessionGen != _downloadSessionGen ||
        _ownsActiveDownloadFuture ||
        _ownsActiveImportFuture) {
      return;
    }
    final seq = snapshot.seq;
    if (seq != null && seq <= _lastSeenDownloadSeq) return;
    if (snapshot.isLocalImport) {
      if (_importing && seq == null) return;
      _applyActiveLocalImport(snapshot, reattach: true);
      notifyListeners();
      return;
    }
    if (!isChipSupported) return;
    if (snapshot.requestId != null &&
        _abortedRequestIds.contains(snapshot.requestId)) {
      if (_isReattachedToRequest(snapshot)) {
        _downloadSessionGen++;
        _clearDownloadUiState();
        notifyListeners();
      }
      return;
    }
    if (_downloading && seq == null) return;
    _applyActiveSnapshot(snapshot, reattach: true);
    notifyListeners();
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
      if (_claimImportReadyNotification(event.requestId, event.sessionId)) {
        await onModelReady?.call();
      }
      if (_disposed || sessionGen != _downloadSessionGen) {
        return;
      }
      await Future.wait([
        refreshInstalledLocal(),
        refreshBenchmarks(),
        refreshEngineStatus(),
      ]);
      if (_disposed ||
          sessionGen != _downloadSessionGen ||
          _guide.chipSupportState != ChipSupportState.supported ||
          !showResultSnack) {
        return;
      }
      if (stage == ModelDownloadStage.completed) {
        _emitFeedback(const ModelFeedback(ModelFeedbackKind.downloadSuccess));
      } else {
        _emitFeedback(
          ModelFeedback(
            event.requiresRestart == true
                ? ModelFeedbackKind.selectedRestart
                : ModelFeedbackKind.savedNeedsRestart,
          ),
        );
      }
      return;
    }
    if (_disposed || sessionGen != _downloadSessionGen) return;
    await Future.wait([
      refreshInstalledLocal(),
      refreshBenchmarks(),
      refreshEngineStatus(),
    ]);
    if (_disposed || sessionGen != _downloadSessionGen || !showResultSnack) {
      return;
    }
    if (stage == ModelDownloadStage.failed) {
      _emitFeedback(
        ModelFeedback(ModelFeedbackKind.errorMessage, code: event.code),
      );
    }
  }

  void _onDownloadEvent(ModelDownloadProgress event) {
    if (_disposed) return;
    if (event.isLocalImport) {
      final seq = event.seq;
      if (seq != null && seq <= _lastSeenDownloadSeq) return;
      final sid = event.sessionId;
      if (!_importing) {
        if (event.isTerminal) {
          if (seq != null) _lastSeenDownloadSeq = seq;
          final sessionGen = _downloadSessionGen;
          final callback = onModelReady;
          final stage = event.stage;
          final installSucceededNotActive =
              stage == ModelDownloadStage.failed &&
              event.code == 'OK' &&
              event.initialized == false;
          if (!onboarding &&
              (stage == ModelDownloadStage.completed ||
                  installSucceededNotActive)) {
            _manageShowAcquire = false;
            notifyListeners();
          }
          unawaited(
            _finalizeReattachedLocalImportTerminal(
              event,
              sessionGen: sessionGen,
              onModelReady: callback,
            ),
          );
          return;
        }
        if (event.stage != ModelDownloadStage.copying &&
            event.stage != ModelDownloadStage.verifying &&
            event.stage != ModelDownloadStage.installing &&
            event.stage != ModelDownloadStage.extracting &&
            event.stage != ModelDownloadStage.initializing) {
          return;
        }
        _applyActiveLocalImport(event, reattach: true);
        notifyListeners();
        return;
      }
      if (sid == null || sid != _activeImportSessionId) return;
      if (_ownsActiveImportFuture) {
        if (event.stage != ModelDownloadStage.copying &&
            event.stage != ModelDownloadStage.verifying &&
            event.stage != ModelDownloadStage.installing &&
            event.stage != ModelDownloadStage.extracting &&
            event.stage != ModelDownloadStage.initializing) {
          return;
        }
        _applyActiveLocalImport(event, reattach: false);
        notifyListeners();
        return;
      }
      if (event.isTerminal) {
        if (seq != null) _lastSeenDownloadSeq = seq;
        final sessionGen = _downloadSessionGen;
        final callback = onModelReady;
        final stage = event.stage;
        final installSucceededNotActive =
            stage == ModelDownloadStage.failed &&
            event.code == 'OK' &&
            event.initialized == false;
        _clearImportUiState();
        if (!onboarding &&
            (stage == ModelDownloadStage.completed ||
                installSucceededNotActive)) {
          _manageShowAcquire = false;
        }
        notifyListeners();
        unawaited(
          _finalizeReattachedLocalImportTerminal(
            event,
            sessionGen: sessionGen,
            onModelReady: callback,
          ),
        );
        return;
      }
      if (event.stage != ModelDownloadStage.copying &&
          event.stage != ModelDownloadStage.verifying &&
          event.stage != ModelDownloadStage.installing &&
          event.stage != ModelDownloadStage.extracting &&
          event.stage != ModelDownloadStage.initializing) {
        return;
      }
      _applyActiveLocalImport(event, reattach: false);
      notifyListeners();
      return;
    }
    final seq = event.seq;
    if (seq != null && seq <= _lastSeenDownloadSeq) return;
    if (event.requestId != null &&
        _abortedRequestIds.contains(event.requestId)) {
      if (seq != null) _lastSeenDownloadSeq = seq;
      if (_isReattachedToRequest(event)) {
        _downloadSessionGen++;
        _clearDownloadUiState();
        notifyListeners();
      }
      return;
    }

    if (!_downloading) {
      if (event.isTerminal) {
        // Record terminal seq so an older getActiveModelDownload() response cannot resurrect it.
        if (seq != null) _lastSeenDownloadSeq = seq;
        final stage = event.stage;
        final installSucceededNotActive =
            stage == ModelDownloadStage.failed &&
            event.code == 'OK' &&
            event.initialized == false;
        final sessionGen = _downloadSessionGen;
        final callback = onModelReady;
        if (!onboarding &&
            (stage == ModelDownloadStage.completed ||
                installSucceededNotActive)) {
          _manageShowAcquire = false;
          notifyListeners();
        }
        unawaited(
          _finalizeReattachedTerminal(
            event,
            sessionGen: sessionGen,
            onModelReady: callback,
            showResultSnack: isChipSupported,
          ),
        );
        return;
      }
      if (!isChipSupported) return;
      _applyActiveSnapshot(event, reattach: true);
      notifyListeners();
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
      _applyActiveSnapshot(event, reattach: false);
      notifyListeners();
      return;
    }

    if (event.isTerminal) {
      if (seq != null) _lastSeenDownloadSeq = seq;
      final sessionGen = _downloadSessionGen;
      final callback = onModelReady;
      final stage = event.stage;
      final installSucceededNotActive =
          stage == ModelDownloadStage.failed &&
          event.code == 'OK' &&
          event.initialized == false;
      _downloading = false;
      _ownsActiveDownloadFuture = false;
      _cancelling = false;
      _activeDownloadRequestId = null;
      _activeDownloadFileName = null;
      _downloadStage = stage;
      if (stage == ModelDownloadStage.completed || installSucceededNotActive) {
        _downloadProgress = 1.0;
        if (installSucceededNotActive) _lastActiveDownloadStep = 2;
        if (!onboarding) {
          _manageShowAcquire = false;
        }
      } else {
        _downloadProgress = event.progress;
      }
      _bytesPerSecond = 0;
      notifyListeners();
      unawaited(
        _finalizeReattachedTerminal(
          event,
          sessionGen: sessionGen,
          onModelReady: callback,
        ),
      );
      return;
    }

    _applyActiveSnapshot(event, reattach: false);
    notifyListeners();
  }

  Future<void> _loadInitialData() async {
    await Future.wait([
      _loadBundledFallback(),
      refreshInstalledLocal(),
      if (!onboarding) refreshBenchmarks(),
      if (!onboarding && _guide.displaySocCode.isEmpty) refreshGuide(),
    ]);
  }

  Future<void> refreshBenchmarks() async {
    final bridgeGen = _bridgeGen;
    final records = await bridge.getModelBenchmarks();
    if (_disposed || bridgeGen != _bridgeGen) return;
    _benchmarks = records;
    notifyListeners();
  }

  ModelBenchmarkRecord? benchmarkForModel({
    required String sourceKey,
    required String modelName,
  }) {
    final composite = ModelBenchmarkRecord.recordKey(sourceKey, modelName);
    return _benchmarks[composite];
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

  Future<void> refreshGuide() async {
    final bridgeGen = _bridgeGen;
    final gen = ++_guideReqGen;
    final wasSupported = isChipSupported;
    final info = await bridge.getDeviceModelGuideInfo();
    if (_disposed || bridgeGen != _bridgeGen || gen != _guideReqGen) return;
    _guide = info;
    if (_guide.chipSupportState != ChipSupportState.supported && _downloading) {
      _abortDownloadForUnsupportedChip();
    }
    notifyListeners();
    if (!wasSupported && isChipSupported && !_downloading) {
      unawaited(_syncActiveDownload());
    }
  }

  Future<void> _loadBundledFallback() async {
    final parsed = await ModelCatalog.ensureBundledLoaded();
    if (_disposed) return;
    _bundledCatalog = parsed;
    if (!_remoteCatalogBySource.containsKey(_source)) {
      _applyCatalog(parsed);
    }
  }

  Future<void> _refreshRemoteCatalog() async {
    if (_source == ModelSource.local) {
      _catalogReqGen++;
      return;
    }
    final bridgeGen = _bridgeGen;
    final targetSource = _source;
    final gen = ++_catalogReqGen;
    final sourceKey = targetSource == ModelSource.cn ? 'cn' : 'intl';
    final raw = await bridge.fetchModelCatalog(source: sourceKey);
    if (_disposed || bridgeGen != _bridgeGen || gen != _catalogReqGen) return;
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

  Future<void> refreshInstalledLocal() async {
    final bridgeGen = _bridgeGen;
    final items = await bridge.listInstalledLocalModels();
    if (_disposed || bridgeGen != _bridgeGen) return;
    _installedLocal = items;
    _syncSelectionWithVisibleCatalog();
    notifyListeners();
  }

  Future<void> refreshEngineStatus() async {
    final bridgeGen = _bridgeGen;
    final gen = ++_engineStatusGen;
    final latest = await bridge.getEngineStatus();
    if (_disposed || bridgeGen != _bridgeGen || gen != _engineStatusGen) return;
    _engineStatus = latest;
    final resolvedLocal = selectedLocalFileNameFromEngine(
      engineReady: latest.ready,
      activeSourceKey: latest.modelSourceKey,
      activeModelName: latest.modelName,
    );
    if (resolvedLocal != null) {
      _selectedLocalFileName = resolvedLocal;
    }
    _syncSelectionWithVisibleCatalog();
    notifyListeners();
  }

  void _applyCatalog(ModelCatalog next) {
    _catalog = next;
    _syncSelectionWithVisibleCatalog();
    _notify();
  }

  bool get hasExternalActiveRow => isExternalActiveSource(
    engineReady: _engineStatus.ready,
    activeSourceKey: _engineStatus.modelSourceKey,
    activeModelName: _engineStatus.modelName,
    hasInstalledMatch: _installedLocal.any(
      (item) => item.matchesActiveEngine(_engineStatus),
    ),
  );

  /// True when a `.bbpack` was upgraded in place on disk (same `packId`,
  /// different `sourceKey`) while the previous version stays loaded in memory.
  bool get hasSupersededActiveBbpackRow => isSupersededActiveBbpack(
    engineReady: _engineStatus.ready,
    activeSourceKey: _engineStatus.modelSourceKey,
    activeModelName: _engineStatus.modelName,
    hasExactInstalledMatch: _installedLocal.any(
      (item) => item.matchesActiveEngine(_engineStatus),
    ),
    installedBbpackPackIds: _installedLocal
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
    for (final item in _installedLocal) {
      if (!item.compatible) continue;
      if (_installedItemMatchesEntry(item, entry)) {
        return true;
      }
    }
    if (hasExternalActiveRow) {
      final activeStem = modelFileStem(_engineStatus.modelName, '.qtts');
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
        _manageShowAcquire = false;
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
      resolveCatalogTargetForDevice(entry, _guide);

  bool isTargetAppUpdateRequired(ModelTargetArtifact? target) {
    if (target == null) return false;
    return target.minAppVersionCode > 0 &&
        _guide.appVersionCode > 0 &&
        target.minAppVersionCode > _guide.appVersionCode;
  }

  bool isAppVersionUnknown(ModelTargetArtifact? target) {
    if (target == null) return false;
    return target.minAppVersionCode > 0 && _guide.appVersionCode <= 0;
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
    final code = _guide.displaySocCode.trim();
    final arch = _guide.hexagonArch.trim();
    return [if (code.isNotEmpty) code, if (arch.isNotEmpty) arch].join(' · ');
  }

  Future<void> selectInstalledModel(String fileName) async {
    if (_downloading || _importing) return;
    final gen = ++_selectGen;
    final callback = onModelReady;
    final res = await bridge.selectLocalModel(fileName: fileName);
    // Always sync parent/local UI to the actual engine state (covers fallback, unload, and pop-in-flight).
    await callback?.call();
    if (_disposed) return;
    await refreshEngineStatus();
    if (_disposed || gen != _selectGen) return;
    if (!res.ok) {
      if (res.code == 'CANCELLED') return;
      _emitFeedback(
        res.code == 'APP_UPDATE_REQUIRED' ||
                res.code == 'ARCH_INCOMPATIBLE' ||
                res.code == 'UNTRUSTED_SIGNATURE'
            ? ModelFeedback(ModelFeedbackKind.errorMessage, code: res.code)
            : const ModelFeedback(ModelFeedbackKind.selectFailed),
      );
      return;
    }
    _selectedLocalFileName = res.selectedFileName ?? fileName;
    notifyListeners();
    if (res.requiresRestart) {
      _emitFeedback(const ModelFeedback(ModelFeedbackKind.selectedRestart));
    } else if (res.initialized) {
      _emitFeedback(const ModelFeedback(ModelFeedbackKind.selectedActive));
    } else {
      _emitFeedback(const ModelFeedback(ModelFeedbackKind.savedNeedsRestart));
    }
  }

  Future<void> deleteInstalledModel(InstalledLocalModel item) async {
    if (_downloading || _importing || _disposed) return;
    final res = await bridge.deleteLocalModel(fileName: item.fileName);
    if (_disposed) return;
    if (res.ok) {
      if (_selectedLocalFileName == item.fileName) {
        _selectedLocalFileName = null;
        notifyListeners();
      }
      await Future.wait([
        refreshInstalledLocal(),
        if (!onboarding) refreshBenchmarks(),
      ]);
      if (_disposed) return;
      _emitFeedback(const ModelFeedback(ModelFeedbackKind.deleted));
    } else {
      _emitFeedback(const ModelFeedback(ModelFeedbackKind.deleteFailed));
    }
  }

  Future<void> handlePrimaryAction() async {
    if (_downloading || _importing) return;
    if (_source == ModelSource.local) {
      await importFromFolder();
      return;
    }
    if (!isChipSupported) {
      return;
    }
    final target = targetForDevice(selectedEntry);
    if (isAppVersionUnknown(target)) {
      _emitFeedback(const ModelFeedback(ModelFeedbackKind.versionUnknown));
      return;
    }
    if (isTargetAppUpdateRequired(target)) {
      _emitFeedback(const ModelFeedback(ModelFeedbackKind.updateRequired));
      return;
    }
    final url = resolveTargetDownloadUrl(target, _source);
    if (target == null || url == null) {
      _emitFeedback(const ModelFeedback(ModelFeedbackKind.sourceUnpublished));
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
    final callback = onModelReady;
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
    _notify();
    try {
      final res = await bridge.downloadModel(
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
        await callback?.call();
      }
      if (_disposed ||
          sessionGen != _downloadSessionGen ||
          _guide.chipSupportState != ChipSupportState.supported) {
        return;
      }
      if (res.ok) {
        if (!res.initialized) _lastActiveDownloadStep = 2;
        _downloadStage = res.initialized
            ? ModelDownloadStage.completed
            : ModelDownloadStage.failed;
        _downloadProgress = 1.0;
        _bytesPerSecond = 0;
        if (!onboarding) {
          _manageShowAcquire = false;
        }
        notifyListeners();
        await Future.wait([
          refreshInstalledLocal(),
          refreshBenchmarks(),
          refreshEngineStatus(),
        ]);
        if (_disposed ||
            sessionGen != _downloadSessionGen ||
            _guide.chipSupportState != ChipSupportState.supported) {
          return;
        }
        if (res.initialized) {
          _emitFeedback(const ModelFeedback(ModelFeedbackKind.downloadSuccess));
        } else {
          _emitFeedback(
            ModelFeedback(
              res.requiresRestart
                  ? ModelFeedbackKind.selectedRestart
                  : ModelFeedbackKind.savedNeedsRestart,
            ),
          );
        }
        return;
      }
      if (res.code == 'CANCELLED') return;
      _emitFeedback(
        ModelFeedback(ModelFeedbackKind.errorMessage, code: res.code),
      );
    } finally {
      if (!_disposed && sessionGen == _downloadSessionGen) {
        _downloading = false;
        _ownsActiveDownloadFuture = false;
        _cancelling = false;
        _activeDownloadRequestId = null;
        _activeDownloadFileName = null;
        notifyListeners();
      }
    }
  }

  Future<void> cancelDownload() async {
    if (!_downloading || _cancelling || _disposed) return;
    _cancelling = true;
    notifyListeners();
    await bridge.cancelModelDownload();
  }

  Future<void> importFromFolder() async {
    final callback = onModelReady;
    final bridgeGen = _bridgeGen;
    final sessionId = 'imp_${_nextImportSessionSeq++}';
    _importing = true;
    _ownsActiveImportFuture = true;
    _importStage = null;
    _importProgress = null;
    _activeImportSessionId = sessionId;
    _notify();
    try {
      final res = await bridge.importModelFolder(sessionId: sessionId);
      if (bridgeGen != _bridgeGen) return;
      if (res.ok &&
          res.initialized &&
          _claimImportReadyNotification(null, sessionId)) {
        await callback?.call();
      }
      if (_disposed || bridgeGen != _bridgeGen) return;
      if (res.ok) {
        await Future.wait([refreshInstalledLocal(), refreshBenchmarks()]);
        if (_disposed || bridgeGen != _bridgeGen) return;
        if (res.initialized) {
          _emitFeedback(
            ModelFeedback(
              ModelFeedbackKind.importSuccess,
              count: res.importedFiles.length,
            ),
          );
          await refreshEngineStatus();
        } else {
          _emitFeedback(
            ModelFeedback(
              res.requiresRestart
                  ? ModelFeedbackKind.selectedRestart
                  : ModelFeedbackKind.savedNeedsRestart,
            ),
          );
        }
        return;
      }
      if (res.importedFiles.isNotEmpty) {
        await Future.wait([refreshInstalledLocal(), refreshBenchmarks()]);
        if (_disposed || bridgeGen != _bridgeGen) return;
      }
      if (res.code == 'CANCELLED') return;
      _emitFeedback(
        ModelFeedback(
          ModelFeedbackKind.errorMessage,
          code: res.code,
          isImport: true,
        ),
      );
    } finally {
      if (!_disposed &&
          bridgeGen == _bridgeGen &&
          _ownsActiveImportFuture) {
        _clearImportUiState();
        notifyListeners();
      }
    }
  }
}
