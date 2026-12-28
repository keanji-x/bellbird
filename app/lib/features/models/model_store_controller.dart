import 'dart:async';

import 'package:flutter/foundation.dart';

import '../../core/platform/models/model_benchmark.dart';
import '../../core/platform/models/model_guide_info.dart';
import '../../core/platform/voice_models.dart';
import '../../core/platform/tts_platform_channel.dart';
import 'model_catalog.dart';
import 'model_update.dart';

/// Typed feedback emitted by [ModelStoreController] and forwarded through
/// [ModelSelectionController] so UI layers map outcomes to localized snackbars
/// without holding a `BuildContext` inside controllers.
enum ModelFeedbackKind {
  downloadSuccess,
  updateSuccess,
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
    this.activatedModel = false,
    this.fromTransfer = false,
    this.origin,
  });

  final ModelFeedbackKind kind;
  final String? code;
  final int count;
  final bool isImport;

  /// True when the operation successfully loaded/hot-reloaded the engine
  /// (`ok && initialized && !requiresRestart`). Manage mode uses this together
  /// with [origin] to pop back to home automatically after showing feedback.
  final bool activatedModel;

  /// True when emitted from a download or local import transfer (as opposed to
  /// selecting an already-installed model).
  final bool fromTransfer;

  /// Identity token of the initiating page controller, if any. Reattached
  /// transfers emit `null` so a different page instance never auto-pops.
  final Object? origin;
}

/// Immutable snapshot of the single in-flight model transfer (either an online
/// download or a local SAF file/folder import).
@immutable
class ActiveModelTransfer {
  const ActiveModelTransfer({
    required this.isLocalImport,
    required this.stage,
    required this.lastActiveStep,
    required this.progress,
    this.processedBytes = 0,
    this.totalBytes = -1,
    this.bytesPerSecond = 0,
    this.fileName = '',
    this.requestId,
    this.sessionId,
    this.currentFileIndex,
    this.totalFiles,
    this.cancelling = false,
    this.importedCount,
    this.origin,
  });

  final bool isLocalImport;
  final ModelDownloadStage stage;
  final int lastActiveStep;
  final double progress;
  final int processedBytes;
  final int totalBytes;
  final int bytesPerSecond;
  final String fileName;
  final int? requestId;
  final String? sessionId;
  final int? currentFileIndex;
  final int? totalFiles;
  final bool cancelling;
  final int? importedCount;
  final Object? origin;

  bool get isTerminal =>
      stage == ModelDownloadStage.completed ||
      stage == ModelDownloadStage.failed ||
      stage == ModelDownloadStage.cancelled;

  ActiveModelTransfer copyWith({
    bool? isLocalImport,
    ModelDownloadStage? stage,
    int? lastActiveStep,
    double? progress,
    int? processedBytes,
    int? totalBytes,
    int? bytesPerSecond,
    String? fileName,
    int? requestId,
    String? sessionId,
    int? currentFileIndex,
    int? totalFiles,
    bool? cancelling,
    int? importedCount,
    Object? origin,
  }) {
    return ActiveModelTransfer(
      isLocalImport: isLocalImport ?? this.isLocalImport,
      stage: stage ?? this.stage,
      lastActiveStep: lastActiveStep ?? this.lastActiveStep,
      progress: progress ?? this.progress,
      processedBytes: processedBytes ?? this.processedBytes,
      totalBytes: totalBytes ?? this.totalBytes,
      bytesPerSecond: bytesPerSecond ?? this.bytesPerSecond,
      fileName: fileName ?? this.fileName,
      requestId: requestId ?? this.requestId,
      sessionId: sessionId ?? this.sessionId,
      currentFileIndex: currentFileIndex ?? this.currentFileIndex,
      totalFiles: totalFiles ?? this.totalFiles,
      cancelling: cancelling ?? this.cancelling,
      importedCount: importedCount ?? this.importedCount,
      origin: origin ?? this.origin,
    );
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) return true;
    return other is ActiveModelTransfer &&
        other.isLocalImport == isLocalImport &&
        other.stage == stage &&
        other.lastActiveStep == lastActiveStep &&
        other.progress == progress &&
        other.processedBytes == processedBytes &&
        other.totalBytes == totalBytes &&
        other.bytesPerSecond == bytesPerSecond &&
        other.fileName == fileName &&
        other.requestId == requestId &&
        other.sessionId == sessionId &&
        other.currentFileIndex == currentFileIndex &&
        other.totalFiles == totalFiles &&
        other.cancelling == cancelling &&
        other.importedCount == importedCount &&
        identical(other.origin, origin);
  }

  @override
  int get hashCode => Object.hash(
    isLocalImport,
    stage,
    lastActiveStep,
    progress,
    processedBytes,
    totalBytes,
    bytesPerSecond,
    fileName,
    requestId,
    sessionId,
    currentFileIndex,
    totalFiles,
    cancelling,
    importedCount,
    origin,
  );
}

class _BridgeTrackingBucket {
  final Set<int> notifiedReadyRequestIds = <int>{};
  final Set<String> notifiedReadyImportSessionIds = <String>{};
  final Set<int> notifiedFeedbackRequestIds = <int>{};
  final Set<String> notifiedFeedbackImportSessionIds = <String>{};
  final Set<int> abortedRequestIds = <int>{};
}

/// App-level single source of truth for model inventory, engine status,
/// benchmarks, device guide, and the unified single-flight model transfer
/// (online download or local SAF file/folder import).
///
/// Maintains exactly one persistent `bridge.modelDownloadEvents` subscription
/// and strictly monotonic `seq` filtering so short-lived page navigation,
/// lifecycle pauses, or sibling mounts cannot lose or resurrect transfer state.
class ModelStoreController extends ChangeNotifier {
  ModelStoreController({
    required this._bridge,
    DeviceModelGuideInfo? guide,
    this._engineStatus = const EngineStatus(ready: false),
    Future<void> Function()? onModelActivated,
    Future<void> Function()? onEngineStateChanged,
  }) : _guide = guide ?? DeviceModelGuideInfo.fallback() {
    if (onModelActivated != null) {
      addActivationListener(onModelActivated);
    }
    if (onEngineStateChanged != null) {
      _engineStateListeners.add(onEngineStateChanged);
    }
    ModelCatalog.activeNotifier.addListener(_onCatalogChanged);
  }

  // Isolate-wide monotonic IDs & per-bridge dedup/abort buckets so distinct
  // bridge instances reusing the same requestId/sessionId never interfere.
  static int _nextDownloadRequestId = 1;
  static int _nextImportSessionSeq = 1;
  static const int _maxTrackedIds = 64;
  static int _testResetEpoch = 0;
  static Expando<_BridgeTrackingBucket> _bridgeBuckets =
      Expando<_BridgeTrackingBucket>('bellbird_model_store_buckets');

  static _BridgeTrackingBucket _bucketFor(VoicePlatformBridge bridge) {
    var bucket = _bridgeBuckets[bridge];
    if (bucket == null) {
      bucket = _BridgeTrackingBucket();
      _bridgeBuckets[bridge] = bucket;
    }
    return bucket;
  }

  /// Resets cross-instance transfer tracking caches for isolated tests.
  @visibleForTesting
  static void resetDownloadTrackingForTest() {
    _testResetEpoch++;
    _bridgeBuckets = Expando<_BridgeTrackingBucket>(
      'bellbird_model_store_buckets_$_testResetEpoch',
    );
  }

  static void _boundedAdd<T>(Set<T> set, T value) {
    set.add(value);
    while (set.length > _maxTrackedIds) {
      set.remove(set.first);
    }
  }

  static bool _claimReadyNotification(
    VoicePlatformBridge bridge,
    int? requestId,
  ) {
    if (requestId == null) return true;
    final bucket = _bucketFor(bridge);
    if (bucket.abortedRequestIds.contains(requestId) ||
        bucket.notifiedReadyRequestIds.contains(requestId)) {
      return false;
    }
    _boundedAdd(bucket.notifiedReadyRequestIds, requestId);
    return true;
  }

  static bool _claimImportReadyNotification(
    VoicePlatformBridge bridge,
    int? requestId,
    String? sessionId,
  ) {
    final bucket = _bucketFor(bridge);
    if (requestId != null &&
        (bucket.abortedRequestIds.contains(requestId) ||
            bucket.notifiedReadyRequestIds.contains(requestId))) {
      return false;
    }
    final sid = sessionId?.trim();
    if (sid != null &&
        sid.isNotEmpty &&
        bucket.notifiedReadyImportSessionIds.contains(sid)) {
      return false;
    }
    if (requestId != null) {
      _boundedAdd(bucket.notifiedReadyRequestIds, requestId);
    }
    if (sid != null && sid.isNotEmpty) {
      _boundedAdd(bucket.notifiedReadyImportSessionIds, sid);
    }
    return true;
  }

  static bool _claimTerminalFeedback(
    VoicePlatformBridge bridge,
    int? requestId,
    String? sessionId,
  ) {
    final bucket = _bucketFor(bridge);
    final sid = sessionId?.trim();
    if (requestId != null &&
        bucket.notifiedFeedbackRequestIds.contains(requestId)) {
      return false;
    }
    if (sid != null &&
        sid.isNotEmpty &&
        bucket.notifiedFeedbackImportSessionIds.contains(sid)) {
      return false;
    }
    if (requestId != null) {
      _boundedAdd(bucket.notifiedFeedbackRequestIds, requestId);
    }
    if (sid != null && sid.isNotEmpty) {
      _boundedAdd(bucket.notifiedFeedbackImportSessionIds, sid);
    }
    return true;
  }

  static void _recordAbortedRequestId(
    VoicePlatformBridge bridge,
    int requestId,
  ) {
    _boundedAdd(_bucketFor(bridge).abortedRequestIds, requestId);
  }

  VoicePlatformBridge _bridge;
  DeviceModelGuideInfo _guide;
  EngineStatus _engineStatus;
  List<InstalledLocalModel> _installedLocal = const [];
  Map<String, ModelBenchmarkRecord> _benchmarks = const {};
  ActiveModelTransfer? _activeTransfer;
  bool _ownsActiveFuture = false;
  bool _switching = false;
  bool _started = false;
  bool _disposed = false;

  int _bridgeGen = 0;
  int _transferSessionGen = 0;
  int _lastSeenSeq = 0;
  int _selectGen = 0;
  int _engineStatusGen = 0;
  int _guideReqGen = 0;
  int _lastInstalledRefreshGen = 0;
  int _lastBenchmarkRefreshGen = 0;
  int _catalogFetchGen = 0;
  int _updateCheckGen = 0;
  bool _updateCheckInFlight = false;
  final Map<String, ModelCatalog> _remoteCatalogBySource = {};
  final Set<String> _checkedCatalogSources = <String>{};

  StreamSubscription<ModelDownloadProgress>? _downloadSub;
  final List<void Function(ModelFeedback feedback)> _feedbackListeners = [];
  final Map<Future<void> Function(), int> _activationListenerCounts = {};
  final List<Future<void> Function()> _engineStateListeners = [];

  // Read-only accessors.
  VoicePlatformBridge get bridge => _bridge;
  DeviceModelGuideInfo get guide => _guide;
  EngineStatus get engineStatus => _engineStatus;
  List<InstalledLocalModel> get installedLocal => _installedLocal;
  Map<String, ModelBenchmarkRecord> get benchmarks => _benchmarks;
  ActiveModelTransfer? get activeTransfer => _activeTransfer;
  bool get hasActiveTransfer => _activeTransfer != null;
  bool get downloading =>
      _activeTransfer != null && !_activeTransfer!.isLocalImport;
  bool get importing =>
      _activeTransfer != null && _activeTransfer!.isLocalImport;
  bool get switching => _switching;
  bool get cancelling => _activeTransfer?.cancelling ?? false;
  bool get isChipSupported =>
      _guide.chipSupportState == ChipSupportState.supported;
  bool get isStarted => _started;
  bool get isDisposed => _disposed;

  /// Returns an available update for [item] against [catalog] (defaulting to
  /// [ModelCatalog.active]).
  InstalledModelUpdate? availableUpdateFor(
    InstalledLocalModel item, {
    ModelCatalog? catalog,
  }) => resolveAvailableModelUpdate(
    item: item,
    catalog: catalog ?? ModelCatalog.active,
    guide: _guide,
  );

  /// Returns all available updates for currently installed models against
  /// [ModelCatalog.active].
  Map<String, InstalledModelUpdate> get availableUpdates =>
      resolveAvailableModelUpdates(
        installed: _installedLocal,
        catalog: ModelCatalog.active,
        guide: _guide,
      );

  /// True when at least one installed model has a newer compatible remote pack.
  bool get hasAvailableUpdates {
    final catalog = ModelCatalog.active;
    for (final item in _installedLocal) {
      if (resolveAvailableModelUpdate(
            item: item,
            catalog: catalog,
            guide: _guide,
          ) !=
          null) {
        return true;
      }
    }
    return false;
  }

  /// Last successfully parsed remote catalog cached for [source] (`cn`/`intl`).
  ModelCatalog? cachedRemoteCatalog(String source) =>
      _remoteCatalogBySource[source.trim()];

  /// Invalidates any in-flight remote catalog fetch so stale responses cannot
  /// overwrite a newer source selection (including `ModelSource.local`).
  void invalidateRemoteCatalogFetches() {
    _catalogFetchGen++;
  }

  /// Fetches and caches a remote catalog for [source] (`cn` / `intl`) using
  /// a shared monotonic generation counter so stale responses never overwrite
  /// a newer source switch or invalidation.
  Future<ModelCatalog?> fetchRemoteCatalog({
    required String source,
    bool force = false,
  }) async {
    final trimmedSource = source.trim();
    if (trimmedSource != 'cn' && trimmedSource != 'intl') return null;
    if (_disposed) return null;
    if (!force && _checkedCatalogSources.contains(trimmedSource)) {
      return _remoteCatalogBySource[trimmedSource];
    }
    final activeBridge = _bridge;
    final bridgeGen = _bridgeGen;
    final gen = ++_catalogFetchGen;
    try {
      final raw = await activeBridge.fetchModelCatalog(source: trimmedSource);
      if (_disposed ||
          bridgeGen != _bridgeGen ||
          gen != _catalogFetchGen ||
          !identical(_bridge, activeBridge) ||
          raw == null) {
        return null;
      }
      final parsed = ModelCatalog.tryParseJson(raw);
      if (parsed == null) return null;
      _remoteCatalogBySource[trimmedSource] = parsed;
      _checkedCatalogSources.add(trimmedSource);
      ModelCatalog.updateActive(parsed, isRemote: true);
      _notify();
      return parsed;
    } catch (_) {
      return null;
    }
  }

  /// Silently checks the remote catalog for newer compatible model packs.
  ///
  /// Single-flight and cached per successful [source]; failures and offline
  /// states silently fall back with zero errors or dialogs.
  Future<void> checkForModelUpdates({
    required String source,
    bool force = false,
  }) async {
    final trimmedSource = source.trim();
    if (trimmedSource != 'cn' && trimmedSource != 'intl') return;
    if (_disposed || _updateCheckInFlight) return;
    if (!force && _checkedCatalogSources.contains(trimmedSource)) return;
    _updateCheckInFlight = true;
    final activeBridge = _bridge;
    final bridgeGen = _bridgeGen;
    final initialCatalogGen = _catalogFetchGen;
    final gen = ++_updateCheckGen;
    try {
      await Future.wait([
        if (_guide.displaySocCode.isEmpty && _guide.vendor.isEmpty)
          refreshGuide(),
        refreshInstalledLocal(),
        ModelCatalog.ensureBundledLoaded(),
      ]);
      if (_disposed ||
          bridgeGen != _bridgeGen ||
          gen != _updateCheckGen ||
          initialCatalogGen != _catalogFetchGen ||
          !identical(_bridge, activeBridge)) {
        return;
      }
      await fetchRemoteCatalog(source: trimmedSource, force: force);
    } catch (_) {
      // Silent fallback on offline/network/platform errors.
    } finally {
      if (gen == _updateCheckGen) {
        _updateCheckInFlight = false;
      }
    }
  }

  void addFeedbackListener(void Function(ModelFeedback feedback) listener) {
    if (!_feedbackListeners.contains(listener)) {
      _feedbackListeners.add(listener);
    }
  }

  void removeFeedbackListener(void Function(ModelFeedback feedback) listener) {
    _feedbackListeners.remove(listener);
  }

  void addActivationListener(Future<void> Function() listener) {
    _activationListenerCounts[listener] =
        (_activationListenerCounts[listener] ?? 0) + 1;
  }

  void removeActivationListener(Future<void> Function() listener) {
    final next = (_activationListenerCounts[listener] ?? 0) - 1;
    if (next <= 0) {
      _activationListenerCounts.remove(listener);
    } else {
      _activationListenerCounts[listener] = next;
    }
  }

  void addEngineStateListener(Future<void> Function() listener) {
    if (!_engineStateListeners.contains(listener)) {
      _engineStateListeners.add(listener);
    }
  }

  void removeEngineStateListener(Future<void> Function() listener) {
    _engineStateListeners.remove(listener);
  }

  /// Idempotently attaches the single persistent event subscription and syncs
  /// any in-flight native transfer snapshot.
  void start() {
    if (_disposed || _started) return;
    _started = true;
    _downloadSub = _bridge.modelDownloadEvents.listen(_onTransferEvent);
    unawaited(syncActiveTransfer());
  }

  @override
  void dispose() {
    _disposed = true;
    ModelCatalog.activeNotifier.removeListener(_onCatalogChanged);
    _downloadSub?.cancel();
    _downloadSub = null;
    _feedbackListeners.clear();
    _activationListenerCounts.clear();
    _engineStateListeners.clear();
    super.dispose();
  }

  void _onCatalogChanged() {
    _notify();
  }

  void _notify() {
    if (!_disposed) {
      notifyListeners();
    }
  }

  void _emitFeedback(ModelFeedback feedback) {
    if (_disposed) return;
    for (final listener in List<void Function(ModelFeedback)>.of(
      _feedbackListeners,
    )) {
      listener(feedback);
    }
  }

  void _emitTerminalFeedback(
    VoicePlatformBridge bridge,
    ModelFeedback feedback, {
    int? requestId,
    String? sessionId,
  }) {
    if (_disposed || _feedbackListeners.isEmpty) return;
    if (!_claimTerminalFeedback(bridge, requestId, sessionId)) return;
    _emitFeedback(feedback);
  }

  Future<void> _notifyActivation() async {
    if (_disposed) return;
    final listeners = List<Future<void> Function()>.of(
      _activationListenerCounts.keys,
    );
    for (final listener in listeners) {
      if (_disposed) return;
      await listener();
    }
  }

  Future<void> _notifyEngineStateChanged() async {
    if (_disposed) return;
    final listeners = List<Future<void> Function()>.of(_engineStateListeners);
    for (final listener in listeners) {
      if (_disposed) return;
      await listener();
    }
  }

  /// Replaces the active platform bridge and isolates any in-flight transfer,
  /// sequence numbers, and refresh responses from the previous bridge.
  void updateBridge(VoicePlatformBridge nextBridge) {
    if (identical(nextBridge, _bridge)) return;
    final wasSubscribed = _downloadSub != null;
    _bridge = nextBridge;
    _bridgeGen++;
    _transferSessionGen++;
    _engineStatusGen++;
    _guideReqGen++;
    _lastInstalledRefreshGen++;
    _lastBenchmarkRefreshGen++;
    _catalogFetchGen++;
    _updateCheckGen++;
    _updateCheckInFlight = false;
    _remoteCatalogBySource.clear();
    _checkedCatalogSources.clear();
    _lastSeenSeq = 0;
    _activeTransfer = null;
    _ownsActiveFuture = false;
    _switching = false;
    _downloadSub?.cancel();
    _downloadSub = null;
    if (wasSubscribed && !_disposed) {
      _downloadSub = _bridge.modelDownloadEvents.listen(_onTransferEvent);
      unawaited(syncActiveTransfer());
    }
    _notify();
  }

  /// Syncs an updated device model guide (e.g. from parent widget or home
  /// controller). Cancels an in-flight online download if the chip becomes
  /// unsupported.
  void updateGuide(DeviceModelGuideInfo nextGuide) {
    if (nextGuide == _guide) return;
    final wasSupported = isChipSupported;
    _guideReqGen++;
    _guide = nextGuide;
    final current = _activeTransfer;
    if (!isChipSupported && current != null && !current.isLocalImport) {
      abortForUnsupportedChip();
      return;
    }
    if (current != null &&
        !current.isLocalImport &&
        !_ownsActiveFuture &&
        current.requestId != null &&
        _bucketFor(_bridge).abortedRequestIds.contains(current.requestId)) {
      _transferSessionGen++;
      _activeTransfer = null;
      _notify();
      return;
    }
    if (!wasSupported && isChipSupported && _activeTransfer == null) {
      unawaited(syncActiveTransfer());
    }
    _notify();
  }

  /// Syncs an updated engine status snapshot pushed by the parent shell.
  /// Bumps `_engineStatusGen` so older in-flight `refreshEngineStatus()` calls
  /// cannot overwrite this newer snapshot.
  void updateEngineStatus(EngineStatus nextStatus) {
    if (nextStatus == _engineStatus) return;
    _engineStatusGen++;
    _engineStatus = nextStatus;
    _notify();
  }

  int _stepForActiveStage(ModelDownloadStage stage, int fallback) =>
      switch (stage) {
        ModelDownloadStage.downloading || ModelDownloadStage.copying => 0,
        ModelDownloadStage.verifying ||
        ModelDownloadStage.extracting ||
        ModelDownloadStage.installing => 1,
        ModelDownloadStage.initializing => 2,
        ModelDownloadStage.completed ||
        ModelDownloadStage.failed ||
        ModelDownloadStage.cancelled => fallback,
      };

  bool _isActiveTransferStage(ModelDownloadStage stage) =>
      stage == ModelDownloadStage.downloading ||
      stage == ModelDownloadStage.copying ||
      stage == ModelDownloadStage.verifying ||
      stage == ModelDownloadStage.extracting ||
      stage == ModelDownloadStage.installing ||
      stage == ModelDownloadStage.initializing;

  bool _isLocalActiveStage(ModelDownloadStage stage) =>
      stage == ModelDownloadStage.copying ||
      stage == ModelDownloadStage.verifying ||
      stage == ModelDownloadStage.extracting ||
      stage == ModelDownloadStage.installing ||
      stage == ModelDownloadStage.initializing;

  bool _isReattachedToDownload(ModelDownloadProgress event) {
    final current = _activeTransfer;
    if (current == null || current.isLocalImport || _ownsActiveFuture) {
      return false;
    }
    return current.requestId == event.requestId ||
        (current.requestId == null &&
            current.fileName.isNotEmpty &&
            event.fileName.isNotEmpty &&
            current.fileName == event.fileName);
  }

  /// Immediately aborts an in-flight online download when the chip becomes
  /// unsupported, suppressing subsequent activation callbacks for that request.
  void abortForUnsupportedChip() {
    final current = _activeTransfer;
    if (current == null || current.isLocalImport) return;
    final abortedId = current.requestId;
    if (abortedId != null) {
      _recordAbortedRequestId(_bridge, abortedId);
    }
    _transferSessionGen++;
    _activeTransfer = null;
    _ownsActiveFuture = false;
    _notify();
    unawaited(_bridge.cancelModelDownload());
  }

  ActiveModelTransfer _buildTransferFromEvent(
    ModelDownloadProgress event, {
    required bool reattach,
  }) {
    final current = reattach ? null : _activeTransfer;
    final stage = event.stage;
    final prevStep = current?.lastActiveStep ?? 0;
    final nextStep = _stepForActiveStage(stage, prevStep);
    final isLocal = event.isLocalImport;
    final clampedProgress = isLocal && stage == ModelDownloadStage.initializing
        ? 1.0
        : event.progress.clamp(0.0, 1.0);
    final fileName = event.fileName.isNotEmpty
        ? event.fileName
        : (current?.fileName ?? '');

    final int processedBytes;
    final int totalBytes;
    if (isLocal) {
      final fileChanged =
          current != null &&
          event.currentFileIndex != null &&
          current.currentFileIndex != null &&
          event.currentFileIndex != current.currentFileIndex;
      final stageChanged = current != null && event.stage != current.stage;
      final hasByteCounts = event.downloadedBytes > 0 || event.totalBytes > 0;
      if (hasByteCounts) {
        totalBytes = event.totalBytes > 0
            ? event.totalBytes
            : (fileChanged || stageChanged || reattach
                  ? -1
                  : (current?.totalBytes ?? -1));
        processedBytes = event.downloadedBytes >= 0
            ? event.downloadedBytes
            : (fileChanged || stageChanged || reattach
                  ? 0
                  : (current?.processedBytes ?? 0));
      } else if (event.downloadedBytes < 0 ||
          event.totalBytes < 0 ||
          fileChanged ||
          stageChanged ||
          reattach) {
        // Real native local_import events may omit byte counts (-1) or switch
        // files/stages without resetting — never bleed previous file bytes.
        processedBytes = -1;
        totalBytes = -1;
      } else {
        processedBytes = current?.processedBytes ?? 0;
        totalBytes = current?.totalBytes ?? -1;
      }
    } else {
      processedBytes = event.downloadedBytes;
      totalBytes = event.totalBytes;
    }

    return ActiveModelTransfer(
      isLocalImport: isLocal,
      stage: stage,
      lastActiveStep: nextStep,
      progress: clampedProgress,
      processedBytes: processedBytes,
      totalBytes: totalBytes,
      bytesPerSecond: isLocal ? 0 : event.bytesPerSecond,
      fileName: fileName,
      requestId: event.requestId ?? current?.requestId,
      sessionId: event.sessionId ?? current?.sessionId,
      currentFileIndex: event.currentFileIndex ?? current?.currentFileIndex,
      totalFiles: event.totalFiles ?? current?.totalFiles,
      cancelling: reattach ? false : (current?.cancelling ?? false),
      importedCount: event.importedCount ?? current?.importedCount,
      origin: reattach ? null : current?.origin,
    );
  }

  void _recordSeq(int? seq) {
    if (seq != null && seq > _lastSeenSeq) {
      _lastSeenSeq = seq;
    }
  }

  /// Fetches the native active transfer snapshot and reattaches if an online
  /// download or local import is still running.
  Future<void> syncActiveTransfer() async {
    if (_disposed || _ownsActiveFuture) return;
    final bridgeGen = _bridgeGen;
    final sessionGen = _transferSessionGen;
    final snapshot = await _bridge.getActiveModelDownload();
    if (_disposed ||
        bridgeGen != _bridgeGen ||
        snapshot == null ||
        snapshot.isTerminal ||
        sessionGen != _transferSessionGen ||
        _ownsActiveFuture) {
      return;
    }
    final seq = snapshot.seq;
    if (seq != null && seq <= _lastSeenSeq) return;

    if (snapshot.isLocalImport) {
      if (!_isLocalActiveStage(snapshot.stage)) return;
      if (importing && seq == null) return;
      _recordSeq(seq);
      _activeTransfer = _buildTransferFromEvent(snapshot, reattach: !importing);
      _notify();
      return;
    }

    if (!isChipSupported) return;
    if (snapshot.requestId != null &&
        _bucketFor(_bridge).abortedRequestIds.contains(snapshot.requestId)) {
      if (_isReattachedToDownload(snapshot)) {
        _transferSessionGen++;
        _activeTransfer = null;
        _notify();
      }
      return;
    }
    if (downloading && seq == null) return;
    _recordSeq(seq);
    _activeTransfer = _buildTransferFromEvent(snapshot, reattach: !downloading);
    _notify();
  }

  Future<void> _finalizeTerminalEvent(
    ModelDownloadProgress event, {
    required int bridgeGen,
    required int sessionGen,
    required bool isLocalImport,
    required Object? origin,
  }) async {
    if (_disposed || bridgeGen != _bridgeGen || sessionGen != _transferSessionGen) {
      return;
    }
    final activeBridge = _bridge;
    final stage = event.stage;
    final installSucceededNotActive =
        stage == ModelDownloadStage.failed &&
        event.code == 'OK' &&
        event.initialized == false;
    final showResultSnack = isLocalImport || isChipSupported;

    if (stage == ModelDownloadStage.completed || installSucceededNotActive) {
      final activated =
          stage == ModelDownloadStage.completed &&
          event.initialized != false &&
          event.requiresRestart != true;
      await _notifyEngineStateChanged();
      if (_disposed ||
          bridgeGen != _bridgeGen ||
          sessionGen != _transferSessionGen) {
        return;
      }
      final shouldNotifyActivation =
          stage != ModelDownloadStage.completed || event.initialized != false;
      if (shouldNotifyActivation &&
          _activationListenerCounts.isNotEmpty &&
          _claimImportReadyNotification(
            activeBridge,
            event.requestId,
            event.sessionId,
          )) {
        await _notifyActivation();
      }
      if (_disposed ||
          bridgeGen != _bridgeGen ||
          sessionGen != _transferSessionGen) {
        return;
      }
      await Future.wait([
        refreshInstalledLocal(),
        refreshBenchmarks(),
        refreshEngineStatus(),
      ]);
      if (_disposed ||
          bridgeGen != _bridgeGen ||
          sessionGen != _transferSessionGen ||
          !showResultSnack) {
        return;
      }
      if (stage == ModelDownloadStage.completed) {
        if (isLocalImport) {
          _emitTerminalFeedback(
            activeBridge,
            ModelFeedback(
              ModelFeedbackKind.importSuccess,
              count: event.importedCount ?? event.totalFiles ?? 1,
              isImport: true,
              activatedModel: activated,
              fromTransfer: true,
              origin: origin,
            ),
            requestId: event.requestId,
            sessionId: event.sessionId,
          );
        } else {
          _emitTerminalFeedback(
            activeBridge,
            ModelFeedback(
              ModelFeedbackKind.downloadSuccess,
              activatedModel: activated,
              fromTransfer: true,
              origin: origin,
            ),
            requestId: event.requestId,
            sessionId: event.sessionId,
          );
        }
      } else {
        _emitTerminalFeedback(
          activeBridge,
          ModelFeedback(
            event.requiresRestart == true
                ? ModelFeedbackKind.selectedRestart
                : ModelFeedbackKind.savedNeedsRestart,
            isImport: isLocalImport,
            activatedModel: false,
            fromTransfer: true,
            origin: origin,
          ),
          requestId: event.requestId,
          sessionId: event.sessionId,
        );
      }
      return;
    }

    // Even failed/cancelled transfers may follow an engine fallback/unload.
    await _notifyEngineStateChanged();
    if (_disposed || bridgeGen != _bridgeGen || sessionGen != _transferSessionGen) {
      return;
    }
    await Future.wait([
      refreshInstalledLocal(),
      refreshBenchmarks(),
      refreshEngineStatus(),
    ]);
    if (_disposed ||
        bridgeGen != _bridgeGen ||
        sessionGen != _transferSessionGen ||
        !showResultSnack) {
      return;
    }
    if (stage == ModelDownloadStage.failed) {
      _emitTerminalFeedback(
        activeBridge,
        ModelFeedback(
          ModelFeedbackKind.errorMessage,
          code: event.code,
          isImport: isLocalImport,
          fromTransfer: true,
          origin: origin,
        ),
        requestId: event.requestId,
        sessionId: event.sessionId,
      );
    }
  }

  void _onTransferEvent(ModelDownloadProgress event) {
    if (_disposed) return;
    final seq = event.seq;
    if (seq != null && seq <= _lastSeenSeq) return;

    if (event.isLocalImport) {
      _onLocalImportEvent(event);
      return;
    }
    _onOnlineDownloadEvent(event);
  }

  void _onLocalImportEvent(ModelDownloadProgress event) {
    final seq = event.seq;
    final sid = event.sessionId;
    final current = _activeTransfer;

    if (current == null || !current.isLocalImport) {
      // Do not overwrite an active online download with non-terminal import noise.
      if (current != null && !event.isTerminal) return;
      if (event.isTerminal) {
        _recordSeq(seq);
        if (current != null && !current.isLocalImport) {
          return;
        }
        final bridgeGen = _bridgeGen;
        final sessionGen = _transferSessionGen;
        unawaited(
          _finalizeTerminalEvent(
            event,
            bridgeGen: bridgeGen,
            sessionGen: sessionGen,
            isLocalImport: true,
            origin: null,
          ),
        );
        return;
      }
      if (!_isLocalActiveStage(event.stage)) return;
      _recordSeq(seq);
      _activeTransfer = _buildTransferFromEvent(event, reattach: true);
      _notify();
      return;
    }

    // Active local import: ignore events from a different or null sessionId.
    if (sid == null || sid != current.sessionId) return;

    if (_ownsActiveFuture) {
      if (event.isTerminal) {
        // Advance seq immediately so late lower-seq progress cannot resurrect
        // the session after the owning Future clears `_activeTransfer`.
        _recordSeq(seq);
        return;
      }
      if (!_isLocalActiveStage(event.stage)) return;
      _recordSeq(seq);
      _activeTransfer = _buildTransferFromEvent(event, reattach: false);
      _notify();
      return;
    }

    if (event.isTerminal) {
      _recordSeq(seq);
      final bridgeGen = _bridgeGen;
      final sessionGen = _transferSessionGen;
      final origin = current.origin;
      _activeTransfer = null;
      _notify();
      unawaited(
        _finalizeTerminalEvent(
          event,
          bridgeGen: bridgeGen,
          sessionGen: sessionGen,
          isLocalImport: true,
          origin: origin,
        ),
      );
      return;
    }

    if (!_isLocalActiveStage(event.stage)) return;
    _recordSeq(seq);
    _activeTransfer = _buildTransferFromEvent(event, reattach: false);
    _notify();
  }

  void _onOnlineDownloadEvent(ModelDownloadProgress event) {
    final seq = event.seq;
    if (event.requestId != null &&
        _bucketFor(_bridge).abortedRequestIds.contains(event.requestId)) {
      _recordSeq(seq);
      if (_isReattachedToDownload(event)) {
        _transferSessionGen++;
        _activeTransfer = null;
        _notify();
      }
      return;
    }

    final current = _activeTransfer;
    if (current == null || current.isLocalImport) {
      if (event.isTerminal) {
        // Record terminal seq so an older snapshot/event cannot resurrect it.
        _recordSeq(seq);
        if (current != null && current.isLocalImport) {
          // Do not disturb active local import UI, but keep seq advanced.
          return;
        }
        final bridgeGen = _bridgeGen;
        final sessionGen = _transferSessionGen;
        unawaited(
          _finalizeTerminalEvent(
            event,
            bridgeGen: bridgeGen,
            sessionGen: sessionGen,
            isLocalImport: false,
            origin: null,
          ),
        );
        return;
      }
      if (current != null && current.isLocalImport) {
        // Non-local download event MUST NOT hide an active local import.
        return;
      }
      if (!isChipSupported || !_isActiveTransferStage(event.stage)) return;
      _recordSeq(seq);
      _activeTransfer = _buildTransferFromEvent(event, reattach: true);
      _notify();
      return;
    }

    if (current.requestId != null &&
        event.requestId != null &&
        event.requestId != current.requestId) {
      return;
    }
    if (current.fileName.isNotEmpty &&
        event.fileName.isNotEmpty &&
        event.fileName != current.fileName) {
      return;
    }

    if (_ownsActiveFuture) {
      _recordSeq(seq);
      _activeTransfer = _buildTransferFromEvent(event, reattach: false);
      _notify();
      return;
    }

    if (event.isTerminal) {
      _recordSeq(seq);
      final bridgeGen = _bridgeGen;
      final sessionGen = _transferSessionGen;
      final origin = current.origin;
      _activeTransfer = null;
      _notify();
      unawaited(
        _finalizeTerminalEvent(
          event,
          bridgeGen: bridgeGen,
          sessionGen: sessionGen,
          isLocalImport: false,
          origin: origin,
        ),
      );
      return;
    }

    _recordSeq(seq);
    _activeTransfer = _buildTransferFromEvent(event, reattach: false);
    _notify();
  }

  /// Refreshes the list of installed local models from the native shell.
  Future<void> refreshInstalledLocal() async {
    final bridgeGen = _bridgeGen;
    final gen = ++_lastInstalledRefreshGen;
    final items = await _bridge.listInstalledLocalModels();
    if (_disposed || bridgeGen != _bridgeGen || gen != _lastInstalledRefreshGen) {
      return;
    }
    _installedLocal = items;
    _notify();
  }

  /// Refreshes persisted benchmark records from the native shell.
  Future<void> refreshBenchmarks() async {
    final bridgeGen = _bridgeGen;
    final gen = ++_lastBenchmarkRefreshGen;
    final records = await _bridge.getModelBenchmarks();
    if (_disposed || bridgeGen != _bridgeGen || gen != _lastBenchmarkRefreshGen) {
      return;
    }
    _benchmarks = records;
    _notify();
  }

  /// Refreshes the live engine status from the native shell.
  Future<void> refreshEngineStatus() async {
    final bridgeGen = _bridgeGen;
    final gen = ++_engineStatusGen;
    final latest = await _bridge.getEngineStatus();
    if (_disposed || bridgeGen != _bridgeGen || gen != _engineStatusGen) return;
    _engineStatus = latest;
    _notify();
  }

  /// Refreshes device model guide info and chip compatibility status.
  Future<void> refreshGuide() async {
    final bridgeGen = _bridgeGen;
    final gen = ++_guideReqGen;
    final wasSupported = isChipSupported;
    final info = await _bridge.getDeviceModelGuideInfo();
    if (_disposed || bridgeGen != _bridgeGen || gen != _guideReqGen) return;
    _guide = info;
    final current = _activeTransfer;
    if (!isChipSupported && current != null && !current.isLocalImport) {
      abortForUnsupportedChip();
      return;
    }
    _notify();
    if (!wasSupported && isChipSupported && _activeTransfer == null) {
      unawaited(syncActiveTransfer());
    }
  }

  /// Starts an online model download through the unified single-flight pipeline.
  Future<void> downloadModel({
    required String url,
    required String fileName,
    required String expectedSha256,
    int? expectedBytes,
    Object? origin,
    bool activate = true,
    bool isUpdate = false,
  }) async {
    if (_disposed || hasActiveTransfer || _switching || !isChipSupported) return;
    final activeBridge = _bridge;
    final requestId = _nextDownloadRequestId++;
    final bridgeGen = _bridgeGen;
    final sessionGen = ++_transferSessionGen;
    _ownsActiveFuture = true;
    _activeTransfer = ActiveModelTransfer(
      isLocalImport: false,
      stage: ModelDownloadStage.downloading,
      lastActiveStep: 0,
      progress: 0.0,
      processedBytes: 0,
      totalBytes: expectedBytes ?? -1,
      bytesPerSecond: 0,
      fileName: fileName,
      requestId: requestId,
      origin: origin,
    );
    _notify();
    try {
      final res = await activeBridge.downloadModel(
        url: url,
        fileName: fileName,
        expectedSha256: expectedSha256,
        expectedBytes: expectedBytes,
        requestId: requestId,
        activate: activate,
      );
      if (_disposed ||
          bridgeGen != _bridgeGen ||
          sessionGen != _transferSessionGen ||
          !isChipSupported) {
        return;
      }
      if (res.ok) {
        final shouldSyncActivation =
            activate || res.initialized || res.requiresRestart;
        if (shouldSyncActivation) {
          await _notifyEngineStateChanged();
          if (_disposed ||
              bridgeGen != _bridgeGen ||
              sessionGen != _transferSessionGen ||
              !isChipSupported) {
            return;
          }
          if (_activationListenerCounts.isNotEmpty &&
              _claimReadyNotification(activeBridge, requestId)) {
            await _notifyActivation();
          }
          if (_disposed ||
              bridgeGen != _bridgeGen ||
              sessionGen != _transferSessionGen ||
              !isChipSupported) {
            return;
          }
        }
        final activated =
            shouldSyncActivation && res.initialized && !res.requiresRestart;
        await Future.wait([
          refreshInstalledLocal(),
          refreshBenchmarks(),
          refreshEngineStatus(),
        ]);
        if (_disposed ||
            bridgeGen != _bridgeGen ||
            sessionGen != _transferSessionGen ||
            !isChipSupported) {
          return;
        }
        final successKind = isUpdate
            ? ModelFeedbackKind.updateSuccess
            : ModelFeedbackKind.downloadSuccess;
        if (!activate && !res.initialized && !res.requiresRestart) {
          _emitTerminalFeedback(
            activeBridge,
            ModelFeedback(
              successKind,
              activatedModel: false,
              fromTransfer: true,
              origin: origin,
            ),
            requestId: requestId,
          );
        } else if (res.initialized) {
          _emitTerminalFeedback(
            activeBridge,
            ModelFeedback(
              successKind,
              activatedModel: activated,
              fromTransfer: true,
              origin: origin,
            ),
            requestId: requestId,
          );
        } else {
          _emitTerminalFeedback(
            activeBridge,
            ModelFeedback(
              res.requiresRestart
                  ? ModelFeedbackKind.selectedRestart
                  : ModelFeedbackKind.savedNeedsRestart,
              activatedModel: false,
              fromTransfer: true,
              origin: origin,
            ),
            requestId: requestId,
          );
        }
        return;
      }
      if (res.code == 'CANCELLED') return;
      await _notifyEngineStateChanged();
      if (_disposed ||
          bridgeGen != _bridgeGen ||
          sessionGen != _transferSessionGen ||
          !isChipSupported) {
        return;
      }
      await Future.wait([
        refreshInstalledLocal(),
        refreshBenchmarks(),
        refreshEngineStatus(),
      ]);
      if (_disposed ||
          bridgeGen != _bridgeGen ||
          sessionGen != _transferSessionGen ||
          !isChipSupported) {
        return;
      }
      _emitTerminalFeedback(
        activeBridge,
        ModelFeedback(
          ModelFeedbackKind.errorMessage,
          code: res.code,
          fromTransfer: true,
          origin: origin,
        ),
        requestId: requestId,
      );
    } finally {
      if (!_disposed &&
          bridgeGen == _bridgeGen &&
          sessionGen == _transferSessionGen &&
          _ownsActiveFuture) {
        _activeTransfer = null;
        _ownsActiveFuture = false;
        _notify();
      }
    }
  }

  /// Launches the single-file SAF picker (`ACTION_OPEN_DOCUMENT`) and imports
  /// the chosen `.bbpack` or `.qtts` file through the unified pipeline.
  Future<void> importFromFile({Object? origin}) =>
      _runLocalImport(singleFile: true, origin: origin);

  /// Launches the folder SAF picker (`ACTION_OPEN_DOCUMENT_TREE`) and batch
  /// imports valid models through the unified pipeline.
  Future<void> importFromFolder({Object? origin}) =>
      _runLocalImport(singleFile: false, origin: origin);

  Future<void> _runLocalImport({
    required bool singleFile,
    Object? origin,
  }) async {
    if (_disposed || hasActiveTransfer || _switching) return;
    final activeBridge = _bridge;
    final bridgeGen = _bridgeGen;
    final sessionGen = ++_transferSessionGen;
    final sessionId = 'imp_${_nextImportSessionSeq++}';
    final requestId = singleFile ? _nextDownloadRequestId++ : null;
    _ownsActiveFuture = true;
    _activeTransfer = ActiveModelTransfer(
      isLocalImport: true,
      stage: ModelDownloadStage.copying,
      lastActiveStep: 0,
      progress: 0.0,
      processedBytes: -1,
      totalBytes: -1,
      requestId: requestId,
      sessionId: sessionId,
      origin: origin,
    );
    _notify();
    try {
      final res = singleFile
          ? await activeBridge.importModelFile(
              sessionId: sessionId,
              requestId: requestId,
            )
          : await activeBridge.importModelFolder(sessionId: sessionId);
      if (_disposed ||
          bridgeGen != _bridgeGen ||
          sessionGen != _transferSessionGen) {
        return;
      }
      if (res.ok) {
        // Always sync parent shell to actual engine state even when
        // initialized == false (covers fallback to another model or unload).
        await _notifyEngineStateChanged();
        if (_disposed ||
            bridgeGen != _bridgeGen ||
            sessionGen != _transferSessionGen) {
          return;
        }
        if (res.initialized &&
            _activationListenerCounts.isNotEmpty &&
            _claimImportReadyNotification(activeBridge, requestId, sessionId)) {
          await _notifyActivation();
        }
        if (_disposed ||
            bridgeGen != _bridgeGen ||
            sessionGen != _transferSessionGen) {
          return;
        }
        final activated = res.initialized && !res.requiresRestart;
        await Future.wait([
          refreshInstalledLocal(),
          refreshBenchmarks(),
          refreshEngineStatus(),
        ]);
        if (_disposed ||
            bridgeGen != _bridgeGen ||
            sessionGen != _transferSessionGen) {
          return;
        }
        if (res.initialized) {
          _emitTerminalFeedback(
            activeBridge,
            ModelFeedback(
              ModelFeedbackKind.importSuccess,
              count: res.importedFiles.length,
              isImport: true,
              activatedModel: activated,
              fromTransfer: true,
              origin: origin,
            ),
            requestId: requestId,
            sessionId: sessionId,
          );
        } else {
          _emitTerminalFeedback(
            activeBridge,
            ModelFeedback(
              res.requiresRestart
                  ? ModelFeedbackKind.selectedRestart
                  : ModelFeedbackKind.savedNeedsRestart,
              isImport: true,
              activatedModel: false,
              fromTransfer: true,
              origin: origin,
            ),
            requestId: requestId,
            sessionId: sessionId,
          );
        }
        return;
      }
      if (res.importedFiles.isNotEmpty) {
        await _notifyEngineStateChanged();
        if (_disposed ||
            bridgeGen != _bridgeGen ||
            sessionGen != _transferSessionGen) {
          return;
        }
        await Future.wait([
          refreshInstalledLocal(),
          refreshBenchmarks(),
          refreshEngineStatus(),
        ]);
        if (_disposed ||
            bridgeGen != _bridgeGen ||
            sessionGen != _transferSessionGen) {
          return;
        }
      }
      if (res.code == 'CANCELLED') return;
      _emitTerminalFeedback(
        activeBridge,
        ModelFeedback(
          ModelFeedbackKind.errorMessage,
          code: res.code,
          isImport: true,
          fromTransfer: true,
          origin: origin,
        ),
        requestId: requestId,
        sessionId: sessionId,
      );
    } finally {
      if (!_disposed &&
          bridgeGen == _bridgeGen &&
          sessionGen == _transferSessionGen &&
          _ownsActiveFuture) {
        _activeTransfer = null;
        _ownsActiveFuture = false;
        _notify();
      }
    }
  }

  /// Requests cancellation of whichever transfer (online download or local
  /// import) is currently active.
  Future<void> cancelActiveTransfer() async {
    final current = _activeTransfer;
    if (_disposed || current == null || current.cancelling) return;
    _activeTransfer = current.copyWith(cancelling: true);
    _notify();
    await _bridge.cancelModelDownload();
  }

  /// Selects an installed local model and triggers hot reload when supported.
  /// Returns the selected file name on success, or `null` otherwise.
  Future<String?> selectInstalledModel(
    String fileName, {
    Object? origin,
  }) async {
    if (_disposed || hasActiveTransfer || _switching) return null;
    final bridgeGen = _bridgeGen;
    final gen = ++_selectGen;
    _switching = true;
    _notify();
    try {
      final res = await _bridge.selectLocalModel(fileName: fileName);
      if (_disposed || bridgeGen != _bridgeGen) return null;
      // Always sync parent/local UI to the actual engine state (covers fallback,
      // unload, and pop-in-flight).
      await _notifyEngineStateChanged();
      if (_disposed || bridgeGen != _bridgeGen) return null;
      await _notifyActivation();
      if (_disposed || bridgeGen != _bridgeGen) return null;
      await refreshEngineStatus();
      if (_disposed || bridgeGen != _bridgeGen || gen != _selectGen) return null;
      if (!res.ok) {
        if (res.code == 'CANCELLED') return null;
        _emitFeedback(
          res.code == 'APP_UPDATE_REQUIRED' ||
                  res.code == 'ARCH_INCOMPATIBLE' ||
                  res.code == 'UNTRUSTED_SIGNATURE'
              ? ModelFeedback(
                  ModelFeedbackKind.errorMessage,
                  code: res.code,
                  origin: origin,
                )
              : ModelFeedback(ModelFeedbackKind.selectFailed, origin: origin),
        );
        return null;
      }
      final selected = res.selectedFileName ?? fileName;
      if (res.requiresRestart) {
        _emitFeedback(
          ModelFeedback(ModelFeedbackKind.selectedRestart, origin: origin),
        );
      } else if (res.initialized) {
        _emitFeedback(
          ModelFeedback(
            ModelFeedbackKind.selectedActive,
            activatedModel: true,
            origin: origin,
          ),
        );
      } else {
        _emitFeedback(
          ModelFeedback(ModelFeedbackKind.savedNeedsRestart, origin: origin),
        );
      }
      return selected;
    } finally {
      if (!_disposed && bridgeGen == _bridgeGen && gen == _selectGen) {
        _switching = false;
        _notify();
      }
    }
  }

  /// Deletes an installed local model pack or `.qtts` file.
  /// Returns `true` when deletion succeeded.
  Future<bool> deleteInstalledModel(
    InstalledLocalModel item, {
    bool refreshBenchmarksAfter = true,
  }) async {
    if (_disposed || hasActiveTransfer || _switching) return false;
    final bridgeGen = _bridgeGen;
    final res = await _bridge.deleteLocalModel(fileName: item.fileName);
    if (_disposed || bridgeGen != _bridgeGen) return false;
    if (res.ok) {
      await Future.wait([
        refreshInstalledLocal(),
        if (refreshBenchmarksAfter) refreshBenchmarks(),
        refreshEngineStatus(),
      ]);
      if (_disposed || bridgeGen != _bridgeGen) return false;
      await _notifyEngineStateChanged();
      if (_disposed || bridgeGen != _bridgeGen) return false;
      _emitFeedback(const ModelFeedback(ModelFeedbackKind.deleted));
      return true;
    }
    _emitFeedback(const ModelFeedback(ModelFeedbackKind.deleteFailed));
    return false;
  }

  /// Emits a validation feedback notice (e.g. version unknown, update required,
  /// or unpublished source) to active UI listeners.
  void emitFeedback(ModelFeedback feedback) => _emitFeedback(feedback);

  /// Notifies parent shells (e.g. after switching models inside a child route
  /// such as `BenchmarkPage`) and refreshes live engine status exactly once
  /// per listener channel.
  Future<void> notifyEngineChanged() async {
    if (_disposed) return;
    final bridgeGen = _bridgeGen;
    await _notifyEngineStateChanged();
    if (_disposed || bridgeGen != _bridgeGen) return;
    await _notifyActivation();
    if (_disposed || bridgeGen != _bridgeGen) return;
    await refreshEngineStatus();
  }
}
