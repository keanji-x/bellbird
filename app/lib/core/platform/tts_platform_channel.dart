import 'dart:async';
import 'dart:convert';
import 'dart:ui' show PlatformDispatcher;

import 'package:flutter/services.dart';

import '../l10n/app_strings.dart';
import '../../features/diagnostics/diagnostic_snapshot.dart';
import '../../features/diagnostics/model_benchmark.dart';
import '../../features/models/model_guide_info.dart';
import '../../features/infinity_fm/music_radio_models.dart';
import 'prosody_models.dart';
import 'voice_models.dart';
import '../../features/tts_reading/reading_setup.dart';
import 'bellbird_channels.dart';

/// Fast, model-agnostic local startup snapshot read without blocking on native
/// engine initialization (`initLock`). Never caches hardware acceleration (`htpActive`).
class StartupSnapshot {
  const StartupSnapshot({
    this.appLanguage = 'system',
    this.readingSetup = const ReadingSetup(),
    this.paletteKey,
    this.title,
  });

  final String appLanguage;
  final ReadingSetup readingSetup;
  final String? paletteKey;
  final String? title;

  factory StartupSnapshot.fromMap(Map<dynamic, dynamic> map) {
    final setupMap = map['readingSetup'];
    final setup = setupMap is Map
        ? ReadingSetup(
            enabled: setupMap['enabled'] as bool?,
            opened: setupMap['opened'] == true,
            autoStart: setupMap['autoStart'] == true,
          )
        : const ReadingSetup();
    final rawKey = (map['paletteKey'] as String?)?.trim();
    final rawTitle = (map['title'] as String?)?.trim();
    return StartupSnapshot(
      appLanguage: (map['appLanguage'] as String?) ?? 'system',
      readingSetup: setup,
      paletteKey: (rawKey != null && rawKey.isNotEmpty) ? rawKey : null,
      title: (rawTitle != null && rawTitle.isNotEmpty) ? rawTitle : null,
    );
  }
}

/// Installed `.bbpack` archive or bare `.qtts` file reported from app-private
/// `filesDir/models/`.
class InstalledLocalModel {
  const InstalledLocalModel({
    required this.fileName,
    required this.sizeBytes,
    this.sourceKey,
    this.localFileStamp,
    this.packId,
    this.modelId,
    this.modelFile,
    this.version,
    this.targetArch,
    this.hasAccel = false,
    this.minAppVersionCode = 0,
    this.compatible = true,
    this.incompatibleReason,
    this.format = 'qtts',
  });

  final String fileName;
  final int sizeBytes;
  final String? sourceKey;
  final String? localFileStamp;
  final String? packId;
  final String? modelId;
  final String? modelFile;
  final String? version;
  final String? targetArch;
  final bool hasAccel;
  final int minAppVersionCode;
  final bool compatible;
  final String? incompatibleReason;
  final String format;

  bool get isBbpack =>
      format == 'bbpack' && packId != null && packId!.isNotEmpty;

  String get effectiveModelName =>
      (isBbpack && modelFile != null && modelFile!.isNotEmpty)
          ? modelFile!
          : fileName;

  bool matchesActiveEngine(EngineStatus status) {
    if (!status.ready) return false;
    final activeName = status.modelName.trim();
    if (activeName.isEmpty) return false;
    final activeSource = status.modelSourceKey.trim();
    if (isBbpack) {
      final exactSource = sourceKey?.trim() ?? '';
      return exactSource.isNotEmpty &&
          activeSource == exactSource &&
          activeName == effectiveModelName;
    }
    if (activeSource != 'private_files' || activeName != fileName) {
      return false;
    }
    final itemStamp = localFileStamp?.trim() ?? '';
    final statusStamp = status.localFileStamp.trim();
    if (itemStamp.isNotEmpty && statusStamp.isNotEmpty) {
      return itemStamp == statusStamp;
    }
    return true;
  }

  factory InstalledLocalModel.fromMap(Map<dynamic, dynamic> map) {
    final rawFormat = (map['format'] as String?)?.trim();
    final rawSourceKey = (map['sourceKey'] as String?)?.trim();
    final rawStamp = (map['localFileStamp'] as String?)?.trim();
    return InstalledLocalModel(
      fileName: (map['fileName'] as String?) ?? '',
      sizeBytes: (map['sizeBytes'] as num?)?.toInt() ?? 0,
      sourceKey: (rawSourceKey != null && rawSourceKey.isNotEmpty)
          ? rawSourceKey
          : null,
      localFileStamp: (rawStamp != null && rawStamp.isNotEmpty)
          ? rawStamp
          : null,
      packId: (map['packId'] as String?)?.trim(),
      modelId: (map['modelId'] as String?)?.trim(),
      modelFile: (map['modelFile'] as String?)?.trim(),
      version: (map['version'] as String?)?.trim(),
      targetArch: (map['targetArch'] as String?)?.trim(),
      hasAccel: map['hasAccel'] == true,
      minAppVersionCode: (map['minAppVersionCode'] as num?)?.toInt() ?? 0,
      compatible: map['compatible'] is bool ? map['compatible'] as bool : true,
      incompatibleReason: (map['incompatibleReason'] as String?)?.trim(),
      format: (rawFormat != null && rawFormat.isNotEmpty) ? rawFormat : 'qtts',
    );
  }
}

/// Result of deleting an installed local `.bbpack` or `.qtts` model.
class ModelDeleteResult {
  const ModelDeleteResult({required this.ok, this.code});

  final bool ok;
  final String? code;

  factory ModelDeleteResult.fromMap(Map<dynamic, dynamic> map) =>
      ModelDeleteResult(
        ok: map['ok'] == true,
        code: map['code'] as String?,
      );
}

/// Result of an in-app `.qtts` download request.
class ModelTransferResult {
  const ModelTransferResult({
    required this.ok,
    this.code,
    this.fileName,
    this.initialized = false,
    this.requiresRestart = false,
  });

  final bool ok;
  final String? code;
  final String? fileName;
  final bool initialized;
  final bool requiresRestart;

  factory ModelTransferResult.fromMap(Map<dynamic, dynamic> map) =>
      ModelTransferResult(
        ok: map['ok'] == true,
        code: map['code'] as String?,
        fileName: map['fileName'] as String?,
        initialized: map['initialized'] == true,
        requiresRestart: map['requiresRestart'] == true,
      );
}

/// Result of a SAF local folder or single-file model import.
class ModelImportResult {
  const ModelImportResult({
    required this.ok,
    this.code,
    this.importedFiles = const [],
    this.initialized = false,
    this.requiresRestart = false,
  });

  final bool ok;
  final String? code;
  final List<String> importedFiles;
  final bool initialized;
  final bool requiresRestart;

  factory ModelImportResult.fromMap(Map<dynamic, dynamic> map) {
    final rawFiles = map['importedFiles'];
    final files = rawFiles is List
        ? rawFiles.whereType<String>().toList(growable: false)
        : const <String>[];
    return ModelImportResult(
      ok: map['ok'] == true,
      code: map['code'] as String?,
      importedFiles: files,
      initialized: map['initialized'] == true,
      requiresRestart: map['requiresRestart'] == true,
    );
  }
}

/// Result of persisting/selecting an installed local `.qtts` model.
class ModelSelectResult {
  const ModelSelectResult({
    required this.ok,
    this.code,
    this.selectedFileName,
    this.initialized = false,
    this.requiresRestart = false,
  });

  final bool ok;
  final String? code;
  final String? selectedFileName;
  final bool initialized;
  final bool requiresRestart;

  factory ModelSelectResult.fromMap(Map<dynamic, dynamic> map) =>
      ModelSelectResult(
        ok: map['ok'] == true,
        code: map['code'] as String?,
        selectedFileName: map['selectedFileName'] as String?,
        initialized: map['initialized'] == true,
        requiresRestart: map['requiresRestart'] == true,
      );
}

/// High-level stage reported during model download, copy, verification, extraction, and engine init.
enum ModelDownloadStage {
  downloading,
  copying,
  verifying,
  extracting,
  installing,
  initializing,
  completed,
  cancelled,
  failed;

  static ModelDownloadStage fromWire(String? raw) => switch (raw?.trim()) {
    'downloading' => ModelDownloadStage.downloading,
    'copying' => ModelDownloadStage.copying,
    'verifying' => ModelDownloadStage.verifying,
    'extracting' => ModelDownloadStage.extracting,
    'installing' => ModelDownloadStage.installing,
    'initializing' => ModelDownloadStage.initializing,
    'completed' => ModelDownloadStage.completed,
    'cancelled' => ModelDownloadStage.cancelled,
    'failed' => ModelDownloadStage.failed,
    _ => ModelDownloadStage.downloading,
  };
}

/// Throttled download/import progress emitted on [BellbirdChannels.modelDownloadEvents].
class ModelDownloadProgress {
  const ModelDownloadProgress({
    required this.state,
    this.fileName = '',
    this.downloadedBytes = 0,
    this.totalBytes = -1,
    required this.progress,
    this.bytesPerSecond = 0,
    this.requestId,
    this.seq,
    this.code,
    this.initialized,
    this.requiresRestart,
    this.source = 'download',
    this.sessionId,
    this.currentFileIndex,
    this.totalFiles,
    this.importedCount,
  });

  final String state;
  final String fileName;
  final int downloadedBytes;
  final int totalBytes;
  final double progress;
  final int bytesPerSecond;
  final int? requestId;
  final int? seq;
  final String? code;
  final bool? initialized;
  final bool? requiresRestart;
  final String source;
  final String? sessionId;
  final int? currentFileIndex;
  final int? totalFiles;
  final int? importedCount;

  bool get isLocalImport => source == 'local_import';

  ModelDownloadStage get stage => ModelDownloadStage.fromWire(state);

  bool get isTerminal =>
      stage == ModelDownloadStage.completed ||
      stage == ModelDownloadStage.failed ||
      stage == ModelDownloadStage.cancelled;

  factory ModelDownloadProgress.fromMap(Map<dynamic, dynamic> map) {
    final rawBps = (map['bytesPerSecond'] as num?)?.toInt() ?? 0;
    final rawCode = (map['code'] as String?)?.trim();
    final rawSource = (map['source'] as String?)?.trim();
    final rawSid = map['sessionId']?.toString().trim();
    return ModelDownloadProgress(
      state: (map['state'] as String?) ?? 'downloading',
      fileName: (map['fileName'] as String?) ?? '',
      downloadedBytes: (map['downloadedBytes'] as num?)?.toInt() ?? 0,
      totalBytes: (map['totalBytes'] as num?)?.toInt() ?? -1,
      progress: ((map['progress'] as num?)?.toDouble() ?? 0.0).clamp(0.0, 1.0),
      bytesPerSecond: rawBps > 0 ? rawBps : 0,
      requestId: (map['requestId'] as num?)?.toInt(),
      seq: (map['seq'] as num?)?.toInt(),
      code: (rawCode != null && rawCode.isNotEmpty) ? rawCode : null,
      initialized: map['initialized'] is bool
          ? map['initialized'] as bool
          : null,
      requiresRestart: map['requiresRestart'] is bool
          ? map['requiresRestart'] as bool
          : null,
      source: (rawSource != null && rawSource.isNotEmpty)
          ? rawSource
          : 'download',
      sessionId: (rawSid != null && rawSid.isNotEmpty) ? rawSid : null,
      currentFileIndex: (map['currentFileIndex'] as num?)?.toInt(),
      totalFiles: (map['totalFiles'] as num?)?.toInt(),
      importedCount: (map['importedCount'] as num?)?.toInt(),
    );
  }
}

/// Cold-start engine initialization stage emitted on [BellbirdChannels.engineInitEvents].
enum EngineInitStage {
  discovering,
  verifying,
  loadingEngine,
  compilingNpu,
  ready,
  missing,
  failed;

  static EngineInitStage fromWire(String? raw) => switch (raw?.trim()) {
    'discovering' => EngineInitStage.discovering,
    'verifying' => EngineInitStage.verifying,
    'loading_engine' => EngineInitStage.loadingEngine,
    'compiling_npu' => EngineInitStage.compilingNpu,
    'ready' => EngineInitStage.ready,
    'missing' => EngineInitStage.missing,
    'failed' => EngineInitStage.failed,
    _ => EngineInitStage.discovering,
  };
}

/// Snapshot emitted on [BellbirdChannels.engineInitEvents] during cold start.
class EngineInitProgress {
  const EngineInitProgress({
    required this.stage,
    this.modelName = '',
  });

  final EngineInitStage stage;
  final String modelName;

  factory EngineInitProgress.fromMap(Map<dynamic, dynamic> map) {
    return EngineInitProgress(
      stage: EngineInitStage.fromWire(map['stage'] as String?),
      modelName: (map['modelName'] as String?)?.trim() ?? '',
    );
  }
}

/// Platform bridge contract between single-page Flutter UI and Kotlin Android shell.
/// Injectable for clean widget tests.
abstract class VoicePlatformBridge {
  Future<StartupSnapshot> getStartupSnapshot();
  Future<void> saveUiAppearance({
    required String paletteKey,
    required String title,
  });
  Future<DiagnosticSnapshot?> getDiagnosticSnapshot();
  Future<SelfCheckResult?> runSelfCheck();
  Future<bool?> exportSelfCheck(String runId);
  Future<void> discardSelfCheck(String runId);
  Future<ModelBenchmarkRunResult> runModelBenchmark();
  Future<Map<String, ModelBenchmarkRecord>> getModelBenchmarks();
  Future<EngineStatus> getEngineStatus();
  Future<DeviceModelGuideInfo> getDeviceModelGuideInfo();
  Future<String?> fetchModelCatalog({required String source});
  Future<List<InstalledLocalModel>> listInstalledLocalModels();
  Future<ModelSelectResult> selectLocalModel({required String fileName});
  Future<ModelDeleteResult> deleteLocalModel({required String fileName});
  Future<ModelTransferResult> downloadModel({
    required String url,
    required String fileName,
    required String expectedSha256,
    int? expectedBytes,
    int? requestId,
  });
  Future<ModelDownloadProgress?> getActiveModelDownload();
  Future<void> cancelModelDownload();
  Future<ModelImportResult> importModelFolder({String? sessionId});
  Future<ModelImportResult> importModelFile({
    String? sessionId,
    int? requestId,
  });
  Stream<ModelDownloadProgress> get modelDownloadEvents;
  Stream<EngineInitProgress> get engineInitEvents;
  Future<bool> openExternalUrl(String url);
  Future<List<VoiceItem>> listVoices();
  Future<ReadingSetup> readingSetup();
  Future<String> getDefaultVoiceId();
  Future<void> setDefaultVoiceId(String voiceId);
  Future<double> getSpeechRate();
  Future<void> setSpeechRate(double rate);
  Future<String> getAppLanguage();
  Future<void> setAppLanguage(String language);
  Future<SettingsDestination> openTtsSettings({bool general = false});
  Future<bool> openHyperOsBatterySettings();
  Future<bool> openHyperOsAutoStartSettings();
  Future<void> startPreview({
    required int requestId,
    String? controlPrompt,
    bool voiceDesign = false,
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  });
  Future<void> stopPreview();
  Stream<PreviewPlaybackEvent> get playbackEvents;
  Future<ProsodyStatus> getProsodyStatus();
  Future<ProsodyStatus> setProsodyConfig({
    required int mode,
    required int intensity,
    String? modelPath,
  });
  Future<ProsodyActionResult> importProsodyModel();
  Future<ProsodyActionResult> deleteProsodyModel(String modelPath);
  Stream<MusicPlaybackEvent> musicEvents();
  Future<bool> musicStartSegment({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
  });
  Future<bool> musicPrebufferNext({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
  });
  Future<({bool ok, String code})> musicCrossfadeToNext();
  Future<void> musicPause();
  Future<int?> musicResume();
  Future<void> musicStop();
  Future<MusicPlaybackEvent?> musicGetState();
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicSaveFavoriteWav({
    required String title,
    required String presetId,
    required int seed,
    int? bpm,
    required String caption,
    int seconds = 30,
  });
  Future<List<MusicFavorite>> musicListFavorites();
  Future<bool> musicDeleteFavorite(String id);
  Future<({bool ok, String code})> musicPlayFavorite(String id);
}

class AndroidVoicePlatformBridge implements VoicePlatformBridge {
  AndroidVoicePlatformBridge();

  static const MethodChannel _channel = MethodChannel(BellbirdChannels.tts);
  static const EventChannel _eventChannel = EventChannel(
    BellbirdChannels.previewEvents,
  );
  static const EventChannel _modelDownloadEventChannel = EventChannel(
    BellbirdChannels.modelDownloadEvents,
  );
  static const EventChannel _engineInitEventChannel = EventChannel(
    BellbirdChannels.engineInitEvents,
  );
  static const EventChannel _musicEventChannel = EventChannel(
    BellbirdChannels.musicEvents,
  );

  Stream<PreviewPlaybackEvent>? _cachedStream;
  Stream<ModelDownloadProgress>? _cachedDownloadStream;
  Stream<EngineInitProgress>? _cachedEngineInitStream;
  Stream<MusicPlaybackEvent>? _cachedMusicStream;
  AppLanguage _cachedLanguage = AppLanguage.system;

  AppStrings get _strings => AppStrings.fromPreference(
    _cachedLanguage,
    systemLocale: PlatformDispatcher.instance.locale,
  );

  @override
  Future<StartupSnapshot> getStartupSnapshot() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'getStartupSnapshot',
      );
      if (raw == null) return const StartupSnapshot();
      final snapshot = StartupSnapshot.fromMap(raw);
      _cachedLanguage = AppLanguage.fromStorageKey(snapshot.appLanguage);
      return snapshot;
    } on Exception {
      return const StartupSnapshot();
    }
  }

  @override
  Future<void> saveUiAppearance({
    required String paletteKey,
    required String title,
  }) async {
    try {
      await _channel.invokeMethod<void>('saveUiAppearance', {
        'paletteKey': paletteKey,
        'title': title,
      });
    } on Exception {
      // Best-effort UI hint persistence.
    }
  }

  @override
  Future<DiagnosticSnapshot?> getDiagnosticSnapshot() async {
    final data = await _channel.invokeMapMethod<Object?, Object?>(
      'getDiagnosticSnapshot',
    );
    return DiagnosticSnapshot.fromMap(data);
  }

  @override
  Future<SelfCheckResult?> runSelfCheck() async {
    final data = await _channel.invokeMapMethod<Object?, Object?>('runSelfCheck');
    final snapshot = DiagnosticSnapshot.fromMap(data);
    if (snapshot == null) return null;
    final id = data?['exportId'];
    return (snapshot: snapshot, exportId: id is String ? id : null);
  }

  @override
  Future<bool?> exportSelfCheck(String runId) =>
      _channel.invokeMethod<bool>('exportSelfCheck', runId);

  @override
  Future<void> discardSelfCheck(String runId) async {
    try {
      await _channel.invokeMethod<void>('discardSelfCheck', runId);
    } on Exception {
      // Activity teardown also drops the in-memory clip.
    }
  }

  @override
  Future<ModelBenchmarkRunResult> runModelBenchmark() async {
    try {
      final raw = await _channel.invokeMapMethod<Object?, Object?>(
        'runModelBenchmark',
      );
      return ModelBenchmarkRunResult.fromMap(raw);
    } on Exception {
      return const ModelBenchmarkRunResult(ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<Map<String, ModelBenchmarkRecord>> getModelBenchmarks() async {
    try {
      final raw = await _channel.invokeMapMethod<Object?, Object?>(
        'getModelBenchmarks',
      );
      if (raw == null || raw.isEmpty) return const {};
      final parsed = <String, ModelBenchmarkRecord>{};
      for (final entry in raw.entries) {
        final record = ModelBenchmarkRecord.tryFromMap(entry.value);
        if (record != null) {
          parsed[record.modelKey] = record;
        }
      }
      return parsed;
    } on Exception {
      return const {};
    }
  }

  @override
  Future<EngineStatus> getEngineStatus() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'getEngineStatus',
      );
      if (raw == null) {
        return const EngineStatus(ready: false);
      }
      return EngineStatus.fromMap(raw);
    } catch (e) {
      return EngineStatus(
        ready: false,
        error: _strings.engineStatusCheckFailed(e),
      );
    }
  }

  @override
  Future<DeviceModelGuideInfo> getDeviceModelGuideInfo() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'getDeviceModelGuideInfo',
      );
      if (raw == null) {
        return DeviceModelGuideInfo.fallback();
      }
      return DeviceModelGuideInfo.fromMap(raw);
    } on Exception {
      return DeviceModelGuideInfo.fallback();
    }
  }

  @override
  Future<String?> fetchModelCatalog({required String source}) async {
    try {
      return await _channel.invokeMethod<String>('fetchModelCatalog', {
        'source': source,
      });
    } on Exception {
      return null;
    }
  }

  @override
  Future<List<InstalledLocalModel>> listInstalledLocalModels() async {
    try {
      final raw = await _channel.invokeListMethod<dynamic>(
        'listInstalledLocalModels',
      );
      if (raw == null) return const [];
      return raw
          .whereType<Map<dynamic, dynamic>>()
          .map(InstalledLocalModel.fromMap)
          .where((item) => item.fileName.isNotEmpty)
          .toList(growable: false);
    } on Exception {
      return const [];
    }
  }

  @override
  Future<ModelSelectResult> selectLocalModel({required String fileName}) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'selectLocalModel',
        {'fileName': fileName},
      );
      if (raw == null) {
        return const ModelSelectResult(ok: false, code: 'NO_RESULT');
      }
      return ModelSelectResult.fromMap(raw);
    } on Exception {
      return const ModelSelectResult(ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<ModelDeleteResult> deleteLocalModel({required String fileName}) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'deleteLocalModel',
        {'fileName': fileName},
      );
      if (raw == null) {
        return const ModelDeleteResult(ok: false, code: 'NO_RESULT');
      }
      return ModelDeleteResult.fromMap(raw);
    } on Exception {
      return const ModelDeleteResult(ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<ModelTransferResult> downloadModel({
    required String url,
    required String fileName,
    required String expectedSha256,
    int? expectedBytes,
    int? requestId,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'downloadModel',
        {
          'url': url,
          'fileName': fileName,
          'expectedSha256': expectedSha256,
          if (expectedBytes != null && expectedBytes > 0)
            'sizeBytes': expectedBytes,
          'requestId': ?requestId,
        },
      );
      if (raw == null) {
        return const ModelTransferResult(ok: false, code: 'NO_RESULT');
      }
      return ModelTransferResult.fromMap(raw);
    } on Exception {
      return const ModelTransferResult(ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<ModelDownloadProgress?> getActiveModelDownload() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'getActiveModelDownload',
      );
      if (raw == null || raw.isEmpty) return null;
      return ModelDownloadProgress.fromMap(raw);
    } on Exception {
      return null;
    }
  }

  @override
  Future<void> cancelModelDownload() async {
    try {
      await _channel.invokeMethod<void>('cancelModelDownload');
    } on Exception {
      // Best-effort cancellation.
    }
  }

  @override
  Future<ModelImportResult> importModelFolder({String? sessionId}) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'importModelFolder',
        sessionId == null ? null : {'sessionId': sessionId},
      );
      if (raw == null) {
        return const ModelImportResult(ok: false, code: 'NO_RESULT');
      }
      return ModelImportResult.fromMap(raw);
    } on Exception {
      return const ModelImportResult(ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<ModelImportResult> importModelFile({
    String? sessionId,
    int? requestId,
  }) async {
    try {
      final args = <String, dynamic>{
        'sessionId': ?sessionId,
        'requestId': ?requestId,
      };
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'importModelFile',
        args.isEmpty ? null : args,
      );
      if (raw == null) {
        return const ModelImportResult(ok: false, code: 'NO_RESULT');
      }
      return ModelImportResult.fromMap(raw);
    } on Exception {
      return const ModelImportResult(ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Stream<ModelDownloadProgress> get modelDownloadEvents {
    _cachedDownloadStream ??= _modelDownloadEventChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => ModelDownloadProgress.fromMap(event as Map));
    return _cachedDownloadStream!;
  }

  @override
  Stream<EngineInitProgress> get engineInitEvents {
    _cachedEngineInitStream ??= _engineInitEventChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => EngineInitProgress.fromMap(event as Map));
    return _cachedEngineInitStream!;
  }

  @override
  Future<bool> openExternalUrl(String url) async {
    try {
      return await _channel.invokeMethod<bool>('openExternalUrl', {
            'url': url,
          }) ??
          false;
    } on Exception {
      return false;
    }
  }

  @override
  Future<List<VoiceItem>> listVoices() async {
    try {
      final raw = await _channel.invokeMethod<String>('listVoicesJson');
      if (raw == null || raw.isEmpty) {
        return const [];
      }
      final decoded = jsonDecode(raw) as List<dynamic>;
      return decoded
          .whereType<Map<String, dynamic>>()
          .map(VoiceItem.fromJson)
          .where((v) => !v.isPlaceholder)
          .toList();
    } catch (_) {
      return const [];
    }
  }

  @override
  Future<ReadingSetup> readingSetup() async {
    try {
      final data = await _channel.invokeMapMethod<String, dynamic>(
        'readingSetup',
      );
      return ReadingSetup(
        enabled: data?['enabled'] as bool?,
        opened: data?['opened'] == true,
        autoStart: data?['autoStart'] == true,
      );
    } on Exception {
      return const ReadingSetup();
    }
  }

  @override
  Future<String> getDefaultVoiceId() async {
    try {
      return (await _channel.invokeMethod<String>('getDefaultVoiceId')) ?? '';
    } on Exception {
      return '';
    }
  }

  @override
  Future<void> setDefaultVoiceId(String voiceId) async {
    try {
      await _channel.invokeMethod<void>('setDefaultVoiceId', {
        'voiceId': voiceId,
      });
    } on MissingPluginException {
      // No-op on non-Android hosts
    }
  }

  @override
  Future<double> getSpeechRate() async {
    try {
      return (await _channel.invokeMethod<double>('getSpeechRate')) ?? 1.0;
    } on Exception {
      return 1.0;
    }
  }

  @override
  Future<void> setSpeechRate(double rate) async {
    try {
      await _channel.invokeMethod<void>('setSpeechRate', {'rate': rate});
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Future<String> getAppLanguage() async {
    try {
      final raw =
          (await _channel.invokeMethod<String>('getAppLanguage')) ?? 'system';
      _cachedLanguage = AppLanguage.fromStorageKey(raw);
      return _cachedLanguage.storageKey;
    } on Exception {
      return 'system';
    }
  }

  @override
  Future<void> setAppLanguage(String language) async {
    _cachedLanguage = AppLanguage.fromStorageKey(language);
    try {
      await _channel.invokeMethod<void>('setAppLanguage', {
        'language': _cachedLanguage.storageKey,
      });
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Future<SettingsDestination> openTtsSettings({bool general = false}) async {
    try {
      final route = await _channel.invokeMethod<String>('openTtsSettings', {
        'general': general,
      });
      return switch (route) {
        'tts' => SettingsDestination.tts,
        'manual' => SettingsDestination.manual,
        'general' => SettingsDestination.general,
        _ => SettingsDestination.failed,
      };
    } on Exception {
      return SettingsDestination.failed;
    }
  }

  Future<bool> _openBackgroundSettings(String method) async {
    try {
      return await _channel.invokeMethod<bool>(method) ?? false;
    } on Exception {
      return false;
    }
  }

  @override
  Future<bool> openHyperOsBatterySettings() =>
      _openBackgroundSettings('openHyperOsBatterySettings');

  @override
  Future<bool> openHyperOsAutoStartSettings() =>
      _openBackgroundSettings('openHyperOsAutoStartSettings');

  @override
  Future<void> startPreview({
    required int requestId,
    String? controlPrompt,
    bool voiceDesign = false,
    required String voiceId,
    required String text,
    required double speechRate,
    double startProgress = 0.0,
  }) async {
    await _channel.invokeMethod<void>('startPreview', {
      'requestId': requestId,
      'controlPrompt': ?controlPrompt,
      if (voiceDesign) 'voiceDesign': true,
      'voiceId': voiceId,
      'text': text,
      'speechRate': speechRate,
      'startProgress': startProgress,
    });
  }

  @override
  Future<void> stopPreview() async {
    try {
      await _channel.invokeMethod<void>('stopPreview');
    } on MissingPluginException {
      // No-op
    }
  }

  @override
  Stream<PreviewPlaybackEvent> get playbackEvents {
    _cachedStream ??= _eventChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => PreviewPlaybackEvent.fromMap(event as Map));
    return _cachedStream!;
  }

  @override
  Future<ProsodyStatus> getProsodyStatus() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'getProsodyStatus',
      );
      if (raw == null) {
        return ProsodyStatus(
          state: 'error',
          lastError: _strings.prosodyStatusUnavailable,
        );
      }
      return ProsodyStatus.fromMap(raw);
    } on Exception catch (e) {
      return ProsodyStatus(
        state: 'error',
        lastError: _strings.prosodyStatusReadFailed(e),
      );
    }
  }

  @override
  Future<ProsodyStatus> setProsodyConfig({
    required int mode,
    required int intensity,
    String? modelPath,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'setProsodyConfig',
        {'mode': mode, 'intensity': intensity, 'modelPath': ?modelPath},
      );
      if (raw == null) {
        return ProsodyStatus(
          state: 'error',
          lastError: _strings.prosodyConfigNoResult,
        );
      }
      return ProsodyStatus.fromMap(raw);
    } on Exception catch (e) {
      return ProsodyStatus(
        state: 'error',
        lastError: _strings.prosodyConfigUpdateFailed(e),
      );
    }
  }

  @override
  Future<ProsodyActionResult> importProsodyModel() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'importProsodyModel',
      );
      if (raw == null) {
        return ProsodyActionResult(
          ok: false,
          error: _strings.prosodyImportNoResult,
        );
      }
      return ProsodyActionResult.fromMap(raw);
    } on Exception catch (e) {
      return ProsodyActionResult(
        ok: false,
        error: _strings.prosodyImportException(e),
      );
    }
  }

  @override
  Future<ProsodyActionResult> deleteProsodyModel(String modelPath) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'deleteProsodyModel',
        {'modelPath': modelPath},
      );
      if (raw == null) {
        return ProsodyActionResult(
          ok: false,
          error: _strings.prosodyDeleteNoResult,
        );
      }
      return ProsodyActionResult.fromMap(raw);
    } on Exception catch (e) {
      return ProsodyActionResult(
        ok: false,
        error: _strings.prosodyDeleteException(e),
      );
    }
  }

  @override
  Stream<MusicPlaybackEvent> musicEvents() {
    _cachedMusicStream ??= _musicEventChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => MusicPlaybackEvent.fromMap(event as Map));
    return _cachedMusicStream!;
  }

  @override
  Future<bool> musicStartSegment({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicStartSegment',
        {
          'requestJson': requestJson,
          'segmentId': segmentId,
          'presetId': presetId,
          'seed': seed,
        },
      );
      return raw?['ok'] == true;
    } on Exception {
      return false;
    }
  }

  @override
  Future<bool> musicPrebufferNext({
    required String requestJson,
    required String segmentId,
    required String presetId,
    required int seed,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicPrebufferNext',
        {
          'requestJson': requestJson,
          'segmentId': segmentId,
          'presetId': presetId,
          'seed': seed,
        },
      );
      return raw?['ok'] == true;
    } on Exception {
      return false;
    }
  }

  @override
  Future<({bool ok, String code})> musicCrossfadeToNext() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicCrossfadeToNext',
      );
      return (
        ok: raw?['ok'] == true,
        code: (raw?['code'] as String?) ?? 'NO_RESULT',
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<void> musicPause() async {
    try {
      await _channel.invokeMethod<void>('musicPause');
    } on Exception {
      // Best-effort pause.
    }
  }

  @override
  Future<int?> musicResume() async {
    try {
      final res = await _channel.invokeMethod<dynamic>('musicResume');
      if (res is Map) {
        final raw = res['eventSeq'];
        if (raw is int) return raw;
        if (raw is num) return raw.toInt();
      }
    } on Exception {
      // Best-effort resume.
    }
    return null;
  }

  @override
  Future<void> musicStop() async {
    try {
      await _channel.invokeMethod<void>('musicStop');
    } on Exception {
      // Best-effort stop.
    }
  }

  @override
  Future<MusicPlaybackEvent?> musicGetState() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicGetState',
      );
      return raw == null ? null : MusicPlaybackEvent.fromMap(raw);
    } on Exception {
      return null;
    }
  }

  @override
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicSaveFavoriteWav({
    required String title,
    required String presetId,
    required int seed,
    int? bpm,
    required String caption,
    int seconds = 30,
  }) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicSaveFavoriteWav',
        {
          'title': title,
          'presetId': presetId,
          'seed': seed,
          'bpm': bpm,
          'caption': caption,
          'seconds': seconds.clamp(1, 30),
        },
      );
      if (raw == null) {
        return (ok: false, code: 'NO_RESULT', favorite: null);
      }
      final favMap = raw['favorite'];
      final favorite = favMap is Map ? MusicFavorite.fromMap(favMap) : null;
      return (
        ok: raw['ok'] == true,
        code: (raw['code'] as String?) ?? 'UNKNOWN',
        favorite: favorite,
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR', favorite: null);
    }
  }

  @override
  Future<List<MusicFavorite>> musicListFavorites() async {
    try {
      final raw = await _channel.invokeListMethod<dynamic>(
        'musicListFavorites',
      );
      if (raw == null) return const [];
      return raw
          .whereType<Map<dynamic, dynamic>>()
          .map(MusicFavorite.fromMap)
          .where((fav) => fav.id.isNotEmpty)
          .toList(growable: false);
    } on Exception {
      return const [];
    }
  }

  @override
  Future<bool> musicDeleteFavorite(String id) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicDeleteFavorite',
        {'id': id},
      );
      return raw?['ok'] == true;
    } on Exception {
      return false;
    }
  }

  @override
  Future<({bool ok, String code})> musicPlayFavorite(String id) async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'musicPlayFavorite',
        {'id': id},
      );
      return (
        ok: raw?['ok'] == true,
        code: (raw?['code'] as String?) ?? 'NO_RESULT',
      );
    } on Exception {
      return (ok: false, code: 'CHANNEL_ERROR');
    }
  }
}
