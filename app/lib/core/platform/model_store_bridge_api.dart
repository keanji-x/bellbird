import 'dart:async';

import 'package:flutter/services.dart';

import 'models/model_guide_info.dart';
import 'bellbird_channels.dart';
import 'voice_models.dart';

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

/// Model catalog, download, SAF import, activation, deletion, and device guide bridge.
abstract class ModelStoreBridgeApi {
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
    bool activate = true,
  });
  Future<ModelDownloadProgress?> getActiveModelDownload();
  Future<void> cancelModelDownload();
  Future<ModelImportResult> importModelFolder({String? sessionId});
  Future<ModelImportResult> importModelFile({
    String? sessionId,
    int? requestId,
  });
  Stream<ModelDownloadProgress> get modelDownloadEvents;
}

/// Android [MethodChannel]/[EventChannel] implementation of [ModelStoreBridgeApi].
class AndroidModelStoreBridge implements ModelStoreBridgeApi {
  AndroidModelStoreBridge({
    this._channel = const MethodChannel(BellbirdChannels.tts),
    this._modelDownloadEventChannel = const EventChannel(
      BellbirdChannels.modelDownloadEvents,
    ),
  });

  final MethodChannel _channel;
  final EventChannel _modelDownloadEventChannel;
  Stream<ModelDownloadProgress>? _cachedDownloadStream;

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
    bool activate = true,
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
          if (!activate) 'activate': false,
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
}
