class ProsodyModelItem {
  const ProsodyModelItem({
    required this.path,
    required this.modelId,
    required this.displayName,
    required this.backbone,
    required this.quant,
    required this.fileSizeBytes,
    required this.labelCount,
    required this.removable,
  });

  final String path;
  final String modelId;
  final String displayName;
  final String backbone;
  final String quant;
  final int fileSizeBytes;
  final int labelCount;
  final bool removable;

  String get sizeLabel {
    final mb = fileSizeBytes / (1024 * 1024);
    return mb >= 100 ? '${mb.toStringAsFixed(0)} MB' : '${mb.toStringAsFixed(1)} MB';
  }

  factory ProsodyModelItem.fromMap(Map<dynamic, dynamic> raw) {
    return ProsodyModelItem(
      path: (raw['path'] as String?) ?? '',
      modelId: (raw['modelId'] as String?) ?? '',
      displayName: (raw['displayName'] as String?) ?? '未知模型',
      backbone: (raw['backbone'] as String?) ?? 'qwen3',
      quant: (raw['quant'] as String?) ?? 'q8_0_g32',
      fileSizeBytes: (raw['fileSizeBytes'] as num?)?.toInt() ?? 0,
      labelCount: (raw['labelCount'] as num?)?.toInt() ?? 6,
      removable: raw['removable'] != false,
    );
  }
}

class ProsodyStatus {
  const ProsodyStatus({
    this.mode = 0,
    this.intensity = 1,
    this.selectedModelPath,
    this.state = 'off',
    this.activePath,
    this.lastError,
    this.models = const [],
  });

  /// 0 = Off, 1 = RulesOnly, 2 = AutoModel
  final int mode;

  /// 0 = Subtle, 1 = Standard, 2 = Dramatic
  final int intensity;
  final String? selectedModelPath;
  final String state;
  final String? activePath;
  final String? lastError;
  final List<ProsodyModelItem> models;

  bool get isEnabled => mode != 0;

  factory ProsodyStatus.fromMap(Map<dynamic, dynamic> raw) {
    final rawModels = raw['models'];
    final list = <ProsodyModelItem>[];
    if (rawModels is List) {
      for (final item in rawModels) {
        if (item is Map) {
          list.add(ProsodyModelItem.fromMap(item));
        }
      }
    }
    return ProsodyStatus(
      mode: (raw['mode'] as num?)?.toInt() ?? 0,
      intensity: (raw['intensity'] as num?)?.toInt() ?? 1,
      selectedModelPath: raw['selectedModelPath'] as String?,
      state: (raw['state'] as String?) ?? 'off',
      activePath: raw['activePath'] as String?,
      lastError: raw['lastError'] as String?,
      models: list,
    );
  }
}

class ProsodyActionResult {
  const ProsodyActionResult({
    required this.ok,
    this.cancelled = false,
    this.error,
    this.status,
  });

  final bool ok;
  final bool cancelled;
  final String? error;
  final ProsodyStatus? status;

  factory ProsodyActionResult.fromMap(Map<dynamic, dynamic> raw) {
    final st = raw['status'];
    return ProsodyActionResult(
      ok: raw['ok'] == true,
      cancelled: raw['cancelled'] == true,
      error: raw['error'] as String?,
      status: st is Map ? ProsodyStatus.fromMap(st) : null,
    );
  }
}
