import '../platform/voice_models.dart';

/// Primary media modality of the active on-device model.
enum ModelModality {
  tts,
  music;

  static ModelModality fromRaw(String? raw) {
    final normalized = raw?.trim().toLowerCase();
    return switch (normalized) {
      'music' => ModelModality.music,
      _ => ModelModality.tts,
    };
  }
}

/// Supported self-check / benchmark mode for the active model.
enum BenchmarkKind { none, ttsRtf, musicRtf }

/// Immutable UI capability contract resolved from the active engine status and
/// loaded voice count.
///
/// Widgets must gate slots, actions, and prompts exclusively through this
/// contract instead of branching on model names or IDs.
class ModelCapabilities {
  const ModelCapabilities({
    this.modality = ModelModality.tts,
    this.supportsVoiceSwitching = false,
    this.supportsVoiceCloning = false,
    this.supportsStyleControl = false,
    this.roleCatalogAvailable = false,
    this.systemTtsEligible = true,
    this.benchmarkKind = BenchmarkKind.ttsRtf,
  });

  final ModelModality modality;
  final bool supportsVoiceSwitching;
  final bool supportsVoiceCloning;
  final bool supportsStyleControl;
  final bool roleCatalogAvailable;
  final bool systemTtsEligible;
  final BenchmarkKind benchmarkKind;

  bool get canCreateRole =>
      roleCatalogAvailable && (supportsVoiceCloning || supportsStyleControl);
  bool get hasVoiceListAction => supportsVoiceSwitching || canCreateRole;

  factory ModelCapabilities.resolve({
    required EngineStatus status,
    required int voiceCount,
    bool? roleCatalogAvailable,
  }) {
    final modality = ModelModality.fromRaw(status.modality);
    final isMusic = modality == ModelModality.music;
    final supportsVoiceSwitching = !isMusic && voiceCount > 1;
    final supportsVoiceCloning = !isMusic && status.supportsVoiceCloning;
    final supportsStyleControl = !isMusic && status.supportsStyleControl;
    final resolvedCatalogAvailable =
        !isMusic && (roleCatalogAvailable ?? status.supportsStyleControl);
    final systemTtsEligible = modality == ModelModality.tts;
    final benchmarkKind = !status.ready
        ? BenchmarkKind.none
        : isMusic
        ? BenchmarkKind.musicRtf
        : BenchmarkKind.ttsRtf;
    return ModelCapabilities(
      modality: modality,
      supportsVoiceSwitching: supportsVoiceSwitching,
      supportsVoiceCloning: supportsVoiceCloning,
      supportsStyleControl: supportsStyleControl,
      roleCatalogAvailable: resolvedCatalogAvailable,
      systemTtsEligible: systemTtsEligible,
      benchmarkKind: benchmarkKind,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelCapabilities &&
          other.modality == modality &&
          other.supportsVoiceSwitching == supportsVoiceSwitching &&
          other.supportsVoiceCloning == supportsVoiceCloning &&
          other.supportsStyleControl == supportsStyleControl &&
          other.roleCatalogAvailable == roleCatalogAvailable &&
          other.systemTtsEligible == systemTtsEligible &&
          other.benchmarkKind == benchmarkKind;

  @override
  int get hashCode => Object.hash(
    modality,
    supportsVoiceSwitching,
    supportsVoiceCloning,
    supportsStyleControl,
    roleCatalogAvailable,
    systemTtsEligible,
    benchmarkKind,
  );
}
