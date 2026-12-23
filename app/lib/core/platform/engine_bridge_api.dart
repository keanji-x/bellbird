import 'dart:async';
import 'dart:ui' show PlatformDispatcher;

import 'package:flutter/services.dart';

import '../../features/tts_reading/reading_setup.dart';
import '../capabilities/model_capabilities.dart';
import '../l10n/app_strings.dart';
import 'bellbird_channels.dart';
import 'voice_models.dart';

/// Parses an optional modality wire string strictly (`'tts'` / `'music'`).
/// Returns `null` for missing or unknown values so cold-start UI can render
/// a neutral icon instead of assuming TTS.
ModelModality? parseOptionalModality(Object? raw) {
  final normalized = (raw as String?)?.trim().toLowerCase();
  return switch (normalized) {
    'tts' => ModelModality.tts,
    'music' => ModelModality.music,
    _ => null,
  };
}

/// Fast, model-agnostic local startup snapshot read without blocking on native
/// engine initialization (`initLock`). Never caches hardware acceleration (`htpActive`).
class StartupSnapshot {
  const StartupSnapshot({
    this.appLanguage = 'system',
    this.readingSetup = const ReadingSetup(),
    this.paletteKey,
    this.title,
    this.lastModality,
    this.modelLabel,
  });

  final String appLanguage;
  final ReadingSetup readingSetup;
  final String? paletteKey;
  final String? title;
  final ModelModality? lastModality;
  final String? modelLabel;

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
    final rawModelLabel = (map['modelLabel'] as String?)?.trim();
    return StartupSnapshot(
      appLanguage: (map['appLanguage'] as String?) ?? 'system',
      readingSetup: setup,
      paletteKey: (rawKey != null && rawKey.isNotEmpty) ? rawKey : null,
      title: (rawTitle != null && rawTitle.isNotEmpty) ? rawTitle : null,
      lastModality: parseOptionalModality(map['modality']),
      modelLabel: (rawModelLabel != null && rawModelLabel.isNotEmpty)
          ? rawModelLabel
          : null,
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
  failed,
  deferred,
  traceUpdated;

  static EngineInitStage fromWire(String? raw) => switch (raw?.trim()) {
    'discovering' => EngineInitStage.discovering,
    'verifying' => EngineInitStage.verifying,
    'loading_engine' => EngineInitStage.loadingEngine,
    'compiling_npu' => EngineInitStage.compilingNpu,
    'ready' => EngineInitStage.ready,
    'missing' => EngineInitStage.missing,
    'failed' => EngineInitStage.failed,
    'deferred' => EngineInitStage.deferred,
    'trace_updated' => EngineInitStage.traceUpdated,
    _ => EngineInitStage.discovering,
  };
}

/// Snapshot emitted on [BellbirdChannels.engineInitEvents] during cold start.
class EngineInitProgress {
  const EngineInitProgress({
    required this.stage,
    this.modelName = '',
    this.modality,
    this.modalityUnknown = false,
  });

  final EngineInitStage stage;
  final String modelName;
  final ModelModality? modality;
  final bool modalityUnknown;

  factory EngineInitProgress.fromMap(Map<dynamic, dynamic> map) {
    final rawModality = (map['modality'] as String?)?.trim().toLowerCase();
    return EngineInitProgress(
      stage: EngineInitStage.fromWire(map['stage'] as String?),
      modelName: (map['modelName'] as String?)?.trim() ?? '',
      modality: parseOptionalModality(rawModality),
      modalityUnknown: rawModality == 'unknown',
    );
  }
}

/// Engine lifecycle, startup hints, locale, and system TTS settings bridge.
abstract class EngineBridgeApi {
  Future<StartupSnapshot> getStartupSnapshot();
  Future<void> saveUiAppearance({
    required String paletteKey,
    String? title,
    String? modality,
    String? modelLabel,
  });
  Future<EngineStatus> getEngineStatus();
  Future<EngineStatus> retryAfterCrashLoop();
  Stream<EngineInitProgress> get engineInitEvents;
  Future<bool> openExternalUrl(String url);
  Future<ReadingSetup> readingSetup();
  Future<String> getAppLanguage();
  Future<void> setAppLanguage(String language);
  Future<SettingsDestination> openTtsSettings({bool general = false});
  Future<bool> openHyperOsBatterySettings();
  Future<bool> openHyperOsAutoStartSettings();
}

/// Android [MethodChannel]/[EventChannel] implementation of [EngineBridgeApi].
class AndroidEngineBridge implements EngineBridgeApi {
  AndroidEngineBridge({
    this._channel = const MethodChannel(BellbirdChannels.tts),
    this._engineInitEventChannel = const EventChannel(
      BellbirdChannels.engineInitEvents,
    ),
    this._onLanguageChanged,
    AppStrings Function()? strings,
  }) : _stringsOverride = strings;

  final MethodChannel _channel;
  final EventChannel _engineInitEventChannel;
  final void Function(AppLanguage language)? _onLanguageChanged;
  final AppStrings Function()? _stringsOverride;

  Stream<EngineInitProgress>? _cachedEngineInitStream;
  AppLanguage _cachedLanguage = AppLanguage.system;

  AppStrings get _strings =>
      _stringsOverride?.call() ??
      AppStrings.fromPreference(
        _cachedLanguage,
        systemLocale: PlatformDispatcher.instance.locale,
      );

  void _updateLanguage(AppLanguage language) {
    _cachedLanguage = language;
    _onLanguageChanged?.call(language);
  }

  @override
  Future<StartupSnapshot> getStartupSnapshot() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'getStartupSnapshot',
      );
      if (raw == null) return const StartupSnapshot();
      final snapshot = StartupSnapshot.fromMap(raw);
      _updateLanguage(AppLanguage.fromStorageKey(snapshot.appLanguage));
      return snapshot;
    } on Exception {
      return const StartupSnapshot();
    }
  }

  @override
  Future<void> saveUiAppearance({
    required String paletteKey,
    String? title,
    String? modality,
    String? modelLabel,
  }) async {
    try {
      await _channel.invokeMethod<void>('saveUiAppearance', {
        'paletteKey': paletteKey,
        'title': ?title,
        'modality': ?modality,
        'modelLabel': ?modelLabel,
      });
    } on Exception {
      // Best-effort UI hint persistence.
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
  Future<EngineStatus> retryAfterCrashLoop() async {
    try {
      final raw = await _channel.invokeMethod<Map<dynamic, dynamic>>(
        'retryAfterCrashLoop',
      );
      if (raw == null) return const EngineStatus(ready: false);
      return EngineStatus.fromMap(raw);
    } catch (e) {
      return EngineStatus(
        ready: false,
        error: _strings.engineStatusCheckFailed(e),
      );
    }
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
  Future<String> getAppLanguage() async {
    try {
      final raw =
          (await _channel.invokeMethod<String>('getAppLanguage')) ?? 'system';
      final parsed = AppLanguage.fromStorageKey(raw);
      _updateLanguage(parsed);
      return parsed.storageKey;
    } on Exception {
      return 'system';
    }
  }

  @override
  Future<void> setAppLanguage(String language) async {
    final parsed = AppLanguage.fromStorageKey(language);
    _updateLanguage(parsed);
    try {
      await _channel.invokeMethod<void>('setAppLanguage', {
        'language': parsed.storageKey,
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
}
