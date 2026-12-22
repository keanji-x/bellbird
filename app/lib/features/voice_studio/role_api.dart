import 'package:flutter/services.dart';

import '../../core/platform/voice_models.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/platform/bellbird_channels.dart';

class RoleCatalog {
  const RoleCatalog(
    this.voices,
    this.activeId,
    this.canImport, {
    required this.canDesignAnchor,
    this.baseSpeakerId = '',
  });
  final List<VoiceItem> voices;
  final String activeId;
  final bool canImport;
  final bool canDesignAnchor;
  final String baseSpeakerId;

  factory RoleCatalog.fromMap(Map<String, dynamic> data) {
    final all = (data['presets'] as List).cast<Map>().map((item) {
      final id = item['id'] as String;
      final name = item['displayName'] as String;
      return VoiceItem(
        voiceId: id,
        rawDisplayName: name,
        title: name,
        genre: '',
        languageTag: 'zh-CN',
        previewText: '',
        palette: MorandiPalette.forVoiceId(id),
        style: VoiceStyle(
          prompt: item['controlPrompt'] as String? ?? '',
          source: item['sourceId'] as String? ?? '',
          custom: item['isCustom'] == true,
          designed: item['sourceIsDesigned'] == true,
        ),
      );
    }).toList();
    final canImport = data['canImport'] == true;
    final canDesignAnchor = data.containsKey('canDesignAnchor')
        ? data['canDesignAnchor'] == true
        : canImport;
    return RoleCatalog(
      [
        ...all.where((v) => v.style!.custom).toList().reversed,
        ...all.where((v) => !v.style!.custom),
      ],
      data['activePresetId'] as String? ?? '',
      canImport,
      canDesignAnchor: canDesignAnchor,
      baseSpeakerId: data['baseSpeakerId'] as String? ?? '',
    );
  }

  String nextName({String Function(int index)? format}) {
    final make = format ?? (index) => '新角色 $index';
    var index = 1;
    while (voices.any((v) => v.title == make(index))) {
      index++;
    }
    return make(index);
  }
}

class ReferenceClip {
  ReferenceClip(
    this.id,
    this.name,
    this.durationMs,
    this.peaks, {
    this.offsetMs = 0,
    this.totalMs = 0,
    this.isRecording = false,
  });
  final int offsetMs, totalMs;
  final int id;
  final String name;
  final int durationMs;
  final List<double> peaks;
  final bool isRecording;
}

class VoiceRecordingEvent {
  const VoiceRecordingEvent({
    required this.state,
    required this.elapsedMs,
    this.maxDurationMs = 10000,
    this.rmsDb = -60.0,
    this.peak = 0.0,
    this.limitReached = false,
  });

  final String state;
  final int elapsedMs;
  final int maxDurationMs;
  final double rmsDb;
  final double peak;
  final bool limitReached;

  factory VoiceRecordingEvent.fromMap(Map<dynamic, dynamic> data) {
    return VoiceRecordingEvent(
      state: data['state'] as String? ?? 'recording',
      elapsedMs: (data['elapsedMs'] as num?)?.toInt() ?? 0,
      maxDurationMs: (data['maxDurationMs'] as num?)?.toInt() ?? 10000,
      rmsDb: (data['rmsDb'] as num?)?.toDouble() ?? -60.0,
      peak: (data['peak'] as num?)?.toDouble() ?? 0.0,
      limitReached: data['limitReached'] == true,
    );
  }
}

class VoiceRegion {
  const VoiceRegion(this.clip, this.startMs, this.endMs);
  final ReferenceClip clip;
  final int startMs;
  final int endMs;
  int get duration => endMs - startMs;
  Map<String, dynamic> get arguments => {
    'clip': clip.id,
    'startMs': startMs,
    'endMs': endMs,
  };
}

class RoleApi {
  static const _tts = MethodChannel(BellbirdChannels.tts);
  static const _media = MethodChannel(BellbirdChannels.roleMedia);
  static const _recordingEventsChannel = EventChannel(
    BellbirdChannels.voiceRecordingEvents,
  );
  Stream<VoiceRecordingEvent>? _cachedRecordingEvents;

  Stream<VoiceRecordingEvent> get recordingEvents => _cachedRecordingEvents ??=
      _recordingEventsChannel
          .receiveBroadcastStream()
          .where((event) => event is Map)
          .map((event) => VoiceRecordingEvent.fromMap(event as Map));

  Future<RoleCatalog?> load() async {
    try {
      final data = await _tts.invokeMapMethod<String, dynamic>(
        'listStylePresets',
      );
      if (data == null || data['supported'] != true) return null;
      final catalog = RoleCatalog.fromMap(data);
      return catalog.voices.isEmpty ? null : catalog;
    } on MissingPluginException {
      return null;
    }
  }

  Future<void> select(String id) =>
      _tts.invokeMethod<void>('setDefaultStylePresetId', {'presetId': id});
  Future<void> save({
    String? id,
    required String name,
    required String prompt,
    required String source,
    required bool activate,
    bool designed = false,
  }) => _tts.invokeMethod<void>('saveCustomStylePreset', {
    'id': id,
    'displayName': name,
    'controlPrompt': prompt,
    'sourceId': source,
    'sourceIsDesigned': designed,
    'setAsDefault': activate,
  });

  Future<void> delete(String id) async {
    if (await _tts.invokeMethod<bool>('deleteCustomStylePreset', {
          'presetId': id,
        }) !=
        true) {
      throw PlatformException(code: 'DELETE_FAILED');
    }
  }

  Future<ReferenceClip> seek(ReferenceClip clip, int offsetMs) async {
    final data = await _media.invokeMapMethod<String, dynamic>('seek', {
      'clip': clip.id,
      'offsetMs': offsetMs,
    });
    if (data == null) throw PlatformException(code: 'DECODE');
    return _clip(data);
  }

  Future<ReferenceClip?> pick() async {
    final data = await _media.invokeMapMethod<String, dynamic>('pick');
    if (data == null) return null;
    return _clip(data);
  }

  ReferenceClip _clip(Map<String, dynamic> data) {
    return ReferenceClip(
      data['clip'] as int,
      data['name'] as String,
      data['durationMs'] as int,
      (data['peaks'] as List).cast<double>(),
      offsetMs: data['offsetMs'] as int? ?? 0,
      totalMs: data['totalMs'] as int? ?? 0,
      isRecording: data['isRecording'] == true,
    );
  }

  Future<int> startRecording() async {
    final data = await _media.invokeMapMethod<String, dynamic>('recordStart');
    return (data?['maxDurationMs'] as num?)?.toInt() ?? 10000;
  }

  Future<ReferenceClip?> stopRecording({String? name}) async {
    final data = await _media.invokeMapMethod<String, dynamic>('recordStop', {
      if (name != null && name.trim().isNotEmpty) 'name': name.trim(),
    });
    if (data == null) return null;
    return _clip(data);
  }

  Future<void> cancelRecording() async {
    try {
      await _media.invokeMethod<void>('recordCancel');
    } on MissingPluginException {
      // No-op on unsupported hosts.
    }
  }

  Future<void> openAppSettings() async {
    try {
      await _media.invokeMethod<void>('openAppSettings');
    } on MissingPluginException {
      // No-op on unsupported hosts.
    }
  }

  Future<bool> play(VoiceRegion region) async =>
      await _media.invokeMethod<bool>('play', region.arguments) ?? false;
  Future<String> enroll(VoiceRegion region, String name) async {
    final id = await _media.invokeMethod<String>('enroll', {
      ...region.arguments,
      'name': name,
      'authorized': true,
    });
    if (id == null || id.isEmpty) throw PlatformException(code: 'ENROLL');
    return id;
  }

  Future<String> design(String prompt, String name) async {
    final id = await _media.invokeMethod<String>('design', {
      'prompt': prompt,
      'name': name,
    });
    if (id == null || id.isEmpty) throw PlatformException(code: 'DESIGN');
    return id;
  }

  Future<void> release(ReferenceClip clip) =>
      _media.invokeMethod<void>('release', {'clip': clip.id});
  Future<void> stop() => _media.invokeMethod<void>('stop');
  Future<void> cancel() => _media.invokeMethod<void>('cancel');

  Future<({String voiceId, String displayName})?> importAnchorWav({
    String? name,
  }) async {
    final data = await _media.invokeMapMethod<String, dynamic>('importAnchor', {
      if (name != null && name.trim().isNotEmpty) 'name': name.trim(),
    });
    if (data == null) return null;
    final id = data['voiceId'] as String?;
    final displayName = data['displayName'] as String? ?? '';
    if (id == null || id.isEmpty) throw PlatformException(code: 'IMPORT_ANCHOR');
    return (voiceId: id, displayName: displayName);
  }

  Future<bool> exportAnchorWav(
    String voiceId,
    String suggestedName, {
    bool includeTranscript = false,
  }) async {
    return await _media.invokeMethod<bool>('exportAnchor', {
          'voiceId': voiceId,
          'suggestedName': suggestedName,
          'includeTranscript': includeTranscript,
        }) ??
        false;
  }
  Future<void> cleanup() async {
    try {
      await _media.invokeMethod<void>('cleanup');
    } on PlatformException {
      // Do not hide saved roles if cleanup failed. Retry on the next editor close.
    } on MissingPluginException {
      // Builds with style support only have no audio drafts.
    }
  }
}
