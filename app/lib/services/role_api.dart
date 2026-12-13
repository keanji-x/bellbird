import 'package:flutter/services.dart';

import '../models/voice_models.dart';
import '../theme/morandi_palettes.dart';

class RoleCatalog {
  const RoleCatalog(this.voices, this.activeId, this.canImport);
  final List<VoiceItem> voices;
  final String activeId;
  final bool canImport;

  factory RoleCatalog.fromMap(Map<String, dynamic> data) {
    final all = (data['presets'] as List).cast<Map>().map((item) {
      final id = item['id'] as String;
      final name = item['displayName'] as String;
      final palette = switch (id) {
        'natural' => MorandiPalette.slateMist,
        'brisk' => MorandiPalette.sageAsh,
        'fast_crisp' => MorandiPalette.oatKhaki,
        'calm_low' => MorandiPalette.lilacSmoke,
        'warm_gentle' => MorandiPalette.dustyRose,
        _ => MorandiPalette.forVoiceId(id),
      };
      return VoiceItem(
        voiceId: id,
        rawDisplayName: name,
        title: name,
        genre: '',
        languageTag: 'zh-CN',
        previewText: '',
        palette: palette,
        style: VoiceStyle(
          prompt: item['controlPrompt'] as String? ?? '',
          source: item['sourceId'] as String? ?? '',
          custom: item['isCustom'] == true,
          designed: item['sourceIsDesigned'] == true,
        ),
      );
    }).toList();
    return RoleCatalog(
      [
        ...all.where((v) => v.style!.custom).toList().reversed,
        ...all.where((v) => !v.style!.custom),
      ],
      data['activePresetId'] as String? ?? 'natural',
      data['canImport'] == true,
    );
  }

  String nextName() {
    var index = 1;
    while (voices.any((v) => v.title == '新角色 $index')) {
      index++;
    }
    return '新角色 $index';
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
  });
  final int offsetMs, totalMs;
  final int id;
  final String name;
  final int durationMs;
  final List<double> peaks;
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
  static const _tts = MethodChannel('io.bellbird.tts/tts');
  static const _media = MethodChannel('io.bellbird.tts/role_media');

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
    );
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

  Future<String?> design(String prompt, String name) async {
    try {
      final id = await _media.invokeMethod<String>('design', {
        'prompt': prompt,
        'name': name,
      });
      return id != null && id.isNotEmpty ? id : null;
    } on MissingPluginException {
      return null;
    } on PlatformException catch (e) {
      if (e.code == 'UNSUPPORTED') return null;
      rethrow;
    }
  }

  Future<void> release(ReferenceClip clip) =>
      _media.invokeMethod<void>('release', {'clip': clip.id});
  Future<void> stop() => _media.invokeMethod<void>('stop');
  Future<void> cancel() => _media.invokeMethod<void>('cancel');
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
