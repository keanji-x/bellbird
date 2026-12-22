import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:bellbird/features/voice_studio/role_api.dart';

class FakeRoles extends RoleApi {
  String active = 'night0';
  String baseSpeakerId = 'base_speaker';
  int loadCalls = 0;
  bool importing = true;
  bool designSupported = true;
  bool designShouldFail = false;
  bool released = false;
  VoiceRegion? enrolled;
  int counter = 0;
  int designCounter = 0;
  int recordStarts = 0;
  int recordCancels = 0;
  int openSettingsCalls = 0;
  final StreamController<VoiceRecordingEvent> _recordEvents =
      StreamController<VoiceRecordingEvent>.broadcast();
  final List<(String prompt, String name)> designedCalls = [];
  final List<(String voiceId, String suggestedName)> exportedAnchors = [];
  ({String voiceId, String displayName})? nextImportedAnchor;

  @override
  Future<({String voiceId, String displayName})?> importAnchorWav({
    String? name,
  }) async {
    return nextImportedAnchor ??
        (
          voiceId: 'custom_imported_1',
          displayName: (name != null && name.isNotEmpty) ? name : '导入音色',
        );
  }

  @override
  Future<bool> exportAnchorWav(
    String voiceId,
    String suggestedName, {
    bool includeTranscript = false,
  }) async {
    exportedAnchors.add((voiceId, suggestedName));
    return true;
  }

  void emitRecording({
    String state = 'recording',
    required int elapsedMs,
    int maxDurationMs = 10000,
    double rmsDb = -18.0,
    double peak = 0.5,
    bool limitReached = false,
  }) {
    _recordEvents.add(
      VoiceRecordingEvent(
        state: state,
        elapsedMs: elapsedMs,
        maxDurationMs: maxDurationMs,
        rmsDb: rmsDb,
        peak: peak,
        limitReached: limitReached,
      ),
    );
  }
  final items = [
    for (final entry in [
      ('natural', '标准自然', ''),
      ('brisk', '轻快流畅', '语速偏快，自然流畅'),
      ('fast_crisp', '紧凑利落', '语速很快，紧凑利落'),
      ('calm_low', '沉稳低声', '沉稳克制，语调低沉舒缓'),
      ('warm_gentle', '温暖舒缓', '温柔舒缓，娓娓道来'),
      ('clear', '初晴', '语气轻快'),
      ('night0', '夜航', '低沉温和，停顿从容，像深夜电台主播'),
    ])
      <String, dynamic>{
        'id': entry.$1,
        'displayName': entry.$2,
        'controlPrompt': entry.$3,
        'isCustom': ['clear', 'night0'].contains(entry.$1),
      },
  ];

  @override
  Future<RoleCatalog> load() async {
    loadCalls++;
    return RoleCatalog.fromMap({
      'presets': items,
      'activePresetId': active,
      'canImport': importing,
      'canDesignAnchor': designSupported,
      'baseSpeakerId': baseSpeakerId,
    });
  }
  @override
  Future<void> select(String id) async {
    active = id;
  }

  @override
  Future<void> save({
    String? id,
    required String name,
    required String prompt,
    required String source,
    required bool activate,
    bool designed = false,
  }) async {
    final saved = id ?? 'role${++counter}';
    items.removeWhere((item) => item['id'] == saved);
    items.add({
      'id': saved,
      'displayName': name,
      'controlPrompt': prompt,
      'sourceId': source,
      'sourceIsDesigned': designed,
      'isCustom': true,
    });
    if (activate) active = saved;
  }

  @override
  Future<void> delete(String id) async {
    items.removeWhere((item) => item['id'] == id);
    if (active == id) active = 'natural';
  }

  @override
  Future<ReferenceClip> pick() async => ReferenceClip(
    1,
    '湖边的傍晚.mp4',
    21000,
    List.generate(
      112,
      (i) => .1 + .85 * (math.sin(i * 1.47) * math.cos(i * .16)).abs(),
    ),
  );
  @override
  Future<bool> play(VoiceRegion region) async => true;
  @override
  Future<String> enroll(VoiceRegion region, String name) async {
    enrolled = region;
    return 'clone123';
  }

  @override
  Future<String> design(String prompt, String name) async {
    designedCalls.add((prompt, name));
    if (!designSupported) throw PlatformException(code: 'UNSUPPORTED');
    if (designShouldFail) throw PlatformException(code: 'DESIGN');
    return 'custom_designed_${++designCounter}';
  }

  @override
  Future<void> release(ReferenceClip clip) async {
    released = true;
  }

  @override
  Stream<VoiceRecordingEvent> get recordingEvents => _recordEvents.stream;

  @override
  Future<int> startRecording() async {
    recordStarts++;
    return 10000;
  }

  @override
  Future<ReferenceClip?> stopRecording({String? name}) async => ReferenceClip(
    99,
    name ?? '本地录音',
    5400,
    List.generate(
      112,
      (i) => .12 + .82 * (math.sin(i * 1.15) * math.cos(i * .23)).abs(),
    ),
    totalMs: 5400,
    isRecording: true,
  );

  @override
  Future<void> cancelRecording() async {
    recordCancels++;
  }

  @override
  Future<void> openAppSettings() async {
    openSettingsCalls++;
  }

  @override
  Future<void> stop() async {}
  @override
  Future<void> cancel() async {}
  @override
  Future<void> cleanup() async {}
}
