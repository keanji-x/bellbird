import 'dart:math' as math;

import 'package:qwen_voice/services/role_api.dart';

class FakeRoles extends RoleApi {
  String active = 'night0';
  bool importing = true;
  bool designSupported = true;
  bool released = false;
  VoiceRegion? enrolled;
  int counter = 0;
  int designCounter = 0;
  final List<(String prompt, String name)> designedCalls = [];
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
  Future<RoleCatalog> load() async => RoleCatalog.fromMap({
    'presets': items,
    'activePresetId': active,
    'canImport': importing,
  });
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
  Future<String?> design(String prompt, String name) async {
    designedCalls.add((prompt, name));
    if (!designSupported) return null;
    return 'custom_designed_${++designCounter}';
  }

  @override
  Future<void> release(ReferenceClip clip) async {
    released = true;
  }

  @override
  Future<void> stop() async {}
  @override
  Future<void> cancel() async {}
  @override
  Future<void> cleanup() async {}
}
