import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:qwen_voice/screens/braun_voice_home.dart';
import 'package:qwen_voice/services/role_api.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

class _FailedCatalog extends FakeRoles {
  @override
  Future<RoleCatalog> load() async =>
      throw PlatformException(code: 'UNAVAILABLE');
}

class _FailedPick extends FakeRoles {
  @override
  Future<ReferenceClip> pick() async => throw PlatformException(code: 'DECODE');
}

class _LongVideo extends FakeRoles {
  @override
  Future<ReferenceClip> pick() async => ReferenceClip(
    1,
    'movie.mp4',
    30000,
    List.filled(112, .6),
    totalMs: 62000,
  );
  @override
  Future<ReferenceClip> seek(ReferenceClip clip, int offsetMs) async =>
      ReferenceClip(
        2,
        'movie.mp4',
        30000,
        clip.peaks,
        offsetMs: offsetMs,
        totalMs: 62000,
      );
}

Future<void> tap(WidgetTester tester, String key) async {
  final finder = find.byKey(Key(key));
  await tester.ensureVisible(finder);
  await tester.tap(finder);
  await tester.pumpAndSettle();
}

Future<FakeVoicePlatformBridge> open(
  WidgetTester tester,
  FakeRoles roles, {
  bool narrow = false,
}) async {
  tester.view.physicalSize = narrow
      ? const Size(640, 1280)
      : const Size(784, 1744);
  tester.view.devicePixelRatio = 2;
  addTearDown(tester.view.reset);
  final bridge = FakeVoicePlatformBridge(systemDefaultTts: true);
  await tester.pumpWidget(
    MaterialApp(
      theme: ThemeData.dark(),
      builder: (context, child) => MediaQuery(
        data: MediaQuery.of(context)
            .copyWith(textScaler: TextScaler.linear(narrow ? 1.35 : 1)),
        child: child!,
      ),
      home: BraunVoiceHome(bridge: bridge, roleApi: roles),
    ),
  );
  await tester.pumpAndSettle();
  await tap(tester, 'voice_title_picker_trigger');
  return bridge;
}

class _FailOnce extends FakeRoles {
  bool fail = true;
  @override
  Future<void> save({
    String? id,
    required String name,
    required String prompt,
    required String source,
    required bool activate,
    bool designed = false,
  }) async {
    if (fail) {
      fail = false;
      throw PlatformException(code: 'FAILED');
    }
    return super.save(
      id: id,
      name: name,
      prompt: prompt,
      source: source,
      activate: activate,
      designed: designed,
    );
  }
}

class _SlowImport extends FakeRoles {
  final finish = Completer<String>();
  @override
  Future<String> enroll(VoiceRegion region, String name) => finish.future;
}

class _Replacing extends FakeRoles {
  int picks = 0;
  final releasedIds = <int>[];
  @override
  Future<ReferenceClip> pick() async {
    picks++;
    return ReferenceClip(picks, '$picks.mp4', 12000, List.filled(112, .7));
  }

  @override
  Future<void> release(ReferenceClip clip) async {
    releasedIds.add(clip.id);
  }
}

void main() {
  testWidgets('Role failure keeps edit and settings without a speed fallback', (
    tester,
  ) async {
    final bridge = FakeVoicePlatformBridge(speechRate: 1.5);
    await tester.pumpWidget(
      MaterialApp(
        home: BraunVoiceHome(bridge: bridge, roleApi: _FailedCatalog()),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('speed_cycle_btn')), findsNothing);
    expect(find.byKey(const Key('system_settings_btn')), findsOneWidget);
    expect(find.byKey(const Key('excerpt_editor_trigger')), findsOneWidget);
    await tester.tap(find.byKey(const Key('play_pause_btn')));
    await tester.pump();
    expect(bridge.lastPreviewRate, 1.0);
    expect(bridge.speechRate, 1.5);
  });

  testWidgets('Replacing a file keeps the prior selection until confirmation', (
    tester,
  ) async {
    final roles = _Replacing();
    await open(tester, roles);
    await tap(tester, 'create_role');
    await tap(tester, 'role_import');
    await tap(tester, 'voice_consent');
    await tap(tester, 'use_clip');
    await tap(tester, 'role_attachment');
    expect(find.text('重新截取'), findsOneWidget);
    await tester.tap(find.text('更换文件'));
    await tester.pumpAndSettle();
    expect(find.text('2.mp4'), findsOneWidget);
    expect(
      tester.widget<FilledButton>(find.byKey(const Key('use_clip'))).onPressed,
      isNull,
    );
    await tester.binding.handlePopRoute();
    await tester.pumpAndSettle();
    expect(find.text('1.mp4'), findsOneWidget);
    expect(roles.releasedIds, [2]);
    await tap(tester, 'role_attachment');
    await tester.tap(find.text('更换文件'));
    await tester.pumpAndSettle();
    await tap(tester, 'voice_consent');
    await tap(tester, 'use_clip');
    expect(find.text('3.mp4'), findsOneWidget);
    expect(roles.releasedIds, [2, 1]);
  });

  testWidgets(
    'A full role catalog scrolls below the pinned action on narrow phones',
    (tester) async {
      final roles = FakeRoles();
      for (int i = 0; i < 22; i++) {
        roles.items.add({
          'id': 'test$i',
          'displayName': '角色$i',
          'controlPrompt': '轻快',
          'isCustom': true,
        });
      }
      await open(tester, roles, narrow: true);
      final create = find.byKey(const Key('create_role'));
      final before = tester.getCenter(create);
      expect(before.dy, greaterThan(60));
      await tester.ensureVisible(find.text('温暖舒缓'));
      await tester.pumpAndSettle();
      expect(tester.getCenter(create), before);
      expect(find.text('温暖舒缓').hitTestable(), findsOneWidget);
      expect(create.hitTestable(), findsOneWidget);
    },
  );

  testWidgets('Failed save keeps input and retry does not duplicate the role', (
    tester,
  ) async {
    final roles = _FailOnce();
    await open(tester, roles);
    await tap(tester, 'create_role');
    await tester.enterText(find.byKey(const Key('role_prompt')), '带一点笑意');
    await tester.pump();
    await tap(tester, 'role_save');
    expect(find.textContaining('没有保存成功'), findsOneWidget);
    expect(find.text('带一点笑意'), findsOneWidget);
    expect(roles.active, 'night0');
    await tap(tester, 'role_save');
    expect(roles.active, 'role1');
    expect(roles.counter, 1);
    expect(roles.designedCalls.length, 1);
    expect(roles.items.last['sourceId'], 'custom_designed_1');
    expect(roles.items.last['sourceIsDesigned'], isTrue);
  });

  testWidgets('A late enrollment cannot close the editor after cancel', (
    tester,
  ) async {
    final roles = _SlowImport();
    await open(tester, roles);
    await tap(tester, 'create_role');
    await tap(tester, 'role_import');
    await tap(tester, 'voice_consent');
    await tester.tap(find.byKey(const Key('use_clip')));
    await tester.pump();
    await tester.tap(find.text('取消处理'));
    roles.finish.complete('late');
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('role_name')), findsOneWidget);
    expect(roles.active, 'night0');
    expect(roles.released, isTrue);
  });

  testWidgets(
    'Style-only model hides media, saves a named role and previews at native pace',
    (tester) async {
      final roles = FakeRoles()..importing = false;
      final bridge = await open(tester, roles, narrow: true);
      await tap(tester, 'create_role');
      expect(find.byKey(const Key('role_import')), findsNothing);
      await tester.enterText(
        find.byKey(const Key('role_prompt')),
        '语气温柔，速度慢一些',
      );
      await tester.pumpAndSettle();
      final wave = find.byKey(const Key('role_wave'));
      await tester.ensureVisible(wave);
      await tester.tapAt(tester.getCenter(wave) - const Offset(90, 0));
      await tester.pumpAndSettle();
      expect(bridge.lastPreviewVoiceId, 'voxcpm_default');
      expect(bridge.lastPrompt, '语气温柔，速度慢一些');
      expect(bridge.lastPreviewRate, 1.0);
      expect(roles.active, 'night0');
      await tester.tapAt(tester.getCenter(wave) + const Offset(90, 0));
      await tester.pumpAndSettle();
      expect(bridge.stopCount, 1);
      await tap(tester, 'role_save');
      expect(find.text('新角色 1'), findsOneWidget);
      expect(roles.active, 'role1');
    },
  );

  testWidgets(
    'Editing, copying, and deleting one role preserves the shared source',
    (tester) async {
      final roles = FakeRoles();
      roles.items.last['sourceId'] = 'shared';
      await open(tester, roles);
      await tap(tester, 'manage_night0');
      await tester.tap(find.text('复制为新角色'));
      await tester.pumpAndSettle();
      await tap(tester, 'role_save');
      expect(roles.items.last['sourceId'], 'shared');
      await tap(tester, 'voice_list_btn');
      await tap(tester, 'manage_night0');
      await tester.tap(find.text('编辑角色'));
      await tester.pumpAndSettle();
      await tester.enterText(find.byKey(const Key('role_name')), '晚安');
      await tester.pumpAndSettle();
      await tap(tester, 'role_save');
      expect(roles.active, 'role1');
      await tap(tester, 'voice_list_btn');
      await tap(tester, 'manage_night0');
      await tester.tap(find.text('删除角色'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('删除'));
      await tester.pumpAndSettle();
      expect(roles.active, 'role1');
      expect(roles.items.last['sourceId'], 'shared');
    },
  );

  testWidgets(
    'Import failure retains text and discard leaves active role alone',
    (tester) async {
      final roles = _FailedPick();
      await open(tester, roles);
      await tap(tester, 'create_role');
      await tester.enterText(find.byKey(const Key('role_prompt')), '舒缓');
      await tap(tester, 'role_import');
      expect(find.textContaining('无法读取声音'), findsOneWidget);
      expect(find.text('舒缓'), findsOneWidget);
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      await tester.tap(find.text('放弃'));
      await tester.pumpAndSettle();
      expect(roles.active, 'night0');
      expect(find.text('夜航'), findsOneWidget);
    },
  );

  testWidgets(
    'Seeking a long video requires fresh consent; a source alone is valid',
    (tester) async {
      final roles = _LongVideo();
      await open(tester, roles);
      await tap(tester, 'create_role');
      await tap(tester, 'role_import');
      await tap(tester, 'voice_consent');
      await tester.tap(find.byTooltip('下一段'));
      await tester.pumpAndSettle();
      expect(find.text('00:25.0'), findsOneWidget);
      expect(
        tester
            .widget<FilledButton>(find.byKey(const Key('use_clip')))
            .onPressed,
        isNull,
      );
      await tap(tester, 'voice_consent');
      await tap(tester, 'use_clip');
      expect(roles.enrolled?.clip.offsetMs, 25000);
      await tap(tester, 'role_save');
      expect(roles.items.last['controlPrompt'], '');
      expect(roles.items.last['sourceId'], 'clone123');
      expect(roles.released, isTrue);
    },
  );

  testWidgets('Invalid control text and duplicate names cannot be saved', (
    tester,
  ) async {
    await open(tester, FakeRoles());
    await tap(tester, 'create_role');
    final save = find.byKey(const Key('role_save'));
    for (final prompt in ['()<>', '字' * 33]) {
      await tester.enterText(find.byKey(const Key('role_prompt')), prompt);
      await tester.pump();
      expect(tester.widget<TextButton>(save).onPressed, isNull);
    }
    await tester.enterText(find.byKey(const Key('role_prompt')), '沉稳');
    await tester.enterText(find.byKey(const Key('role_name')), '初晴');
    await tester.pumpAndSettle();
    expect(find.text('这个名称已被使用'), findsOneWidget);
    expect(tester.widget<TextButton>(save).onPressed, isNull);
  });

  testWidgets(
    'Empty prompt shows Voice Design guide, chip fills and hides guide, and narrow layout has no overflow',
    (tester) async {
      final roles = FakeRoles();
      await open(tester, roles, narrow: true);
      await tap(tester, 'create_role');

      // Blank-state Voice Design guide is visible with formula, examples, and boundary note.
      expect(find.byKey(const Key('role_prompt_guide')), findsOneWidget);
      expect(find.textContaining('性别年龄 · 音色质感'), findsOneWidget);
      expect(find.textContaining('不会改写正文或自动加口癖'), findsOneWidget);

      const chipText = '年轻甜美少女，嗓音清脆软萌，轻快俏皮';
      final chip = find.text(chipText);
      expect(chip, findsOneWidget);
      await tester.ensureVisible(chip);
      await tester.tap(chip);
      await tester.pumpAndSettle();

      // Tapping an example fills `role_prompt` and hides the blank-state guide.
      final field = tester.widget<TextField>(
        find.byKey(const Key('role_prompt')),
      );
      expect(field.controller?.text, chipText);
      expect(find.byKey(const Key('role_prompt_guide')), findsNothing);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'Attaching a reference clip switches blank-state guide to cloned-voice style guidance',
    (tester) async {
      final roles = FakeRoles();
      await open(tester, roles, narrow: true);
      await tap(tester, 'create_role');
      expect(find.textContaining('性别年龄 · 音色质感'), findsOneWidget);

      await tap(tester, 'role_import');
      await tap(tester, 'voice_consent');
      await tap(tester, 'use_clip');

      expect(find.byKey(const Key('role_prompt_guide')), findsOneWidget);
      expect(find.textContaining('已锁定原声线'), findsOneWidget);
      expect(find.textContaining('避免与原声冲突'), findsOneWidget);

      const cloneChip = '语速很快，紧凑利落';
      final chip = find.text(cloneChip);
      expect(chip, findsOneWidget);
      await tester.ensureVisible(chip);
      await tester.tap(chip);
      await tester.pumpAndSettle();

      final field = tester.widget<TextField>(
        find.byKey(const Key('role_prompt')),
      );
      expect(field.controller?.text, cloneChip);
      expect(find.byKey(const Key('role_prompt_guide')), findsNothing);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'New text Voice Design role calls design() and saves with returned source and designed=true',
    (tester) async {
      final roles = FakeRoles();
      final bridge = await open(tester, roles);
      await tap(tester, 'create_role');
      await tester.enterText(find.byKey(const Key('role_name')), '清甜旁白');
      await tester.enterText(
        find.byKey(const Key('role_prompt')),
        '年轻甜美少女，嗓音清脆软萌',
      );
      await tester.pumpAndSettle();

      // Preview runs on baseSpeaker so engine populates shared.prompts[style_key] for WYSIWYG freeze.
      final wave = find.byKey(const Key('role_wave'));
      await tester.ensureVisible(wave);
      await tester.tap(wave);
      await tester.pumpAndSettle();
      expect(bridge.lastPreviewVoiceId, 'voxcpm_default');
      expect(bridge.lastPrompt, '年轻甜美少女，嗓音清脆软萌');

      await tap(tester, 'role_save');
      expect(roles.designedCalls, [('年轻甜美少女，嗓音清脆软萌', '清甜旁白')]);
      expect(roles.items.last['displayName'], '清甜旁白');
      expect(roles.items.last['sourceId'], 'custom_designed_1');
      expect(roles.items.last['sourceIsDesigned'], isTrue);
      expect(roles.active, 'role1');
    },
  );

  testWidgets(
    'Rename-only edit of a designed role previews locked source and reuses it without calling design()',
    (tester) async {
      final roles = FakeRoles();
      roles.items.last['sourceId'] = 'custom_anchor_42';
      roles.items.last['sourceIsDesigned'] = true;
      final bridge = await open(tester, roles);

      await tap(tester, 'manage_night0');
      expect(find.text('已锁定专属音色'), findsOneWidget);
      await tester.tap(find.text('编辑角色'));
      await tester.pumpAndSettle();

      // Designed role keeps the clean text-design UX and still offers video/audio import.
      expect(find.byKey(const Key('role_import')), findsOneWidget);
      expect(find.byKey(const Key('role_attachment')), findsNothing);

      // Preview before changing prompt uses the exact locked designed anchor.
      final wave = find.byKey(const Key('role_wave'));
      await tester.ensureVisible(wave);
      await tester.tap(wave);
      await tester.pumpAndSettle();
      expect(bridge.lastPreviewVoiceId, 'custom_anchor_42');

      // Rename only -> must reuse existing source without calling design().
      await tester.enterText(find.byKey(const Key('role_name')), '深夜电台');
      await tester.pumpAndSettle();
      await tap(tester, 'role_save');

      expect(roles.designedCalls, isEmpty);
      final updated = roles.items.firstWhere((item) => item['id'] == 'night0');
      expect(updated['displayName'], '深夜电台');
      expect(updated['sourceId'], 'custom_anchor_42');
      expect(updated['sourceIsDesigned'], isTrue);
    },
  );

  testWidgets(
    'Editing description of a designed role previews on baseSpeaker and freezes a fresh anchor on save',
    (tester) async {
      final roles = FakeRoles();
      roles.items.last['sourceId'] = 'custom_anchor_old';
      roles.items.last['sourceIsDesigned'] = true;
      final bridge = await open(tester, roles);

      await tap(tester, 'manage_night0');
      await tester.tap(find.text('编辑角色'));
      await tester.pumpAndSettle();

      await tester.enterText(
        find.byKey(const Key('role_prompt')),
        '沉稳中年男声，低沉磁性',
      );
      await tester.pumpAndSettle();

      final wave = find.byKey(const Key('role_wave'));
      await tester.ensureVisible(wave);
      await tester.tap(wave);
      await tester.pumpAndSettle();
      expect(bridge.lastPreviewVoiceId, 'voxcpm_default');
      expect(bridge.lastPrompt, '沉稳中年男声，低沉磁性');

      await tap(tester, 'role_save');
      expect(roles.designedCalls, [('沉稳中年男声，低沉磁性', '夜航')]);
      final updated = roles.items.firstWhere((item) => item['id'] == 'night0');
      expect(updated['sourceId'], 'custom_designed_1');
      expect(updated['sourceIsDesigned'], isTrue);
    },
  );

  testWidgets(
    'Importing a video/audio clip onto a designed role switches to designed=false with enrolled clip',
    (tester) async {
      final roles = FakeRoles();
      roles.items.last['sourceId'] = 'custom_anchor_old';
      roles.items.last['sourceIsDesigned'] = true;
      await open(tester, roles);

      await tap(tester, 'manage_night0');
      await tester.tap(find.text('编辑角色'));
      await tester.pumpAndSettle();

      await tap(tester, 'role_import');
      await tap(tester, 'voice_consent');
      await tap(tester, 'use_clip');

      expect(find.byKey(const Key('role_attachment')), findsOneWidget);
      await tap(tester, 'role_save');

      expect(roles.designedCalls, isEmpty);
      final updated = roles.items.firstWhere((item) => item['id'] == 'night0');
      expect(updated['sourceId'], 'clone123');
      expect(updated['sourceIsDesigned'], isFalse);
    },
  );

  testWidgets(
    'Style-only backend returning null from design() saves cleanly with empty source and designed=false',
    (tester) async {
      final roles = FakeRoles()
        ..importing = false
        ..designSupported = false;
      await open(tester, roles);

      await tap(tester, 'create_role');
      await tester.enterText(find.byKey(const Key('role_name')), '轻柔叙事');
      await tester.enterText(
        find.byKey(const Key('role_prompt')),
        '温柔舒缓，娓娓道来',
      );
      await tester.pumpAndSettle();
      await tap(tester, 'role_save');

      expect(roles.designedCalls, [('温柔舒缓，娓娓道来', '轻柔叙事')]);
      expect(roles.items.last['displayName'], '轻柔叙事');
      expect(roles.items.last['sourceId'], '');
      expect(roles.items.last['sourceIsDesigned'], isFalse);
      expect(roles.active, 'role1');
    },
  );
}
