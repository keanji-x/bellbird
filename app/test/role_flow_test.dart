import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/features/voice_studio/role_api.dart';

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
  tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
  addTearDown(tester.platformDispatcher.clearLocaleTestValue);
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
    final bridge = FakeVoicePlatformBridge();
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
    'Style-only model hides media, previews without voiceDesign, and saves matching style-only role',
    (tester) async {
      final roles = FakeRoles()
        ..importing = false
        ..designSupported = false;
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
      expect(bridge.lastPreviewVoiceId, 'base_speaker');
      expect(bridge.lastPrompt, '语气温柔，速度慢一些');
      expect(bridge.lastVoiceDesign, isFalse);
      expect(bridge.lastPreviewRate, 1.0);
      expect(roles.active, 'night0');
      await tester.tapAt(tester.getCenter(wave) + const Offset(90, 0));
      await tester.pumpAndSettle();
      expect(bridge.stopCount, 1);
      await tap(tester, 'role_save');
      expect(find.text('新角色 1'), findsOneWidget);
      expect(roles.designedCalls, isEmpty);
      expect(roles.items.last['sourceId'], '');
      expect(roles.items.last['sourceIsDesigned'], isFalse);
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

  testWidgets('Deleting the active custom role falls back to natural', (
    tester,
  ) async {
    final roles = FakeRoles();
    await open(tester, roles);
    expect(roles.active, 'night0');
    await tap(tester, 'manage_night0');
    await tester.tap(find.text('删除角色'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('删除'));
    await tester.pumpAndSettle();
    expect(roles.active, 'natural');
    expect(find.text('标准自然'), findsOneWidget);
  });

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
    for (final prompt in ['()<>', '字' * 65]) {
      await tester.enterText(find.byKey(const Key('role_prompt')), prompt);
      await tester.pump();
      final saveInkWell = tester.widget<InkWell>(
        find.descendant(of: save, matching: find.byType(InkWell)),
      );
      expect(saveInkWell.onTap, isNull);
    }
    await tester.enterText(find.byKey(const Key('role_prompt')), '沉稳');
    await tester.enterText(find.byKey(const Key('role_name')), '初晴');
    await tester.pumpAndSettle();
    expect(find.text('这个名称已被使用'), findsOneWidget);
    final dupInkWell = tester.widget<InkWell>(
      find.descendant(of: save, matching: find.byType(InkWell)),
    );
    expect(dupInkWell.onTap, isNull);
  });

  testWidgets(
    'Empty prompt shows Voice Design guide, chip fills and hides guide, and narrow layout has no overflow',
    (tester) async {
      final roles = FakeRoles();
      await open(tester, roles, narrow: true);
      await tap(tester, 'create_role');

      // Blank-state Voice Design guide is visible with concise formula and examples.
      expect(find.byKey(const Key('role_prompt_guide')), findsOneWidget);
      expect(find.textContaining('音色 · 情绪 · 语速'), findsOneWidget);

      const chipText = '年轻甜美少女，嗓音清脆软萌，轻快俏皮';
      final chip = find.text(chipText);
      expect(chip, findsOneWidget);
      await tester.ensureVisible(chip);
      await tester.tap(chip);
      await tester.pumpAndSettle();

      // Tapping an example fills `role_prompt` and hides the blank-state guide.
      final field = tester.widget<TextFormField>(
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
      final bridge = await open(tester, roles, narrow: true);
      await tap(tester, 'create_role');
      expect(find.textContaining('音色 · 情绪 · 语速'), findsOneWidget);

      await tap(tester, 'role_import');
      await tap(tester, 'voice_consent');
      await tap(tester, 'use_clip');

      expect(find.byKey(const Key('role_prompt_guide')), findsOneWidget);
      expect(find.textContaining('原声已锁定'), findsOneWidget);

      const cloneChip = '语速很快，紧凑利落';
      final chip = find.text(cloneChip);
      expect(chip, findsOneWidget);
      await tester.ensureVisible(chip);
      await tester.tap(chip);
      await tester.pumpAndSettle();

      final field = tester.widget<TextFormField>(
        find.byKey(const Key('role_prompt')),
      );
      expect(field.controller?.text, cloneChip);
      expect(find.byKey(const Key('role_prompt_guide')), findsNothing);

      // Previewing a cloned reference role keeps delivery prompt with voiceDesign=false.
      final wave = find.byKey(const Key('role_wave'));
      await tester.ensureVisible(wave);
      await tester.tap(wave);
      await tester.pumpAndSettle();
      expect(bridge.lastPreviewVoiceId, 'clone123');
      expect(bridge.lastPrompt, cloneChip);
      expect(bridge.lastVoiceDesign, isFalse);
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
      expect(bridge.lastPreviewVoiceId, 'base_speaker');
      expect(bridge.lastPrompt, '年轻甜美少女，嗓音清脆软萌');
      expect(bridge.lastVoiceDesign, isTrue);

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

      // Preview before changing prompt uses the exact locked designed anchor with ZERO double-application.
      final wave = find.byKey(const Key('role_wave'));
      await tester.ensureVisible(wave);
      await tester.tap(wave);
      await tester.pumpAndSettle();
      expect(bridge.lastPreviewVoiceId, 'custom_anchor_42');
      expect(bridge.lastPrompt, '');
      expect(bridge.lastVoiceDesign, isFalse);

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
      expect(bridge.lastPreviewVoiceId, 'base_speaker');
      expect(bridge.lastPrompt, '沉稳中年男声，低沉磁性');
      expect(bridge.lastVoiceDesign, isTrue);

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

  testWidgets('Failed design anchor on a capable backend blocks saving', (
    tester,
  ) async {
    final roles = FakeRoles()..designShouldFail = true;
    await open(tester, roles);
    await tap(tester, 'create_role');
    await tester.enterText(find.byKey(const Key('role_name')), '轻柔叙事');
    await tester.enterText(find.byKey(const Key('role_prompt')), '柔' * 64);
    await tester.pumpAndSettle();
    final count = roles.items.length;
    await tap(tester, 'role_save');
    expect(roles.designedCalls, hasLength(1));
    expect(roles.items, hasLength(count));
    expect(find.byKey(const Key('role_save')), findsOneWidget);
  });

  testWidgets(
    'Style-only backend without anchor design saves cleanly without calling design()',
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

      expect(roles.designedCalls, isEmpty);
      expect(roles.items.last['displayName'], '轻柔叙事');
      expect(roles.items.last['sourceId'], '');
      expect(roles.items.last['sourceIsDesigned'], isFalse);
      expect(roles.active, 'role1');
    },
  );

  testWidgets(
    'Home preview uses voiceDesign=false for built-in presets, suppresses double-apply on saved designed roles, and preserves delivery prompt on cloned roles',
    (tester) async {
      final roles = FakeRoles();
      roles.items.addAll([
        {
          'id': 'designed_home',
          'displayName': '清甜旁白',
          'controlPrompt': '年轻甜美少女，嗓音清脆软萌',
          'sourceId': 'custom_designed_42',
          'sourceIsDesigned': true,
          'isCustom': true,
        },
        {
          'id': 'cloned_home',
          'displayName': '克隆主播',
          'controlPrompt': '语速偏快，自然流畅',
          'sourceId': 'custom_clone_77',
          'sourceIsDesigned': false,
          'isCustom': true,
        },
      ]);
      roles.active = 'calm_low';
      final bridge = FakeVoicePlatformBridge(systemDefaultTts: true);
      await tester.pumpWidget(
        MaterialApp(
          theme: ThemeData.dark(),
          home: BraunVoiceHome(bridge: bridge, roleApi: roles),
        ),
      );
      await tester.pumpAndSettle();

      // 1. Built-in preset on Home: passes baseSpeaker + delivery prompt, voiceDesign=false.
      await tester.tap(find.byKey(const Key('play_pause_btn')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));
      expect(bridge.lastPreviewVoiceId, 'base_speaker');
      expect(bridge.lastPrompt, '沉稳克制，语调低沉舒缓');
      expect(bridge.lastVoiceDesign, isFalse);

      // Pause before opening picker so the play animation settles cleanly.
      await tester.tap(find.byKey(const Key('play_pause_btn')));
      await tester.pumpAndSettle();

      // 2. Saved designed role on Home: passes custom anchor + empty prompt (NO double-application), voiceDesign=false.
      await tap(tester, 'voice_title_picker_trigger');
      await tester.ensureVisible(find.text('清甜旁白'));
      await tester.tap(find.text('清甜旁白'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));
      expect(bridge.lastPreviewVoiceId, 'custom_designed_42');
      expect(bridge.lastPrompt, '');
      expect(bridge.lastVoiceDesign, isFalse);

      // 3. Cloned reference role on Home: passes custom anchor + delivery prompt, voiceDesign=false.
      await tester.ensureVisible(find.text('克隆主播'));
      await tester.tap(find.text('克隆主播'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));
      expect(bridge.lastPreviewVoiceId, 'custom_clone_77');
      expect(bridge.lastPrompt, '语速偏快，自然流畅');
      expect(bridge.lastVoiceDesign, isFalse);

      // Pause cleanly before teardown (tapping the active row in the sheet stops playback).
      await tester.tap(find.text('克隆主播').last);
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'Inline voice recording directly clones, attaches beneath prompt, previews raw and cloned audio, and saves',
    (tester) async {
      final roles = _RecordingScriptRoles();
      final bridge = await open(tester, roles);
      await tap(tester, 'create_role');
      await tester.enterText(find.byKey(const Key('role_name')), '我的原声');
      await tester.pumpAndSettle();

      await tap(tester, 'role_record');
      expect(find.byKey(const Key('inline_recording_card')), findsOneWidget);
      expect(roles.recordStarts, 1);

      // Under 1s: finish button is disabled with min-duration hint.
      roles.emitRecording(elapsedMs: 600, rmsDb: -20, peak: 0.4);
      await tester.pump();
      expect(
        tester
            .widget<FilledButton>(find.byKey(const Key('record_finish')))
            .onPressed,
        isNull,
      );

      // Past 1s: finish button enables and directly clones & attaches.
      roles.emitRecording(elapsedMs: 4200, rmsDb: -16, peak: 0.72);
      await tester.pump();
      await tap(tester, 'record_finish');

      expect(find.byKey(const Key('inline_recording_card')), findsNothing);
      expect(find.byKey(const Key('role_attachment')), findsOneWidget);
      expect(find.byKey(const Key('role_attachment_play')), findsOneWidget);
      expect(find.text('本地录音'), findsOneWidget);
      expect(roles.enrolled?.clip.isRecording, isTrue);
      expect(roles.enrolled?.duration, 4200);

      // Play raw recorded audio inline.
      await tap(tester, 'role_attachment_play');
      expect(roles.playCount, 1);

      // Preview cloned AI voice via bottom VoiceRibbon.
      await tap(tester, 'role_wave');
      expect(bridge.lastPreviewVoiceId, 'clone_rec_1');
      expect(bridge.lastVoiceDesign, isFalse);

      // Save new cloned role without needing a text prompt.
      await tap(tester, 'role_save');
      expect(roles.active, 'role1');
      expect(roles.items.last['displayName'], '我的原声');
      expect(roles.items.last['sourceId'], 'clone_rec_1');
      expect(roles.items.last['sourceIsDesigned'], isFalse);
    },
  );

  testWidgets(
    'Reaching 10s limit auto-finishes recording and attaches cloned voice',
    (tester) async {
      final roles = _RecordingScriptRoles(nextDurationMs: 10000);
      await open(tester, roles);
      await tap(tester, 'create_role');
      await tap(tester, 'role_record');

      roles.emitRecording(
        state: 'limit_reached',
        elapsedMs: 10000,
        rmsDb: -14,
        peak: 0.8,
        limitReached: true,
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('role_attachment')), findsOneWidget);
      expect(find.textContaining('10.0 秒'), findsOneWidget);
      expect(roles.enrolled?.duration, 10000);
    },
  );

  testWidgets(
    'Cancelling during cloning drops late enrollment and releases clip',
    (tester) async {
      final enrollGate = Completer<String>();
      final roles = _RecordingScriptRoles()..pendingEnroll = enrollGate;
      await open(tester, roles);
      await tap(tester, 'create_role');
      await tap(tester, 'role_record');

      roles.emitRecording(elapsedMs: 2500, rmsDb: -18, peak: 0.6);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('record_finish')));
      await tester.pump();
      expect(find.byKey(const Key('inline_cloning_card')), findsOneWidget);

      await tap(tester, 'record_clone_cancel');
      expect(roles.cancelCount, 1);
      expect(find.byKey(const Key('role_record')), findsOneWidget);

      // Late enrollment completion must not attach and must release the clip.
      enrollGate.complete('stale_clone');
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('role_attachment')), findsNothing);
      expect(roles.releasedIds, [101]);
    },
  );

  testWidgets(
    'Re-recording keeps previous voice on cancel or NO_SPEECH and swaps on success',
    (tester) async {
      final roles = _RecordingScriptRoles();
      await open(tester, roles);
      await tap(tester, 'create_role');

      // Record clip #1
      await tap(tester, 'role_record');
      roles.emitRecording(elapsedMs: 3000, rmsDb: -18, peak: 0.5);
      await tester.pumpAndSettle();
      await tap(tester, 'record_finish');
      expect(find.byKey(const Key('role_attachment')), findsOneWidget);
      expect(roles.releasedIds, isEmpty);

      // Open options -> Re-record -> Cancel: clip #1 remains intact.
      await tap(tester, 'role_attachment');
      await tester.tap(find.text('重新录制'));
      await tester.pumpAndSettle();
      await tap(tester, 'record_cancel');
      expect(roles.recordCancels, 1);
      expect(find.byKey(const Key('role_attachment')), findsOneWidget);
      expect(roles.releasedIds, isEmpty);

      // Re-record -> NO_SPEECH failure: clip #1 remains intact with error shown.
      roles.stopErrorCode = 'NO_SPEECH';
      await tap(tester, 'role_attachment');
      await tester.tap(find.text('重新录制'));
      await tester.pumpAndSettle();
      roles.emitRecording(elapsedMs: 1500, rmsDb: -55, peak: 0.02);
      await tester.pumpAndSettle();
      await tap(tester, 'record_finish');
      expect(find.textContaining('声音太短或太轻'), findsOneWidget);
      expect(find.byKey(const Key('role_attachment')), findsOneWidget);
      expect(roles.releasedIds, isEmpty);

      // Re-record -> Success with clip #2: replaces clip #1 and releases clip #1.
      roles.stopErrorCode = null;
      roles.nextDurationMs = 6800;
      await tap(tester, 'role_attachment');
      await tester.tap(find.text('重新录制'));
      await tester.pumpAndSettle();
      roles.emitRecording(elapsedMs: 6800, rmsDb: -15, peak: 0.7);
      await tester.pumpAndSettle();
      await tap(tester, 'record_finish');
      expect(find.textContaining('6.8 秒'), findsOneWidget);
      expect(roles.releasedIds, [101]);
    },
  );

  testWidgets(
    'Permission denial distinguishes one-time vs permanent denial and app pause cancels recording',
    (tester) async {
      final roles = _RecordingScriptRoles()..startErrorCode = 'PERMISSION_DENIED';
      await open(tester, roles);
      await tap(tester, 'create_role');

      // One-time denial: shows message without Open Settings button.
      await tap(tester, 'role_record');
      expect(find.textContaining('需要麦克风权限'), findsOneWidget);
      expect(find.byKey(const Key('record_open_settings')), findsNothing);

      // Permanent denial: shows Open Settings button and invokes openAppSettings().
      roles.startErrorCode = 'PERMISSION_PERMANENTLY_DENIED';
      await tap(tester, 'role_record');
      expect(find.byKey(const Key('record_open_settings')), findsOneWidget);
      await tap(tester, 'record_open_settings');
      expect(roles.openSettingsCalls, 1);

      // Active recording cancelled cleanly on app pause.
      roles.startErrorCode = null;
      await tap(tester, 'role_record');
      expect(find.byKey(const Key('inline_recording_card')), findsOneWidget);
      // Edit sentence button is disabled while recording.
      expect(
        tester
            .widget<TextButton>(find.byKey(const Key('role_sentence')))
            .onPressed,
        isNull,
      );
      for (final state in const [
        AppLifecycleState.inactive,
        AppLifecycleState.hidden,
        AppLifecycleState.paused,
        AppLifecycleState.hidden,
        AppLifecycleState.inactive,
        AppLifecycleState.resumed,
      ]) {
        tester.binding.handleAppLifecycleStateChanged(state);
      }
      await tester.pumpAndSettle();
      expect(roles.recordCancels, 1);
      expect(find.byKey(const Key('inline_recording_card')), findsNothing);
    },
  );

  testWidgets(
    'Unexpected native stop, startup cancellation race, and validation masking are handled cleanly',
    (tester) async {
      final startGate = Completer<int>();
      final roles = _RecordingScriptRoles()..pendingStart = startGate;
      await open(tester, roles);
      await tap(tester, 'create_role');

      // 1. Startup race: native emits cancelled before startRecording() resolves.
      await tester.tap(find.byKey(const Key('role_record')));
      await tester.pump();
      roles.emitRecording(state: 'cancelled', elapsedMs: 0);
      await tester.pump();
      startGate.complete(10000);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('inline_recording_card')), findsNothing);
      expect(roles.recordCancels, 1);

      // 2. Unexpected native 'stopped' under 1s surfaces recording error and exits recording.
      roles.pendingStart = null;
      await tap(tester, 'role_record');
      roles.emitRecording(state: 'stopped', elapsedMs: 400);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('inline_recording_card')), findsNothing);
      expect(find.textContaining('录音失败'), findsOneWidget);

      // 3. Unexpected native 'stopped' >= 1s finishes and clones the captured audio.
      await tap(tester, 'role_record');
      roles.emitRecording(state: 'stopped', elapsedMs: 3200);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('role_attachment')), findsOneWidget);

      // 4. RECORD_ERROR from stopRecording surfaces recordingFailedError (not trimEnrollError).
      roles.stopErrorCode = 'RECORD_ERROR';
      await tap(tester, 'role_attachment');
      await tester.tap(find.text('重新录制'));
      await tester.pumpAndSettle();
      roles.emitRecording(elapsedMs: 2000, rmsDb: -18, peak: 0.5);
      await tester.pumpAndSettle();
      await tap(tester, 'record_finish');
      expect(find.textContaining('录音失败'), findsOneWidget);

      // 5. Validation error (duplicate name) must NOT display the Open Settings button.
      roles.stopErrorCode = null;
      roles.startErrorCode = 'PERMISSION_PERMANENTLY_DENIED';
      await tap(tester, 'role_attachment');
      await tester.tap(find.text('重新录制'));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('record_open_settings')), findsOneWidget);
      await tester.enterText(find.byKey(const Key('role_name')), '夜航');
      await tester.pumpAndSettle();
      expect(find.textContaining('这个名称已被使用'), findsOneWidget);
      expect(find.byKey(const Key('record_open_settings')), findsNothing);
    },
  );

  testWidgets(
    'Header + quick-create opens role editor directly and hides when role catalog is unavailable',
    (tester) async {
      // 1. Unavailable catalog hides header + button.
      final fallbackBridge = FakeVoicePlatformBridge(systemDefaultTts: true);
      await tester.pumpWidget(
        MaterialApp(
          theme: ThemeData.dark(),
          home: BraunVoiceHome(bridge: fallbackBridge, roleApi: _FailedCatalog()),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('header_create_role_btn')), findsNothing);

      // 2. Loaded role catalog keeps TTS header calm (no + button); create role via voice sheet.
      final roles = FakeRoles();
      final bridge = FakeVoicePlatformBridge(systemDefaultTts: true);
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(tester.platformDispatcher.clearLocaleTestValue);
      await tester.pumpWidget(
        MaterialApp(
          theme: ThemeData.dark(),
          home: BraunVoiceHome(
            key: const ValueKey('loaded_roles'),
            bridge: bridge,
            roleApi: roles,
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('header_create_role_btn')), findsNothing);
      expect(find.byKey(const Key('system_settings_btn')), findsOneWidget);
      await tester.tap(find.byKey(const Key('voice_list_btn')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('create_role')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('role_name')), findsOneWidget);
      await tester.enterText(find.byKey(const Key('role_name')), '快捷角色');
      await tester.enterText(find.byKey(const Key('role_prompt')), '清亮自然');
      await tester.pumpAndSettle();
      await tap(tester, 'role_save');

      // Returned directly to Home (no stacked duplicate RoleEditor).
      expect(find.byKey(const Key('role_name')), findsNothing);
      expect(roles.active, 'role1');
      expect(roles.items.last['displayName'], '快捷角色');
    },
  );

  testWidgets(
    'Header NPU badge and settings never overlap on 320dp phone at 1.35x text scale',
    (tester) async {
      tester.view.physicalSize = const Size(640, 1280);
      tester.view.devicePixelRatio = 2;
      addTearDown(tester.view.reset);

      for (final locale in const [
        Locale('zh', 'CN'),
        Locale('en', 'US'),
        Locale('es', 'ES'),
      ]) {
        tester.platformDispatcher.localeTestValue = locale;
        final roles = FakeRoles();
        final bridge = FakeVoicePlatformBridge(
          systemDefaultTts: true,
          engineStatus: const EngineStatus(ready: true, htpActive: true, supportsStyleControl: true),
        );
        await tester.pumpWidget(
          MaterialApp(
            theme: ThemeData.dark(),
            builder: (context, child) => MediaQuery(
              data: MediaQuery.of(
                context,
              ).copyWith(textScaler: const TextScaler.linear(1.35)),
              child: child!,
            ),
            home: BraunVoiceHome(
              key: ValueKey('header_${locale.languageCode}'),
              bridge: bridge,
              roleApi: roles,
            ),
          ),
        );
        await tester.pumpAndSettle();

        final badgeRect = tester.getRect(
          find.byKey(const Key('header_backend_badge')),
        );
        final settingsRect = tester.getRect(
          find.byKey(const Key('system_settings_btn')),
        );
        expect(find.byKey(const Key('header_create_role_btn')), findsNothing);
        expect(badgeRect.right, lessThanOrEqualTo(settingsRect.left));
        expect(settingsRect.width, greaterThanOrEqualTo(44));
        expect(tester.takeException(), isNull);
      }
      addTearDown(tester.platformDispatcher.clearLocaleTestValue);
    },
  );

  testWidgets(
    'Role list aligns play icons across custom and built-in rows, matches row heights, and isolates manage semantics',
    (tester) async {
      final semanticsHandle = tester.ensureSemantics();
      try {
        final roles = FakeRoles();
        final bridge = await open(tester, roles);

        final customRow = find.byKey(const ValueKey('voice_row_night0'));
        final builtinRow = find.byKey(const ValueKey('voice_row_natural'));
        final customPlay = find.byKey(const ValueKey('voice_row_symbol_night0'));
        final builtinPlay = find.byKey(const ValueKey('voice_row_symbol_natural'));
        final customManage = find.byKey(const ValueKey('manage_night0'));
        expect(customPlay, findsOneWidget);
        expect(builtinPlay, findsOneWidget);
        expect(customManage, findsOneWidget);

        // Uniform row height and >= 48x48 touch target on manage button.
        final customRowRect = tester.getRect(customRow);
        final builtinRowRect = tester.getRect(builtinRow);
        final manageRect = tester.getRect(customManage);
        expect(customRowRect.height, closeTo(builtinRowRect.height, 0.5));
        expect(manageRect.width, greaterThanOrEqualTo(48));
        expect(manageRect.height, greaterThanOrEqualTo(48));

        // Manage semantics node must NOT be nested inside an ancestor clickable button.
        final manageNode = tester.getSemantics(customManage);
        var ancestor = manageNode.parent;
        while (ancestor != null) {
          expect(
            ancestor.flagsCollection.isButton,
            isFalse,
            reason: 'manage button must be a sibling, not nested inside a button',
          );
          ancestor = ancestor.parent;
        }

        // Play indicators share the same right-aligned X axis, with manage to the left.
        final customPlayX = tester.getCenter(customPlay).dx;
        final builtinPlayX = tester.getCenter(builtinPlay).dx;
        final manageX = manageRect.center.dx;
        expect(customPlayX, closeTo(builtinPlayX, 0.5));
        expect(manageX, lessThan(customPlayX));

        // Tapping manage_clear ('•••') opens the manage sheet without switching active role or previewing.
        await tap(tester, 'manage_clear');
        expect(find.text('编辑角色'), findsOneWidget);
        expect(roles.active, 'night0');
        expect(bridge.lastPreviewVoiceId, isNull);
      } finally {
        semanticsHandle.dispose();
      }
    },
  );

  testWidgets(
    'Import standard WAV anchor into a new role and export it from role menu',
    (tester) async {
      final roles = FakeRoles()
        ..nextImportedAnchor = (
          voiceId: 'custom_wav_share_1',
          displayName: '外部分享声',
        );
      await open(tester, roles);
      await tap(tester, 'create_role');
      await tap(tester, 'role_import_anchor');

      expect(find.byKey(const Key('role_attachment')), findsOneWidget);
      await tap(tester, 'role_save');

      expect(roles.items.last['displayName'], '外部分享声');
      expect(roles.items.last['sourceId'], 'custom_wav_share_1');
      final savedId = roles.items.last['id'] as String;

      await tap(tester, 'voice_title_picker_trigger');
      await tap(tester, 'manage_$savedId');
      await tester.tap(find.text('导出标准音源 (.wav)'));
      await tester.pumpAndSettle();

      expect(roles.exportedAnchors, [('custom_wav_share_1', '外部分享声')]);
    },
  );
}

class _RecordingScriptRoles extends FakeRoles {
  _RecordingScriptRoles({this.nextDurationMs = 4200});

  int nextDurationMs;
  int _clipSeq = 100;
  int _cloneSeq = 0;
  int playCount = 0;
  int cancelCount = 0;
  String? startErrorCode;
  String? stopErrorCode;
  Completer<int>? pendingStart;
  Completer<String>? pendingEnroll;
  final List<int> releasedIds = [];

  @override
  Future<int> startRecording() async {
    if (pendingStart != null) return pendingStart!.future;
    if (startErrorCode != null) {
      throw PlatformException(code: startErrorCode!);
    }
    return super.startRecording();
  }

  @override
  Future<ReferenceClip?> stopRecording({String? name}) async {
    if (stopErrorCode != null) {
      throw PlatformException(code: stopErrorCode!);
    }
    return ReferenceClip(
      ++_clipSeq,
      name ?? '本地录音',
      nextDurationMs,
      List.filled(112, .55),
      totalMs: nextDurationMs,
      isRecording: true,
    );
  }

  @override
  Future<bool> play(VoiceRegion region) async {
    playCount++;
    return true;
  }

  @override
  Future<String> enroll(VoiceRegion region, String name) async {
    enrolled = region;
    if (pendingEnroll != null) return pendingEnroll!.future;
    return 'clone_rec_${++_cloneSeq}';
  }

  @override
  Future<void> release(ReferenceClip clip) async {
    releasedIds.add(clip.id);
    await super.release(clip);
  }

  @override
  Future<void> cancel() async {
    cancelCount++;
  }
}
