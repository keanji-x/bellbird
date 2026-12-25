import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/features/tts_reading/player_controls.dart';
import 'package:bellbird/features/tts_reading/reading_window.dart';
import 'package:bellbird/shell/reading_settings_sheet.dart';
import 'package:bellbird/shell/voice_header.dart';

import 'fake_voice_platform_bridge.dart';

void _useZhLocale(WidgetTester tester) {
  tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
  addTearDown(tester.platformDispatcher.clearLocaleTestValue);
}

void main() {
  testWidgets('The whole row selects, saves and plays; a second tap pauses', (
    tester,
  ) async {
    _useZhLocale(tester);
    final fake = FakeVoicePlatformBridge();
    await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('voice_list_btn')));
    await tester.pumpAndSettle();
    final calm = find.byKey(const ValueKey('voice_row_speaker_calm'));
    await tester.tapAt(tester.getTopLeft(calm) + const Offset(28, 34));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 500));
    expect(fake.defaultVoiceId, 'speaker_calm');
    expect(fake.lastPreviewVoiceId, fake.defaultVoiceId);
    final text = fake.lastPreviewText;
    final start = fake.lastStart;
    await tester.tap(find.text('清朗青年音'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 500));
    expect(fake.defaultVoiceId, 'speaker_clear');
    expect(fake.lastPreviewVoiceId, fake.defaultVoiceId);
    expect(fake.lastPreviewText, text);
    expect(fake.lastStart, start);
    expect(find.text('选择音色'), findsOneWidget);
    expect(find.text('试听中'), findsNothing);
    expect(find.byIcon(Icons.check_rounded), findsNothing);
    await tester.tap(find.byKey(const ValueKey('voice_row_speaker_clear')));
    await tester.pumpAndSettle();
    expect(fake.stopCount, 1);
    expect(fake.defaultVoiceId, 'speaker_clear');
    await tester.tap(calm);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 500));
    await tester.drag(find.text('选择音色'), const Offset(0, 500));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 500));
    expect(find.text('选择音色'), findsNothing);
    expect(fake.stopCount, 1);
    expect(fake.defaultVoiceId, 'speaker_calm');
    expect(find.text('沉稳男旁白'), findsOneWidget);
    await tester.tap(find.byKey(const Key('play_pause_btn')));
    await tester.pumpAndSettle();
    expect(fake.stopCount, 2);
  });

  testWidgets('A home swipe persists the voice across a fresh home instance', (
    tester,
  ) async {
    _useZhLocale(tester);
    final fake = FakeVoicePlatformBridge();
    await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
    await tester.pumpAndSettle();
    await tester.fling(find.text('像一封迟迟没有寄出的旧信'), const Offset(-200, 0), 900);
    await tester.pumpAndSettle();
    expect(fake.defaultVoiceId, 'speaker_calm');
    await tester.pumpWidget(
      MaterialApp(
        home: BraunVoiceHome(key: const ValueKey('new'), bridge: fake),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('沉稳男旁白'), findsOneWidget);
    expect(fake.lastPreviewVoiceId, isNull);
  });

  testWidgets('Same-language voice switches replay the selected line', (
    tester,
  ) async {
    _useZhLocale(tester);
    tester.view.physicalSize = const Size(784, 1744);
    tester.view.devicePixelRatio = 2;
    addTearDown(tester.view.reset);
    final fake = FakeVoicePlatformBridge(systemDefaultTts: true);
    await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
    await tester.pumpAndSettle();

    final passage = SamplePassage.defaultForLanguage(languageCode: 'zh');
    await tester.tap(find.text(passage.lines[2]));
    await tester.pump();
    await tester.tap(find.byKey(const Key('next_voice_btn')));
    await tester.pump(const Duration(milliseconds: 500));
    expect(fake.lastPreviewVoiceId, 'speaker_calm');
    expect(fake.lastPreviewText, passage.fullText);
    final offset = (fake.lastStart * passage.fullText.length).floor();
    expect(passage.fullText.substring(offset), startsWith(passage.lines[2]));
    await tester.tap(find.byKey(const Key('play_pause_btn')));
    await tester.pumpAndSettle();
  });

  testWidgets(
    'Renders Braun Vertical Vernier Home with unenabled TTS bar and switches voices',
    (WidgetTester tester) async {
      _useZhLocale(tester);
      tester.view.physicalSize = const Size(1200, 2670);
      tester.view.devicePixelRatio = 3.0;
      addTearDown(tester.view.reset);

      final fake = FakeVoicePlatformBridge(systemDefaultTts: false);
      await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('hyperos_menu_btn')), findsNothing);
      expect(find.text('温润女播音'), findsOneWidget);
      expect(find.text('文学 · 都市'), findsNothing);
      expect(find.byIcon(Icons.check_rounded), findsNothing);
      expect(find.text('默认音色'), findsNothing);
      expect(find.text('设为默认'), findsNothing);
      expect(find.byIcon(Icons.keyboard_arrow_down_rounded), findsOneWidget);
      expect(find.text('设为手机朗读引擎'), findsOneWidget);
      expect(find.byKey(const Key('open_tts_settings_btn')), findsOneWidget);
      // Verify zero 24kHz jargon on home screen
      expect(find.textContaining('24kHz'), findsNothing);

      await tester.tap(find.byKey(const Key('open_tts_settings_btn')));
      await tester.pumpAndSettle();
      expect(fake.openedTtsSettings, isFalse);
      expect(find.text('让手机用 Bellbird 朗读'), findsOneWidget);
      await tester.tap(find.text('前往系统设置'));
      await tester.pumpAndSettle();
      expect(fake.openedTtsSettings, isTrue);

      // 3. Control Inversion: Tap Next (`⏭`) switches to next voice ("沉稳男旁白")
      await tester.tap(find.byKey(const Key('next_voice_btn')));
      await tester.pumpAndSettle();
      expect(find.text('沉稳男旁白'), findsOneWidget);
      expect(find.text('悬疑 · 历史'), findsNothing);
      expect(fake.defaultVoiceId, 'speaker_calm');

      // 3b. Tapping the Voice Title directly opens the Voice List Sheet & lets user pick "清朗青年音"
      await tester.tap(find.byKey(const Key('voice_title_picker_trigger')));
      await tester.pumpAndSettle();
      expect(find.text('选择音色'), findsOneWidget);
      expect(find.textContaining('烟粉陶灰'), findsNothing);
      await tester.tap(find.text('清朗青年音'));
      await tester.pump(const Duration(milliseconds: 400));
      await tester.pump(const Duration(milliseconds: 400));
      expect(
        find.byKey(const ValueKey('voice_title_speaker_clear')),
        findsOneWidget,
      );
      expect(fake.defaultVoiceId, 'speaker_clear');
      expect(fake.lastPreviewVoiceId, 'speaker_clear');
      await tester.tap(find.byKey(const ValueKey('voice_row_speaker_clear')));
      await tester.pumpAndSettle();
      await tester.tapAt(const Offset(12, 50));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('prev_voice_btn')));
      await tester.pumpAndSettle();
      expect(fake.defaultVoiceId, 'speaker_calm');
      expect(find.text('沉稳男旁白'), findsOneWidget);
      expect(find.text('设为默认'), findsNothing);

      expect(find.byKey(const Key('speed_cycle_btn')), findsNothing);
      expect(fake.lastPreviewRate, 1.0);
    },
  );

  testWidgets(
    'Custom audition text editor sheet & HyperOS anti-kill sheet work cleanly',
    (WidgetTester tester) async {
      _useZhLocale(tester);
      tester.view.physicalSize = const Size(1200, 2670);
      tester.view.devicePixelRatio = 3.0;
      addTearDown(tester.view.reset);

      final fake = FakeVoicePlatformBridge(systemDefaultTts: true);
      await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
      await tester.pumpAndSettle();

      // Enabled TTS hides the dark espresso prompt bar
      expect(find.byKey(const Key('enable_system_tts_bar')), findsNothing);

      expect(find.text('秋风旧信'), findsNothing);
      expect(find.byTooltip('编辑试听文本'), findsOneWidget);
      await tester.tap(find.byTooltip('系统语音与息屏设置'));
      await tester.pumpAndSettle();
      expect(find.text('语音设置'), findsOneWidget);
      await tester.tapAt(const Offset(5, 5));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('excerpt_editor_trigger')));
      await tester.pumpAndSettle();
      expect(find.text('试听文本'), findsOneWidget);

      await tester.enterText(
        find.byKey(const Key('custom_audition_text_field')),
        '这是我在地铁上自己输入的一段测试小说台词。',
      );
      await tester.tap(find.byKey(const Key('audition_custom_text_btn')));
      await tester.pump(const Duration(milliseconds: 400));

      expect(fake.lastPreviewText, contains('这是我在地铁上自己输入的一段测试小说台词'));
      expect(find.textContaining('自定义试听'), findsNothing);

      final scale = find.byKey(const Key('vertical_glass_vernier'));
      expect(tester.getSize(scale).height, greaterThanOrEqualTo(112));
      final gesture = await tester.startGesture(tester.getCenter(scale));
      await gesture.moveBy(const Offset(0, 24));
      await tester.pump();
      await gesture.cancel();
      await tester.pump();
      expect(fake.stopCount, 0);

      // Stop playback before opening next sheet
      await tester.tap(find.byKey(const Key('play_pause_btn')));
      await tester.pumpAndSettle();
      expect(fake.stopCount, greaterThan(0));

      await tester.tap(find.byKey(const Key('voice_list_btn')));
      await tester.pumpAndSettle();
      expect(find.text('选择音色'), findsOneWidget);
      expect(find.text('点名称选用'), findsNothing);
      await tester.tap(
        find.byKey(const ValueKey('voice_row_speaker_calm')),
      );
      await tester.pump();
      expect(fake.defaultVoiceId, 'speaker_calm');
      expect(fake.lastPreviewText, contains('这是我在地铁上自己输入的一段测试小说台词'));
      await tester.tap(
        find.byKey(const ValueKey('voice_row_speaker_calm')),
      );
      await tester.pumpAndSettle();
      await tester.tapAt(const Offset(12, 50));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      expect(find.text('语音设置'), findsOneWidget);
      expect(find.text('电池设置'), findsOneWidget);
      expect(find.text('后台自启动'), findsOneWidget);
      expect(find.text('Bellbird $kBellbirdDisplayVersion'), findsOneWidget);

      await tester.tap(find.text('电池设置'));
      await tester.pump();
      expect(fake.openedBatterySettings, isTrue);

      await tester.tap(find.text('后台自启动'));
      await tester.pump();
      expect(fake.openedAutoStartSettings, isTrue);
    },
  );

  testWidgets('Legacy rate stays hidden at 1.35x font scale', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(1176, 2616); // 392x872 dp @ 3.0x
    tester.view.devicePixelRatio = 3.0;
    addTearDown(tester.view.reset);

    final fake = FakeVoicePlatformBridge(
      systemDefaultTts: true,
    );
    await tester.pumpWidget(
      MaterialApp(
        builder: (context, child) => MediaQuery(
          data: MediaQuery.of(context)
              .copyWith(textScaler: const TextScaler.linear(1.35)),
          child: child!,
        ),
        home: BraunVoiceHome(bridge: fake),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('1.25×'), findsNothing);
    expect(find.byKey(const Key('excerpt_editor_trigger')), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    'VoxCPM keeps play centered and hides all voice selection targets',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1200, 2670);
      tester.view.devicePixelRatio = 3.0;
      addTearDown(tester.view.reset);

      final voxVoice = VoiceItem.fromJson(const {
        'voice_id': 'voxcpm_default',
        'display_name': 'VoxCPM 1.5 默认音色 (44.1kHz)',
        'language_tag': 'zh-CN',
        'preview_text': '夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。',
      });
      expect(voxVoice.palette, MorandiPalette.slateMist);

      final fake = FakeVoicePlatformBridge(
        systemDefaultTts: true,
        defaultVoiceId: 'voxcpm_default',
        voices: [voxVoice],
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'voxcpm_1.5.qtts',
        ),
      );

      await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
      await tester.pumpAndSettle();

      expect(find.text('VoxCPM 1.5'), findsOneWidget);
      for (final key in [
        'speed_cycle_btn',
        'prev_voice_btn',
        'next_voice_btn',
        'voice_title_picker_trigger',
        'voice_list_btn',
      ]) {
        expect(find.byKey(Key(key)), findsNothing);
      }
      expect(find.byIcon(Icons.keyboard_arrow_down_rounded), findsNothing);
      expect(
        tester.getCenter(find.byKey(const Key('play_pause_btn'))).dx,
        closeTo(200, 0.1),
      );
      for (final key in [
        'system_settings_btn',
        'model_info_btn',
        'excerpt_editor_trigger',
      ]) {
        expect(find.byKey(Key(key)), findsOneWidget);
      }
      expect(
        find.descendant(
          of: find.byType(VoiceHeader),
          matching: find.byKey(const Key('system_settings_btn')),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byType(PlayerControls),
          matching: find.byKey(const Key('system_settings_btn')),
        ),
        findsNothing,
      );
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'Empty shell APK shows subtle missing-model notice and guards play button',
    (WidgetTester tester) async {
      _useZhLocale(tester);
      tester.view.physicalSize = const Size(1200, 2670);
      tester.view.devicePixelRatio = 3.0;
      addTearDown(tester.view.reset);

      final fake = FakeVoicePlatformBridge(
        systemDefaultTts: false,
        voices: const [],
        engineStatus: const EngineStatus(
          ready: false,
          error: '未找到内置模型文件（.qtts）',
        ),
      );

      await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      expect(find.text('选择模型'), findsOneWidget);
      expect(find.byKey(const Key('play_pause_btn')), findsNothing);
      expect(find.byKey(const Key('open_tts_settings_btn')), findsNothing);

      fake.voices = FakeVoicePlatformBridge.sampleSpeakers();
      fake.engineStatus = const EngineStatus(ready: true, htpActive: true);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.byKey(const Key('open_tts_settings_btn')), findsOneWidget);
      await tester.tap(find.byKey(const Key('play_pause_btn')));
      await tester.pump();
      expect(fake.lastPreviewText, isNotEmpty);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('Reading window keeps the active line anchored on jump', (
    tester,
  ) async {
    _useZhLocale(tester);
    tester.view.physicalSize = const Size(784, 1744); // 392x872 dp @ 2.0x
    tester.view.devicePixelRatio = 2.0;
    addTearDown(tester.view.reset);

    final fake = FakeVoicePlatformBridge(systemDefaultTts: true);
    await tester.pumpWidget(
      MaterialApp(
        builder: (context, child) => MediaQuery(
          data: MediaQuery.of(context).copyWith(
            padding: const EdgeInsets.only(top: 46, bottom: 24),
            viewPadding: const EdgeInsets.only(top: 46, bottom: 24),
            textScaler: const TextScaler.linear(1.16),
          ),
          child: child!,
        ),
        home: BraunVoiceHome(bridge: fake),
      ),
    );
    await tester.pumpAndSettle();

    final focus = find.text('像一封迟迟没有寄出的旧信');
    final position = tester.getCenter(focus).dy;
    expect(position / 872, inInclusiveRange(0.38, 0.42));

    await tester.tap(find.text('纸页边角早已微微泛黄'));
    await tester.pump();
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 500));
    expect(tester.getCenter(find.text('纸页边角早已微微泛黄')).dy, closeTo(position, 1));
    await tester.tap(find.byKey(const Key('play_pause_btn')));
    await tester.pumpAndSettle();
  });

  testWidgets('ReadingWindow keeps active hero line visible on 15-line jump', (
    tester,
  ) async {
    final longLines = List<String>.generate(
      15,
      (i) => '长文测试第 ${i + 1} 句用于校验跳转可见性',
    );
    Widget buildWin(int activeLine) => MaterialApp(
      home: Scaffold(
        body: SizedBox(
          height: 360,
          child: ReadingWindow(
            lines: longLines,
            activeLine: activeLine,
            ink: MorandiPalette.slateMist.ink,
            palette: MorandiPalette.slateMist,
            onSelect: (_) {},
          ),
        ),
      ),
    );

    await tester.pumpWidget(buildWin(11));
    await tester.pump();
    await tester.pump();
    final viewport = tester.getRect(find.byType(ReadingWindow));
    final hero12 = tester.getRect(find.text(longLines[11]));
    expect(hero12.top, greaterThanOrEqualTo(viewport.top));
    expect(hero12.bottom, lessThanOrEqualTo(viewport.bottom));

    await tester.pumpWidget(buildWin(13));
    await tester.pump();
    await tester.pump();
    final hero14 = tester.getRect(find.text(longLines[13]));
    expect(hero14.top, greaterThanOrEqualTo(viewport.top));
    expect(hero14.bottom, lessThanOrEqualTo(viewport.bottom));
  });
}
