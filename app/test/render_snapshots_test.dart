import 'dart:async';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/models/diagnostic_snapshot.dart';
import 'package:bellbird/core/platform/models/model_benchmark.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/core/platform/models/reading_setup.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';

import 'fake_voice_platform_bridge.dart';
import 'fake_roles.dart';

Future<void> _loadRealFonts() async {
  final regularFile = File(
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
  );
  final boldFile = File('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc');
  if (regularFile.existsSync()) {
    final loader = FontLoader('NotoSansCJK');
    loader.addFont(
      Future.value(ByteData.sublistView(regularFile.readAsBytesSync())),
    );
    if (boldFile.existsSync()) {
      loader.addFont(
        Future.value(ByteData.sublistView(boldFile.readAsBytesSync())),
      );
    }
    await loader.load();
  }

  final mono = File('/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf');
  if (mono.existsSync()) {
    final loader = FontLoader('monospace');
    loader.addFont(Future.value(ByteData.sublistView(mono.readAsBytesSync())));
    await loader.load();
  }
  final iconLoader = FontLoader('MaterialIcons');
  iconLoader.addFont(rootBundle.load('fonts/MaterialIcons-Regular.otf'));
  await iconLoader.load();
}

Future<void> _saveRepaintBoundary(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String outPath,
) async {
  final boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  final image = await tester.runAsync(() => boundary.toImage(pixelRatio: 2.0));
  final byteData = await tester.runAsync(
    () => image!.toByteData(format: ui.ImageByteFormat.png),
  );
  // Keep test output separate from the reviewed images in design/.
  final file = File('build/review/$outPath');
  file.parent.createSync(recursive: true);
  file.writeAsBytesSync(byteData!.buffer.asUint8List());
  image?.dispose();
}

// Simulated phone insets and system chrome are only used in review images.
Widget _phone(BuildContext context, Widget? child) {
  const insets = EdgeInsets.only(top: 46, bottom: 24);
  return MediaQuery(
    data: MediaQuery.of(context).copyWith(
      padding: insets,
      viewPadding: insets,
      textScaler: const TextScaler.linear(1.16),
    ),
    child: Stack(
      fit: StackFit.expand,
      children: [
        child!,
        IgnorePointer(
          child: SafeArea(
            top: false,
            bottom: false,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 24),
              child: Column(
                children: [
                  SizedBox(
                    height: 46,
                    child: Row(
                      children: [
                        const Text(
                          '2:11',
                          style: TextStyle(
                            fontFamily: 'NotoSansCJK',
                            fontSize: 13,
                            fontWeight: FontWeight.w600,
                            color: Colors.white,
                            decoration: TextDecoration.none,
                          ),
                        ),
                        const Spacer(),
                        Container(
                          width: 86,
                          height: 29,
                          decoration: BoxDecoration(
                            color: Colors.black,
                            borderRadius: BorderRadius.circular(18),
                          ),
                        ),
                        const Spacer(),
                        const Icon(
                          Icons.signal_cellular_alt_rounded,
                          color: Colors.white,
                          size: 15,
                        ),
                        const Icon(
                          Icons.wifi_rounded,
                          color: Colors.white,
                          size: 15,
                        ),
                        const Icon(
                          Icons.battery_6_bar_rounded,
                          color: Colors.white,
                          size: 15,
                        ),
                      ],
                    ),
                  ),
                  const Spacer(),
                  Container(
                    width: 124,
                    height: 4.5,
                    decoration: BoxDecoration(
                      color: Colors.white60,
                      borderRadius: BorderRadius.circular(4),
                    ),
                  ),
                  const SizedBox(height: 8),
                ],
              ),
            ),
          ),
        ),
      ],
    ),
  );
}

void main() {
  testWidgets('Render real Flutter UI snapshots for visual audit', (
    tester,
  ) async {
    tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
    addTearDown(tester.platformDispatcher.clearLocaleTestValue);
    await _loadRealFonts();

    tester.view.physicalSize = const Size(784, 1744); // 392x872 dp @ 2.0x
    tester.view.devicePixelRatio = 2.0;
    addTearDown(tester.view.reset);

    final boundaryKey = GlobalKey();
    final theme = ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      fontFamily: 'NotoSansCJK',
    );

    // 1. Dusty Rose (温润女播音 · 已就绪播放态)
    final fakeReady = FakeVoicePlatformBridge(systemDefaultTts: true);
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundaryKey,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: theme,
          builder: _phone,
          home: BraunVoiceHome(bridge: fakeReady),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundaryKey, '01_dusty_rose_ready.png');

    // 2. Switch to Slate Mist (沉稳男旁白 · 莫兰迪切色态)
    await tester.tap(find.byKey(const Key('next_voice_btn')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundaryKey, '02_slate_mist_calm.png');

    final focus = find.text('像一封迟迟没有寄出的旧信');
    final position = tester.getCenter(focus).dy;
    expect(position / 872, inInclusiveRange(0.38, 0.42));
    await tester.tap(focus);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 500));
    await _saveRepaintBoundary(tester, boundaryKey, 'playing.png');
    await tester.tap(find.byKey(const Key('voice_list_btn')));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 500));
    expect(
      find.byKey(const ValueKey('voice_row_speaker_calm')),
      findsOneWidget,
    );
    await _saveRepaintBoundary(tester, boundaryKey, 'playing_picker.png');
    await tester.tapAt(const Offset(20, 60));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 500));
    await tester.tap(find.text('纸页边角早已微微泛黄'));
    await tester
        .pump(); // Schedule the scroll after laying out the new active line.
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 500));
    expect(tester.getCenter(find.text('纸页边角早已微微泛黄')).dy, closeTo(position, 1));
    await tester.tap(find.byKey(const Key('play_pause_btn')));
    await tester.pumpAndSettle();

    final scale = find.byKey(const Key('vertical_glass_vernier'));
    final drag = await tester.startGesture(
      tester.getCenter(scale) - const Offset(0, 34),
    );
    await drag.moveBy(const Offset(0, 34));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundaryKey, 'scrubbing.png');
    await drag.cancel();
    await tester.pumpAndSettle();

    // 3. Unenabled System TTS Prompt Bar state (温润女播音 · 未启用引导态)
    final fakeUnenabled = FakeVoicePlatformBridge(systemDefaultTts: false);
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundaryKey,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: theme,
          builder: _phone,
          home: BraunVoiceHome(
            key: const ValueKey('unenabled_home'),
            bridge: fakeUnenabled,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(
      tester,
      boundaryKey,
      '03_unenabled_tts_prompt.png',
    );

    Future<void> capture(String name) =>
        _saveRepaintBoundary(tester, boundaryKey, 'setup/$name.png');
    Future<void> tapKey(String name) async {
      await tester.tap(find.byKey(Key(name)));
      await tester.pumpAndSettle();
    }

    Future<void> resume() async {
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();
    }

    await capture('01_home');
    await tapKey('open_tts_settings_btn');
    await capture('02_guide');
    await tapKey('launch_reading_settings');
    await resume();
    await capture('03_continue');
    fakeUnenabled.destination = SettingsDestination.manual;
    await tapKey('open_tts_settings_btn');
    await capture('04_manual');
    fakeUnenabled.destination = SettingsDestination.failed;
    await tapKey('launch_reading_settings');
    await capture('05_failure');
    fakeUnenabled.destination = SettingsDestination.tts;
    await tapKey('launch_reading_settings');
    fakeUnenabled.systemDefaultTts = null;
    await resume();
    await capture('06_unknown');
    fakeUnenabled.systemDefaultTts = true;
    await tapKey('open_tts_settings_btn');
    expect(find.text('已设置'), findsOneWidget);
    await capture('07_success');
    await tester.pump(const Duration(seconds: 4));
    await tester.pumpAndSettle();
    await capture('08_ready');
    await tapKey('system_settings_btn');
    await capture('09_settings');
    await tester.tapAt(const Offset(20, 40));
    await tester.pumpAndSettle();
    fakeUnenabled.systemDefaultTts = false;
    await resume();

    // Open the voice selector from the title.
    await tester.tap(find.byKey(const Key('voice_title_picker_trigger')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(
      tester,
      boundaryKey,
      '04_voice_picker_sheet.png',
    );
    await tester.tap(find.text('沉稳男旁白'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 550));
    expect(fakeUnenabled.defaultVoiceId, 'speaker_calm');
    expect(find.text('试听中'), findsNothing);
    await _saveRepaintBoundary(tester, boundaryKey, 'compare.png');
    await tapKey('voice_row_speaker_calm');
    await _saveRepaintBoundary(tester, boundaryKey, 'chosen_picker.png');
    await tester.tapAt(const Offset(20, 40));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundaryKey, 'chosen.png');
    await tapKey('prev_voice_btn');

    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundaryKey, 'settings.png');
    await tester.tapAt(const Offset(20, 40));
    await tester.pumpAndSettle();

    // 5. Excerpt & Custom Text Editor Sheet
    await tester.tap(find.byKey(const Key('excerpt_editor_trigger')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(
      tester,
      boundaryKey,
      '04_excerpt_editor_sheet.png',
    );
    await tester.tapAt(const Offset(20, 40));
    await tester.pumpAndSettle();

    Future<void> showPlayer(String key, FakeVoicePlatformBridge bridge) async {
      await tester.pumpWidget(
        RepaintBoundary(
          key: boundaryKey,
          child: MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: theme,
            builder: _phone,
            home: BraunVoiceHome(key: ValueKey(key), bridge: bridge),
          ),
        ),
      );
      await tester.pump();
    }

    Future<void> snapshot(String name) =>
        _saveRepaintBoundary(tester, boundaryKey, 'phase2/$name.png');
    Future<void> advance() async {
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 550));
      await tester.pump(const Duration(milliseconds: 300));
    }

    final init = Completer<void>();
    final slow = FakeVoicePlatformBridge(
      autoPlay: false,
      initialization: init.future,
      systemDefaultTts: true,
    );
    await showPlayer('slow', slow);
    await advance();
    await snapshot('01_initializing');
    init.complete();
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('play_pause_btn')));
    await advance();
    expect(find.text('正在准备声音'), findsOneWidget);
    await snapshot('02_prep');
    await snapshot('03_generating');
    slow.emit(failed: true);
    await tester.pumpAndSettle();
    await snapshot('04_retry');
    await tester.tap(find.byKey(const Key('preview_retry')));
    await tester.pump();
    slow.emit();
    await advance();
    await snapshot('05_playing');
    slow.emit(completed: true);
    await tester.pumpAndSettle();

    final single = FakeVoicePlatformBridge(
      defaultVoiceId: 'voxcpm_default',
      voices: [
        VoiceItem.fromJson(const {
          'voice_id': 'voxcpm_default',
          'display_name': 'VoxCPM 1.5 默认音色 (44.1kHz)',
          'language_tag': 'zh-CN',
        }),
      ],
    );
    await showPlayer('single', single);
    await tester.pumpAndSettle();
    await snapshot('06_single');
    single.systemDefaultTts = true;
    await resume();
    await snapshot('07_single_ready');
    await tester.tap(find.text('像一封迟迟没有寄出的旧信'));
    await advance();
    await snapshot('08_single_playing');
    single.emit(completed: true);
    await tester.pumpAndSettle();
  });
  testWidgets('Role editor, source trimming and role selection screenshots', (
    tester,
  ) async {
    tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
    addTearDown(tester.platformDispatcher.clearLocaleTestValue);
    await _loadRealFonts();
    tester.view.physicalSize = const Size(784, 1744);
    tester.view.devicePixelRatio = 2;
    addTearDown(tester.view.reset);
    final boundary = GlobalKey();
    final roles = FakeRoles();
    final bridge = FakeVoicePlatformBridge(systemDefaultTts: true);
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundary,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          builder: _phone,
          home: BraunVoiceHome(bridge: bridge, roleApi: roles),
        ),
      ),
    );
    await tester.pumpAndSettle();
    Future<void> snap(String file) =>
        _saveRepaintBoundary(tester, boundary, 'roles/$file.png');
    Future<void> tap(String key) async {
      final finder = find.byKey(Key(key));
      await tester.ensureVisible(finder);
      await tester.tap(finder);
      await tester.pumpAndSettle();
    }

    await snap('01-home');
    for (final active in [true, false]) {
      bridge.engineStatus = EngineStatus(ready: true, htpActive: active);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();
      expect(
        find.byKey(
          Key(active ? 'header_backend_npu_icon' : 'header_backend_cpu_icon'),
        ),
        findsOneWidget,
      );
      expect(find.text(active ? 'NPU' : 'CPU'), findsNothing);
      await snap(active ? 'backend-npu' : 'backend-cpu');
    }
    expect(find.text('夜航'), findsOneWidget);
    expect(find.byKey(const Key('speed_cycle_btn')), findsNothing);
    await tap('voice_list_btn');
    await snap('02-list');
    await tap('create_role');
    await snap('03-blank');
    await tester.enterText(find.byKey(const Key('role_name')), '松间');
    await tester.enterText(
      find.byKey(const Key('role_prompt')),
      '声音清亮，语气松弛，\n像在给老朋友讲故事。',
    );
    FocusManager.instance.primaryFocus?.unfocus();
    await tester.pumpAndSettle();
    await snap('04-note');
    await tap('role_sentence');
    await snap('12-sentence');
    await tester.tap(find.text('完成'));
    await tester.pumpAndSettle();
    await tap('role_wave');
    expect(bridge.lastPrompt, contains('声音清亮'));
    expect(roles.active, 'night0');
    await snap('05-playing');
    await tap('role_wave');
    await tap('role_import');
    await snap('06-trim');
    await tap('voice_consent');
    await snap('07-consent');
    await tap('use_clip');
    expect(roles.enrolled?.duration, 10000);
    await snap('08-attached');
    await tap('role_attachment');
    await snap('13-replace');
    await tester.tapAt(const Offset(12, 80));
    await tester.pumpAndSettle();
    await tap('role_wave');
    expect(bridge.lastPreviewVoiceId, 'clone123');
    expect(bridge.lastPrompt, contains('声音清亮'));
    await tap('role_save');
    expect(roles.active, 'role1');
    expect(find.text('松间'), findsOneWidget);
    await snap('09-saved');
    await tap('voice_list_btn');
    await tap('manage_role1');
    await snap('10-manage');
    await tester.tap(find.text('删除角色'));
    await tester.pumpAndSettle();
    await snap('11-delete');
    await tester.tap(find.text('取消'));
    await tester.pumpAndSettle();
    await tap('voice_list_btn');
    await tap('manage_role1');
    await tester.tap(find.text('编辑角色'));
    await tester.pumpAndSettle();
    await snap('14-warm');
    await tester.binding.handlePopRoute();
    await tester.pumpAndSettle();
    await tap('voice_list_btn');
    await tap('manage_role1');
    await tester.tap(find.text('删除角色'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('删除'));
    await tester.pumpAndSettle();
    expect(roles.active, 'natural');
    expect(find.text('标准自然'), findsOneWidget);
  });

  testWidgets('Render English UI snapshots for visual audit', (tester) async {
    tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
    tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
    addTearDown(() {
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    });
    await _loadRealFonts();
    tester.view.physicalSize = const Size(784, 1744);
    tester.view.devicePixelRatio = 2.0;
    addTearDown(tester.view.reset);

    final boundary = GlobalKey();
    final roles = FakeRoles()..active = 'natural';
    final bridge = FakeVoicePlatformBridge(
      systemDefaultTts: false,
      engineStatus: const EngineStatus(ready: true, htpActive: true, supportsStyleControl: true),
    );
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundary,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          builder: _phone,
          home: BraunVoiceHome(bridge: bridge, roleApi: roles),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundary, 'en/01_home.png');

    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundary, 'en/02_settings.png');
    await tester.tapAt(const Offset(20, 40));
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const Key('voice_list_btn')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundary, 'en/03_roles.png');

    await tester.tap(find.byKey(const Key('create_role')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundary, 'en/04_role_editor.png');

    // Render Model Pack Setup Card snapshots in English and Chinese for visual audit.
    final missingEnBridge = FakeVoicePlatformBridge(
      systemDefaultTts: false,
      voices: const [],
      engineStatus: const EngineStatus(
        ready: false,
        error: '未找到内置模型文件（.qtts）',
      ),
      deviceModelGuideInfo: const DeviceModelGuideInfo(
        socModel: 'SM8650Q',
        hardware: 'qcom',
        board: 'pineapple',
        displaySocCode: 'SM8650Q',
        chipNameZh: '骁龙 8 Gen 3',
        chipNameEn: 'Snapdragon 8 Gen 3',
        targetTag: 'qnn:v75',
        hexagonArch: 'v75',
        supportTier: 'compat',
        recommendedPackFilename: 'bellbird-model-v1-sd8gen3-v75.apk',
        downloadUrl: 'https://keanji-x.github.io/bellbird/download.html?chip=v75',
      ),
    );
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundary,
        child: MaterialApp(
          key: const ValueKey('missing_model_en_app'),
          debugShowCheckedModeBanner: false,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          builder: _phone,
          home: BraunVoiceHome(
            key: const ValueKey('missing_model_en'),
            bridge: missingEnBridge,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
    await _saveRepaintBoundary(tester, boundary, 'en/05_model_pack_guide.png');

    tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
    tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
    final missingZhBridge = FakeVoicePlatformBridge(
      systemDefaultTts: false,
      voices: const [],
      engineStatus: const EngineStatus(
        ready: false,
        error: '未找到内置模型文件（.qtts）',
      ),
    );
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundary,
        child: MaterialApp(
          key: const ValueKey('missing_model_zh_app'),
          debugShowCheckedModeBanner: false,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          builder: _phone,
          home: BraunVoiceHome(
            key: const ValueKey('missing_model_zh'),
            bridge: missingZhBridge,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
    await _saveRepaintBoundary(tester, boundary, '05_model_pack_guide_zh.png');

    // Narrow 320dp @ 1.35x text scale Voice Settings audit (EN & ZH).
    tester.view.physicalSize = const Size(640, 1280); // 320x640 dp @ 2.0x
    tester.view.devicePixelRatio = 2.0;
    tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
    tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
    final narrowBridge = FakeVoicePlatformBridge(
      systemDefaultTts: true,
      engineStatus: const EngineStatus(ready: true, htpActive: true, supportsStyleControl: true),
    )..verdict = SelfCheckVerdict.healthy
      ..report = File('android/app/src/test/resources/diagnostics-v2.md')
        .readAsStringSync()
        .trimRight();
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundary,
        child: MaterialApp(
          key: const ValueKey('narrow_settings_app'),
          debugShowCheckedModeBanner: false,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(context).copyWith(
              padding: const EdgeInsets.only(top: 40, bottom: 24),
              viewPadding: const EdgeInsets.only(top: 40, bottom: 24),
              textScaler: const TextScaler.linear(1.35),
            ),
            child: child!,
          ),
          home: BraunVoiceHome(
            key: const ValueKey('narrow_settings_home'),
            bridge: narrowBridge,
            roleApi: FakeRoles()..active = 'natural',
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pumpAndSettle();
    expect(find.text('Expressive Prosody'), findsNothing);
    expect(find.byKey(const Key('language_switcher')), findsOneWidget);
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(tester, boundary, 'en/06_settings_narrow_320dp.png');
    await tester.ensureVisible(find.text('Diagnostics'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Diagnostics'));
    await tester.pumpAndSettle();
    expect(find.text(narrowBridge.report!), findsOneWidget);
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(tester, boundary, 'en/07_diagnostics_320dp.png');
    expect(find.text('Self-check passed'), findsOneWidget);
    await tester.tap(find.text('Run 5s Self-Check'));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(
      tester,
      boundary,
      'en/07_diagnostics_320dp_checked.png',
    );
    await tester.dragFrom(const Offset(160, 450), const Offset(0, -1500));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundary, 'en/07_diagnostics_320dp_end.png');
    await tester.pageBack();
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pumpAndSettle();

    await tester.ensureVisible(find.byKey(const Key('language_switcher')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('language_switcher')));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.byKey(const Key('language_option_zh')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('language_option_zh')));
    await tester.pumpAndSettle();
    expect(find.text('智能情感朗读'), findsNothing);
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(tester, boundary, '06_settings_narrow_320dp_zh.png');
    await tester.ensureVisible(find.text('诊断报告'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('诊断报告'));
    await tester.pumpAndSettle();
    expect(find.text(narrowBridge.report!), findsOneWidget);
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(tester, boundary, '07_diagnostics_320dp_zh.png');
    expect(find.text('标准自检通过'), findsOneWidget);
    await tester.tap(find.text('运行 5 秒标准自检'));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(
      tester,
      boundary,
      '07_diagnostics_320dp_zh_checked.png',
    );
    await tester.dragFrom(const Offset(160, 450), const Offset(0, -1500));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundary, '07_diagnostics_320dp_zh_end.png');
  });

  testWidgets('Render Spanish UI snapshots for visual audit', (tester) async {
    tester.platformDispatcher.localesTestValue = const [Locale('es', 'ES')];
    tester.platformDispatcher.localeTestValue = const Locale('es', 'ES');
    addTearDown(() {
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    });
    await _loadRealFonts();
    tester.view.physicalSize = const Size(784, 1744); // 392x872 dp @ 2.0x
    tester.view.devicePixelRatio = 2.0;
    addTearDown(tester.view.reset);

    final boundary = GlobalKey();
    final roles = FakeRoles()..active = 'natural';
    final bridge = FakeVoicePlatformBridge(
      systemDefaultTts: false,
      engineStatus: const EngineStatus(ready: true, htpActive: true, supportsStyleControl: true),
    );
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundary,
        child: MaterialApp(
          key: const ValueKey('es_regular_app'),
          debugShowCheckedModeBanner: false,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          builder: _phone,
          home: BraunVoiceHome(bridge: bridge, roleApi: roles),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundary, 'es/01_home.png');

    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundary, 'es/02_settings.png');
    await tester.tapAt(const Offset(20, 40));
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const Key('voice_list_btn')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundary, 'es/03_roles.png');

    await tester.tap(find.byKey(const Key('create_role')));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(tester, boundary, 'es/04_role_editor.png');

    final missingEsBridge = FakeVoicePlatformBridge(
      systemDefaultTts: false,
      voices: const [],
      engineStatus: const EngineStatus(
        ready: false,
        error: '未找到内置模型文件（.qtts）',
      ),
      deviceModelGuideInfo: const DeviceModelGuideInfo(
        socModel: 'SM8650Q',
        hardware: 'qcom',
        board: 'pineapple',
        displaySocCode: 'SM8650Q',
        chipNameZh: '骁龙 8 Gen 3',
        chipNameEn: 'Snapdragon 8 Gen 3',
        targetTag: 'qnn:v75',
        hexagonArch: 'v75',
        supportTier: 'compat',
        recommendedPackFilename: 'bellbird-model-v1-sd8gen3-v75.apk',
        downloadUrl: 'https://keanji-x.github.io/bellbird/download.html?chip=v75',
      ),
    );
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundary,
        child: MaterialApp(
          key: const ValueKey('missing_model_es_app'),
          debugShowCheckedModeBanner: false,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          builder: _phone,
          home: BraunVoiceHome(
            key: const ValueKey('missing_model_es'),
            bridge: missingEsBridge,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
    await _saveRepaintBoundary(tester, boundary, 'es/05_model_pack_guide.png');

    // Narrow 320dp @ 1.35x text scale Spanish audit (Settings + Diagnostics + Model Pack).
    tester.view.physicalSize = const Size(640, 1280); // 320x640 dp @ 2.0x
    tester.view.devicePixelRatio = 2.0;
    final narrowEsBridge = FakeVoicePlatformBridge(
      systemDefaultTts: true,
      engineStatus: const EngineStatus(ready: true, htpActive: true, supportsStyleControl: true),
    )
      ..verdict = SelfCheckVerdict.healthy
      ..report = File('android/app/src/test/resources/diagnostics-v2.md')
          .readAsStringSync()
          .trimRight();
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundary,
        child: MaterialApp(
          key: const ValueKey('narrow_settings_es_app'),
          debugShowCheckedModeBanner: false,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(context).copyWith(
              padding: const EdgeInsets.only(top: 40, bottom: 24),
              viewPadding: const EdgeInsets.only(top: 40, bottom: 24),
              textScaler: const TextScaler.linear(1.35),
            ),
            child: child!,
          ),
          home: BraunVoiceHome(
            key: const ValueKey('narrow_settings_es_home'),
            bridge: narrowEsBridge,
            roleApi: FakeRoles()..active = 'natural',
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('language_switcher')), findsOneWidget);
    expect(find.text('Ajustes de voz'), findsOneWidget);
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(
      tester,
      boundary,
      'es/06_settings_narrow_320dp.png',
    );
    await tester.ensureVisible(find.text('Diagnóstico'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Diagnóstico'));
    await tester.pumpAndSettle();
    expect(find.text(narrowEsBridge.report!), findsOneWidget);
    expect(find.text('Autoprueba superada'), findsOneWidget);
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(
      tester,
      boundary,
      'es/07_diagnostics_320dp.png',
    );
    await tester.tap(find.text('Ejecutar autoprueba de 5 s'));
    await tester.pumpAndSettle();
    expect(find.text('Guardar WAV de prueba'), findsOneWidget);
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(
      tester,
      boundary,
      'es/07_diagnostics_320dp_checked.png',
    );
    await tester.dragFrom(const Offset(160, 450), const Offset(0, -1500));
    await tester.pumpAndSettle();
    await _saveRepaintBoundary(
      tester,
      boundary,
      'es/07_diagnostics_320dp_end.png',
    );

    await tester.pumpWidget(
      RepaintBoundary(
        key: boundary,
        child: MaterialApp(
          key: const ValueKey('narrow_model_pack_es_app'),
          debugShowCheckedModeBanner: false,
          theme: ThemeData(
            useMaterial3: true,
            brightness: Brightness.dark,
            fontFamily: 'NotoSansCJK',
          ),
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(context).copyWith(
              padding: const EdgeInsets.only(top: 40, bottom: 24),
              viewPadding: const EdgeInsets.only(top: 40, bottom: 24),
              textScaler: const TextScaler.linear(1.35),
            ),
            child: child!,
          ),
          home: BraunVoiceHome(
            key: const ValueKey('narrow_model_pack_es_home'),
            bridge: missingEsBridge,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(
      tester,
      boundary,
      'es/08_model_pack_narrow_320dp.png',
    );
  });

  testWidgets('Render Plan A modality icon & dedup model selection screenshots', (
    tester,
  ) async {
    tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
    tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
    addTearDown(() {
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    });
    await _loadRealFonts();
    tester.view.physicalSize = const Size(784, 1744); // 392x872 dp @ 2.0x
    tester.view.devicePixelRatio = 2.0;
    addTearDown(tester.view.reset);

    final boundary = GlobalKey();
    final theme = ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      fontFamily: 'NotoSansCJK',
    );
    const guide = DeviceModelGuideInfo(
      socModel: 'SM8750',
      hardware: 'qcom',
      board: 'sun',
      displaySocCode: 'SM8750',
      chipNameZh: '骁龙 8 至尊版',
      chipNameEn: 'Snapdragon 8 Elite',
      targetTag: 'qnn:v79',
      hexagonArch: 'v79',
      supportTier: 'verified',
      appVersionCode: 400,
    );

    // 1. Manage mode (onboarding: false) — Ming 3.0 installed & active (RTF 0.312 · 流畅),
    // mutual exclusion against Available (VoxCPM2 + 音乐生成).
    const mingSourceKey = 'bbpack:bellbird-ming-v79:sig_ming';
    final mingActiveStatus = const EngineStatus(
      ready: true,
      modelName: 'model.qtts',
      modelSourceKey: mingSourceKey,
      htpActive: true,
      modality: 'tts',
    );
    final catalogJson = File('assets/models.json').readAsStringSync();
    final manageBridge = FakeVoicePlatformBridge(
      systemDefaultTts: true,
      engineStatus: mingActiveStatus,
      deviceModelGuideInfo: guide,
    )
      ..remoteCatalogJson = catalogJson
      ..installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'bellbird-ming-v79',
          sizeBytes: 1844597714,
          sourceKey: mingSourceKey,
          packId: 'bellbird-ming-v79',
          modelId: 'ming_dense',
          modelFile: 'model.qtts',
          version: 'v1.0.0-beta.7',
          targetArch: 'v79',
          hasAccel: true,
          minAppVersionCode: 7,
          compatible: true,
          format: 'bbpack',
        ),
      ]
      ..modelBenchmarks = {
        ModelBenchmarkRecord.recordKey(mingSourceKey, 'model.qtts'):
            ModelBenchmarkRecord(
              modelKey: ModelBenchmarkRecord.recordKey(
                mingSourceKey,
                'model.qtts',
              ),
              modelName: 'model.qtts',
              modelSourceKey: mingSourceKey,
              rtf: 0.312,
              firstPcmMs: 280,
              htpActive: true,
              chipCode: 'SM8750',
              hexagonArch: 'v79',
              testedAtMs: 1734750000000,
            ),
      };

    await tester.pumpWidget(
      RepaintBoundary(
        key: boundary,
        child: MaterialApp(
          key: const ValueKey('plan_a_manage_app'),
          debugShowCheckedModeBanner: false,
          theme: theme,
          builder: _phone,
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: manageBridge,
              palette: MorandiPalette.slateMist,
              guide: guide,
              engineStatus: mingActiveStatus,
              onboarding: false,
              onOpenBenchmark: ({
                required modelName,
                required modelSourceKey,
                required engineStatus,
                required guide,
                initialRecord,
                initialTargetLocalFileStamp,
                onModelChanged,
              }) async {},
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('Ming 3.0 TTS 0.5B'), findsOneWidget);
    expect(find.text('RTF 0.312 ›'), findsOneWidget);
    expect(find.byKey(const Key('model_row_ming_dense')), findsNothing);
    expect(find.byKey(const Key('model_row_voxcpm2')), findsOneWidget);
    expect(find.text('音色克隆'), findsOneWidget);
    expect(find.textContaining('文字转语音'), findsNothing);
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(
      tester,
      boundary,
      'model_selection_manage_dedup.png',
    );

    // 2. Onboarding mode (onboarding: true) — VoxCPM2, Ming 3.0, and 音乐生成
    // with Braun modality icons & zero-redundancy subtitles.
    final onboardingBridge = FakeVoicePlatformBridge(
      systemDefaultTts: false,
      voices: const [],
      engineStatus: const EngineStatus(ready: false),
      deviceModelGuideInfo: guide,
    )..remoteCatalogJson = catalogJson;
    await tester.pumpWidget(
      RepaintBoundary(
        key: boundary,
        child: MaterialApp(
          key: const ValueKey('plan_a_onboarding_app'),
          debugShowCheckedModeBanner: false,
          theme: theme,
          builder: _phone,
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              backgroundColor: MorandiPalette.slateMist.surfaceBottom,
              body: DecoratedBox(
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    begin: const Alignment(-0.4, -1),
                    end: const Alignment(0.1, 1),
                    colors: [
                      MorandiPalette.slateMist.surfaceTop,
                      MorandiPalette.slateMist.surfaceBottom,
                    ],
                  ),
                ),
                child: SafeArea(
                  child: ModelSelectionPage(
                    bridge: onboardingBridge,
                    palette: MorandiPalette.slateMist,
                    guide: guide,
                    engineStatus: const EngineStatus(ready: false),
                    onboarding: true,
                    onRecheck: () async {},
                    onOpenSettings: () {},
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('model_row_voxcpm2')), findsOneWidget);
    expect(find.byKey(const Key('model_row_ming_dense')), findsOneWidget);
    expect(find.byKey(const Key('model_row_music_gen')), findsOneWidget);
    expect(find.text('音色克隆'), findsOneWidget);
    expect(find.textContaining('文字转语音'), findsNothing);
    expect(tester.takeException(), isNull);
    await _saveRepaintBoundary(
      tester,
      boundary,
      'model_selection_onboarding_icons.png',
    );
  });
}
