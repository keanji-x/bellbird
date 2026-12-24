import 'package:flutter/services.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:bellbird/core/platform/models/reading_setup.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/shell/braun_voice_home.dart';

import 'fake_voice_platform_bridge.dart';

Future<void> _open(WidgetTester tester, FakeVoicePlatformBridge fake) async {
  tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
  addTearDown(tester.platformDispatcher.clearLocaleTestValue);
  tester.view.physicalSize = const Size(784, 1744);
  tester.view.devicePixelRatio = 2;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
  await tester.pumpAndSettle();
}

Future<void> _tap(WidgetTester tester, String label) async {
  await tester.tap(find.text(label));
  await tester.pumpAndSettle();
}

Future<void> _resume(WidgetTester tester) async {
  tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
  tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
  await tester.pumpAndSettle();
}

void main() {
  testWidgets(
    'First launch needs consent, retry goes directly, confirmed once',
    (tester) async {
      final fake = FakeVoicePlatformBridge();
      await _open(tester, fake);
      await _tap(tester, '设为手机朗读引擎');
      await tester.tapAt(const Offset(30, 60));
      await tester.pumpAndSettle();
      expect(fake.openedTtsSettings, isFalse);
      await _tap(tester, '设为手机朗读引擎');
      await _tap(tester, '前往系统设置');
      expect(fake.openedTtsSettings, isTrue);
      expect(find.text('已设置'), findsNothing);
      await _resume(tester);
      fake.openedTtsSettings = false;
      await _tap(tester, '继续设置朗读引擎');
      expect(fake.openedTtsSettings, isTrue);
      fake.systemDefaultTts = true;
      await _resume(tester);
      expect(find.text('已设置'), findsOneWidget);
      await tester.pump(const Duration(seconds: 2));
      expect(find.text('已设置'), findsOneWidget);
      await tester.pump(const Duration(seconds: 1));
      await tester.pumpAndSettle();
      expect(find.text('已设置'), findsNothing);
      await _resume(tester);
      expect(find.text('已设置'), findsNothing);
      fake.systemDefaultTts = false;
      await _resume(tester);
      expect(find.text('设为手机朗读引擎'), findsOneWidget);
    },
  );

  testWidgets(
    'Manual route asks before opening general settings, failure is retryable',
    (tester) async {
      final fake = FakeVoicePlatformBridge()
        ..destination = SettingsDestination.manual;
      await _open(tester, fake);
      await _tap(tester, '设为手机朗读引擎');
      await _tap(tester, '前往系统设置');
      expect(find.text('搜索「文字转语音」'), findsOneWidget);
      expect(fake.openedGeneral, isFalse);
      fake.destination = SettingsDestination.failed;
      await _tap(tester, '打开系统设置首页');
      expect(fake.openedGeneral, isTrue);
      expect(find.text('无法打开设置'), findsOneWidget);
      fake.destination = SettingsDestination.tts;
      await _tap(tester, '重试');
      expect(fake.openedGeneral, isFalse);
      fake.systemDefaultTts = true;
      await _resume(tester);
      expect(find.text('已设置'), findsOneWidget);
      await tester.pump(const Duration(seconds: 4));
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'Unknown is distinct from cancellation and missing model suppresses success',
    (tester) async {
      final fake = FakeVoicePlatformBridge()..guideOpened = true;
      await _open(tester, fake);
      await _tap(tester, '设为手机朗读引擎');
      fake.systemDefaultTts = null;
      await _resume(tester);
      expect(find.text('继续设置朗读引擎'), findsNothing);
      fake.systemDefaultTts = true;
      fake.engineStatus = const EngineStatus(ready: false);
      await _tap(tester, '未能确认 · 重新检测');
      expect(find.text('已设置'), findsNothing);
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
    },
  );

  testWidgets(
    'Settings prioritize reading and allow reopening the guide without autostart support',
    (tester) async {
      final fake = FakeVoicePlatformBridge(systemDefaultTts: true)
        ..autoStartAvailable = false;
      await _open(tester, fake);
      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      expect(find.text('后台自启动'), findsNothing);
      expect(
        tester.getTopLeft(find.text('手机朗读引擎')).dy,
        lessThan(tester.getTopLeft(find.text('电池设置')).dy),
      );
      await _tap(tester, '查看设置步骤');
      await _tap(tester, '前往系统设置');
      await _resume(tester);
      expect(find.text('已设置'), findsNothing);
    },
  );
  testWidgets(
    'General settings can return to Bellbird with the engine selected',
    (tester) async {
      final fake = FakeVoicePlatformBridge()
        ..guideOpened = true
        ..destination = SettingsDestination.manual;
      await _open(tester, fake);
      await _tap(tester, '设为手机朗读引擎');
      fake.destination = SettingsDestination.general;
      await _tap(tester, '打开系统设置首页');
      expect(fake.openedGeneral, isTrue);
      expect(find.text('已设置'), findsNothing);
      fake.systemDefaultTts = true;
      await _resume(tester);
      expect(find.text('已设置'), findsOneWidget);
      await tester.pump(const Duration(seconds: 4));
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'Platform errors never become successful launches or negative status reads',
    (tester) async {
      const channel = MethodChannel('io.bellbird.tts/tts');
      final messenger = tester.binding.defaultBinaryMessenger;
      final bridge = AndroidVoicePlatformBridge();
      messenger.setMockMethodCallHandler(channel, (call) async {
        throw PlatformException(code: 'unavailable');
      });
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
      expect((await bridge.readingSetup()).enabled, isNull);
      expect(await bridge.openTtsSettings(), SettingsDestination.failed);
      messenger.setMockMethodCallHandler(channel, (call) async {
        if (call.method == 'readingSetup') {
          return {'enabled': true, 'opened': true, 'autoStart': false};
        }
        return call.arguments['general'] == true ? 'general' : 'tts';
      });
      expect((await bridge.readingSetup()).enabled, isTrue);
      expect(await bridge.openTtsSettings(), SettingsDestination.tts);
      expect(
        await bridge.openTtsSettings(general: true),
        SettingsDestination.general,
      );
    },
  );
}
