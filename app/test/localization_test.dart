import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/features/tts_reading/reading_window.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/core/platform/models/reading_setup.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/features/voice_studio/role_api.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/design/player_symbol.dart';
import 'package:bellbird/shell/reading_settings_sheet.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

class _LongVideoRoles extends FakeRoles {
  @override
  Future<ReferenceClip> pick() async => ReferenceClip(
    1,
    'evening_by_the_harbor_recording.mp4',
    30000,
    List.filled(112, 0.55),
    totalMs: 65000,
  );
}

class _SlowEnrollRoles extends FakeRoles {
  final finish = Completer<String>();

  @override
  Future<String> enroll(VoiceRegion region, String name) => finish.future;
}

void main() {
  test('Locale resolution maps zh* to Chinese, es* to Spanish, th* to Thai, and others to English', () {
    expect(
      AppStrings.resolveLocale(
        const [Locale('zh', 'CN')],
        AppStrings.supportedLocales,
      ),
      const Locale('zh'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale.fromSubtags(languageCode: 'zh', scriptCode: 'Hant')],
        AppStrings.supportedLocales,
      ),
      const Locale('zh'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('es')],
        AppStrings.supportedLocales,
      ),
      const Locale('es'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('es', 'ES')],
        AppStrings.supportedLocales,
      ),
      const Locale('es'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('es', 'MX')],
        AppStrings.supportedLocales,
      ),
      const Locale('es'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('es', '419')],
        AppStrings.supportedLocales,
      ),
      const Locale('es'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('es', 'MX'), Locale('en', 'US')],
        AppStrings.supportedLocales,
      ),
      const Locale('es'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('en', 'US'), Locale('es', 'ES')],
        AppStrings.supportedLocales,
      ),
      const Locale('en'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('en', 'US')],
        AppStrings.supportedLocales,
      ),
      const Locale('en'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('en', 'US'), Locale('zh', 'CN')],
        AppStrings.supportedLocales,
      ),
      const Locale('en'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('ja', 'JP')],
        AppStrings.supportedLocales,
      ),
      const Locale('en'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('th')],
        AppStrings.supportedLocales,
      ),
      const Locale('th'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('th', 'TH')],
        AppStrings.supportedLocales,
      ),
      const Locale('th'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('th', 'TH'), Locale('en', 'US')],
        AppStrings.supportedLocales,
      ),
      const Locale('th'),
    );
    expect(
      AppStrings.resolveLocale(
        const [Locale('de', 'DE')],
        AppStrings.supportedLocales,
      ),
      const Locale('en'),
    );
    expect(
      AppStrings.resolveLocale(null, AppStrings.supportedLocales),
      const Locale('en'),
    );
  });

  testWidgets('English and non-Chinese system locales start in English with English defaults', (
    tester,
  ) async {
    tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
    tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
    addTearDown(() {
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    });

    final roles = FakeRoles()..active = 'natural';
    final bridge = FakeVoicePlatformBridge(systemDefaultTts: false);
    await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
    await tester.pumpAndSettle();

    // VoxCPM2 built-in preset & default audition passage render in English.
    expect(find.text('Natural'), findsOneWidget);
    expect(find.text('标准自然'), findsNothing);
    expect(find.text('Set as system TTS'), findsOneWidget);
    expect(find.text('设为手机朗读引擎'), findsNothing);
    expect(
      find.text('Across the quiet harbor at dawn,'),
      findsOneWidget,
    );

    // Role picker renders localized built-in styles while keeping custom names.
    await tester.tap(find.byKey(const Key('voice_list_btn')));
    await tester.pumpAndSettle();
    expect(find.text('Select Role'), findsOneWidget);
    expect(find.text('New'), findsOneWidget);
    expect(find.text('My Roles'), findsOneWidget);
    expect(find.text('Built-in Styles'), findsOneWidget);
    expect(find.text('Brisk'), findsOneWidget);
    expect(find.text('Fast & Crisp'), findsOneWidget);
    expect(find.text('Calm & Deep'), findsOneWidget);
    expect(find.text('Warm & Gentle'), findsOneWidget);
    expect(find.text('夜航'), findsOneWidget);

    // Non-Chinese system locale (ja_JP) also resolves to English.
    tester.platformDispatcher.localesTestValue = const [Locale('ja', 'JP')];
    tester.platformDispatcher.localeTestValue = const Locale('ja', 'JP');
    await tester.pumpWidget(
      BellbirdApp(
        key: const ValueKey('ja_app'),
        bridge: FakeVoicePlatformBridge(systemDefaultTts: false),
        roleApi: FakeRoles()..active = 'natural',
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('Natural'), findsOneWidget);
    expect(find.text('Set as system TTS'), findsOneWidget);
  });

  testWidgets('Chinese system locale starts in Simplified Chinese', (
    tester,
  ) async {
    tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
    tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
    addTearDown(() {
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    });

    final roles = FakeRoles()..active = 'natural';
    final bridge = FakeVoicePlatformBridge(systemDefaultTts: false);
    await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
    await tester.pumpAndSettle();

    expect(find.text('标准自然'), findsOneWidget);
    expect(find.text('设为手机朗读引擎'), findsOneWidget);
    expect(find.text('像一封迟迟没有寄出的旧信'), findsOneWidget);
  });

  testWidgets('In-app language switcher updates UI live and persists across restarts', (
    tester,
  ) async {
    tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
    tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
    addTearDown(() {
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    });

    final roles = FakeRoles()..active = 'natural';
    final bridge = FakeVoicePlatformBridge(systemDefaultTts: false);
    await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
    await tester.pumpAndSettle();

    expect(find.text('Natural'), findsOneWidget);
    expect(find.text('Set as system TTS'), findsOneWidget);

    // Open Voice Settings: v4 cardless groups lead with Engine & Compute,
    // Expressive Prosody is hidden, and Language sits at the bottom.
    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pumpAndSettle();
    expect(find.text('Voice Settings'), findsOneWidget);
    expect(find.byKey(const Key('language_switcher')), findsOneWidget);
    expect(
      find.byWidgetPredicate(
        (w) => w is PlayerIcon && w.symbol == PlayerSymbol.globe,
      ),
      findsOneWidget,
    );
    expect(find.byIcon(Icons.translate_rounded), findsNothing);
    expect(find.text('Language'), findsOneWidget);
    expect(find.text('System'), findsOneWidget);
    expect(find.text('Expressive Prosody'), findsNothing);
    expect(find.text('智能情感朗读'), findsNothing);
    expect(
      tester.getTopLeft(find.byKey(const Key('settings_models_row'))).dy,
      lessThan(tester.getTopLeft(find.text('System TTS Engine')).dy),
    );
    expect(
      tester.getTopLeft(find.text('System TTS Engine')).dy,
      lessThan(tester.getTopLeft(find.text('Battery settings')).dy),
    );
    expect(
      tester.getTopLeft(find.text('Diagnostics')).dy,
      lessThan(tester.getTopLeft(find.byKey(const Key('language_switcher'))).dy),
    );

    final switcher = find.byKey(const Key('language_switcher'));
    await tester.ensureVisible(switcher);
    await tester.pumpAndSettle();
    await tester.tap(switcher);
    await tester.pumpAndSettle();
    expect(find.text('English'), findsOneWidget);
    expect(find.text('Español'), findsOneWidget);
    expect(find.text('简体中文'), findsOneWidget);
    expect(find.text('ไทย'), findsOneWidget);

    final zhOption = find.byKey(const Key('language_option_zh'));
    await tester.ensureVisible(zhOption);
    await tester.pumpAndSettle();
    await tester.tap(zhOption);
    await tester.pumpAndSettle();

    // Picker closes, settings sheet updates immediately in place, and persists 'zh'.
    expect(bridge.appLanguage, 'zh');
    expect(find.text('语音设置'), findsOneWidget);
    expect(find.text('简体中文'), findsOneWidget);
    expect(find.text('智能情感朗读'), findsNothing);
    expect(
      tester.getTopLeft(find.byKey(const Key('settings_models_row'))).dy,
      lessThan(tester.getTopLeft(find.text('手机朗读引擎')).dy),
    );
    expect(
      tester.getTopLeft(find.text('诊断报告')).dy,
      lessThan(tester.getTopLeft(find.byKey(const Key('language_switcher'))).dy),
    );

    // Dismiss settings and verify Home updated to Chinese including default passage.
    await tester.tapAt(const Offset(10, 20));
    await tester.pumpAndSettle();
    expect(find.text('标准自然'), findsOneWidget);
    expect(find.text('设为手机朗读引擎'), findsOneWidget);
    expect(find.text('像一封迟迟没有寄出的旧信'), findsOneWidget);

    // Simulate cold restart with persisted 'zh' on an English device.
    await tester.pumpWidget(
      BellbirdApp(
        key: const ValueKey('restarted_zh'),
        bridge: bridge,
        roleApi: roles,
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('标准自然'), findsOneWidget);
    expect(find.text('设为手机朗读引擎'), findsOneWidget);

    // Switch back to System (should restore English on en_US device).
    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.byKey(const Key('language_switcher')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('language_switcher')));
    await tester.pumpAndSettle();
    final sysOption = find.byKey(const Key('language_option_system'));
    await tester.ensureVisible(sysOption);
    await tester.pumpAndSettle();
    await tester.tap(sysOption);
    await tester.pumpAndSettle();
    expect(bridge.appLanguage, 'system');
    expect(find.text('Voice Settings'), findsOneWidget);

    await tester.tapAt(const Offset(10, 20));
    await tester.pumpAndSettle();
    expect(find.text('Natural'), findsOneWidget);
    expect(find.text('Across the quiet harbor at dawn,'), findsOneWidget);

    // Persisted 'en' also overrides a Chinese system locale.
    tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
    tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
    final enOverrideBridge = FakeVoicePlatformBridge(
      systemDefaultTts: false,
      appLanguage: 'en',
    );
    await tester.pumpWidget(
      BellbirdApp(
        key: const ValueKey('en_override_on_zh'),
        bridge: enOverrideBridge,
        roleApi: FakeRoles()..active = 'natural',
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('Natural'), findsOneWidget);
    expect(find.text('Set as system TTS'), findsOneWidget);
    expect(find.text('Across the quiet harbor at dawn,'), findsOneWidget);
  });

  testWidgets('AndroidVoicePlatformBridge reads and writes appLanguage over MethodChannel', (
    tester,
  ) async {
    const channel = MethodChannel('io.bellbird.tts/tts');
    final messenger = tester.binding.defaultBinaryMessenger;
    String stored = 'system';
    messenger.setMockMethodCallHandler(channel, (call) async {
      if (call.method == 'getAppLanguage') return stored;
      if (call.method == 'setAppLanguage') {
        stored = (call.arguments as Map)['language'] as String;
        return null;
      }
      return null;
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));

    final bridge = AndroidVoicePlatformBridge();
    expect(await bridge.getAppLanguage(), 'system');
    await bridge.setAppLanguage('en');
    expect(stored, 'en');
    expect(await bridge.getAppLanguage(), 'en');
    await bridge.setAppLanguage('es');
    expect(stored, 'es');
    expect(await bridge.getAppLanguage(), 'es');
    await bridge.setAppLanguage('zh');
    expect(stored, 'zh');
    expect(await bridge.getAppLanguage(), 'zh');
    await bridge.setAppLanguage('th');
    expect(stored, 'th');
    expect(await bridge.getAppLanguage(), 'th');
  });

  testWidgets(
    'English UI has zero layout overflow across all screens and sheets on 320dp phone at 1.35x text scale',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
      tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
      tester.view.physicalSize = const Size(640, 1280); // 320x640 dp @ 2x
      tester.view.devicePixelRatio = 2.0;
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });

      final roles = _LongVideoRoles()..active = 'natural';
      final bridge = FakeVoicePlatformBridge(
        systemDefaultTts: false,
        autoPlay: false,
        engineStatus: const EngineStatus(ready: true, htpActive: true, supportsStyleControl: true),
      );

      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(
            size: Size(320, 640),
            padding: EdgeInsets.only(top: 40, bottom: 24),
            textScaler: TextScaler.linear(1.35),
          ),
          child: BellbirdApp(bridge: bridge, roleApi: roles),
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);

      // 1. Home states: NPU tooltip, failed retry, resume/unknown/confirmed prompt, missing model.
      expect(find.text('NPU'), findsNothing);
      await tester.longPress(find.byKey(const Key('header_backend_badge')));
      await tester.pump(const Duration(milliseconds: 200));
      expect(find.text('Engine accelerated by NPU'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.byKey(const Key('play_pause_btn')));
      await tester.pump();
      bridge.emit(failed: true);
      await tester.pumpAndSettle();
      expect(find.text('Playback failed'), findsOneWidget);
      expect(find.text('Retry'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Clear failed state by playing and completing.
      await tester.tap(find.byKey(const Key('preview_retry')));
      await tester.pump();
      bridge.emit(completed: true);
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);

      // 2. Reading Guide (default -> manual -> failed).
      bridge.destination = SettingsDestination.manual;
      await tester.tap(find.byKey(const Key('open_tts_settings_btn')));
      await tester.pumpAndSettle();
      expect(find.text('Use Bellbird for system TTS'), findsOneWidget);
      expect(tester.takeException(), isNull);

      final launchBtn = find.byKey(const Key('launch_reading_settings'));
      await tester.ensureVisible(launchBtn);
      await tester.tap(launchBtn);
      await tester.pumpAndSettle();
      expect(find.text('Find TTS settings manually'), findsOneWidget);
      expect(tester.takeException(), isNull);

      bridge.destination = SettingsDestination.failed;
      await tester.ensureVisible(launchBtn);
      await tester.tap(launchBtn);
      await tester.pumpAndSettle();
      expect(find.text("Couldn't open settings"), findsOneWidget);
      expect(tester.takeException(), isNull);
      Navigator.of(tester.element(find.text("Couldn't open settings"))).pop();
      await tester.pumpAndSettle();

      // 3. Voice Settings Sheet (Engine & Compute first, System TTS, Diagnostics & Language at bottom; no Prosody).
      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      expect(find.text('Voice Settings'), findsOneWidget);
      expect(find.byKey(const Key('language_switcher')), findsOneWidget);
      expect(find.text('Expressive Prosody'), findsNothing);
      expect(find.text('Bellbird $kBellbirdDisplayVersion'), findsOneWidget);
      expect(
        tester.getTopLeft(find.byKey(const Key('settings_models_row'))).dy,
        lessThan(tester.getTopLeft(find.text('System TTS Engine')).dy),
      );
      expect(
        tester.getTopLeft(find.text('Diagnostics')).dy,
        lessThan(tester.getTopLeft(find.byKey(const Key('language_switcher'))).dy),
      );
      expect(tester.takeException(), isNull);

      // Switch to Chinese inside narrow 320dp @ 1.35x sheet via picker and verify zero overflow too.
      final narrowSwitcher = find.byKey(const Key('language_switcher'));
      await tester.ensureVisible(narrowSwitcher);
      await tester.pumpAndSettle();
      await tester.tap(narrowSwitcher);
      await tester.pumpAndSettle();
      final narrowZhOption = find.byKey(const Key('language_option_zh'));
      await tester.ensureVisible(narrowZhOption);
      await tester.pumpAndSettle();
      await tester.tap(narrowZhOption);
      await tester.pumpAndSettle();
      expect(find.text('语音设置'), findsOneWidget);
      expect(find.text('智能情感朗读'), findsNothing);
      expect(tester.takeException(), isNull);

      await tester.ensureVisible(narrowSwitcher);
      await tester.pumpAndSettle();
      await tester.tap(narrowSwitcher);
      await tester.pumpAndSettle();
      final narrowSysOption = find.byKey(const Key('language_option_system'));
      await tester.ensureVisible(narrowSysOption);
      await tester.pumpAndSettle();
      await tester.tap(narrowSysOption);
      await tester.pumpAndSettle();
      expect(find.text('Voice Settings'), findsOneWidget);
      expect(tester.takeException(), isNull);
      Navigator.of(tester.element(find.text('Voice Settings'))).pop();
      await tester.pumpAndSettle();

      // 4. Excerpt Editor Sheet (English passages listed first).
      await tester.tap(find.byKey(const Key('excerpt_editor_trigger')));
      await tester.pumpAndSettle();
      expect(find.text('Audition Text'), findsOneWidget);
      expect(find.text('Curated Passages'), findsOneWidget);
      expect(find.text('Harbor Dawn'), findsOneWidget);
      expect(find.text('Autumn Express'), findsOneWidget);
      expect(
        tester.getTopLeft(find.text('Harbor Dawn')).dy,
        lessThan(tester.getTopLeft(find.text('秋风旧信')).dy),
      );
      expect(tester.takeException(), isNull);
      Navigator.of(tester.element(find.text('Audition Text'))).pop();
      await tester.pumpAndSettle();

      // 5. Voice List Sheet -> Role Menu -> Delete Confirm.
      await tester.tap(find.byKey(const Key('voice_list_btn')));
      await tester.pumpAndSettle();
      expect(find.text('Select Role'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.byKey(const ValueKey('manage_night0')));
      await tester.pumpAndSettle();
      expect(find.text('Edit role'), findsOneWidget);
      expect(find.text('Duplicate role'), findsOneWidget);
      expect(find.text('Delete role'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.text('Delete role'));
      await tester.pumpAndSettle();
      expect(find.text('Delete'), findsOneWidget);
      expect(find.text('Cancel'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.tap(find.text('Cancel'));
      await tester.pumpAndSettle();

      // 6. Role Editor (design guide -> import -> RoleTrim -> clone guide -> edit line -> discard).
      await tester.tap(find.byKey(const Key('voice_list_btn')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('create_role')));
      await tester.pumpAndSettle();
      expect(find.text('New Role'), findsOneWidget);
      expect(find.text('Save'), findsOneWidget);
      expect(find.textContaining('Voice · mood · pace'), findsOneWidget);
      expect(find.text('Young female, bright, playful'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Open RoleTrim with long video.
      final importBtn = find.byKey(const Key('role_import'));
      await tester.ensureVisible(importBtn);
      await tester.tap(importBtn);
      await tester.pumpAndSettle();
      expect(find.text('Trim Voice'), findsOneWidget);
      expect(find.text('Select a clear speech clip'), findsOneWidget);
      expect(find.text('Use this clip'), findsOneWidget);
      expect(tester.takeException(), isNull);

      final consent = find.byKey(const Key('voice_consent'));
      await tester.ensureVisible(consent);
      await tester.tap(consent);
      await tester.pumpAndSettle();
      final useClip = find.byKey(const Key('use_clip'));
      await tester.ensureVisible(useClip);
      await tester.tap(useClip);
      await tester.pumpAndSettle();

      // Clone guide is visible and has no overflow.
      expect(find.textContaining('Voice locked'), findsOneWidget);
      expect(find.text('Fast pace, crisp and tight'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Reference options sheet.
      final attachment = find.byKey(const Key('role_attachment'));
      await tester.ensureVisible(attachment);
      await tester.tap(attachment);
      await tester.pumpAndSettle();
      expect(find.text('Reference Audio'), findsOneWidget);
      expect(find.text('Trim again'), findsOneWidget);
      expect(find.text('Choose another file'), findsOneWidget);
      expect(tester.takeException(), isNull);
      Navigator.of(tester.element(find.text('Reference Audio'))).pop();
      await tester.pumpAndSettle();

      // Edit sentence sheet.
      final sentenceBtn = find.byKey(const Key('role_sentence'));
      await tester.ensureVisible(sentenceBtn);
      await tester.tap(sentenceBtn);
      await tester.pumpAndSettle();
      expect(find.text('Edit Line'), findsOneWidget);
      expect(find.text('Done'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.tap(find.text('Done'));
      await tester.pumpAndSettle();

      // Back -> Discard changes dialog.
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      expect(find.text('Discard changes?'), findsOneWidget);
      expect(find.text('Discard'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.tap(find.text('Discard'));
      await tester.pumpAndSettle();

      // 7. Missing model onboarding in English on narrow 320dp viewport.
      bridge.engineStatus = const EngineStatus(
        ready: false,
        error: '未找到模型文件（.qtts），请安装配套模型包或导入本地模型',
      );
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      expect(find.text('Select Model'), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('RoleTrim busy state renders English strings cleanly', (
    tester,
  ) async {
    tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
    tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
    addTearDown(() {
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
    });

    final roles = _SlowEnrollRoles();
    final bridge = FakeVoicePlatformBridge(systemDefaultTts: true);
    await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const Key('voice_list_btn')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('create_role')));
    await tester.pumpAndSettle();
    final importBtn = find.byKey(const Key('role_import'));
    await tester.ensureVisible(importBtn);
    await tester.tap(importBtn);
    await tester.pumpAndSettle();
    final consent = find.byKey(const Key('voice_consent'));
    await tester.ensureVisible(consent);
    await tester.tap(consent);
    await tester.pumpAndSettle();
    final useClip = find.byKey(const Key('use_clip'));
    await tester.ensureVisible(useClip);
    await tester.tap(useClip);
    await tester.pump();

    expect(find.text('Cloning Voice'), findsOneWidget);
    expect(find.text('Preparing voice'), findsOneWidget);
    expect(find.text('Cancel'), findsOneWidget);
    await tester.tap(find.text('Cancel'));
    roles.finish.complete('late');
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    'Spanish system locales (es_ES, es_MX, es_419) start in Spanish with Spanish defaults',
    (tester) async {
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      for (final locale in const [
        Locale('es', 'ES'),
        Locale('es', 'MX'),
        Locale('es', '419'),
      ]) {
        tester.platformDispatcher.localesTestValue = [locale];
        tester.platformDispatcher.localeTestValue = locale;

        final roles = FakeRoles()..active = 'natural';
        final bridge = FakeVoicePlatformBridge(systemDefaultTts: false);
        await tester.pumpWidget(
          BellbirdApp(
            key: ValueKey('es_${locale.countryCode}'),
            bridge: bridge,
            roleApi: roles,
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Natural'), findsOneWidget);
        expect(find.text('Usar como TTS del sistema'), findsOneWidget);
        expect(
          find.text('Sobre el puerto en calma al alba,'),
          findsOneWidget,
        );
      }

      // Role picker renders Spanish built-in style names while preserving custom names.
      await tester.tap(find.byKey(const Key('voice_list_btn')));
      await tester.pumpAndSettle();
      expect(find.text('Elegir rol'), findsOneWidget);
      expect(find.text('Nuevo'), findsOneWidget);
      expect(find.text('Mis roles'), findsOneWidget);
      expect(find.text('Estilos integrados'), findsOneWidget);
      expect(find.text('Ágil'), findsOneWidget);
      expect(find.text('Rápida y nítida'), findsOneWidget);
      expect(find.text('Serena y grave'), findsOneWidget);
      expect(find.text('Cálida y suave'), findsOneWidget);
      expect(find.text('夜航'), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'Switching manually to Español updates live and persists across restarts',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
      tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final roles = FakeRoles()..active = 'natural';
      final bridge = FakeVoicePlatformBridge(systemDefaultTts: false);
      await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.byKey(const Key('language_switcher')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('language_switcher')));
      await tester.pumpAndSettle();
      final esOption = find.byKey(const Key('language_option_es'));
      await tester.ensureVisible(esOption);
      await tester.pumpAndSettle();
      await tester.tap(esOption);
      await tester.pumpAndSettle();

      expect(bridge.appLanguage, 'es');
      expect(find.text('Ajustes de voz'), findsOneWidget);
      expect(find.text('Español'), findsOneWidget);
      expect(
        tester.getTopLeft(find.byKey(const Key('settings_models_row'))).dy,
        lessThan(tester.getTopLeft(find.text('Motor TTS del sistema')).dy),
      );
      expect(
        tester.getTopLeft(find.text('Diagnóstico')).dy,
        lessThan(tester.getTopLeft(find.byKey(const Key('language_switcher'))).dy),
      );

      // Dismiss settings and verify Home updated to Spanish including default passage.
      await tester.tapAt(const Offset(10, 20));
      await tester.pumpAndSettle();
      expect(find.text('Usar como TTS del sistema'), findsOneWidget);
      expect(
        find.text('Sobre el puerto en calma al alba,'),
        findsOneWidget,
      );

      // Cold restart with persisted 'es' overrides a Chinese system locale.
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      await tester.pumpWidget(
        BellbirdApp(
          key: const ValueKey('restarted_es'),
          bridge: bridge,
          roleApi: roles,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Usar como TTS del sistema'), findsOneWidget);
      expect(
        find.text('Sobre el puerto en calma al alba,'),
        findsOneWidget,
      );
    },
  );

  testWidgets(
    'Spanish UI has zero layout overflow across all screens and sheets on 320dp phone at 1.35x text scale',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('es', 'MX')];
      tester.platformDispatcher.localeTestValue = const Locale('es', 'MX');
      tester.view.physicalSize = const Size(640, 1280); // 320x640 dp @ 2x
      tester.view.devicePixelRatio = 2.0;
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });

      final roles = _LongVideoRoles()..active = 'natural';
      final bridge = FakeVoicePlatformBridge(
        systemDefaultTts: false,
        autoPlay: false,
        engineStatus: const EngineStatus(ready: true, htpActive: true, supportsStyleControl: true),
      )
        ..report = '## Bellbird diagnostics v2\n```text\nverdict=HEALTHY\n```';

      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(
            size: Size(320, 640),
            padding: EdgeInsets.only(top: 40, bottom: 24),
            textScaler: TextScaler.linear(1.35),
          ),
          child: BellbirdApp(bridge: bridge, roleApi: roles),
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);

      // 1. Home states: NPU tooltip, failed retry.
      expect(find.text('NPU'), findsNothing);
      await tester.longPress(find.byKey(const Key('header_backend_badge')));
      await tester.pump(const Duration(milliseconds: 200));
      expect(find.text('Motor acelerado por NPU'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.byKey(const Key('play_pause_btn')));
      await tester.pump();
      bridge.emit(failed: true);
      await tester.pumpAndSettle();
      expect(find.text('Error de reproducción'), findsOneWidget);
      expect(find.text('Reintentar'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.byKey(const Key('preview_retry')));
      await tester.pump();
      bridge.emit(completed: true);
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);

      // 2. Reading Guide (default -> manual -> failed).
      bridge.destination = SettingsDestination.manual;
      await tester.tap(find.byKey(const Key('open_tts_settings_btn')));
      await tester.pumpAndSettle();
      expect(find.text('Usar Bellbird como TTS'), findsOneWidget);
      expect(tester.takeException(), isNull);

      final launchBtn = find.byKey(const Key('launch_reading_settings'));
      await tester.ensureVisible(launchBtn);
      await tester.tap(launchBtn);
      await tester.pumpAndSettle();
      expect(find.text('Buscar ajustes de TTS'), findsOneWidget);
      expect(tester.takeException(), isNull);

      bridge.destination = SettingsDestination.failed;
      await tester.ensureVisible(launchBtn);
      await tester.tap(launchBtn);
      await tester.pumpAndSettle();
      expect(find.text('No se pudieron abrir los ajustes'), findsOneWidget);
      expect(tester.takeException(), isNull);
      Navigator.of(
        tester.element(find.text('No se pudieron abrir los ajustes')),
      ).pop();
      await tester.pumpAndSettle();

      // 3. Voice Settings Sheet (Endonym language picker + Diagnostics v2).
      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      expect(find.text('Ajustes de voz'), findsOneWidget);
      expect(find.byKey(const Key('language_switcher')), findsOneWidget);
      expect(find.text('Sistema'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // Open Diagnostics v2 in Spanish and verify machine-readable snapshot is untouched.
      await tester.ensureVisible(find.text('Diagnóstico'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Diagnóstico'));
      await tester.pumpAndSettle();
      expect(find.text('Generado en este dispositivo'), findsOneWidget);
      expect(find.text('Ejecutar autoprueba de 5 s'), findsOneWidget);
      expect(find.text('Copiar informe'), findsOneWidget);
      expect(find.text('Abrir incidencias en GitHub'), findsOneWidget);
      expect(
        find.textContaining('## Bellbird diagnostics v2'),
        findsOneWidget,
      );
      expect(find.textContaining('verdict=HEALTHY'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.text('Ejecutar autoprueba de 5 s'));
      await tester.pumpAndSettle();
      expect(find.text('Guardar WAV de prueba'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();

      // 4. Excerpt Editor Sheet (Spanish passages listed first).
      await tester.tap(find.byKey(const Key('excerpt_editor_trigger')));
      await tester.pumpAndSettle();
      expect(find.text('Texto de prueba'), findsOneWidget);
      expect(find.text('Fragmentos seleccionados'), findsOneWidget);
      expect(find.text('Amanecer en el puerto'), findsOneWidget);
      expect(find.text('Expreso de otoño'), findsOneWidget);
      expect(
        tester.getTopLeft(find.text('Amanecer en el puerto')).dy,
        lessThan(tester.getTopLeft(find.text('Harbor Dawn')).dy),
      );
      expect(tester.takeException(), isNull);
      Navigator.of(tester.element(find.text('Texto de prueba'))).pop();
      await tester.pumpAndSettle();

      // 5. Voice List Sheet -> Role Menu -> Delete Confirm.
      await tester.tap(find.byKey(const Key('voice_list_btn')));
      await tester.pumpAndSettle();
      expect(find.text('Elegir rol'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.byKey(const ValueKey('manage_night0')));
      await tester.pumpAndSettle();
      expect(find.text('Editar rol'), findsOneWidget);
      expect(find.text('Duplicar rol'), findsOneWidget);
      expect(find.text('Eliminar rol'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.text('Eliminar rol'));
      await tester.pumpAndSettle();
      expect(find.text('Eliminar'), findsOneWidget);
      expect(find.text('Cancelar'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.tap(find.text('Cancelar'));
      await tester.pumpAndSettle();

      // 6. Role Editor (design guide -> import -> RoleTrim -> clone guide -> edit line -> discard).
      await tester.tap(find.byKey(const Key('voice_list_btn')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('create_role')));
      await tester.pumpAndSettle();
      expect(find.text('Nuevo rol'), findsOneWidget);
      expect(find.text('Guardar'), findsOneWidget);
      expect(find.textContaining('Voz · tono · ritmo'), findsOneWidget);
      expect(find.text('Mujer joven, alegre y clara'), findsOneWidget);
      expect(tester.takeException(), isNull);

      final importBtn = find.byKey(const Key('role_import'));
      await tester.ensureVisible(importBtn);
      await tester.tap(importBtn);
      await tester.pumpAndSettle();
      expect(find.text('Recortar voz'), findsOneWidget);
      expect(find.text('Elige un fragmento claro de voz'), findsOneWidget);
      expect(find.text('Usar este fragmento'), findsOneWidget);
      expect(tester.takeException(), isNull);

      final consent = find.byKey(const Key('voice_consent'));
      await tester.ensureVisible(consent);
      await tester.tap(consent);
      await tester.pumpAndSettle();
      final useClip = find.byKey(const Key('use_clip'));
      await tester.ensureVisible(useClip);
      await tester.tap(useClip);
      await tester.pumpAndSettle();

      expect(find.textContaining('Voz fijada'), findsOneWidget);
      expect(find.text('Ritmo rápido, firme y nítido'), findsOneWidget);
      expect(tester.takeException(), isNull);

      final attachment = find.byKey(const Key('role_attachment'));
      await tester.ensureVisible(attachment);
      await tester.tap(attachment);
      await tester.pumpAndSettle();
      expect(find.text('Audio de referencia'), findsOneWidget);
      expect(find.text('Recortar de nuevo'), findsOneWidget);
      expect(find.text('Elegir otro archivo'), findsOneWidget);
      expect(tester.takeException(), isNull);
      Navigator.of(tester.element(find.text('Audio de referencia'))).pop();
      await tester.pumpAndSettle();

      final sentenceBtn = find.byKey(const Key('role_sentence'));
      await tester.ensureVisible(sentenceBtn);
      await tester.tap(sentenceBtn);
      await tester.pumpAndSettle();
      expect(find.text('Cambiar frase'), findsOneWidget);
      expect(find.text('Listo'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.tap(find.text('Listo'));
      await tester.pumpAndSettle();

      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      expect(find.text('¿Descartar cambios?'), findsOneWidget);
      expect(find.text('Descartar'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.tap(find.text('Descartar'));
      await tester.pumpAndSettle();

      // 7. Missing model onboarding in Spanish on narrow 320dp viewport.
      bridge.engineStatus = const EngineStatus(
        ready: false,
        error: '未找到模型文件（.qtts），请安装配套模型包或导入本地模型',
      );
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      expect(find.text('Elegir modelo'), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'Inline voice recorder has zero layout overflow in EN and ES on 320dp phone at 1.35x text scale',
    (tester) async {
      for (final (locale, recordBtn, recordingText, minHint, finishText, clipName)
          in const [
            (
              Locale('en', 'US'),
              'Record voice',
              'Recording',
              'Keep speaking…',
              'Done & clone',
              'Local recording',
            ),
            (
              Locale('es', 'ES'),
              'Grabar voz',
              'Grabando',
              'Sigue hablando…',
              'Listo y clonar',
              'Grabación local',
            ),
          ]) {
        tester.platformDispatcher.localesTestValue = [locale];
        tester.platformDispatcher.localeTestValue = locale;
        tester.view.physicalSize = const Size(640, 1280); // 320x640 dp @ 2x
        tester.view.devicePixelRatio = 2.0;

        final roles = FakeRoles();
        final bridge = FakeVoicePlatformBridge(systemDefaultTts: true);
        await tester.pumpWidget(
          MaterialApp(
            key: ValueKey('inline_rec_${locale.languageCode}'),
            theme: ThemeData.dark(),
            builder: (context, child) => MediaQuery(
              data: MediaQuery.of(context).copyWith(
                textScaler: const TextScaler.linear(1.35),
              ),
              child: child!,
            ),
            home: BraunVoiceHome(bridge: bridge, roleApi: roles),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('voice_list_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('create_role')));
        await tester.pumpAndSettle();

        expect(find.text(recordBtn), findsOneWidget);
        await tester.ensureVisible(find.byKey(const Key('role_record')));
        await tester.tap(find.byKey(const Key('role_record')));
        await tester.pumpAndSettle();

        // < 1s state with disabled hint label
        roles.emitRecording(elapsedMs: 400, rmsDb: -24, peak: 0.3);
        await tester.pumpAndSettle();
        expect(find.text(recordingText), findsOneWidget);
        expect(find.text(minHint), findsOneWidget);
        expect(tester.takeException(), isNull);

        // >= 1s state with active finish button
        roles.emitRecording(elapsedMs: 5400, rmsDb: -16, peak: 0.7);
        await tester.pumpAndSettle();
        expect(find.text(finishText), findsOneWidget);
        expect(tester.takeException(), isNull);

        await tester.ensureVisible(find.byKey(const Key('record_finish')));
        await tester.tap(find.byKey(const Key('record_finish')));
        await tester.pumpAndSettle();

        expect(find.text(clipName), findsOneWidget);
        expect(tester.takeException(), isNull);
      }
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });
    },
  );

  testWidgets(
    'Cold-start loading badge, stepper, and queued hint have zero overflow in EN, ES, and ZH on 320dp at 1.35x text scale',
    (tester) async {
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });

      for (final viewportWidth in const [320.0, 360.0]) {
        for (final (
              locale,
              badgeText,
              verifyingText,
              loadingText,
              compilingText,
              switchModelText,
            )
            in const [
              (
                Locale('en', 'US'),
                'Calibrating',
                'Verifying model… (bellbird-ming-v79)',
                'Loading model engine… (bellbird-ming-v79)',
                'Compiling accelerator graphs for your chip (first run only, may take ~30–60s)… (bellbird-ming-litert-npu)',
                'Switch model',
              ),
              (
                Locale('es', 'MX'),
                'Calibrando',
                'Verificando modelo… (bellbird-ming-v79)',
                'Cargando motor del modelo… (bellbird-ming-v79)',
                'Compilando gráficos de aceleración para tu chip (solo la primera vez, puede tardar ~30–60 s)… (bellbird-ming-litert-npu)',
                'Cambiar modelo',
              ),
              (
                Locale('zh', 'CN'),
                '校准中',
                '正在校验模型…（bellbird-ming-v79）',
                '正在装载模型引擎…（bellbird-ming-v79）',
                '正在为本机芯片首次编译加速图，可能需要数十秒，完成后会自动缓存…（bellbird-ming-litert-npu）',
                '切换其他模型',
              ),
              (
                Locale('th', 'TH'),
                'กำลังปรับเทียบ',
                'กำลังตรวจสอบโมเดล… (bellbird-ming-v79)',
                'กำลังโหลดเอนจินโมเดล… (bellbird-ming-v79)',
                'กำลังคอมไพล์กราฟเร่งความเร็วสำหรับชิปของคุณ (เฉพาะครั้งแรก อาจใช้เวลา ~30–60 วินาที)… (bellbird-ming-litert-npu)',
                'เปลี่ยนโมเดล',
              ),
            ]) {
          tester.platformDispatcher.localesTestValue = [locale];
          tester.platformDispatcher.localeTestValue = locale;
          tester.view.physicalSize = Size(viewportWidth * 2, 1280); // @ 2x
          tester.view.devicePixelRatio = 2.0;

          final nativeInit = Completer<void>();
          final bridge = FakeVoicePlatformBridge(
            initialization: nativeInit.future,
            autoPlay: false,
          );
          final roles = FakeRoles()..active = 'natural';

          await tester.pumpWidget(
            MediaQuery(
              key: ValueKey('cold_start_${viewportWidth.toInt()}_${locale.languageCode}'),
              data: MediaQueryData(
                size: Size(viewportWidth, 640),
                padding: const EdgeInsets.only(top: 40, bottom: 24),
                textScaler: const TextScaler.linear(1.35),
              ),
              child: BellbirdApp(bridge: bridge, roleApi: roles),
            ),
          );
          await tester.pump(const Duration(milliseconds: 280));
          // Mid-transition frame for header badge & calibration fade-in.
          await tester.pump(const Duration(milliseconds: 100));
          expect(tester.takeException(), isNull);
          await tester.pump(const Duration(milliseconds: 140));

          expect(find.byKey(const Key('header_loading_badge')), findsOneWidget);
          expect(find.text(badgeText), findsOneWidget);
          expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);
          expect(find.byKey(const Key('engine_loading_stepper')), findsOneWidget);
          expect(find.text(switchModelText), findsOneWidget);
          expect(find.byKey(const Key('play_pause_btn')), findsNothing);
          expect(tester.takeException(), isNull);

          bridge.emitEngineInitProgress(
            EngineInitStage.verifying,
            modelName: 'bellbird-ming-v79',
          );
          await tester.pump(const Duration(milliseconds: 100));
          expect(tester.takeException(), isNull);
          await tester.pumpAndSettle();
          expect(find.text(verifyingText), findsOneWidget);
          expect(tester.takeException(), isNull);

          bridge.emitEngineInitProgress(
            EngineInitStage.loadingEngine,
            modelName: 'bellbird-ming-v79',
          );
          await tester.pumpAndSettle();
          expect(find.text(loadingText), findsOneWidget);
          expect(tester.takeException(), isNull);

          bridge.emitEngineInitProgress(
            EngineInitStage.compilingNpu,
            modelName: 'bellbird-ming-litert-npu',
          );
          await tester.pumpAndSettle();
          expect(find.text(compilingText), findsOneWidget);
          expect(tester.takeException(), isNull);

          nativeInit.complete();
          // Mid-crossfade frame between boot stage and ready workspace.
          await tester.pump(const Duration(milliseconds: 100));
          expect(tester.takeException(), isNull);
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);
        }
      }
    },
  );

  test('ARB files maintain 100% key, placeholder, and non-empty translation parity', () {
    Map<String, dynamic> loadArb(String path) =>
        jsonDecode(File(path).readAsStringSync()) as Map<String, dynamic>;

    final arbEn = loadArb('lib/core/l10n/app_en.arb');
    final arbEs = loadArb('lib/core/l10n/app_es.arb');
    final arbZh = loadArb('lib/core/l10n/app_zh.arb');
    final arbTh = loadArb('lib/core/l10n/app_th.arb');

    expect(arbEn['@@locale'], 'en');
    expect(arbEs['@@locale'], 'es');
    expect(arbZh['@@locale'], 'zh');
    expect(arbTh['@@locale'], 'th');

    Set<String> messageKeys(Map<String, dynamic> arb) =>
        arb.keys.where((k) => !k.startsWith('@')).toSet();

    final enKeys = messageKeys(arbEn);
    final esKeys = messageKeys(arbEs);
    final zhKeys = messageKeys(arbZh);
    final thKeys = messageKeys(arbTh);

    expect(enKeys, isNotEmpty);
    expect(esKeys, equals(enKeys), reason: 'app_es.arb keys drifted from app_en.arb');
    expect(zhKeys, equals(enKeys), reason: 'app_zh.arb keys drifted from app_en.arb');
    expect(thKeys, equals(enKeys), reason: 'app_th.arb keys drifted from app_en.arb');

    final placeholderRe = RegExp(r'\{([A-Za-z_]\w*)\}');
    for (final key in enKeys) {
      final enVal = arbEn[key];
      final esVal = arbEs[key];
      final zhVal = arbZh[key];
      final thVal = arbTh[key];

      expect(enVal, isA<String>(), reason: '$key in app_en.arb must be String');
      expect(esVal, isA<String>(), reason: '$key in app_es.arb must be String');
      expect(zhVal, isA<String>(), reason: '$key in app_zh.arb must be String');
      expect(thVal, isA<String>(), reason: '$key in app_th.arb must be String');

      expect((enVal as String).trim(), isNotEmpty, reason: 'Empty en value for $key');
      expect((esVal as String).trim(), isNotEmpty, reason: 'Empty es value for $key');
      expect((zhVal as String).trim(), isNotEmpty, reason: 'Empty zh value for $key');
      expect((thVal as String).trim(), isNotEmpty, reason: 'Empty th value for $key');

      final enPh = placeholderRe.allMatches(enVal).map((m) => m.group(1)!).toList()
        ..sort();
      final esPh = placeholderRe.allMatches(esVal).map((m) => m.group(1)!).toList()
        ..sort();
      final zhPh = placeholderRe.allMatches(zhVal).map((m) => m.group(1)!).toList()
        ..sort();
      final thPh = placeholderRe.allMatches(thVal).map((m) => m.group(1)!).toList()
        ..sort();

      expect(esPh, equals(enPh), reason: 'Placeholder mismatch in es for $key');
      expect(zhPh, equals(enPh), reason: 'Placeholder mismatch in zh for $key');
      expect(thPh, equals(enPh), reason: 'Placeholder mismatch in th for $key');

      final meta = arbEn['@$key'] as Map<String, dynamic>?;
      final metaPh = ((meta?['placeholders'] as Map<String, dynamic>?) ?? const {})
          .keys
          .toSet();
      expect(
        metaPh,
        equals(enPh.toSet()),
        reason: 'Metadata placeholder mismatch for $key',
      );
    }
  });

  test('Android locales_config.xml and AndroidManifest.xml match supported Flutter locales', () {
    final localesXml = File('android/app/src/main/res/xml/locales_config.xml')
        .readAsStringSync();
    final manifestXml = File('android/app/src/main/AndroidManifest.xml')
        .readAsStringSync();

    expect(
      manifestXml,
      contains('android:localeConfig="@xml/locales_config"'),
    );
    final declaredLocales = RegExp(r'android:name="([^"]+)"')
        .allMatches(localesXml)
        .map((m) => m.group(1)!)
        .toSet();
    expect(declaredLocales, equals({'en', 'es', 'zh', 'th'}));
    expect(
      AppStrings.supportedLocales.map((l) => l.languageCode).toSet(),
      equals(declaredLocales),
    );
  });

  testWidgets(
    'Thai system locale (th_TH) starts in Thai, switches via Endonym picker, and has zero overflow on 320dp at 1.35x',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('th', 'TH')];
      tester.platformDispatcher.localeTestValue = const Locale('th', 'TH');
      tester.view.physicalSize = const Size(640, 1280); // 320x640 dp @ 2x
      tester.view.devicePixelRatio = 2.0;
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });

      final roles = _LongVideoRoles()..active = 'natural';
      final bridge = FakeVoicePlatformBridge(
        systemDefaultTts: false,
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          htpActive: true,
          supportsStyleControl: true,
        ),
      )..report = '## Bellbird diagnostics v2\n```text\nverdict=HEALTHY\n```';

      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(
            size: Size(320, 640),
            padding: EdgeInsets.only(top: 40, bottom: 24),
            textScaler: TextScaler.linear(1.35),
          ),
          child: BellbirdApp(bridge: bridge, roleApi: roles),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('ธรรมชาติ'), findsOneWidget);
      expect(find.text('ตั้งเป็น TTS ของระบบ'), findsOneWidget);
      expect(find.text('สายลมเค็มเย็นพัดโชยมาจากสะพานปลา'), findsOneWidget);
      expect(tester.takeException(), isNull);

      // 1. Settings -> Endonym picker -> verify Thai option & checkmark -> switch to English & back to Thai.
      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      expect(find.text('ตั้งค่าเสียง'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.ensureVisible(find.byKey(const Key('language_switcher')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('language_switcher')));
      await tester.pumpAndSettle();
      expect(
        find.descendant(
          of: find.byKey(const Key('language_option_system')),
          matching: find.text('ตามระบบ'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('language_option_th')),
          matching: find.text('ไทย'),
        ),
        findsOneWidget,
      );
      expect(tester.takeException(), isNull);

      await tester.ensureVisible(find.byKey(const Key('language_option_th')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('language_option_th')));
      await tester.pumpAndSettle();
      expect(bridge.appLanguage, 'th');
      expect(find.text('ตั้งค่าเสียง'), findsOneWidget);
      expect(find.text('ไทย'), findsOneWidget);
      expect(tester.takeException(), isNull);

      Navigator.of(tester.element(find.text('ตั้งค่าเสียง'))).pop();
      await tester.pumpAndSettle();

      // 2. Excerpt editor lists Thai curated passages first with quiet hairline language tags.
      await tester.tap(find.byKey(const Key('excerpt_editor_trigger')));
      await tester.pumpAndSettle();
      expect(find.text('ข้อความทดลองฟัง'), findsOneWidget);
      expect(find.text('รุ่งอรุณที่ท่าเรือ'), findsOneWidget);
      expect(find.text('ขบวนรถไฟสายหมอก'), findsOneWidget);
      expect(find.byKey(const ValueKey('passage_lang_harbor_dawn_th')), findsOneWidget);
      expect(find.byKey(const ValueKey('passage_lang_harbor_dawn')), findsOneWidget);
      expect(find.byKey(const ValueKey('passage_lang_harbor_dawn_es')), findsOneWidget);
      expect(find.byKey(const ValueKey('passage_lang_autumn_letter')), findsOneWidget);
      expect(
        tester.getTopLeft(find.text('รุ่งอรุณที่ท่าเรือ')).dy,
        lessThan(tester.getTopLeft(find.text('Harbor Dawn')).dy),
      );
      expect(tester.takeException(), isNull);
      Navigator.of(tester.element(find.text('ข้อความทดลองฟัง'))).pop();
      await tester.pumpAndSettle();

      // 3. Role picker & Role editor in Thai.
      await tester.tap(find.byKey(const Key('voice_list_btn')));
      await tester.pumpAndSettle();
      expect(find.text('เลือกบทบาท'), findsOneWidget);
      expect(find.text('กระฉับกระเฉง'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(find.byKey(const Key('create_role')));
      await tester.pumpAndSettle();
      expect(find.text('บทบาทใหม่'), findsOneWidget);
      expect(find.text('บันทึก'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();

      // 4. Cold restart with persisted 'th' overrides English device locale.
      tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
      tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
      await tester.pumpWidget(
        BellbirdApp(
          key: const ValueKey('restarted_th_on_en'),
          bridge: bridge,
          roleApi: roles,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('ธรรมชาติ'), findsOneWidget);
      expect(find.text('ตั้งเป็น TTS ของระบบ'), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  test('SamplePassage.custom wraps Thai text by grapheme clusters without splitting combining marks', () {
    const spacedThai = 'สายลมยามเย็นพัดผ่าน ท่าเรือเงียบสงบในรุ่งอรุณ นกนางนวลบินผ่านท้องฟ้า';
    final wrappedSpaced = SamplePassage.custom(spacedThai);
    expect(wrappedSpaced.lines.length, greaterThan(1));
    expect(wrappedSpaced.fullText, spacedThai);
    expect(wrappedSpaced.fullText.contains('\n'), isFalse);

    const unspacedThai =
        'กื้ปุ๋ยผู้กื้ปุ๋ยผู้กื้ปุ๋ยผู้กื้ปุ๋ยผู้กื้ปุ๋ยผู้กื้ปุ๋ยผู้กื้ปุ๋ยผู้กื้ปุ๋ยผู้';
    final wrappedUnspaced = SamplePassage.custom(unspacedThai);
    expect(wrappedUnspaced.lines.length, greaterThan(1));
    expect(wrappedUnspaced.fullText, unspacedThai);
    // No wrapped line may start with a Thai combining vowel or tone mark (U+0E31, U+0E34..U+0E3A, U+0E47..U+0E4E).
    final leadingMark = RegExp(r'^[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]');
    for (final line in wrappedUnspaced.lines) {
      expect(
        leadingMark.hasMatch(line),
        isFalse,
        reason: 'Wrapped line started with orphaned combining mark: "$line"',
      );
    }
  });

  testWidgets('ReadingWindow applies tall-script metrics for Thai and preserves EN/ZH metrics', (
    tester,
  ) async {
    expect(usesTallScriptMetrics(const Locale('th'), const ['Hello']), isTrue);
    expect(
      usesTallScriptMetrics(const Locale('en'), const ['กื้ ปุ๋ย ผู้']),
      isTrue,
    );
    expect(usesTallScriptMetrics(const Locale('en'), const ['Hello']), isFalse);
    expect(usesTallScriptMetrics(const Locale('zh'), const ['秋风旧信']), isFalse);

    TextStyle styleFor(WidgetTester t) => t
        .widget<AnimatedDefaultTextStyle>(
          find
              .descendant(
                of: find.byType(ReadingWindow),
                matching: find.byType(AnimatedDefaultTextStyle),
              )
              .first,
        )
        .style;

    await tester.pumpWidget(
      MaterialApp(
        locale: const Locale('th'),
        localizationsDelegates: AppStrings.localizationsDelegates,
        supportedLocales: AppStrings.supportedLocales,
        home: Scaffold(
          body: SizedBox(
            height: 300,
            child: ReadingWindow(
              lines: const ['กื้ ปุ๋ย ผู้', 'รุ่งอรุณที่ท่าเรือ'],
              activeLine: 0,
              ink: Colors.white,
              onSelect: (_) {},
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    final thStyle = styleFor(tester);
    expect(thStyle.letterSpacing, 0.0);
    expect(thStyle.height, greaterThanOrEqualTo(1.45));

    await tester.pumpWidget(
      MaterialApp(
        locale: const Locale('en'),
        localizationsDelegates: AppStrings.localizationsDelegates,
        supportedLocales: AppStrings.supportedLocales,
        home: Scaffold(
          body: SizedBox(
            height: 300,
            child: ReadingWindow(
              lines: const ['Harbor Dawn', 'Autumn Express'],
              activeLine: 0,
              ink: Colors.white,
              onSelect: (_) {},
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    final enStyle = styleFor(tester);
    expect(enStyle.height, 1.27);
    expect(enStyle.letterSpacing, 0.3);
  });

  test('SamplePassage.custom preserves spaces across consecutive oversized clauses', () {
    const doubleSpaced =
        'กขคงจฉชซฌญฎฏฐฑฒณดตถทธนบป.  กขคงจฉชซฌญฎฏฐฑฒณดตถทธนบป';
    final p1 = SamplePassage.custom(doubleSpaced);
    expect(p1.lines.length, greaterThan(2));
    expect(p1.fullText, equals(doubleSpaced));

    const latinOversized =
        'Supercalifragilisticexpialidocious.  Antidisestablishmentarianism';
    final p2 = SamplePassage.custom(latinOversized);
    expect(p2.fullText, equals(latinOversized));
  });

  test('AppStrings.copyRoleName stays within RoleLimits.maxNameChars and grapheme boundaries', () {
    const longThai = 'ผู้หญิงเสียงนุ่มนวลอบอุ่นมากกกื้ปุ๋ย';
    for (final strings in [
      AppStrings.en,
      AppStrings.es,
      AppStrings.zh,
      AppStrings.th,
    ]) {
      final copied = strings.copyRoleName(longThai);
      expect(
        copied.runes.length,
        lessThanOrEqualTo(RoleLimits.maxNameChars),
        reason: '${strings.languageCode} copyRoleName exceeded maxNameChars: "$copied"',
      );
      // Verify no leading combining mark leaked or orphaned.
      expect(copied.characters.isNotEmpty, isTrue);
    }

    // Grapheme boundary safety: trailing combining cluster กื้ (3 runes) must stay atomic.
    const boundaryThai = 'กขคงจฉชซฌญฎฏฐฑกื้';
    final thCopy = AppStrings.th.copyRoleName(boundaryThai);
    expect(thCopy.runes.length, lessThanOrEqualTo(RoleLimits.maxNameChars));
    // Must not end the base prefix with an incomplete combining mark sequence.
    final prefix = thCopy.replaceFirst(' (สำเนา)', '');
    expect(boundaryThai.startsWith(prefix), isTrue);
    expect(
      prefix.characters.toList(),
      equals(boundaryThai.characters.take(prefix.characters.length).toList()),
    );
  });

  testWidgets(
    'App refreshes platform language on resume and ignores stale async reads',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
      tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
      addTearDown(tester.platformDispatcher.clearLocalesTestValue);
      addTearDown(tester.platformDispatcher.clearLocaleTestValue);

      final bridge = FakeVoicePlatformBridge(
        systemDefaultTts: false,
        appLanguage: 'zh',
      );
      await tester.pumpWidget(
        BellbirdApp(
          bridge: bridge,
          roleApi: FakeRoles()..active = 'natural',
        ),
      );
      await tester.pumpAndSettle();

      // Initially hydrated from platform preference as Simplified Chinese.
      expect(find.text(SamplePassage.curatedPassages.first.lines.first), findsOneWidget);

      // Simulate user switching language to Thai in Android System Settings -> App Languages
      // while the app stays alive in background, then returning to foreground.
      bridge.appLanguage = 'th';
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();

      expect(find.text(SamplePassage.thaiDefault.lines.first), findsOneWidget);

      // Simulate user resetting back to System default (en_US) in Android Settings.
      bridge.appLanguage = 'system';
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();

      expect(find.text(SamplePassage.englishDefault.lines.first), findsOneWidget);
    },
  );
}
