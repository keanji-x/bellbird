import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:bellbird/screens/braun_voice_home.dart';

import 'fake_voice_platform_bridge.dart';

class _DelayedPreferences extends FakeVoicePlatformBridge {
  final initial = Completer<String>();
  final writes = <Completer<void>>[];

  @override
  Future<String> getDefaultVoiceId() => initial.future;

  @override
  Future<void> setDefaultVoiceId(String voiceId) {
    defaultVoiceId = voiceId;
    final write = Completer<void>();
    writes.add(write);
    return write.future;
  }
}

void main() {
  testWidgets('Early next resolves against the saved voice, not the initial shell', (
    tester,
  ) async {
    tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
    addTearDown(tester.platformDispatcher.clearLocaleTestValue);
    final fake = _DelayedPreferences();
    await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
    await tester.pump();
    // During cold-start loading, single-voice shell hides voice switcher until hydrated.
    expect(find.byKey(const Key('next_voice_btn')), findsNothing);
    expect(fake.writes, isEmpty);
    fake.initial.complete('speaker_calm');
    await tester.pumpAndSettle();
    expect(find.text('沉稳男旁白'), findsOneWidget);
    await tester.tap(find.byKey(const Key('next_voice_btn')));
    await tester.pump();
    expect(fake.defaultVoiceId, 'speaker_clear');
    fake.writes.single.complete();
    await tester.pumpAndSettle();
    expect(find.text('清朗青年音'), findsOneWidget);
  });

  testWidgets(
    'A delayed save cannot restart an earlier voice after rapid taps',
    (tester) async {
      final fake = _DelayedPreferences()..initial.complete('speaker_warm');
      await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('voice_list_btn')));
      await tester.pumpAndSettle();
      for (final voice in ['speaker_calm', 'speaker_clear']) {
        await tester.tap(find.byKey(ValueKey('voice_row_$voice')));
        await tester.pump();
      }
      expect(fake.writes, hasLength(2));
      fake.writes.last.complete();
      await tester.pump();
      fake.writes.first.complete();
      await tester.pump();
      expect(fake.lastPreviewVoiceId, 'speaker_clear');
      expect(fake.lastPreviewVoiceId, fake.defaultVoiceId);
      await tester.tap(find.byKey(const ValueKey('voice_row_speaker_clear')));
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'Narrow phone with large text keeps the setup and voice controls usable',
    (tester) async {
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(tester.platformDispatcher.clearLocaleTestValue);
      tester.view.physicalSize = const Size(640, 1280);
      tester.view.devicePixelRatio = 2;
      addTearDown(tester.view.reset);
      await tester.pumpWidget(
        MaterialApp(
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(context).copyWith(
              padding: const EdgeInsets.only(top: 40, bottom: 24),
              textScaler: const TextScaler.linear(1.35),
            ),
            child: child!,
          ),
          home: BraunVoiceHome(bridge: FakeVoicePlatformBridge()),
        ),
      );
      await tester.pumpAndSettle();
      for (final (key, title) in [
        ('open_tts_settings_btn', '让手机用 Bellbird 朗读'),
        ('voice_list_btn', '选择音色'),
        ('system_settings_btn', '语音设置'),
        ('excerpt_editor_trigger', '试听文本'),
      ]) {
        await tester.tap(find.byKey(Key(key)));
        await tester.pumpAndSettle();
        expect(find.text(title), findsOneWidget);
        expect(tester.takeException(), isNull);
        Navigator.of(tester.element(find.text(title))).pop();
        await tester.pumpAndSettle();
      }
    },
  );
}
