import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/tts_reading/home_playback_controller.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/core/design/braun_speaker_grille.dart';

import 'fake_voice_platform_bridge.dart';

final _play = find.byKey(const Key('play_pause_btn'));

Future<void> _mount(WidgetTester tester, FakeVoicePlatformBridge bridge) async {
  tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
  addTearDown(tester.platformDispatcher.clearLocaleTestValue);
  tester.view.physicalSize = const Size(784, 1744);
  tester.view.devicePixelRatio = 2;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: bridge)));
  await tester.pump();
}

Future<void> _toggle(WidgetTester tester) async {
  await tester.tap(_play);
  await tester.pump();
}

bool _grillePlaying(WidgetTester tester) => tester
    .widget<BraunTopSpeakerGrille>(find.byType(BraunTopSpeakerGrille))
    .isPlaying;

void main() {
  final setup = find.byKey(const Key('open_tts_settings_btn'));
  final retry = find.byKey(const Key('preview_retry'));
  for (final ms in [16, 80, 160, 260]) {
    testWidgets('Setup stays tappable $ms ms after preview failure', (
      tester,
    ) async {
      final fake = FakeVoicePlatformBridge();
      await _mount(tester, fake);
      await tester.pumpAndSettle();
      final original = tester.getRect(setup);
      await _toggle(tester);
      fake.emit(failed: true);
      await tester.pump();
      await tester.pump(Duration(milliseconds: ms));
      expect(tester.getRect(setup), original);
      expect(tester.getRect(retry).overlaps(original), isFalse);
      await tester.tapAt(original.center);
      await tester.pumpAndSettle();
      expect(find.text('前往系统设置'), findsOneWidget);
      expect(fake.starts, 1);
    });
  }

  testWidgets('A stale retry cannot start audio after visiting settings', (
    tester,
  ) async {
    final fake = FakeVoicePlatformBridge();
    await _mount(tester, fake);
    await tester.pumpAndSettle();
    await _toggle(tester);
    fake.emit(failed: true);
    await tester.pumpAndSettle();
    final staleRetry = tester.widget<TextButton>(retry).onPressed!;
    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pumpAndSettle();
    Navigator.of(tester.element(find.text('语音设置'))).pop();
    await tester.pumpAndSettle();
    staleRetry();
    await tester.pump();
    expect(fake.starts, 1);
    await tester.tap(retry);
    await tester.pump();
    expect(fake.starts, 2);
  });

  for (final playing in [false, true]) {
    testWidgets('Setup stops preview before guide (playing=$playing)', (
      tester,
    ) async {
      final fake = FakeVoicePlatformBridge(autoPlay: playing);
      await _mount(tester, fake);
      await tester.pumpAndSettle();
      await _toggle(tester);
      await tester.pump(const Duration(milliseconds: 500));
      await tester.tap(setup);
      await tester.pumpAndSettle();
      expect(fake.stopCount, 1);
      fake.emit();
      fake.emit(failed: true);
      await tester.pump();
      await tester.tap(find.text('前往系统设置'));
      await tester.pumpAndSettle();
      expect(fake.openedTtsSettings, isTrue);
      expect(fake.starts, 1);
      expect(_grillePlaying(tester), isFalse);
      expect(retry, findsNothing);
    });
  }

  testWidgets('Settings remains reachable during cold boot without showing play button', (
    tester,
  ) async {
    final ready = Completer<void>();
    final fake = FakeVoicePlatformBridge(initialization: ready.future);
    await _mount(tester, fake);
    expect(find.byKey(const Key('play_pause_btn')), findsNothing);
    await tester.tap(find.byKey(const Key('system_settings_btn')));
    await tester.pump();
    ready.complete();
    await tester.pumpAndSettle();
    expect(find.text('语音设置'), findsOneWidget);
    expect(fake.starts, 0);
  });

  testWidgets(
    'Show only reported acceleration and ignore stale preview events',
    (tester) async {
      final ready = Completer<void>();
      final fake = FakeVoicePlatformBridge(
        initialization: ready.future,
        engineStatus: EngineStatus.fromMap({'ready': true, 'htpActive': true}),
      );
      await _mount(tester, fake);
      expect(find.byKey(const Key('header_backend_badge')), findsNothing);
      expect(find.text('CPU'), findsNothing);
      expect(find.text('NPU'), findsNothing);
      ready.complete();
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);
      expect(find.text('NPU'), findsNothing);
      await tester.longPress(find.byKey(const Key('header_backend_badge')));
      await tester.pump(const Duration(milliseconds: 200));
      expect(find.text('当前引擎使用 NPU 加速'), findsOneWidget);
      await _toggle(tester);
      void report(int id, bool active, {bool failed = false}) {
        fake.controller.add(
          PreviewPlaybackEvent.fromMap({
            'requestId': id,
            'playing': !failed,
            'failed': failed,
            'htpActive': active,
          }),
        );
      }

      report(fake.lastRequest - 1, false);
      await tester.pump();
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);
      report(fake.lastRequest, false);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 250));
      expect(find.byKey(const Key('header_backend_cpu_icon')), findsOneWidget);
      expect(find.text('CPU'), findsNothing);
      report(fake.lastRequest, false, failed: true);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('header_backend_cpu_icon')), findsOneWidget);
      expect(find.text('重试'), findsOneWidget);
    },
  );

  testWidgets(
    'Resume refreshes CPU status and hides unknown or unavailable backends',
    (tester) async {
      final fake = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(ready: true),
      );
      await _mount(tester, fake);
      expect(find.byKey(const Key('header_backend_badge')), findsNothing);
      expect(find.text('CPU'), findsNothing);
      expect(find.text('NPU'), findsNothing);
      Future<void> refresh(EngineStatus status) async {
        fake.engineStatus = status;
        tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
        tester.binding.handleAppLifecycleStateChanged(
          AppLifecycleState.resumed,
        );
        await tester.pumpAndSettle();
      }

      await refresh(EngineStatus.fromMap({'ready': true, 'htpActive': false}));
      expect(find.byKey(const Key('header_backend_cpu_icon')), findsOneWidget);
      expect(find.text('CPU'), findsNothing);
      await refresh(const EngineStatus(ready: false, htpActive: false));
      expect(find.byKey(const Key('header_backend_badge')), findsNothing);
    },
  );

  testWidgets(
    'Boot stage hides fake transport controls, then ready hydrates saved voice at natural speed',
    (tester) async {
      final ready = Completer<void>();
      final fake = FakeVoicePlatformBridge(
        initialization: ready.future,
        defaultVoiceId: 'speaker_calm',
        speechRate: 1.5,
        autoPlay: false,
      );
      await _mount(tester, fake);
      expect(find.byKey(const Key('speed_cycle_btn')), findsNothing);
      expect(find.byKey(const Key('play_pause_btn')), findsNothing);
      expect(find.byKey(const Key('excerpt_editor_trigger')), findsNothing);
      expect(fake.starts, 0);
      ready.complete();
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('excerpt_editor_trigger')), findsOneWidget);
      await _toggle(tester);
      await tester.pump();
      expect(fake.starts, 1);
      expect(fake.lastPreviewVoiceId, 'speaker_calm');
      expect(fake.lastPreviewRate, 1.0);
      expect(_grillePlaying(tester), isFalse);
      await tester.pump(const Duration(milliseconds: 550));
      expect(find.text('正在准备声音'), findsOneWidget);
      fake.emit();
      await tester.pump();
      expect(_grillePlaying(tester), isTrue);
      fake.emit(completed: true);
      await tester.pumpAndSettle();
      expect(find.text('重试'), findsNothing);
    },
  );

  testWidgets('Controller discards a queued request cancelled before hydration', (
    tester,
  ) async {
    final ready = Completer<void>();
    final fake = FakeVoicePlatformBridge(initialization: ready.future);
    final ctrl = HomePlaybackController(bridge: fake, roleApi: null);
    addTearDown(ctrl.dispose);
    unawaited(ctrl.togglePlayPause());
    expect(ctrl.phase, PreviewPhase.queued);
    await ctrl.togglePlayPause();
    ready.complete();
    await ctrl.voiceLoad;
    await tester.pumpAndSettle();
    expect(fake.starts, 0);
    expect(ctrl.phase, PreviewPhase.ready);
  });

  testWidgets(
    'Retry uses the same passage and ignores a previous request failure',
    (tester) async {
      final fake = FakeVoicePlatformBridge(autoPlay: false);
      await _mount(tester, fake);
      await tester.pumpAndSettle();
      expect(fake.starts, 0);
      await tester.tap(find.text('像一封迟迟没有寄出的旧信'));
      await tester.pump();
      final first = fake.lastRequest;
      final position = fake.lastStart;
      expect(fake.lastPreviewRate, 1.0);
      fake.emit(failed: true);
      await tester.pumpAndSettle();
      expect(find.text('暂时无法播放'), findsOneWidget);
      await tester.tap(find.byKey(const Key('preview_retry')));
      await tester.pump();
      expect(fake.starts, 2);
      expect(fake.lastStart, position);
      fake.emit();
      fake.emit(failed: true, request: first);
      await tester.pump();
      expect(_grillePlaying(tester), isTrue);
      await _toggle(tester);
      await tester.pumpAndSettle();
      expect(find.text('重试'), findsNothing);
    },
  );

  testWidgets('Going to background while generating cancels without an error', (
    tester,
  ) async {
    final fake = FakeVoicePlatformBridge(autoPlay: false);
    await _mount(tester, fake);
    await tester.pumpAndSettle();
    await _toggle(tester);
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
    fake.emit();
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
    await tester.pumpAndSettle();
    expect(fake.stopCount, 1);
    expect(_grillePlaying(tester), isFalse);
    expect(find.text('重试'), findsNothing);
  });
  testWidgets('Switching during generation preserves the requested start', (
    tester,
  ) async {
    final fake = FakeVoicePlatformBridge(autoPlay: false);
    await _mount(tester, fake);
    await tester.pumpAndSettle();
    await _toggle(tester);
    expect(fake.lastStart, 0);
    final first = fake.lastRequest;
    await tester.tap(find.byKey(const Key('next_voice_btn')));
    await tester.pump();
    expect(fake.starts, 2);
    expect(fake.lastPreviewVoiceId, 'speaker_calm');
    expect(fake.lastStart, 0);
    fake.emit(request: first);
    await tester.pump();
    expect(_grillePlaying(tester), isFalse);
    await _toggle(tester);
    await tester.pumpAndSettle();
    expect(find.text('重试'), findsNothing);
  });

  testWidgets(
    'Single voice retry and settings are reachable on narrow screens',
    (tester) async {
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(tester.platformDispatcher.clearLocaleTestValue);
      final fake = FakeVoicePlatformBridge(
        autoPlay: false,
        voices: [FakeVoicePlatformBridge.sampleSpeakers().first],
      );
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
          home: BraunVoiceHome(bridge: fake),
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.getCenter(_play).dx, closeTo(160, 0.1));
      await _toggle(tester);
      fake.emit(failed: true);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('preview_retry')));
      await tester.pump();
      expect(fake.starts, 2);
      await _toggle(tester);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      expect(find.text('语音设置'), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );
}
