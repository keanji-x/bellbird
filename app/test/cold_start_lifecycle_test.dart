import 'dart:async';

import 'package:bellbird/main.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/features/voice_studio/role_api.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/features/tts_reading/reading_window.dart';
import 'package:bellbird/shell/voice_header.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

class _BlockingRoles extends FakeRoles {
  _BlockingRoles(this.initFuture, {String active = 'natural'}) {
    this.active = active;
  }

  final Future<void> initFuture;

  @override
  Future<RoleCatalog> load() async {
    await initFuture;
    return super.load();
  }
}

void main() {
  for (final resume in [false, true]) {
    testWidgets('empty voice list recovers on ${resume ? "resume" : "retry"}', (
      tester,
    ) async {
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        autoPlay: false,
        engineStatus: const EngineStatus(ready: true, htpActive: true),
      );
      final roles = FakeRoles();
      await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
      await tester.pumpAndSettle();
      final retry = find.byKey(const Key('retry_voice_load'));
      final play = find.byKey(const Key('play_pause_btn'));
      expect(retry, findsOneWidget);
      expect(play, findsNothing);
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);
      expect(find.text('NPU'), findsNothing);
      expect(find.byKey(const Key('model_selection_page')), findsNothing);

      bridge.voices = FakeVoicePlatformBridge.sampleSpeakers();
      if (resume) {
        tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
        tester.binding.handleAppLifecycleStateChanged(
          AppLifecycleState.resumed,
        );
      } else {
        await tester.tap(retry);
      }
      await tester.pumpAndSettle();
      expect(roles.loadCalls, 0);
      expect(bridge.listVoicesCalls, 2);
      expect(retry, findsNothing);
      await tester.tap(play);
      await tester.pump();
      expect(bridge.lastPreviewVoiceId, bridge.defaultVoiceId);
      bridge.emit(completed: true);
      await tester.pumpAndSettle();
    });
  }

  testWidgets(
    '4-stage lifecycle: fresh cold start stays neutral Slate Mist without NPU, auto-hydrates NPU on ready, tracks playback fallback, and refreshes on resume',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final nativeInit = Completer<void>();
      final bridge = FakeVoicePlatformBridge(
        initialization: nativeInit.future,
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          htpActive: true,
          supportsStyleControl: true,
          supportsVoiceCloning: true,
        ),
      );
      final roles = _BlockingRoles(nativeInit.future, active: 'natural');

      await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
      await tester.pump();

      // Stage 1 (First frame during ensureInitialized):
      // Neutral Slate Mist shell, no Dusty Rose pink, no legacy fake voice, no NPU/CPU badge.
      final headerLoading = tester.widget<VoiceHeader>(
        find.byType(VoiceHeader),
      );
      expect(headerLoading.palette.key, MorandiPalette.defaultSurface.key);
      expect(headerLoading.htpActive, isNull);
      expect(find.text('Bellbird'), findsOneWidget);
      expect(find.text('温润女播音'), findsNothing);
      expect(find.byKey(const Key('header_backend_badge')), findsNothing);
      expect(find.text('NPU'), findsNothing);
      expect(find.text('CPU'), findsNothing);
      expect(find.byKey(const Key('header_create_role_btn')), findsNothing);
      expect(find.byKey(const Key('next_voice_btn')), findsNothing);
      expect(find.byKey(const Key('system_settings_btn')), findsOneWidget);

      // Stage 2 (Engine ready -> auto-hydrates WITHOUT resumed):
      nativeInit.complete();
      await tester.pumpAndSettle();

      final headerReady = tester.widget<VoiceHeader>(find.byType(VoiceHeader));
      expect(headerReady.palette.key, MorandiPalette.slateMist.key);
      expect(headerReady.htpActive, isTrue);
      expect(find.text('标准自然'), findsOneWidget);
      expect(find.byKey(const Key('header_backend_badge')), findsOneWidget);
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);
      expect(find.text('NPU'), findsNothing);
      expect(find.byKey(const Key('header_create_role_btn')), findsOneWidget);
      // Capability-driven: style-control model never needed redundant listVoices().
      expect(bridge.listVoicesCalls, 0);
      // Persisted neutral appearance hint for next cold start.
      expect(bridge.cachedPaletteKey, MorandiPalette.slateMist.key);
      expect(bridge.cachedTitle, '标准自然');

      // Stage 3 (First playback + runtime HTP fallback to CPU via event stream):
      await tester.tap(find.byKey(const Key('play_pause_btn')));
      await tester.pump();
      expect(bridge.lastPreviewVoiceId, 'base_speaker');
      bridge.emit(htpActive: true);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 250));
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);

      bridge.emit(htpActive: false);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 250));
      expect(find.byKey(const Key('header_backend_cpu_icon')), findsOneWidget);
      expect(find.byKey(const Key('header_backend_npu_icon')), findsNothing);
      expect(find.text('CPU'), findsNothing);
      expect(find.text('NPU'), findsNothing);

      bridge.emit(completed: true, htpActive: false);
      await tester.pumpAndSettle();

      // Stage 4 (Resume refreshes authoritative engine status):
      bridge.engineStatus = const EngineStatus(
        ready: true,
        modelName: 'model.qtts',
        htpActive: true,
        supportsStyleControl: true,
        supportsVoiceCloning: true,
      );
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);
    },
  );

  testWidgets(
    'Stage 1 restores cached palette, localized title, and app language before engine init completes',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final nativeInit = Completer<void>();
      final bridge = FakeVoicePlatformBridge(
        initialization: nativeInit.future,
        appLanguage: 'en',
        cachedPaletteKey: MorandiPalette.lilacSmoke.key,
        cachedTitle: 'Calm & Deep',
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          htpActive: true,
          supportsStyleControl: true,
        ),
      );
      final roles = _BlockingRoles(nativeInit.future, active: 'calm_low');

      await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
      await tester.pump();
      await tester.pump();

      // Still loading engine, yet palette, title, and English passage already match!
      final headerStage1 = tester.widget<VoiceHeader>(find.byType(VoiceHeader));
      expect(headerStage1.palette.key, MorandiPalette.lilacSmoke.key);
      expect(
        headerStage1.palette.surfaceTop,
        MorandiPalette.lilacSmoke.surfaceTop,
      );
      expect(headerStage1.htpActive, isNull);
      expect(find.text('Calm & Deep'), findsOneWidget);
      expect(find.text('Across the quiet harbor at dawn,'), findsOneWidget);
      expect(find.text('NPU'), findsNothing);

      nativeInit.complete();
      await tester.pumpAndSettle();

      final headerStage2 = tester.widget<VoiceHeader>(find.byType(VoiceHeader));
      expect(headerStage2.palette.key, MorandiPalette.lilacSmoke.key);
      expect(headerStage2.htpActive, isTrue);
      expect(find.text('Calm & Deep'), findsOneWidget);
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);
      expect(find.text('NPU'), findsNothing);
    },
  );

  testWidgets(
    'Model swap compatibility: switching to a non-style future model routes purely by capabilities and replaces stale appearance cache',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final futureVoices = [
        VoiceItem.fromJson(const {
          'voice_id': 'nextgen_narrator_a',
          'display_name': 'NextGen Narrator A',
          'language_tag': 'zh-CN',
        }),
        VoiceItem.fromJson(const {
          'voice_id': 'nextgen_narrator_b',
          'display_name': 'NextGen Narrator B',
          'language_tag': 'en-US',
        }),
      ];
      final bridge = FakeVoicePlatformBridge(
        cachedPaletteKey: MorandiPalette.dustyRose.key,
        cachedTitle: '旧模型角色',
        defaultVoiceId: 'nextgen_narrator_a',
        voices: futureVoices,
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'future_v3.qtts',
          htpActive: true,
          supportsStyleControl: false,
          supportsVoiceCloning: false,
        ),
      );

      await tester.pumpWidget(
        MaterialApp(home: BraunVoiceHome(bridge: bridge)),
      );
      await tester.pumpAndSettle();

      expect(bridge.listVoicesCalls, 1);
      expect(find.text('NextGen Narrator A'), findsOneWidget);
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);
      expect(find.text('NPU'), findsNothing);
      expect(find.byKey(const Key('header_create_role_btn')), findsNothing);
      expect(
        bridge.cachedPaletteKey,
        MorandiPalette.forVoiceId('nextgen_narrator_a').key,
      );
      expect(bridge.cachedTitle, 'NextGen Narrator A');
    },
  );

  testWidgets(
    'Missing model pack stays on neutral Slate Mist with Bellbird header, no Dusty Rose, no fake voices, and reachable settings',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        cachedPaletteKey: MorandiPalette.dustyRose.key,
        cachedTitle: '旧角色',
        voices: const [],
        engineStatus: const EngineStatus(
          ready: false,
          htpActive: false,
          error: '未找到模型文件（.qtts），请安装配套模型包或导入本地模型',
        ),
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      expect(find.byType(VoiceHeader), findsNothing);
      expect(find.text('Bellbird'), findsOneWidget);
      expect(find.text('温润女播音'), findsNothing);
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      expect(find.byKey(const Key('play_pause_btn')), findsNothing);
      expect(find.byKey(const Key('next_voice_btn')), findsNothing);
      expect(find.byKey(const Key('system_settings_btn')), findsOneWidget);
      final scaffold = tester.widget<Scaffold>(find.byType(Scaffold));
      expect(scaffold.backgroundColor, MorandiPalette.defaultSurface.surfaceBottom);
    },
  );

  testWidgets(
    'AndroidVoicePlatformBridge is strictly fail-closed on null or MissingPluginException',
    (tester) async {
      const channel = MethodChannel('io.bellbird.tts/tts');
      final messenger = tester.binding.defaultBinaryMessenger;
      final bridge = AndroidVoicePlatformBridge();

      // 1. Null replies never synthesize ready=true or fake Qwen3 voices.
      messenger.setMockMethodCallHandler(channel, (_) async => null);
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));

      final nullStatus = await bridge.getEngineStatus();
      expect(nullStatus.ready, isFalse);
      expect(nullStatus.htpActive, isNull);
      expect(await bridge.listVoices(), isEmpty);
      expect(await bridge.getDefaultVoiceId(), isEmpty);

      // 2. MissingPluginException also fails closed.
      messenger.setMockMethodCallHandler(
        channel,
        (_) => throw MissingPluginException(),
      );
      final missingStatus = await bridge.getEngineStatus();
      expect(missingStatus.ready, isFalse);
      expect(missingStatus.htpActive, isNull);
      expect(await bridge.listVoices(), isEmpty);
      expect(await bridge.getDefaultVoiceId(), isEmpty);

      // 3. StartupSnapshot & EngineStatus capability flags parse cleanly.
      messenger.setMockMethodCallHandler(channel, (call) async {
        if (call.method == 'getStartupSnapshot') {
          return {
            'appLanguage': 'es',
            'readingSetup': {
              'enabled': true,
              'opened': true,
              'autoStart': false,
            },
            'paletteKey': 'sage_ash',
            'title': 'Ágil',
          };
        }
        if (call.method == 'getEngineStatus') {
          return {
            'ready': true,
            'modelName': 'model.qtts',
            'htpActive': true,
            'supportsStyleControl': true,
            'supportsVoiceCloning': true,
          };
        }
        return null;
      });
      final snap = await bridge.getStartupSnapshot();
      expect(snap.appLanguage, 'es');
      expect(snap.readingSetup.enabled, isTrue);
      expect(snap.paletteKey, 'sage_ash');
      expect(snap.title, 'Ágil');

      final status = await bridge.getEngineStatus();
      expect(status.ready, isTrue);
      expect(status.htpActive, isTrue);
      expect(status.supportsStyleControl, isTrue);
      expect(status.supportsVoiceCloning, isTrue);
    },
  );

  test('EngineInitProgress parses all wire stages and trims modelName', () {
    expect(
      EngineInitProgress.fromMap({'stage': 'discovering'}).stage,
      EngineInitStage.discovering,
    );
    final verifying = EngineInitProgress.fromMap({
      'stage': 'verifying',
      'modelName': '  bellbird-ming-v79  ',
    });
    expect(verifying.stage, EngineInitStage.verifying);
    expect(verifying.modelName, 'bellbird-ming-v79');
    expect(
      EngineInitProgress.fromMap({'stage': 'loading_engine'}).stage,
      EngineInitStage.loadingEngine,
    );
    final compiling = EngineInitProgress.fromMap({
      'stage': 'compiling_npu',
      'modelName': 'bellbird-ming-litert-npu',
    });
    expect(compiling.stage, EngineInitStage.compilingNpu);
    expect(compiling.modelName, 'bellbird-ming-litert-npu');
    expect(
      EngineInitProgress.fromMap({'stage': 'ready'}).stage,
      EngineInitStage.ready,
    );
    expect(
      EngineInitProgress.fromMap({'stage': 'missing'}).stage,
      EngineInitStage.missing,
    );
    expect(
      EngineInitProgress.fromMap({'stage': 'failed'}).stage,
      EngineInitStage.failed,
    );
    expect(
      EngineInitProgress.fromMap({'stage': 'unknown_future_stage'}).stage,
      EngineInitStage.discovering,
    );
  });

  testWidgets(
    'Fast cold start (<300ms) never flickers loading stepper or loading badge',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final nativeInit = Completer<void>();
      final bridge = FakeVoicePlatformBridge(
        initialization: nativeInit.future,
        autoPlay: false,
      );
      final roles = _BlockingRoles(nativeInit.future, active: 'natural');

      await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
      await tester.pump(const Duration(milliseconds: 250));

      expect(find.byKey(const Key('engine_loading_stepper')), findsNothing);
      expect(find.byKey(const Key('header_loading_badge')), findsNothing);
      final opacity = tester.widget<AnimatedOpacity>(
        find.ancestor(
          of: find.byType(ReadingWindow),
          matching: find.byType(AnimatedOpacity),
        ),
      );
      expect(opacity.opacity, 1.0);

      nativeInit.complete();
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('engine_loading_stepper')), findsNothing);
      expect(find.byKey(const Key('header_loading_badge')), findsNothing);
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);
      expect(find.text('NPU'), findsNothing);
    },
  );

  testWidgets(
    'Slow cold start (>=300ms) shows loading badge, dims reader to 0.45, advances stepper stages, and clears on ready',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final nativeInit = Completer<void>();
      final bridge = FakeVoicePlatformBridge(
        initialization: nativeInit.future,
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          htpActive: true,
          supportsStyleControl: true,
        ),
      );
      final roles = _BlockingRoles(nativeInit.future, active: 'natural');

      await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
      await tester.pump();

      // Emit discovering before the 300ms anti-flicker window elapses.
      bridge.emitEngineInitProgress(EngineInitStage.discovering);
      await tester.pump(const Duration(milliseconds: 299));
      expect(find.byKey(const Key('engine_loading_stepper')), findsNothing);
      expect(find.byKey(const Key('header_loading_badge')), findsNothing);

      // Cross 300ms threshold.
      await tester.pump(const Duration(milliseconds: 1));
      expect(find.byKey(const Key('engine_loading_stepper')), findsOneWidget);
      expect(find.byKey(const Key('header_loading_badge')), findsOneWidget);
      expect(find.text('装载中'), findsOneWidget);
      expect(find.text('正在扫描本地模型…'), findsOneWidget);

      final dimmed = tester.widget<AnimatedOpacity>(
        find.ancestor(
          of: find.byType(ReadingWindow),
          matching: find.byType(AnimatedOpacity),
        ),
      );
      expect(dimmed.opacity, 0.45);

      // Advance to verifying.
      bridge.emitEngineInitProgress(
        EngineInitStage.verifying,
        modelName: 'bellbird-ming-v79',
      );
      await tester.pump();
      expect(find.text('正在校验模型…（bellbird-ming-v79）'), findsOneWidget);

      // Advance to loading_engine.
      bridge.emitEngineInitProgress(
        EngineInitStage.loadingEngine,
        modelName: 'bellbird-ming-v79',
      );
      await tester.pump();
      expect(find.text('正在装载模型引擎…（bellbird-ming-v79）'), findsOneWidget);

      // Advance to compiling_npu (first-run LiteRT compilation).
      bridge.emitEngineInitProgress(
        EngineInitStage.compilingNpu,
        modelName: 'bellbird-ming-litert-npu',
      );
      await tester.pump();
      expect(
        find.text('正在为本机芯片首次编译加速图，可能需要数十秒，完成后会自动缓存…（bellbird-ming-litert-npu）'),
        findsOneWidget,
      );
      expect(find.byKey(const Key('header_loading_badge')), findsOneWidget);
      final stillDimmed = tester.widget<AnimatedOpacity>(
        find.ancestor(
          of: find.byType(ReadingWindow),
          matching: find.byType(AnimatedOpacity),
        ),
      );
      expect(stillDimmed.opacity, 0.45);

      // Complete initialization and verify all loading chrome clears cleanly.
      nativeInit.complete();
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('engine_loading_stepper')), findsNothing);
      expect(find.byKey(const Key('header_loading_badge')), findsNothing);
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);
      expect(find.text('NPU'), findsNothing);
      final restored = tester.widget<AnimatedOpacity>(
        find.ancestor(
          of: find.byType(ReadingWindow),
          matching: find.byType(AnimatedOpacity),
        ),
      );
      expect(restored.opacity, 1.0);
    },
  );

  testWidgets(
    'Terminal missing and failed init events hide stepper and loading badge',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      for (final stage in [EngineInitStage.missing, EngineInitStage.failed]) {
        final nativeInit = Completer<void>();
        final bridge = FakeVoicePlatformBridge(
          initialization: nativeInit.future,
          autoPlay: false,
          engineStatus: const EngineStatus(ready: false),
        );

        await tester.pumpWidget(
          BellbirdApp(
            key: ValueKey('terminal_${stage.name}'),
            bridge: bridge,
          ),
        );
        await tester.pump(const Duration(milliseconds: 350));

        expect(find.byKey(const Key('engine_loading_stepper')), findsOneWidget);
        expect(find.byKey(const Key('header_loading_badge')), findsOneWidget);

        bridge.emitEngineInitProgress(stage);
        await tester.pump();

        expect(find.byKey(const Key('engine_loading_stepper')), findsNothing);
        expect(find.byKey(const Key('header_loading_badge')), findsNothing);
        expect(find.text('正在扫描本地模型…'), findsNothing);

        nativeInit.complete();
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      }
    },
  );
}
