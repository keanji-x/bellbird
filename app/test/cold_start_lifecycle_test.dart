import 'dart:async';

import 'package:bellbird/main.dart';
import 'package:bellbird/core/capabilities/model_capabilities.dart';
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

class _ReloadGateBridge extends FakeVoicePlatformBridge {
  _ReloadGateBridge({
    super.autoPlay = false,
    super.initialization,
    super.cachedModality,
    super.cachedModelLabel,
    super.cachedPaletteKey,
    super.cachedTitle,
    super.engineStatus,
    super.voices,
  });

  final List<Completer<void>> initGates = [];

  @override
  Future<EngineStatus> getEngineStatus() async {
    engineStatusCalls++;
    if (initGates.isNotEmpty) {
      await initGates.removeAt(0).future;
    } else {
      await initialization;
    }
    return engineStatus;
  }
}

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

      // Stage 1 (First frame during ensureInitialized, 0–280ms quiet window):
      // Neutral Slate Mist shell, zero ReadingWindow/placeholder title, zero fake play button, no NPU/CPU badge.
      final headerLoading = tester.widget<VoiceHeader>(
        find.byType(VoiceHeader),
      );
      expect(headerLoading.palette.key, MorandiPalette.defaultSurface.key);
      expect(headerLoading.htpActive, isNull);
      expect(find.byType(ReadingWindow), findsNothing);
      expect(find.byKey(const Key('play_pause_btn')), findsNothing);
      expect(find.text('Bellbird'), findsNothing);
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
      // Persisted neutral appearance hint (including modality) for next cold start.
      expect(bridge.cachedPaletteKey, MorandiPalette.slateMist.key);
      expect(bridge.cachedTitle, '标准自然');
      expect(bridge.cachedModality, 'tts');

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

      // Still in 0–280ms quiet window: palette is restored, zero text/reading window flashes.
      final headerQuiet = tester.widget<VoiceHeader>(find.byType(VoiceHeader));
      expect(headerQuiet.palette.key, MorandiPalette.lilacSmoke.key);
      expect(
        headerQuiet.palette.surfaceTop,
        MorandiPalette.lilacSmoke.surfaceTop,
      );
      expect(headerQuiet.htpActive, isNull);
      expect(find.byType(ReadingWindow), findsNothing);
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.text('Calm & Deep'), findsNothing);
      expect(find.text('NPU'), findsNothing);

      // Past 280ms: boot stage fades in with cached title & calibration scale (still zero ReadingWindow).
      await tester.pump(const Duration(milliseconds: 280));
      await tester.pump(const Duration(milliseconds: 240));
      expect(find.text('Calm & Deep'), findsOneWidget);
      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);
      expect(find.byType(ReadingWindow), findsNothing);

      nativeInit.complete();
      await tester.pumpAndSettle();

      final headerStage2 = tester.widget<VoiceHeader>(find.byType(VoiceHeader));
      expect(headerStage2.palette.key, MorandiPalette.lilacSmoke.key);
      expect(headerStage2.htpActive, isTrue);
      expect(find.text('Calm & Deep'), findsOneWidget);
      expect(find.text('Across the quiet harbor at dawn,'), findsOneWidget);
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
            'modality': 'music',
            'modelLabel': 'ACE Flash',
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
      expect(snap.lastModality, ModelModality.music);
      expect(snap.modelLabel, 'ACE Flash');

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
      'modality': 'tts',
    });
    expect(verifying.stage, EngineInitStage.verifying);
    expect(verifying.modelName, 'bellbird-ming-v79');
    expect(verifying.modality, ModelModality.tts);
    expect(
      EngineInitProgress.fromMap({'stage': 'loading_engine'}).stage,
      EngineInitStage.loadingEngine,
    );
    final compiling = EngineInitProgress.fromMap({
      'stage': 'compiling_npu',
      'modelName': 'bellbird-ming-litert-npu',
      'modality': 'music',
    });
    expect(compiling.stage, EngineInitStage.compilingNpu);
    expect(compiling.modelName, 'bellbird-ming-litert-npu');
    expect(compiling.modality, ModelModality.music);
    expect(
      EngineInitProgress.fromMap({'stage': 'ready'}).modality,
      isNull,
    );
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
    'Fast cold start (<280ms) never flickers calibration scale, loading badge, or ReadingWindow',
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

      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.byKey(const Key('engine_loading_stepper')), findsNothing);
      expect(find.byKey(const Key('header_loading_badge')), findsNothing);
      expect(find.byKey(const Key('boot_switch_model_btn')), findsNothing);
      expect(find.byType(ReadingWindow), findsNothing);
      expect(find.byKey(const Key('play_pause_btn')), findsNothing);

      nativeInit.complete();
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.byKey(const Key('engine_loading_stepper')), findsNothing);
      expect(find.byKey(const Key('header_loading_badge')), findsNothing);
      expect(find.byType(ReadingWindow), findsOneWidget);
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);
      expect(find.text('NPU'), findsNothing);
    },
  );

  testWidgets(
    'Slow cold start (>=280ms) shows Braun calibration scale, never renders ReadingWindow, advances stages, and clears on ready',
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

      // Emit discovering before the 280ms anti-flicker window elapses.
      bridge.emitEngineInitProgress(EngineInitStage.discovering);
      await tester.pump(const Duration(milliseconds: 279));
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.byKey(const Key('engine_loading_stepper')), findsNothing);
      expect(find.byKey(const Key('header_loading_badge')), findsNothing);
      expect(find.byType(ReadingWindow), findsNothing);

      // Cross 280ms threshold.
      await tester.pump(const Duration(milliseconds: 1));
      await tester.pump(const Duration(milliseconds: 240));
      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);
      expect(find.byKey(const Key('engine_loading_stepper')), findsOneWidget);
      expect(find.byKey(const Key('header_loading_badge')), findsOneWidget);
      expect(find.byKey(const Key('boot_modality_icon_unknown')), findsOneWidget);
      expect(find.byKey(const Key('boot_switch_model_btn')), findsOneWidget);
      expect(find.byKey(const Key('play_pause_btn')), findsNothing);
      expect(find.byType(ReadingWindow), findsNothing);
      expect(find.text('校准中'), findsOneWidget);
      expect(find.text('正在扫描本地模型…'), findsOneWidget);
      expect(find.text('校准中 · 14%'), findsOneWidget);

      // Advance to verifying (with TTS modality hint).
      bridge.emitEngineInitProgress(
        EngineInitStage.verifying,
        modelName: 'bellbird-ming-v79',
        modality: ModelModality.tts,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('boot_modality_icon_tts')), findsOneWidget);
      expect(find.text('校准中 · 34%'), findsOneWidget);
      expect(find.text('正在校验模型…（bellbird-ming-v79）'), findsOneWidget);

      // Advance to loading_engine.
      bridge.emitEngineInitProgress(
        EngineInitStage.loadingEngine,
        modelName: 'bellbird-ming-v79',
        modality: ModelModality.tts,
      );
      await tester.pumpAndSettle();
      expect(find.text('校准中 · 64%'), findsOneWidget);
      expect(find.text('正在装载模型引擎…（bellbird-ming-v79）'), findsOneWidget);

      // Advance to compiling_npu (first-run LiteRT compilation).
      bridge.emitEngineInitProgress(
        EngineInitStage.compilingNpu,
        modelName: 'bellbird-ming-litert-npu',
        modality: ModelModality.tts,
      );
      await tester.pumpAndSettle();
      expect(find.text('校准中 · 62%'), findsOneWidget);
      expect(
        find.text('正在为本机芯片首次编译加速图，可能需要数十秒，完成后会自动缓存…（bellbird-ming-litert-npu）'),
        findsOneWidget,
      );
      expect(find.byKey(const Key('header_loading_badge')), findsOneWidget);
      expect(find.byType(ReadingWindow), findsNothing);

      // Complete initialization and verify cross-fade into TTS workspace.
      nativeInit.complete();
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.byKey(const Key('engine_loading_stepper')), findsNothing);
      expect(find.byKey(const Key('header_loading_badge')), findsNothing);
      expect(find.byType(ReadingWindow), findsOneWidget);
      expect(find.byKey(const Key('header_backend_npu_icon')), findsOneWidget);
      expect(find.text('NPU'), findsNothing);
    },
  );

  testWidgets(
    'Music cold start shows music icon and calibration scale with zero ReadingWindow, and persists music appearance on ready',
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
        cachedModality: 'music',
        cachedModelLabel: 'ACE Flash',
        cachedPaletteKey: MorandiPalette.slateMist.key,
        cachedTitle: '深夜钢琴 · Lo-Fi',
        engineStatus: const EngineStatus(
          ready: true,
          modality: 'music',
          modelName: 'ace_flash.qtts',
          modelSourceKey: 'bbpack:ace-flash-v79:1',
          htpActive: true,
        ),
        voices: const [],
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pump(const Duration(milliseconds: 280));
      await tester.pump(const Duration(milliseconds: 240));

      expect(find.byKey(const Key('boot_modality_icon_music')), findsOneWidget);
      expect(find.byKey(const Key('header_modality_icon_music')), findsOneWidget);
      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);
      expect(find.text('ACE Flash'), findsOneWidget);
      expect(find.text('深夜钢琴 · Lo-Fi'), findsOneWidget);
      expect(find.byType(ReadingWindow), findsNothing);
      expect(find.byKey(const Key('play_pause_btn')), findsNothing);

      nativeInit.complete();
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.byType(ReadingWindow), findsNothing);
      expect(bridge.cachedModality, 'music');
      expect(bridge.cachedPaletteKey, isNotNull);
      expect(bridge.cachedTitle, isNotEmpty);
      expect(bridge.saveUiAppearanceCalls, greaterThan(0));
    },
  );

  testWidgets(
    'Boot footer switch model link meets 48dp touch target, navigates to ModelSelectionPage, and handles disableAnimations',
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
        cachedModality: 'tts',
      );

      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(
            size: Size(360, 720),
            disableAnimations: true,
          ),
          child: BellbirdApp(bridge: bridge),
        ),
      );
      await tester.pump(const Duration(milliseconds: 300));

      final btn = find.byKey(const Key('boot_switch_model_btn'));
      expect(btn, findsOneWidget);
      expect(tester.getSize(btn).height, greaterThanOrEqualTo(48.0));

      // Stage changes snap immediately under disableAnimations without exceptions.
      bridge.emitEngineInitProgress(
        EngineInitStage.loadingEngine,
        modelName: 'bellbird-ming-v79',
      );
      await tester.pump();
      expect(find.text('校准中 · 64%'), findsOneWidget);
      expect(tester.takeException(), isNull);

      await tester.tap(btn);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);

      nativeInit.complete();
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'Music engine resume and ModelSelectionPage pop never trigger reloadVoices or flash boot stage',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          modality: 'music',
          engineGeneration: 7,
          modelName: 'ace_flash.qtts',
          modelSourceKey: 'bbpack:ace-flash-v79:1',
          htpActive: true,
        ),
        voices: const [],
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      final statusCallsAfterReady = bridge.engineStatusCalls;
      expect(find.byKey(const Key('music_play_btn')), findsOneWidget);
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);

      // 1. App resume with same generation music engine: 0 extra reloadVoices().
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pump();
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      await tester.pumpAndSettle();
      // Only 1 getEngineStatus() from refreshSystemTtsStatus(), NOT a 2nd from reloadVoices().
      expect(bridge.engineStatusCalls, statusCallsAfterReady + 1);
      expect(find.byKey(const Key('music_play_btn')), findsOneWidget);
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);

      // 2. Open ModelSelectionPage via header switcher and immediately pop back.
      final callsBeforeNav = bridge.engineStatusCalls;
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      tester.state<NavigatorState>(find.byType(Navigator)).pop();
      await tester.pumpAndSettle();

      expect(bridge.engineStatusCalls, callsBeforeNav + 1);
      expect(find.byKey(const Key('music_play_btn')), findsOneWidget);
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
    },
  );

  testWidgets(
    'AnimatedSwitcher ignores pointer, semantics, and focus on exiting stage during 260ms fade-out',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final roles = FakeRoles()..active = 'natural';
      final bridge = _ReloadGateBridge(
        autoPlay: false,
        engineStatus: const EngineStatus(
          ready: true,
          modality: 'music',
          engineGeneration: 1,
          modelName: 'ace_flash.qtts',
          modelSourceKey: 'bbpack:ace-flash-v79:1',
          htpActive: true,
        ),
        voices: const [],
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('music_play_btn')), findsOneWidget);
      final radioStartsBefore = bridge.musicStartCalls.length;

      // Switch to TTS engine: first getEngineStatus() (refreshSystemTtsStatus) completes
      // immediately with generation 2; second getEngineStatus() (reloadVoices) blocks
      // on reloadGate while the music stage fades out over 260ms.
      final refreshGate = Completer<void>()..complete();
      final reloadGate = Completer<void>();
      bridge.initGates.addAll([refreshGate, reloadGate]);
      bridge.engineStatus = const EngineStatus(
        ready: true,
        modality: 'tts',
        engineGeneration: 2,
        modelName: 'model.qtts',
        htpActive: true,
        supportsStyleControl: true,
      );
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));

      final exitingMusicBtn = find.byKey(const Key('music_play_btn'));
      expect(exitingMusicBtn, findsOneWidget);
      final ignoreAncestors = find.ancestor(
        of: exitingMusicBtn,
        matching: find.byType(IgnorePointer),
      );
      expect(
        ignoreAncestors.evaluate().any(
          (e) => (e.widget as IgnorePointer).ignoring,
        ),
        isTrue,
      );
      expect(
        find.ancestor(
          of: exitingMusicBtn,
          matching: find.byType(ExcludeSemantics),
        ),
        findsWidgets,
      );
      expect(
        find.ancestor(
          of: exitingMusicBtn,
          matching: find.byType(ExcludeFocus),
        ),
        findsWidgets,
      );
      await tester.tap(exitingMusicBtn, warnIfMissed: false);
      await tester.pump();
      expect(bridge.musicStartCalls.length, radioStartsBefore);
      reloadGate.complete();
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'Cross-modality init event and hot reload never leak stale title or palette onto TerminalBootWorkspace',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final nativeInit = Completer<void>();
      final bridge = _ReloadGateBridge(
        initialization: nativeInit.future,
        autoPlay: false,
        cachedModality: 'music',
        cachedModelLabel: 'ACE Flash',
        cachedPaletteKey: MorandiPalette.oatKhaki.key,
        cachedTitle: '深夜钢琴 · Lo-Fi',
        engineStatus: const EngineStatus(
          ready: true,
          modality: 'tts',
          engineGeneration: 1,
          modelName: 'model.qtts',
          htpActive: true,
          supportsStyleControl: true,
        ),
      );
      final roles = _BlockingRoles(nativeInit.future, active: 'natural');

      await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
      await tester.pump(const Duration(milliseconds: 280));
      await tester.pump(const Duration(milliseconds: 240));
      expect(find.byKey(const Key('boot_modality_icon_music')), findsOneWidget);
      expect(find.text('深夜钢琴 · Lo-Fi'), findsOneWidget);

      // Native reports a TTS model during boot: stale music title & palette clear immediately.
      bridge.emitEngineInitProgress(
        EngineInitStage.verifying,
        modelName: 'bellbird-ming-v79',
        modality: ModelModality.tts,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('boot_modality_icon_tts')), findsOneWidget);
      expect(find.text('深夜钢琴 · Lo-Fi'), findsNothing);
      expect(find.text('ACE Flash'), findsNothing);
      expect(find.text('bellbird-ming-v79'), findsOneWidget);
      final headerAfterMismatch = tester.widget<VoiceHeader>(
        find.byType(VoiceHeader),
      );
      expect(headerAfterMismatch.palette.key, MorandiPalette.defaultSurface.key);

      // Finish cold start into TTS.
      nativeInit.complete();
      await tester.pumpAndSettle();
      expect(find.byType(ReadingWindow), findsOneWidget);

      // Hot-reload switching to music must NOT re-display stale TTS title/palette from snapshot.
      bridge.cachedModality = 'tts';
      bridge.cachedTitle = '标准自然';
      bridge.cachedModelLabel = 'Old TTS';
      bridge.cachedPaletteKey = MorandiPalette.lilacSmoke.key;
      final refreshGate = Completer<void>()..complete();
      final reloadGate = Completer<void>();
      bridge.initGates.addAll([refreshGate, reloadGate]);
      bridge.engineStatus = const EngineStatus(
        ready: true,
        modality: 'music',
        engineGeneration: 2,
        modelName: 'ace_flash.qtts',
        modelSourceKey: 'bbpack:ace-flash-v79:1',
        htpActive: true,
      );

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 280));
      await tester.pump(const Duration(milliseconds: 240));

      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);
      expect(find.text('标准自然'), findsNothing);
      expect(find.text('Old TTS'), findsNothing);
      expect(find.byKey(const Key('boot_modality_icon_unknown')), findsOneWidget);

      reloadGate.complete();
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'Legacy cache without modality clears old title and palette when live progress reports modality',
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
        cachedModality: null,
        cachedPaletteKey: MorandiPalette.oatKhaki.key,
        cachedTitle: '沉稳低声',
        engineStatus: const EngineStatus(
          ready: true,
          modality: 'music',
          modelName: 'ace_flash.qtts',
          modelSourceKey: 'bbpack:ace-flash-v79:1',
          htpActive: true,
        ),
        voices: const [],
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pump(const Duration(milliseconds: 280));
      await tester.pump(const Duration(milliseconds: 240));
      expect(find.text('沉稳低声'), findsOneWidget);
      expect(find.byKey(const Key('boot_modality_icon_unknown')), findsOneWidget);

      bridge.emitEngineInitProgress(
        EngineInitStage.verifying,
        modelName: 'ace-flash',
        modality: ModelModality.music,
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('boot_modality_icon_music')), findsOneWidget);
      expect(find.text('沉稳低声'), findsNothing);
      expect(find.text('ace-flash'), findsOneWidget);
      final header = tester.widget<VoiceHeader>(find.byType(VoiceHeader));
      expect(header.palette.key, MorandiPalette.defaultSurface.key);

      nativeInit.complete();
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'Late mismatched or legacy getStartupSnapshot never overwrites live init progress modality',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      for (final staleModality in <String?>['tts', null]) {
        final snapshotGate = Completer<StartupSnapshot>();
        final nativeInit = Completer<void>();
        final bridge = _DelayedSnapshotBridge(
          snapshotFuture: snapshotGate.future,
          initialization: nativeInit.future,
        );

        await tester.pumpWidget(
          BellbirdApp(
            key: ValueKey('late_snapshot_${staleModality ?? 'legacy'}'),
            bridge: bridge,
          ),
        );
        await tester.pump();

        // Live progress arrives BEFORE getStartupSnapshot() resolves.
        bridge.emitEngineInitProgress(
          EngineInitStage.verifying,
          modelName: 'ace-flash',
          modality: ModelModality.music,
        );
        await tester.pump(const Duration(milliseconds: 280));
        await tester.pump(const Duration(milliseconds: 240));
        expect(find.byKey(const Key('boot_modality_icon_music')), findsOneWidget);
        expect(find.text('ace-flash'), findsOneWidget);

        // Now deliver a stale cross-modality or legacy (null modality) snapshot.
        snapshotGate.complete(
          StartupSnapshot(
            appLanguage: 'zh',
            paletteKey: MorandiPalette.oatKhaki.key,
            title: '沉稳低声',
            lastModality: parseOptionalModality(staleModality),
            modelLabel: 'old-tts-label',
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('boot_modality_icon_music')), findsOneWidget);
        expect(find.text('沉稳低声'), findsNothing);
        expect(find.text('old-tts-label'), findsNothing);
        expect(find.text('ace-flash'), findsOneWidget);
        final header = tester.widget<VoiceHeader>(find.byType(VoiceHeader));
        expect(header.palette.key, MorandiPalette.defaultSurface.key);

        nativeInit.complete();
        await tester.pumpAndSettle();
      }
    },
  );

  testWidgets(
    'Terminal missing, failed, and deferred init events hide stepper and header loading badge',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      for (final stage in [
        EngineInitStage.missing,
        EngineInitStage.failed,
        EngineInitStage.deferred,
      ]) {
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
        expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
        expect(find.byKey(const Key('header_loading_badge')), findsNothing);
        expect(find.text('正在扫描本地模型…'), findsNothing);

        nativeInit.complete();
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      }
    },
  );
}

class _DelayedSnapshotBridge extends FakeVoicePlatformBridge {
  _DelayedSnapshotBridge({
    required this.snapshotFuture,
    super.initialization,
  }) : super(
         autoPlay: false,
         engineStatus: const EngineStatus(
           ready: true,
           modality: 'music',
           modelName: 'ace_flash.qtts',
           modelSourceKey: 'bbpack:ace-flash-v79:1',
           htpActive: true,
         ),
         voices: const [],
       );

  final Future<StartupSnapshot> snapshotFuture;

  @override
  Future<StartupSnapshot> getStartupSnapshot() => snapshotFuture;
}
