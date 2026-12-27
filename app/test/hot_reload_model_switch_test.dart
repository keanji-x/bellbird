import 'dart:async';

import 'package:bellbird/features/tts_reading/home_playback_controller.dart';
import 'package:bellbird/features/tts_reading/reading_window.dart';
import 'package:bellbird/core/capabilities/model_capabilities.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/models/model_catalog.dart';
import 'package:bellbird/features/models/model_selection_controller.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/core/platform/models/model_benchmark.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:flutter/services.dart' show PlatformException;
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

class _DeferredBridge extends FakeVoicePlatformBridge {
  _DeferredBridge({
    super.engineStatus,
    super.voices,
    super.defaultVoiceId,
    super.appLanguage,
  }) : super(autoPlay: false);

  Completer<EngineStatus>? nextStatusCompleter;
  Completer<ModelSelectResult>? nextSelectCompleter;
  bool throwOnListVoices = false;
  bool throwOnStartupSnapshot = false;

  @override
  Future<StartupSnapshot> getStartupSnapshot() async {
    if (throwOnStartupSnapshot) {
      throw PlatformException(code: 'SNAPSHOT_ERROR', message: 'boom');
    }
    return super.getStartupSnapshot();
  }

  @override
  Future<List<VoiceItem>> listVoices() async {
    if (throwOnListVoices) {
      listVoicesCalls++;
      throw PlatformException(code: 'NATIVE_ERROR', message: 'boom');
    }
    return super.listVoices();
  }

  @override
  Future<EngineStatus> getEngineStatus() {
    engineStatusCalls++;
    final pending = nextStatusCompleter;
    if (pending != null) {
      nextStatusCompleter = null;
      return pending.future;
    }
    return Future<EngineStatus>.value(engineStatus);
  }

  @override
  Future<ModelSelectResult> selectLocalModel({required String fileName}) {
    selectedLocalModels.add(fileName);
    final pending = nextSelectCompleter;
    if (pending != null) {
      nextSelectCompleter = null;
      return pending.future;
    }
    return Future<ModelSelectResult>.value(selectLocalModelResult);
  }
}

void main() {
  test('EngineStatus and ModelTransferResult parse generation and requiresRestart', () {
    final status = EngineStatus.fromMap({
      'ready': true,
      'engineGeneration': 7,
      'modelName': 'model.qtts',
      'modelSourceKey': 'private_files',
      'htpActive': true,
    });
    expect(status.engineGeneration, 7);
    expect(status.withAcceleration(false).engineGeneration, 7);

    final busyTransfer = ModelTransferResult.fromMap({
      'ok': true,
      'code': 'OK',
      'fileName': 'ming.qtts',
      'initialized': false,
      'requiresRestart': true,
    });
    expect(busyTransfer.ok, isTrue);
    expect(busyTransfer.initialized, isFalse);
    expect(busyTransfer.requiresRestart, isTrue);

    final defaultTransfer = ModelTransferResult.fromMap({'ok': true});
    expect(defaultTransfer.requiresRestart, isFalse);
  });

  test(
    'HomePlaybackController reloads voices when modelName, modelSourceKey, or engineGeneration changes',
    () async {
      final voxVoices = [
        VoiceItem.fromJson(const {
          'voice_id': 'vox_warm',
          'display_name': '温润女播音',
          'language_tag': 'zh-CN',
          'preview_text': '第一段示例。',
        }),
      ];
      final mingVoices = [
        VoiceItem.fromJson(const {
          'voice_id': 'ming_ip_1',
          'display_name': '明音一号',
          'language_tag': 'zh-CN',
          'preview_text': '切换后的示例。',
        }),
      ];
      final overwrittenVoices = [
        VoiceItem.fromJson(const {
          'voice_id': 'vox_v2',
          'display_name': '新版女播音',
          'language_tag': 'zh-CN',
          'preview_text': '同名覆盖后的示例。',
        }),
      ];
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'bbpack:voxcpm2:aaa',
          supportsStyleControl: true,
          htpActive: true,
        ),
        voices: voxVoices,
        defaultVoiceId: 'vox_warm',
        autoPlay: false,
      );
      final ctrl = HomePlaybackController(bridge: bridge, roleApi: null);
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      expect(ctrl.currentVoice.voiceId, 'vox_warm');
      expect(ctrl.engineStatus.supportsStyleControl, isTrue);
      final callsAfterInit = bridge.listVoicesCalls;
      expect(callsAfterInit, 1);

      // Refresh with identical model identity and generation does not spuriously reload voices.
      await ctrl.refreshSystemTtsStatus();
      expect(bridge.listVoicesCalls, callsAfterInit);

      // Switching modelName triggers reloadVoices() and updates capability + voice list.
      bridge.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'ming.qtts',
        modelSourceKey: 'bbpack:voxcpm2:aaa',
        supportsStyleControl: false,
        htpActive: true,
      );
      bridge.voices = mingVoices;
      bridge.defaultVoiceId = 'ming_ip_1';
      await ctrl.refreshSystemTtsStatus();

      expect(bridge.listVoicesCalls, callsAfterInit + 1);
      expect(ctrl.currentVoice.voiceId, 'ming_ip_1');
      expect(ctrl.engineStatus.supportsStyleControl, isFalse);

      // Switching modelSourceKey (same modelName) also triggers reloadVoices().
      bridge.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 3,
        modelName: 'ming.qtts',
        modelSourceKey: 'bbpack:ming:bbb',
        supportsStyleControl: false,
        htpActive: false,
      );
      await ctrl.refreshSystemTtsStatus();
      expect(bridge.listVoicesCalls, callsAfterInit + 2);
      expect(ctrl.engineStatus.htpActive, isFalse);

      // Same-name overwrite: identical modelName & modelSourceKey, bumped engineGeneration.
      bridge.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 4,
        modelName: 'ming.qtts',
        modelSourceKey: 'bbpack:ming:bbb',
        supportsStyleControl: true,
        htpActive: true,
      );
      bridge.voices = overwrittenVoices;
      bridge.defaultVoiceId = 'vox_v2';
      await ctrl.refreshSystemTtsStatus();
      expect(bridge.listVoicesCalls, callsAfterInit + 3);
      expect(ctrl.currentVoice.voiceId, 'vox_v2');
      expect(ctrl.engineStatus.engineGeneration, 4);
    },
  );

  test(
    'concurrent recheckModelPack coalesces instead of dropping follow-up check',
    () async {
      final firstStatus = Completer<EngineStatus>();
      final bridge = _DeferredBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'voice_a',
            'display_name': '音色 A',
            'language_tag': 'zh-CN',
            'preview_text': 'A',
          }),
        ],
        defaultVoiceId: 'voice_a',
      );
      final ctrl = HomePlaybackController(bridge: bridge, roleApi: null);
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      bridge.nextStatusCompleter = firstStatus;
      final call1 = ctrl.recheckModelPack();
      // While call1 is in flight, model switches to B and a second recheck arrives.
      bridge.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'model_b.qtts',
        modelSourceKey: 'private_files',
      );
      bridge.voices = [
        VoiceItem.fromJson(const {
          'voice_id': 'voice_b',
          'display_name': '音色 B',
          'language_tag': 'zh-CN',
          'preview_text': 'B',
        }),
      ];
      bridge.defaultVoiceId = 'voice_b';
      final call2 = ctrl.recheckModelPack();

      firstStatus.complete(
        const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
        ),
      );
      await Future.wait([call1, call2]);

      expect(ctrl.engineStatus.engineGeneration, 2);
      expect(ctrl.engineStatus.modelName, 'model_b.qtts');
      expect(ctrl.currentVoice.voiceId, 'voice_b');
    },
  );

  testWidgets(
    'returning from ModelSelectionPage refreshes home model and active badge updates in-place',
    (tester) async {
      final voxVoices = [
        VoiceItem.fromJson(const {
          'voice_id': 'vox_warm',
          'display_name': '温润女播音',
          'language_tag': 'zh-CN',
          'preview_text': '第一段示例。',
        }),
      ];
      final mingVoices = [
        VoiceItem.fromJson(const {
          'voice_id': 'ming_ip_1',
          'display_name': '明音一号',
          'language_tag': 'zh-CN',
          'preview_text': '切换后的示例。',
        }),
      ];
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'private_files',
          supportsStyleControl: false,
          htpActive: true,
        ),
        voices: voxVoices,
        defaultVoiceId: 'vox_warm',
        appLanguage: 'zh',
        autoPlay: false,
      );
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'voxcpm2.qtts',
          sizeBytes: 1024 * 1024,
          sourceKey: 'private_files',
        ),
        InstalledLocalModel(
          fileName: 'ming.qtts',
          sizeBytes: 2 * 1024 * 1024,
          sourceKey: 'private_files',
        ),
      ];
      bridge.selectLocalModelResult = const ModelSelectResult(
        ok: true,
        code: 'OK',
        selectedFileName: 'ming.qtts',
        initialized: true,
        requiresRestart: false,
      );

      await tester.pumpWidget(
        BellbirdApp(bridge: bridge, roleApi: FakeRoles()),
      );
      await tester.pumpAndSettle();
      expect(find.text('温润女播音'), findsOneWidget);

      // Open ModelSelectionPage via the header model switcher button (PR #115 entry point).
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);

      // Simulate native hot-reload completing when selecting ming.qtts.
      bridge.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'ming.qtts',
        modelSourceKey: 'private_files',
        supportsStyleControl: false,
        htpActive: false,
      );
      bridge.voices = mingVoices;
      bridge.defaultVoiceId = 'ming_ip_1';

      await tester.tap(find.byKey(const Key('installed_model_row_ming.qtts')));
      await tester.pumpAndSettle();

      // Hot-reload activation automatically pops manage page back to home and
      // displays the new model's voice + confirmation snackbar.
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.text('明音一号'), findsOneWidget);
      expect(find.text('已切换模型'), findsOneWidget);
    },
  );

  testWidgets(
    'popping ModelSelectionPage before selectLocalModel completes still refreshes home without errors',
    (tester) async {
      final selectCompleter = Completer<ModelSelectResult>();
      final bridge = _DeferredBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'private_files',
          supportsStyleControl: false,
          htpActive: true,
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'vox_warm',
            'display_name': '温润女播音',
            'language_tag': 'zh-CN',
            'preview_text': '第一段示例。',
          }),
        ],
        defaultVoiceId: 'vox_warm',
        appLanguage: 'zh',
      );
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'voxcpm2.qtts',
          sizeBytes: 1024 * 1024,
          sourceKey: 'private_files',
        ),
        InstalledLocalModel(
          fileName: 'ming.qtts',
          sizeBytes: 2 * 1024 * 1024,
          sourceKey: 'private_files',
        ),
      ];
      bridge.nextSelectCompleter = selectCompleter;

      await tester.pumpWidget(
        BellbirdApp(bridge: bridge, roleApi: FakeRoles()),
      );
      await tester.pumpAndSettle();
      expect(find.text('温润女播音'), findsOneWidget);

      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('installed_model_row_ming.qtts')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      // Option A: pops immediately into TerminalBootWorkspace without waiting for selectLocalModel.
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);
      expect(find.byKey(const Key('boot_switch_model_btn')), findsNothing);

      // Now hot-reload completes on native side after ModelSelectionPage is unmounted.
      bridge.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'ming.qtts',
        modelSourceKey: 'private_files',
        supportsStyleControl: false,
        htpActive: false,
      );
      bridge.voices = [
        VoiceItem.fromJson(const {
          'voice_id': 'ming_ip_1',
          'display_name': '明音一号',
          'language_tag': 'zh-CN',
          'preview_text': '切换后的示例。',
        }),
      ];
      bridge.defaultVoiceId = 'ming_ip_1';
      selectCompleter.complete(
        const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'ming.qtts',
          initialized: true,
          requiresRestart: false,
        ),
      );
      await tester.pumpAndSettle();

      expect(tester.takeException(), isNull);
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.text('明音一号'), findsOneWidget);
    },
  );

  test('InstalledLocalModel.matchesActiveEngine compares localFileStamp for bare .qtts', () {
    const itemV1 = InstalledLocalModel(
      fileName: 'model.qtts',
      sizeBytes: 1024,
      sourceKey: 'private_files',
      localFileStamp: '1024:100',
    );
    const statusV1 = EngineStatus(
      ready: true,
      engineGeneration: 1,
      modelName: 'model.qtts',
      modelSourceKey: 'private_files',
      localFileStamp: '1024:100',
    );
    const statusV2 = EngineStatus(
      ready: true,
      engineGeneration: 2,
      modelName: 'model.qtts',
      modelSourceKey: 'private_files',
      localFileStamp: '2048:200',
    );
    expect(itemV1.matchesActiveEngine(statusV1), isTrue);
    expect(itemV1.matchesActiveEngine(statusV2), isFalse);
  });

  testWidgets(
    'ModelSelectionPage refreshes actual engine state when selectLocalModel falls back or unloads',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
          localFileStamp: '100:1',
          supportsStyleControl: false,
          htpActive: true,
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'voice_a',
            'display_name': '音色 A',
            'language_tag': 'zh-CN',
            'preview_text': 'A',
          }),
        ],
        defaultVoiceId: 'voice_a',
        appLanguage: 'zh',
        autoPlay: false,
      );
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'model_a.qtts',
          sizeBytes: 1024,
          sourceKey: 'private_files',
          localFileStamp: '100:1',
        ),
        InstalledLocalModel(
          fileName: 'model_b.qtts',
          sizeBytes: 2048,
          sourceKey: 'private_files',
          localFileStamp: '200:2',
        ),
        InstalledLocalModel(
          fileName: 'model_c.qtts',
          sizeBytes: 3072,
          sourceKey: 'private_files',
          localFileStamp: '300:3',
        ),
      ];
      bridge.selectLocalModelResult = const ModelSelectResult(
        ok: true,
        code: 'OK',
        selectedFileName: 'model_b.qtts',
        initialized: false,
        requiresRestart: true,
      );

      await tester.pumpWidget(
        BellbirdApp(bridge: bridge, roleApi: FakeRoles()),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();

      // Simulate B failing to load and engine falling back to C.
      bridge.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'model_c.qtts',
        modelSourceKey: 'private_files',
        localFileStamp: '300:3',
        supportsStyleControl: false,
        htpActive: false,
      );
      bridge.voices = [
        VoiceItem.fromJson(const {
          'voice_id': 'voice_c',
          'display_name': '音色 C',
          'language_tag': 'zh-CN',
          'preview_text': 'C',
        }),
      ];
      bridge.defaultVoiceId = 'voice_c';

      await tester.tap(find.byKey(const Key('installed_model_row_model_b.qtts')));
      await tester.pumpAndSettle();

      // Option A pops immediately into calibration and returns to actual fallback model C.
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.text('音色 C'), findsOneWidget);
      expect(find.text('已设为默认模型，重启应用后生效'), findsOneWidget);

      // Reopening ModelSelectionPage reflects actual fallback model C instead of stale A.
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_model_c.qtts')),
          matching: find.text('当前使用'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_model_a.qtts')),
          matching: find.text('当前使用'),
        ),
        findsNothing,
      );
    },
  );

  testWidgets(
    'BenchmarkPage switch syncs home even when popped before selectLocalModel completes',
    (tester) async {
      final selectCompleter = Completer<ModelSelectResult>();
      final bridge = _DeferredBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
          supportsStyleControl: false,
          htpActive: true,
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'voice_a',
            'display_name': '音色 A',
            'language_tag': 'zh-CN',
            'preview_text': 'A',
          }),
        ],
        defaultVoiceId: 'voice_a',
        appLanguage: 'zh',
      );
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'model_a.qtts',
          sizeBytes: 1024,
          sourceKey: 'private_files',
        ),
        InstalledLocalModel(
          fileName: 'model_b.qtts',
          sizeBytes: 2048,
          sourceKey: 'private_files',
        ),
      ];
      bridge.nextSelectCompleter = selectCompleter;

      await tester.pumpWidget(
        BellbirdApp(bridge: bridge, roleApi: FakeRoles()),
      );
      await tester.pumpAndSettle();

      // Open BenchmarkPage via ReadingSettingsSheet.
      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('settings_benchmark_row')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('benchmark_page')), findsOneWidget);

      // Pick model_b.qtts and trigger switch.
      await tester.tap(find.byKey(const Key('benchmark_model_pill')));
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(
          Key(
            'benchmark_picker_option_${ModelBenchmarkRecord.recordKey('private_files', 'model_b.qtts')}',
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('benchmark_switch_model_btn')));
      await tester.pump();

      // Pop back to home while selectLocalModel is still in flight.
      await tester.tap(find.byKey(const Key('benchmark_back_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('benchmark_page')), findsNothing);

      // Switch completes after BenchmarkPage unmounted.
      bridge.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'model_b.qtts',
        modelSourceKey: 'private_files',
        supportsStyleControl: false,
        htpActive: false,
      );
      bridge.voices = [
        VoiceItem.fromJson(const {
          'voice_id': 'voice_b',
          'display_name': '音色 B',
          'language_tag': 'zh-CN',
          'preview_text': 'B',
        }),
      ];
      bridge.defaultVoiceId = 'voice_b';
      selectCompleter.complete(
        const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'model_b.qtts',
          initialized: true,
          requiresRestart: false,
        ),
      );
      await tester.pumpAndSettle();

      expect(tester.takeException(), isNull);
      expect(find.text('音色 B'), findsOneWidget);
    },
  );

  testWidgets(
    'BenchmarkPage distinguishes overwritten same-name .qtts files by localFileStamp',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model.qtts',
          modelSourceKey: 'private_files',
          localFileStamp: '100:1',
          supportsStyleControl: false,
          htpActive: true,
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'voice_a',
            'display_name': '音色 A',
            'language_tag': 'zh-CN',
            'preview_text': 'A',
          }),
        ],
        defaultVoiceId: 'voice_a',
        appLanguage: 'zh',
        autoPlay: false,
      );
      // On-disk model.qtts has been overwritten with a new stamp (200:2).
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'model.qtts',
          sizeBytes: 2048,
          sourceKey: 'private_files',
          localFileStamp: '200:2',
        ),
      ];

      await tester.pumpWidget(
        BellbirdApp(bridge: bridge, roleApi: FakeRoles()),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('settings_benchmark_row')));
      await tester.pumpAndSettle();

      // Open the model picker: both the active running v1 (100:1) and new on-disk v2 (200:2) appear distinctly.
      await tester.tap(find.byKey(const Key('benchmark_model_pill')));
      await tester.pumpAndSettle();
      final pickerKey = ModelBenchmarkRecord.recordKey(
        'private_files',
        'model.qtts',
      );
      expect(find.byKey(Key('benchmark_picker_option_$pickerKey#100:1')), findsOneWidget);
      expect(find.byKey(Key('benchmark_picker_option_$pickerKey#200:2')), findsOneWidget);
      expect(find.textContaining('当前使用'), findsOneWidget);
      expect(find.textContaining('已安装'), findsOneWidget);
    },
  );

  testWidgets(
    'ModelSelectionPage ignores stale out-of-order _refreshEngineStatus responses',
    (tester) async {
      final staleStatusCompleter = Completer<EngineStatus>();
      final freshStatusCompleter = Completer<EngineStatus>();
      final statusQueue = <Completer<EngineStatus>>[
        staleStatusCompleter,
        freshStatusCompleter,
      ];
      final bridge = _QueuedStatusBridge(
        statusQueue: statusQueue,
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
          localFileStamp: '100:1',
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'voice_a',
            'display_name': '音色 A',
            'language_tag': 'zh-CN',
            'preview_text': 'A',
          }),
        ],
        defaultVoiceId: 'voice_a',
        appLanguage: 'zh',
      );
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'model_a.qtts',
          sizeBytes: 1024,
          sourceKey: 'private_files',
          localFileStamp: '100:1',
        ),
        InstalledLocalModel(
          fileName: 'model_b.qtts',
          sizeBytes: 2048,
          sourceKey: 'private_files',
          localFileStamp: '200:2',
        ),
        InstalledLocalModel(
          fileName: 'model_c.qtts',
          sizeBytes: 3072,
          sourceKey: 'private_files',
          localFileStamp: '300:3',
        ),
      ];
      bridge.selectLocalModelResult = const ModelSelectResult(
        ok: true,
        code: 'OK',
        selectedFileName: 'model_b.qtts',
        initialized: true,
      );

      final store = ModelStoreController(
        bridge: bridge,
        guide: DeviceModelGuideInfo.fallback(),
        engineStatus: bridge.engineStatus,
      );
      addTearDown(store.dispose);

      final langController = AppLanguageController()..setPreference(AppLanguage.zh);
      addTearDown(langController.dispose);
      await tester.pumpWidget(
        AppLanguageScope(
          controller: langController,
          child: MaterialApp(
            home: ModelSelectionPage(
              bridge: bridge,
              store: store,
              palette: MorandiPalette.defaultSurface,
              guide: DeviceModelGuideInfo.fallback(),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Queue two overlapping refreshEngineStatus() calls (out-of-order resolution).
      bridge.useQueue = true;
      final staleCall = store.refreshEngineStatus();
      final freshCall = store.refreshEngineStatus();

      // Newer status (model_c) resolves FIRST.
      freshStatusCompleter.complete(
        const EngineStatus(
          ready: true,
          engineGeneration: 3,
          modelName: 'model_c.qtts',
          modelSourceKey: 'private_files',
          localFileStamp: '300:3',
        ),
      );
      await freshCall;
      await tester.pumpAndSettle();

      // Older status (model_a) arrives LATE and must NOT overwrite model_c badge.
      staleStatusCompleter.complete(
        const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
          localFileStamp: '100:1',
        ),
      );
      await staleCall;
      await tester.pumpAndSettle();

      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_model_c.qtts')),
          matching: find.text('当前使用'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_model_a.qtts')),
          matching: find.text('当前使用'),
        ),
        findsNothing,
      );
    },
  );

  testWidgets(
    'ModelSelectionPage passes item.localFileStamp when opening BenchmarkPage for overwritten .qtts',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model.qtts',
          modelSourceKey: 'private_files',
          localFileStamp: '100:1',
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'voice_a',
            'display_name': '音色 A',
            'language_tag': 'zh-CN',
            'preview_text': 'A',
          }),
        ],
        defaultVoiceId: 'voice_a',
        appLanguage: 'zh',
        autoPlay: false,
      );
      // On-disk file has newer stamp (200:2) than running engine (100:1).
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'model.qtts',
          sizeBytes: 2048,
          sourceKey: 'private_files',
          localFileStamp: '200:2',
        ),
      ];

      await tester.pumpWidget(
        BellbirdApp(bridge: bridge, roleApi: FakeRoles()),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();

      // Open benchmark directly from the overwritten local row.
      await tester.tap(find.byKey(const Key('model_bench_trigger_model.qtts')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('benchmark_page')), findsOneWidget);
      // Because localFileStamp 200:2 != active 100:1, BenchmarkPage treats it as inactive and offers switch.
      expect(find.byKey(const Key('benchmark_switch_model_btn')), findsOneWidget);
      expect(find.byKey(const Key('benchmark_start_btn')), findsNothing);
    },
  );

  testWidgets(
    'TTS to Music switch pops immediately, shows music boot calibration without switch link, advances stages, and lands on music workspace',
    (tester) async {
      const testCatalogJson = '''
{
  "schemaVersion": 1,
  "updatedAt": "2026-12-27",
  "models": [
    {
      "id": "ming_dense",
      "name": "Ming 3.0",
      "sizeBytes": 1000,
      "capabilities": ["tts"],
      "status": "available",
      "targets": {
        "v79": { "version": "v1", "fileName": "bellbird-ming-v79.bbpack", "sizeBytes": 1000, "sha256": "", "cnPath": "", "intlUrl": "" }
      }
    },
    {
      "id": "ace_flash",
      "name": "ACE Flash",
      "sizeBytes": 2000,
      "capabilities": ["music_generation"],
      "status": "available",
      "targets": {
        "v79": { "version": "v1", "fileName": "bellbird-ace-flash-v79.bbpack", "sizeBytes": 2000, "sha256": "", "cnPath": "", "intlUrl": "" }
      }
    }
  ]
}
''';
      final previousCatalog = ModelCatalog.active;
      addTearDown(() => ModelCatalog.updateActive(previousCatalog));

      final selectCompleter = Completer<ModelSelectResult>();
      final bridge = _DeferredBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modality: 'tts',
          engineGeneration: 1,
          modelName: 'bellbird-ming-v79',
          modelSourceKey: 'bbpack:bellbird-ming-v79:1',
          supportsStyleControl: false,
          htpActive: true,
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'ming_ip_1',
            'display_name': '明音一号',
            'language_tag': 'zh-CN',
            'preview_text': '你好。',
          }),
        ],
        defaultVoiceId: 'ming_ip_1',
        appLanguage: 'zh',
      )..remoteCatalogJson = testCatalogJson;
      bridge.musicFavorites = const [
        MusicFavorite(
          id: 'fav_switch_music',
          title: 'Night Drive',
          presetId: 'rainy_jazz',
          seed: 7,
          bpm: 92,
          caption: 'warm jazz',
          durationMs: 30000,
          sizeBytes: 5760044,
          createdAtMs: 1700000000000,
        ),
      ];
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'bellbird-ming-v79',
          sizeBytes: 1000,
          sourceKey: 'bbpack:bellbird-ming-v79:1',
          modelId: 'ming_dense',
          packId: 'bellbird-ming-v79',
          format: 'bbpack',
        ),
        InstalledLocalModel(
          fileName: 'bellbird-ace-flash-v79',
          sizeBytes: 2000,
          sourceKey: 'bbpack:bellbird-ace-flash-v79:2',
          modelId: 'ace_flash',
          packId: 'bellbird-ace-flash-v79',
          format: 'bbpack',
        ),
      ];
      bridge.nextSelectCompleter = selectCompleter;

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();
      expect(find.byType(ReadingWindow), findsOneWidget);

      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(const Key('installed_model_row_bellbird-ace-flash-v79')),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      // Immediate 0ms reveal of calibration stage with target music icon/label and hidden footer link.
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);
      expect(find.byKey(const Key('boot_modality_icon_music')), findsOneWidget);
      expect(find.text('ACE Flash'), findsOneWidget);
      expect(find.byKey(const Key('boot_switch_model_btn')), findsNothing);
      expect(find.byType(ReadingWindow), findsNothing);

      // Advance via EngineInitProgress events.
      bridge.emitEngineInitProgress(
        EngineInitStage.verifying,
        modelName: 'ACE Flash',
        modality: ModelModality.music,
      );
      await tester.pumpAndSettle();
      expect(find.text('校准中 · 34%'), findsOneWidget);

      bridge.emitEngineInitProgress(
        EngineInitStage.loadingEngine,
        modelName: 'ACE Flash',
        modality: ModelModality.music,
      );
      await tester.pumpAndSettle();
      expect(find.text('校准中 · 64%'), findsOneWidget);

      bridge.emitEngineInitProgress(
        EngineInitStage.ready,
        modelName: 'ACE Flash',
        modality: ModelModality.music,
      );
      await tester.pumpAndSettle();
      expect(find.text('校准中 · 100%'), findsOneWidget);

      // Complete switch to Music engine.
      bridge.engineStatus = const EngineStatus(
        ready: true,
        modality: 'music',
        engineGeneration: 2,
        modelName: 'ace_flash.qtts',
        modelSourceKey: 'bbpack:bellbird-ace-flash-v79:2',
        htpActive: true,
      );
      bridge.voices = const [];
      selectCompleter.complete(
        const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'bellbird-ace-flash-v79',
          initialized: true,
          requiresRestart: false,
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.byKey(const Key('music_play_btn')), findsOneWidget);
      expect(find.text('已切换模型'), findsOneWidget);
    },
  );

  testWidgets(
    'Music to TTS switch deactivates music immediately, shows TTS calibration, and lands on ReadingWindow',
    (tester) async {
      const testCatalogJson = '''
{
  "schemaVersion": 1,
  "updatedAt": "2026-12-27",
  "models": [
    {
      "id": "ming_dense",
      "name": "Ming 3.0",
      "sizeBytes": 1000,
      "capabilities": ["tts"],
      "status": "available",
      "targets": {
        "v79": { "version": "v1", "fileName": "bellbird-ming-v79.bbpack", "sizeBytes": 1000, "sha256": "", "cnPath": "", "intlUrl": "" }
      }
    },
    {
      "id": "ace_flash",
      "name": "ACE Flash",
      "sizeBytes": 2000,
      "capabilities": ["music_generation"],
      "status": "available",
      "targets": {
        "v79": { "version": "v1", "fileName": "bellbird-ace-flash-v79.bbpack", "sizeBytes": 2000, "sha256": "", "cnPath": "", "intlUrl": "" }
      }
    }
  ]
}
''';
      final previousCatalog = ModelCatalog.active;
      addTearDown(() => ModelCatalog.updateActive(previousCatalog));

      final selectCompleter = Completer<ModelSelectResult>();
      final bridge = _DeferredBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modality: 'music',
          engineGeneration: 1,
          modelName: 'ace_flash.qtts',
          modelSourceKey: 'bbpack:bellbird-ace-flash-v79:2',
          htpActive: true,
        ),
        voices: const [],
        appLanguage: 'zh',
      )..remoteCatalogJson = testCatalogJson;
      bridge.musicFavorites = const [
        MusicFavorite(
          id: 'fav_switch_tts',
          title: 'Morning Loop',
          presetId: 'rainy_jazz',
          seed: 9,
          bpm: 90,
          caption: 'jazz',
          durationMs: 30000,
          sizeBytes: 5760044,
          createdAtMs: 1700000000000,
        ),
      ];
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'bellbird-ace-flash-v79',
          sizeBytes: 2000,
          sourceKey: 'bbpack:bellbird-ace-flash-v79:2',
          modelId: 'ace_flash',
          packId: 'bellbird-ace-flash-v79',
          format: 'bbpack',
        ),
        InstalledLocalModel(
          fileName: 'bellbird-ming-v79',
          sizeBytes: 1000,
          sourceKey: 'bbpack:bellbird-ming-v79:1',
          modelId: 'ming_dense',
          packId: 'bellbird-ming-v79',
          format: 'bbpack',
        ),
      ];
      bridge.nextSelectCompleter = selectCompleter;

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('music_play_btn')), findsOneWidget);

      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(const Key('installed_model_row_bellbird-ming-v79')),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);
      expect(find.byKey(const Key('boot_modality_icon_tts')), findsOneWidget);
      expect(find.text('Ming 3.0'), findsOneWidget);
      expect(find.byKey(const Key('boot_switch_model_btn')), findsNothing);
      expect(find.byKey(const Key('music_play_btn')), findsNothing);

      bridge.emitEngineInitProgress(
        EngineInitStage.loadingEngine,
        modelName: 'Ming 3.0',
        modality: ModelModality.tts,
      );
      await tester.pumpAndSettle();
      expect(find.text('校准中 · 64%'), findsOneWidget);

      bridge.engineStatus = const EngineStatus(
        ready: true,
        modality: 'tts',
        engineGeneration: 2,
        modelName: 'bellbird-ming-v79',
        modelSourceKey: 'bbpack:bellbird-ming-v79:1',
        htpActive: true,
      );
      bridge.voices = [
        VoiceItem.fromJson(const {
          'voice_id': 'ming_ip_1',
          'display_name': '灵小柔',
          'language_tag': 'zh-CN',
          'preview_text': '你好。',
        }),
      ];
      bridge.defaultVoiceId = 'ming_ip_1';
      selectCompleter.complete(
        const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'bellbird-ming-v79',
          initialized: true,
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.byType(ReadingWindow), findsOneWidget);
      expect(find.text('灵小柔'), findsOneWidget);
      expect(find.text('已切换模型'), findsOneWidget);
    },
  );

  testWidgets(
    'Tapping already-active model pops cleanly without calling selectLocalModel or entering boot calibration',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'private_files',
          htpActive: true,
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'vox_warm',
            'display_name': '温润女播音',
            'language_tag': 'zh-CN',
            'preview_text': '示例。',
          }),
        ],
        defaultVoiceId: 'vox_warm',
        appLanguage: 'zh',
        autoPlay: false,
      );
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'voxcpm2.qtts',
          sizeBytes: 1024,
          sourceKey: 'private_files',
        ),
        InstalledLocalModel(
          fileName: 'ming.qtts',
          sizeBytes: 2048,
          sourceKey: 'private_files',
        ),
      ];

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('installed_model_row_voxcpm2.qtts')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));

      expect(bridge.selectedLocalModels, isEmpty);
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.text('温润女播音'), findsOneWidget);
    },
  );

  testWidgets(
    'Failed Music-to-TTS switch exits calibration, restores music workspace, and shows feedback snackbar',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modality: 'music',
          engineGeneration: 1,
          modelName: 'ace_flash.qtts',
          modelSourceKey: 'bbpack:bellbird-ace-flash-v79:2',
          htpActive: true,
        ),
        voices: const [],
        appLanguage: 'zh',
        autoPlay: false,
      );
      bridge.musicFavorites = const [
        MusicFavorite(
          id: 'fav_fail_restore',
          title: 'Stay Tuned',
          presetId: 'rainy_jazz',
          seed: 5,
          bpm: 92,
          caption: 'jazz',
          durationMs: 30000,
          sizeBytes: 5760044,
          createdAtMs: 1700000000000,
        ),
      ];
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'bellbird-ace-flash-v79',
          sizeBytes: 2000,
          sourceKey: 'bbpack:bellbird-ace-flash-v79:2',
          modelId: 'ace_flash',
          packId: 'bellbird-ace-flash-v79',
          format: 'bbpack',
        ),
        InstalledLocalModel(
          fileName: 'bellbird-ming-v79',
          sizeBytes: 1000,
          sourceKey: 'bbpack:bellbird-ming-v79:1',
          modelId: 'ming_dense',
          packId: 'bellbird-ming-v79',
          format: 'bbpack',
        ),
      ];
      bridge.selectLocalModelResult = const ModelSelectResult(
        ok: false,
        code: 'RELOAD_DRAIN_TIMEOUT',
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('music_play_btn')), findsOneWidget);

      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(const Key('installed_model_row_bellbird-ming-v79')),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.byKey(const Key('music_play_btn')), findsOneWidget);
      expect(find.text('无法切换该模型，请确认文件存在'), findsOneWidget);

      // Verify UNTRUSTED_SIGNATURE error code surfaces its localized feedback too.
      bridge.selectLocalModelResult = const ModelSelectResult(
        ok: false,
        code: 'UNTRUSTED_SIGNATURE',
      );
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(const Key('installed_model_row_bellbird-ming-v79')),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.byKey(const Key('music_play_btn')), findsOneWidget);
      expect(find.textContaining('签名校验未通过'), findsOneWidget);
    },
  );

  testWidgets(
    'Switching to a private local .qtts never displays the raw filename on TerminalBootWorkspace',
    (tester) async {
      final selectCompleter = Completer<ModelSelectResult>();
      final bridge = _DeferredBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'private_files',
          htpActive: true,
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'vox_warm',
            'display_name': '温润女播音',
            'language_tag': 'zh-CN',
            'preview_text': '示例。',
          }),
        ],
        defaultVoiceId: 'vox_warm',
        appLanguage: 'zh',
      );
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'voxcpm2.qtts',
          sizeBytes: 1024,
          sourceKey: 'private_files',
        ),
        InstalledLocalModel(
          fileName: 'my_secret_personal_voice.qtts',
          sizeBytes: 2048,
          sourceKey: 'private_files',
        ),
      ];
      bridge.nextSelectCompleter = selectCompleter;

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(
          const Key('installed_model_row_my_secret_personal_voice.qtts'),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);
      expect(find.byKey(const Key('boot_model_short_name')), findsNothing);
      expect(find.textContaining('my_secret_personal_voice'), findsNothing);

      selectCompleter.complete(
        const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'my_secret_personal_voice.qtts',
          initialized: true,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
    },
  );

  testWidgets(
    'ModelStoreController.switching blocks concurrent transfers/deletes/switches and disables manage actions',
    (tester) async {
      final selectCompleter = Completer<ModelSelectResult>();
      final bridge = _DeferredBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
        ),
        voices: const [],
        appLanguage: 'zh',
      );
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'model_a.qtts',
          sizeBytes: 1024,
          sourceKey: 'private_files',
        ),
        InstalledLocalModel(
          fileName: 'model_b.qtts',
          sizeBytes: 2048,
          sourceKey: 'private_files',
        ),
      ];
      bridge.nextSelectCompleter = selectCompleter;

      final store = ModelStoreController(
        bridge: bridge,
        guide: DeviceModelGuideInfo.fallback(),
        engineStatus: bridge.engineStatus,
      );
      addTearDown(store.dispose);

      final langController = AppLanguageController()..setPreference(AppLanguage.zh);
      addTearDown(langController.dispose);
      await tester.pumpWidget(
        AppLanguageScope(
          controller: langController,
          child: MaterialApp(
            home: ModelSelectionPage(
              bridge: bridge,
              store: store,
              palette: MorandiPalette.defaultSurface,
              guide: DeviceModelGuideInfo.fallback(),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final switchFuture = store.selectInstalledModel('model_b.qtts');
      await tester.pump();
      expect(store.switching, isTrue);

      // Concurrent actions are ignored while switching.
      await store.selectInstalledModel('model_a.qtts');
      expect(bridge.selectedLocalModels, ['model_b.qtts']);
      final deleted = await store.deleteInstalledModel(
        bridge.installedLocalModels.last,
      );
      expect(deleted, isFalse);
      await store.importFromFile();
      expect(store.hasActiveTransfer, isFalse);

      // Delete & import buttons are disabled in UI while switching.
      final deleteBtn = tester.widget<IconButton>(
        find.byKey(const Key('delete_model_btn_model_b.qtts')),
      );
      expect(deleteBtn.onPressed, isNull);
      final importBtn = tester.widget<InkWell>(
        find.descendant(
          of: find.byKey(const Key('model_manage_import_file_btn')),
          matching: find.byType(InkWell),
        ),
      );
      expect(importBtn.onTap, isNull);
      final importFolderBtn = tester.widget<InkWell>(
        find.byKey(const Key('model_manage_import_btn')),
      );
      expect(importFolderBtn.onTap, isNull);

      selectCompleter.complete(
        const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'model_b.qtts',
          initialized: true,
        ),
      );
      await switchFuture;
      await tester.pumpAndSettle();
      expect(store.switching, isFalse);
    },
  );

  testWidgets(
    'Settings gear is disabled while model switch calibration is in progress',
    (tester) async {
      final selectCompleter = Completer<ModelSelectResult>();
      final bridge = _DeferredBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
          htpActive: true,
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'voice_a',
            'display_name': '音色 A',
            'language_tag': 'zh-CN',
            'preview_text': 'A',
          }),
        ],
        defaultVoiceId: 'voice_a',
        appLanguage: 'zh',
      );
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'model_a.qtts',
          sizeBytes: 1024,
          sourceKey: 'private_files',
        ),
        InstalledLocalModel(
          fileName: 'model_b.qtts',
          sizeBytes: 2048,
          sourceKey: 'private_files',
        ),
      ];
      bridge.nextSelectCompleter = selectCompleter;

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('installed_model_row_model_b.qtts')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);
      final settingsBtn = tester.widget<IconButton>(
        find.byKey(const Key('system_settings_btn')),
      );
      expect(settingsBtn.onPressed, isNull);

      // Even tapping the disabled gear cannot open Settings or Benchmark.
      await tester.tap(
        find.byKey(const Key('system_settings_btn')),
        warnIfMissed: false,
      );
      await tester.pump(const Duration(milliseconds: 200));
      expect(find.byKey(const Key('settings_benchmark_row')), findsNothing);
      expect(find.byKey(const Key('benchmark_page')), findsNothing);

      selectCompleter.complete(
        const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'model_b.qtts',
          initialized: true,
        ),
      );
      await tester.pumpAndSettle();

      // Settings gear re-enables cleanly after switch exits calibration.
      final settingsBtnAfter = tester.widget<IconButton>(
        find.byKey(const Key('system_settings_btn')),
      );
      expect(settingsBtnAfter.onPressed, isNotNull);
    },
  );

  testWidgets(
    'Throwing during listVoices on model switch exits TerminalBootWorkspace cleanly',
    (tester) async {
      final selectCompleter = Completer<ModelSelectResult>();
      final bridge = _DeferredBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
          htpActive: true,
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'voice_a',
            'display_name': '音色 A',
            'language_tag': 'zh-CN',
            'preview_text': 'A',
          }),
        ],
        defaultVoiceId: 'voice_a',
        appLanguage: 'zh',
      );
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'model_a.qtts',
          sizeBytes: 1024,
          sourceKey: 'private_files',
        ),
        InstalledLocalModel(
          fileName: 'model_b.qtts',
          sizeBytes: 2048,
          sourceKey: 'private_files',
        ),
      ];
      bridge.nextSelectCompleter = selectCompleter;

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('installed_model_row_model_b.qtts')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);

      bridge.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'model_b.qtts',
        modelSourceKey: 'private_files',
        htpActive: false,
      );
      bridge.throwOnListVoices = true;
      selectCompleter.complete(
        const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'model_b.qtts',
          initialized: true,
        ),
      );
      await tester.pumpAndSettle();

      expect(tester.takeException(), isNull);
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.byKey(const Key('retry_voice_load')), findsOneWidget);
    },
  );

  test(
    'Switching from unready engine to ready TTS while modelSwitching hydrates TTS voices',
    () async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(ready: false),
        voices: const [],
        appLanguage: 'zh',
        autoPlay: false,
      );
      final ctrl = HomePlaybackController(bridge: bridge, roleApi: null);
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      expect(ctrl.engineStatus.ready, isFalse);
      expect(ctrl.voices, isEmpty);

      final token = ctrl.beginModelSwitch(
        targetModality: ModelModality.tts,
        targetModelLabel: 'Ming 3.0',
      );
      expect(ctrl.modelSwitching, isTrue);

      bridge.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'bellbird-ming-v79',
        modelSourceKey: 'bbpack:bellbird-ming-v79:1',
        modality: 'tts',
        htpActive: true,
      );
      bridge.voices = [
        VoiceItem.fromJson(const {
          'voice_id': 'ming_ip_1',
          'display_name': '灵小柔',
          'language_tag': 'zh-CN',
          'preview_text': '你好。',
        }),
      ];
      bridge.defaultVoiceId = 'ming_ip_1';

      await ctrl.refreshSystemTtsStatus();
      ctrl.endModelSwitch(token);

      expect(ctrl.engineStatus.ready, isTrue);
      expect(ctrl.loading, isFalse);
      expect(ctrl.voices.map((v) => v.voiceId), ['ming_ip_1']);
      expect(ctrl.currentVoice.voiceId, 'ming_ip_1');
    },
  );

  testWidgets(
    'Throwing in getStartupSnapshot during hot reload clears stale voices, shows retry, and recovers on recheck',
    (tester) async {
      final selectCompleter = Completer<ModelSelectResult>();
      final bridge = _DeferredBridge(
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
          supportsStyleControl: true,
          htpActive: true,
        ),
        voices: [
          VoiceItem.fromJson(const {
            'voice_id': 'voice_a',
            'display_name': '音色 A',
            'language_tag': 'zh-CN',
            'preview_text': 'A',
          }),
        ],
        defaultVoiceId: 'voice_a',
        appLanguage: 'zh',
      );
      bridge.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'model_a.qtts',
          sizeBytes: 1024,
          sourceKey: 'private_files',
        ),
        InstalledLocalModel(
          fileName: 'model_b.qtts',
          sizeBytes: 2048,
          sourceKey: 'private_files',
        ),
      ];
      bridge.nextSelectCompleter = selectCompleter;

      final roles = FakeRoles()..active = 'natural';
      await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: roles));
      await tester.pumpAndSettle();
      expect(find.text('标准自然'), findsOneWidget);

      await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('installed_model_row_model_b.qtts')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));
      expect(find.byKey(const Key('boot_calibration_scale')), findsOneWidget);

      // Switch succeeds into TTS B (non-style), but getStartupSnapshot throws during reloadVoices().
      bridge.engineStatus = const EngineStatus(
        ready: true,
        engineGeneration: 2,
        modelName: 'model_b.qtts',
        modelSourceKey: 'private_files',
        supportsStyleControl: false,
        htpActive: false,
      );
      bridge.voices = [
        VoiceItem.fromJson(const {
          'voice_id': 'voice_b',
          'display_name': '音色 B',
          'language_tag': 'zh-CN',
          'preview_text': 'B',
        }),
      ];
      bridge.defaultVoiceId = 'voice_b';
      bridge.throwOnStartupSnapshot = true;
      selectCompleter.complete(
        const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'model_b.qtts',
          initialized: true,
        ),
      );
      await tester.pumpAndSettle();

      // Stale voices/catalog are cleared so retry_voice_load surfaces cleanly.
      expect(tester.takeException(), isNull);
      expect(find.byKey(const Key('boot_calibration_scale')), findsNothing);
      expect(find.byKey(const Key('retry_voice_load')), findsOneWidget);

      // Next retry (or same-generation recheck on resume) recovers TTS B's voices cleanly.
      bridge.throwOnStartupSnapshot = false;
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('retry_voice_load')), findsNothing);
      expect(find.text('音色 B'), findsOneWidget);
    },
  );
}

class _QueuedStatusBridge extends FakeVoicePlatformBridge {
  _QueuedStatusBridge({
    required this.statusQueue,
    super.engineStatus,
    super.voices,
    super.defaultVoiceId,
    super.appLanguage,
  }) : super(autoPlay: false);

  final List<Completer<EngineStatus>> statusQueue;
  bool useQueue = false;
  int _modelSelectionStatusIdx = 0;

  @override
  Future<EngineStatus> getEngineStatus() {
    engineStatusCalls++;
    if (useQueue && _modelSelectionStatusIdx < statusQueue.length) {
      return statusQueue[_modelSelectionStatusIdx++].future;
    }
    return Future<EngineStatus>.value(engineStatus);
  }
}
