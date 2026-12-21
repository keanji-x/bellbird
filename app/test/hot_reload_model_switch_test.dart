import 'dart:async';

import 'package:bellbird/controllers/home_playback_controller.dart';
import 'package:bellbird/l10n/app_strings.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/models/model_benchmark.dart';
import 'package:bellbird/models/model_guide_info.dart';
import 'package:bellbird/models/voice_models.dart';
import 'package:bellbird/screens/model_selection_page.dart';
import 'package:bellbird/services/tts_platform_channel.dart';
import 'package:bellbird/theme/morandi_palettes.dart';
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

      // Active badge updates inside ModelSelectionPage without needing to pop first.
      final mingRow = find.byKey(const Key('installed_model_row_ming.qtts'));
      final voxRow = find.byKey(const Key('installed_model_row_voxcpm2.qtts'));
      expect(
        find.descendant(of: mingRow, matching: find.text('当前使用')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: voxRow, matching: find.text('当前使用')),
        findsNothing,
      );

      // Popping back to BraunVoiceHome rechecks and displays the new model's voice.
      await tester.tap(find.byKey(const Key('model_selection_back_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.text('明音一号'), findsOneWidget);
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

      // Pop back to home while selectLocalModel is still in flight.
      await tester.tap(find.byKey(const Key('model_selection_back_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.text('温润女播音'), findsOneWidget);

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

      // UI reflects actual fallback model C instead of stale A.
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
      await tester.tap(find.byKey(const Key('model_selection_back_btn')));
      await tester.pumpAndSettle();
      expect(find.text('音色 C'), findsOneWidget);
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

      final langController = AppLanguageController()..setPreference(AppLanguage.zh);
      addTearDown(langController.dispose);
      await tester.pumpWidget(
        AppLanguageScope(
          controller: langController,
          child: MaterialApp(
            home: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.defaultSurface,
              guide: DeviceModelGuideInfo.fallback(),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Enable queued status responses for the two overlapping _refreshEngineStatus() calls.
      bridge.useQueue = true;
      await tester.tap(find.byKey(const Key('installed_model_row_model_b.qtts')));
      await tester.pump();
      await tester.tap(find.byKey(const Key('installed_model_row_model_c.qtts')));
      await tester.pump();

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
