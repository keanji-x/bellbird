import 'dart:async';
import 'dart:convert';

import 'package:bellbird/features/tts_reading/home_playback_controller.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

const _sha = '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef';

final _testCatalogJson = jsonEncode({
  'schemaVersion': 1,
  'updatedAt': '2026-12-21T00:00:00Z',
  'models': [
    {
      'id': 'voxcpm2',
      'name': 'VoxCPM2',
      'status': 'available',
      'sizeBytes': 100 * 1024 * 1024,
      'capabilities': ['tts'],
      'targets': {
        'v79': {
          'version': '1.0.0',
          'fileName': 'voxcpm2-v79.bbpack',
          'sha256': _sha,
          'sizeBytes': 100 * 1024 * 1024,
          'cnPath': 'models/voxcpm2-v79.bbpack',
          'intlUrl': 'https://huggingface.co/xiejiann/bellbird/resolve/main/voxcpm2-v79.bbpack',
        },
      },
    },
  ],
});

const _sm8750Guide = DeviceModelGuideInfo(
  socModel: 'SM8750',
  hardware: 'qcom',
  board: 'sun',
  displaySocCode: 'SM8750',
  chipNameZh: '骁龙 8 至尊版',
  chipNameEn: 'Snapdragon 8 Elite',
  vendor: 'qualcomm',
  targetTag: 'qnn:v79',
  hexagonArch: 'v79',
  supportTier: 'verified',
  appVersionCode: 400,
);

Widget _wrapPage({
  required FakeVoicePlatformBridge bridge,
  required bool onboarding,
  DeviceModelGuideInfo? guide,
  Future<void> Function()? onModelReady,
  AppLanguage lang = AppLanguage.zh,
}) {
  final langController = AppLanguageController()..setPreference(lang);
  return AppLanguageScope(
    controller: langController,
    child: MaterialApp(
      home: Scaffold(
        body: ModelSelectionPage(
          bridge: bridge,
          palette: MorandiPalette.defaultSurface,
          guide: guide ?? _sm8750Guide,
          engineStatus: bridge.engineStatus,
          onboarding: onboarding,
          onModelReady: onModelReady,
        ),
      ),
    ),
  );
}

class _DelayedVoiceBridge extends FakeVoicePlatformBridge {
  _DelayedVoiceBridge({
    super.engineStatus,
    super.voices,
    super.defaultVoiceId,
    super.deviceModelGuideInfo,
  }) : super(autoPlay: false);

  Completer<void>? selectCompleter;
  Completer<ModelDownloadProgress?>? activeDownloadCompleter;
  int listInstalledCalls = 0;

  @override
  Future<ModelDownloadProgress?> getActiveModelDownload() async {
    final pending = activeDownloadCompleter;
    if (pending != null) {
      return pending.future;
    }
    return super.getActiveModelDownload();
  }

  @override
  Future<void> setDefaultVoiceId(String voiceId) async {
    final pending = selectCompleter;
    if (pending != null) {
      await pending.future;
    }
    defaultVoiceId = voiceId;
  }

  @override
  Future<List<InstalledLocalModel>> listInstalledLocalModels() async {
    listInstalledCalls++;
    return super.listInstalledLocalModels();
  }
}

void main() {
  setUp(() {
    ModelSelectionPage.resetDownloadTrackingForTest();
  });
  test('ModelDownloadProgress.fromMap parses optional seq/code/initialized/requiresRestart', () {
    final full = ModelDownloadProgress.fromMap({
      'state': 'failed',
      'fileName': 'voxcpm2-v79.bbpack',
      'downloadedBytes': 100,
      'totalBytes': 100,
      'progress': 1.0,
      'bytesPerSecond': 0,
      'requestId': 9,
      'seq': 12,
      'code': 'OK',
      'initialized': false,
      'requiresRestart': true,
    });
    expect(full.seq, 12);
    expect(full.code, 'OK');
    expect(full.initialized, isFalse);
    expect(full.requiresRestart, isTrue);
    expect(full.isTerminal, isTrue);

    final minimal = ModelDownloadProgress.fromMap({
      'state': 'downloading',
      'fileName': 'voxcpm2-v79.bbpack',
    });
    expect(minimal.seq, isNull);
    expect(minimal.code, isNull);
    expect(minimal.initialized, isNull);
    expect(minimal.requiresRestart, isNull);
    expect(minimal.isTerminal, isFalse);
  });

  test('HomePlaybackController preserves paletteEpoch across repeated !ready refreshes', () async {
    final bridge = FakeVoicePlatformBridge(
      engineStatus: const EngineStatus(ready: false),
      voices: const [],
      deviceModelGuideInfo: _sm8750Guide,
      autoPlay: false,
    );
    final ctrl = HomePlaybackController(bridge: bridge, roleApi: null);
    addTearDown(ctrl.dispose);
    await ctrl.voiceLoad;

    final epochAtOnboarding = ctrl.paletteEpoch;
    await ctrl.refreshSystemTtsStatus();
    await ctrl.refreshSystemTtsStatus();
    expect(ctrl.paletteEpoch, epochAtOnboarding);
    expect(ctrl.missingModel, isTrue);

    // Transitioning ready -> !ready must still reset canvas and bump paletteEpoch.
    bridge.engineStatus = const EngineStatus(
      ready: true,
      modelName: 'model.qtts',
      modelSourceKey: 'private_files',
    );
    bridge.voices = FakeVoicePlatformBridge.sampleSpeakers();
    await ctrl.recheckModelPack();
    expect(ctrl.missingModel, isFalse);
    final epochWhenReady = ctrl.paletteEpoch;

    bridge.engineStatus = const EngineStatus(ready: false);
    await ctrl.refreshSystemTtsStatus();
    expect(ctrl.missingModel, isTrue);
    expect(ctrl.paletteEpoch, greaterThan(epochWhenReady));
  });

  testWidgets(
    'onboarding download UI survives app paused/resumed lifecycle without destroying State',
    (tester) async {
      final downloadCompleter = Completer<ModelTransferResult>();
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(ready: false),
        voices: const [],
        deviceModelGuideInfo: _sm8750Guide,
        appLanguage: 'zh',
        autoPlay: false,
      )
        ..remoteCatalogJson = _testCatalogJson
        ..onDownloadModel = () => downloadCompleter.future;

      await tester.pumpWidget(
        BellbirdApp(bridge: bridge, roleApi: FakeRoles()),
      );
      await tester.pumpAndSettle();

      final initialState = tester.state(find.byType(ModelSelectionPage));

      // Start download on onboarding page.
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pump();
      expect(bridge.downloadModelCalls, 1);

      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 40 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 0.4,
          bytesPerSecond: 12 * 1024 * 1024,
          requestId: 1,
          seq: 1,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);
      expect(find.textContaining('40%'), findsOneWidget);
      expect(find.textContaining('12.0 MB/s'), findsOneWidget);

      // Background and return to foreground -> triggers refreshSystemTtsStatus().
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();

      // Exact same State instance remains mounted with progress intact.
      expect(tester.state(find.byType(ModelSelectionPage)), same(initialState));
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);
      expect(find.textContaining('40%'), findsOneWidget);
      expect(find.textContaining('12.0 MB/s'), findsOneWidget);
      expect(find.byKey(const Key('model_primary_cta')), findsNothing);

      // Finish download cleanly.
      downloadCompleter.complete(
        const ModelTransferResult(ok: true, code: 'OK', initialized: true),
      );
      await tester.pumpAndSettle();
    },
  );

  for (final onboarding in [false, true]) {
    testWidgets(
      'reentering ModelSelectionPage(onboarding: $onboarding) reattaches to active download, cancels, and completes cleanly',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          engineStatus: EngineStatus(
            ready: !onboarding,
            modelName: onboarding ? '' : 'existing.qtts',
            modelSourceKey: onboarding ? '' : 'private_files',
          ),
          voices: const [],
          deviceModelGuideInfo: _sm8750Guide,
          appLanguage: 'zh',
          autoPlay: false,
        )
          ..remoteCatalogJson = _testCatalogJson
          ..activeModelDownload = const ModelDownloadProgress(
            state: 'downloading',
            fileName: 'voxcpm2-v79.bbpack',
            downloadedBytes: 50 * 1024 * 1024,
            totalBytes: 100 * 1024 * 1024,
            progress: 0.5,
            bytesPerSecond: 10 * 1024 * 1024,
            requestId: 77,
            seq: 10,
          );

        var onModelReadyCalls = 0;
        await tester.pumpWidget(
          _wrapPage(
            bridge: bridge,
            onboarding: onboarding,
            onModelReady: () async {
              onModelReadyCalls++;
            },
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('model_download_progress')), findsOneWidget);
        expect(find.textContaining('50%'), findsOneWidget);
        expect(find.textContaining('10.0 MB/s'), findsOneWidget);

        // Cancel button triggers native cancelModelDownload().
        await tester.tap(find.byKey(const Key('model_cancel_download_btn')));
        await tester.pump();
        expect(bridge.cancelModelDownloadCalls, 1);

        // Older seq snapshot must not override newer progress or completed terminal.
        bridge.downloadProgressController.add(
          const ModelDownloadProgress(
            state: 'downloading',
            fileName: 'voxcpm2-v79.bbpack',
            downloadedBytes: 10 * 1024 * 1024,
            totalBytes: 100 * 1024 * 1024,
            progress: 0.1,
            requestId: 77,
            seq: 9,
          ),
        );
        await tester.pump();
        expect(find.textContaining('50%'), findsOneWidget);

        // Terminal completed event settles UI, refreshes lists, and calls onModelReady.
        bridge.installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'voxcpm2-v79.bbpack',
            sizeBytes: 100 * 1024 * 1024,
            format: 'bbpack',
            packId: 'voxcpm2-v79',
            modelId: 'voxcpm2',
            modelFile: 'model.qtts',
          ),
        ];
        bridge.activeModelDownload = null;
        final statusCallsBefore = bridge.engineStatusCalls;
        final benchCallsBefore = bridge.getModelBenchmarksCalls;
        bridge.downloadProgressController.add(
          const ModelDownloadProgress(
            state: 'completed',
            fileName: 'voxcpm2-v79.bbpack',
            downloadedBytes: 100 * 1024 * 1024,
            totalBytes: 100 * 1024 * 1024,
            progress: 1.0,
            requestId: 77,
            seq: 11,
            code: 'OK',
            initialized: true,
            requiresRestart: false,
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('model_download_progress')), findsNothing);
        expect(onModelReadyCalls, 1);
        expect(bridge.engineStatusCalls, greaterThan(statusCallsBefore));
        expect(bridge.getModelBenchmarksCalls, greaterThan(benchCallsBefore));

        // Late stale seq=10 snapshot must never resurrect downloading UI after seq=11 terminal.
        bridge.downloadProgressController.add(
          const ModelDownloadProgress(
            state: 'downloading',
            fileName: 'voxcpm2-v79.bbpack',
            downloadedBytes: 50 * 1024 * 1024,
            totalBytes: 100 * 1024 * 1024,
            progress: 0.5,
            requestId: 77,
            seq: 10,
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('model_download_progress')), findsNothing);
      },
    );
  }

  testWidgets(
    'reattached manage page handles failed/cancelled terminals and fallback guide refresh',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'existing.qtts',
          modelSourceKey: 'private_files',
        ),
        voices: const [],
        deviceModelGuideInfo: _sm8750Guide,
        appLanguage: 'zh',
        autoPlay: false,
      )
        ..remoteCatalogJson = _testCatalogJson
        ..activeModelDownload = const ModelDownloadProgress(
          state: 'extracting',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 60 * 1024 * 1024,
          totalBytes: 120 * 1024 * 1024,
          progress: 0.5,
          requestId: 5,
          seq: 20,
        );

      var onModelReadyCalls = 0;
      await tester.pumpWidget(
        _wrapPage(
          bridge: bridge,
          onboarding: false,
          // Simulate BraunVoiceHome passing fallback() when modelGuideInfo is null while ready.
          guide: DeviceModelGuideInfo.fallback(),
          onModelReady: () async {
            onModelReadyCalls++;
          },
        ),
      );
      await tester.pumpAndSettle();

      // Reattached after _refreshGuide() resolved SM8750.
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);
      expect(find.textContaining('50%'), findsOneWidget);

      // Install succeeded but requires restart (state=failed, code=OK, initialized=false).
      bridge.activeModelDownload = null;
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'failed',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 100 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 1.0,
          requestId: 5,
          seq: 21,
          code: 'OK',
          initialized: false,
          requiresRestart: true,
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_download_progress')), findsNothing);
      expect(onModelReadyCalls, 1);

      // Live non-terminal event reattaches and settles cleanly on cancelled.
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 25 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 0.25,
          requestId: 6,
          seq: 22,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);
      expect(find.textContaining('25%'), findsOneWidget);

      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'cancelled',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 25 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 0.25,
          requestId: 6,
          seq: 23,
          code: 'CANCELLED',
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsNothing);
      expect(onModelReadyCalls, 1);

      // Reattach again and verify real failure terminal settles cleanly.
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 30 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 0.3,
          requestId: 7,
          seq: 24,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);

      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'failed',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 30 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 0.3,
          requestId: 7,
          seq: 25,
          code: 'NETWORK_ERROR',
          initialized: false,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsNothing);
      expect(onModelReadyCalls, 1);
    },
  );

  testWidgets(
    'recreated ModelSelectionPage instances emit strictly increasing download requestIds',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(ready: false),
        voices: const [],
        deviceModelGuideInfo: _sm8750Guide,
        appLanguage: 'zh',
        autoPlay: false,
      )
        ..remoteCatalogJson = _testCatalogJson
        ..downloadModelResult = const ModelTransferResult(
          ok: false,
          code: 'CANCELLED',
        );

      await tester.pumpWidget(_wrapPage(bridge: bridge, onboarding: true));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();
      final firstId = bridge.lastDownloadRequestId;

      // Replace with a brand-new State instance using a distinct UniqueKey.
      await tester.pumpWidget(
        KeyedSubtree(
          key: UniqueKey(),
          child: _wrapPage(bridge: bridge, onboarding: true),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();
      final secondId = bridge.lastDownloadRequestId;

      expect(firstId, isNotNull);
      expect(secondId, isNotNull);
      expect(secondId!, greaterThan(firstId!));
    },
  );

  testWidgets(
    'reattached completed terminal unmounting page inside onModelReady skips post-await bridge calls',
    (tester) async {
      final bridge = _DelayedVoiceBridge(
        engineStatus: const EngineStatus(ready: false),
        voices: const [],
        deviceModelGuideInfo: _sm8750Guide,
      )..activeModelDownload = const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 80 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 0.8,
          requestId: 301,
          seq: 40,
        );

      var readyCalls = 0;
      await tester.pumpWidget(
        _wrapPage(
          bridge: bridge,
          onboarding: true,
          onModelReady: () async {
            readyCalls++;
            await tester.pumpWidget(const MaterialApp(home: SizedBox.shrink()));
          },
        ),
      );
      await tester.pumpAndSettle();

      final installedBefore = bridge.listInstalledCalls;
      final statusBefore = bridge.engineStatusCalls;
      final benchBefore = bridge.getModelBenchmarksCalls;

      bridge.activeModelDownload = null;
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'completed',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 100 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 1.0,
          requestId: 301,
          seq: 41,
          code: 'OK',
          initialized: true,
          requiresRestart: false,
        ),
      );
      await tester.pumpAndSettle();

      expect(tester.takeException(), isNull);
      expect(readyCalls, 1);
      expect(bridge.listInstalledCalls, installedBefore);
      expect(bridge.engineStatusCalls, statusBefore);
      expect(bridge.getModelBenchmarksCalls, benchBefore);
    },
  );

  testWidgets(
    'terminal completed arriving during getActiveModelDownload window settles and deduplicates onModelReady per requestId',
    (tester) async {
      final downloadCompleter = Completer<ModelTransferResult>();
      final bridge = _DelayedVoiceBridge(
        engineStatus: const EngineStatus(ready: false),
        voices: const [],
        deviceModelGuideInfo: _sm8750Guide,
      )
        ..remoteCatalogJson = _testCatalogJson
        ..onDownloadModel = () => downloadCompleter.future;

      var oldPageReadyCalls = 0;
      await tester.pumpWidget(
        _wrapPage(
          bridge: bridge,
          onboarding: true,
          onModelReady: () async {
            oldPageReadyCalls++;
          },
        ),
      );
      await tester.pumpAndSettle();

      // Start download from the original page so its Future stays in flight.
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pump();
      final activeReqId = bridge.lastDownloadRequestId!;

      // Mount a second page observing the same requestId while not yet attached.
      var newPageReadyCalls = 0;
      await tester.pumpWidget(
        KeyedSubtree(
          key: UniqueKey(),
          child: _wrapPage(
            bridge: bridge,
            onboarding: false,
            onModelReady: () async {
              newPageReadyCalls++;
            },
          ),
        ),
      );
      await tester.pump();

      final installedBefore = bridge.listInstalledCalls;
      final statusBefore = bridge.engineStatusCalls;
      final benchBefore = bridge.getModelBenchmarksCalls;

      // Completed terminal event arrives while new page has _downloading == false.
      bridge.downloadProgressController.add(
        ModelDownloadProgress(
          state: 'completed',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 100 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 1.0,
          requestId: activeReqId,
          seq: 50,
          code: 'OK',
          initialized: true,
          requiresRestart: false,
        ),
      );
      await tester.pumpAndSettle();

      expect(newPageReadyCalls, 1);
      expect(bridge.listInstalledCalls, greaterThan(installedBefore));
      expect(bridge.engineStatusCalls, greaterThan(statusBefore));
      expect(bridge.getModelBenchmarksCalls, greaterThan(benchBefore));

      // Even if a duplicate completed event or original Future completes with the same requestId,
      // onModelReady must NOT fire a second time.
      bridge.downloadProgressController.add(
        ModelDownloadProgress(
          state: 'completed',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 100 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 1.0,
          requestId: activeReqId,
          seq: 51,
          code: 'OK',
          initialized: true,
          requiresRestart: false,
        ),
      );
      downloadCompleter.complete(
        const ModelTransferResult(ok: true, code: 'OK', initialized: true),
      );
      await tester.pumpAndSettle();

      expect(oldPageReadyCalls + newPageReadyCalls, 1);
    },
  );

  test(
    'late selectVoice completing after ready -> !ready does not pollute placeholder state or paletteEpoch',
    () async {
      final selectCompleter = Completer<void>();
      final speakers = FakeVoicePlatformBridge.sampleSpeakers();
      final bridge = _DelayedVoiceBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'private_files',
        ),
        voices: speakers,
        defaultVoiceId: speakers.first.voiceId,
        deviceModelGuideInfo: _sm8750Guide,
      )..selectCompleter = selectCompleter;

      final ctrl = HomePlaybackController(bridge: bridge, roleApi: null);
      addTearDown(ctrl.dispose);
      await ctrl.voiceLoad;

      final selectFuture = ctrl.selectVoice(speakers[1]);
      // Engine drops to !ready while selectVoice() is still awaiting platform channel.
      bridge.engineStatus = const EngineStatus(ready: false);
      await ctrl.refreshSystemTtsStatus();
      final epochAfterLostReady = ctrl.paletteEpoch;
      expect(ctrl.currentVoice, VoiceItem.placeholder);
      expect(ctrl.missingModel, isTrue);

      // Now late selectVoice finishes; must be discarded as blocked.
      selectCompleter.complete();
      final outcome = await selectFuture;
      expect(outcome, VoiceSelectOutcome.blocked);
      expect(ctrl.currentVoice, VoiceItem.placeholder);
      expect(ctrl.fromPalette, MorandiPalette.defaultSurface);

      // Subsequent !ready refresh must NOT bump paletteEpoch.
      await ctrl.refreshSystemTtsStatus();
      expect(ctrl.paletteEpoch, epochAfterLostReady);
    },
  );

  testWidgets(
    'unsupported-chip abort blocks late events from aborted requestId and re-syncs new active download when support returns',
    (tester) async {
      const unsupportedGuide = DeviceModelGuideInfo(
        socModel: 'EXYNOS',
        hardware: 'samsungexynos',
        board: 'test',
        displaySocCode: 'EXYNOS',
        vendor: 'samsung',
        targetTag: 'unknown',
        hexagonArch: '',
        supportTier: 'unsupported',
        unsupportedReason: 'unsupported_soc',
        appVersionCode: 400,
      );
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'existing.qtts',
          modelSourceKey: 'private_files',
        ),
        voices: const [],
        deviceModelGuideInfo: _sm8750Guide,
        appLanguage: 'zh',
        autoPlay: false,
      )
        ..remoteCatalogJson = _testCatalogJson
        ..activeModelDownload = const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 20 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 0.2,
          requestId: 501,
          seq: 60,
        );

      await tester.pumpWidget(
        _wrapPage(bridge: bridge, onboarding: false, guide: _sm8750Guide),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);

      // Guide flips to unsupported -> aborts request 501 and cancels native download.
      await tester.pumpWidget(
        _wrapPage(bridge: bridge, onboarding: false, guide: unsupportedGuide),
      );
      await tester.pumpAndSettle();
      expect(bridge.cancelModelDownloadCalls, 1);
      expect(find.byKey(const Key('model_download_progress')), findsNothing);

      // Support returns while stale snapshot still carries aborted requestId 501.
      await tester.pumpWidget(
        _wrapPage(bridge: bridge, onboarding: false, guide: _sm8750Guide),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsNothing);

      // Late progress event for aborted requestId 501 must remain ignored.
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 40 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 0.4,
          requestId: 501,
          seq: 61,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsNothing);

      // Flipping unsupported -> supported with a BRAND-NEW active download (502) re-syncs cleanly.
      bridge.activeModelDownload = const ModelDownloadProgress(
        state: 'downloading',
        fileName: 'voxcpm2-v79.bbpack',
        downloadedBytes: 60 * 1024 * 1024,
        totalBytes: 100 * 1024 * 1024,
        progress: 0.6,
        requestId: 502,
        seq: 62,
      );
      await tester.pumpWidget(
        _wrapPage(bridge: bridge, onboarding: false, guide: unsupportedGuide),
      );
      await tester.pumpAndSettle();
      await tester.pumpWidget(
        _wrapPage(bridge: bridge, onboarding: false, guide: _sm8750Guide),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);
      expect(find.textContaining('60%'), findsOneWidget);
    },
  );

  testWidgets(
    'cross-page abort blocks delayed onModelReady from original page Future',
    (tester) async {
      const unsupportedGuide = DeviceModelGuideInfo(
        socModel: 'EXYNOS',
        hardware: 'samsungexynos',
        board: 'test',
        displaySocCode: 'EXYNOS',
        vendor: 'samsung',
        targetTag: 'unknown',
        hexagonArch: '',
        supportTier: 'unsupported',
        unsupportedReason: 'unsupported_soc',
        appVersionCode: 400,
      );
      final downloadCompleter = Completer<ModelTransferResult>();
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(ready: false),
        voices: const [],
        deviceModelGuideInfo: _sm8750Guide,
        appLanguage: 'zh',
        autoPlay: false,
      )
        ..remoteCatalogJson = _testCatalogJson
        ..onDownloadModel = () => downloadCompleter.future;

      var pageAReadyCalls = 0;
      await tester.pumpWidget(
        _wrapPage(
          bridge: bridge,
          onboarding: true,
          guide: _sm8750Guide,
          onModelReady: () async {
            pageAReadyCalls++;
          },
        ),
      );
      await tester.pumpAndSettle();

      // Page A starts download and holds its original Future in flight.
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pump();
      final reqId = bridge.lastDownloadRequestId!;

      // Page B replaces Page A, reattaches to reqId, and aborts due to unsupported chip.
      bridge.activeModelDownload = ModelDownloadProgress(
        state: 'downloading',
        fileName: 'voxcpm2-v79.bbpack',
        downloadedBytes: 30 * 1024 * 1024,
        totalBytes: 100 * 1024 * 1024,
        progress: 0.3,
        requestId: reqId,
        seq: 70,
      );
      var pageBReadyCalls = 0;
      final pageBKey = UniqueKey();
      await tester.pumpWidget(
        KeyedSubtree(
          key: pageBKey,
          child: _wrapPage(
            bridge: bridge,
            onboarding: false,
            guide: _sm8750Guide,
            onModelReady: () async {
              pageBReadyCalls++;
            },
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);

      await tester.pumpWidget(
        KeyedSubtree(
          key: pageBKey,
          child: _wrapPage(
            bridge: bridge,
            onboarding: false,
            guide: unsupportedGuide,
            onModelReady: () async {
              pageBReadyCalls++;
            },
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(bridge.cancelModelDownloadCalls, 1);

      // Even if Page A's delayed Future resolves ok: true, onModelReady must NOT fire.
      downloadCompleter.complete(
        const ModelTransferResult(ok: true, code: 'OK', initialized: true),
      );
      await tester.pumpAndSettle();

      expect(pageAReadyCalls, 0);
      expect(pageBReadyCalls, 0);
    },
  );

  for (final terminal in [
    (state: 'completed', code: 'OK', initialized: true, expectReady: 1, expectErrorSnack: false),
    (state: 'failed', code: 'NETWORK_ERROR', initialized: false, expectReady: 0, expectErrorSnack: true),
    (state: 'cancelled', code: 'CANCELLED', initialized: false, expectReady: 0, expectErrorSnack: false),
  ]) {
    testWidgets(
      'suspended getActiveModelDownload settles early ${terminal.state} terminal and ignores older snapshot',
      (tester) async {
        final queryCompleter = Completer<ModelDownloadProgress?>();
        final bridge = _DelayedVoiceBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'existing.qtts',
            modelSourceKey: 'private_files',
          ),
          voices: const [],
          deviceModelGuideInfo: _sm8750Guide,
        )
          ..remoteCatalogJson = _testCatalogJson
          ..activeDownloadCompleter = queryCompleter;

        var readyCalls = 0;
        await tester.pumpWidget(
          _wrapPage(
            bridge: bridge,
            onboarding: false,
            guide: _sm8750Guide,
            onModelReady: () async {
              readyCalls++;
            },
          ),
        );
        await tester.pump();

        final installedBefore = bridge.listInstalledCalls;
        final statusBefore = bridge.engineStatusCalls;
        final benchBefore = bridge.getModelBenchmarksCalls;

        // Terminal arrives strictly BEFORE getActiveModelDownload() completes.
        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: terminal.state,
            fileName: 'voxcpm2-v79.bbpack',
            downloadedBytes: 50 * 1024 * 1024,
            totalBytes: 100 * 1024 * 1024,
            progress: terminal.state == 'completed' ? 1.0 : 0.5,
            requestId: 601,
            seq: 81,
            code: terminal.code,
            initialized: terminal.initialized,
            requiresRestart: false,
          ),
        );
        await tester.pumpAndSettle();

        expect(readyCalls, terminal.expectReady);
        expect(bridge.listInstalledCalls, greaterThan(installedBefore));
        expect(bridge.engineStatusCalls, greaterThan(statusBefore));
        expect(bridge.getModelBenchmarksCalls, greaterThan(benchBefore));
        if (terminal.expectErrorSnack) {
          expect(find.byType(SnackBar), findsOneWidget);
        }

        // Now getActiveModelDownload() resolves with a stale older-seq snapshot (seq=80 < 81).
        queryCompleter.complete(
          const ModelDownloadProgress(
            state: 'downloading',
            fileName: 'voxcpm2-v79.bbpack',
            downloadedBytes: 40 * 1024 * 1024,
            totalBytes: 100 * 1024 * 1024,
            progress: 0.4,
            requestId: 601,
            seq: 80,
          ),
        );
        await tester.pumpAndSettle();

        // Must never resurrect downloading UI from stale snapshot.
        expect(find.byKey(const Key('model_download_progress')), findsNothing);
      },
    );
  }

  testWidgets(
    'simultaneously mounted sibling page exits busy state when another page aborts same requestId',
    (tester) async {
      const unsupportedGuide = DeviceModelGuideInfo(
        socModel: 'EXYNOS',
        hardware: 'samsungexynos',
        board: 'test',
        displaySocCode: 'EXYNOS',
        vendor: 'samsung',
        targetTag: 'unknown',
        hexagonArch: '',
        supportTier: 'unsupported',
        unsupportedReason: 'unsupported_soc',
        appVersionCode: 400,
      );
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'existing.qtts',
          modelSourceKey: 'private_files',
        ),
        voices: const [],
        deviceModelGuideInfo: _sm8750Guide,
        appLanguage: 'zh',
        autoPlay: false,
      )
        ..remoteCatalogJson = _testCatalogJson
        ..activeModelDownload = const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 35 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 0.35,
          requestId: 701,
          seq: 90,
        );

      final langController = AppLanguageController()
        ..setPreference(AppLanguage.zh);
      addTearDown(langController.dispose);
      var readyCallsA = 0;
      var readyCallsB = 0;

      Widget buildTwoPages({required DeviceModelGuideInfo guideA}) =>
          AppLanguageScope(
            controller: langController,
            child: MaterialApp(
              home: Scaffold(
                body: Stack(
                  children: [
                    ModelSelectionPage(
                      key: const Key('sibling_page_a'),
                      bridge: bridge,
                      palette: MorandiPalette.defaultSurface,
                      guide: guideA,
                      engineStatus: bridge.engineStatus,
                      onboarding: false,
                      onModelReady: () async => readyCallsA++,
                    ),
                    ModelSelectionPage(
                      key: const Key('sibling_page_b'),
                      bridge: bridge,
                      palette: MorandiPalette.defaultSurface,
                      guide: _sm8750Guide,
                      engineStatus: bridge.engineStatus,
                      onboarding: false,
                      onModelReady: () async => readyCallsB++,
                    ),
                  ],
                ),
              ),
            ),
          );

      await tester.pumpWidget(buildTwoPages(guideA: _sm8750Guide));
      await tester.pumpAndSettle();
      // Both sibling pages reattached to requestId 701.
      expect(find.byKey(const Key('model_download_progress')), findsNWidgets(2));

      // Page A flips to unsupported and aborts requestId 701.
      await tester.pumpWidget(buildTwoPages(guideA: unsupportedGuide));
      await tester.pumpAndSettle();
      expect(bridge.cancelModelDownloadCalls, 1);

      // Page B still saw the old progress until the next event for 701 arrives.
      bridge.activeModelDownload = null;
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'cancelled',
          fileName: 'voxcpm2-v79.bbpack',
          downloadedBytes: 35 * 1024 * 1024,
          totalBytes: 100 * 1024 * 1024,
          progress: 0.35,
          requestId: 701,
          seq: 91,
          code: 'CANCELLED',
        ),
      );
      await tester.pumpAndSettle();

      // Page B automatically clears busy state and neither page calls onModelReady.
      expect(find.byKey(const Key('model_download_progress')), findsNothing);
      expect(readyCallsA, 0);
      expect(readyCallsB, 0);
    },
  );
}
