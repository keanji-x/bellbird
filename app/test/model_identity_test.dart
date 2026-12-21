import 'dart:async';

import 'package:bellbird/controllers/benchmark_controller.dart';
import 'package:bellbird/controllers/model_selection_controller.dart';
import 'package:bellbird/models/model_benchmark.dart';
import 'package:bellbird/models/model_catalog.dart';
import 'package:bellbird/models/model_guide_info.dart';
import 'package:bellbird/models/model_identity.dart';
import 'package:bellbird/models/voice_models.dart';
import 'package:bellbird/services/tts_platform_channel.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_voice_platform_bridge.dart';

class _ControlledActiveBridge extends FakeVoicePlatformBridge {
  _ControlledActiveBridge({
    super.engineStatus = const EngineStatus(ready: false),
  });

  Completer<ModelDownloadProgress?>? activeCompleter;
  Completer<List<InstalledLocalModel>>? listCompleter;
  int activeCalls = 0;

  @override
  Future<ModelDownloadProgress?> getActiveModelDownload() async {
    activeCalls++;
    final pending = activeCompleter;
    if (pending != null) return pending.future;
    return super.getActiveModelDownload();
  }

  @override
  Future<List<InstalledLocalModel>> listInstalledLocalModels() async {
    final pending = listCompleter;
    if (pending != null) return pending.future;
    return super.listInstalledLocalModels();
  }
}

void main() {
  group('bbpack source key parsing', () {
    test('parses valid 3-part privacy-safe source key', () {
      final parsed = BbpackSourceKey.tryParse('bbpack:voxcpm2-v79:abc123');
      expect(parsed, isNotNull);
      expect(parsed!.packId, 'voxcpm2-v79');
      expect(parsed.fingerprint, 'abc123');
      expect(parsed.isStrictPrivacySafe, isTrue);
      expect(parseBbpackPackId('bbpack:voxcpm2-v79:abc123', strict: true), 'voxcpm2-v79');
      expect(parseBbpackPackId('bbpack:voxcpm2-v79:abc123'), 'voxcpm2-v79');
    });

    test('rejects malformed or unsafe packIds in strict mode', () {
      expect(parseBbpackPackId('bbpack:../evil:sig', strict: true), isNull);
      expect(parseBbpackPackId('bbpack:UPPER:sig', strict: true), isNull);
      expect(parseBbpackPackId('bbpack:only-two-parts', strict: true), isNull);
      expect(parseBbpackPackId('bbpack:a:b:extra', strict: true), isNull);
      expect(parseBbpackPackId('bbpack::sig', strict: true), isNull);
      expect(parseBbpackPackId('private_files', strict: true), isNull);

      // Non-strict mode still extracts non-empty packId for internal routing.
      expect(parseBbpackPackId('bbpack:only-two-parts'), 'only-two-parts');
      expect(parseBbpackPackId('bbpack:vox_v79:sig:extra'), 'vox_v79');
      expect(parseBbpackPackId('bbpack::sig'), isNull);
      expect(parseBbpackPackId('bbpack:'), isNull);
      expect(isBbpackSourceKey('  bbpack:foo:bar  '), isTrue);
      expect(isBbpackSourceKey('private_files'), isFalse);
    });
  });

  group('stem and official bundled helpers', () {
    test('strips directory separators and extension case-insensitively', () {
      expect(modelFileStem('/a/b/VoxCPM2.QTTS', '.qtts'), 'voxcpm2');
      expect(modelFileStem(r'dir\ace-flash-v79.bbpack', '.bbpack'), 'ace-flash-v79');
      expect(modelFileStem('plain', '.qtts'), 'plain');
    });

    test('recognizes only allowlisted APK-bundled filenames', () {
      expect(officialBundledModelStem('models/model.qtts'), 'model');
      expect(officialBundledModelStem(r'dir\voxcpm2.qtts'), 'voxcpm2');
      expect(officialBundledModelStem('voxcpm_1.5.qtts'), 'voxcpm_1.5');
      expect(officialBundledModelStem('user_private.qtts'), isNull);
    });
  });

  group('catalog entry matching', () {
    test('matches bbpack by modelId or target filename stem', () {
      expect(
        installedModelMatchesCatalogEntry(
          isBbpack: true,
          fileName: 'archive.bbpack',
          modelId: 'Ming_Dense',
          packId: 'other-pack',
          entryId: 'ming_dense',
        ),
        isTrue,
      );
      expect(
        installedModelMatchesCatalogEntry(
          isBbpack: true,
          fileName: 'archive.bbpack',
          modelId: null,
          packId: 'ace-flash-v79',
          entryId: 'ace-flash',
          targetFileNames: const ['packs/ace-flash-v79.bbpack'],
        ),
        isTrue,
      );
      expect(
        installedModelMatchesCatalogEntry(
          isBbpack: true,
          fileName: 'ace-flash.bbpack',
          modelId: 'different',
          packId: 'different-pack',
          entryId: 'ace-flash',
          targetFileNames: const ['ace-flash-v79.bbpack'],
        ),
        isFalse,
      );
    });

    test('matches bare qtts strictly by filename stem', () {
      expect(
        installedModelMatchesCatalogEntry(
          isBbpack: false,
          fileName: '/private/VoxCPM2.qtts',
          entryId: 'voxcpm2',
        ),
        isTrue,
      );
      expect(
        installedModelMatchesCatalogEntry(
          isBbpack: false,
          fileName: 'custom.qtts',
          entryId: 'voxcpm2',
        ),
        isFalse,
      );
    });

    test('matchesCatalogEntryIdOrTarget checks entry id and target stems', () {
      expect(
        matchesCatalogEntryIdOrTarget(
          candidateId: 'ACE-FLASH-V79',
          entryId: 'ace-flash',
          targetFileNames: const ['ace-flash-v79.bbpack'],
        ),
        isTrue,
      );
      expect(
        matchesCatalogEntryIdOrTarget(
          candidateId: '   ',
          entryId: 'ace-flash',
        ),
        isFalse,
      );
    });
  });

  group('active target and stamp boundaries', () {
    test('enforces localFileStamp only when both private_files stamps exist', () {
      expect(
        isSameModelTarget(
          engineReady: true,
          activeSourceKey: 'private_files',
          activeModelName: 'model.qtts',
          activeLocalFileStamp: '100:1',
          targetSourceKey: 'private_files',
          targetModelName: 'model.qtts',
          targetLocalFileStamp: '100:2',
        ),
        isFalse,
      );
      expect(
        isSameModelTarget(
          engineReady: true,
          activeSourceKey: 'private_files',
          activeModelName: 'model.qtts',
          activeLocalFileStamp: '100:1',
          targetSourceKey: 'private_files',
          targetModelName: 'model.qtts',
          targetLocalFileStamp: '100:1',
        ),
        isTrue,
      );
      expect(
        isSameModelTarget(
          engineReady: true,
          activeSourceKey: 'private_files',
          activeModelName: 'model.qtts',
          activeLocalFileStamp: '',
          targetSourceKey: 'private_files',
          targetModelName: 'model.qtts',
          targetLocalFileStamp: '100:1',
        ),
        isTrue,
      );
      expect(
        isSameModelTarget(
          engineReady: false,
          activeSourceKey: 'bbpack:a:sig',
          activeModelName: 'm.qtts',
          targetSourceKey: 'bbpack:a:sig',
          targetModelName: 'm.qtts',
        ),
        isFalse,
      );
      expect(
        isSameModelTarget(
          engineReady: true,
          activeSourceKey: 'bbpack:a:sig',
          activeModelName: 'm.qtts',
          targetSourceKey: 'bbpack:a:sig',
          targetModelName: '   ',
        ),
        isFalse,
      );
    });

    test('modelIdentityKey appends stamp only for private_files', () {
      expect(
        modelIdentityKey(
          recordKey: 'private_files:model.qtts',
          sourceKey: 'private_files',
          localFileStamp: '42:9',
        ),
        'private_files:model.qtts#42:9',
      );
      expect(
        modelIdentityKey(
          recordKey: 'bbpack:a:sig:m.qtts',
          sourceKey: 'bbpack:a:sig',
          localFileStamp: '42:9',
        ),
        'bbpack:a:sig:m.qtts',
      );
    });

    test('external, superseded, selected, and candidate id helpers', () {
      expect(
        isExternalActiveSource(
          engineReady: true,
          activeSourceKey: 'private_files',
          activeModelName: 'deleted.qtts',
          hasInstalledMatch: false,
        ),
        isFalse,
      );
      expect(
        isExternalActiveSource(
          engineReady: true,
          activeSourceKey: 'bbpack:vox:old',
          activeModelName: 'm.qtts',
          hasInstalledMatch: false,
        ),
        isFalse,
      );
      expect(
        isExternalActiveSource(
          engineReady: true,
          activeSourceKey: 'local_apk',
          activeModelName: 'model.qtts',
          hasInstalledMatch: false,
        ),
        isTrue,
      );
      expect(
        isSupersededActiveBbpack(
          engineReady: true,
          activeSourceKey: 'bbpack:vox:old',
          activeModelName: 'm.qtts',
          hasExactInstalledMatch: false,
          installedBbpackPackIds: const ['vox', 'other'],
        ),
        isTrue,
      );
      expect(
        isSupersededActiveBbpack(
          engineReady: true,
          activeSourceKey: 'bbpack:vox:old',
          activeModelName: 'm.qtts',
          hasExactInstalledMatch: true,
          installedBbpackPackIds: const ['vox'],
        ),
        isFalse,
      );
      expect(
        selectedLocalFileNameFromEngine(
          engineReady: true,
          activeSourceKey: 'bbpack:vox:sig',
          activeModelName: 'm.qtts',
        ),
        'vox',
      );
      expect(
        selectedLocalFileNameFromEngine(
          engineReady: true,
          activeSourceKey: 'private_files',
          activeModelName: 'custom.qtts',
        ),
        'custom.qtts',
      );
      expect(
        collectBbpackCandidateIds(
          selectedSourceKey: 'bbpack:ace-v79:sig',
          extraCandidateIds: const ['ace-flash', '', null],
        ),
        {'ace-flash', 'ace-v79'},
      );
    });
  });

  group('Wave 20 review regressions', () {
    setUp(() {
      ModelCatalog.resetActiveForTest();
      ModelSelectionController.resetDownloadTrackingForTest();
    });

    tearDown(() {
      ModelCatalog.resetActiveForTest();
      ModelSelectionController.resetDownloadTrackingForTest();
    });

    test('BenchmarkController.isMusicSelected keeps exact catalog id matching', () {
      const musicCatalog = ModelCatalog(
        schemaVersion: 1,
        updatedAt: '2026-12-21T00:00:00Z',
        models: [
          ModelCatalogEntry(
            id: 'ace_music',
            name: 'ACE Music',
            sizeBytes: 1024,
            capabilities: [ModelCapability.musicGeneration],
            status: ModelCatalogStatus.available,
            targets: {
              'v79': ModelTargetArtifact(
                version: '1.0',
                fileName: 'ace-music-v79.bbpack',
                sizeBytes: 1024,
                sha256:
                    '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef',
                cnPath: 'models/ace-music-v79.bbpack',
                intlUrl: '',
              ),
            },
          ),
        ],
      );
      ModelCatalog.updateActive(musicCatalog, isRemote: true);
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'tts.qtts',
          modality: 'tts',
        ),
      );
      final guide = DeviceModelGuideInfo.fallback();

      // Exact entry ID matches.
      final exact = BenchmarkController(
        bridge: bridge,
        guide: guide,
        engineStatus: bridge.engineStatus,
        initialModelName: 'm.qtts',
        initialModelSourceKey: 'bbpack:ace_music:sig1',
      );
      expect(exact.isMusicSelected, isTrue);
      expect(exact.effectiveTier(0.75), BenchmarkTier.marginal);
      exact.dispose();

      // Case mismatch must not match.
      final caseMismatch = BenchmarkController(
        bridge: bridge,
        guide: guide,
        engineStatus: bridge.engineStatus,
        initialModelName: 'm.qtts',
        initialModelSourceKey: 'bbpack:ACE_MUSIC:sig1',
      );
      expect(caseMismatch.isMusicSelected, isFalse);
      expect(caseMismatch.effectiveTier(0.75), BenchmarkTier.smooth);
      caseMismatch.dispose();

      // Target .bbpack filename stem alone must not widen inactive match.
      final stemOnly = BenchmarkController(
        bridge: bridge,
        guide: guide,
        engineStatus: bridge.engineStatus,
        initialModelName: 'm.qtts',
        initialModelSourceKey: 'bbpack:ace-music-v79:sig1',
      );
      expect(stemOnly.isMusicSelected, isFalse);
      expect(stemOnly.effectiveTier(0.75), BenchmarkTier.smooth);
      stemOnly.dispose();
    });

    test('ModelSelectionController.updateBridge isolates old download session and seq', () async {
      final oldCompleter = Completer<ModelDownloadProgress?>();
      final bridgeA = _ControlledActiveBridge()..activeCompleter = oldCompleter;
      final bridgeB = _ControlledActiveBridge()
        ..activeModelDownload = const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'new.bbpack',
          downloadedBytes: 50,
          totalBytes: 100,
          progress: 0.5,
          seq: 1,
          requestId: 20,
        );
      const supportedGuide = DeviceModelGuideInfo(
        displaySocCode: 'SM8750',
        hexagonArch: 'v79',
        supportTier: 'verified',
        appVersionCode: 400,
      );

      final controller = ModelSelectionController(
        bridge: bridgeA,
        guide: supportedGuide,
        engineStatus: const EngineStatus(ready: false),
        onboarding: true,
      )..start();

      // Old bridge reports seq=5 before replacement.
      bridgeA.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'old.bbpack',
          downloadedBytes: 80,
          totalBytes: 100,
          progress: 0.8,
          seq: 5,
          requestId: 10,
        ),
      );
      await pumpEventQueue();
      expect(controller.downloading, isTrue);
      expect(controller.downloadProgress, 0.8);

      // Replace bridge: old download state cleared, seq reset, new sync starts.
      controller.updateBridge(bridgeB);
      expect(bridgeB.activeCalls, 1);

      // Late snapshot from bridgeA must be ignored.
      oldCompleter.complete(
        const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'old.bbpack',
          downloadedBytes: 95,
          totalBytes: 100,
          progress: 0.95,
          seq: 9,
          requestId: 10,
        ),
      );
      // Events from bridgeA after replacement must be ignored.
      bridgeA.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'old.bbpack',
          downloadedBytes: 99,
          totalBytes: 100,
          progress: 0.99,
          seq: 10,
          requestId: 10,
        ),
      );
      await pumpEventQueue();

      // bridgeB's seq=1 snapshot must be accepted despite bridgeA having seq=5.
      expect(controller.downloading, isTrue);
      expect(controller.downloadProgress, 0.5);

      controller.dispose();
    });

    test('ModelSelectionController.updateWidgetConfig syncs onboarding filter', () async {
      final catalog = const ModelCatalog(
        schemaVersion: 1,
        updatedAt: '2026-12-21T00:00:00Z',
        models: [
          ModelCatalogEntry(
            id: 'voxcpm2',
            name: 'VoxCPM2',
            sizeBytes: 1024,
            capabilities: [ModelCapability.tts],
            status: ModelCatalogStatus.available,
            targets: {},
          ),
        ],
      );
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(ready: false),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'voxcpm2.qtts',
            sizeBytes: 1024,
            compatible: true,
          ),
        ];
      ModelCatalog.updateActive(catalog, isRemote: true);
      final controller = ModelSelectionController(
        bridge: bridge,
        guide: const DeviceModelGuideInfo(
          displaySocCode: 'SM8750',
          hexagonArch: 'v79',
          supportTier: 'verified',
          appVersionCode: 400,
        ),
        engineStatus: const EngineStatus(ready: false),
        onboarding: true,
      );
      await controller.refreshInstalledLocal();
      // Inject catalog via remote fetch path by using syncAutoSource.
      bridge.remoteCatalogJson =
          '{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2","sizeBytes":1024,"capabilities":["tts"],"status":"available","targets":{}}]}';
      controller.syncAutoSource(ModelSource.cn);
      await pumpEventQueue();

      expect(controller.visibleCatalogModels.length, 1);
      var notifications = 0;
      controller.addListener(() => notifications++);

      controller.updateWidgetConfig(onboarding: false);
      expect(controller.onboarding, isFalse);
      expect(controller.visibleCatalogModels, isEmpty);
      expect(notifications, 1);

      controller.updateWidgetConfig(onboarding: true);
      expect(controller.onboarding, isTrue);
      expect(controller.visibleCatalogModels.length, 1);
      expect(notifications, 2);

      controller.dispose();
    });

    test('BenchmarkController.updateWidgetConfig updates bridge, guide, and callback safely', () async {
      final oldListCompleter = Completer<List<InstalledLocalModel>>();
      final bridgeA = _ControlledActiveBridge(
        engineStatus: const EngineStatus(ready: false),
      )..listCompleter = oldListCompleter;
      final bridgeB = _ControlledActiveBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'b.qtts',
          modelSourceKey: 'private_files',
        ),
      )..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'b.qtts',
            sizeBytes: 2048,
            compatible: true,
          ),
        ];

      var oldCallbackCalled = 0;
      var newCallbackCalled = 0;
      final controller = BenchmarkController(
        bridge: bridgeA,
        guide: const DeviceModelGuideInfo(displaySocCode: 'SM8650', hexagonArch: 'v75'),
        engineStatus: const EngineStatus(ready: false),
        initialModelName: 'b.qtts',
        initialModelSourceKey: 'private_files',
        onModelChanged: () async => oldCallbackCalled++,
      )..startHydration();

      controller.updateWidgetConfig(
        bridge: bridgeB,
        guide: const DeviceModelGuideInfo(displaySocCode: 'SM8750', hexagonArch: 'v79'),
        onModelChanged: () async => newCallbackCalled++,
      );
      await pumpEventQueue();

      // Late hydration from bridgeA must not overwrite bridgeB's options.
      oldListCompleter.complete(const [
        InstalledLocalModel(
          fileName: 'stale.qtts',
          sizeBytes: 512,
          compatible: true,
        ),
      ]);
      await pumpEventQueue();

      expect(controller.chipMeta(), 'SM8750 · v79');
      expect(controller.localModels.map((m) => m.fileName), ['b.qtts']);

      await controller.switchToSelectedModel();
      expect(oldCallbackCalled, 0);
      expect(newCallbackCalled, 1);

      controller.dispose();
    });
  });
}
