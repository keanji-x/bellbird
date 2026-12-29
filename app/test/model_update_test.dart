import 'dart:async';
import 'dart:convert';

import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/core/platform/models/reading_setup.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/models/model_catalog.dart';
import 'package:bellbird/features/models/model_selection_controller.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/features/models/model_update.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/shell/reading_settings_sheet.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

const _sha = '1111111111111111111111111111111111111111111111111111111111111111';
const _hfBase = 'https://huggingface.co/xiejiann/bellbird/resolve/main/';

DeviceModelGuideInfo _guide({
  String vendor = 'qualcomm',
  String arch = 'v79',
  String targetTag = 'qnn:v79',
  String nativeFp16 = 'supported',
  int vtcm = 8,
  int appVc = 50200,
  bool litert = false,
  ChipSupportState? state,
}) => DeviceModelGuideInfo(
  socModel: arch.isEmpty ? 'MT6991' : 'SM8750',
  displaySocCode: arch.isEmpty ? 'MT6991' : 'SM8750',
  vendor: vendor,
  targetTag: targetTag,
  hexagonArch: arch,
  nativeFp16: nativeFp16,
  physicalVtcmMb: vtcm,
  supportTier: 'verified',
  chipSupportState: state,
  appVersionCode: appVc,
  litertPluginBundled: litert,
);

InstalledLocalModel _bbpack({
  String packId = 'bellbird-ming-v79',
  String modelId = 'ming_dense',
  String version = 'ming-v3',
  String arch = 'v79',
  String sourceKey = 'bbpack:bellbird-ming-v79:aaaaaaaaaaaa',
  bool compatible = true,
  bool hasAccel = true,
  String format = 'bbpack',
}) => InstalledLocalModel(
  fileName: packId,
  sizeBytes: 2170096503,
  sourceKey: sourceKey,
  packId: format == 'bbpack' ? packId : null,
  modelId: modelId,
  modelFile: 'model.qtts',
  version: version,
  targetArch: arch,
  hasAccel: hasAccel,
  compatible: compatible,
  format: format,
);

String _catalogJson({
  String mingVer = 'ming-v4',
  String mingFile = 'bellbird-ming-v79.bbpack',
  String archKey = 'v79',
  int minVc = 50199,
  String cnPath = 'releases/ming-v4/bellbird-ming-v79.bbpack',
  String intlUrl = '${_hfBase}releases/ming-v4/bellbird-ming-v79.bbpack',
  bool? fp16,
  int minVtcm = 0,
}) => jsonEncode({
  'schemaVersion': 1,
  'updatedAt': '2026-12-28',
  'models': [
    {
      'id': 'ming_dense',
      'name': 'Ming 3.0 TTS 0.5B',
      'sizeBytes': 2170096503,
      'capabilities': ['tts'],
      'status': 'available',
      'targets': {
        archKey: {
          'version': mingVer,
          'fileName': mingFile,
          'sizeBytes': 2170096503,
          'sha256': _sha,
          'minAppVersionCode': minVc,
          'cnPath': cnPath,
          'intlUrl': intlUrl,
          'requiresFp16': ?fp16,
          if (minVtcm > 0) 'minVtcmMb': minVtcm,
        },
      },
    },
    {
      'id': 'voxcpm2',
      'name': 'VoxCPM2 2.0B',
      'sizeBytes': 1620019325,
      'capabilities': ['tts', 'voice_clone'],
      'status': 'available',
      'targets': {
        'v79': {
          'version': 'model-v4',
          'fileName': 'bellbird-voxcpm2-v79.bbpack',
          'sizeBytes': 1620019325,
          'sha256': _sha,
          'minAppVersionCode': 40099,
          'cnPath': 'releases/model-v4/bellbird-voxcpm2-v79.bbpack',
          'intlUrl': '${_hfBase}releases/model-v4/bellbird-voxcpm2-v79.bbpack',
        },
      },
    },
  ],
});

ModelCatalog _catalog({
  String mingVer = 'ming-v4',
  String mingFile = 'bellbird-ming-v79.bbpack',
  String archKey = 'v79',
  int minVc = 50199,
  String cnPath = 'releases/ming-v4/bellbird-ming-v79.bbpack',
  String intlUrl = '${_hfBase}releases/ming-v4/bellbird-ming-v79.bbpack',
  bool? fp16,
  int minVtcm = 0,
}) => ModelCatalog.tryParseJson(
  _catalogJson(
    mingVer: mingVer,
    mingFile: mingFile,
    archKey: archKey,
    minVc: minVc,
    cnPath: cnPath,
    intlUrl: intlUrl,
    fp16: fp16,
    minVtcm: minVtcm,
  ),
)!;

class _SpyBridge extends FakeVoicePlatformBridge {
  _SpyBridge({super.engineStatus, super.deviceModelGuideInfo})
    : super(autoPlay: false);

  int listCalls = 0;
  int guideCalls = 0;
  Completer<List<InstalledLocalModel>>? listHold;

  @override
  Future<List<InstalledLocalModel>> listInstalledLocalModels() async {
    listCalls++;
    final hold = listHold;
    if (hold != null) {
      listHold = null;
      return hold.future;
    }
    return super.listInstalledLocalModels();
  }

  @override
  Future<DeviceModelGuideInfo> getDeviceModelGuideInfo() async {
    guideCalls++;
    return super.getDeviceModelGuideInfo();
  }
}

void main() {
  setUp(() {
    ModelCatalog.resetActiveForTest();
    ModelStoreController.resetDownloadTrackingForTest();
  });

  group('Fail-closed version comparison & eligibility guards', () {
    test('parseModelVersion and isRemoteVersionNewer enforce strict syntax', () {
      expect(parseModelVersion(' ming-v3 '), (prefix: 'ming', number: 3));
      expect(parseModelVersion('MY-MODEL-V12'), (prefix: 'my-model', number: 12));
      expect(parseModelVersion('v0'), (prefix: '', number: 0));
      for (final bad in const [
        null, '', 'ming-v4-rc1', 'ming-v4-dev', 'ming-v4.1', 'ming-v04',
        'v01', '1.0.0', 'latest', '-v2', 'ming-v', 'ming-v-1', 'ming-v9999999999',
      ]) {
        expect(parseModelVersion(bad), isNull, reason: 'reject $bad');
      }
      for (final (inst, rem, want) in const [
        ('ming-v3', 'ming-v4', true),
        ('model-v4', 'model-v5', true),
        ('ace-v7', 'ace-v8', true),
        ('v1', 'v2', true),
        ('ming-v4', 'ming-v4', false),
        ('ming-v5', 'ming-v4', false),
        ('cpu-v1', 'ming-v4', false),
        ('v1', 'ming-v2', false),
        ('ming-v3-rc1', 'ming-v4', false),
        ('ming-v3', 'ming-v4-dev', false),
      ]) {
        expect(
          isRemoteVersionNewer(installedVersion: inst, remoteVersion: rem),
          want,
          reason: '$inst -> $rem',
        );
      }
    });

    test('resolveAvailableModelUpdate accepts valid packs and fails closed on every guard', () {
      expect(
        resolveAvailableModelUpdate(
          item: _bbpack(),
          catalog: _catalog(minVc: 99999),
          guide: _guide(appVc: 50199),
        )?.remoteVersion,
        'ming-v4',
      );
      expect(
        resolveAvailableModelUpdate(
          item: _bbpack(packId: 'bellbird-ming-litert-npu', arch: 'litert_npu'),
          catalog: _catalog(archKey: 'litert_npu', mingFile: 'bellbird-ming-litert-npu.bbpack'),
          guide: _guide(vendor: 'mediatek', arch: '', targetTag: 'litert:npu', litert: true),
        )?.remoteVersion,
        'ming-v4',
      );
      expect(
        resolveAvailableModelUpdate(
          item: _bbpack(),
          catalog: _catalog(fp16: true, minVtcm: 8),
          guide: _guide(nativeFp16: 'supported', vtcm: 8),
        ),
        isNotNull,
      );

      final rejected = <(String, InstalledLocalModel, ModelCatalog, DeviceModelGuideInfo)>[
        ('bare qtts', _bbpack(format: 'qtts'), _catalog(), _guide()),
        ('incompatible', _bbpack(compatible: false), _catalog(), _guide()),
        ('no accel', _bbpack(hasAccel: false), _catalog(), _guide()),
        ('cpu arch', _bbpack(arch: 'cpu'), _catalog(), _guide()),
        ('empty arch', _bbpack(arch: ''), _catalog(), _guide()),
        ('arch mismatch', _bbpack(arch: 'v75'), _catalog(), _guide()),
        ('unsupported chip', _bbpack(), _catalog(), _guide(state: ChipSupportState.unsupported)),
        ('fp16 unsupported', _bbpack(), _catalog(fp16: true), _guide(nativeFp16: 'unsupported')),
        ('fp16 unknown', _bbpack(), _catalog(fp16: true), _guide(nativeFp16: 'unknown')),
        ('vtcm unmet', _bbpack(), _catalog(minVtcm: 12), _guide(vtcm: 8)),
        ('bare qtts target', _bbpack(), _catalog(mingFile: 'ming.qtts'), _guide()),
        ('no urls', _bbpack(), _catalog(cnPath: '', intlUrl: ''), _guide()),
      ];
      for (final (label, item, cat, g) in rejected) {
        expect(
          resolveAvailableModelUpdate(item: item, catalog: cat, guide: g),
          isNull,
          reason: label,
        );
      }
    });
  });

  group('Update flow, gates, silent check, and races', () {
    test('blocks update on appVersionCode <= 0, minAppVersionCode > app, and Local source', () async {
      final bridge = FakeVoicePlatformBridge(
        autoPlay: false,
        deviceModelGuideInfo: _guide(appVc: 0),
      )..installedLocalModels = [_bbpack()]
        ..remoteCatalogJson = _catalogJson(minVc: 0);

      final kinds = <ModelFeedbackKind>[];
      final ctrl = ModelSelectionController(
        bridge: bridge,
        guide: bridge.deviceModelGuideInfo,
        engineStatus: const EngineStatus(ready: true),
        onboarding: false,
        onFeedback: (f) => kinds.add(f.kind),
      )..start();
      addTearDown(ctrl.dispose);
      ctrl.syncAutoSource(ModelSource.cn);
      await Future<void>.delayed(Duration.zero);

      await ctrl.updateInstalledModel(bridge.installedLocalModels.single);
      expect(kinds, [ModelFeedbackKind.versionUnknown]);
      expect(bridge.downloadModelCalls, 0);

      bridge.remoteCatalogJson = _catalogJson(minVc: 60000);
      ctrl.updateGuide(_guide(appVc: 50199));
      ctrl.selectSource(ModelSource.intl);
      await Future<void>.delayed(Duration.zero);
      await ctrl.updateInstalledModel(bridge.installedLocalModels.single);
      expect(kinds.last, ModelFeedbackKind.updateRequired);
      expect(bridge.downloadModelCalls, 0);

      ctrl.updateGuide(_guide(appVc: 60000));
      ctrl.selectSource(ModelSource.local);
      await ctrl.updateInstalledModel(bridge.installedLocalModels.single);
      expect(bridge.downloadModelCalls, 0);
    });

    test('one-tap update overwrites, hot-reloads, refreshes inventory, and emits updateSuccess', () async {
      final v3 = _bbpack(version: 'ming-v3');
      final v4 = _bbpack(version: 'ming-v4', sourceKey: 'bbpack:bellbird-ming-v79:bbbbbbbbbbbb');
      final bridge = FakeVoicePlatformBridge(
        autoPlay: false,
        deviceModelGuideInfo: _guide(),
        engineStatus: const EngineStatus(
          ready: true,
          engineGeneration: 1,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:bellbird-ming-v79:aaaaaaaaaaaa',
        ),
      )
        ..installedLocalModels = [v3]
        ..remoteCatalogJson = _catalogJson();

      bridge.onDownloadModel = () async {
        bridge.installedLocalModels = [v4];
        bridge.engineStatus = const EngineStatus(
          ready: true,
          engineGeneration: 2,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:bellbird-ming-v79:bbbbbbbbbbbb',
        );
        return const ModelTransferResult(
          ok: true,
          code: 'OK',
          fileName: 'bellbird-ming-v79.bbpack',
          initialized: true,
        );
      };

      final feedbacks = <ModelFeedback>[];
      final ctrl = ModelSelectionController(
        bridge: bridge,
        guide: bridge.deviceModelGuideInfo,
        engineStatus: bridge.engineStatus,
        onboarding: false,
        onFeedback: feedbacks.add,
      )..start();
      addTearDown(ctrl.dispose);
      ctrl.syncAutoSource(ModelSource.cn);
      await Future<void>.delayed(Duration.zero);

      expect(ctrl.hasAvailableUpdates, isTrue);
      await ctrl.updateInstalledModel(v3);

      expect(bridge.downloadModelCalls, 1);
      expect(ctrl.hasAvailableUpdates, isFalse);
      expect(ctrl.engineStatus.engineGeneration, 2);
      expect(feedbacks.single.kind, ModelFeedbackKind.updateSuccess);
      expect(feedbacks.single.activatedModel, isTrue);
    });

    test('offline silent check degrades silently and respects catalog fetch generation', () async {
      var offline = true;
      final installed = _bbpack(version: 'ming-v99');
      final bridge = _SpyBridge(deviceModelGuideInfo: _guide())
        ..installedLocalModels = [installed]
        ..onFetchModelCatalog = (src) async {
          if (offline) throw Exception('offline');
          return _catalogJson(mingVer: src == 'cn' ? 'ming-v100' : 'ming-v99');
        };
      final store = ModelStoreController(bridge: bridge, guide: _guide());
      addTearDown(store.dispose);

      await store.checkForModelUpdates(source: 'cn');
      expect(store.hasAvailableUpdates, isFalse);
      expect(bridge.downloadModelCalls, 0);

      offline = false;
      final hold = Completer<List<InstalledLocalModel>>();
      bridge.listHold = hold;
      final bg = store.checkForModelUpdates(source: 'cn');
      await Future<void>.delayed(Duration.zero);
      expect(await store.fetchRemoteCatalog(source: 'intl', force: true), isNotNull);
      hold.complete([installed]);
      await bg;
      expect(bridge.fetchedCatalogSources.last, 'intl');

      // Settings update hint retains CN update even after peeking at no-update Global.
      await store.fetchRemoteCatalog(source: 'cn', force: true);
      await store.fetchRemoteCatalog(source: 'intl', force: true);
      expect(store.hasAvailableUpdates, isTrue);

      // Reattached transfer blocks update/download until latest inventory write finishes
      // (even when a newer page refresh supersedes the first inventory request).
      final invHold1 = Completer<List<InstalledLocalModel>>();
      final invHold2 = Completer<List<InstalledLocalModel>>();
      bridge.listHold = invHold1;
      store.start();
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'bellbird-ming-v79.bbpack',
          progress: 0.5,
          seq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'completed',
          fileName: 'bellbird-ming-v79.bbpack',
          progress: 1.0,
          seq: 2,
          code: 'OK',
          initialized: true,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(store.finalizingTransfer, isTrue);
      // Concurrent download during finalization is rejected rather than stranding the lock.
      await store.downloadModel(
        url: '${_hfBase}releases/ming-v4/bellbird-ming-v79.bbpack',
        fileName: 'bellbird-ming-v79.bbpack',
        expectedSha256: _sha,
      );
      expect(bridge.downloadModelCalls, 0);

      // Second inventory refresh supersedes the first; completing first must NOT unlock early.
      bridge.listHold = invHold2;
      final pageRefresh = store.refreshInstalledLocal();
      invHold1.complete([installed]);
      await Future<void>.delayed(Duration.zero);
      expect(store.finalizingTransfer, isTrue);

      final pageCtrl = ModelSelectionController(
        bridge: bridge,
        store: store,
        guide: _guide(),
        engineStatus: const EngineStatus(ready: true),
        onboarding: false,
      )..syncAutoSource(ModelSource.cn);
      addTearDown(pageCtrl.dispose);
      await pageCtrl.updateInstalledModel(installed);
      expect(bridge.downloadModelCalls, 0);

      invHold2.complete([_bbpack(version: 'ming-v100')]);
      await pageRefresh;
      await Future<void>.delayed(Duration.zero);
      expect(store.finalizingTransfer, isFalse);
      expect(store.hasAvailableUpdates, isFalse);
    });

    testWidgets('crash-loop deferred home skips inventory and catalog fetch', (tester) async {
      final bridge = _SpyBridge(
        engineStatus: const EngineStatus(
          ready: false,
          initState: 'DEFERRED',
          recovery: 'CRASH_LOOP',
        ),
      );
      await tester.pumpWidget(BellbirdApp(bridge: bridge, roleApi: FakeRoles()));
      await tester.pumpAndSettle();
      expect(bridge.listCalls, 0);
      expect(bridge.guideCalls, 0);
      expect(bridge.fetchedCatalogSources, isEmpty);
    });
  });

  group('UI: source switch-back & 4-locale 320dp @ 1.35x zero overflow', () {
    testWidgets('update-only mode keeps CN/Global selector when switching to no-update mirror', (tester) async {
      final bridge = FakeVoicePlatformBridge(autoPlay: false, deviceModelGuideInfo: _guide())
        ..installedLocalModels = [
          _bbpack(),
          _bbpack(packId: 'bellbird-voxcpm2-v79', modelId: 'voxcpm2', version: 'model-v4', sourceKey: 'bbpack:bellbird-voxcpm2-v79:cccccccccccc'),
        ]
        ..onFetchModelCatalog = (src) async =>
            _catalogJson(mingVer: src == 'cn' ? 'ming-v4' : 'ming-v3');

      await tester.pumpWidget(
        MaterialApp(
          locale: const Locale('zh'),
          supportedLocales: AppStrings.supportedLocales,
          localizationsDelegates: AppStrings.localizationsDelegates,
          home: ModelSelectionPage(
            bridge: bridge,
            palette: MorandiPalette.defaultSurface,
            guide: bridge.deviceModelGuideInfo,
            engineStatus: const EngineStatus(ready: true, modelName: 'model.qtts', modelSourceKey: 'bbpack:bellbird-ming-v79:aaaaaaaaaaaa'),
            onboarding: false,
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('update_model_btn_bellbird-ming-v79')), findsOneWidget);
      expect(find.byKey(const Key('model_source_local')), findsNothing);

      await tester.tap(find.byKey(const Key('model_source_intl')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('update_model_btn_bellbird-ming-v79')), findsNothing);
      expect(find.byKey(const Key('model_source_cn')), findsOneWidget);

      await tester.tap(find.byKey(const Key('model_source_cn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('update_model_btn_bellbird-ming-v79')), findsOneWidget);
    });

    for (final lang in const ['zh', 'en', 'es', 'th']) {
      testWidgets('320dp @ 1.35x zero overflow ($lang)', (tester) async {
        tester.view.physicalSize = const Size(320, 640);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);

        final errors = <FlutterErrorDetails>[];
        final prev = FlutterError.onError;
        FlutterError.onError = errors.add;
        addTearDown(() => FlutterError.onError = prev);

        final bridge = FakeVoicePlatformBridge(autoPlay: false, deviceModelGuideInfo: _guide())
          ..installedLocalModels = [
            _bbpack(),
            _bbpack(packId: 'bellbird-voxcpm2-v79', modelId: 'voxcpm2', version: 'model-v3', sourceKey: 'bbpack:bellbird-voxcpm2-v79:cccccccccccc'),
          ]
          ..remoteCatalogJson = _catalogJson();

        await tester.pumpWidget(
          MaterialApp(
            locale: Locale(lang),
            supportedLocales: AppStrings.supportedLocales,
            localizationsDelegates: AppStrings.localizationsDelegates,
            builder: (ctx, child) => MediaQuery(
              data: MediaQuery.of(ctx).copyWith(textScaler: const TextScaler.linear(1.35)),
              child: child!,
            ),
            home: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.defaultSurface,
              guide: bridge.deviceModelGuideInfo,
              engineStatus: const EngineStatus(ready: true, modelName: 'model.qtts', modelSourceKey: 'bbpack:bellbird-ming-v79:aaaaaaaaaaaa'),
              onboarding: false,
              onOpenBenchmark: ({required modelName, required modelSourceKey, required engineStatus, required guide, initialRecord, initialTargetLocalFileStamp, onModelChanged}) async {},
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('update_model_btn_bellbird-ming-v79')), findsOneWidget);

        unawaited(
          showReadingSettings(
            context: tester.element(find.byType(ModelSelectionPage)),
            palette: MorandiPalette.defaultSurface,
            setup: const ReadingSetup(enabled: true, opened: true, autoStart: false),
            openBattery: () async => true,
            openAutoStart: () async => true,
            hasModelUpdates: true,
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('settings_models_update_hint')), findsOneWidget);
        expect(errors, isEmpty, reason: 'overflow in $lang');
      });
    }
  });
}
