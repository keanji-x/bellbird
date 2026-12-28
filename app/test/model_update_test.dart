import 'dart:async';
import 'dart:convert';

import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/models/model_benchmark.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/core/platform/models/reading_setup.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/models/model_catalog.dart';
import 'package:bellbird/features/models/model_selection_controller.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/features/models/model_update.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/shell/reading_settings_sheet.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

const _shaV4 = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
const _shaAceV8 =
    'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';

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
  nativeFp16: 'supported',
  physicalVtcmMb: 8,
  supportTier: 'verified',
  appVersionCode: 400,
);

const _liteRtGuide = DeviceModelGuideInfo(
  socModel: 'MT6989',
  hardware: 'mt6989',
  board: 'k6989v1',
  displaySocCode: 'MT6989',
  chipNameZh: '天玑 9300',
  chipNameEn: 'Dimensity 9300',
  vendor: 'mediatek',
  targetTag: 'litert:npu',
  hexagonArch: '',
  supportTier: 'verified',
  litertPluginBundled: true,
  appVersionCode: 400,
);

ModelCatalog _buildCatalog({
  String mingVersion = 'ming-v4',
  String aceVersion = 'ace-v8',
  int minAppVersionCode = 100,
  String cnPath = 'models/ming-v4-v79.bbpack',
  String intlUrl =
      'https://huggingface.co/xiejiann/bellbird/resolve/main/ming-v4-v79.bbpack',
  bool? requiresFp16,
  int minVtcmMb = 0,
}) => ModelCatalog.tryParseJson(
  jsonEncode({
    'schemaVersion': 1,
    'updatedAt': '2026-12-28T00:00:00Z',
    'models': [
      {
        'id': 'ming',
        'name': 'Ming Omni',
        'status': 'available',
        'sizeBytes': 2168958484,
        'capabilities': ['tts'],
        'targets': {
          'v79': {
            'version': mingVersion,
            'fileName': 'ming-v4-v79.bbpack',
            'sizeBytes': 2168958484,
            'sha256': _shaV4,
            'cnPath': cnPath,
            'intlUrl': intlUrl,
            'minAppVersionCode': minAppVersionCode,
            'requiresFp16': ?requiresFp16,
            if (minVtcmMb > 0) 'minVtcmMb': minVtcmMb,
          },
          'litert_npu': {
            'version': mingVersion,
            'fileName': 'ming-v4-litert.bbpack',
            'sizeBytes': 2168958484,
            'sha256': _shaV4,
            'cnPath': cnPath,
            'intlUrl': intlUrl,
            'minAppVersionCode': minAppVersionCode,
          },
        },
      },
      {
        'id': 'ace-flash',
        'name': 'ACE Flash',
        'status': 'available',
        'sizeBytes': 1572864000,
        'capabilities': ['music_generation'],
        'targets': {
          'v79': {
            'version': aceVersion,
            'fileName': 'ace-flash-v8-v79.bbpack',
            'sizeBytes': 1572864000,
            'sha256': _shaAceV8,
            'cnPath': 'models/ace-flash-v8-v79.bbpack',
            'intlUrl':
                'https://huggingface.co/xiejiann/bellbird/resolve/main/ace-flash-v8-v79.bbpack',
            'minAppVersionCode': 100,
          },
        },
      },
    ],
  }),
)!;

InstalledLocalModel _mingInstalled({
  String packId = 'ming-v3-v79',
  String version = 'ming-v3',
  String? targetArch = 'v79',
  String sourceKey = 'bbpack:ming-v3-v79:111111111111',
  bool compatible = true,
  String format = 'bbpack',
}) => InstalledLocalModel(
  fileName: packId,
  sizeBytes: 2000000000,
  sourceKey: sourceKey,
  packId: format == 'bbpack' ? packId : null,
  modelId: format == 'bbpack' ? 'ming' : null,
  modelFile: format == 'bbpack' ? 'model.qtts' : null,
  version: version,
  targetArch: targetArch,
  hasAccel: format == 'bbpack',
  compatible: compatible,
  format: format,
);

InstalledLocalModel _aceInstalled({
  String packId = 'ace-flash-v7-v79',
  String version = 'ace-v7',
  String sourceKey = 'bbpack:ace-flash-v7-v79:222222222222',
}) => InstalledLocalModel(
  fileName: packId,
  sizeBytes: 1500000000,
  sourceKey: sourceKey,
  packId: packId,
  modelId: 'ace-flash',
  modelFile: 'acestep_turbo.qtts',
  version: version,
  targetArch: 'v79',
  hasAccel: true,
  compatible: true,
  format: 'bbpack',
);

class _TrackingBridge extends FakeVoicePlatformBridge {
  _TrackingBridge({
    super.engineStatus,
    super.appLanguage = 'zh',
  }) : super(autoPlay: false, deviceModelGuideInfo: _sm8750Guide);

  int listInstalledCalls = 0;
  int getGuideCalls = 0;
  Future<List<InstalledLocalModel>> Function()? onListInstalledLocalModels;
  Future<ModelTransferResult> Function({
    required String url,
    required String fileName,
    required String expectedSha256,
    int? expectedBytes,
    int? requestId,
    bool activate,
  })?
  onDownloadModelWithArgs;

  @override
  Future<List<InstalledLocalModel>> listInstalledLocalModels() async {
    listInstalledCalls++;
    final handler = onListInstalledLocalModels;
    if (handler != null) return handler();
    return super.listInstalledLocalModels();
  }

  @override
  Future<DeviceModelGuideInfo> getDeviceModelGuideInfo() async {
    getGuideCalls++;
    return super.getDeviceModelGuideInfo();
  }

  @override
  Future<ModelTransferResult> downloadModel({
    required String url,
    required String fileName,
    required String expectedSha256,
    int? expectedBytes,
    int? requestId,
    bool activate = true,
  }) async {
    downloadModelCalls++;
    lastDownloadUrl = url;
    lastDownloadFileName = fileName;
    lastDownloadSha256 = expectedSha256;
    lastDownloadExpectedBytes = expectedBytes;
    lastDownloadRequestId = requestId;
    lastDownloadActivate = activate;
    final handler = onDownloadModelWithArgs;
    if (handler != null) {
      return handler(
        url: url,
        fileName: fileName,
        expectedSha256: expectedSha256,
        expectedBytes: expectedBytes,
        requestId: requestId,
        activate: activate,
      );
    }
    return downloadModelResult;
  }
}

void main() {
  setUp(() {
    ModelCatalog.resetActiveForTest();
    ModelSelectionPage.resetDownloadTrackingForTest();
  });

  group('parseModelVersion & isRemoteVersionNewer (strict fail-closed)', () {
    test('parses canonical versions and rejects malformed strings', () {
      expect(
        parseModelVersion('ming-v3'),
        const ParsedModelVersion(prefix: 'ming', number: 3),
      );
      expect(
        parseModelVersion('  V2  '),
        const ParsedModelVersion(prefix: '', number: 2),
      );
      expect(
        parseModelVersion('my-model-v12'),
        const ParsedModelVersion(prefix: 'my-model', number: 12),
      );
      expect(
        parseModelVersion('v0'),
        const ParsedModelVersion(prefix: '', number: 0),
      );

      for (final invalid in [
        null,
        '',
        '   ',
        'ming-v04',
        'v01',
        'ming-v1-rc1',
        'ming-v1-dev',
        'ming-v1.1',
        'v1234567890',
        'ming_v4',
        '1.0.0',
        'ming-v-1',
        '-v1',
        'ming v4',
      ]) {
        expect(parseModelVersion(invalid), isNull, reason: 'input=$invalid');
      }
    });

    test('compares strictly matching prefixes without downgrades', () {
      expect(
        isRemoteVersionNewer(installedVersion: 'ming-v3', remoteVersion: 'ming-v4'),
        isTrue,
      );
      expect(
        isRemoteVersionNewer(installedVersion: 'model-v4', remoteVersion: 'model-v5'),
        isTrue,
      );
      expect(
        isRemoteVersionNewer(installedVersion: 'ace-v7', remoteVersion: 'ace-v8'),
        isTrue,
      );
      expect(
        isRemoteVersionNewer(installedVersion: 'v1', remoteVersion: 'v2'),
        isTrue,
      );

      // Equal, downgrade, prefix mismatch, and unparseable values fail closed.
      expect(
        isRemoteVersionNewer(installedVersion: 'ming-v4', remoteVersion: 'ming-v4'),
        isFalse,
      );
      expect(
        isRemoteVersionNewer(installedVersion: 'ming-v5', remoteVersion: 'ming-v4'),
        isFalse,
      );
      expect(
        isRemoteVersionNewer(installedVersion: 'cpu-v1', remoteVersion: 'ming-v4'),
        isFalse,
      );
      expect(
        isRemoteVersionNewer(installedVersion: 'v1', remoteVersion: 'ming-v2'),
        isFalse,
      );
      expect(
        isRemoteVersionNewer(installedVersion: 'ming-v3-rc1', remoteVersion: 'ming-v4'),
        isFalse,
      );
      expect(
        isRemoteVersionNewer(installedVersion: 'ming-v03', remoteVersion: 'ming-v4'),
        isFalse,
      );
      expect(
        isRemoteVersionNewer(installedVersion: 'ming-v3', remoteVersion: 'ming-v4-dev'),
        isFalse,
      );
    });
  });

  group('resolveAvailableModelUpdate guards', () {
    test('allows matching bbpack update on supported Qualcomm and LiteRT', () {
      final catalog = _buildCatalog();
      final qcomUpdate = resolveAvailableModelUpdate(
        item: _mingInstalled(),
        catalog: catalog,
        guide: _sm8750Guide,
      );
      expect(qcomUpdate, isNotNull);
      expect(qcomUpdate!.installedVersion, 'ming-v3');
      expect(qcomUpdate.remoteVersion, 'ming-v4');

      final liteRtUpdate = resolveAvailableModelUpdate(
        item: _mingInstalled(
          packId: 'ming-v3-litert',
          targetArch: 'litert_npu',
        ),
        catalog: catalog,
        guide: _liteRtGuide,
      );
      expect(liteRtUpdate, isNotNull);
      expect(liteRtUpdate!.target.fileName, 'ming-v4-litert.bbpack');

      final map = resolveAvailableModelUpdates(
        installed: [_mingInstalled(), _aceInstalled()],
        catalog: catalog,
        guide: _sm8750Guide,
      );
      expect(map.keys, containsAll(['ming-v3-v79', 'ace-flash-v7-v79']));
    });

    test('rejects bare qtts, incompatible, cpu, arch mismatch, unsupported chip, caps', () {
      final catalog = _buildCatalog();
      expect(
        resolveAvailableModelUpdate(
          item: _mingInstalled(packId: 'ming.qtts', format: 'qtts'),
          catalog: catalog,
          guide: _sm8750Guide,
        ),
        isNull,
      );
      expect(
        resolveAvailableModelUpdate(
          item: _mingInstalled(compatible: false),
          catalog: catalog,
          guide: _sm8750Guide,
        ),
        isNull,
      );
      expect(
        resolveAvailableModelUpdate(
          item: _mingInstalled(targetArch: 'cpu'),
          catalog: catalog,
          guide: _sm8750Guide,
        ),
        isNull,
      );
      expect(
        resolveAvailableModelUpdate(
          item: _mingInstalled(targetArch: 'v81'),
          catalog: catalog,
          guide: _sm8750Guide,
        ),
        isNull,
      );
      expect(
        resolveAvailableModelUpdate(
          item: _mingInstalled(targetArch: 'v79'),
          catalog: catalog,
          guide: _liteRtGuide,
        ),
        isNull,
      );
      expect(
        resolveAvailableModelUpdate(
          item: _mingInstalled(),
          catalog: catalog,
          guide: const DeviceModelGuideInfo(
            hexagonArch: 'v79',
            supportTier: 'unsupported',
            appVersionCode: 400,
          ),
        ),
        isNull,
      );
      expect(
        resolveAvailableModelUpdate(
          item: _mingInstalled(),
          catalog: _buildCatalog(requiresFp16: true),
          guide: const DeviceModelGuideInfo(
            hexagonArch: 'v79',
            nativeFp16: 'unsupported',
            supportTier: 'verified',
            appVersionCode: 400,
          ),
        ),
        isNull,
      );
      expect(
        resolveAvailableModelUpdate(
          item: _mingInstalled(),
          catalog: _buildCatalog(minVtcmMb: 12),
          guide: const DeviceModelGuideInfo(
            hexagonArch: 'v79',
            nativeFp16: 'supported',
            physicalVtcmMb: 8,
            supportTier: 'verified',
            appVersionCode: 400,
          ),
        ),
        isNull,
      );
      expect(
        resolveAvailableModelUpdate(
          item: _mingInstalled(),
          catalog: _buildCatalog(cnPath: '', intlUrl: ''),
          guide: _sm8750Guide,
        ),
        isNull,
      );
      // Reject CPU-only installed packs (hasAccel == false).
      expect(
        resolveAvailableModelUpdate(
          item: const InstalledLocalModel(
            fileName: 'ming-v3-v79',
            sizeBytes: 2000000000,
            sourceKey: 'bbpack:ming-v3-v79:111111111111',
            packId: 'ming-v3-v79',
            modelId: 'ming',
            modelFile: 'model.qtts',
            version: 'ming-v3',
            targetArch: 'v79',
            hasAccel: false,
            compatible: true,
            format: 'bbpack',
          ),
          catalog: catalog,
          guide: _sm8750Guide,
        ),
        isNull,
      );
      // Reject unknown nativeFp16 when requiresFp16 == true.
      expect(
        resolveAvailableModelUpdate(
          item: _mingInstalled(),
          catalog: _buildCatalog(requiresFp16: true),
          guide: const DeviceModelGuideInfo(
            hexagonArch: 'v79',
            nativeFp16: 'unknown',
            supportTier: 'verified',
            appVersionCode: 400,
          ),
        ),
        isNull,
      );
      // Reject bare .qtts remote target artifacts.
      final qttsTargetCatalog = ModelCatalog.tryParseJson(
        jsonEncode({
          'schemaVersion': 1,
          'updatedAt': '2026-12-28T00:00:00Z',
          'models': [
            {
              'id': 'ming',
              'name': 'Ming Omni',
              'status': 'available',
              'sizeBytes': 2168958484,
              'capabilities': ['tts'],
              'targets': {
                'v79': {
                  'version': 'ming-v4',
                  'fileName': 'ming-v4-v79.qtts',
                  'sizeBytes': 2168958484,
                  'sha256': _shaV4,
                  'cnPath': 'models/ming-v4-v79.qtts',
                  'intlUrl': '',
                  'minAppVersionCode': 100,
                },
              },
            },
          ],
        }),
      )!;
      expect(
        resolveAvailableModelUpdate(
          item: _mingInstalled(),
          catalog: qttsTargetCatalog,
          guide: _sm8750Guide,
        ),
        isNull,
      );
    });

    test('blocks update when appVersionCode == 0 even if minAppVersionCode == 0', () async {
      final bridge = _TrackingBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:ming-v3-v79:111111111111',
        ),
      );
      bridge.installedLocalModels = [_mingInstalled()];
      bridge.remoteCatalogJson = jsonEncode({
        'schemaVersion': 1,
        'updatedAt': '2026-12-28T00:00:00Z',
        'models': [
          {
            'id': 'ming',
            'name': 'Ming Omni',
            'status': 'available',
            'sizeBytes': 2168958484,
            'capabilities': ['tts'],
            'targets': {
              'v79': {
                'version': 'ming-v4',
                'fileName': 'ming-v4-v79.bbpack',
                'sizeBytes': 2168958484,
                'sha256': _shaV4,
                'cnPath': 'models/ming-v4-v79.bbpack',
                'intlUrl': '',
                'minAppVersionCode': 0,
              },
            },
          },
        ],
      });
      final feedback = <ModelFeedback>[];
      final ctrl = ModelSelectionController(
        bridge: bridge,
        guide: const DeviceModelGuideInfo(
          socModel: 'SM8750',
          hardware: 'qcom',
          displaySocCode: 'SM8750',
          vendor: 'qualcomm',
          targetTag: 'qnn:v79',
          hexagonArch: 'v79',
          supportTier: 'verified',
          appVersionCode: 0,
        ),
        engineStatus: bridge.engineStatus,
        onboarding: false,
        onFeedback: feedback.add,
      )..start();
      ctrl.syncAutoSource(ModelSource.cn);
      await Future<void>.delayed(const Duration(milliseconds: 20));
      await ctrl.updateInstalledModel(_mingInstalled());
      expect(bridge.downloadModelCalls, 0);
      expect(feedback.last.kind, ModelFeedbackKind.versionUnknown);
      ctrl.dispose();
    });

    test('still surfaces update when app upgrade gate applies', () {
      final catalog = _buildCatalog(minAppVersionCode: 500);
      final update = resolveAvailableModelUpdate(
        item: _mingInstalled(),
        catalog: catalog,
        guide: _sm8750Guide,
      );
      expect(update, isNotNull);
      expect(update!.target.minAppVersionCode, 500);
    });
  });

  group('ModelSelectionController update flows', () {
    test('blocks download when minAppVersionCode > appVersionCode or appVersionCode == 0', () async {
      final bridge = _TrackingBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:ming-v3-v79:111111111111',
        ),
      );
      bridge.installedLocalModels = [_mingInstalled()];
      bridge.remoteCatalogJson = jsonEncode({
        'schemaVersion': 1,
        'updatedAt': '2026-12-28T00:00:00Z',
        'models': [
          {
            'id': 'ming',
            'name': 'Ming Omni',
            'status': 'available',
            'sizeBytes': 2168958484,
            'capabilities': ['tts'],
            'targets': {
              'v79': {
                'version': 'ming-v4',
                'fileName': 'ming-v4-v79.bbpack',
                'sizeBytes': 2168958484,
                'sha256': _shaV4,
                'cnPath': 'models/ming-v4-v79.bbpack',
                'intlUrl':
                    'https://huggingface.co/xiejiann/bellbird/resolve/main/ming-v4-v79.bbpack',
                'minAppVersionCode': 500,
              },
            },
          },
        ],
      });
      final feedback = <ModelFeedback>[];
      final ctrl = ModelSelectionController(
        bridge: bridge,
        guide: _sm8750Guide,
        engineStatus: bridge.engineStatus,
        onboarding: false,
        onFeedback: feedback.add,
      )..start();
      ctrl.syncAutoSource(ModelSource.cn);
      await Future<void>.delayed(const Duration(milliseconds: 20));

      await ctrl.updateInstalledModel(_mingInstalled());
      expect(bridge.downloadModelCalls, 0);
      expect(feedback.last.kind, ModelFeedbackKind.updateRequired);

      ctrl.updateGuide(
        const DeviceModelGuideInfo(
          socModel: 'SM8750',
          hardware: 'qcom',
          displaySocCode: 'SM8750',
          vendor: 'qualcomm',
          targetTag: 'qnn:v79',
          hexagonArch: 'v79',
          supportTier: 'verified',
          appVersionCode: 0,
        ),
      );
      await ctrl.updateInstalledModel(_mingInstalled());
      expect(bridge.downloadModelCalls, 0);
      expect(feedback.last.kind, ModelFeedbackKind.versionUnknown);
      ctrl.dispose();
    });

    test('active model update passes activate=true, refreshes state, clears update', () async {
      final bridge = _TrackingBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:ming-v3-v79:111111111111',
        ),
      );
      final oldMing = _mingInstalled();
      final newMing = _mingInstalled(
        packId: 'ming-v4-v79',
        version: 'ming-v4',
        sourceKey: 'bbpack:ming-v4-v79:999999999999',
      );
      bridge.installedLocalModels = [oldMing];
      bridge.remoteCatalogJson = jsonEncode({
        'schemaVersion': 1,
        'updatedAt': '2026-12-28T00:00:00Z',
        'models': [
          {
            'id': 'ming',
            'name': 'Ming Omni',
            'status': 'available',
            'sizeBytes': 2168958484,
            'capabilities': ['tts'],
            'targets': {
              'v79': {
                'version': 'ming-v4',
                'fileName': 'ming-v4-v79.bbpack',
                'sizeBytes': 2168958484,
                'sha256': _shaV4,
                'cnPath': 'models/ming-v4-v79.bbpack',
                'intlUrl': '',
                'minAppVersionCode': 100,
              },
            },
          },
        ],
      });
      bridge.onDownloadModelWithArgs = ({
        required String url,
        required String fileName,
        required String expectedSha256,
        int? expectedBytes,
        int? requestId,
        bool activate = true,
      }) async {
        bridge.installedLocalModels = [newMing];
        bridge.engineStatus = const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:ming-v4-v79:999999999999',
        );
        return const ModelTransferResult(
          ok: true,
          code: 'OK',
          fileName: 'ming-v4-v79.bbpack',
          initialized: true,
          requiresRestart: false,
        );
      };

      final feedback = <ModelFeedback>[];
      var activations = 0;
      final ctrl = ModelSelectionController(
        bridge: bridge,
        guide: _sm8750Guide,
        engineStatus: bridge.engineStatus,
        onboarding: false,
        onModelReady: () async {
          activations++;
        },
        onFeedback: feedback.add,
      )..start();
      ctrl.syncAutoSource(ModelSource.cn);
      await Future<void>.delayed(const Duration(milliseconds: 20));
      expect(ctrl.hasAvailableUpdates, isTrue);

      await ctrl.updateInstalledModel(oldMing);
      expect(bridge.downloadModelCalls, 1);
      expect(bridge.lastDownloadActivate, isTrue);
      expect(activations, 1);
      expect(ctrl.engineStatus.modelSourceKey, 'bbpack:ming-v4-v79:999999999999');
      expect(ctrl.hasAvailableUpdates, isFalse);
      expect(feedback.last.kind, ModelFeedbackKind.updateSuccess);
      expect(feedback.last.activatedModel, isTrue);
      ctrl.dispose();
    });

    test('inactive model update passes activate=false without interrupting active model', () async {
      final bridge = _TrackingBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:ming-v4-v79:999999999999',
        ),
      );
      final aceOld = _aceInstalled();
      final aceNew = _aceInstalled(
        packId: 'ace-flash-v8-v79',
        version: 'ace-v8',
        sourceKey: 'bbpack:ace-flash-v8-v79:333333333333',
      );
      bridge.installedLocalModels = [
        _mingInstalled(
          packId: 'ming-v4-v79',
          version: 'ming-v4',
          sourceKey: 'bbpack:ming-v4-v79:999999999999',
        ),
        aceOld,
      ];
      bridge.remoteCatalogJson = jsonEncode({
        'schemaVersion': 1,
        'updatedAt': '2026-12-28T00:00:00Z',
        'models': [
          {
            'id': 'ace-flash',
            'name': 'ACE Flash',
            'status': 'available',
            'sizeBytes': 1572864000,
            'capabilities': ['music_generation'],
            'targets': {
              'v79': {
                'version': 'ace-v8',
                'fileName': 'ace-flash-v8-v79.bbpack',
                'sizeBytes': 1572864000,
                'sha256': _shaAceV8,
                'cnPath': 'models/ace-flash-v8-v79.bbpack',
                'intlUrl': '',
                'minAppVersionCode': 100,
              },
            },
          },
        ],
      });
      bridge.onDownloadModelWithArgs = ({
        required String url,
        required String fileName,
        required String expectedSha256,
        int? expectedBytes,
        int? requestId,
        bool activate = true,
      }) async {
        bridge.installedLocalModels = [
          _mingInstalled(
            packId: 'ming-v4-v79',
            version: 'ming-v4',
            sourceKey: 'bbpack:ming-v4-v79:999999999999',
          ),
          aceNew,
        ];
        return const ModelTransferResult(
          ok: true,
          code: 'OK',
          fileName: 'ace-flash-v8-v79.bbpack',
          initialized: false,
          requiresRestart: false,
        );
      };

      final feedback = <ModelFeedback>[];
      var activations = 0;
      final ctrl = ModelSelectionController(
        bridge: bridge,
        guide: _sm8750Guide,
        engineStatus: bridge.engineStatus,
        onboarding: false,
        onModelReady: () async {
          activations++;
        },
        onFeedback: feedback.add,
      )..start();
      ctrl.syncAutoSource(ModelSource.cn);
      await Future<void>.delayed(const Duration(milliseconds: 20));
      expect(ctrl.availableUpdateForInstalledItem(aceOld), isNotNull);

      await ctrl.updateInstalledModel(aceOld);
      expect(bridge.downloadModelCalls, 1);
      expect(bridge.lastDownloadActivate, isFalse);
      expect(activations, 0);
      expect(ctrl.engineStatus.modelSourceKey, 'bbpack:ming-v4-v79:999999999999');
      expect(ctrl.hasAvailableUpdates, isFalse);
      expect(feedback.last.kind, ModelFeedbackKind.updateSuccess);
      expect(feedback.last.activatedModel, isFalse);
      ctrl.dispose();
    });
  });

  group('Silent check, offline fallback, and crash-loop deferral', () {
    test('offline / throwing fetchModelCatalog fails silently and retries later', () async {
      final bridge = _TrackingBridge();
      bridge.installedLocalModels = [_mingInstalled()];
      var fail = true;
      bridge.onFetchModelCatalog = (_) async {
        if (fail) throw StateError('offline');
        return jsonEncode({
          'schemaVersion': 1,
          'updatedAt': '2026-12-28T00:00:00Z',
          'models': [
            {
              'id': 'ming',
              'name': 'Ming Omni',
              'status': 'available',
              'sizeBytes': 2168958484,
              'capabilities': ['tts'],
              'targets': {
                'v79': {
                  'version': 'ming-v4',
                  'fileName': 'ming-v4-v79.bbpack',
                  'sizeBytes': 2168958484,
                  'sha256': _shaV4,
                  'cnPath': 'models/ming-v4-v79.bbpack',
                  'intlUrl': '',
                  'minAppVersionCode': 100,
                },
              },
            },
          ],
        });
      };
      final store = ModelStoreController(
        bridge: bridge,
        guide: _sm8750Guide,
      )..start();
      await store.checkForModelUpdates(source: 'cn');
      expect(store.hasAvailableUpdates, isFalse);
      expect(bridge.downloadModelCalls, 0);

      fail = false;
      await store.checkForModelUpdates(source: 'cn');
      expect(store.hasAvailableUpdates, isTrue);
      // Cached after success: no redundant network call without force=true.
      final callsAfterSuccess = bridge.fetchedCatalogSources.length;
      await store.checkForModelUpdates(source: 'cn');
      expect(bridge.fetchedCatalogSources.length, callsAfterSuccess);
      store.dispose();
    });

    test('stale out-of-order fetchModelCatalog response never overwrites newer source', () async {
      final bridge = _TrackingBridge();
      bridge.installedLocalModels = [_mingInstalled()];
      final cnCompleter = Completer<String?>();
      final intlCompleter = Completer<String?>();
      bridge.onFetchModelCatalog = (source) =>
          source == 'cn' ? cnCompleter.future : intlCompleter.future;

      final store = ModelStoreController(bridge: bridge, guide: _sm8750Guide)
        ..start();
      final fCn = store.fetchRemoteCatalog(source: 'cn', force: true);
      final fIntl = store.fetchRemoteCatalog(source: 'intl', force: true);

      // Newer intl response completes first with ming-v4.
      intlCompleter.complete(
        jsonEncode({
          'schemaVersion': 1,
          'updatedAt': '2026-12-28T00:00:00Z',
          'models': [
            {
              'id': 'ming',
              'name': 'Ming Omni Intl',
              'status': 'available',
              'sizeBytes': 2168958484,
              'capabilities': ['tts'],
              'targets': {
                'v79': {
                  'version': 'ming-v4',
                  'fileName': 'ming-v4-v79.bbpack',
                  'sizeBytes': 2168958484,
                  'sha256': _shaV4,
                  'cnPath': '',
                  'intlUrl':
                      'https://huggingface.co/xiejiann/bellbird/resolve/main/ming-v4-v79.bbpack',
                },
              },
            },
          ],
        }),
      );
      expect((await fIntl)?.models.single.name, 'Ming Omni Intl');

      // Stale cn response completes later and MUST be ignored.
      cnCompleter.complete(
        jsonEncode({
          'schemaVersion': 1,
          'updatedAt': '2026-12-28T00:00:00Z',
          'models': [
            {
              'id': 'ming',
              'name': 'Ming Omni Stale CN',
              'status': 'available',
              'sizeBytes': 2168958484,
              'capabilities': ['tts'],
              'targets': {
                'v79': {
                  'version': 'ming-v3',
                  'fileName': 'ming-v3-v79.bbpack',
                  'sizeBytes': 2168958484,
                  'sha256': _shaV4,
                  'cnPath': 'models/ming-v3-v79.bbpack',
                  'intlUrl': '',
                },
              },
            },
          ],
        }),
      );
      expect(await fCn, isNull);
      expect(ModelCatalog.active.models.single.name, 'Ming Omni Intl');
      expect(store.cachedRemoteCatalog('cn'), isNull);
      expect(store.cachedRemoteCatalog('intl')?.models.single.name, 'Ming Omni Intl');
      store.dispose();
    });

    test('reattached inactive update terminal skips onModelReady but refreshes installed list', () async {
      final bridge = _TrackingBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:ming-v4-v79:999999999999',
        ),
      );
      final aceOld = _aceInstalled();
      final aceNew = _aceInstalled(
        packId: 'ace-flash-v8-v79',
        version: 'ace-v8',
        sourceKey: 'bbpack:ace-flash-v8-v79:333333333333',
      );
      bridge.installedLocalModels = [aceOld];
      bridge.activeModelDownload = const ModelDownloadProgress(
        state: 'downloading',
        fileName: 'ace-flash-v8-v79.bbpack',
        downloadedBytes: 100,
        totalBytes: 200,
        progress: 0.5,
        requestId: 77,
        seq: 1,
      );
      var activations = 0;
      final feedback = <ModelFeedback>[];
      final store = ModelStoreController(
        bridge: bridge,
        guide: _sm8750Guide,
        engineStatus: bridge.engineStatus,
        onModelActivated: () async {
          activations++;
        },
      )
        ..addFeedbackListener(feedback.add)
        ..start();
      await Future<void>.delayed(const Duration(milliseconds: 20));
      expect(store.downloading, isTrue);

      bridge.installedLocalModels = [aceNew];
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'completed',
          fileName: 'ace-flash-v8-v79.bbpack',
          downloadedBytes: 200,
          totalBytes: 200,
          progress: 1.0,
          requestId: 77,
          seq: 2,
          code: 'OK',
          initialized: false,
          requiresRestart: false,
        ),
      );
      await Future<void>.delayed(const Duration(milliseconds: 40));

      expect(activations, 0);
      expect(store.installedLocal.single.packId, 'ace-flash-v8-v79');
      expect(feedback.last.kind, ModelFeedbackKind.downloadSuccess);
      expect(feedback.last.activatedModel, isFalse);
      store.dispose();
    });

    test('activate=false forced reload returning requiresRestart syncs engine and emits selectedRestart', () async {
      final bridge = _TrackingBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:ming-v4-v79:999999999999',
        ),
      );
      bridge.onDownloadModelWithArgs = ({
        required String url,
        required String fileName,
        required String expectedSha256,
        int? expectedBytes,
        int? requestId,
        bool activate = true,
      }) async => const ModelTransferResult(
        ok: true,
        code: 'OK',
        fileName: 'ace-flash-v8-v79.bbpack',
        initialized: false,
        requiresRestart: true,
      );
      var engineStateEvents = 0;
      var activations = 0;
      final feedback = <ModelFeedback>[];
      final store = ModelStoreController(
        bridge: bridge,
        guide: _sm8750Guide,
        engineStatus: bridge.engineStatus,
        onEngineStateChanged: () async {
          engineStateEvents++;
        },
        onModelActivated: () async {
          activations++;
        },
      )
        ..addFeedbackListener(feedback.add)
        ..start();

      await store.downloadModel(
        url: 'https://huggingface.co/xiejiann/bellbird/resolve/main/ace-flash-v8-v79.bbpack',
        fileName: 'ace-flash-v8-v79.bbpack',
        expectedSha256: _shaAceV8,
        activate: false,
        isUpdate: true,
      );

      expect(engineStateEvents, 1);
      expect(activations, 1);
      expect(feedback.last.kind, ModelFeedbackKind.selectedRestart);
      expect(feedback.last.activatedModel, isFalse);
      store.dispose();
    });

    test('checkForModelUpdates abandons if catalog fetch gen advanced during initial await', () async {
      final bridge = _TrackingBridge();
      final listCompleter = Completer<List<InstalledLocalModel>>();
      bridge.onListInstalledLocalModels = () => listCompleter.future;
      final intlCompleter = Completer<String?>();
      bridge.onFetchModelCatalog = (source) =>
          source == 'intl' ? intlCompleter.future : Future.value(null);

      final store = ModelStoreController(bridge: bridge, guide: _sm8750Guide)
        ..start();
      // Start silent CN check; suspends on listInstalledLocalModels.
      final checkFuture = store.checkForModelUpdates(source: 'cn');
      await Future<void>.delayed(Duration.zero);

      // While silent check is awaiting installed list, page starts an INTL fetch.
      final intlFuture = store.fetchRemoteCatalog(source: 'intl', force: true);

      // Unblock silent CN check; it MUST abort and not cancel/overwrite INTL fetch.
      listCompleter.complete([_mingInstalled()]);
      await checkFuture;
      expect(bridge.fetchedCatalogSources, equals(['intl']));

      intlCompleter.complete(
        jsonEncode({
          'schemaVersion': 1,
          'updatedAt': '2026-12-28T00:00:00Z',
          'models': [
            {
              'id': 'ming',
              'name': 'Ming INTL Kept',
              'status': 'available',
              'sizeBytes': 2168958484,
              'capabilities': ['tts'],
              'targets': {
                'v79': {
                  'version': 'ming-v4',
                  'fileName': 'ming-v4-v79.bbpack',
                  'sizeBytes': 2168958484,
                  'sha256': _shaV4,
                  'cnPath': '',
                  'intlUrl':
                      'https://huggingface.co/xiejiann/bellbird/resolve/main/ming-v4-v79.bbpack',
                },
              },
            },
          ],
        }),
      );
      expect((await intlFuture)?.models.single.name, 'Ming INTL Kept');
      store.dispose();
    });

    testWidgets('crash-loop deferred home skips model inventory and catalog checks', (tester) async {
      final bridge = _TrackingBridge(
        engineStatus: const EngineStatus(
          ready: false,
          initState: 'DEFERRED',
          recovery: 'CRASH_LOOP',
        ),
      );
      await tester.pumpWidget(
        MaterialApp(
          localizationsDelegates: AppStrings.localizationsDelegates,
          supportedLocales: AppStrings.supportedLocales,
          locale: const Locale('zh'),
          home: BraunVoiceHome(bridge: bridge, roleApi: FakeRoles()),
        ),
      );
      await tester.pumpAndSettle();
      expect(bridge.fetchedCatalogSources, isEmpty);
      expect(bridge.listInstalledCalls, 0);
      expect(bridge.getGuideCalls, 0);
      expect(find.byType(SnackBar), findsNothing);
    });
  });

  group('4-locale 320dp @ 1.35x zero-overflow widget tests', () {
    for (final locale in const [
      Locale('zh'),
      Locale('en'),
      Locale('es'),
      Locale('th'),
    ]) {
      testWidgets(
        'ModelSelectionPage & ReadingSettingsSheet render updates cleanly (${locale.languageCode})',
        (tester) async {
          ModelCatalog.resetActiveForTest();
          tester.view.physicalSize = const Size(320, 740);
          tester.view.devicePixelRatio = 1.0;
          addTearDown(tester.view.reset);

          final catalog = _buildCatalog();
          ModelCatalog.updateActive(catalog, isRemote: true);
          final bridge = _TrackingBridge(
            appLanguage: locale.languageCode,
            engineStatus: const EngineStatus(
              ready: true,
              modelName: 'model.qtts',
              modelSourceKey: 'bbpack:ming-v3-v79:111111111111',
            ),
          );
          bridge.installedLocalModels = [_mingInstalled(), _aceInstalled()];
          bridge.modelBenchmarks = {
            ModelBenchmarkRecord.recordKey(
              'bbpack:ming-v3-v79:111111111111',
              'model.qtts',
            ): const ModelBenchmarkRecord(
              modelKey: 'bbpack:ming-v3-v79:111111111111::model.qtts',
              modelName: 'model.qtts',
              modelSourceKey: 'bbpack:ming-v3-v79:111111111111',
              rtf: 0.412,
              firstPcmMs: 320,
              htpActive: true,
              chipCode: 'SM8750',
              hexagonArch: 'v79',
              testedAtMs: 1700000000000,
            ),
          };
          bridge.remoteCatalogJson = jsonEncode({
            'schemaVersion': 1,
            'updatedAt': '2026-12-28T00:00:00Z',
            'models': [
              {
                'id': 'ming',
                'name': 'Ming Omni',
                'status': 'available',
                'sizeBytes': 2168958484,
                'capabilities': ['tts'],
                'targets': {
                  'v79': {
                    'version': 'ming-v4',
                    'fileName': 'ming-v4-v79.bbpack',
                    'sizeBytes': 2168958484,
                    'sha256': _shaV4,
                    'cnPath': 'models/ming-v4-v79.bbpack',
                    'intlUrl':
                        'https://huggingface.co/xiejiann/bellbird/resolve/main/ming-v4-v79.bbpack',
                    'minAppVersionCode': 100,
                  },
                },
              },
              {
                'id': 'ace-flash',
                'name': 'ACE Flash',
                'status': 'available',
                'sizeBytes': 1572864000,
                'capabilities': ['music_generation'],
                'targets': {
                  'v79': {
                    'version': 'ace-v8',
                    'fileName': 'ace-flash-v8-v79.bbpack',
                    'sizeBytes': 1572864000,
                    'sha256': _shaAceV8,
                    'cnPath': 'models/ace-flash-v8-v79.bbpack',
                    'intlUrl':
                        'https://huggingface.co/xiejiann/bellbird/resolve/main/ace-flash-v8-v79.bbpack',
                    'minAppVersionCode': 100,
                  },
                },
              },
            ],
          });

          final langCtrl = AppLanguageController(
            AppLanguage.fromStorageKey(locale.languageCode),
          );
          addTearDown(langCtrl.dispose);

          await tester.pumpWidget(
            AppLanguageScope(
              controller: langCtrl,
              child: MaterialApp(
                localizationsDelegates: AppStrings.localizationsDelegates,
                supportedLocales: AppStrings.supportedLocales,
                locale: locale,
                builder: (context, child) => MediaQuery(
                  data: MediaQuery.of(context).copyWith(
                    textScaler: const TextScaler.linear(1.35),
                  ),
                  child: child!,
                ),
                home: ModelSelectionPage(
                  bridge: bridge,
                  palette: MorandiPalette.slateMist,
                  guide: _sm8750Guide,
                  engineStatus: bridge.engineStatus,
                  onboarding: false,
                  onOpenBenchmark: ({
                    required String modelName,
                    required String modelSourceKey,
                    required EngineStatus engineStatus,
                    required DeviceModelGuideInfo guide,
                    ModelBenchmarkRecord? initialRecord,
                    String? initialTargetLocalFileStamp,
                    Future<void> Function()? onModelChanged,
                  }) async {},
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(
            find.byKey(const Key('update_model_btn_ming-v3-v79')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('update_model_btn_ace-flash-v7-v79')),
            findsOneWidget,
          );
          expect(find.byKey(const Key('model_source_cn')), findsOneWidget);
          expect(find.byKey(const Key('model_source_intl')), findsOneWidget);
          expect(find.byKey(const Key('model_source_local')), findsNothing);
          expect(tester.takeException(), isNull);

          // Now verify ReadingSettingsSheet shows the static update hint with zero overflow.
          await tester.pumpWidget(
            AppLanguageScope(
              controller: langCtrl,
              child: MaterialApp(
                localizationsDelegates: AppStrings.localizationsDelegates,
                supportedLocales: AppStrings.supportedLocales,
                locale: locale,
                builder: (context, child) => MediaQuery(
                  data: MediaQuery.of(context).copyWith(
                    textScaler: const TextScaler.linear(1.35),
                  ),
                  child: child!,
                ),
                home: Scaffold(
                  body: Builder(
                    builder: (ctx) => TextButton(
                      key: const Key('open_settings'),
                      onPressed: () {
                        unawaited(
                          showReadingSettings(
                            context: ctx,
                            palette: MorandiPalette.slateMist,
                            setup: const ReadingSetup(
                              enabled: true,
                              opened: true,
                              autoStart: true,
                            ),
                            openBattery: () async => true,
                            openAutoStart: () async => true,
                            engineStatus: bridge.engineStatus,
                            hasModelUpdates: true,
                            languageController: langCtrl,
                          ),
                        );
                      },
                      child: const Text('Open'),
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.tap(find.byKey(const Key('open_settings')));
          await tester.pumpAndSettle();

          final expectedHint =
              AppStrings.forLocale(locale).settingsModelsUpdateAvailable;
          expect(
            find.byKey(const Key('settings_models_update_hint')),
            findsOneWidget,
          );
          expect(find.text(expectedHint), findsOneWidget);
          expect(tester.takeException(), isNull);
        },
      );
    }

    testWidgets(
      'update-only mode shows only CN/Global and switching source refreshes update list',
      (tester) async {
        ModelCatalog.resetActiveForTest();
        final bridge = _TrackingBridge(
          appLanguage: 'zh',
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'model.qtts',
            modelSourceKey: 'bbpack:ming-v3-v79:111111111111',
          ),
        );
        bridge.installedLocalModels = [_mingInstalled()];
        bridge.onFetchModelCatalog = (source) async => jsonEncode({
          'schemaVersion': 1,
          'updatedAt': '2026-12-28T00:00:00Z',
          'models': [
            {
              'id': 'ming',
              'name': 'Ming Omni',
              'status': 'available',
              'sizeBytes': 2168958484,
              'capabilities': ['tts'],
              'targets': {
                'v79': {
                  'version': source == 'cn' ? 'ming-v4' : 'ming-v3',
                  'fileName': source == 'cn'
                      ? 'ming-v4-v79.bbpack'
                      : 'ming-v3-v79.bbpack',
                  'sizeBytes': 2168958484,
                  'sha256': _shaV4,
                  'cnPath': 'models/ming-v4-v79.bbpack',
                  'intlUrl':
                      'https://huggingface.co/xiejiann/bellbird/resolve/main/ming-v3-v79.bbpack',
                  'minAppVersionCode': 100,
                },
              },
            },
          ],
        });

        final langCtrl = AppLanguageController(AppLanguage.zh);
        addTearDown(langCtrl.dispose);
        await tester.pumpWidget(
          AppLanguageScope(
            controller: langCtrl,
            child: MaterialApp(
              localizationsDelegates: AppStrings.localizationsDelegates,
              supportedLocales: AppStrings.supportedLocales,
              locale: const Locale('zh'),
              home: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: _sm8750Guide,
                engineStatus: bridge.engineStatus,
                onboarding: false,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('model_source_cn')), findsOneWidget);
        expect(find.byKey(const Key('model_source_intl')), findsOneWidget);
        expect(find.byKey(const Key('model_source_local')), findsNothing);
        expect(
          find.byKey(const Key('update_model_btn_ming-v3-v79')),
          findsOneWidget,
        );

        await tester.tap(find.byKey(const Key('model_source_intl')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('update_model_btn_ming-v3-v79')),
          findsNothing,
        );
        // Source selector MUST stay visible after switching to a mirror with no updates
        // so the user can switch back to CN freely.
        expect(find.byKey(const Key('model_source_cn')), findsOneWidget);
        expect(find.byKey(const Key('model_source_intl')), findsOneWidget);

        await tester.tap(find.byKey(const Key('model_source_cn')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('update_model_btn_ming-v3-v79')),
          findsOneWidget,
        );
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'acquire mode with Local selected disables update button and blocks download',
      (tester) async {
        ModelCatalog.resetActiveForTest();
        final bridge = _TrackingBridge(
          appLanguage: 'zh',
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'model.qtts',
            modelSourceKey: 'bbpack:ming-v3-v79:111111111111',
          ),
        );
        // Use ming_dense at ming-v2 so even bundled assets/models.json (ming-v3)
        // still offers an update after switching to Local.
        final mingV2 = const InstalledLocalModel(
          fileName: 'ming-v2-v79',
          sizeBytes: 2000000000,
          sourceKey: 'bbpack:ming-v2-v79:111111111111',
          packId: 'ming-v2-v79',
          modelId: 'ming_dense',
          modelFile: 'model.qtts',
          version: 'ming-v2',
          targetArch: 'v79',
          hasAccel: true,
          compatible: true,
          format: 'bbpack',
        );
        bridge.installedLocalModels = [mingV2];
        bridge.remoteCatalogJson = jsonEncode({
          'schemaVersion': 1,
          'updatedAt': '2026-12-28T00:00:00Z',
          'models': [
            {
              'id': 'ming_dense',
              'name': 'Ming Omni',
              'status': 'available',
              'sizeBytes': 2168958484,
              'capabilities': ['tts'],
              'targets': {
                'v79': {
                  'version': 'ming-v4',
                  'fileName': 'ming-v4-v79.bbpack',
                  'sizeBytes': 2168958484,
                  'sha256': _shaV4,
                  'cnPath': 'models/ming-v4-v79.bbpack',
                  'intlUrl':
                      'https://huggingface.co/xiejiann/bellbird/resolve/main/ming-v4-v79.bbpack',
                  'minAppVersionCode': 100,
                },
              },
            },
            {
              'id': 'ace-flash',
              'name': 'ACE Flash',
              'status': 'available',
              'sizeBytes': 1572864000,
              'capabilities': ['music_generation'],
              'targets': {
                'v79': {
                  'version': 'ace-v8',
                  'fileName': 'ace-flash-v8-v79.bbpack',
                  'sizeBytes': 1572864000,
                  'sha256': _shaAceV8,
                  'cnPath': 'models/ace-flash-v8-v79.bbpack',
                  'intlUrl':
                      'https://huggingface.co/xiejiann/bellbird/resolve/main/ace-flash-v8-v79.bbpack',
                  'minAppVersionCode': 100,
                },
              },
            },
          ],
        });

        final langCtrl = AppLanguageController(AppLanguage.zh);
        addTearDown(langCtrl.dispose);
        await tester.pumpWidget(
          AppLanguageScope(
            controller: langCtrl,
            child: MaterialApp(
              localizationsDelegates: AppStrings.localizationsDelegates,
              supportedLocales: AppStrings.supportedLocales,
              locale: const Locale('zh'),
              home: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: _sm8750Guide,
                engineStatus: bridge.engineStatus,
                onboarding: false,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Enter acquire mode by tapping an uninstalled catalog model.
        await tester.tap(find.byKey(const Key('model_row_ace-flash')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_source_local')), findsOneWidget);

        // Select Local source -> update button is disabled and tapping does nothing.
        await tester.tap(find.byKey(const Key('model_source_local')));
        await tester.pumpAndSettle();
        final updateBtn = tester.widget<InkWell>(
          find.byKey(const Key('update_model_btn_ming-v2-v79')),
        );
        expect(updateBtn.onTap, isNull);
        await tester.tap(find.byKey(const Key('update_model_btn_ming-v2-v79')));
        await tester.pumpAndSettle();
        expect(bridge.downloadModelCalls, 0);
        expect(tester.takeException(), isNull);
      },
    );
  });
}
