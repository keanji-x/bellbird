import 'dart:async';
import 'dart:convert';

import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/core/platform/models/model_benchmark.dart';
import 'package:bellbird/features/models/model_catalog.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/features/tts_reading/player_controls.dart';
import 'package:bellbird/shell/voice_header.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

void main() {
  setUp(() => ModelCatalog.resetActiveForTest());

  testWidgets(
    'Missing model launches full-screen v4 onboarding without header, dead controls, recommendation badges, or sample rates',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(
          ready: false,
          error: '未找到内置模型文件（.qtts）',
        ),
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      // Full-screen onboarding branch: zero VoiceHeader & zero dead PlayerControls.
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      expect(find.byType(VoiceHeader), findsNothing);
      expect(find.byType(PlayerControls), findsNothing);
      expect(find.byKey(const Key('play_pause_btn')), findsNothing);
      expect(find.byKey(const Key('next_voice_btn')), findsNothing);
      expect(find.byKey(const Key('model_chip_label')), findsOneWidget);
      expect(find.text('SM8750 · v79'), findsOneWidget);

      // v4 functionalist list (Plan A): leading modality glyph + zero-redundancy
      // subtitle (only incremental capabilities or coming_soon).
      expect(find.text('VoxCPM2 2.0B'), findsOneWidget);
      expect(find.text('1.51 GB'), findsOneWidget);
      expect(find.text('30 种语言 · 音色克隆'), findsOneWidget);
      expect(find.text('Ming 3.0 TTS 0.5B'), findsOneWidget);
      expect(find.text('7 种语言'), findsOneWidget);
      expect(find.textContaining('文字转语音'), findsNothing);
      expect(find.text('ACE Music V1 Flash'), findsOneWidget);
      expect(find.text('音乐生成'), findsOneWidget);
      expect(find.text('即将支持'), findsNothing);
      expect(
        find.descendant(
          of: find.byKey(const Key('model_row_voxcpm2')),
          matching: find.byKey(const Key('model_modality_icon_tts')),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('model_row_ming_dense')),
          matching: find.byKey(const Key('model_modality_icon_tts')),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('model_row_music_gen')),
          matching: find.byKey(const Key('model_modality_icon_music')),
        ),
        findsOneWidget,
      );

      // Strictly NO "推荐" badge or sample rate noise.
      expect(find.textContaining('推荐'), findsNothing);
      expect(find.textContaining('kHz'), findsNothing);

      // Available music row is selectable.
      await tester.tap(find.byKey(const Key('model_row_music_gen')));
      await tester.pumpAndSettle();
      expect(find.text('ACE Music V1 Flash'), findsOneWidget);
    },
  );

  testWidgets(
    '3-way mutually exclusive source selector updates hint and bottom CTA',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )..remoteCatalogJson = jsonEncode({
          'schemaVersion': 1,
          'updatedAt': '2026-12-22',
          'models': [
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
                  'sha256': '',
                  'minAppVersionCode': 1,
                  'cnPath': '',
                  'intlUrl': '',
                },
              },
            },
          ],
        });

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      // Default zh locale picks CN Mirror.
      expect(find.text('魔搭中国版 modelscope.cn'), findsOneWidget);
      expect(find.text('从国内站下载'), findsOneWidget);

      // Switch to International.
      await tester.tap(find.byKey(const Key('model_source_intl')));
      await tester.pumpAndSettle();
      expect(find.text('Hugging Face · huggingface.co'), findsOneWidget);
      expect(find.text('从国际站下载'), findsOneWidget);

      // Unpublished .bbpack target shows honest notice and disables CTA (no dead browser link).
      expect(find.byKey(const Key('model_source_unpublished_notice')), findsOneWidget);
      final ctaInkWell = tester.widget<InkWell>(
        find.descendant(
          of: find.byKey(const Key('model_primary_cta')),
          matching: find.byType(InkWell),
        ),
      );
      expect(ctaInkWell.onTap, isNull);
      expect(bridge.openedExternalUrls, isEmpty);

      // Switch to Local File (primary single-file SAF + secondary folder import).
      await tester.tap(find.byKey(const Key('model_source_local')));
      await tester.pumpAndSettle();
      expect(
        find.text('直接选择手机中的 .bbpack / .qtts 文件（支持 Download 目录），或从文件夹导入'),
        findsOneWidget,
      );
      expect(find.text('选择模型文件 (.bbpack / .qtts)'), findsOneWidget);
      expect(
        find.byKey(const Key('model_import_folder_secondary_btn')),
        findsOneWidget,
      );
    },
  );

  testWidgets(
    'Local file import handles cancel, empty error, and success transition to ready reader; secondary button invokes folder import',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_source_local')));
      await tester.pumpAndSettle();

      // Secondary button still routes to folder import.
      bridge.importModelFolderResult = const ModelImportResult(
        ok: false,
        code: 'CANCELLED',
      );
      await tester.tap(
        find.byKey(const Key('model_import_folder_secondary_btn')),
      );
      await tester.pumpAndSettle();
      expect(bridge.importModelFolderCalls, 1);

      // 1. Cancel returns quietly without error snack.
      bridge.importModelFileResult = const ModelImportResult(
        ok: false,
        code: 'CANCELLED',
      );
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();
      expect(bridge.importModelFileCalls, 1);
      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);

      // 2. Empty error shows concise snackbar.
      bridge.importModelFileResult = const ModelImportResult(
        ok: false,
        code: 'NO_QTTS_FOUND',
      );
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();
      expect(find.text('文件夹中未找到可用的 .bbpack 或 .qtts 模型'), findsOneWidget);

      // 3. Success imports & transitions cleanly into ready reader.
      bridge.importModelFileResult = const ModelImportResult(
        ok: true,
        importedFiles: ['voxcpm2.qtts'],
        initialized: true,
      );
      bridge.engineStatus = const EngineStatus(
        ready: true,
        modelName: 'voxcpm2.qtts',
        htpActive: true,
      );
      bridge.voices = FakeVoicePlatformBridge.sampleSpeakers();
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.byType(VoiceHeader), findsOneWidget);
      expect(find.byType(PlayerControls), findsOneWidget);
    },
  );

  testWidgets(
    'Recheck link transitions cleanly from onboarding to ready reader when pack is detected',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('en', 'US')];
      tester.platformDispatcher.localeTestValue = const Locale('en', 'US');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();
      expect(find.text('Select Model'), findsOneWidget);
      expect(find.textContaining('Recommended'), findsNothing);
      expect(find.textContaining('kHz'), findsNothing);

      bridge.engineStatus = const EngineStatus(
        ready: true,
        modelName: 'voxcpm2.qtts',
        htpActive: true,
      );
      bridge.voices = FakeVoicePlatformBridge.sampleSpeakers();
      await tester.tap(find.byKey(const Key('model_recheck_link')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
      expect(find.byType(VoiceHeader), findsOneWidget);
    },
  );

  testWidgets(
    'In-app .qtts download calls bridge downloader and handles remote catalog refresh',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )
        ..remoteCatalogJson = '''
{
  "schemaVersion": 1,
  "updatedAt": "2026-12-21",
  "models": [
    {
      "id": "voxcpm2",
      "name": "VoxCPM2 2.0B",
      "sizeBytes": 1681376732,
      "capabilities": ["tts", "voice_clone"],
      "status": "available",
      "targets": {
        "v79": {
          "version": "model-v2",
          "fileName": "voxcpm2-v79.qtts",
          "sizeBytes": 1681376732,
          "sha256": "$validSha",
          "cnPath": "releases/v2/voxcpm2-v79.qtts",
          "intlUrl": "https://github.com/keanji-x/bellbird/releases/download/v2/voxcpm2-v79.qtts"
        }
      }
    }
  ]
}
'''
        ..downloadModelResult = const ModelTransferResult(
          ok: true,
          code: 'OK',
          fileName: 'voxcpm2-v79.qtts',
          initialized: true,
        );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      expect(bridge.fetchedCatalogSources, contains('cn'));
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();

      expect(bridge.downloadModelCalls, 1);
      expect(
        bridge.lastDownloadUrl,
        'https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/releases/v2/voxcpm2-v79.qtts',
      );
      expect(bridge.lastDownloadFileName, 'voxcpm2-v79.qtts');
      expect(bridge.lastDownloadSha256, validSha);
    },
  );

  testWidgets(
    'Manage mode opens from ReadingSettingsSheet and displays installed local models',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'private_files',
          htpActive: true,
        ),
      )..installedLocalModels = const [
          InstalledLocalModel(fileName: 'voxcpm2.qtts', sizeBytes: 1681376732),
        ];

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.byKey(const Key('settings_models_row')));
      await tester.tap(find.byKey(const Key('settings_models_row')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
      expect(find.byKey(const Key('model_selection_back_btn')), findsOneWidget);
      expect(find.text('已安装'), findsOneWidget);
      expect(find.text('可获取'), findsOneWidget);
      expect(find.text('voxcpm2.qtts'), findsOneWidget);
      expect(find.text('当前使用'), findsOneWidget);
      expect(find.byKey(const Key('model_row_voxcpm2')), findsNothing);
      expect(find.byKey(const Key('model_manage_import_btn')), findsOneWidget);

      // Tapping an uninstalled/catalog row reveals the 3-way source selector.
      await tester.tap(find.byKey(const Key('model_row_ming_dense')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_source_cn')), findsOneWidget);
      expect(find.byKey(const Key('model_source_intl')), findsOneWidget);
      expect(find.byKey(const Key('model_source_local')), findsOneWidget);
      expect(find.byKey(const Key('model_primary_cta')), findsOneWidget);

      await tester.tap(find.byKey(const Key('model_selection_back_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_selection_page')), findsNothing);
    },
  );

  testWidgets(
    'Source switch ignores stale out-of-order fetchModelCatalog response',
    (tester) async {
      final cnCompleter = Completer<String?>();
      final intlCompleter = Completer<String?>();
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )..onFetchModelCatalog = (source) =>
            source == 'cn' ? cnCompleter.future : intlCompleter.future;

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      await tester.tap(find.byKey(const Key('model_source_intl')));
      await tester.pump();

      // Newer INTL response completes first.
      intlCompleter.complete('''
{"schemaVersion":1,"updatedAt":"2026-12-22","models":[{"id":"intl_fresh","name":"INTL Fresh Model","sizeBytes":1073741824,"capabilities":["tts"],"status":"available","targets":{}}]}
''');
      await tester.pumpAndSettle();
      expect(find.text('INTL Fresh Model'), findsOneWidget);

      // Stale CN response completes later and MUST be ignored.
      cnCompleter.complete('''
{"schemaVersion":1,"updatedAt":"2026-12-20","models":[{"id":"cn_stale","name":"CN Stale Model","sizeBytes":1073741824,"capabilities":["tts"],"status":"available","targets":{}}]}
''');
      await tester.pumpAndSettle();
      expect(find.text('INTL Fresh Model'), findsOneWidget);
      expect(find.text('CN Stale Model'), findsNothing);
    },
  );

  testWidgets(
    'Download busy state stays active until downloadModel future settles',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final downloadCompleter = Completer<ModelTransferResult>();
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v2","fileName":"voxcpm2.qtts","sizeBytes":1681376732,"sha256":"$validSha","cnPath":"v2/voxcpm2.qtts","intlUrl":""}}}]}
'''
        ..onDownloadModel = () => downloadCompleter.future;

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pump();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);

      // Tapping cancel keeps busy state until downloadModel() settles.
      await tester.tap(find.byKey(const Key('model_cancel_download_btn')));
      await tester.pump();
      expect(bridge.cancelModelDownloadCalls, 1);
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);
      expect(find.byKey(const Key('model_primary_cta')), findsNothing);

      // Premature terminal EventChannel event must NOT clear busy state
      // (it only transitions the footer into terminal state and hides cancel).
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'cancelled',
          fileName: 'voxcpm2.qtts',
          downloadedBytes: 100,
          totalBytes: 1000,
          progress: 0.1,
        ),
      );
      await tester.pump();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);
      expect(find.byKey(const Key('model_cancel_download_btn')), findsNothing);
      expect(find.byKey(const Key('model_primary_cta')), findsNothing);

      // Settling future finally clears busy state.
      downloadCompleter.complete(
        const ModelTransferResult(
          ok: false,
          code: 'CANCELLED',
          fileName: 'voxcpm2.qtts',
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsNothing);
      expect(find.byKey(const Key('model_primary_cta')), findsOneWidget);
    },
  );

  testWidgets(
    'Manage mode tapping installed model calls selectLocalModel and shows restart notice',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model_a.qtts',
          modelSourceKey: 'private_files',
          htpActive: true,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(fileName: 'model_a.qtts', sizeBytes: 1681376732),
          InstalledLocalModel(fileName: 'model_b.qtts', sizeBytes: 1200000000),
        ]
        ..selectLocalModelResult = const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'model_b.qtts',
          initialized: true,
          requiresRestart: true,
        );

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
              ),
              engineStatus: const EngineStatus(
                ready: true,
                modelName: 'model_a.qtts',
                modelSourceKey: 'private_files',
                htpActive: true,
              ),
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('installed_model_row_model_b.qtts')));
      await tester.pumpAndSettle();

      expect(bridge.selectedLocalModels, ['model_b.qtts']);
      expect(find.text('已设为默认模型，重启应用后生效'), findsOneWidget);
    },
  );

  testWidgets(
    'Saved model with initialized=false shows distinct feedback and does not call onModelReady',
    (tester) async {
      var readyCalls = 0;
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )..importModelFileResult = const ModelImportResult(
          ok: true,
          importedFiles: ['saved.qtts'],
          initialized: false,
        );

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
                onModelReady: () async {
                  readyCalls++;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_source_local')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();

      expect(readyCalls, 0);
      expect(find.text('模型文件已保存，请重启或检查芯片匹配'), findsOneWidget);
    },
  );

  testWidgets(
    'switching source resets to bundled fallback when new source fetch fails',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(ready: false),
      )..onFetchModelCatalog = (source) async {
          if (source == 'cn') {
            return '{"schemaVersion":1,"updatedAt":"2026-12-20","models":[{"id":"cn_only","name":"CN Only Model","sizeBytes":1024,"capabilities":["tts"],"status":"available","targets":{}}]}';
          }
          return null;
        };

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('CN Only Model'), findsOneWidget);

      await tester.tap(find.byKey(const Key('model_source_intl')));
      await tester.pumpAndSettle();
      // Failed intl fetch must NOT retain CN-only catalog.
      expect(find.text('CN Only Model'), findsNothing);
      expect(find.text('VoxCPM2 2.0B'), findsOneWidget);
    },
  );

  testWidgets(
    'Manage mode distinguishes companion/APK active model from same-named local file',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'companion:io.bellbird.pack.v79:1:100',
          htpActive: true,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(fileName: 'voxcpm2.qtts', sizeBytes: 1681376732),
        ]
        ..selectLocalModelResult = const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'voxcpm2.qtts',
          initialized: false,
          requiresRestart: true,
        );

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
              ),
              engineStatus: const EngineStatus(
                ready: true,
                modelName: 'voxcpm2.qtts',
                modelSourceKey: 'companion:io.bellbird.pack.v79:1:100',
                htpActive: true,
              ),
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Both the active companion row and the local file row appear; only ONE is "当前使用".
      expect(find.byKey(const Key('installed_active_pack_row')), findsOneWidget);
      expect(find.byKey(const Key('installed_model_row_voxcpm2.qtts')), findsOneWidget);
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_active_pack_row')),
          matching: find.text('当前使用'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_voxcpm2.qtts')),
          matching: find.text('已安装'),
        ),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const Key('installed_model_row_voxcpm2.qtts')));
      await tester.pumpAndSettle();
      expect(bridge.selectedLocalModels, ['voxcpm2.qtts']);
      expect(find.text('当前使用'), findsOneWidget);
      expect(find.text('重启生效'), findsOneWidget);
    },
  );

  testWidgets(
    'minAppVersionCode > appVersionCode blocks download and shows update notice',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"model-v5","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":500,"cnPath":"v5/bellbird-voxcpm2-v79.bbpack","intlUrl":""}}}]}
''';

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                  appVersionCode: 400,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_update_required_notice')), findsOneWidget);
      expect(find.text('需更新 Bellbird 主程序后使用'), findsOneWidget);
      final btn = tester.widget<InkWell>(
        find.descendant(
          of: find.byKey(const Key('model_primary_cta')),
          matching: find.byType(InkWell),
        ),
      );
      expect(btn.onTap, isNull);
      expect(bridge.downloadModelCalls, 0);
    },
  );

  testWidgets(
    '.bbpack download maps friendly error codes for storage, signature, version, and arch',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"model-v4","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":10,"cnPath":"v4/bellbird-voxcpm2-v79.bbpack","intlUrl":""}}}]}
''';

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                  appVersionCode: 400,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      const cases = [
        ('INSUFFICIENT_STORAGE', '存储空间不足，请清理空间后重试'),
        ('UNTRUSTED_SIGNATURE', '模型包签名校验未通过'),
        ('APP_UPDATE_REQUIRED', '需更新 Bellbird 主程序后使用'),
        ('ARCH_INCOMPATIBLE', '该模型与本机芯片架构不匹配'),
      ];
      for (final (code, expectedMsg) in cases) {
        bridge.downloadModelResult = ModelTransferResult(ok: false, code: code);
        await tester.tap(find.byKey(const Key('model_primary_cta')));
        await tester.pumpAndSettle();
        expect(find.text(expectedMsg), findsOneWidget);
        ScaffoldMessenger.of(tester.element(find.byKey(const Key('model_primary_cta'))))
            .clearSnackBars();
        await tester.pumpAndSettle();
      }
      expect(bridge.lastDownloadFileName, 'bellbird-voxcpm2-v79.bbpack');
      expect(bridge.lastDownloadExpectedBytes, 1681376732);
    },
  );

  testWidgets(
    'Manage mode lists multiple .bbpack archives, detects active bbpack, switches, and deletes with confirmation',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:vox_v79_a:sig_aaa',
          htpActive: true,
        ),
      )..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'vox_v79_a',
            sizeBytes: 1681376732,
            sourceKey: 'bbpack:vox_v79_a:sig_aaa',
            packId: 'vox_v79_a',
            modelId: 'voxcpm2',
            modelFile: 'model.qtts',
            version: 'model-v4',
            targetArch: 'v79',
            hasAccel: true,
            minAppVersionCode: 10,
            compatible: true,
            format: 'bbpack',
          ),
          InstalledLocalModel(
            fileName: 'vox_v79_b',
            sizeBytes: 1500000000,
            sourceKey: 'bbpack:vox_v79_b:sig_bbb',
            packId: 'vox_v79_b',
            modelId: 'voxcpm2',
            modelFile: 'model.qtts',
            version: 'model-v5',
            targetArch: 'v79',
            hasAccel: true,
            minAppVersionCode: 10,
            compatible: true,
            format: 'bbpack',
          ),
          InstalledLocalModel(
            fileName: 'vox_future',
            sizeBytes: 1700000000,
            sourceKey: 'bbpack:vox_future:sig_ccc',
            packId: 'vox_future',
            modelId: 'voxcpm2',
            modelFile: 'model.qtts',
            version: 'model-v9',
            targetArch: 'v79',
            hasAccel: true,
            minAppVersionCode: 999,
            compatible: false,
            incompatibleReason: 'APP_UPDATE_REQUIRED',
            format: 'bbpack',
          ),
        ];

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Active bbpack matches via bbpack:<packId>: prefix; no duplicate external row.
      expect(find.byKey(const Key('installed_active_pack_row')), findsNothing);
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_vox_v79_a')),
          matching: find.text('当前使用'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_vox_future')),
          matching: find.text('需更新主程序'),
        ),
        findsOneWidget,
      );

      // Incompatible pack cannot be selected.
      await tester.tap(
        find.byKey(const Key('installed_model_row_vox_future')),
        warnIfMissed: false,
      );
      await tester.pumpAndSettle();
      expect(bridge.selectedLocalModels, isEmpty);

      // Compatible inactive pack can be switched.
      await tester.tap(find.byKey(const Key('installed_model_row_vox_v79_b')));
      await tester.pumpAndSettle();
      expect(bridge.selectedLocalModels, ['vox_v79_b']);

      // Deleting a pack requires confirmation dialog and refreshes installed list.
      await tester.tap(find.byKey(const Key('delete_model_btn_vox_future')));
      await tester.pumpAndSettle();
      expect(find.text('删除模型？'), findsOneWidget);
      await tester.tap(find.byKey(const Key('confirm_delete_model_btn')));
      await tester.pumpAndSettle();

      expect(bridge.deletedLocalModels, ['vox_future']);
      expect(find.byKey(const Key('installed_model_row_vox_future')), findsNothing);
      expect(find.text('已删除模型'), findsOneWidget);
    },
  );

  testWidgets(
    'appVersionCode == 0 blocks download fail-closed and recheck recovers',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
        deviceModelGuideInfo: const DeviceModelGuideInfo(
          displaySocCode: 'SM8750',
          hexagonArch: 'v79',
          supportTier: 'verified',
          appVersionCode: 400,
        ),
      )..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"model-v4","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v4/bellbird-voxcpm2-v79.bbpack","intlUrl":""}}}]}
''';

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                  appVersionCode: 0,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_version_unknown_notice')), findsOneWidget);
      final blockedBtn = tester.widget<InkWell>(
        find.descendant(
          of: find.byKey(const Key('model_primary_cta')),
          matching: find.byType(InkWell),
        ),
      );
      expect(blockedBtn.onTap, isNull);
      expect(bridge.downloadModelCalls, 0);

      // Recheck refreshes guide -> appVersionCode: 400 -> unblocks download.
      await tester.tap(find.byKey(const Key('model_version_recheck_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_version_unknown_notice')), findsNothing);
      final unblockedBtn = tester.widget<InkWell>(
        find.descendant(
          of: find.byKey(const Key('model_primary_cta')),
          matching: find.byType(InkWell),
        ),
      );
      expect(unblockedBtn.onTap, isNotNull);
    },
  );

  testWidgets(
    'Upgraded .bbpack with same packId but different sourceKey does not inherit old active state or benchmark',
    (tester) async {
      const oldBench = ModelBenchmarkRecord(
        modelKey: 'bbpack:vox_v79:hash_v1:model.qtts',
        modelName: 'model.qtts',
        modelSourceKey: 'bbpack:vox_v79:hash_v1',
        rtf: 0.550,
        firstPcmMs: 280,
        htpActive: true,
        chipCode: 'SM8750',
        hexagonArch: 'v79',
        testedAtMs: 1700000000010,
      );
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:vox_v79:hash_v1',
          htpActive: true,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'vox_v79',
            sizeBytes: 1681376732,
            sourceKey: 'bbpack:vox_v79:hash_v2',
            packId: 'vox_v79',
            modelId: 'voxcpm2',
            modelFile: 'model.qtts',
            version: 'model-v5',
            targetArch: 'v79',
            hasAccel: true,
            minAppVersionCode: 10,
            compatible: true,
            format: 'bbpack',
          ),
        ]
        ..modelBenchmarks = {oldBench.modelKey: oldBench};

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
              onOpenBenchmark: ({
                required modelName,
                required modelSourceKey,
                required engineStatus,
                required guide,
                initialRecord,
                initialTargetLocalFileStamp,
                onModelChanged,
              }) async {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Old v1 active engine appears separately; new v2 row must NOT be marked active or show v1 RTF.
      expect(find.byKey(const Key('installed_active_pack_row')), findsOneWidget);
      final v2Row = find.byKey(const Key('installed_model_row_vox_v79'));
      expect(
        find.descendant(of: v2Row, matching: find.text('当前使用')),
        findsNothing,
      );
      expect(
        find.descendant(of: v2Row, matching: find.textContaining('0.550')),
        findsNothing,
      );
      expect(
        find.descendant(of: v2Row, matching: find.text('跑分 ›')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: v2Row, matching: find.textContaining('未跑分')),
        findsNothing,
      );
    },
  );

  testWidgets(
    'Deleting local model clears benchmark cache so re-imported same-name file shows 未跑分',
    (tester) async {
      const bench = ModelBenchmarkRecord(
        modelKey: 'private_files:custom.qtts',
        modelName: 'custom.qtts',
        modelSourceKey: 'private_files',
        rtf: 0.610,
        firstPcmMs: 300,
        htpActive: false,
        chipCode: 'SM8750',
        hexagonArch: 'v79',
        testedAtMs: 1700000000010,
      );
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'other.qtts',
          modelSourceKey: 'private_files',
          htpActive: false,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(fileName: 'other.qtts', sizeBytes: 1000000000),
          InstalledLocalModel(fileName: 'custom.qtts', sizeBytes: 1200000000),
        ]
        ..modelBenchmarks = {bench.modelKey: bench};

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
              onOpenBenchmark: ({
                required modelName,
                required modelSourceKey,
                required engineStatus,
                required guide,
                initialRecord,
                initialTargetLocalFileStamp,
                onModelChanged,
              }) async {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_custom.qtts')),
          matching: find.textContaining('0.610'),
        ),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const Key('delete_model_btn_custom.qtts')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('confirm_delete_model_btn')));
      await tester.pumpAndSettle();

      expect(bridge.modelBenchmarks.containsKey('private_files:custom.qtts'), isFalse);

      // Re-import same-named file and open manage page fresh -> must show 未跑分.
      bridge.installedLocalModels = const [
        InstalledLocalModel(fileName: 'other.qtts', sizeBytes: 1000000000),
        InstalledLocalModel(fileName: 'custom.qtts', sizeBytes: 1200000000),
      ];
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              key: const ValueKey('reopened_manage'),
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
              onOpenBenchmark: ({
                required modelName,
                required modelSourceKey,
                required engineStatus,
                required guide,
                initialRecord,
                initialTargetLocalFileStamp,
                onModelChanged,
              }) async {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_custom.qtts')),
          matching: find.text('跑分 ›'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_custom.qtts')),
          matching: find.textContaining('未跑分'),
        ),
        findsNothing,
      );
    },
  );

  testWidgets(
    'Onboarding shows cardless unsupported guidance for v69, MT6991, and Kirin with zero download CTA and clipboard fallback',
    (tester) async {
      String? copiedClipboard;
      tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        SystemChannels.platform,
        (call) async {
          if (call.method == 'Clipboard.setData') {
            copiedClipboard = (call.arguments as Map)['text'] as String?;
          }
          return null;
        },
      );
      addTearDown(
        () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          null,
        ),
      );

      final cases = [
        (
          guide: const DeviceModelGuideInfo(
            socModel: 'SM8475',
            hardware: 'qcom',
            board: 'taro',
            displaySocCode: 'SM8475',
            chipNameZh: '骁龙 8+ Gen 1',
            chipNameEn: 'Snapdragon 8+ Gen 1',
            vendor: 'qualcomm',
            targetTag: 'qnn:v69',
            hexagonArch: 'v69',
            supportTier: 'verified',
            chipSupportState: ChipSupportState.unsupported,
            unsupportedReason: 'v69_no_w4a16',
          ),
          expectedSnippet: '缺少原生 W4A16 NPU 指令',
        ),
        (
          guide: const DeviceModelGuideInfo(
            socModel: 'MT6991',
            hardware: 'mt6991',
            board: 'mt6991',
            displaySocCode: 'MT6991',
            chipNameZh: '天玑 9400+',
            chipNameEn: 'Dimensity 9400+',
            vendor: 'mediatek',
            targetTag: 'vulkan:compute',
            hexagonArch: '',
            supportTier: 'detect_only',
            chipSupportState: ChipSupportState.unsupported,
            unsupportedReason: 'mediatek_npu_closed',
          ),
          expectedSnippet: 'Vulkan GPU',
        ),
        (
          guide: const DeviceModelGuideInfo(
            socModel: 'Kirin 9010',
            hardware: 'kirin9010',
            board: 'kirin9010',
            displaySocCode: 'Kirin 9010',
            vendor: 'hisilicon',
            targetTag: 'unknown',
            hexagonArch: '',
            supportTier: 'unsupported',
            chipSupportState: ChipSupportState.unsupported,
            unsupportedReason: 'non_qualcomm_npu',
          ),
          expectedSnippet: '仅支持具备原生 W4A16 加速的高通骁龙 NPU',
        ),
      ];

      for (final c in cases) {
        copiedClipboard = null;
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: const EngineStatus(ready: false),
          deviceModelGuideInfo: c.guide,
        )..openExternalUrlResult = false;

        await tester.pumpWidget(
          MaterialApp(
            key: ValueKey('unsupported_${c.guide.displaySocCode}'),
            home: AppLanguageScope(
              controller: AppLanguageController(AppLanguage.zh),
              child: Scaffold(
                body: ModelSelectionPage(
                  bridge: bridge,
                  palette: MorandiPalette.slateMist,
                  guide: c.guide,
                  engineStatus: const EngineStatus(ready: false),
                  onboarding: true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('chip_guidance_unsupported')), findsOneWidget);
        expect(find.byKey(const Key('model_primary_cta')), findsNothing);
        expect(find.byKey(const Key('model_source_cn')), findsNothing);
        expect(find.text('暂不支持此芯片'), findsOneWidget);
        expect(find.textContaining(c.expectedSnippet), findsOneWidget);
        expect(find.textContaining('8 Elite Gen 6 (v85)'), findsOneWidget);
        expect(find.textContaining('8 Elite Gen 5 (v81)'), findsOneWidget);

        // Browser open failure falls back to copying link + snackbar.
        await tester.tap(find.byKey(const Key('chip_primary_btn')));
        await tester.pumpAndSettle();
        expect(
          bridge.openedExternalUrls.last,
          'https://keanji-x.github.io/bellbird/download.html?lang=zh',
        );
        expect(
          copiedClipboard,
          'https://keanji-x.github.io/bellbird/download.html?lang=zh',
        );
        expect(find.text('未能打开系统浏览器，已复制链接'), findsOneWidget);
        ScaffoldMessenger.of(
          tester.element(find.byKey(const Key('chip_primary_btn'))),
        ).clearSnackBars();
        await tester.pumpAndSettle();

        // Secondary CTA opens device report issue template.
        await tester.tap(find.byKey(const Key('chip_secondary_btn')));
        await tester.pumpAndSettle();
        expect(
          bridge.openedExternalUrls.last,
          DeviceModelGuideInfo.deviceReportIssueUrl,
        );
      }
    },
  );

  testWidgets(
    'Onboarding shows needs_adaptation guidance for detect_only SM8635 and unknown SM9999 with zero PII copy',
    (tester) async {
      String? copiedClipboard;
      tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        SystemChannels.platform,
        (call) async {
          if (call.method == 'Clipboard.setData') {
            copiedClipboard = (call.arguments as Map)['text'] as String?;
          }
          return null;
        },
      );
      addTearDown(
        () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          null,
        ),
      );

      final cases = [
        (
          guide: const DeviceModelGuideInfo(
            socModel: 'SM8635',
            hardware: 'qcom',
            board: 'pineapple',
            displaySocCode: 'SM8635',
            chipNameZh: '骁龙 8s Gen 3',
            chipNameEn: 'Snapdragon 8s Gen 3',
            vendor: 'qualcomm',
            targetTag: 'qnn:v73',
            hexagonArch: 'v73',
            supportTier: 'detect_only',
            chipSupportState: ChipSupportState.needsAdaptation,
          ),
          expectedTitle: '芯片待适配验证',
        ),
        (
          guide: const DeviceModelGuideInfo(
            socModel: 'SM9999',
            hardware: 'qcom',
            board: 'canoe',
            displaySocCode: 'SM9999',
            vendor: '',
            targetTag: 'unknown',
            hexagonArch: '',
            supportTier: 'unknown',
            chipSupportState: ChipSupportState.needsAdaptation,
          ),
          expectedTitle: '暂未识别本机芯片',
        ),
      ];

      for (final c in cases) {
        copiedClipboard = null;
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: const EngineStatus(ready: false),
          deviceModelGuideInfo: c.guide,
        );

        await tester.pumpWidget(
          MaterialApp(
            key: ValueKey('needs_adaptation_${c.guide.displaySocCode}'),
            home: AppLanguageScope(
              controller: AppLanguageController(AppLanguage.zh),
              child: Scaffold(
                body: ModelSelectionPage(
                  bridge: bridge,
                  palette: MorandiPalette.slateMist,
                  guide: c.guide,
                  engineStatus: const EngineStatus(ready: false),
                  onboarding: true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('chip_guidance_needs_adaptation')),
          findsOneWidget,
        );
        expect(find.byKey(const Key('model_primary_cta')), findsNothing);
        expect(find.text(c.expectedTitle), findsOneWidget);
        expect(find.byKey(const Key('chip_sanitized_summary')), findsOneWidget);

        await tester.tap(find.byKey(const Key('chip_copy_hardware_btn')));
        await tester.pumpAndSettle();
        expect(find.text('已复制脱敏硬件信息'), findsOneWidget);
        expect(copiedClipboard, isNotNull);
        expect(copiedClipboard, contains('soc_model: ${c.guide.socModel}'));
        expect(copiedClipboard, contains('hardware: ${c.guide.hardware}'));
        expect(copiedClipboard, contains('board: ${c.guide.board}'));
        expect(copiedClipboard, contains('target_tag: ${c.guide.targetTag}'));
        expect(copiedClipboard, contains('support_tier: ${c.guide.supportTier}'));
        expect(copiedClipboard!.toLowerCase(), isNot(contains('imei')));
        expect(copiedClipboard!.toLowerCase(), isNot(contains('serialno')));
        expect(copiedClipboard!.toLowerCase(), isNot(contains('android_id')));
        ScaffoldMessenger.of(
          tester.element(find.byKey(const Key('chip_copy_hardware_btn'))),
        ).clearSnackBars();
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('chip_submit_report_btn')));
        await tester.pumpAndSettle();
        expect(
          bridge.openedExternalUrls.last,
          DeviceModelGuideInfo.deviceReportIssueUrl,
        );

        await tester.tap(find.byKey(const Key('chip_download_detect_btn')));
        await tester.pumpAndSettle();
        expect(
          bridge.openedExternalUrls.last,
          DeviceModelGuideInfo.detectApkReleaseUrl,
        );
      }
    },
  );

  testWidgets(
    'Supported SM8850 (v81) and SM8750 (v79) keep normal onboarding flow and didUpdateWidget transitions from fallback',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      );

      // Start from fallback (needs_adaptation with empty displaySocCode).
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: DeviceModelGuideInfo.fallback(),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('chip_guidance_needs_adaptation')), findsOneWidget);

      // Asynchronously update widget.guide to supported SM8850 (v81).
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  socModel: 'SM8850',
                  hardware: 'qcom',
                  displaySocCode: 'SM8850',
                  chipNameZh: '骁龙 8 至尊版 Gen 5',
                  chipNameEn: 'Snapdragon 8 Elite Gen 5',
                  vendor: 'qualcomm',
                  targetTag: 'qnn:v81',
                  hexagonArch: 'v81',
                  supportTier: 'compat',
                  chipSupportState: ChipSupportState.supported,
                  appVersionCode: 400,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('chip_guidance_needs_adaptation')), findsNothing);
      expect(find.text('SM8850 · v81'), findsOneWidget);
      expect(find.byKey(const Key('model_source_cn')), findsOneWidget);

      // Update to supported SM8950 (v85) with derived chipSupportState.
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  socModel: 'SM8950',
                  hardware: 'qcom',
                  displaySocCode: 'SM8950',
                  chipNameZh: '骁龙 8 至尊版 Gen 6',
                  chipNameEn: 'Snapdragon 8 Elite Gen 6',
                  vendor: 'qualcomm',
                  targetTag: 'qnn:v85',
                  hexagonArch: 'v85',
                  supportTier: 'compat',
                  appVersionCode: 400,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('chip_guidance_needs_adaptation')), findsNothing);
      expect(find.text('SM8950 · v85'), findsOneWidget);
      expect(find.byKey(const Key('model_source_cn')), findsOneWidget);

      // Update to supported SM8750 (v79).
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  socModel: 'SM8750',
                  hardware: 'qcom',
                  displaySocCode: 'SM8750',
                  chipNameZh: '骁龙 8 至尊版',
                  chipNameEn: 'Snapdragon 8 Elite',
                  vendor: 'qualcomm',
                  targetTag: 'qnn:v79',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                  chipSupportState: ChipSupportState.supported,
                  appVersionCode: 400,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('SM8750 · v79'), findsOneWidget);
      expect(find.byKey(const Key('model_source_cn')), findsOneWidget);
    },
  );

  testWidgets(
    'Manage mode preserves installed models on unsupported chip and disables online download CTA',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'dev_sideload.qtts',
          modelSourceKey: 'private_files',
          htpActive: false,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(fileName: 'dev_sideload.qtts', sizeBytes: 1200000000),
        ]
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v69":{"version":"v1","fileName":"bellbird-voxcpm2-v69.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v1/bellbird-voxcpm2-v69.bbpack","intlUrl":""}}}]}
''';

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                socModel: 'SM8475',
                hardware: 'qcom',
                board: 'taro',
                displaySocCode: 'SM8475',
                chipNameZh: '骁龙 8+ Gen 1',
                vendor: 'qualcomm',
                targetTag: 'qnn:v69',
                hexagonArch: 'v69',
                supportTier: 'verified',
                chipSupportState: ChipSupportState.unsupported,
                unsupportedReason: 'v69_no_w4a16',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Installed model list remains visible and accessible.
      expect(find.text('已安装'), findsOneWidget);
      expect(find.text('dev_sideload.qtts'), findsOneWidget);
      expect(find.byKey(const Key('chip_manage_notice')), findsOneWidget);
      expect(find.text('查看支持机型 ›'), findsOneWidget);

      // Opening acquire UI keeps online download disabled for unsupported chip.
      await tester.tap(find.byKey(const Key('model_row_voxcpm2')));
      await tester.pumpAndSettle();
      final onlineBtn = tester.widget<InkWell>(
        find.descendant(
          of: find.byKey(const Key('model_primary_cta')),
          matching: find.byType(InkWell),
        ),
      );
      expect(onlineBtn.onTap, isNull);

      // Local folder import remains enabled for developer sideloading.
      await tester.ensureVisible(find.byKey(const Key('model_source_local')));
      await tester.tap(find.byKey(const Key('model_source_local')));
      await tester.pumpAndSettle();
      final localBtn = tester.widget<InkWell>(
        find.descendant(
          of: find.byKey(const Key('model_primary_cta')),
          matching: find.byType(InkWell),
        ),
      );
      expect(localBtn.onTap, isNotNull);
    },
  );

  test(
    'sanitizedHardwareSummary redacts identifier-like, MAC, and malformed ROM strings',
    () {
      const dirty = DeviceModelGuideInfo(
        socModel: 'SN123456789012345',
        hardware: 'aa:bb:cc:dd:ee:ff',
        board: 'board_000000000000000',
        targetTag: 'unknown',
        supportTier: 'unknown',
      );
      final summary = dirty.sanitizedHardwareSummary();
      expect(summary, contains('soc_model: redacted'));
      expect(summary, contains('hardware: redacted'));
      expect(summary, contains('board: redacted'));
      expect(summary, isNot(contains('123456789012345')));
      expect(summary, isNot(contains('aa:bb:cc:dd:ee:ff')));
      expect(summary, isNot(contains('000000000000000')));
    },
  );

  testWidgets(
    'Transitioning guide to unsupported cancels in-flight download and suppresses onModelReady',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final downloadCompleter = Completer<ModelTransferResult>();
      var readyCalls = 0;
      var cancelCalls = 0;
      final bridge = _CancelCountingBridge(
        onCancel: () => cancelCalls++,
        onDownload: () => downloadCompleter.future,
      )
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v4","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v4/bellbird-voxcpm2-v79.bbpack","intlUrl":""}}}]}
''';

      Widget buildApp(DeviceModelGuideInfo guide) => MaterialApp(
            home: AppLanguageScope(
              controller: AppLanguageController(AppLanguage.zh),
              child: Scaffold(
                body: ModelSelectionPage(
                  bridge: bridge,
                  palette: MorandiPalette.slateMist,
                  guide: guide,
                  engineStatus: const EngineStatus(ready: false),
                  onboarding: true,
                  onModelReady: () async => readyCalls++,
                ),
              ),
            ),
          );

      await tester.pumpWidget(
        buildApp(
          const DeviceModelGuideInfo(
            socModel: 'SM8750',
            hardware: 'qcom',
            displaySocCode: 'SM8750',
            vendor: 'qualcomm',
            targetTag: 'qnn:v79',
            hexagonArch: 'v79',
            supportTier: 'verified',
            chipSupportState: ChipSupportState.supported,
            appVersionCode: 400,
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pump();
      expect(find.byKey(const Key('model_download_progress')), findsOneWidget);

      // Parent flips guide to unsupported mid-download.
      await tester.pumpWidget(
        buildApp(
          const DeviceModelGuideInfo(
            socModel: 'MT6991',
            hardware: 'mt6991',
            displaySocCode: 'MT6991',
            vendor: 'mediatek',
            targetTag: 'vulkan:compute',
            supportTier: 'detect_only',
            chipSupportState: ChipSupportState.unsupported,
            unsupportedReason: 'mediatek_npu_closed',
            appVersionCode: 400,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(cancelCalls, 1);
      expect(find.byKey(const Key('chip_guidance_unsupported')), findsOneWidget);

      // Even if the native future resolves ok late, onModelReady MUST NOT fire.
      downloadCompleter.complete(
        const ModelTransferResult(ok: true, code: 'OK', initialized: true),
      );
      await tester.pumpAndSettle();
      expect(readyCalls, 0);
    },
  );

  test('ModelDownloadStage.fromWire and ModelDownloadProgress.fromMap parse telemetry safely', () {
    expect(ModelDownloadStage.fromWire('downloading'), ModelDownloadStage.downloading);
    expect(ModelDownloadStage.fromWire('verifying'), ModelDownloadStage.verifying);
    expect(ModelDownloadStage.fromWire('extracting'), ModelDownloadStage.extracting);
    expect(ModelDownloadStage.fromWire('initializing'), ModelDownloadStage.initializing);
    expect(ModelDownloadStage.fromWire('completed'), ModelDownloadStage.completed);
    expect(ModelDownloadStage.fromWire('cancelled'), ModelDownloadStage.cancelled);
    expect(ModelDownloadStage.fromWire('failed'), ModelDownloadStage.failed);
    expect(ModelDownloadStage.fromWire('unknown_value'), ModelDownloadStage.downloading);
    expect(ModelDownloadStage.fromWire(null), ModelDownloadStage.downloading);

    final parsed = ModelDownloadProgress.fromMap({
      'state': 'extracting',
      'fileName': 'bellbird-ming-v79.bbpack',
      'downloadedBytes': 1100000000,
      'totalBytes': 1720000000,
      'progress': 1.4,
      'bytesPerSecond': -50,
      'requestId': 7,
    });
    expect(parsed.stage, ModelDownloadStage.extracting);
    expect(parsed.downloadedBytes, 1100000000);
    expect(parsed.totalBytes, 1720000000);
    expect(parsed.progress, 1.0);
    expect(parsed.bytesPerSecond, 0);
    expect(parsed.requestId, 7);
  });

  testWidgets(
    '3-stage download footer displays downloading telemetry, verifying, extracting bytes, and hides cancel during initializing',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final downloadCompleter = Completer<ModelTransferResult>();
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"ming","name":"Ming 3.0","sizeBytes":1846835937,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v1","fileName":"bellbird-ming-v79.bbpack","sizeBytes":1846835937,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v1/bellbird-ming-v79.bbpack","intlUrl":""}}}]}
'''
        ..onDownloadModel = () => downloadCompleter.future;

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                  appVersionCode: 400,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pump();

      expect(find.byKey(const Key('model_download_stage_bar')), findsOneWidget);
      expect(find.text('下载'), findsOneWidget);
      expect(find.text('解压校验'), findsOneWidget);
      expect(find.text('装载引擎'), findsOneWidget);

      // 1a. Downloading with known bytes and speed telemetry.
      final totalGb = (1.72 * 1024 * 1024 * 1024).round();
      final dlGb = (1.17 * 1024 * 1024 * 1024).round();
      final speed = (18.4 * 1024 * 1024).round();
      bridge.downloadProgressController.add(
        ModelDownloadProgress(
          state: 'downloading',
          fileName: 'bellbird-ming-v79.bbpack',
          downloadedBytes: dlGb,
          totalBytes: totalGb,
          progress: 0.68,
          bytesPerSecond: speed,
        ),
      );
      await tester.pump();
      expect(find.text('正在下载模型包 (1/3)'), findsOneWidget);
      expect(find.text('68% · 1.17 / 1.72 GB · 18.4 MB/s'), findsOneWidget);
      var bar = tester.widget<LinearProgressIndicator>(
        find.byKey(const Key('model_download_progress')),
      );
      expect(bar.value, closeTo(0.68, 0.001));
      expect(find.byKey(const Key('model_cancel_download_btn')), findsOneWidget);

      // 1b. Downloading with unknown total and zero speed omits total/speed cleanly.
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'downloading',
          fileName: 'bellbird-ming-v79.bbpack',
          downloadedBytes: 5 * 1024 * 1024,
          totalBytes: -1,
          progress: 0.0,
          bytesPerSecond: 0,
        ),
      );
      await tester.pump();
      expect(find.text('5.0 MB'), findsOneWidget);

      // 2a. Verifying shows indeterminate progress bar and keeps cancel visible.
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'verifying',
          fileName: 'bellbird-ming-v79.bbpack',
          downloadedBytes: 0,
          totalBytes: 0,
          progress: 0.0,
        ),
      );
      await tester.pump();
      expect(find.text('正在校验完整性… (2/3)'), findsOneWidget);
      expect(find.byKey(const Key('model_download_telemetry')), findsNothing);
      bar = tester.widget<LinearProgressIndicator>(
        find.byKey(const Key('model_download_progress')),
      );
      expect(bar.value, isNull);
      expect(find.byKey(const Key('model_cancel_download_btn')), findsOneWidget);

      // 2b. Extracting shows determinate progress with extracted byte telemetry.
      final exGb = (1.10 * 1024 * 1024 * 1024).round();
      bridge.downloadProgressController.add(
        ModelDownloadProgress(
          state: 'extracting',
          fileName: 'bellbird-ming-v79.bbpack',
          downloadedBytes: exGb,
          totalBytes: totalGb,
          progress: 0.64,
        ),
      );
      await tester.pump();
      expect(find.text('正在解压并校验 (2/3)'), findsOneWidget);
      expect(find.text('64% · 1.10 / 1.72 GB'), findsOneWidget);
      bar = tester.widget<LinearProgressIndicator>(
        find.byKey(const Key('model_download_progress')),
      );
      expect(bar.value, closeTo(0.64, 0.001));
      expect(find.byKey(const Key('model_cancel_download_btn')), findsOneWidget);

      // 3. Initializing shows indeterminate bar and hides cancel button cleanly.
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'initializing',
          fileName: 'bellbird-ming-v79.bbpack',
          downloadedBytes: 0,
          totalBytes: 0,
          progress: 1.0,
        ),
      );
      await tester.pump();
      expect(find.text('正在装载引擎… (3/3)'), findsOneWidget);
      bar = tester.widget<LinearProgressIndicator>(
        find.byKey(const Key('model_download_progress')),
      );
      expect(bar.value, isNull);
      expect(find.byKey(const Key('model_cancel_download_btn')), findsNothing);

      // 3b. Failed init after initializing never shows "正在装载引擎…" or Cancel.
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'failed',
          fileName: 'bellbird-ming-v79.bbpack',
          downloadedBytes: 0,
          totalBytes: 0,
          progress: 1.0,
        ),
      );
      await tester.pump();
      expect(find.text('正在装载引擎… (3/3)'), findsNothing);
      expect(find.text('引擎装载失败'), findsOneWidget);
      expect(find.byKey(const Key('model_cancel_download_btn')), findsNothing);

      // 4. Completed shows all checked, "已完成", 100%, and hides Cancel.
      bridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'completed',
          fileName: 'bellbird-ming-v79.bbpack',
          downloadedBytes: 0,
          totalBytes: 0,
          progress: 1.0,
        ),
      );
      await tester.pump();
      expect(find.text('正在装载引擎… (3/3)'), findsNothing);
      expect(find.text('已完成'), findsOneWidget);
      expect(find.text('100%'), findsOneWidget);
      bar = tester.widget<LinearProgressIndicator>(
        find.byKey(const Key('model_download_progress')),
      );
      expect(bar.value, 1.0);
      expect(find.byKey(const Key('model_cancel_download_btn')), findsNothing);

      downloadCompleter.complete(
        const ModelTransferResult(ok: true, code: 'OK', initialized: true),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_stage_bar')), findsNothing);
    },
  );

  testWidgets(
    'Stale progress events from an older requestId or mismatched fileName are ignored after retry',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      var attempt = 0;
      final firstCompleter = Completer<ModelTransferResult>();
      final secondCompleter = Completer<ModelTransferResult>();
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
      )
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"ming","name":"Ming 3.0","sizeBytes":1846835937,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v1","fileName":"bellbird-ming-v79.bbpack","sizeBytes":1846835937,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v1/bellbird-ming-v79.bbpack","intlUrl":""}}}]}
'''
        ..onDownloadModel = () {
          attempt++;
          return attempt == 1 ? firstCompleter.future : secondCompleter.future;
        };

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: const DeviceModelGuideInfo(
                  displaySocCode: 'SM8750',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                  appVersionCode: 400,
                ),
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Attempt 1 starts with requestId=1, then fails.
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pump();
      final firstRequestId = bridge.lastDownloadRequestId!;
      firstCompleter.complete(
        const ModelTransferResult(ok: false, code: 'NETWORK_ERROR'),
      );
      await tester.pumpAndSettle();
      ScaffoldMessenger.of(
        tester.element(find.byKey(const Key('model_primary_cta'))),
      ).clearSnackBars();
      await tester.pumpAndSettle();

      // Retry starts attempt 2 with requestId=2.
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pump();
      final secondRequestId = bridge.lastDownloadRequestId!;
      expect(secondRequestId, greaterThan(firstRequestId));

      // Fresh event for attempt 2 updates UI.
      bridge.downloadProgressController.add(
        ModelDownloadProgress(
          state: 'downloading',
          fileName: 'bellbird-ming-v79.bbpack',
          downloadedBytes: 500 * 1024 * 1024,
          totalBytes: 1000 * 1024 * 1024,
          progress: 0.50,
          bytesPerSecond: 10 * 1024 * 1024,
          requestId: secondRequestId,
        ),
      );
      await tester.pump();
      expect(find.text('正在下载模型包 (1/3)'), findsOneWidget);
      expect(find.textContaining('50%'), findsOneWidget);

      // Stale event with attempt 1 requestId MUST be ignored.
      bridge.downloadProgressController.add(
        ModelDownloadProgress(
          state: 'initializing',
          fileName: 'bellbird-ming-v79.bbpack',
          downloadedBytes: 0,
          totalBytes: 0,
          progress: 1.0,
          requestId: firstRequestId,
        ),
      );
      await tester.pump();
      expect(find.text('正在装载引擎… (3/3)'), findsNothing);
      expect(find.text('正在下载模型包 (1/3)'), findsOneWidget);

      // Event for a different fileName MUST also be ignored.
      bridge.downloadProgressController.add(
        ModelDownloadProgress(
          state: 'verifying',
          fileName: 'other-model.bbpack',
          downloadedBytes: 0,
          totalBytes: 0,
          progress: 0.0,
          requestId: secondRequestId,
        ),
      );
      await tester.pump();
      expect(find.text('正在校验完整性… (2/3)'), findsNothing);
      expect(find.text('正在下载模型包 (1/3)'), findsOneWidget);

      secondCompleter.complete(
        const ModelTransferResult(ok: false, code: 'CANCELLED'),
      );
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    '3-stage download footer renders en/es/zh labels cleanly at 360px phone width with 1.4x text scale',
    (tester) async {
      addTearDown(() => tester.view.resetPhysicalSize());
      addTearDown(() => tester.view.resetDevicePixelRatio());
      tester.view.devicePixelRatio = 1.0;
      tester.view.physicalSize = const Size(360, 780);

      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      for (final (lang, stage1, stage2, stage3) in const [
        (AppLanguage.en, 'Download', 'Verify & Extract', 'Load Engine'),
        (AppLanguage.es, 'Descargar', 'Verificar y extraer', 'Cargar motor'),
        (AppLanguage.zh, '下载', '解压校验', '装载引擎'),
      ]) {
        final completer = Completer<ModelTransferResult>();
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: const EngineStatus(ready: false),
        )
          ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"vox","name":"VoxCPM2","sizeBytes":1000000,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v1","fileName":"vox.bbpack","sizeBytes":1000000,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v1/vox.bbpack","intlUrl":"https://github.com/keanji-x/bellbird/releases/download/v1/vox.bbpack"}}}]}
'''
          ..onDownloadModel = () => completer.future;

        await tester.pumpWidget(
          MaterialApp(
            home: MediaQuery(
              data: const MediaQueryData(
                size: Size(360, 780),
                textScaler: TextScaler.linear(1.4),
              ),
              child: AppLanguageScope(
                controller: AppLanguageController(lang),
                child: Scaffold(
                  body: ModelSelectionPage(
                    bridge: bridge,
                    palette: MorandiPalette.slateMist,
                    guide: const DeviceModelGuideInfo(
                      displaySocCode: 'SM8750',
                      hexagonArch: 'v79',
                      supportTier: 'verified',
                      appVersionCode: 400,
                    ),
                    engineStatus: const EngineStatus(ready: false),
                    onboarding: true,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('model_primary_cta')));
        await tester.pump();
        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'downloading',
            fileName: 'vox.bbpack',
            downloadedBytes: (1.17 * 1024 * 1024 * 1024).round(),
            totalBytes: (1.72 * 1024 * 1024 * 1024).round(),
            progress: 0.68,
            bytesPerSecond: (18.4 * 1024 * 1024).round(),
            requestId: bridge.lastDownloadRequestId,
          ),
        );
        await tester.pump();
        expect(find.text(stage1), findsOneWidget);
        expect(find.text(stage2), findsOneWidget);
        expect(find.text(stage3), findsOneWidget);
        expect(tester.takeException(), isNull);

        completer.complete(const ModelTransferResult(ok: false, code: 'CANCELLED'));
        await tester.pumpAndSettle();
      }
    },
  );

  testWidgets(
    'Cancelled and non-init failed progress events enter terminal footer state and hide cancel button',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      for (final (terminalState, expectedLabel, resultCode) in const [
        ('cancelled', '已取消下载', 'CANCELLED'),
        ('failed', '下载失败', 'NETWORK_ERROR'),
      ]) {
        final completer = Completer<ModelTransferResult>();
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: const EngineStatus(ready: false),
        )
          ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[{"id":"vox","name":"VoxCPM2","sizeBytes":1000000,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v1","fileName":"vox.bbpack","sizeBytes":1000000,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v1/vox.bbpack","intlUrl":""}}}]}
'''
          ..onDownloadModel = () => completer.future;

        await tester.pumpWidget(
          MaterialApp(
            home: AppLanguageScope(
              controller: AppLanguageController(AppLanguage.zh),
              child: Scaffold(
                body: ModelSelectionPage(
                  key: ValueKey(terminalState),
                  bridge: bridge,
                  palette: MorandiPalette.slateMist,
                  guide: const DeviceModelGuideInfo(
                    displaySocCode: 'SM8750',
                    hexagonArch: 'v79',
                    supportTier: 'verified',
                    appVersionCode: 400,
                  ),
                  engineStatus: const EngineStatus(ready: false),
                  onboarding: true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('model_primary_cta')));
        await tester.pump();
        final reqId = bridge.lastDownloadRequestId;

        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'extracting',
            fileName: 'vox.bbpack',
            downloadedBytes: 500000,
            totalBytes: 1000000,
            progress: 0.5,
            requestId: reqId,
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('model_cancel_download_btn')), findsOneWidget);

        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: terminalState,
            fileName: 'vox.bbpack',
            downloadedBytes: 500000,
            totalBytes: 1000000,
            progress: 0.5,
            requestId: reqId,
          ),
        );
        await tester.pump();
        expect(find.text(expectedLabel), findsOneWidget);
        expect(find.byKey(const Key('model_cancel_download_btn')), findsNothing);
        final bar = tester.widget<LinearProgressIndicator>(
          find.byKey(const Key('model_download_progress')),
        );
        expect(bar.value, closeTo(0.5, 0.001));

        completer.complete(ModelTransferResult(ok: false, code: resultCode));
        await tester.pumpAndSettle();
      }
    },
  );

  testWidgets(
    'Manage mode hides installed Ming 3.0 from Available, shows catalog name, and restores it after delete',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:bellbird-ming-v79:sig_ming',
          htpActive: true,
        ),
      )..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'bellbird-ming-v79',
            sizeBytes: 1844597714,
            sourceKey: 'bbpack:bellbird-ming-v79:sig_ming',
            packId: 'bellbird-ming-v79',
            modelId: 'ming_dense',
            modelFile: 'model.qtts',
            version: 'v1.0.0-beta.7',
            targetArch: 'v79',
            hasAccel: true,
            minAppVersionCode: 7,
            compatible: true,
            format: 'bbpack',
          ),
        ];

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('已安装'), findsOneWidget);
      expect(find.text('可获取'), findsOneWidget);

      // Clean catalog name shown instead of raw packId under Installed.
      final installedRow = find.byKey(
        const Key('installed_model_row_bellbird-ming-v79'),
      );
      expect(
        find.descendant(
          of: installedRow,
          matching: find.text('Ming 3.0 TTS 0.5B'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: installedRow,
          matching: find.byKey(const Key('model_modality_icon_tts')),
        ),
        findsOneWidget,
      );
      expect(find.text('bellbird-ming-v79'), findsNothing);
      expect(find.text('Ming 3.0 TTS 0.5B'), findsOneWidget);

      // Installed Ming is strictly excluded from Available; VoxCPM2 and coming-soon remain.
      expect(find.byKey(const Key('model_row_ming_dense')), findsNothing);
      expect(find.byKey(const Key('model_row_voxcpm2')), findsOneWidget);
      expect(find.text('VoxCPM2 2.0B'), findsOneWidget);
      expect(find.text('30 种语言 · 音色克隆'), findsOneWidget);
      expect(find.textContaining('文字转语音'), findsNothing);
      expect(
        find.descendant(
          of: find.byKey(const Key('model_row_voxcpm2')),
          matching: find.byKey(const Key('model_modality_icon_tts')),
        ),
        findsOneWidget,
      );
      expect(find.byKey(const Key('model_row_music_gen')), findsOneWidget);
      expect(find.text('ACE Music V1 Flash'), findsOneWidget);
      expect(find.text('音乐生成'), findsOneWidget);
      expect(
        find.descendant(
          of: find.byKey(const Key('model_row_music_gen')),
          matching: find.byKey(const Key('model_modality_icon_music')),
        ),
        findsOneWidget,
      );

      // Deleting the installed Ming pack immediately restores it in Available.
      await tester.tap(find.byKey(const Key('delete_model_btn_bellbird-ming-v79')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('confirm_delete_model_btn')));
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('installed_model_row_bellbird-ming-v79')),
        findsNothing,
      );
      expect(find.byKey(const Key('model_row_ming_dense')), findsOneWidget);
      expect(find.byKey(const Key('model_row_voxcpm2')), findsOneWidget);
    },
  );

  testWidgets(
    'Manage mode collapses acquire UI when all downloadable models are installed and hides Available header when catalog is empty',
    (tester) async {
      final bothInstalled = const [
        InstalledLocalModel(
          fileName: 'bellbird-voxcpm2-v79',
          sizeBytes: 1681376732,
          sourceKey: 'bbpack:bellbird-voxcpm2-v79:sig_vox',
          packId: 'bellbird-voxcpm2-v79',
          modelId: 'voxcpm2',
          modelFile: 'model.qtts',
          compatible: true,
          format: 'bbpack',
        ),
        InstalledLocalModel(
          fileName: 'bellbird-ming-v79',
          sizeBytes: 1844597714,
          sourceKey: 'bbpack:bellbird-ming-v79:sig_ming',
          packId: 'bellbird-ming-v79',
          modelId: 'ming_dense',
          modelFile: 'model.qtts',
          compatible: true,
          format: 'bbpack',
        ),
      ];

      // 1. With coming_soon entry in bundled catalog: downloadable models hidden,
      // coming_soon preview remains, acquire source/CTA collapsed to import button.
      final bridgeWithComingSoon = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:bellbird-ming-v79:sig_ming',
          htpActive: true,
        ),
      )..installedLocalModels = bothInstalled;

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              key: const ValueKey('all_installed_with_coming_soon'),
              bridge: bridgeWithComingSoon,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridgeWithComingSoon.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_row_voxcpm2')), findsNothing);
      expect(find.byKey(const Key('model_row_ming_dense')), findsNothing);
      expect(find.byKey(const Key('model_row_music_gen')), findsOneWidget);
      expect(find.byKey(const Key('model_source_cn')), findsNothing);
      expect(find.byKey(const Key('model_primary_cta')), findsNothing);
      expect(find.byKey(const Key('model_manage_import_btn')), findsOneWidget);

      // 2. When catalog has no coming_soon entries and all are installed, the
      // Available section header itself is completely hidden.
      final bridgeNoComingSoon = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:bellbird-ming-v79:sig_ming',
          htpActive: true,
        ),
      )
        ..installedLocalModels = bothInstalled
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[
  {"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts","voice_clone"],"status":"available","targets":{}},
  {"id":"ming_dense","name":"Ming 3.0 TTS 0.5B","sizeBytes":1844597714,"capabilities":["tts"],"status":"available","targets":{}}
]}
''';

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              key: const ValueKey('all_installed_empty_available'),
              bridge: bridgeNoComingSoon,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridgeNoComingSoon.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('已安装'), findsWidgets);
      expect(find.text('可获取'), findsNothing);
      expect(find.byKey(const Key('model_row_voxcpm2')), findsNothing);
      expect(find.byKey(const Key('model_row_ming_dense')), findsNothing);
      expect(find.byKey(const Key('model_manage_import_btn')), findsOneWidget);
    },
  );

  testWidgets(
    'Incompatible installed bbpack does NOT hide its catalog entry so user can re-download',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: false,
          htpActive: false,
        ),
      )..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'bellbird-ming-v79',
            sizeBytes: 1844597714,
            sourceKey: 'bbpack:bellbird-ming-v79:sig_old',
            packId: 'bellbird-ming-v79',
            modelId: 'ming_dense',
            modelFile: 'model.qtts',
            version: 'v1.0.0-beta.7',
            targetArch: 'v79',
            minAppVersionCode: 999,
            compatible: false,
            incompatibleReason: 'APP_UPDATE_REQUIRED',
            format: 'bbpack',
          ),
        ];

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('installed_model_row_bellbird-ming-v79')),
        findsOneWidget,
      );
      expect(find.text('需更新主程序'), findsOneWidget);
      // Incompatible pack must NOT exclude the catalog entry from Available.
      expect(find.byKey(const Key('model_row_ming_dense')), findsOneWidget);
      expect(find.byKey(const Key('model_row_voxcpm2')), findsOneWidget);
    },
  );

  testWidgets(
    'Manage mode matches bbpack by target stem when modelId is empty and collapses acquire after download',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'companion:io.bellbird.pack.v79:1:100',
          htpActive: true,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'bellbird-ming-v79',
            sizeBytes: 1844597714,
            sourceKey: 'bbpack:bellbird-ming-v79:sig_ming',
            packId: 'bellbird-ming-v79',
            modelId: '',
            modelFile: 'model.qtts',
            compatible: true,
            format: 'bbpack',
          ),
        ]
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[
  {"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts","voice_clone"],"status":"available","targets":{"v79":{"version":"v4","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v4/bellbird-voxcpm2-v79.bbpack","intlUrl":""}}},
  {"id":"ming_dense","name":"Ming 3.0 TTS 0.5B","sizeBytes":1844597714,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v1","fileName":"bellbird-ming-v79.bbpack","sizeBytes":1844597714,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v1/bellbird-ming-v79.bbpack","intlUrl":""}}}
]}
''';

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Both excluded: ming_dense via packId stem match, voxcpm2 via external active row stem.
      expect(find.byKey(const Key('model_row_ming_dense')), findsNothing);
      expect(find.byKey(const Key('model_row_voxcpm2')), findsNothing);
      expect(find.text('可获取'), findsNothing);
      expect(
        find.descendant(
          of: find.byKey(const Key('installed_model_row_bellbird-ming-v79')),
          matching: find.text('Ming 3.0 TTS 0.5B'),
        ),
        findsOneWidget,
      );

      // Verify download completing collapses _manageShowAcquire when last available entry becomes installed.
      final downloadBridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'bellbird-ming-v79.qtts',
          modelSourceKey: 'private_files',
          htpActive: true,
        ),
      )
        ..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'bellbird-ming-v79',
            sizeBytes: 1844597714,
            sourceKey: 'bbpack:bellbird-ming-v79:sig_ming',
            packId: 'bellbird-ming-v79',
            modelId: 'ming_dense',
            modelFile: 'model.qtts',
            compatible: true,
            format: 'bbpack',
          ),
        ]
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[
  {"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts","voice_clone"],"status":"available","targets":{"v79":{"version":"v4","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v4/bellbird-voxcpm2-v79.bbpack","intlUrl":""}}},
  {"id":"ming_dense","name":"Ming 3.0 TTS 0.5B","sizeBytes":1844597714,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v1","fileName":"bellbird-ming-v79.bbpack","sizeBytes":1844597714,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v1/bellbird-ming-v79.bbpack","intlUrl":""}}}
]}
''';
      downloadBridge.onDownloadModel = () async {
        downloadBridge.installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'bellbird-ming-v79',
            sizeBytes: 1844597714,
            sourceKey: 'bbpack:bellbird-ming-v79:sig_ming',
            packId: 'bellbird-ming-v79',
            modelId: 'ming_dense',
            modelFile: 'model.qtts',
            compatible: true,
            format: 'bbpack',
          ),
          InstalledLocalModel(
            fileName: 'bellbird-voxcpm2-v79',
            sizeBytes: 1681376732,
            sourceKey: 'bbpack:bellbird-voxcpm2-v79:sig_vox',
            packId: 'bellbird-voxcpm2-v79',
            modelId: 'voxcpm2',
            modelFile: 'model.qtts',
            compatible: true,
            format: 'bbpack',
          ),
        ];
        return const ModelTransferResult(
          ok: true,
          code: 'OK',
          fileName: 'bellbird-voxcpm2-v79.bbpack',
          initialized: true,
        );
      };

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              key: const ValueKey('download_collapses_acquire'),
              bridge: downloadBridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: downloadBridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_row_voxcpm2')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_primary_cta')), findsOneWidget);

      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('model_row_voxcpm2')), findsNothing);
      expect(find.text('可获取'), findsNothing);
      expect(find.byKey(const Key('model_source_cn')), findsNothing);
      expect(find.byKey(const Key('model_primary_cta')), findsNothing);
      expect(find.byKey(const Key('model_manage_import_btn')), findsOneWidget);
    },
  );

  testWidgets(
    'Deleting active private_files model removes it from Installed without ghost external row and restores Available entry',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'private_files',
          htpActive: true,
        ),
      )..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'voxcpm2.qtts',
            sizeBytes: 1681376732,
          ),
        ];

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Initially voxcpm2.qtts is installed & active, excluded from Available.
      expect(
        find.byKey(const Key('installed_model_row_voxcpm2.qtts')),
        findsOneWidget,
      );
      expect(find.byKey(const Key('installed_active_pack_row')), findsNothing);
      expect(find.byKey(const Key('model_row_voxcpm2')), findsNothing);
      expect(find.byKey(const Key('model_row_ming_dense')), findsOneWidget);

      // Delete the active private_files model while engineStatus remains stale.
      await tester.tap(find.byKey(const Key('delete_model_btn_voxcpm2.qtts')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('confirm_delete_model_btn')));
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('installed_model_row_voxcpm2.qtts')),
        findsNothing,
      );
      expect(find.byKey(const Key('installed_active_pack_row')), findsNothing);
      expect(find.text('已安装'), findsNothing);
      expect(find.byKey(const Key('model_row_voxcpm2')), findsOneWidget);
      expect(find.byKey(const Key('model_row_ming_dense')), findsOneWidget);
    },
  );

  testWidgets(
    'Deleting active bbpack model does not resurrect ghost external active row or hide catalog entry',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:bellbird-ming-v79:sig_ming',
          htpActive: true,
        ),
      )..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'bellbird-ming-v79',
            sizeBytes: 1844597714,
            sourceKey: 'bbpack:bellbird-ming-v79:sig_ming',
            packId: 'bellbird-ming-v79',
            modelId: 'ming_dense',
            modelFile: 'model.qtts',
            compatible: true,
            format: 'bbpack',
          ),
        ];

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('delete_model_btn_bellbird-ming-v79')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('confirm_delete_model_btn')));
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('installed_model_row_bellbird-ming-v79')),
        findsNothing,
      );
      expect(find.byKey(const Key('installed_active_pack_row')), findsNothing);
      expect(find.text('已安装'), findsNothing);
      expect(find.byKey(const Key('model_row_ming_dense')), findsOneWidget);
    },
  );

  testWidgets(
    'Manage mode collapses acquire panel after successful download even when another downloadable model remains',
    (tester) async {
      const validSha =
          'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3';
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(ready: false),
      )
        ..remoteCatalogJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[
  {"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts","voice_clone"],"status":"available","targets":{"v79":{"version":"v4","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v4/bellbird-voxcpm2-v79.bbpack","intlUrl":""}}},
  {"id":"ming_dense","name":"Ming 3.0 TTS 0.5B","sizeBytes":1844597714,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v1","fileName":"bellbird-ming-v79.bbpack","sizeBytes":1844597714,"sha256":"$validSha","minAppVersionCode":1,"cnPath":"v1/bellbird-ming-v79.bbpack","intlUrl":""}}}
]}
''';
      bridge.onDownloadModel = () async {
        bridge.installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'bellbird-voxcpm2-v79',
            sizeBytes: 1681376732,
            sourceKey: 'bbpack:bellbird-voxcpm2-v79:sig_vox',
            packId: 'bellbird-voxcpm2-v79',
            modelId: 'voxcpm2',
            modelFile: 'model.qtts',
            compatible: true,
            format: 'bbpack',
          ),
        ];
        return const ModelTransferResult(
          ok: true,
          code: 'OK',
          fileName: 'bellbird-voxcpm2-v79.bbpack',
          initialized: true,
        );
      };

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: const EngineStatus(ready: false),
              onboarding: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_row_voxcpm2')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_source_cn')), findsOneWidget);
      expect(find.byKey(const Key('model_primary_cta')), findsOneWidget);

      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();

      // VoxCPM2 moved to Installed; Ming remains Available; acquire UI MUST collapse.
      expect(
        find.byKey(const Key('installed_model_row_bellbird-voxcpm2-v79')),
        findsOneWidget,
      );
      expect(find.byKey(const Key('model_row_voxcpm2')), findsNothing);
      expect(find.byKey(const Key('model_row_ming_dense')), findsOneWidget);
      expect(find.byKey(const Key('model_source_cn')), findsNothing);
      expect(find.byKey(const Key('model_primary_cta')), findsNothing);
      expect(find.byKey(const Key('model_manage_import_btn')), findsOneWidget);
    },
  );

  testWidgets(
    'Zero overflow on narrow 320dp @ 1.35x text scale in Spanish (Manage & Onboarding)',
    (tester) async {
      tester.platformDispatcher.localesTestValue = const [Locale('es', 'ES')];
      tester.platformDispatcher.localeTestValue = const Locale('es', 'ES');
      tester.view.physicalSize = const Size(640, 1280); // 320x640 dp @ 2x
      tester.view.devicePixelRatio = 2.0;
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
        tester.view.reset();
      });

      final guide = const DeviceModelGuideInfo(
        displaySocCode: 'SM8750',
        hexagonArch: 'v79',
        supportTier: 'verified',
        appVersionCode: 400,
      );
      final mingSourceKey = 'bbpack:bellbird-ming-v79:sig_ming';
      final manageBridge = FakeVoicePlatformBridge(
        engineStatus: EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: mingSourceKey,
          htpActive: true,
        ),
        deviceModelGuideInfo: guide,
      )
        ..installedLocalModels = [
          InstalledLocalModel(
            fileName: 'bellbird-ming-v79',
            sizeBytes: 1844597714,
            sourceKey: mingSourceKey,
            packId: 'bellbird-ming-v79',
            modelId: 'ming_dense',
            modelFile: 'model.qtts',
            compatible: true,
            format: 'bbpack',
          ),
        ]
        ..modelBenchmarks = {
          ModelBenchmarkRecord.recordKey(mingSourceKey, 'model.qtts'):
              ModelBenchmarkRecord(
                modelKey: ModelBenchmarkRecord.recordKey(
                  mingSourceKey,
                  'model.qtts',
                ),
                modelName: 'model.qtts',
                modelSourceKey: mingSourceKey,
                rtf: 0.312,
                firstPcmMs: 280,
                htpActive: true,
                chipCode: 'SM8750',
                hexagonArch: 'v79',
                testedAtMs: 1734750000000,
              ),
        };

      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(
            size: Size(320, 640),
            padding: EdgeInsets.only(top: 40, bottom: 24),
            textScaler: TextScaler.linear(1.35),
          ),
          child: MaterialApp(
            key: const ValueKey('es_narrow_manage_app'),
            home: AppLanguageScope(
              controller: AppLanguageController(AppLanguage.es),
              child: ModelSelectionPage(
                bridge: manageBridge,
                palette: MorandiPalette.slateMist,
                guide: guide,
                engineStatus: manageBridge.engineStatus,
                onboarding: false,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_row_voxcpm2')), findsOneWidget);
      expect(find.byKey(const Key('model_row_music_gen')), findsOneWidget);
      expect(find.text('Obtener ›'), findsNWidgets(2));
      expect(tester.takeException(), isNull);

      final onboardingBridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
        deviceModelGuideInfo: guide,
      );
      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(
            size: Size(320, 640),
            padding: EdgeInsets.only(top: 40, bottom: 24),
            textScaler: TextScaler.linear(1.35),
          ),
          child: MaterialApp(
            key: const ValueKey('es_narrow_onboarding_app'),
            home: AppLanguageScope(
              controller: AppLanguageController(AppLanguage.es),
              child: Scaffold(
                body: ModelSelectionPage(
                  bridge: onboardingBridge,
                  palette: MorandiPalette.slateMist,
                  guide: guide,
                  engineStatus: const EngineStatus(ready: false),
                  onboarding: true,
                  onRecheck: () async {},
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_row_voxcpm2')), findsOneWidget);
      expect(find.byKey(const Key('model_row_ming_dense')), findsOneWidget);
      expect(find.byKey(const Key('model_row_music_gen')), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'Hides benchmark triggers when onOpenBenchmark is null (no dead controls)',
    (tester) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:vox_v79:hash_v1',
          htpActive: true,
        ),
      )..installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'vox_v79',
          sizeBytes: 1681376732,
          sourceKey: 'bbpack:vox_v79:hash_v2',
          packId: 'vox_v79',
          modelId: 'voxcpm2',
          modelFile: 'model.qtts',
          version: 'model-v5',
          targetArch: 'v79',
          hasAccel: true,
          minAppVersionCode: 10,
          compatible: true,
          format: 'bbpack',
        ),
        InstalledLocalModel(fileName: 'custom.qtts', sizeBytes: 1200000000),
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: ModelSelectionPage(
              bridge: bridge,
              palette: MorandiPalette.slateMist,
              guide: const DeviceModelGuideInfo(
                displaySocCode: 'SM8750',
                hexagonArch: 'v79',
                supportTier: 'verified',
                appVersionCode: 400,
              ),
              engineStatus: bridge.engineStatus,
              onboarding: false,
              onOpenBenchmark: null,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('installed_active_pack_row')), findsOneWidget);
      expect(find.byKey(const Key('installed_model_row_vox_v79')), findsOneWidget);
      expect(
        find.byKey(const Key('installed_model_row_custom.qtts')),
        findsOneWidget,
      );
      expect(find.byKey(const Key('model_bench_trigger')), findsNothing);
      expect(find.byKey(const Key('model_bench_trigger_vox_v79')), findsNothing);
      expect(
        find.byKey(const Key('model_bench_trigger_custom.qtts')),
        findsNothing,
      );
      expect(find.textContaining('跑分'), findsNothing);
    },
  );

  testWidgets(
    '2-tier long-name layout has zero overflow in EN/ZH/ES at 320dp @ 1.35x and deduplicates RTF action',
    (tester) async {
      const longName = 'ACE-Step Flash Music Generator 2.0B Turbo';
      final guide = const DeviceModelGuideInfo(
        displaySocCode: 'SM8750',
        hexagonArch: 'v79',
        supportTier: 'verified',
        appVersionCode: 400,
      );
      const mingSourceKey = 'bbpack:bellbird-ming-v79:sig_ming';
      const customSourceKey = 'bbpack:ace-step-turbo-v79:sig_ace';
      const remoteJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-21","models":[
  {"id":"ming_dense","name":"Ming 3.0 TTS 0.5B","sizeBytes":1844597714,"capabilities":["tts"],"status":"available","targets":{"v79":{"version":"v1","fileName":"bellbird-ming-v79.bbpack","sizeBytes":1844597714,"sha256":"","minAppVersionCode":7,"cnPath":"","intlUrl":""}}},
  {"id":"ace_turbo","name":"$longName","sizeBytes":2415919104,"capabilities":["music_generation"],"status":"available","targets":{"v79":{"version":"v1","fileName":"ace-step-turbo-v79.bbpack","sizeBytes":2415919104,"sha256":"","minAppVersionCode":7,"cnPath":"","intlUrl":""}}},
  {"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1681376732,"capabilities":["tts","voice_clone"],"status":"available","targets":{"v79":{"version":"v4","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1681376732,"sha256":"","minAppVersionCode":1,"cnPath":"","intlUrl":""}}}
]}
''';

      for (final (locale, lang, expectedBench) in const [
        (Locale('en', 'US'), AppLanguage.en, 'Benchmark ›'),
        (Locale('zh', 'CN'), AppLanguage.zh, '跑分 ›'),
        (Locale('es', 'ES'), AppLanguage.es, 'Probar ›'),
      ]) {
        tester.platformDispatcher.localesTestValue = [locale];
        tester.platformDispatcher.localeTestValue = locale;
        tester.view.physicalSize = const Size(640, 1280);
        tester.view.devicePixelRatio = 2.0;

        final bridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'model.qtts',
            modelSourceKey: mingSourceKey,
            htpActive: true,
          ),
          deviceModelGuideInfo: guide,
        )
          ..remoteCatalogJson = remoteJson
          ..installedLocalModels = const [
            InstalledLocalModel(
              fileName: 'bellbird-ming-v79',
              sizeBytes: 1844597714,
              sourceKey: mingSourceKey,
              packId: 'bellbird-ming-v79',
              modelId: 'ming_dense',
              modelFile: 'model.qtts',
              compatible: true,
              format: 'bbpack',
            ),
            InstalledLocalModel(
              fileName: 'ace-step-turbo-v79',
              sizeBytes: 2415919104,
              sourceKey: customSourceKey,
              packId: 'ace-step-turbo-v79',
              modelId: 'ace_turbo',
              modelFile: 'model.qtts',
              compatible: true,
              format: 'bbpack',
            ),
          ]
          ..modelBenchmarks = {
            ModelBenchmarkRecord.recordKey(mingSourceKey, 'model.qtts'):
                ModelBenchmarkRecord(
                  modelKey: ModelBenchmarkRecord.recordKey(
                    mingSourceKey,
                    'model.qtts',
                  ),
                  modelName: 'model.qtts',
                  modelSourceKey: mingSourceKey,
                  rtf: 0.312,
                  firstPcmMs: 280,
                  htpActive: true,
                  chipCode: 'SM8750',
                  hexagonArch: 'v79',
                  testedAtMs: 1734750000000,
                ),
          };

        await tester.pumpWidget(
          MediaQuery(
            key: ValueKey('long_name_manage_${locale.languageCode}'),
            data: const MediaQueryData(
              size: Size(320, 640),
              padding: EdgeInsets.only(top: 40, bottom: 24),
              textScaler: TextScaler.linear(1.35),
            ),
            child: MaterialApp(
              home: AppLanguageScope(
                controller: AppLanguageController(lang),
                child: ModelSelectionPage(
                  bridge: bridge,
                  palette: MorandiPalette.slateMist,
                  guide: guide,
                  engineStatus: bridge.engineStatus,
                  onboarding: false,
                  onOpenBenchmark: ({
                    required modelName,
                    required modelSourceKey,
                    required engineStatus,
                    required guide,
                    initialRecord,
                    initialTargetLocalFileStamp,
                    onModelChanged,
                  }) async {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final mingRow = find.byKey(
          const Key('installed_model_row_bellbird-ming-v79'),
        );
        expect(
          find.descendant(of: mingRow, matching: find.text('Ming 3.0 TTS 0.5B')),
          findsOneWidget,
        );
        expect(
          find.descendant(of: mingRow, matching: find.text('RTF 0.312 ›')),
          findsOneWidget,
        );
        expect(
          find.descendant(of: mingRow, matching: find.text(expectedBench)),
          findsNothing,
        );
        expect(
          find.descendant(of: mingRow, matching: find.textContaining('1.72 GB')),
          findsOneWidget,
        );

        final aceRow = find.byKey(
          const Key('installed_model_row_ace-step-turbo-v79'),
        );
        expect(
          find.descendant(of: aceRow, matching: find.text(longName)),
          findsOneWidget,
        );
        expect(
          find.descendant(of: aceRow, matching: find.text(expectedBench)),
          findsOneWidget,
        );
        expect(
          find.descendant(of: aceRow, matching: find.textContaining('2.25 GB')),
          findsOneWidget,
        );
        expect(tester.takeException(), isNull);

        // Also check Onboarding mode with 42-char catalog row and preserved size key.
        final onboardingBridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: const EngineStatus(ready: false),
          deviceModelGuideInfo: guide,
        )..remoteCatalogJson = remoteJson;
        await tester.pumpWidget(
          MediaQuery(
            key: ValueKey('long_name_onboarding_${locale.languageCode}'),
            data: const MediaQueryData(
              size: Size(320, 640),
              padding: EdgeInsets.only(top: 40, bottom: 24),
              textScaler: TextScaler.linear(1.35),
            ),
            child: MaterialApp(
              home: AppLanguageScope(
                controller: AppLanguageController(lang),
                child: Scaffold(
                  body: ModelSelectionPage(
                    bridge: onboardingBridge,
                    palette: MorandiPalette.slateMist,
                    guide: guide,
                    engineStatus: const EngineStatus(ready: false),
                    onboarding: true,
                    onRecheck: () async {},
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_size_ace_turbo')), findsOneWidget);
        expect(find.text(longName), findsOneWidget);
        expect(find.text('Ming 3.0 TTS 0.5B'), findsOneWidget);
        expect(tester.takeException(), isNull);
      }
      tester.platformDispatcher.clearLocalesTestValue();
      tester.platformDispatcher.clearLocaleTestValue();
      tester.view.reset();
    },
  );

  testWidgets(
    'Fast remote catalog for CN never pollutes bundled fallback when switching to failing Global source',
    (tester) async {
      addTearDown(ModelCatalog.resetActiveForTest);
      ModelCatalog.resetActiveForTest();
      tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(() {
        tester.platformDispatcher.clearLocalesTestValue();
        tester.platformDispatcher.clearLocaleTestValue();
      });

      const guide = DeviceModelGuideInfo(
        socModel: 'SM8750',
        hardware: 'qcom',
        board: 'sun',
        displaySocCode: 'SM8750',
        chipNameZh: '骁龙 8 Elite',
        chipNameEn: 'Snapdragon 8 Elite',
        targetTag: 'qnn:v79',
        hexagonArch: 'v79',
        supportTier: 'verified',
        recommendedPackFilename: 'bellbird-voxcpm2-v79.bbpack',
        downloadUrl: '',
        appVersionCode: 100,
      );
      const cnOnlyJson = '''
{
  "schemaVersion": 1,
  "updatedAt": "2026-12-25",
  "models": [
    {
      "id": "cn_only_model",
      "name": "CN Only Remote Model",
      "sizeBytes": 1200000000,
      "capabilities": ["tts"],
      "status": "available",
      "targets": {
        "v79": {
          "version": "v1",
          "fileName": "cn-only-v79.bbpack",
          "sizeBytes": 1200000000,
          "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
          "minAppVersionCode": 1,
          "cnPath": "bellbird/cn-only-v79.bbpack",
          "intlUrl": ""
        }
      }
    }
  ]
}
''';
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
        deviceModelGuideInfo: guide,
      )..onFetchModelCatalog = (source) async =>
          source == 'cn' ? cnOnlyJson : null;

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: guide,
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
                onRecheck: () async {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // CN source loaded its remote-only catalog.
      expect(find.text('CN Only Remote Model'), findsOneWidget);

      // Switch to Global (intl), whose remote fetch fails (returns null).
      // Must fall back strictly to bundled assets/models.json, NOT CN remote!
      await tester.tap(find.byKey(const Key('model_source_intl')));
      await tester.pumpAndSettle();
      expect(find.text('CN Only Remote Model'), findsNothing);
      expect(find.text('VoxCPM2 2.0B'), findsOneWidget);
      expect(find.text('Ming 3.0 TTS 0.5B'), findsOneWidget);
    },
  );

  test(
    'resolveCatalogTargetForDevice matches litert_npu strictly for eligible non-Qualcomm devices',
    () {
      const v79Artifact = ModelTargetArtifact(
        version: '0.4.0',
        fileName: 'bellbird-ming-v79.bbpack',
        sizeBytes: 1500000000,
        sha256:
            'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        cnPath: 'models/bellbird-ming-v79.bbpack',
        intlUrl: '',
      );
      const litertArtifact = ModelTargetArtifact(
        version: '0.4.0',
        fileName: 'bellbird-ming-litert-npu.bbpack',
        sizeBytes: 2074325190,
        sha256:
            'caf51519a098fdc78598968c8ddcdf0bdea5cc74c26f2e128e01c93c70ca385a',
        cnPath: 'models/bellbird-ming-litert-npu.bbpack',
        intlUrl: '',
      );
      const entryBoth = ModelCatalogEntry(
        id: 'ming_dense',
        name: 'Ming 0.5B',
        sizeBytes: 1500000000,
        capabilities: [ModelCapability.tts],
        status: ModelCatalogStatus.available,
        targets: {
          'v79': v79Artifact,
          'litert_npu': litertArtifact,
        },
      );
      const entryLitertOnly = ModelCatalogEntry(
        id: 'ming_dense',
        name: 'Ming 0.5B',
        sizeBytes: 2074325190,
        capabilities: [ModelCapability.tts],
        status: ModelCatalogStatus.available,
        targets: {'litert_npu': litertArtifact},
      );

      // Qualcomm v79 -> always picks v79, never litert_npu even if v79 absent.
      const qcomV79 = DeviceModelGuideInfo(
        socModel: 'SM8750',
        hardware: 'qcom',
        vendor: 'qualcomm',
        targetTag: 'qnn:v79',
        hexagonArch: 'v79',
        supportTier: 'verified',
        litertPluginBundled: true,
      );
      expect(resolveCatalogTargetForDevice(entryBoth, qcomV79), v79Artifact);
      expect(resolveCatalogTargetForDevice(entryLitertOnly, qcomV79), isNull);

      // Qualcomm v69 / detect_only / unknown / conflict -> always null.
      const qcomV69 = DeviceModelGuideInfo(
        socModel: 'SM8475',
        hardware: 'qcom',
        vendor: 'qualcomm',
        targetTag: 'qnn:v69',
        hexagonArch: 'v69',
        supportTier: 'verified',
        litertPluginBundled: true,
      );
      const qcomDetectOnly = DeviceModelGuideInfo(
        socModel: 'SM8635',
        hardware: 'qcom',
        vendor: 'qualcomm',
        targetTag: 'qnn:v73',
        hexagonArch: 'v73',
        supportTier: 'detect_only',
        litertPluginBundled: true,
      );
      const qcomSm7675DetectOnly = DeviceModelGuideInfo(
        socModel: 'SM7675',
        hardware: 'qcom',
        vendor: 'qualcomm',
        targetTag: 'qnn:v73',
        hexagonArch: 'v73',
        supportTier: 'detect_only',
        litertPluginBundled: true,
      );
      const qcomSm8650Verified = DeviceModelGuideInfo(
        socModel: 'SM8650',
        hardware: 'qcom',
        vendor: 'qualcomm',
        targetTag: 'qnn:v75',
        hexagonArch: 'v75',
        supportTier: 'verified',
      );
      const qcomSm8650QVerified = DeviceModelGuideInfo(
        socModel: 'SM8650Q',
        hardware: 'qcom',
        vendor: 'qualcomm',
        targetTag: 'qnn:v75',
        hexagonArch: 'v75',
        supportTier: 'verified',
      );
      expect(qcomSm7675DetectOnly.chipSupportState, ChipSupportState.needsAdaptation);
      expect(qcomSm8650Verified.chipSupportState, ChipSupportState.supported);
      expect(qcomSm8650QVerified.chipSupportState, ChipSupportState.supported);
      const qcomUnknown = DeviceModelGuideInfo(
        socModel: 'SM9999',
        hardware: 'qcom',
        vendor: 'qualcomm',
        targetTag: 'unknown',
        hexagonArch: '',
        supportTier: 'unknown',
        litertPluginBundled: true,
      );
      const conflict = DeviceModelGuideInfo(
        socModel: 'SM8750',
        hardware: 'mt6991',
        vendor: '',
        targetTag: 'unknown',
        hexagonArch: '',
        supportTier: 'unknown',
        litertPluginBundled: true,
      );
      expect(resolveCatalogTargetForDevice(entryBoth, qcomV69), isNull);
      expect(resolveCatalogTargetForDevice(entryBoth, qcomDetectOnly), isNull);
      expect(resolveCatalogTargetForDevice(entryBoth, qcomSm7675DetectOnly), isNull);
      expect(resolveCatalogTargetForDevice(entryLitertOnly, qcomUnknown), isNull);
      expect(resolveCatalogTargetForDevice(entryLitertOnly, conflict), isNull);

      // MediaTek MT6991 (registered litert:npu) -> picks litert_npu.
      const mt6991WithPlugin = DeviceModelGuideInfo(
        socModel: 'MT6991',
        hardware: 'mt6991',
        vendor: 'mediatek',
        targetTag: 'litert:npu',
        hexagonArch: '',
        supportTier: 'compat',
        litertPluginBundled: true,
      );
      expect(
        resolveCatalogTargetForDevice(entryBoth, mt6991WithPlugin),
        litertArtifact,
      );
      expect(mt6991WithPlugin.chipSupportState, ChipSupportState.supported);

      // Without LiteRT plugin bundled, MT6991 chipSupportState stays unsupported
      // (prevents QNN-only APKs from downloading unusable LiteRT packs).
      const mt6991NoPlugin = DeviceModelGuideInfo(
        socModel: 'MT6991',
        hardware: 'mt6991',
        vendor: 'mediatek',
        targetTag: 'litert:npu',
        hexagonArch: '',
        supportTier: 'compat',
        litertPluginBundled: false,
      );
      expect(
        resolveCatalogTargetForDevice(entryBoth, mt6991NoPlugin),
        litertArtifact,
      );
      expect(mt6991NoPlugin.chipSupportState, ChipSupportState.unsupported);

      // Unregistered MediaTek / Google Tensor (AllowSelfProbe with LiteRT plugin)
      // -> picks litert_npu and derives supported.
      const mt6989 = DeviceModelGuideInfo(
        socModel: 'MT6989',
        hardware: 'mt6989_evb',
        vendor: 'mediatek',
        targetTag: 'unknown',
        hexagonArch: '',
        supportTier: 'self_probe',
        litertPluginBundled: true,
      );
      final tensor = DeviceModelGuideInfo.fromMap({
        'socModel': 'Google Tensor G4',
        'hardware': 'tensor',
        'vendor': 'google',
        'targetTag': 'unknown',
        'hexagonArch': '',
        'supportTier': 'self_probe',
        'litertPluginBundled': true,
      });
      expect(resolveCatalogTargetForDevice(entryLitertOnly, mt6989), litertArtifact);
      expect(mt6989.chipSupportState, ChipSupportState.supported);
      expect(tensor.litertPluginBundled, isTrue);
      expect(resolveCatalogTargetForDevice(entryLitertOnly, tensor), litertArtifact);
      expect(tensor.chipSupportState, ChipSupportState.supported);

      // Non-Qualcomm vendors without a LiteRT NPU dispatch runtime (Kirin /
      // Exynos / UNISOC) MUST stay unsupported and MUST NOT match litert_npu.
      for (final (soc, hw, vendor) in const [
        ('Kirin9010', 'kirin', 'hisilicon'),
        ('Exynos2400', 'exynos', 'samsung'),
        ('UMS9620', 'unisoc', 'unisoc'),
      ]) {
        final unsupportedVendor = DeviceModelGuideInfo(
          socModel: soc,
          hardware: hw,
          vendor: vendor,
          targetTag: 'unknown',
          hexagonArch: '',
          supportTier: 'unsupported',
          litertPluginBundled: true,
        );
        expect(
          resolveCatalogTargetForDevice(entryLitertOnly, unsupportedVendor),
          isNull,
          reason: '$vendor should not match litert_npu',
        );
        expect(
          unsupportedVendor.chipSupportState,
          ChipSupportState.unsupported,
          reason: '$vendor should stay unsupported even with LiteRT plugin',
        );
      }

      // Pre-download capability filter: requiresFp16 & minVtcmMb + non-string/int safety.
      const shaA = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
      const fp16V73 = ModelTargetArtifact(version: 'v4', fileName: 'vox-v73.bbpack', sizeBytes: 1000, sha256: shaA, cnPath: '', intlUrl: '', requiresFp16: true);
      const vtcm12V85 = ModelTargetArtifact(version: 'v4', fileName: 'vox-v85.bbpack', sizeBytes: 1000, sha256: shaA, cnPath: '', intlUrl: '', requiresFp16: true, minVtcmMb: 12);
      const capEntry = ModelCatalogEntry(id: 'voxcpm2', name: 'VoxCPM2', sizeBytes: 1000, capabilities: [ModelCapability.tts], status: ModelCatalogStatus.available, targets: {'v73': fp16V73, 'v85': vtcm12V85});
      expect(resolveCatalogTargetForDevice(capEntry, const DeviceModelGuideInfo(hexagonArch: 'v73', nativeFp16: 'unsupported')), isNull);
      expect(resolveCatalogTargetForDevice(capEntry, const DeviceModelGuideInfo(hexagonArch: 'v73', nativeFp16: 'supported')), fp16V73);
      for (final vtcm in [0, 8]) {
        expect(resolveCatalogTargetForDevice(capEntry, DeviceModelGuideInfo(hexagonArch: 'v85', nativeFp16: 'supported', physicalVtcmMb: vtcm)), isNull);
      }
      expect(resolveCatalogTargetForDevice(capEntry, DeviceModelGuideInfo.fromMap({'hexagonArch': 'v85', 'nativeFp16': 'supported', 'physicalVtcmMb': 12})), vtcm12V85);
      final malformed = DeviceModelGuideInfo.fromMap({'nativeFp16': 123, 'physicalVtcmMb': '12'});
      expect((malformed.nativeFp16, malformed.physicalVtcmMb), ('unknown', 0));
    },
  );

  testWidgets(
    'MT6991 with LiteRT plugin resolves and downloads litert_npu bbpack in-app',
    (tester) async {
      const litertSha =
          'caf51519a098fdc78598968c8ddcdf0bdea5cc74c26f2e128e01c93c70ca385a';
      final bridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: false),
        deviceModelGuideInfo: const DeviceModelGuideInfo(
          socModel: 'MT6991',
          hardware: 'mt6991',
          board: 'mt6991',
          displaySocCode: 'MT6991',
          chipNameZh: '天玑 9400+',
          chipNameEn: 'Dimensity 9400+',
          vendor: 'mediatek',
          targetTag: 'litert:npu',
          hexagonArch: '',
          supportTier: 'compat',
          chipSupportState: ChipSupportState.supported,
          litertPluginBundled: true,
          appVersionCode: 400,
        ),
      )
        ..remoteCatalogJson = jsonEncode({
          'schemaVersion': 1,
          'updatedAt': '2026-12-21',
          'models': [
            {
              'id': 'ming_dense',
              'name': 'Ming 0.5B',
              'sizeBytes': 2074325190,
              'capabilities': ['tts'],
              'status': 'available',
              'targets': {
                'litert_npu': {
                  'version': '0.4.0',
                  'fileName': 'bellbird-ming-litert-npu.bbpack',
                  'sizeBytes': 2074325190,
                  'sha256': litertSha,
                  'cnPath': 'models/bellbird-ming-litert-npu.bbpack',
                  'intlUrl':
                      'https://huggingface.co/xiejiann/bellbird/resolve/main/bellbird-ming-litert-npu.bbpack',
                },
              },
            },
          ],
        })
        ..downloadModelResult = const ModelTransferResult(
          ok: true,
          code: 'OK',
          initialized: true,
        );

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.zh),
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: bridge.deviceModelGuideInfo,
                engineStatus: const EngineStatus(ready: false),
                onboarding: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('chip_guidance_unsupported')), findsNothing);
      expect(find.byKey(const Key('model_row_ming_dense')), findsOneWidget);
      await tester.tap(find.byKey(const Key('model_primary_cta')));
      await tester.pumpAndSettle();

      expect(bridge.lastDownloadFileName, 'bellbird-ming-litert-npu.bbpack');
      expect(
        bridge.lastDownloadUrl,
        'https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/models/bellbird-ming-litert-npu.bbpack',
      );
    },
  );

  testWidgets(
    'local import progress strip displays verifying/installing percentage cleanly at 320dp @ 1.35x (en/es/zh)',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(320, 740));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      for (final lang in const [AppLanguage.en, AppLanguage.es, AppLanguage.zh]) {
        final strings = AppStrings.fromPreference(lang);
        final completer = Completer<ModelImportResult>();
        final bridge = _CompleterImportBridge(completer);

        await tester.pumpWidget(
          MediaQuery(
            key: ValueKey('mq_${lang.name}'),
            data: const MediaQueryData(
              size: Size(320, 740),
              textScaler: TextScaler.linear(1.35),
            ),
            child: MaterialApp(
              key: ValueKey('app_${lang.name}'),
              home: AppLanguageScope(
                controller: AppLanguageController(lang),
                child: Scaffold(
                  body: ModelSelectionPage(
                    key: ValueKey('msp_${lang.name}'),
                    bridge: bridge,
                    palette: MorandiPalette.slateMist,
                    guide: bridge.deviceModelGuideInfo,
                    engineStatus: const EngineStatus(ready: true, modelName: 'a.qtts'),
                    onboarding: false,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('model_manage_import_btn')));
        await tester.pump();
        final activeSid = bridge.lastImportSessionId;
        expect(activeSid, isNotNull);

        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'verifying',
            progress: 0.25,
            source: 'local_import',
            sessionId: activeSid,
            currentFileIndex: 1,
            totalFiles: 1,
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('model_import_progress_strip')), findsOneWidget);
        expect(find.text(strings.modelImportVerifyingLabel), findsOneWidget);
        expect(find.text('25%'), findsOneWidget);
        expect(tester.takeException(), isNull);

        // Online download event with non-local source MUST NOT hide active import strip.
        bridge.downloadProgressController.add(
          const ModelDownloadProgress(
            state: 'downloading',
            fileName: 'other.bbpack',
            downloadedBytes: 10,
            totalBytes: 100,
            progress: 0.10,
            source: 'download',
            requestId: 99,
            seq: 10,
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('model_import_progress_strip')), findsOneWidget);
        expect(find.text('25%'), findsOneWidget);

        // R2 P1-1: Online download terminal event arriving during local import MUST
        // still be processed so a stale snapshot (seq <= 11) cannot reactivate it later.
        bridge.downloadProgressController.add(
          const ModelDownloadProgress(
            state: 'cancelled',
            fileName: 'other.bbpack',
            downloadedBytes: 10,
            totalBytes: 100,
            progress: 0.10,
            source: 'download',
            requestId: 99,
            seq: 11,
            code: 'CANCELLED',
          ),
        );
        await tester.pump();
        bridge.downloadProgressController.add(
          const ModelDownloadProgress(
            state: 'downloading',
            fileName: 'other.bbpack',
            downloadedBytes: 5,
            totalBytes: 100,
            progress: 0.05,
            source: 'download',
            requestId: 99,
            seq: 10,
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('model_download_progress')), findsNothing);
        expect(find.byKey(const Key('model_import_progress_strip')), findsOneWidget);

        // R2 P2-1: Event from a different or null local import session MUST be ignored.
        bridge.downloadProgressController.add(
          const ModelDownloadProgress(
            state: 'installing',
            progress: 0.99,
            source: 'local_import',
            sessionId: 'imp_other',
            currentFileIndex: 1,
            totalFiles: 1,
          ),
        );
        bridge.downloadProgressController.add(
          const ModelDownloadProgress(
            state: 'installing',
            progress: 0.88,
            source: 'local_import',
            currentFileIndex: 1,
            totalFiles: 1,
          ),
        );
        await tester.pump();
        expect(find.text('25%'), findsOneWidget);

        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'installing',
            progress: 0.75,
            source: 'local_import',
            sessionId: activeSid,
            currentFileIndex: 1,
            totalFiles: 1,
          ),
        );
        await tester.pump();
        await tester.pump();
        expect(find.text(strings.modelImportInstallingLabel), findsOneWidget);
        expect(find.text('75%'), findsOneWidget);
        expect(tester.takeException(), isNull);

        completer.complete(
          const ModelImportResult(
            ok: true,
            code: 'OK',
            importedFiles: ['ace'],
            initialized: true,
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_import_progress_strip')), findsNothing);
        expect(tester.takeException(), isNull);
      }

      // Re-entering page while a local_import is active reattaches strictly to
      // _importing (never _downloading), shows copying/verifying/extracting/initializing
      // labels accurately, and clears busy state + invokes deduplicated onModelReady on terminal.
      final strings = AppStrings.fromPreference(AppLanguage.en);
      int reattachedReadyCalls = 0;
      final reattachBridge = FakeVoicePlatformBridge(
        voices: const [],
        engineStatus: const EngineStatus(ready: true, modelName: 'a.qtts'),
      )..activeModelDownload = const ModelDownloadProgress(
          state: 'copying',
          progress: 0.30,
          source: 'local_import',
          sessionId: 'imp_reattach_50',
          currentFileIndex: 1,
          totalFiles: 1,
          seq: 20,
        );
      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.en),
            child: Scaffold(
              body: ModelSelectionPage(
                key: const Key('msp_reattach_local_import'),
                bridge: reattachBridge,
                palette: MorandiPalette.slateMist,
                guide: reattachBridge.deviceModelGuideInfo,
                engineStatus: const EngineStatus(ready: true, modelName: 'a.qtts'),
                onboarding: false,
                onModelReady: () async {
                  reattachedReadyCalls++;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsNothing);
      expect(find.byKey(const Key('model_import_progress_strip')), findsOneWidget);
      expect(find.text(strings.modelImportCopyingLabel), findsOneWidget);
      expect(find.text('30%'), findsOneWidget);

      reattachBridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'extracting',
          progress: 0.65,
          source: 'local_import',
          sessionId: 'imp_reattach_50',
          currentFileIndex: 1,
          totalFiles: 1,
          seq: 21,
        ),
      );
      await tester.pump();
      await tester.pump();
      expect(find.byKey(const Key('model_download_progress')), findsNothing);
      expect(find.text(strings.modelImportInstallingLabel), findsOneWidget);
      expect(find.text('65%'), findsOneWidget);

      reattachBridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'initializing',
          progress: 1.0,
          source: 'local_import',
          sessionId: 'imp_reattach_50',
          currentFileIndex: 1,
          totalFiles: 1,
          seq: 22,
        ),
      );
      await tester.pump();
      await tester.pump();
      expect(find.byKey(const Key('model_download_progress')), findsNothing);
      expect(find.text(strings.modelImportInitializingLabel), findsOneWidget);

      reattachBridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'completed',
          progress: 1.0,
          source: 'local_import',
          sessionId: 'imp_reattach_50',
          currentFileIndex: 1,
          totalFiles: 1,
          seq: 23,
          code: 'OK',
          initialized: true,
        ),
      );
      // Duplicate terminal with same sessionId must NOT double-invoke onModelReady.
      reattachBridge.downloadProgressController.add(
        const ModelDownloadProgress(
          state: 'completed',
          progress: 1.0,
          source: 'local_import',
          sessionId: 'imp_reattach_50',
          currentFileIndex: 1,
          totalFiles: 1,
          seq: 24,
          code: 'OK',
          initialized: true,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_download_progress')), findsNothing);
      expect(find.byKey(const Key('model_import_progress_strip')), findsNothing);
      expect(reattachedReadyCalls, 1);

      // Cross-page dedup & importedCount: Page A starts import, is disposed, Page B
      // reattaches and receives terminal with importedCount=2 (out of totalFiles=3),
      // then Page A's delayed Future completes — onModelReady fires exactly once and
      // snack uses importedCount (2), not totalFiles (3).
      ModelSelectionPage.resetDownloadTrackingForTest();
      final crossCompleter = Completer<ModelImportResult>();
      final crossBridge = _CompleterImportBridge(crossCompleter);
      int crossReadyCalls = 0;

      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('cross_page_a_app'),
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.en),
            child: Scaffold(
              body: ModelSelectionPage(
                key: const Key('msp_cross_page_a'),
                bridge: crossBridge,
                palette: MorandiPalette.slateMist,
                guide: crossBridge.deviceModelGuideInfo,
                engineStatus: const EngineStatus(ready: true, modelName: 'a.qtts'),
                onboarding: false,
                onModelReady: () async {
                  crossReadyCalls++;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('model_manage_import_btn')));
      await tester.pump();
      final crossSid = crossBridge.lastImportSessionId;
      expect(crossSid, isNotNull);

      crossBridge.activeModelDownload = ModelDownloadProgress(
        state: 'copying',
        progress: 0.4,
        source: 'local_import',
        sessionId: crossSid,
        currentFileIndex: 2,
        totalFiles: 3,
        seq: 30,
      );

      // Replace Page A with Page B (simulating navigation/lifecycle recreation).
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('cross_page_b_app'),
          home: AppLanguageScope(
            controller: AppLanguageController(AppLanguage.en),
            child: Scaffold(
              body: ModelSelectionPage(
                key: const Key('msp_cross_page_b'),
                bridge: crossBridge,
                palette: MorandiPalette.slateMist,
                guide: crossBridge.deviceModelGuideInfo,
                engineStatus: const EngineStatus(ready: true, modelName: 'a.qtts'),
                onboarding: false,
                onModelReady: () async {
                  crossReadyCalls++;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('model_import_progress_strip')), findsOneWidget);

      crossBridge.downloadProgressController.add(
        ModelDownloadProgress(
          state: 'completed',
          progress: 1.0,
          source: 'local_import',
          sessionId: crossSid,
          currentFileIndex: 3,
          totalFiles: 3,
          importedCount: 2,
          seq: 31,
          code: 'OK',
          initialized: true,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text(strings.modelImportSuccessSnack(2)), findsOneWidget);

      // Page A's delayed Future now resolves for the same sessionId.
      crossCompleter.complete(
        const ModelImportResult(
          ok: true,
          code: 'OK',
          importedFiles: ['m1.qtts', 'm2.qtts'],
          initialized: true,
        ),
      );
      await tester.pumpAndSettle();
      expect(crossReadyCalls, 1);
      expect(find.byKey(const Key('model_import_progress_strip')), findsNothing);
    },
  );

  testWidgets(
    'available music_generation catalog row displays modelCapMusicGen tag in ZH and EN',
    (tester) async {
      const guide = DeviceModelGuideInfo(
        displaySocCode: 'SM8750',
        hexagonArch: 'v79',
        supportTier: 'verified',
        appVersionCode: 50099,
      );
      const remoteJson = '''
{"schemaVersion":1,"updatedAt":"2026-12-26","models":[
  {"id":"voxcpm2","name":"VoxCPM2 2.0B","sizeBytes":1620019325,"capabilities":["tts","voice_clone"],"status":"available","targets":{"v79":{"version":"model-v4","fileName":"bellbird-voxcpm2-v79.bbpack","sizeBytes":1620019325,"sha256":"","minAppVersionCode":40099,"cnPath":"","intlUrl":""}}},
  {"id":"music_gen","name":"ACE Music V1 Flash","sizeBytes":4657267879,"capabilities":["music_generation"],"status":"available","targets":{"v79":{"version":"ace-v7","fileName":"bellbird-ace-v79.bbpack","sizeBytes":4657267879,"sha256":"","minAppVersionCode":50099,"cnPath":"","intlUrl":""}}}
]}
''';

      for (final (locale, lang, expectedTag) in const [
        (Locale('zh', 'CN'), AppLanguage.zh, '音乐生成'),
        (Locale('en', 'US'), AppLanguage.en, 'Music generation'),
        (Locale('es', 'ES'), AppLanguage.es, 'Generación musical'),
      ]) {
        tester.platformDispatcher.localesTestValue = [locale];
        tester.platformDispatcher.localeTestValue = locale;
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: const EngineStatus(ready: false),
          deviceModelGuideInfo: guide,
        )..remoteCatalogJson = remoteJson;

        await tester.pumpWidget(
          MaterialApp(
            key: ValueKey('music_cap_tag_${locale.languageCode}'),
            home: AppLanguageScope(
              controller: AppLanguageController(lang),
              child: Scaffold(
                body: ModelSelectionPage(
                  bridge: bridge,
                  palette: MorandiPalette.slateMist,
                  guide: guide,
                  engineStatus: bridge.engineStatus,
                  onboarding: true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final musicRow = find.byKey(const Key('model_row_music_gen'));
        expect(
          find.descendant(
            of: musicRow,
            matching: find.text('ACE Music V1 Flash'),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(of: musicRow, matching: find.text(expectedTag)),
          findsOneWidget,
        );
      }
    },
  );
}

class _CompleterImportBridge extends FakeVoicePlatformBridge {
  _CompleterImportBridge(this._completer);
  final Completer<ModelImportResult> _completer;

  @override
  Future<ModelImportResult> importModelFolder({String? sessionId}) {
    importModelFolderCalls++;
    lastImportSessionId = sessionId;
    return _completer.future;
  }
}

class _CancelCountingBridge extends FakeVoicePlatformBridge {
  _CancelCountingBridge({
    required this.onCancel,
    required Future<ModelTransferResult> Function() onDownload,
  }) : super(voices: const [], engineStatus: const EngineStatus(ready: false)) {
    onDownloadModel = onDownload;
  }

  final VoidCallback onCancel;

  @override
  Future<bool> cancelModelDownload() async {
    onCancel();
    return true;
  }
}
