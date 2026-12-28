import 'dart:async';
import 'dart:convert';

import 'package:bellbird/features/models/model_selection_controller.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/core/platform/models/model_benchmark.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/diagnostics/benchmark_page.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/features/models/model_selection_cards.dart';
import 'package:bellbird/features/tts_reading/player_controls.dart';
import 'package:bellbird/features/tts_reading/reading_window.dart';
import 'package:bellbird/shell/voice_header.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_roles.dart';
import 'fake_voice_platform_bridge.dart';

const _sha = '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef';

final _catalogJson = jsonEncode({
  'schemaVersion': 1,
  'updatedAt': '2026-12-22T00:00:00Z',
  'models': [
    {
      'id': 'voxcpm2',
      'name': 'VoxCPM2',
      'status': 'available',
      'sizeBytes': 1024 * 1024 * 1024,
      'capabilities': ['tts'],
      'targets': {
        'v79': {
          'version': '1.0.0',
          'fileName': 'voxcpm2-v79.bbpack',
          'sha256': _sha,
          'sizeBytes': 1024 * 1024 * 1024,
          'cnPath': 'models/voxcpm2-v79.bbpack',
          'intlUrl':
              'https://huggingface.co/xiejiann/bellbird/resolve/main/voxcpm2-v79.bbpack',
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

class _CompleterBridge extends FakeVoicePlatformBridge {
  _CompleterBridge({
    super.engineStatus = const EngineStatus(ready: true, modelName: 'a.qtts'),
    super.appLanguage = 'zh',
  }) : super(autoPlay: false, deviceModelGuideInfo: _sm8750Guide);

  Completer<ModelTransferResult>? downloadCompleter;
  Completer<ModelImportResult>? importFileCompleter;
  Completer<ModelImportResult>? importFolderCompleter;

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
    final pending = downloadCompleter;
    if (pending != null) return pending.future;
    return super.downloadModel(
      url: url,
      fileName: fileName,
      expectedSha256: expectedSha256,
      expectedBytes: expectedBytes,
      requestId: requestId,
      activate: activate,
    );
  }

  @override
  Future<ModelImportResult> importModelFile({
    String? sessionId,
    int? requestId,
  }) async {
    importModelFileCalls++;
    lastImportFileSessionId = sessionId;
    lastImportFileRequestId = requestId;
    final pending = importFileCompleter;
    if (pending != null) return pending.future;
    return super.importModelFile(sessionId: sessionId, requestId: requestId);
  }

  @override
  Future<ModelImportResult> importModelFolder({String? sessionId}) async {
    importModelFolderCalls++;
    lastImportSessionId = sessionId;
    final pending = importFolderCompleter;
    if (pending != null) return pending.future;
    return super.importModelFolder(sessionId: sessionId);
  }
}

Widget _wrapPushableHome({
  required ModelStoreController store,
  required FakeVoicePlatformBridge bridge,
  required AppLanguageController langController,
  DeviceModelGuideInfo guide = _sm8750Guide,
}) {
  return AppLanguageScope(
    controller: langController,
    child: MaterialApp(
      home: Builder(
        builder: (context) => Scaffold(
          body: Center(
            child: TextButton(
              key: const Key('open_manage_btn'),
              onPressed: () {
                Navigator.of(context).push(
                  MaterialPageRoute<void>(
                    builder: (_) => AppLanguageScope(
                      controller: langController,
                      child: ModelSelectionPage(
                        bridge: bridge,
                        store: store,
                        palette: MorandiPalette.defaultSurface,
                        guide: guide,
                        engineStatus: store.engineStatus,
                        onboarding: false,
                      ),
                    ),
                  ),
                );
              },
              child: const Text('Manage'),
            ),
          ),
        ),
      ),
    ),
  );
}

void main() {
  setUp(() {
    ModelStoreController.resetDownloadTrackingForTest();
  });

  group('Shared ModelStoreController across pop & re-enter', () {
    testWidgets(
      'online download keeps progress/bytes/stage across manage pop and re-enter and supports cancel',
      (tester) async {
        final downloadCompleter = Completer<ModelTransferResult>();
        final bridge = _CompleterBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'existing.qtts',
            modelSourceKey: 'private_files',
          ),
        )
          ..remoteCatalogJson = _catalogJson
          ..downloadCompleter = downloadCompleter;
        final store = ModelStoreController(
          bridge: bridge,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
        )..start();
        addTearDown(store.dispose);
        final lang = AppLanguageController(AppLanguage.zh);
        addTearDown(lang.dispose);

        await tester.pumpWidget(
          _wrapPushableHome(
            store: store,
            bridge: bridge,
            langController: lang,
          ),
        );
        await tester.pumpAndSettle();

        // Enter manage page and start online download.
        await tester.tap(find.byKey(const Key('open_manage_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_row_voxcpm2')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_primary_cta')));
        await tester.pump();
        final reqId = bridge.lastDownloadRequestId!;

        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'downloading',
            fileName: 'voxcpm2-v79.bbpack',
            downloadedBytes: 256 * 1024 * 1024,
            totalBytes: 1024 * 1024 * 1024,
            progress: 0.25,
            bytesPerSecond: 10 * 1024 * 1024,
            requestId: reqId,
            seq: 1,
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('model_download_stage_bar')), findsOneWidget);
        expect(find.textContaining('25%'), findsOneWidget);

        // Pop manage page while download is active.
        await tester.tap(find.byKey(const Key('model_selection_back_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsNothing);

        // Progress advances while manage page is unmounted.
        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'downloading',
            fileName: 'voxcpm2-v79.bbpack',
            downloadedBytes: 512 * 1024 * 1024,
            totalBytes: 1024 * 1024 * 1024,
            progress: 0.50,
            bytesPerSecond: 15 * 1024 * 1024,
            requestId: reqId,
            seq: 2,
          ),
        );
        await tester.pump();

        // Re-enter manage page: progress/bytes/speed are intact verbatim.
        await tester.tap(find.byKey(const Key('open_manage_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_download_progress')), findsOneWidget);
        expect(find.textContaining('50%'), findsOneWidget);
        expect(find.textContaining('15.0 MB/s'), findsOneWidget);

        // Cancel button works immediately after re-entry.
        await tester.tap(find.byKey(const Key('model_cancel_download_btn')));
        await tester.pump();
        expect(bridge.cancelModelDownloadCalls, 1);

        downloadCompleter.complete(
          const ModelTransferResult(ok: false, code: 'CANCELLED'),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_download_progress')), findsNothing);
      },
    );

    testWidgets(
      'local single-file import keeps bytes/percent/stage across manage pop and re-enter and supports cancel',
      (tester) async {
        final importCompleter = Completer<ModelImportResult>();
        final bridge = _CompleterBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'existing.qtts',
            modelSourceKey: 'private_files',
          ),
        )
          ..remoteCatalogJson = _catalogJson
          ..importFileCompleter = importCompleter;
        final store = ModelStoreController(
          bridge: bridge,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
        )..start();
        addTearDown(store.dispose);
        final lang = AppLanguageController(AppLanguage.zh);
        addTearDown(lang.dispose);

        await tester.pumpWidget(
          _wrapPushableHome(
            store: store,
            bridge: bridge,
            langController: lang,
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('open_manage_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_manage_import_file_btn')));
        await tester.pump();
        final sid = bridge.lastImportFileSessionId!;

        const totalBytes = 2168958484; // ~2.02 GB
        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'copying',
            fileName: 'voxcpm2-v79.bbpack',
            downloadedBytes: 650687545, // ~0.61 GB
            totalBytes: totalBytes,
            progress: 0.30,
            source: 'local_import',
            sessionId: sid,
            seq: 1,
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('model_import_progress_strip')), findsOneWidget);
        expect(find.byKey(const Key('model_import_stage_bar')), findsOneWidget);
        expect(find.text('30%'), findsOneWidget);

        // Pop manage page while import is running.
        await tester.tap(find.byKey(const Key('model_selection_back_btn')));
        await tester.pumpAndSettle();

        // Advance to extracting while unmounted.
        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'extracting',
            fileName: 'voxcpm2-v79.bbpack',
            downloadedBytes: 1518270939,
            totalBytes: totalBytes,
            progress: 0.70,
            source: 'local_import',
            sessionId: sid,
            seq: 2,
          ),
        );
        await tester.pump();

        // Re-enter manage page: stage, percent, bytes, and cancel remain intact.
        await tester.tap(find.byKey(const Key('open_manage_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_import_progress_strip')), findsOneWidget);
        expect(find.text('70%'), findsOneWidget);
        expect(find.textContaining('2.02 GB'), findsOneWidget);

        await tester.tap(find.byKey(const Key('model_cancel_import_btn')));
        await tester.pump();
        expect(bridge.cancelModelDownloadCalls, 1);

        importCompleter.complete(
          const ModelImportResult(ok: false, code: 'CANCELLED'),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_import_progress_strip')), findsNothing);
      },
    );
  });

  group('Unified 3-stage local import progress card', () {
    testWidgets(
      'renders copying -> verifying -> extracting -> initializing -> completed and handles failed/cancelled across EN/ES/ZH',
      (tester) async {
        for (final lang in [AppLanguage.en, AppLanguage.es, AppLanguage.zh]) {
          ModelStoreController.resetDownloadTrackingForTest();
          final strings = AppStrings.fromPreference(lang);
          final importCompleter = Completer<ModelImportResult>();
          final bridge = _CompleterBridge(
            engineStatus: const EngineStatus(
              ready: true,
              modelName: 'existing.qtts',
              modelSourceKey: 'private_files',
            ),
            appLanguage: lang.name,
          )
            ..remoteCatalogJson = _catalogJson
            ..importFileCompleter = importCompleter;
          final langCtrl = AppLanguageController(lang);
          addTearDown(langCtrl.dispose);

          await tester.pumpWidget(
            MaterialApp(
              key: ValueKey('unified_card_${lang.name}'),
              home: AppLanguageScope(
                controller: langCtrl,
                child: Scaffold(
                  body: ModelSelectionPage(
                    bridge: bridge,
                    palette: MorandiPalette.slateMist,
                    guide: _sm8750Guide,
                    engineStatus: bridge.engineStatus,
                    onboarding: false,
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          await tester.tap(find.byKey(const Key('model_manage_import_file_btn')));
          await tester.pump();
          final sid = bridge.lastImportFileSessionId!;

          // Bottom import buttons replaced by 3-stage card.
          expect(find.byKey(const Key('model_manage_import_file_btn')), findsNothing);
          expect(find.byKey(const Key('model_manage_import_btn')), findsNothing);
          expect(find.byKey(const Key('model_import_progress_strip')), findsOneWidget);
          expect(find.byKey(const Key('model_import_stage_bar')), findsOneWidget);
          expect(find.byKey(const Key('model_import_progress_bar')), findsOneWidget);
          expect(find.byKey(const Key('model_cancel_import_btn')), findsOneWidget);

          // Copying stage with multi-file counter & byte pair.
          bridge.downloadProgressController.add(
            ModelDownloadProgress(
              state: 'copying',
              downloadedBytes: 1240 * 1024 * 1024,
              totalBytes: 2048 * 1024 * 1024,
              progress: 0.61,
              source: 'local_import',
              sessionId: sid,
              currentFileIndex: 1,
              totalFiles: 2,
              seq: 1,
            ),
          );
          await tester.pump();
          expect(
            find.text('${strings.modelImportCopyingLabel} · 1/2'),
            findsOneWidget,
          );
          expect(find.text('61%'), findsOneWidget);
          expect(find.byKey(const Key('model_import_progress_bytes')), findsOneWidget);
          expect(find.byKey(const Key('model_cancel_import_btn')), findsOneWidget);
          expect(tester.takeException(), isNull);

          // Verifying stage still shows cancel button.
          bridge.downloadProgressController.add(
            ModelDownloadProgress(
              state: 'verifying',
              progress: 0.65,
              source: 'local_import',
              sessionId: sid,
              currentFileIndex: 1,
              totalFiles: 2,
              seq: 2,
            ),
          );
          await tester.pump();
          expect(
            find.text('${strings.modelImportVerifyingLabel} · 1/2'),
            findsOneWidget,
          );
          expect(find.byKey(const Key('model_cancel_import_btn')), findsOneWidget);

          // Extracting stage still shows cancel button.
          bridge.downloadProgressController.add(
            ModelDownloadProgress(
              state: 'extracting',
              downloadedBytes: 1700 * 1024 * 1024,
              totalBytes: 2048 * 1024 * 1024,
              progress: 0.83,
              source: 'local_import',
              sessionId: sid,
              currentFileIndex: 2,
              totalFiles: 2,
              seq: 3,
            ),
          );
          await tester.pump();
          await tester.pump();
          expect(
            find.text('${strings.modelImportInstallingLabel} · 2/2'),
            findsOneWidget,
          );
          expect(find.byKey(const Key('model_cancel_import_btn')), findsOneWidget);

          // Initializing stage hides cancel button.
          bridge.downloadProgressController.add(
            ModelDownloadProgress(
              state: 'initializing',
              progress: 1.0,
              source: 'local_import',
              sessionId: sid,
              currentFileIndex: 2,
              totalFiles: 2,
              seq: 4,
            ),
          );
          await tester.pump();
          await tester.pump();
          expect(
            find.text('${strings.modelImportInitializingLabel} · 2/2'),
            findsOneWidget,
          );
          expect(find.byKey(const Key('model_cancel_import_btn')), findsNothing);
          expect(tester.takeException(), isNull);

          // Complete cleanly.
          importCompleter.complete(
            const ModelImportResult(
              ok: true,
              code: 'OK',
              importedFiles: ['m1.bbpack', 'm2.bbpack'],
              initialized: true,
            ),
          );
          await tester.pumpAndSettle();
          expect(find.byKey(const Key('model_import_progress_strip')), findsNothing);
          expect(find.byKey(const Key('model_manage_import_file_btn')), findsOneWidget);
          expect(tester.takeException(), isNull);
        }
      },
    );

    testWidgets('local import shows error snackbar on failure and stays quiet on cancel', (
      tester,
    ) async {
      final bridge = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'existing.qtts',
          modelSourceKey: 'private_files',
        ),
      );
      final lang = AppLanguageController(AppLanguage.zh);
      addTearDown(lang.dispose);

      await tester.pumpWidget(
        MaterialApp(
          home: AppLanguageScope(
            controller: lang,
            child: Scaffold(
              body: ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.slateMist,
                guide: _sm8750Guide,
                engineStatus: bridge.engineStatus,
                onboarding: false,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      bridge.importModelFileResult = const ModelImportResult(
        ok: false,
        code: 'CANCELLED',
      );
      await tester.tap(find.byKey(const Key('model_manage_import_file_btn')));
      await tester.pumpAndSettle();
      expect(find.byType(SnackBar), findsNothing);

      bridge.importModelFileResult = const ModelImportResult(
        ok: false,
        code: 'SHA256_MISMATCH',
      );
      await tester.tap(find.byKey(const Key('model_manage_import_file_btn')));
      await tester.pumpAndSettle();
      expect(find.textContaining('SHA-256'), findsOneWidget);
    });
  });

  group('Single-file primary and folder secondary local import entries', () {
    testWidgets(
      'onboarding local tab exposes importModelFile primary CTA and importModelFolder secondary button',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: const EngineStatus(ready: false),
          deviceModelGuideInfo: _sm8750Guide,
        )..remoteCatalogJson = _catalogJson;
        final lang = AppLanguageController(AppLanguage.zh);
        addTearDown(lang.dispose);

        await tester.pumpWidget(
          MaterialApp(
            home: AppLanguageScope(
              controller: lang,
              child: Scaffold(
                body: ModelSelectionPage(
                  bridge: bridge,
                  palette: MorandiPalette.defaultSurface,
                  guide: _sm8750Guide,
                  engineStatus: const EngineStatus(ready: false),
                  onboarding: true,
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
        expect(bridge.importModelFileCalls, 1);
        expect(bridge.importModelFolderCalls, 0);

        await tester.tap(find.byKey(const Key('model_import_folder_secondary_btn')));
        await tester.pumpAndSettle();
        expect(bridge.importModelFileCalls, 1);
        expect(bridge.importModelFolderCalls, 1);
      },
    );

    testWidgets(
      'manage footer exposes importModelFile primary and importModelFolder secondary entries',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'existing.qtts',
            modelSourceKey: 'private_files',
          ),
          deviceModelGuideInfo: _sm8750Guide,
        )..remoteCatalogJson = _catalogJson;
        final lang = AppLanguageController(AppLanguage.zh);
        addTearDown(lang.dispose);

        await tester.pumpWidget(
          MaterialApp(
            home: AppLanguageScope(
              controller: lang,
              child: Scaffold(
                body: ModelSelectionPage(
                  bridge: bridge,
                  palette: MorandiPalette.defaultSurface,
                  guide: _sm8750Guide,
                  engineStatus: bridge.engineStatus,
                  onboarding: false,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('model_manage_import_file_btn')));
        await tester.pumpAndSettle();
        expect(bridge.importModelFileCalls, 1);
        expect(bridge.importModelFolderCalls, 0);

        await tester.tap(find.byKey(const Key('model_manage_import_btn')));
        await tester.pumpAndSettle();
        expect(bridge.importModelFileCalls, 1);
        expect(bridge.importModelFolderCalls, 1);
      },
    );
  });

  group('Palette transition decoupling', () {
    testWidgets(
      'BraunVoiceHome keeps no changing ValueKey above Scaffold/ModelSelectionPage and preserves State across palette transitions',
      (tester) async {
        final onboardingBridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(ready: false),
          voices: const [],
          deviceModelGuideInfo: _sm8750Guide,
          appLanguage: 'zh',
        )..remoteCatalogJson = _catalogJson;

        await tester.pumpWidget(
          BellbirdApp(bridge: onboardingBridge, roleApi: FakeRoles()),
        );
        await tester.pumpAndSettle();

        expect(find.byType(ModelSelectionPage), findsOneWidget);
        expect(
          find.byWidgetPredicate(
            (w) => w is TweenAnimationBuilder<MorandiPalette>,
          ),
          findsNothing,
        );
        expect(
          find.ancestor(
            of: find.byType(ModelSelectionPage),
            matching: find.byWidgetPredicate((w) => w.key is ValueKey<String>),
          ),
          findsNothing,
        );

        final readyBridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'voxcpm2.qtts',
            modelSourceKey: 'private_files',
            htpActive: true,
          ),
          voices: FakeVoicePlatformBridge.sampleSpeakers(),
          defaultVoiceId: 'speaker_warm',
          appLanguage: 'zh',
          autoPlay: false,
        );
        await tester.pumpWidget(
          BellbirdApp(
            key: const ValueKey('ready_palette_test'),
            bridge: readyBridge,
            roleApi: FakeRoles(),
          ),
        );
        await tester.pumpAndSettle();

        final scaffoldBefore = tester.state(find.byType(Scaffold));
        final readerBefore = tester.state(find.byType(ReadingWindow));
        final bgBefore = tester
            .widget<Scaffold>(find.byType(Scaffold))
            .backgroundColor;
        expect(find.text('温润女播音'), findsOneWidget);

        // High-velocity fling switches voice and animates MorandiPalette.
        await tester.fling(
          find.byType(ReadingWindow),
          const Offset(-400, 0),
          1000,
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 120));
        await tester.pumpAndSettle();

        expect(find.text('沉稳男旁白'), findsOneWidget);
        final bgAfter = tester
            .widget<Scaffold>(find.byType(Scaffold))
            .backgroundColor;
        expect(bgAfter, isNot(equals(bgBefore)));
        expect(tester.state(find.byType(Scaffold)), same(scaffoldBefore));
        expect(tester.state(find.byType(ReadingWindow)), same(readerBefore));
      },
    );

    testWidgets(
      'PaletteTransitionScope epoch bump preserves mounted ModelSelectionPage State and active download progress',
      (tester) async {
        final downloadCompleter = Completer<ModelTransferResult>();
        final bridge = _CompleterBridge(
          engineStatus: const EngineStatus(ready: false),
        )
          ..remoteCatalogJson = _catalogJson
          ..downloadCompleter = downloadCompleter;
        final store = ModelStoreController(
          bridge: bridge,
          guide: _sm8750Guide,
          engineStatus: const EngineStatus(ready: false),
        )..start();
        addTearDown(store.dispose);
        final lang = AppLanguageController(AppLanguage.zh);
        addTearDown(lang.dispose);

        Widget buildWithEpoch({
          required String epoch,
          required MorandiPalette from,
          required MorandiPalette target,
        }) {
          return AppLanguageScope(
            controller: lang,
            child: MaterialApp(
              home: PaletteTransitionScope(
                fromPalette: from,
                targetPalette: target,
                epoch: epoch,
                builder: (context, pal) => Scaffold(
                  backgroundColor: pal.surfaceBottom,
                  body: ModelSelectionPage(
                    bridge: bridge,
                    store: store,
                    palette: pal,
                    guide: _sm8750Guide,
                    engineStatus: const EngineStatus(ready: false),
                    onboarding: true,
                  ),
                ),
              ),
            ),
          );
        }

        await tester.pumpWidget(
          buildWithEpoch(
            epoch: 'tts_0',
            from: MorandiPalette.defaultSurface,
            target: MorandiPalette.slateMist,
          ),
        );
        await tester.pumpAndSettle();

        final initialState = tester.state(find.byType(ModelSelectionPage));
        final bgBefore = tester
            .widget<Scaffold>(find.byType(Scaffold))
            .backgroundColor;

        await tester.tap(find.byKey(const Key('model_primary_cta')));
        await tester.pump();
        final reqId = bridge.lastDownloadRequestId!;
        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'downloading',
            fileName: 'voxcpm2-v79.bbpack',
            downloadedBytes: 400 * 1024 * 1024,
            totalBytes: 1024 * 1024 * 1024,
            progress: 0.4,
            bytesPerSecond: 12 * 1024 * 1024,
            requestId: reqId,
            seq: 1,
          ),
        );
        await tester.pump();
        expect(find.textContaining('40%'), findsOneWidget);

        // Bump palette epoch and target palette while download is active.
        await tester.pumpWidget(
          buildWithEpoch(
            epoch: 'tts_1',
            from: MorandiPalette.slateMist,
            target: MorandiPalette.sageAsh,
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 500));

        final bgAfter = tester
            .widget<Scaffold>(find.byType(Scaffold))
            .backgroundColor;
        expect(bgAfter, isNot(equals(bgBefore)));
        expect(tester.state(find.byType(ModelSelectionPage)), same(initialState));
        expect(find.textContaining('40%'), findsOneWidget);

        downloadCompleter.complete(
          const ModelTransferResult(ok: false, code: 'CANCELLED'),
        );
        await tester.pumpAndSettle();
      },
    );
  });

  group('Declarative navigation', () {
    testWidgets(
      'onboarding single-file import activation transitions automatically to ready home',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: const EngineStatus(ready: false),
          deviceModelGuideInfo: _sm8750Guide,
          appLanguage: 'zh',
        )..remoteCatalogJson = _catalogJson;

        await tester.pumpWidget(
          BellbirdApp(bridge: bridge, roleApi: FakeRoles()),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsOneWidget);

        await tester.tap(find.byKey(const Key('model_source_local')));
        await tester.pumpAndSettle();

        bridge.importModelFileResult = const ModelImportResult(
          ok: true,
          code: 'OK',
          importedFiles: ['voxcpm2-v79.bbpack'],
          initialized: true,
        );
        bridge.engineStatus = const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:voxcpm2-v79:sig1',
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
      'manage page auto-pops on hot-reload activation (download/import/select) and stays on delete/failure/requiresRestart',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            engineGeneration: 1,
            modelName: 'a.qtts',
            modelSourceKey: 'private_files',
            htpActive: true,
          ),
          voices: FakeVoicePlatformBridge.sampleSpeakers(),
          appLanguage: 'zh',
          autoPlay: false,
        )
          ..remoteCatalogJson = _catalogJson
          ..installedLocalModels = const [
            InstalledLocalModel(
              fileName: 'a.qtts',
              sizeBytes: 1024 * 1024,
              sourceKey: 'private_files',
            ),
            InstalledLocalModel(
              fileName: 'b.qtts',
              sizeBytes: 2 * 1024 * 1024,
              sourceKey: 'private_files',
            ),
            InstalledLocalModel(
              fileName: 'c.qtts',
              sizeBytes: 3 * 1024 * 1024,
              sourceKey: 'private_files',
            ),
          ];

        final store = ModelStoreController(
          bridge: bridge,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
        )..start();
        addTearDown(store.dispose);
        final lang = AppLanguageController(AppLanguage.zh);
        addTearDown(lang.dispose);

        await tester.pumpWidget(
          _wrapPushableHome(
            store: store,
            bridge: bridge,
            langController: lang,
          ),
        );
        await tester.pumpAndSettle();

        // 1. Delete model -> stays on manage page.
        await tester.tap(find.byKey(const Key('open_manage_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('delete_model_btn_c.qtts')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('confirm_delete_model_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
        expect(find.byKey(const Key('installed_model_row_c.qtts')), findsNothing);

        // 2. Failed import -> stays on manage page.
        bridge.importModelFileResult = const ModelImportResult(
          ok: false,
          code: 'INSUFFICIENT_STORAGE',
        );
        await tester.tap(find.byKey(const Key('model_manage_import_file_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsOneWidget);

        // 3. Select with requiresRestart=true -> stays on manage page.
        bridge.selectLocalModelResult = const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'b.qtts',
          initialized: false,
          requiresRestart: true,
        );
        await tester.tap(find.byKey(const Key('installed_model_row_b.qtts')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsOneWidget);

        // 4. Select with hot-reload activation -> pops back to home with snackbar.
        bridge.selectLocalModelResult = const ModelSelectResult(
          ok: true,
          code: 'OK',
          selectedFileName: 'b.qtts',
          initialized: true,
          requiresRestart: false,
        );
        await tester.tap(find.byKey(const Key('installed_model_row_b.qtts')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsNothing);
        expect(find.byKey(const Key('open_manage_btn')), findsOneWidget);

        // 5. Single-file import activation -> pops back to home.
        await tester.tap(find.byKey(const Key('open_manage_btn')));
        await tester.pumpAndSettle();
        bridge.importModelFileResult = const ModelImportResult(
          ok: true,
          code: 'OK',
          importedFiles: ['d.qtts'],
          initialized: true,
        );
        await tester.tap(find.byKey(const Key('model_manage_import_file_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsNothing);

        // 6. Online download activation -> pops back to home.
        await tester.pump(const Duration(seconds: 5));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('open_manage_btn')));
        await tester.pumpAndSettle();
        bridge.downloadModelResult = const ModelTransferResult(
          ok: true,
          code: 'OK',
          fileName: 'voxcpm2-v79.bbpack',
          initialized: true,
          requiresRestart: false,
        );
        await tester.tap(find.byKey(const Key('model_row_voxcpm2')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_primary_cta')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsNothing);
      },
    );
  });

  group('PR 7 Astra review regressions (P1-1..P2-5)', () {
    testWidgets(
      'P1-1: re-entered page B does NOT auto-pop when page A task activates, and non-current page behind BenchmarkPage does NOT pop BenchmarkPage',
      (tester) async {
        final importCompleter = Completer<ModelImportResult>();
        final bridge = _CompleterBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'a.qtts',
            modelSourceKey: 'private_files',
          ),
        )
          ..remoteCatalogJson = _catalogJson
          ..importFileCompleter = importCompleter;
        final store = ModelStoreController(
          bridge: bridge,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
        )..start();
        addTearDown(store.dispose);
        final lang = AppLanguageController(AppLanguage.zh);
        addTearDown(lang.dispose);

        await tester.pumpWidget(
          _wrapPushableHome(
            store: store,
            bridge: bridge,
            langController: lang,
          ),
        );
        await tester.pumpAndSettle();

        // Page A starts single-file import and pops back to home.
        await tester.tap(find.byKey(const Key('open_manage_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_manage_import_file_btn')));
        await tester.pump();
        await tester.tap(find.byKey(const Key('model_selection_back_btn')));
        await tester.pumpAndSettle();

        // Re-enter as Page B (different controller origin).
        await tester.tap(find.byKey(const Key('open_manage_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        expect(find.byKey(const Key('model_selection_page')), findsOneWidget);

        // Page A's import finishes with initialized=true -> Page B MUST stay open.
        importCompleter.complete(
          const ModelImportResult(
            ok: true,
            code: 'OK',
            importedFiles: ['new.qtts'],
            initialized: true,
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsOneWidget);

        // Second check: download finishes while BenchmarkPage sits on top of manage page.
        final downloadCompleter = Completer<ModelTransferResult>();
        bridge.downloadCompleter = downloadCompleter;
        await tester.pump(const Duration(seconds: 5));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_row_voxcpm2')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_primary_cta')));
        await tester.pump();

        // Push BenchmarkPage over ModelSelectionPage.
        final nav = Navigator.of(
          tester.element(find.byKey(const Key('model_selection_page'))),
        );
        unawaited(
          nav.push(
            MaterialPageRoute<void>(
              builder: (_) => AppLanguageScope(
                controller: lang,
                child: BenchmarkPage(
                  bridge: bridge,
                  palette: MorandiPalette.defaultSurface,
                  engineStatus: store.engineStatus,
                  guide: _sm8750Guide,
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        expect(find.byKey(const Key('benchmark_page')), findsOneWidget);

        // Download finishes while BenchmarkPage is top route -> must NOT pop BenchmarkPage!
        downloadCompleter.complete(
          const ModelTransferResult(
            ok: true,
            code: 'OK',
            fileName: 'voxcpm2-v79.bbpack',
            initialized: true,
            requiresRestart: false,
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        expect(find.byKey(const Key('benchmark_page')), findsOneWidget);
      },
    );

    testWidgets(
      'P1-2: import returning ok=true initialized=false after popping back to home syncs fallback engine without success snack',
      (tester) async {
        final importCompleter = Completer<ModelImportResult>();
        final bridge = _CompleterBridge(
          engineStatus: const EngineStatus(
            ready: true,
            engineGeneration: 1,
            modelName: 'model_a.qtts',
            modelSourceKey: 'private_files',
            htpActive: true,
          ),
          appLanguage: 'zh',
        )
          ..voices = [
            VoiceItem.fromJson(const {
              'voice_id': 'voice_a',
              'display_name': '音色 A',
              'language_tag': 'zh-CN',
              'preview_text': 'A',
            }),
          ]
          ..defaultVoiceId = 'voice_a'
          ..importFileCompleter = importCompleter;

        await tester.pumpWidget(
          BellbirdApp(bridge: bridge, roleApi: FakeRoles()),
        );
        await tester.pumpAndSettle();
        expect(find.text('音色 A'), findsOneWidget);

        // Open manage page, start import, then pop back to home.
        await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_manage_import_file_btn')));
        await tester.pump();
        await tester.tap(find.byKey(const Key('model_selection_back_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('model_selection_page')), findsNothing);

        // Native import succeeds on disk, fails hot-reload, and falls back to model_c.
        bridge.engineStatus = const EngineStatus(
          ready: true,
          engineGeneration: 2,
          modelName: 'model_c.qtts',
          modelSourceKey: 'private_files',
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
        importCompleter.complete(
          const ModelImportResult(
            ok: true,
            code: 'OK',
            importedFiles: ['new.qtts'],
            initialized: false,
            requiresRestart: true,
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('音色 C'), findsOneWidget);
        expect(find.text('已导入 1 个模型'), findsNothing);
      },
    );

    test(
      'P2-1: disposed page A does not burn dedup claim before page B terminal, and distinct bridges do not suppress each other',
      () async {
        final bridge1 = _CompleterBridge(
          engineStatus: const EngineStatus(ready: false),
        );
        final importCompleter = Completer<ModelImportResult>();
        bridge1.importFileCompleter = importCompleter;

        var readyB = 0;
        final storeA = ModelStoreController(
          bridge: bridge1,
          guide: _sm8750Guide,
          onModelActivated: () async {},
        )..start();
        final storeB = ModelStoreController(
          bridge: bridge1,
          guide: _sm8750Guide,
          onModelActivated: () async => readyB++,
        )..start();

        final futA = storeA.importFromFile();
        final sid = bridge1.lastImportFileSessionId!;
        // Dispose page A before its delayed future finishes.
        storeA.dispose();
        importCompleter.complete(
          const ModelImportResult(
            ok: true,
            code: 'OK',
            importedFiles: ['m.qtts'],
            initialized: true,
          ),
        );
        await futA;

        // Page B receives the terminal event for the same session -> MUST still fire once.
        bridge1.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'completed',
            progress: 1.0,
            source: 'local_import',
            sessionId: sid,
            importedCount: 1,
            seq: 5,
            code: 'OK',
            initialized: true,
          ),
        );
        await pumpEventQueue();
        expect(readyB, 1);
        storeB.dispose();

        // Distinct bridges reusing requestId=777 must NOT suppress each other.
        final bridgeX = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(ready: false),
        );
        final bridgeY = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(ready: false),
        );
        var readyX = 0;
        var readyY = 0;
        final storeX = ModelStoreController(
          bridge: bridgeX,
          guide: _sm8750Guide,
          onModelActivated: () async => readyX++,
        )..start();
        final storeY = ModelStoreController(
          bridge: bridgeY,
          guide: _sm8750Guide,
          onModelActivated: () async => readyY++,
        )..start();

        bridgeX.downloadProgressController.add(
          const ModelDownloadProgress(
            state: 'completed',
            fileName: 'x.bbpack',
            progress: 1.0,
            requestId: 777,
            seq: 1,
            code: 'OK',
            initialized: true,
          ),
        );
        bridgeY.downloadProgressController.add(
          const ModelDownloadProgress(
            state: 'completed',
            fileName: 'y.bbpack',
            progress: 1.0,
            requestId: 777,
            seq: 1,
            code: 'OK',
            initialized: true,
          ),
        );
        await pumpEventQueue();
        expect(readyX, 1);
        expect(readyY, 1);
        storeX.dispose();
        storeY.dispose();
      },
    );

    test(
      'P2-2: notifyEngineChanged triggers onModelReady exactly once for standalone controller and once for shared store',
      () async {
        final bridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(ready: true, modelName: 'a.qtts'),
        );
        var standaloneReady = 0;
        final standalone = ModelSelectionController(
          bridge: bridge,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
          onboarding: false,
          onModelReady: () async => standaloneReady++,
        )..start();
        await standalone.notifyEngineChanged();
        expect(standaloneReady, 1);
        standalone.dispose();

        var homeRechecks = 0;
        final shared = ModelStoreController(
          bridge: bridge,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
          onEngineStateChanged: () async => homeRechecks++,
        )..start();
        final pageA = ModelSelectionController(
          bridge: bridge,
          store: shared,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
          onboarding: false,
        )..start();
        final pageB = ModelSelectionController(
          bridge: bridge,
          store: shared,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
          onboarding: false,
        )..start();
        await pageA.notifyEngineChanged();
        expect(homeRechecks, 1);
        pageA.dispose();
        pageB.dispose();
        shared.dispose();
      },
    );

    test(
      'P2-3: selectInstalledModel from old bridge is dropped after updateBridge, and updateEngineStatus blocks stale refreshEngineStatus',
      () async {
        final selectCompleter = Completer<ModelSelectResult>();
        final engineCompleter = Completer<EngineStatus>();
        final bridgeA = _ControlledSelectBridge(
          engineStatus: const EngineStatus(ready: true, modelName: 'a.qtts'),
          selectCompleter: selectCompleter,
          engineCompleter: engineCompleter,
        );
        final bridgeB = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            engineGeneration: 2,
            modelName: 'b.qtts',
          ),
        );
        var engineChanges = 0;
        final feedbacks = <ModelFeedback>[];
        final store = ModelStoreController(
          bridge: bridgeA,
          guide: _sm8750Guide,
          engineStatus: bridgeA.engineStatus,
          onEngineStateChanged: () async => engineChanges++,
        )
          ..addFeedbackListener(feedbacks.add)
          ..start();

        // Start selectInstalledModel on bridgeA, then switch to bridgeB.
        final selectFut = store.selectInstalledModel('a.qtts');
        store.updateBridge(bridgeB);
        selectCompleter.complete(
          const ModelSelectResult(
            ok: true,
            code: 'OK',
            selectedFileName: 'a.qtts',
            initialized: true,
          ),
        );
        expect(await selectFut, isNull);
        expect(engineChanges, 0);
        expect(feedbacks, isEmpty);

        // Start slow refreshEngineStatus on bridgeA2, push newer status, resolve stale refresh.
        final staleRefreshCompleter = Completer<EngineStatus>();
        final bridgeC = _ControlledSelectBridge(
          engineStatus: const EngineStatus(ready: true, modelName: 'old.qtts'),
          engineCompleter: staleRefreshCompleter,
        );
        final store2 = ModelStoreController(
          bridge: bridgeC,
          guide: _sm8750Guide,
          engineStatus: const EngineStatus(ready: true, modelName: 'old.qtts'),
        )..start();
        final refreshFut = store2.refreshEngineStatus();
        store2.updateEngineStatus(
          const EngineStatus(
            ready: true,
            engineGeneration: 9,
            modelName: 'new_pushed.qtts',
          ),
        );
        staleRefreshCompleter.complete(
          const EngineStatus(
            ready: true,
            engineGeneration: 1,
            modelName: 'stale_from_refresh.qtts',
          ),
        );
        await refreshFut;
        expect(store2.engineStatus.modelName, 'new_pushed.qtts');
        store.dispose();
        store2.dispose();
      },
    );

    test(
      'P2-4: owned local import terminal advances seq immediately and deduplicates replayed terminal feedback',
      () async {
        final importCompleter = Completer<ModelImportResult>();
        final bridge = _CompleterBridge(
          engineStatus: const EngineStatus(ready: true, modelName: 'a.qtts'),
        )..importFileCompleter = importCompleter;
        final feedbacks = <ModelFeedback>[];
        final store = ModelStoreController(
          bridge: bridge,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
        )
          ..addFeedbackListener(feedbacks.add)
          ..start();

        final fut = store.importFromFile();
        final sid = bridge.lastImportFileSessionId!;
        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'copying',
            progress: 0.5,
            source: 'local_import',
            sessionId: sid,
            seq: 8,
          ),
        );
        await pumpEventQueue();
        expect(store.importing, isTrue);

        // Terminal seq=10 arrives while Future is still running.
        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'completed',
            progress: 1.0,
            source: 'local_import',
            sessionId: sid,
            importedCount: 1,
            seq: 10,
            code: 'OK',
            initialized: true,
          ),
        );
        await pumpEventQueue();

        // Future finishes and clears active transfer.
        importCompleter.complete(
          const ModelImportResult(
            ok: true,
            code: 'OK',
            importedFiles: ['m.qtts'],
            initialized: true,
          ),
        );
        await fut;
        await pumpEventQueue();
        expect(store.importing, isFalse);
        expect(feedbacks.length, 1);

        // Late lower-seq progress (seq=9 < terminal seq=10) must NOT resurrect busy state.
        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'copying',
            progress: 0.6,
            source: 'local_import',
            sessionId: sid,
            seq: 9,
          ),
        );
        await pumpEventQueue();
        expect(store.activeTransfer, isNull);
        expect(store.importing, isFalse);

        // Replayed terminal with higher seq must NOT emit duplicate feedback.
        bridge.downloadProgressController.add(
          ModelDownloadProgress(
            state: 'completed',
            progress: 1.0,
            source: 'local_import',
            sessionId: sid,
            importedCount: 1,
            seq: 11,
            code: 'OK',
            initialized: true,
          ),
        );
        await pumpEventQueue();
        expect(store.activeTransfer, isNull);
        expect(store.importing, isFalse);
        expect(feedbacks.length, 1);
        store.dispose();
      },
    );

    testWidgets(
      'P2-5: local import handles real-channel fromMap events omitting byte fields and hides byte telemetry',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(ready: false),
        );
        final store = ModelStoreController(
          bridge: bridge,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
        )..start();
        addTearDown(store.dispose);

        // File 1 reports byte counts.
        bridge.downloadProgressController.add(
          const ModelDownloadProgress(
            state: 'copying',
            downloadedBytes: 500 * 1024 * 1024,
            totalBytes: 1000 * 1024 * 1024,
            progress: 0.5,
            source: 'local_import',
            sessionId: 'imp_bytes_test',
            currentFileIndex: 1,
            totalFiles: 2,
            seq: 1,
          ),
        );
        await tester.pump();
        expect(store.activeTransfer!.processedBytes, 500 * 1024 * 1024);
        expect(store.activeTransfer!.totalBytes, 1000 * 1024 * 1024);

        // File 2 arrives via real-channel wire map omitting byte fields completely (0 / -1).
        bridge.downloadProgressController.add(
          ModelDownloadProgress.fromMap({
            'state': 'copying',
            'progress': 0.2,
            'source': 'local_import',
            'sessionId': 'imp_bytes_test',
            'currentFileIndex': 2,
            'totalFiles': 2,
            'seq': 2,
          }),
        );
        await tester.pump();
        final transfer = store.activeTransfer!;
        expect(transfer.currentFileIndex, 2);
        expect(transfer.processedBytes, -1);
        expect(transfer.totalBytes, -1);
        expect(transfer.progress, closeTo(0.2, 0.001));

        final lang = AppLanguageController(AppLanguage.zh);
        addTearDown(lang.dispose);
        await tester.pumpWidget(
          MaterialApp(
            home: AppLanguageScope(
              controller: lang,
              child: Scaffold(
                body: ModelTransferProgressFooter(
                  isLocalImport: transfer.isLocalImport,
                  stage: transfer.stage,
                  lastActiveStep: transfer.lastActiveStep,
                  progress: transfer.progress,
                  processedBytes: transfer.processedBytes,
                  totalBytes: transfer.totalBytes,
                  bytesPerSecond: transfer.bytesPerSecond,
                  currentFileIndex: transfer.currentFileIndex,
                  totalFiles: transfer.totalFiles,
                  cancelling: transfer.cancelling,
                  pal: MorandiPalette.defaultSurface,
                  hairline: Colors.white24,
                  onCancel: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        expect(find.text('20%'), findsOneWidget);
        expect(find.byKey(const Key('model_import_progress_bytes')), findsNothing);
      },
    );

    test(
      'P2-2 refcount: two controllers sharing a store and identical onModelReady invoke it once per event and keep working after first disposes',
      () async {
        final bridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(ready: true, modelName: 'a.qtts'),
        );
        final shared = ModelStoreController(
          bridge: bridge,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
        )..start();

        var readyCalls = 0;
        Future<void> sharedOnModelReady() async {
          readyCalls++;
        }

        final pageA = ModelSelectionController(
          bridge: bridge,
          store: shared,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
          onboarding: false,
          onModelReady: sharedOnModelReady,
        )..start();
        final pageB = ModelSelectionController(
          bridge: bridge,
          store: shared,
          guide: _sm8750Guide,
          engineStatus: bridge.engineStatus,
          onboarding: false,
          onModelReady: sharedOnModelReady,
        )..start();

        await pageA.notifyEngineChanged();
        expect(readyCalls, 1);

        // Disposing pageA must decrement refcount from 2 -> 1 without dropping pageB.
        pageA.dispose();
        await pageB.notifyEngineChanged();
        expect(readyCalls, 2);

        pageB.dispose();
        await shared.notifyEngineChanged();
        expect(readyCalls, 2);
        shared.dispose();
      },
    );

    test(
      'P2-3 updateStore hydrates installed/benchmarks/guide for new store and null fallback, and isolates delayed deleteInstalledModel from old store',
      () async {
        final deleteCompleter = Completer<ModelDeleteResult>();
        final bridgeA = _ControlledDeleteBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'shared.qtts',
            modelSourceKey: 'private_files',
          ),
          deleteCompleter: deleteCompleter,
        )..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'shared.qtts',
            sizeBytes: 1024,
            sourceKey: 'private_files',
          ),
        ];

        final benchB = const ModelBenchmarkRecord(
          modelKey: 'private_files:shared.qtts',
          modelName: 'shared.qtts',
          modelSourceKey: 'private_files',
          rtf: 0.55,
          testedAtMs: 2000,
        );
        final bridgeB = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'shared.qtts',
            modelSourceKey: 'private_files',
          ),
          deviceModelGuideInfo: _sm8750Guide,
        )
          ..installedLocalModels = const [
            InstalledLocalModel(
              fileName: 'shared.qtts',
              sizeBytes: 2048,
              sourceKey: 'private_files',
            ),
            InstalledLocalModel(
              fileName: 'extra_b.qtts',
              sizeBytes: 4096,
              sourceKey: 'private_files',
            ),
          ]
          ..modelBenchmarks = {
            ModelBenchmarkRecord.recordKey('private_files', 'shared.qtts'): benchB,
          };

        final bridgeNull = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'null_model.qtts',
            modelSourceKey: 'private_files',
          ),
          deviceModelGuideInfo: _sm8750Guide,
        )..installedLocalModels = const [
          InstalledLocalModel(
            fileName: 'null_model.qtts',
            sizeBytes: 8192,
            sourceKey: 'private_files',
          ),
        ];

        final storeA = ModelStoreController(
          bridge: bridgeA,
          guide: DeviceModelGuideInfo.fallback(),
          engineStatus: bridgeA.engineStatus,
        )..start();
        final storeB = ModelStoreController(
          bridge: bridgeB,
          guide: DeviceModelGuideInfo.fallback(),
          engineStatus: bridgeB.engineStatus,
        )..start();

        final controller = ModelSelectionController(
          bridge: bridgeA,
          store: storeA,
          guide: DeviceModelGuideInfo.fallback(),
          engineStatus: bridgeA.engineStatus,
          onboarding: false,
        )..start();
        await pumpEventQueue();
        expect(controller.selectedLocalFileName, 'shared.qtts');

        // Start delete on storeA (hangs on deleteCompleter).
        final deleteFut = controller.deleteInstalledModel(
          const InstalledLocalModel(
            fileName: 'shared.qtts',
            sizeBytes: 1024,
            sourceKey: 'private_files',
          ),
        );

        // Switch to unhydrated storeB -> must load installedLocal, benchmarks, and guide.
        controller.updateStore(
          storeB,
          bridge: bridgeB,
          guide: DeviceModelGuideInfo.fallback(),
          engineStatus: bridgeB.engineStatus,
        );
        await pumpEventQueue();
        expect(
          controller.installedLocal.map((m) => m.fileName),
          ['shared.qtts', 'extra_b.qtts'],
        );
        expect(
          controller
              .benchmarkForModel(
                sourceKey: 'private_files',
                modelName: 'shared.qtts',
              )
              ?.rtf,
          0.55,
        );
        expect(controller.guide.displaySocCode, 'SM8750');
        expect(controller.selectedLocalFileName, 'shared.qtts');

        // Delayed delete from storeA completes -> must NOT clear storeB's same-named selection.
        deleteCompleter.complete(const ModelDeleteResult(ok: true, code: 'OK'));
        await deleteFut;
        await pumpEventQueue();
        expect(controller.selectedLocalFileName, 'shared.qtts');

        // Switch back to null (creates owned internal store) -> must hydrate cleanly.
        controller.updateStore(
          null,
          bridge: bridgeNull,
          guide: DeviceModelGuideInfo.fallback(),
          engineStatus: bridgeNull.engineStatus,
        );
        await pumpEventQueue();
        expect(controller.installedLocal.map((m) => m.fileName), ['null_model.qtts']);
        expect(controller.selectedLocalFileName, 'null_model.qtts');
        expect(controller.guide.displaySocCode, 'SM8750');

        controller.dispose();
        storeA.dispose();
        storeB.dispose();
      },
    );
  });
}

class _ControlledDeleteBridge extends FakeVoicePlatformBridge {
  _ControlledDeleteBridge({
    required super.engineStatus,
    required this.deleteCompleter,
  });

  final Completer<ModelDeleteResult> deleteCompleter;

  @override
  Future<ModelDeleteResult> deleteLocalModel({required String fileName}) {
    deletedLocalModels.add(fileName);
    return deleteCompleter.future;
  }
}

class _ControlledSelectBridge extends FakeVoicePlatformBridge {
  _ControlledSelectBridge({
    required super.engineStatus,
    this.selectCompleter,
    this.engineCompleter,
  });

  final Completer<ModelSelectResult>? selectCompleter;
  final Completer<EngineStatus>? engineCompleter;

  @override
  Future<ModelSelectResult> selectLocalModel({required String fileName}) {
    selectedLocalModels.add(fileName);
    final pending = selectCompleter;
    if (pending != null) return pending.future;
    return super.selectLocalModel(fileName: fileName);
  }

  @override
  Future<EngineStatus> getEngineStatus() {
    final pending = engineCompleter;
    if (pending != null) return pending.future;
    return super.getEngineStatus();
  }
}
