import 'dart:async';

import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/core/platform/models/model_benchmark.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/diagnostics/benchmark_page.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/design/braun_linear_scale.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/features/diagnostics/benchmark_widgets.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

Widget _wrapZh(Widget child) => MaterialApp(
  locale: const Locale('zh', 'CN'),
  supportedLocales: AppStrings.supportedLocales,
  localizationsDelegates: AppStrings.localizationsDelegates,
  home: child,
);

void main() {
  group('ModelBenchmark unit tests', () {
    test('BenchmarkTier.fromRtf respects exact 0.8 / 1.0 thresholds', () {
      expect(BenchmarkTier.fromRtf(0.799), BenchmarkTier.smooth);
      expect(BenchmarkTier.fromRtf(0.8), BenchmarkTier.marginal);
      expect(BenchmarkTier.fromRtf(1.0), BenchmarkTier.marginal);
      expect(BenchmarkTier.fromRtf(1.001), BenchmarkTier.slow);
    });

    test('ModelBenchmarkRecord.tryFromMap rejects malformed/non-finite entries', () {
      expect(ModelBenchmarkRecord.tryFromMap(null), isNull);
      expect(ModelBenchmarkRecord.tryFromMap({'modelName': '', 'rtf': 0.5}), isNull);
      expect(ModelBenchmarkRecord.tryFromMap({'modelName': 'a.qtts', 'rtf': 0}), isNull);
      expect(ModelBenchmarkRecord.tryFromMap({'modelName': 'a.qtts', 'rtf': -0.4}), isNull);
      expect(ModelBenchmarkRecord.tryFromMap({'modelName': 'a.qtts', 'rtf': double.nan}), isNull);
      expect(
        ModelBenchmarkRecord.tryFromMap({'modelName': 'a.qtts', 'rtf': double.infinity}),
        isNull,
      );
      expect(
        ModelBenchmarkRecord.tryFromMap({
          'modelName': 'a.qtts',
          'rtf': 0.625,
          'htpActive': 'false',
        }),
        isNull,
      );
      expect(
        ModelBenchmarkRecord.tryFromMap({
          'modelName': 'a.qtts',
          'rtf': 0.625,
          'firstPcmMs': -5,
        }),
        isNull,
      );
      expect(
        ModelBenchmarkRecord.tryFromMap({
          'modelKey': 'companion_pack:a.qtts',
          'modelName': 'a.qtts',
          'modelSourceKey': 'private_files',
          'rtf': 0.625,
        }),
        isNull,
      );
      expect(
        ModelBenchmarkRecord.tryFromMap({
          'modelKey': 123,
          'modelName': 'a.qtts',
          'modelSourceKey': 'private_files',
          'rtf': 0.625,
        }),
        isNull,
      );

      final nonStringCode = ModelBenchmarkRunResult.fromMap({
        'ok': false,
        'code': 404,
      });
      expect(nonStringCode.ok, isFalse);
      expect(nonStringCode.code, isNull);
      expect(nonStringCode.record, isNull);

      final valid = ModelBenchmarkRecord.tryFromMap({
        'modelName': 'voxcpm2.qtts',
        'modelSourceKey': 'private_files',
        'rtf': 0.625,
        'firstPcmMs': 410,
        'htpActive': null,
        'chipCode': 'SM8750',
        'hexagonArch': 'v79',
        'testedAtMs': 1700000000000,
      });
      expect(valid, isNotNull);
      expect(valid!.modelKey, 'private_files:voxcpm2.qtts');
      expect(valid.htpActive, isNull);
      expect(valid.tier, BenchmarkTier.smooth);
      final zhSummary = valid.formatCopySummary(isZh: true);
      expect(zhSummary, contains('voxcpm2.qtts'));
      expect(zhSummary, contains('SM8750 v79'));
      expect(zhSummary, contains('0.625'));
      expect(zhSummary, contains('未知'));
      expect(zhSummary, isNot(contains('CPU')));
    });
  });

  group('BenchmarkPage widget tests', () {
    testWidgets(
      'Idle state renders RTF definition, 0.8/1.0 criteria, active model, and no banned baselines',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'VoxCPM2-v79.qtts',
            modelSourceKey: 'private_files',
            htpActive: true,
          ),
        );

        await tester.pumpWidget(
          _wrapZh(
            BenchmarkPage(
              bridge: bridge,
              palette: MorandiPalette.defaultSurface,
              engineStatus: bridge.engineStatus,
              guide: bridge.deviceModelGuideInfo,
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('benchmark_page')), findsOneWidget);
        expect(find.text('不服跑个分'), findsOneWidget);
        expect(find.text('SM8750 · v79'), findsOneWidget);
        expect(find.text('VoxCPM2-v79.qtts'), findsOneWidget);
        expect(find.text('测试该模型在本机的速度'), findsOneWidget);
        expect(find.textContaining('RTF（实时率）'), findsOneWidget);
        expect(find.text('< 0.8'), findsOneWidget);
        expect(find.text('0.8 – 1.0'), findsOneWidget);
        expect(find.text('> 1.0'), findsOneWidget);

        // Strictly v4 functionalist discipline.
        expect(find.textContaining('K60'), findsNothing);
        expect(find.textContaining('CPU 基线'), findsNothing);
        expect(find.textContaining('建议档位'), findsNothing);
        expect(find.textContaining('已适配'), findsNothing);
      },
    );

    testWidgets(
      'Running benchmark renders verdict, RTF, TTFA, unknown backend without CPU, and copies summary',
      (tester) async {
        String? copiedText;
        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          (call) async {
            if (call.method == 'Clipboard.setData') {
              copiedText = (call.arguments as Map)['text'] as String?;
            }
            return null;
          },
        );
        addTearDown(() {
          tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
            SystemChannels.platform,
            null,
          );
        });

        final completer = Completer<ModelBenchmarkRunResult>();
        final bridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'VoxCPM2-v79.qtts',
            modelSourceKey: 'private_files',
            htpActive: null,
          ),
        )..onRunModelBenchmark = () => completer.future;

        await tester.pumpWidget(
          _wrapZh(
            BenchmarkPage(
              bridge: bridge,
              palette: MorandiPalette.defaultSurface,
              engineStatus: bridge.engineStatus,
              guide: bridge.deviceModelGuideInfo,
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('benchmark_start_btn')));
        await tester.pump();
        expect(find.text('正在测试…'), findsOneWidget);
        expect(bridge.runModelBenchmarkCalls, 1);

        // Second tap while busy must not trigger a concurrent run.
        await tester.tap(find.byKey(const Key('benchmark_start_btn')));
        await tester.pump();
        expect(bridge.runModelBenchmarkCalls, 1);

        completer.complete(
          const ModelBenchmarkRunResult(
            ok: true,
            code: 'OK',
            record: ModelBenchmarkRecord(
              modelKey: 'private_files:VoxCPM2-v79.qtts',
              modelName: 'VoxCPM2-v79.qtts',
              modelSourceKey: 'private_files',
              rtf: 0.625,
              firstPcmMs: 388,
              htpActive: null,
              chipCode: 'SM8750',
              hexagonArch: 'v79',
              testedAtMs: 1700000000000,
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('benchmark_verdict_text')), findsOneWidget);
        expect(find.text('RTF 0.625'), findsOneWidget);
        expect(find.text('388 ms'), findsOneWidget);

        final backendRow = find.byKey(const Key('benchmark_backend_row'));
        expect(find.descendant(of: backendRow, matching: find.text('未知')), findsOneWidget);
        expect(find.descendant(of: backendRow, matching: find.textContaining('CPU')), findsNothing);

        await tester.tap(find.byKey(const Key('benchmark_copy_btn')));
        await tester.pumpAndSettle();
        expect(copiedText, isNotNull);
        expect(copiedText, contains('VoxCPM2-v79.qtts'));
        expect(copiedText, contains('SM8750'));
        expect(copiedText, contains('0.625'));
      },
    );

    testWidgets(
      'ModelSelectionPage manage mode shows 跑分 › then refreshes to RTF 0.625 › after benchmark',
      (tester) async {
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

        await tester.pumpWidget(
          _wrapZh(
            Builder(
              builder: (ctx) => ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.defaultSurface,
                guide: const DeviceModelGuideInfo(
                  socModel: 'SM8750',
                  hardware: 'qcom',
                  board: 'sun',
                  displaySocCode: 'SM8750',
                  chipNameZh: '骁龙 8 至尊版',
                  chipNameEn: 'Snapdragon 8 Elite',
                  targetTag: 'qnn:v79',
                  hexagonArch: 'v79',
                  supportTier: 'verified',
                  recommendedPackFilename: '',
                  downloadUrl: 'https://keanji-x.github.io/bellbird/download.html',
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
                }) => Navigator.of(ctx).push<void>(
                  MaterialPageRoute(
                    builder: (_) => BenchmarkPage(
                      bridge: bridge,
                      palette: MorandiPalette.defaultSurface,
                      engineStatus: engineStatus,
                      guide: guide,
                      initialModelName: modelName,
                      initialModelSourceKey: modelSourceKey,
                      initialRecord: initialRecord,
                      initialTargetLocalFileStamp: initialTargetLocalFileStamp,
                      onModelChanged: onModelChanged,
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('跑分 ›'), findsOneWidget);
        expect(find.textContaining('未跑分'), findsNothing);
        expect(find.byKey(const Key('model_bench_trigger')), findsOneWidget);

        await tester.tap(find.byKey(const Key('model_bench_trigger')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('benchmark_page')), findsOneWidget);

        await tester.tap(find.byKey(const Key('benchmark_start_btn')));
        await tester.pumpAndSettle();
        expect(find.text('RTF 0.625'), findsOneWidget);
        expect(find.text('NPU 已启用'), findsOneWidget);

        await tester.tap(find.byKey(const Key('benchmark_back_btn')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('model_selection_page')), findsOneWidget);
        expect(find.text('RTF 0.625 ›'), findsOneWidget);
      },
    );

    testWidgets('ReadingSettingsSheet opens BenchmarkPage cleanly', (tester) async {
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
          htpActive: false,
        ),
      );

      await tester.pumpWidget(BellbirdApp(bridge: bridge));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('system_settings_btn')));
      await tester.pumpAndSettle();

      final benchRow = find.byKey(const Key('settings_benchmark_row'));
      await tester.ensureVisible(benchRow);
      await tester.pumpAndSettle();
      await tester.tap(benchRow);
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('benchmark_page')), findsOneWidget);
      expect(find.text('voxcpm2.qtts'), findsOneWidget);
      await tester.tap(find.byKey(const Key('benchmark_start_btn')));
      await tester.pumpAndSettle();
      expect(find.text('仅 CPU'), findsOneWidget);
    });

    testWidgets(
      'ModelSelectionPage exposes per-model benchmark on inactive local rows without cross-source collision and BenchmarkPage switches models',
      (tester) async {
        const companionBench = ModelBenchmarkRecord(
          modelKey: 'companion_pack:voxcpm2.qtts',
          modelName: 'voxcpm2.qtts',
          modelSourceKey: 'companion_pack',
          rtf: 0.610,
          firstPcmMs: 320,
          htpActive: true,
          chipCode: 'SM8750',
          hexagonArch: 'v79',
          testedAtMs: 1700000000000,
        );
        const inactiveLocalBench = ModelBenchmarkRecord(
          modelKey: 'private_files:alt.qtts',
          modelName: 'alt.qtts',
          modelSourceKey: 'private_files',
          rtf: 0.910,
          firstPcmMs: 510,
          htpActive: true,
          chipCode: 'SM8750',
          hexagonArch: 'v79',
          testedAtMs: 1700000000001,
        );

        final bridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'voxcpm2.qtts',
            modelSourceKey: 'companion_pack',
            htpActive: true,
          ),
        )
          ..installedLocalModels = const [
            InstalledLocalModel(fileName: 'voxcpm2.qtts', sizeBytes: 1681376732),
            InstalledLocalModel(fileName: 'alt.qtts', sizeBytes: 800000000),
          ]
          ..modelBenchmarks = {
            companionBench.modelKey: companionBench,
            inactiveLocalBench.modelKey: inactiveLocalBench,
          };

        await tester.pumpWidget(
          _wrapZh(
            Builder(
              builder: (ctx) => ModelSelectionPage(
                bridge: bridge,
                palette: MorandiPalette.defaultSurface,
                guide: bridge.deviceModelGuideInfo,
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
                }) => Navigator.of(ctx).push<void>(
                  MaterialPageRoute(
                    builder: (_) => BenchmarkPage(
                      bridge: bridge,
                      palette: MorandiPalette.defaultSurface,
                      engineStatus: engineStatus,
                      guide: guide,
                      initialModelName: modelName,
                      initialModelSourceKey: modelSourceKey,
                      initialRecord: initialRecord,
                      initialTargetLocalFileStamp: initialTargetLocalFileStamp,
                      onModelChanged: onModelChanged,
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Companion active row shows companion benchmark; same-named private_files
        // row must NOT inherit companion_pack's benchmark (shows 跑分 ›).
        final activeRow = find.byKey(const Key('installed_active_pack_row'));
        expect(
          find.descendant(of: activeRow, matching: find.text('RTF 0.610 ›')),
          findsOneWidget,
        );
        final sameNameLocalRow = find.byKey(
          const Key('installed_model_row_voxcpm2.qtts'),
        );
        expect(
          find.descendant(of: sameNameLocalRow, matching: find.text('跑分 ›')),
          findsOneWidget,
        );
        expect(
          find.descendant(of: sameNameLocalRow, matching: find.textContaining('0.610')),
          findsNothing,
        );

        // Inactive local row with saved benchmark shows its own RTF and has a unique trigger.
        final altRow = find.byKey(const Key('installed_model_row_alt.qtts'));
        expect(
          find.descendant(of: altRow, matching: find.text('RTF 0.910 ›')),
          findsOneWidget,
        );
        final altTrigger = find.byKey(const Key('model_bench_trigger_alt.qtts'));
        expect(altTrigger, findsOneWidget);

        // Open BenchmarkPage for inactive alt.qtts -> shows saved result + inactive hint + switch button.
        await tester.tap(altTrigger);
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('benchmark_page')), findsOneWidget);
        expect(find.text('alt.qtts'), findsOneWidget);
        expect(find.text('RTF 0.910'), findsOneWidget);
        expect(find.byKey(const Key('benchmark_inactive_hint')), findsOneWidget);
        expect(find.byKey(const Key('benchmark_switch_model_btn')), findsOneWidget);
        expect(find.byKey(const Key('benchmark_copy_btn')), findsOneWidget);

        // Open model switcher pill and switch to active companion voxcpm2.qtts.
        await tester.tap(find.byKey(const Key('benchmark_model_pill')));
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('benchmark_picker_option_companion_pack:voxcpm2.qtts')),
        );
        await tester.pumpAndSettle();
        expect(find.text('RTF 0.610'), findsOneWidget);
        expect(find.byKey(const Key('benchmark_inactive_hint')), findsNothing);
        expect(find.byKey(const Key('benchmark_rerun_btn')), findsOneWidget);

        // Switch back to inactive alt.qtts and tap "切换此模型以跑分".
        await tester.tap(find.byKey(const Key('benchmark_model_pill')));
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('benchmark_picker_option_private_files:alt.qtts')),
        );
        await tester.pumpAndSettle();
        bridge.nextBenchmarkResult = const ModelBenchmarkRunResult(
          ok: true,
          code: 'OK',
          record: ModelBenchmarkRecord(
            modelKey: 'private_files:alt.qtts',
            modelName: 'alt.qtts',
            modelSourceKey: 'private_files',
            rtf: 0.720,
            firstPcmMs: 350,
            htpActive: true,
            chipCode: 'SM8750',
            hexagonArch: 'v79',
            testedAtMs: 1700000000999,
          ),
        );
        bridge.engineStatus = const EngineStatus(
          ready: true,
          modelName: 'alt.qtts',
          modelSourceKey: 'private_files',
          htpActive: true,
        );

        await tester.tap(find.byKey(const Key('benchmark_switch_model_btn')));
        await tester.pumpAndSettle();

        expect(bridge.selectedLocalModels, contains('alt.qtts'));
        expect(bridge.runModelBenchmarkCalls, 1);
        expect(find.text('RTF 0.720'), findsOneWidget);
        expect(find.byKey(const Key('benchmark_inactive_hint')), findsNothing);
        expect(find.byKey(const Key('benchmark_rerun_btn')), findsOneWidget);
      },
    );

    testWidgets(
      'BenchmarkPage binds multiple .bbpack packs separately and switches via packId',
      (tester) async {
        const packABench = ModelBenchmarkRecord(
          modelKey: 'bbpack:vox_v79_a:sig_a:model.qtts',
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:vox_v79_a:sig_a',
          rtf: 0.580,
          firstPcmMs: 290,
          htpActive: true,
          chipCode: 'SM8750',
          hexagonArch: 'v79',
          testedAtMs: 1700000000010,
        );
        const packBBench = ModelBenchmarkRecord(
          modelKey: 'bbpack:vox_v79_b:sig_b:model.qtts',
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:vox_v79_b:sig_b',
          rtf: 0.840,
          firstPcmMs: 410,
          htpActive: false,
          chipCode: 'SM8750',
          hexagonArch: 'v79',
          testedAtMs: 1700000000020,
        );
        final bridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'model.qtts',
            modelSourceKey: 'bbpack:vox_v79_a:sig_a',
            htpActive: true,
          ),
        )
          ..installedLocalModels = const [
            InstalledLocalModel(
              fileName: 'vox_v79_a',
              sizeBytes: 1681376732,
              sourceKey: 'bbpack:vox_v79_a:sig_a',
              packId: 'vox_v79_a',
              modelId: 'voxcpm2',
              modelFile: 'model.qtts',
              format: 'bbpack',
            ),
            InstalledLocalModel(
              fileName: 'vox_v79_b',
              sizeBytes: 1500000000,
              sourceKey: 'bbpack:vox_v79_b:sig_b',
              packId: 'vox_v79_b',
              modelId: 'voxcpm2',
              modelFile: 'model.qtts',
              format: 'bbpack',
            ),
          ]
          ..modelBenchmarks = {
            packABench.modelKey: packABench,
            packBBench.modelKey: packBBench,
          };

        await tester.pumpWidget(
          _wrapZh(
            BenchmarkPage(
              bridge: bridge,
              palette: MorandiPalette.defaultSurface,
              engineStatus: bridge.engineStatus,
              guide: bridge.deviceModelGuideInfo,
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('vox_v79_a'), findsOneWidget);
        expect(find.text('RTF 0.580'), findsOneWidget);
        expect(find.byKey(const Key('benchmark_inactive_hint')), findsNothing);

        // Open picker and choose inactive bbpack vox_v79_b.
        await tester.tap(find.byKey(const Key('benchmark_model_pill')));
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('benchmark_picker_option_bbpack:vox_v79_b:sig_b:model.qtts')),
        );
        await tester.pumpAndSettle();
        expect(find.text('vox_v79_b'), findsOneWidget);
        expect(find.text('RTF 0.840'), findsOneWidget);
        expect(find.byKey(const Key('benchmark_inactive_hint')), findsOneWidget);
        expect(find.byKey(const Key('benchmark_switch_model_btn')), findsOneWidget);

        // Switching calls selectLocalModel with packId ('vox_v79_b'), not modelFile.
        bridge.nextBenchmarkResult = const ModelBenchmarkRunResult(
          ok: true,
          code: 'OK',
          record: ModelBenchmarkRecord(
            modelKey: 'bbpack:vox_v79_b:sig_b:model.qtts',
            modelName: 'model.qtts',
            modelSourceKey: 'bbpack:vox_v79_b:sig_b',
            rtf: 0.790,
            firstPcmMs: 360,
            htpActive: true,
            chipCode: 'SM8750',
            hexagonArch: 'v79',
            testedAtMs: 1700000000099,
          ),
        );
        await tester.tap(find.byKey(const Key('benchmark_switch_model_btn')));
        await tester.pumpAndSettle();
        expect(bridge.selectedLocalModels, ['vox_v79_b']);
        // Engine status still points at vox_v79_a -> MUST fail closed and NOT run benchmark!
        expect(bridge.runModelBenchmarkCalls, 0);
        expect(find.text('已设为默认模型，重启应用后生效'), findsOneWidget);

        // Once engine status actually matches vox_v79_b sourceKey + modelName, switch runs benchmark.
        ScaffoldMessenger.of(tester.element(find.byKey(const Key('benchmark_switch_model_btn'))))
            .clearSnackBars();
        await tester.pumpAndSettle();
        bridge.engineStatus = const EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:vox_v79_b:sig_b',
          htpActive: true,
        );
        await tester.tap(find.byKey(const Key('benchmark_switch_model_btn')));
        await tester.pumpAndSettle();
        expect(bridge.runModelBenchmarkCalls, 1);
        expect(find.text('RTF 0.790'), findsOneWidget);
      },
    );

    testWidgets(
      'BenchmarkRtfRuler highlights exact effectiveTier boundaries and aligns tick X coordinates',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1200);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        const pal = MorandiPalette.oatKhaki;
        Future<void> pumpRuler({
          required double rtf,
          required double threshold,
          required BenchmarkTier tier,
        }) async {
          await tester.pumpWidget(
            _wrapZh(
              Scaffold(
                body: SizedBox(
                  width: 300,
                  child: BenchmarkRtfRuler(
                    rtf: rtf,
                    threshold: threshold,
                    effectiveTier: tier,
                    smoothLabel: 'Smooth',
                    marginalLabel: 'Marginal',
                    slowLabel: 'Slow',
                    pinColor: pal.accent,
                    pal: pal,
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
        }

        // TTS 0.800 -> marginal (index 1)
        await pumpRuler(rtf: 0.800, threshold: 0.8, tier: BenchmarkTier.marginal);
        expect(
          tester.widget<BraunLinearScale>(find.byType(BraunLinearScale)).activeLabelIndex,
          1,
        );
        final scaleRect = tester.getRect(find.byType(BraunLinearScale));
        final tick08 = tester.getCenter(find.byKey(const Key('benchmark_tick_threshold'))).dx;
        final tick10 = tester.getCenter(find.byKey(const Key('benchmark_tick_1_0'))).dx;
        final span = scaleRect.width - 8.0;
        expect(tick08, closeTo(scaleRect.left + 4.0 + span * (0.8 / 1.5), 1.0));
        expect(tick10, closeTo(scaleRect.left + 4.0 + span * (1.0 / 1.5), 1.0));

        // Music 0.700 -> smooth (index 0)
        await pumpRuler(rtf: 0.700, threshold: 0.7, tier: BenchmarkTier.smooth);
        expect(
          tester.widget<BraunLinearScale>(find.byType(BraunLinearScale)).activeLabelIndex,
          0,
        );

        // Music 1.000 -> marginal (index 1)
        await pumpRuler(rtf: 1.000, threshold: 0.7, tier: BenchmarkTier.marginal);
        expect(
          tester.widget<BraunLinearScale>(find.byType(BraunLinearScale)).activeLabelIndex,
          1,
        );
      },
    );
  });
}
