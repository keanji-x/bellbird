import 'dart:async';

import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/features/models/model_catalog.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/core/platform/models/reading_setup.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/braun_play_button.dart';
import 'package:bellbird/core/design/player_symbol.dart';
import 'package:bellbird/shell/reading_settings_sheet.dart';
import 'package:bellbird/core/design/sheet_container.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

class _DelayedImportBridge extends FakeVoicePlatformBridge {
  _DelayedImportBridge({super.engineStatus});

  final Completer<ModelImportResult> importCompleter =
      Completer<ModelImportResult>();

  @override
  Future<ModelImportResult> importModelFolder({String? sessionId}) {
    importModelFolderCalls++;
    return importCompleter.future;
  }
}

bool _hasPlayerSymbol(Widget w, PlayerSymbol symbol) =>
    w is PlayerIcon && w.symbol == symbol;

Finder _rowContainingText(String label) =>
    find.ancestor(of: find.text(label), matching: find.byType(InkWell)).first;

const _langOptionKeys = [
  Key('language_option_system'),
  Key('language_option_en'),
  Key('language_option_es'),
  Key('language_option_zh'),
  Key('language_option_th'),
];

void main() {
  group('PR 7: ReadingSettingsSheet v4 cardless hierarchy & privacy', () {
    testWidgets(
      'Renders 3 grouped hairline sections, row-scoped 1.5px PlayerIcons, >=44dp targets, Endonym picker sheet, and zero card boxes',
      (tester) async {
        tester.view.physicalSize = const Size(1080, 2340);
        tester.view.devicePixelRatio = 2.0; // 540x1170 dp
        addTearDown(tester.view.reset);

        final lang = AppLanguageController(AppLanguage.en);
        const status = EngineStatus(
          ready: true,
          modelName: 'model.qtts',
          modelSourceKey: 'bbpack:bellbird-ming-v79:sig_1',
          htpActive: true,
        );
        await ModelCatalog.ensureBundledLoaded();

        await tester.pumpWidget(
          MaterialApp(
            localizationsDelegates: AppStrings.localizationsDelegates,
            supportedLocales: AppStrings.supportedLocales,
            home: AppLanguageScope(
              controller: lang,
              child: Scaffold(
                body: Builder(
                  builder: (ctx) => TextButton(
                    key: const Key('open_sheet'),
                    onPressed: () => showReadingSettings(
                      context: ctx,
                      palette: MorandiPalette.slateMist,
                      setup: const ReadingSetup(
                        enabled: false,
                        opened: false,
                        autoStart: true,
                      ),
                      openBattery: () async => true,
                      openAutoStart: () async => true,
                      systemTtsEligible: true,
                      engineStatus: status,
                      languageController: lang,
                      onSelectLanguage: lang.setPreference,
                    ),
                    child: const Text('Open'),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open_sheet')));
        await tester.pumpAndSettle();

        // 3 group labels ordered top to bottom.
        final engineDy = tester.getTopLeft(find.text('Engine & Compute')).dy;
        final systemDy = tester.getTopLeft(find.text('System Reading')).dy;
        final generalDy = tester.getTopLeft(find.text('General & Support')).dy;
        expect(engineDy, lessThan(systemDy));
        expect(systemDy, lessThan(generalDy));

        // Friendly catalog label resolved for official bbpack.
        expect(
          find.descendant(
            of: find.byKey(const Key('settings_models_row')),
            matching: find.text('Ming 3.0 TTS 0.5B'),
          ),
          findsOneWidget,
        );

        // Row-scoped placement assertions for all 7 unified 1.5px icons.
        final rowIconExpectations = <(Finder, PlayerSymbol, String)>[
          (
            find.byKey(const Key('settings_models_row')),
            PlayerSymbol.layers,
            'models row',
          ),
          (
            find.byKey(const Key('settings_benchmark_row')),
            PlayerSymbol.gauge,
            'benchmark row',
          ),
          (
            _rowContainingText(AppStrings.en.systemTtsEngineTitle),
            PlayerSymbol.broadcast,
            'system TTS row',
          ),
          (
            _rowContainingText(AppStrings.en.batterySettingsTitle),
            PlayerSymbol.battery,
            'battery row',
          ),
          (
            _rowContainingText(AppStrings.en.autoStartTitle),
            PlayerSymbol.power,
            'autostart row',
          ),
          (
            _rowContainingText(AppStrings.en.diagnostics),
            PlayerSymbol.diagnostics,
            'diagnostics row',
          ),
          (
            find.byKey(const Key('language_switcher')),
            PlayerSymbol.globe,
            'language switcher',
          ),
        ];
        for (final (container, sym, label) in rowIconExpectations) {
          expect(
            find.descendant(
              of: container,
              matching: find.byWidgetPredicate((w) => _hasPlayerSymbol(w, sym)),
            ),
            findsOneWidget,
            reason: 'Expected PlayerSymbol.$sym inside $label',
          );
        }
        expect(find.byIcon(Icons.translate_rounded), findsNothing);
        expect(find.byIcon(Icons.layers_outlined), findsNothing);
        expect(find.byIcon(Icons.speed_rounded), findsNothing);
        expect(find.byIcon(Icons.battery_charging_full_rounded), findsNothing);
        expect(find.byIcon(Icons.power_settings_new_rounded), findsNothing);
        expect(find.byIcon(Icons.monitor_heart_outlined), findsNothing);

        // No legacy sheetCardBg rounded card boxes remain inside the sheet.
        final legacyCards = find.byWidgetPredicate(
          (w) => w is Material && w.color == sheetCardBg,
        );
        expect(legacyCards, findsNothing);

        // Hit-target assertion: viewSetupSteps button height >= 44.0.
        final guideBtn = find.ancestor(
          of: find.text(AppStrings.en.viewSetupSteps),
          matching: find.bySubtype<ButtonStyleButton>(),
        );
        expect(guideBtn, findsOneWidget);
        expect(
          tester.getSize(guideBtn).height,
          greaterThanOrEqualTo(44.0),
          reason: 'viewSetupSteps hit target must be >= 44dp',
        );

        // Language row hit target >= 44dp and opens Endonym picker sheet.
        final switcher = find.byKey(const Key('language_switcher'));
        expect(
          tester.getSize(switcher).height,
          greaterThanOrEqualTo(44.0),
          reason: 'language_switcher row height must be >= 44dp',
        );
        await tester.tap(switcher);
        await tester.pumpAndSettle();

        double? prevTop;
        for (final key in _langOptionKeys) {
          final finder = find.byKey(key);
          expect(finder, findsOneWidget);
          expect(
            tester.getSize(finder).height,
            greaterThanOrEqualTo(44.0),
            reason: '$key height must be >= 44dp in picker sheet',
          );
          final top = tester.getTopLeft(finder).dy;
          if (prevTop != null) {
            expect(top, greaterThan(prevTop));
          }
          prevTop = top;
        }
      },
    );

    testWidgets(
      'Private .qtts filename never leaks and fallback subtitle updates live on language switch',
      (tester) async {
        final lang = AppLanguageController(AppLanguage.en);
        const privateStatus = EngineStatus(
          ready: true,
          modelName: 'alice_private_family_clone.qtts',
          modelSourceKey: 'private_files',
          htpActive: false,
        );

        await tester.pumpWidget(
          MaterialApp(
            localizationsDelegates: AppStrings.localizationsDelegates,
            supportedLocales: AppStrings.supportedLocales,
            home: AppLanguageScope(
              controller: lang,
              child: Scaffold(
                body: Builder(
                  builder: (ctx) => TextButton(
                    key: const Key('open_sheet'),
                    onPressed: () => showReadingSettings(
                      context: ctx,
                      palette: MorandiPalette.dustyRose,
                      setup: const ReadingSetup(
                        enabled: true,
                        opened: true,
                        autoStart: true,
                      ),
                      openBattery: () async => true,
                      openAutoStart: () async => true,
                      systemTtsEligible: true,
                      engineStatus: privateStatus,
                      languageController: lang,
                      onSelectLanguage: lang.setPreference,
                    ),
                    child: const Text('Open'),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open_sheet')));
        await tester.pumpAndSettle();

        expect(
          find.textContaining('alice_private_family_clone'),
          findsNothing,
        );
        expect(
          find.descendant(
            of: find.byKey(const Key('settings_models_row')),
            matching: find.text(AppStrings.en.modelInfoLocalModelFallback),
          ),
          findsOneWidget,
        );

        // Switch live to Chinese via Endonym picker sheet -> subtitle and section titles update instantly.
        final switcher = find.byKey(const Key('language_switcher'));
        await tester.ensureVisible(switcher);
        await tester.pumpAndSettle();
        await tester.tap(switcher);
        await tester.pumpAndSettle();
        final zhBtn = find.byKey(const Key('language_option_zh'));
        await tester.ensureVisible(zhBtn);
        await tester.pumpAndSettle();
        await tester.tap(zhBtn);
        await tester.pumpAndSettle();

        expect(
          find.textContaining('alice_private_family_clone'),
          findsNothing,
        );
        expect(
          find.descendant(
            of: find.byKey(const Key('settings_models_row')),
            matching: find.text(AppStrings.zh.modelInfoLocalModelFallback),
          ),
          findsOneWidget,
        );
        expect(find.text('引擎与算力'), findsOneWidget);
        expect(find.text('系统朗读托管'), findsOneWidget);
        expect(find.text('通用与支持'), findsOneWidget);

        // Switch live to Spanish via Endonym picker sheet -> subtitle and section titles update instantly.
        await tester.ensureVisible(switcher);
        await tester.pumpAndSettle();
        await tester.tap(switcher);
        await tester.pumpAndSettle();
        final esBtn = find.byKey(const Key('language_option_es'));
        await tester.ensureVisible(esBtn);
        await tester.pumpAndSettle();
        await tester.tap(esBtn);
        await tester.pumpAndSettle();

        expect(
          find.textContaining('alice_private_family_clone'),
          findsNothing,
        );
        expect(
          find.descendant(
            of: find.byKey(const Key('settings_models_row')),
            matching: find.text(AppStrings.es.modelInfoLocalModelFallback),
          ),
          findsOneWidget,
        );
        expect(find.text('Motor y cómputo'), findsOneWidget);
        expect(find.text('Lectura del sistema'), findsOneWidget);
        expect(find.text('General y soporte'), findsOneWidget);
      },
    );

    testWidgets(
      'Zero overflow, Endonym picker sheet, and >=44dp hit targets on 320dp @ 1.35x across EN / ZH / ES / TH',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1280); // 320x640 dp @ 2x
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        for (final (pref, strings) in const [
          (AppLanguage.en, AppStrings.en),
          (AppLanguage.zh, AppStrings.zh),
          (AppLanguage.es, AppStrings.es),
          (AppLanguage.th, AppStrings.th),
        ]) {
          for (final eligible in const [true, false]) {
            for (final enabled in eligible
                ? const <bool?>[true, false, null]
                : const <bool?>[false]) {
              final lang = AppLanguageController(pref);
              await tester.pumpWidget(
                MediaQuery(
                  key: ValueKey(
                    'sheet_${pref.storageKey}_${eligible}_$enabled',
                  ),
                  data: const MediaQueryData(
                    size: Size(320, 640),
                    padding: EdgeInsets.only(top: 32, bottom: 20),
                    textScaler: TextScaler.linear(1.35),
                  ),
                  child: MaterialApp(
                    localizationsDelegates: AppStrings.localizationsDelegates,
                    supportedLocales: AppStrings.supportedLocales,
                    home: AppLanguageScope(
                      controller: lang,
                      child: Scaffold(
                        body: Builder(
                          builder: (ctx) => TextButton(
                            key: const Key('open_sheet'),
                            onPressed: () => showReadingSettings(
                              context: ctx,
                              palette: MorandiPalette.slateMist,
                              setup: ReadingSetup(
                                enabled: enabled,
                                opened: enabled == true,
                                autoStart: true,
                              ),
                              openBattery: () async => true,
                              openAutoStart: () async => true,
                              systemTtsEligible: eligible,
                              engineStatus: const EngineStatus(
                                ready: true,
                                modelName: 'model.qtts',
                                modelSourceKey: 'bbpack:bellbird-ming-v79:s1',
                              ),
                              languageController: lang,
                              onSelectLanguage: lang.setPreference,
                            ),
                            child: const Text('Open'),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              );
              await tester.tap(find.byKey(const Key('open_sheet')));
              await tester.pumpAndSettle();

              expect(tester.takeException(), isNull);
              expect(
                find.text(strings.settingsEngineSectionTitle),
                findsOneWidget,
              );
              expect(
                find.text(strings.settingsGeneralSectionTitle),
                findsOneWidget,
              );
              if (eligible) {
                expect(
                  find.text(strings.settingsSystemReadingSectionTitle),
                  findsOneWidget,
                );
                expect(
                  find.text(strings.systemTtsEngineTitle),
                  findsOneWidget,
                );
                final guideBtn = find.ancestor(
                  of: find.text(strings.viewSetupSteps),
                  matching: find.bySubtype<ButtonStyleButton>(),
                );
                expect(
                  tester.getSize(guideBtn).height,
                  greaterThanOrEqualTo(44.0),
                );
              } else {
                expect(
                  find.text(strings.settingsSystemReadingSectionTitle),
                  findsNothing,
                );
                expect(find.text(strings.systemTtsEngineTitle), findsNothing);
              }

              // Scroll language row into view, open Endonym picker sheet, and assert >=44dp vertical layout.
              final switcher = find.byKey(const Key('language_switcher'));
              await tester.ensureVisible(switcher);
              await tester.pumpAndSettle();
              expect(
                tester.getSize(switcher).height,
                greaterThanOrEqualTo(44.0),
              );
              await tester.tap(switcher);
              await tester.pumpAndSettle();
              for (final key in _langOptionKeys) {
                final opt = find.byKey(key);
                await tester.ensureVisible(opt);
                expect(
                  tester.getSize(opt).height,
                  greaterThanOrEqualTo(44.0),
                  reason:
                      '$key height must be >= 44dp in picker (${pref.storageKey})',
                );
              }
              expect(tester.takeException(), isNull);
              Navigator.of(
                tester.element(find.byKey(_langOptionKeys.first)),
              ).pop();
              await tester.pumpAndSettle();

              Navigator.of(
                tester.element(find.byKey(const Key('settings_models_row'))),
              ).pop();
              await tester.pumpAndSettle();
            }
          }
        }
      },
    );
  });

  group('PR 7: ModelSelectionPage unified icons & lightweight import link', () {
    testWidgets(
      'Back/delete buttons render PlayerSymbol.back/trash and import TextButton (>=44dp) handles busy state across EN/ZH/ES at 320dp @ 1.35x',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1280); // 320x640 dp @ 2x
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        for (final (pref, strings) in const [
          (AppLanguage.en, AppStrings.en),
          (AppLanguage.zh, AppStrings.zh),
          (AppLanguage.es, AppStrings.es),
        ]) {
          final bridge = _DelayedImportBridge(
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
                targetArch: 'v79',
                compatible: true,
              ),
            ];

          await tester.pumpWidget(
            MediaQuery(
              key: ValueKey('model_manage_${pref.storageKey}'),
              data: const MediaQueryData(
                size: Size(320, 640),
                padding: EdgeInsets.only(top: 32, bottom: 20),
                textScaler: TextScaler.linear(1.35),
              ),
              child: MaterialApp(
                localizationsDelegates: AppStrings.localizationsDelegates,
                supportedLocales: AppStrings.supportedLocales,
                home: AppLanguageScope(
                  controller: AppLanguageController(pref),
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
            ),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);

          // Scoped icon placement assertions on back and delete buttons.
          expect(
            find.descendant(
              of: find.byKey(const Key('model_selection_back_btn')),
              matching: find.byWidgetPredicate(
                (w) => _hasPlayerSymbol(w, PlayerSymbol.back),
              ),
            ),
            findsOneWidget,
          );
          expect(
            find.descendant(
              of: find.byKey(const Key('delete_model_btn_bellbird-ming-v79')),
              matching: find.byWidgetPredicate(
                (w) => _hasPlayerSymbol(w, PlayerSymbol.trash),
              ),
            ),
            findsOneWidget,
          );
          expect(find.byIcon(Icons.arrow_back_ios_new_rounded), findsNothing);
          expect(find.byIcon(Icons.delete_outline_rounded), findsNothing);

          // Lightweight TextButton import entry >= 44dp, zero overflow in idle & busy states.
          final importFinder = find.byKey(const Key('model_manage_import_btn'));
          expect(importFinder, findsOneWidget);
          expect(tester.widget(importFinder), isA<TextButton>());
          expect(
            tester.getSize(importFinder).height,
            greaterThanOrEqualTo(44.0),
          );
          expect(find.text('${strings.modelImportFolderBtn} ›'), findsOneWidget);
          expect(tester.takeException(), isNull);

          await tester.tap(importFinder);
          await tester.pump();
          expect(bridge.importModelFolderCalls, 1);
          // Unified 3-stage progress card replaces bottom import buttons while active.
          expect(importFinder, findsNothing);
          expect(find.byKey(const Key('model_import_progress_strip')), findsOneWidget);
          expect(find.byKey(const Key('model_import_stage_bar')), findsOneWidget);
          expect(find.byKey(const Key('model_cancel_import_btn')), findsOneWidget);
          expect(tester.takeException(), isNull);

          bridge.importCompleter.complete(
            const ModelImportResult(ok: false, code: 'CANCELLED'),
          );
          await tester.pumpAndSettle();
          expect(find.byKey(const Key('model_import_progress_strip')), findsNothing);
          final restoredBtn = tester.widget<TextButton>(importFinder);
          expect(restoredBtn.onPressed, isNotNull);
          expect(find.text('${strings.modelImportFolderBtn} ›'), findsOneWidget);
          expect(tester.takeException(), isNull);
        }
      },
    );
  });

  group('PR 7: TransportKey bare glyph & mediumImpact haptic', () {
    testWidgets(
      'Primary TransportKey stays borderless bare 48px glyph and triggers mediumImpact',
      (tester) async {
        final haptics = <String>[];
        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          (call) async {
            if (call.method == 'HapticFeedback.vibrate') {
              haptics.add(call.arguments as String);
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

        var taps = 0;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Center(
                child: SizedBox.square(
                  dimension: 64,
                  child: TransportKey(
                    label: 'Play',
                    icon: Icons.play_arrow_rounded,
                    color: Colors.white,
                    primary: true,
                    onTap: () => taps++,
                  ),
                ),
              ),
            ),
          ),
        );

        final icon = tester.widget<Icon>(find.byIcon(Icons.play_arrow_rounded));
        expect(icon.size, 48);
        // Must have zero surrounding circular/bordered DecoratedBox or Container.
        expect(
          find.ancestor(
            of: find.byIcon(Icons.play_arrow_rounded),
            matching: find.byType(DecoratedBox),
          ),
          findsNothing,
        );

        await tester.tap(find.byType(TransportKey));
        await tester.pump();
        expect(taps, 1);
        expect(haptics, contains('HapticFeedbackType.mediumImpact'));
      },
    );
  });
}
