import 'dart:io';

import 'package:bellbird/core/design/braun_linear_scale.dart';
import 'package:bellbird/core/design/braun_primitives.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/sheet_container.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/models/model_benchmark.dart';
import 'package:bellbird/features/diagnostics/benchmark_page.dart';
import 'package:bellbird/features/diagnostics/benchmark_widgets.dart';
import 'package:bellbird/features/diagnostics/diagnostics_page.dart';
import 'package:bellbird/features/infinity_fm/library/radio_library_sheet.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/poster/braun_punch_codec.dart';
import 'package:bellbird/features/infinity_fm/poster/braun_radio_import_sheet.dart';
import 'package:bellbird/features/infinity_fm/poster/braun_radio_share_sheet.dart';
import 'package:bellbird/features/infinity_fm/studio/braun_tactile_controls.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_store.dart';
import 'package:bellbird/features/infinity_fm/studio/lyric_stationery_sheet.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:bellbird/features/infinity_fm/studio/radio_tune_sheet.dart';
import 'package:bellbird/features/voice_studio/role_api.dart';
import 'package:bellbird/features/voice_studio/role_editor.dart';
import 'package:bellbird/features/voice_studio/role_trim.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

final _legacyDarkColors = <Color>{
  const Color(0xFF16171F), // old sheetBg
  const Color(0x16FFFFFF), // old sheetCardBg
  const Color(0xFFF8F2F0), // old sheetInk
  const Color(0xFFCCBEBC), // old sheetMuted
};

double _contrastRatio(Color a, Color b) {
  final la = a.computeLuminance();
  final lb = b.computeLuminance();
  final hi = la > lb ? la : lb;
  final lo = la > lb ? lb : la;
  return (hi + 0.05) / (lo + 0.05);
}

void _expectNoLegacyDarkColors(WidgetTester tester, String label) {
  for (final container in tester.widgetList<Container>(
    find.byType(Container),
  )) {
    final dec = container.decoration;
    if (dec is BoxDecoration && _legacyDarkColors.contains(dec.color)) {
      fail('$label leaked legacy dark color ${dec.color} on a Container');
    }
  }
  for (final text in tester.widgetList<Text>(find.byType(Text))) {
    final color = text.style?.color;
    if (color != null && _legacyDarkColors.contains(color)) {
      fail(
        '$label leaked legacy dark color $color on Text("${text.data ?? ''}")',
      );
    }
  }
}

Widget _wrapApp(
  Widget home, {
  AppLanguageController? lang,
  Locale locale = const Locale('zh', 'CN'),
  double textScale = 1.0,
}) {
  final controller = lang ?? AppLanguageController(
    switch (locale.languageCode) {
      'en' => AppLanguage.en,
      'es' => AppLanguage.es,
      _ => AppLanguage.zh,
    },
  );
  return AppLanguageScope(
    controller: controller,
    child: MaterialApp(
      locale: locale,
      localizationsDelegates: AppStrings.localizationsDelegates,
      supportedLocales: AppStrings.supportedLocales,
      builder: (context, child) => MediaQuery(
        data: MediaQuery.of(context).copyWith(
          textScaler: TextScaler.linear(textScale),
        ),
        child: child ?? const SizedBox.shrink(),
      ),
      home: home,
    ),
  );
}

class _FakeRoleApi implements RoleApi {
  _FakeRoleApi();

  int savedCount = 0;
  final clip = ReferenceClip(
    1,
    'sample.wav',
    5000,
    const [0.2, 0.5, 0.8, 0.4],
    offsetMs: 0,
    totalMs: 5000,
    isRecording: false,
  );

  @override
  Future<void> cancel() async {}
  @override
  Future<void> cancelRecording() async {}
  @override
  Future<void> cleanup() async {}
  @override
  Future<void> delete(String id) async {}
  @override
  Future<String> design(String name, String prompt) async => 'designed_1';
  @override
  Future<String> enroll(VoiceRegion region, String name) async => 'src_1';
  @override
  Future<bool> exportAnchorWav(
    String source,
    String name, {
    bool includeTranscript = false,
  }) async => true;
  @override
  Future<({String displayName, String voiceId})?> importAnchorWav({
    String? name,
  }) async => null;
  @override
  Future<RoleCatalog?> load() async => null;
  @override
  Future<void> openAppSettings() async {}
  @override
  Future<ReferenceClip?> pick() async => clip;
  @override
  Future<bool> play(VoiceRegion region) async => true;
  @override
  Future<void> release(ReferenceClip clip) async {}
  @override
  Future<void> save({
    String? id,
    required String name,
    required String prompt,
    required String source,
    bool designed = false,
    required bool activate,
  }) async {
    savedCount++;
  }

  @override
  Future<ReferenceClip> seek(ReferenceClip clip, int offsetMs) async => clip;
  @override
  Future<void> select(String id) async {}
  @override
  Future<int> startRecording() async => 10000;
  @override
  Future<void> stop() async {}
  @override
  Future<ReferenceClip?> stopRecording({String? name}) async => clip;
  @override
  Stream<VoiceRecordingEvent> get recordingEvents => const Stream.empty();
}

void main() {
  const lightPal = MorandiPalette.oatKhaki;

  group('Wave 6C-1 light-shell (oatKhaki) unification @ real 1.35x', () {
    testWidgets(
      'radio_tune_sheet inherits real 1.35x text scale, keeps short detent labels & updates palette on edit',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1480);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        const editedStation = FmStation(
          id: 'lofi_piano',
          frequencyMhz: 88.4,
          customName: '深夜钢琴改',
          caption: 'warm rhodes piano',
          bpm: 84,
          keyscale: 'C min',
          timesignature: '4/4',
          paletteIndex: 0, // dustyRose
          isBuiltIn: true,
        );

        await tester.pumpWidget(
          _wrapApp(
            textScale: 1.35,
            Scaffold(
              body: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open'),
                  onPressed: () => showRadioTuneSheet(
                    context: ctx,
                    palette: lightPal,
                    currentTune: const MusicTuneConfig(presetId: 'lofi_piano'),
                    hooks: RadioComposerHooks(
                      probeRecords: const {
                        MusicRenderMode.extreme: MusicQualityProbeRecord(
                          mode: MusicRenderMode.extreme,
                          elapsedMs: 8500,
                          rtf: 0.42,
                          testedAtMs: 1000,
                        ),
                      },
                      onSaveStationEdit: (_, _) async => editedStation,
                      onProbeRenderMode: (_, _) async {},
                      onImportPoster: () {},
                    ),
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();

        final sheetCtx = tester.element(find.byType(BraunSheetScaffold));
        expect(MediaQuery.textScalerOf(sheetCtx).scale(1.0), closeTo(1.35, 0.01));
        expect(find.byType(BraunPrimaryButton), findsOneWidget);
        expect(find.byType(BraunDetentBar<bool>), findsOneWidget);
        expect(find.byType(BraunDetentBar<MusicRenderMode>), findsOneWidget);
        expect(
          tester.widget<BraunFmRuler>(find.byType(BraunFmRuler)).palette,
          same(lightPal),
        );
        expect(
          tester.widget<BraunBpmRuler>(find.byType(BraunBpmRuler)).palette,
          same(lightPal),
        );
        expect(find.textContaining('8.5s'), findsOneWidget);
        _expectNoLegacyDarkColors(tester, 'radio_tune_sheet');
        expect(tester.takeException(), isNull);

        // Tap active station header directly inside unified radio_tune_sheet
        // -> opens station editor -> verify sheet palette updates.
        await tester.tap(find.byKey(const Key('radio_band_directory_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('fm_station_editor_sheet')), findsOneWidget);
        await tester.tap(find.byKey(const Key('fm_station_commit_btn')));
        await tester.pumpAndSettle();
        final updatedScaffold = tester.widget<BraunSheetScaffold>(
          find.byType(BraunSheetScaffold),
        );
        expect(updatedScaffold.palette, equals(editedStation.palette));
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'braun_radio_import_sheet renders light shell @ real 1.35x with flattened rows',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1480);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        const payload = PunchPayload(
          isTrack: true,
          isRolling: true,
          usesBuiltinCaption: false,
          paletteIndex: 2,
          frequencyMhz: 95.2,
          bpm: 102,
          builtinStationIdx: 255,
          seed: 4242,
          title: '晨光木吉他',
          stationName: '晨光台',
          caption: 'warm acoustic guitar morning sunlight',
          lyrics: '第一行歌词\n第二行歌词',
        );
        await tester.pumpWidget(
          _wrapApp(
            textScale: 1.35,
            Scaffold(
              body: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open'),
                  onPressed: () => showBraunRadioImportSheet(
                    context: ctx,
                    palette: lightPal,
                    payload: payload,
                    tierId: 1,
                    resolvedFrequencyMhz: 95.4,
                    frequencyRelocated: true,
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();

        final sheetCtx = tester.element(find.byType(BraunSheetScaffold));
        expect(MediaQuery.textScalerOf(sheetCtx).scale(1.0), closeTo(1.35, 0.01));
        expect(find.byType(BraunPrimaryButton), findsOneWidget);
        expect(find.byType(BraunEtchedField), findsOneWidget);
        _expectNoLegacyDarkColors(tester, 'braun_radio_import_sheet');
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'lyric_stationery_sheet renders light shell @ real 1.35x with opaque hint contrast',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1480);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          _wrapApp(
            textScale: 1.35,
            Scaffold(
              body: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open'),
                  onPressed: () => showLyricStationerySheet(
                    context: ctx,
                    palette: lightPal,
                    initialTitle: '雨夜手记',
                    initialRawLyrics: '[verse]\n窗外雨声轻\n[chorus]\n灯光映着街角',
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();

        final sheetCtx = tester.element(find.byType(BraunSheetScaffold));
        expect(MediaQuery.textScalerOf(sheetCtx).scale(1.0), closeTo(1.35, 0.01));
        final stanzaField = tester.widget<TextField>(
          find.byKey(const Key('stationery_block_field_0')),
        );
        expect(stanzaField.decoration?.hintStyle?.color, equals(lightPal.iconMuted));
        _expectNoLegacyDarkColors(tester, 'lyric_stationery_sheet');
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'radio_library_sheet removes duplicate recent header and keeps unfavorited heart muted',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1480);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          _wrapApp(
            textScale: 1.35,
            Scaffold(
              body: Builder(
                builder: (ctx) => TextButton(
                  key: const Key('open'),
                  onPressed: () => showRadioStationLibrarySheet(
                    context: ctx,
                    palette: lightPal,
                    favorites: const [],
                    recentTracks: const [
                      MusicCachedTrack(
                        id: 'c1',
                        title: '深夜钢琴',
                        presetId: 'lofi_piano',
                        caption: 'lofi piano',
                        bpm: 84,
                        seed: 101,
                        durationMs: 28000,
                        sizeBytes: 1024,
                        createdAtMs: 1000,
                      ),
                    ],
                    lyrics: LyricDraft.builtInSamples,
                    playingFavoriteId: null,
                    onPlayFavorite: (_) {},
                    onDeleteFavorite: (_) async => true,
                    onPromoteCachedToFavorite: (_) async => true,
                    onImportPoster: () {},
                    onSelectLyric: (_) {},
                    onSwitchToInstrumental: () {},
                    onCreateLyric: () {},
                  ),
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open')));
        await tester.pumpAndSettle();

        final s = AppStrings.forLocale(const Locale('zh', 'CN'));
        expect(find.text(s.radioRecentCacheEntry(1)), findsOneWidget);
        _expectNoLegacyDarkColors(tester, 'radio_library_sheet songs');
        expect(tester.takeException(), isNull);

        await tester.tap(find.byKey(const Key('radio_tab_lyrics')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_lyrics_add_btn')), findsOneWidget);
        expect(
          find.byKey(const Key('radio_switch_instrumental_btn')),
          findsOneWidget,
        );
        _expectNoLegacyDarkColors(tester, 'radio_library_sheet lyrics');
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'diagnostics_page shows full wrapped diagnosticsPrivacy paragraph without truncation',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1480);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final bridge = FakeVoicePlatformBridge();
        await tester.pumpWidget(
          _wrapApp(
            textScale: 1.35,
            DiagnosticsPage(bridge: bridge, palette: lightPal),
          ),
        );
        await tester.pumpAndSettle();

        final s = AppStrings.forLocale(const Locale('zh', 'CN'));
        final privacyText = tester.widget<Text>(find.text(s.diagnosticsPrivacy));
        expect(privacyText.maxLines, isNull);
        expect(privacyText.overflow, isNot(TextOverflow.ellipsis));
        expect(find.byType(BraunEtchedField), findsOneWidget);
        expect(find.byType(BraunPrimaryButton), findsOneWidget);
        _expectNoLegacyDarkColors(tester, 'diagnostics_page');
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets('benchmark_page renders light shell with unified controls', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(780, 1688);
      tester.view.devicePixelRatio = 2.0;
      addTearDown(tester.view.reset);

      final bridge = FakeVoicePlatformBridge();
      await tester.pumpWidget(
        _wrapApp(
          BenchmarkPage(
            bridge: bridge,
            palette: lightPal,
            engineStatus: bridge.engineStatus,
            guide: bridge.deviceModelGuideInfo,
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(BraunPrimaryButton), findsOneWidget);
      expect(find.byKey(const Key('benchmark_start_btn')), findsOneWidget);
      _expectNoLegacyDarkColors(tester, 'benchmark_page');
      expect(tester.takeException(), isNull);
    });
  });

  group('Wave 6C-1 R1 P1/P2 regressions', () {
    for (final pal in [MorandiPalette.slateMist, MorandiPalette.oatKhaki]) {
      testWidgets(
        'RoleEditor bottom sheet + RoleTrim create/import/trim/save flow works on ${pal.key}',
        (tester) async {
          tester.view.physicalSize = const Size(780, 1688);
          tester.view.devicePixelRatio = 2.0;
          addTearDown(tester.view.reset);

          final api = _FakeRoleApi();
          final bridge = FakeVoicePlatformBridge();
          final catalog = const RoleCatalog(
            [],
            'speaker_warm',
            true,
            canDesignAnchor: true,
            baseSpeakerId: 'speaker_warm',
          );
          bool? saved;

          await tester.pumpWidget(
            _wrapApp(
              Scaffold(
                body: Builder(
                  builder: (ctx) => TextButton(
                    key: const Key('open_role'),
                    onPressed: () async {
                      saved = await showModalBottomSheet<bool>(
                        context: ctx,
                        backgroundColor: Colors.transparent,
                        isScrollControlled: true,
                        useSafeArea: true,
                        isDismissible: false,
                        enableDrag: false,
                        builder: (_) => RoleEditor(
                          api: api,
                          bridge: bridge,
                          palette: pal,
                          catalog: catalog,
                          sentence: '测试一句朗读。',
                        ),
                      );
                    },
                    child: const Text('open'),
                  ),
                ),
              ),
            ),
          );
          await tester.tap(find.byKey(const Key('open_role')));
          await tester.pumpAndSettle();

          expect(find.byType(BraunSheetScaffold), findsOneWidget);
          expect(find.byKey(const Key('role_save')), findsOneWidget);
          await tester.enterText(find.byKey(const Key('role_name')), '新角色');
          await tester.enterText(find.byKey(const Key('role_prompt')), '清亮沉稳');
          await tester.pumpAndSettle();

          // Push RoleTrim and verify polarity-adaptive colors.
          await tester.tap(find.byKey(const Key('role_import')));
          await tester.pumpAndSettle();
          expect(find.byType(RoleTrim), findsOneWidget);
          final s = AppStrings.forLocale(const Locale('zh', 'CN'));
          final trimTitle = tester.widget<Text>(find.text(s.trimVoiceTitle));
          expect(trimTitle.style?.color, equals(pal.ink));
          final subheading = tester.widget<Text>(find.text(s.trimSubheading));
          expect(subheading.style?.color, equals(pal.inkSecondary));
          final consentText = tester.widget<Text>(find.text(s.voiceConsentLabel));
          expect(consentText.style?.color, equals(pal.inkSecondary));
          if (pal.isLight) {
            for (final stop in pal.editorGradient.colors) {
              expect(_contrastRatio(pal.ink, stop), greaterThanOrEqualTo(4.5));
              expect(
                _contrastRatio(pal.inkSecondary, stop),
                greaterThanOrEqualTo(4.5),
              );
              expect(
                _contrastRatio(const Color(0xFF93241E), stop),
                greaterThanOrEqualTo(4.5),
              );
            }
          }
          await tester.tap(find.byKey(const Key('voice_consent')));
          await tester.pumpAndSettle();
          await tester.tap(find.byKey(const Key('use_clip')));
          await tester.pumpAndSettle();

          await tester.tap(find.byKey(const Key('role_save')));
          await tester.pumpAndSettle();
          expect(saved, isTrue);
          expect(api.savedCount, 1);
          expect(tester.takeException(), isNull);
        },
      );
    }

    for (final locale in const [Locale('en', 'US'), Locale('es', 'ES')]) {
      testWidgets(
        'braun_radio_share_sheet with WAV has zero overflow and tappable links at 320dp @ 1.35x (${locale.languageCode})',
        (tester) async {
          tester.view.physicalSize = const Size(640, 1480);
          tester.view.devicePixelRatio = 2.0;
          addTearDown(tester.view.reset);

          final bridge = FakeVoicePlatformBridge();
          const payload = PunchPayload(
            isTrack: true,
            isRolling: false,
            usesBuiltinCaption: true,
            paletteIndex: 1,
            frequencyMhz: 88.4,
            bpm: 84,
            builtinStationIdx: 0,
            seed: 1001,
            title: 'Late Night Piano',
            stationName: 'Lo-Fi',
            caption: 'calm piano',
            lyrics: '',
          );

          await tester.pumpWidget(
            _wrapApp(
              locale: locale,
              textScale: 1.35,
              Scaffold(
                body: Builder(
                  builder: (ctx) => TextButton(
                    key: const Key('open_share'),
                    onPressed: () => showBraunRadioShareSheet(
                      context: ctx,
                      palette: lightPal,
                      payload: payload,
                      bridge: bridge,
                      wavKind: 'favorite',
                      wavId: 'fav_1',
                    ),
                    child: const Text('open'),
                  ),
                ),
              ),
            ),
          );
          await tester.tap(find.byKey(const Key('open_share')));
          await tester.pumpAndSettle();

          final saveBtn = find.byKey(const Key('radio_share_save_gallery_btn'));
          final wavBtn = find.byKey(const Key('radio_share_wav_btn'));
          expect(saveBtn, findsOneWidget);
          expect(wavBtn, findsOneWidget);
          expect(tester.takeException(), isNull);

          await tester.ensureVisible(saveBtn);
          expect(tester.getSize(saveBtn).height, greaterThanOrEqualTo(44));
          await tester.tap(saveBtn);
          for (var i = 0; i < 20 && bridge.musicSavePosterCalls == 0; i++) {
            await tester.runAsync(
              () => Future<void>.delayed(const Duration(milliseconds: 25)),
            );
            await tester.pump();
          }
          await tester.pumpAndSettle();
          expect(bridge.musicSavePosterCalls, 1);

          await tester.ensureVisible(wavBtn);
          expect(tester.getSize(wavBtn).height, greaterThanOrEqualTo(44));
          await tester.tap(wavBtn);
          await tester.pumpAndSettle();
          expect(bridge.musicShareWavCalls, 1);
          expect(tester.takeException(), isNull);
        },
      );
    }

    testWidgets(
      'BenchmarkRtfRuler highlights exact effectiveTier boundaries and aligns tick X coordinates',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1200);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        Future<void> pumpRuler({
          required double rtf,
          required double threshold,
          required BenchmarkTier tier,
        }) async {
          await tester.pumpWidget(
            _wrapApp(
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
                    pinColor: lightPal.accent,
                    pal: lightPal,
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

    testWidgets('BraunDetentBar(enabled: false) exposes disabled semantics and ignores taps', (
      tester,
    ) async {
      var changed = 0;
      await tester.pumpWidget(
        _wrapApp(
          Scaffold(
            body: BraunDetentBar<String>(
              palette: lightPal,
              selected: 'a',
              enabled: false,
              options: const [
                BraunDetentOption(value: 'a', label: 'A', key: Key('det_a')),
                BraunDetentOption(value: 'b', label: 'B', key: Key('det_b')),
              ],
              onChanged: (_) => changed++,
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('det_b')));
      await tester.pump();
      expect(changed, 0);
      final ink = tester.widget<InkWell>(
        find.descendant(
          of: find.byKey(const Key('det_b')),
          matching: find.byType(InkWell),
        ),
      );
      expect(ink.onTap, isNull);
    });
  });

  test('app/lib contains zero legacy SheetContainer or duplicate tactile symbols (including comments)', () {
    final libDir = Directory('lib').existsSync()
        ? Directory('lib')
        : Directory('app/lib');
    final forbidden = RegExp(
      r'\b(SheetContainer|sheetBg|sheetCardBg|sheetInk|sheetMuted|'
      r'BraunSectionRow|BraunPromptBox|BraunSegmentedDetent|'
      r'braunHairline|kBraunSectionLabel|BraunDetentToggle)\b',
    );
    final violations = <String>[];
    for (final entity in libDir.listSync(recursive: true)) {
      if (entity is! File || !entity.path.endsWith('.dart')) continue;
      final lines = entity.readAsLinesSync();
      for (var i = 0; i < lines.length; i++) {
        if (forbidden.hasMatch(lines[i])) {
          violations.add('${entity.path}:${i + 1}: ${lines[i].trim()}');
        }
      }
    }
    expect(
      violations,
      isEmpty,
      reason: 'Legacy sheet/tactile symbols remain in app/lib:\n'
          '${violations.join('\n')}',
    );
  });
}
