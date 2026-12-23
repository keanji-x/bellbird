import 'dart:convert';

import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/fm_station_sheets.dart';
import 'package:bellbird/features/infinity_fm/fm_station_store.dart';
import 'package:bellbird/features/infinity_fm/lyric_stationery_sheet.dart';
import 'package:bellbird/features/infinity_fm/lyrics_notebook.dart';
import 'package:bellbird/features/infinity_fm/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/radio_library_sheet.dart';
import 'package:bellbird/features/infinity_fm/radio_tune_sheet.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

EngineStatus _musicReady() => const EngineStatus(
  ready: true,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-npu-v79:0123456789ab',
  htpActive: true,
  modality: 'music',
);

Widget _wrapLocale(Locale locale, Widget child, {double textScale = 1.0}) {
  return MaterialApp(
    locale: locale,
    supportedLocales: AppStrings.supportedLocales,
    localizationsDelegates: AppStrings.localizationsDelegates,
    home: MediaQuery(
      data: MediaQueryData(
        size: const Size(360, 740),
        padding: const EdgeInsets.only(top: 32, bottom: 20),
        textScaler: TextScaler.linear(textScale),
      ),
      child: child,
    ),
  );
}

void main() {
  group('FmStationStore unified model & persistence', () {
    test('edit built-in station, restore default, and round-trip JSON', () {
      final store = FmStationStore();
      expect(store.stations.length, 7);

      final edited = store.updateStation(
        id: 'rainy_jazz',
        customName: '深夜爵士吧',
        caption: 'smoky late night trumpet and Rhodes',
        bpm: 88,
        paletteIndex: 2,
      );
      expect(edited, isNotNull);
      expect(edited!.isBuiltIn, isTrue);
      expect(edited.frequencyMhz, 91.8);
      expect(edited.customName, '深夜爵士吧');
      expect(store.hasBuiltInOverride('rainy_jazz'), isTrue);

      final free = store.suggestFreeFrequency(91.8);
      expect(free, isNot(91.8));
      expect(store.isFrequencyOccupied(free), isFalse);

      // Reject collision on occupied official frequency.
      expect(
        store.addCustomStation(
          frequencyMhz: 91.8,
          name: 'Conflict',
          caption: 'bad',
          bpm: 90,
          paletteIndex: 0,
        ),
        isNull,
      );

      final custom = store.addCustomStation(
        frequencyMhz: 93.6,
        name: '雨夜咖啡',
        caption: 'warm Rhodes piano in rain',
        bpm: 92,
        paletteIndex: 1,
        nowMs: 1700000000000,
      );
      expect(custom, isNotNull);
      expect(custom!.isBuiltIn, isFalse);
      expect(store.stations.length, 8);
      // Sorted ascending by FM frequency.
      final freqs = store.stations.map((s) => s.frequencyMhz).toList();
      expect(freqs, List<double>.of(freqs)..sort());

      final draft = store.saveLyricDraft(
        title: '夜行',
        rawLyrics: '[verse]\n街灯微亮',
        nowMs: 1700000001000,
      );
      store.recordProbe(
        const MusicQualityProbeRecord(
          mode: MusicRenderMode.turbo,
          elapsedMs: 15200,
          rtf: 15200 / 10240.0,
          testedAtMs: 1700000002000,
        ),
      );

      final json = store.toJsonString();
      final hydrated = FmStationStore()..loadFromJsonString(json);
      expect(hydrated.stations.length, 8);
      expect(hydrated.stationById('rainy_jazz').customName, '深夜爵士吧');
      expect(hydrated.stationById(custom.id).frequencyMhz, 93.6);
      expect(hydrated.lyricById(draft.id)?.title, '夜行');
      expect(hydrated.probeFor(MusicRenderMode.turbo)?.elapsedMs, 15200);

      // Restore built-in and delete custom.
      expect(hydrated.restoreDefault('rainy_jazz'), isTrue);
      expect(hydrated.hasBuiltInOverride('rainy_jazz'), isFalse);
      expect(hydrated.stationById('rainy_jazz').customName, isNull);
      expect(hydrated.deleteCustomStation(custom.id), isTrue);
      expect(hydrated.stations.length, 7);

      // Corrupt payload never throws or destroys state.
      hydrated.loadFromJsonString('{not valid json');
      expect(hydrated.stations.length, 7);
    });
  });

  group('Lyric stationery lossless parser & compiler', () {
    test('round-trips all 5 section kinds with zero brackets in display text', () {
      const source =
          '[verse]\n末班车开过微凉的长街\n车窗里亮起淡淡的月色\n\n'
          '[chorus]\n晚风穿过旧街角亮起的窗\n\n'
          '[instrumental]\n\n'
          '[bridge]\n如果这一站灯火还未熄灭\n\n'
          '[outro]\n就让旋律停在微风的边缘';

      final blocks = parseLyricsToBlocks(source);
      expect(blocks.map((b) => b.kind).toList(), [
        LyricSectionKind.verse,
        LyricSectionKind.chorus,
        LyricSectionKind.instrumental,
        LyricSectionKind.bridge,
        LyricSectionKind.outro,
      ]);
      for (final b in blocks) {
        expect(b.text.contains('['), isFalse);
        expect(b.text.contains(']'), isFalse);
      }

      expect(compileBlocksToLyrics(blocks), source);
      expect(stripLyricStructureTags(source).contains('['), isFalse);
    });

    test('parses plain blank-line prose into verse blocks cleanly', () {
      final blocks = parseLyricsToBlocks('Line one\nLine two\n\nLine three');
      expect(blocks.length, 2);
      expect(blocks[0].kind, LyricSectionKind.verse);
      expect(blocks[1].kind, LyricSectionKind.verse);
      expect(
        compileBlocksToLyrics(blocks),
        '[verse]\nLine one\nLine two\n\n[verse]\nLine three',
      );
    });
  });

  group('MusicRadioController Wave 2 flows', () {
    test('256f (10.24s) probe measures steady renderFlow->playing RTF and persists', () async {
      int clockMs = 1000;
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReady());
      final ctrl = MusicRadioController(
        bridge: fake,
        nowMs: () => clockMs,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl.activate();

      await ctrl.probeRenderMode(MusicRenderMode.turbo);
      expect(fake.musicStartCalls.length, 1);
      final req =
          jsonDecode(fake.musicStartCalls.last.requestJson)
              as Map<String, dynamic>;
      expect(req['duration_secs'], 10.24);
      expect(req['quality_profile'], 'balanced');
      expect(req['language'], 'auto');
      expect(ctrl.probingRenderMode, MusicRenderMode.turbo);

      final segId = fake.musicStartCalls.last.segmentId;
      // Simulate cold encoding taking 4s before renderingFlow begins.
      clockMs = 5000;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.renderingFlow,
          segmentId: segId,
        ),
      );
      await pumpEventQueue();

      // Steady-state 256f render completes in 10.24s (RTF == 1.00x).
      clockMs = 15240;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          stage: MusicGenStage.done,
          durationMs: 10240,
          segmentId: segId,
        ),
      );
      await pumpEventQueue();

      expect(ctrl.probingRenderMode, isNull);
      final rec = ctrl.probeRecords[MusicRenderMode.turbo];
      expect(rec, isNotNull);
      expect(rec!.elapsedMs, 10240);
      expect(rec.rtf, closeTo(1.0, 0.001));
      expect(fake.musicSaveStudioCalls, greaterThanOrEqualTo(1));
      expect(fake.musicStudioJson, isNotNull);
      ctrl.dispose();
    });

    test('saveCurrentClip links activeLyricId for 1-lyric to N-songs lineage', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReady());
      final ctrl = MusicRadioController(
        bridge: fake,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl.activate();

      final draft = await ctrl.saveLyricDraft(
        title: '末班车',
        rawLyrics: '[verse]\n末班车开过微凉的长街',
      );
      await ctrl.applyTune(
        ctrl.tune.copyWith(
          customLyrics: draft.rawLyrics,
          activeLyricId: draft.id,
        ),
      );
      expect(await ctrl.saveCurrentClip(title: '末班车 · 暮色人声'), isTrue);
      expect(ctrl.favorites.first.lyricId, draft.id);
      ctrl.dispose();
    });
  });

  group('Wave 2 UI widgets & responsive overflow checks', () {
    testWidgets('Stationery editor displays zero brackets and toggles structure popover', (tester) async {
      LyricStationeryResult? result;
      await tester.pumpWidget(
        _wrapLocale(
          const Locale('zh', 'CN'),
          Builder(
            builder: (ctx) => Scaffold(
              body: TextButton(
                key: const Key('open_stationery'),
                onPressed: () async {
                  result = await showLyricStationerySheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    initialTitle: '末班车',
                    initialRawLyrics: '[verse]\n末班车开过微凉的长街',
                  );
                },
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('open_stationery')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);
      expect(find.textContaining('[verse]'), findsNothing);
      expect(find.textContaining('[chorus]'), findsNothing);

      // Tap margin vertical line to open popover, choose Chorus, add Interlude.
      await tester.tap(find.byKey(const Key('stationery_margin_0')));
      await tester.pump();
      await tester.tap(find.byKey(const Key('stationery_pick_chorus')));
      await tester.pump();
      await tester.tap(find.byKey(const Key('stationery_margin_0')));
      await tester.pump();
      await tester.tap(find.byKey(const Key('stationery_add_interlude')));
      await tester.pump();
      expect(find.byKey(const Key('stationery_interlude_1')), findsOneWidget);

      await tester.tap(find.byKey(const Key('stationery_save_sing_btn')));
      await tester.pumpAndSettle();
      expect(result, isNotNull);
      expect(result!.saveAndSing, isTrue);
      expect(result!.rawLyrics, contains('[chorus]'));
      expect(result!.rawLyrics, contains('[instrumental]'));
      expect(tester.takeException(), isNull);
    });

    testWidgets('Archive separates Songs | Lyrics and filters 1-lyric to N-songs lineage', (tester) async {
      final draft = LyricDraft.builtInSamples.first;
      final songs = [
        MusicFavorite(
          id: 'fav_1',
          title: '末班车 · 暮色人声',
          presetId: 'indie_vocal',
          seed: 101,
          bpm: 96,
          caption: 'indie',
          durationMs: 28000,
          sizeBytes: 5376044,
          createdAtMs: 1700000000002,
          lyricId: draft.id,
        ),
        MusicFavorite(
          id: 'fav_2',
          title: '末班车 · 雨夜爵士版',
          presetId: 'rainy_jazz',
          seed: 102,
          bpm: 92,
          caption: 'jazz',
          durationMs: 28000,
          sizeBytes: 5376044,
          createdAtMs: 1700000000001,
          lyricId: draft.id,
        ),
        const MusicFavorite(
          id: 'fav_3',
          title: '深夜钢琴',
          presetId: 'lofi_piano',
          seed: 103,
          bpm: 84,
          caption: 'lofi',
          durationMs: 28000,
          sizeBytes: 5376044,
          createdAtMs: 1700000000000,
        ),
      ];

      await tester.pumpWidget(
        _wrapLocale(
          const Locale('zh', 'CN'),
          Builder(
            builder: (ctx) => Scaffold(
              body: TextButton(
                key: const Key('open_archive'),
                onPressed: () {
                  showRadioStationLibrarySheet(
                    context: ctx,
                    palette: MorandiPalette.slateMist,
                    favorites: songs,
                    lyrics: LyricDraft.builtInSamples,
                    playingFavoriteId: 'fav_1',
                    playbackState: MusicPlaybackState.playing,
                    initialTab: 1,
                    onPlayFavorite: (_) {},
                    onDeleteFavorite: (_) async => true,
                    onSelectLyric: (_) {},
                    onSwitchToInstrumental: () {},
                  );
                },
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('open_archive')));
      await tester.pumpAndSettle();

      // Verify `2 首曲 ›` count badge and drill-in filter.
      expect(find.text('2 首曲 ›'), findsOneWidget);
      await tester.tap(find.byKey(Key('radio_lyric_count_${draft.id}')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('radio_songs_filter_label')), findsOneWidget);
      expect(find.byKey(const Key('radio_fav_play_fav_1')), findsOneWidget);
      expect(find.byKey(const Key('radio_fav_play_fav_2')), findsOneWidget);
      expect(find.byKey(const Key('radio_fav_play_fav_3')), findsNothing);

      // Clear filter -> shows all 3 songs.
      await tester.tap(find.byKey(const Key('radio_songs_clear_filter_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('radio_fav_play_fav_3')), findsOneWidget);
      expect(tester.takeException(), isNull);
    });

    for (final locale in [
      const Locale('zh', 'CN'),
      const Locale('en', 'US'),
      const Locale('es', 'ES'),
      const Locale('th', 'TH'),
    ]) {
      testWidgets(
        '320dp & 360dp @ 1.35x zero overflow across Composer, Station Editor, Stationery, Archive (${locale.languageCode})',
        (tester) async {
          for (final width in [320.0, 360.0]) {
            tester.view.physicalSize = Size(width * 2, 720 * 2);
            tester.view.devicePixelRatio = 2.0;
            addTearDown(tester.view.reset);

            await tester.pumpWidget(
              MaterialApp(
                locale: locale,
                supportedLocales: AppStrings.supportedLocales,
                localizationsDelegates: AppStrings.localizationsDelegates,
                home: MediaQuery(
                  data: MediaQueryData(
                    size: Size(width, 720),
                    padding: const EdgeInsets.only(top: 28, bottom: 16),
                    textScaler: const TextScaler.linear(1.35),
                  ),
                  child: Builder(
                    builder: (ctx) => Scaffold(
                      body: Column(
                        children: [
                          TextButton(
                            key: const Key('o_composer'),
                            onPressed: () => showRadioTuneSheet(
                              context: ctx,
                              palette: MorandiPalette.slateMist,
                              currentTune: const MusicTuneConfig(),
                              hooks: RadioComposerHooks(
                                probeRecords: const {
                                  MusicRenderMode.extreme:
                                      MusicQualityProbeRecord(
                                        mode: MusicRenderMode.extreme,
                                        elapsedMs: 9600,
                                        rtf: 0.94,
                                        testedAtMs: 1,
                                      ),
                                },
                                onProbeRenderMode: (_, _) async {},
                              ),
                            ),
                            child: const Text('c'),
                          ),
                          TextButton(
                            key: const Key('o_editor'),
                            onPressed: () => showFmStationEditorSheet(
                              context: ctx,
                              palette: MorandiPalette.slateMist,
                              allStations: FmStation.defaultStations,
                            ),
                            child: const Text('e'),
                          ),
                          TextButton(
                            key: const Key('o_stationery'),
                            onPressed: () => showLyricStationerySheet(
                              context: ctx,
                              palette: MorandiPalette.slateMist,
                              initialTitle: '末班车',
                              initialRawLyrics: '[chorus]\n晚风穿过旧街角',
                            ),
                            child: const Text('s'),
                          ),
                          TextButton(
                            key: const Key('o_archive'),
                            onPressed: () => showRadioStationLibrarySheet(
                              context: ctx,
                              palette: MorandiPalette.slateMist,
                              favorites: const [
                                MusicFavorite(
                                  id: 'f1',
                                  title: 'Evening Piano',
                                  presetId: 'lofi_piano',
                                  seed: 1,
                                  bpm: 84,
                                  caption: 'lofi',
                                  durationMs: 28000,
                                  sizeBytes: 1024,
                                  createdAtMs: 1,
                                ),
                              ],
                              lyrics: LyricDraft.builtInSamples,
                              playingFavoriteId: null,
                              onPlayFavorite: (_) {},
                              onDeleteFavorite: (_) async => true,
                              onSelectLyric: (_) {},
                              onSwitchToInstrumental: () {},
                            ),
                            child: const Text('a'),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            );

            for (final btnKey in [
              const Key('o_composer'),
              const Key('o_editor'),
              const Key('o_stationery'),
              const Key('o_archive'),
            ]) {
              await tester.tap(find.byKey(btnKey));
              await tester.pumpAndSettle();
              expect(tester.takeException(), isNull);
              Navigator.of(tester.element(find.byType(Scaffold).last)).pop();
              await tester.pumpAndSettle();
            }
          }
        },
      );
    }
  });
}
