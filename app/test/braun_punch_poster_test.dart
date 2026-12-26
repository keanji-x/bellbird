import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_coordinator.dart';
import 'package:bellbird/features/infinity_fm/poster/braun_punch_codec.dart';
import 'package:bellbird/features/infinity_fm/poster/braun_radio_import_sheet.dart';
import 'package:bellbird/features/infinity_fm/poster/braun_radio_poster.dart';
import 'package:bellbird/features/infinity_fm/poster/braun_radio_share_sheet.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_sheets.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_store.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/library/radio_library_sheet.dart';
import 'package:bellbird/features/infinity_fm/studio/radio_tune_sheet.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

PunchMatrix _testMatrix(PunchTier tier, {int payloadBytes = 64}) {
  final bits = Uint8List(tier.cols * tier.rows);
  for (var y = 0; y < tier.rows; y++) {
    for (var x = 0; x < tier.cols; x++) {
      if (!tier.isAnchorCell(x, y)) {
        bits[y * tier.cols + x] = (x + y) & 1;
      }
    }
  }
  return PunchMatrix(
    tier: tier,
    bits: bits,
    payloadBytes: payloadBytes,
    isDeflated: false,
  );
}

Widget _wrapApp(Widget home, {AppLanguageController? lang}) {
  final controller = lang ?? AppLanguageController();
  return AppLanguageScope(
    controller: controller,
    child: MaterialApp(
      locale: const Locale('zh', 'CN'),
      home: Scaffold(body: home),
    ),
  );
}

void main() {
  group('BraunPunchCodec (data models & bridge response parsing)', () {
    test('parseEncodedPunchMatrixResult handles ok, overflow, and errors', () {
      final bits = _testMatrix(PunchTier.t1).bits;
      final ok = parseEncodedPunchMatrixResult({
        'ok': true,
        'tierId': 1,
        'bits': bits,
        'payloadBytes': 150,
        'isDeflated': true,
      });
      expect(ok.matrix, isNotNull);
      expect(ok.matrix!.tier, PunchTier.t1);
      expect(ok.matrix!.payloadBytes, 150);
      expect(ok.matrix!.isDeflated, isTrue);
      expect(ok.overflow, isNull);
      expect(ok.errorReason, isNull);

      final overflow = parseEncodedPunchMatrixResult({
        'ok': false,
        'reason': 'fieldTooLong',
        'fieldName': 'title',
        'requiredBytes': 85,
        'maxBytes': 80,
        'canFitWithoutLyrics': false,
      });
      expect(overflow.matrix, isNull);
      expect(overflow.overflow!.reason, PunchExceedReason.fieldTooLong);
      expect(overflow.overflow!.fieldName, 'title');
      expect(overflow.overflow!.requiredBytes, 85);
      expect(overflow.overflow!.maxBytes, 80);
      expect(overflow.canFitWithoutLyrics, isFalse);

      final compressed = parseEncodedPunchMatrixResult({
        'ok': false,
        'reason': 'compressedTooLarge',
        'fieldName': null,
        'requiredBytes': 400,
        'maxBytes': 324,
        'canFitWithoutLyrics': true,
      });
      expect(compressed.overflow!.reason, PunchExceedReason.compressedTooLarge);
      expect(compressed.canFitWithoutLyrics, isTrue);

      expect(parseEncodedPunchMatrixResult(null).errorReason, 'channel_error');
      expect(
        parseEncodedPunchMatrixResult({'ok': false, 'reason': 'invalidPayload'})
            .errorReason,
        'invalidPayload',
      );
      expect(
        parseEncodedPunchMatrixResult({
          'ok': true,
          'tierId': 0,
          'bits': Uint8List(4),
          'payloadBytes': 10,
        }).errorReason,
        'invalid_response',
      );
    });

    test('resolves free FM frequencies avoiding collisions', () {
      final r1 = resolveFreeFrequencyMhz(93.6, FmStation.defaultStations);
      expect(r1.relocated, isFalse);
      expect(r1.frequencyMhz, 93.6);

      final r2 = resolveFreeFrequencyMhz(88.4, FmStation.defaultStations);
      expect(r2.relocated, isTrue);
      expect(r2.frequencyMhz, isNot(88.4));
      for (final s in FmStation.defaultStations) {
        expect((s.frequencyMhz - r2.frequencyMhz).abs(), greaterThanOrEqualTo(0.15));
      }
    });

    test('rejects contradictory builtin flags in parseDecodedPunchPayload', () {
      expect(
        parseDecodedPunchPayload({
          'isTrack': false,
          'isRolling': false,
          'usesBuiltinCaption': true,
          'paletteIndex': 1,
          'frequencyMhz': 93.6,
          'bpm': 92,
          'builtinStationIdx': 255,
          'seed': 0,
          'title': 'bad',
          'stationName': 'FM',
          'caption': 'stereo',
          'lyrics': '',
        }),
        isNull,
      );
    });

    test('cached track payload never leaks active composer lyrics or caption', () {
      final cachedNoLyric = const MusicCachedTrack(
        id: 'cached_1',
        title: '历史曲目',
        presetId: 'lofi_piano',
        seed: 4242,
        bpm: 84,
        caption: 'cached warm piano',
        durationMs: 28160,
        sizeBytes: 5400000,
        createdAtMs: 1000,
      );
      final p1 = buildPunchPayloadForCachedTrack(
        cachedNoLyric,
        station: FmStation.byId('lofi_piano'),
        stationDisplayName: '深夜钢琴',
        lyric: null,
        fallbackTitle: 'Infinity FM',
      );
      expect(p1.isTrack, isTrue);
      expect(p1.seed, 4242);
      expect(p1.title, '历史曲目');
      expect(p1.caption, 'cached warm piano');
      expect(p1.lyrics, isEmpty);

      final pMissing = buildPunchPayloadForCachedTrack(
        null,
        station: null,
        stationDisplayName: '',
        lyric: null,
        fallbackTitle: 'Infinity FM',
      );
      expect(pMissing.isTrack, isTrue);
      expect(pMissing.seed, 0);
      expect(pMissing.caption, isEmpty);
      expect(pMissing.lyrics, isEmpty);
    });

    test(
      'createCustomStation(select: false) + applyTune(seedOverride:) starts once with exact seed',
      () async {
        final bridge = FakeVoicePlatformBridge();
        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.loadStudio();
        final created = await ctrl.createCustomStation(
          frequencyMhz: 93.6,
          name: '夜行台',
          caption: 'felt piano, soft rain',
          bpm: 92,
          paletteIndex: 3,
          select: false,
        );
        expect(created, isNotNull);
        expect(bridge.musicStartCalls, isEmpty);

        await ctrl.applyTune(
          MusicTuneConfig(
            presetId: created!.id,
            stationSnapshot: created,
            customCaption: created.caption,
            bpm: created.bpm,
          ),
          startImmediately: true,
          seedOverride: 123456,
        );
        expect(bridge.musicStartCalls.length, 1);
        expect(bridge.musicStartCalls.first.seed, 123456);
        final req = jsonDecode(bridge.musicStartCalls.first.requestJson) as Map;
        expect(req['seed'], 123456);
      },
    );
  });

  group('BraunRadioPoster & Sheets UI', () {
    test('7 official stations map to 7 distinct OKLCH palettes and poster themes preserve optical invariants', () {
      expect(BraunPunchCodec.maxPaletteIndex, 7);
      expect(FmStation.defaultStations, hasLength(7));
      final mapping = {
        for (final st in FmStation.defaultStations) st.id: st.paletteIndex,
      };
      expect(mapping, {
        'lofi_piano': 1, // slateMist
        'rainy_jazz': 4, // lilacSmoke
        'morning_folk': 3, // oatKhaki (light aluminum)
        'focus_ambient': 6, // celadonPorcelain (light ceramic)
        'city_pop': 0, // dustyRose
        'tea_chamber': 2, // sageAsh
        'indie_vocal': 5, // terracotta
      });
      expect(mapping.values.toSet(), hasLength(7));

      double luma(Color c) =>
          (0.299 * c.r + 0.587 * c.g + 0.114 * c.b) * 255.0;

      for (var i = 0; i < MorandiPalette.allPalettes.length; i++) {
        final pal = MorandiPalette.byIndex(i);
        final theme = BraunRadioChassisTheme.forPaletteIndex(i);
        expect(theme, equals(BraunRadioChassisTheme.fromPalette(pal)));
        expect(theme.isLight, equals(pal.isLight));
        expect(theme.bodyTop, equals(pal.surfaceTop));
        expect(theme.bodyBottom, equals(pal.surfaceBottom));
        expect(theme.accent, equals(pal.accent));

        final grilleL = luma(theme.grillePlate);
        final capL = luma(theme.rivetCap);
        final grooveL = luma(theme.rivetGroove);
        final hexL = luma(theme.rivetHex);
        final accL = luma(theme.accent);
        expect(grooveL, lessThanOrEqualTo(112.0), reason: pal.key);
        expect(capL - grooveL, greaterThanOrEqualTo(55.0), reason: pal.key);
        expect((capL - hexL).abs(), greaterThanOrEqualTo(20.0), reason: pal.key);
        expect((capL - accL).abs(), greaterThanOrEqualTo(20.0), reason: pal.key);
        if (pal.isLight) {
          expect(grilleL, greaterThan(135.0), reason: pal.key);
          expect(grilleL - luma(theme.dotOnOuter), greaterThan(100.0));
          expect(grilleL - luma(theme.dotOnCenter), greaterThan(100.0));
        } else {
          expect(grilleL, lessThan(135.0), reason: pal.key);
          expect(luma(theme.dotOnOuter) - grilleL, greaterThan(100.0));
          expect(luma(theme.dotOnCenter) - grilleL, greaterThan(100.0));
        }

        final parsed = parseDecodedPunchPayload({
          'isTrack': true,
          'isRolling': false,
          'usesBuiltinCaption': false,
          'paletteIndex': i,
          'frequencyMhz': 93.6,
          'bpm': 92,
          'builtinStationIdx': 255,
          'seed': 1001,
          'title': 't',
          'stationName': 's',
          'caption': 'c',
          'lyrics': '',
        });
        expect(parsed?.paletteIndex, equals(i));
      }
    });

    testWidgets('renders BraunRadioPoster across all 8 OKLCH palettes', (
      tester,
    ) async {
      for (var pIdx = 0; pIdx < 8; pIdx++) {
        final payload = PunchPayload(
          isTrack: true,
          usesBuiltinCaption: false,
          paletteIndex: pIdx,
          frequencyMhz: 93.6,
          bpm: 92,
          builtinStationIdx: 255,
          seed: 1001 + pIdx,
          title: '末班车',
          stationName: '夜行电台',
          caption: '温暖毛毡钢琴',
          lyrics: '路灯拉长影子\n耳机里循环你的晚安',
        );
        final matrix = _testMatrix(PunchTier.t1);
        await tester.pumpWidget(
          _wrapApp(
            Center(
              child: SizedBox(
                width: 300,
                child: BraunRadioPoster(payload: payload, matrix: matrix),
              ),
            ),
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('braun_radio_poster_card')), findsOneWidget);
        expect(
          find.byKey(const Key('braun_radio_poster_grille')),
          findsOneWidget,
        );
        expect(find.text('bellbird'), findsOneWidget);
        expect(find.text('末班车'), findsOneWidget);
        expect(find.textContaining('RS 25%'), findsNothing);
      }

      // Station poster bottom nameplate displays RS-ECC instead of RS 25%.
      const stationPayload = PunchPayload(
        isTrack: false,
        usesBuiltinCaption: true,
        paletteIndex: 1,
        frequencyMhz: 88.4,
        bpm: 84,
        builtinStationIdx: 0,
        seed: 0,
        title: '深夜钢琴',
        stationName: '深夜钢琴',
        caption: '',
        lyrics: '',
      );
      final stationMatrix = _testMatrix(PunchTier.t0);
      await tester.pumpWidget(
        _wrapApp(
          Center(
            child: SizedBox(
              width: 300,
              child: BraunRadioPoster(
                payload: stationPayload,
                matrix: stationMatrix,
                isCustomStation: false,
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(find.textContaining('RS-ECC'), findsWidgets);
      expect(find.textContaining('RS 25%'), findsNothing);
    });

    testWidgets(
      'share sheet shows .wav for tracks, hides .wav for custom stations, and handles over-capacity',
      (tester) async {
        tester.view.physicalSize = const Size(1080, 2200);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final bridge = FakeVoicePlatformBridge();
        const trackPayload = PunchPayload(
          isTrack: true,
          usesBuiltinCaption: false,
          paletteIndex: 3,
          frequencyMhz: 93.6,
          bpm: 92,
          builtinStationIdx: 255,
          seed: 1001,
          title: '末班车',
          stationName: '夜行电台',
          caption: '温暖毛毡钢琴',
          lyrics: '路灯拉长影子',
        );

        await tester.pumpWidget(
          _wrapApp(
            Builder(
              builder: (ctx) => ElevatedButton(
                onPressed: () => showBraunRadioShareSheet(
                  context: ctx,
                  palette: MorandiPalette.oatKhaki,
                  payload: trackPayload,
                  bridge: bridge,
                  wavKind: 'favorite',
                  wavId: 'fav_1',
                ),
                child: const Text('open_track'),
              ),
            ),
          ),
        );
        await tester.tap(find.text('open_track'));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_share_wav_btn')), findsOneWidget);
        expect(find.textContaining('口令'), findsNothing);
        await tester.tap(find.byKey(const Key('radio_share_wav_btn')));
        await tester.pump();
        expect(bridge.musicShareWavCalls, 1);

        // Close and open as custom station without wavKind/wavId.
        await tester.tap(find.byKey(const Key('radio_share_close_btn')));
        await tester.pumpAndSettle();

        await tester.pumpWidget(
          _wrapApp(
            Builder(
              builder: (ctx) => ElevatedButton(
                onPressed: () => showBraunRadioShareSheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  payload: trackPayload.withoutLyrics(),
                  bridge: bridge,
                  isCustomStation: true,
                ),
                child: const Text('open_station'),
              ),
            ),
          ),
        );
        await tester.tap(find.text('open_station'));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_share_wav_btn')), findsNothing);
        expect(find.byKey(const Key('radio_share_poster_btn')), findsOneWidget);
        final saveGalleryBtn = find.byKey(
          const Key('radio_share_save_gallery_btn'),
        );
        expect(saveGalleryBtn, findsOneWidget);
        await tester.ensureVisible(saveGalleryBtn);
        await tester.tap(saveGalleryBtn);
        for (var i = 0; i < 20 && bridge.musicSavePosterCalls == 0; i++) {
          await tester.runAsync(
            () => Future<void>.delayed(const Duration(milliseconds: 25)),
          );
          await tester.pump();
        }
        await tester.pumpAndSettle();
        expect(bridge.musicSavePosterCalls, 1);

        // Over-capacity payload allows honest one-tap switch to station-only poster.
        final hugeLyrics = List.generate(
          65,
          (i) => '独特诗句${i}_x${i * 31 % 997}_abcdefghij',
        ).join('\n');
        final overPayload = PunchPayload(
          isTrack: true,
          usesBuiltinCaption: false,
          paletteIndex: 1,
          frequencyMhz: 95.2,
          bpm: 96,
          builtinStationIdx: 255,
          seed: 7,
          title: '长歌行',
          stationName: '夜行台',
          caption: 'felt piano, soft rain',
          lyrics: hugeLyrics,
        );
        await tester.tap(find.byKey(const Key('radio_share_close_btn')));
        await tester.pumpAndSettle();
        await tester.pumpWidget(
          _wrapApp(
            Builder(
              builder: (ctx) => ElevatedButton(
                onPressed: () => showBraunRadioShareSheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  payload: overPayload,
                  bridge: bridge,
                ),
                child: const Text('open_over'),
              ),
            ),
          ),
        );
        await tester.tap(find.text('open_over'));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('radio_share_over_capacity_banner')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('braun_radio_poster_card')),
          findsNothing,
        );
        await tester.tap(find.byKey(const Key('radio_share_strip_lyrics_btn')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('braun_radio_poster_card')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'import sheet displays relocated frequency and returns user choice',
      (tester) async {
        BraunPosterImportAction? chosen;
        const payload = PunchPayload(
          isTrack: true,
          usesBuiltinCaption: false,
          paletteIndex: 0,
          frequencyMhz: 88.4,
          bpm: 92,
          builtinStationIdx: 255,
          seed: 2048,
          title: '暮色漫游',
          stationName: '暮色电台',
          caption: 'warm rhodes and vinyl dust',
          lyrics: '路灯轻轻亮起',
        );
        await tester.pumpWidget(
          _wrapApp(
            Builder(
              builder: (ctx) => ElevatedButton(
                onPressed: () async {
                  chosen = await showBraunRadioImportSheet(
                    context: ctx,
                    payload: payload,
                    tierId: 1,
                    resolvedFrequencyMhz: 88.6,
                    frequencyRelocated: true,
                  );
                },
                child: const Text('open_import'),
              ),
            ),
          ),
        );
        await tester.tap(find.text('open_import'));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_import_freq_label')), findsOneWidget);
        expect(find.textContaining('88.6'), findsOneWidget);
        await tester.tap(find.byKey(const Key('radio_import_play_now_btn')));
        await tester.pumpAndSettle();
        expect(chosen, BraunPosterImportAction.importAndPlay);
      },
    );

    testWidgets('composer, library, and station editor expose Wave 5 icons', (
      tester,
    ) async {
      int importClicks = 0;
      int favShareClicks = 0;
      int stationShareClicks = 0;

      final fav = MusicFavorite(
        id: 'fav_wave5',
        title: '末班车',
        presetId: 'lofi_piano',
        seed: 1001,
        bpm: 84,
        caption: 'felt piano',
        durationMs: 28160,
        sizeBytes: 5400000,
        createdAtMs: 1000,
      );

      // Library sheet: import button + song row share button.
      await tester.pumpWidget(
        _wrapApp(
          Builder(
            builder: (ctx) => ElevatedButton(
              onPressed: () => showRadioStationLibrarySheet(
                context: ctx,
                palette: MorandiPalette.slateMist,
                favorites: [fav],
                lyrics: const [],
                playingFavoriteId: null,
                onPlayFavorite: (_) {},
                onDeleteFavorite: (_) async => true,
                onShareFavorite: (_) => favShareClicks++,
                onImportPoster: () => importClicks++,
                onSelectLyric: (_) {},
                onSwitchToInstrumental: () {},
              ),
              child: const Text('open_lib'),
            ),
          ),
        ),
      );
      await tester.tap(find.text('open_lib'));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('radio_library_import_poster_btn')));
      await tester.tap(find.byKey(const Key('radio_fav_share_fav_wave5')));
      expect(importClicks, 1);
      expect(favShareClicks, 1);
      Navigator.of(tester.element(find.byKey(const Key('radio_library_sheet'))))
          .pop();
      await tester.pumpAndSettle();

      // Composer sheet: import poster icon.
      await tester.pumpWidget(
        _wrapApp(
          Builder(
            builder: (ctx) => ElevatedButton(
              onPressed: () => showRadioTuneSheet(
                context: ctx,
                palette: MorandiPalette.slateMist,
                currentTune: const MusicTuneConfig(),
                hooks: RadioComposerHooks(
                  onImportPoster: () => importClicks++,
                ),
              ),
              child: const Text('open_tune'),
            ),
          ),
        ),
      );
      await tester.tap(find.text('open_tune'));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('radio_tune_import_poster_btn')));
      await tester.pumpAndSettle();
      expect(importClicks, 2);

      // Station editor sheet (existing custom station): share icon.
      final custom = const FmStation(
        id: 'fm_custom_1',
        frequencyMhz: 93.6,
        customName: '夜行台',
        caption: 'felt piano',
        bpm: 90,
        keyscale: 'C min',
        timesignature: '4/4',
        paletteIndex: 3,
        isBuiltIn: false,
      );
      await tester.pumpWidget(
        _wrapApp(
          Builder(
            builder: (ctx) => ElevatedButton(
              onPressed: () => showFmStationEditorSheet(
                context: ctx,
                palette: MorandiPalette.oatKhaki,
                allStations: [...FmStation.defaultStations, custom],
                existingStation: custom,
                onShareStation: () => stationShareClicks++,
              ),
              child: const Text('open_editor'),
            ),
          ),
        ),
      );
      await tester.tap(find.text('open_editor'));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('fm_station_share_btn')));
      expect(stationShareClicks, 1);
    });

    testWidgets(
      'BraunVoiceHome imports posters via in-app picker, avoids double start, forwards seed, and reports full notebook honestly',
      (tester) async {
        tester.view.physicalSize = const Size(1080, 2400);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final bridge = FakeVoicePlatformBridge(
          appLanguage: 'zh',
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'music.qtts',
            supportsStyleControl: false,
            htpActive: true,
            modality: 'music',
          ),
        );
        // Fill lyric notebook to exact capacity so importing lyrics fails honestly.
        final fullStore = FmStationStore();
        for (var i = 0; i < FmStationStore.maxUserLyrics; i++) {
          fullStore.saveLyricDraft(
            title: 'draft_$i',
            rawLyrics: 'line $i',
            nowMs: 1000 + i,
          );
        }
        bridge.musicStudioJson = fullStore.toJsonString();
        bridge.musicFavorites = const [
          MusicFavorite(
            id: 'fav_warm_import_1',
            title: 'Warm Track',
            presetId: 'rainy_jazz',
            seed: 201,
            bpm: 92,
            caption: 'warm jazz',
            durationMs: 30000,
            sizeBytes: 5760044,
            createdAtMs: 1700000000000,
          ),
        ];

        bridge.musicPickPosterResult = (
          ok: true,
          code: 'OK',
          tier: 0,
          rotationDeg: 0,
          payload: <String, Object?>{
            'isTrack': true,
            'isRolling': false,
            'usesBuiltinCaption': false,
            'paletteIndex': 3,
            'frequencyMhz': 93.6,
            'bpm': 92,
            'builtinStationIdx': 255,
            'seed': 7777,
            'title': '第一台',
            'stationName': '第一台',
            'caption': 'warm piano',
            'lyrics': '应该触发词稿本已满提示',
          },
        );

        await tester.pumpWidget(
          _wrapApp(
            BraunVoiceHome(bridge: bridge),
            lang: AppLanguageController(AppLanguage.zh),
          ),
        );
        await tester.pumpAndSettle();

        // Open library sheet (station playlist), drill into Favorites, trigger in-app Photo Picker import.
        await tester.tap(find.byKey(const Key('music_library_btn')));
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('radio_open_favorites_subview_btn')),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('radio_library_import_poster_btn')),
        );
        await tester.pumpAndSettle();

        expect(find.text('第一台'), findsOneWidget);
        await tester.tap(find.byKey(const Key('radio_import_play_now_btn')));
        for (var i = 0; i < 6; i++) {
          await tester.pump(const Duration(milliseconds: 120));
        }

        // Single start with exact decoded seed (no double start!).
        expect(bridge.musicStartCalls.length, 1);
        expect(bridge.musicStartCalls.first.seed, 7777);
        final req =
            jsonDecode(bridge.musicStartCalls.first.requestJson) as Map;
        expect(req['seed'], 7777);

        // Honest partial-failure notice when lyric notebook is full.
        expect(
          find.textContaining('电台已导入，但词稿本已满'),
          findsOneWidget,
        );

        // Second in-app import with saveOnly must not trigger another playback start.
        bridge.musicPickPosterResult = (
          ok: true,
          code: 'OK',
          tier: 0,
          rotationDeg: 0,
          payload: <String, Object?>{
            'isTrack': false,
            'isRolling': false,
            'usesBuiltinCaption': false,
            'paletteIndex': 1,
            'frequencyMhz': 97.4,
            'bpm': 100,
            'builtinStationIdx': 255,
            'seed': 0,
            'title': '第二台',
            'stationName': '第二台',
            'caption': 'ambient synth',
            'lyrics': '',
          },
        );
        await tester.tap(
          find.byKey(const Key('radio_library_import_poster_btn')),
        );
        for (var i = 0; i < 8; i++) {
          await tester.pump(const Duration(milliseconds: 100));
        }
        expect(find.text('第二台'), findsOneWidget);
        await tester.tap(find.byKey(const Key('radio_import_save_only_btn')));
        for (var i = 0; i < 6; i++) {
          await tester.pump(const Duration(milliseconds: 120));
        }
        expect(bridge.musicStartCalls.length, 1);
        expect(find.byKey(const Key('braun_radio_import_sheet')), findsNothing);
      },
    );

    test(
      '[P1-1] historical track exports omit user lyrics modified after recording or with invalid timestamps',
      () {
        const draftId = 'lyric_user_priv';
        // t=1000 original draft
        final store = FmStationStore();
        final original = LyricDraft(
          id: draftId,
          title: '原稿',
          rawLyrics: '录制时的原始公开歌词',
          isBuiltIn: false,
          updatedAtMs: 1000,
        );
        // t=2000 track recorded
        final cached = MusicCachedTrack(
          id: 'cached_t2',
          title: '旧歌缓存',
          presetId: 'lofi_piano',
          seed: 555,
          bpm: 84,
          caption: 'warm piano',
          durationMs: 28160,
          sizeBytes: 5400000,
          createdAtMs: 2000,
          lyricId: draftId,
        );
        final fav = MusicFavorite(
          id: 'fav_t2',
          title: '旧歌收藏',
          presetId: 'lofi_piano',
          seed: 555,
          bpm: 84,
          caption: 'warm piano',
          durationMs: 28160,
          sizeBytes: 5400000,
          createdAtMs: 2000,
          lyricId: draftId,
        );
        // Unedited draft (t=1000 <= t=2000) is included safely.
        expect(
          buildPunchPayloadForCachedTrack(
            cached,
            station: FmStation.byId('lofi_piano'),
            stationDisplayName: '深夜钢琴',
            lyric: original,
            fallbackTitle: 'FM',
          ).lyrics,
          '录制时的原始公开歌词',
        );
        expect(
          buildPunchPayloadForFavorite(
            fav,
            station: FmStation.byId('lofi_piano'),
            stationDisplayName: '深夜钢琴',
            lyric: original,
            fallbackTitle: 'FM',
          ).lyrics,
          '录制时的原始公开歌词',
        );

        // t=3000 user rewrites the SAME lyricId into private content.
        final edited = original.copyWith(
          rawLyrics: 't3_PRIVATE_SECRET_DO_NOT_LEAK',
          updatedAtMs: 3000,
        );
        store.saveLyricDraft(
          title: '私稿',
          rawLyrics: edited.rawLyrics,
          nowMs: 3000,
        );
        final cachedPayload = buildPunchPayloadForCachedTrack(
          cached,
          station: FmStation.byId('lofi_piano'),
          stationDisplayName: '深夜钢琴',
          lyric: edited,
          fallbackTitle: 'FM',
        );
        final favPayload = buildPunchPayloadForFavorite(
          fav,
          station: FmStation.byId('lofi_piano'),
          stationDisplayName: '深夜钢琴',
          lyric: edited,
          fallbackTitle: 'FM',
        );
        expect(cachedPayload.lyrics, isEmpty);
        expect(favPayload.lyrics, isEmpty);

        // Invalid/zero timestamps fail closed for user drafts, while immutable built-ins stay allowed.
        final noTsDraft = original.copyWith(updatedAtMs: 0);
        expect(
          resolveHistoricalTrackLyrics(lyric: noTsDraft, trackCreatedAtMs: 2000),
          isEmpty,
        );
        expect(
          resolveHistoricalTrackLyrics(lyric: original, trackCreatedAtMs: 0),
          isEmpty,
        );
        expect(
          resolveHistoricalTrackLyrics(
            lyric: LyricDraft.builtInSamples.first,
            trackCreatedAtMs: 0,
          ),
          isNotEmpty,
        );
      },
    );

    test(
      '[P1-5] imported seed advances _nextSeed to prevent duplicate skipNext/prebuffer seeds and preserves valid seed 0',
      () async {
        final bridge = FakeVoicePlatformBridge();
        final ctrl = MusicRadioController(bridge: bridge, initialSeed: 1001);
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        // Import seed=1001 (exact collision with initialSeed=1001).
        await ctrl.applyTune(
          const MusicTuneConfig(presetId: 'lofi_piano'),
          startImmediately: true,
          seedOverride: 1001,
        );
        expect(bridge.musicStartCalls.last.seed, 1001);

        // Immediate skipNext() must NOT reuse 1001.
        await ctrl.skipNext();
        expect(bridge.musicStartCalls.length, 2);
        final afterSkipSeed = bridge.musicStartCalls.last.seed;
        expect(afterSkipSeed, isNot(1001));
        final afterSkipReq =
            jsonDecode(bridge.musicStartCalls.last.requestJson) as Map;
        expect(afterSkipReq['seed'], afterSkipSeed);

        // Background prebuffer (triggered when playback starts and npuReleased=true) must NOT reuse 1001.
        final segId = bridge.musicStartCalls.last.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: segId,
            seed: afterSkipSeed,
            positionMs: 10000,
            durationMs: 28160,
            npuReleased: true,
            eventSeq: 1,
          ),
        );
        await Future<void>.delayed(Duration.zero);
        expect(bridge.musicRenderToCacheCalls, isNotEmpty);
        final prebufSeed = bridge.musicRenderToCacheCalls.last.seed;
        expect(prebufSeed, isNot(1001));
        expect(prebufSeed, isNot(afterSkipSeed));

        // Explicit seedOverride == 0 must be honored verbatim (NOT swallowed to _nextSeed).
        await ctrl.applyTune(
          const MusicTuneConfig(presetId: 'rainy_jazz'),
          startImmediately: true,
          seedOverride: 0,
        );
        expect(bridge.musicStartCalls.last.seed, 0);
        final zeroReq =
            jsonDecode(bridge.musicStartCalls.last.requestJson) as Map;
        expect(zeroReq['seed'], 0);
        expect(ctrl.currentSeed, 0);

        // Pure station card (seedOverride == null) allocates next rolling seed (!= 0).
        await ctrl.applyTune(
          const MusicTuneConfig(presetId: 'morning_folk'),
          startImmediately: true,
          seedOverride: null,
        );
        expect(bridge.musicStartCalls.last.seed, isNot(0));
      },
    );

    testWidgets(
      'in-app poster picker guards re-entrancy, ignores CANCELLED, and surfaces QUEUE_BUSY',
      (tester) async {
        tester.view.physicalSize = const Size(1080, 2400);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final bridge = FakeVoicePlatformBridge(
          appLanguage: 'zh',
          engineStatus: const EngineStatus(
            ready: true,
            modelName: 'music.qtts',
            supportsStyleControl: false,
            htpActive: true,
            modality: 'music',
          ),
        );
        final pickCompleter =
            Completer<
              ({
                bool ok,
                String code,
                int? tier,
                int? rotationDeg,
                Map<String, Object?>? payload,
              })
            >();
        var pickCalls = 0;
        bridge.musicFavorites = const [
          MusicFavorite(
            id: 'fav_warm_import_2',
            title: 'Warm Track',
            presetId: 'rainy_jazz',
            seed: 202,
            bpm: 92,
            caption: 'warm jazz',
            durationMs: 30000,
            sizeBytes: 5760044,
            createdAtMs: 1700000000000,
          ),
        ];
        bridge.onPickAndDecodePoster = () {
          pickCalls++;
          if (pickCalls == 1) return pickCompleter.future;
          if (pickCalls == 2) {
            return Future.value((
              ok: false,
              code: 'CANCELLED',
              tier: null,
              rotationDeg: null,
              payload: null,
            ));
          }
          return Future.value((
            ok: false,
            code: 'QUEUE_BUSY',
            tier: null,
            rotationDeg: null,
            payload: null,
          ));
        };

        await tester.pumpWidget(
          _wrapApp(
            BraunVoiceHome(bridge: bridge),
            lang: AppLanguageController(AppLanguage.zh),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('music_library_btn')));
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('radio_open_favorites_subview_btn')),
        );
        await tester.pumpAndSettle();

        // Rapid double-tap while picker is pending must not re-enter.
        await tester.tap(
          find.byKey(const Key('radio_library_import_poster_btn')),
        );
        await tester.tap(
          find.byKey(const Key('radio_library_import_poster_btn')),
        );
        await tester.pump();
        expect(pickCalls, 1);

        // Complete first pick with valid poster; sheet opens cleanly.
        pickCompleter.complete((
          ok: true,
          code: 'OK',
          tier: 0,
          rotationDeg: 0,
          payload: <String, Object?>{
            'isTrack': false,
            'isRolling': false,
            'usesBuiltinCaption': false,
            'paletteIndex': 1,
            'frequencyMhz': 97.2,
            'bpm': 102,
            'builtinStationIdx': 255,
            'seed': 0,
            'title': '选图海报',
            'stationName': '选图台',
            'caption': 'synth B',
            'lyrics': '',
          },
        ));
        await tester.pumpAndSettle();
        expect(find.text('选图海报'), findsOneWidget);
        await tester.tap(find.byKey(const Key('radio_import_save_only_btn')));
        for (var i = 0; i < 6; i++) {
          await tester.pump(const Duration(milliseconds: 120));
        }
        expect(find.byKey(const Key('braun_radio_import_sheet')), findsNothing);

        // CANCELLED is a quiet no-op.
        await tester.tap(
          find.byKey(const Key('radio_library_import_poster_btn')),
        );
        await tester.pumpAndSettle();
        expect(pickCalls, 2);
        expect(find.byKey(const Key('braun_radio_import_sheet')), findsNothing);
        expect(
          find.text(AppStrings.zh.radioImportQueueBusySnack),
          findsNothing,
        );

        // QUEUE_BUSY feedback snackbar surfaces cleanly.
        await tester.tap(
          find.byKey(const Key('radio_library_import_poster_btn')),
        );
        for (var i = 0; i < 12; i++) {
          await tester.pump(const Duration(milliseconds: 120));
        }
        expect(pickCalls, 3);
        expect(
          find.text(AppStrings.zh.radioImportQueueBusySnack),
          findsOneWidget,
        );
        expect(find.byKey(const Key('braun_radio_import_sheet')), findsNothing);
      },
    );

    testWidgets(
      '[P2-1] distinguishes fieldTooLong vs compressedTooLarge and hides strip-lyrics button when omitting lyrics still fails',
      (tester) async {
        tester.view.physicalSize = const Size(1080, 2200);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final tooLongTitle = PunchPayload(
          isTrack: true,
          usesBuiltinCaption: false,
          paletteIndex: 1,
          frequencyMhz: 93.6,
          bpm: 92,
          builtinStationIdx: 255,
          seed: 7,
          title: 'T' * (BraunPunchCodec.maxTitleChars + 5),
          stationName: 'FM',
          caption: 'warm piano',
          lyrics: '短歌词',
        );

        final bridge = FakeVoicePlatformBridge();
        final zhLang = AppLanguageController(AppLanguage.zh);
        await tester.pumpWidget(
          _wrapApp(
            Builder(
              builder: (ctx) => ElevatedButton(
                onPressed: () => showBraunRadioShareSheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  payload: tooLongTitle,
                  bridge: bridge,
                  languageController: zhLang,
                ),
                child: const Text('open_field_too_long'),
              ),
            ),
            lang: zhLang,
          ),
        );
        await tester.tap(find.text('open_field_too_long'));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('radio_share_over_capacity_banner')),
          findsOneWidget,
        );
        expect(find.textContaining('字段超出字符上限'), findsOneWidget);
        expect(find.textContaining('曲名'), findsOneWidget);
        // Must NOT show the useless "without lyrics" button since title itself exceeds cap.
        expect(
          find.byKey(const Key('radio_share_strip_lyrics_btn')),
          findsNothing,
        );
      },
    );

    testWidgets(
      'share sheet ignores stale async encode responses when toggling lyrics rapidly',
      (tester) async {
        tester.view.physicalSize = const Size(1080, 2200);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final first = Completer<Map<String, dynamic>?>();
        final second = Completer<Map<String, dynamic>?>();
        var callCount = 0;
        final bridge = FakeVoicePlatformBridge()
          ..onMusicEncodePunchPoster = (_) {
            callCount++;
            return callCount == 1 ? first.future : second.future;
          };

        final payload = PunchPayload(
          isTrack: true,
          usesBuiltinCaption: false,
          paletteIndex: 1,
          frequencyMhz: 95.2,
          bpm: 96,
          builtinStationIdx: 255,
          seed: 7,
          title: '长歌行',
          stationName: '夜行台',
          caption: 'felt piano',
          lyrics: 'L' * (BraunPunchCodec.maxLyricsChars + 1),
        );

        await tester.pumpWidget(
          _wrapApp(
            Builder(
              builder: (ctx) => ElevatedButton(
                onPressed: () => showBraunRadioShareSheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  payload: payload,
                  bridge: bridge,
                ),
                child: const Text('open_async'),
              ),
            ),
          ),
        );
        await tester.tap(find.text('open_async'));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));
        expect(
          find.byKey(const Key('radio_share_encoding_placeholder')),
          findsOneWidget,
        );

        // Complete first encode with overflow + canFitWithoutLyrics=true.
        first.complete({
          'ok': false,
          'reason': 'fieldTooLong',
          'fieldName': 'lyrics',
          'requiredBytes': 2049,
          'maxBytes': 2048,
          'canFitWithoutLyrics': true,
        });
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('radio_share_strip_lyrics_btn')),
          findsOneWidget,
        );

        // Toggle strip lyrics -> triggers second async encode.
        await tester.tap(find.byKey(const Key('radio_share_strip_lyrics_btn')));
        await tester.pump();
        expect(
          find.byKey(const Key('radio_share_encoding_placeholder')),
          findsOneWidget,
        );
        second.complete({
          'ok': true,
          'tierId': 0,
          'bits': _testMatrix(PunchTier.t0).bits,
          'payloadBytes': 40,
          'isDeflated': false,
        });
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('braun_radio_poster_card')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('radio_share_restore_lyrics_btn')),
          findsOneWidget,
        );

        // Stale response test: toggle restore lyrics (3rd call) while a 4th call replaces it.
        final stale = Completer<Map<String, dynamic>?>();
        final fresh = Completer<Map<String, dynamic>?>();
        bridge.onMusicEncodePunchPoster = (_) {
          callCount++;
          return callCount == 3 ? stale.future : fresh.future;
        };
        await tester.tap(
          find.byKey(const Key('radio_share_restore_lyrics_btn')),
        );
        await tester.pump();
        // Close sheet before stale completes — must not throw on unmounted State.
        await tester.tap(find.byKey(const Key('radio_share_close_btn')));
        await tester.pumpAndSettle();
        stale.complete({
          'ok': false,
          'reason': 'invalidPayload',
        });
        await tester.pump();
      },
    );

    testWidgets(
      '[P2] import sheet hides SEED for stations and shows full 32-bit seed for tracks',
      (tester) async {
        final zhLang = AppLanguageController(AppLanguage.zh);
        final legacyStationPayload = parseDecodedPunchPayload(const {
          'isTrack': false,
          'isRolling': true,
          'usesBuiltinCaption': false,
          'paletteIndex': 2,
          'frequencyMhz': 95.2,
          'bpm': 102,
          'builtinStationIdx': 255,
          'seed': 0,
          'title': '晨光木吉他',
          'stationName': '晨光木吉他',
          'caption': '指弹木吉他',
          'lyrics': '',
        });
        expect(legacyStationPayload, isNotNull);
        expect(legacyStationPayload!.toMap()['isRolling'], isFalse);
        await tester.pumpWidget(
          _wrapApp(
            Builder(
              builder: (ctx) => ElevatedButton(
                onPressed: () => showBraunRadioImportSheet(
                  context: ctx,
                  payload: legacyStationPayload,
                  tierId: 0,
                  resolvedFrequencyMhz: 95.2,
                  frequencyRelocated: false,
                  languageController: zhLang,
                ),
                child: const Text('open_station_import'),
              ),
            ),
            lang: zhLang,
          ),
        );
        await tester.tap(find.text('open_station_import'));
        await tester.pumpAndSettle();
        final stationMeta = tester.widget<Text>(
          find.byKey(const Key('radio_import_meta_line')),
        );
        expect(stationMeta.data, isNot(contains('SEED')));
        expect(stationMeta.data, contains('102 BPM'));
        expect(stationMeta.data, isNot(contains('ROLLING')));
        expect(stationMeta.data, isNot(contains('∞')));

        Navigator.of(
          tester.element(find.byKey(const Key('radio_import_meta_line'))),
        ).pop();
        await tester.pumpAndSettle();

        const trackPayload = PunchPayload(
          isTrack: true,
          usesBuiltinCaption: false,
          paletteIndex: 0,
          frequencyMhz: 93.6,
          bpm: 84,
          builtinStationIdx: 255,
          seed: 0xfedcba98,
          title: '末班车',
          stationName: '雨夜咖啡',
          caption: 'warm piano',
          lyrics: '',
        );
        await tester.pumpWidget(
          _wrapApp(
            Builder(
              builder: (ctx) => ElevatedButton(
                onPressed: () => showBraunRadioImportSheet(
                  context: ctx,
                  payload: trackPayload,
                  tierId: 0,
                  resolvedFrequencyMhz: 93.6,
                  frequencyRelocated: false,
                  languageController: zhLang,
                ),
                child: const Text('open_track_import'),
              ),
            ),
            lang: zhLang,
          ),
        );
        await tester.tap(find.text('open_track_import'));
        await tester.pumpAndSettle();
        final trackMeta = tester.widget<Text>(
          find.byKey(const Key('radio_import_meta_line')),
        );
        expect(trackMeta.data, contains('SEED #4275878552'));
      },
    );

    test(
      'parseEncodedPunchMatrixResult rejects non-finite tierId and wrong-typed reason/fieldName without throwing',
      () {
        for (final bad in <Map<String, dynamic>>[
          {
            'ok': true,
            'tierId': double.nan,
            'bits': _testMatrix(PunchTier.t0).bits,
            'payloadBytes': 10,
          },
          {
            'ok': true,
            'tierId': double.infinity,
            'bits': _testMatrix(PunchTier.t0).bits,
            'payloadBytes': 10,
          },
          {
            'ok': true,
            'tierId': 0.5,
            'bits': _testMatrix(PunchTier.t0).bits,
            'payloadBytes': 10,
          },
          {
            'ok': true,
            'tierId': 0,
            'bits': _testMatrix(PunchTier.t0).bits,
            'payloadBytes': -1,
          },
          {'ok': false, 'reason': 123},
          {
            'ok': false,
            'reason': 'fieldTooLong',
            'fieldName': 42,
            'requiredBytes': 100,
            'maxBytes': 80,
          },
        ]) {
          final parsed = parseEncodedPunchMatrixResult(bad);
          expect(parsed.matrix, isNull);
          expect(parsed.overflow, isNull);
          expect(parsed.errorReason, 'invalid_response');
        }
      },
    );

    test(
      'all 8 poster themes keep glassAccent >= 6:1 on glassBg and exact Kotlin ARGB parity',
      () {
        double contrastRatio(Color a, Color b) {
          final la = a.computeLuminance();
          final lb = b.computeLuminance();
          final hi = la > lb ? la : lb;
          final lo = la > lb ? lb : la;
          return (hi + 0.05) / (lo + 0.05);
        }

        const expectedKotlinHex = [
          // (grillePlate, dotOff) matching MusicWave5PunchPosterTest.kt 1:1
          (0xFF271314, 0xFF392123), // 0 dustyRose
          (0xFF0A1C26, 0xFF172C38), // 1 slateMist
          (0xFF091E17, 0xFF162F26), // 2 sageAsh
          (0xFFEADFCE, 0xFFDED3C1), // 3 oatKhaki
          (0xFF1A1627, 0xFF2A2539), // 4 lilacSmoke
          (0xFF26140D, 0xFF38231A), // 5 terracotta
          (0xFFD3E4E5, 0xFFC7D8D9), // 6 celadonPorcelain
          (0xFF121A27, 0xFF1F2939), // 7 indigoInk
        ];
        for (var i = 0; i < 8; i++) {
          final pal = MorandiPalette.byIndex(i);
          final theme = BraunRadioChassisTheme.fromPalette(pal);
          expect(
            contrastRatio(theme.glassAccent, theme.glassBg),
            greaterThanOrEqualTo(6.0),
            reason: '${pal.key} glassAccent on glassBg',
          );
          expect(
            theme.grillePlate.toARGB32(),
            equals(expectedKotlinHex[i].$1),
            reason: '${pal.key} grillePlate exact ARGB',
          );
          expect(
            theme.dotOff.toARGB32(),
            equals(expectedKotlinHex[i].$2),
            reason: '${pal.key} dotOff exact ARGB',
          );
          if (pal.isLight) {
            expect(theme.glassAccent, isNot(equals(theme.accent)));
          } else {
            expect(theme.glassAccent, equals(theme.accent));
          }
        }
      },
    );

    testWidgets(
      'importing legacy built-in poster preserves poster paletteIndex without mutating defaults',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          engineStatus: const EngineStatus(
            ready: true,
            modality: 'music',
            modelName: 'ace_flash.bbpack',
            htpActive: true,
          ),
        )..onPickAndDecodePoster = () async => (
          ok: true,
          code: 'OK',
          tier: 0,
          rotationDeg: 0,
          payload: <String, Object?>{
            'isTrack': true,
            'isRolling': false,
            'usesBuiltinCaption': true,
            'paletteIndex': 7, // indigoInk (differs from default lofi_piano=1)
            'frequencyMhz': 88.4,
            'bpm': 84,
            'builtinStationIdx': 0, // lofi_piano
            'seed': 777,
            'title': '深夜钢琴',
            'stationName': '',
            'caption': '',
            'lyrics': '',
          },
        );
        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext savedCtx;
        final coord = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => savedCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coord.dispose);

        await tester.pumpWidget(
          _wrapApp(
            lang: lang,
            Scaffold(
              body: Builder(
                builder: (ctx) {
                  savedCtx = ctx;
                  return const SizedBox.shrink();
                },
              ),
            ),
          ),
        );

        final fut = coord.importPoster();
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_import_play_now_btn')));
        await tester.pumpAndSettle();
        await fut;

        expect(ctrl.tune.station.id, 'lofi_piano');
        expect(ctrl.tune.station.paletteIndex, 7);
        expect(ctrl.palette, equals(MorandiPalette.indigoInk));
        // Official default table MUST remain unmodified.
        expect(FmStation.defaultStations.first.paletteIndex, 1);
        expect(bridge.musicStartCalls, hasLength(1));
        expect(bridge.musicStartCalls.first.seed, 777);
      },
    );
  });
}
