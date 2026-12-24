import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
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

int _fnv32(Uint8List bytes) {
  var h = 0x811c9dc5;
  for (final b in bytes) {
    h ^= b;
    h = (h * 0x01000193) & 0xFFFFFFFF;
  }
  return h;
}

String _hex(Uint8List bytes) =>
    bytes.map((b) => b.toRadixString(16).padLeft(2, '0')).join();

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
  group('BraunPunchCodec (Pure-Dart)', () {
    test('matches shared fixed cross-language golden vectors (T0/T1/T2)', () {
      final raw = utf8.encode('末班车\u0000夜行电台\u0000温暖毛毡钢琴\u0000路灯拉长影子');
      final payload = Uint8List.fromList([
        0x83,
        0x38,
        0x20,
        0xFF,
        0x00,
        0x00,
        0x03,
        0xE9,
        ...raw,
      ]);
      expect(payload.length, 68);

      final expected = <int, ({int len, String head, String tail, int fnv})>{
        0: (
          len: 163,
          head: 'bb51000044d4f9833820ff00',
          tail: 'c24ade2732dc38d304c49e7d',
          fnv: 0x5c0fe52b,
        ),
        1: (
          len: 280,
          head: 'bb510100445ccb833820ff00',
          tail: '7f2c9665552b71b4c0f35f5d',
          fnv: 0x857a45dd,
        ),
        2: (
          len: 427,
          head: 'bb51020044d4bc833820ff00',
          tail: 'd602882206e7dc70eb849145',
          fnv: 0x05c96139,
        ),
      };

      for (final tier in PunchTier.all) {
        final cw = BraunPunchCodec.encodeFrameBytes(tier, payload);
        final exp = expected[tier.id]!;
        expect(cw.length, exp.len);
        expect(_hex(Uint8List.sublistView(cw, 0, 12)), exp.head);
        expect(_hex(Uint8List.sublistView(cw, cw.length - 12)), exp.tail);
        expect(_fnv32(cw), exp.fnv);
      }
    });

    test('selects T0/T1/T2 tiers cleanly and round-trips accurately', () {
      const t0Payload = PunchPayload(
        isTrack: false,
        isRolling: false,
        usesBuiltinCaption: true,
        paletteIndex: 1,
        frequencyMhz: 88.4,
        bpm: 84,
        builtinStationIdx: 0,
        seed: 0,
        title: '深夜钢琴',
        stationName: '深夜钢琴',
        caption: 'ignored because builtin',
        lyrics: '',
      );
      final m0 = BraunPunchCodec.encode(t0Payload);
      expect(m0.tier, PunchTier.t0);
      final d0 = BraunPunchCodec.decodeGrid(m0.tier, m0.bits);
      expect(d0.title, '深夜钢琴');
      expect(d0.usesBuiltinCaption, isTrue);
      expect(d0.caption, isEmpty);
      expect(d0.builtinStationIdx, 0);

      const t1Payload = PunchPayload(
        isTrack: true,
        isRolling: true,
        usesBuiltinCaption: false,
        paletteIndex: 3,
        frequencyMhz: 93.6,
        bpm: 92,
        builtinStationIdx: 255,
        seed: 1001,
        title: '末班车',
        stationName: '夜行电台',
        caption: '温暖毛毡钢琴、黑胶底噪、深夜氛围',
        lyrics: '[Verse]\n路灯把影子拉得很长\n末班车摇晃过空街角\n[Chorus]\n耳机里循环你的晚安',
      );
      final m1 = BraunPunchCodec.encode(t1Payload);
      expect(m1.tier, PunchTier.t1);
      final d1 = BraunPunchCodec.decodeGrid(m1.tier, m1.bits);
      expect(d1, t1Payload);

      const t2Lyrics =
          '窗外细雨沿着屋檐轻轻滴落\n'
          '老式收音机飘出微温的磁带声\n'
          '你转身把伞留在了地铁站出口\n'
          '路灯把潮湿柏油路染成琥珀色\n'
          '咖啡杯里的波纹映着城市霓虹\n'
          '深夜末班车摇晃过安静的桥洞';
      final t2Payload = PunchPayload(
        isTrack: true,
        isRolling: false,
        usesBuiltinCaption: false,
        paletteIndex: 4,
        frequencyMhz: 106.2,
        bpm: 118,
        builtinStationIdx: 255,
        seed: 0x12345678,
        title: '雨夜归程',
        stationName: '暮烟电台',
        caption: 'rainy night electric piano and brushed drums',
        lyrics: t2Lyrics,
      );
      final m2 = BraunPunchCodec.encode(t2Payload);
      expect(m2.tier, PunchTier.t2);
      final d2 = BraunPunchCodec.decodeGrid(m2.tier, m2.bits);
      expect(d2, t2Payload);
    });

    test('throws PunchCapacityExceeded instead of silently truncating', () {
      final hugeLyrics = List.generate(
        60,
        (i) => '独特的第$i段旋律 ${i * 97 % 1000} abcdefghijklmnop',
      ).join('\n');
      final over = PunchPayload(
        isTrack: true,
        isRolling: false,
        usesBuiltinCaption: false,
        paletteIndex: 0,
        frequencyMhz: 95.2,
        bpm: 100,
        builtinStationIdx: 255,
        seed: 42,
        title: '超长诗篇',
        stationName: '测试台',
        caption: 'felt piano, ambient hiss',
        lyrics: hugeLyrics,
      );
      expect(
        () => BraunPunchCodec.encode(over),
        throwsA(isA<PunchCapacityExceeded>()),
      );
      final measured = BraunPunchCodec.measure(over);
      expect(measured.tier, isNull);
      expect(measured.bytes, greaterThan(PunchTier.t2.maxPayloadBytes));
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

    test('rejects 2049/4096 A chars without silent truncation', () {
      for (final len in [2049, 4096]) {
        final over = PunchPayload(
          isTrack: true,
          isRolling: false,
          usesBuiltinCaption: false,
          paletteIndex: 1,
          frequencyMhz: 93.6,
          bpm: 92,
          builtinStationIdx: 255,
          seed: 7,
          title: 'long',
          stationName: 'FM',
          caption: 'felt piano',
          lyrics: 'A' * len,
        );
        expect(
          () => BraunPunchCodec.encode(over),
          throwsA(
            isA<PunchCapacityExceeded>()
                .having((e) => e.requiredBytes, 'requiredBytes', len)
                .having(
                  (e) => e.maxBytes,
                  'maxBytes',
                  BraunPunchCodec.maxLyricsChars,
                ),
          ),
        );
      }
      expect(
        () => BraunPunchCodec.encode(
          PunchPayload(
            isTrack: false,
            isRolling: false,
            usesBuiltinCaption: false,
            paletteIndex: 1,
            frequencyMhz: 93.6,
            bpm: 92,
            builtinStationIdx: 255,
            seed: 0,
            title: 'T' * 81,
            stationName: 'FM',
            caption: 'piano',
            lyrics: '',
          ),
        ),
        throwsA(isA<PunchCapacityExceeded>()),
      );
    });

    test('rejects contradictory builtin flags on encode, decode, and parse', () {
      const bad = PunchPayload(
        isTrack: false,
        isRolling: false,
        usesBuiltinCaption: true,
        paletteIndex: 1,
        frequencyMhz: 93.6,
        bpm: 92,
        builtinStationIdx: 255,
        seed: 0,
        title: 'bad',
        stationName: 'FM',
        caption: 'stereo',
        lyrics: '',
      );
      expect(
        () => BraunPunchCodec.encode(bad),
        throwsA(
          isA<PunchDecodeException>().having(
            (e) => e.reason,
            'reason',
            'contradictory_builtin_flag',
          ),
        ),
      );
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
            rollingContinuation: false,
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
    testWidgets('renders BraunRadioPoster across all 5 Morandi palettes', (
      tester,
    ) async {
      for (var pIdx = 0; pIdx < 5; pIdx++) {
        final payload = PunchPayload(
          isTrack: true,
          isRolling: pIdx.isEven,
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
        final matrix = BraunPunchCodec.encode(payload);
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
        isRolling: false,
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
      final stationMatrix = BraunPunchCodec.encode(stationPayload);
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
          isRolling: false,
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
        expect(
          find.byKey(const Key('radio_share_save_gallery_btn')),
          findsOneWidget,
        );

        // Over-capacity payload allows honest one-tap switch to station-only poster.
        final hugeLyrics = List.generate(
          65,
          (i) => '独特诗句${i}_x${i * 31 % 997}_abcdefghij',
        ).join('\n');
        final overPayload = PunchPayload(
          isTrack: true,
          isRolling: false,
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
          isRolling: true,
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

        // Open library sheet and trigger in-app Photo Picker import.
        await tester.tap(find.byKey(const Key('music_library_btn')));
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
        await tester.pumpAndSettle();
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
        expect(bridge.musicPrebufferCalls, isNotEmpty);
        final prebufSeed = bridge.musicPrebufferCalls.last.seed;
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

        // Codec reason assertions.
        final tooLongTitle = PunchPayload(
          isTrack: true,
          isRolling: false,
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
        expect(
          () => BraunPunchCodec.encode(tooLongTitle),
          throwsA(
            isA<PunchCapacityExceeded>()
                .having((e) => e.reason, 'reason', PunchExceedReason.fieldTooLong)
                .having((e) => e.fieldName, 'fieldName', 'title'),
          ),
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
      '[P2] import sheet hides SEED for stations and shows full 32-bit seed for tracks',
      (tester) async {
        final zhLang = AppLanguageController(AppLanguage.zh);
        const stationPayload = PunchPayload(
          isTrack: false,
          isRolling: true,
          usesBuiltinCaption: false,
          paletteIndex: 2,
          frequencyMhz: 95.2,
          bpm: 102,
          builtinStationIdx: 255,
          seed: 0,
          title: '晨光木吉他',
          stationName: '晨光木吉他',
          caption: '指弹木吉他',
          lyrics: '',
        );
        await tester.pumpWidget(
          _wrapApp(
            Builder(
              builder: (ctx) => ElevatedButton(
                onPressed: () => showBraunRadioImportSheet(
                  context: ctx,
                  payload: stationPayload,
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
        expect(stationMeta.data, contains('ROLLING'));

        Navigator.of(
          tester.element(find.byKey(const Key('radio_import_meta_line'))),
        ).pop();
        await tester.pumpAndSettle();

        const trackPayload = PunchPayload(
          isTrack: true,
          isRolling: false,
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
  });
}
