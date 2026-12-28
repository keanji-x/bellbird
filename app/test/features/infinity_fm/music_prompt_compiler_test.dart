import 'dart:convert';

import 'package:bellbird/core/platform/bellbird_channels.dart';
import 'package:bellbird/core/platform/music_bridge_api.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_store.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:bellbird/features/infinity_fm/studio/music_studio_controller.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../fake_voice_platform_bridge.dart';

const _aceV7 = MusicCapabilities(
  capacity: 3072,
  windowFrames: 256,
  windowOverlapFrames: 16,
  windowStrideFrames: 240,
  recommendedSegmentMs: 29440,
  maxDurationMs: 115840,
  promptMaxTokens: 256,
  lyricsMaxTokens: 384,
  textBudgetTokens: 510,
  shortDitTextBudgetTokens: 126,
  usesNpuDecoder: true,
  supportsIntraSongStreaming: true,
);

String _cjk(int n) {
  const s = '夜色落在安静街道微风吹过旧窗台';
  return [for (var i = 0; i < n; i++) '${i > 0 && i % 10 == 0 ? '\n' : ''}${s[i % s.length]}'].join();
}

Map<String, Object?> _indieOverride({
  required String caption,
  required String defaultLyrics,
  int bpm = 96,
}) => {
  'version': 1,
  'builtInOverrides': {
    'indie_vocal': {
      'id': 'indie_vocal', 'frequencyMhz': 107.4, 'caption': caption,
      'bpm': bpm, 'keyscale': 'D major', 'timesignature': '4',
      'defaultLyrics': defaultLyrics, 'paletteIndex': 5,
    },
  },
};

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final legalBoundaries = {
    for (var k = 1; k <= 12; k++)
      double.parse(((256 + (k - 1) * 240) / 25.0).toStringAsFixed(2)),
  };

  group('MusicCapabilities DTO & bridge wire protocol', () {
    test('round-trips map, validates bounds, and tolerates nullable shortDitTextBudgetTokens', () {
      final base = _aceV7.toMap();
      final parsed = MusicCapabilities.fromMap(base);
      expect(parsed, equals(_aceV7));
      expect(parsed.hashCode, _aceV7.hashCode);
      expect(parsed!.usesNpuDecoder, isTrue);
      expect(parsed.shortDitTextBudgetTokens, 126);
      expect(
        MusicCapabilities.fromMap({...base, 'shortDitTextBudgetTokens': null})!
            .shortDitTextBudgetTokens,
        isNull,
      );
      expect(MusicCapabilities.fromMap(null), isNull);
      for (final key in base.keys.where((k) => k != 'shortDitTextBudgetTokens')) {
        expect(MusicCapabilities.fromMap({...base}..remove(key)), isNull, reason: 'missing $key');
      }
      const badCases = <String, List<Object?>>{
        'capacity': [-1, 3072.0, double.nan, double.infinity, '3072', 0x80000000],
        'windowFrames': [-1, 256.5, double.nan],
        'windowOverlapFrames': [-2, '16'],
        'windowStrideFrames': [-1, double.infinity],
        'recommendedSegmentMs': [-1, 29440.5, '29440'],
        'maxDurationMs': [-100, double.nan, false],
        'promptMaxTokens': [-1, 0x80000000],
        'lyricsMaxTokens': [-1, 384.2],
        'textBudgetTokens': [-1, '510'],
        'shortDitTextBudgetTokens': [-1, 126.5, '126', 0x80000000, false],
        'usesNpuDecoder': ['true', 1, null],
        'supportsIntraSongStreaming': [0, 'false', null],
      };
      for (final e in badCases.entries) {
        for (final bad in e.value) {
          expect(MusicCapabilities.fromMap({...base, e.key: bad}), isNull, reason: '${e.key}=$bad');
        }
      }
    });

    test('AndroidMusicBridge handles capabilities, non-Map payloads, MissingPlugin, and fullSegment', () async {
      const ch = MethodChannel(BellbirdChannels.tts);
      final messenger = TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      final calls = <MethodCall>[];
      addTearDown(() => messenger.setMockMethodCallHandler(ch, null));

      messenger.setMockMethodCallHandler(ch, (call) async {
        calls.add(call);
        return call.method == 'musicGetCapabilities'
            ? _aceV7.toMap()
            : <String, Object?>{
                'ok': true, 'code': 'OK',
                'favorite': <String, Object?>{
                  'id': 'fav_1', 'title': 'Song', 'presetId': 'lofi_piano',
                  'seed': 7, 'bpm': 84, 'caption': 'warm piano',
                  'durationMs': 96640, 'sizeBytes': 1024, 'createdAtMs': 1,
                },
              };
      });
      final bridge = AndroidMusicBridge(channel: ch);
      expect(await bridge.musicGetCapabilities(), equals(_aceV7));

      await bridge.musicSaveFavoriteWav(
        title: 'Take', presetId: 'lofi_piano', seed: 7, bpm: 84, caption: 'warm piano',
      );
      expect(calls.last.arguments['fullSegment'], isFalse);
      await bridge.musicSaveFavoriteWav(
        title: 'Take', presetId: 'lofi_piano', seed: 7, bpm: 84,
        caption: 'warm piano', fullSegment: true,
      );
      expect(calls.last.arguments['fullSegment'], isTrue);

      for (final bad in <Object?>['not-a-map', [1, 2, 3], 42, true]) {
        messenger.setMockMethodCallHandler(ch, (_) async => bad);
        expect(await bridge.musicGetCapabilities(), isNull, reason: 'payload=$bad');
      }
      messenger.setMockMethodCallHandler(ch, (_) async => throw MissingPluginException('missing'));
      expect(await bridge.musicGetCapabilities(), isNull);
    });
  });

  group('Neutral FmStation, legacy migration & LyricDraft versioning', () {
    test('7 built-in stations are neutral with expected allowsRandomVocals and revision defaults', () {
      expect(FmStation.defaultStations, hasLength(7));
      expect(FmStation.byId('rainy_jazz').frequencyMhz, 91.8);
      for (final st in FmStation.defaultStations) {
        expect(st.caption.toLowerCase(), isNot(endsWith('instrumental')));
        expect(st.caption.toLowerCase(), isNot(contains('vocal hum')));
        expect(st.defaultLyrics, isEmpty);
        expect(st.stationRevision, 1);
        expect(
          st.allowsRandomVocals,
          st.id != 'focus_ambient' && st.id != 'tea_chamber',
        );
      }
    });

    test('legacy JSON migration table (privacy default, literal indie_vocal match, v2 preservation)', () {
      final legacyMixed = jsonEncode({
        'version': 1,
        'builtInOverrides': {
          'focus_ambient': {
            'id': 'focus_ambient', 'frequencyMhz': 98.6,
            'caption': '${FmStation.byId('focus_ambient').caption}, instrumental',
            'bpm': 72, 'keyscale': 'D minor', 'timesignature': '4',
            'defaultLyrics': '', 'paletteIndex': 6,
          },
          'lofi_piano': {
            'id': 'lofi_piano', 'frequencyMhz': 88.4,
            'caption': 'custom rain tape, dusty chords, instrumental',
            'bpm': 80, 'keyscale': 'C minor', 'timesignature': '4',
            'defaultLyrics': '', 'paletteIndex': 1,
          },
        },
        'customStations': [{
          'id': 'fm_legacy1', 'frequencyMhz': 93.4, 'customName': 'Legacy Custom',
          'caption': 'night synth pad', 'bpm': 100, 'paletteIndex': 0,
        }],
        'lyrics': [{
          'id': 'lyric_legacy1', 'title': 'Private Draft',
          'rawLyrics': '[verse]\n悄悄写下的歌词', 'updatedAtMs': 42,
        }],
      });
      final mixed = FmStationStore()..loadFromJsonString(legacyMixed);
      expect(mixed.stationById('focus_ambient').allowsRandomVocals, isFalse);
      expect(mixed.stationById('focus_ambient').stationRevision, 1);
      expect(mixed.stationById('focus_ambient').caption, FmStation.byId('focus_ambient').caption);
      expect(mixed.stationById('lofi_piano').allowsRandomVocals, isTrue);
      expect(mixed.stationById('lofi_piano').caption, 'custom rain tape, dusty chords, instrumental');
      expect(mixed.stationById('fm_legacy1').allowsRandomVocals, isTrue);
      expect(mixed.stationById('fm_legacy1').stationRevision, 1);
      expect(mixed.lyricById('lyric_legacy1')!.inRadioPool, isFalse);
      expect(mixed.lyricById('lyric_legacy1')!.revision, 1);

      const legacyCap = 'soft indie acoustic ballad with breathy intimate vocal hum, gentle strummed acoustic guitar, subtle warm upright bass, delicate room reverb, dreamy twilight atmosphere';
      const legacyLyr = '[verse]\nSoft light falls across the quiet floor\nEvening drifts outside the open door';
      const capDiffCase = 'Soft indie acoustic ballad with breathy intimate vocal hum, gentle strummed acoustic guitar, subtle warm upright bass, delicate room reverb, dreamy twilight atmosphere';
      const lyrDiffNl = '[verse]\r\nSoft light falls across the quiet floor\r\nEvening drifts outside the open door';
      const subCap = 'late night tape ballad with breathy intimate vocal hum, rainy window';
      const userLyr = '[verse]\nKeep my custom lyrics';

      final indieCases = [
        (cap: legacyCap, lyr: legacyLyr, expCap: FmStation.byId('indie_vocal').caption, expLyr: ''),
        (cap: 'custom acoustic room', lyr: '[verse]\nUser custom line', expCap: 'custom acoustic room', expLyr: '[verse]\nUser custom line'),
        (cap: subCap, lyr: userLyr, expCap: subCap, expLyr: userLyr),
        (cap: capDiffCase, lyr: lyrDiffNl, expCap: capDiffCase, expLyr: lyrDiffNl),
      ];
      for (final tc in indieCases) {
        final s = FmStationStore()..loadFromJsonString(jsonEncode(_indieOverride(caption: tc.cap, defaultLyrics: tc.lyr)));
        expect(s.stationById('indie_vocal').caption, tc.expCap);
        expect(s.stationById('indie_vocal').defaultLyrics, tc.expLyr);
      }

      // v2 schema preserves exact user content even if it contains legacy hum/lyrics.
      const v2Cap = 'soft indie acoustic ballad with breathy intimate vocal hum, candlelit room';
      final v2 = FmStationStore()..updateStation(id: 'indie_vocal', caption: v2Cap, defaultLyrics: legacyLyr);
      final v2Re = FmStationStore()..loadFromJsonString(v2.toJsonString());
      expect(v2Re.stationById('indie_vocal').caption, v2Cap);
      expect(v2Re.stationById('indie_vocal').defaultLyrics, legacyLyr);
    });

    test('monotonic stationRevision across edits/restoreDefault and decoupled lyric revision/pool', () async {
      final store = FmStationStore();
      expect(store.updateStation(id: 'lofi_piano', customName: 'Late Piano', paletteIndex: 2)!.stationRevision, 1);
      final edits = <FmStation? Function()>[
        () => store.updateStation(id: 'lofi_piano', caption: 'warm analog felt piano'),
        () => store.updateStation(id: 'lofi_piano', bpm: 90),
        () => store.updateStation(id: 'lofi_piano', keyscale: 'D minor'),
        () => store.updateStation(id: 'lofi_piano', timesignature: '3'),
        () => store.updateStation(id: 'lofi_piano', allowsRandomVocals: false),
      ];
      for (var i = 0; i < edits.length; i++) {
        expect(edits[i]()!.stationRevision, i + 2);
      }

      final custom = store.addCustomStation(
        frequencyMhz: 93.6, name: 'Harbor', caption: 'misty guitars',
        bpm: 88, keyscale: 'A minor', timesignature: '4', paletteIndex: 3,
      )!;
      expect((custom.stationRevision, custom.allowsRandomVocals), (1, true));
      final kept = store.saveCustomStation(id: custom.id, frequencyMhz: 93.6, name: 'Harbor', caption: 'misty guitars', bpm: 88, paletteIndex: 3)!;
      expect((kept.keyscale, kept.timesignature, kept.stationRevision), ('A minor', '4', 1));
      final keyUp = store.saveCustomStation(id: custom.id, frequencyMhz: 93.6, name: 'Harbor', caption: 'misty guitars', bpm: 88, keyscale: 'E minor', paletteIndex: 3)!;
      expect((keyUp.keyscale, keyUp.stationRevision), ('E minor', 2));
      final sigUp = store.saveCustomStation(id: custom.id, frequencyMhz: 93.6, name: 'Harbor', caption: 'misty guitars', bpm: 88, timesignature: '3', paletteIndex: 3)!;
      expect((sigUp.keyscale, sigUp.timesignature, sigUp.stationRevision), ('E minor', '3', 3));
      final bpmUp = store.saveCustomStation(id: custom.id, frequencyMhz: 93.6, name: 'Harbor', caption: 'misty guitars', bpm: 94, paletteIndex: 3)!;
      expect((bpmUp.bpm, bpmUp.stationRevision), (94, 4));

      // Built-in restoreDefault keeps hasBuiltInOverride==false while advancing revision floor across reload.
      final revStore = FmStationStore();
      expect(revStore.hasBuiltInOverride('lofi_piano'), isFalse);
      final r2 = revStore.updateStation(id: 'lofi_piano', caption: 'edit A')!.stationRevision;
      expect((r2, revStore.hasBuiltInOverride('lofi_piano')), (2, true));
      expect(revStore.restoreDefault('lofi_piano'), isTrue);
      expect(revStore.hasBuiltInOverride('lofi_piano'), isFalse);
      final rAfter = revStore.stationById('lofi_piano').stationRevision;
      expect(rAfter, greaterThan(r2));
      final revRe = FmStationStore()..loadFromJsonString(revStore.toJsonString());
      expect((revRe.hasBuiltInOverride('lofi_piano'), revRe.stationById('lofi_piano').stationRevision), (false, rAfter));
      expect(revRe.updateStation(id: 'lofi_piano', caption: 'edit B')!.stationRevision, greaterThan(rAfter));

      // User lyric privacy default (false), revision bump rules, and built-in pool toggle.
      final draft = store.saveLyricDraft(title: 'First', rawLyrics: '[verse]\n微风吹过屋檐', nowMs: 100)!;
      expect((draft.inRadioPool, draft.revision), (false, 1));
      final titleOnly = store.saveLyricDraft(id: draft.id, title: 'Renamed', rawLyrics: '  [verse]\r\n微风吹过屋檐  ', nowMs: 200)!;
      expect((titleOnly.revision, titleOnly.inRadioPool), (1, false));
      expect(store.setLyricInRadioPool(draft.id, true), isTrue);
      expect((store.lyricById(draft.id)!.inRadioPool, store.lyricById(draft.id)!.revision), (true, 1));

      final builtInId = LyricDraft.builtInSamples.first.id;
      expect(store.lyricById(builtInId)!.inRadioPool, isTrue);
      expect(store.setLyricInRadioPool(builtInId, false), isTrue);
      expect(store.allLyrics.firstWhere((d) => d.id == builtInId).inRadioPool, isFalse);
      expect(store.setLyricInRadioPool(builtInId, true), isTrue);
      expect(store.allLyrics.firstWhere((d) => d.id == builtInId).inRadioPool, isTrue);

      final edited = store.saveLyricDraft(id: draft.id, title: 'Renamed', rawLyrics: '[verse]\n微风吹过屋檐和长街', nowMs: 300)!;
      expect((edited.revision, edited.inRadioPool), (2, true));

      final reloaded = FmStationStore()..loadFromJsonString(store.toJsonString());
      expect((reloaded.stationById('lofi_piano').stationRevision, reloaded.stationById('lofi_piano').allowsRandomVocals), (6, false));
      expect((reloaded.stationById(custom.id).bpm, reloaded.stationById(custom.id).stationRevision), (94, 4));
      expect((reloaded.lyricById(draft.id)!.revision, reloaded.lyricById(draft.id)!.inRadioPool), (2, true));
      expect(reloaded.lyricById(builtInId)!.inRadioPool, isTrue);
      expect(reloaded.setLyricInRadioPool(builtInId, false), isTrue);
      expect(reloaded.lyricById(builtInId)!.inRadioPool, isFalse);
      // Explicit opt-out of built-in sample (including all 3 -> empty array) persists across JSON reload.
      final reloadedOptOut = FmStationStore()..loadFromJsonString(reloaded.toJsonString());
      expect(reloadedOptOut.lyricById(builtInId)!.inRadioPool, isFalse);
      for (final s in LyricDraft.builtInSamples) {
        expect(reloadedOptOut.setLyricInRadioPool(s.id, false), isTrue);
      }
      final reloadedAllEmpty = FmStationStore()..loadFromJsonString(reloadedOptOut.toJsonString());
      expect(reloadedAllEmpty.allLyrics.where((d) => d.isBuiltIn && d.inRadioPool), isEmpty);
      // Legacy JSON without `builtInLyricsInRadioPool` key defaults public samples to true.
      final legacyLoaded = FmStationStore()..loadFromJsonString('{"version":1}');
      expect(legacyLoaded.lyricById(builtInId)!.inRadioPool, isTrue);
      expect(reloaded.setLyricInRadioPool('nonexistent_id', true), isFalse);

      // Both MusicStudioController & MusicRadioController preserve/update keyscale & timesignature.
      final fake = FakeVoicePlatformBridge(engineStatus: const EngineStatus(ready: true, htpActive: true, modality: 'music'));
      final studioCtrl = MusicStudioController(bridge: fake);
      final c = (await studioCtrl.createCustomStation(
        frequencyMhz: 96.4, name: 'Amber', caption: 'analog pad', bpm: 88,
        paletteIndex: 1, keyscale: 'F# minor', timesignature: '3',
      ))!;
      final sKept = (await studioCtrl.saveCustomStation(id: c.id, frequencyMhz: 96.4, name: 'Amber II', caption: 'analog pad', bpm: 88, paletteIndex: 1))!;
      expect((sKept.keyscale, sKept.timesignature, sKept.stationRevision), ('F# minor', '3', 1));
      final sUp = (await studioCtrl.saveCustomStation(id: c.id, frequencyMhz: 96.4, name: 'Amber II', caption: 'analog pad', bpm: 88, paletteIndex: 1, keyscale: 'G minor'))!;
      expect((sUp.keyscale, sUp.timesignature, sUp.stationRevision), ('G minor', '3', 2));
      studioCtrl.dispose();

      final radioCtrl = MusicRadioController(bridge: fake);
      await radioCtrl.activate();
      final rKept = (await radioCtrl.saveCustomStation(id: c.id, frequencyMhz: 96.4, name: 'Amber III', caption: 'analog pad', bpm: 88, paletteIndex: 1))!;
      expect((rKept.keyscale, rKept.timesignature, rKept.stationRevision), ('G minor', '3', 2));
      final rUp = (await radioCtrl.saveCustomStation(id: c.id, frequencyMhz: 96.4, name: 'Amber III', caption: 'analog pad', bpm: 88, paletteIndex: 1, timesignature: '6'))!;
      expect((rUp.keyscale, rUp.timesignature, rUp.stationRevision), ('G minor', '6', 3));
      radioCtrl.dispose();
    });
  });

  group('MusicPromptCompiler', () {
    test('compiles all 7 stations cleanly for instrumental and vocal plans', () {
      for (final st in FmStation.defaultStations) {
        final inst = MusicPromptCompiler.compile(
          stationId: st.id, stationRevision: st.stationRevision, baseCaption: st.caption,
          bpm: st.bpm, keyscale: st.keyscale, timesignature: st.timesignature,
          seed: 42, mode: MusicPlaybackMode.radio, capabilities: _aceV7,
        );
        expect((inst.isVocal, inst.compiledLyrics, inst.durationSecs), (false, '', 58.24));
        expect(inst.compiledCaption, endsWith(', instrumental'));

        final coldIntro = MusicPromptCompiler.compile(
          stationId: st.id, stationRevision: st.stationRevision, baseCaption: st.caption,
          bpm: st.bpm, keyscale: st.keyscale, timesignature: st.timesignature,
          seed: 42, mode: MusicPlaybackMode.radio,
          capabilities: _aceV7, durationSecsOverride: 29.44,
        );
        expect(coldIntro.durationSecs, 29.44);

        const shortCap = MusicCapabilities(
          capacity: 1152, windowFrames: 256, windowOverlapFrames: 16, windowStrideFrames: 240,
          recommendedSegmentMs: 29440, maxDurationMs: 39040, promptMaxTokens: 256,
          lyricsMaxTokens: 384, textBudgetTokens: 510, usesNpuDecoder: true, supportsIntraSongStreaming: true,
        );
        final shortInst = MusicPromptCompiler.compile(
          stationId: st.id, stationRevision: st.stationRevision, baseCaption: st.caption,
          bpm: st.bpm, keyscale: st.keyscale, timesignature: st.timesignature,
          seed: 42, mode: MusicPlaybackMode.radio, capabilities: shortCap,
        );
        expect(shortInst.durationSecs, 29.44);

        final vocal = MusicPromptCompiler.compile(
          stationId: st.id, stationRevision: st.stationRevision, baseCaption: st.caption,
          bpm: st.bpm, keyscale: st.keyscale, timesignature: st.timesignature,
          seed: 42, mode: MusicPlaybackMode.lockedOneShot,
          lyrics: '[verse]\n晚风吹过安静的街角', lyricId: 'lyric_1', lyricRevision: 3,
          lyricTitleSnapshot: '晚风', capabilities: _aceV7,
        );
        expect((vocal.isVocal, vocal.lyricId, vocal.lyricRevision, vocal.lyricTitleSnapshot), (true, 'lyric_1', 3, '晚风'));
        expect(vocal.compiledCaption, contains('expressive lead vocal'));
        expect(vocal.compiledCaption.toLowerCase(), isNot(endsWith('instrumental')));
        expect(vocal.lyricsSnapshot, vocal.compiledLyrics);
        final req = jsonDecode(vocal.toRequestJson()) as Map<String, dynamic>;
        expect(req['continue_rolling'], isFalse);
      }
    });

    test('polarity stripping table (nested parens, full-width parens, plurals, arrangement cues)', () {
      final cases = [
        (true, 'cozy felt piano, instrumental', 'cozy felt piano, expressive lead vocal, clear singing'),
        (true, 'dreamy ballad with intimate vocals, instrumental only', 'dreamy ballad with intimate vocals'),
        (true, 'warm indie rock, instrumental bridge, instrumental solo, instrumental intro, no vocals, purely instrumental', 'warm indie rock, instrumental bridge, instrumental solo, instrumental intro, expressive lead vocal, clear singing'),
        (true, 'dreamy rock, purely instrumental bridge, instrumental only solo, purely instrumental intro, no vocals, purely instrumental', 'dreamy rock, purely instrumental bridge, instrumental only solo, purely instrumental intro, expressive lead vocal, clear singing'),
        (true, 'dreamy rock (no vocals), purely instrumental guitar solo, warm instrumental acoustic bridge, purely instrumental, no vocals', 'dreamy rock, purely instrumental guitar solo, warm instrumental acoustic bridge, expressive lead vocal, clear singing'),
        (true, 'warm jazz, strictly instrumental, 100% instrumental, vocal-free, (entirely instrumental)', 'warm jazz, expressive lead vocal, clear singing'),
        (true, 'warm jazz (no vocals, soft drums)', 'warm jazz (soft drums), expressive lead vocal, clear singing'),
        (true, 'warm jazz（no vocals，soft drums）', 'warm jazz（soft drums）, expressive lead vocal, clear singing'),
        (true, 'warm jazz (soft drums, no vocals, piano (muted))', 'warm jazz (soft drums, piano (muted)), expressive lead vocal, clear singing'),
        (true, 'dreamy indie, purely instrumental guitar solos, warm instrumental bridges, no vocals', 'dreamy indie, purely instrumental guitar solos, warm instrumental bridges, expressive lead vocal, clear singing'),
        (false, 'minimalist synth pad, instrumental', 'minimalist synth pad, instrumental'),
        (false, 'warm guitar, purely instrumental bridge', 'warm guitar, purely instrumental bridge, instrumental'),
      ];
      for (final (isVocal, input, expected) in cases) {
        expect(MusicPromptCompiler.compileCaption(baseCaption: input, isVocal: isVocal), expected, reason: 'input=$input');
      }
      for (final raw in ['[instrumental]', '[verse]\n... — !!!']) {
        final p = MusicPromptCompiler.compile(stationId: 'lofi_piano', baseCaption: 'warm piano', bpm: 84, seed: 1, lyrics: raw);
        expect((p.isVocal, p.compiledLyrics, p.durationSecs), (false, '', kDefaultMusicSegmentDurationSecs));
      }
    });

    test('monotonic window duration, BPM scaling, override precision, Unicode scripts, and over-capacity guard', () {
      var prev = 0.0;
      for (final len in [1, 15, 25, 55, 65, 110, 150, 165, 210, 260, 350]) {
        final p = MusicPromptCompiler.compile(stationId: 'lofi_piano', baseCaption: 'warm piano', bpm: 96, seed: 7, lyrics: _cjk(len), capabilities: _aceV7);
        expect(legalBoundaries, contains(p.durationSecs), reason: 'len=$len');
        expect(p.durationSecs, inInclusiveRange(29.44, _aceV7.maxDurationMs / 1000.0));
        expect(p.durationSecs, greaterThanOrEqualTo(prev), reason: 'len=$len');
        prev = p.durationSecs;
      }

      const capped = MusicCapabilities(
        capacity: 2048, windowFrames: 256, windowOverlapFrames: 16, windowStrideFrames: 240,
        recommendedSegmentMs: 29440, maxDurationMs: 60000, promptMaxTokens: 256,
        lyricsMaxTokens: 384, textBudgetTokens: 510, usesNpuDecoder: true, supportsIntraSongStreaming: true,
      );
      expect(MusicPromptCompiler.compile(stationId: 'city_pop', baseCaption: 'groove', bpm: 96, seed: 8, lyrics: _cjk(260), capabilities: capped).durationSecs, 58.24);

      final midLyrics = _cjk(110);
      final slow = MusicPromptCompiler.compile(stationId: 'tea_chamber', baseCaption: 'ballad', bpm: 68, seed: 17, lyrics: midLyrics, capabilities: _aceV7);
      final fast = MusicPromptCompiler.compile(stationId: 'city_pop', baseCaption: 'pop', bpm: 136, seed: 17, lyrics: midLyrics, capabilities: _aceV7);
      expect(slow.durationSecs, greaterThan(fast.durationSecs));
      // Calibrated ~2.1 syl/s + 8.0 s cushion gives 110 CJK chars ample room to finish via EOS.
      expect(
        MusicPromptCompiler.estimateVocalDurationSecs(rawLyrics: midLyrics, bpm: 96, capabilities: _aceV7),
        greaterThanOrEqualTo(67.84),
      );

      for (final (override, expected) in [(28.125, 28.125), (199.75, 120.0), (0.75, 2.0)]) {
        expect(MusicPromptCompiler.compile(stationId: 'lofi_piano', baseCaption: 'piano', bpm: 84, seed: 14, durationSecsOverride: override).durationSecs, expected);
      }

      final scripts = [
        '[verse]\nНочь тихо падает на город\nОгни мерцают в тишине',
        '[verse]\nالليل يسقط بهدوء على المدينة\nالنجوم تلمع فوق البحر',
        '[verse]\nﾖﾙﾉｶｾﾞｶﾞﾌｸ\nﾏﾄﾞﾉｿﾄﾆﾂｷｶﾞﾐｴﾙ',
        '[verse]\nสายลมยามค่ำคืนพัดผ่าน\nแสงดาวส่องสว่างบนท้องฟ้า',
        '[verse]\nΗ νύχτα πέφτει ήσυχα στην πόλη',
        '[verse]\nUn café sous la lumière dorée\nLes souvenirs restent éveillés',
        '[verse]\n夜明けの風が吹く window light\nMidnight train carries our memories\n[chorus]\n静かに揺れるメロディ hold on tight',
      ];
      for (final raw in scripts) {
        final p = MusicPromptCompiler.compile(stationId: 'rainy_jazz', baseCaption: 'Rhodes', bpm: 92, seed: 12, lyrics: raw, capabilities: _aceV7);
        expect((p.isVocal, p.compiledLyrics, p.lyricsSnapshot), (true, raw, raw));
        expect(p.estimatedLyricTokens, greaterThan(16));
        expect(p.durationSecs, inInclusiveRange(29.44, 106.24));
        expect(legalBoundaries, contains(p.durationSecs));
      }

      // Punctuation-only line token boundary regression (366 CJK chars + "\n・" / "\n။").
      for (final mark in ['・', '။']) {
        final bp = MusicPromptCompiler.compile(
          stationId: 'lofi_piano', baseCaption: 'piano', bpm: 96, seed: 11,
          lyrics: '${List.filled(366, '夜').join()}\n$mark', capabilities: _aceV7,
        );
        expect((bp.estimatedLyricTokens, bp.exceedsLyricCapacity), (385, true), reason: 'mark=$mark');
      }

      final veryLong = _cjk(420);
      final over = MusicPromptCompiler.compile(stationId: 'morning_folk', baseCaption: 'guitar', bpm: 96, seed: 10, lyrics: veryLong, capabilities: _aceV7);
      expect(over.exceedsLyricCapacity, isTrue);
      expect(over.estimatedLyricTokens, greaterThan(_aceV7.lyricsMaxTokens));
      expect((over.lyricTokenLimit, over.compiledLyrics, over.lyricsSnapshot), (_aceV7.lyricsMaxTokens, veryLong, veryLong));
    });

    test('decouples vocal max_duration_secs ceiling without mutating lyrics or instrumental plans', () {
      const instCap = _aceV7;
      final inst = MusicPromptCompiler.compile(
        stationId: 'lofi_piano', baseCaption: 'warm piano', bpm: 84, seed: 1,
        capabilities: instCap,
      );
      expect(inst.maxDurationSecs, isNull);
      expect(jsonDecode(inst.toRequestJson()) as Map<String, dynamic>, isNot(contains('max_duration_secs')));

      final rawLyrics = '[verse]\n末班车开过长街\n窗外灯光慢慢退';
      final vocal48 = MusicPromptCompiler.compile(
        stationId: 'lofi_piano', baseCaption: 'warm piano', bpm: 84, seed: 42,
        lyrics: rawLyrics, capabilities: instCap, durationSecsOverride: 48.64,
      );
      expect((vocal48.durationSecs, vocal48.maxDurationSecs), (48.64, 77.44));
      expect(vocal48.compiledLyrics, rawLyrics);
      expect(vocal48.compiledLyrics, isNot(contains('[outro]')));
      final reqJson = jsonDecode(vocal48.toRequestJson()) as Map<String, dynamic>;
      expect(reqJson['max_duration_secs'], 77.44);
      final warmupJson = jsonDecode(vocal48.toRequestJson(warmupOnly: true)) as Map<String, dynamic>;
      expect(warmupJson, isNot(contains('max_duration_secs')));

      // Near/at model max omits max_duration_secs when snapped ceiling adds no headroom.
      final vocalAtMax = MusicPromptCompiler.compile(
        stationId: 'lofi_piano', baseCaption: 'warm piano', bpm: 84, seed: 42,
        lyrics: rawLyrics, capabilities: instCap, durationSecsOverride: 115.84,
      );
      expect(vocalAtMax.maxDurationSecs, isNull);

      // Short-capacity model (cap=1152 -> 39.04s) still preserves natural EOS headroom above 29.44s.
      const cap1152 = MusicCapabilities(
        capacity: 1152, windowFrames: 256, windowOverlapFrames: 16, windowStrideFrames: 240,
        recommendedSegmentMs: 28160, maxDurationMs: 39040, promptMaxTokens: 256,
        lyricsMaxTokens: 384, textBudgetTokens: 510, usesNpuDecoder: false, supportsIntraSongStreaming: true,
      );
      final vocalShortCap = MusicPromptCompiler.compile(
        stationId: 'lofi_piano', baseCaption: 'warm piano', bpm: 84, seed: 42,
        lyrics: rawLyrics, capabilities: cap1152,
      );
      expect(vocalShortCap.durationSecs, 29.44);
      expect(vocalShortCap.maxDurationSecs, 39.04);

      // Smaller device maxDurationMs clamps vocal ceiling cleanly to window boundary.
      const cap60 = MusicCapabilities(
        capacity: 2048, windowFrames: 256, windowOverlapFrames: 16, windowStrideFrames: 240,
        recommendedSegmentMs: 29440, maxDurationMs: 60000, promptMaxTokens: 256,
        lyricsMaxTokens: 384, textBudgetTokens: 510, usesNpuDecoder: true, supportsIntraSongStreaming: true,
      );
      final vocalClamped = MusicPromptCompiler.compile(
        stationId: 'lofi_piano', baseCaption: 'warm piano', bpm: 84, seed: 42,
        lyrics: rawLyrics, capabilities: cap60, durationSecsOverride: 48.64,
      );
      expect(vocalClamped.maxDurationSecs, 58.24);
      expect(vocal48 == MusicPromptCompiler.compile(
        stationId: 'lofi_piano', baseCaption: 'warm piano', bpm: 84, seed: 42,
        lyrics: rawLyrics, capabilities: instCap, durationSecsOverride: 48.64,
      ), isTrue);

      // Larger model capabilities (> 120s, e.g. cap=6144 -> 231.04s) scale dynamically without a 120s hardcode.
      const cap6144 = MusicCapabilities(
        capacity: 6144, windowFrames: 256, windowOverlapFrames: 16, windowStrideFrames: 240,
        recommendedSegmentMs: 29440, maxDurationMs: 231040, promptMaxTokens: 256,
        lyricsMaxTokens: 768, textBudgetTokens: 1022, usesNpuDecoder: true, supportsIntraSongStreaming: true,
      );
      final longOverride = MusicPromptCompiler.compile(
        stationId: 'city_pop', baseCaption: 'j-pop', bpm: 126, seed: 7,
        capabilities: cap6144, durationSecsOverride: 192.64,
      );
      expect(longOverride.durationSecs, 192.64);
      final longVocal = MusicPromptCompiler.compile(
        stationId: 'city_pop', baseCaption: 'j-pop', bpm: 100, seed: 7,
        lyrics: _cjk(260), capabilities: cap6144,
      );
      expect(longVocal.durationSecs, greaterThan(120.0));
      expect(longVocal.durationSecs, lessThanOrEqualTo(231.04));
      expect(longVocal.maxDurationSecs, isNotNull);
      expect(longVocal.maxDurationSecs!, greaterThan(longVocal.durationSecs));
      expect(longVocal.maxDurationSecs!, lessThanOrEqualTo(231.04));
    });
  });
}
