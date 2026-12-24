import 'dart:convert';

import 'package:bellbird/core/platform/bellbird_channels.dart';
import 'package:bellbird/core/platform/music_bridge_api.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_store.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

const MusicCapabilities _aceV7Caps = MusicCapabilities(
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

String _cjkTextOfLength(int n, {int charsPerLine = 10}) {
  const seed = '夜色落在安静街道微风吹过旧窗台';
  final buf = StringBuffer();
  for (var i = 0; i < n; i++) {
    if (i > 0 && i % charsPerLine == 0) {
      buf.write('\n');
    }
    buf.write(seed[i % seed.length]);
  }
  return buf.toString();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('MusicCapabilities DTO & bridge wire protocol', () {
    test('round-trips valid map with equality and nullable shortDitTextBudgetTokens', () {
      final map = _aceV7Caps.toMap();
      final parsed = MusicCapabilities.fromMap(map);
      expect(parsed, equals(_aceV7Caps));
      expect(parsed.hashCode, equals(_aceV7Caps.hashCode));
      expect(parsed!.usesNpuDecoder, isTrue);
      expect(parsed.shortDitTextBudgetTokens, 126);

      final withoutShortDit = Map<String, Object?>.of(map)
        ..['shortDitTextBudgetTokens'] = null;
      final parsedNullShort = MusicCapabilities.fromMap(withoutShortDit);
      expect(parsedNullShort, isNotNull);
      expect(parsedNullShort!.shortDitTextBudgetTokens, isNull);
    });

    test('rejects null, missing, negative, non-finite, fractional, and wrong-typed fields', () {
      expect(MusicCapabilities.fromMap(null), isNull);
      final base = _aceV7Caps.toMap();

      for (final key in base.keys) {
        if (key == 'shortDitTextBudgetTokens') continue;
        final missing = Map<String, Object?>.of(base)..remove(key);
        expect(MusicCapabilities.fromMap(missing), isNull, reason: 'missing $key');
      }

      final invalidValues = <String, List<Object?>>{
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

      for (final entry in invalidValues.entries) {
        for (final bad in entry.value) {
          final mutated = Map<String, Object?>.of(base)..[entry.key] = bad;
          expect(
            MusicCapabilities.fromMap(mutated),
            isNull,
            reason: '${entry.key}=$bad must be rejected',
          );
        }
      }
    });

    test('AndroidMusicBridge invokes musicGetCapabilities and forwards fullSegment', () async {
      const channel = MethodChannel(BellbirdChannels.tts);
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      final calls = <MethodCall>[];

      messenger.setMockMethodCallHandler(channel, (call) async {
        calls.add(call);
        switch (call.method) {
          case 'musicGetCapabilities':
            return _aceV7Caps.toMap();
          case 'musicSaveFavoriteWav':
            return <String, Object?>{
              'ok': true,
              'code': 'OK',
              'favorite': <String, Object?>{
                'id': 'fav_1',
                'title': 'Song',
                'presetId': 'lofi_piano',
                'seed': 7,
                'bpm': 84,
                'caption': 'warm piano',
                'durationMs': 96640,
                'sizeBytes': 1024,
                'createdAtMs': 1,
              },
            };
          default:
            return null;
        }
      });

      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));

      final bridge = AndroidMusicBridge(channel: channel);
      final caps = await bridge.musicGetCapabilities();
      expect(caps, equals(_aceV7Caps));

      await bridge.musicSaveFavoriteWav(
        title: 'Full Take',
        presetId: 'lofi_piano',
        seed: 7,
        bpm: 84,
        caption: 'warm piano',
      );
      expect(calls.last.arguments['fullSegment'], isFalse);

      await bridge.musicSaveFavoriteWav(
        title: 'Full Take',
        presetId: 'lofi_piano',
        seed: 7,
        bpm: 84,
        caption: 'warm piano',
        fullSegment: true,
      );
      expect(calls.last.arguments['fullSegment'], isTrue);

      messenger.setMockMethodCallHandler(channel, (call) async {
        throw MissingPluginException('not implemented');
      });
      expect(await bridge.musicGetCapabilities(), isNull);
    });
  });

  group('Neutral FmStation & LyricDraft versioning', () {
    test('7 built-in stations are polarity-neutral with expected defaults', () {
      expect(FmStation.defaultStations, hasLength(7));
      expect(FmStation.byId('rainy_jazz').frequencyMhz, 91.8);
      for (final station in FmStation.defaultStations) {
        expect(
          station.caption.toLowerCase(),
          isNot(endsWith('instrumental')),
          reason: '${station.id} must not hardcode trailing instrumental',
        );
        expect(
          station.caption.toLowerCase(),
          isNot(contains('vocal hum')),
          reason: '${station.id} must not hardcode vocal hum',
        );
        expect(station.defaultLyrics, isEmpty);
        expect(station.stationRevision, 1);
      }

      expect(FmStation.byId('focus_ambient').allowsRandomVocals, isFalse);
      expect(FmStation.byId('tea_chamber').allowsRandomVocals, isFalse);
      for (final id in [
        'lofi_piano',
        'rainy_jazz',
        'morning_folk',
        'city_pop',
        'indie_vocal',
      ]) {
        expect(
          FmStation.byId(id).allowsRandomVocals,
          isTrue,
          reason: '$id should allow random vocals by default',
        );
      }
    });

    test('legacy music_studio.json migrates safely without exposing drafts to pool', () {
      final legacyJson = jsonEncode({
        'version': 1,
        'builtInOverrides': {
          'focus_ambient': {
            'id': 'focus_ambient',
            'frequencyMhz': 98.6,
            'caption':
                '${FmStation.byId('focus_ambient').caption}, instrumental',
            'bpm': 72,
            'keyscale': 'D minor',
            'timesignature': '4',
            'defaultLyrics': '',
            'paletteIndex': 6,
          },
          'lofi_piano': {
            'id': 'lofi_piano',
            'frequencyMhz': 88.4,
            'caption': 'custom rain tape, dusty chords, instrumental',
            'bpm': 80,
            'keyscale': 'C minor',
            'timesignature': '4',
            'defaultLyrics': '',
            'paletteIndex': 1,
          },
        },
        'customStations': [
          {
            'id': 'fm_legacy1',
            'frequencyMhz': 93.4,
            'customName': 'Legacy Custom',
            'caption': 'night synth pad',
            'bpm': 100,
            'paletteIndex': 0,
          },
        ],
        'lyrics': [
          {
            'id': 'lyric_legacy1',
            'title': 'Private Draft',
            'rawLyrics': '[verse]\n悄悄写下的歌词',
            'updatedAtMs': 42,
          },
        ],
      });

      final store = FmStationStore()..loadFromJsonString(legacyJson);

      final focus = store.stationById('focus_ambient');
      expect(focus.allowsRandomVocals, isFalse);
      expect(focus.stationRevision, 1);
      expect(focus.caption, FmStation.byId('focus_ambient').caption);

      final lofi = store.stationById('lofi_piano');
      expect(lofi.allowsRandomVocals, isTrue);
      expect(lofi.stationRevision, 1);
      expect(lofi.caption, 'custom rain tape, dusty chords, instrumental');

      final custom = store.stationById('fm_legacy1');
      expect(custom.allowsRandomVocals, isTrue);
      expect(custom.stationRevision, 1);

      final draft = store.lyricById('lyric_legacy1')!;
      expect(draft.inRadioPool, isFalse);
      expect(draft.revision, 1);
    });

    test('stationRevision bumps only on acoustic edits; lyric revision and inRadioPool stay decoupled', () {
      final store = FmStationStore();

      // Built-in station rename/palette do not bump stationRevision.
      final renamed = store.updateStation(
        id: 'lofi_piano',
        customName: 'Late Piano',
        paletteIndex: 2,
      )!;
      expect(renamed.stationRevision, 1);

      // Acoustic field edits bump stationRevision one by one.
      final capEdited = store.updateStation(
        id: 'lofi_piano',
        caption: 'warm analog felt piano',
      )!;
      expect(capEdited.stationRevision, 2);

      final bpmEdited = store.updateStation(id: 'lofi_piano', bpm: 90)!;
      expect(bpmEdited.stationRevision, 3);

      final keyEdited = store.updateStation(
        id: 'lofi_piano',
        keyscale: 'D minor',
      )!;
      expect(keyEdited.stationRevision, 4);

      final sigEdited = store.updateStation(
        id: 'lofi_piano',
        timesignature: '3',
      )!;
      expect(sigEdited.stationRevision, 5);

      final vocalFlagEdited = store.updateStation(
        id: 'lofi_piano',
        allowsRandomVocals: false,
      )!;
      expect(vocalFlagEdited.stationRevision, 6);

      // Custom station starts at rev 1 and bumps on edit.
      final custom = store.addCustomStation(
        frequencyMhz: 93.6,
        name: 'Harbor',
        caption: 'misty harbor guitars',
        bpm: 88,
        paletteIndex: 3,
      )!;
      expect(custom.stationRevision, 1);
      expect(custom.allowsRandomVocals, isTrue);
      final customUpdated = store.saveCustomStation(
        id: custom.id,
        frequencyMhz: 93.6,
        name: 'Harbor',
        caption: 'misty harbor guitars',
        bpm: 94,
        paletteIndex: 3,
      )!;
      expect(customUpdated.stationRevision, 2);

      // User lyric starts private (inRadioPool == false) at rev 1.
      final draft = store.saveLyricDraft(
        title: 'First',
        rawLyrics: '[verse]\n微风吹过屋檐',
        nowMs: 100,
      )!;
      expect(draft.inRadioPool, isFalse);
      expect(draft.revision, 1);

      // Title-only and CRLF/whitespace-only updates do not bump revision.
      final titleOnly = store.saveLyricDraft(
        id: draft.id,
        title: 'Renamed',
        rawLyrics: '  [verse]\r\n微风吹过屋檐  ',
        nowMs: 200,
      )!;
      expect(titleOnly.revision, 1);
      expect(titleOnly.inRadioPool, isFalse);

      // Explicit inRadioPool toggle works without bumping revision.
      expect(store.setLyricInRadioPool(draft.id, true), isTrue);
      expect(store.lyricById(draft.id)!.inRadioPool, isTrue);
      expect(store.lyricById(draft.id)!.revision, 1);

      // Built-in lyric sample defaults false and toggles independently.
      final builtInId = LyricDraft.builtInSamples.first.id;
      expect(store.lyricById(builtInId)!.inRadioPool, isFalse);
      expect(store.setLyricInRadioPool(builtInId, true), isTrue);
      expect(store.lyricById(builtInId)!.inRadioPool, isTrue);
      expect(
        store.allLyrics.firstWhere((d) => d.id == builtInId).inRadioPool,
        isTrue,
      );

      // Substantive lyric change bumps revision while keeping inRadioPool.
      final edited = store.saveLyricDraft(
        id: draft.id,
        title: 'Renamed',
        rawLyrics: '[verse]\n微风吹过屋檐和长街',
        nowMs: 300,
      )!;
      expect(edited.revision, 2);
      expect(edited.inRadioPool, isTrue);

      // Full JSON round-trip preserves everything.
      final reloaded = FmStationStore()..loadFromJsonString(store.toJsonString());
      expect(reloaded.stationById('lofi_piano').stationRevision, 6);
      expect(reloaded.stationById('lofi_piano').allowsRandomVocals, isFalse);
      expect(reloaded.stationById(custom.id).stationRevision, 2);
      expect(reloaded.lyricById(draft.id)!.revision, 2);
      expect(reloaded.lyricById(draft.id)!.inRadioPool, isTrue);
      expect(reloaded.lyricById(builtInId)!.inRadioPool, isTrue);

      // Disabling built-in pool entry works cleanly.
      expect(reloaded.setLyricInRadioPool(builtInId, false), isTrue);
      expect(reloaded.lyricById(builtInId)!.inRadioPool, isFalse);
      expect(reloaded.setLyricInRadioPool('nonexistent_id', true), isFalse);
    });
  });

  group('MusicPromptCompiler', () {
    test('compiles all 7 stations cleanly for both instrumental and vocal plans', () {
      for (final station in FmStation.defaultStations) {
        final inst = MusicPromptCompiler.compile(
          stationId: station.id,
          stationRevision: station.stationRevision,
          baseCaption: station.caption,
          bpm: station.bpm,
          keyscale: station.keyscale,
          timesignature: station.timesignature,
          seed: 42,
          mode: MusicPlaybackMode.radio,
          rollingRequested: true,
          capabilities: _aceV7Caps,
        );
        expect(inst.isVocal, isFalse);
        expect(inst.compiledLyrics, isEmpty);
        expect(inst.compiledCaption, endsWith(', instrumental'));
        expect(inst.durationSecs, 29.44);
        expect(inst.allowRolling, isTrue);

        final vocal = MusicPromptCompiler.compile(
          stationId: station.id,
          stationRevision: station.stationRevision,
          baseCaption: station.caption,
          bpm: station.bpm,
          keyscale: station.keyscale,
          timesignature: station.timesignature,
          seed: 42,
          mode: MusicPlaybackMode.lockedOneShot,
          rollingRequested: true,
          lyrics: '[verse]\n晚风吹过安静的街角',
          lyricId: 'lyric_1',
          lyricRevision: 3,
          lyricTitleSnapshot: '晚风',
          capabilities: _aceV7Caps,
        );
        expect(vocal.isVocal, isTrue);
        expect(vocal.allowRolling, isFalse);
        expect(vocal.compiledCaption, contains('expressive lead vocal'));
        expect(vocal.compiledCaption.toLowerCase(), isNot(endsWith('instrumental')));
        expect(vocal.lyricId, 'lyric_1');
        expect(vocal.lyricRevision, 3);
        expect(vocal.lyricTitleSnapshot, '晚风');
        expect(vocal.lyricsSnapshot, vocal.compiledLyrics);

        final req =
            jsonDecode(
                  vocal.toRequestJson(
                    rollingSessionId: 'roll_9',
                    continueRolling: true,
                  ),
                )
                as Map<String, dynamic>;
        expect(req['continue_rolling'], isFalse);
      }
    });

    test('polarity stripping preserves instrumental bridge, solo, and intro phrases', () {
      final preserved = MusicPromptCompiler.compileCaption(
        baseCaption:
            'warm indie rock, instrumental bridge, instrumental solo, instrumental intro, no vocals, purely instrumental',
        isVocal: true,
      );
      expect(preserved, contains('instrumental bridge'));
      expect(preserved, contains('instrumental solo'));
      expect(preserved, contains('instrumental intro'));
      expect(preserved.toLowerCase(), isNot(contains('no vocals')));
      expect(preserved.toLowerCase(), isNot(contains('purely instrumental')));
      expect(preserved, endsWith(', expressive lead vocal, clear singing'));

      final trailingOnly = MusicPromptCompiler.compileCaption(
        baseCaption: 'cozy felt piano, instrumental',
        isVocal: true,
      );
      expect(
        trailingOnly,
        'cozy felt piano, expressive lead vocal, clear singing',
      );

      final alreadyVocal = MusicPromptCompiler.compileCaption(
        baseCaption: 'dreamy ballad with intimate vocals, instrumental only',
        isVocal: true,
      );
      expect(alreadyVocal, 'dreamy ballad with intimate vocals');
      expect(alreadyVocal.toLowerCase(), isNot(contains('expressive lead vocal')));

      final alreadyInst = MusicPromptCompiler.compileCaption(
        baseCaption: 'minimalist synth pad, instrumental',
        isVocal: false,
      );
      expect(alreadyInst, 'minimalist synth pad, instrumental');

      final tagOnlyLyrics = MusicPromptCompiler.compile(
        stationId: 'lofi_piano',
        baseCaption: 'warm piano',
        bpm: 84,
        seed: 1,
        lyrics: '[instrumental]',
      );
      expect(tagOnlyLyrics.isVocal, isFalse);
      expect(tagOnlyLyrics.compiledLyrics, isEmpty);
      expect(tagOnlyLyrics.durationSecs, kDefaultMusicSegmentDurationSecs);
    });

    test('continuous duration mapping is monotonic and snaps to legal window boundaries', () {
      final lengths = [1, 15, 25, 55, 65, 110, 150, 165, 210, 260, 350];
      double prev = 0.0;
      final legalBoundaries = <double>{
        for (var k = 1; k <= 12; k++)
          double.parse(((256 + (k - 1) * 240) / 25.0).toStringAsFixed(2)),
      };

      for (final len in lengths) {
        final plan = MusicPromptCompiler.compile(
          stationId: 'lofi_piano',
          baseCaption: 'warm piano',
          bpm: 96,
          seed: 7,
          lyrics: _cjkTextOfLength(len),
          capabilities: _aceV7Caps,
        );
        expect(
          legalBoundaries,
          contains(plan.durationSecs),
          reason: 'len=$len produced non-boundary duration ${plan.durationSecs}',
        );
        expect(plan.durationSecs, greaterThanOrEqualTo(29.44));
        expect(plan.durationSecs, lessThanOrEqualTo(106.24));
        expect(
          plan.durationSecs,
          greaterThanOrEqualTo(prev),
          reason: 'duration must be monotonic at len=$len',
        );
        prev = plan.durationSecs;
      }

      // Shorter maxDurationMs clamps without exceeding legal window boundary.
      const cappedCaps = MusicCapabilities(
        capacity: 2048,
        windowFrames: 256,
        windowOverlapFrames: 16,
        windowStrideFrames: 240,
        recommendedSegmentMs: 29440,
        maxDurationMs: 60000,
        promptMaxTokens: 256,
        lyricsMaxTokens: 384,
        textBudgetTokens: 510,
        usesNpuDecoder: true,
        supportsIntraSongStreaming: true,
      );
      final cappedPlan = MusicPromptCompiler.compile(
        stationId: 'city_pop',
        baseCaption: 'city pop groove',
        bpm: 96,
        seed: 8,
        lyrics: _cjkTextOfLength(260),
        capabilities: cappedCaps,
      );
      expect(cappedPlan.durationSecs, 58.24);

      // Mixed CJK / Japanese / English lyrics compute positive legal durations.
      final mixedPlan = MusicPromptCompiler.compile(
        stationId: 'city_pop',
        baseCaption: 'city pop groove',
        bpm: 112,
        seed: 9,
        lyrics:
            '[verse]\n夜明けの風が吹く window light\nMidnight train carries our memories\n'
            '[chorus]\n静かに揺れるメロディ hold on tight',
        capabilities: _aceV7Caps,
      );
      expect(mixedPlan.isVocal, isTrue);
      expect(legalBoundaries, contains(mixedPlan.durationSecs));
      expect(mixedPlan.durationSecs, inInclusiveRange(29.44, 106.24));
    });

    test('flags over-capacity lyrics without truncating lyricsSnapshot or compiledLyrics', () {
      final veryLong = _cjkTextOfLength(420);
      final plan = MusicPromptCompiler.compile(
        stationId: 'morning_folk',
        baseCaption: 'acoustic guitar',
        bpm: 96,
        seed: 10,
        lyrics: veryLong,
        capabilities: _aceV7Caps,
      );
      expect(plan.exceedsLyricCapacity, isTrue);
      expect(plan.estimatedLyricTokens, greaterThan(_aceV7Caps.lyricsMaxTokens));
      expect(plan.lyricTokenLimit, _aceV7Caps.lyricsMaxTokens);
      expect(plan.compiledLyrics, veryLong);
      expect(plan.lyricsSnapshot, veryLong);
    });
  });
}
