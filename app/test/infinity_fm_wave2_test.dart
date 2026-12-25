import 'dart:async';
import 'dart:convert';

import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_sheets.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_store.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_workspace.dart';
import 'package:bellbird/features/infinity_fm/studio/lyric_stationery_sheet.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/library/radio_library_sheet.dart';
import 'package:bellbird/features/infinity_fm/studio/radio_tune_sheet.dart';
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

class _ControllableStudioBridge extends FakeVoicePlatformBridge {
  _ControllableStudioBridge({super.engineStatus});

  Completer<String?>? loadGate;
  bool saveResult = true;
  Completer<void>? saveFavoriteGate;
  final List<Completer<bool>> saveGates = [];
  final List<String> savedPayloads = [];
  final List<Completer<List<MusicFavorite>>> listFavoritesGates = [];

  @override
  Future<List<MusicFavorite>> musicListFavorites() {
    if (listFavoritesGates.isNotEmpty) {
      return listFavoritesGates.removeAt(0).future;
    }
    return super.musicListFavorites();
  }

  @override
  Future<String?> musicLoadStudioJson() async {
    final gate = loadGate;
    if (gate != null) return gate.future;
    return musicStudioJson;
  }

  @override
  Future<bool> musicSaveStudioJson(String json) async {
    musicSaveStudioCalls++;
    savedPayloads.add(json);
    if (saveGates.isNotEmpty) {
      final gate = saveGates.removeAt(0);
      final ok = await gate.future;
      if (ok) musicStudioJson = json;
      return ok;
    }
    if (!saveResult) return false;
    musicStudioJson = json;
    return true;
  }

  @override
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicSaveFavoriteWav({
    required String title,
    required String presetId,
    required int seed,
    int? bpm,
    required String caption,
    int seconds = 30,
    String? lyricId,
    int? lyricRevision,
    bool fullSegment = false,
    String? expectedSegmentId,
  }) async {
    final gate = saveFavoriteGate;
    if (gate != null) {
      await gate.future;
    }
    return super.musicSaveFavoriteWav(
      title: title,
      presetId: presetId,
      seed: seed,
      bpm: bpm,
      caption: caption,
      seconds: seconds,
      lyricId: lyricId,
      lyricRevision: lyricRevision,
      fullSegment: fullSegment,
      expectedSegmentId: expectedSegmentId,
    );
  }
}

Widget _appWithMedia({
  required Locale locale,
  required double width,
  required double textScale,
  required Widget home,
}) {
  return MaterialApp(
    locale: locale,
    supportedLocales: AppStrings.supportedLocales,
    localizationsDelegates: AppStrings.localizationsDelegates,
    builder: (ctx, child) => MediaQuery(
      data: MediaQueryData(
        size: Size(width, 720),
        padding: const EdgeInsets.only(top: 28, bottom: 16),
        textScaler: TextScaler.linear(textScale),
      ),
      child: child!,
    ),
    home: home,
  );
}

void main() {
  group('P1-1 / P1-2: FmStationStore integrity & persistence', () {
    test('edit built-in, restore default, reject empty caption, reject 65th draft', () {
      final store = FmStationStore();
      expect(store.stations.length, 7);

      final edited = store.updateStation(
        id: 'rainy_jazz',
        customName: '深夜爵士吧',
        caption: '   ', // Blank caption preserves existing caption (P2-1).
        bpm: 88,
        paletteIndex: 2,
      );
      expect(edited!.caption, FmStation.byId('rainy_jazz').caption);
      expect(edited.customName, '深夜爵士吧');

      // Reject empty caption on create (P2-1) and collision on official frequency.
      expect(
        store.addCustomStation(
          frequencyMhz: 93.6,
          name: 'Empty',
          caption: '   ',
          bpm: 90,
          paletteIndex: 1,
        ),
        isNull,
      );
      expect(
        store.addCustomStation(
          frequencyMhz: 91.8,
          name: 'Conflict',
          caption: 'warm Rhodes',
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

      // P1-2: saving 65th lyric draft rejects instead of silently evicting old draft.
      for (int i = 0; i < FmStationStore.maxUserLyrics; i++) {
        expect(
          store.saveLyricDraft(
            title: 'Draft $i',
            rawLyrics: '[verse]\nLine $i',
            nowMs: 1700000000000 + i,
          ),
          isNotNull,
        );
      }
      expect(store.userLyrics.length, FmStationStore.maxUserLyrics);
      expect(
        store.saveLyricDraft(
          title: 'Overflow Draft',
          rawLyrics: '[verse]\nMust not evict old',
          nowMs: 1700000009999,
        ),
        isNull,
      );
      expect(store.userLyrics.length, FmStationStore.maxUserLyrics);
      expect(store.userLyrics.any((d) => d.title == 'Draft 0'), isTrue);

      // Round-trip & restore/delete.
      final hydrated = FmStationStore()..loadFromJsonString(store.toJsonString());
      expect(hydrated.stations.length, 8);
      expect(hydrated.stationById('rainy_jazz').customName, '深夜爵士吧');
      expect(hydrated.restoreDefault('rainy_jazz'), isTrue);
      expect(hydrated.deleteCustomStation(custom!.id), isTrue);
      expect(hydrated.stations.length, 7);
    });

    test('P1-2: duplicate IDs, conflicting freqs, empty caption, and corrupt entries are skipped cleanly', () {
      final raw = jsonEncode({
        'version': 1,
        'builtInOverrides': {
          'lofi_piano': 'corrupt_string',
          'city_pop': {
            'id': 'morning_folk', // Mismatched inner ID -> skipped!
            'frequencyMhz': 102.0,
            'caption': 'mismatched override',
            'bpm': 110,
            'paletteIndex': 0,
            'customName': '错位官方台',
          },
          'rainy_jazz': {
            'id': 'rainy_jazz',
            'frequencyMhz': 91.8,
            'caption': 'valid jazz',
            'bpm': 90,
            'paletteIndex': 4,
            'customName': '好爵士',
          },
        },
        'customStations': [
          {'id': 'bad_no_name', 'frequencyMhz': 93.6, 'caption': 'x'},
          {'id': 'bad_empty_cap', 'frequencyMhz': 93.8, 'customName': '空描述', 'caption': '   '},
          {
            'id': 'fm_ok_1',
            'frequencyMhz': 94.2,
            'customName': '海边夜色',
            'caption': 'warm tape synth',
            'bpm': 88,
            'paletteIndex': 1,
          },
          {
            'id': 'fm_ok_1', // Duplicate ID -> skipped.
            'frequencyMhz': 94.6,
            'customName': '重复ID',
            'caption': 'dup id',
            'bpm': 90,
            'paletteIndex': 2,
          },
          {
            'id': 'fm_dup_freq', // Conflicts with 94.2 -> skipped.
            'frequencyMhz': 94.2,
            'customName': '重复频点',
            'caption': 'dup freq',
            'bpm': 90,
            'paletteIndex': 2,
          },
          {
            'id': 'fm_out_of_band', // Out of 88.0..108.0 -> skipped.
            'frequencyMhz': 112.4,
            'customName': '越界频点',
            'caption': 'bad freq',
            'bpm': 90,
            'paletteIndex': 2,
          },
        ],
        'lyrics': [
          {'id': 'bad_missing_lyrics', 'title': 'Oops'},
          {
            'id': 'lyric_ok_1',
            'title': '有效词稿',
            'rawLyrics': '[verse]\n微风吹过',
            'updatedAtMs': 100,
          },
          {
            'id': 'lyric_ok_1', // Duplicate ID -> skipped.
            'title': '重复词稿',
            'rawLyrics': '[verse]\n重复内容',
            'updatedAtMs': 200,
          },
        ],
        'probes': {
          'extreme': {'elapsedMs': -5},
          'turbo': {'elapsedMs': 12800, 'rtf': 1.25, 'testedAtMs': 200},
        },
      });
      final store = FmStationStore()..loadFromJsonString(raw);
      expect(store.stationById('rainy_jazz').customName, '好爵士');
      expect(store.hasBuiltInOverride('city_pop'), isFalse);
      expect(store.stationById('city_pop').customName, isNull);
      expect(store.stationById('morning_folk').customName, isNull);
      expect(store.stations.where((s) => s.id == 'morning_folk').length, 1);
      expect(store.customStations.map((s) => s.id).toList(), ['fm_ok_1']);
      expect(store.customStations.first.customName, '海边夜色');
      expect(store.userLyrics.map((d) => d.id).toList(), ['lyric_ok_1']);
      expect(store.userLyrics.first.title, '有效词稿');
      expect(store.probeFor(MusicRenderMode.extreme), isNull);
      expect(store.probeFor(MusicRenderMode.turbo)?.elapsedMs, 12800);
    });
  });

  group('P1-1 / P1-3 / P1-4 / P1-5: MusicRadioController regressions', () {
    test('P1-1: writes await initial studio load and rollback when save returns false', () async {
      final preExisting = FmStationStore()
        ..saveLyricDraft(
          id: 'lyric_existing',
          title: '旧词稿',
          rawLyrics: '[verse]\n旧旋律',
          nowMs: 1,
        );
      final bridge = _ControllableStudioBridge(engineStatus: _musicReady())
        ..loadGate = Completer<String?>();
      final ctrl = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
      );

      final actFuture = ctrl.activate();
      final writeFuture = ctrl.saveLyricDraft(
        title: '新词稿',
        rawLyrics: '[verse]\n新旋律',
      );
      await pumpEventQueue();
      expect(bridge.musicSaveStudioCalls, 0);

      bridge.loadGate!.complete(preExisting.toJsonString());
      await Future.wait([actFuture, writeFuture]);

      // Both old and new drafts survive.
      expect(ctrl.studio.userLyrics.map((d) => d.title).toSet(), {'旧词稿', '新词稿'});

      // Save failure rolls back in-memory state cleanly.
      bridge.saveResult = false;
      final failed = await ctrl.saveLyricDraft(
        title: '失败词稿',
        rawLyrics: '[verse]\n不该留下',
      );
      expect(failed, isNull);
      expect(ctrl.studio.userLyrics.any((d) => d.title == '失败词稿'), isFalse);

      // R2 P1-1: overlapping saves serialize strictly (zero stale overwrite).
      bridge.saveResult = true;
      final gate1 = Completer<bool>();
      final gate2 = Completer<bool>();
      bridge.saveGates.addAll([gate1, gate2]);
      final f1 = ctrl.saveLyricDraft(title: '串行A', rawLyrics: '[verse]\nA');
      final f2 = ctrl.saveLyricDraft(title: '串行B', rawLyrics: '[verse]\nB');
      await pumpEventQueue();
      expect(bridge.savedPayloads.length, 3); // Only first queued save in flight.
      gate1.complete(true);
      await pumpEventQueue();
      expect(bridge.savedPayloads.length, 4); // Second save starts AFTER first commits.
      gate2.complete(true);
      await Future.wait([f1, f2]);
      final persisted = FmStationStore()..loadFromJsonString(bridge.musicStudioJson);
      expect(persisted.userLyrics.any((d) => d.title == '串行A'), isTrue);
      expect(persisted.userLyrics.any((d) => d.title == '串行B'), isTrue);

      // R3 P1-1: failed save rollback does NOT overwrite a concurrent channel switch.
      final switchGate = Completer<bool>();
      bridge.saveGates.add(switchGate);
      final failedEdit = ctrl.saveStationEdit(
        id: 'lofi_piano',
        customName: '会失败的改名',
      );
      await pumpEventQueue();
      await ctrl.selectPreset('city_pop');
      switchGate.complete(false);
      expect(await failedEdit, isNull);
      expect(ctrl.station.id, 'city_pop');
      expect(ctrl.studio.stationById('lofi_piano').customName, isNull);
      ctrl.dispose();
    });

    test('P1-3: 256f probe obeys real Android event sequence (stage=done/renderComplete=false ignored; pause/resume stays isolated)', () async {
      int clockMs = 1000;
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReady());
      final ctrl = MusicRadioController(
        bridge: fake,
        nowMs: () => clockMs,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl.activate();

      await ctrl.probeRenderMode(MusicRenderMode.extreme);
      expect(ctrl.continuousRadioActive, isFalse);
      expect(ctrl.segmentsPlayed, 0);
      final errSeg = fake.musicStartCalls.last.segmentId;
      clockMs = 3000;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.composingLm,
          segmentId: errSeg,
        ),
      );
      await pumpEventQueue();
      clockMs = 9000;
      // Mirrors StereoMusicPlayer.kt:824 — onFirstChunk emits stage=done with renderComplete=false!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          stage: MusicGenStage.done,
          npuReleased: true,
          renderComplete: false,
          positionMs: 1000,
          durationMs: 10240,
          segmentId: errSeg,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.probeRecords[MusicRenderMode.extreme], isNull);
      expect(fake.musicRenderToCacheCalls, isEmpty);

      // Pause & resume while renderComplete=false MUST NOT enable radio continuation.
      await ctrl.togglePlayPause();
      expect(ctrl.state, MusicPlaybackState.paused);
      await ctrl.togglePlayPause();
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.continuousRadioActive, isFalse);
      expect(fake.musicRenderToCacheCalls, isEmpty);

      // Error mid-probe clears tracking and records nothing.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.error,
          segmentId: errSeg,
          error: 'DECODE_ERR',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.probingRenderMode, isNull);
      expect(ctrl.probeRecords[MusicRenderMode.extreme], isNull);
      expect(ctrl.probeError, 'DECODE_ERR');

      // Successful probe commits only when renderComplete == true, and post-commit pause/resume
      // on the same probe clip STILL keeps continuousRadioActive == false!
      clockMs = 10000;
      await ctrl.probeRenderMode(MusicRenderMode.turbo);
      final okSeg = fake.musicStartCalls.last.segmentId;
      clockMs = 14000;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.composingLm,
          segmentId: okSeg,
        ),
      );
      await pumpEventQueue();
      clockMs = 24240;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          stage: MusicGenStage.done,
          npuReleased: true,
          renderComplete: true,
          durationMs: 10240,
          segmentId: okSeg,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.probingRenderMode, isNull);
      expect(ctrl.probeRecords[MusicRenderMode.turbo]?.elapsedMs, 10240);
      expect(ctrl.probeRecords[MusicRenderMode.turbo]?.rtf, closeTo(1.0, 0.001));
      await ctrl.togglePlayPause();
      await ctrl.togglePlayPause();
      expect(ctrl.continuousRadioActive, isFalse);
      expect(fake.musicRenderToCacheCalls, isEmpty);
      ctrl.dispose();
    });

    test('P1-4: applyTune startImmediately starts playback from idle', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReady());
      final ctrl = MusicRadioController(
        bridge: fake,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl.activate();

      // Silent idle edit -> warmup only, zero startSegment.
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'rainy_jazz'));
      expect(fake.musicStartCalls, isEmpty);

      // Composer "Generate" / Stationery "Save & Sing" -> starts immediately!
      await ctrl.applyTune(
        const MusicTuneConfig(presetId: 'city_pop'),
        startImmediately: true,
      );
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.state, MusicPlaybackState.generating);
      expect(ctrl.continuousRadioActive, isTrue);
      ctrl.dispose();
    });

    test('P1-5: edit/delete linked lyric draft keeps tune & favorite lineage coherent', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReady());
      final ctrl = MusicRadioController(
        bridge: fake,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl.activate();

      final draft = await ctrl.saveLyricDraft(
        title: '末班车',
        rawLyrics: '[verse]\n第一版',
      );
      expect(draft, isNotNull);
      await ctrl.applyTune(
        ctrl.tune.copyWith(
          customLyrics: draft!.rawLyrics,
          activeLyricId: draft.id,
        ),
      );
      expect(await ctrl.saveCurrentClip(title: '末班车 · 暮色人声'), isTrue);
      expect(ctrl.favorites.first.lyricId, draft.id);

      // Edit draft -> _tune.customLyrics refreshes automatically!
      final updated = await ctrl.saveLyricDraft(
        id: draft.id,
        title: '末班车',
        rawLyrics: '[chorus]\n第二版副歌',
      );
      expect(updated, isNotNull);
      expect(ctrl.tune.customLyrics, '[chorus]\n第二版副歌');

      // Delete draft -> single-point atomic studio delete: _tune.activeLyricId clears,
      // saved favorite keeps immutable weak lyricId (symmetric with presetId),
      // and live resolution returns null.
      expect(await ctrl.deleteLyricDraft(draft.id), isTrue);
      expect(ctrl.tune.activeLyricId, isNull);
      final favAfterDelete = ctrl.favorites.firstWhere((f) => f.title == '末班车 · 暮色人声');
      expect(favAfterDelete.lyricId, draft.id);
      expect(ctrl.lyricForFavorite(favAfterDelete), isNull);

      // R2/R3 P1-5: prebuffered segment promoted to foreground preserves custom station origin
      // after deleting the custom station, and clears active/prebuffered lyricId.
      final custom = await ctrl.createCustomStation(
        frequencyMhz: 93.6,
        name: '雨夜茶屋',
        caption: 'warm cello in rain',
        bpm: 78,
        paletteIndex: 2,
        keyscale: 'E minor',
        timesignature: '3',
      );
      expect(custom, isNotNull);
      expect(custom!.keyscale, 'E minor');
      expect(custom.timesignature, '3');
      final draft2 = await ctrl.saveLyricDraft(
        title: '临时词',
        rawLyrics: '[verse]\n雨点落',
      );
      await ctrl.applyTune(
        ctrl.tune.copyWith(customLyrics: draft2!.rawLyrics, activeLyricId: draft2.id),
        startImmediately: true,
      );
      final seg1 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 28160,
          segmentId: seg1,
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      final bgJob = fake.musicRenderToCacheCalls.last;
      final bgSeg = bgJob.segmentId;
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: bgSeg,
            title: '雨夜茶屋',
            presetId: custom.id,
            seed: bgJob.seed,
            bpm: 78,
            caption: 'warm cello in rain',
            durationMs: 29440,
            sizeBytes: 1024,
            createdAtMs: 10,
            lyricId: draft2.id,
          ),
        ],
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: bgJob.jobId,
          segmentId: bgSeg,
          presetId: custom.id,
          seed: bgJob.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: bgJob.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      // Background completion must NOT cut seg1; explicit play loads the cached track.
      expect(ctrl.segmentId, seg1);
      await ctrl.playCachedTrack(bgSeg, resumeRadioAfter: true);
      await ctrl.deleteLyricDraft(draft2.id);
      await ctrl.deleteCustomStation(custom.id);
      expect(await ctrl.saveCurrentClip(title: 'fallback'), isTrue);
      final saved = ctrl.favorites.first;
      expect(saved.presetId, custom.id);
      expect(saved.title, '雨夜茶屋');
      expect(saved.caption, 'warm cello in rain');
      expect(saved.bpm, 78);
      expect(saved.lyricId, draft2.id);
      expect(ctrl.lyricForFavorite(saved), isNull);
      ctrl.dispose();
    });

    test('soft-link: deleteLyricDraft write failure interleaved with in-flight save preserves live draft and both favorites', () async {
      final bridge = _ControllableStudioBridge(engineStatus: _musicReady());
      final ctrl = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl.activate();

      final draft = await ctrl.saveLyricDraft(
        title: '晚风',
        rawLyrics: '[verse]\n晚风吹',
      );
      expect(draft, isNotNull);
      await ctrl.applyTune(
        ctrl.tune.copyWith(
          customLyrics: draft!.rawLyrics,
          activeLyricId: draft.id,
        ),
      );
      expect(await ctrl.saveCurrentClip(title: '已有收藏'), isTrue);
      expect(ctrl.favorites.single.lyricId, draft.id);
      expect(ctrl.lyricForFavorite(ctrl.favorites.single)?.id, draft.id);

      // Start an in-flight save and fail deleteLyricDraft's studio JSON write mid-flight.
      bridge.saveFavoriteGate = Completer<void>();
      bridge.saveResult = false;
      final inFlightSave = ctrl.saveCurrentClip(title: '在途收藏');
      await pumpEventQueue();
      final deleteOk = await ctrl.deleteLyricDraft(draft.id);
      expect(deleteOk, isFalse);
      // Zero memory mutation on write failure.
      expect(ctrl.studio.lyricById(draft.id), isNotNull);
      expect(ctrl.tune.activeLyricId, draft.id);

      bridge.saveFavoriteGate!.complete();
      expect(await inFlightSave, isTrue);
      final existing = ctrl.favorites.firstWhere((f) => f.title == '已有收藏');
      final inFlight = ctrl.favorites.firstWhere((f) => f.title == '在途收藏');
      expect(existing.lyricId, draft.id);
      expect(inFlight.lyricId, draft.id);
      expect(ctrl.lyricForFavorite(existing)?.id, draft.id);
      expect(ctrl.lyricForFavorite(inFlight)?.id, draft.id);
      ctrl.dispose();
    });

    test('soft-link: deleteLyricDraft succeeding during in-flight save keeps both favorites without dangling resolution across reload', () async {
      final bridge = _ControllableStudioBridge(engineStatus: _musicReady());
      final ctrl = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl.activate();

      final draft = await ctrl.saveLyricDraft(
        title: '雨窗',
        rawLyrics: '[verse]\n雨声落',
      );
      expect(draft, isNotNull);
      await ctrl.applyTune(
        ctrl.tune.copyWith(
          customLyrics: draft!.rawLyrics,
          activeLyricId: draft.id,
        ),
      );
      expect(await ctrl.saveCurrentClip(title: '雨窗曲 A'), isTrue);

      // Interleave successful deleteLyricDraft while a second save is in flight.
      bridge.saveFavoriteGate = Completer<void>();
      final inFlightSave = ctrl.saveCurrentClip(title: '雨窗曲 B');
      await pumpEventQueue();
      expect(await ctrl.deleteLyricDraft(draft.id), isTrue);
      expect(ctrl.studio.lyricById(draft.id), isNull);
      expect(ctrl.tune.activeLyricId, isNull);

      bridge.saveFavoriteGate!.complete();
      expect(await inFlightSave, isTrue);
      expect(ctrl.favorites.length, 2);
      for (final f in ctrl.favorites) {
        expect(f.lyricId, draft.id);
        expect(ctrl.lyricForFavorite(f), isNull);
      }
      ctrl.dispose();

      // Reload fresh controller from persisted studio JSON + favorites.
      final reloaded = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
      );
      await reloaded.activate();
      expect(reloaded.studio.lyricById(draft.id), isNull);
      expect(reloaded.lyricsNotebook.any((d) => d.id == draft.id), isFalse);
      expect(reloaded.favorites.length, 2);
      for (final f in reloaded.favorites) {
        expect(f.lyricId, draft.id);
        expect(reloaded.lyricForFavorite(f), isNull);
      }
      reloaded.dispose();
    });

    test('R7 P1: Random.secure() IDs stay globally unique across same-ms clock and recreated controllers', () async {
      final safeIdRe = RegExp(r'^[A-Za-z0-9_-]{1,64}$');
      final lyricIdRe = RegExp(r'^lyric_[0-9a-f]{32}$');
      final stationIdRe = RegExp(r'^fm_[0-9a-f]{32}$');
      const fixedNowMs = 1700000000000;

      final bridge1 = _ControllableStudioBridge(engineStatus: _musicReady());
      final ctrl1 = MusicRadioController(
        bridge: bridge1,
        nowMs: () => fixedNowMs,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl1.activate();
      final lyric1 = await ctrl1.saveLyricDraft(
        title: '同毫秒词1',
        rawLyrics: '[verse]\n第一首',
      );
      final station1 = await ctrl1.createCustomStation(
        frequencyMhz: 93.6,
        name: '同毫秒台1',
        caption: 'warm lofi piano',
        bpm: 86,
        paletteIndex: 1,
        select: false,
      );
      ctrl1.dispose();

      // Recreate a fresh controller with identical persisted state and identical clock.
      final ctrl2 = MusicRadioController(
        bridge: bridge1,
        nowMs: () => fixedNowMs,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl2.activate();
      final lyric2 = await ctrl2.saveLyricDraft(
        title: '同毫秒词2',
        rawLyrics: '[verse]\n第二首',
      );
      final station2 = await ctrl2.createCustomStation(
        frequencyMhz: 94.0,
        name: '同毫秒台2',
        caption: 'warm dusty jazz',
        bpm: 92,
        paletteIndex: 2,
        select: false,
      );
      ctrl2.dispose();

      expect(lyric1, isNotNull);
      expect(lyric2, isNotNull);
      expect(station1, isNotNull);
      expect(station2, isNotNull);
      for (final id in [lyric1!.id, lyric2!.id]) {
        expect(safeIdRe.hasMatch(id), isTrue);
        expect(lyricIdRe.hasMatch(id), isTrue);
      }
      for (final id in [station1!.id, station2!.id]) {
        expect(safeIdRe.hasMatch(id), isTrue);
        expect(stationIdRe.hasMatch(id), isTrue);
      }
      expect(lyric1.id, isNot(lyric2.id));
      expect(station1.id, isNot(station2.id));
    });

    test('R7 P1: saving with deleted lyric/station ID mints a fresh ID and never hijacks old favorites', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReady());
      final ctrl = MusicRadioController(
        bridge: fake,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl.activate();

      // 1) Lyric draft: create -> link favorite -> delete -> re-save with deleted ID.
      final oldLyric = (await ctrl.saveLyricDraft(
        title: '旧词稿',
        rawLyrics: '[verse]\n旧句子',
      ))!;
      await ctrl.applyTune(
        ctrl.tune.copyWith(
          customLyrics: oldLyric.rawLyrics,
          activeLyricId: oldLyric.id,
        ),
      );
      expect(await ctrl.saveCurrentClip(title: '旧词收藏'), isTrue);
      expect(await ctrl.deleteLyricDraft(oldLyric.id), isTrue);

      final recreatedLyric = (await ctrl.saveLyricDraft(
        id: oldLyric.id,
        title: '新词稿',
        rawLyrics: '[verse]\n新句子',
      ))!;
      expect(recreatedLyric.id, isNot(oldLyric.id));
      final oldLyricFav = ctrl.favorites.firstWhere((f) => f.title == '旧词收藏');
      expect(oldLyricFav.lyricId, oldLyric.id);
      expect(ctrl.lyricForFavorite(oldLyricFav), isNull);

      // Existing live lyric ID updates in place.
      final editedLiveLyric = (await ctrl.saveLyricDraft(
        id: recreatedLyric.id,
        title: '新词稿V2',
        rawLyrics: '[verse]\n改过的句子',
      ))!;
      expect(editedLiveLyric.id, recreatedLyric.id);

      // 2) Custom station: create -> save favorite -> delete -> save with deleted ID.
      final oldStation = (await ctrl.saveCustomStation(
        frequencyMhz: 93.6,
        name: '旧自建台',
        caption: 'warm cello',
        bpm: 78,
        paletteIndex: 2,
        select: true,
      ))!;
      expect(await ctrl.saveCurrentClip(title: '旧台收藏'), isTrue);
      expect(await ctrl.deleteCustomStation(oldStation.id), isTrue);

      final recreatedStation = (await ctrl.saveCustomStation(
        id: oldStation.id,
        frequencyMhz: 93.6,
        name: '新自建台',
        caption: 'ambient synth',
        bpm: 100,
        paletteIndex: 0,
      ))!;
      expect(recreatedStation.id, isNot(oldStation.id));
      final oldStationFav = ctrl.favorites.firstWhere((f) => f.title == '旧台收藏');
      expect(oldStationFav.presetId, oldStation.id);
      expect(ctrl.studio.findById(oldStationFav.presetId), isNull);

      // Live custom station ID updates in place; built-in ID never reused as custom.
      final updatedLiveStation = (await ctrl.saveCustomStation(
        id: recreatedStation.id,
        frequencyMhz: 94.0,
        name: '新自建台V2',
        caption: 'ambient synth v2',
        bpm: 102,
        paletteIndex: 3,
      ))!;
      expect(updatedLiveStation.id, recreatedStation.id);
      expect(updatedLiveStation.frequencyMhz, 94.0);

      final fromBuiltInId = (await ctrl.saveCustomStation(
        id: 'lofi_piano',
        frequencyMhz: 96.4,
        name: '误传内置ID',
        caption: 'new station',
        bpm: 90,
        paletteIndex: 1,
      ))!;
      expect(fromBuiltInId.id, isNot('lofi_piano'));
      expect(fromBuiltInId.isBuiltIn, isFalse);
      ctrl.dispose();
    });

    test('R7 final: saveStationEdit with deleted custom ID mints fresh Random.secure() ID without hijacking old favorites', () async {
      final stationIdRe = RegExp(r'^fm_[0-9a-f]{32}$');
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReady());
      final ctrl = MusicRadioController(
        bridge: fake,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl.activate();

      // Create custom station -> save favorite -> delete custom station.
      final oldStation = (await ctrl.createCustomStation(
        frequencyMhz: 93.6,
        name: '旧台A',
        caption: 'warm cello',
        bpm: 78,
        paletteIndex: 2,
        select: true,
      ))!;
      expect(await ctrl.saveCurrentClip(title: '旧台曲A'), isTrue);
      expect(await ctrl.deleteCustomStation(oldStation.id), isTrue);

      // Occupied frequency still rejected when falling back to create.
      final conflict = await ctrl.saveStationEdit(
        id: oldStation.id,
        frequencyMhz: 88.4,
        customName: '冲突频点',
        caption: 'warm synth',
        bpm: 90,
        paletteIndex: 0,
      );
      expect(conflict, isNull);

      // Valid edit on deleted ID allocates a brand-new Random.secure() ID.
      final recreated = (await ctrl.saveStationEdit(
        id: oldStation.id,
        frequencyMhz: 93.6,
        customName: '重生台A',
        caption: 'ambient synth',
        bpm: 100,
        paletteIndex: 1,
      ))!;
      expect(recreated.id, isNot(oldStation.id));
      expect(stationIdRe.hasMatch(recreated.id), isTrue);
      expect(recreated.isBuiltIn, isFalse);
      expect(recreated.frequencyMhz, 93.6);
      final oldFav = ctrl.favorites.firstWhere((f) => f.title == '旧台曲A');
      expect(oldFav.presetId, oldStation.id);
      expect(ctrl.studio.findById(oldFav.presetId), isNull);

      // Live custom station still updates in place; built-in override still works.
      final editedLive = (await ctrl.saveStationEdit(
        id: recreated.id,
        frequencyMhz: 94.2,
        customName: '重生台A2',
      ))!;
      expect(editedLive.id, recreated.id);
      expect(editedLive.frequencyMhz, 94.2);

      final editedBuiltIn = (await ctrl.saveStationEdit(
        id: 'lofi_piano',
        customName: '官方覆盖',
      ))!;
      expect(editedBuiltIn.id, 'lofi_piano');
      expect(editedBuiltIn.isBuiltIn, isTrue);
      expect(ctrl.studio.hasBuiltInOverride('lofi_piano'), isTrue);
      ctrl.dispose();
    });

    test('R7 final: deleting two favorites drops stale out-of-order musicListFavorites response', () async {
      final bridge = _ControllableStudioBridge(engineStatus: _musicReady());
      final ctrl = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl.activate();

      expect(await ctrl.saveCurrentClip(title: '曲目一'), isTrue);
      expect(await ctrl.saveCurrentClip(title: '曲目二'), isTrue);
      expect(ctrl.favorites.length, 2);
      final fav1 = ctrl.favorites[0];
      final fav2 = ctrl.favorites[1];

      final firstListGate = Completer<List<MusicFavorite>>();
      final secondListGate = Completer<List<MusicFavorite>>();
      bridge.listFavoritesGates.addAll([firstListGate, secondListGate]);

      final del1 = ctrl.deleteFavorite(fav1.id);
      await pumpEventQueue();
      final del2 = ctrl.deleteFavorite(fav2.id);
      await pumpEventQueue();

      // Second (newer) list returns empty first -> count becomes 0.
      secondListGate.complete(const []);
      expect(await del2, isTrue);
      expect(ctrl.favorites, isEmpty);

      // First (stale) list resolves late with [fav2] -> MUST be dropped!
      firstListGate.complete([fav2]);
      expect(await del1, isTrue);
      expect(ctrl.favorites, isEmpty);
      ctrl.dispose();
    });
  });

  group('P2 fixes, stationery paste, main stage & real 1.35x modal tests', () {
    test('Lyric stationery lossless round-trip across all 5 kinds', () {
      const source =
          '[verse]\n末班车开过微凉的长街\n\n'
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
      expect(compileBlocksToLyrics(blocks), source);
    });

    testWidgets('P2-2: pasting tagged multi-paragraph lyrics splits cleanly without brackets', (tester) async {
      await tester.pumpWidget(
        _appWithMedia(
          locale: const Locale('zh', 'CN'),
          width: 360,
          textScale: 1.0,
          home: Builder(
            builder: (ctx) => Scaffold(
              body: TextButton(
                key: const Key('open_st'),
                onPressed: () => showLyricStationerySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  initialTitle: '',
                  initialRawLyrics: '',
                ),
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('open_st')));
      await tester.pumpAndSettle();
      await tester.enterText(
        find.byKey(const Key('stationery_block_field_0')),
        '前句 [chorus] 后句\n\n',
      );
      await tester.pumpAndSettle();
      // Fresh sheet seeds 2 guided blocks (0=verse, 1=chorus). Splitting block 0
      // into 3 blocks (`前句`, `后句`, trailing empty) shifts original chorus to index 3.
      expect(find.byKey(const Key('stationery_block_field_1')), findsOneWidget);
      expect(find.byKey(const Key('stationery_block_field_2')), findsOneWidget);
      expect(find.byKey(const Key('stationery_block_field_3')), findsOneWidget);
      // Trailing `\n\n` creates EXACTLY 1 empty block (index 2), never 2!
      expect(find.byKey(const Key('stationery_block_field_4')), findsNothing);
      expect(find.textContaining('[chorus]'), findsNothing);
      expect(find.textContaining('副歌'), findsWidgets);

      // R3 P2-2: standalone `[bridge]` clears brackets and switches margin label.
      await tester.enterText(
        find.byKey(const Key('stationery_block_field_2')),
        '[bridge]',
      );
      await tester.pumpAndSettle();
      expect(find.textContaining('[bridge]'), findsNothing);
      expect(find.text('03 · 桥段'), findsOneWidget);
    });

    testWidgets('P1-5: Archive never mislabels unlinked vocal song as Instrumental', (tester) async {
      await tester.pumpWidget(
        _appWithMedia(
          locale: const Locale('zh', 'CN'),
          width: 360,
          textScale: 1.0,
          home: Builder(
            builder: (ctx) => Scaffold(
              body: TextButton(
                key: const Key('open_ar'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  favorites: const [
                    MusicFavorite(
                      id: 'fav_unlinked_vocal',
                      title: '黄昏即兴人声',
                      presetId: 'indie_vocal',
                      seed: 9,
                      bpm: 96,
                      caption: 'vocal ballad',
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
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('open_ar')));
      await tester.pumpAndSettle();
      expect(find.textContaining('纯器乐'), findsNothing);
      expect(find.textContaining('FM 107.4'), findsOneWidget);
    });

    testWidgets('R4 P2: deleted custom station favorite never displays FM 88.4 in Archive', (tester) async {
      final store = FmStationStore();
      await tester.pumpWidget(
        _appWithMedia(
          locale: const Locale('zh', 'CN'),
          width: 360,
          textScale: 1.0,
          home: Builder(
            builder: (ctx) => Scaffold(
              body: TextButton(
                key: const Key('open_deleted_st_ar'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  stationStore: store,
                  favorites: const [
                    MusicFavorite(
                      id: 'fav_deleted_custom',
                      title: '雨夜茶屋',
                      presetId: 'fm_deleted_999',
                      seed: 42,
                      bpm: 78,
                      caption: 'warm cello',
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
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('open_deleted_st_ar')));
      await tester.pumpAndSettle();
      expect(find.text('雨夜茶屋'), findsOneWidget);
      expect(find.textContaining('FM 88.4'), findsNothing);
      expect(find.textContaining('78 BPM'), findsOneWidget);
      expect(find.textContaining('00:28'), findsOneWidget);
    });

    testWidgets('soft-link: deleted lyricId shows zero dangling badge in Songs and Lyrics tabs', (tester) async {
      final store = FmStationStore();
      final liveDraft = store.saveLyricDraft(
        title: '活着的词',
        rawLyrics: '[verse]\n微光',
        nowMs: 1,
      )!;
      final deletedDraft = store.saveLyricDraft(
        title: '已删除的词',
        rawLyrics: '[verse]\n消散',
        nowMs: 2,
      )!;
      store.deleteLyricDraft(deletedDraft.id);

      await tester.pumpWidget(
        _appWithMedia(
          locale: const Locale('zh', 'CN'),
          width: 360,
          textScale: 1.0,
          home: Builder(
            builder: (ctx) => Scaffold(
              body: TextButton(
                key: const Key('open_softlink_ar'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: MorandiPalette.slateMist,
                  stationStore: store,
                  favorites: [
                    MusicFavorite(
                      id: 'fav_deleted_lyric',
                      title: '孤儿弱引用曲',
                      presetId: 'indie_vocal',
                      seed: 1,
                      bpm: 96,
                      caption: 'indie',
                      durationMs: 28000,
                      sizeBytes: 1024,
                      createdAtMs: 2,
                      lyricId: deletedDraft.id,
                    ),
                    MusicFavorite(
                      id: 'fav_live_lyric',
                      title: '现存关联曲',
                      presetId: 'lofi_piano',
                      seed: 2,
                      bpm: 84,
                      caption: 'lofi',
                      durationMs: 30000,
                      sizeBytes: 1024,
                      createdAtMs: 1,
                      lyricId: liveDraft.id,
                    ),
                  ],
                  lyrics: store.allLyrics,
                  playingFavoriteId: null,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: (_) async => true,
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                ),
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('open_softlink_ar')));
      await tester.pumpAndSettle();

      // Songs tab: deleted lyric favorite shows NO dangling lyric title badge,
      // retains real title + station/FM/duration. Live lyric favorite shows badge.
      expect(find.text('孤儿弱引用曲'), findsOneWidget);
      expect(find.textContaining('已删除的词'), findsNothing);
      expect(find.textContaining('FM 107.4'), findsOneWidget);
      expect(find.textContaining('00:28'), findsOneWidget);
      expect(find.textContaining('活着的词'), findsOneWidget);

      // Lyrics tab: only live draft appears with exact count "1 首曲 ›".
      await tester.tap(find.byKey(const Key('radio_tab_lyrics')));
      await tester.pumpAndSettle();
      expect(find.text('已删除的词'), findsNothing);
      expect(find.text('活着的词'), findsOneWidget);
      expect(find.byKey(Key('radio_lyric_count_${liveDraft.id}')), findsOneWidget);
      expect(find.byKey(Key('radio_lyric_count_${deletedDraft.id}')), findsNothing);
    });

    testWidgets('R7 P2: open Archive drawer live-updates rows, counts, and clears deleted lyric filter', (tester) async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReady());
      final ctrl = MusicRadioController(
        bridge: fake,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl.activate();

      final draftA = (await ctrl.saveLyricDraft(
        title: '后台将删的词',
        rawLyrics: '[verse]\n微光渐散',
      ))!;
      await ctrl.applyTune(
        ctrl.tune.copyWith(customLyrics: draftA.rawLyrics, activeLyricId: draftA.id),
      );
      expect(await ctrl.saveCurrentClip(title: '关联曲A'), isTrue);
      await ctrl.applyTune(
        ctrl.tune.copyWith(customLyrics: '', clearActiveLyricId: true),
      );
      expect(await ctrl.saveCurrentClip(title: '独立曲B'), isTrue);

      await tester.pumpWidget(
        _appWithMedia(
          locale: const Locale('zh', 'CN'),
          width: 360,
          textScale: 1.0,
          home: Builder(
            builder: (ctx) => Scaffold(
              body: TextButton(
                key: const Key('open_live_ar'),
                onPressed: () => showRadioStationLibrarySheet(
                  context: ctx,
                  palette: ctrl.palette,
                  listenable: ctrl,
                  favorites: ctrl.favorites,
                  lyrics: ctrl.lyricsNotebook,
                  stations: ctrl.stations,
                  stationStore: ctrl.studio,
                  playingFavoriteId: ctrl.playingFavoriteId,
                  playbackState: ctrl.state,
                  liveFavorites: () => ctrl.favorites,
                  liveLyrics: () => ctrl.lyricsNotebook,
                  liveStations: () => ctrl.stations,
                  livePlayingFavoriteId: () => ctrl.playingFavoriteId,
                  livePlaybackState: () => ctrl.state,
                  initialTab: 1,
                  onPlayFavorite: (_) {},
                  onDeleteFavorite: ctrl.deleteFavorite,
                  onSelectLyric: (_) {},
                  onSwitchToInstrumental: () {},
                  onDeleteLyric: ctrl.deleteLyricDraft,
                ),
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('open_live_ar')));
      await tester.pumpAndSettle();

      // Verify initial live lyric count badge on Lyrics tab and filter Songs by draftA.
      expect(find.text('后台将删的词'), findsOneWidget);
      expect(find.textContaining('1 首曲'), findsOneWidget);
      await tester.tap(find.byKey(Key('radio_lyric_count_${draftA.id}')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('radio_songs_filter_label')), findsOneWidget);
      expect(find.text('关联曲A'), findsOneWidget);
      expect(find.text('独立曲B'), findsNothing);

      // Delete draftA in the background while drawer stays open!
      await tester.runAsync(() async {
        expect(await ctrl.deleteLyricDraft(draftA.id), isTrue);
      });
      await tester.pumpAndSettle();

      // Filter clears automatically -> both songs are visible, no dangling badge.
      expect(find.byKey(const Key('radio_songs_filter_label')), findsNothing);
      expect(find.text('关联曲A'), findsOneWidget);
      expect(find.text('独立曲B'), findsOneWidget);
      expect(find.textContaining('后台将删的词'), findsNothing);

      // Switch back to Lyrics tab: draftA and its "1 首曲" badge are gone live.
      await tester.tap(find.byKey(const Key('radio_tab_lyrics')));
      await tester.pumpAndSettle();
      expect(find.text('后台将删的词'), findsNothing);
      expect(find.byKey(Key('radio_lyric_count_${draftA.id}')), findsNothing);
      expect(find.textContaining('1 首曲'), findsNothing);
      ctrl.dispose();
    });

    testWidgets('P2-4: idle canvas hides hardcoded 00:28 total and workspace header opens Band Directory', (tester) async {
      var bandOpened = 0;
      var libraryOpened = 0;
      final ctrl = MusicRadioController(
        bridge: FakeVoicePlatformBridge(engineStatus: _musicReady()),
      );
      final ws = InfinityFmWorkspace(
        controller: ctrl,
        onOpenTune: () {},
        onOpenLibrary: () => libraryOpened++,
        onOpenBandDirectory: () => bandOpened++,
        onSaveFavorite: () {},
      );
      await tester.pumpWidget(
        _appWithMedia(
          locale: const Locale('zh', 'CN'),
          width: 360,
          textScale: 1.0,
          home: Builder(
            builder: (ctx) {
              ws.headerConfig(ctx).onSelect?.call();
              return Scaffold(
                body: InfinityFmCanvas(
                  palette: MorandiPalette.slateMist,
                  viewState: ws.viewState,
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              );
            },
          ),
        ),
      );
      expect(bandOpened, 1);
      expect(libraryOpened, 0);
      expect(find.text('00:00'), findsOneWidget);
      expect(find.textContaining('00:28'), findsNothing);
      ctrl.dispose();
    });

    for (final locale in [
      const Locale('zh', 'CN'),
      const Locale('en', 'US'),
      const Locale('es', 'ES'),
      const Locale('th', 'TH'),
    ]) {
      testWidgets(
        'P2-3: real 320dp & 360dp @ 1.35x modal sheets zero overflow (${locale.languageCode})',
        (tester) async {
          for (final width in [320.0, 360.0]) {
            tester.view.physicalSize = Size(width * 2, 720 * 2);
            tester.view.devicePixelRatio = 2.0;
            addTearDown(tester.view.reset);

            await tester.pumpWidget(
              _appWithMedia(
                locale: locale,
                width: width,
                textScale: 1.35,
                home: Builder(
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
                                MusicRenderMode.extreme: MusicQualityProbeRecord(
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
            );

            for (final btn in [
              const Key('o_composer'),
              const Key('o_editor'),
              const Key('o_stationery'),
              const Key('o_archive'),
            ]) {
              await tester.tap(find.byKey(btn));
              await tester.pumpAndSettle();
              final err = tester.takeException();
              expect(
                err,
                isNull,
                reason: '${locale.languageCode} $btn @ ${width}dp: $err',
              );
              Navigator.of(tester.element(find.byType(Scaffold).last)).pop();
              await tester.pumpAndSettle();
            }
          }
        },
      );
    }
  });
}
