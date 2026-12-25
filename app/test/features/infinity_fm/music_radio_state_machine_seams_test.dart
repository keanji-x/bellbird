import 'dart:async';
import 'dart:convert';

import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../fake_voice_platform_bridge.dart';

MusicCachedTrack _cached(
  String id, {
  String presetId = 'lofi_piano',
  int seed = 1,
  bool isVocal = false,
  String? lyricId,
  int earlySkipCount = 0,
}) => MusicCachedTrack(
  id: id,
  title: id,
  presetId: presetId,
  seed: seed,
  caption: 'warm',
  durationMs: 29440,
  sizeBytes: 5800000,
  createdAtMs: 100,
  isVocal: isVocal,
  lyricId: lyricId,
  stats: MusicTrackStats(earlySkipCount: earlySkipCount),
);

MusicFavorite _fav(
  String id, {
  String presetId = 'lofi_piano',
  int seed = 1,
  bool? isVocal,
  String? lyricId,
}) => MusicFavorite(
  id: id,
  title: id,
  presetId: presetId,
  seed: seed,
  caption: 'warm',
  durationMs: 29440,
  sizeBytes: 5800000,
  createdAtMs: 100,
  isVocal: isVocal,
  lyricId: lyricId,
);

void main() {
  test('F06: operationGeneration and singLyricImmediately(tune:) apply atomically and honor critical thermal', () async {
    final bridge = FakeVoicePlatformBridge(voices: const []);
    final ctrl = MusicRadioController(bridge: bridge);
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    final draft = (await ctrl.saveLyricDraft(title: 'Sky', rawLyrics: '[verse]\nBlue sky above us'))!;
    final beforeGen = ctrl.operationGeneration;
    final customTune = ctrl.tune.copyWith(presetId: 'city_pop', bpm: 124);
    await ctrl.singLyricImmediately(draft.id, tune: customTune);
    expect(ctrl.operationGeneration, greaterThan(beforeGen));
    expect([ctrl.tune.presetId, ctrl.tune.effectiveBpm, ctrl.pinnedLyricId], ['city_pop', 124, draft.id]);
    expect((jsonDecode(bridge.musicStartCalls.last.requestJson) as Map)['bpm'], 124);

    final firstSeg = bridge.musicStartCalls.last.segmentId;
    final starts = bridge.musicStartCalls.length;
    bridge.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: firstSeg, thermalLevel: 'critical', eventSeq: 2));
    await pumpEventQueue();
    await ctrl.singLyricImmediately(draft.id, tune: ctrl.tune.copyWith(presetId: 'morning_folk', bpm: 108));
    expect([ctrl.tune.presetId, ctrl.tune.effectiveBpm, ctrl.pendingStartAfterCooldown], ['morning_folk', 108, true]);
    expect(bridge.musicStartCalls.length, starts);
  });

  test('F08: playable take traversal skips unplayable takes and selectTake plays single-shot', () async {
    final reg = MusicTakeRegistry();
    reg.recordTake(takeId: 't1', stationId: 'lofi_piano', stationRevision: 1, seed: 1, lyricId: 'l1', lyricRevision: 1, title: 'T1', bpm: 84, caption: 'c', durationMs: 1000, cachedTrackId: 'c1', createdAtMs: 1);
    reg.recordTake(takeId: 't2', stationId: 'lofi_piano', stationRevision: 1, seed: 2, lyricId: 'l1', lyricRevision: 1, title: 'T2', bpm: 84, caption: 'c', durationMs: 1000, createdAtMs: 2);
    reg.recordTake(takeId: 't3', stationId: 'lofi_piano', stationRevision: 1, seed: 3, lyricId: 'l1', lyricRevision: 1, title: 'T3', bpm: 84, caption: 'c', durationMs: 1000, favoriteId: 'f3', createdAtMs: 3);
    expect([reg.takeById('t1')!.isPlayable, reg.takeById('t2')!.isPlayable, reg.takeById('t3')!.isPlayable], [true, false, true]);
    expect(reg.nextTake('t1')?.takeId, 't3');
    expect(reg.previousTake('t3')?.takeId, 't1');
    reg.hydrateFromCatalog(const [], const []);
    expect(reg.takeById('t1')?.isPlayable, isFalse);

    final bridge = FakeVoicePlatformBridge(voices: const [])
      ..musicFavorites = [_fav('f3', seed: 3, isVocal: true, lyricId: 'l1')]
      ..musicSessionHistory = MusicSessionHistory(tracks: [_cached('c1', seed: 1, isVocal: true, lyricId: 'l1')])
      ..musicPlayFavoriteResult = (ok: false, code: 'FILE_MISSING');
    final ctrl = MusicRadioController(bridge: bridge);
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    expect(await ctrl.selectTake('f3'), isFalse);
    expect(bridge.musicPlayedCachedTracks, isEmpty);
  });

  test('F03: readiness respects early-skip ban and radio-pool permissions', () async {
    final bridge = FakeVoicePlatformBridge(voices: const [])
      ..musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cached('skip_banned', presetId: 'lofi_piano', earlySkipCount: EndlessRadioScheduler.earlySkipBanThreshold),
          _cached('inst_ok', presetId: 'city_pop', seed: 2),
        ],
      )
      ..musicFavorites = [_fav('vocal_priv', presetId: 'rainy_jazz', seed: 3, isVocal: true, lyricId: 'lyr_p')];
    final ctrl = MusicRadioController(bridge: bridge);
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    final draft = (await ctrl.saveLyricDraft(title: 'Pool', rawLyrics: '[verse]\nIn the pool'))!;
    bridge.musicFavorites = [...bridge.musicFavorites, _fav('vocal_pool', presetId: 'morning_folk', seed: 4, isVocal: true, lyricId: draft.id)];
    await ctrl.loadFavorites();
    expect(ctrl.stationReadiness('lofi_piano'), StationReadiness.cold);
    expect(ctrl.stationReadiness('rainy_jazz'), StationReadiness.cold);
    expect(ctrl.stationReadiness('morning_folk'), StationReadiness.cold);
    expect(ctrl.stationReadiness('city_pop'), StationReadiness.ready);
    await ctrl.setLyricInRadioPool(draft.id, true);
    expect(ctrl.stationReadiness('morning_folk'), StationReadiness.ready);
  });

  test('F04: previousStationId clears on playing, same-station edit/lock/reroll, stop, remote stop, and return', () async {
    final bridge = FakeVoicePlatformBridge(voices: const []);
    final ctrl = MusicRadioController(bridge: bridge);
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    final draft = (await ctrl.saveLyricDraft(title: 'L', rawLyrics: '[verse]\nLine one'))!;

    await ctrl.selectStation('city_pop');
    expect(ctrl.previousStationId, 'lofi_piano');
    await ctrl.returnToPreviousStation();
    expect([ctrl.tune.presetId, ctrl.previousStationId], ['lofi_piano', isNull]);

    await ctrl.selectStation('city_pop');
    bridge.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: 's1', eventSeq: 2));
    await pumpEventQueue();
    expect(ctrl.previousStationId, isNull);

    await ctrl.selectStation('rainy_jazz');
    await ctrl.saveStationEdit(id: 'rainy_jazz', bpm: 98);
    expect(ctrl.previousStationId, isNull);

    await ctrl.selectStation('morning_folk');
    await ctrl.lockLyric(draft.id, startImmediately: false);
    expect(ctrl.previousStationId, isNull);

    await ctrl.selectStation('city_pop');
    await ctrl.rerollLockedLyric();
    expect(ctrl.previousStationId, isNull);

    await ctrl.selectStation('lofi_piano');
    await ctrl.stop();
    expect(ctrl.previousStationId, isNull);

    await ctrl.selectStation('city_pop');
    bridge.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, remoteAction: 'stop', remoteActionSeq: 1, eventSeq: 3));
    await pumpEventQueue();
    expect(ctrl.previousStationId, isNull);
  });

  test('F07 + F09: explicit instrumental suppresses pool vocals and activeTrackLyrics freezes snapshot', () async {
    final bridge = FakeVoicePlatformBridge(voices: const [])
      ..musicSessionHistory = MusicSessionHistory(tracks: [_cached('inst_1', presetId: 'lofi_piano', seed: 1)]);
    final ctrl = MusicRadioController(bridge: bridge, initialSeed: 10);
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    final draft = (await ctrl.saveLyricDraft(title: 'Rain', rawLyrics: '[verse]\nFrozen rain line'))!;
    await ctrl.setLyricInRadioPool(draft.id, true);

    await ctrl.applyTune(ctrl.tune, startImmediately: true);
    expect(ctrl.activeTrackLyrics, contains('Frozen rain line'));
    await ctrl.saveLyricDraft(id: draft.id, title: 'Rain', rawLyrics: '[verse]\nEdited later');
    expect(ctrl.activeTrackLyrics, contains('Frozen rain line'));

    await ctrl.switchToInstrumentalRadio(startImmediately: false);
    expect(ctrl.explicitInstrumentalMode, isTrue);
    await ctrl.applyTune(ctrl.tune, startImmediately: true);
    expect(ctrl.activeTrackLyrics, isNull);
    await ctrl.selectStation('city_pop', startImmediately: false);
    expect(ctrl.explicitInstrumentalMode, isFalse);
    await ctrl.switchToInstrumentalRadio(startImmediately: false);
    await ctrl.lockLyric(draft.id, startImmediately: false);
    expect(ctrl.explicitInstrumentalMode, isFalse);
  });

  test('F10: lockedTrackCompleted sets on natural EOF and replays playable take with 0 NPU', () async {
    final bridge = FakeVoicePlatformBridge(voices: const []);
    final ctrl = MusicRadioController(bridge: bridge);
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    final draft = (await ctrl.saveLyricDraft(title: 'End', rawLyrics: '[verse]\nFinal cadence'))!;
    await ctrl.lockLyric(draft.id);
    final seg1 = bridge.musicStartCalls.last.segmentId;
    bridge.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: seg1, durationMs: 20000, eventSeq: 2));
    await pumpEventQueue();
    bridge.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: seg1, renderComplete: true, eventSeq: 3));
    await pumpEventQueue();
    expect(ctrl.lockedTrackCompleted, isTrue);

    bridge.musicSessionHistory = MusicSessionHistory(tracks: [_cached(seg1, seed: ctrl.currentSeed, isVocal: true, lyricId: draft.id)]);
    final startsBefore = bridge.musicStartCalls.length;
    await ctrl.togglePlayPause();
    expect(ctrl.lockedTrackCompleted, isFalse);
    expect(bridge.musicStartCalls.length, startsBefore);
    expect(bridge.musicPlayedCachedTracks.last.id, seg1);
  });

  test('F13 + F14 + F16: single-shot cooldown fallback respects previousStationId, pool, and fails fast with 0 NPU', () async {
    final bridge = FakeVoicePlatformBridge(voices: const [])
      ..musicFavorites = [
        _fav('fav_city', presetId: 'city_pop', seed: 2),
        _fav('fav_jazz_vocal', presetId: 'rainy_jazz', seed: 3, isVocal: true, lyricId: 'lyr_priv'),
      ]
      ..musicSessionHistory = MusicSessionHistory(tracks: [_cached('c_folk', presetId: 'morning_folk', seed: 4)]);
    final ctrl = MusicRadioController(bridge: bridge);
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    await ctrl.selectStation('morning_folk', startImmediately: false);
    await ctrl.selectStation('lofi_piano', startImmediately: false);
    bridge.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, thermalLevel: 'critical', eventSeq: 2));
    await pumpEventQueue();
    expect(ctrl.pausedWaitingCooldown, isTrue);
    expect(ctrl.thermalCooldownFallbackStationIds, ['morning_folk', 'city_pop']);

    final starts = bridge.musicStartCalls.length;
    bridge.musicPlayCachedCompleter = Completer<({bool ok, String code})>()..complete((ok: false, code: 'FILE_MISSING'));
    expect(await ctrl.switchToCachedStationForCooldown(), isFalse);
    expect(ctrl.tune.presetId, 'morning_folk');
    expect(bridge.musicStartCalls.length, starts);
    expect(bridge.musicPlayedFavoriteIds, isEmpty);
  });
}
