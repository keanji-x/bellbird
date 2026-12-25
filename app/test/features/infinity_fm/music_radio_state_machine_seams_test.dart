import 'dart:async';
import 'dart:convert';

import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../fake_voice_platform_bridge.dart';

MusicCachedTrack _cached(String id, {String presetId = 'lofi_piano', int seed = 1, bool isVocal = false, String? lyricId, int earlySkipCount = 0}) =>
    MusicCachedTrack(id: id, title: id, presetId: presetId, seed: seed, caption: 'warm', durationMs: 29440, sizeBytes: 5800000, createdAtMs: 100, isVocal: isVocal, lyricId: lyricId, stats: MusicTrackStats(earlySkipCount: earlySkipCount));

MusicFavorite _fav(String id, {String presetId = 'lofi_piano', int seed = 1, bool? isVocal, String? lyricId}) =>
    MusicFavorite(id: id, title: id, presetId: presetId, seed: seed, caption: 'warm', durationMs: 29440, sizeBytes: 5800000, createdAtMs: 100, isVocal: isVocal, lyricId: lyricId);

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
    expect([ctrl.tune.presetId, ctrl.tune.effectiveBpm, ctrl.playbackMode, ctrl.pinnedLyricId, ctrl.activeTrackLyricDraft?.id], ['city_pop', 124, MusicPlaybackMode.radio, isNull, draft.id]);
    expect((jsonDecode(bridge.musicStartCalls.last.requestJson) as Map)['bpm'], 124);

    final firstSeg = bridge.musicStartCalls.last.segmentId;
    final starts = bridge.musicStartCalls.length;
    bridge.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: firstSeg, thermalLevel: 'critical', eventSeq: 2));
    await pumpEventQueue();
    await ctrl.singLyricImmediately(draft.id, tune: ctrl.tune.copyWith(presetId: 'morning_folk', bpm: 108));
    expect([ctrl.tune.presetId, ctrl.tune.effectiveBpm, ctrl.pendingStartAfterCooldown, ctrl.pinnedLyricId, ctrl.playbackMode], ['morning_folk', 108, false, isNull, MusicPlaybackMode.radio]);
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
    final ctrl = MusicRadioController(
      bridge: bridge,
      initialSeed: 10,
      scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
    );
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    final draft = (await ctrl.saveLyricDraft(title: 'Rain', rawLyrics: '[verse]\nFrozen rain line'))!;
    await ctrl.setLyricInRadioPool(draft.id, true);

    // Pooled vocal is compiled strictly in background disk queue, then plays with frozen lyricsSnapshot.
    await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
    await pumpEventQueue();
    final vocalJob = bridge.musicRenderToCacheCalls.last;
    expect(vocalJob.lyricId, draft.id);
    bridge.musicSessionHistory = MusicSessionHistory(tracks: [
      _cached('inst_1', presetId: 'lofi_piano', seed: 1),
      _cached(vocalJob.segmentId, presetId: 'lofi_piano', seed: vocalJob.seed, isVocal: true, lyricId: draft.id),
    ]);
    await ctrl.loadSessionHistory();
    await ctrl.playCachedTrack(vocalJob.segmentId, resumeRadioAfter: true);
    await pumpEventQueue();
    expect(ctrl.activeTrackLyrics, contains('Frozen rain line'));
    await ctrl.saveLyricDraft(id: draft.id, title: 'Rain', rawLyrics: '[verse]\nEdited later');
    expect(ctrl.activeTrackLyrics, contains('Frozen rain line'));

    await ctrl.switchToInstrumentalRadio(startImmediately: false);
    expect(ctrl.explicitInstrumentalMode, isTrue);
    expect(ctrl.activeTrackLyrics, isNull);
    ctrl.enqueueLyricNext(draft.id);
    await ctrl.switchToInstrumentalRadio(startImmediately: false);
    expect(ctrl.queuedNextLyricId, isNull);
    await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
    await pumpEventQueue();
    expect(bridge.musicRenderToCacheCalls.last.lyricId, isNull);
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

  test('R2 regressions: P1/P2 cooldown clean tune & return, stale EOF edits, idle lyrics, and take B cache refresh', () async {
    // P1 + P2#1: locked private draft never leaks into cooldown radio switch, and switch returns true.
    final b1 = FakeVoicePlatformBridge(voices: const [])
      ..musicFavorites = [_fav('fav_city', presetId: 'city_pop', seed: 2)];
    final c1 = MusicRadioController(bridge: b1);
    addTearDown(c1.dispose);
    await c1.activate();
    final priv = (await c1.saveLyricDraft(title: 'Priv', rawLyrics: '[verse]\nPrivate line'))!;
    await c1.lockLyric(priv.id, startImmediately: false);
    c1.enqueueLyricNext(priv.id);
    b1.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, thermalLevel: 'critical', eventSeq: 2));
    await pumpEventQueue();
    final startsBefore = b1.musicStartCalls.length;
    expect(await c1.switchToCachedStationForCooldown(), isTrue);
    expect([c1.tune.presetId, c1.tune.customLyrics, c1.tune.activeLyricId, c1.playbackMode, c1.queuedNextLyricId], ['city_pop', '', isNull, MusicPlaybackMode.radio, isNull]);
    expect(b1.musicStartCalls.length, startsBefore);

    // P2#2 + P2#4 + P2#6: station/lyric edits clear lockedTrackCompleted; idle switch clears activeTrackLyrics;
    // EOF refreshes history so returning A -> B replays B with 0 NPU.
    final b2 = FakeVoicePlatformBridge(voices: const []);
    final c2 = MusicRadioController(bridge: b2);
    addTearDown(c2.dispose);
    await c2.activate();
    final lyr = (await c2.saveLyricDraft(title: 'Song', rawLyrics: '[verse]\nFirst draft'))!;
    await c2.lockLyric(lyr.id);
    final segA = b2.musicStartCalls.last.segmentId;
    b2.musicSessionHistory = MusicSessionHistory(tracks: [_cached(segA, seed: c2.currentSeed, isVocal: true, lyricId: lyr.id)]);
    await c2.loadSessionHistory();
    await c2.skipNext();
    final segB = b2.musicStartCalls.last.segmentId;
    b2.musicSessionHistory = MusicSessionHistory(tracks: [
      ...b2.musicSessionHistory.tracks,
      _cached(segB, seed: c2.currentSeed, isVocal: true, lyricId: lyr.id),
    ]);
    b2.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: segB, durationMs: 20000, eventSeq: 2));
    await pumpEventQueue();
    b2.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: segB, eventSeq: 3));
    await pumpEventQueue();
    expect(c2.lockedTrackCompleted, isTrue);
    expect(c2.activeTrackLyrics, contains('First draft'));
    final startsBeforeAB = b2.musicStartCalls.length;
    await c2.skipPrevious();
    expect(c2.activeTake?.takeId, segA);
    await c2.skipNext();
    expect([c2.activeTake?.takeId, b2.musicStartCalls.length], [segB, startsBeforeAB]);

    b2.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: segB, durationMs: 20000, eventSeq: 4));
    await pumpEventQueue();
    b2.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: segB, eventSeq: 5));
    await pumpEventQueue();
    expect(c2.lockedTrackCompleted, isTrue);
    await c2.saveStationEdit(id: 'lofi_piano', bpm: 99);
    expect(c2.lockedTrackCompleted, isFalse);

    b2.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: segB, durationMs: 20000, eventSeq: 6));
    await pumpEventQueue();
    b2.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: segB, eventSeq: 7));
    await pumpEventQueue();
    expect(c2.lockedTrackCompleted, isTrue);
    await c2.saveLyricDraft(id: lyr.id, title: 'Song', rawLyrics: '[verse]\nRevised draft');
    expect(c2.lockedTrackCompleted, isFalse);

    await c2.unlockLyricToRadio(startImmediately: false);
    expect(c2.activeTrackLyrics, isNull);

    // P2#5: returnToPreviousStation does not erase a newer concurrent switch's previousStationId.
    await c2.selectStation('rainy_jazz', startImmediately: false);
    expect(c2.previousStationId, 'lofi_piano');
    final retFut = c2.returnToPreviousStation();
    await c2.selectStation('city_pop', startImmediately: false);
    await retFut;
    expect(c2.previousStationId, 'rainy_jazz');
  });

  test('R3 regressions: stop during cache refresh, critical deferral clears idle lyrics, same-station keeps instrumental', () async {
    final gate = Completer<MusicSessionHistory>();
    final b = _HistGateBridge();
    final c = MusicRadioController(bridge: b);
    addTearDown(c.dispose);
    await c.activate();
    final a = (await c.saveLyricDraft(title: 'A', rawLyrics: '[verse]\nSong A'))!;
    final d = (await c.saveLyricDraft(title: 'B', rawLyrics: '[verse]\nSong B'))!;
    await c.lockLyric(a.id);
    final startsBefore = b.musicStartCalls.length;
    b.historyGate = gate;
    final skipFut = c.skipNext();
    await c.stop();
    gate.complete(const MusicSessionHistory(tracks: []));
    await skipFut;
    expect(b.musicStartCalls.length, startsBefore);

    await c.lockLyric(a.id);
    final segA = b.musicStartCalls.last.segmentId;
    b.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: segA, durationMs: 20000, eventSeq: 2));
    await pumpEventQueue();
    b.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: segA, thermalLevel: 'critical', eventSeq: 3));
    await pumpEventQueue();
    await c.singLyricImmediately(d.id, tune: c.tune.copyWith(bpm: 112));
    expect([c.activeTake, c.activeTrackLyrics], [isNull, isNull]);

    final st = (await c.saveCustomStation(frequencyMhz: 99.1, name: 'Def', caption: 'folk', bpm: 90, paletteIndex: 0, defaultLyrics: '[verse]\nDefault hum', select: true))!;
    await c.switchToInstrumentalRadio(startImmediately: false);
    await c.selectStation(st.id, startImmediately: false);
    expect([c.explicitInstrumentalMode, c.tune.effectiveLyrics], [true, '']);
  });
}

class _HistGateBridge extends FakeVoicePlatformBridge {
  _HistGateBridge() : super(voices: const []);
  Completer<MusicSessionHistory>? historyGate;
  @override
  Future<MusicSessionHistory> musicGetSessionHistory() {
    final g = historyGate;
    historyGate = null;
    return g?.future ?? super.musicGetSessionHistory();
  }
}
