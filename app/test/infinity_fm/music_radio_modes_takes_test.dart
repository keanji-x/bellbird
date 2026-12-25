import 'dart:async';
import 'dart:convert';

import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';

import '../fake_voice_platform_bridge.dart';

class _RecordingBridge extends FakeVoicePlatformBridge {
  final renderToCacheCalls = <({String jobId, String segmentId, String presetId, int sessionEpoch, String requestJson})>[];
  final cancelCalls = <({String? jobId, int minSessionEpoch})>[];
  final saveTargets = <({String? expectedSegmentId, bool fullSegment})>[];
  Completer<MusicCapabilities?>? capabilitiesGate;
  bool nextSaveOk = true;
  String nextSaveCode = 'OK';
  int failSavesRemaining = 0;
  bool renderToCacheOk = true;

  @override
  Future<MusicCapabilities?> musicGetCapabilities() async =>
      capabilitiesGate != null ? capabilitiesGate!.future : musicCapabilities;

  @override
  Future<({bool ok, String code, String jobId, String segmentId, int sessionEpoch})> musicRenderToCache({
    required String requestJson, required String segmentId, required String presetId,
    required int seed, String? lyricId, int? lyricRevision, String? jobId, int sessionEpoch = 0,
  }) async {
    final resolvedJobId = jobId ?? 'job_1';
    renderToCacheCalls.add((jobId: resolvedJobId, segmentId: segmentId, presetId: presetId, sessionEpoch: sessionEpoch, requestJson: requestJson));
    return renderToCacheOk
        ? (ok: true, code: 'OK', jobId: resolvedJobId, segmentId: segmentId, sessionEpoch: sessionEpoch)
        : (ok: false, code: 'BUSY', jobId: '', segmentId: '', sessionEpoch: sessionEpoch);
  }

  @override
  Future<({bool ok, String code, bool cancelled})> musicCancelBackgroundJob({String? jobId, int minSessionEpoch = 0}) async {
    cancelCalls.add((jobId: jobId, minSessionEpoch: minSessionEpoch));
    return (ok: true, code: 'OK', cancelled: true);
  }

  @override
  Future<({bool ok, String code, MusicFavorite? favorite})> musicSaveFavoriteWav({
    required String title, required String presetId, required int seed, int? bpm,
    required String caption, int seconds = 30, String? lyricId, int? lyricRevision, bool fullSegment = false, String? expectedSegmentId,
  }) async {
    saveTargets.add((expectedSegmentId: expectedSegmentId, fullSegment: fullSegment));
    if (musicSaveFavoriteGate != null) { final g = musicSaveFavoriteGate!; musicSaveFavoriteGate = null; await g.future; }
    if (failSavesRemaining > 0) { failSavesRemaining--; return (ok: false, code: 'NOT_READY', favorite: null); }
    if (!nextSaveOk) return (ok: false, code: nextSaveCode, favorite: null);
    final fav = MusicFavorite(id: 'fav_${saveTargets.length}', title: title, presetId: presetId, seed: seed, bpm: bpm, caption: caption, durationMs: 39040, sizeBytes: 1024, createdAtMs: 10, lyricId: lyricId);
    musicFavorites = [fav, ...musicFavorites];
    return (ok: true, code: 'OK', favorite: fav);
  }
}

void main() {
  test('MusicTakeRegistry keeps monotonic takeIndex across eviction and separates lyricRevision', () {
    final reg = MusicTakeRegistry(maxTakes: 2);
    final t1 = reg.recordTake(takeId: 's1', stationId: 'lofi_piano', stationRevision: 1, seed: 1, lyricId: 'lyr_a', lyricRevision: 1, title: 'A', bpm: 84, caption: 'c', durationMs: 1000, createdAtMs: 1);
    final t2 = reg.recordTake(takeId: 's2', stationId: 'lofi_piano', stationRevision: 1, seed: 2, lyricId: 'lyr_a', lyricRevision: 1, title: 'A', bpm: 84, caption: 'c', durationMs: 1000, createdAtMs: 2);
    final r2 = reg.recordTake(takeId: 's3', stationId: 'lofi_piano', stationRevision: 1, seed: 3, lyricId: 'lyr_a', lyricRevision: 2, title: 'A', bpm: 84, caption: 'c', durationMs: 1000, createdAtMs: 3);
    final t3 = reg.recordTake(takeId: 's4', stationId: 'lofi_piano', stationRevision: 1, seed: 4, lyricId: 'lyr_a', lyricRevision: 1, title: 'A', bpm: 84, caption: 'c', durationMs: 1000, createdAtMs: 4);
    expect([t1.takeIndex, t2.takeIndex, r2.takeIndex, t3.takeIndex], [1, 2, 1, 3]);
    expect(reg.takeById('s1'), isNull);
    expect(reg.previousTake('s4'), isNull);
    reg.setFavoriteStatus('s4', TakeFavoriteStatus.saved, favoriteId: 'fav_x');
    expect(reg.takeByFavoriteId('fav_x')?.takeId, 's4');
    expect(reg.favoriteStatusFor('s4'), TakeFavoriteStatus.saved);
    reg.markFavoriteDeleted('fav_x');
    expect(reg.favoriteStatusFor('s4'), TakeFavoriteStatus.notFavorited);
    final reg2 = MusicTakeRegistry(maxTakes: 4);
    final a = reg2.recordTake(takeId: 'a1', stationId: 'lofi_piano', stationRevision: 1, seed: 1, lyricId: 'lyr_a', lyricRevision: 2, title: 'A', bpm: 84, caption: 'c', durationMs: 1000, cachedTrackId: 'a1', createdAtMs: 1);
    final b = reg2.recordTake(takeId: 'a2', stationId: 'lofi_piano', stationRevision: 1, seed: 2, lyricId: 'lyr_a', lyricRevision: 2, title: 'A', bpm: 84, caption: 'c', durationMs: 1000, cachedTrackId: 'a2', createdAtMs: 2);
    expect(reg2.previousTake(b.takeId)?.takeId, a.takeId);
    expect(reg2.nextTake(a.takeId)?.takeId, b.takeId);
  });

  test('MusicStationReadinessIndex computes O(1) readiness and fences stale production epochs', () {
    final idx = MusicStationReadinessIndex()..beginColdIntro(stationId: 'city_pop', jobId: 'j1', segmentId: 'i1');
    idx.recompute(
      stations: FmStation.defaultStations,
      favorites: [const MusicFavorite(id: 'f1', title: 'T', presetId: 'lofi_piano', seed: 1, caption: 'c', durationMs: 1000, sizeBytes: 1, createdAtMs: 1)],
      recentTracks: const [],
    );
    expect([idx.readinessFor('lofi_piano'), idx.readinessFor('city_pop'), idx.readinessFor('rainy_jazz')], [StationReadiness.ready, StationReadiness.loading, StationReadiness.cold]);
    expect(idx.applyProductionJobEvent(const MusicPlaybackEvent(productionJobEvent: true, productionJobId: 'j1', productionJobState: 'cached', productionCacheCommitted: true, productionSessionEpoch: 1), currentSessionEpoch: 2), isFalse);
    expect(idx.coldIntroState, ColdIntroJobState.warming);
    expect(idx.applyProductionJobEvent(const MusicPlaybackEvent(productionJobEvent: true, productionJobId: 'j1', productionJobState: 'cached', productionCacheCommitted: true, productionSessionEpoch: 2), currentSessionEpoch: 2), isTrue);
    expect(idx.coldIntroState, ColdIntroJobState.cached);
  });

  test('lockedOneShot lifecycle: pause/resume/remote resume, no replay staging, reroll, pin switch, selectTake, and lyric delete', () async {
    final fake = _RecordingBridge();
    final ctrl = MusicRadioController(bridge: fake);
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    final draft = (await ctrl.saveLyricDraft(title: 'Moon', rawLyrics: '[verse]\nSoft moonlight falls\nAcross the quiet room'))!;
    expect(draft.inRadioPool, isFalse);

    await ctrl.lockLyric(draft.id);
    expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
    expect(fake.musicStageLocalNextCalls, isEmpty);
    final seg1 = fake.musicStartCalls.last.segmentId;
    expect((jsonDecode(fake.musicStartCalls.last.requestJson) as Map)['continue_rolling'], isFalse);
    expect(ctrl.activeTake?.takeIndex, 1);

    // P1-1: UI pause/resume and remote play resume keep continuousRadioActive=false & zero prebuffer.
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: seg1, positionMs: 1000, durationMs: 39040, npuReleased: true, eventSeq: 2));
    await pumpEventQueue();
    expect(fake.musicRenderToCacheCalls, isEmpty);
    await ctrl.togglePlayPause();
    await ctrl.togglePlayPause();
    expect(ctrl.continuousRadioActive, isFalse);
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: seg1, remoteAction: 'play', remoteActionSeq: 1, remoteHandled: true, npuReleased: true, eventSeq: 3));
    await pumpEventQueue();
    expect(ctrl.continuousRadioActive, isFalse);
    expect(fake.musicRenderToCacheCalls, isEmpty);

    // EOF in lockedOneShot never auto-advances.
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: seg1, eventSeq: 4));
    await pumpEventQueue();
    expect(fake.musicStartCalls.length, 1);
    expect(ctrl.stationReadiness('lofi_piano'), StationReadiness.cold);

    // Favorite seg1, then reroll (skipNext) -> takeIndex 2; selectTake(seg1) preserves takeId/index/lockedOneShot.
    expect(await ctrl.requestFavoriteTake(seg1), TakeFavoriteStatus.saved);
    await ctrl.skipNext();
    final seg2 = fake.musicStartCalls.last.segmentId;
    expect(ctrl.activeTake?.takeIndex, 2);
    expect(await ctrl.selectTake(seg1), isTrue);
    expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
    expect(ctrl.activeTake?.takeId, seg1);
    expect(ctrl.activeTake?.takeIndex, 1);

    // F08: Unplayable take (no favoriteId / cachedTrackId) fails fast without invoking native play.
    final playedBefore = fake.musicPlayedCachedTracks.length;
    expect(await ctrl.selectTake(seg2), isFalse);
    expect(fake.musicPlayedCachedTracks.length, playedBefore);

    // Station switch preserves pin; P1-2: deleting pinned lyric wipes customLyrics & resets mode.
    await ctrl.selectStation('city_pop');
    expect([ctrl.previousStationId, ctrl.pinnedLyricId, ctrl.tune.presetId], ['lofi_piano', draft.id, 'city_pop']);
    await ctrl.unlockLyricToRadio();
    expect([ctrl.playbackMode, ctrl.pinnedLyricId, ctrl.studio.lyricById(draft.id)?.inRadioPool], [MusicPlaybackMode.radio, isNull, false]);
    expect(await ctrl.setLyricInRadioPool(draft.id, true), isTrue);
    expect(ctrl.studio.lyricById(draft.id)?.inRadioPool, isTrue);

    await ctrl.lockLyric(draft.id, startImmediately: false);
    expect(await ctrl.deleteLyricDraft(draft.id), isTrue);
    expect([ctrl.pinnedLyricId, ctrl.playbackMode, ctrl.tune.activeLyricId, ctrl.tune.customLyrics], [isNull, MusicPlaybackMode.radio, isNull, '']);
  });

  test('favorites lifecycle: pendingEof -> renderComplete / clean EOF / history arrival, and Fail-Fast on reroll/error', () async {
    final fake = _RecordingBridge()..nextSaveOk = false..nextSaveCode = 'NOT_READY';
    final ctrl = MusicRadioController(bridge: fake);
    addTearDown(ctrl.dispose);
    await ctrl.activate();
    await ctrl.togglePlayPause();
    final seg1 = fake.musicStartCalls.last.segmentId;
    expect(ctrl.stationReadiness('lofi_piano'), StationReadiness.loading);
    expect(await ctrl.requestFavoriteTake(seg1), TakeFavoriteStatus.pendingEof);
    expect(fake.saveTargets.last, (expectedSegmentId: seg1, fullSegment: true));

    // P1-6: Clean natural EOF (no renderComplete flag, e.g. promoted stream) retries & saves.
    fake.nextSaveOk = true;
    fake.nextSaveCode = 'OK';
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: seg1, eventSeq: 2));
    await pumpEventQueue();
    expect(ctrl.favoriteStatusFor(seg1), TakeFavoriteStatus.saved);

    // Error before EOF marks pendingEof -> failed.
    fake.nextSaveOk = false;
    fake.nextSaveCode = 'NOT_READY';
    await ctrl.skipNext();
    final seg2 = fake.musicStartCalls.last.segmentId;
    expect(await ctrl.requestFavoriteTake(seg2), TakeFavoriteStatus.pendingEof);
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.error, segmentId: seg2, error: 'DECODE_FAIL', eventSeq: 3));
    await pumpEventQueue();
    expect(ctrl.favoriteStatusFor(seg2), TakeFavoriteStatus.failed);

    // P1-5: station switch supersedes pendingEof -> failed.
    await ctrl.applyTune(const MusicTuneConfig(presetId: 'rainy_jazz'), startImmediately: true);
    final seg3 = fake.musicStartCalls.last.segmentId;
    expect(await ctrl.requestFavoriteTake(seg3), TakeFavoriteStatus.pendingEof);
    await ctrl.selectStation('city_pop');
    expect(ctrl.favoriteStatusFor(seg3), TakeFavoriteStatus.failed);

    // P1-6: History arrival commits pendingEof for promoted stream.
    final seg4 = fake.musicStartCalls.last.segmentId;
    expect(await ctrl.requestFavoriteTake(seg4), TakeFavoriteStatus.pendingEof);
    fake.nextSaveOk = true;
    fake.nextSaveCode = 'OK';
    fake.musicSessionHistory = MusicSessionHistory(tracks: [MusicCachedTrack(id: seg4, title: 'S4', presetId: 'city_pop', seed: 4, caption: 'c', durationMs: 29440, sizeBytes: 100, createdAtMs: 4)]);
    await ctrl.loadSessionHistory();
    await pumpEventQueue();
    expect(ctrl.favoriteStatusFor(seg4), TakeFavoriteStatus.saved);
  });

  test('P1-3 applyTune epoch fence, P2-2 engineGen capabilities fence, and P2-3 superseded async mode guard', () async {
    final fake = _RecordingBridge()..capabilitiesGate = Completer<MusicCapabilities?>();
    final ctrl = MusicRadioController(bridge: fake);
    addTearDown(ctrl.dispose);
    final activateFuture = ctrl.activate(engineGeneration: 1);
    await pumpEventQueue();
    // Bump _opGen before capabilities completes -> P2-2 MUST still commit for matching engineGen=1!
    final draft = (await ctrl.saveLyricDraft(title: 'Once', rawLyrics: '[verse]\nSing this line once'))!;
    ctrl.enqueueLyricNext(draft.id);
    await ctrl.applyTune(const MusicTuneConfig(presetId: 'city_pop'));
    expect(ctrl.previousStationId, 'lofi_piano');
    expect(ctrl.queuedNextLyricId, isNull);
    expect(fake.cancelCalls, isNotEmpty);

    const customCaps = MusicCapabilities(capacity: 2048, windowFrames: 256, windowOverlapFrames: 16, windowStrideFrames: 240, recommendedSegmentMs: 29440, maxDurationMs: 60000, promptMaxTokens: 256, lyricsMaxTokens: 256, textBudgetTokens: 510, usesNpuDecoder: true, supportsIntraSongStreaming: true);
    fake.capabilitiesGate!.complete(customCaps);
    await activateFuture;
    expect(ctrl.capabilities, customCaps);

    // P2-3: Superseded playFavorite never clobbers a newer lockLyric mode/pin.
    fake.musicPlayFavoriteGate = Completer<({bool ok, String code})>();
    final favPlay = ctrl.playFavorite('fav_old');
    await ctrl.lockLyric(draft.id);
    fake.musicPlayFavoriteGate!.complete((ok: true, code: 'OK'));
    expect(await favPlay, isFalse);
    expect([ctrl.playbackMode, ctrl.pinnedLyricId], [MusicPlaybackMode.lockedOneShot, draft.id]);
  });

  test('R2 regressions: stale activeTake, localPreview lyric wipe, late NOT_READY, startFail/delete readiness, engine reset caps, canonical dedup', () async {
    // P2-3: hydrateFromCatalog deduplicates recentTracks against favorites by canonicalId.
    final reg = MusicTakeRegistry()..hydrateFromCatalog(
      [const MusicFavorite(id: 'fav_c1', title: 'Fav', presetId: 'lofi_piano', seed: 9, caption: 'c', durationMs: 1000, sizeBytes: 10, createdAtMs: 1, lyricId: 'lyr_c', canonicalId: 'canon_1')],
      [const MusicCachedTrack(id: 'seg_c1', title: 'Cache', presetId: 'lofi_piano', seed: 9, caption: 'c', durationMs: 2000, sizeBytes: 10, createdAtMs: 1, lyricId: 'lyr_c', canonicalId: 'canon_1')],
    );
    expect(reg.takesForLyric('lyr_c').length, 1);
    expect(reg.takeById('fav_c1')?.durationMs, 2000);

    final fake = _RecordingBridge()..musicCapabilities = const MusicCapabilities(capacity: 2048, windowFrames: 256, windowOverlapFrames: 16, windowStrideFrames: 240, recommendedSegmentMs: 29440, maxDurationMs: 60000, promptMaxTokens: 256, lyricsMaxTokens: 256, textBudgetTokens: 510, usesNpuDecoder: true, supportsIntraSongStreaming: true);
    final ctrl = MusicRadioController(bridge: fake);
    addTearDown(ctrl.dispose);
    await ctrl.activate(engineGeneration: 1);
    expect(ctrl.capabilities.capacity, 2048);
    // P2-2: engine change resets capabilities immediately to defaultAllNpu when native returns null.
    fake.musicCapabilities = null;
    ctrl.onEngineGenerationChanged(2);
    expect(ctrl.capabilities, MusicCapabilities.defaultAllNpu);
    await pumpEventQueue();
    expect(ctrl.capabilities, MusicCapabilities.defaultAllNpu);

    // P1-1: native segmentChanged clears stale activeTake.
    await ctrl.togglePlayPause();
    final seg1 = fake.musicStartCalls.last.segmentId;
    expect(ctrl.activeTake?.takeId, seg1);
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: 'seg_other', handoffTargetSegmentId: 'seg_other', presetId: 'lofi_piano', eventSeq: 2));
    await pumpEventQueue();
    expect(ctrl.activeTake?.takeId, isNot(seg1));

    // P1-2: leaving lockedOneShot into localPreview clears private lyrics from _tune.
    final draft = (await ctrl.saveLyricDraft(title: 'Priv', rawLyrics: '[verse]\nSecret line'))!;
    await ctrl.lockLyric(draft.id, startImmediately: false);
    await ctrl.playFavorite('fav_nonexistent');
    expect([ctrl.playbackMode, ctrl.pinnedLyricId, ctrl.tune.activeLyricId, ctrl.tune.customLyrics], [MusicPlaybackMode.localPreview, isNull, isNull, '']);

    // P1-3: late NOT_READY after stop fails fast; after renderComplete retries once & saves.
    final g1 = Completer<void>();
    fake..nextSaveOk = true..failSavesRemaining = 1..musicSaveFavoriteGate = g1;
    await ctrl.applyTune(const MusicTuneConfig(presetId: 'city_pop'), startImmediately: true);
    final saveAfterStop = ctrl.requestFavoriteTake(fake.musicStartCalls.last.segmentId);
    await ctrl.stop();
    g1.complete();
    expect(await saveAfterStop, TakeFavoriteStatus.failed);

    final g2 = Completer<void>();
    fake..failSavesRemaining = 1..musicSaveFavoriteGate = g2;
    await ctrl.applyTune(const MusicTuneConfig(presetId: 'city_pop'), startImmediately: true);
    final segEof = fake.musicStartCalls.last.segmentId;
    final saveAcrossEof = ctrl.requestFavoriteTake(segEof);
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: segEof, renderComplete: true, eventSeq: 3));
    g2.complete();
    expect(await saveAcrossEof, TakeFavoriteStatus.saved);

    // P2-1: start failure & favorite delete recompute readiness to cold.
    fake.musicStartResult = (ok: false, reloading: false, thermalBlocked: false);
    await ctrl.applyTune(const MusicTuneConfig(presetId: 'rainy_jazz'), startImmediately: true);
    expect([ctrl.stationReadiness('rainy_jazz'), await ctrl.deleteFavorite(ctrl.favorites.first.id), ctrl.stationReadiness('city_pop')], [StationReadiness.cold, true, StationReadiness.cold]);
  });

  test('R3 regressions: local switch fails pendingEof, canonical dedup keeps cached segmentId, favorite EOF preserves activeTake', () async {
    final fake = _RecordingBridge();
    final ctrl = MusicRadioController(bridge: fake);
    addTearDown(ctrl.dispose);
    await ctrl.activate(engineGeneration: 1);

    // P1: playCachedTrack & playFavorite fail superseded live stream's pendingEof.
    fake..nextSaveOk = false..nextSaveCode = 'NOT_READY';
    await ctrl.togglePlayPause();
    final liveA = fake.musicStartCalls.last.segmentId;
    expect(await ctrl.requestFavoriteTake(liveA), TakeFavoriteStatus.pendingEof);
    await ctrl.playCachedTrack('cached_b');
    expect(ctrl.favoriteStatusFor(liveA), TakeFavoriteStatus.failed);

    await ctrl.applyTune(const MusicTuneConfig(presetId: 'city_pop'), startImmediately: true);
    final liveB = fake.musicStartCalls.last.segmentId;
    expect(await ctrl.requestFavoriteTake(liveB), TakeFavoriteStatus.pendingEof);
    await ctrl.playFavorite('fav_b');
    expect(ctrl.favoriteStatusFor(liveB), TakeFavoriteStatus.failed);

    // P2-1: canonicalId dedup preserves real cached segmentId after favorite deletion.
    fake.musicFavorites = const [MusicFavorite(id: 'fav_c1', title: 'Fav', presetId: 'lofi_piano', seed: 9, caption: 'c', durationMs: 1000, sizeBytes: 10, createdAtMs: 1, lyricId: 'lyr_c', canonicalId: 'canon_1')];
    fake.musicSessionHistory = const MusicSessionHistory(tracks: [MusicCachedTrack(id: 'seg_c1', title: 'Cache', presetId: 'lofi_piano', seed: 9, caption: 'c', durationMs: 2000, sizeBytes: 10, createdAtMs: 1, lyricId: 'lyr_c', canonicalId: 'canon_1')]);
    await ctrl.loadFavorites();
    await ctrl.loadSessionHistory();
    expect(await ctrl.deleteFavorite('fav_c1'), isTrue);
    expect(await ctrl.selectTake('fav_c1'), isTrue);
    expect(fake.musicPlayedCachedTracks.last.id, 'seg_c1');

    // P2-2: favorite take natural EOF (clearing playingFavoriteId) still preserves activeTake.
    fake..nextSaveOk = true..nextSaveCode = 'OK';
    await ctrl.applyTune(const MusicTuneConfig(presetId: 'rainy_jazz'), startImmediately: true);
    final segF = fake.musicStartCalls.last.segmentId;
    expect(await ctrl.requestFavoriteTake(segF), TakeFavoriteStatus.saved);
    final savedFavId = ctrl.favorites.last.id;
    expect(await ctrl.selectTake(segF), isTrue);
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: savedFavId, eventSeq: 10));
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: savedFavId, eventSeq: 11));
    await pumpEventQueue();
    expect(ctrl.playingFavoriteId, isNull);
    expect(ctrl.activeTake?.takeId, segF);
  });
}
