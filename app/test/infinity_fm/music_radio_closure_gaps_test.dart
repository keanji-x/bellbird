import 'dart:async';
import 'dart:convert';

import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:flutter_test/flutter_test.dart';

import '../fake_voice_platform_bridge.dart';

class _ClosureBridge extends FakeVoicePlatformBridge {
  final startCalls = <({String requestJson, String segmentId, int seed, String? lyricId})>[];
  final failingCachedIds = <String>{};
  final saveStudioGates = <Completer<bool>>[];
  Completer<({bool ok, bool reloading, bool thermalBlocked})>? nextStartGate;
  Completer<({bool ok, String code})>? nextPlayCachedGate;
  bool stageLocalOk = true;

  @override
  Future<bool> musicSaveStudioJson(String json) async {
    if (saveStudioGates.isNotEmpty) {
      final ok = await saveStudioGates.removeAt(0).future;
      if (!ok) return false;
    }
    return super.musicSaveStudioJson(json);
  }

  @override
  Future<({bool ok, String code})> musicPlayCachedTrack(String id, {int startPositionMs = 0, bool continuousRadio = false}) async {
    musicPlayedCachedTracks.add((id: id, startPositionMs: startPositionMs));
    if (nextPlayCachedGate != null) { final g = nextPlayCachedGate!; nextPlayCachedGate = null; return g.future; }
    return failingCachedIds.contains(id) ? (ok: false, code: 'MISSING_CACHE') : (ok: true, code: 'OK');
  }

  @override
  Future<bool> musicStageLocalNext({required String id, required String source, required String presetId, String transitionStyle = 'ALBUM_BREATHING_GAP'}) async {
    musicStageLocalNextResult = stageLocalOk;
    return super.musicStageLocalNext(id: id, source: source, presetId: presetId, transitionStyle: transitionStyle);
  }

  @override
  Future<({bool ok, bool reloading, bool thermalBlocked})> musicStartSegment({required String requestJson, required String segmentId, required String presetId, required int seed, String? lyricId, int? lyricRevision}) async {
    startCalls.add((requestJson: requestJson, segmentId: segmentId, seed: seed, lyricId: lyricId));
    if (nextStartGate != null) { final g = nextStartGate!; nextStartGate = null; return g.future; }
    return super.musicStartSegment(requestJson: requestJson, segmentId: segmentId, presetId: presetId, seed: seed, lyricId: lyricId, lyricRevision: lyricRevision);
  }
}

MusicCachedTrack _cachedTrack({
  required String id, String presetId = 'lofi_piano', int seed = 1,
  bool isVocal = false, String? lyricId, int durationMs = 29440,
}) => MusicCachedTrack(
  id: id, title: id, presetId: presetId, seed: seed, caption: 'warm lofi',
  durationMs: durationMs, sizeBytes: 5800000, createdAtMs: 100, isVocal: isVocal, lyricId: lyricId,
);

void main() {
  group('GAP 1: lyric pool sampling, ref-counted opt-in, promotion & invalidation', () {
    test('alternates opted-in pool lyrics strictly in background disk queue with LRU rotation, delete cleanup, and zero tune mutation', () async {
      final fake = _ClosureBridge()
        ..stageLocalOk = false
        ..musicSessionHistory = MusicSessionHistory(tracks: [_cachedTrack(id: 'inst_1')]);
      final ctrl = MusicRadioController(
        bridge: fake,
        initialSeed: 100,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final priv = (await ctrl.saveLyricDraft(title: 'Private', rawLyrics: '[verse]\nNever sample me'))!;
      final poolA = (await ctrl.saveLyricDraft(title: 'Pool A', rawLyrics: '[verse]\nFirst song in rain'))!;
      final poolB = (await ctrl.saveLyricDraft(title: 'Pool B', rawLyrics: '[verse]\nSecond song under neon'))!;
      await ctrl.setLyricInRadioPool(poolA.id, true);
      await ctrl.setLyricInRadioPool(poolB.id, true);

      // Foreground live stream stays instrumental so pooled vocals only play after full disk write.
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true);
      await pumpEventQueue();
      expect(fake.startCalls.last.lyricId, isNull);

      // Background disk job #1 picks opted-in user lyric (never private draft).
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      final first = fake.musicRenderToCacheCalls.last;
      expect(first.lyricId, isIn([poolA.id, poolB.id]));
      expect(first.lyricId, isNot(priv.id));
      expect(((jsonDecode(first.requestJson) as Map)['lyrics'] as String).trim(), isNotEmpty);
      expect([ctrl.tune.customLyrics, ctrl.tune.activeLyricId], [isNull, isNull]);

      // Background job #2 alternates back to instrumental.
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      final second = fake.musicRenderToCacheCalls.last;
      expect(second.lyricId, isNull);
      expect((jsonDecode(second.requestJson) as Map)['lyrics'], '');

      // Background job #3 rotates LRU to the other user pool lyric.
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      final third = fake.musicRenderToCacheCalls.last;
      expect(third.lyricId, isIn([poolA.id, poolB.id]));
      expect(third.lyricId, isNot(first.lyricId));

      // Deleting poolA leaves poolB as sole user pool lyric on the next vocal turn.
      await ctrl.deleteLyricDraft(poolA.id);
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls.last.lyricId, poolB.id);
    });

    test('guards private/cold/no-vocal/rolling and concurrent ref-counted opt-in persistence', () async {
      final fake = _ClosureBridge()..stageLocalOk = false;
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = (await ctrl.saveLyricDraft(title: 'Secret', rawLyrics: '[verse]\nPrivate line'))!;
      fake.musicSessionHistory = MusicSessionHistory(tracks: [_cachedTrack(id: 'inst_lofi')]);
      await ctrl.loadSessionHistory();
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);

      // Interleaved enable(1) -> disable -> enable(2): enable(1) finishing keeps enable(2) protected.
      final g1 = Completer<bool>(), gD = Completer<bool>(), g2 = Completer<bool>();
      fake.saveStudioGates.addAll([g1, gD, g2]);
      final e1 = ctrl.setLyricInRadioPool(draft.id, true);
      final dis = ctrl.setLyricInRadioPool(draft.id, false);
      final e2 = ctrl.setLyricInRadioPool(draft.id, true);
      await pumpEventQueue();
      g1.complete(true); expect(await e1, isTrue);
      gD.complete(true); expect(await dis, isTrue);
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);
      g2.complete(false); expect(await e2, isFalse);
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);

      // Cold station, allowsRandomVocals=false, and rolling stay instrumental even when opted in.
      await ctrl.setLyricInRadioPool(draft.id, true);
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'city_pop'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);
      fake.musicSessionHistory = MusicSessionHistory(tracks: [_cachedTrack(id: 'inst_f', presetId: 'focus_ambient', seed: 2)]);
      await ctrl.loadSessionHistory();
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'focus_ambient'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);
    });

    test('singLyricImmediately promotes non-built-in draft only if still pinned after lockLyric', () async {
      final fake = _ClosureBridge();
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = (await ctrl.saveLyricDraft(title: 'Promo', rawLyrics: '[verse]\nPromote me now'))!;
      await ctrl.singLyricImmediately(draft.id);
      expect(ctrl.studio.lyricById(draft.id)?.inRadioPool, isTrue);
      // Built-in sample explicitly opted out stays opted out even after singLyricImmediately.
      final builtInId = LyricDraft.builtInSamples.first.id;
      expect(ctrl.studio.lyricById(builtInId)?.inRadioPool, isTrue);
      await ctrl.setLyricInRadioPool(builtInId, false);
      await ctrl.singLyricImmediately(builtInId);
      expect(ctrl.studio.lyricById(builtInId)?.inRadioPool, isFalse);

      final cancelled = (await ctrl.saveLyricDraft(title: 'Cancelled', rawLyrics: '[verse]\nStop mid lock'))!;
      fake.nextStartGate = Completer<({bool ok, bool reloading, bool thermalBlocked})>();
      final gate = fake.nextStartGate!;
      final singFuture = ctrl.singLyricImmediately(cancelled.id);
      await pumpEventQueue();
      await ctrl.stop();
      gate.complete((ok: true, reloading: false, thermalBlocked: false));
      await singFuture;
      expect(ctrl.studio.lyricById(cancelled.id)?.inRadioPool, isFalse);

      // R3 P1 #1 + R4 P1 #1: never promote on start fail, reload, mid-lock revoke, or revoke during cancelIntroPreparation.
      for (final mode in ['fail', 'reload', 'revoke', 'revokeIntro']) {
        final d = (await ctrl.saveLyricDraft(title: 'G_$mode', rawLyrics: '[verse]\nGuard $mode'))!;
        if (mode == 'revokeIntro') {
          final f = ctrl.singLyricImmediately(d.id);
          await ctrl.setLyricInRadioPool(d.id, false);
          await f;
        } else {
          fake.nextStartGate = Completer<({bool ok, bool reloading, bool thermalBlocked})>();
          final g = fake.nextStartGate!;
          final f = ctrl.singLyricImmediately(d.id);
          await pumpEventQueue();
          if (mode == 'revoke') await ctrl.setLyricInRadioPool(d.id, false);
          g.complete((ok: mode == 'revoke', reloading: mode == 'reload', thermalBlocked: false));
          await f;
        }
        expect(ctrl.studio.lyricById(d.id)?.inRadioPool, isFalse, reason: mode);
      }
    });

    test('revoke & delete immediately overwrite revoked prebuffer/staged vocal slot and block crossfade', () async {
      final fake = _ClosureBridge();
      final ctrl = MusicRadioController(bridge: fake, scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0));
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final pool = (await ctrl.saveLyricDraft(title: 'Pool', rawLyrics: '[verse]\nSing over lofi'))!;
      await ctrl.setLyricInRadioPool(pool.id, true);
      fake.musicSessionHistory = MusicSessionHistory(tracks: [
        _cachedTrack(id: 'inst_1', durationMs: 29440),
        _cachedTrack(id: 'inst_2', seed: 3, durationMs: 29440),
        _cachedTrack(id: 'vocal_cached', seed: 2, isVocal: true, lyricId: pool.id, durationMs: 58240),
      ]);
      await ctrl.loadSessionHistory();
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      final playing = MusicPlaybackEvent(
        state: MusicPlaybackState.playing, segmentId: 'inst_1', presetId: 'lofi_piano',
        positionMs: 12000, durationMs: 29440, seekableMs: 29440, npuReleased: true, eventSeq: 2,
      );
      fake.emitMusicEvent(playing);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls.last.lyricId, pool.id);
      final revokedSegId = fake.musicRenderToCacheCalls.last.segmentId;

      await ctrl.setLyricInRadioPool(pool.id, false);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls.last.segmentId, isNot(revokedSegId));
      expect(fake.musicRenderToCacheCalls.last.lyricId, isNull);

      // Re-test delete with staged vocal replay.
      await ctrl.setLyricInRadioPool(pool.id, true);
      fake.emitMusicEvent(const MusicPlaybackEvent(
        state: MusicPlaybackState.playing, segmentId: 'inst_1', presetId: 'lofi_piano',
        positionMs: 13000, durationMs: 29440, seekableMs: 29440, npuReleased: true,
        stagedReplayReady: true, stagedReplayState: 'ready', stagedReplayGen: 1,
        stagedReplayTrackId: 'vocal_cached', stagedReplaySource: 'cached', eventSeq: 3,
      ));
      await pumpEventQueue();
      await ctrl.deleteLyricDraft(pool.id);
      await pumpEventQueue();
      expect(ctrl.stagedReplayReady, isFalse);
      expect(fake.musicStageLocalNextCalls.last.id, 'inst_2');
    });

    test('R3 P1 #3 + R4 P1 #2/#3 + P2 #1: handoff revoke, paused stop without NPU, and re-enable clear', () async {
      final fake = _ClosureBridge()..musicSessionHistory = MusicSessionHistory(tracks: [_cachedTrack(id: 'inst_1')]);
      final ctrl = MusicRadioController(bridge: fake, scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0));
      addTearDown(ctrl.dispose);
      await ctrl.activate();
      final p2 = (await ctrl.saveLyricDraft(title: 'P2', rawLyrics: '[verse]\nLate handoff'))!;
      await ctrl.setLyricInRadioPool(p2.id, true);
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      fake.emitMusicEvent(const MusicPlaybackEvent(
        state: MusicPlaybackState.playing, segmentId: 'inst_1', presetId: 'lofi_piano',
        positionMs: 14000, durationMs: 29440, seekableMs: 29440, npuReleased: true, eventSeq: 2,
      ));
      await pumpEventQueue();
      final lateId = fake.musicRenderToCacheCalls.last.segmentId;
      await ctrl.togglePlayPause();
      await ctrl.setLyricInRadioPool(p2.id, false);
      final startsBefore = fake.startCalls.length, stopsPaused = fake.musicStopCount;
      fake.emitMusicEvent(MusicPlaybackEvent(
        state: MusicPlaybackState.playing, segmentId: lateId, presetId: 'lofi_piano',
        positionMs: 100, durationMs: 29440, seekableMs: 29440, eventSeq: 3,
      ));
      await pumpEventQueue();
      expect([fake.musicStopCount > stopsPaused, fake.startCalls.length], [true, startsBefore]);

      // R4 P1 #2 + P2 #1: stagedReplayHandoff revoke intercepts; re-enable clears revocation so replay is NOT blocked.
      fake.musicSessionHistory = MusicSessionHistory(tracks: [_cachedTrack(id: 'v_ho', isVocal: true, lyricId: p2.id)]);
      await ctrl.loadSessionHistory();
      await ctrl.setLyricInRadioPool(p2.id, true);
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      fake.emitMusicEvent(const MusicPlaybackEvent(
        state: MusicPlaybackState.playing, segmentId: 'inst_1', presetId: 'lofi_piano',
        positionMs: 15000, durationMs: 29440, npuReleased: true, stagedReplayHandoff: true,
        stagedReplayGen: 2, stagedReplayTrackId: 'v_ho', stagedReplaySource: 'cached', eventSeq: 4,
      ));
      await pumpEventQueue();
      await ctrl.setLyricInRadioPool(p2.id, false);
      final startsRe = fake.startCalls.length;
      fake.emitMusicEvent(const MusicPlaybackEvent(
        state: MusicPlaybackState.playing, segmentId: 'v_ho', presetId: 'lofi_piano',
        positionMs: 100, durationMs: 29440, eventSeq: 5,
      ));
      await pumpEventQueue();
      expect([fake.startCalls.length, fake.startCalls.last.lyricId], [startsRe + 1, isNull]);

      // Re-enable clears _revokedSegmentLyricIds while preserving handoff identity so v_ho is ADOPTED cleanly.
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      fake.emitMusicEvent(const MusicPlaybackEvent(
        state: MusicPlaybackState.playing, segmentId: 'inst_1', presetId: 'lofi_piano',
        positionMs: 15000, durationMs: 29440, npuReleased: true, stagedReplayHandoff: true,
        stagedReplayGen: 3, stagedReplayTrackId: 'v_ho', stagedReplaySource: 'cached', eventSeq: 6,
      ));
      await pumpEventQueue();
      await ctrl.setLyricInRadioPool(p2.id, false);
      await ctrl.setLyricInRadioPool(p2.id, true);
      final startsOk = fake.startCalls.length;
      fake.emitMusicEvent(const MusicPlaybackEvent(
        state: MusicPlaybackState.playing, segmentId: 'v_ho', presetId: 'lofi_piano',
        positionMs: 1500, durationMs: 29440, eventSeq: 7,
      ));
      await pumpEventQueue();
      expect([fake.startCalls.length, ctrl.segmentId, ctrl.state, ctrl.positionMs], [startsOk, 'v_ho', MusicPlaybackState.playing, 1500]);

      // R5 P2: failed disable rollback clears _revokedSegmentLyricIds so subsequent playing is legitimately adopted.
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      fake.emitMusicEvent(const MusicPlaybackEvent(
        state: MusicPlaybackState.playing, segmentId: 'inst_1', presetId: 'lofi_piano',
        positionMs: 16000, durationMs: 29440, npuReleased: true, stagedReplayHandoff: true,
        stagedReplayGen: 4, stagedReplayTrackId: 'v_ho', stagedReplaySource: 'cached', eventSeq: 8,
      ));
      await pumpEventQueue();
      final failDisable = Completer<bool>();
      fake.saveStudioGates.add(failDisable);
      final disableFut = ctrl.setLyricInRadioPool(p2.id, false);
      failDisable.complete(false);
      expect(await disableFut, isFalse);
      final startsRollback = fake.startCalls.length;
      fake.emitMusicEvent(const MusicPlaybackEvent(
        state: MusicPlaybackState.playing, segmentId: 'v_ho', presetId: 'lofi_piano',
        positionMs: 2200, durationMs: 29440, eventSeq: 9,
      ));
      await pumpEventQueue();
      expect([fake.startCalls.length, ctrl.segmentId, ctrl.state, ctrl.positionMs], [startsRollback, 'v_ho', MusicPlaybackState.playing, 2200]);
    });

    test('cached pool vocal track is eligible only while opted-in and excluded from interludeCount', () {
      const inst = RadioCatalogTrack(id: 'i1', canonicalId: 'ci1', source: RadioSlotSource.cached, presetId: 'lofi_piano', seed: 1, isVocal: false, durationMs: 29440);
      const pv = RadioCatalogTrack(id: 'v1', canonicalId: 'cv1', source: RadioSlotSource.cached, presetId: 'lofi_piano', seed: 2, isVocal: true, lyricId: 'pool_1', durationMs: 58240);
      final catalog = [inst, pv];
      expect(EndlessRadioScheduler.stationPool(catalog: catalog, presetId: 'lofi_piano', wantVocal: false, allowedPoolLyricIds: {'pool_1'}).map((t) => t.id), ['i1', 'v1']);
      expect(EndlessRadioScheduler.stationPool(catalog: catalog, presetId: 'lofi_piano', wantVocal: false).map((t) => t.id), ['i1']);
      expect(EndlessRadioScheduler.computeRunway(catalog: catalog, presetId: 'lofi_piano', remainingCurrentMs: 30000, queuedLocalDurationMs: 0).interludeCount, 1);
      final picked = EndlessRadioScheduler(nextRandom01: () => 0.99).pickStageableReplay(
        ctx: const RadioSchedulerContext(presetId: 'lofi_piano', wantVocal: false, thermalLevel: 'normal', recentCanonicalIds: ['ci1'], allowedPoolLyricIds: {'pool_1'}),
        catalog: catalog,
      );
      expect(picked?.track?.id, 'v1');
      final revoked = EndlessRadioScheduler(nextRandom01: () => 0.99).pickStageableReplay(
        ctx: const RadioSchedulerContext(presetId: 'lofi_piano', wantVocal: false, thermalLevel: 'normal', recentCanonicalIds: ['ci1']),
        catalog: catalog,
      );
      expect(revoked, isNull);
    });
  });

  group('GAP 2: lockedOneShot bidirectional take traversal', () {
    test('skips missing take2 to replay take3 (0 NPU), falls back to reroll, and aborts on stop/deactivate', () async {
      final fake = _ClosureBridge();
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = (await ctrl.saveLyricDraft(title: 'Echoes', rawLyrics: '[verse]\nWaves return to shore'))!;
      await ctrl.lockLyric(draft.id);
      final take1 = fake.startCalls.last.segmentId;
      await ctrl.skipNext();
      final take2 = fake.startCalls.last.segmentId;
      await ctrl.skipNext();
      final take3 = fake.startCalls.last.segmentId;
      fake.musicSessionHistory = MusicSessionHistory(tracks: [
        _cachedTrack(id: take1, seed: 1, isVocal: true, lyricId: draft.id),
        _cachedTrack(id: take2, seed: 2, isVocal: true, lyricId: draft.id),
        _cachedTrack(id: take3, seed: 3, isVocal: true, lyricId: draft.id),
      ]);
      await ctrl.loadSessionHistory();

      fake.failingCachedIds.add(take2);
      await ctrl.selectTake(take1);
      final before = fake.startCalls.length;
      await ctrl.skipNext();
      expect(fake.startCalls.length, before);
      expect(ctrl.activeTake?.takeId, take3);

      fake.failingCachedIds.add(take3);
      await ctrl.selectTake(take1);
      await ctrl.skipNext();
      expect(fake.startCalls.length, before + 1);

      // Interrupting selectTake via stop() mid-await must abort without rerolling.
      await ctrl.selectTake(take1);
      final beforeInterrupt = fake.startCalls.length;
      final gate = Completer<({bool ok, String code})>();
      fake.nextPlayCachedGate = gate;
      final skipFuture = ctrl.skipNext();
      await pumpEventQueue();
      await ctrl.stop();
      gate.complete((ok: false, code: 'CANCELLED'));
      await skipFuture;
      expect(fake.startCalls.length, beforeInterrupt);

      // R3 P1 #4: skipNext on last take after deactivate() must not reroll.
      await ctrl.deactivate();
      await ctrl.skipNext();
      expect(fake.startCalls.length, beforeInterrupt);
    });
  });

  group('F12: critical thermal blocks foreground startSegment & F09: lyricRevision propagation', () {
    test('blocks locked skipNext, reroll, applyTune, and singLyricImmediately under critical and auto-starts on recovery', () async {
      final fake = _ClosureBridge();
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = (await ctrl.saveLyricDraft(title: 'Cool', rawLyrics: '[verse]\nWait for cool air'))!;
      await ctrl.lockLyric(draft.id, startImmediately: false);
      fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, thermalLevel: 'critical', eventSeq: 1));
      await pumpEventQueue();
      expect(ctrl.allowAutoPrebuffer, isFalse);

      await ctrl.skipNext();
      await ctrl.rerollLockedLyric();
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true);
      expect(ctrl.pendingStartAfterCooldown, isTrue);
      // Fail-Fast: unlocked singLyricImmediately under critical clears pending retry and resets cleanly.
      await ctrl.singLyricImmediately(draft.id);
      await pumpEventQueue();
      expect(fake.startCalls, isEmpty);
      expect(ctrl.takesForLyric(draft.id), isEmpty);
      expect(ctrl.pendingStartAfterCooldown, isFalse);
      expect(ctrl.playbackMode, MusicPlaybackMode.radio);
      expect(ctrl.studio.lyricById(draft.id)?.inRadioPool, isFalse);

      // Recovery does NOT auto-start the failed-fast vocal request.
      fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, thermalLevel: 'normal', eventSeq: 2));
      await pumpEventQueue();
      expect(fake.startCalls, isEmpty);

      // Re-enter critical, trigger locked start, then selectStation cancels old intent; re-request and recover auto-starts.
      fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, thermalLevel: 'critical', eventSeq: 3));
      await pumpEventQueue();
      await ctrl.lockLyric(draft.id, startImmediately: true);
      expect(ctrl.pendingStartAfterCooldown, isTrue);
      await ctrl.selectStation('rainy_jazz');
      expect(ctrl.pendingStartAfterCooldown, isFalse);
      await ctrl.rerollLockedLyric();
      expect(ctrl.pendingStartAfterCooldown, isTrue);
      expect(fake.startCalls, isEmpty);

      fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, thermalLevel: 'normal', eventSeq: 4));
      await pumpEventQueue();
      expect(fake.startCalls.length, 1);
      expect(ctrl.pendingStartAfterCooldown, isFalse);
    });

    test('MusicFavorite, MusicCachedTrack, and hydrateFromCatalog preserve lyricRevision', () {
      final fav = MusicFavorite.fromMap({'id': 'fav_r3', 'title': 'T', 'presetId': 'lofi_piano', 'seed': 5, 'bpm': 84, 'caption': 'c', 'durationMs': 1000, 'sizeBytes': 100, 'createdAtMs': 10, 'lyricId': 'lyr_x', 'lyricRevision': 3});
      final cached = MusicCachedTrack.fromMap({'id': 'trk_r3', 'title': 'T2', 'presetId': 'lofi_piano', 'seed': 6, 'bpm': 84, 'caption': 'c', 'durationMs': 1000, 'sizeBytes': 100, 'createdAtMs': 11, 'lyricId': 'lyr_x', 'lyricRevision': 3});
      final badDouble = MusicFavorite.fromMap({'id': 'fav_d', 'title': 'D', 'presetId': 'lofi_piano', 'seed': 8, 'bpm': 84, 'caption': 'c', 'durationMs': 1000, 'sizeBytes': 100, 'createdAtMs': 12, 'lyricId': 'lyr_x', 'lyricRevision': 2.5});
      final badStr = MusicFavorite.fromMap({'id': 'fav_s', 'title': 'S', 'presetId': 'lofi_piano', 'seed': 8, 'bpm': 84, 'caption': 'c', 'durationMs': 1000, 'sizeBytes': 100, 'createdAtMs': 12, 'lyricId': 'lyr_x', 'lyricRevision': '3'});
      final badCached = MusicCachedTrack.fromMap({'id': 'trk_d', 'title': 'D2', 'presetId': 'lofi_piano', 'seed': 9, 'bpm': 84, 'caption': 'c', 'durationMs': 1000, 'sizeBytes': 100, 'createdAtMs': 13, 'lyricId': 'lyr_x', 'lyricRevision': '3'});
      final legacy = MusicFavorite.fromMap({'id': 'fav_old', 'title': 'Old', 'presetId': 'lofi_piano', 'seed': 7, 'bpm': 84, 'caption': 'c', 'durationMs': 1000, 'sizeBytes': 100, 'createdAtMs': 12, 'lyricId': 'lyr_old'});
      expect([fav.lyricRevision, cached.lyricRevision, badDouble.lyricRevision, badStr.lyricRevision, badCached.lyricRevision, legacy.lyricRevision], [3, 3, isNull, isNull, isNull, isNull]);

      final reg = MusicTakeRegistry();
      reg.hydrateFromCatalog([fav, legacy], [cached]);
      expect(reg.takeById('fav_r3')?.lyricRevision, 3);
      expect(reg.takeById('trk_r3')?.lyricRevision, 3);
      expect(reg.takeById('fav_old')?.lyricRevision, 1);
    });

    test('R2: async thermal failure rolls back auto-promotion, sync thermalBlocked defers cleanly, and seedOverride persists', () async {
      final fake = _ClosureBridge();
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      // P1 #1: delayed async THERMAL_CRITICAL error rolls back auto-promotion.
      final draft = (await ctrl.saveLyricDraft(title: 'Draft', rawLyrics: '[verse]\nCool down'))!;
      await ctrl.singLyricImmediately(draft.id);
      await pumpEventQueue();
      final s1 = fake.startCalls.last.segmentId;
      expect(ctrl.studio.lyricById(draft.id)?.inRadioPool, isTrue);
      fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.error, segmentId: s1, error: 'THERMAL_CRITICAL', thermalLevel: 'critical', eventSeq: 1));
      await pumpEventQueue();
      expect(ctrl.studio.lyricById(draft.id)?.inRadioPool, isFalse);

      // P1 #2 + R2 P1 #2 + R3 P2 #2: fresh normal-thermal controller truly hits native thermalBlocked: true.
      final f2 = _ClosureBridge(), c2 = MusicRadioController(bridge: f2);
      addTearDown(c2.dispose);
      await c2.activate();
      final queued = (await c2.saveLyricDraft(title: 'Queued', rawLyrics: '[verse]\nKeep me queued'))!;
      c2.enqueueLyricNext(queued.id);
      f2.musicStartResult = (ok: false, reloading: false, thermalBlocked: true);
      await c2.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true, seedOverride: 4242);
      await pumpEventQueue();
      expect(f2.startCalls.length, 1);
      expect([c2.state, c2.errorMessage, c2.pendingStartAfterCooldown, c2.allowAutoPrebuffer, c2.queuedNextLyricId],
          [MusicPlaybackState.idle, isNull, isTrue, isFalse, queued.id]);
      expect(c2.takesForLyric(queued.id), isEmpty);

      // Cooldown recovery must fire a SECOND startSegment call preserving seedOverride 4242.
      f2.musicStartResult = (ok: true, reloading: false, thermalBlocked: false);
      f2.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, thermalLevel: 'normal', eventSeq: 1));
      await pumpEventQueue();
      expect(f2.startCalls.length, 2);
      expect(f2.startCalls.last.seed, 4242);

      // R3 P1 #1: error + stop() while auto-promotion is awaiting still rolls back inRadioPool to false.
      final stopRace = (await c2.saveLyricDraft(title: 'StopRace', rawLyrics: '[verse]\nRollback after stop'))!;
      final gStop = Completer<bool>();
      f2.saveStudioGates.add(gStop);
      final stopSingFut = c2.singLyricImmediately(stopRace.id);
      await pumpEventQueue();
      expect(f2.saveStudioGates, isEmpty); // proves auto-promotion persistence actually entered await
      final stopSeg = f2.startCalls.last.segmentId;
      f2.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.error, segmentId: stopSeg, error: 'THERMAL_CRITICAL', thermalLevel: 'critical', eventSeq: 2));
      await pumpEventQueue();
      await c2.stop();
      gStop.complete(true);
      await stopSingFut;
      await pumpEventQueue();
      expect(c2.studio.lyricById(stopRace.id)?.inRadioPool, isFalse);

      // R3 P1 #2: stop() during await musicStartSegment returning thermalBlocked still removes unplayed Take.
      final f3 = _ClosureBridge(), c3 = MusicRadioController(bridge: f3);
      addTearDown(c3.dispose);
      await c3.activate();
      final lateDraft = (await c3.saveLyricDraft(title: 'LateTB', rawLyrics: '[verse]\nClean take'))!;
      final gLate = Completer<({bool ok, bool reloading, bool thermalBlocked})>();
      f3.nextStartGate = gLate;
      final lateFut = c3.lockLyric(lateDraft.id, startImmediately: true);
      await pumpEventQueue();
      await c3.stop();
      gLate.complete((ok: false, reloading: false, thermalBlocked: true));
      await lateFut;
      expect(c3.takesForLyric(lateDraft.id), isEmpty);

      // R2 P1 #1: explicit user enable while auto-promotion is awaiting prevents async rollback.
      final raceDraft = (await c3.saveLyricDraft(title: 'Race', rawLyrics: '[verse]\nUser keeps me'))!;
      final gAuto = Completer<bool>();
      f3.saveStudioGates.add(gAuto);
      final singFut = c3.singLyricImmediately(raceDraft.id);
      await pumpEventQueue();
      expect(f3.saveStudioGates, isEmpty); // proves auto-promotion entered await
      final userEnableFut = c3.setLyricInRadioPool(raceDraft.id, true);
      final raceSeg = f3.startCalls.last.segmentId;
      gAuto.complete(true);
      await Future.wait([singFut, userEnableFut]);
      f3.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.error, segmentId: raceSeg, error: 'THERMAL_CRITICAL', thermalLevel: 'critical', eventSeq: 1));
      await pumpEventQueue();
      expect(c3.studio.lyricById(raceDraft.id)?.inRadioPool, isTrue);
    });
  });
}
