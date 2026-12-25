import 'dart:async';
import 'dart:convert';

import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:flutter_test/flutter_test.dart';

import '../fake_voice_platform_bridge.dart';

class _ClosureBridge extends FakeVoicePlatformBridge {
  final renderCalls = <({String jobId, String segmentId, String presetId, int sessionEpoch, String? lyricId, String requestJson})>[];
  final cancelCalls = <({String? jobId, int minSessionEpoch})>[];
  final startCalls = <({String requestJson, String segmentId, String? lyricId})>[];
  final failingCachedIds = <String>{};
  Completer<bool>? saveStudioGate;
  bool renderOk = true, stageLocalOk = true;

  @override
  Future<bool> musicSaveStudioJson(String json) async {
    if (saveStudioGate != null) {
      final ok = await saveStudioGate!.future;
      if (!ok) return false;
    }
    return super.musicSaveStudioJson(json);
  }

  @override
  Future<({bool ok, String code})> musicPlayCachedTrack(
    String id, {int startPositionMs = 0, bool continuousRadio = false}
  ) async {
    musicPlayedCachedTracks.add((id: id, startPositionMs: startPositionMs));
    return failingCachedIds.contains(id)
        ? (ok: false, code: 'MISSING_CACHE')
        : (ok: true, code: 'OK');
  }

  @override
  Future<bool> musicStageLocalNext({
    required String id, required String source, required String presetId,
    String transitionStyle = 'ALBUM_BREATHING_GAP',
  }) async => stageLocalOk;

  @override
  Future<({bool ok, bool reloading})> musicStartSegment({
    required String requestJson, required String segmentId, required String presetId,
    required int seed, String? lyricId,
  }) async {
    startCalls.add((requestJson: requestJson, segmentId: segmentId, lyricId: lyricId));
    return super.musicStartSegment(
      requestJson: requestJson, segmentId: segmentId, presetId: presetId, seed: seed, lyricId: lyricId,
    );
  }

  @override
  Future<({bool ok, String code, String jobId, String segmentId, int sessionEpoch})> musicRenderToCache({
    required String requestJson, required String segmentId, required String presetId,
    required int seed, String? lyricId, String? jobId, int sessionEpoch = 0,
  }) async {
    final resolvedJobId = jobId ?? 'bgfill_1';
    renderCalls.add((jobId: resolvedJobId, segmentId: segmentId, presetId: presetId, sessionEpoch: sessionEpoch, lyricId: lyricId, requestJson: requestJson));
    return renderOk
        ? (ok: true, code: 'OK', jobId: resolvedJobId, segmentId: segmentId, sessionEpoch: sessionEpoch)
        : (ok: false, code: 'BUSY', jobId: '', segmentId: '', sessionEpoch: sessionEpoch);
  }

  @override
  Future<({bool ok, String code, bool cancelled})> musicCancelBackgroundJob({
    String? jobId, int minSessionEpoch = 0,
  }) async {
    cancelCalls.add((jobId: jobId, minSessionEpoch: minSessionEpoch));
    return (ok: true, code: 'OK', cancelled: true);
  }
}

MusicCachedTrack _cachedTrack({
  required String id, String presetId = 'lofi_piano', int seed = 1,
  bool isVocal = false, String? lyricId, int durationMs = 29440, int sizeBytes = 5800000,
}) => MusicCachedTrack(
  id: id, title: id, presetId: presetId, seed: seed, caption: 'warm lofi',
  durationMs: durationMs, sizeBytes: sizeBytes, createdAtMs: 100, isVocal: isVocal, lyricId: lyricId,
);

MusicPlaybackEvent _playingLocalEvent({
  int seq = 2, int posMs = 5000, int durMs = 96000, String thermal = 'normal',
  bool bufferedNext = true, bool stagedReplayReady = false,
}) => MusicPlaybackEvent(
  state: MusicPlaybackState.playing, segmentId: 'local_long', presetId: 'lofi_piano',
  positionMs: posMs, durationMs: durMs, seekableMs: durMs, npuReleased: true,
  thermalLevel: thermal, bufferedNext: bufferedNext, bufferedMs: bufferedNext ? 29440 : 0,
  stagedReplayReady: stagedReplayReady, stagedReplayState: stagedReplayReady ? 'ready' : 'idle',
  stagedReplayGen: stagedReplayReady ? 1 : 0, stagedReplayTrackId: stagedReplayReady ? 'staged_inst' : '',
  stagedReplaySource: stagedReplayReady ? 'cached' : '', eventSeq: seq,
);

void main() {
  group('GAP 1 + P1-1 + P1-5: lyric pool sampling, cached replay, and auth guards', () {
    test('alternates opted-in pool lyrics with LRU rotation, deletion cleanup, and zero tune mutation', () async {
      final fake = _ClosureBridge()
        ..stageLocalOk = false
        ..musicSessionHistory = MusicSessionHistory(tracks: [_cachedTrack(id: 'inst_1')]);
      final ctrl = MusicRadioController(bridge: fake, initialSeed: 100);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final priv = (await ctrl.saveLyricDraft(title: 'Private', rawLyrics: '[verse]\nNever sample me'))!;
      final poolA = (await ctrl.saveLyricDraft(title: 'Pool A', rawLyrics: '[verse]\nFirst song in rain'))!;
      final poolB = (await ctrl.saveLyricDraft(title: 'Pool B', rawLyrics: '[verse]\nSecond song under neon'))!;
      await ctrl.setLyricInRadioPool(poolA.id, true);
      await ctrl.setLyricInRadioPool(poolB.id, true);

      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true);
      await pumpEventQueue();
      final first = fake.startCalls.last;
      expect(first.lyricId, isIn([poolA.id, poolB.id]));
      expect(first.lyricId, isNot(priv.id));
      expect(((jsonDecode(first.requestJson) as Map)['lyrics'] as String).trim(), isNotEmpty);
      expect([ctrl.tune.customLyrics, ctrl.tune.activeLyricId], [isNull, isNull]);

      await ctrl.skipNext();
      await pumpEventQueue();
      expect(fake.startCalls.last.lyricId, isNull);
      expect((jsonDecode(fake.startCalls.last.requestJson) as Map)['lyrics'], '');

      await ctrl.skipNext();
      await pumpEventQueue();
      expect(fake.startCalls.last.lyricId, isIn([poolA.id, poolB.id]));
      expect(fake.startCalls.last.lyricId, isNot(first.lyricId));

      await ctrl.deleteLyricDraft(poolA.id);
      await ctrl.skipNext();
      await pumpEventQueue();
      await ctrl.skipNext();
      await pumpEventQueue();
      expect(fake.startCalls.last.lyricId, poolB.id);
    });

    test('blocks sampling for private/cold/no-vocal/rolling/uncommitted pool enable and auto-promotes on singLyricImmediately', () async {
      final fake = _ClosureBridge();
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = (await ctrl.saveLyricDraft(title: 'Secret', rawLyrics: '[verse]\nPrivate line'))!;
      fake.musicSessionHistory = MusicSessionHistory(tracks: [_cachedTrack(id: 'inst_lofi')]);
      await ctrl.loadSessionHistory();
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);

      // P1-5: uncommitted setLyricInRadioPool(id, true) must NOT be sampled while awaiting persistence.
      fake.saveStudioGate = Completer<bool>();
      final pendingEnable = ctrl.setLyricInRadioPool(draft.id, true);
      await pumpEventQueue();
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);
      fake.saveStudioGate!.complete(true);
      fake.saveStudioGate = null;
      expect(await pendingEnable, isTrue);

      // Cold station, allowsRandomVocals=false, and rolling stay instrumental.
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'city_pop'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);
      fake.musicSessionHistory = MusicSessionHistory(tracks: [_cachedTrack(id: 'inst_f', presetId: 'focus_ambient', seed: 2)]);
      await ctrl.loadSessionHistory();
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'focus_ambient'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano', rollingContinuation: true), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);

      // Draft -> playlist promotion on singLyricImmediately for non-built-in drafts only.
      final freshDraft = (await ctrl.saveLyricDraft(title: 'Promo', rawLyrics: '[verse]\nPromote me now'))!;
      expect(ctrl.studio.lyricById(freshDraft.id)?.inRadioPool, isFalse);
      await ctrl.singLyricImmediately(freshDraft.id);
      expect(ctrl.studio.lyricById(freshDraft.id)?.inRadioPool, isTrue);
      await ctrl.singLyricImmediately(LyricDraft.builtInSamples.first.id);
      expect(ctrl.studio.lyricById(LyricDraft.builtInSamples.first.id)?.inRadioPool, isFalse);
    });

    test('cached pool vocal track is eligible in free radio only while opted-in and excluded from interludeCount', () {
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

  group('GAP 2 + P1-2: lockedOneShot bidirectional take traversal', () {
    test('skips missing take2 to replay take3 (0 NPU), then falls back to reroll when remaining takes fail', () async {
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
    });
  });

  group('GAP 4 + P1-3/P1-4 + P2-2/P2-3/P2-4: runway bg fill lifecycle', () {
    Future<({MusicRadioController ctrl, _ClosureBridge fake})> startBgEligible({
      int durationMs = 96000, int positionMs = 5000, double rand = 0.0,
      List<MusicCachedTrack>? extraTracks, bool rolling = false, bool renderOk = true,
      bool stagedReplayOnly = false,
    }) async {
      final fake = _ClosureBridge()
        ..renderOk = renderOk
        ..musicSessionHistory = MusicSessionHistory(tracks: [
          _cachedTrack(id: 'local_long', durationMs: durationMs),
          _cachedTrack(id: 'staged_inst', seed: 2, durationMs: 29440),
          ...?extraTracks,
        ]);
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => rand),
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();
      if (rolling) {
        await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano', rollingContinuation: true));
      }
      await ctrl.playCachedTrack('local_long', resumeRadioAfter: true);
      fake.emitMusicEvent(_playingLocalEvent(
        posMs: positionMs, durMs: durationMs,
        bufferedNext: !stagedReplayOnly, stagedReplayReady: stagedReplayOnly,
      ));
      await pumpEventQueue();
      return (ctrl: ctrl, fake: fake);
    }

    test('single bgfill clears on commit, skips ghost takes on cancel/fail, and honors severe/npuSleeping/size headroom', () async {
      // Failed bgfill leaves zero ghost takes and avoids retry loop on subsequent ticks.
      final failed = await startBgEligible(renderOk: false);
      for (var seq = 3; seq <= 4; seq++) {
        failed.fake.emitMusicEvent(_playingLocalEvent(seq: seq, posMs: 5000 + seq * 1000));
        await pumpEventQueue();
      }
      expect([failed.fake.renderCalls.length, failed.ctrl.isBackgroundCacheFillActive], [1, false]);
      expect(failed.ctrl.activeTake?.takeId, isNot(failed.fake.renderCalls.single.segmentId));

      // P2-2: npuSleeping (rand=0.99 picking local replay) blocks bgfill.
      expect((await startBgEligible(rand: 0.99, stagedReplayOnly: true)).fake.renderCalls, isEmpty);
      expect((await startBgEligible(durationMs: 96000, positionMs: 80000)).fake.renderCalls, isEmpty);
      expect((await startBgEligible(durationMs: 180000, positionMs: 5000)).fake.renderCalls, isEmpty);
      expect((await startBgEligible(rolling: true)).fake.renderCalls, isEmpty);

      // P1-3: ghost take check for pool vocal + P2-4: 106s vocal (~20.4MB) blocked when only 10MB headroom remains.
      final tightFake = _ClosureBridge()
        ..musicSessionHistory = MusicSessionHistory(tracks: [
          _cachedTrack(id: 'local_long', durationMs: 96000, sizeBytes: 65 * 1024 * 1024),
          _cachedTrack(id: 'staged_inst', seed: 2, durationMs: 29440, sizeBytes: 65 * 1024 * 1024),
        ]);
      final tightCtrl = MusicRadioController(bridge: tightFake, scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0));
      addTearDown(tightCtrl.dispose);
      await tightCtrl.activate();
      final longLyric = (await tightCtrl.saveLyricDraft(
        title: 'Long',
        rawLyrics: List.generate(18, (i) => '这一句很长的歌词写满整段夜晚微光第$i行').join('\n'),
      ))!;
      await tightCtrl.playCachedTrack('local_long', resumeRadioAfter: true);
      await tightCtrl.setLyricInRadioPool(longLyric.id, true);
      tightFake.emitMusicEvent(_playingLocalEvent());
      await pumpEventQueue();
      expect(tightFake.renderCalls, isEmpty);
      expect(tightCtrl.takesForLyric(longLyric.id), isEmpty);
    });

    test('cancels active bgfill on pause, stop, switch, lockLyric, severe/critical thermal, cancelIntro, and revoke', () async {
      var prevEpoch = 0;
      for (final action in ['pause', 'stop', 'switch', 'lock', 'severe', 'critical', 'cancelIntro', 'revoke']) {
        final (:ctrl, :fake) = await startBgEligible();
        final call = fake.renderCalls.single;
        expect(call.sessionEpoch, greaterThan(prevEpoch), reason: 'P2-3 monotonic across instances');
        prevEpoch = call.sessionEpoch;
        expect(ctrl.isBackgroundCacheFillActive, isTrue, reason: action);
        switch (action) {
          case 'pause': await ctrl.togglePlayPause();
          case 'stop': await ctrl.stop();
          case 'switch': await ctrl.selectStation('city_pop');
          case 'lock':
            final d = (await ctrl.saveLyricDraft(title: 'L', rawLyrics: '[verse]\nLocked'))!;
            await ctrl.lockLyric(d.id, startImmediately: false);
          case 'severe':
            fake.emitMusicEvent(_playingLocalEvent(seq: 3, posMs: 6000, thermal: 'severe'));
            await pumpEventQueue();
          case 'critical':
            fake.emitMusicEvent(_playingLocalEvent(seq: 3, posMs: 6000, thermal: 'critical'));
            await pumpEventQueue();
          case 'cancelIntro': await ctrl.cancelIntroPreparation();
          case 'revoke':
            // Simulate revoke of active bgfill lyric or prepareColdStationIntro replacing bgfill.
            expect(await ctrl.prepareColdStationIntro('city_pop'), isTrue);
        }
        expect(ctrl.isBackgroundCacheFillActive, isFalse, reason: action);
      }
    });
  });
}
