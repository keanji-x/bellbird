import 'dart:convert';

import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';

import '../fake_voice_platform_bridge.dart';

class _ClosureBridge extends FakeVoicePlatformBridge {
  final renderCalls = <({String jobId, String segmentId, String presetId, int sessionEpoch, String? lyricId})>[];
  final cancelCalls = <({String? jobId, int minSessionEpoch})>[];
  final startCalls = <({String requestJson, String segmentId, String? lyricId})>[];
  bool renderOk = true, stageLocalOk = true;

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
    renderCalls.add((jobId: resolvedJobId, segmentId: segmentId, presetId: presetId, sessionEpoch: sessionEpoch, lyricId: lyricId));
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
  bool isVocal = false, int durationMs = 29440, int sizeBytes = 5800000,
}) => MusicCachedTrack(
  id: id, title: id, presetId: presetId, seed: seed, caption: 'warm lofi',
  durationMs: durationMs, sizeBytes: sizeBytes, createdAtMs: 100, isVocal: isVocal,
);

MusicPlaybackEvent _playingLocalEvent({
  int seq = 2, int posMs = 5000, int durMs = 96000, String thermal = 'normal',
}) => MusicPlaybackEvent(
  state: MusicPlaybackState.playing, segmentId: 'local_long', presetId: 'lofi_piano',
  positionMs: posMs, durationMs: durMs, seekableMs: durMs, npuReleased: true,
  thermalLevel: thermal, stagedReplayReady: true, stagedReplayState: 'ready',
  stagedReplayGen: 1, stagedReplayTrackId: 'staged_inst', stagedReplaySource: 'cached',
  eventSeq: seq,
);

void main() {
  group('GAP 1: free radio lyric pool sampling', () {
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
      expect(fake.startCalls.last.lyricId, isNot(priv.id));

      await ctrl.deleteLyricDraft(poolA.id);
      await ctrl.skipNext();
      await pumpEventQueue();
      await ctrl.skipNext();
      await pumpEventQueue();
      expect(fake.startCalls.last.lyricId, poolB.id);
    });

    test('blocks sampling for inRadioPool=false, cold station, allowsRandomVocals=false, and rolling mode', () async {
      final fake = _ClosureBridge();
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.saveLyricDraft(title: 'Secret', rawLyrics: '[verse]\nPrivate line');
      fake.musicSessionHistory = MusicSessionHistory(tracks: [_cachedTrack(id: 'inst_lofi')]);
      await ctrl.loadSessionHistory();
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);

      final opted = (await ctrl.saveLyricDraft(title: 'Public', rawLyrics: '[verse]\nHello world'))!;
      await ctrl.setLyricInRadioPool(opted.id, true);
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'city_pop'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);

      fake.musicSessionHistory = MusicSessionHistory(tracks: [
        _cachedTrack(id: 'inst_focus', presetId: 'focus_ambient', seed: 2),
        _cachedTrack(id: 'inst_tea', presetId: 'tea_chamber', seed: 3),
      ]);
      await ctrl.loadSessionHistory();
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'focus_ambient'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'tea_chamber'), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);

      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano', rollingContinuation: true), startImmediately: true);
      expect(fake.startCalls.last.lyricId, isNull);
    });
  });

  group('GAP 2: lockedOneShot bidirectional take A/B traversal & getters', () {
    test('skipPrevious replays Take #1, skipNext replays Take #2 without NPU, then rerolls Take #3', () async {
      final fake = _ClosureBridge();
      final ctrl = MusicRadioController(bridge: fake);
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = (await ctrl.saveLyricDraft(title: 'Echoes', rawLyrics: '[verse]\nWaves return to shore'))!;
      ctrl.enqueueLyricNext(draft.id);
      expect(ctrl.queuedNextLyricTitle, 'Echoes');
      ctrl.clearQueuedNextLyric();
      expect(ctrl.queuedNextLyricTitle, isNull);

      await ctrl.lockLyric(draft.id);
      final take1 = fake.startCalls.last.segmentId;
      expect([ctrl.currentLyricTakeCount, ctrl.hasPreviousTake, ctrl.hasNextTake], [1, false, false]);

      await ctrl.skipNext();
      final take2 = fake.startCalls.last.segmentId;
      expect([ctrl.currentLyricTakeCount, ctrl.hasPreviousTake, ctrl.hasNextTake], [2, true, false]);

      fake.musicSessionHistory = MusicSessionHistory(tracks: [
        _cachedTrack(id: take1, seed: 1, isVocal: true),
        _cachedTrack(id: take2, seed: 2, isVocal: true),
      ]);
      await ctrl.loadSessionHistory();

      await ctrl.skipPrevious();
      expect([ctrl.activeTake?.takeId, ctrl.hasPreviousTake, ctrl.hasNextTake], [take1, false, true]);

      final before = fake.startCalls.length;
      await ctrl.skipNext();
      expect(fake.startCalls.length, before);
      expect(fake.musicPlayedCachedTracks.last.id, take2);
      expect([ctrl.activeTake?.takeId, ctrl.hasPreviousTake, ctrl.hasNextTake], [take2, true, false]);

      await ctrl.skipNext();
      expect(fake.startCalls.length, before + 1);
      expect([ctrl.currentLyricTakeCount, ctrl.hasPreviousTake, ctrl.hasNextTake], [3, true, false]);
    });
  });

  group('GAP 4: runway background disk-cache fill', () {
    Future<({MusicRadioController ctrl, _ClosureBridge fake})> startPlayingLocalLong({
      int durationMs = 96000, int positionMs = 5000,
      List<MusicCachedTrack>? extraTracks, bool rolling = false, bool renderOk = true,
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
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.99),
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();
      if (rolling) {
        await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano', rollingContinuation: true));
      }
      await ctrl.playCachedTrack('local_long', resumeRadioAfter: true);
      fake.emitMusicEvent(_playingLocalEvent(posMs: positionMs, durMs: durationMs));
      await pumpEventQueue();
      return (ctrl: ctrl, fake: fake);
    }

    test('starts single bgfill job on eligible local track and clears on terminal cached event', () async {
      final (:ctrl, :fake) = await startPlayingLocalLong();
      expect(fake.renderCalls.length, 1);
      final call = fake.renderCalls.single;
      expect(call.jobId, startsWith('bgfill_'));
      expect(ctrl.isBackgroundCacheFillActive, isTrue);

      fake.emitMusicEvent(_playingLocalEvent(seq: 3, posMs: 6000));
      await pumpEventQueue();
      expect(fake.renderCalls.length, 1);

      fake.emitMusicEvent(MusicPlaybackEvent(
        productionJobEvent: true, productionJobId: call.jobId, segmentId: call.segmentId,
        presetId: call.presetId, productionJobState: 'cached',
        productionSessionEpoch: call.sessionEpoch, productionCacheCommitted: true, productionProducedMs: 29440,
      ));
      await pumpEventQueue();
      expect([ctrl.isBackgroundCacheFillActive, ctrl.coldIntroState], [false, ColdIntroJobState.idle]);
    });

    test('cancels active bgfill on pause, stop, switch, lockLyric, critical thermal, and deactivate', () async {
      for (final action in ['pause', 'stop', 'switch', 'lock', 'thermal', 'deactivate']) {
        final (:ctrl, :fake) = await startPlayingLocalLong();
        expect(ctrl.isBackgroundCacheFillActive, isTrue, reason: action);
        final prevEpoch = fake.renderCalls.single.sessionEpoch;
        switch (action) {
          case 'pause': await ctrl.togglePlayPause();
          case 'stop': await ctrl.stop();
          case 'switch': await ctrl.selectStation('city_pop');
          case 'lock':
            final d = (await ctrl.saveLyricDraft(title: 'L', rawLyrics: '[verse]\nLocked line'))!;
            await ctrl.lockLyric(d.id, startImmediately: false);
          case 'thermal':
            fake.emitMusicEvent(_playingLocalEvent(seq: 3, posMs: 6000, thermal: 'critical'));
            await pumpEventQueue();
          case 'deactivate': await ctrl.deactivate();
        }
        expect(ctrl.isBackgroundCacheFillActive, isFalse, reason: action);
        expect(fake.cancelCalls.any((c) => c.minSessionEpoch > prevEpoch), isTrue, reason: action);
      }
    });

    test('skips when remaining < 25s, runway >= 180s, cache full, rolling, or BUSY without retry loop', () async {
      expect((await startPlayingLocalLong(durationMs: 96000, positionMs: 80000)).fake.renderCalls, isEmpty);
      expect((await startPlayingLocalLong(durationMs: 180000, positionMs: 5000)).fake.renderCalls, isEmpty);
      expect((await startPlayingLocalLong(extraTracks: List.generate(22, (i) => _cachedTrack(id: 'f_$i', seed: 10 + i)))).fake.renderCalls, isEmpty);
      expect((await startPlayingLocalLong(rolling: true)).fake.renderCalls, isEmpty);

      final (:ctrl, :fake) = await startPlayingLocalLong(renderOk: false);
      for (var seq = 3; seq <= 5; seq++) {
        fake.emitMusicEvent(_playingLocalEvent(seq: seq, posMs: 5000 + seq * 1000));
        await pumpEventQueue();
      }
      expect([fake.renderCalls.length, ctrl.isBackgroundCacheFillActive], [1, false]);
    });
  });
}
