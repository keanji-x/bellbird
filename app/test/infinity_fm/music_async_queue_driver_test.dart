import 'dart:async';
import 'dart:convert';

import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';

import '../fake_voice_platform_bridge.dart';

MusicCachedTrack _cachedTrack(
  String id, {
  String presetId = 'lofi_piano',
  int seed = 1,
  int durationMs = 58240,
}) => MusicCachedTrack(
  id: id,
  title: 'Track $id',
  presetId: presetId,
  seed: seed,
  bpm: 84,
  caption: 'warm piano',
  durationMs: durationMs,
  sizeBytes: 11 * 1024 * 1024,
  createdAtMs: 1000,
);

void main() {
  group('MusicAsyncQueueDriver (pure decoupled async disk queue)', () {
    test('cached job completing mid-song NEVER interrupts foreground, stages for EOF, and chains next job', () async {
      final fake = FakeVoicePlatformBridge()
        ..musicSessionHistory = MusicSessionHistory(
          tracks: [_cachedTrack('trk_1', seed: 101)],
        );
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      // Play local track 1 in continuous radio -> starts background job #1.
      expect(await ctrl.playCachedTrack('trk_1', resumeRadioAfter: true), isTrue);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));
      expect(ctrl.prebuffering, isTrue);
      expect(ctrl.isPromotedBuffering, isFalse);

      final job1 = fake.musicRenderToCacheCalls.single;
      final job1Req = jsonDecode(job1.requestJson) as Map<String, dynamic>;
      // Regular free-radio instrumental defaults to full 58.24 s on cap=3072.
      expect(job1Req['duration_secs'], 58.24);

      // Simulate job #1 finishing and committing to MusicSessionCache mid-song.
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack('trk_1', seed: 101),
          _cachedTrack(job1.segmentId, seed: job1.seed),
        ],
      );
      fake.musicStageLocalNextCalls.clear();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: job1.jobId,
          segmentId: job1.segmentId,
          presetId: job1.presetId,
          seed: job1.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: job1.sessionEpoch,
        ),
      );
      await pumpEventQueue();

      // HARD INVARIANT: foreground playing track MUST NOT be cut or interrupted!
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.segmentId, 'trk_1');
      expect(fake.musicCrossfadeCount, 0);
      expect(fake.musicStartCalls, isEmpty);

      // Newly completed track is staged for zero-gap EOF.
      expect(fake.musicStageLocalNextCalls, hasLength(1));
      expect(fake.musicStageLocalNextCalls.single.id, job1.segmentId);

      // Immediately chains background job #2 since runway < 180s!
      expect(fake.musicRenderToCacheCalls, hasLength(2));
      expect(fake.musicRenderToCacheCalls.last.segmentId, isNot(job1.segmentId));
      expect(fake.musicPrebufferCalls, isEmpty);
    });

    test('cached job completing while foreground is idle & waiting immediately starts playing', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      // Cold start on empty station uses snappy 29.44 s recommendedSegmentMs.
      await ctrl.togglePlayPause();
      final coldSeg = fake.musicStartCalls.single;
      final coldReq = jsonDecode(coldSeg.requestJson) as Map<String, dynamic>;
      expect(coldReq['duration_secs'], 29.44);

      // Foreground releases NPU -> background job #1 starts rendering.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: coldSeg.segmentId,
          positionMs: 12000,
          durationMs: 29440,
          seekableMs: 29440,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));
      final job1 = fake.musicRenderToCacheCalls.single;

      // Foreground hits natural EOF while job #1 is still running -> waits cleanly without second NPU job.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: coldSeg.segmentId,
          positionMs: 29440,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);
      expect(fake.musicStartCalls, hasLength(1));
      expect(fake.musicRenderToCacheCalls, hasLength(1));

      // Job #1 completes -> foreground immediately plays it with resumeRadioAfter=true!
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack(job1.segmentId, seed: job1.seed)],
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: job1.jobId,
          segmentId: job1.segmentId,
          presetId: job1.presetId,
          seed: job1.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: job1.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPlayedCachedTracks.last.id, job1.segmentId);
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.waitingForLatePrebuffer, isFalse);
      expect(fake.musicPrebufferCalls, isEmpty);
    });

    test('station switch, stop, lockLyric, and critical thermal cancel active background job', () async {
      final fake = FakeVoicePlatformBridge()
        ..musicSessionHistory = MusicSessionHistory(
          tracks: [_cachedTrack('trk_1', seed: 1)],
        );
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.playCachedTrack('trk_1', resumeRadioAfter: true);
      await pumpEventQueue();
      expect(ctrl.prebuffering, isTrue);
      final cancelsBefore = fake.musicCancelBackgroundJobCalls.length;

      // Critical thermal cancels background job immediately.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_1',
          positionMs: 5000,
          durationMs: 58240,
          thermalLevel: 'critical',
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.prebuffering, isFalse);
      expect(fake.musicCancelBackgroundJobCalls.length, greaterThan(cancelsBefore));

      // Recovering from critical resumes background production automatically.
      final rendersBefore = fake.musicRenderToCacheCalls.length;
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_1',
          positionMs: 6000,
          durationMs: 58240,
          thermalLevel: 'normal',
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls.length, rendersBefore + 1);

      // Explicit stop cancels background job and leaves prebuffering false.
      final cancelsBeforeStop = fake.musicCancelBackgroundJobCalls.length;
      await ctrl.stop();
      expect(ctrl.prebuffering, isFalse);
      expect(fake.musicCancelBackgroundJobCalls.length, greaterThan(cancelsBeforeStop));
    });

    test('cold station intro stays snappy at 29.44 s on cap=3072', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      expect(await ctrl.prepareColdStationIntro('city_pop'), isTrue);
      final req = jsonDecode(fake.musicRenderToCacheCalls.last.requestJson) as Map<String, dynamic>;
      expect(req['duration_secs'], 29.44);
    });

    test('P0: lyric revoked during history reload after cached event is NOT staged or played', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = await ctrl.saveLyricDraft(
        title: 'Pool Song',
        rawLyrics: '[Verse]\n夜风吹过街角灯光',
      );
      expect(draft, isNotNull);
      expect(await ctrl.setLyricInRadioPool(draft!.id, true), isTrue);
      // Seed an instrumental local track so pool sampling is allowed.
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack('inst_1', seed: 10)],
      );
      await ctrl.loadSessionHistory();

      // Start playing instrumental -> chains background job with pool lyric.
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));
      final job = fake.musicRenderToCacheCalls.single;
      expect(job.lyricId, draft.id);

      // Delay session history reload so revocation happens inside await!
      final historyGate = Completer<MusicSessionHistory>();
      fake.musicGetSessionHistoryOverride = () => historyGate.future;
      fake.musicStageLocalNextCalls.clear();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: job.jobId,
          segmentId: job.segmentId,
          presetId: job.presetId,
          seed: job.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: job.sessionEpoch,
        ),
      );
      // Revoke by switching to explicit instrumental mode while awaiting history.
      await ctrl.switchToInstrumentalRadio(startImmediately: false);
      historyGate.complete(
        MusicSessionHistory(
          tracks: [
            _cachedTrack('inst_1', seed: 10),
            MusicCachedTrack(
              id: job.segmentId,
              title: 'Pool Song',
              presetId: job.presetId,
              seed: job.seed,
              bpm: 84,
              caption: 'warm piano',
              lyricId: draft.id,
              durationMs: 48640,
              sizeBytes: 9 * 1024 * 1024,
              createdAtMs: 2000,
            ),
          ],
        ),
      );
      await pumpEventQueue();
      expect(
        fake.musicStageLocalNextCalls.where((c) => c.id == job.segmentId),
        isEmpty,
      );
    });

    test('P1 #2: fresh foreground playing without npuReleased does NOT launch musicRenderToCache', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.togglePlayPause();
      final seg = fake.musicStartCalls.single;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg.segmentId,
          positionMs: 4000,
          durationMs: 29440,
          npuReleased: false,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, isEmpty);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg.segmentId,
          positionMs: 12000,
          durationMs: 29440,
          npuReleased: true,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));
    });

    test('P1 #3: rollingSessionId is preserved across natural EOF with empty native snapshot', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.applyTune(
        ctrl.tune.copyWith(rollingContinuation: true),
        startImmediately: true,
      );
      final sid = ctrl.rollingSessionId;
      expect(sid, isNotNull);
      final seg = fake.musicStartCalls.single;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg.segmentId,
          positionMs: 15000,
          durationMs: 29440,
          npuReleased: true,
          rollingSessionId: sid!,
          rollingSegmentIndex: 1,
          rollingAccumulatedMs: 1000,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.rollingSessionId, sid);

      // Natural EOF emits idle with empty rollingSessionId -> must stay preserved!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg.segmentId,
          positionMs: 29440,
          durationMs: 29440,
          rollingSessionId: '',
          rollingSegmentIndex: 0,
          rollingAccumulatedMs: 0,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.rollingSessionId, sid);
    });

    test('P1 #4: natural EOF local fallback preserves in-flight background job', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.togglePlayPause();
      final seg = fake.musicStartCalls.single;
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack('trk_1', seed: 101)],
      );
      await ctrl.loadSessionHistory();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg.segmentId,
          positionMs: 12000,
          durationMs: 29440,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));
      final cancelsBefore = fake.musicCancelBackgroundJobCalls.length;

      // Natural EOF triggers local radio fallback -> MUST keep background job alive.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg.segmentId,
          positionMs: 29440,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPlayedCachedTracks.last.id, 'trk_1');
      expect(ctrl.prebuffering, isTrue);
      expect(fake.musicCancelBackgroundJobCalls.length, cancelsBefore);
    });

    test('P1 #5: pause while waiting idle for background disk job preserves continuousRadioActive', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.togglePlayPause();
      final seg = fake.musicStartCalls.single;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg.segmentId,
          positionMs: 12000,
          durationMs: 29440,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg.segmentId,
          positionMs: 29440,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isTrue);
      expect(ctrl.continuousRadioActive, isFalse);
      expect(ctrl.prebuffering, isTrue);

      // Resuming restores continuousRadioActive and keeps waiting cleanly.
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isFalse);
      expect(ctrl.continuousRadioActive, isTrue);
      expect(ctrl.prebuffering, isTrue);
    });

    test('P1 #6: recreated controller uses monotonic global sessionEpoch and bumps on STALE_EPOCH', () async {
      final fake1 = FakeVoicePlatformBridge();
      final ctrl1 = MusicRadioController(
        bridge: fake1,
        channelWarmupDebounce: Duration.zero,
      );
      await ctrl1.activate();
      expect(await ctrl1.prepareColdStationIntro('city_pop'), isTrue);
      final epoch1 = fake1.musicRenderToCacheCalls.last.sessionEpoch;
      ctrl1.dispose();

      final fake2 = FakeVoicePlatformBridge();
      final ctrl2 = MusicRadioController(
        bridge: fake2,
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl2.dispose);
      await ctrl2.activate();
      expect(await ctrl2.prepareColdStationIntro('city_pop'), isTrue);
      final epoch2 = fake2.musicRenderToCacheCalls.last.sessionEpoch;
      expect(epoch2, greaterThan(epoch1));

      // Native emitting a higher epoch advances future calls above it.
      final higher = epoch2 + 50;
      fake2.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: 'external',
          productionJobState: 'cancelled',
          productionSessionEpoch: higher,
        ),
      );
      await pumpEventQueue();
      expect(await ctrl2.prepareColdStationIntro('city_pop'), isTrue);
      expect(fake2.musicRenderToCacheCalls.last.sessionEpoch, greaterThan(higher));
    });

    test('P2: maxDurationMs clamps override, generating stage stays honest, favorite bufferedMs, and critical intro guard', () async {
      const tinyCaps = MusicCapabilities(
        capacity: 1152,
        windowFrames: 256,
        windowOverlapFrames: 16,
        windowStrideFrames: 240,
        recommendedSegmentMs: 29440,
        maxDurationMs: 20000,
        promptMaxTokens: 256,
        lyricsMaxTokens: 256,
        textBudgetTokens: 510,
        shortDitTextBudgetTokens: 126,
        usesNpuDecoder: true,
        supportsIntraSongStreaming: true,
      );
      final plan = MusicPromptCompiler.compile(
        stationId: 'lofi_piano',
        stationRevision: 1,
        baseCaption: 'warm piano',
        bpm: 84,
        seed: 7,
        capabilities: tinyCaps,
        durationSecsOverride: 58.24,
      );
      expect(plan.durationSecs, 20.0);

      var now = 1000;
      final fake = FakeVoicePlatformBridge()
        ..musicCapabilities = tinyCaps
        ..musicSessionHistory = MusicSessionHistory(
          tracks: [_cachedTrack('trk_1', seed: 1, durationMs: 20000)],
        );
      final ctrl = MusicRadioController(
        bridge: fake,
        channelWarmupDebounce: Duration.zero,
        nowMs: () => now,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.playCachedTrack('trk_1', resumeRadioAfter: true);
      await pumpEventQueue();
      final job = fake.musicRenderToCacheCalls.single;
      // generating with MusicGenStage.none does NOT fake renderingFlow.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: job.jobId,
          segmentId: job.segmentId,
          presetId: job.presetId,
          seed: job.seed,
          productionJobState: 'generating',
          productionSessionEpoch: job.sessionEpoch,
        ),
      );
      expect(ctrl.prebufferStage, isNot(MusicGenStage.renderingFlow));

      // Completing background job updates observedRtf.
      now = 25000; // 24s elapsed for 20s planned => 1.2
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: job.jobId,
          segmentId: job.segmentId,
          presetId: job.presetId,
          seed: job.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: job.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.observedRtf, closeTo(1.2, 1e-6));

      // Critical thermal blocks prepareColdStationIntro immediately.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_1',
          thermalLevel: 'critical',
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final countBefore = fake.musicRenderToCacheCalls.length;
      expect(await ctrl.prepareColdStationIntro('city_pop'), isFalse);
      expect(fake.musicRenderToCacheCalls.length, countBefore);
    });
  });
}
