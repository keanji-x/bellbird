import 'dart:async';
import 'dart:convert';

import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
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
    test('cached job completing mid-song NEVER interrupts foreground, stages for EOF, sleeps NPU, and wakes next turn', () async {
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
      // Out of the box, background disk production samples a public built-in
      // starter lyric (rendered 100% to disk before playback, zero stutter).
      expect(
        job1.lyricId,
        isIn([for (final s in LyricDraft.builtInSamples) s.id]),
      );
      expect((job1Req['lyrics'] as String).trim(), isNotEmpty);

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

      // Duty-cycle cooling: after staging job #1, NPU sleeps for the rest of this turn.
      expect(ctrl.prebuffering, isFalse);
      expect(fake.musicRenderToCacheCalls, hasLength(1));

      // Entering the next turn wakes NPU on demand once runway drops below wakeRunwayMs.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: job1.segmentId,
          positionMs: 10000,
          durationMs: 58240,
          seekableMs: 58240,
          activeTrackSource: 'cached',
          playbackInstanceId: 2,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(2));
      expect(fake.musicRenderToCacheCalls.last.segmentId, isNot(job1.segmentId));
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
      expect(fake.musicStartCalls, hasLength(1));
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
          tracks: [
            _cachedTrack(
              'trk_1',
              presetId: 'focus_ambient',
              seed: 1,
              durationMs: 20000,
            ),
          ],
        );
      final ctrl = MusicRadioController(
        bridge: fake,
        channelWarmupDebounce: Duration.zero,
        nowMs: () => now,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();
      await ctrl.selectStation('focus_ambient', startImmediately: false);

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

    test('R3 P0 #1: private lyric in _tune is never reused by background free-radio compilation', () async {
      final fake = FakeVoicePlatformBridge()
        ..musicSessionHistory = MusicSessionHistory(
          tracks: [_cachedTrack('inst_1', seed: 10)],
        );
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final privateDraft = (await ctrl.saveLyricDraft(
        title: 'Private Poster',
        rawLyrics: '[Verse]\nOnly for private singing',
      ))!;
      expect(privateDraft.inRadioPool, isFalse);

      // Simulate vocal poster imported into _tune in radio mode with inRadioPool = false.
      await ctrl.applyTune(
        ctrl.tune.copyWith(
          customLyrics: privateDraft.rawLyrics,
          activeLyricId: privateDraft.id,
        ),
        startImmediately: false,
      );
      expect(ctrl.playbackMode, MusicPlaybackMode.radio);
      expect(ctrl.tune.activeLyricId, privateDraft.id);

      expect(await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true), isTrue);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));
      final bgJob = fake.musicRenderToCacheCalls.single;
      final bgReq = jsonDecode(bgJob.requestJson) as Map<String, dynamic>;
      expect(bgJob.lyricId, isNot(privateDraft.id));
      expect(
        (bgReq['lyrics'] as String? ?? ''),
        isNot(contains('Only for private singing')),
      );
    });

    test('R3 P0 #2: revoking staged background track sends clear sentinel to native even while paused', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = (await ctrl.saveLyricDraft(
        title: 'Pool Song',
        rawLyrics: '[Verse]\n夜风吹过街角灯光',
      ))!;
      expect(await ctrl.setLyricInRadioPool(draft.id, true), isTrue);
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack('inst_1', seed: 10)],
      );
      await ctrl.loadSessionHistory();

      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      final job = fake.musicRenderToCacheCalls.single;
      expect(job.lyricId, draft.id);

      // Stage completed vocal track B while A is playing, then pause A.
      fake.musicSessionHistory = MusicSessionHistory(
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
      );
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
      await pumpEventQueue();
      expect(fake.musicStageLocalNextCalls.last.id, job.segmentId);

      // Simulate native confirming staged replay ready, then user pauses A.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: 'inst_1',
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: job.segmentId,
          stagedReplayGen: 1,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();

      // Revoking lyric sends empty-id clear sentinel to invalidate native stagedReplayNext.
      fake.musicStageLocalNextCalls.clear();
      expect(await ctrl.setLyricInRadioPool(draft.id, false), isTrue);
      await pumpEventQueue();
      expect(
        fake.musicStageLocalNextCalls.any(
          (c) => c.id.isEmpty && c.source.isEmpty && c.presetId.isEmpty,
        ),
        isTrue,
      );
    });

    test('R3 P1 #2: pause during EOF wait -> B completes while paused -> resume plays B and continues radio', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.togglePlayPause();
      final segA = fake.musicStartCalls.single;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA.segmentId,
          positionMs: 12000,
          durationMs: 29440,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final jobB = fake.musicRenderToCacheCalls.single;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segA.segmentId,
          positionMs: 29440,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // User pauses while waiting for B.
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isTrue);

      // B completes while still paused.
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack(jobB.segmentId, seed: jobB.seed, durationMs: 29440)],
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobB.jobId,
          segmentId: jobB.segmentId,
          presetId: jobB.presetId,
          seed: jobB.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: jobB.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.bufferingPaused, isTrue);

      // Even a subsequent idle snapshot while B is ready/staged keeps bufferingPaused intact.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segA.segmentId,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.bufferingPaused, isTrue);

      // Resuming plays B immediately and continues endless radio.
      await ctrl.togglePlayPause();
      await pumpEventQueue();
      expect(fake.musicPlayedCachedTracks.last.id, jobB.segmentId);
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.continuousRadioActive, isTrue);
    });

    test('R3 P1 #3: EOF during loadSessionHistory await keeps isProducing true, and revocation at idle restarts production', () async {
      // (a) A hits EOF during loadSessionHistory await -> no duplicate foreground NPU start; B plays on settle.
      final fakeA = FakeVoicePlatformBridge();
      final ctrlA = MusicRadioController(
        bridge: fakeA,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrlA.dispose);
      await ctrlA.activate();

      await ctrlA.togglePlayPause();
      final segA = fakeA.musicStartCalls.single;
      fakeA.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA.segmentId,
          positionMs: 12000,
          durationMs: 29440,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final jobB = fakeA.musicRenderToCacheCalls.single;

      final gateA = Completer<MusicSessionHistory>();
      fakeA.musicGetSessionHistoryOverride = () => gateA.future;
      fakeA.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobB.jobId,
          segmentId: jobB.segmentId,
          presetId: jobB.presetId,
          seed: jobB.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: jobB.sessionEpoch,
        ),
      );
      expect(ctrlA.prebuffering, isTrue);

      fakeA.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segA.segmentId,
          positionMs: 29440,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(fakeA.musicStartCalls, hasLength(1));

      gateA.complete(
        MusicSessionHistory(tracks: [_cachedTrack(jobB.segmentId, seed: jobB.seed)]),
      );
      await pumpEventQueue();
      expect(fakeA.musicPlayedCachedTracks.last.id, jobB.segmentId);

      // (b) B is revoked while A is idle during loadSessionHistory await -> immediately calls ensureProducing().
      final fakeB = FakeVoicePlatformBridge();
      final ctrlB = MusicRadioController(
        bridge: fakeB,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrlB.dispose);
      await ctrlB.activate();

      final draft = (await ctrlB.saveLyricDraft(
        title: 'Revoke At Idle',
        rawLyrics: '[Verse]\n夜色慢慢铺满窗台',
      ))!;
      expect(await ctrlB.setLyricInRadioPool(draft.id, true), isTrue);
      fakeB.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack('inst_b', seed: 10)],
      );
      await ctrlB.loadSessionHistory();

      await ctrlB.playCachedTrack('inst_b', resumeRadioAfter: true);
      await pumpEventQueue();
      final jobRev = fakeB.musicRenderToCacheCalls.single;
      expect(jobRev.lyricId, draft.id);

      fakeB.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'inst_b',
          positionMs: 58240,
          durationMs: 58240,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();

      final gateB = Completer<MusicSessionHistory>();
      fakeB.musicGetSessionHistoryOverride = () => gateB.future;
      fakeB.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobRev.jobId,
          segmentId: jobRev.segmentId,
          presetId: jobRev.presetId,
          seed: jobRev.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: jobRev.sessionEpoch,
        ),
      );
      // Revoke draft while awaiting history reload (leaving epoch intact).
      await ctrlB.deleteLyricDraft(draft.id);
      gateB.complete(const MusicSessionHistory());
      await pumpEventQueue();

      // Must NOT strand idle with no job!
      expect(fakeB.musicRenderToCacheCalls.length, greaterThanOrEqualTo(2));
      expect(ctrlB.prebuffering, isTrue);
    });

    test('R3 P2 #1: real background stage/current/total progress updates and productionProducedMs drives observedRtf', () async {
      var now = 1000;
      final fake = FakeVoicePlatformBridge()
        ..musicSessionHistory = MusicSessionHistory(
          tracks: [_cachedTrack('trk_1', seed: 1, durationMs: 58240)],
        );
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
        nowMs: () => now,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.playCachedTrack('trk_1', resumeRadioAfter: true);
      await pumpEventQueue();
      final job = fake.musicRenderToCacheCalls.single;

      fake.emitMusicEvent(
        MusicPlaybackEvent.fromMap({
          'productionJobEvent': true,
          'productionJobId': job.jobId,
          'segmentId': job.segmentId,
          'presetId': job.presetId,
          'seed': job.seed,
          'productionJobState': 'generating',
          'productionSessionEpoch': job.sessionEpoch,
          'stage': 'rendering_flow',
          'stageCurrent': 7,
          'stageTotal': 18,
        }),
      );
      await pumpEventQueue();
      expect(ctrl.prebufferStage, MusicGenStage.renderingFlow);
      expect(ctrl.prebufferStageCurrent, 7);
      expect(ctrl.prebufferStageTotal, 18);

      // Actual produced duration (25s) differs from planned (58.24s) -> RTF uses 25s!
      now = 31000; // 30s elapsed / 25s produced = 1.2
      fake.emitMusicEvent(
        MusicPlaybackEvent.fromMap({
          'productionJobEvent': true,
          'productionJobId': job.jobId,
          'segmentId': job.segmentId,
          'presetId': job.presetId,
          'seed': job.seed,
          'productionJobState': 'cached',
          'productionCacheCommitted': true,
          'productionProducedMs': 25000,
          'productionSessionEpoch': job.sessionEpoch,
        }),
      );
      await pumpEventQueue();
      expect(ctrl.observedRtf, closeTo(1.2, 1e-6));
    });

    test('R4 P0: automatic local WAV replay never picks private or revoked vocal tracks even when _tune has private lyrics', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final priv = (await ctrl.saveLyricDraft(
        title: 'Private Vocal',
        rawLyrics: '[Verse]\nOnly private draft line',
      ))!;
      expect(priv.inRadioPool, isFalse);

      // Put private lyric in _tune in free-radio mode, with only a private cached vocal track on this station.
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'priv_vocal_1',
            title: 'Private Vocal',
            presetId: 'lofi_piano',
            seed: 9,
            bpm: 84,
            caption: 'warm piano',
            lyricId: priv.id,
            isVocal: true,
            durationMs: 48640,
            sizeBytes: 9 * 1024 * 1024,
            createdAtMs: 1000,
          ),
        ],
      );
      await ctrl.loadSessionHistory();
      await ctrl.applyTune(
        ctrl.tune.copyWith(customLyrics: priv.rawLyrics, activeLyricId: priv.id),
        startImmediately: false,
      );
      expect(ctrl.playbackMode, MusicPlaybackMode.radio);

      // Automatic staging on togglePlayPause MUST skip private vocal track and start fresh generation.
      await ctrl.togglePlayPause();
      expect(fake.musicPlayedCachedTracks, isEmpty);
      expect(fake.musicStartCalls, hasLength(1));

      // Under critical thermal with only private vocal cached, pausedWaitingCooldown MUST be true (0 eligible tracks).
      await ctrl.stop();
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          thermalLevel: 'critical',
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.pausedWaitingCooldown, isTrue);

      // Promoting draft into pool makes the cached vocal track eligible for automatic free-radio replay.
      expect(await ctrl.setLyricInRadioPool(priv.id, true), isTrue);
      expect(ctrl.pausedWaitingCooldown, isFalse);
    });

    test('R4 P1 #2: pausing while loadSessionHistory awaits after B cached keeps B and resumes into B', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      await ctrl.togglePlayPause();
      final segA = fake.musicStartCalls.single;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA.segmentId,
          positionMs: 12000,
          durationMs: 29440,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final jobB = fake.musicRenderToCacheCalls.single;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segA.segmentId,
          positionMs: 29440,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      final historyGate = Completer<MusicSessionHistory>();
      fake.musicGetSessionHistoryOverride = () => historyGate.future;
      final completedHistory = MusicSessionHistory(
        tracks: [_cachedTrack(jobB.segmentId, seed: jobB.seed, durationMs: 29440)],
      );
      fake.musicSessionHistory = completedHistory;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobB.jobId,
          segmentId: jobB.segmentId,
          presetId: jobB.presetId,
          seed: jobB.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: jobB.sessionEpoch,
        ),
      );
      await pumpEventQueue(); // Enter await loadSessionHistory(expectedSessionEpoch: epoch).

      // Pause bumps _opGen while loadSessionHistory is awaiting (same station/sessionEpoch).
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isTrue);

      historyGate.complete(completedHistory);
      await pumpEventQueue();
      expect(ctrl.recentTracks.any((t) => t.id == jobB.segmentId), isTrue);

      // Resume plays B immediately without starting a fresh foreground regeneration!
      final startsBefore = fake.musicStartCalls.length;
      await ctrl.togglePlayPause();
      await pumpEventQueue();
      expect(fake.musicPlayedCachedTracks.last.id, jobB.segmentId);
      expect(fake.musicStartCalls.length, startsBefore);
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.continuousRadioActive, isTrue);
    });

    test('R4 P1 #3: revoking in-flight vocal B before cached while A is idle at EOF immediately reschedules', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = (await ctrl.saveLyricDraft(
        title: 'Revoke In Flight',
        rawLyrics: '[Verse]\n夜风吹过街角灯光',
      ))!;
      expect(await ctrl.setLyricInRadioPool(draft.id, true), isTrue);
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack('inst_1', seed: 10)],
      );
      await ctrl.loadSessionHistory();

      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      final jobB = fake.musicRenderToCacheCalls.single;
      expect(jobB.lyricId, draft.id);

      // A finishes at EOF while vocal B is still generating.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'inst_1',
          positionMs: 58240,
          durationMs: 58240,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // Revoke B's lyric BEFORE cached -> cancels B and immediately launches replacement job C (instrumental).
      expect(await ctrl.setLyricInRadioPool(draft.id, false), isTrue);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls.length, 2);
      final jobC = fake.musicRenderToCacheCalls.last;
      expect(jobC.segmentId, isNot(jobB.segmentId));
      expect(jobC.lyricId, isNull);
      expect(ctrl.prebuffering, isTrue);
    });

    test('R2 P1 #2: remote play during committing window waits and plays B with 0 new NPU starts', () async {
      final fake = FakeVoicePlatformBridge();
      final historyBarrier = Completer<MusicSessionHistory>();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      // Seed A locally so background job B starts immediately.
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack('trk_a', seed: 1)],
      );
      await ctrl.loadSessionHistory();
      await ctrl.playCachedTrack('trk_a', resumeRadioAfter: true);
      await pumpEventQueue();
      final jobB = fake.musicRenderToCacheCalls.single;
      fake.musicStartCalls.clear();

      // A hits EOF and user pauses while B is running -> bufferingPaused.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_a',
          positionMs: 58240,
          durationMs: 58240,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isTrue);

      // Hold history reload inside committing window right as B emits cached.
      fake.musicGetSessionHistoryOverride = () => historyBarrier.future;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobB.jobId,
          segmentId: jobB.segmentId,
          presetId: jobB.presetId,
          seed: jobB.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: jobB.sessionEpoch,
        ),
      );
      await pumpEventQueue();

      // Remote play arrives while B is committing (native saw no activeJob -> remoteHandled=false).
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_a',
          remoteAction: 'play',
          remoteActionSeq: 1,
          remoteHandled: false,
          bufferingPaused: false,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls, isEmpty);

      // History reload finishes -> B is played directly with 0 new NPU foreground starts!
      final readyHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack(jobB.segmentId, seed: jobB.seed),
          _cachedTrack('trk_a', seed: 1),
        ],
      );
      fake.musicSessionHistory = readyHistory;
      historyBarrier.complete(readyHistory);
      await pumpEventQueue();
      expect(fake.musicStartCalls, isEmpty);
      expect(fake.musicPlayedCachedTracks.last.id, jobB.segmentId);
    });

    test('R2 P1 #2: remote play during stagedReplayLoading waits and plays B with 0 new NPU starts', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack('trk_a', seed: 1)],
      );
      await ctrl.loadSessionHistory();
      await ctrl.playCachedTrack('trk_a', resumeRadioAfter: true);
      await pumpEventQueue();
      final jobB = fake.musicRenderToCacheCalls.single;
      fake.musicStartCalls.clear();

      // A hits EOF and user pauses -> bufferingPaused.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_a',
          positionMs: 58240,
          durationMs: 58240,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isTrue);

      // B caches and enters stagedReplayState = loading (pausedReadySegmentId = B).
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack(jobB.segmentId, seed: jobB.seed),
          _cachedTrack('trk_a', seed: 1),
        ],
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobB.jobId,
          segmentId: jobB.segmentId,
          presetId: jobB.presetId,
          seed: jobB.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: jobB.sessionEpoch,
        ),
      );
      await pumpEventQueue();

      // Native reports stagedReplayState='loading' + remote play with remoteHandled=false.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_a',
          stagedReplayState: 'loading',
          stagedReplayTrackId: jobB.segmentId,
          remoteAction: 'play',
          remoteActionSeq: 2,
          remoteHandled: false,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls, isEmpty);
      expect(fake.musicPlayedCachedTracks.last.id, jobB.segmentId);
    });

    test('R3 P1-2: remote play before cached (remoteHandled=true) plays B immediately on cached with 0 new NPU starts', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack('trk_a', seed: 1)],
      );
      await ctrl.loadSessionHistory();
      await ctrl.playCachedTrack('trk_a', resumeRadioAfter: true);
      await pumpEventQueue();
      final jobB = fake.musicRenderToCacheCalls.single;
      fake.musicStartCalls.clear();

      // A hits EOF and user pauses while B is STILL producing (not yet cached).
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_a',
          positionMs: 58240,
          durationMs: 58240,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isTrue);

      // Bluetooth/remote Play arrives BEFORE cached with remoteHandled=true, state=idle.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_a',
          remoteAction: 'play',
          remoteActionSeq: 1,
          remoteHandled: true,
          bufferingPaused: false,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.generating);
      expect(fake.musicStartCalls, isEmpty);

      // Now B finishes caching -> MUST play B directly with 0 new NPU starts!
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack(jobB.segmentId, seed: jobB.seed),
          _cachedTrack('trk_a', seed: 1),
        ],
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobB.jobId,
          segmentId: jobB.segmentId,
          presetId: jobB.presetId,
          seed: jobB.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: jobB.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls, isEmpty);
      expect(fake.musicPlayedCachedTracks.last.id, jobB.segmentId);
    });

    test('R3 P1-2: remote play before job failure/cancel (remoteHandled=true) recovers cleanly without hanging in generating', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack('trk_a', seed: 1)],
      );
      await ctrl.loadSessionHistory();
      await ctrl.playCachedTrack('trk_a', resumeRadioAfter: true);
      await pumpEventQueue();
      final jobB = fake.musicRenderToCacheCalls.single;
      fake.musicStartCalls.clear();

      // A hits EOF and user pauses while B is still producing.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_a',
          positionMs: 58240,
          durationMs: 58240,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isTrue);

      // Remote Play arrives before B fails.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_a',
          remoteAction: 'play',
          remoteActionSeq: 1,
          remoteHandled: true,
          bufferingPaused: false,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.generating);

      // Case 1: B fails -> recovers via foreground fallback (not stuck silently in generating!).
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobB.jobId,
          segmentId: jobB.segmentId,
          presetId: jobB.presetId,
          seed: jobB.seed,
          productionJobState: 'failed',
          error: 'DECODE_ERROR',
          productionSessionEpoch: jobB.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls, hasLength(1));

      // Case 2: Cancelled while waiting in generating -> cleanly returns to idle.
      fake.musicStartCalls.clear();
      await ctrl.playCachedTrack('trk_a', resumeRadioAfter: true);
      await pumpEventQueue();
      final jobC = fake.musicRenderToCacheCalls.last;
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_a',
          positionMs: 58240,
          durationMs: 58240,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      await ctrl.togglePlayPause();
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_a',
          remoteAction: 'play',
          remoteActionSeq: 2,
          remoteHandled: true,
          bufferingPaused: false,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.generating);
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobC.jobId,
          segmentId: jobC.segmentId,
          presetId: jobC.presetId,
          seed: jobC.seed,
          productionJobState: 'cancelled',
          reason: 'thermal_critical',
          productionSessionEpoch: jobC.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.idle);
    });

    test('R3 P1: revoking or deleting vocal B during remote-resume wait restores idle, ignores stale cancel, and plays replacement C', () async {
      for (final deleteDraft in [false, true]) {
        final fake = FakeVoicePlatformBridge();
        final ctrl = MusicRadioController(
          bridge: fake,
          scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: 'Revoke During Remote Wait',
          rawLyrics: '[Verse]\n夜风吹过街角灯光',
        ))!;
        expect(await ctrl.setLyricInRadioPool(draft.id, true), isTrue);
        fake.musicSessionHistory = MusicSessionHistory(
          tracks: [_cachedTrack('inst_1', seed: 10)],
        );
        await ctrl.loadSessionHistory();

        await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
        await pumpEventQueue();
        final jobB = fake.musicRenderToCacheCalls.single;
        expect(jobB.lyricId, draft.id);
        fake.musicPlayedCachedTracks.clear();

        // A reaches EOF while vocal B is still in flight; user pauses, then remote Play arrives.
        fake.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: 'inst_1',
            positionMs: 58240,
            durationMs: 58240,
            eventSeq: 1,
          ),
        );
        await pumpEventQueue();
        await ctrl.togglePlayPause();
        expect(ctrl.bufferingPaused, isTrue);

        fake.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: 'inst_1',
            remoteAction: 'play',
            remoteActionSeq: 1,
            remoteHandled: true,
            bufferingPaused: false,
            eventSeq: 2,
          ),
        );
        await pumpEventQueue();
        expect(ctrl.state, MusicPlaybackState.generating);

        // Revoke or delete B's lyric while remote-resume is waiting on B.
        if (deleteDraft) {
          expect(await ctrl.deleteLyricDraft(draft.id), isTrue);
        } else {
          expect(await ctrl.setLyricInRadioPool(draft.id, false), isTrue);
        }
        await pumpEventQueue();

        // Immediately BEFORE stale cancelled receipt arrives: state is already idle
        // and B was explicitly cancelled with bumped sessionEpoch.
        expect(ctrl.state, MusicPlaybackState.idle);
        expect(fake.musicCancelBackgroundJobCalls, isNotEmpty);
        expect(fake.musicCancelBackgroundJobCalls.last.jobId, jobB.jobId);
        expect(
          fake.musicCancelBackgroundJobCalls.last.minSessionEpoch,
          greaterThan(jobB.sessionEpoch),
        );

        // Stale cancelled receipt for B arrives (filtered by bumped epoch) -> MUST NOT stay stuck in generating.
        fake.emitMusicEvent(
          MusicPlaybackEvent(
            productionJobEvent: true,
            productionJobId: jobB.jobId,
            segmentId: jobB.segmentId,
            presetId: jobB.presetId,
            seed: jobB.seed,
            productionJobState: 'cancelled',
            reason: 'lyric_revoked',
            productionSessionEpoch: jobB.sessionEpoch,
          ),
        );
        await pumpEventQueue();

        expect(ctrl.state, MusicPlaybackState.idle);
        expect(fake.musicRenderToCacheCalls.length, 2);
        final jobC = fake.musicRenderToCacheCalls.last;
        expect(jobC.segmentId, isNot(jobB.segmentId));
        expect(jobC.lyricId, isNull);

        // Replacement job C finishes caching -> MUST play C directly and never play revoked B.
        fake.musicSessionHistory = MusicSessionHistory(
          tracks: [
            _cachedTrack(jobC.segmentId, seed: jobC.seed),
            _cachedTrack('inst_1', seed: 10),
          ],
        );
        fake.emitMusicEvent(
          MusicPlaybackEvent(
            productionJobEvent: true,
            productionJobId: jobC.jobId,
            segmentId: jobC.segmentId,
            presetId: jobC.presetId,
            seed: jobC.seed,
            productionJobState: 'cached',
            productionCacheCommitted: true,
            productionSessionEpoch: jobC.sessionEpoch,
          ),
        );
        await pumpEventQueue();
        expect(
          fake.musicPlayedCachedTracks.map((t) => t.id),
          isNot(contains(jobB.segmentId)),
        );
        expect(fake.musicPlayedCachedTracks.last.id, jobC.segmentId);
      }
    });

    test('R3 P1: revoking vocal B during cached history await while remote-resume waits restores idle and plays replacement C', () async {
      final fake = FakeVoicePlatformBridge();
      final historyBarrier = Completer<MusicSessionHistory>();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = (await ctrl.saveLyricDraft(
        title: 'Revoke During History Await',
        rawLyrics: '[Verse]\n雨落在窗台微光里',
      ))!;
      expect(await ctrl.setLyricInRadioPool(draft.id, true), isTrue);
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack('inst_1', seed: 10)],
      );
      await ctrl.loadSessionHistory();

      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      final jobB = fake.musicRenderToCacheCalls.single;
      expect(jobB.lyricId, draft.id);
      fake.musicPlayedCachedTracks.clear();

      // A EOF -> pause -> remote Play -> enters remote-resume wait (generating).
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'inst_1',
          positionMs: 58240,
          durationMs: 58240,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      await ctrl.togglePlayPause();
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'inst_1',
          remoteAction: 'play',
          remoteActionSeq: 1,
          remoteHandled: true,
          bufferingPaused: false,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.generating);

      // B emits cached and suspends on history reload.
      fake.musicGetSessionHistoryOverride = () => historyBarrier.future;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobB.jobId,
          segmentId: jobB.segmentId,
          presetId: jobB.presetId,
          seed: jobB.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: jobB.sessionEpoch,
        ),
      );
      await pumpEventQueue();

      // Revoke B's lyric WHILE loadSessionHistory is awaiting.
      expect(await ctrl.setLyricInRadioPool(draft.id, false), isTrue);

      // Release history barrier -> B is rejected, state returns to idle, replacement job C starts!
      final updatedHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: jobB.segmentId,
            title: 'Revoked Vocal B',
            presetId: 'lofi_piano',
            seed: jobB.seed,
            bpm: 84,
            caption: 'warm piano',
            durationMs: 58240,
            sizeBytes: 11 * 1024 * 1024,
            createdAtMs: 1700000001000,
            lyricId: draft.id,
          ),
          _cachedTrack('inst_1', seed: 10),
        ],
      );
      fake.musicGetSessionHistoryOverride = null;
      fake.musicSessionHistory = updatedHistory;
      historyBarrier.complete(updatedHistory);
      await pumpEventQueue();

      expect(ctrl.state, MusicPlaybackState.idle);
      expect(
        fake.musicPlayedCachedTracks.map((t) => t.id),
        isNot(contains(jobB.segmentId)),
      );
      expect(fake.musicRenderToCacheCalls.length, 2);
      final jobC = fake.musicRenderToCacheCalls.last;
      expect(jobC.segmentId, isNot(jobB.segmentId));
      expect(jobC.lyricId, isNull);

      // Replacement job C finishes caching -> plays C immediately!
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack(jobC.segmentId, seed: jobC.seed),
          _cachedTrack('inst_1', seed: 10),
        ],
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobC.jobId,
          segmentId: jobC.segmentId,
          presetId: jobC.presetId,
          seed: jobC.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: jobC.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPlayedCachedTracks.last.id, jobC.segmentId);
    });

    test('R4 P2: real normal->critical->normal thermal transition during remote-resume wait resets idle, cancels B, enters cooldown, and recovers on normal', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      // Start fresh foreground A (no local cached tracks exist on this station).
      await ctrl.togglePlayPause();
      await pumpEventQueue();
      final segA = fake.musicStartCalls.single.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          positionMs: 10000,
          durationMs: 29440,
          npuReleased: true,
          thermalLevel: 'normal',
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final jobB = fake.musicRenderToCacheCalls.single;
      fake.musicCancelBackgroundJobCalls.clear();

      // A reaches EOF while B is still in flight; user pauses, then remote Play enters generating wait.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segA,
          positionMs: 29440,
          durationMs: 29440,
          thermalLevel: 'normal',
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      await ctrl.togglePlayPause();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segA,
          remoteAction: 'play',
          remoteActionSeq: 1,
          remoteHandled: true,
          bufferingPaused: false,
          thermalLevel: 'normal',
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.generating);

      // Real thermal transition normal -> critical while waiting in generating!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segA,
          thermalLevel: 'critical',
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();

      // Immediately resets to idle, enters pausedWaitingCooldown, cancels B with bumped epoch, 0 new jobs.
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.pausedWaitingCooldown, isTrue);
      expect(fake.musicCancelBackgroundJobCalls, hasLength(1));
      expect(fake.musicCancelBackgroundJobCalls.single.jobId, jobB.jobId);
      expect(
        fake.musicCancelBackgroundJobCalls.single.minSessionEpoch,
        greaterThan(jobB.sessionEpoch),
      );
      expect(fake.musicRenderToCacheCalls, hasLength(1));

      // Stale cancelled receipt for B is ignored without clobbering cooldown wait.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobB.jobId,
          segmentId: jobB.segmentId,
          presetId: jobB.presetId,
          seed: jobB.seed,
          productionJobState: 'cancelled',
          reason: 'thermal_critical',
          productionSessionEpoch: jobB.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.pausedWaitingCooldown, isTrue);
      expect(fake.musicRenderToCacheCalls, hasLength(1));

      // Thermal cools back down critical -> normal -> automatically resumes production and plays C!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segA,
          thermalLevel: 'normal',
          eventSeq: 5,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.pausedWaitingCooldown, isFalse);
      expect(fake.musicRenderToCacheCalls, hasLength(2));
      final jobC = fake.musicRenderToCacheCalls.last;
      expect(jobC.segmentId, isNot(jobB.segmentId));

      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack(jobC.segmentId, seed: jobC.seed)],
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: jobC.jobId,
          segmentId: jobC.segmentId,
          presetId: jobC.presetId,
          seed: jobC.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: jobC.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPlayedCachedTracks.last.id, jobC.segmentId);
    });

    test('L1 R2 P1: cached -> loading -> ready -> 25 same-turn progress ticks NEVER restart NPU until next turn', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack('trk_1', seed: 1, durationMs: 29440),
          _cachedTrack('trk_2', seed: 2, durationMs: 29440),
        ],
      );
      await ctrl.loadSessionHistory();
      await ctrl.playCachedTrack('trk_1', resumeRadioAfter: true);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));
      final job1 = fake.musicRenderToCacheCalls.single;

      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack('trk_1', seed: 1, durationMs: 29440),
          _cachedTrack('trk_2', seed: 2, durationMs: 29440),
          _cachedTrack(job1.segmentId, seed: job1.seed, durationMs: 29440),
        ],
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
      expect(fake.musicRenderToCacheCalls, hasLength(1));

      // 25 consecutive 120ms progress ticks in the SAME turn MUST NOT restart NPU.
      for (var i = 1; i <= 25; i++) {
        fake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: 'trk_1',
            positionMs: 19440 + i * 120,
            durationMs: 29440,
            seekableMs: 29440,
            activeTrackSource: 'cached',
            stagedReplayReady: i >= 5,
            stagedReplayGen: 1,
            stagedReplayState: i < 5 ? 'loading' : 'ready',
            stagedReplayTrackId: job1.segmentId,
            thermalLevel: 'moderate',
            playbackInstanceId: 1,
            eventSeq: i,
          ),
        );
      }
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));
      expect(ctrl.prebuffering, isFalse);

      // Next turn via EOF handoff wakes NPU on demand.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: job1.segmentId,
          positionMs: 1000,
          durationMs: 29440,
          seekableMs: 29440,
          activeTrackSource: 'cached',
          stagedReplayState: 'idle',
          stagedReplayHandoff: true,
          thermalLevel: 'moderate',
          playbackInstanceId: 2,
          eventSeq: 26,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(2));
    });

    test('L1 R2 P1: local replay sleep decision stays single-shot across repeated progress ticks', () async {
      final fake = FakeVoicePlatformBridge();
      var rollCount = 0;
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(
          nextRandom01: () => (rollCount++) == 0 ? 0.99 : 0.01,
        ),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack('trk_1', seed: 1, durationMs: 29440),
          _cachedTrack('trk_2', seed: 2, durationMs: 29440),
          _cachedTrack('trk_3', seed: 3, durationMs: 29440),
        ],
      );
      await ctrl.loadSessionHistory();
      await ctrl.playCachedTrack('trk_1', resumeRadioAfter: true);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, isEmpty);

      for (var i = 1; i <= 20; i++) {
        fake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: 'trk_1',
            positionMs: 18000 + i * 120,
            durationMs: 29440,
            seekableMs: 29440,
            activeTrackSource: 'cached',
            thermalLevel: 'moderate',
            playbackInstanceId: 1,
            eventSeq: i,
          ),
        );
      }
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, isEmpty);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_2',
          positionMs: 1000,
          durationMs: 29440,
          seekableMs: 29440,
          activeTrackSource: 'cached',
          thermalLevel: 'moderate',
          playbackInstanceId: 2,
          eventSeq: 21,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));
    });

    test('L1 R2 P2: steady-state interlude expansion is retired while cold interlude bootstrap remains active', () {
      final scheduler = EndlessRadioScheduler(nextRandom01: () => 0.01);
      final existingCatalog = [
        const RadioCatalogTrack(
          id: 'inst_1',
          canonicalId: 'cid_inst_1',
          source: RadioSlotSource.cached,
          presetId: 'lofi_piano',
          seed: 1,
          durationMs: 29440,
        ),
      ];
      const ctx = RadioSchedulerContext(
        presetId: 'lofi_piano',
        wantVocal: false,
        thermalLevel: 'normal',
        recentCanonicalIds: ['cid_inst_1'],
        consecutiveReplayCount: 0,
        consecutiveFreshCount: 0,
      );
      final warmRunway = EndlessRadioScheduler.computeRunway(
        catalog: existingCatalog,
        presetId: 'lofi_piano',
        remainingCurrentMs: 40000,
        queuedLocalDurationMs: 30000,
        hasPendingTransition: true,
        thermalLevel: 'normal',
      );
      expect(
        scheduler.evaluateRunway(ctx: ctx, catalog: existingCatalog, runway: warmRunway).shouldBuildInterlude,
        isFalse,
      );
      final highRunwayNoLocal = EndlessRadioScheduler.computeRunway(
        catalog: existingCatalog,
        presetId: 'lofi_piano',
        remainingCurrentMs: 130000,
        queuedLocalDurationMs: 0,
        thermalLevel: 'normal',
      );
      expect(
        scheduler
            .evaluateRunway(
              ctx: ctx,
              catalog: existingCatalog,
              runway: highRunwayNoLocal,
            )
            .shouldBuildInterlude,
        isFalse,
      );

      final coldRunway = EndlessRadioScheduler.computeRunway(
        catalog: const [],
        presetId: 'lofi_piano',
        remainingCurrentMs: 20000,
        queuedLocalDurationMs: 0,
        thermalLevel: 'normal',
      );
      final coldDecision = scheduler.evaluateRunway(
        ctx: const RadioSchedulerContext(
          presetId: 'lofi_piano',
          wantVocal: false,
          thermalLevel: 'normal',
        ),
        catalog: const [],
        runway: coldRunway,
      );
      expect(coldDecision.shouldSleepNpu, isFalse);
      expect(coldDecision.shouldBuildInterlude, isTrue);
    });

    test('L1 R3 P1 #1: default 58.24s cached tracks do not trap subsequent turns in sleepCool forever-replay', () async {
      final fake = FakeVoicePlatformBridge();
      var rollCount = 0;
      final ctrl = MusicRadioController(
        bridge: fake,
        // Turn 1 picks local replay (0.99); subsequent turns roll fresh (0.10 < 0.20).
        scheduler: EndlessRadioScheduler(
          nextRandom01: () => (rollCount++) == 0 ? 0.99 : 0.10,
        ),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack('trk_1', seed: 1, durationMs: 58240),
          _cachedTrack('trk_2', seed: 2, durationMs: 58240),
        ],
      );
      await ctrl.loadSessionHistory();
      await ctrl.playCachedTrack('trk_1', resumeRadioAfter: true);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, isEmpty);

      // Same-turn ticks on 58.24s track stay quiet.
      for (var i = 1; i <= 10; i++) {
        fake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: 'trk_1',
            positionMs: 1500 + i * 120,
            durationMs: 58240,
            seekableMs: 58240,
            activeTrackSource: 'cached',
            stagedReplayReady: true,
            stagedReplayState: 'ready',
            stagedReplaySource: 'cached',
            stagedReplayTrackId: 'trk_2',
            stagedReplayGen: 1,
            thermalLevel: 'moderate',
            playbackInstanceId: 1,
            eventSeq: i,
          ),
        );
      }
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, isEmpty);

      // Next turn hands off to trk_2 (58.24s, remaining=56.74s): MUST NOT be trapped by sleepCool.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_2',
          positionMs: 1500,
          durationMs: 58240,
          seekableMs: 58240,
          activeTrackSource: 'cached',
          stagedReplayState: 'idle',
          stagedReplayHandoff: true,
          thermalLevel: 'moderate',
          playbackInstanceId: 2,
          eventSeq: 11,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));
    });

    test('L1 R3 P1 #2: revoking sole ready staged vocal track immediately reschedules fresh production', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = (await ctrl.saveLyricDraft(
        title: 'Sole Staged Vocal',
        rawLyrics: '[Verse]\n夜风吹过街角灯光',
      ))!;
      expect(await ctrl.setLyricInRadioPool(draft.id, true), isTrue);
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [_cachedTrack('inst_1', seed: 10, durationMs: 58240)],
      );
      await ctrl.loadSessionHistory();

      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      final job1 = fake.musicRenderToCacheCalls.single;
      expect(job1.lyricId, draft.id);

      // Vocal job1 completes and stages as the sole ready staged track while inst_1 plays.
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack('inst_1', seed: 10, durationMs: 58240),
          MusicCachedTrack(
            id: job1.segmentId,
            title: 'Sole Staged Vocal',
            presetId: job1.presetId,
            seed: job1.seed,
            bpm: 84,
            caption: 'warm piano',
            lyricId: draft.id,
            isVocal: true,
            durationMs: 48640,
            sizeBytes: 9 * 1024 * 1024,
            createdAtMs: 2000,
          ),
        ],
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

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'inst_1',
          positionMs: 5000,
          durationMs: 58240,
          seekableMs: 58240,
          activeTrackSource: 'cached',
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: job1.segmentId,
          stagedReplayGen: 1,
          playbackInstanceId: 1,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));

      // Revoke draft while inst_1 is in cooldown and no other local track exists:
      // MUST clear staged slot and immediately start replacement background production!
      expect(await ctrl.setLyricInRadioPool(draft.id, false), isTrue);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(2));
      expect(fake.musicRenderToCacheCalls.last.lyricId, isNull);
      expect(ctrl.prebuffering, isTrue);
    });

    test('L1 R3 P2: moderate scheduling rolls RNG exactly once per turn (no double-roll squaring)', () async {
      final fake = FakeVoicePlatformBridge();
      var rollCount = 0;
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(
          nextRandom01: () {
            rollCount++;
            // First roll passes 20% moderate threshold; a second roll would fail it!
            return rollCount == 1 ? 0.15 : 0.99;
          },
        ),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack('trk_1', seed: 1, durationMs: 58240),
          _cachedTrack('trk_2', seed: 2, durationMs: 58240),
        ],
      );
      await ctrl.loadSessionHistory();

      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          thermalLevel: 'moderate',
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();

      rollCount = 0;
      await ctrl.playCachedTrack('trk_1', resumeRadioAfter: true);
      await pumpEventQueue();
      expect(rollCount, 1);
      expect(fake.musicRenderToCacheCalls, hasLength(1));
    });

    test('L1 R4 P1: first playback of background-produced cached track resets replay streak across 10 turns', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        // Never voluntarily rolls fresh (< 0.20); fresh only fires when maxReplayStreak (3) hits.
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.99),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final tracks = <MusicCachedTrack>[
        _cachedTrack('trk_1', seed: 1, durationMs: 58240),
        _cachedTrack('trk_2', seed: 2, durationMs: 58240),
        _cachedTrack('trk_3', seed: 3, durationMs: 58240),
      ];
      fake.musicSessionHistory = MusicSessionHistory(tracks: List.of(tracks));
      await ctrl.loadSessionHistory();

      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          thermalLevel: 'moderate',
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();

      // Turn 1: replay trk_1 (replayStreak=1 -> sleeps NPU).
      await ctrl.playCachedTrack('trk_1', resumeRadioAfter: true);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, isEmpty);

      var eventSeq = 2;
      var instanceId = 1;
      var jobsSeen = 0;

      // Run 9 more EOF handoffs (10 turns total).
      for (var turn = 2; turn <= 10; turn++) {
        String nextId;
        if (fake.musicRenderToCacheCalls.length > jobsSeen) {
          final job = fake.musicRenderToCacheCalls.last;
          jobsSeen = fake.musicRenderToCacheCalls.length;
          tracks.add(_cachedTrack(job.segmentId, seed: job.seed, durationMs: 58240));
          fake.musicSessionHistory = MusicSessionHistory(tracks: List.of(tracks));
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
          nextId = job.segmentId;
        } else {
          nextId = fake.musicStageLocalNextCalls.last.id;
        }
        instanceId++;
        fake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: nextId,
            handoffTargetSegmentId: nextId,
            handoffTargetSource: 'cached',
            positionMs: 1500,
            durationMs: 58240,
            seekableMs: 58240,
            activeTrackSource: 'cached',
            stagedReplayState: 'idle',
            stagedReplayHandoff: true,
            thermalLevel: 'moderate',
            playbackInstanceId: instanceId,
            eventSeq: eventSeq++,
          ),
        );
        await pumpEventQueue();
        expect(ctrl.segmentId, nextId);
      }

      // With replay streak reset on fresh first-play across all 10 verified turns:
      // T1(R1), T2(R2), T3(R3 -> fresh J1), T4(J1 first play -> R0!),
      // T5(R1), T6(R2), T7(R3 -> fresh J2), T8(J2 first play -> R0!),
      // T9(R1), T10(R2) -> exactly 2 fresh background jobs across 10 turns (not 8!).
      expect(fake.musicRenderToCacheCalls, hasLength(2));
    });

    test('L1 R4 P2: async native stage failure after vocal revocation immediately reschedules fresh production', () async {
      final fake = FakeVoicePlatformBridge();
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      final draft = (await ctrl.saveLyricDraft(
        title: 'Revoked Vocal',
        rawLyrics: '[Verse]\n夜风吹过街角灯光',
      ))!;
      expect(await ctrl.setLyricInRadioPool(draft.id, true), isTrue);
      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack('inst_1', seed: 10, durationMs: 58240),
          _cachedTrack('inst_bad', seed: 11, durationMs: 58240),
        ],
      );
      await ctrl.loadSessionHistory();

      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      final job1 = fake.musicRenderToCacheCalls.single;
      expect(job1.lyricId, draft.id);

      fake.musicSessionHistory = MusicSessionHistory(
        tracks: [
          _cachedTrack('inst_1', seed: 10, durationMs: 58240),
          _cachedTrack('inst_bad', seed: 11, durationMs: 58240),
          MusicCachedTrack(
            id: job1.segmentId,
            title: 'Revoked Vocal',
            presetId: job1.presetId,
            seed: job1.seed,
            bpm: 84,
            caption: 'warm piano',
            lyricId: draft.id,
            isVocal: true,
            durationMs: 48640,
            sizeBytes: 9 * 1024 * 1024,
            createdAtMs: 2000,
          ),
        ],
      );
      // Clear pre-staged inst_bad slot so job1 stages as sole ready track.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'inst_1',
          positionMs: 4000,
          durationMs: 58240,
          seekableMs: 58240,
          activeTrackSource: 'cached',
          stagedReplayState: 'idle',
          stagedReplayReady: false,
          playbackInstanceId: 1,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();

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
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'inst_1',
          positionMs: 5000,
          durationMs: 58240,
          seekableMs: 58240,
          activeTrackSource: 'cached',
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: job1.segmentId,
          stagedReplayGen: 1,
          playbackInstanceId: 1,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();

      // Revoke draft -> controller synchronously submits inst_bad (ok=true), so no NPU job yet.
      fake.musicStageLocalNextCalls.clear();
      expect(await ctrl.setLyricInRadioPool(draft.id, false), isTrue);
      await pumpEventQueue();
      expect(fake.musicStageLocalNextCalls.last.id, 'inst_bad');
      expect(fake.musicRenderToCacheCalls, hasLength(1));

      // Native asynchronously reports inst_bad failed to decode -> MUST immediately reschedule fresh production!
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'inst_1',
          positionMs: 6000,
          durationMs: 58240,
          seekableMs: 58240,
          activeTrackSource: 'cached',
          stagedReplayReady: false,
          stagedReplayState: 'failed',
          stagedReplayTrackId: 'inst_bad',
          stagedReplayGen: 2,
          playbackInstanceId: 1,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(2));
      expect(fake.musicRenderToCacheCalls.last.lyricId, isNull);
      expect(ctrl.prebuffering, isTrue);
    });

    test('free-radio vocal pool runs strictly in background disk queue (0 foreground stutter) with built-in starters & user-first priority', () async {
      final fake = FakeVoicePlatformBridge()
        ..musicSessionHistory = MusicSessionHistory(
          tracks: [_cachedTrack('inst_1', seed: 1, durationMs: 58240)],
        );
      final ctrl = MusicRadioController(
        bridge: fake,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      // 1. Foreground _startNewSegment in free radio MUST stay instrumental (never live-stream pool vocals).
      await ctrl.applyTune(
        const MusicTuneConfig(presetId: 'lofi_piano'),
        startImmediately: true,
      );
      await pumpEventQueue();
      expect(
        (jsonDecode(fake.musicStartCalls.single.requestJson) as Map)['lyrics'],
        '',
      );

      // 2. Background disk producer samples a public built-in starter lyric out of the box.
      expect(await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true), isTrue);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, hasLength(1));
      final bgBuiltIn = fake.musicRenderToCacheCalls.last;
      expect(
        bgBuiltIn.lyricId,
        isIn([for (final s in LyricDraft.builtInSamples) s.id]),
      );
      expect(
        ((jsonDecode(bgBuiltIn.requestJson) as Map)['lyrics'] as String).trim(),
        isNotEmpty,
      );

      // 3. Alternating background turn produces full 58.24s instrumental on cap=3072.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: bgBuiltIn.jobId,
          segmentId: bgBuiltIn.segmentId,
          presetId: bgBuiltIn.presetId,
          seed: bgBuiltIn.seed,
          productionJobState: 'cancelled',
          productionSessionEpoch: bgBuiltIn.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      final bgInst = fake.musicRenderToCacheCalls.last;
      expect(bgInst.lyricId, isNull);
      expect(
        (jsonDecode(bgInst.requestJson) as Map)['duration_secs'],
        58.24,
      );

      // 4. Once user confirms their own lyric, background pool prioritizes user's lyric over built-ins.
      final mine = (await ctrl.saveLyricDraft(
        title: 'My Song',
        rawLyrics: '[verse]\n晚风里的第一行自定义歌词',
      ))!;
      expect(await ctrl.setLyricInRadioPool(mine.id, true), isTrue);
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: bgInst.jobId,
          segmentId: bgInst.segmentId,
          presetId: bgInst.presetId,
          seed: bgInst.seed,
          productionJobState: 'cancelled',
          productionSessionEpoch: bgInst.sessionEpoch,
        ),
      );
      await pumpEventQueue();
      await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls.last.lyricId, mine.id);
    });
  });
}
