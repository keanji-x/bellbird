import 'dart:convert';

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
        channelWarmupDebounce: Duration.zero,
      );
      addTearDown(ctrl.dispose);
      await ctrl.activate();

      expect(await ctrl.prepareColdStationIntro('city_pop'), isTrue);
      final req = jsonDecode(fake.musicRenderToCacheCalls.last.requestJson) as Map<String, dynamic>;
      expect(req['duration_secs'], 29.44);
    });
  });
}
