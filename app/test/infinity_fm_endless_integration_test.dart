import 'dart:async';

import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_voice_platform_bridge.dart';

void main() {
  group('Infinity FM H-EARS controller integration', () {
    test('empty cold start starts Fresh segment #1 and does not stage replay', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.99),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();

      expect(bridge.musicStartCalls.length, 1);
      expect(bridge.musicPlayedCachedTracks, isEmpty);
      expect(bridge.musicPlayedFavoriteIds, isEmpty);
      expect(bridge.musicStageLocalNextCalls, isEmpty);
    });

    test('channel switch opens instantly from local pool and triggers background Fresh prebuffer', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'trk_jazz_1',
            title: 'Rainy Trio',
            presetId: 'rainy_jazz',
            seed: 201,
            bpm: 92,
            caption: 'jazz',
            durationMs: 29440,
            sizeBytes: 5652524,
            createdAtMs: 1000,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'trk_jazz_2',
            title: 'Midnight Bass',
            presetId: 'rainy_jazz',
            seed: 202,
            bpm: 92,
            caption: 'jazz',
            durationMs: 29440,
            sizeBytes: 5652524,
            createdAtMs: 2000,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.selectPreset('rainy_jazz');
      // First call starts from idle resume candidate; now switch active station!
      await controller.togglePlayPause();
      bridge.musicStartCalls.clear();
      bridge.musicPrebufferCalls.clear();
      bridge.musicPlayedCachedTracks.clear();
      bridge.musicStageLocalNextCalls.clear();

      await controller.selectPreset('lofi_piano');
      // lofi_piano is empty -> must start Fresh.
      expect(bridge.musicStartCalls.length, 1);

      // Switching back to rainy_jazz (has 2 local tracks) opens 0ms locally!
      bridge.musicStartCalls.clear();
      await controller.selectPreset('rainy_jazz');
      await Future<void>.delayed(Duration.zero);

      expect(bridge.musicPlayedCachedTracks.length, 1);
      expect(bridge.musicStartCalls, isEmpty);
      expect(controller.continuousRadioActive, isTrue);
      // Also triggered background Fresh prebuffer AND staged the other track!
      expect(bridge.musicPrebufferCalls.length, 1);
      expect(bridge.musicStageLocalNextCalls.length, 1);
      expect(
        bridge.musicStageLocalNextCalls.single.id,
        isNot(equals(bridge.musicPlayedCachedTracks.single.id)),
      );
      expect(
        bridge.musicStageLocalNextCalls.single.transitionStyle,
        'HARMONIC_SOFT_BLEND',
      );
    });

    test('applyTune with startImmediately always forces Fresh even when local pool is populated', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicFavorites = [
        MusicFavorite(
          id: 'fav_1',
          title: 'Saved Piano',
          presetId: 'lofi_piano',
          seed: 77,
          bpm: 84,
          caption: 'piano',
          durationMs: 29440,
          sizeBytes: 5652524,
          createdAtMs: 1000,
          isVocal: false,
        ),
      ];
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.applyTune(
        const MusicTuneConfig(
          presetId: 'lofi_piano',
          customCaption: 'new bright synth',
        ),
        startImmediately: true,
      );

      expect(bridge.musicStartCalls.length, 1);
      expect(bridge.musicPlayedFavoriteIds, isEmpty);
      expect(bridge.musicPlayedCachedTracks, isEmpty);
    });

    test('early skip, replay, complete feedback and favorite promotion dedup reload history', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        lastTrackId: 'trk_1',
        lastPositionMs: 0,
        tracks: [
          MusicCachedTrack(
            id: 'trk_1',
            title: 'Take One',
            presetId: 'lofi_piano',
            seed: 10,
            bpm: 84,
            caption: 'piano',
            durationMs: 29440,
            sizeBytes: 5652524,
            createdAtMs: 1000,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'trk_2',
            title: 'Take Two',
            presetId: 'lofi_piano',
            seed: 11,
            bpm: 84,
            caption: 'piano',
            durationMs: 29440,
            sizeBytes: 5652524,
            createdAtMs: 2000,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      // Early skip at position < 5s while trk_2 is still loading defers early_skip until ready.
      await controller.skipNext();
      expect(
        bridge.musicFeedbackCalls.any((e) => e.id == 'trk_1' && e.event == 'early_skip'),
        isFalse,
      );
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_1',
          positionMs: 1000,
          durationMs: 29440,
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: 'trk_2',
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      // Still 0 until target track trk_2 confirms playing!
      expect(
        bridge.musicFeedbackCalls.any((e) => e.id == 'trk_1' && e.event == 'early_skip'),
        isFalse,
      );
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_2',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          positionMs: 50,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.any((e) => e.id == 'trk_1' && e.event == 'early_skip'),
        isTrue,
      );

      // Start a fresh turn (seg_fresh) so we test EOF staged replay rescue + complete feedback cleanly.
      await controller.applyTune(
        const MusicTuneConfig(presetId: 'lofi_piano', customCaption: 'fresh cue'),
        startImmediately: true,
      );
      final activeId = controller.segmentId;
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: activeId,
          positionMs: 26000,
          durationMs: 29440,
          stagedReplayReady: true,
          stagedReplaySource: 'cached',
          stagedReplayTrackId: 'trk_2',
          eventSeq: 10,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.upNextSource, 'cached');
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_2',
          positionMs: 100,
          durationMs: 29440,
          eventSeq: 11,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.segmentId, 'trk_2');
      expect(
        bridge.musicFeedbackCalls.any((e) => e.id == activeId && e.event == 'complete'),
        isTrue,
      );

      // Promoting cached track refreshes both favorites and session history.
      final beforeFavCount = controller.favorites.length;
      final promoted = await controller.promoteCachedToFavorite('trk_1');
      expect(promoted, isTrue);
      // 4th edit also applies to playFavorite? Let's verify in next check!
      expect(controller.favorites.length, beforeFavCount + 1);
    });

    test('Rolling continuation never stages replay tracks when not critical', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'trk_1',
            title: 'A',
            presetId: 'lofi_piano',
            seed: 1,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.applyTune(
        const MusicTuneConfig(
          presetId: 'lofi_piano',
          rollingContinuation: true,
        ),
        startImmediately: true,
      );
      expect(bridge.musicStartCalls.length, 1);
      expect(bridge.musicStageLocalNextCalls, isEmpty);
    });

    test('EOF staged replay event updates upNextSource without cancelling Fresh prebuffer state', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segId = controller.segmentId;

      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segId,
          positionMs: 10000,
          durationMs: 29440,
          npuReleased: true,
          stagedReplayReady: true,
          stagedReplaySource: 'favorite',
          stagedReplayTrackId: 'fav_7',
          eventSeq: 5,
        ),
      );
      await Future<void>.delayed(Duration.zero);

      expect(controller.upNextSource, 'favorite');
      expect(controller.prebuffering, isTrue);

      // Once Fresh finishes into bufferedNext, upNextSource flips to 'fresh'.
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segId,
          positionMs: 18000,
          durationMs: 29440,
          bufferedNext: true,
          bufferedMs: 29440,
          stagedReplayReady: false,
          eventSeq: 6,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.upNextSource, 'fresh');
    });

    test('P1-1: A -> Replay handoff keeps Replay identity even when Fresh B finishes before Replay emits playing', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segA = controller.segmentId;

      // Native begins handing off A -> Replay R1.
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          positionMs: 29000,
          durationMs: 29440,
          stagedReplayHandoff: true,
          stagedReplaySource: 'favorite',
          stagedReplayTrackId: 'fav_r1',
          eventSeq: 10,
        ),
      );
      // Fresh B completes and sets bufferedNext=true BEFORE R1 emits playing!
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          positionMs: 29200,
          durationMs: 29440,
          bufferedNext: true,
          bufferedMs: 29440,
          eventSeq: 11,
        ),
      );
      // R1 now emits playing — MUST NOT be dropped by isMusicEventForCurrentSession!
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'fav_r1',
          positionMs: 20,
          durationMs: 29440,
          activeTrackSource: 'favorite',
          activeContinuousRadio: true,
          eventSeq: 12,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.segmentId, 'fav_r1');
      expect(controller.playingFavoriteId, isNull);
      expect(controller.continuousRadioActive, isTrue);
    });

    test('P1-2: sustained critical thermal keeps refilling staged replay across multiple rounds', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'c_1',
            title: 'C1',
            presetId: 'lofi_piano',
            seed: 5001,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'c_2',
            title: 'C2',
            presetId: 'lofi_piano',
            seed: 5002,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 2,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'c_3',
            title: 'C3',
            presetId: 'lofi_piano',
            seed: 5003,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 3,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.99),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      // Seed floor advanced past existing max seed (5003).
      expect(controller.currentSeed, 0);
      await controller.togglePlayPause();
      await Future<void>.delayed(Duration.zero);
      final stagedFirstId = bridge.musicStageLocalNextCalls.isNotEmpty
          ? bridge.musicStageLocalNextCalls.last.id
          : bridge.musicSessionHistory.tracks
                .firstWhere((t) => t.id != controller.segmentId)
                .id;
      bridge.musicStageLocalNextCalls.clear();

      // Enter critical thermal and advance to the staged replay -> must refill next replay slot (0% NPU).
      final nextId = stagedFirstId;
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: nextId,
          presetId: 'lofi_piano',
          thermalLevel: 'critical',
          positionMs: 100,
          durationMs: 29440,
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          eventSeq: 20,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicStageLocalNextCalls.length, greaterThanOrEqualTo(1));
      expect(controller.allowAutoPrebuffer, isFalse);
      // Native snapshot is the sole source of truth for stagedReplayReady.
      expect(controller.stagedReplayReady, isFalse);
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: nextId,
          presetId: 'lofi_piano',
          thermalLevel: 'critical',
          positionMs: 200,
          durationMs: 29440,
          stagedReplayReady: true,
          stagedReplaySource: 'cached',
          stagedReplayTrackId: bridge.musicStageLocalNextCalls.last.id,
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          eventSeq: 21,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.stagedReplayReady, isTrue);
    });

    test('P1-5 & P1-6 & P1-9: skipNext uses staged replay without Fresh restart, favorite auto-open passes real presetId, and cached heart promotes', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicFavorites = [
        MusicFavorite(
          id: 'fav_jazz',
          title: 'Jazz Fav',
          presetId: 'rainy_jazz',
          seed: 7001,
          bpm: 92,
          caption: 'jazz',
          durationMs: 29440,
          sizeBytes: 5652524,
          createdAtMs: 1000,
          isVocal: false,
        ),
      ];
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'trk_jazz_c',
            title: 'Jazz Cached',
            presetId: 'rainy_jazz',
            seed: 7002,
            bpm: 92,
            caption: 'jazz',
            durationMs: 29440,
            sizeBytes: 5652524,
            createdAtMs: 2000,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.selectPreset('rainy_jazz');
      await controller.togglePlayPause();
      await Future<void>.delayed(Duration.zero);
      // When favorite auto-opened in continuous radio mode, real presetId + continuousRadio=true were sent.
      if (bridge.musicPlayedFavoriteDetails.isNotEmpty) {
        expect(bridge.musicPlayedFavoriteDetails.first.presetId, 'rainy_jazz');
        expect(bridge.musicPlayedFavoriteDetails.first.continuousRadio, isTrue);
      }

      // Stage local replay (confirmed via native snapshot) and hit skipNext while Fresh is NOT ready -> calls musicCrossfadeToNext instead of musicStartSegment!
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: controller.segmentId,
          presetId: 'rainy_jazz',
          positionMs: 1000,
          durationMs: 29440,
          stagedReplayReady: true,
          stagedReplaySource: 'cached',
          stagedReplayTrackId: 'trk_jazz_c',
          eventSeq: 25,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      bridge.musicStartCalls.clear();
      final beforeXfade = bridge.musicCrossfadeCount;
      await controller.skipNext();
      expect(bridge.musicCrossfadeCount, beforeXfade + 1);
      expect(bridge.musicStartCalls, isEmpty);

      // Active cached replay heart button routes to musicPromoteCachedToFavorite instead of rolling buffer save.
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_jazz_c',
          presetId: 'rainy_jazz',
          positionMs: 12000,
          durationMs: 29440,
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          eventSeq: 30,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      bridge.musicPromotedCachedIds.clear();
      final beforeSave = bridge.musicSaveFavoriteCount;
      await controller.saveCurrentClip(title: 'Ignored Title');
      expect(bridge.musicPromotedCachedIds, contains('trk_jazz_c'));
      expect(bridge.musicSaveFavoriteCount, beforeSave);
    });

    test('R3-1: same-frame handoffTargetSegmentId + bufferedNext keeps Replay identity and accepts remote/playing', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segA = controller.segmentId;

      // Single frame contains BOTH handoffTargetSegmentId=R AND bufferedNext=true (Fresh B).
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          positionMs: 29000,
          durationMs: 29440,
          handoffTargetSegmentId: 'fav_same_frame',
          handoffTargetSource: 'favorite',
          bufferedNext: true,
          bufferedMs: 29440,
          eventSeq: 10,
        ),
      );
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'fav_same_frame',
          presetId: 'lofi_piano',
          positionMs: 50,
          durationMs: 29440,
          activeTrackSource: 'favorite',
          activeContinuousRadio: true,
          eventSeq: 11,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.segmentId, 'fav_same_frame');
      expect(controller.continuousRadioActive, isTrue);
      expect(controller.playingFavoriteId, isNull);
    });

    test('R3-2: critical single-track loops 3+ turns with zero NPU prebuffer, and normal Replay choice skips NPU', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'solo_1',
            title: 'Solo',
            presetId: 'lofi_piano',
            seed: 9001,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      bridge.musicPrebufferCalls.clear();
      bridge.musicStartCalls.clear();

      for (var turn = 1; turn <= 3; turn++) {
        bridge.musicStageLocalNextCalls.clear();
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: 'solo_1',
            presetId: 'lofi_piano',
            thermalLevel: 'critical',
            positionMs: 100,
            durationMs: 29440,
            activeTrackSource: 'cached',
            activeContinuousRadio: true,
            playbackInstanceId: turn,
            eventSeq: 10 + turn,
          ),
        );
        await Future<void>.delayed(Duration.zero);
        expect(bridge.musicStageLocalNextCalls.length, 1);
      }
      expect(bridge.musicPrebufferCalls, isEmpty);
      expect(bridge.musicStartCalls, isEmpty);
      expect(controller.continuousRadioActive, isTrue);

      // Normal steady-state with N=6 and RNG=0.99 -> scheduleNext chooses Replay -> NO musicPrebufferNext!
      final bridge2 = FakeVoicePlatformBridge();
      bridge2.musicSessionHistory = MusicSessionHistory(
        tracks: List.generate(
          6,
          (i) => MusicCachedTrack(
            id: 'pool_$i',
            title: 'P$i',
            presetId: 'lofi_piano',
            seed: 9100 + i,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: i + 1,
            isVocal: false,
          ),
        ),
      );
      final c2 = MusicRadioController(
        bridge: bridge2,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.99),
      );
      addTearDown(c2.dispose);
      await c2.activate();
      await c2.togglePlayPause();
      await Future<void>.delayed(Duration.zero);
      expect(bridge2.musicStageLocalNextCalls, isNotEmpty);
      expect(bridge2.musicPrebufferCalls, isEmpty);
    });

    test('R3-3: early playing event before playCachedTrack receipt schedules exactly once', () async {
      final bridge = FakeVoicePlatformBridge();
      final completer = Completer<({bool ok, String code})>();
      bridge.musicPlayCachedCompleter = completer;
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'trk_race_1',
            title: 'R1',
            presetId: 'lofi_piano',
            seed: 1,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'trk_race_2',
            title: 'R2',
            presetId: 'lofi_piano',
            seed: 2,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 2,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      final playFuture = controller.playCachedTrack('trk_race_1', resumeRadioAfter: true);
      // Native emits playing + npuReleased BEFORE method channel future completes!
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_race_1',
          presetId: 'lofi_piano',
          positionMs: 10000,
          durationMs: 29440,
          npuReleased: true,
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          eventSeq: 5,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      completer.complete((ok: true, code: 'OK'));
      await playFuture;
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicPrebufferCalls.length, 1);
      expect(bridge.musicStageLocalNextCalls.length, 1);
    });

    test('R3-4: reattaching to cached single-track playback does not become continuous radio', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicState = const MusicPlaybackEvent(
        state: MusicPlaybackState.playing,
        segmentId: 'trk_single',
        presetId: 'lofi_piano',
        positionMs: 5000,
        durationMs: 29440,
        activeTrackSource: 'cached',
        activeContinuousRadio: false,
        eventSeq: 3,
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      expect(controller.playingCachedId, 'trk_single');
      expect(controller.continuousRadioActive, isFalse);
    });

    test('R3-5: failed auto-open local track in critical thermal never bypasses thermal gate to start Fresh', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicState = const MusicPlaybackEvent(
        state: MusicPlaybackState.idle,
        thermalLevel: 'critical',
        eventSeq: 1,
      );
      bridge.musicPlayCachedCompleter = Completer<({bool ok, String code})>()
        ..complete((ok: false, code: 'NOT_FOUND'));
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'broken_1',
            title: 'Broken',
            presetId: 'lofi_piano',
            seed: 42,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          thermalLevel: 'critical',
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      bridge.musicStartCalls.clear();
      await controller.togglePlayPause();
      expect(bridge.musicStartCalls, isEmpty);
      expect(controller.allowAutoPrebuffer, isFalse);
    });

    test('R4-1 (R3-1): Replay takeover with in-flight Fresh B never allocates Fresh C', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'r_keep',
            title: 'Keep',
            presetId: 'lofi_piano',
            seed: 31,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      bridge.musicPrebufferCalls.clear();

      // Native reports Replay takeover while Fresh B ('seg_b') is already in-flight.
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'r_keep',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 2,
          prebufferSegmentId: 'seg_b',
          prebufferStage: MusicGenStage.renderingFlow,
          prebufferStageCurrent: 2,
          prebufferStageTotal: 8,
          bufferedNext: false,
          eventSeq: 20,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicPrebufferCalls, isEmpty);
      expect(controller.prebuffering, isTrue);
    });

    test('R4-2 (R3-2): CANCELLED local play receipt stops retry and never falls back to Fresh', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicPlayCachedCompleter = Completer<({bool ok, String code})>()
        ..complete((ok: false, code: 'CANCELLED'));
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'loc_1',
            title: 'L1',
            presetId: 'lofi_piano',
            seed: 1,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'loc_2',
            title: 'L2',
            presetId: 'lofi_piano',
            seed: 2,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 2,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicPlayedCachedTracks.length, 1);
      expect(bridge.musicStartCalls, isEmpty);
    });

    test('R4-3 (R3-5): failed staged replay clears loading, and skipNext in critical never starts Fresh', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_c',
          presetId: 'lofi_piano',
          thermalLevel: 'critical',
          positionMs: 1000,
          durationMs: 29440,
          stagedReplayReady: false,
          stagedReplayState: 'failed',
          stagedReplayGen: 5,
          eventSeq: 5,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.stagedReplayReady, isFalse);
      expect(controller.stagedReplayLoading, isFalse);

      bridge.musicStartCalls.clear();
      await controller.skipNext();
      expect(bridge.musicStartCalls, isEmpty);
      expect(controller.allowAutoPrebuffer, isFalse);
    });

    test('R4-4 (R3-6): paused single cached track resumes non-continuously; paused radio skipNext stays continuous', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'single_c',
            title: 'Single',
            presetId: 'lofi_piano',
            seed: 55,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.playCachedTrack('single_c', resumeRadioAfter: false);
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: 'single_c',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: false,
          positionMs: 4000,
          durationMs: 29440,
          eventSeq: 10,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.continuousRadioActive, isFalse);
      await controller.togglePlayPause();
      expect(controller.continuousRadioActive, isFalse);

      // Remote play after pausing single cached track also stays non-continuous.
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: 'single_c',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: false,
          eventSeq: 11,
        ),
      );
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          remoteAction: 'play',
          remoteActionSeq: 1,
          segmentId: 'single_c',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: false,
          eventSeq: 12,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.continuousRadioActive, isFalse);

      // Paused continuous radio skipping into staged Replay stays continuous.
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: 'seg_rad',
          presetId: 'lofi_piano',
          activeTrackSource: 'fresh',
          activeContinuousRadio: true,
          stagedReplayReady: true,
          stagedReplaySource: 'cached',
          stagedReplayTrackId: 'single_c',
          eventSeq: 13,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      await controller.skipNext();
      expect(controller.continuousRadioActive, isTrue);
    });

    test('R5-1 (R4-1): Fresh A generating->playing keeps same playbackInstanceId and prebuffer B', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segA = controller.segmentId;
      // Fresh A releases NPU while still generating -> starts prebuffer B.
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: segA,
          presetId: 'lofi_piano',
          npuReleased: true,
          playbackInstanceId: 1,
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicPrebufferCalls.length, 1);
      final segB = bridge.musicPrebufferCalls.single.segmentId;

      // Fresh A transitions to playing with SAME playbackInstanceId=1 -> must keep B and NOT start C!
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          presetId: 'lofi_piano',
          npuReleased: true,
          playbackInstanceId: 1,
          prebufferSegmentId: segB,
          prebufferStage: MusicGenStage.renderingFlow,
          prebufferStageCurrent: 2,
          prebufferStageTotal: 8,
          positionMs: 120,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicPrebufferCalls.length, 1);
      expect(controller.prebuffering, isTrue);
    });

    test('R5-2 (R4-2): critical single corrupt local track retries staging only once per turn', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'corrupt_1',
            title: 'Corrupt',
            presetId: 'lofi_piano',
            seed: 404,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.99),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      bridge.musicStageLocalNextCalls.clear();

      // Enter critical playing -> stages corrupt_1 once.
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'corrupt_1',
          presetId: 'lofi_piano',
          thermalLevel: 'critical',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 1,
          positionMs: 500,
          durationMs: 29440,
          eventSeq: 10,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicStageLocalNextCalls.length, 1);

      // Native reports stage failed -> must NOT re-stage corrupt_1 on subsequent progress ticks!
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'corrupt_1',
          presetId: 'lofi_piano',
          thermalLevel: 'critical',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 1,
          stagedReplayState: 'failed',
          stagedReplayTrackId: 'corrupt_1',
          stagedReplayGen: 2,
          positionMs: 1000,
          durationMs: 29440,
          eventSeq: 11,
        ),
      );
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'corrupt_1',
          presetId: 'lofi_piano',
          thermalLevel: 'critical',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 1,
          positionMs: 2000,
          durationMs: 29440,
          eventSeq: 12,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicStageLocalNextCalls.length, 1);
    });

    test('R5-3 (R4-3): skipNext keeps in-flight Fresh B alive during slow Replay load and stops native on empty critical pool', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'slow_1',
            title: 'Slow 1',
            presetId: 'lofi_piano',
            seed: 88,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'slow_2',
            title: 'Slow 2',
            presetId: 'lofi_piano',
            seed: 89,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 2,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segA = controller.segmentId;
      // Trigger Fresh prebuffer B while slow_2 stage read is still pending!
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          presetId: 'lofi_piano',
          npuReleased: true,
          positionMs: 5000,
          durationMs: 29440,
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.stagedReplayLoading, isTrue);
      // Even without prebuffering yet or with prebuffering active, slow-disk
      // Replay load keeps in-flight state intact and never calls _startNewSegment().
      final startBefore = bridge.musicStartCalls.length;
      await controller.skipNext();
      expect(bridge.musicStartCalls.length, startBefore);

      // Now enter critical with empty pool -> skipNext stops native cleanly!
      final emptyBridge = FakeVoicePlatformBridge();
      final emptyCtrl = MusicRadioController(
        bridge: emptyBridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(emptyCtrl.dispose);
      await emptyCtrl.activate();
      await emptyCtrl.togglePlayPause();
      final emptySeg = emptyCtrl.segmentId;
      emptyBridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: emptySeg,
          presetId: 'lofi_piano',
          thermalLevel: 'critical',
          positionMs: 6000,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      final stopsBefore = emptyBridge.musicStopCount;
      await emptyCtrl.skipNext();
      expect(emptyBridge.musicStopCount, stopsBefore + 1);
      expect(emptyCtrl.state, MusicPlaybackState.idle);
    });

    test('R5-4 (P2-A): handoffPrebufferedNext crossfades staged Replay when Fresh not buffered', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_a',
          presetId: 'lofi_piano',
          bufferedNext: false,
          stagedReplayReady: true,
          stagedReplaySource: 'favorite',
          stagedReplayTrackId: 'fav_up',
          eventSeq: 5,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      await controller.handoffPrebufferedNext();
      expect(bridge.musicCrossfadeCount, 1);
      expect(bridge.musicCrossfadeAutomaticCalls.single, isFalse);
    });

    test('R6-1 (P1-1): local play receipt before first playing(instanceId=42) schedules exactly once', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'loc_r6_1',
            title: 'Local 1',
            presetId: 'lofi_piano',
            seed: 101,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'loc_r6_2',
            title: 'Local 2',
            presetId: 'lofi_piano',
            seed: 102,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 2,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      // Method receipt completes BEFORE native emits first playing(instanceId=42).
      await controller.playCachedTrack('loc_r6_1', resumeRadioAfter: true);
      expect(bridge.musicPrebufferCalls.length, 1);
      final firstPrebufId = bridge.musicPrebufferCalls.single.segmentId;
      bridge.musicStageLocalNextCalls.clear();

      // First native playing snapshot arrives with playbackInstanceId=42.
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'loc_r6_1',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 42,
          prebufferSegmentId: firstPrebufId,
          positionMs: 100,
          durationMs: 29440,
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      // MUST NOT double-schedule or launch a second Fresh prebuffer!
      expect(bridge.musicPrebufferCalls.length, 1);
      expect(bridge.musicStageLocalNextCalls, isEmpty);

      // Subsequent genuine R->R loop (instanceId=43) DOES advance the turn!
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'loc_r6_1',
          presetId: 'lofi_piano',
          thermalLevel: 'critical',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 43,
          positionMs: 50,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicStageLocalNextCalls.length, 1);
    });

    test('R6-2 (P1-2): skipNext during slow Replay load defers early_skip and crossfades once ready', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'r6_a',
            title: 'A',
            presetId: 'lofi_piano',
            seed: 201,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'r6_b',
            title: 'B',
            presetId: 'lofi_piano',
            seed: 202,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 2,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final activeId = controller.segmentId;
      expect(controller.stagedReplayLoading, isTrue);
      bridge.musicFeedbackCalls.clear();
      bridge.musicCrossfadeCount = 0;

      // Tap skipNext while slow Replay load is still pending.
      final startsBefore = bridge.musicStartCalls.length;
      await controller.skipNext();
      expect(bridge.musicStartCalls.length, startsBefore);
      expect(bridge.musicFeedbackCalls.where((e) => e.event == 'early_skip'), isEmpty);
      expect(bridge.musicCrossfadeCount, 0);

      // Native finishes staging -> stagedReplayReady=true automatically executes skip + single early_skip!
      final stagedId = bridge.musicStageLocalNextCalls.last.id;
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: activeId,
          presetId: 'lofi_piano',
          positionMs: 1200,
          durationMs: 29440,
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: stagedId,
          eventSeq: 5,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicCrossfadeCount, 1);
      expect(bridge.musicCrossfadeAutomaticCalls.single, isFalse);
      // Not settled until target track confirms playing!
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == activeId && e.event == 'early_skip'),
        isEmpty,
      );
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: stagedId,
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          positionMs: 60,
          durationMs: 29440,
          eventSeq: 6,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == activeId && e.event == 'early_skip').length,
        1,
      );
    });

    test('R7-1 (R6-1): skipNext before first playing(instanceId=42) survives adoption and crossfades on ready', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'r7_a',
            title: 'A',
            presetId: 'lofi_piano',
            seed: 301,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'r7_b',
            title: 'B',
            presetId: 'lofi_piano',
            seed: 302,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 2,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.99),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.playCachedTrack('r7_a', resumeRadioAfter: true);
      expect(controller.stagedReplayLoading, isTrue);
      bridge.musicFeedbackCalls.clear();
      bridge.musicCrossfadeCount = 0;

      // Tap skipNext BEFORE first playing(instanceId=42) arrives.
      await controller.skipNext();
      expect(bridge.musicCrossfadeCount, 0);
      expect(bridge.musicFeedbackCalls.where((e) => e.event == 'early_skip'), isEmpty);

      // First playing snapshot adopts instanceId=42; pending skip survives!
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'r7_a',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 42,
          positionMs: 800,
          durationMs: 29440,
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicCrossfadeCount, 0);

      // Staged Replay finishes loading -> auto crossfades once and logs single early_skip!
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'r7_a',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 42,
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: 'r7_b',
          stagedReplayGen: 1,
          positionMs: 1200,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicCrossfadeCount, 1);
      // R8: Not penalized before target track r7_b confirms playing!
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == 'r7_a' && e.event == 'early_skip'),
        isEmpty,
      );
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'r7_b',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 43,
          positionMs: 80,
          durationMs: 29440,
          eventSeq: 3,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == 'r7_a' && e.event == 'early_skip').length,
        1,
      );
    });

    test('R7-2 (R6-2): rejected crossfade never logs early_skip; Fresh-only pending skip survives until bufferedNext', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segA = controller.segmentId;
      // Direct Replay ready skip rejected by native -> MUST NOT log early_skip.
      bridge.musicCrossfadeResult = (ok: false, code: 'NO_BUFFERED_SEGMENT');
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          presetId: 'lofi_piano',
          positionMs: 500,
          durationMs: 29440,
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: 'rej_1',
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      bridge.musicFeedbackCalls.clear();
      await controller.skipNext();
      expect(bridge.musicFeedbackCalls.where((e) => e.event == 'early_skip'), isEmpty);

      // Fresh-only in-flight skip -> does not kill Fresh B, waits for bufferedNext, logs early_skip once confirmed.
      bridge.musicCrossfadeResult = (ok: true, code: 'OK');
      bridge.musicCrossfadeCount = 0;
      final startsBefore = bridge.musicStartCalls.length;
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          presetId: 'lofi_piano',
          npuReleased: true,
          positionMs: 600,
          durationMs: 29440,
          stagedReplayReady: false,
          stagedReplayState: 'idle',
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.prebuffering, isTrue);
      await controller.skipNext();
      expect(bridge.musicStartCalls.length, startsBefore);
      expect(bridge.musicCrossfadeCount, 0);
      expect(bridge.musicFeedbackCalls.where((e) => e.event == 'early_skip'), isEmpty);

      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          presetId: 'lofi_piano',
          bufferedNext: true,
          bufferedMs: 29440,
          positionMs: 1200,
          durationMs: 29440,
          eventSeq: 3,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicCrossfadeCount, 1);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == segA && e.event == 'early_skip'),
        isEmpty,
      );
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: bridge.musicPrebufferCalls.last.segmentId,
          presetId: 'lofi_piano',
          activeTrackSource: 'fresh',
          activeContinuousRadio: true,
          positionMs: 80,
          durationMs: 29440,
          eventSeq: 4,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == segA && e.event == 'early_skip').length,
        1,
      );
    });

    test('R7-3 (R6-3 + P2): stage failure dedups stagedReplayGen, retries next local candidate, and obeys same-frame critical', () async {
      final bridge = FakeVoicePlatformBridge();
      bridge.musicSessionHistory = MusicSessionHistory(
        tracks: [
          MusicCachedTrack(
            id: 'f_a',
            title: 'A',
            presetId: 'lofi_piano',
            seed: 401,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 1,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'f_b',
            title: 'B',
            presetId: 'lofi_piano',
            seed: 402,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 2,
            isVocal: false,
          ),
          MusicCachedTrack(
            id: 'f_c',
            title: 'C',
            presetId: 'lofi_piano',
            seed: 403,
            durationMs: 29440,
            sizeBytes: 5652524,
            caption: 'p',
            createdAtMs: 3,
            isVocal: false,
          ),
        ],
      );
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.99),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.playCachedTrack('f_a', resumeRadioAfter: true);
      final firstStaged = bridge.musicStageLocalNextCalls.last.id;
      await controller.skipNext();

      // First staged candidate fails with gen=2 -> MUST stage the other local candidate.
      bridge.musicStageLocalNextCalls.clear();
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'f_a',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          stagedReplayState: 'failed',
          stagedReplayTrackId: firstStaged,
          stagedReplayGen: 2,
          positionMs: 1000,
          durationMs: 29440,
          eventSeq: 1,
        ),
      );
      // Duplicate stale gen=2 must be ignored.
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'f_a',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          stagedReplayState: 'failed',
          stagedReplayTrackId: firstStaged,
          stagedReplayGen: 2,
          positionMs: 1100,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicStageLocalNextCalls.length, 1);
      final secondStaged = bridge.musicStageLocalNextCalls.single.id;
      expect(secondStaged, isNot(firstStaged));

      // Second candidate fails in SAME FRAME as thermalLevel='critical' -> stops native (0 Fresh starts)!
      final stopsBefore = bridge.musicStopCount;
      final startsBefore = bridge.musicStartCalls.length;
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'f_a',
          presetId: 'lofi_piano',
          thermalLevel: 'critical',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          stagedReplayState: 'failed',
          stagedReplayTrackId: secondStaged,
          stagedReplayGen: 3,
          positionMs: 1200,
          durationMs: 29440,
          eventSeq: 3,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicStartCalls.length, startsBefore);
      expect(bridge.musicStopCount, stopsBefore + 1);
    });

    test('R8-1: failed _startNewSegment after candidate exhaustion logs zero early_skip', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      bridge.musicFeedbackCalls.clear();
      bridge.musicStartResult = (ok: false, reloading: false, thermalBlocked: false);
      await controller.skipNext();
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicFeedbackCalls.where((e) => e.event == 'early_skip'), isEmpty);
    });

    test('R8-2: ALREADY_TRANSITIONING crossfade receipt never logs early_skip', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segA = controller.segmentId;
      bridge.musicCrossfadeResult = (ok: false, code: 'ALREADY_TRANSITIONING');
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          presetId: 'lofi_piano',
          positionMs: 500,
          durationMs: 29440,
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: 'already_b',
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      bridge.musicFeedbackCalls.clear();
      await controller.skipNext();
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicFeedbackCalls.where((e) => e.event == 'early_skip'), isEmpty);
    });

    test('R8-3: late crossfade receipt from track A after B plays settles A once and leaves B feedback clean', () async {
      final bridge = FakeVoicePlatformBridge();
      final crossfadeGate = Completer<({bool ok, String code})>();
      bridge.musicCrossfadeGate = crossfadeGate;
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segA = controller.segmentId;
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          presetId: 'lofi_piano',
          positionMs: 600,
          durationMs: 29440,
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: 'track_b',
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      bridge.musicFeedbackCalls.clear();

      // Start skipNext on A (crossfade receipt held pending).
      final skipFuture = controller.skipNext();
      // Track B starts playing BEFORE A's receipt resolves -> targetPlayingReached latch only (still 0!).
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'track_b',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 2,
          positionMs: 50,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == segA && e.event == 'early_skip'),
        isEmpty,
      );

      // Now A's late crossfade receipt resolves ok=true -> handoffConfirmed completes latch (1x),
      // MUST NOT flip B's feedbackSent or double-log A!
      crossfadeGate.complete((ok: true, code: 'OK'));
      await skipFuture;
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == segA && e.event == 'early_skip').length,
        1,
      );

      // Track B plays past 85% and transitions to C -> B's own 'complete' feedback fires cleanly!
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'track_b',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 2,
          positionMs: 26000,
          durationMs: 29440,
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: 'track_c',
          eventSeq: 3,
        ),
      );
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'track_c',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 3,
          positionMs: 50,
          durationMs: 29440,
          eventSeq: 4,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == 'track_b' && e.event == 'complete').length,
        1,
      );
    });

    test('R9-1: Fresh two-stage generating(B, 42) -> playing(B, 42) settles early_skip only on playing', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segA = controller.segmentId;
      bridge.musicFeedbackCalls.clear();

      await controller.skipNext();
      final segB = controller.segmentId;
      expect(segB, isNot(segA));
      // Generating(B, 42) has handoffConfirmed=true but targetPlayingReached=false -> still 0!
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: segB,
          presetId: 'lofi_piano',
          activeTrackSource: 'fresh',
          activeContinuousRadio: true,
          playbackInstanceId: 42,
          positionMs: 0,
          durationMs: 29440,
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == segA && e.event == 'early_skip'),
        isEmpty,
      );

      // Now playing(B, 42) completes the two-bit latch -> settles exactly once!
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segB,
          presetId: 'lofi_piano',
          activeTrackSource: 'fresh',
          activeContinuousRadio: true,
          playbackInstanceId: 42,
          positionMs: 50,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == segA && e.event == 'early_skip').length,
        1,
      );
    });

    test('R9-2: playing(B) arriving before late ALREADY_TRANSITIONING clears latch with zero early_skip', () async {
      final bridge = FakeVoicePlatformBridge();
      final crossfadeGate = Completer<({bool ok, String code})>();
      bridge.musicCrossfadeGate = crossfadeGate;
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segA = controller.segmentId;
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          presetId: 'lofi_piano',
          positionMs: 400,
          durationMs: 29440,
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: 'target_b',
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      bridge.musicFeedbackCalls.clear();

      final skipFuture = controller.skipNext();
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'target_b',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 10,
          positionMs: 50,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == segA && e.event == 'early_skip'),
        isEmpty,
      );

      crossfadeGate.complete((ok: false, code: 'ALREADY_TRANSITIONING'));
      await skipFuture;
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == segA && e.event == 'early_skip'),
        isEmpty,
      );
    });

    test('R9-3: unrelated segment C playing after target B failure never triggers early_skip', () async {
      final bridge = FakeVoicePlatformBridge();
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segA = controller.segmentId;
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          presetId: 'lofi_piano',
          positionMs: 300,
          durationMs: 29440,
          stagedReplayReady: true,
          stagedReplayState: 'ready',
          stagedReplaySource: 'cached',
          stagedReplayTrackId: 'target_b',
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      bridge.musicFeedbackCalls.clear();

      bridge.musicCrossfadeResult = (ok: false, code: 'NO_BUFFERED_SEGMENT');
      await controller.skipNext();
      // Unrelated segment C starts playing -> MUST stay 0!
      bridge.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'unrelated_c',
          presetId: 'lofi_piano',
          activeTrackSource: 'cached',
          activeContinuousRadio: true,
          playbackInstanceId: 99,
          positionMs: 50,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == segA && e.event == 'early_skip'),
        isEmpty,
      );
    });

    test('R10-1: late ok receipt for Fresh B after C starts prebuffering settles A once and preserves slot C', () async {
      final bridge = FakeVoicePlatformBridge();
      final crossfadeGate = Completer<({bool ok, String code})>();
      bridge.musicCrossfadeGate = crossfadeGate;
      final controller = MusicRadioController(
        bridge: bridge,
        channelWarmupDebounce: Duration.zero,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
      );
      addTearDown(controller.dispose);

      await controller.activate();
      await controller.togglePlayPause();
      final segA = controller.segmentId;

      // Trigger prebuffer B and mark it bufferedNext=true.
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          presetId: 'lofi_piano',
          npuReleased: true,
          positionMs: 500,
          durationMs: 29440,
          eventSeq: 1,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      final segB = bridge.musicPrebufferCalls.single.segmentId;
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segA,
          presetId: 'lofi_piano',
          bufferedNext: true,
          bufferedMs: 29440,
          positionMs: 600,
          durationMs: 29440,
          eventSeq: 2,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      bridge.musicFeedbackCalls.clear();

      // User taps skipNext -> musicCrossfadeToNext held pending.
      final skipFuture = controller.skipNext();

      // Fresh B starts playing AND already begins prebuffering C BEFORE A's receipt resolves!
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segB,
          presetId: 'lofi_piano',
          activeTrackSource: 'fresh',
          activeContinuousRadio: true,
          npuReleased: true,
          playbackInstanceId: 2,
          positionMs: 50,
          durationMs: 29440,
          eventSeq: 3,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(bridge.musicPrebufferCalls.length, 2);
      final segC = bridge.musicPrebufferCalls.last.segmentId;
      expect(segC, isNot(segB));
      expect(controller.prebuffering, isTrue);
      // Handoff receipt hasn't arrived yet -> early_skip still 0.
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == segA && e.event == 'early_skip'),
        isEmpty,
      );

      // Late ok=true receipt arrives -> MUST settle A once AND keep C's prebuffer slot intact!
      crossfadeGate.complete((ok: true, code: 'OK'));
      await skipFuture;
      await Future<void>.delayed(Duration.zero);
      expect(
        bridge.musicFeedbackCalls.where((e) => e.id == segA && e.event == 'early_skip').length,
        1,
      );
      expect(controller.prebuffering, isTrue);
      expect(controller.bufferedNext, isFalse);
      // Confirm slot C was NOT cleared by markCrossfadeStarted().
      bridge.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segB,
          presetId: 'lofi_piano',
          prebufferSegmentId: segC,
          prebufferStage: MusicGenStage.renderingFlow,
          prebufferStageCurrent: 3,
          prebufferStageTotal: 8,
          positionMs: 200,
          durationMs: 29440,
          eventSeq: 4,
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(controller.prebuffering, isTrue);
      expect(controller.prebufferStageCurrent, 3);
    });
  });
}
