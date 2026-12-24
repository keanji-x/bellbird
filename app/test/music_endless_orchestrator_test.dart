import 'package:bellbird/features/infinity_fm/library/music_favorites_state.dart';
import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_endless_orchestrator.dart';
import 'package:bellbird/features/infinity_fm/player/music_prebuffer_state.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_playback_snapshot.dart';
import 'package:bellbird/features/infinity_fm/player/music_session_history_state.dart';
import 'package:bellbird/features/infinity_fm/studio/music_benchmark_tracker.dart';
import 'package:bellbird/features/infinity_fm/studio/music_studio_controller.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_voice_platform_bridge.dart';

MusicCachedTrack _cachedTrack(
  String id, {
  String presetId = 'lofi_night',
  int seed = 1001,
}) => MusicCachedTrack(
  id: id,
  title: 'Cached $id',
  presetId: presetId,
  seed: seed,
  bpm: 84,
  caption: 'warm lo-fi',
  durationMs: 28000,
  sizeBytes: 1024,
  createdAtMs: 1,
);

void main() {
  group('MusicEndlessOrchestrator', () {
    late FakeVoicePlatformBridge bridge;
    late RadioPlaybackTracker tracker;
    late ReplaySlotState replay;
    late MusicPrebufferState prebuffer;
    late MusicRadioPlaybackSnapshot snap;
    late MusicFavoritesState favoritesState;
    late MusicSessionHistoryState history;
    late MusicStudioController studio;
    late MusicBenchmarkTracker benchmark;
    late List<String> prebufferTriggers;
    late List<int> freshStarts;
    late List<String> localAttempts;
    late int lateWaitCalls;
    late int notifyCalls;
    late int opGen;
    late bool disposed;
    late MusicTuneConfig tune;
    late MusicEndlessOrchestrator orchestrator;
    late bool Function(RadioCatalogTrack track, bool resume) onLocalPlay;

    setUp(() {
      bridge = FakeVoicePlatformBridge();
      tracker = RadioPlaybackTracker();
      replay = ReplaySlotState();
      prebuffer = MusicPrebufferState(
        latePrebufferTimeout: const Duration(seconds: 60),
      );
      snap = MusicRadioPlaybackSnapshot();
      favoritesState = MusicFavoritesState(
        savedBannerDuration: const Duration(seconds: 3),
      );
      history = MusicSessionHistoryState();
      studio = MusicStudioController(bridge: bridge);
      benchmark = MusicBenchmarkTracker();
      prebufferTriggers = <String>[];
      freshStarts = <int>[];
      localAttempts = <String>[];
      lateWaitCalls = 0;
      notifyCalls = 0;
      opGen = 1;
      disposed = false;
      tune = const MusicTuneConfig(presetId: 'lofi_night');
      onLocalPlay = (track, resume) {
        opGen++;
        return true;
      };

      orchestrator = MusicEndlessOrchestrator(
        bridge: bridge,
        scheduler: EndlessRadioScheduler(nextRandom01: () => 0.0),
        tracker: tracker,
        replay: replay,
        prebuffer: prebuffer,
        snap: snap,
        favoritesState: favoritesState,
        history: history,
        studioController: studio,
        benchmark: benchmark,
        nowMs: () => 100000,
        currentTune: () => tune,
        currentOpGen: () => opGen,
        bumpOpGen: () => ++opGen,
        isDisposed: () => disposed,
        onTriggerPrebuffer: prebufferTriggers.add,
        onEnterLateWait: () => lateWaitCalls++,
        onNotify: () => notifyCalls++,
        onStartNewSegment: (gen, {continueRolling = false}) async {
          freshStarts.add(gen);
        },
        onPlayLocalTrack: (track, {required resumeRadioAfter}) async {
          localAttempts.add(track.id);
          return onLocalPlay(track, resumeRadioAfter);
        },
      );
    });

    tearDown(() {
      prebuffer.dispose();
      studio.dispose();
    });

    test('pickInstantLocalSlot suppresses local pick in rolling non-critical mode', () {
      history.replaceHistory(
        MusicSessionHistory(tracks: [_cachedTrack('c1')]),
      );
      tune = const MusicTuneConfig(
        presetId: 'lofi_night',
        rollingContinuation: true,
      );
      snap.thermalLevel = 'normal';
      expect(orchestrator.pickInstantLocalSlot(), isNull);

      snap.thermalLevel = 'critical';
      expect(orchestrator.pickInstantLocalSlot()?.track?.id, 'c1');
    });

    test('scheduleNextForCurrentTurn claims turn once and triggers fresh prebuffer', () {
      expect(orchestrator.scheduleNextForCurrentTurn('seg_1'), isTrue);
      expect(prebufferTriggers, ['seg_1']);

      // Second call on same turn is rejected by idempotent turn claim.
      expect(orchestrator.scheduleNextForCurrentTurn('seg_1'), isFalse);
      expect(prebufferTriggers.length, 1);
    });

    test('stageSlot skips when busy with favorite/benchmark and clears loading on failure', () async {
      final track = _cachedTrack('c1').toCatalogTrack();
      final slot = ScheduledRadioSlot(
        source: RadioSlotSource.cached,
        track: track,
      );

      snap.playingFavoriteId = 'fav_1';
      await orchestrator.stageSlot(slot);
      expect(bridge.musicStageLocalNextCalls, isEmpty);

      snap.playingFavoriteId = null;
      bridge.musicStageLocalNextResult = false;
      await orchestrator.stageSlot(slot);
      expect(bridge.musicStageLocalNextCalls.length, 1);
      expect(replay.loading, isFalse);
      expect(replay.trackId, isNull);
    });

    test('startLocalRadioSlot falls through to alternative candidate then fresh segment', () async {
      final c1 = _cachedTrack('c1', seed: 1001);
      final c2 = _cachedTrack('c2', seed: 1002);
      history.replaceHistory(MusicSessionHistory(tracks: [c1, c2]));
      onLocalPlay = (track, _) {
        opGen++;
        orchestrator.lastLocalStartErrorCode = 'FILE_MISSING';
        return false;
      };

      final ok = await orchestrator.startLocalRadioSlot(
        c1.toCatalogTrack(),
        resumeRadioAfter: true,
      );
      expect(ok, isFalse);
      expect(localAttempts, ['c1', 'c2']);
      expect(freshStarts.length, 1);
      expect(lateWaitCalls, 0);
    });

    test('startLocalRadioSlot stops retrying on superseded error code', () async {
      final c1 = _cachedTrack('c1', seed: 1001);
      final c2 = _cachedTrack('c2', seed: 1002);
      history.replaceHistory(MusicSessionHistory(tracks: [c1, c2]));
      onLocalPlay = (track, _) {
        opGen++;
        orchestrator.lastLocalStartErrorCode = 'SUPERSEDED';
        return false;
      };

      final ok = await orchestrator.startLocalRadioSlot(
        c1.toCatalogTrack(),
        resumeRadioAfter: true,
      );
      expect(ok, isFalse);
      expect(localAttempts, ['c1']);
      expect(freshStarts, isEmpty);
    });

    test('startLocalRadioSlot enters late thermal wait instead of fresh start when critical', () async {
      final c1 = _cachedTrack('c1', seed: 1001);
      history.replaceHistory(MusicSessionHistory(tracks: [c1]));
      snap.thermalLevel = 'critical';
      snap.state = MusicPlaybackState.playing;
      onLocalPlay = (track, _) {
        opGen++;
        orchestrator.lastLocalStartErrorCode = 'FILE_MISSING';
        return false;
      };

      final ok = await orchestrator.startLocalRadioSlot(
        c1.toCatalogTrack(),
        resumeRadioAfter: true,
      );
      expect(ok, isFalse);
      expect(freshStarts, isEmpty);
      expect(snap.state, MusicPlaybackState.idle);
      expect(lateWaitCalls, 1);
      expect(notifyCalls, 1);
    });
  });
}
