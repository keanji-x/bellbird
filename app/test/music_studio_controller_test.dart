import 'dart:async';
import 'dart:convert';

import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/player/music_session_history_state.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_store.dart';
import 'package:bellbird/features/infinity_fm/studio/music_benchmark_tracker.dart';
import 'package:bellbird/features/infinity_fm/studio/music_studio_controller.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_voice_platform_bridge.dart';

class _TestStudioBridge extends FakeVoicePlatformBridge {
  Completer<String?>? loadGate;
  bool throwOnLoad = false;
  bool saveResult = true;
  bool throwOnSave = false;
  final List<Completer<bool>> saveGates = <Completer<bool>>[];
  final List<String> savedPayloads = <String>[];
  int loadCalls = 0;

  @override
  Future<String?> musicLoadStudioJson() async {
    loadCalls++;
    if (throwOnLoad) {
      throw StateError('disk read failed');
    }
    final gate = loadGate;
    if (gate != null) return gate.future;
    return musicStudioJson;
  }

  @override
  Future<bool> musicSaveStudioJson(String json) async {
    musicSaveStudioCalls++;
    savedPayloads.add(json);
    if (throwOnSave) {
      throw StateError('disk write failed');
    }
    if (saveGates.isNotEmpty) {
      final gate = saveGates.removeAt(0);
      final ok = await gate.future;
      if (ok) musicStudioJson = json;
      return ok;
    }
    if (!saveResult) return false;
    musicStudioJson = json;
    return true;
  }
}

MusicCachedTrack _track(String id, {int durationMs = 28000}) => MusicCachedTrack(
  id: id,
  title: 'Track $id',
  presetId: 'lofi_night',
  seed: 1001,
  bpm: 84,
  caption: 'warm lo-fi',
  durationMs: durationMs,
  sizeBytes: 1024,
  createdAtMs: 1,
);

void main() {
  group('MusicStudioController', () {
    test('ensureLoaded coalesces concurrent loads and retries after failure', () async {
      final bridge = _TestStudioBridge()..throwOnLoad = true;
      final ctrl = MusicStudioController(bridge: bridge);

      await ctrl.ensureLoaded();
      expect(ctrl.isLoaded, isFalse);
      expect(bridge.loadCalls, 1);

      bridge
        ..throwOnLoad = false
        ..loadGate = Completer<String?>();
      final f1 = ctrl.ensureLoaded();
      final f2 = ctrl.ensureLoaded();
      expect(bridge.loadCalls, 2);

      bridge.loadGate!.complete(null);
      await Future.wait([f1, f2]);
      expect(ctrl.isLoaded, isTrue);

      await ctrl.ensureLoaded();
      expect(bridge.loadCalls, 2);
      ctrl.dispose();
    });

    test('serializes concurrent mutations without losing edits', () async {
      final gate1 = Completer<bool>();
      final gate2 = Completer<bool>();
      final bridge = _TestStudioBridge()..saveGates.addAll([gate1, gate2]);
      var now = 1000;
      final ctrl = MusicStudioController(bridge: bridge, nowMs: () => ++now);

      final f1 = ctrl.createCustomStation(
        frequencyMhz: 90.2,
        name: 'Late Tape',
        caption: 'dusty cassette lo-fi beats',
        bpm: 82,
        paletteIndex: 0,
      );
      final f2 = ctrl.saveLyricDraft(
        title: 'Midnight Verse',
        rawLyrics: 'city lights drift past the glass',
      );

      await pumpEventQueue();
      // Second mutation must wait for first save gate to settle.
      expect(bridge.savedPayloads.length, 1);
      gate1.complete(true);
      await pumpEventQueue();

      expect(bridge.savedPayloads.length, 2);
      gate2.complete(true);

      final created = await f1;
      final draft = await f2;
      expect(created, isNotNull);
      expect(draft, isNotNull);

      final persisted = jsonDecode(bridge.musicStudioJson!) as Map<String, dynamic>;
      final customList = persisted['customStations'] as List<dynamic>;
      final lyricsList = persisted['lyrics'] as List<dynamic>;
      expect(customList.length, 1);
      expect(lyricsList.length, 1);
      expect(ctrl.customStations.single.id, created!.id);
      expect(ctrl.store.userLyrics.single.id, draft!.id);
      ctrl.dispose();
    });

    test('rolls back memory and invokes onRolledBack when save returns false', () async {
      final bridge = _TestStudioBridge()..saveResult = false;
      var rolledBack = 0;
      final ctrl = MusicStudioController(
        bridge: bridge,
        onRolledBack: () => rolledBack++,
      );
      await ctrl.ensureLoaded();
      final beforeJson = ctrl.store.toJsonString();

      final created = await ctrl.createCustomStation(
        frequencyMhz: 91.4,
        name: 'Fail FM',
        caption: 'ambient synth pad',
        bpm: 76,
        paletteIndex: 1,
      );
      expect(created, isNull);
      expect(rolledBack, 1);
      expect(ctrl.customStations, isEmpty);
      expect(ctrl.store.toJsonString(), beforeJson);

      final probeOk = await ctrl.commitBenchmarkRecord(
        const MusicQualityProbeRecord(
          mode: MusicRenderMode.extreme,
          elapsedMs: 4200,
          rtf: 0.41,
          testedAtMs: 123,
        ),
      );
      expect(probeOk, isFalse);
      expect(rolledBack, 2);
      expect(ctrl.probeRecords, isEmpty);
      ctrl.dispose();
    });

    test('rolls back memory when save throws an exception', () async {
      final bridge = _TestStudioBridge()..throwOnSave = true;
      var rolledBack = 0;
      final ctrl = MusicStudioController(
        bridge: bridge,
        onRolledBack: () => rolledBack++,
      );
      await ctrl.ensureLoaded();
      final originalStation = ctrl.stationById(FmStation.defaultStations.first.id);

      final updated = await ctrl.saveStationEdit(
        id: originalStation.id,
        customName: 'Broken Edit',
        bpm: 132,
      );
      expect(updated, isNull);
      expect(rolledBack, 1);
      expect(
        ctrl.stationById(originalStation.id).customName,
        originalStation.customName,
      );
      expect(ctrl.stationById(originalStation.id).bpm, originalStation.bpm);
      ctrl.dispose();
    });

    test('deleteLyricDraft keeps memory intact when disk write fails', () async {
      final bridge = _TestStudioBridge();
      final deletedIds = <String>[];
      final ctrl = MusicStudioController(
        bridge: bridge,
        nowMs: () => 5000,
        onLyricDeleted: deletedIds.add,
      );
      final saved = await ctrl.saveLyricDraft(
        title: 'Keep Me',
        rawLyrics: 'raindrops keep falling on the roof',
      );
      expect(saved, isNotNull);

      bridge.saveResult = false;
      expect(await ctrl.deleteLyricDraft(saved!.id), isFalse);
      expect(ctrl.lyricById(saved.id), isNotNull);
      expect(deletedIds, isEmpty);

      bridge
        ..saveResult = true
        ..throwOnSave = true;
      expect(await ctrl.deleteLyricDraft(saved.id), isFalse);
      expect(ctrl.lyricById(saved.id), isNotNull);
      expect(deletedIds, isEmpty);

      bridge.throwOnSave = false;
      expect(await ctrl.deleteLyricDraft(saved.id), isTrue);
      expect(ctrl.lyricById(saved.id), isNull);
      expect(deletedIds, [saved.id]);
      ctrl.dispose();
    });

    test('suppresses outbound callbacks after dispose on delayed save success and rollback', () async {
      // Case 1: delayed success across station edit & lyric save/delete & benchmark.
      final gateSuccess = Completer<bool>();
      final bridgeSuccess = _TestStudioBridge()..saveGates.add(gateSuccess);
      var callbacksSuccess = 0;
      final ctrlSuccess = MusicStudioController(
        bridge: bridgeSuccess,
        onLoaded: () => callbacksSuccess++,
        onRolledBack: () => callbacksSuccess++,
        onStationUpdated: (_) => callbacksSuccess++,
        onStationDeleted: (_, _) => callbacksSuccess++,
        onLyricSaved: (_) => callbacksSuccess++,
        onLyricDeleted: (_) => callbacksSuccess++,
        onBenchmarkCommitted: (_, _) => callbacksSuccess++,
      );
      await ctrlSuccess.ensureLoaded();
      callbacksSuccess = 0;

      final stationId = FmStation.defaultStations.first.id;
      final editFuture = ctrlSuccess.saveStationEdit(
        id: stationId,
        customName: 'Post-Dispose Edit',
      );
      await pumpEventQueue();
      expect(bridgeSuccess.savedPayloads.length, 1);

      ctrlSuccess.dispose();
      gateSuccess.complete(true);
      expect(await editFuture, isNotNull);
      expect(callbacksSuccess, 0);

      // Case 2: delayed failure triggers memory rollback without firing callbacks.
      final gateFail = Completer<bool>();
      final bridgeFail = _TestStudioBridge()..saveGates.add(gateFail);
      var callbacksFail = 0;
      final ctrlFail = MusicStudioController(
        bridge: bridgeFail,
        onLoaded: () => callbacksFail++,
        onRolledBack: () => callbacksFail++,
        onStationUpdated: (_) => callbacksFail++,
        onStationDeleted: (_, _) => callbacksFail++,
        onLyricSaved: (_) => callbacksFail++,
        onLyricDeleted: (_) => callbacksFail++,
        onBenchmarkCommitted: (_, _) => callbacksFail++,
      );
      await ctrlFail.ensureLoaded();
      callbacksFail = 0;
      final originalName = ctrlFail.stationById(stationId).customName;

      final failFuture = ctrlFail.saveStationEdit(
        id: stationId,
        customName: 'Should Roll Back',
      );
      await pumpEventQueue();
      expect(bridgeFail.savedPayloads.length, 1);

      ctrlFail.dispose();
      gateFail.complete(false);
      expect(await failFuture, isNull);
      expect(ctrlFail.stationById(stationId).customName, originalName);
      expect(callbacksFail, 0);

      // Case 3: delayed benchmark commit failure rolls back silently.
      final gateBench = Completer<bool>();
      final bridgeBench = _TestStudioBridge()..saveGates.add(gateBench);
      var callbacksBench = 0;
      final ctrlBench = MusicStudioController(
        bridge: bridgeBench,
        onRolledBack: () => callbacksBench++,
        onBenchmarkCommitted: (_, _) => callbacksBench++,
      );
      await ctrlBench.ensureLoaded();
      final benchFuture = ctrlBench.commitBenchmarkRecord(
        const MusicQualityProbeRecord(
          mode: MusicRenderMode.extreme,
          elapsedMs: 3000,
          rtf: 0.29,
          testedAtMs: 999,
        ),
      );
      await pumpEventQueue();
      ctrlBench.dispose();
      gateBench.complete(false);
      expect(await benchFuture, isFalse);
      expect(ctrlBench.probeRecords, isEmpty);
      expect(callbacksBench, 0);
    });
  });

  group('MusicBenchmarkTracker', () {
    test('tracks prepareMode -> begin -> composing -> renderComplete -> recorded', () {
      var now = 1000;
      final tracker = MusicBenchmarkTracker(nowMs: () => now);

      tracker.prepareMode(MusicRenderMode.turbo);
      expect(tracker.probingRenderMode, MusicRenderMode.turbo);
      expect(tracker.probeError, isNull);

      tracker.begin('probe_1');
      expect(tracker.isActiveFor('probe_1'), isTrue);
      expect(tracker.startedAtMs, 1000);
      expect(tracker.timingFromComposing, isFalse);

      // Composing resets start timestamp once.
      now = 1500;
      expect(
        tracker.handleRenderStage(
          eventSegmentId: 'probe_1',
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.composingLm,
          renderComplete: false,
          error: null,
          segmentChanged: false,
        ),
        isNull,
      );
      expect(tracker.timingFromComposing, isTrue);
      expect(tracker.startedAtMs, 1500);

      // Subsequent composing event does not shift start time.
      now = 2200;
      expect(
        tracker.handleRenderStage(
          eventSegmentId: 'probe_1',
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.composingLm,
          renderComplete: false,
          error: null,
          segmentChanged: false,
        ),
        isNull,
      );
      expect(tracker.startedAtMs, 1500);

      // renderComplete emits record exactly once and preserves segmentId isolation.
      now = 6620;
      final record = tracker.handleRenderStage(
        eventSegmentId: 'probe_1',
        state: MusicPlaybackState.playing,
        stage: MusicGenStage.none,
        renderComplete: true,
        error: null,
        segmentChanged: false,
      );
      expect(record, isNotNull);
      expect(record!.mode, MusicRenderMode.turbo);
      expect(record.elapsedMs, 5120);
      expect(record.rtf, closeTo(5120 / (kProbeSegmentDurationSecs * 1000.0), 1e-9));
      expect(tracker.recorded, isTrue);
      expect(tracker.probingRenderMode, isNull);
      expect(tracker.isActiveFor('probe_1'), isTrue);

      // Duplicate renderComplete does not emit again.
      now = 9000;
      expect(
        tracker.handleRenderStage(
          eventSegmentId: 'probe_1',
          state: MusicPlaybackState.playing,
          stage: MusicGenStage.none,
          renderComplete: true,
          error: null,
          segmentChanged: false,
        ),
        isNull,
      );

      // Idle clears tracking cleanly.
      expect(
        tracker.handleRenderStage(
          eventSegmentId: 'probe_1',
          state: MusicPlaybackState.idle,
          stage: MusicGenStage.none,
          renderComplete: false,
          error: null,
          segmentChanged: false,
        ),
        isNull,
      );
      expect(tracker.hasActiveSegment, isFalse);
      expect(tracker.probeError, isNull);
    });

    test('handles clear(error), error event, and attachRestored', () {
      final tracker = MusicBenchmarkTracker(nowMs: () => 2000);
      tracker
        ..prepareMode(MusicRenderMode.extreme)
        ..begin('probe_err');

      tracker.clear(error: 'START_FAILED');
      expect(tracker.hasActiveSegment, isFalse);
      expect(tracker.mode, isNull);
      expect(tracker.probeError, 'START_FAILED');

      tracker
        ..prepareMode(MusicRenderMode.extreme)
        ..begin('probe_err_2');
      expect(tracker.probeError, isNull);
      tracker.handleRenderStage(
        eventSegmentId: '',
        state: MusicPlaybackState.error,
        stage: MusicGenStage.none,
        renderComplete: false,
        error: null,
        segmentChanged: false,
      );
      expect(tracker.hasActiveSegment, isFalse);
      expect(tracker.probeError, 'PROBE_FAILED');

      tracker.attachRestored('probe_restored');
      expect(tracker.isActiveFor('probe_restored'), isTrue);
      expect(tracker.matchesEither('other', 'probe_restored'), isTrue);
      expect(tracker.recorded, isTrue);
      expect(tracker.probingRenderMode, isNull);
    });
  });

  group('MusicSessionHistoryState', () {
    test('tracks only the single most recently left track ID and pops it', () {
      final state = MusicSessionHistoryState();
      expect(state.hasPreviousTrack, isFalse);
      expect(state.popPreviousTrack(), isNull);

      state.recordPreviousTrack('');
      state.recordPreviousTrack('   ');
      state.recordPreviousTrack('a', nextId: 'a');
      expect(state.hasPreviousTrack, isFalse);

      state.recordPreviousTrack('a', nextId: 'b');
      expect(state.hasPreviousTrack, isTrue);
      expect(state.previousTrackId, 'a');

      state.recordPreviousTrack('fav_uncached', nextId: 'c');
      expect(state.previousTrackId, 'fav_uncached');

      expect(state.popPreviousTrack(), 'fav_uncached');
      expect(state.hasPreviousTrack, isFalse);
      expect(state.previousTrackId, isNull);
    });

    test('resolves previous track using single recorded ID then ring fallback', () {
      final state = MusicSessionHistoryState()
        ..replaceHistory(
          MusicSessionHistory(
            lastTrackId: 'c',
            lastPositionMs: 1200,
            tracks: [_track('c'), _track('b'), _track('a')],
          ),
        );

      state.recordPreviousTrack('a', nextId: 'fav_x');
      state.recordPreviousTrack('fav_x', nextId: 'c');

      // Single recorded ID 'fav_x' is not cached -> fall straight through to ring neighbor 'b' (NOT 'a').
      expect(state.resolvePreviousTrack('c')?.id, 'b');

      // When the single recorded ID IS cached, prefer it over ring neighbor.
      state.recordPreviousTrack('a', nextId: 'c');
      expect(state.resolvePreviousTrack('c')?.id, 'a');

      // After clearing on deactivate, falls back to ring neighbor 'b'.
      state.resetForDeactivate();
      expect(state.resolvePreviousTrack('c')?.id, 'b');
    });

    test('integration: MusicRadioController.skipPrevious selects B after A -> uncached favorite X -> C', () async {
      final fake = FakeVoicePlatformBridge(
        engineStatus: const EngineStatus(
          ready: true,
          modelName: 'ace_flash.qtts',
          modelSourceKey: 'bbpack:ace-npu-v79:0123456789ab',
          htpActive: true,
          modality: 'music',
        ),
      )..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_c',
          lastPositionMs: 0,
          tracks: [_track('trk_c'), _track('trk_b'), _track('trk_a')],
        );
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();

      // A -> uncached favorite X -> C
      expect(await ctrl.playCachedTrack('trk_a'), isTrue);
      expect(await ctrl.playFavorite('fav_x_uncached'), isTrue);
      expect(await ctrl.playCachedTrack('trk_c'), isTrue);
      await pumpEventQueue();
      fake.musicPlayedCachedTracks.clear();

      await ctrl.skipPrevious();
      expect(fake.musicPlayedCachedTracks.single.id, 'trk_b');
      ctrl.dispose();
    });

    test('findResumeCandidate clamps position and respects dismissal/active state', () {
      final state = MusicSessionHistoryState()
        ..replaceHistory(
          MusicSessionHistory(
            lastTrackId: 'trk_1',
            lastPositionMs: 999999,
            tracks: [_track('trk_1', durationMs: 25000), _track('trk_2')],
          ),
        );

      expect(
        state.findResumeCandidate(isIdle: false, hasActivePlayback: false),
        isNull,
      );
      expect(
        state.findResumeCandidate(isIdle: true, hasActivePlayback: true),
        isNull,
      );

      final applied = state.applyResumeCandidateIfIdle(
        isIdle: true,
        hasActivePlayback: false,
      );
      expect(applied?.track.id, 'trk_1');
      expect(applied?.positionMs, 25000);
      expect(state.resumeCandidate?.id, 'trk_1');
      expect(state.resumePositionMs, 25000);

      state.updateResumePosition(12000);
      expect(state.resumePositionMs, 12000);
      expect(state.history.lastPositionMs, 12000);

      state.promoteTrackToFront(_track('trk_2'), positionMs: 0);
      expect(state.recentTracks.first.id, 'trk_2');
      expect(state.history.lastTrackId, 'trk_2');

      state.clearResumeCandidate(dismiss: true);
      expect(
        state.applyResumeCandidateIfIdle(isIdle: true, hasActivePlayback: false),
        isNull,
      );
      state.resetResumeDismissal();
      expect(
        state.findResumeCandidate(isIdle: true, hasActivePlayback: false)?.track.id,
        'trk_2',
      );
    });
  });
}
