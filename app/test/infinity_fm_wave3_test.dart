import 'dart:async';

import 'package:bellbird/core/design/braun_play_button.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_localizations.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/braun_dot_matrix_wave.dart';
import 'package:bellbird/features/infinity_fm/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/lyrics_notebook.dart';
import 'package:bellbird/features/infinity_fm/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/radio_library_sheet.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

EngineStatus _musicReadyStatus() => const EngineStatus(
  ready: true,
  modelName: 'music-test.qtts',
  htpActive: true,
  modality: 'music',
);

MusicCachedTrack _track(String id, {String title = 'Midnight Sketch', int ms = 28000}) =>
    MusicCachedTrack(
      id: id,
      title: title,
      presetId: 'lofi_piano',
      seed: 1001,
      bpm: 84,
      caption: 'felt piano',
      durationMs: ms,
      sizeBytes: 5_000_000,
      createdAtMs: 1_700_000_000_000,
    );

Widget _wrap({
  required Widget child,
  Locale locale = const Locale('en'),
  double width = 360,
  double textScale = 1.0,
  bool disableAnimations = false,
}) => MaterialApp(
  locale: locale,
  supportedLocales: AppLocalizations.supportedLocales,
  localizationsDelegates: AppLocalizations.localizationsDelegates,
  home: MediaQuery(
    data: MediaQueryData(
      size: Size(width, 720),
      textScaler: TextScaler.linear(textScale),
      disableAnimations: disableAnimations,
    ),
    child: SizedBox(width: width, height: 720, child: Scaffold(body: child)),
  ),
);

void main() {
  group('Wave 3 controller lifecycle & resume', () {
    test('dispose detaches without calling musicStop; deactivate stops', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus());
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();
      expect(fake.musicStopCount, 0);

      ctrl.dispose();
      await pumpEventQueue();
      expect(fake.musicStopCount, 0);
      expect(fake.musicEventsController.hasListener, isFalse);

      final ctrl2 = MusicRadioController(bridge: fake);
      await ctrl2.activate();
      await ctrl2.deactivate();
      expect(fake.musicStopCount, 1);
      ctrl2.dispose();
    });

    test('cold-start activate surfaces last track cursor and resumes from disk', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_last',
          lastPositionMs: 12000,
          tracks: [_track('trk_last', title: 'Rain Tape', ms: 28000)],
        );
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();

      expect(ctrl.resumeCandidate?.id, 'trk_last');
      expect(ctrl.positionMs, 12000);
      expect(ctrl.durationMs, 28000);

      await ctrl.togglePlayPause();
      expect(fake.musicStartCalls, isEmpty);
      expect(fake.musicPlayedCachedTracks.length, 1);
      expect(fake.musicPlayedCachedTracks.single.id, 'trk_last');
      expect(fake.musicPlayedCachedTracks.single.startPositionMs, 12000);
      ctrl.dispose();
    });

    test('skipPrevious seeks to 0 when >3s else plays previous cached track', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_a',
          lastPositionMs: 0,
          tracks: [_track('trk_a', title: 'A'), _track('trk_b', title: 'B')],
        );
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();

      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_a',
          positionMs: 5200,
          durationMs: 28000,
          seekableMs: 28000,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      await ctrl.skipPrevious();
      expect(fake.musicSeekCalls, [0]);
      expect(fake.musicPlayedCachedTracks, isEmpty);

      // At <= 3s, skipPrevious refreshes history and switches to previous track in ring cache.
      await ctrl.skipPrevious();
      expect(fake.musicPlayedCachedTracks.single.id, 'trk_b');
      expect(fake.musicPlayedCachedTracks.single.startPositionMs, 0);
      ctrl.dispose();
    });

    test('P1-1: fresh controllers mint globally unique safe random segmentIds', () async {
      final safeIdRe = RegExp(r'^[A-Za-z0-9_-]{1,64}$');
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus());
      final c1 = MusicRadioController(bridge: fake);
      await c1.activate();
      await c1.togglePlayPause();
      final id1 = fake.musicStartCalls.last.segmentId;
      c1.dispose();

      final c2 = MusicRadioController(bridge: fake);
      await c2.activate();
      await c2.togglePlayPause();
      final id2 = fake.musicStartCalls.last.segmentId;
      expect(id1, startsWith('seg_'));
      expect(id2, startsWith('seg_'));
      expect(safeIdRe.hasMatch(id1), isTrue);
      expect(safeIdRe.hasMatch(id2), isTrue);
      expect(id1, isNot(equals(id2)));

      await c2.probeRenderMode(MusicRenderMode.extreme);
      final probeId = fake.musicStartCalls.last.segmentId;
      expect(probeId, startsWith('probe_'));
      expect(safeIdRe.hasMatch(probeId), isTrue);
      c2.dispose();
    });

    test('P1-3: activate restores continuousRadioActive, segmentId, and presetId from live host', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicState = const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_live_1',
          presetId: 'city_pop',
          positionMs: 9000,
          durationMs: 28000,
          eventSeq: 7,
        );
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();
      expect(ctrl.continuousRadioActive, isTrue);
      expect(ctrl.segmentId, 'seg_live_1');
      expect(ctrl.tune.presetId, 'city_pop');
      ctrl.dispose();

      // Paused radio session also restores continuousRadioActive.
      fake.musicState = const MusicPlaybackEvent(
        state: MusicPlaybackState.paused,
        segmentId: 'seg_live_2',
        presetId: 'rainy_jazz',
        positionMs: 4000,
        durationMs: 28000,
        eventSeq: 9,
      );
      final ctrlPaused = MusicRadioController(bridge: fake);
      await ctrlPaused.activate();
      expect(ctrlPaused.continuousRadioActive, isTrue);
      expect(ctrlPaused.segmentId, 'seg_live_2');
      expect(ctrlPaused.tune.presetId, 'rainy_jazz');
      ctrlPaused.dispose();

      // Favorite and probe sessions must NOT enable continuousRadioActive.
      fake.musicState = const MusicPlaybackEvent(
        state: MusicPlaybackState.playing,
        segmentId: 'fav_clip_1',
        presetId: 'favorite',
        eventSeq: 11,
      );
      final ctrlFav = MusicRadioController(bridge: fake);
      await ctrlFav.activate();
      expect(ctrlFav.continuousRadioActive, isFalse);
      expect(ctrlFav.playingFavoriteId, 'fav_clip_1');
      ctrlFav.dispose();

      fake.musicState = const MusicPlaybackEvent(
        state: MusicPlaybackState.generating,
        segmentId: 'probe_abc123',
        presetId: 'lofi_piano',
        eventSeq: 12,
      );
      final ctrlProbe = MusicRadioController(bridge: fake);
      await ctrlProbe.activate();
      expect(ctrlProbe.continuousRadioActive, isFalse);
      ctrlProbe.dispose();
    });

    test('P1-4: deactivate to TTS then activate back accepts lower eventSeq and clears explicitlyStopped', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_saved',
          lastPositionMs: 5000,
          tracks: [_track('trk_saved', ms: 28000)],
        );
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_old',
          positionMs: 4000,
          eventSeq: 50,
        ),
      );
      await pumpEventQueue();

      await ctrl.deactivate();
      // Native restarted with lower eventSeq after returning from TTS.
      fake.musicState = null;
      await ctrl.activate();
      expect(ctrl.resumeCandidate?.id, 'trk_saved');
      await ctrl.togglePlayPause(); // plays cached track with resumeRadioAfter: true

      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_saved',
          positionMs: 8500,
          durationMs: 28000,
          seekableMs: 28000,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.positionMs, 8500);
      expect(ctrl.continuousRadioActive, isTrue);
      ctrl.dispose();
    });

    test('P1-6: skipPrevious refreshes stale history and finds just-finished track A', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicSessionHistory = const MusicSessionHistory();
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();

      // Track A just finished archiving; track B is streaming at 1.2s (not yet in cache).
      fake.musicSessionHistory = MusicSessionHistory(
        lastTrackId: 'trk_just_finished_a',
        lastPositionMs: 28000,
        tracks: [_track('trk_just_finished_a', title: 'Track A')],
      );
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_b_live',
          positionMs: 1200,
          durationMs: 28000,
          seekableMs: 4000,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();

      await ctrl.skipPrevious();
      expect(fake.musicPlayedCachedTracks.length, 1);
      expect(fake.musicPlayedCachedTracks.single.id, 'trk_just_finished_a');
      ctrl.dispose();
    });

    test('P2-2 & P2-3: selectPreset clears cold-start resume cursor and start/prebuffer forward lyricId', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_old_lofi',
          lastPositionMs: 15000,
          tracks: [_track('trk_old_lofi')],
        );
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();
      expect(ctrl.resumeCandidate?.id, 'trk_old_lofi');

      // Switch station while idle -> old resume cursor cleared.
      await ctrl.selectPreset('city_pop');
      expect(ctrl.resumeCandidate, isNull);
      expect(ctrl.positionMs, 0);

      // Even a fresh loadSessionHistory call must not resurrect the dismissed cursor.
      await ctrl.loadSessionHistory();
      expect(ctrl.resumeCandidate, isNull);

      // Ignore seek while generating with no buffer.
      final draft = const LyricDraft(
        id: 'lyr_abc',
        title: 'Test Poem',
        rawLyrics: 'Line one\nLine two',
        updatedAtMs: 1,
      );
      await ctrl.applyTune(
        ctrl.tune.copyWith(customLyrics: draft.rawLyrics, activeLyricId: draft.id),
        startImmediately: true,
      );
      expect(fake.musicStartLyricIds.last, 'lyr_abc');
      expect(await ctrl.seekToMs(1000), isFalse);

      // Trigger prebuffer via npuReleased and verify lyricId is forwarded.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: fake.musicStartCalls.last.segmentId,
          positionMs: 1000,
          durationMs: 28000,
          npuReleased: true,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferLyricIds.last, 'lyr_abc');
      ctrl.dispose();
    });

    test('R2 P1-3: activate restores prebufferedSegmentId, bufferedNext, and prebufferStage from host', () async {
      // Case A: in-flight prebuffer restored with exact prebufferSegmentId and progress.
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicState = const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_fg_a',
          presetId: 'lofi_piano',
          positionMs: 10000,
          durationMs: 28000,
          bufferedNext: false,
          prebufferSegmentId: 'seg_prebuf_b',
          prebufferStage: MusicGenStage.renderingFlow,
          prebufferStageCurrent: 4,
          prebufferStageTotal: 10,
          eventSeq: 5,
        );
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();
      expect(ctrl.prebuffering, isTrue);
      expect(ctrl.prebufferStage, MusicGenStage.renderingFlow);
      expect(ctrl.prebufferStageCurrent, 4);
      expect(ctrl.prebufferStageTotal, 10);

      // Matching cancellation event for restored segmentId must clear prebuffering.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_fg_a',
          prebufferCancelled: true,
          prebufferSegmentId: 'seg_prebuf_b',
          reason: 'thermal_critical',
          eventSeq: 6,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.prebuffering, isFalse);
      ctrl.dispose();

      // Case B: ready bufferedNext restored with segment identity intact.
      fake.musicState = const MusicPlaybackEvent(
        state: MusicPlaybackState.playing,
        segmentId: 'seg_fg_a',
        presetId: 'city_pop',
        positionMs: 20000,
        durationMs: 28000,
        bufferedNext: true,
        bufferedMs: 28000,
        prebufferSegmentId: 'seg_ready_b',
        eventSeq: 8,
      );
      final ctrlReady = MusicRadioController(bridge: fake);
      await ctrlReady.activate();
      expect(ctrlReady.bufferedNext, isTrue);
      expect(ctrlReady.bufferedMs, 28000);
      await ctrlReady.skipNext();
      expect(fake.musicCrossfadeCount, 1);
      ctrlReady.dispose();
    });

    test('R2 P1-5: skipPrevious returns to cached track A after switching to live track B', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_a',
          lastPositionMs: 0,
          tracks: [
            _track('trk_c', title: 'C'),
            _track('trk_b', title: 'B'),
            _track('trk_a', title: 'A'),
          ],
        );
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();

      // Resume cached track A with continuous radio enabled.
      expect(await ctrl.playCachedTrack('trk_a', resumeRadioAfter: true), isTrue);
      // Track A auto-transitions to the prebuffered live track B at 1.2s.
      final autoNextSegId = fake.musicPrebufferCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: autoNextSegId,
          positionMs: 1200,
          durationMs: 28000,
          seekableMs: 4000,
          eventSeq: 10,
        ),
      );
      await pumpEventQueue();
      fake.musicPlayedCachedTracks.clear();

      // Pressing Previous at <=3s must return directly to cached track A (NOT C!).
      await ctrl.skipPrevious();
      expect(fake.musicPlayedCachedTracks.single.id, 'trk_a');

      // Manual skipNext from cached track A to live track C -> Previous returns to A.
      await ctrl.skipNext();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: fake.musicStartCalls.last.segmentId,
          positionMs: 900,
          durationMs: 28000,
          seekableMs: 2000,
          eventSeq: 11,
        ),
      );
      await pumpEventQueue();
      fake.musicPlayedCachedTracks.clear();

      await ctrl.skipPrevious();
      expect(fake.musicPlayedCachedTracks.single.id, 'trk_a');
      ctrl.dispose();
    });

    test('R2 P2-1: seekToMs is suppressed while musicPlayCachedTrack is still loading WAV', () async {
      final completer = Completer<({bool ok, String code})>();
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_load',
          lastPositionMs: 0,
          tracks: [_track('trk_load', ms: 28000)],
        )
        ..musicPlayCachedCompleter = completer;
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();

      final playFuture = ctrl.playCachedTrack('trk_load');
      await pumpEventQueue();
      expect(ctrl.isLoadingCachedTrack, isTrue);

      // Racing seek during WAV load must be ignored and never dispatched to native.
      expect(await ctrl.seekToMs(8000), isFalse);
      expect(fake.musicSeekCalls, isEmpty);

      completer.complete((ok: true, code: 'OK'));
      expect(await playFuture, isTrue);
      expect(ctrl.isLoadingCachedTrack, isFalse);

      // Once loaded, seek works normally.
      expect(await ctrl.seekToMs(8000), isTrue);
      expect(fake.musicSeekCalls, [8000]);
      ctrl.dispose();
    });

    test('R3 P1-3: late stale musicGetState snapshot during activate never rolls back live track B', () async {
      final getStateCompleter = Completer<MusicPlaybackEvent?>();
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicGetStateCompleter = getStateCompleter;
      final ctrl = MusicRadioController(bridge: fake);

      final activateFuture = ctrl.activate();
      await pumpEventQueue();

      // Live auto-advance to Track B arrives BEFORE initial musicGetState() resolves.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_b',
          presetId: 'city_pop',
          positionMs: 1200,
          durationMs: 28000,
          eventSeq: 12,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentId, 'seg_b');

      // Stale snapshot for Track A (eventSeq: 10) arrives late.
      getStateCompleter.complete(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_a',
          presetId: 'lofi_piano',
          positionMs: 27900,
          durationMs: 28000,
          eventSeq: 10,
        ),
      );
      await activateFuture;

      expect(ctrl.segmentId, 'seg_b');
      expect(ctrl.tune.presetId, 'city_pop');
      expect(ctrl.continuousRadioActive, isTrue);

      // Subsequent Track B progress event (eventSeq: 13) advances normally.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_b',
          presetId: 'city_pop',
          positionMs: 4200,
          durationMs: 28000,
          eventSeq: 13,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.positionMs, 4200);
      ctrl.dispose();

      // Unsequenced stale snapshot (eventSeq: 0) after live event must also be ignored.
      final getStateCompleter2 = Completer<MusicPlaybackEvent?>();
      final fake2 = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicGetStateCompleter = getStateCompleter2;
      final ctrl2 = MusicRadioController(bridge: fake2);
      final act2 = ctrl2.activate();
      await pumpEventQueue();
      fake2.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_b2',
          presetId: 'rainy_jazz',
          positionMs: 800,
          durationMs: 28000,
          eventSeq: 5,
        ),
      );
      await pumpEventQueue();
      getStateCompleter2.complete(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_a2',
          presetId: 'lofi_piano',
          positionMs: 27000,
          durationMs: 28000,
          eventSeq: 0,
        ),
      );
      await act2;
      expect(ctrl2.segmentId, 'seg_b2');
      expect(ctrl2.tune.presetId, 'rainy_jazz');
      ctrl2.dispose();
    });

    test('R3 P2-1: pause during in-flight WAV load preserves seek protection until load settles', () async {
      final completer = Completer<({bool ok, String code})>();
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_load_pause',
          lastPositionMs: 0,
          tracks: [_track('trk_load_pause', ms: 28000)],
        )
        ..musicPlayCachedCompleter = completer;
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();

      final playFuture = ctrl.playCachedTrack('trk_load_pause');
      await pumpEventQueue();
      expect(ctrl.isLoadingCachedTrack, isTrue);

      // User presses Pause while WAV is still reading off disk.
      await ctrl.togglePlayPause();
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.isLoadingCachedTrack, isTrue);
      expect(await ctrl.seekToMs(8000), isFalse);
      expect(fake.musicSeekCalls, isEmpty);

      // Intervening native paused event must not lift seek protection either.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: 'trk_load_pause',
          positionMs: 0,
          durationMs: 28000,
          seekableMs: 28000,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.isLoadingCachedTrack, isTrue);
      expect(await ctrl.seekToMs(8000), isFalse);
      expect(fake.musicSeekCalls, isEmpty);

      // Once WAV load finishes, seek protection lifts cleanly.
      completer.complete((ok: true, code: 'OK'));
      await playFuture;
      expect(ctrl.isLoadingCachedTrack, isFalse);
      expect(await ctrl.seekToMs(8000), isTrue);
      expect(fake.musicSeekCalls, [8000]);
      ctrl.dispose();
    });

    test('R4 P1-1: activate never rolls back live track B when snapshot A resolves before favorites finish', () async {
      final favoritesCompleter = Completer<List<MusicFavorite>>();
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicState = const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_a',
          presetId: 'lofi_piano',
          positionMs: 27800,
          durationMs: 28000,
          bufferedNext: true,
          bufferedMs: 28000,
          prebufferSegmentId: 'seg_b',
          eventSeq: 10,
        )
        ..musicListFavoritesCompleter = favoritesCompleter;
      final ctrl = MusicRadioController(bridge: fake);

      final activateFuture = ctrl.activate();
      await pumpEventQueue();
      expect(ctrl.segmentId, 'seg_a');

      // While loadFavorites() is still pending, auto-advance to track B arrives.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_b',
          presetId: 'city_pop',
          positionMs: 1100,
          durationMs: 28000,
          eventSeq: 12,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentId, 'seg_b');
      expect(ctrl.tune.presetId, 'city_pop');

      // Now finish loadFavorites() and let activate() finalize.
      favoritesCompleter.complete(const []);
      await activateFuture;

      expect(ctrl.segmentId, 'seg_b');
      expect(ctrl.tune.presetId, 'city_pop');
      expect(ctrl.continuousRadioActive, isTrue);

      // Subsequent track B events continue advancing cleanly.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_b',
          presetId: 'city_pop',
          positionMs: 4200,
          durationMs: 28000,
          eventSeq: 13,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.positionMs, 4200);
      ctrl.dispose();
    });

    test('R4 P1-2: first EventChannel frame before musicGetState restores prebufferedSegmentId and continuousRadioActive', () async {
      final getStateCompleter = Completer<MusicPlaybackEvent?>();
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicGetStateCompleter = getStateCompleter;
      final ctrl = MusicRadioController(bridge: fake);

      final activateFuture = ctrl.activate();
      await pumpEventQueue();

      // First EventChannel frame beats musicGetState() and carries prebufferSegmentId.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_fg_a',
          presetId: 'city_pop',
          positionMs: 12000,
          durationMs: 28000,
          bufferedNext: false,
          prebufferSegmentId: 'seg_prebuf_b',
          prebufferStage: MusicGenStage.renderingFlow,
          prebufferStageCurrent: 4,
          prebufferStageTotal: 10,
          eventSeq: 5,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.prebuffering, isTrue);
      expect(ctrl.prebufferStage, MusicGenStage.renderingFlow);
      expect(ctrl.prebufferStageCurrent, 4);
      expect(ctrl.continuousRadioActive, isTrue);
      expect(ctrl.tune.presetId, 'city_pop');

      // Heartbeat for restored prebufferSegmentId must NOT be filtered out.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_fg_a',
          positionMs: 14000,
          durationMs: 28000,
          bufferedNext: false,
          prebufferSegmentId: 'seg_prebuf_b',
          prebufferStage: MusicGenStage.renderingFlow,
          prebufferStageCurrent: 7,
          prebufferStageTotal: 10,
          eventSeq: 6,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.prebufferStageCurrent, 7);

      // Late stale musicGetState() returns older seq and is ignored.
      getStateCompleter.complete(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_fg_a',
          presetId: 'lofi_piano',
          positionMs: 9000,
          durationMs: 28000,
          eventSeq: 3,
        ),
      );
      await activateFuture;
      expect(ctrl.tune.presetId, 'city_pop');

      // Prebuffer completes, then EOF arrives and seamlessly crossfades to seg_prebuf_b.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_fg_a',
          positionMs: 25000,
          durationMs: 28000,
          bufferedNext: true,
          bufferedMs: 28000,
          prebufferSegmentId: 'seg_prebuf_b',
          eventSeq: 7,
        ),
      );
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'seg_fg_a',
          positionMs: 28000,
          durationMs: 28000,
          bufferedNext: true,
          bufferedMs: 28000,
          prebufferSegmentId: 'seg_prebuf_b',
          eventSeq: 8,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 1);

      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_prebuf_b',
          positionMs: 200,
          durationMs: 28000,
          eventSeq: 9,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentId, 'seg_prebuf_b');
      expect(ctrl.positionMs, 200);
      ctrl.dispose();
    });

    test('R5 P1: pause during activate loadFavorites never leaves snapshot flag stuck across cached playback and 256f probe', () async {
      final favoritesCompleter = Completer<List<MusicFavorite>>();
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicState = const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_live',
          presetId: 'lofi_piano',
          positionMs: 5000,
          durationMs: 28000,
          eventSeq: 1,
        )
        ..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_single',
          lastPositionMs: 0,
          tracks: [_track('trk_single', ms: 28000)],
        )
        ..musicListFavoritesCompleter = favoritesCompleter;
      int now = 1000;
      final ctrl = MusicRadioController(bridge: fake, nowMs: () => now);

      final activateFuture = ctrl.activate();
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.segmentId, 'seg_live');

      // Pause while loadFavorites() is still pending (increments _opGen).
      await ctrl.togglePlayPause();
      expect(ctrl.state, MusicPlaybackState.paused);

      // Finish activate() after Pause superseded it.
      favoritesCompleter.complete(const []);
      await activateFuture;

      // Play a single cached track (resumeRadioAfter: false).
      expect(
        await ctrl.playCachedTrack('trk_single', resumeRadioAfter: false),
        isTrue,
      );
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_single',
          positionMs: 500,
          durationMs: 28000,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.continuousRadioActive, isFalse);

      // Cached track ends naturally -> must NEVER trigger next segment generation.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_single',
          positionMs: 28000,
          durationMs: 28000,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.continuousRadioActive, isFalse);
      expect(fake.musicStartCalls, isEmpty);

      // Run a 256f probe next -> renderComplete must record normally.
      await ctrl.probeRenderMode(MusicRenderMode.studio);
      expect(fake.musicStartCalls, hasLength(1));
      final probeId = fake.musicStartCalls.single.segmentId;
      expect(probeId, startsWith('probe_'));

      now = 2000;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: probeId,
          stage: MusicGenStage.composingLm,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();

      now = 14500;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: probeId,
          positionMs: 100,
          durationMs: 10240,
          renderComplete: true,
          eventSeq: 5,
        ),
      );
      await pumpEventQueue();
      final record = ctrl.probeRecords[MusicRenderMode.studio];
      expect(record, isNotNull);
      expect(record!.elapsedMs, 12500);
      expect(ctrl.continuousRadioActive, isFalse);
      ctrl.dispose();
    });

    test('R6 P1-1: seekToMs during activate supersedes late snapshot and keeps single cached replay isolated', () async {
      final getStateCompleter = Completer<MusicPlaybackEvent?>();
      final favoritesCompleter = Completer<List<MusicFavorite>>();
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicGetStateCompleter = getStateCompleter
        ..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_single',
          lastPositionMs: 0,
          tracks: [_track('trk_single', ms: 28000)],
        )
        ..musicListFavoritesCompleter = favoritesCompleter;
      final ctrl = MusicRadioController(bridge: fake);

      final activateFuture = ctrl.activate();
      await pumpEventQueue();

      // A live event arrives before musicGetState() finishes, exposing seekableMs.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_live',
          presetId: 'lofi_piano',
          positionMs: 5000,
          durationMs: 28000,
          seekableMs: 28000,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.seekableMs, 28000);

      // User drags seekToMs while activate() is still awaiting musicGetState() + loadFavorites().
      expect(await ctrl.seekToMs(12000), isTrue);
      expect(ctrl.positionMs, 12000);
      expect(fake.musicSeekCalls, [12000]);

      // Late snapshot with higher seq arrives; !_awaitingInitialSnapshot drops it.
      getStateCompleter.complete(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_live',
          presetId: 'city_pop',
          positionMs: 3000,
          durationMs: 28000,
          seekableMs: 28000,
          eventSeq: 2,
        ),
      );
      favoritesCompleter.complete(const []);
      await activateFuture;

      expect(ctrl.positionMs, 12000);
      expect(ctrl.tune.presetId, 'lofi_piano');

      // Subsequent single cached replay must never start continuous radio playback.
      expect(
        await ctrl.playCachedTrack('trk_single', resumeRadioAfter: false),
        isTrue,
      );
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_single',
          positionMs: 500,
          durationMs: 28000,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.continuousRadioActive, isFalse);

      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_single',
          positionMs: 28000,
          durationMs: 28000,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.continuousRadioActive, isFalse);
      expect(fake.musicStartCalls, isEmpty);
      ctrl.dispose();
    });

    test('R6 P1-2: remote pause during activate supersedes late snapshot and keeps single cached replay isolated', () async {
      final getStateCompleter = Completer<MusicPlaybackEvent?>();
      final favoritesCompleter = Completer<List<MusicFavorite>>();
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicGetStateCompleter = getStateCompleter
        ..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_single',
          lastPositionMs: 0,
          tracks: [_track('trk_single', ms: 28000)],
        )
        ..musicListFavoritesCompleter = favoritesCompleter;
      final ctrl = MusicRadioController(bridge: fake);

      final activateFuture = ctrl.activate();
      await pumpEventQueue();

      // Remote headset/notification pause arrives while activate() is still awaiting.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: 'seg_live',
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 1,
          bufferingPaused: false,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.paused);

      // Late stale snapshot claiming playing must NOT overwrite paused state or preset.
      getStateCompleter.complete(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_live',
          presetId: 'city_pop',
          positionMs: 5000,
          durationMs: 28000,
          eventSeq: 5,
        ),
      );
      favoritesCompleter.complete(const []);
      await activateFuture;

      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.tune.presetId, 'lofi_piano');
      expect(ctrl.continuousRadioActive, isFalse);

      // Subsequent single cached replay must never start continuous radio playback.
      expect(
        await ctrl.playCachedTrack('trk_single', resumeRadioAfter: false),
        isTrue,
      );
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'trk_single',
          positionMs: 500,
          durationMs: 28000,
          eventSeq: 6,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.continuousRadioActive, isFalse);

      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'trk_single',
          positionMs: 28000,
          durationMs: 28000,
          eventSeq: 7,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.continuousRadioActive, isFalse);
      expect(fake.musicStartCalls, isEmpty);
      ctrl.dispose();
    });

    test('R7 P1: seekToMs during pending musicResume preserves resume ack replay and late-prebuffer timeout', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus());
      final prebufGate = Completer<bool>();
      fake.musicPrebufferGate = prebufGate;
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(milliseconds: 80),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();
      expect(fake.musicStartCalls, hasLength(1));
      final segId = fake.musicStartCalls.single.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: segId,
          positionMs: 2000,
          durationMs: 28000,
          seekableMs: 28000,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();

      // Enter critical thermal recovery wait in idle, then pause buffering wait.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segId,
          positionMs: 28000,
          durationMs: 28000,
          seekableMs: 28000,
          thermalLevel: 'critical',
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      await ctrl.togglePlayPause();
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.bufferingPaused, isTrue);

      // Resume awaits native musicResume() floor; queue a thermal-recovery event in flight.
      final resumeGate = Completer<int?>();
      fake.musicResumeGate = resumeGate;
      final resumeFuture = ctrl.togglePlayPause();
      await pumpEventQueue();
      expect(fake.musicResumeCount, 1);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segId,
          positionMs: 28000,
          durationMs: 28000,
          seekableMs: 28000,
          thermalLevel: 'normal',
          eventSeq: 12,
        ),
      );
      await pumpEventQueue();

      // Seeking while musicResume() is in flight must NOT bump _opGen or invalidate ack/timer.
      expect(await ctrl.seekToMs(14000), isTrue);
      expect(ctrl.positionMs, 14000);
      expect(fake.musicSeekCalls, [14000]);

      resumeGate.complete(11);
      await resumeFuture;
      await pumpEventQueue();

      // Queued event replayed cleanly: thermal recovered and prebuffer started.
      expect(ctrl.thermalLevel, 'normal');
      expect(fake.musicPrebufferCalls, hasLength(1));

      // Wait past latePrebufferTimeout (80ms) — timer must still fire and start recovery segment.
      await Future<void>.delayed(const Duration(milliseconds: 140));
      await pumpEventQueue();
      expect(fake.musicStartCalls, hasLength(2));

      prebufGate.complete(false);
      fake.musicResumeGate = null;
      fake.musicPrebufferGate = null;
      ctrl.dispose();
    });

    test('R8 P1: seekToMs during cold-start activate keeps sought idle cursor instead of reverting to 3000ms', () async {
      final getStateCompleter = Completer<MusicPlaybackEvent?>();
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus())
        ..musicGetStateCompleter = getStateCompleter
        ..musicSessionHistory = MusicSessionHistory(
          lastTrackId: 'trk_resume',
          lastPositionMs: 3000,
          tracks: [_track('trk_resume', ms: 28000)],
        );
      final ctrl = MusicRadioController(bridge: fake);

      final activateFuture = ctrl.activate();
      await pumpEventQueue();
      expect(ctrl.resumeCandidate?.id, 'trk_resume');
      expect(ctrl.positionMs, 3000);
      expect(ctrl.resumePositionMs, 3000);

      // User seeks before musicGetState() completes with idle.
      expect(await ctrl.seekToMs(9000), isTrue);
      expect(ctrl.positionMs, 9000);
      expect(ctrl.resumePositionMs, 9000);
      expect(fake.musicSeekCalls, [9000]);

      // Native finishes cold-start snapshot with idle.
      getStateCompleter.complete(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          eventSeq: 1,
        ),
      );
      await activateFuture;

      expect(ctrl.positionMs, 9000);
      expect(ctrl.resumePositionMs, 9000);

      // Pressing Play resumes from 9000ms, never reverting to 3000ms.
      await ctrl.togglePlayPause();
      expect(fake.musicPlayedCachedTracks, hasLength(1));
      expect(fake.musicPlayedCachedTracks.single.id, 'trk_resume');
      expect(fake.musicPlayedCachedTracks.single.startPositionMs, 9000);
      ctrl.dispose();
    });
  });

  group('Wave 3 BraunDotMatrixWave power laws & scrubbing', () {
    testWidgets('stops ticker on idle/paused/background/disableAnimations and throttles to <=30fps', (tester) async {
      Widget buildWave(MusicPlaybackState state, {bool disableAnims = false}) =>
          _wrap(
            disableAnimations: disableAnims,
            child: BraunDotMatrixWave(
              palette: MorandiPalette.slateMist,
              state: state,
              progress: 0.4,
              bufferedProgress: 0.8,
              amplitude: 0.6,
              peaks: List.generate(48, (i) => (i % 8 + 1) / 8.0),
              seekableMs: 28000,
              durationMs: 28000,
            ),
          );

      // Idle: ticker 100% stopped.
      await tester.pumpWidget(buildWave(MusicPlaybackState.idle));
      expect(find.byKey(const Key('music_dot_matrix_boundary')), findsOneWidget);
      final stateObj = tester.state<BraunDotMatrixWaveState>(find.byType(BraunDotMatrixWave));
      expect(stateObj.isTickerActive, isFalse);

      // Paused: ticker 100% stopped.
      await tester.pumpWidget(buildWave(MusicPlaybackState.paused));
      expect(stateObj.isTickerActive, isFalse);

      // Playing with animations disabled: ticker 100% stopped.
      await tester.pumpWidget(buildWave(MusicPlaybackState.playing, disableAnims: true));
      expect(stateObj.isTickerActive, isFalse);

      // Playing normally: ticker active, throttled to exact 30 fps across 60/90/120Hz.
      await tester.pumpWidget(buildWave(MusicPlaybackState.playing));
      expect(stateObj.isTickerActive, isTrue);
      for (final refreshHz in const [60, 90, 120]) {
        final stepUs = (1_000_000 / refreshHz).round();
        final before = stateObj.paintedFrameCount;
        for (int i = 0; i < refreshHz; i++) {
          await tester.pump(Duration(microseconds: stepUs));
        }
        final painted = stateObj.paintedFrameCount - before;
        expect(
          painted,
          inInclusiveRange(24, 30),
          reason: 'Expected 24-30fps (34ms gate) at ${refreshHz}Hz, got $painted',
        );
      }

      // Backgrounding app stops ticker immediately.
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      await tester.pump();
      expect(stateObj.isTickerActive, isFalse);

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pump();
      expect(stateObj.isTickerActive, isTrue);
    });

    testWidgets('disables scrubbing while generating even if seekableMs > 0', (tester) async {
      int? soughtMs;
      await tester.pumpWidget(
        _wrap(
          child: Center(
            child: BraunDotMatrixWave(
              palette: MorandiPalette.slateMist,
              state: MusicPlaybackState.generating,
              progress: 0.0,
              bufferedProgress: 0.5,
              amplitude: 0.0,
              peaks: List.filled(48, 0.5),
              seekableMs: 14000,
              durationMs: 28000,
              onSeekMs: (ms) => soughtMs = ms,
            ),
          ),
        ),
      );
      final wave = find.byKey(const Key('music_dot_matrix_wave'));
      final rect = tester.getRect(wave);
      await tester.dragFrom(rect.centerLeft + const Offset(10, 0), Offset(rect.width * 0.6, 0));
      await tester.pump();
      expect(soughtMs, isNull);
    });

    testWidgets('horizontal drag scrubbing commits clamped seekMs', (tester) async {
      int? soughtMs;
      await tester.pumpWidget(
        _wrap(
          child: Center(
            child: BraunDotMatrixWave(
              palette: MorandiPalette.slateMist,
              state: MusicPlaybackState.paused,
              progress: 0.2,
              bufferedProgress: 0.5,
              amplitude: 0.0,
              peaks: List.filled(48, 0.6),
              seekableMs: 14000,
              durationMs: 28000,
              onSeekMs: (ms) => soughtMs = ms,
            ),
          ),
        ),
      );

      final wave = find.byKey(const Key('music_dot_matrix_wave'));
      final rect = tester.getRect(wave);
      // Drag past buffered 50% edge -> clamped strictly to 14000ms.
      await tester.dragFrom(rect.centerLeft + const Offset(10, 0), Offset(rect.width * 0.9, 0));
      await tester.pump();
      expect(soughtMs, isNotNull);
      expect(soughtMs!, lessThanOrEqualTo(14000));
    });

    testWidgets('R2 P2-2: switching to generating mid-scrub never calls parent setState during build', (tester) async {
      late StateSetter updateHost;
      MusicPlaybackState currentState = MusicPlaybackState.playing;
      int? previewMs;

      await tester.pumpWidget(
        _wrap(
          child: StatefulBuilder(
            builder: (ctx, setState) {
              updateHost = setState;
              return Center(
                child: BraunDotMatrixWave(
                  palette: MorandiPalette.slateMist,
                  state: currentState,
                  progress: 0.2,
                  bufferedProgress: 0.8,
                  amplitude: 0.4,
                  peaks: List.filled(48, 0.5),
                  seekableMs: 20000,
                  durationMs: 28000,
                  onScrubPreviewMs: (ms) => setState(() => previewMs = ms),
                  onSeekMs: (_) {},
                ),
              );
            },
          ),
        ),
      );

      final wave = find.byKey(const Key('music_dot_matrix_wave'));
      final rect = tester.getRect(wave);
      final gesture = await tester.startGesture(rect.centerLeft + const Offset(12, 0));
      await gesture.moveBy(const Offset(80, 0));
      await tester.pump();
      expect(previewMs, isNotNull);

      // Flip to generating while finger is still dragging.
      updateHost(() => currentState = MusicPlaybackState.generating);
      await tester.pump();
      expect(tester.takeException(), isNull);
      await tester.pump();
      expect(previewMs, isNull);
      await gesture.up();
    });

    testWidgets('R2 P2-4: high-frequency native amplitude and progress updates stay <=30fps', (tester) async {
      late StateSetter updateHost;
      double amp = 0.1;
      double prog = 0.1;

      await tester.pumpWidget(
        _wrap(
          disableAnimations: true, // isolate pure native event repaint rate
          child: StatefulBuilder(
            builder: (ctx, setState) {
              updateHost = setState;
              return Center(
                child: BraunDotMatrixWave(
                  palette: MorandiPalette.slateMist,
                  state: MusicPlaybackState.playing,
                  progress: prog,
                  bufferedProgress: 0.9,
                  amplitude: amp,
                  peaks: List.filled(48, 0.6),
                  seekableMs: 25000,
                  durationMs: 28000,
                ),
              );
            },
          ),
        ),
      );

      final stateObj = tester.state<BraunDotMatrixWaveState>(find.byType(BraunDotMatrixWave));
      expect(stateObj.isTickerActive, isFalse);
      final before = stateObj.paintedFrameCount;
      // Push 120 updates in 1 second (120Hz native push rate).
      for (int i = 0; i < 120; i++) {
        updateHost(() {
          amp = (i % 10) / 10.0;
          prog = 0.1 + (i / 120.0) * 0.5;
        });
        await tester.pump(const Duration(microseconds: 8333));
      }
      final painted = stateObj.paintedFrameCount - before;
      expect(
        painted,
        lessThanOrEqualTo(30),
        reason: 'Expected <=30fps (34ms gate) for 120Hz native updates, got $painted',
      );
    });

    testWidgets('R3 P2-2: continuous drag scrubbing is throttled to <=30fps while preview stays responsive', (tester) async {
      int previewCount = 0;
      await tester.pumpWidget(
        _wrap(
          disableAnimations: true,
          child: Center(
            child: BraunDotMatrixWave(
              palette: MorandiPalette.slateMist,
              state: MusicPlaybackState.paused,
              progress: 0.1,
              bufferedProgress: 0.9,
              amplitude: 0.3,
              peaks: List.filled(48, 0.6),
              seekableMs: 28000,
              durationMs: 28000,
              onScrubPreviewMs: (_) => previewCount++,
              onSeekMs: (_) {},
            ),
          ),
        ),
      );
      final stateObj = tester.state<BraunDotMatrixWaveState>(find.byType(BraunDotMatrixWave));
      final rect = tester.getRect(find.byKey(const Key('music_dot_matrix_wave')));
      final gesture = await tester.startGesture(rect.centerLeft + const Offset(8, 0));
      // Cross horizontal touch slop so all 60 timed updates are active drag moves.
      await gesture.moveBy(const Offset(24, 0));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 40));
      final beforeFrames = stateObj.paintedFrameCount;
      previewCount = 0;

      // 60 continuous move events across 1 second (~16.67ms apart).
      final startX = 32.0;
      final endX = rect.width - 8;
      for (int i = 1; i <= 60; i++) {
        await gesture.moveTo(
          rect.centerLeft + Offset(startX + (endX - startX) * (i / 60.0), 0),
        );
        await tester.pump(const Duration(microseconds: 16667));
      }
      final painted = stateObj.paintedFrameCount - beforeFrames;
      expect(previewCount, 60);
      expect(
        painted,
        lessThanOrEqualTo(30),
        reason: 'Expected <=30fps (34ms gate) during continuous drag, got $painted',
      );
      await gesture.up();
      await tester.pump();
    });
  });

  group('Wave 3 main stage symmetry, archive recent cache & 4-locale layout', () {
    testWidgets('symmetric 5-key deck, naked 48px primary, heart beside timecode, FM dial on stage', (tester) async {
      final viewState = InfinityFmViewState(
        station: FmStation.defaultStations.first,
        tune: const MusicTuneConfig(),
        state: MusicPlaybackState.idle,
        resumeCandidate: _track('trk_resume'),
        recentTrackCount: 3,
        positionMs: 18000,
        durationMs: 28000,
        seekableMs: 28000,
      );

      await tester.pumpWidget(
        _wrap(
          child: Column(
            children: [
              Expanded(
                child: InfinityFmCanvas(
                  palette: MorandiPalette.slateMist,
                  viewState: viewState,
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
              InfinityFmControls(
                palette: MorandiPalette.slateMist,
                compact: false,
                viewState: viewState,
                onTune: () {},
                onPrev: () {},
                onSkip: () {},
                onPlayPause: () {},
                onLibrary: () {},
              ),
            ],
          ),
        ),
      );

      // Heart sits beside timecode, NOT inside bottom controls slot.
      expect(find.byKey(const Key('music_favorite_btn')), findsOneWidget);
      expect(
        find.descendant(
          of: find.byKey(const Key('music_controls_slot')),
          matching: find.byKey(const Key('music_favorite_btn')),
        ),
        findsNothing,
      );
      expect(find.byKey(const Key('music_main_fm_dial')), findsOneWidget);
      expect(find.byKey(const Key('music_resume_hint')), findsOneWidget);

      // Exact symmetric 5-key bottom deck with naked 48px primary button.
      for (final key in [
        const Key('music_tune_btn'),
        const Key('music_prev_btn'),
        const Key('music_play_btn'),
        const Key('music_skip_btn'),
        const Key('music_library_btn'),
      ]) {
        expect(find.byKey(key), findsOneWidget);
        final sz = tester.getSize(find.byKey(key));
        expect(sz.width, greaterThanOrEqualTo(48.0));
        expect(sz.height, greaterThanOrEqualTo(48.0));
      }
      final play = tester.widget<TransportKey>(find.byKey(const Key('music_play_btn')));
      expect(play.primary, isTrue);
    });

    testWidgets('Songs tab keeps recent cache collapsed in footer and promotes to favorites', (tester) async {
      String? promotedId;
      String? playedCachedId;
      await tester.pumpWidget(
        _wrap(
          child: Builder(
            builder: (ctx) => ElevatedButton(
              onPressed: () => showRadioStationLibrarySheet(
                context: ctx,
                palette: MorandiPalette.slateMist,
                favorites: const [],
                recentTracks: [_track('trk_cache_1', title: 'Warm Sketch')],
                lyrics: const [],
                playingFavoriteId: null,
                onPlayFavorite: (_) {},
                onDeleteFavorite: (_) async => true,
                onPlayCachedTrack: (id) => playedCachedId = id,
                onPromoteCachedToFavorite: (id) async {
                  promotedId = id;
                  return true;
                },
                onSelectLyric: (_) {},
                onSwitchToInstrumental: () {},
              ),
              child: const Text('open'),
            ),
          ),
        ),
      );
      await tester.tap(find.text('open'));
      await tester.pumpAndSettle();

      // Collapsed by default so Songs tab stays pure.
      expect(find.byKey(const Key('radio_recent_cache_toggle')), findsOneWidget);
      expect(find.byKey(const Key('radio_recent_play_trk_cache_1')), findsNothing);

      await tester.tap(find.byKey(const Key('radio_recent_cache_toggle')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('radio_recent_play_trk_cache_1')), findsOneWidget);

      await tester.tap(find.byKey(const Key('radio_recent_play_trk_cache_1')));
      expect(playedCachedId, 'trk_cache_1');

      await tester.tap(find.byKey(const Key('radio_recent_promote_trk_cache_1')));
      await tester.pumpAndSettle();
      expect(promotedId, 'trk_cache_1');
    });

    testWidgets('zero overflow at 320dp and 360dp across 4 locales at 1.35x text scale', (tester) async {
      addTearDown(tester.view.reset);
      final viewState = InfinityFmViewState(
        station: FmStation.defaultStations.first,
        tune: const MusicTuneConfig(),
        state: MusicPlaybackState.idle,
        resumeCandidate: _track('trk_r'),
        recentTrackCount: 5,
        positionMs: 18000,
        durationMs: 28000,
        seekableMs: 28000,
      );
      for (final locale in const [Locale('en'), Locale('zh'), Locale('es'), Locale('th')]) {
        for (final width in const [320.0, 360.0]) {
          tester.view.physicalSize = Size(width, 720);
          tester.view.devicePixelRatio = 1.0;
          await tester.pumpWidget(
            _wrap(
              locale: locale,
              width: width,
              textScale: 1.35,
              child: Column(
                children: [
                  Expanded(
                    child: InfinityFmCanvas(
                      palette: MorandiPalette.slateMist,
                      viewState: viewState,
                      onOpenTune: () {},
                      onFavorite: () {},
                    ),
                  ),
                  InfinityFmControls(
                    palette: MorandiPalette.slateMist,
                    compact: false,
                    viewState: viewState,
                    onTune: () {},
                    onPrev: () {},
                    onSkip: () {},
                    onPlayPause: () {},
                    onLibrary: () {},
                  ),
                ],
              ),
            ),
          );
          await tester.pump();
          expect(tester.takeException(), isNull, reason: 'locale=$locale width=$width');
          final strings = AppStrings.of(tester.element(find.byType(InfinityFmCanvas)));
          expect(strings.radioPrevTooltip, isNotEmpty);
          // P2-6: No premature Wave 4 "00:00" promise in Wave 3 rolling hint.
          expect(strings.radioRollingActiveHint, isNot(contains('00:00')));
        }
      }
    });
  });
}
