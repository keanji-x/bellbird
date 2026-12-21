import 'dart:async';
import 'dart:convert';

import 'package:bellbird/controllers/music_radio_controller.dart';
import 'package:bellbird/l10n/app_strings.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/models/model_benchmark.dart';
import 'package:bellbird/models/model_catalog.dart';
import 'package:bellbird/models/model_guide_info.dart';
import 'package:bellbird/models/music_radio_models.dart';
import 'package:bellbird/models/voice_models.dart';
import 'package:bellbird/screens/benchmark_page.dart';
import 'package:bellbird/screens/braun_voice_home.dart';
import 'package:bellbird/services/tts_platform_channel.dart';
import 'package:bellbird/theme/morandi_palettes.dart';
import 'package:bellbird/widgets/braun_play_button.dart';
import 'package:bellbird/widgets/player_controls.dart';
import 'package:bellbird/widgets/reading_window.dart';
import 'package:bellbird/widgets/voice_header.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

EngineStatus _musicStatus() => const EngineStatus(
  ready: true,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-npu-v79:0123456789ab',
  htpActive: true,
  modality: 'music',
);

void main() {
  group('Music radio models & serialization', () {
    test('7 curated presets all carry non-empty English captions', () {
      expect(RadioPreset.defaultPresets.length, 7);
      final ids = RadioPreset.defaultPresets.map((p) => p.id).toSet();
      expect(ids, {
        'lofi_piano',
        'rainy_jazz',
        'morning_folk',
        'focus_ambient',
        'city_pop',
        'tea_chamber',
        'indie_vocal',
      });
      for (final preset in RadioPreset.defaultPresets) {
        expect(preset.caption.trim().isNotEmpty, isTrue);
        expect(preset.bpm, inInclusiveRange(60, 180));
        expect(preset.keyscale.trim().isNotEmpty, isTrue);
        expect(preset.localizedName(AppStrings.zh).isNotEmpty, isTrue);
        expect(preset.localizedName(AppStrings.en).isNotEmpty, isTrue);
        expect(preset.localizedName(AppStrings.es).isNotEmpty, isTrue);
      }
    });

    test('MusicTuneConfig serializes exact MusicRequestParams JSON keys', () {
      const tune = MusicTuneConfig(
        presetId: 'rainy_jazz',
        customCaption: '  soft saxophone over midnight rain  ',
        customLyrics: '',
        bpm: 98,
        durationSecs: 30.0,
      );
      final decoded = jsonDecode(tune.toRequestJson(seed: 2048))
          as Map<String, dynamic>;
      expect(decoded['caption'], 'soft saxophone over midnight rain');
      expect(decoded['lyrics'], '');
      expect(decoded['duration_secs'], 30.0);
      expect(decoded['bpm'], 98);
      expect(decoded['keyscale'], 'F major');
      expect(decoded['timesignature'], '4');
      expect(decoded['seed'], 2048);

      const fallbackTune = MusicTuneConfig(presetId: 'lofi_piano');
      final fallbackJson =
          jsonDecode(fallbackTune.toRequestJson(seed: 42))
              as Map<String, dynamic>;
      expect(
        fallbackJson['caption'],
        RadioPreset.byId('lofi_piano').caption,
      );
      expect(fallbackJson['bpm'], 84);
    });

    test('MusicPlaybackEvent parses M2 snake_case stages and clamps invalid values', () {
      final ev = MusicPlaybackEvent.fromMap(const {
        'state': 'generating',
        'stage': 'rendering_flow',
        'stageCurrent': 4,
        'stageTotal': 8,
        'positionMs': -50,
        'durationMs': 30000,
        'bufferedNext': true,
        'bufferedMs': 30000,
        'amplitude': 1.8,
        'segmentId': 'seg_7',
        'seed': 777,
        'presetId': 'lofi_piano',
        'error': '',
      });
      expect(ev.state, MusicPlaybackState.generating);
      expect(ev.stage, MusicGenStage.renderingFlow);
      expect(ev.stage.uiStepIndex, 1);
      expect(ev.positionMs, 0);
      expect(ev.durationMs, 30000);
      expect(ev.bufferedNext, isTrue);
      expect(ev.amplitude, 1.0);
      expect(ev.segmentId, 'seg_7');
      expect(ev.seed, 777);
      expect(ev.error, isNull);
    });

    test('MusicTuneConfig distinguishes null vs explicit empty customLyrics', () {
      const keepDefault = MusicTuneConfig(presetId: 'indie_vocal');
      expect(keepDefault.effectiveLyrics, isNotEmpty);
      expect(
        jsonDecode(keepDefault.toRequestJson(seed: 1))['lyrics'],
        RadioPreset.byId('indie_vocal').defaultLyrics,
      );

      const forceInstrumental = MusicTuneConfig(
        presetId: 'indie_vocal',
        customLyrics: '',
      );
      expect(forceInstrumental.effectiveLyrics, '');
      expect(
        jsonDecode(forceInstrumental.toRequestJson(seed: 2))['lyrics'],
        '',
      );
    });

    test('sanitizeFavoriteTitle strips traversal and absolute paths', () {
      expect(sanitizeFavoriteTitle('深夜钢琴 · 00:30'), '深夜钢琴 · 00:30');
      expect(
        sanitizeFavoriteTitle('/data/user/0/io.bellbird.tts/files/a.wav'),
        '',
      );
      expect(sanitizeFavoriteTitle('..\\secret\\clip'), 'secret clip');
    });

    test('MusicFavorite ignores private filesystem path fields', () {
      final fav = MusicFavorite.fromMap(const {
        'id': 'fav_1',
        'title': '深夜钢琴',
        'presetId': 'lofi_piano',
        'seed': 1001,
        'bpm': 84,
        'caption': 'lofi piano',
        'durationMs': 30000,
        'sizeBytes': 5760044,
        'createdAtMs': 1700000000000,
        'path': '/data/user/0/io.bellbird.tts/files/music_favorites/fav_1.wav',
      });
      expect(fav.formattedDuration, '00:30');
      expect(fav.formattedSize, '5.5 MB');
      expect(fav.title, '深夜钢琴');
    });
  });

  group('MusicRadioController state machine', () {
    late FakeVoicePlatformBridge fake;
    late MusicRadioController ctrl;

    setUp(() async {
      fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      ctrl = MusicRadioController(
        bridge: fake,
        initialSeed: 1001,
        savedBannerDuration: const Duration(milliseconds: 80),
      );
      await ctrl.setActive(true);
    });

    tearDown(() {
      ctrl.dispose();
    });

    test('zero-prompt play, pause, resume, and cancel generating', () async {
      expect(ctrl.state, MusicPlaybackState.idle);

      await ctrl.togglePlayPause();
      expect(fake.musicStartCalls.length, 1);
      expect(fake.musicStartCalls.first.presetId, 'lofi_piano');
      expect(fake.musicStartCalls.first.seed, 1001);
      expect(ctrl.state, MusicPlaybackState.generating);

      // Tapping while generating cancels cleanly.
      await ctrl.togglePlayPause();
      expect(fake.musicStopCount, 1);
      expect(ctrl.state, MusicPlaybackState.idle);

      // Play again -> native transitions to playing -> pause -> resume.
      await ctrl.togglePlayPause();
      final segId = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          stage: MusicGenStage.done,
          positionMs: 2000,
          durationMs: 30000,
          amplitude: 0.42,
          segmentId: segId,
          seed: 1002,
          presetId: 'lofi_piano',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.playing);

      await ctrl.togglePlayPause();
      expect(fake.musicPauseCount, 1);
      expect(ctrl.state, MusicPlaybackState.paused);

      await ctrl.togglePlayPause();
      expect(fake.musicResumeCount, 1);
      expect(ctrl.state, MusicPlaybackState.playing);
    });

    test('triggers auto prebuffer at >=30% progress at most once per segment', () async {
      await ctrl.togglePlayPause();
      final segId = fake.musicStartCalls.first.segmentId;

      // 20% -> should NOT prebuffer yet.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 6000,
          durationMs: 30000,
          segmentId: segId,
          seed: 1001,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls, isEmpty);

      // 30% -> trigger prebuffer once.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 9000,
          durationMs: 30000,
          segmentId: segId,
          seed: 1001,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      expect(fake.musicPrebufferCalls.first.seed, 1002);

      // 50% and 80% on same segment -> MUST NOT trigger duplicate prebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 15000,
          durationMs: 30000,
          segmentId: segId,
          seed: 1001,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 24000,
          durationMs: 30000,
          segmentId: segId,
          seed: 1001,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
    });

    test('skipNext prefers crossfade when buffered, falls back on NO_BUFFERED_SEGMENT', () async {
      await ctrl.togglePlayPause();
      final segId = fake.musicStartCalls.first.segmentId;

      // Prebuffered -> crossfadeToNext succeeds.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 14000,
          durationMs: 30000,
          bufferedNext: true,
          bufferedMs: 30000,
          segmentId: segId,
          seed: 1001,
        ),
      );
      await pumpEventQueue();
      await ctrl.skipNext();
      expect(fake.musicCrossfadeCount, 1);
      expect(fake.musicStartCalls.length, 1);

      // Buffered flag present, native reports NO_BUFFERED_SEGMENT -> fallback start.
      fake.musicCrossfadeResult = (ok: false, code: 'NO_BUFFERED_SEGMENT');
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 16000,
          durationMs: 30000,
          bufferedNext: true,
          bufferedMs: 30000,
          segmentId: segId,
          seed: 1001,
        ),
      );
      await pumpEventQueue();
      await ctrl.skipNext();
      expect(fake.musicCrossfadeCount, 2);
      expect(fake.musicStartCalls.length, 2);

      // Not buffered -> starts new segment directly.
      await ctrl.skipNext();
      expect(fake.musicCrossfadeCount, 2);
      expect(fake.musicStartCalls.length, 3);
    });

    test('saveCurrentClip refreshes favorites and guards re-entrancy', () async {
      await ctrl.togglePlayPause();
      final gate = Completer<void>();
      fake.musicSaveFavoriteGate = gate;

      final f1 = ctrl.saveCurrentClip(title: 'Late Night Piano');
      final f2 = ctrl.saveCurrentClip(title: 'Double Tap');
      expect(ctrl.savingFavorite, isTrue);

      gate.complete();
      final results = await Future.wait([f1, f2]);
      expect(results, [true, false]);
      expect(fake.musicSaveFavoriteCount, 1);
      expect(ctrl.favorites.length, 1);
      expect(ctrl.isCurrentSegmentFavorited, isTrue);
      expect(ctrl.savedBannerActive, isTrue);
    });

    test('selectPreset, applyTune, favorite play/delete, and deactivation stop', () async {
      // Idle preset switch updates palette without starting generation.
      await ctrl.selectPreset('rainy_jazz');
      expect(ctrl.preset.id, 'rainy_jazz');
      expect(fake.musicStartCalls, isEmpty);

      // Start playback, then tune -> restarts with custom prompt & BPM.
      await ctrl.togglePlayPause();
      expect(fake.musicStartCalls.length, 1);

      await ctrl.applyTune(
        const MusicTuneConfig(
          presetId: 'city_pop',
          customCaption: 'warm analog sunset synthwave',
          bpm: 118,
          customLyrics: 'Neon lights fade slow',
        ),
      );
      expect(fake.musicStartCalls.length, 2);
      final req = jsonDecode(fake.musicStartCalls.last.requestJson)
          as Map<String, dynamic>;
      expect(req['caption'], 'warm analog sunset synthwave');
      expect(req['bpm'], 118);
      expect(req['lyrics'], 'Neon lights fade slow');

      // Save, play, and delete active favorite -> stops playback.
      await ctrl.saveCurrentClip(title: 'City Pop Sunset');
      final favId = ctrl.favorites.first.id;
      expect(await ctrl.playFavorite(favId), isTrue);
      expect(ctrl.playingFavoriteId, favId);

      expect(await ctrl.deleteFavorite(favId), isTrue);
      expect(ctrl.favorites, isEmpty);
      expect(ctrl.playingFavoriteId, isNull);
      expect(fake.musicStopCount, greaterThanOrEqualTo(1));

      // Deactivating music mode stops playback cleanly.
      await ctrl.setActive(false);
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.active, isFalse);
    });

    test('never subscribes before activate, unsubscribes and stops on deactivate/dispose', () async {
      final lazyFake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final lazyCtrl = MusicRadioController(bridge: lazyFake);
      expect(lazyFake.musicEventsController.hasListener, isFalse);

      await lazyCtrl.activate();
      expect(lazyFake.musicEventsController.hasListener, isTrue);

      await lazyCtrl.deactivate();
      expect(lazyFake.musicEventsController.hasListener, isFalse);
      expect(lazyFake.musicStopCount, 1);

      await lazyCtrl.activate();
      expect(lazyFake.musicEventsController.hasListener, isTrue);
      lazyCtrl.dispose();
      await pumpEventQueue();
      expect(lazyFake.musicEventsController.hasListener, isFalse);
      expect(lazyFake.musicStopCount, 2);
    });

    test('idle while prebuffering waits for late buffer then auto-crossfades, or restarts on fail/timeout', () async {
      await ctrl.togglePlayPause();
      final segId = fake.musicStartCalls.first.segmentId;

      // In-segment >=30% triggers prebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: segId,
          seed: 1001,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      final prebufSegId = fake.musicPrebufferCalls.first.segmentId;
      expect(ctrl.prebuffering, isTrue);

      // Cross-segment jump event to the registered prebuffered segment with
      // stale high positionMs MUST NOT trigger another prebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 28000,
          durationMs: 30000,
          segmentId: prebufSegId,
          seed: 1002,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);

      // In-segment >=30% on the new segment triggers prebuffer #2.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: prebufSegId,
          seed: 1002,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 2);

      // Current segment ends (idle) while prebuffer is still running -> enters wait.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          positionMs: 30000,
          durationMs: 30000,
          segmentId: prebufSegId,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);
      expect(fake.musicCrossfadeCount, 0);

      // Late prebuffer arrives (duplicate idle + bufferedNext) -> crossfades ONCE.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          bufferedNext: true,
          bufferedMs: 30000,
          segmentId: prebufSegId,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          bufferedNext: true,
          bufferedMs: 30000,
          segmentId: prebufSegId,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 1);
      // Timeout monitor remains active until native emits `playing`/`generating`.
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // Native confirms playback of prebuffered segment #2 -> clears wait.
      final prebufSegId2 = fake.musicPrebufferCalls[1].segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 1000,
          durationMs: 30000,
          segmentId: prebufSegId2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isFalse);

      // Idle with NO prebuffer and NO buffer -> auto restarts fresh segment.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          bufferedNext: false,
          segmentId: prebufSegId2,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 2);

      // Prebuffer failure during late wait auto restarts instead of hanging idle.
      final prebufFailCtrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(milliseconds: 50),
      );
      await prebufFailCtrl.activate();
      final failGate = Completer<bool>();
      fake.musicPrebufferGate = failGate;
      await prebufFailCtrl.togglePlayPause();
      final sId = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 15000,
          durationMs: 30000,
          segmentId: sId,
        ),
      );
      await pumpEventQueue();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: sId,
        ),
      );
      await pumpEventQueue();
      final startsBeforeFail = fake.musicStartCalls.length;
      failGate.complete(false);
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, startsBeforeFail + 1);
      fake.musicPrebufferGate = null;
      prebufFailCtrl.dispose();
    });

    testWidgets('dedupes duplicate idle+bufferedNext and falls back after timeout when crossfade never emits playing', (
      tester,
    ) async {
      final localFake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final localCtrl = MusicRadioController(
        bridge: localFake,
        latePrebufferTimeout: const Duration(seconds: 5),
      );
      await localCtrl.activate();
      await localCtrl.togglePlayPause();
      final seg1 = localFake.musicStartCalls.first.segmentId;

      // Duplicate `idle + bufferedNext` must invoke crossfadeToNext ONLY once.
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          bufferedNext: true,
          bufferedMs: 30000,
          segmentId: seg1,
        ),
      );
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          bufferedNext: true,
          bufferedMs: 30000,
          segmentId: seg1,
        ),
      );
      // Even a trailing idle with bufferedNext=false while waiting must not start prematurely.
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          bufferedNext: false,
          segmentId: seg1,
        ),
      );
      await tester.pump();
      expect(localFake.musicCrossfadeCount, 1);
      expect(localFake.musicStartCalls.length, 1);
      expect(localCtrl.waitingForLatePrebuffer, isTrue);

      // Native never emits `playing` -> advance clock past timeout -> fallback start!
      await tester.pump(const Duration(seconds: 5));
      await tester.pump();
      expect(localFake.musicStartCalls.length, 2);
      expect(localCtrl.waitingForLatePrebuffer, isFalse);

      localCtrl.dispose();
    });

    test('drops stale EventChannel snapshots from foreign segments after switching favorite or segment', () async {
      await ctrl.togglePlayPause();
      final oldSeg = fake.musicStartCalls.first.segmentId;

      // Switch to favorite clip.
      await ctrl.playFavorite('fav_active');
      expect(ctrl.playingFavoriteId, 'fav_active');
      expect(ctrl.state, MusicPlaybackState.playing);

      // Stale `playing` (past 30%) and `idle` events from old segment must be dropped.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 25000,
          durationMs: 30000,
          segmentId: oldSeg,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: oldSeg,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.playingFavoriteId, 'fav_active');
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.positionMs, 0);
      expect(fake.musicPrebufferCalls, isEmpty);
      expect(fake.musicStartCalls.length, 1);

      // Switch to a brand new radio segment; stale events from fav_active/oldSeg are dropped.
      await ctrl.selectPreset('rainy_jazz');
      final newSeg = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 20000,
          durationMs: 30000,
          segmentId: 'fav_active',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentId, newSeg);
      expect(ctrl.state, MusicPlaybackState.generating);
      expect(fake.musicPrebufferCalls, isEmpty);
    });

    testWidgets('R3-A: ignores late playing and duplicate idle from old segment A while awaiting prebuffered segment B', (
      tester,
    ) async {
      final localFake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final localCtrl = MusicRadioController(
        bridge: localFake,
        latePrebufferTimeout: const Duration(seconds: 5),
      );
      await localCtrl.activate();
      await localCtrl.togglePlayPause();
      final segA = localFake.musicStartCalls.first.segmentId;

      // Segment A starts playing and crosses 30% -> prebuffers segment B.
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: segA,
          seed: 1001,
        ),
      );
      await tester.pump();
      expect(localFake.musicPrebufferCalls.length, 1);

      // Segment A hits idle while B is buffered -> crossfades toward B.
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          bufferedNext: true,
          bufferedMs: 30000,
          segmentId: segA,
        ),
      );
      await tester.pump();
      expect(localFake.musicCrossfadeCount, 1);
      expect(localCtrl.waitingForLatePrebuffer, isTrue);

      // Inject late `playing` and duplicate `idle` from old segment A!
      // Timer must NOT be cancelled and crossfade must NOT fire a second time.
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 29500,
          durationMs: 30000,
          segmentId: segA,
        ),
      );
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          bufferedNext: true,
          bufferedMs: 30000,
          segmentId: segA,
        ),
      );
      await tester.pump();
      expect(localFake.musicCrossfadeCount, 1);
      expect(localCtrl.waitingForLatePrebuffer, isTrue);

      // Advance clock past timeout with B never starting -> fallback musicStartSegment!
      await tester.pump(const Duration(seconds: 5));
      await tester.pump();
      expect(localFake.musicStartCalls.length, 2);
      expect(localCtrl.waitingForLatePrebuffer, isFalse);

      localCtrl.dispose();
    });

    test('R3-B: preserves favorite identity across loading-time empty-ID and matching idle snapshots before resuming past 30%', () async {
      await ctrl.playFavorite('fav_1');
      expect(ctrl.playingFavoriteId, 'fav_1');

      // Pause during loading before any `playing` event arrives for fav_1.
      await ctrl.playOrToggleFavorite('fav_1');
      expect(ctrl.isPaused, isTrue);

      // Empty-ID initialization idle snapshot must be rejected completely.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: '',
        ),
      );
      // Matching idle snapshot before fav_1 ever actually started playing must NOT clear identity.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'fav_1',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.playingFavoriteId, 'fav_1');

      // Resume and advance fav_1 past 30% -> MUST keep playingFavoriteId and NEVER prebuffer radio.
      await ctrl.playOrToggleFavorite('fav_1');
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: 'fav_1',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.playingFavoriteId, 'fav_1');
      expect(fake.musicPrebufferCalls, isEmpty);

      // Natural completion idle AFTER fav_1 has started playing clears identity.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: 'fav_1',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.playingFavoriteId, isNull);
    });

    test('opGen guard blocks stale SUPERSEDED favorite and stale startSegment responses', () async {
      final startGate = Completer<bool>();
      fake.musicStartGate = startGate;
      final startFuture = ctrl.togglePlayPause();

      // User supersedes with a favorite play before start returns.
      final favGate = Completer<({bool ok, String code})>();
      fake.musicPlayFavoriteGate = favGate;
      final fav1Future = ctrl.playFavorite('fav_old');

      // User starts another favorite before fav_old returns.
      fake.musicPlayFavoriteGate = null;
      await ctrl.playFavorite('fav_new');
      expect(ctrl.playingFavoriteId, 'fav_new');

      // Stale startSegment fails and stale fav_old returns SUPERSEDED -> must not clobber fav_new.
      startGate.complete(false);
      favGate.complete((ok: false, code: 'SUPERSEDED'));
      await Future.wait([startFuture, fav1Future]);
      expect(ctrl.playingFavoriteId, 'fav_new');
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.errorMessage, isNull);
    });

    test('saveCurrentClip binds to originating segmentId and delete clears highlight', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;
      final gate = Completer<void>();
      fake.musicSaveFavoriteGate = gate;

      final saveFuture = ctrl.saveCurrentClip(title: 'Seg 1 Clip');
      // Crossfade to a fresh segment (via registered skip) while saving is still in flight.
      await ctrl.skipNext();
      final seg2 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 1000,
          durationMs: 30000,
          segmentId: seg2,
          seed: 1002,
        ),
      );
      await pumpEventQueue();
      gate.complete();
      expect(await saveFuture, isTrue);
      // Must NOT falsely highlight seg2!
      expect(ctrl.segmentId, seg2);
      expect(ctrl.isCurrentSegmentFavorited, isFalse);

      // Now save seg2, verify highlight, then delete it and verify highlight clears.
      fake.musicSaveFavoriteGate = null;
      expect(await ctrl.saveCurrentClip(title: 'Seg 2 Clip'), isTrue);
      expect(ctrl.isCurrentSegmentFavorited, isTrue);
      final seg2FavId = ctrl.favorites.first.id;
      expect(await ctrl.deleteFavorite(seg2FavId), isTrue);
      expect(ctrl.isCurrentSegmentFavorited, isFalse);
      expect(seg1, isNotEmpty);
    });

    test('playOrToggleFavorite toggles pause/resume without restarting', () async {
      await ctrl.saveCurrentClip(title: 'Fav Track');
      final favId = ctrl.favorites.first.id;
      expect(await ctrl.playOrToggleFavorite(favId), isTrue);
      expect(fake.musicPlayedFavoriteIds, [favId]);
      expect(ctrl.isPlaying, isTrue);

      expect(await ctrl.playOrToggleFavorite(favId), isTrue);
      expect(fake.musicPauseCount, 1);
      expect(ctrl.isPaused, isTrue);

      expect(await ctrl.playOrToggleFavorite(favId), isTrue);
      expect(fake.musicResumeCount, 1);
      expect(ctrl.isPlaying, isTrue);
      // Never replayed from disk when toggling active favorite.
      expect(fake.musicPlayedFavoriteIds.length, 1);
    });
  });

  group('Infinity FM BraunVoiceHome UI & aesthetic rules', () {
    testWidgets(
      'keeps naked 48px TransportKey, 5 buttons >=48dp, zero mode switch, and full tune/library flow',
      (tester) async {
        tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
        addTearDown(tester.platformDispatcher.clearLocaleTestValue);

        final fake = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicStatus(),
        );
        fake.musicFavorites = const [
          MusicFavorite(
            id: 'fav_seed_1',
            title: '深夜钢琴 · 00:30',
            presetId: 'lofi_piano',
            seed: 404,
            bpm: 84,
            caption: 'lofi piano',
            durationMs: 30000,
            sizeBytes: 5760044,
            createdAtMs: 1700000000000,
          ),
        ];

        await tester.pumpWidget(MaterialApp(home: BraunVoiceHome(bridge: fake)));
        await tester.pumpAndSettle();

        // Main stage & header display radio preset title.
        expect(find.byKey(const Key('music_canvas_slot')), findsOneWidget);
        expect(find.byKey(const Key('music_controls_slot')), findsOneWidget);
        expect(find.text('深夜钢琴 · Lo-Fi'), findsOneWidget);
        expect(find.byType(PlayerControls), findsNothing);
        expect(find.byType(ReadingWindow), findsNothing);
        // Zero redundant instrumental/vocal segmented toggle on main screen.
        expect(find.text('纯器乐'), findsNothing);
        expect(find.text('人声'), findsNothing);

        // Verify all 5 controls exist and meet >= 48dp hit target.
        for (final key in [
          const Key('music_tune_btn'),
          const Key('music_skip_btn'),
          const Key('music_play_btn'),
          const Key('music_favorite_btn'),
          const Key('music_library_btn'),
        ]) {
          final size = tester.getSize(find.byKey(key));
          expect(size.width, greaterThanOrEqualTo(48.0), reason: '$key width');
          expect(size.height, greaterThanOrEqualTo(48.0), reason: '$key height');
        }

        // Primary play button must reuse TransportKey(primary: true):
        // naked 48px icon with zero circle/border wrapper when idle/playing/paused.
        final transport = tester.widget<TransportKey>(
          find.byKey(const Key('music_play_btn')),
        );
        expect(transport.primary, isTrue);
        expect(transport.busy, isFalse);
        expect(
          find.descendant(
            of: find.byKey(const Key('music_play_btn')),
            matching: find.byType(DecoratedBox),
          ),
          findsNothing,
        );
        final icon = tester.widget<Icon>(
          find.descendant(
            of: find.byKey(const Key('music_play_btn')),
            matching: find.byType(Icon),
          ),
        );
        expect(icon.size, 48.0);

        // Tap central play -> generating uses refined spinner ring (busy: true, stop icon)
        // and shows 3-step micro-progress.
        await tester.tap(find.byKey(const Key('music_play_btn')));
        await tester.pump();
        final genTransport = tester.widget<TransportKey>(
          find.byKey(const Key('music_play_btn')),
        );
        expect(genTransport.busy, isTrue);
        expect(genTransport.icon, Icons.stop_rounded);
        expect(find.byKey(const Key('music_stage_stepper')), findsOneWidget);
        expect(find.text('编曲'), findsOneWidget);
        expect(find.text('渲染'), findsOneWidget);
        expect(find.text('解码'), findsOneWidget);

        // Emit playing + bufferedNext -> single-line endless radio status.
        fake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 18000,
            durationMs: 30000,
            bufferedNext: true,
            bufferedMs: 30000,
            amplitude: 0.65,
            segmentId: fake.musicStartCalls.first.segmentId,
            seed: 1001,
            presetId: 'lofi_piano',
          ),
        );
        await tester.pump();
        expect(find.text('00:18 / 00:30'), findsOneWidget);
        expect(find.text('∞ 无极续写中 · 已预缓冲 +30s'), findsOneWidget);

        // Open tune sheet and apply custom tuning (including >=48dp BPM Auto target).
        await tester.tap(find.byKey(const Key('music_tune_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        expect(find.byKey(const Key('radio_tune_sheet')), findsOneWidget);
        final autoSize = tester.getSize(find.byKey(const Key('radio_tune_bpm_auto')));
        expect(autoSize.width, greaterThanOrEqualTo(48.0));
        expect(autoSize.height, greaterThanOrEqualTo(48.0));
        await tester.enterText(
          find.byKey(const Key('radio_tune_caption_field')),
          'rainy rooftop rhodes chords',
        );
        await tester.tap(find.byKey(const Key('radio_tune_preset_indie_vocal')));
        await tester.pump();
        // Explicitly clear indie_vocal default lyrics -> pure instrumental override.
        await tester.enterText(find.byKey(const Key('radio_tune_lyrics_field')), '');
        await tester.pump();
        await tester.ensureVisible(
          find.byKey(const Key('radio_tune_apply_btn')),
        );
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        expect(fake.musicStartCalls.length, 2);
        final appliedReq =
            jsonDecode(fake.musicStartCalls.last.requestJson)
                as Map<String, dynamic>;
        expect(appliedReq['lyrics'], '');

        // Open library sheet via bottom-right button, switch to Favorites, toggle pause/resume, delete.
        await tester.tap(find.byKey(const Key('music_library_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        expect(find.byKey(const Key('radio_library_sheet')), findsOneWidget);
        await tester.tap(find.byKey(const Key('radio_tab_favorites')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 250));
        expect(find.text('深夜钢琴 · 00:30'), findsOneWidget);
        expect(find.textContaining('/data/user'), findsNothing);

        // Tap favorite row to play, tap again to pause without closing or replaying.
        await tester.tap(find.byKey(const Key('radio_fav_play_fav_seed_1')));
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_fav_play_fav_seed_1')));
        await tester.pump();
        expect(fake.musicPlayedFavoriteIds, ['fav_seed_1']);
        expect(fake.musicPauseCount, 1);

        await tester.tap(find.byKey(const Key('radio_fav_delete_fav_seed_1')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 250));
        expect(fake.musicDeletedFavoriteIds, ['fav_seed_1']);
        expect(find.text('还没有收藏的片段'), findsOneWidget);

        // Switch back to channels and switch preset via header too.
        await tester.tap(find.byKey(const Key('radio_tab_presets')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 250));
        await tester.tap(find.byKey(const Key('radio_preset_city_pop')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        expect(
          find.descendant(
            of: find.byType(VoiceHeader),
            matching: find.text('日落合成器 · City Pop'),
          ),
          findsOneWidget,
        );
        expect(tester.takeException(), isNull);
      },
    );

    for (final locale in [
      const Locale('zh', 'CN'),
      const Locale('en', 'US'),
      const Locale('es', 'ES'),
    ]) {
      testWidgets(
        '320dp @ 1.35x zero overflow for Infinity FM home, tune, and library (${locale.languageCode})',
        (tester) async {
          tester.platformDispatcher.localesTestValue = [locale];
          tester.platformDispatcher.localeTestValue = locale;
          tester.view.physicalSize = const Size(640, 1280);
          tester.view.devicePixelRatio = 2.0;
          addTearDown(() {
            tester.platformDispatcher.clearLocalesTestValue();
            tester.platformDispatcher.clearLocaleTestValue();
            tester.view.reset();
          });

          final fake = FakeVoicePlatformBridge(
            voices: const [],
            engineStatus: _musicStatus(),
          );
          fake.musicFavorites = const [
            MusicFavorite(
              id: 'fav_overflow_1',
              title: 'Late-Night Piano Session With Very Long Title',
              presetId: 'lofi_piano',
              seed: 1024,
              bpm: 84,
              caption: 'warm lofi piano',
              durationMs: 30000,
              sizeBytes: 5760044,
              createdAtMs: 1700000000000,
            ),
            MusicFavorite(
              id: 'fav_overflow_2',
              title: 'Rainy Jazz Rooftop Club 48kHz Stereo Clip',
              presetId: 'rainy_jazz',
              seed: 2048,
              bpm: 92,
              caption: 'rainy jazz trio',
              durationMs: 30000,
              sizeBytes: 5760044,
              createdAtMs: 1700000000001,
            ),
          ];
          await tester.pumpWidget(
            MediaQuery(
              data: const MediaQueryData(
                size: Size(320, 640),
                padding: EdgeInsets.only(top: 40, bottom: 24),
                textScaler: TextScaler.linear(1.35),
              ),
              child: BellbirdApp(bridge: fake),
            ),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);

          // Generating state
          await tester.tap(find.byKey(const Key('music_play_btn')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 200));
          expect(tester.takeException(), isNull);

          // Tune sheet
          await tester.tap(find.byKey(const Key('music_tune_btn')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 400));
          expect(find.byKey(const Key('radio_tune_sheet')), findsOneWidget);
          expect(tester.takeException(), isNull);
          Navigator.of(
            tester.element(find.byKey(const Key('radio_tune_sheet'))),
          ).pop();
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 400));

          // Library sheet (both channels & populated favorites tabs)
          await tester.tap(find.byKey(const Key('music_library_btn')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 400));
          expect(find.byKey(const Key('radio_library_sheet')), findsOneWidget);
          expect(tester.takeException(), isNull);
          await tester.tap(find.byKey(const Key('radio_tab_favorites')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 250));
          expect(find.byKey(const Key('radio_fav_play_fav_overflow_1')), findsOneWidget);
          expect(tester.takeException(), isNull);
        },
      );
    }
  });

  group('BenchmarkPage music RTF copy', () {
    testWidgets('shows 30% double-buffer music thresholds and handles inactive music record via catalog', (
      tester,
    ) async {
      addTearDown(ModelCatalog.resetActiveForTest);
      ModelCatalog.updateActive(
        ModelCatalog.tryParseJson('''
{
  "schemaVersion": 1,
  "updatedAt": "2026-12-21",
  "models": [
    {
      "id": "custom_music_pack",
      "name": "Music Pack",
      "sizeBytes": 0,
      "capabilities": ["music_generation"],
      "status": "coming_soon",
      "targets": {}
    }
  ]
}
''')!,
        isRemote: true,
      );

      tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
      addTearDown(tester.platformDispatcher.clearLocaleTestValue);

      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      // RTF 0.65 <= 0.70 -> seamless endless radio
      final seamlessRecord = ModelBenchmarkRecord(
        modelKey: ModelBenchmarkRecord.recordKey(
          'bbpack:ace-npu-v79:0123456789ab',
          'ace_flash.qtts',
        ),
        modelName: 'ace_flash.qtts',
        modelSourceKey: 'bbpack:ace-npu-v79:0123456789ab',
        rtf: 0.65,
        firstPcmMs: 1850,
        htpActive: true,
        chipCode: 'SM8750',
        hexagonArch: 'v79',
      );
      await tester.pumpWidget(
        MaterialApp(
          home: BenchmarkPage(
            bridge: fake,
            palette: MorandiPalette.slateMist,
            engineStatus: _musicStatus(),
            guide: DeviceModelGuideInfo.fallback(),
            initialRecord: seamlessRecord,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('benchmark_model_icon_music')), findsOneWidget);
      expect(find.textContaining('无极无缝续写'), findsOneWidget);
      expect(find.text('0.7'), findsOneWidget);

      // Inactive music record while TTS engine is active -> still displays music copy!
      fake.installedLocalModels = const [
        InstalledLocalModel(
          fileName: 'custom-music.bbpack',
          sizeBytes: 1024,
          format: 'bbpack',
          packId: 'custom_music_pack',
          modelId: 'custom_music_pack',
          modelFile: 'music.qtts',
          sourceKey: 'bbpack:custom_music_pack:abcdef012345',
        ),
      ];
      final inactiveMusicRecord = ModelBenchmarkRecord(
        modelKey: ModelBenchmarkRecord.recordKey(
          'bbpack:custom_music_pack:abcdef012345',
          'music.qtts',
        ),
        modelName: 'music.qtts',
        modelSourceKey: 'bbpack:custom_music_pack:abcdef012345',
        rtf: 0.85,
        firstPcmMs: 2100,
        htpActive: false,
      );
      await tester.pumpWidget(
        MaterialApp(
          key: const ValueKey('inactive_music_bench'),
          home: BenchmarkPage(
            bridge: fake,
            palette: MorandiPalette.slateMist,
            engineStatus: const EngineStatus(
              ready: true,
              modelName: 'tts.qtts',
              modality: 'tts',
            ),
            guide: DeviceModelGuideInfo.fallback(),
            initialModelName: 'music.qtts',
            initialModelSourceKey: 'bbpack:custom_music_pack:abcdef012345',
            initialRecord: inactiveMusicRecord,
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('benchmark_model_icon_music')), findsOneWidget);
      expect(find.textContaining('实时可生成'), findsOneWidget);
      expect(tester.takeException(), isNull);
    });
  });
}
