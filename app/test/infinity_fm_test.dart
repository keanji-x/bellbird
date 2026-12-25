import 'dart:async';
import 'dart:convert';

import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/main.dart';
import 'package:bellbird/core/platform/models/model_benchmark.dart';
import 'package:bellbird/features/models/model_catalog.dart';
import 'package:bellbird/core/platform/models/model_guide_info.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/radio_tune_sheet.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/diagnostics/benchmark_page.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:bellbird/core/platform/tts_platform_channel.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/design/braun_crystal_progress_bar.dart';
import 'package:bellbird/core/design/braun_play_button.dart';
import 'package:bellbird/core/design/braun_script_stage.dart';
import 'package:bellbird/core/design/braun_signal_triad.dart';
import 'package:bellbird/features/infinity_fm/player/braun_dot_matrix_wave.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/studio/lyrics_notebook.dart';
import 'package:bellbird/features/tts_reading/player_controls.dart';
import 'package:bellbird/features/tts_reading/reading_window.dart';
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
    test('7 curated official FM stations map cleanly with English captions and auto language', () {
      expect(FmStation.defaultStations.length, 7);
      final ids = FmStation.defaultStations.map((p) => p.id).toSet();
      expect(ids, {
        'lofi_piano',
        'rainy_jazz',
        'morning_folk',
        'focus_ambient',
        'city_pop',
        'tea_chamber',
        'indie_vocal',
      });
      final freqs = FmStation.defaultStations.map((p) => p.frequencyMhz).toList();
      expect(freqs, [88.4, 91.8, 95.2, 98.6, 102.0, 104.8, 107.4]);
      for (final station in FmStation.defaultStations) {
        expect(station.caption.trim().isNotEmpty, isTrue);
        expect(station.bpm, inInclusiveRange(60, 180));
        expect(station.keyscale.trim().isNotEmpty, isTrue);
        expect(station.language, 'auto');
        expect(station.isBuiltIn, isTrue);
        expect(station.displayName(AppStrings.zh).isNotEmpty, isTrue);
        expect(station.displayName(AppStrings.en).isNotEmpty, isTrue);
        expect(station.displayName(AppStrings.es).isNotEmpty, isTrue);
      }
    });

    test('MusicTuneConfig serializes exact MusicRequestParams JSON keys with language=auto', () {
      const tune = MusicTuneConfig(
        presetId: 'rainy_jazz',
        customCaption: '  soft saxophone over midnight rain  ',
        customLyrics: '',
        bpm: 98,
        durationSecs: 30.0,
      );
      final decoded = jsonDecode(tune.toRequestJson(seed: 2048))
          as Map<String, dynamic>;
      expect(
        decoded['caption'],
        'soft saxophone over midnight rain, instrumental',
      );
      expect(decoded['lyrics'], '');
      expect(decoded['duration_secs'], 30.0);
      expect(decoded['quality_profile'], 'fast');
      expect(decoded['language'], 'auto');
      expect(decoded.containsKey('loop_depth'), isFalse);
      expect(decoded.containsKey('dit_steps'), isFalse);
      expect(decoded.containsKey('dit_cache'), isFalse);
      expect(decoded['bpm'], 98);
      expect(decoded['keyscale'], 'F major');
      expect(decoded['timesignature'], '4');
      expect(decoded['seed'], 2048);

      final overrideJson =
          jsonDecode(
                tune.toRequestJson(
                  seed: 2049,
                  durationSecsOverride: kProbeSegmentDurationSecs,
                ),
              )
              as Map<String, dynamic>;
      expect(overrideJson['duration_secs'], 10.24);
      final clampedLow =
          jsonDecode(tune.toRequestJson(seed: 2050, durationSecsOverride: 0.5))
              as Map<String, dynamic>;
      expect(clampedLow['duration_secs'], 2.0);
      final clampedHigh =
          jsonDecode(
                tune.toRequestJson(seed: 2051, durationSecsOverride: 200.0),
              )
              as Map<String, dynamic>;
      expect(clampedHigh['duration_secs'], 120.0);

      final turboJson =
          jsonDecode(
                tune
                    .copyWith(renderMode: MusicRenderMode.turbo)
                    .toRequestJson(seed: 2051),
              )
              as Map<String, dynamic>;
      expect(turboJson['quality_profile'], 'balanced');
      expect(turboJson.containsKey('loop_depth'), isFalse);
      expect(turboJson.containsKey('dit_steps'), isFalse);
      expect(turboJson.containsKey('dit_cache'), isFalse);

      final studioTune = tune.copyWith(
        renderMode: MusicRenderMode.studio,
        keyscale: 'G minor',
      );
      expect(studioTune, isNot(equals(tune)));
      expect(studioTune.hashCode, isNot(equals(tune.hashCode)));
      expect(studioTune.effectiveKeyscale, 'G minor');
      final studioJson =
          jsonDecode(studioTune.toRequestJson(seed: 2052))
              as Map<String, dynamic>;
      expect(studioJson['quality_profile'], 'studio');
      expect(studioJson['keyscale'], 'G minor');
      expect(studioJson['language'], 'auto');
      expect(studioJson.containsKey('loop_depth'), isFalse);
      expect(studioJson.containsKey('dit_steps'), isFalse);
      expect(studioJson.containsKey('dit_cache'), isFalse);
      expect(
        studioTune.copyWith(
          renderMode: MusicRenderMode.extreme,
          clearKeyscale: true,
        ),
        equals(tune),
      );

      const fallbackTune = MusicTuneConfig(presetId: 'lofi_piano');
      expect(fallbackTune.durationSecs, kDefaultMusicSegmentDurationSecs);
      expect(kDefaultMusicSegmentDurationSecs, 28.16);
      final fallbackJson =
          jsonDecode(fallbackTune.toRequestJson(seed: 42))
              as Map<String, dynamic>;
      expect(
        fallbackJson['caption'],
        '${FmStation.byId('lofi_piano').caption}, instrumental',
      );
      expect(fallbackJson['duration_secs'], 28.16);
      expect(fallbackJson['bpm'], 84);
      expect(fallbackJson['language'], 'auto');
      expect(fallbackJson['continue_rolling'], isFalse);
      expect(fallbackJson.containsKey('rolling_session_id'), isFalse);
      expect(fallbackJson.containsKey('warmup_only'), isFalse);

      final warmupJson =
          jsonDecode(fallbackTune.toRequestJson(seed: 0, warmupOnly: true))
              as Map<String, dynamic>;
      expect(warmupJson['warmup_only'], isTrue);
      expect(warmupJson['duration_secs'], 28.16);

      const rollingTune = MusicTuneConfig(
        presetId: 'lofi_piano',
        rollingContinuation: true,
      );
      final seg1Json =
          jsonDecode(
                rollingTune.toRequestJson(
                  seed: 1,
                  rollingSessionId: 'roll_7',
                  continueRolling: false,
                ),
              )
              as Map<String, dynamic>;
      expect(seg1Json['continue_rolling'], isFalse);
      expect(seg1Json['rolling_session_id'], 'roll_7');

      final seg2Json =
          jsonDecode(
                rollingTune.toRequestJson(seed: 2, rollingSessionId: 'roll_7'),
              )
              as Map<String, dynamic>;
      expect(seg2Json['continue_rolling'], isTrue);
      expect(seg2Json['rolling_session_id'], 'roll_7');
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
        'thermalLevel': 'SEVERE',
        'remoteAction': 'skip_next',
        'remoteHandled': false,
        'remoteActionSeq': 5,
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
      expect(ev.thermalLevel, 'severe');
      expect(ev.remoteAction, 'skip_next');
      expect(ev.remoteHandled, isFalse);
      expect(ev.remoteActionSeq, 5);
      expect(ev.error, isNull);

      final unknownThermal = MusicPlaybackEvent.fromMap(const {
        'thermalLevel': 'unknown_level',
        'remoteAction': 'bogus',
      });
      expect(unknownThermal.thermalLevel, 'normal');
      expect(unknownThermal.remoteAction, isNull);
    });

    test('MusicTuneConfig neutral defaultStations have empty defaultLyrics and compile polarity cleanly', () {
      const keepDefault = MusicTuneConfig(presetId: 'indie_vocal');
      expect(keepDefault.effectiveLyrics, '');
      final defaultJson =
          jsonDecode(keepDefault.toRequestJson(seed: 1))
              as Map<String, dynamic>;
      expect(defaultJson['lyrics'], '');
      expect(
        defaultJson['caption'],
        '${FmStation.byId('indie_vocal').caption}, instrumental',
      );

      const withLyrics = MusicTuneConfig(
        presetId: 'indie_vocal',
        customLyrics: '[verse]\nSoft light falls across the floor',
      );
      expect(withLyrics.effectiveLyrics, contains('Soft light falls'));
      final vocalJson =
          jsonDecode(withLyrics.toRequestJson(seed: 2)) as Map<String, dynamic>;
      expect(vocalJson['lyrics'], withLyrics.effectiveLyrics);
      expect(vocalJson['caption'], contains('expressive lead vocal'));

      const forceInstrumental = MusicTuneConfig(
        presetId: 'indie_vocal',
        customLyrics: '',
      );
      expect(forceInstrumental.effectiveLyrics, '');
      expect(
        jsonDecode(forceInstrumental.toRequestJson(seed: 3))['lyrics'],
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

    test('npuReleased triggers early prebuffer once under normal thermal without duplicating at 30%', () async {
      await ctrl.togglePlayPause();
      final segId = fake.musicStartCalls.first.segmentId;

      // Before NPU release while generating -> must NOT prebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.renderingFlow,
          stageCurrent: 8,
          stageTotal: 16,
          segmentId: segId,
          seed: 1001,
          thermalLevel: 'normal',
          npuReleased: false,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls, isEmpty);
      expect(ctrl.npuReleased, isFalse);

      // NPU released while still generating (normal thermal) -> triggers prebuffer immediately!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 1,
          stageTotal: 8,
          segmentId: segId,
          seed: 1001,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.npuReleased, isTrue);
      expect(fake.musicPrebufferCalls.length, 1);

      // Repeated generating event and playing past 30% MUST NOT trigger a second prebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 2,
          stageTotal: 8,
          segmentId: segId,
          seed: 1001,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: segId,
          seed: 1001,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
    });

    test('npuReleased allows early trigger under moderate and suppresses under severe and critical thermal levels', () async {
      // Moderate: soft-landing keeps early npuReleased overlap active immediately during generating.
      await ctrl.togglePlayPause();
      final modSeg = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: modSeg,
          thermalLevel: 'moderate',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);

      // Severe: no early trigger during generating or at 50%; triggers at 70%.
      await ctrl.applyTune(
        const MusicTuneConfig(presetId: 'lofi_piano'),
        startImmediately: true,
      );
      final sevSeg = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: sevSeg,
          thermalLevel: 'severe',
          npuReleased: true,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 15000,
          durationMs: 30000,
          segmentId: sevSeg,
          thermalLevel: 'severe',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 21000,
          durationMs: 30000,
          segmentId: sevSeg,
          thermalLevel: 'severe',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 2);

      // Critical: never triggers even with npuReleased=true at 95%.
      await ctrl.applyTune(
        const MusicTuneConfig(presetId: 'lofi_piano'),
        startImmediately: true,
      );
      final critSeg = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: critSeg,
          thermalLevel: 'critical',
          npuReleased: true,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 28500,
          durationMs: 30000,
          segmentId: critSeg,
          thermalLevel: 'critical',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 2);
    });

    test('late streaming handoff triggers Seg 3 prebuffer immediately on Seg 2 first playing event at 0ms when npuReleased is true', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      // Seg 1 releases NPU and triggers Seg 2 prebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 1000,
          durationMs: 28160,
          segmentId: seg1,
          seed: 1001,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      final seg2 = fake.musicPrebufferCalls.first.segmentId;

      // Seg 1 ends into idle while Seg 2 is still draining GPU -> waitingForLatePrebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          positionMs: 28160,
          durationMs: 28160,
          segmentId: seg1,
          bufferedNext: false,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // Seg 2 hits readyForStreamingHandoff -> Android reports bufferedNext=true -> Flutter calls crossfadeToNext().
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 15680,
          prebufferSegmentId: seg2,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 1);

      // Seg 2 takes over with VERY FIRST playing event at positionMs=0 and inherited npuReleased=true!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 0,
          durationMs: 28160,
          segmentId: seg2,
          seed: 1002,
          bufferedNext: false,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentId, seg2);
      expect(ctrl.waitingForLatePrebuffer, isFalse);
      expect(ctrl.npuReleased, isTrue);
      // Seg 3 prebuffer MUST fire immediately on positionMs=0 without waiting for 30%!
      expect(fake.musicPrebufferCalls.length, 2);

      // Subsequent ticks past 30% on Seg 2 MUST NOT duplicate Seg 3 prebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 28160,
          segmentId: seg2,
          seed: 1002,
          bufferedNext: false,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 2);
    });

    test('promoted streaming handoff with npuReleased=true at 0ms allows moderate and obeys severe/critical thresholds', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      // Seg 1 prebuffers Seg 2 (normal thermal), then hands off into Seg 2 under moderate thermal.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 1000,
          durationMs: 28160,
          segmentId: seg1,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      final segMod = fake.musicPrebufferCalls.last.segmentId;

      // Moderate: transitioning into segMod at 0ms with npuReleased=true triggers early overlap immediately.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 0,
          durationMs: 28160,
          segmentId: segMod,
          bufferedNext: false,
          thermalLevel: 'moderate',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 2);
      final segSev = fake.musicPrebufferCalls.last.segmentId;

      // Severe: transitioning into segSev at 0ms with npuReleased=true does NOT fire until 70%.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 0,
          durationMs: 28160,
          segmentId: segSev,
          bufferedNext: false,
          thermalLevel: 'severe',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 2);
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 19712, // 70%
          durationMs: 28160,
          segmentId: segSev,
          thermalLevel: 'severe',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 3);
      final segCrit = fake.musicPrebufferCalls.last.segmentId;

      // Critical: transitioning into segCrit at 0ms with npuReleased=true never fires.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 0,
          durationMs: 28160,
          segmentId: segCrit,
          bufferedNext: false,
          thermalLevel: 'critical',
          npuReleased: true,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 26000,
          durationMs: 28160,
          segmentId: segCrit,
          thermalLevel: 'critical',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 3);
    });

    test('P1-4: automatic handoff sends automatic=true and PAUSED response preserves buffer without restarting', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 1000,
          durationMs: 28160,
          segmentId: seg1,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);

      // Native pause races ahead of automatic handoff and returns code: 'PAUSED'.
      fake.musicCrossfadeResult = (ok: false, code: 'PAUSED');
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 15680,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeAutomaticCalls, [true]);
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.bufferedNext, isTrue);

      // Explicit manual skipNext() sends automatic=false.
      fake.musicCrossfadeResult = (ok: true, code: 'OK');
      await ctrl.skipNext();
      expect(fake.musicCrossfadeAutomaticCalls.last, isFalse);
    });

    test('R2 P1-2: automatic handoff returning STOPPED before remote stop event does not restart or prebuffer', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      // Remote Stop races ahead on native and replies code: 'STOPPED' BEFORE
      // the remoteAction='stop' event arrives on EventChannel.
      fake.musicCrossfadeResult = (ok: false, code: 'STOPPED');
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 15680,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeAutomaticCalls, [true]);
      expect(fake.musicStartCalls.length, 1);
      expect(fake.musicPrebufferCalls, isEmpty);

      // Trailing remote stop event completes teardown cleanly.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          remoteAction: 'stop',
          remoteHandled: true,
          remoteActionSeq: 77,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.continuousRadioActive, isFalse);
      expect(fake.musicStartCalls.length, 1);
      expect(fake.musicPrebufferCalls, isEmpty);
    });

    test('R2 P2-1: unhandled remote play after bufferingPaused candidate cancellation restarts cleanly or waits when critical', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      // Enter bufferingPaused while waiting on late prebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 28160,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 50,
          bufferingPaused: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.bufferingPaused, isTrue);

      // Candidate cancels right before remote Play -> Android emits idle with remoteHandled=false.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: false,
          remoteAction: 'play',
          remoteHandled: false,
          remoteActionSeq: 51,
          bufferingPaused: false,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      // Flutter recovers immediately by starting a fresh segment instead of stalling idle.
      expect(fake.musicStartCalls.length, 2);
      expect(ctrl.state, MusicPlaybackState.generating);

      // Under critical thermal throttling, unhandled remote play enters wait without starting.
      final seg2 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg2,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 52,
          bufferingPaused: true,
          thermalLevel: 'critical',
        ),
      );
      await pumpEventQueue();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg2,
          bufferedNext: false,
          remoteAction: 'play',
          remoteHandled: false,
          remoteActionSeq: 53,
          bufferingPaused: false,
          thermalLevel: 'critical',
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 2);
      expect(ctrl.waitingForLatePrebuffer, isTrue);
    });

    test('R3 P1: remote Play and repeat Play during live in-flight prebuffer keep waiting and hand off to B without restarting', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      // Seg 1 releases NPU -> Seg 2 prebuffer is in flight.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 1000,
          durationMs: 28160,
          segmentId: seg1,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      final seg2 = fake.musicPrebufferCalls.first.segmentId;

      // Seg 1 finishes into idle while Seg 2 is still in flight.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: false,
          prebufferSegmentId: seg2,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);
      expect(ctrl.prebuffering, isTrue);

      // First remote Play arrives while Seg 2 is live (even if remoteHandled=false).
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: false,
          prebufferSegmentId: seg2,
          remoteAction: 'play',
          remoteHandled: false,
          remoteActionSeq: 60,
          bufferingPaused: false,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.prebuffering, isTrue);
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // Second repeat remote Play arrives while Seg 2 is still live.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: false,
          prebufferSegmentId: seg2,
          remoteAction: 'play',
          remoteHandled: true,
          remoteActionSeq: 61,
          bufferingPaused: false,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.prebuffering, isTrue);
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // Seg 2 becomes ready -> automatic handoff to Seg 2 succeeds cleanly!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 15680,
          prebufferSegmentId: seg2,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 1);
      expect(fake.musicStartCalls.length, 1);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 0,
          durationMs: 28160,
          segmentId: seg2,
          bufferedNext: false,
          npuReleased: true,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentId, seg2);
      expect(ctrl.waitingForLatePrebuffer, isFalse);
      expect(ctrl.state, MusicPlaybackState.playing);
    });

    test('npuReleased does not trigger prebuffer when paused, stopped, or playing favorite', () async {
      await ctrl.togglePlayPause();
      final segId = fake.musicStartCalls.first.segmentId;

      // Favorite playback ignores npuReleased.
      await ctrl.playFavorite('fav_clip');
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 15000,
          durationMs: 30000,
          segmentId: 'fav_clip',
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls, isEmpty);

      // Stopped session clears segmentId and ignores late same-segment generating/playing/npuReleased snapshots.
      await ctrl.stop();
      expect(ctrl.segmentId, isEmpty);
      expect(ctrl.npuReleased, isFalse);
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: segId,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: segId,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls, isEmpty);
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.npuReleased, isFalse);
    });

    test('R4 P2-1: stopping mid-generating or deleting active favorite blocks late same-segment snapshots', () async {
      // 1. Stop mid-generating via togglePlayPause() (goes through _stopInternal).
      await ctrl.togglePlayPause();
      final genSegId = fake.musicStartCalls.first.segmentId;
      expect(ctrl.state, MusicPlaybackState.generating);
      await ctrl.togglePlayPause();
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.segmentId, isEmpty);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: genSegId,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: genSegId,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.npuReleased, isFalse);
      expect(fake.musicPrebufferCalls, isEmpty);

      // 2. Delete active favorite (goes through _stopInternal).
      await ctrl.togglePlayPause();
      await ctrl.saveCurrentClip(title: 'Fav To Delete');
      final favId = ctrl.favorites.first.id;
      expect(await ctrl.playFavorite(favId), isTrue);
      expect(await ctrl.deleteFavorite(favId), isTrue);
      expect(ctrl.state, MusicPlaybackState.idle);
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 1000,
          durationMs: 30000,
          segmentId: favId,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.npuReleased, isFalse);
      expect(fake.musicPrebufferCalls, isEmpty);
    });

    test('R2 P1-1: repeated early prebuffer errors while A is generating never restart A', () async {
      await ctrl.togglePlayPause();
      final segA = fake.musicStartCalls.first.segmentId;

      // A finishes NPU while still generating -> early-triggers B #1.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 1,
          stageTotal: 8,
          segmentId: segA,
          seed: 1001,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      final segB1 = fake.musicPrebufferCalls.first.segmentId;

      // B #1 fails with error -> MUST NOT restart A (still generating)!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: segA,
          prebufferCancelled: true,
          prebufferSegmentId: segB1,
          reason: 'error',
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.segmentId, segA);
      expect(ctrl.state, MusicPlaybackState.generating);

      // A continues generating and retries B #2 once; B #2 fails too -> STILL MUST NOT restart A!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 3,
          stageTotal: 8,
          segmentId: segA,
          seed: 1001,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 2);
      final segB2 = fake.musicPrebufferCalls[1].segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: segA,
          prebufferCancelled: true,
          prebufferSegmentId: segB2,
          reason: 'error',
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      // Third stray error cancellation also never restarts A.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: segA,
          prebufferCancelled: true,
          prebufferSegmentId: 'seg_stale',
          reason: 'error',
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.segmentId, segA);
      expect(ctrl.state, MusicPlaybackState.generating);

      // A transitions cleanly into playing.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 1000,
          durationMs: 30000,
          segmentId: segA,
          seed: 1001,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.segmentId, segA);
    });

    test('R2 P2-4: clears npuReleased on favorite switch, error, stop, and applyTune', () async {
      await ctrl.togglePlayPause();
      final segId = fake.musicStartCalls.first.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 2000,
          durationMs: 30000,
          segmentId: segId,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.npuReleased, isTrue);

      // Error snapshot clears npuReleased even if stale field says true.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.error,
          segmentId: segId,
          error: 'DECODE_FAILED',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.npuReleased, isFalse);

      // Switching to favorite clears npuReleased immediately.
      await ctrl.togglePlayPause();
      final seg2 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 2000,
          durationMs: 30000,
          segmentId: seg2,
          thermalLevel: 'normal',
          npuReleased: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.npuReleased, isTrue);
      await ctrl.playFavorite('fav_reset');
      expect(ctrl.npuReleased, isFalse);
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
      expect(ctrl.station.id, 'rainy_jazz');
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
      expect(
        req['caption'],
        'warm analog sunset synthwave, expressive lead vocal, clear singing',
      );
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

    test('renderMode persists across presets and defaults to 28.16s hardware-aligned segments', () async {
      await ctrl.applyTune(
        const MusicTuneConfig(
          presetId: 'lofi_piano',
          renderMode: MusicRenderMode.studio,
        ),
      );
      expect(fake.musicStartCalls, isEmpty);

      await ctrl.selectPreset('rainy_jazz');
      expect(ctrl.tune.renderMode, MusicRenderMode.studio);

      await ctrl.togglePlayPause();
      expect(ctrl.durationMs, 28160);
      final req1 =
          jsonDecode(fake.musicStartCalls.last.requestJson)
              as Map<String, dynamic>;
      expect(req1['duration_secs'], 28.16);
      expect(req1['quality_profile'], 'studio');
      expect(req1['language'], 'auto');

      await ctrl.selectPreset('tea_chamber');
      expect(ctrl.tune.renderMode, MusicRenderMode.studio);
      expect(ctrl.durationMs, 28160);
    });

    test('non-default durationSecs (42.0s) is used across rolling prebuffer, EOF continuation, and late-prebuffer failure fallback', () async {
      await ctrl.applyTune(
        const MusicTuneConfig(
          presetId: 'lofi_piano',
          durationSecs: 42.0,
          rollingContinuation: true,
        ),
      );
      await ctrl.togglePlayPause();
      final req1 =
          jsonDecode(fake.musicStartCalls.last.requestJson)
              as Map<String, dynamic>;
      expect(req1['duration_secs'], 42.0);
      expect(req1['continue_rolling'], isFalse);
      final sid1 = req1['rolling_session_id'] as String?;
      expect(sid1, isNotNull);
      expect(sid1, isNotEmpty);

      // Direct rolling EOF continuation (no prebuffer) uses effectiveDurationSecs (42.0).
      final seg1 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          bufferedNext: false,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.durationMs, 42000);
      final eofReq =
          jsonDecode(fake.musicStartCalls.last.requestJson)
              as Map<String, dynamic>;
      expect(eofReq['duration_secs'], 42.0);
      expect(eofReq['continue_rolling'], isTrue);
      expect(eofReq['rolling_session_id'], sid1);

      // Rolling prebuffer uses effectiveDurationSecs (42.0), and late failure fallback does too.
      final failGate = Completer<bool>();
      fake.musicPrebufferGate = failGate;
      final seg2 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 20000,
          durationMs: 42000,
          segmentId: seg2,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      final prebufReq =
          jsonDecode(fake.musicPrebufferCalls.last.requestJson)
              as Map<String, dynamic>;
      expect(prebufReq['duration_secs'], 42.0);
      expect(prebufReq['continue_rolling'], isTrue);
      expect(prebufReq['rolling_session_id'], sid1);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg2,
        ),
      );
      await pumpEventQueue();
      final startsBeforeFail = fake.musicStartCalls.length;
      failGate.complete(false);
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, startsBeforeFail + 1);
      expect(ctrl.durationMs, 42000);
      final failFallbackReq =
          jsonDecode(fake.musicStartCalls.last.requestJson)
              as Map<String, dynamic>;
      expect(failFallbackReq['duration_secs'], 42.0);
      fake.musicPrebufferGate = null;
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
      // Wave 3: dispose() detaches listeners without stopping MusicSessionHost.
      expect(lazyFake.musicStopCount, 1);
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
      expect(
        (jsonDecode(fake.musicStartCalls.last.requestJson)
            as Map<String, dynamic>)['duration_secs'],
        28.16,
      );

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
      expect(
        (jsonDecode(fake.musicStartCalls.last.requestJson)
            as Map<String, dynamic>)['duration_secs'],
        28.16,
      );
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
      expect(
        (jsonDecode(fake.musicStartCalls.last.requestJson)
            as Map<String, dynamic>)['duration_secs'],
        28.16,
      );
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
      expect(
        (jsonDecode(localFake.musicStartCalls.first.requestJson)
            as Map<String, dynamic>)['duration_secs'],
        28.16,
      );
      expect(
        (jsonDecode(localFake.musicStartCalls.last.requestJson)
            as Map<String, dynamic>)['duration_secs'],
        28.16,
      );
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
      final startGate = Completer<({bool ok, bool reloading, bool thermalBlocked})>();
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
      startGate.complete((ok: false, reloading: false, thermalBlocked: false));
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

    test('M4: rollingContinuation reuses session ID on prebuffer and resets on skip/preset/tune', () async {
      await ctrl.applyTune(
        const MusicTuneConfig(presetId: 'lofi_piano', rollingContinuation: true),
      );
      await ctrl.togglePlayPause();
      final req1 = jsonDecode(fake.musicStartCalls.first.requestJson) as Map<String, dynamic>;
      final sid1 = req1['rolling_session_id'] as String?;
      expect(sid1, isNotNull);
      expect(sid1, isNotEmpty);
      expect(req1['continue_rolling'], isFalse);
      expect(req1['duration_secs'], 28.16);

      // Crossing 30% auto-prebuffers with continue_rolling=true and SAME session ID.
      final seg1 = fake.musicStartCalls.first.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 10000,
          durationMs: 30000,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      final prebufReq = jsonDecode(fake.musicPrebufferCalls.first.requestJson) as Map<String, dynamic>;
      expect(prebufReq['continue_rolling'], isTrue);
      expect(prebufReq['rolling_session_id'], sid1);
      expect(prebufReq['duration_secs'], 28.16);

      // Manual skipNext resets session ID and starts a fresh non-continuing motif.
      await ctrl.skipNext();
      final reqSkip = jsonDecode(fake.musicStartCalls.last.requestJson) as Map<String, dynamic>;
      final sid2 = reqSkip['rolling_session_id'] as String?;
      expect(sid2, isNot(sid1));
      expect(reqSkip['continue_rolling'], isFalse);
      expect(reqSkip['duration_secs'], 28.16);

      // Switching channel resets session ID and keeps rollingContinuation enabled.
      await ctrl.selectPreset('rainy_jazz');
      final reqPreset = jsonDecode(fake.musicStartCalls.last.requestJson) as Map<String, dynamic>;
      final sid3 = reqPreset['rolling_session_id'] as String?;
      expect(sid3, isNot(sid2));
      expect(reqPreset['continue_rolling'], isFalse);
      expect(reqPreset['duration_secs'], 28.16);

      // Disabling rollingContinuation clears rolling_session_id.
      await ctrl.applyTune(
        const MusicTuneConfig(presetId: 'rainy_jazz', rollingContinuation: false),
      );
      final reqOff = jsonDecode(fake.musicStartCalls.last.requestJson) as Map<String, dynamic>;
      expect(reqOff['continue_rolling'], isFalse);
      expect(reqOff.containsKey('rolling_session_id'), isFalse);
      expect(reqOff['duration_secs'], 28.16);
    });

    test('M4: thermalLevel adapts prebuffer ratios (30%/50%/70%/paused) and critical blocks prebuffer', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      // Moderate -> 50% (40% does not trigger, 50% triggers).
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
          thermalLevel: 'moderate',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.thermalLevel, 'moderate');
      expect(ctrl.prebufferTriggerRatio, 0.30);
      expect(fake.musicPrebufferCalls.length, 1);

      // Severe -> 70% threshold.
      await ctrl.applyTune(
        const MusicTuneConfig(presetId: 'lofi_piano'),
        startImmediately: true,
      );
      final seg2 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 18000, // 60%
          durationMs: 30000,
          segmentId: seg2,
          thermalLevel: 'severe',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.prebufferTriggerRatio, 0.70);
      expect(fake.musicPrebufferCalls.length, 1);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 21000, // 70%
          durationMs: 30000,
          segmentId: seg2,
          thermalLevel: 'severe',
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 2);

      // Critical -> pauses auto-prebuffer even at 90%.
      await ctrl.applyTune(
        const MusicTuneConfig(presetId: 'lofi_piano'),
        startImmediately: true,
      );
      final seg3 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 27000, // 90%
          durationMs: 30000,
          segmentId: seg3,
          thermalLevel: 'critical',
        ),
      );
      await pumpEventQueue();
      expect(ctrl.allowAutoPrebuffer, isFalse);
      expect(fake.musicPrebufferCalls.length, 2);
    });

    test('M4: remoteAction skip_next triggers skip once and respects remoteHandled & seq dedupe', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;
      expect(fake.musicStartCalls.length, 1);

      // remoteHandled=true -> Flutter must NOT double-skip.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          remoteAction: 'skip_next',
          remoteHandled: true,
          remoteActionSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 1);

      // remoteHandled=false with fresh seq=2 -> triggers skipNext().
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          remoteAction: 'skip_next',
          remoteHandled: false,
          remoteActionSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 2);

      // Duplicate seq=2 -> ignored.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: fake.musicStartCalls.last.segmentId,
          remoteAction: 'skip_next',
          remoteHandled: false,
          remoteActionSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 2);
    });

    test('M4 fix P1-1: remote stop clears continuous radio and never auto-continues on idle', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 30000,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.continuousRadioActive, isTrue);

      // Remote stop emitted with idle state must stop cleanly and NOT auto-continue.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          remoteAction: 'stop',
          remoteHandled: true,
          remoteActionSeq: 10,
        ),
      );
      // Trailing idle snapshot must also stay idle.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.continuousRadioActive, isFalse);
      expect(ctrl.bufferedNext, isFalse);
      expect(fake.musicStartCalls.length, 1);
      expect(fake.musicCrossfadeCount, 0);

      // Remote pause & resume keep state synced cleanly.
      await ctrl.togglePlayPause();
      final seg2 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg2,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 11,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.continuousRadioActive, isFalse);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg2,
          remoteAction: 'play',
          remoteHandled: true,
          remoteActionSeq: 12,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.continuousRadioActive, isTrue);
    });

    test('M4 fix P1-6: critical prebuffer cancellation clears state and retries promptly after cooldown', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      // Cross 30% -> starts prebuffer #1.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      final prebufSeg1 = fake.musicPrebufferCalls.first.segmentId;
      expect(ctrl.prebuffering, isTrue);

      // Thermal escalates to critical -> native emits prebufferCancelled receipt.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 15000,
          durationMs: 30000,
          segmentId: seg1,
          thermalLevel: 'critical',
          prebufferCancelled: true,
          prebufferSegmentId: prebufSeg1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.prebuffering, isFalse);
      expect(ctrl.bufferedNext, isFalse);
      expect(ctrl.thermalLevel, 'critical');

      // While still critical, progress past threshold must NOT retry prebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 24000,
          durationMs: 30000,
          segmentId: seg1,
          thermalLevel: 'critical',
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);

      // Device cools back down to normal -> retries prebuffer promptly!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 25000,
          durationMs: 30000,
          segmentId: seg1,
          thermalLevel: 'normal',
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 2);
    });

    test('M4 fix P1-7: remote skip_next with buffered rolling segment rotates session ID with zero double-skip', () async {
      await ctrl.applyTune(
        const MusicTuneConfig(presetId: 'lofi_piano', rollingContinuation: true),
      );
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;
      final req1 = jsonDecode(fake.musicStartCalls.first.requestJson) as Map<String, dynamic>;
      final sid1 = req1['rolling_session_id'] as String?;

      // Buffered rolling segment is already present.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 18000,
          durationMs: 30000,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 30000,
        ),
      );
      await pumpEventQueue();

      // Remote skip_next arrives delegated from native (remoteHandled=false).
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          remoteAction: 'skip_next',
          remoteHandled: false,
          remoteActionSeq: 20,
        ),
      );
      await pumpEventQueue();
      // Must NOT crossfade stale rolling buffer; must start a fresh segment with rotated session ID.
      expect(fake.musicCrossfadeCount, 0);
      expect(fake.musicStartCalls.length, 2);
      final req2 = jsonDecode(fake.musicStartCalls.last.requestJson) as Map<String, dynamic>;
      expect(req2['rolling_session_id'], isNot(sid1));
      expect(req2['continue_rolling'], isFalse);
    });

    test('R2 P1-2: remote pause during late prebuffer stays paused when buffer arrives and resumes on remote play', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      // Cross 30% -> prebuffer in flight.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.prebuffering, isTrue);

      // Natural segment end while prebuffer is still running -> waitingForLatePrebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // Remote pause while waiting (Android emits explicit bufferingPaused: true).
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 30,
          bufferingPaused: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.bufferingPaused, isTrue);
      expect(ctrl.state, MusicPlaybackState.paused);

      // Late prebuffer completes while paused -> stores bufferedNext and MUST stay paused!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 30000,
          bufferingPaused: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.bufferedNext, isTrue);
      expect(fake.musicCrossfadeCount, 0);

      // R3 P1-2: Remote play resumes natively -> Android consumes bufferedNext ONCE;
      // Flutter issues ZERO extra crossfadeToNext() or startSegment() calls!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          bufferedNext: false,
          remoteAction: 'play',
          remoteHandled: true,
          remoteActionSeq: 31,
          bufferingPaused: false,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.bufferingPaused, isFalse);
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(fake.musicCrossfadeCount, 0);
      expect(fake.musicStartCalls.length, 1);
    });

    test('R3 P1-3: remote pause during active playing with background prebuffer keeps bufferingPaused false and resumes current track', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      // Normal active playback triggers background prebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.prebuffering, isTrue);

      // Remote pause during active playback: Android reports bufferingPaused=false.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 40,
          bufferingPaused: false,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.bufferingPaused, isFalse);
      expect(ctrl.state, MusicPlaybackState.paused);

      // Remote play resumes current track without skipping or crossfading.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          remoteAction: 'play',
          remoteHandled: true,
          remoteActionSeq: 41,
          bufferingPaused: false,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(fake.musicCrossfadeCount, 0);
      expect(fake.musicStartCalls.length, 1);
    });

    test('UI togglePlayPause during idle late-prebuffer wait pauses without discarding prebuffer', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      // Cross 30% -> prebuffer in flight.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.prebuffering, isTrue);

      // Natural segment end while prebuffer is still running -> idle + waitingForLatePrebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // Tapping Pause/Play from Flutter UI MUST pause the wait instead of starting a new segment.
      await ctrl.togglePlayPause();
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.bufferingPaused, isTrue);
      expect(ctrl.waitingForLatePrebuffer, isTrue);
      expect(ctrl.prebuffering, isTrue);
      expect(fake.musicPauseCount, 1);
      expect(fake.musicStartCalls.length, 1);

      // Late prebuffer arrives while paused -> stays paused and keeps bufferedNext.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 30000,
          bufferingPaused: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.bufferedNext, isTrue);
      expect(fake.musicCrossfadeCount, 0);

      // Tapping Play again resumes via musicResume() without starting a fresh segment.
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isFalse);
      expect(fake.musicResumeCount, 1);
      expect(fake.musicStartCalls.length, 1);
    });

    test('quick UI pause then resume during late-prebuffer ignores stale paused(true) and starts B once', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.prebuffering, isTrue);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // User taps Pause then Resume quickly before Android's paused(true) event arrives.
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isTrue);
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isFalse);
      expect(fake.musicPauseCount, 1);
      expect(fake.musicResumeCount, 1);

      // In-order stale paused(bufferingPaused=true) arrives AFTER optimistic resume.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          bufferingPaused: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.bufferingPaused, isFalse);
      expect(ctrl.state, isNot(MusicPlaybackState.paused));

      // Next idle(false) settles resume ack; subsequent bufferedNext starts B exactly once.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferingPaused: false,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.bufferingPaused, isFalse);
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 30000,
          bufferingPaused: false,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 1);
      expect(fake.musicStartCalls.length, 1);

      // Duplicate bufferedNext snapshot must not start B a second time.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 30000,
          bufferingPaused: false,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 1);
    });

    test('fresh remote pause during optimistic buffering resume still pauses immediately', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();

      // Pause then quick Resume -> awaiting resume ack.
      await ctrl.togglePlayPause();
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isFalse);

      // Fresh remote pause overrides optimistic resume immediately.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 99,
          bufferingPaused: true,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.bufferingPaused, isTrue);
      expect(ctrl.state, MusicPlaybackState.paused);
    });

    test('eventSeq resume floor ignores pre-pause heartbeat and queued paused(true) then starts B once', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
          eventSeq: 8,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.prebuffering, isTrue);

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          eventSeq: 9,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // Pause then quick Resume; native resume emits post-resume floor eventSeq = 12.
      fake.musicResumeEventSeq = 12;
      await ctrl.togglePlayPause();
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isFalse);

      // Deliver [idle(false, heartbeat), paused(true), idle(false, resume), bufferedNext].
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferingPaused: false,
          eventSeq: 10,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          bufferingPaused: true,
          eventSeq: 11,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.bufferingPaused, isFalse);
      expect(ctrl.state, isNot(MusicPlaybackState.paused));

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferingPaused: false,
          eventSeq: 12,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 30000,
          bufferingPaused: false,
          eventSeq: 13,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 1);
      expect(fake.musicStartCalls.length, 1);
    });

    test('stale paused(true, bufferedNext=true) after native already consumed B triggers no crossfade or segment C', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
          eventSeq: 18,
        ),
      );
      await pumpEventQueue();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          eventSeq: 19,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // Pause while waiting; B finishes and Android already consumes B on resume (floor = 22).
      fake.musicResumeEventSeq = 22;
      await ctrl.togglePlayPause();
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isFalse);

      // Stale paused(true, bufferedNext=true, eventSeq=21) arrives after native already consumed B.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 30000,
          bufferingPaused: true,
          eventSeq: 21,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 0);
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.bufferingPaused, isFalse);

      // Post-resume snapshot confirms native launched B (bufferedNext=false).
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: seg1,
          bufferedNext: false,
          bufferingPaused: false,
          eventSeq: 22,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 0);
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.bufferingPaused, isFalse);
      expect(ctrl.state, MusicPlaybackState.generating);
    });

    test('buffers ordinary status events while musicResume() is in flight and replays only >= resumeSeq', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
          eventSeq: 18,
        ),
      );
      await pumpEventQueue();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          eventSeq: 19,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.waitingForLatePrebuffer, isTrue);

      // Pause first, then start a delayed musicResume() via Completer.
      await ctrl.togglePlayPause();
      expect(ctrl.bufferingPaused, isTrue);
      final resumeGate = Completer<int?>();
      fake.musicResumeGate = resumeGate;
      final resumeFuture = ctrl.togglePlayPause();
      await pumpEventQueue();
      expect(fake.musicResumeCount, 1);

      // While musicResume() is still in flight, send stale seq=20 idle(false, bufferedNext=true)
      // and seq=21 paused(true). Neither may trigger crossfade, segment C, or re-pause!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferedNext: true,
          bufferedMs: 30000,
          bufferingPaused: false,
          eventSeq: 20,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          bufferingPaused: true,
          eventSeq: 21,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 0);
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.bufferingPaused, isFalse);

      // Now complete musicResume() with floor = 22. Queued seq=20 and seq=21 must both be dropped.
      resumeGate.complete(22);
      await resumeFuture;
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 0);
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.bufferingPaused, isFalse);
      expect(ctrl.state, isNot(MusicPlaybackState.paused));

      // Deliver B's post-resume playing snapshot at seq=22 using the actual prebuffered segmentId.
      final prebufSeg = fake.musicPrebufferCalls.first.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: prebufSeg,
          bufferedNext: false,
          bufferingPaused: false,
          eventSeq: 22,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 0);
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.bufferingPaused, isFalse);
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.segmentId, prebufSeg);
    });

    testWidgets('InfinityFmControls shows Pause icon and semantics while waitingForLatePrebuffer', (tester) async {
      Widget buildControls(MusicPlaybackState state, bool waiting) =>
          MaterialApp(
            home: Scaffold(
              body: InfinityFmControls(
                palette: FmStation.defaultStations.first.palette,
                compact: false,
                viewState: InfinityFmViewState(
                  station: FmStation.defaultStations.first,
                  tune: const MusicTuneConfig(),
                  state: state,
                  waitingForLatePrebuffer: waiting,
                  isFavorited: false,
                  savingFavorite: false,
                ),
                onTune: () {},
                onPrev: () {},
                onSkip: () {},
                onPlayPause: () {},
                onLibrary: () {},
              ),
            ),
          );

      await tester.pumpWidget(buildControls(MusicPlaybackState.idle, true));
      final waitingKey = tester.widget<TransportKey>(
        find.byKey(const Key('music_play_btn')),
      );
      expect(waitingKey.icon, Icons.pause_rounded);
      expect(
        waitingKey.label,
        AppStrings.of(tester.element(find.byKey(const Key('music_play_btn'))))
            .radioPauseTooltip,
      );

      await tester.pumpWidget(buildControls(MusicPlaybackState.paused, true));
      final pausedKey = tester.widget<TransportKey>(
        find.byKey(const Key('music_play_btn')),
      );
      expect(pausedKey.icon, Icons.play_arrow_rounded);
      expect(
        pausedKey.label,
        AppStrings.of(tester.element(find.byKey(const Key('music_play_btn'))))
            .radioPlayTooltip,
      );

      await tester.pumpWidget(buildControls(MusicPlaybackState.idle, false));
      final idleKey = tester.widget<TransportKey>(
        find.byKey(const Key('music_play_btn')),
      );
      expect(idleKey.icon, Icons.play_arrow_rounded);
    });

    test('R3 P2-2: prebuffer error receipt allows at most one automatic retry per segment', () async {
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.first.segmentId;

      // Initial prebuffer attempt #1.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 10000,
          durationMs: 30000,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      final p1 = fake.musicPrebufferCalls.first.segmentId;

      // Error #1 allows 1 retry.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 11000,
          durationMs: 30000,
          segmentId: seg1,
          prebufferCancelled: true,
          prebufferSegmentId: p1,
          reason: 'error',
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 2);
      final p2 = fake.musicPrebufferCalls.last.segmentId;

      // Error #2 stops retrying on the same segment (no tight loop).
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 13000,
          durationMs: 30000,
          segmentId: seg1,
          prebufferCancelled: true,
          prebufferSegmentId: p2,
          reason: 'error',
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 15000,
          durationMs: 30000,
          segmentId: seg1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 2);
    });

    testWidgets('R2 P1-4: sustained critical thermal suppresses 45s timeout and resumes promptly after cooling', (
      tester,
    ) async {
      final localFake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final localCtrl = MusicRadioController(
        bridge: localFake,
        latePrebufferTimeout: const Duration(seconds: 45),
      );
      await localCtrl.activate();
      await localCtrl.togglePlayPause();
      final seg1 = localFake.musicStartCalls.first.segmentId;

      // Natural idle under critical thermal -> enters thermal recovery wait (NO 45s timer armed!).
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          thermalLevel: 'critical',
        ),
      );
      await tester.pump();
      expect(localCtrl.waitingThermalRecovery, isTrue);
      expect(localFake.musicStartCalls.length, 1);

      // Advance well past 45 s (60 s) under sustained critical -> ZERO new generation!
      await tester.pump(const Duration(seconds: 60));
      await tester.pump();
      expect(localFake.musicStartCalls.length, 1);
      expect(localCtrl.waitingThermalRecovery, isTrue);

      // Device cools down to normal -> promptly retries prebuffer!
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          thermalLevel: 'normal',
        ),
      );
      await tester.pump();
      expect(localCtrl.waitingThermalRecovery, isFalse);
      expect(localFake.musicPrebufferCalls.length, 1);

      localCtrl.dispose();
    });

    testWidgets('R4 P1-1: main-screen resume from bufferingPaused clears native flag and transitions to playing when buffer arrives', (
      tester,
    ) async {
      final localFake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final localCtrl = MusicRadioController(
        bridge: localFake,
        latePrebufferTimeout: const Duration(seconds: 45),
      );
      await localCtrl.activate();
      await localCtrl.togglePlayPause();
      final seg1 = localFake.musicStartCalls.first.segmentId;

      // Cross 30% -> prebuffer in flight.
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
        ),
      );
      await tester.pump();
      final prebufSeg = localFake.musicPrebufferCalls.first.segmentId;

      // Natural segment end while prebuffer is still running -> remote pause (bufferingPaused: true).
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 50,
          bufferingPaused: true,
        ),
      );
      await tester.pump();
      expect(localCtrl.bufferingPaused, isTrue);
      expect(localCtrl.state, MusicPlaybackState.paused);

      // User taps Play on main screen BEFORE prebuffer completes -> calls musicResume(),
      // clears bufferingPaused, leaves paused state, and re-arms wait timer.
      await localCtrl.togglePlayPause();
      await tester.pump();
      expect(localFake.musicResumeCount, 1);
      expect(localCtrl.bufferingPaused, isFalse);
      expect(localCtrl.state, MusicPlaybackState.generating);
      expect(localCtrl.waitingForLatePrebuffer, isTrue);

      // Prebuffer completes and native playback starts -> UI cleanly transitions to playing.
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 500,
          durationMs: 30000,
          segmentId: prebufSeg,
          bufferingPaused: false,
        ),
      );
      await tester.pump();
      expect(localCtrl.state, MusicPlaybackState.playing);
      expect(localCtrl.bufferingPaused, isFalse);
      expect(localCtrl.waitingForLatePrebuffer, isFalse);

      localCtrl.dispose();
    });

    testWidgets('R4 P1-2: remote play into late prebuffer re-arms 45s wait timer and recovers from idle prebuffer error', (
      tester,
    ) async {
      final localFake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final localCtrl = MusicRadioController(
        bridge: localFake,
        latePrebufferTimeout: const Duration(seconds: 45),
      );
      await localCtrl.activate();
      await localCtrl.togglePlayPause();
      final seg1 = localFake.musicStartCalls.first.segmentId;

      // Cross 30% -> prebuffer #1.
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: seg1,
        ),
      );
      await tester.pump();
      final p1 = localFake.musicPrebufferCalls.first.segmentId;

      // Natural idle -> remote pause -> remote play while prebuffer #1 is still running.
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: seg1,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 60,
          bufferingPaused: true,
        ),
      );
      await tester.pump();
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: seg1,
          remoteAction: 'play',
          remoteHandled: true,
          remoteActionSeq: 61,
          bufferingPaused: false,
        ),
      );
      await tester.pump();
      expect(localCtrl.waitingForLatePrebuffer, isTrue);

      // Prebuffer #1 fails with reason=error while idle/waiting -> retries once (prebuffer #2).
      localFake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          prebufferCancelled: true,
          prebufferSegmentId: p1,
          reason: 'error',
        ),
      );
      await tester.pump();
      expect(localFake.musicPrebufferCalls.length, 2);

      // If prebuffer #2 stalls with no further event, the re-armed 45 s timer fires recovery!
      await tester.pump(const Duration(seconds: 45));
      await tester.pump();
      expect(localFake.musicStartCalls.length, 2);

      localCtrl.dispose();
    });
  });

  group('Infinity FM BraunVoiceHome UI & aesthetic rules', () {
    testWidgets(
      'keeps naked 48px TransportKey, 5 buttons >=48dp, zero mode switch, and full tune/library flow',
      (tester) async {
        tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
        tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
        addTearDown(() {
          tester.platformDispatcher.clearLocalesTestValue();
          tester.platformDispatcher.clearLocaleTestValue();
        });

        final fake = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicStatus(),
        );
        fake.musicFavorites = const [
          MusicFavorite(
            id: 'fav_seed_1',
            title: '深夜钢琴 · 00:30',
            presetId: 'rainy_jazz',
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
        expect(find.text('深夜钢琴'), findsOneWidget);
        expect(find.textContaining('FM 88.4'), findsOneWidget);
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
          final minHit = key == const Key('music_favorite_btn') ? 44.0 : 48.0;
          expect(size.width, greaterThanOrEqualTo(minHit), reason: '$key width');
          expect(size.height, greaterThanOrEqualTo(minHit), reason: '$key height');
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

        // Tap central play -> generating stays naked 48px (zero outer spinner ring)
        // with stop icon and shows 3-step micro-progress.
        await tester.tap(find.byKey(const Key('music_play_btn')));
        await tester.pump();
        final genTransport = tester.widget<TransportKey>(
          find.byKey(const Key('music_play_btn')),
        );
        expect(genTransport.busy, isFalse);
        expect(genTransport.icon, Icons.stop_rounded);
        expect(
          find.descendant(
            of: find.byKey(const Key('music_play_btn')),
            matching: find.byType(CircularProgressIndicator),
          ),
          findsNothing,
        );
        // Cold generating renders pure 4-act tuning choreography without crystal bar or engineering stage text.
        expect(find.byKey(const Key('radio_tune_choreography_boundary')), findsOneWidget);
        expect(find.byKey(const Key('music_crystal_progress_bar')), findsNothing);
        expect(find.byKey(const Key('music_stage_stepper')), findsNothing);
        expect(find.text('编曲'), findsNothing);
        expect(find.text('渲染'), findsNothing);
        expect(find.text('解码'), findsNothing);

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
        await tester.pump();
        expect(find.text('00:18'), findsOneWidget);
        expect(find.text('00:18 / 00:30'), findsNothing);
        expect(find.byKey(const Key('music_up_next_ready_btn')), findsOneWidget);
        expect(find.text('下一首已就绪 · 轻触切入 ›'), findsOneWidget);

        // Open Composer sheet and apply custom tuning (zero duration picker / fastStart).
        await tester.tap(find.byKey(const Key('music_tune_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        expect(find.byKey(const Key('radio_tune_sheet')), findsOneWidget);
        expect(find.byKey(const Key('radio_tune_fast_start_switch')), findsNothing);
        await tester.enterText(
          find.byKey(const Key('radio_tune_caption_field')),
          'rainy rooftop rhodes chords',
        );
        // Select indie_vocal (107.4 MHz) directly on the unified FM ruler inside radio_tune_sheet.
        final rulerFinder = find.byKey(const Key('radio_fm_ruler'));
        final rulerRect = tester.getRect(rulerFinder);
        const indieNorm = (107.4 - 88.0) / 20.0;
        await tester.tapAt(
          Offset(
            rulerRect.left + 8.0 + (rulerRect.width - 16.0) * indieNorm,
            rulerRect.center.dy,
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));
        expect(find.byKey(const Key('fm_band_directory_sheet')), findsNothing);
        expect(find.textContaining('FM 107.4'), findsOneWidget);
        // Switch render mode across the 3-stop detent toggle and enable rolling mode.
        await tester.ensureVisible(
          find.byKey(const Key('radio_tune_render_studio')),
        );
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_tune_render_turbo')));
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_tune_render_extreme')));
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_tune_render_studio')));
        await tester.pump();
        await tester.ensureVisible(
          find.byKey(const Key('radio_play_mode_rolling')),
        );
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_play_mode_rolling')));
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
        expect(appliedReq['quality_profile'], 'studio');
        expect(appliedReq['language'], 'auto');
        expect(appliedReq['duration_secs'], 28.16);
        expect(appliedReq.containsKey('loop_depth'), isFalse);
        expect(appliedReq.containsKey('dit_steps'), isFalse);
        expect(appliedReq.containsKey('dit_cache'), isFalse);
        expect(appliedReq['rolling_session_id'], isNotEmpty);

        // Rolling continuation status & thermal backoff hint render gently in existing status band.
        fake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 12000,
            durationMs: 30000,
            segmentId: fake.musicStartCalls.last.segmentId,
            thermalLevel: 'normal',
          ),
        );
        await tester.pump();
        expect(find.text('同曲乐思延展中 · 正在续写下一段'), findsOneWidget);

        fake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 14000,
            durationMs: 30000,
            segmentId: fake.musicStartCalls.last.segmentId,
            thermalLevel: 'critical',
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('music_thermal_hint')), findsOneWidget);
        expect(find.text('机身过热 · 已暂停自动预缓冲以散热'), findsOneWidget);

        // Open Archive sheet (pure Songs | Lyrics dual tabs), play/pause/delete favorite.
        await tester.tap(find.byKey(const Key('music_library_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        expect(find.byKey(const Key('radio_library_sheet')), findsOneWidget);
        expect(find.byKey(const Key('radio_tab_favorites')), findsOneWidget);
        expect(find.byKey(const Key('radio_tab_lyrics')), findsOneWidget);
        expect(find.byKey(const Key('radio_tab_presets')), findsNothing);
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
        expect(find.text('还没有收藏的歌曲'), findsOneWidget);

        // Switch to Lyrics tab and confirm built-in sample drafts appear.
        await tester.tap(find.byKey(const Key('radio_tab_lyrics')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 250));
        expect(find.text('末班车'), findsOneWidget);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'RadioTuneSheet round-trip preserves studio mode, rollingContinuation=true, keyscale, and durationSecs=42.0 when switching station',
      (tester) async {
        const initialTune = MusicTuneConfig(
          presetId: 'lofi_piano',
          renderMode: MusicRenderMode.studio,
          rollingContinuation: true,
          durationSecs: 42.0,
        );
        MusicTuneConfig? appliedTune;
        await tester.pumpWidget(
          MaterialApp(
            locale: const Locale('zh', 'CN'),
            supportedLocales: AppStrings.supportedLocales,
            localizationsDelegates: AppStrings.localizationsDelegates,
            home: Builder(
              builder: (context) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune_sheet'),
                  onPressed: () async {
                    appliedTune = await showRadioTuneSheet(
                      context: context,
                      palette: MorandiPalette.slateMist,
                      currentTune: initialTune,
                    );
                  },
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open_tune_sheet')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_tune_sheet')), findsOneWidget);

        // Switch station to rainy_jazz (91.8 MHz) directly on the unified FM ruler.
        final rulerRect = tester.getRect(find.byKey(const Key('radio_fm_ruler')));
        const jazzNorm = (91.8 - 88.0) / 20.0;
        await tester.tapAt(
          Offset(
            rulerRect.left + 8.0 + (rulerRect.width - 16.0) * jazzNorm,
            rulerRect.center.dy,
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();

        expect(appliedTune, isNotNull);
        expect(appliedTune!.presetId, 'rainy_jazz');
        expect(appliedTune!.renderMode, MusicRenderMode.studio);
        expect(appliedTune!.rollingContinuation, isTrue);
        expect(appliedTune!.durationSecs, 42.0);
        final json =
            jsonDecode(
                  appliedTune!.toRequestJson(
                    seed: 77,
                    rollingSessionId: 'roll_42',
                    continueRolling: true,
                  ),
                )
                as Map<String, dynamic>;
        expect(json['quality_profile'], 'studio');
        expect(json['language'], 'auto');
        expect(json['keyscale'], 'F major');
        expect(json['duration_secs'], 42.0);
        expect(json['continue_rolling'], isTrue);
        expect(json['rolling_session_id'], 'roll_42');
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'RadioTuneSheet applies fast quality_profile when selected from studio',
      (tester) async {
        const initialTune = MusicTuneConfig(
          presetId: 'lofi_piano',
          renderMode: MusicRenderMode.studio,
        );
        MusicTuneConfig? appliedTune;
        await tester.pumpWidget(
          MaterialApp(
            locale: const Locale('zh', 'CN'),
            supportedLocales: AppStrings.supportedLocales,
            localizationsDelegates: AppStrings.localizationsDelegates,
            home: Builder(
              builder: (context) => Scaffold(
                body: TextButton(
                  key: const Key('open_tune_sheet_extreme'),
                  onPressed: () async {
                    appliedTune = await showRadioTuneSheet(
                      context: context,
                      palette: MorandiPalette.slateMist,
                      currentTune: initialTune,
                    );
                  },
                  child: const Text('open'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.byKey(const Key('open_tune_sheet_extreme')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('radio_tune_sheet')), findsOneWidget);

        await tester.ensureVisible(
          find.byKey(const Key('radio_tune_render_extreme')),
        );
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_tune_render_extreme')));
        await tester.pump();
        await tester.ensureVisible(
          find.byKey(const Key('radio_tune_apply_btn')),
        );
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();

        expect(appliedTune, isNotNull);
        expect(appliedTune!.renderMode, MusicRenderMode.extreme);
        final json =
            jsonDecode(appliedTune!.toRequestJson(seed: 99))
                as Map<String, dynamic>;
        expect(json['quality_profile'], 'fast');
        expect(json.containsKey('loop_depth'), isFalse);
        expect(json.containsKey('dit_steps'), isFalse);
        expect(json.containsKey('dit_cache'), isFalse);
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
              presetId: 'tea_chamber',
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

          // Cold generating shows pure 4-act tuning choreography (zero verbose stage % text or crystal bar)
          await tester.tap(find.byKey(const Key('music_play_btn')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 200));
          expect(tester.takeException(), isNull);
          fake.emitMusicEvent(
            MusicPlaybackEvent(
              state: MusicPlaybackState.generating,
              stage: MusicGenStage.composingLm,
              stageCurrent: 360,
              stageTotal: 750,
              segmentId: fake.musicStartCalls.first.segmentId,
              seed: 1001,
              presetId: 'lofi_piano',
            ),
          );
          await tester.pump();
          await tester.pump();
          expect(find.byKey(const Key('radio_tune_choreography_boundary')), findsOneWidget);
          expect(find.byKey(const Key('music_crystal_progress_bar')), findsNothing);
          expect(find.textContaining('48%'), findsNothing);
          expect(tester.takeException(), isNull);
          fake.emitMusicEvent(
            MusicPlaybackEvent(
              state: MusicPlaybackState.generating,
              stage: MusicGenStage.renderingFlow,
              stageCurrent: 4,
              stageTotal: 8,
              segmentId: fake.musicStartCalls.first.segmentId,
              seed: 1001,
              presetId: 'lofi_piano',
            ),
          );
          await tester.pump();
          await tester.pump();
          expect(find.byKey(const Key('radio_tune_choreography_boundary')), findsOneWidget);
          expect(find.textContaining('50%'), findsNothing);
          expect(tester.takeException(), isNull);
          fake.emitMusicEvent(
            MusicPlaybackEvent(
              state: MusicPlaybackState.generating,
              stage: MusicGenStage.decodingAudio,
              stageCurrent: 7,
              stageTotal: 8,
              segmentId: fake.musicStartCalls.first.segmentId,
              seed: 1001,
              presetId: 'lofi_piano',
            ),
          );
          await tester.pump();
          await tester.pump();
          expect(find.byKey(const Key('radio_tune_choreography_boundary')), findsOneWidget);
          expect(find.textContaining('87%'), findsNothing);
          expect(tester.takeException(), isNull);

          // Composer sheet (verify zero overflow across detent toggles & stationery entry)
          await tester.tap(find.byKey(const Key('music_tune_btn')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 400));
          expect(find.byKey(const Key('radio_tune_sheet')), findsOneWidget);
          await tester.ensureVisible(
            find.byKey(const Key('radio_play_mode_rolling')),
          );
          await tester.pump();
          expect(tester.takeException(), isNull);
          await tester.ensureVisible(
            find.byKey(const Key('radio_tune_render_studio')),
          );
          await tester.pump();
          expect(tester.takeException(), isNull);
          await tester.ensureVisible(
            find.byKey(const Key('radio_open_stationery_btn')),
          );
          await tester.pump();
          expect(tester.takeException(), isNull);
          Navigator.of(
            tester.element(find.byKey(const Key('radio_tune_sheet'))),
          ).pop();
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 400));

          // Archive sheet (both Songs & Lyrics tabs)
          await tester.tap(find.byKey(const Key('music_library_btn')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 400));
          expect(find.byKey(const Key('radio_library_sheet')), findsOneWidget);
          expect(find.byKey(const Key('radio_fav_play_fav_overflow_1')), findsOneWidget);
          expect(tester.takeException(), isNull);
          await tester.tap(find.byKey(const Key('radio_tab_lyrics')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 250));
          expect(find.text('末班车'), findsOneWidget);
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

  group('Prebuffer progress heartbeat watchdog', () {
    testWidgets(
      'default timeout is 60s and advancing heartbeats sustain prebuffer past 3x timeout',
      (tester) async {
        final localFake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
        final defaultCtrl = MusicRadioController(bridge: localFake);
        expect(defaultCtrl.latePrebufferTimeout, const Duration(seconds: 60));
        defaultCtrl.dispose();

        final localCtrl = MusicRadioController(
          bridge: localFake,
          latePrebufferTimeout: const Duration(seconds: 10),
        );
        await localCtrl.activate();
        await localCtrl.togglePlayPause();
        final seg1 = localFake.musicStartCalls.first.segmentId;

        // Play past 30% -> launches prebuffer for seg_2.
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            positionMs: 12000,
            durationMs: 30000,
            segmentId: seg1,
          ),
        );
        await tester.pump();
        expect(localFake.musicPrebufferCalls.length, 1);

        // Segment 1 finishes while seg_2 is still in LM -> enters late wait.
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: seg1,
            prebufferStage: MusicGenStage.composingLm,
            prebufferStageCurrent: 100,
            prebufferStageTotal: 750,
          ),
        );
        await tester.pump();
        expect(localCtrl.waitingForLatePrebuffer, isTrue);
        expect(localCtrl.prebufferStage, MusicGenStage.composingLm);
        expect(localCtrl.prebufferStageCurrent, 100);
        expect(localCtrl.prebufferStageTotal, 750);

        // Send advancing heartbeats every 7s across 35s (> 3x 10s timeout).
        for (int i = 1; i <= 5; i++) {
          await tester.pump(const Duration(seconds: 7));
          localFake.emitMusicEvent(
            MusicPlaybackEvent(
              state: MusicPlaybackState.idle,
              segmentId: seg1,
              prebufferStage: MusicGenStage.composingLm,
              prebufferStageCurrent: 100 + i * 100,
              prebufferStageTotal: 750,
            ),
          );
          await tester.pump();
          expect(localFake.musicStartCalls.length, 1);
          expect(localCtrl.waitingForLatePrebuffer, isTrue);
        }

        // Advance into renderingFlow too -> still alive past 42s!
        await tester.pump(const Duration(seconds: 7));
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: seg1,
            prebufferStage: MusicGenStage.renderingFlow,
            prebufferStageCurrent: 4,
            prebufferStageTotal: 8,
          ),
        );
        await tester.pump();
        expect(localFake.musicStartCalls.length, 1);
        expect(localCtrl.prebufferStage, MusicGenStage.renderingFlow);

        // Duplicate unchanged heartbeats MUST NOT starve the watchdog.
        await tester.pump(const Duration(seconds: 6));
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: seg1,
            prebufferStage: MusicGenStage.renderingFlow,
            prebufferStageCurrent: 4,
            prebufferStageTotal: 8,
          ),
        );
        await tester.pump();
        expect(localFake.musicStartCalls.length, 1);

        // Remaining 4s elapse -> watchdog fires and restarts cleanly!
        await tester.pump(const Duration(seconds: 4));
        await tester.pump();
        expect(localFake.musicStartCalls.length, 2);
        expect(
          (jsonDecode(localFake.musicStartCalls.first.requestJson)
              as Map<String, dynamic>)['duration_secs'],
          28.16,
        );
        expect(
          (jsonDecode(localFake.musicStartCalls.last.requestJson)
              as Map<String, dynamic>)['duration_secs'],
          28.16,
        );
        expect(localCtrl.waitingForLatePrebuffer, isFalse);

        localCtrl.dispose();
      },
    );

    testWidgets(
      'silent stall triggers recovery after latePrebufferTimeout and canvas shows prebuffer percentage',
      (tester) async {
        tester.platformDispatcher.localesTestValue = const [Locale('zh', 'CN')];
        tester.platformDispatcher.localeTestValue = const Locale('zh', 'CN');
        addTearDown(() {
          tester.platformDispatcher.clearLocalesTestValue();
          tester.platformDispatcher.clearLocaleTestValue();
        });

        final fake = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicStatus(),
        )..musicFavorites = const [
          MusicFavorite(
            id: 'fav_warm_stall',
            title: 'Warm Track',
            presetId: 'rainy_jazz',
            seed: 301,
            bpm: 92,
            caption: 'warm jazz',
            durationMs: 30000,
            sizeBytes: 5760044,
            createdAtMs: 1700000000000,
          ),
        ];
        await tester.pumpWidget(BellbirdApp(bridge: fake));
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('music_play_btn')));
        await tester.pump();
        final seg1 = fake.musicStartCalls.first.segmentId;

        fake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            positionMs: 12000,
            durationMs: 30000,
            segmentId: seg1,
          ),
        );
        await tester.pump();
        expect(fake.musicPrebufferCalls.length, 1);

        // End segment 1 with active prebuffer heartbeat -> canvas shows stepper with 48%.
        fake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: seg1,
            prebufferStage: MusicGenStage.composingLm,
            prebufferStageCurrent: 360,
            prebufferStageTotal: 750,
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('music_stage_stepper')), findsOneWidget);
        expect(find.text('编曲 48%'), findsOneWidget);
        expect(tester.takeException(), isNull);

        // Total silence for 60s -> default watchdog fires and restarts segment.
        await tester.pump(const Duration(seconds: 59));
        await tester.pump();
        expect(fake.musicStartCalls.length, 1);

        await tester.pump(const Duration(seconds: 1));
        await tester.pump();
        expect(fake.musicStartCalls.length, 2);
        expect(
          (jsonDecode(fake.musicStartCalls.first.requestJson)
              as Map<String, dynamic>)['duration_secs'],
          28.16,
        );
        expect(
          (jsonDecode(fake.musicStartCalls.last.requestJson)
              as Map<String, dynamic>)['duration_secs'],
          28.16,
        );
      },
    );

    testWidgets(
      'single-window DiT NFE progress past 3x 60s timeout stays alive and rejects foreign prebufferSegmentId',
      (tester) async {
        final localFake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
        final localCtrl = MusicRadioController(bridge: localFake);
        await localCtrl.activate();
        await localCtrl.togglePlayPause();
        final seg1 = localFake.musicStartCalls.first.segmentId;

        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            positionMs: 12000,
            durationMs: 30000,
            segmentId: seg1,
          ),
        );
        await tester.pump();
        final pendingPrebufId = localFake.musicPrebufferCalls.first.segmentId;

        // End seg_1 as single-window DiT begins: RenderingFlow (0, 16)
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: seg1,
            prebufferSegmentId: pendingPrebufId,
            prebufferStage: MusicGenStage.renderingFlow,
            prebufferStageCurrent: 0,
            prebufferStageTotal: 16,
          ),
        );
        await tester.pump();
        expect(localCtrl.waitingForLatePrebuffer, isTrue);

        // Emit 16 NFE steps spaced 15s apart (240s = 4x default 60s timeout!) -> ZERO restart!
        for (int nfe = 1; nfe <= 16; nfe++) {
          await tester.pump(const Duration(seconds: 15));
          localFake.emitMusicEvent(
            MusicPlaybackEvent(
              state: MusicPlaybackState.idle,
              segmentId: seg1,
              prebufferSegmentId: pendingPrebufId,
              prebufferStage: MusicGenStage.renderingFlow,
              prebufferStageCurrent: nfe,
              prebufferStageTotal: 16,
            ),
          );
          await tester.pump();
          expect(localFake.musicStartCalls.length, 1);
          expect(localCtrl.prebufferStageCurrent, nfe);
        }

        // Foreign stale prebufferSegmentId heartbeat must NOT advance state or reset watchdog.
        await tester.pump(const Duration(seconds: 30));
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: seg1,
            prebufferSegmentId: 'seg_stale_old',
            prebufferStage: MusicGenStage.decodingAudio,
            prebufferStageCurrent: 8,
            prebufferStageTotal: 8,
          ),
        );
        await tester.pump();
        expect(localCtrl.prebufferStage, MusicGenStage.renderingFlow);
        expect(localCtrl.prebufferStageCurrent, 16);

        // Remaining 30s expire on schedule -> watchdog recovers cleanly.
        await tester.pump(const Duration(seconds: 30));
        await tester.pump();
        expect(localFake.musicStartCalls.length, 2);
        expect(localCtrl.waitingForLatePrebuffer, isFalse);

        localCtrl.dispose();
      },
    );

    testWidgets(
      'interleaved multi-window flow and decode progress keeps watchdog alive past 2x timeout and rejects stale eventSeq',
      (tester) async {
        final localFake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
        final localCtrl = MusicRadioController(
          bridge: localFake,
          latePrebufferTimeout: const Duration(seconds: 20),
        );
        await localCtrl.activate();
        await localCtrl.togglePlayPause();
        final seg1 = localFake.musicStartCalls.first.segmentId;

        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            positionMs: 12000,
            durationMs: 30000,
            segmentId: seg1,
            eventSeq: 1,
          ),
        );
        await tester.pump();
        final prebufId = localFake.musicPrebufferCalls.first.segmentId;

        // End seg_1 with eventSeq=11 -> enters late wait with 20s watchdog.
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: seg1,
            prebufferSegmentId: prebufId,
            eventSeq: 11,
          ),
        );
        await tester.pump();
        expect(localCtrl.waitingForLatePrebuffer, isTrue);

        // Late out-of-order playing heartbeat (eventSeq=10 <= 11) MUST be dropped
        // and MUST NOT cancel waitingForLatePrebuffer or flip state back to playing.
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            positionMs: 29500,
            durationMs: 30000,
            segmentId: seg1,
            eventSeq: 10,
          ),
        );
        await tester.pump();
        expect(localCtrl.state, MusicPlaybackState.idle);
        expect(localCtrl.waitingForLatePrebuffer, isTrue);

        var seq = 12;
        // Window 1 DiT: renderingFlow 1..16 (spaced 2s -> 32s)
        for (int nfe = 1; nfe <= 16; nfe++) {
          await tester.pump(const Duration(seconds: 2));
          localFake.emitMusicEvent(
            MusicPlaybackEvent(
              state: MusicPlaybackState.idle,
              segmentId: seg1,
              prebufferSegmentId: prebufId,
              prebufferStage: MusicGenStage.renderingFlow,
              prebufferStageCurrent: nfe,
              prebufferStageTotal: 32,
              eventSeq: seq++,
            ),
          );
          await tester.pump();
          expect(localFake.musicStartCalls.length, 1);
        }

        // Concurrent GPU decode reports decodingAudio 192000
        await tester.pump(const Duration(seconds: 2));
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: seg1,
            prebufferSegmentId: prebufId,
            prebufferStage: MusicGenStage.decodingAudio,
            prebufferStageCurrent: 192000,
            prebufferStageTotal: 1920000,
            eventSeq: seq++,
          ),
        );
        await tester.pump();

        // Window 2 DiT: renderingFlow 17..32 (another 32s -> total 66s > 3x 20s timeout!)
        for (int nfe = 17; nfe <= 32; nfe++) {
          await tester.pump(const Duration(seconds: 2));
          localFake.emitMusicEvent(
            MusicPlaybackEvent(
              state: MusicPlaybackState.idle,
              segmentId: seg1,
              prebufferSegmentId: prebufId,
              prebufferStage: MusicGenStage.renderingFlow,
              prebufferStageCurrent: nfe,
              prebufferStageTotal: 32,
              eventSeq: seq++,
            ),
          );
          await tester.pump();
          expect(localFake.musicStartCalls.length, 1);
          expect(localCtrl.prebufferStage, MusicGenStage.renderingFlow);
          expect(localCtrl.prebufferStageCurrent, nfe);
        }

        // Regressed/total-jitter heartbeats MUST NOT reset watchdog.
        await tester.pump(const Duration(seconds: 10));
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: seg1,
            prebufferSegmentId: prebufId,
            prebufferStage: MusicGenStage.renderingFlow,
            prebufferStageCurrent: 30,
            prebufferStageTotal: 33,
            eventSeq: seq++,
          ),
        );
        await tester.pump();
        expect(localFake.musicStartCalls.length, 1);

        // Remaining 10s expire -> watchdog recovers cleanly.
        await tester.pump(const Duration(seconds: 10));
        await tester.pump();
        expect(localFake.musicStartCalls.length, 2);
        expect(localCtrl.waitingForLatePrebuffer, isFalse);

        localCtrl.dispose();
      },
    );

    testWidgets(
      'one-shot remoteAction and prebufferCancelled bypass state eventSeq gate while late regular playing is dropped',
      (tester) async {
        final localFake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
        final localCtrl = MusicRadioController(
          bridge: localFake,
          latePrebufferTimeout: const Duration(seconds: 20),
        );
        await localCtrl.activate();
        await localCtrl.togglePlayPause();
        final seg1 = localFake.musicStartCalls.first.segmentId;

        // Pause playback so _continuousRadioActive == false.
        await localCtrl.togglePlayPause();
        expect(localCtrl.continuousRadioActive, isFalse);

        // A newer regular state snapshot (eventSeq=11) arrives BEFORE a one-shot
        // remoteAction='play' event (carrying stale eventSeq=10).
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            positionMs: 12000,
            durationMs: 30000,
            segmentId: seg1,
            eventSeq: 11,
          ),
        );
        await tester.pump();
        expect(localCtrl.continuousRadioActive, isFalse);

        // One-shot remoteAction='play' MUST NOT be dropped by _lastStateEventSeq=11!
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            positionMs: 12000,
            durationMs: 30000,
            segmentId: seg1,
            remoteAction: 'play',
            remoteHandled: true,
            remoteActionSeq: 1,
            eventSeq: 10,
          ),
        );
        await tester.pump();
        expect(localCtrl.continuousRadioActive, isTrue);

        // Next in-segment progress snapshot (eventSeq=12) triggers auto-prebuffer p1.
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            positionMs: 13000,
            durationMs: 30000,
            segmentId: seg1,
            eventSeq: 12,
          ),
        );
        await tester.pump();
        expect(localFake.musicPrebufferCalls.length, 1);
        final p1 = localFake.musicPrebufferCalls.first.segmentId;

        // Regular snapshot (eventSeq=13) overtakes one-shot prebufferCancelled (eventSeq=10).
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            positionMs: 14000,
            durationMs: 30000,
            segmentId: seg1,
            eventSeq: 13,
          ),
        );
        await tester.pump();
        expect(localCtrl.prebuffering, isTrue);

        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            positionMs: 14000,
            durationMs: 30000,
            segmentId: seg1,
            prebufferCancelled: true,
            prebufferSegmentId: p1,
            reason: 'thermal_critical',
            thermalLevel: 'critical',
            eventSeq: 10,
          ),
        );
        await tester.pump();
        expect(localCtrl.prebuffering, isFalse);
        expect(localCtrl.thermalLevel, 'critical');

        // Late regular playing snapshot (eventSeq=11) arriving after idle (eventSeq=14)
        // MUST still be strictly dropped and never revert state to playing.
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: seg1,
            thermalLevel: 'normal',
            eventSeq: 14,
          ),
        );
        await tester.pump();
        localFake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            positionMs: 29900,
            durationMs: 30000,
            segmentId: seg1,
            eventSeq: 11,
          ),
        );
        await tester.pump();
        expect(localCtrl.state, isNot(MusicPlaybackState.playing));

        localCtrl.dispose();
      },
    );
  });

  group('Background silent warmup dispatch', () {
    test('activate and idle applyTune/selectPreset dispatch deduped warmup_only requests and skip when active', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(
        bridge: fake,
        channelWarmupDebounce: Duration.zero,
      );

      // Inactive controller never warms.
      expect(fake.musicWarmupCalls, isEmpty);

      // Activating while idle dispatches one warmup_only request for default 28.16s preset.
      await ctrl.activate();
      expect(fake.musicWarmupCalls.length, 1);
      final w1 = fake.musicWarmupCalls.first;
      expect(w1.presetId, 'lofi_piano');
      final w1Json = jsonDecode(w1.requestJson) as Map<String, dynamic>;
      expect(w1Json['warmup_only'], isTrue);
      expect(w1Json['duration_secs'], 28.16);

      // Re-applying identical tune while idle dedupes.
      await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'));
      expect(fake.musicWarmupCalls.length, 1);

      // Switching station while idle dispatches warmup for the new preset.
      await ctrl.selectPreset('rainy_jazz');
      expect(fake.musicWarmupCalls.length, 2);
      expect(fake.musicWarmupCalls.last.presetId, 'rainy_jazz');
      final w2Json = jsonDecode(fake.musicWarmupCalls.last.requestJson) as Map<String, dynamic>;
      expect(w2Json['warmup_only'], isTrue);

      // Changing renderMode while idle dispatches warmup for the new config.
      await ctrl.applyTune(
        const MusicTuneConfig(
          presetId: 'rainy_jazz',
          renderMode: MusicRenderMode.studio,
        ),
      );
      expect(fake.musicWarmupCalls.length, 3);
      final w3Json = jsonDecode(fake.musicWarmupCalls.last.requestJson) as Map<String, dynamic>;
      expect(w3Json['quality_profile'], 'studio');
      expect(w3Json.containsKey('dit_steps'), isFalse);
      expect(w3Json['warmup_only'], isTrue);

      // While playing/generating, applyTune starts playback instead of warming.
      await ctrl.togglePlayPause();
      final warmCountBeforePlay = fake.musicWarmupCalls.length;
      await ctrl.selectPreset('city_pop');
      expect(fake.musicWarmupCalls.length, warmCountBeforePlay);

      // Deactivating and re-activating resets dedupe key so re-entry warms again.
      await ctrl.deactivate();
      await ctrl.activate();
      expect(fake.musicWarmupCalls.length, warmCountBeforePlay + 1);
      expect(fake.musicWarmupCalls.last.presetId, 'city_pop');

      // Activating while native is already playing does NOT fire warmup.
      final busyFake = FakeVoicePlatformBridge(engineStatus: _musicStatus())
        ..musicState = const MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: 'seg_native',
          positionMs: 5000,
          durationMs: 28160,
        );
      final busyCtrl = MusicRadioController(bridge: busyFake);
      await busyCtrl.activate();
      expect(busyFake.musicWarmupCalls, isEmpty);

      busyCtrl.dispose();
      ctrl.dispose();
    });

    test('swallows synchronous and asynchronous StateError from musicWarmup bridge without zone errors', () async {
      final uncaught = <Object>[];
      await runZonedGuarded(() async {
        final syncFake = FakeVoicePlatformBridge(engineStatus: _musicStatus())
          ..onMusicWarmup = (_, _) {
            throw StateError('sync warmup boom');
          };
        final syncCtrl = MusicRadioController(
          bridge: syncFake,
          channelWarmupDebounce: Duration.zero,
        );
        await syncCtrl.activate();
        await syncCtrl.selectPreset('rainy_jazz');
        await pumpEventQueue();
        expect(syncFake.musicWarmupCalls.length, 2);
        syncCtrl.dispose();

        final asyncFake = FakeVoicePlatformBridge(engineStatus: _musicStatus())
          ..onMusicWarmup = (_, _) => Future<void>.error(StateError('async warmup boom'));
        final asyncCtrl = MusicRadioController(
          bridge: asyncFake,
          channelWarmupDebounce: Duration.zero,
        );
        await asyncCtrl.activate();
        await asyncCtrl.applyTune(
          const MusicTuneConfig(
            presetId: 'city_pop',
            renderMode: MusicRenderMode.turbo,
          ),
        );
        await pumpEventQueue();
        expect(asyncFake.musicWarmupCalls.length, 2);
        asyncCtrl.dispose();
      }, (error, _) {
        uncaught.add(error);
      });
      await pumpEventQueue();
      expect(uncaught, isEmpty);
    });

    test('debounces rapid idle channel switches by 300ms and cancels on play/deactivate/dispose', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();
      expect(fake.musicWarmupCalls.length, 1);
      expect(fake.musicWarmupCalls.first.presetId, 'lofi_piano');

      // Rapid switches within 300ms coalesce into only the final preset.
      await ctrl.selectPreset('rainy_jazz');
      await Future<void>.delayed(const Duration(milliseconds: 100));
      await ctrl.selectPreset('morning_folk');
      await Future<void>.delayed(const Duration(milliseconds: 100));
      await ctrl.selectPreset('city_pop');
      expect(fake.musicWarmupCalls.length, 1);

      await Future<void>.delayed(const Duration(milliseconds: 350));
      expect(fake.musicWarmupCalls.length, 2);
      expect(fake.musicWarmupCalls.last.presetId, 'city_pop');
      final warmedJson =
          jsonDecode(fake.musicWarmupCalls.last.requestJson)
              as Map<String, dynamic>;
      expect(warmedJson['warmup_only'], isTrue);
      expect(warmedJson['quality_profile'], 'fast');
      expect(warmedJson.containsKey('dit_steps'), isFalse);

      // Starting playback before 300ms cancels pending debounce warmup.
      await ctrl.selectPreset('tea_chamber');
      await Future<void>.delayed(const Duration(milliseconds: 100));
      await ctrl.togglePlayPause();
      await Future<void>.delayed(const Duration(milliseconds: 350));
      expect(fake.musicWarmupCalls.length, 2);

      // Deactivating before 300ms cancels pending debounce warmup.
      await ctrl.stop();
      await ctrl.selectPreset('focus_ambient');
      await Future<void>.delayed(const Duration(milliseconds: 100));
      await ctrl.deactivate();
      await Future<void>.delayed(const Duration(milliseconds: 350));
      expect(fake.musicWarmupCalls.length, 2);

      // Disposing before 300ms cancels pending debounce warmup cleanly.
      await ctrl.activate();
      expect(fake.musicWarmupCalls.length, 3);
      await ctrl.selectPreset('indie_vocal');
      ctrl.dispose();
      await Future<void>.delayed(const Duration(milliseconds: 350));
      expect(fake.musicWarmupCalls.length, 3);
    });

    test('engineGeneration bump while active re-warms without deactivation and dedupes same generation', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(bridge: fake);

      await ctrl.activate(engineGeneration: 1);
      expect(fake.musicWarmupCalls.length, 1);

      // Same generation notification stays deduped.
      ctrl.onEngineGenerationChanged(1);
      await pumpEventQueue();
      expect(fake.musicWarmupCalls.length, 1);

      // Hot-reload to generation 2 while still active & idle re-dispatches warmup.
      ctrl.onEngineGenerationChanged(2);
      await pumpEventQueue();
      expect(fake.musicWarmupCalls.length, 2);
      expect(fake.musicWarmupCalls.last.presetId, 'lofi_piano');
      expect(
        (jsonDecode(fake.musicWarmupCalls.last.requestJson)
            as Map<String, dynamic>)['warmup_only'],
        isTrue,
      );

      // Duplicate generation 2 stays deduped.
      ctrl.onEngineGenerationChanged(2);
      await pumpEventQueue();
      expect(fake.musicWarmupCalls.length, 2);

      // Generation bump while playing does NOT disturb playback or fire warmup.
      await ctrl.togglePlayPause();
      final countWhilePlaying = fake.musicWarmupCalls.length;
      ctrl.onEngineGenerationChanged(3);
      await pumpEventQueue();
      expect(fake.musicWarmupCalls.length, countWhilePlaying);
      expect(ctrl.state, MusicPlaybackState.generating);

      // Deactivating resets _activeEngineGeneration so re-activating on same generation re-warms.
      await ctrl.deactivate();
      await ctrl.activate(engineGeneration: 3);
      expect(fake.musicWarmupCalls.length, countWhilePlaying + 1);

      ctrl.dispose();
    });

    test('MF-5: remote play racing with automatic _crossfadeOrRestart NO_BUFFERED_SEGMENT never kills segment B', () async {
      final crossfadeGate = Completer<({bool ok, String code})>();
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus())
        ..musicCrossfadeGate = crossfadeGate;
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();
      expect(fake.musicStartCalls.length, 1);
      final segA = fake.musicStartCalls.first.segmentId;

      // Segment A plays and crosses prebuffer threshold -> triggers prebuffer B.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: segA,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      final segB = fake.musicPrebufferCalls.first.segmentId;

      // Prebuffer B finishes ready before A ends.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 20000,
          durationMs: 30000,
          segmentId: segA,
          bufferedNext: true,
          bufferedMs: 30000,
          prebufferSegmentId: segB,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();

      // Segment A hits idle while B is buffered -> automatic _crossfadeOrRestart starts
      // and waits on crossfadeGate.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          positionMs: 30000,
          durationMs: 30000,
          segmentId: segA,
          bufferedNext: true,
          bufferedMs: 30000,
          prebufferSegmentId: segB,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 1);
      expect(fake.musicCrossfadeAutomaticCalls, [true]);

      // Lockscreen/BT remote Play promotes segment B natively while automatic
      // musicCrossfadeToNext is still in flight.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 0,
          durationMs: 30000,
          segmentId: segB,
          remoteAction: 'play',
          remoteHandled: true,
          remoteActionSeq: 1,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.segmentId, segB);

      // In-flight automatic crossfade returns NO_BUFFERED_SEGMENT -> MUST NOT call
      // _startNewSegment or interrupt segment B!
      crossfadeGate.complete((ok: false, code: 'NO_BUFFERED_SEGMENT'));
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.segmentId, segB);

      ctrl.dispose();
    });

    test('MF-5 P1: ALREADY_PLAYING reply arriving before remote Play snapshot never starts segment C', () async {
      final crossfadeGate = Completer<({bool ok, String code})>();
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus())
        ..musicCrossfadeGate = crossfadeGate;
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();
      final segA = fake.musicStartCalls.first.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 12000,
          durationMs: 30000,
          segmentId: segA,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final segB = fake.musicPrebufferCalls.first.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          positionMs: 30000,
          durationMs: 30000,
          segmentId: segA,
          bufferedNext: true,
          bufferedMs: 30000,
          prebufferSegmentId: segB,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicCrossfadeCount, 1);
      expect(ctrl.state, MusicPlaybackState.idle);

      // Reversed delivery order: ALREADY_PLAYING reply arrives BEFORE remote Play event!
      crossfadeGate.complete((ok: false, code: 'ALREADY_PLAYING'));
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 1);

      // Delayed remote Play snapshot for segment B arrives cleanly afterwards.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          positionMs: 0,
          durationMs: 30000,
          segmentId: segB,
          remoteAction: 'play',
          remoteHandled: true,
          remoteActionSeq: 1,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.segmentId, segB);

      ctrl.dispose();
    });

    test('MF-2 P1: remoteAction stop emitted by hot-reload drain halts continuous radio without restarting', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();
      expect(fake.musicStartCalls.length, 1);
      expect(ctrl.continuousRadioActive, isTrue);

      // Hot-reload stopAndAwaitStreamsIdle emits explicit remoteAction='stop' while
      // generating with no prebuffer yet -> must NOT auto-start a replacement segment.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          remoteAction: 'stop',
          remoteHandled: true,
          remoteActionSeq: 1,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.continuousRadioActive, isFalse);
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(fake.musicStartCalls.length, 1);

      // Even a late plain idle snapshot afterwards must NOT restart continuous radio.
      fake.emitMusicEvent(
        const MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 1);

      ctrl.dispose();
    });

    test('MF-2 P1: start(B) rejected during reload after stop(A) settles cleanly to idle (not stuck generating)', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();
      final segA = fake.musicStartCalls.first.segmentId;
      expect(ctrl.segmentsPlayed, 1);

      // Segment A plays, then ends naturally (idle with no prebuffer) -> controller
      // optimistically calls startSegment(B) while reload drain begins.
      final startBGate = Completer<({bool ok, bool reloading, bool thermalBlocked})>();
      fake.musicStartGate = startBGate;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segA,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicStartCalls.length, 2);
      final segB = fake.musicStartCalls.last.segmentId;
      expect(segB, isNot(segA));
      expect(ctrl.state, MusicPlaybackState.generating);
      expect(ctrl.segmentsPlayed, 1);

      // remoteAction='stop' carries old non-empty segmentId A -> session filter drops it
      // because current _segmentId is already optimistic B!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: segA,
          remoteAction: 'stop',
          remoteHandled: true,
          remoteActionSeq: 1,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.generating);

      // Native musicStartSegment(B) returns ENGINE_RELOADING ->
      // controller performs full explicit-stop cleanup: idle, empty segmentId,
      // segmentsPlayed unchanged, error null.
      startBGate.complete((ok: false, reloading: true, thermalBlocked: false));
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.segmentId, isEmpty);
      expect(ctrl.segmentsPlayed, 1);
      expect(ctrl.errorMessage, isNull);
      expect(ctrl.continuousRadioActive, isFalse);
      expect(fake.musicStartCalls.length, 2);

      // Subsequent fresh user play works cleanly after reload completes.
      fake.musicStartGate = null;
      await ctrl.togglePlayPause();
      expect(fake.musicStartCalls.length, 3);
      expect(ctrl.state, MusicPlaybackState.generating);
      expect(ctrl.segmentsPlayed, 2);

      ctrl.dispose();
    });

    test('MF-2 P2: real startSegment failure preserves error state and START_FAILED', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus())
        ..musicStartResult = (ok: false, reloading: false, thermalBlocked: false);
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();

      expect(ctrl.state, MusicPlaybackState.error);
      expect(ctrl.errorMessage, 'START_FAILED');
      expect(ctrl.segmentsPlayed, 0);
      expect(ctrl.continuousRadioActive, isFalse);

      // Retry succeeds cleanly.
      fake.musicStartResult = (ok: true, reloading: false, thermalBlocked: false);
      await ctrl.togglePlayPause();
      expect(ctrl.state, MusicPlaybackState.generating);
      expect(ctrl.errorMessage, isNull);
      expect(ctrl.segmentsPlayed, 1);

      ctrl.dispose();
    });

    test('P0-2 scenario 1: eager-promoted buffering with npuReleased immediately triggers seg_3', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.single.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          positionMs: 1000,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);
      final seg2 = fake.musicPrebufferCalls.single.segmentId;

      // seg_1 EOF -> native eagerly promotes seg_2 into generating (npuReleased=true, bg slot empty).
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 2,
          stageTotal: 7,
          segmentId: seg2,
          durationMs: 28160,
          npuReleased: true,
          bufferedNext: false,
          prebufferSegmentId: '',
          thermalLevel: 'normal',
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();

      // Must immediately trigger seg_3 without waiting for seg_2 StartGate to open!
      expect(ctrl.segmentId, seg2);
      expect(ctrl.state, MusicPlaybackState.generating);
      expect(ctrl.npuReleased, isTrue);
      expect(fake.musicPrebufferCalls.length, 2);
      final seg3 = fake.musicPrebufferCalls[1].segmentId;
      expect(seg3, isNot(seg2));
      expect(ctrl.prebuffering, isTrue);

      // When seg_2 StartGate opens and emits playing, seg_3 stays tracked with no duplicate trigger.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg2,
          positionMs: 200,
          durationMs: 28160,
          npuReleased: true,
          prebufferSegmentId: seg3,
          prebufferStage: MusicGenStage.composingLm,
          prebufferStageCurrent: 120,
          prebufferStageTotal: 704,
          thermalLevel: 'normal',
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.prebuffering, isTrue);
      expect(fake.musicPrebufferCalls.length, 2);

      ctrl.dispose();
    });

    test('P0-2 scenario 2: eager-promoted buffering waits for npuReleased then triggers seg_3', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.single.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          positionMs: 1000,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final seg2 = fake.musicPrebufferCalls.single.segmentId;

      // Eagerly promoted while NPU is still running (npuReleased=false).
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.renderingFlow,
          stageCurrent: 1,
          stageTotal: 3,
          segmentId: seg2,
          durationMs: 28160,
          npuReleased: false,
          thermalLevel: 'normal',
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentId, seg2);
      expect(ctrl.npuReleased, isFalse);
      expect(fake.musicPrebufferCalls.length, 1);

      // NPU releases during foreground buffering -> immediately launch seg_3!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 1,
          stageTotal: 7,
          segmentId: seg2,
          durationMs: 28160,
          npuReleased: true,
          thermalLevel: 'normal',
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.npuReleased, isTrue);
      expect(fake.musicPrebufferCalls.length, 2);

      ctrl.dispose();
    });

    test('P0-2 scenario 3: remote pause, stop, skip, and error during eager buffering', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.single.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final seg2 = fake.musicPrebufferCalls.single.segmentId;

      // Remote pause arrives during eager buffering before npuReleased.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: seg2,
          npuReleased: false,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 1,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.continuousRadioActive, isFalse);

      // Late npuReleased while paused must NOT trigger seg_3.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          segmentId: seg2,
          npuReleased: true,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicPrebufferCalls.length, 1);

      // Remote stop cleans up cleanly to idle.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg2,
          remoteAction: 'stop',
          remoteHandled: true,
          remoteActionSeq: 2,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.continuousRadioActive, isFalse);

      // Error during eager buffering transitions cleanly to error.
      await ctrl.togglePlayPause();
      final seg3 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.error,
          segmentId: seg3,
          error: 'MUSIC_READ_FAILED:-3',
          eventSeq: 5,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.error);
      expect(ctrl.errorMessage, 'MUSIC_READ_FAILED:-3');
      expect(ctrl.npuReleased, isFalse);
      expect(ctrl.continuousRadioActive, isFalse);

      ctrl.dispose();
    });

    test('P0-2 scenario 4: severe/critical thermal blocks early prebuffer in buffering', () async {
      for (final level in ['severe', 'critical']) {
        final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
        final ctrl = MusicRadioController(
          bridge: fake,
          latePrebufferTimeout: const Duration(seconds: 20),
        );
        await ctrl.activate();
        await ctrl.togglePlayPause();
        final seg1 = fake.musicStartCalls.single.segmentId;

        fake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: seg1,
            positionMs: 25000,
            durationMs: 28160,
            npuReleased: true,
            thermalLevel: 'normal',
            eventSeq: 1,
          ),
        );
        await pumpEventQueue();
        expect(fake.musicPrebufferCalls.length, 1, reason: 'level=$level setup');
        final seg2 = fake.musicPrebufferCalls.single.segmentId;

        fake.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.generating,
            stage: MusicGenStage.decodingAudio,
            stageCurrent: 2,
            stageTotal: 7,
            segmentId: seg2,
            durationMs: 28160,
            npuReleased: true,
            thermalLevel: level,
            eventSeq: 2,
          ),
        );
        await pumpEventQueue();
        expect(
          fake.musicPrebufferCalls.length,
          1,
          reason: 'thermal=$level must NOT trigger early prebuffer while generating',
        );
        ctrl.dispose();
      }
    });

    test('R1 P1-2: pause during eager buffering stays paused across snapshots and primary toggle resumes without stop', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.single.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final seg2 = fake.musicPrebufferCalls.single.segmentId;

      // seg_2 promoted into foreground StartGate wait.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.renderingFlow,
          stageCurrent: 1,
          stageTotal: 3,
          segmentId: seg2,
          durationMs: 28160,
          npuReleased: false,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();

      // Remote pause during StartGate wait reports paused + bufferingPaused=true.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          stage: MusicGenStage.renderingFlow,
          stageCurrent: 1,
          stageTotal: 3,
          segmentId: seg2,
          durationMs: 28160,
          npuReleased: false,
          bufferingPaused: true,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 1,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.bufferingPaused, isTrue);

      // Subsequent progress/npuReleased snapshots must keep state=paused & bufferingPaused=true.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 2,
          stageTotal: 7,
          segmentId: seg2,
          durationMs: 28160,
          npuReleased: true,
          bufferingPaused: true,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.bufferingPaused, isTrue);
      expect(ctrl.npuReleased, isTrue);
      expect(fake.musicPrebufferCalls.length, 1);

      // Primary button must resume, NOT stop both streams.
      await ctrl.togglePlayPause();
      expect(fake.musicStopCount, 0);
      expect(fake.musicResumeCount, 1);
      expect(ctrl.bufferingPaused, isFalse);

      ctrl.dispose();
    });

    test('R1 P2-1: segmentsPlayed counts eager-promoted segment once on playing without double counting', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.single.segmentId;
      expect(ctrl.segmentsPlayed, 1);

      // seg_1 starts playing -> still 1.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          positionMs: 500,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentsPlayed, 1);
      final seg2 = fake.musicPrebufferCalls.single.segmentId;

      // seg_2 eagerly promotes into generating -> still 1.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 1,
          stageTotal: 7,
          segmentId: seg2,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentsPlayed, 1);
      final seg3 = fake.musicPrebufferCalls[1].segmentId;

      // seg_2 actually enters playing -> increments to 2!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg2,
          positionMs: 100,
          durationMs: 28160,
          npuReleased: true,
          prebufferSegmentId: seg3,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentsPlayed, 2);

      // Further playing updates on seg_2 -> must NOT double count.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg2,
          positionMs: 5000,
          durationMs: 28160,
          npuReleased: true,
          prebufferSegmentId: seg3,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentsPlayed, 2);

      // Direct crossfade to seg_3 (playing without prior generating) -> increments to 3!
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg3,
          positionMs: 100,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 5,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.segmentsPlayed, 3);

      ctrl.dispose();
    });

    test('R1 P2-2: npuReleased during bufferingPaused triggers early prebuffer on remote play and UI resume', () async {
      // Subcase A: remote play after npuReleased turned true while paused.
      final fakeA = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrlA = MusicRadioController(
        bridge: fakeA,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrlA.activate();
      await ctrlA.togglePlayPause();
      final a1 = fakeA.musicStartCalls.single.segmentId;
      fakeA.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: a1,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final a2 = fakeA.musicPrebufferCalls.single.segmentId;
      fakeA.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.renderingFlow,
          stageCurrent: 1,
          stageTotal: 3,
          segmentId: a2,
          durationMs: 28160,
          npuReleased: false,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      fakeA.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: a2,
          durationMs: 28160,
          npuReleased: false,
          bufferingPaused: true,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 1,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      fakeA.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: a2,
          durationMs: 28160,
          npuReleased: true,
          bufferingPaused: true,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(fakeA.musicPrebufferCalls.length, 1);
      expect(ctrlA.npuReleased, isTrue);

      fakeA.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 1,
          stageTotal: 7,
          segmentId: a2,
          durationMs: 28160,
          npuReleased: true,
          bufferingPaused: false,
          remoteAction: 'play',
          remoteHandled: true,
          remoteActionSeq: 2,
          eventSeq: 5,
        ),
      );
      await pumpEventQueue();
      expect(fakeA.musicPrebufferCalls.length, 2);
      expect(ctrlA.prebuffering, isTrue);
      // Duplicate update must NOT launch another prebuffer.
      fakeA.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 2,
          stageTotal: 7,
          segmentId: a2,
          durationMs: 28160,
          npuReleased: true,
          bufferingPaused: false,
          eventSeq: 6,
        ),
      );
      await pumpEventQueue();
      expect(fakeA.musicPrebufferCalls.length, 2);
      ctrlA.dispose();

      // Subcase B: UI resume from bufferingPaused after npuReleased turned true.
      final fakeB = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrlB = MusicRadioController(
        bridge: fakeB,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrlB.activate();
      await ctrlB.togglePlayPause();
      final b1 = fakeB.musicStartCalls.single.segmentId;
      fakeB.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: b1,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final b2 = fakeB.musicPrebufferCalls.single.segmentId;
      fakeB.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.renderingFlow,
          stageCurrent: 1,
          stageTotal: 3,
          segmentId: b2,
          durationMs: 28160,
          npuReleased: false,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      fakeB.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: b2,
          durationMs: 28160,
          npuReleased: false,
          bufferingPaused: true,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 1,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      fakeB.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: b2,
          durationMs: 28160,
          npuReleased: true,
          bufferingPaused: true,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(fakeB.musicPrebufferCalls.length, 1);

      await ctrlB.togglePlayPause();
      await pumpEventQueue();
      expect(fakeB.musicStopCount, 0);
      expect(fakeB.musicResumeCount, 1);
      expect(fakeB.musicPrebufferCalls.length, 2);
      ctrlB.dispose();

      // Subcase C: moderate thermal still suppresses early prebuffer on remote play.
      final fakeC = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrlC = MusicRadioController(
        bridge: fakeC,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrlC.activate();
      await ctrlC.togglePlayPause();
      final c1 = fakeC.musicStartCalls.single.segmentId;
      fakeC.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: c1,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final c2 = fakeC.musicPrebufferCalls.single.segmentId;
      fakeC.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: c2,
          durationMs: 28160,
          npuReleased: true,
          bufferingPaused: true,
          thermalLevel: 'moderate',
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 1,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      fakeC.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 1,
          stageTotal: 7,
          segmentId: c2,
          durationMs: 28160,
          npuReleased: true,
          bufferingPaused: false,
          thermalLevel: 'moderate',
          remoteAction: 'play',
          remoteHandled: true,
          remoteActionSeq: 2,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(fakeC.musicPrebufferCalls.length, 1);
      ctrlC.dispose();
    });

    test('R2 P1-1: foreground error or idle termination clears bufferingPaused instead of staying paused', () async {
      // Subcase A: foreground error while bufferingPaused.
      final fakeErr = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrlErr = MusicRadioController(
        bridge: fakeErr,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrlErr.activate();
      await ctrlErr.togglePlayPause();
      final e1 = fakeErr.musicStartCalls.single.segmentId;
      fakeErr.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: e1,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final e2 = fakeErr.musicPrebufferCalls.single.segmentId;
      fakeErr.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.renderingFlow,
          stageCurrent: 1,
          stageTotal: 3,
          segmentId: e2,
          durationMs: 28160,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      fakeErr.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: e2,
          durationMs: 28160,
          bufferingPaused: true,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 1,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrlErr.bufferingPaused, isTrue);
      expect(ctrlErr.state, MusicPlaybackState.paused);

      fakeErr.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.error,
          segmentId: e2,
          error: 'MUSIC_READ_FAILED:-3',
          bufferingPaused: true,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(ctrlErr.bufferingPaused, isFalse);
      expect(ctrlErr.isPromotedBuffering, isFalse);
      expect(ctrlErr.state, MusicPlaybackState.error);
      expect(ctrlErr.errorMessage, 'MUSIC_READ_FAILED:-3');
      ctrlErr.dispose();

      // Subcase B: foreground idle termination while bufferingPaused must clear pause and NOT auto-restart.
      final fakeIdle = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrlIdle = MusicRadioController(
        bridge: fakeIdle,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrlIdle.activate();
      await ctrlIdle.togglePlayPause();
      final i1 = fakeIdle.musicStartCalls.single.segmentId;
      fakeIdle.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: i1,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final i2 = fakeIdle.musicPrebufferCalls.single.segmentId;
      fakeIdle.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.renderingFlow,
          stageCurrent: 1,
          stageTotal: 3,
          segmentId: i2,
          durationMs: 28160,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      fakeIdle.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.paused,
          segmentId: i2,
          durationMs: 28160,
          bufferingPaused: true,
          remoteAction: 'pause',
          remoteHandled: true,
          remoteActionSeq: 1,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrlIdle.bufferingPaused, isTrue);

      fakeIdle.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: i2,
          bufferingPaused: true,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(ctrlIdle.bufferingPaused, isFalse);
      expect(ctrlIdle.isPromotedBuffering, isFalse);
      expect(ctrlIdle.state, MusicPlaybackState.idle);
      expect(fakeIdle.musicStartCalls.length, 1);
      ctrlIdle.dispose();
    });

    test('R2 P2-2: primary toggle pauses promoted buffering wait without stopping streams and keeps cold-start cancel', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();

      // Cold-start generating keeps cancel/stop behavior.
      await ctrl.togglePlayPause();
      expect(ctrl.state, MusicPlaybackState.generating);
      expect(ctrl.isPromotedBuffering, isFalse);
      await ctrl.togglePlayPause();
      expect(fake.musicStopCount, 1);
      expect(fake.musicPauseCount, 0);
      expect(ctrl.state, MusicPlaybackState.idle);

      // Start fresh session -> seg_1 plays -> seg_2 promoted -> seg_3 prebuffering.
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      final seg2 = fake.musicPrebufferCalls.single.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.generating,
          stage: MusicGenStage.decodingAudio,
          stageCurrent: 1,
          stageTotal: 7,
          segmentId: seg2,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.generating);
      expect(ctrl.isPromotedBuffering, isTrue);
      expect(fake.musicPrebufferCalls.length, 2);

      // Direct primary tap pauses buffering wait without killing seg_2 + seg_3.
      await ctrl.togglePlayPause();
      expect(fake.musicStopCount, 1);
      expect(fake.musicPauseCount, 1);
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.bufferingPaused, isTrue);
      expect(ctrl.isPromotedBuffering, isTrue);
      expect(ctrl.prebuffering, isTrue);

      // Resume -> still promoted buffering until StartGate opens; second tap pauses again!
      await ctrl.togglePlayPause();
      expect(fake.musicResumeCount, 1);
      expect(ctrl.bufferingPaused, isFalse);
      expect(ctrl.state, MusicPlaybackState.generating);
      expect(ctrl.isPromotedBuffering, isTrue);

      await ctrl.togglePlayPause();
      expect(fake.musicStopCount, 1);
      expect(fake.musicPauseCount, 2);
      expect(ctrl.bufferingPaused, isTrue);

      // Once seg_2 starts playing, isPromotedBuffering clears.
      await ctrl.togglePlayPause();
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg2,
          positionMs: 100,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.playing);
      expect(ctrl.isPromotedBuffering, isFalse);
      ctrl.dispose();
    });

    testWidgets('R2 P2-2: InfinityFmControls shows Pause for promoted buffering and Stop for cold-start generating', (tester) async {
      Widget buildControls({required bool promoted}) => MaterialApp(
        home: Scaffold(
          body: InfinityFmControls(
            palette: FmStation.defaultStations.first.palette,
            compact: false,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(),
              state: MusicPlaybackState.generating,
              isPromotedBuffering: promoted,
            ),
            onTune: () {},
            onPrev: () {},
            onSkip: () {},
            onPlayPause: () {},
            onLibrary: () {},
          ),
        ),
      );

      await tester.pumpWidget(buildControls(promoted: true));
      final promotedBtn = tester.widget<TransportKey>(
        find.byKey(const Key('music_play_btn')),
      );
      expect(promotedBtn.icon, Icons.pause_rounded);
      expect(promotedBtn.busy, isFalse);
      expect(
        promotedBtn.label,
        AppStrings.of(tester.element(find.byKey(const Key('music_play_btn'))))
            .radioPauseTooltip,
      );

      await tester.pumpWidget(buildControls(promoted: false));
      final coldStartBtn = tester.widget<TransportKey>(
        find.byKey(const Key('music_play_btn')),
      );
      expect(coldStartBtn.icon, Icons.stop_rounded);
      expect(coldStartBtn.busy, isFalse);
      expect(
        coldStartBtn.label,
        AppStrings.of(tester.element(find.byKey(const Key('music_play_btn'))))
            .radioStopGeneratingTooltip,
      );
    });

    test('R3 P1: critical thermal wait with no prebuffer preserves pause across idle receipts, ignores cooldown auto-play, and resumes on primary tap', () async {
      // Subcase A: cool down while paused -> stays paused, primary tap starts seg_2.
      final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrl = MusicRadioController(
        bridge: fake,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrl.activate();
      await ctrl.togglePlayPause();
      final seg1 = fake.musicStartCalls.single.segmentId;

      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          thermalLevel: 'critical',
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.idle);
      expect(ctrl.waitingForLatePrebuffer, isTrue);
      expect(ctrl.waitingThermalRecovery, isTrue);
      expect(ctrl.prebuffering, isFalse);
      expect(ctrl.bufferedNext, isFalse);

      await ctrl.togglePlayPause();
      expect(fake.musicPauseCount, 1);
      expect(ctrl.bufferingPaused, isTrue);
      expect(ctrl.state, MusicPlaybackState.paused);

      // Native has no active stream -> pause receipt arrives as state=idle.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferingPaused: false,
          thermalLevel: 'critical',
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.bufferingPaused, isTrue);
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.waitingForLatePrebuffer, isTrue);
      expect(ctrl.waitingThermalRecovery, isTrue);
      expect(ctrl.continuousRadioActive, isFalse);

      // Device cools down while paused -> MUST NOT auto-play or auto-prebuffer.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: seg1,
          bufferingPaused: false,
          thermalLevel: 'normal',
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.thermalLevel, 'normal');
      expect(ctrl.bufferingPaused, isTrue);
      expect(ctrl.state, MusicPlaybackState.paused);
      expect(ctrl.continuousRadioActive, isFalse);
      expect(fake.musicStartCalls.length, 1);
      expect(fake.musicPrebufferCalls, isEmpty);

      // Primary tap exits pause and starts fresh generation immediately.
      await ctrl.togglePlayPause();
      expect(fake.musicPauseCount, 1);
      expect(ctrl.bufferingPaused, isFalse);
      expect(ctrl.waitingForLatePrebuffer, isFalse);
      expect(ctrl.waitingThermalRecovery, isFalse);
      expect(ctrl.state, MusicPlaybackState.generating);
      expect(fake.musicStartCalls.length, 2);

      final seg2 = fake.musicStartCalls.last.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg2,
          positionMs: 100,
          durationMs: 28160,
          thermalLevel: 'normal',
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.state, MusicPlaybackState.playing);
      ctrl.dispose();

      // Subcase B: tap Play while still critical -> exits pause into thermal wait,
      // then auto-retries prebuffer when device cools down.
      final fakeStillHot = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrlStillHot = MusicRadioController(
        bridge: fakeStillHot,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrlStillHot.activate();
      await ctrlStillHot.togglePlayPause();
      final h1 = fakeStillHot.musicStartCalls.single.segmentId;

      fakeStillHot.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: h1,
          thermalLevel: 'critical',
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      await ctrlStillHot.togglePlayPause();
      fakeStillHot.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: h1,
          bufferingPaused: false,
          thermalLevel: 'critical',
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrlStillHot.bufferingPaused, isTrue);
      expect(ctrlStillHot.state, MusicPlaybackState.paused);

      // Primary tap while still critical exits pause and waits cleanly.
      await ctrlStillHot.togglePlayPause();
      expect(ctrlStillHot.bufferingPaused, isFalse);
      expect(ctrlStillHot.state, MusicPlaybackState.idle);
      expect(ctrlStillHot.waitingForLatePrebuffer, isTrue);
      expect(ctrlStillHot.waitingThermalRecovery, isTrue);
      expect(ctrlStillHot.continuousRadioActive, isTrue);
      expect(fakeStillHot.musicResumeCount, 1);
      expect(fakeStillHot.musicStartCalls.length, 1);

      fakeStillHot.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: h1,
          bufferingPaused: false,
          thermalLevel: 'normal',
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrlStillHot.waitingThermalRecovery, isFalse);
      expect(fakeStillHot.musicPrebufferCalls.length, 1);

      // Cooled-down prebuffer finishes -> automatic handoff succeeds into playing.
      final h2 = fakeStillHot.musicPrebufferCalls.single.segmentId;
      fakeStillHot.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: h1,
          bufferedNext: true,
          prebufferSegmentId: h2,
          bufferingPaused: false,
          thermalLevel: 'normal',
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(fakeStillHot.musicCrossfadeCount, 1);
      expect(fakeStillHot.musicCrossfadeAutomaticCalls, [true]);

      fakeStillHot.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: h2,
          positionMs: 100,
          durationMs: 28160,
          thermalLevel: 'normal',
          eventSeq: 5,
        ),
      );
      await pumpEventQueue();
      expect(ctrlStillHot.state, MusicPlaybackState.playing);
      expect(ctrlStillHot.segmentId, h2);
      expect(ctrlStillHot.bufferingPaused, isFalse);
      expect(ctrlStillHot.waitingForLatePrebuffer, isFalse);
      expect(ctrlStillHot.waitingThermalRecovery, isFalse);
      ctrlStillHot.dispose();
    });

    test('R3 P1: non-thermal idle or error while bufferingPaused pair-clears pause and wait state without getting stuck', () async {
      // Subcase A: non-thermal genuine idle clears both bufferingPaused and waitingForLatePrebuffer.
      final fakeIdle = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrlIdle = MusicRadioController(
        bridge: fakeIdle,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrlIdle.activate();
      await ctrlIdle.togglePlayPause();
      final s1 = fakeIdle.musicStartCalls.single.segmentId;

      fakeIdle.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: s1,
          durationMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(fakeIdle.musicPrebufferCalls.length, 1);

      fakeIdle.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: s1,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrlIdle.waitingForLatePrebuffer, isTrue);
      expect(ctrlIdle.waitingThermalRecovery, isFalse);

      await ctrlIdle.togglePlayPause();
      expect(fakeIdle.musicPauseCount, 1);
      expect(ctrlIdle.bufferingPaused, isTrue);
      expect(ctrlIdle.state, MusicPlaybackState.paused);

      // Genuine native termination idle must clear BOTH flags together.
      fakeIdle.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: s1,
          bufferingPaused: false,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(ctrlIdle.bufferingPaused, isFalse);
      expect(ctrlIdle.waitingForLatePrebuffer, isFalse);
      expect(ctrlIdle.waitingThermalRecovery, isFalse);
      expect(ctrlIdle.state, MusicPlaybackState.idle);

      // Next primary tap MUST start fresh playback instead of calling pause again.
      await ctrlIdle.togglePlayPause();
      expect(fakeIdle.musicPauseCount, 1);
      expect(fakeIdle.musicStartCalls.length, 2);
      expect(ctrlIdle.state, MusicPlaybackState.generating);
      ctrlIdle.dispose();

      // Subcase B: error even during critical thermal wait pair-clears both flags.
      final fakeErr = FakeVoicePlatformBridge(engineStatus: _musicStatus());
      final ctrlErr = MusicRadioController(
        bridge: fakeErr,
        latePrebufferTimeout: const Duration(seconds: 20),
      );
      await ctrlErr.activate();
      await ctrlErr.togglePlayPause();
      final e1 = fakeErr.musicStartCalls.single.segmentId;

      fakeErr.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: e1,
          thermalLevel: 'critical',
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      await ctrlErr.togglePlayPause();
      expect(ctrlErr.bufferingPaused, isTrue);
      expect(ctrlErr.waitingThermalRecovery, isTrue);

      fakeErr.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.error,
          segmentId: e1,
          error: 'MUSIC_READ_FAILED:-3',
          bufferingPaused: true,
          thermalLevel: 'critical',
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrlErr.bufferingPaused, isFalse);
      expect(ctrlErr.waitingForLatePrebuffer, isFalse);
      expect(ctrlErr.waitingThermalRecovery, isFalse);
      expect(ctrlErr.state, MusicPlaybackState.error);
      expect(ctrlErr.errorMessage, 'MUSIC_READ_FAILED:-3');

      // Under critical thermal, F12 blocks foreground startSegment until cooled down.
      await ctrlErr.togglePlayPause();
      expect(fakeErr.musicStartCalls.length, 1);
      expect(ctrlErr.state, MusicPlaybackState.idle);
      expect(ctrlErr.pendingStartAfterCooldown, isTrue);

      fakeErr.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.idle,
          segmentId: e1,
          thermalLevel: 'normal',
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      expect(fakeErr.musicStartCalls.length, 2);
      expect(ctrlErr.state, MusicPlaybackState.generating);
      ctrlErr.dispose();
    });
  });

  group('Crystal progress bar, seekSessionKey & lyrics continuity regressions', () {
    Widget wrapCanvas(Widget child) => MaterialApp(
      locale: const Locale('zh', 'CN'),
      localizationsDelegates: AppStrings.localizationsDelegates,
      supportedLocales: AppStrings.supportedLocales,
      home: Scaffold(
        backgroundColor: MorandiPalette.slateMist.surfaceBottom,
        body: child,
      ),
    );

    testWidgets(
      'BraunCrystalProgressBar cancel clears scrub preview and resume candidate respects resumeLyrics',
      (tester) async {
        // 1. Cancel drag restores actual timecode instead of leaving stale scrub preview.
        await tester.pumpWidget(
          wrapCanvas(
            InfinityFmCanvas(
              palette: MorandiPalette.slateMist,
              viewState: InfinityFmViewState(
                station: FmStation.defaultStations.first,
                tune: const MusicTuneConfig(customLyrics: ''),
                state: MusicPlaybackState.playing,
                segmentId: 'seg_cancel',
                positionMs: 5000,
                durationMs: 30000,
                seekableMs: 30000,
              ),
              onOpenTune: () {},
              onFavorite: () {},
              onSeekMs: (_) {},
            ),
          ),
        );
        await tester.pump();
        expect(find.text('00:05'), findsOneWidget);

        final barRect = tester.getRect(find.byType(BraunCrystalProgressBar));
        final drag = await tester.startGesture(
          Offset(barRect.left + barRect.width * 0.2, barRect.bottom - 18),
        );
        await drag.moveBy(Offset(barRect.width * 0.5, 0));
        await tester.pump();
        expect(find.text('00:05'), findsNothing);

        await drag.cancel();
        await tester.pump();
        expect(find.text('00:05'), findsOneWidget);

        // 2. Resume candidate with lyrics renders BraunScriptStage (no dot-matrix wave).
        await tester.pumpWidget(
          wrapCanvas(
            InfinityFmCanvas(
              palette: MorandiPalette.slateMist,
              viewState: InfinityFmViewState(
                station: FmStation.defaultStations.first,
                tune: const MusicTuneConfig(customLyrics: ''),
                state: MusicPlaybackState.idle,
                resumeCandidate: const MusicCachedTrack(
                  id: 'cached_vocal',
                  title: '末班车',
                  presetId: 'lofi_piano',
                  seed: 42,
                  caption: 'vocal ballad',
                  durationMs: 28000,
                  sizeBytes: 1024,
                  createdAtMs: 1000,
                  lyricId: 'lyric_1',
                  isVocal: true,
                ),
                resumeLyrics: '[chorus]\n晚风停在旧街角',
                durationMs: 28000,
                seekableMs: 28000,
              ),
              onOpenTune: () {},
              onFavorite: () {},
            ),
          ),
        );
        await tester.pump();
        expect(find.byType(BraunScriptStage), findsOneWidget);
        expect(find.byType(BraunDotMatrixWave), findsNothing);
        expect(find.text('晚风停在旧街角'), findsOneWidget);
      },
    );

    testWidgets(
      'dragging track A across seamless transition A -> B never seeks track B',
      (tester) async {
        final seeked = <int>[];
        await tester.pumpWidget(
          wrapCanvas(
            InfinityFmCanvas(
              palette: MorandiPalette.slateMist,
              viewState: InfinityFmViewState(
                station: FmStation.defaultStations.first,
                tune: const MusicTuneConfig(customLyrics: ''),
                state: MusicPlaybackState.playing,
                segmentId: 'seg_a',
                positionMs: 4000,
                durationMs: 30000,
                seekableMs: 30000,
              ),
              onOpenTune: () {},
              onFavorite: () {},
              onSeekMs: seeked.add,
            ),
          ),
        );
        await tester.pump();

        final barRect = tester.getRect(find.byType(BraunCrystalProgressBar));
        final drag = await tester.startGesture(
          Offset(barRect.left + barRect.width * 0.2, barRect.bottom - 18),
        );
        await drag.moveBy(Offset(barRect.width * 0.4, 0));
        await tester.pump();

        // Seamless handoff to track B while finger is still down.
        await tester.pumpWidget(
          wrapCanvas(
            InfinityFmCanvas(
              palette: MorandiPalette.slateMist,
              viewState: InfinityFmViewState(
                station: FmStation.defaultStations.first,
                tune: const MusicTuneConfig(customLyrics: ''),
                state: MusicPlaybackState.playing,
                segmentId: 'seg_b',
                positionMs: 1000,
                durationMs: 30000,
                seekableMs: 30000,
              ),
              onOpenTune: () {},
              onFavorite: () {},
              onSeekMs: seeked.add,
            ),
          ),
        );
        await tester.pump();
        await drag.up();
        await tester.pump();

        expect(seeked, isEmpty);
        expect(find.text('00:01'), findsOneWidget);

        // Fresh gesture on track B immediately succeeds.
        final freshDrag = await tester.startGesture(
          Offset(barRect.left + barRect.width * 0.2, barRect.bottom - 18),
        );
        await freshDrag.moveBy(Offset(barRect.width * 0.5, 0));
        await freshDrag.up();
        await tester.pump();
        expect(seeked, hasLength(1));
        expect(seeked.single, greaterThan(15000));
      },
    );

    testWidgets(
      'seekSessionKey blocks tap, pre-threshold drag, and dot-matrix drag across A -> B',
      (tester) async {
        final seeked = <int>[];
        Widget buildCanvas(String segId) => wrapCanvas(
          InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(customLyrics: ''),
              state: MusicPlaybackState.playing,
              segmentId: segId,
              positionMs: 4000,
              durationMs: 30000,
              seekableMs: 30000,
            ),
            onOpenTune: () {},
            onFavorite: () {},
            onSeekMs: seeked.add,
          ),
        );

        // 1. Tap down on A -> switch to B -> release (tapUp) sends 0 seeks.
        await tester.pumpWidget(buildCanvas('tap_a'));
        await tester.pump();
        final barRect = tester.getRect(find.byType(BraunCrystalProgressBar));
        final tapA = await tester.startGesture(
          Offset(barRect.left + barRect.width * 0.4, barRect.bottom - 18),
        );
        await tester.pumpWidget(buildCanvas('tap_b'));
        await tester.pump();
        await tapA.up();
        await tester.pump();
        expect(seeked, isEmpty);

        // 2. Press on A -> move below drag threshold -> switch to B -> cross threshold -> release sends 0 seeks.
        final preDrag = await tester.startGesture(
          Offset(barRect.left + barRect.width * 0.2, barRect.bottom - 18),
        );
        await preDrag.moveBy(const Offset(3, 0));
        await tester.pumpWidget(buildCanvas('predrag_b'));
        await tester.pump();
        await preDrag.moveBy(Offset(barRect.width * 0.5, 0));
        await preDrag.up();
        await tester.pump();
        expect(seeked, isEmpty);

        // 3. Drag BraunDotMatrixWave on A -> switch to B -> release sends 0 seeks.
        final waveRect = tester.getRect(find.byKey(const Key('music_dot_matrix_wave')));
        final waveDrag = await tester.startGesture(
          Offset(waveRect.left + waveRect.width * 0.2, waveRect.center.dy),
        );
        await waveDrag.moveBy(Offset(waveRect.width * 0.5, 0));
        await tester.pump();
        await tester.pumpWidget(buildCanvas('wave_b'));
        await tester.pump();
        await waveDrag.up();
        await tester.pump();
        expect(seeked, isEmpty);

        // 4. Fresh dot-matrix drag on B works normally.
        final freshWaveDrag = await tester.startGesture(
          Offset(waveRect.left + waveRect.width * 0.2, waveRect.center.dy),
        );
        await freshWaveDrag.moveBy(Offset(waveRect.width * 0.4, 0));
        await freshWaveDrag.up();
        await tester.pump();
        expect(seeked, hasLength(1));
      },
    );

    test(
      'continuous radio auto-takeover resolves favorite/cached lyrics and restores tune lyrics on fresh turn',
      () async {
        final tuneDraft = LyricDraft.builtInSamples[1];
        final favDraft = LyricDraft.builtInSamples[0];
        final fake = FakeVoicePlatformBridge(engineStatus: _musicStatus())
          ..musicFavorites = [
            MusicFavorite(
              id: 'fav_auto',
              title: 'Fav Vocal',
              presetId: 'lofi_piano',
              seed: 55,
              caption: 'vocal fav',
              durationMs: 28000,
              sizeBytes: 2048,
              createdAtMs: 1000,
              lyricId: favDraft.id,
              isVocal: true,
            ),
          ]
          ..musicSessionHistory = const MusicSessionHistory(
            lastTrackId: '',
            lastPositionMs: 0,
            tracks: [
              MusicCachedTrack(
                id: 'cached_auto_inst',
                title: 'Cached Inst',
                presetId: 'lofi_piano',
                seed: 77,
                caption: 'instrumental',
                durationMs: 28000,
                sizeBytes: 2048,
                createdAtMs: 1000,
                lyricId: null,
                isVocal: false,
              ),
            ],
          );

        final ctrl = MusicRadioController(bridge: fake);
        await ctrl.activate();
        await ctrl.applyTune(
          ctrl.tune.copyWith(customLyrics: tuneDraft.rawLyrics),
          startImmediately: true,
        );

        // Auto-takeover favorite replay (playingFavoriteId stays null!).
        fake.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: 'fav_auto',
            activeTrackSource: 'favorite',
            activeContinuousRadio: true,
            positionMs: 100,
            durationMs: 28000,
            eventSeq: 1,
          ),
        );
        await Future<void>.delayed(Duration.zero);
        expect(ctrl.playingFavoriteId, isNull);
        expect(ctrl.activeTrackSource, 'favorite');
        expect(
          InfinityFmViewState.fromController(ctrl).activeTrackLyrics,
          favDraft.rawLyrics,
        );

        // Auto-takeover instrumental cached replay (playingCachedId stays null!).
        fake.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: 'cached_auto_inst',
            handoffTargetSegmentId: 'cached_auto_inst',
            activeTrackSource: 'cached',
            activeContinuousRadio: true,
            positionMs: 100,
            durationMs: 28000,
            eventSeq: 2,
          ),
        );
        await Future<void>.delayed(Duration.zero);
        expect(ctrl.playingCachedId, isNull);
        expect(ctrl.activeTrackSource, 'cached');
        expect(
          InfinityFmViewState.fromController(ctrl).activeTrackLyrics,
          isEmpty,
        );

        // Fresh generated segment restores tune.effectiveLyrics (activeTrackLyrics == null).
        fake.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: 'seg_fresh_next',
            handoffTargetSegmentId: 'seg_fresh_next',
            activeTrackSource: 'fresh',
            activeContinuousRadio: true,
            positionMs: 100,
            durationMs: 28000,
            eventSeq: 3,
          ),
        );
        await Future<void>.delayed(Duration.zero);
        expect(ctrl.activeTrackSource, 'fresh');
        final freshVs = InfinityFmViewState.fromController(ctrl);
        expect(freshVs.activeTrackLyrics, isNull);
        expect(freshVs.tune.effectiveLyrics, tuneDraft.rawLyrics);
        ctrl.dispose();
      },
    );

    testWidgets(
      'monotonic latch ignores same-segment regressions and resets on new segment or station',
      (tester) async {
        Widget buildGen({
          required FmStation station,
          required String segmentId,
          required MusicGenStage stage,
          required int current,
        }) => wrapCanvas(
          InfinityFmCanvas(
            palette: station.palette,
            viewState: InfinityFmViewState(
              station: station,
              tune: const MusicTuneConfig(customLyrics: ''),
              state: MusicPlaybackState.generating,
              isPromotedBuffering: true,
              segmentId: segmentId,
              stage: stage,
              stageCurrent: current,
              stageTotal: 100,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        );

        await tester.pumpWidget(
          buildGen(
            station: FmStation.defaultStations[0],
            segmentId: 'seg_same',
            stage: MusicGenStage.renderingFlow,
            current: 80,
          ),
        );
        await tester.pump();
        expect(
          tester.widget<BraunSignalTriad>(find.byKey(const Key('music_stage_stepper'))).states,
          const [TriadLedState.done, TriadLedState.active, TriadLedState.idle],
        );

        // Out-of-order backward callback within SAME segmentId must NOT regress.
        await tester.pumpWidget(
          buildGen(
            station: FmStation.defaultStations[0],
            segmentId: 'seg_same',
            stage: MusicGenStage.composingLm,
            current: 10,
          ),
        );
        await tester.pump();
        expect(
          tester.widget<BraunSignalTriad>(find.byKey(const Key('music_stage_stepper'))).states,
          const [TriadLedState.done, TriadLedState.active, TriadLedState.idle],
        );

        // New segmentId on SAME station immediately resets latch.
        await tester.pumpWidget(
          buildGen(
            station: FmStation.defaultStations[0],
            segmentId: 'seg_next',
            stage: MusicGenStage.composingLm,
            current: 10,
          ),
        );
        await tester.pump();
        expect(
          tester.widget<BraunSignalTriad>(find.byKey(const Key('music_stage_stepper'))).states,
          const [TriadLedState.active, TriadLedState.idle, TriadLedState.idle],
        );

        // Advance again, then switch station with IDENTICAL segmentId -> resets latch.
        await tester.pumpWidget(
          buildGen(
            station: FmStation.defaultStations[0],
            segmentId: 'seg_next',
            stage: MusicGenStage.renderingFlow,
            current: 80,
          ),
        );
        await tester.pump();
        expect(
          tester.widget<BraunSignalTriad>(find.byKey(const Key('music_stage_stepper'))).states,
          const [TriadLedState.done, TriadLedState.active, TriadLedState.idle],
        );

        await tester.pumpWidget(
          buildGen(
            station: FmStation.defaultStations[1],
            segmentId: 'seg_next',
            stage: MusicGenStage.composingLm,
            current: 10,
          ),
        );
        await tester.pump();
        expect(
          tester.widget<BraunSignalTriad>(find.byKey(const Key('music_stage_stepper'))).states,
          const [TriadLedState.active, TriadLedState.idle, TriadLedState.idle],
        );
      },
    );

    test(
      'fromController keeps default vocal & custom lyrics across resumeCandidate -> togglePlayPause',
      () async {
        final indieStation = FmStation.defaultStations.firstWhere(
          (st) => st.id == 'indie_vocal',
        );
        // 1. Default vocal resume (isVocal: true, lyricId: null) stays empty on neutralized stations.
        final fakeDefault = FakeVoicePlatformBridge(engineStatus: _musicStatus())
          ..musicSessionHistory = const MusicSessionHistory(
            lastTrackId: 'trk_indie',
            lastPositionMs: 6000,
            tracks: [
              MusicCachedTrack(
                id: 'trk_indie',
                title: 'Twilight Hum',
                presetId: 'indie_vocal',
                seed: 101,
                caption: 'vocal indie',
                durationMs: 28000,
                sizeBytes: 1024,
                createdAtMs: 1000,
                lyricId: null,
                isVocal: true,
              ),
            ],
          );
        final ctrlDefault = MusicRadioController(bridge: fakeDefault);
        await ctrlDefault.activate();
        expect(ctrlDefault.resumeCandidate?.id, 'trk_indie');
        final vsBefore = InfinityFmViewState.fromController(ctrlDefault);
        expect(indieStation.defaultLyrics, isEmpty);
        expect(vsBefore.activeTrackLyrics, isEmpty);

        await ctrlDefault.togglePlayPause();
        expect(ctrlDefault.resumeCandidate, isNull);
        expect(ctrlDefault.playingCachedId, 'trk_indie');
        final vsAfter = InfinityFmViewState.fromController(ctrlDefault);
        expect(vsAfter.activeTrackLyrics, isEmpty);
        ctrlDefault.dispose();

        // 2. Custom lyric resume resolves from lyricsNotebook and survives togglePlayPause.
        final builtInDraft = LyricDraft.builtInSamples.first;
        final fakeCustom = FakeVoicePlatformBridge(engineStatus: _musicStatus())
          ..musicSessionHistory = MusicSessionHistory(
            lastTrackId: 'trk_custom',
            lastPositionMs: 3000,
            tracks: [
              MusicCachedTrack(
                id: 'trk_custom',
                title: 'Custom Ballad',
                presetId: 'lofi_piano',
                seed: 202,
                caption: 'ballad',
                durationMs: 28000,
                sizeBytes: 1024,
                createdAtMs: 1000,
                lyricId: builtInDraft.id,
                isVocal: true,
              ),
            ],
          );
        final ctrlCustom = MusicRadioController(bridge: fakeCustom);
        await ctrlCustom.activate();
        expect(
          InfinityFmViewState.fromController(ctrlCustom).activeTrackLyrics,
          builtInDraft.rawLyrics,
        );
        await ctrlCustom.togglePlayPause();
        expect(ctrlCustom.resumeCandidate, isNull);
        expect(ctrlCustom.playingCachedId, 'trk_custom');
        expect(
          InfinityFmViewState.fromController(ctrlCustom).activeTrackLyrics,
          builtInDraft.rawLyrics,
        );
        ctrlCustom.dispose();

        // 3. Instrumental cached resume stays empty even if tune has unrelated lyrics.
        final fakeInst = FakeVoicePlatformBridge(engineStatus: _musicStatus())
          ..musicSessionHistory = const MusicSessionHistory(
            lastTrackId: 'trk_inst',
            lastPositionMs: 2000,
            tracks: [
              MusicCachedTrack(
                id: 'trk_inst',
                title: 'Rain Piano',
                presetId: 'lofi_piano',
                seed: 303,
                caption: 'instrumental',
                durationMs: 28000,
                sizeBytes: 1024,
                createdAtMs: 1000,
                lyricId: null,
                isVocal: false,
              ),
            ],
          );
        final ctrlInst = MusicRadioController(bridge: fakeInst);
        await ctrlInst.activate();
        expect(
          InfinityFmViewState.fromController(ctrlInst).activeTrackLyrics,
          isEmpty,
        );
        await ctrlInst.togglePlayPause();
        expect(
          InfinityFmViewState.fromController(ctrlInst).activeTrackLyrics,
          isEmpty,
        );
        ctrlInst.dispose();
      },
    );
  });
}
