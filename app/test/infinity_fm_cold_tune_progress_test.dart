import 'dart:async';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:bellbird/core/design/braun_crystal_progress_bar.dart';
import 'package:bellbird/core/design/braun_signal_triad.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/braun_radio_tune_choreography.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/braun_tactile_controls.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

Widget _app({
  required Widget home,
  Locale locale = const Locale('zh', 'CN'),
  bool disableAnimations = false,
  double textScale = 1.0,
}) {
  return MaterialApp(
    locale: locale,
    supportedLocales: AppStrings.supportedLocales,
    localizationsDelegates: AppStrings.localizationsDelegates,
    builder: (context, child) => MediaQuery(
      data: MediaQuery.of(context).copyWith(
        disableAnimations: disableAnimations,
        textScaler: TextScaler.linear(textScale),
      ),
      child: child!,
    ),
    home: home,
  );
}

Color _alphaComposite(Color fg, Color bg) {
  final a = fg.a;
  return Color.fromARGB(
    255,
    ((fg.r * a + bg.r * (1.0 - a)) * 255.0).round().clamp(0, 255),
    ((fg.g * a + bg.g * (1.0 - a)) * 255.0).round().clamp(0, 255),
    ((fg.b * a + bg.b * (1.0 - a)) * 255.0).round().clamp(0, 255),
  );
}

double _relativeLuminance(Color c) {
  double ch(double v) =>
      v <= 0.03928 ? v / 12.92 : math.pow((v + 0.055) / 1.055, 2.4).toDouble();
  return 0.2126 * ch(c.r) + 0.7152 * ch(c.g) + 0.0722 * ch(c.b);
}

double _contrastRatio(Color a, Color b) {
  final l1 = _relativeLuminance(a);
  final l2 = _relativeLuminance(b);
  return (math.max(l1, l2) + 0.05) / (math.min(l1, l2) + 0.05);
}

EngineStatus _musicReady() => const EngineStatus(
  ready: true,
  modality: 'music',
  engineGeneration: 1,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-flash-v79:1',
  htpActive: true,
);

class _GatedHistoryBridge extends FakeVoicePlatformBridge {
  _GatedHistoryBridge({super.engineStatus});

  Completer<MusicSessionHistory>? historyGate;

  @override
  Future<MusicSessionHistory> musicGetSessionHistory() async {
    final gate = historyGate;
    if (gate != null && !gate.isCompleted) {
      return gate.future;
    }
    return musicSessionHistory;
  }
}

void main() {
  group('MultiWindowGenerationProgressTracker', () {
    test(
      'synthesizes exact weighted progress monotonically across alternating Win 0 -> Win 1 stages',
      () {
        final tracker = MultiWindowGenerationProgressTracker();
        final key = MultiWindowGenerationProgressTracker.buildTaskKey(
          stationId: 'lofi_piano',
          isLatePrebuffer: false,
          segmentId: 'seg_1',
        );

        expect(
          tracker.update(
            taskKey: key,
            stage: MusicGenStage.none,
            current: 0,
            total: 0,
          ),
          equals(0.0),
        );
        expect(tracker.encoded, isFalse);

        expect(
          tracker.update(
            taskKey: key,
            stage: MusicGenStage.encodingText,
            current: 0,
            total: 0,
          ),
          closeTo(0.03, 1e-9),
        );
        expect(
          tracker.update(
            taskKey: key,
            stage: MusicGenStage.composingLm,
            current: 50,
            total: 100,
          ),
          closeTo(0.305, 1e-9),
        );
        expect(
          tracker.update(
            taskKey: key,
            stage: MusicGenStage.renderingFlow,
            current: 6,
            total: 10,
          ),
          closeTo(0.395, 1e-9),
        );
        final w0Dec = tracker.update(
          taskKey: key,
          stage: MusicGenStage.decodingAudio,
          current: 4,
          total: 10,
        );
        expect(w0Dec, closeTo(0.503, 1e-9));

        // Win 1 rolls back to LM 10% -> high-water stays intact.
        expect(
          tracker.update(
            taskKey: key,
            stage: MusicGenStage.composingLm,
            current: 10,
            total: 100,
          ),
          equals(w0Dec),
        );
        expect(
          tracker.update(
            taskKey: key,
            stage: MusicGenStage.decodingAudio,
            current: 10,
            total: 10,
          ),
          closeTo(0.665, 1e-9),
        );
        expect(
          tracker.update(
            taskKey: key,
            stage: MusicGenStage.composingLm,
            current: 100,
            total: 100,
          ),
          closeTo(0.94, 1e-9),
        );
        expect(
          tracker.update(
            taskKey: key,
            stage: MusicGenStage.renderingFlow,
            current: 10,
            total: 10,
          ),
          closeTo(0.99, 1e-9),
        );
        expect(tracker.percentage, equals(99));
        expect(
          tracker.update(
            taskKey: key,
            stage: MusicGenStage.done,
            current: 10,
            total: 10,
          ),
          equals(1.0),
        );
      },
    );

    test(
      'uses bufferedMs/durationMs as monotonic floor capped at 0.99 and resets on taskKey change',
      () {
        final tracker = MultiWindowGenerationProgressTracker();
        final seg1 = MultiWindowGenerationProgressTracker.buildTaskKey(
          stationId: 'lofi_piano',
          isLatePrebuffer: false,
          segmentId: 'seg_1',
        );

        expect(
          tracker.update(
            taskKey: seg1,
            stage: MusicGenStage.composingLm,
            current: 10,
            total: 100,
            bufferedMs: 24000,
            durationMs: 30000,
          ),
          closeTo(0.80, 1e-9),
        );
        expect(
          tracker.update(
            taskKey: seg1,
            stage: MusicGenStage.renderingFlow,
            current: 2,
            total: 10,
            bufferedMs: 0,
            durationMs: 30000,
          ),
          closeTo(0.80, 1e-9),
        );
        expect(
          tracker.update(
            taskKey: seg1,
            stage: MusicGenStage.decodingAudio,
            current: 1,
            total: 10,
            bufferedMs: 32000,
            durationMs: 30000,
          ),
          closeTo(0.99, 1e-9),
        );

        final seg2 = MultiWindowGenerationProgressTracker.buildTaskKey(
          stationId: 'lofi_piano',
          isLatePrebuffer: false,
          segmentId: 'seg_2',
        );
        expect(
          tracker.update(
            taskKey: seg2,
            stage: MusicGenStage.composingLm,
            current: 0,
            total: 0,
          ),
          closeTo(0.03, 1e-9),
        );
      },
    );
  });

  group('Controller single source of truth', () {
    testWidgets(
      'tracks Win 0 -> Win 1 foreground generation monotonically, survives coalesced pause/resume during background prebuffer B, and keeps B at 100% during cached commit window',
      (tester) async {
        final bridge = _GatedHistoryBridge(engineStatus: _musicReady());
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        // 1. Start foreground cold generation A and push multi-window Win 0 -> Win 1 events.
        await ctrl.togglePlayPause();
        final segA = bridge.musicStartCalls.first.segmentId;
        final seedA = bridge.musicStartCalls.first.seed;

        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.generating,
            stage: MusicGenStage.composingLm,
            stageCurrent: 50,
            stageTotal: 100,
            segmentId: segA,
            presetId: 'lofi_piano',
            seed: seedA,
            npuReleased: true,
          ),
        );
        await tester.pump();
        expect(ctrl.generationProgress, closeTo(0.305, 1e-9));

        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.generating,
            stage: MusicGenStage.decodingAudio,
            stageCurrent: 4,
            stageTotal: 10,
            segmentId: segA,
            presetId: 'lofi_piano',
            seed: seedA,
            npuReleased: true,
          ),
        );
        await tester.pump();
        expect(ctrl.generationProgress, closeTo(0.413, 1e-9));

        // Win 1 rolls back to LM 10/100 -> controller stays strictly monotonic at 41.3%.
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.generating,
            stage: MusicGenStage.composingLm,
            stageCurrent: 10,
            stageTotal: 100,
            segmentId: segA,
            presetId: 'lofi_piano',
            seed: seedA,
            npuReleased: true,
          ),
        );
        await tester.pump();
        expect(ctrl.generationProgress, closeTo(0.413, 1e-9));

        // 2. A starts playing (stage: done) -> spawns background prebuffer job B.
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 4000,
            durationMs: 28000,
            seekableMs: 28000,
            segmentId: segA,
            presetId: 'lofi_piano',
            seed: seedA,
            npuReleased: true,
          ),
        );
        await tester.pump();
        expect(bridge.musicRenderToCacheCalls, isNotEmpty);
        final jobB = bridge.musicRenderToCacheCalls.first;
        final segB = jobB.segmentId;
        final jobIdB = jobB.jobId;

        // Advance B to 43% (LM 50/100 -> Flow 80/100 = 0.425).
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            productionJobEvent: true,
            productionJobId: jobIdB,
            productionJobState: 'generating',
            productionSessionEpoch: jobB.sessionEpoch,
            stage: MusicGenStage.composingLm,
            stageCurrent: 50,
            stageTotal: 100,
            segmentId: segB,
            presetId: 'lofi_piano',
          ),
        );
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            productionJobEvent: true,
            productionJobId: jobIdB,
            productionJobState: 'generating',
            productionSessionEpoch: jobB.sessionEpoch,
            stage: MusicGenStage.renderingFlow,
            stageCurrent: 80,
            stageTotal: 100,
            segmentId: segB,
            presetId: 'lofi_piano',
          ),
        );
        await tester.pump();
        expect(ctrl.prebufferProgress, closeTo(0.425, 1e-9));

        // 3. Coalesce directly: A ends (idle never rendered by UI), user pauses & resumes -> generating with A done!
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            stage: MusicGenStage.done,
            positionMs: 0,
            durationMs: 28000,
            segmentId: segA,
            presetId: 'lofi_piano',
            seed: seedA,
            npuReleased: true,
          ),
        );
        // Deliver idle event to controller WITHOUT rebuilding the UI (coalesced frame).
        await tester.pump();
        expect(ctrl.waitingForLatePrebuffer, isTrue);
        // Tap #1 pauses the late prebuffer wait; Tap #2 resumes into generating waiting for B.
        await ctrl.togglePlayPause();
        expect(ctrl.state, MusicPlaybackState.paused);
        await ctrl.togglePlayPause();
        expect(ctrl.state, MusicPlaybackState.generating);
        expect(ctrl.isWaitingBackgroundPrebuffer, isTrue);

        Widget buildCanvas() => _app(
          disableAnimations: true,
          home: Scaffold(
            body: InfinityFmCanvas(
              palette: ctrl.palette,
              viewState: InfinityFmViewState.fromController(ctrl),
              onOpenTune: () {},
              onFavorite: () {},
            ),
          ),
        );

        await tester.pumpWidget(buildCanvas());
        expect(
          tester
              .widget<BraunRadioTuneChoreography>(
                find.byType(BraunRadioTuneChoreography),
              )
              .startInBreathing,
          isTrue,
        );
        expect(find.textContaining('43%'), findsOneWidget);
        expect(find.textContaining('100%'), findsNothing);

        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            productionJobEvent: true,
            productionJobId: jobIdB,
            productionJobState: 'generating',
            productionSessionEpoch: jobB.sessionEpoch,
            stage: MusicGenStage.decodingAudio,
            stageCurrent: 65,
            stageTotal: 100,
            segmentId: segB,
            presetId: 'lofi_piano',
          ),
        );
        await tester.pump();
        await tester.pumpWidget(buildCanvas());
        expect(ctrl.prebufferProgress, closeTo(0.6005, 1e-9));
        expect(find.textContaining('60%'), findsOneWidget);

        // 4. B hits 'cached' commit window (musicGetSessionHistory held open):
        //    isWaitingBackgroundPrebuffer MUST stay true and prebufferProgress == 1.0!
        bridge.historyGate = Completer<MusicSessionHistory>();
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            productionJobEvent: true,
            productionJobId: jobIdB,
            productionJobState: 'cached',
            productionCacheCommitted: true,
            productionSessionEpoch: jobB.sessionEpoch,
            segmentId: segB,
            presetId: 'lofi_piano',
          ),
        );
        await tester.pump();
        expect(ctrl.isWaitingBackgroundPrebuffer, isTrue);
        expect(ctrl.prebufferProgress, equals(1.0));
        expect(ctrl.prebufferStage, MusicGenStage.none);

        await tester.pumpWidget(buildCanvas());
        expect(
          tester
              .widget<BraunRadioTuneChoreography>(
                find.byType(BraunRadioTuneChoreography),
              )
              .startInBreathing,
          isTrue,
        );
        expect(find.byKey(const Key('music_stage_stepper')), findsOneWidget);
        expect(find.textContaining('100%'), findsOneWidget);

        bridge.historyGate!.complete(const MusicSessionHistory());
        await tester.pump();
      },
    );
  });

  group('Slim progress strip, zero-skip UI, contrast & narrow layout', () {
    testWidgets(
      'never renders skip button, displays single-source generationProgress faithfully, and hides crystal bar',
      (tester) async {
        final station = FmStation.byId('lofi_piano');
        await tester.pumpWidget(
          _app(
            disableAnimations: true,
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: station.palette,
                viewState: InfinityFmViewState(
                  station: station,
                  tune: MusicTuneConfig(presetId: station.id),
                  state: MusicPlaybackState.generating,
                  segmentId: 'seg_mw_1',
                  stage: MusicGenStage.composingLm,
                  stageCurrent: 10,
                  stageTotal: 100,
                  generationProgress: 0.413,
                  positionMs: 0,
                ),
                previousFrequencyMhz: 91.8,
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);
        expect(
          find.byKey(const Key('radio_tuning_write_song_btn')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('radio_tuning_progress_bar')),
          findsOneWidget,
        );
        expect(find.byType(BraunSignalTriad), findsOneWidget);
        expect(find.byType(BraunCrystalProgressBar), findsNothing);
        expect(
          tester
              .widget<Text>(find.byKey(const Key('radio_tuning_progress_pct')))
              .data,
          '41%',
        );
        expect(find.text('编曲'), findsOneWidget);

        final fill = tester.widget<FractionallySizedBox>(
          find.descendant(
            of: find.byKey(const Key('radio_tuning_progress_bar')),
            matching: find.byType(FractionallySizedBox),
          ),
        );
        expect(fill.widthFactor, closeTo(0.413, 1e-6));
      },
    );

    test('progress fill vs alpha-composited track contrast >= 3.0:1 across all 8 palettes x 3 surface stops', () {
      for (final pal in MorandiPalette.allPalettes) {
        final track = BraunRadioTuneChoreography.progressTrackColorFor(pal);
        for (final stop in [
          ('surfaceTop', pal.surfaceTop),
          ('surfaceMid', pal.surfaceMid),
          ('surfaceBottom', pal.surfaceBottom),
        ]) {
          final compositedTrack = _alphaComposite(track, stop.$2);
          final ratio = _contrastRatio(pal.accent, compositedTrack);
          expect(
            ratio,
            greaterThanOrEqualTo(3.0),
            reason:
                '${pal.key} on ${stop.$1} fill/track contrast $ratio < 3.0',
          );
        }
      }
    });

    testWidgets(
      '320dp @ 1.35x across zh/en/es/th, dark/light palettes, and all stages renders with zero overflow',
      (tester) async {
        tester.view.physicalSize = const Size(640, 1280);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.reset);

        final errors = <FlutterErrorDetails>[];
        final prevOnError = FlutterError.onError;
        FlutterError.onError = errors.add;
        addTearDown(() => FlutterError.onError = prevOnError);

        for (final stationId in const [
          'morning_folk',
          'focus_ambient',
          'lofi_piano',
        ]) {
          final station = FmStation.byId(stationId);
          for (final locale in const [
            Locale('zh'),
            Locale('en'),
            Locale('es'),
            Locale('th'),
          ]) {
            for (final stage in const [
              MusicGenStage.composingLm,
              MusicGenStage.renderingFlow,
              MusicGenStage.decodingAudio,
            ]) {
              await tester.pumpWidget(
                _app(
                  locale: locale,
                  disableAnimations: true,
                  textScale: 1.35,
                  home: Scaffold(
                    backgroundColor: station.palette.surfaceBottom,
                    body: InfinityFmCanvas(
                      palette: station.palette,
                      viewState: InfinityFmViewState(
                        station: station,
                        tune: MusicTuneConfig(presetId: station.id),
                        state: MusicPlaybackState.generating,
                        segmentId:
                            'seg_${stationId}_${locale.languageCode}_${stage.name}',
                        stage: stage,
                        generationProgress: 0.65,
                        positionMs: 0,
                      ),
                      onOpenTune: () {},
                      onFavorite: () {},
                    ),
                  ),
                ),
              );
              await tester.pump();
              expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);
              expect(
                find.byKey(const Key('radio_tuning_write_song_btn')),
                findsNothing,
              );
              expect(
                find.byKey(const Key('radio_tuning_progress_bar')),
                findsOneWidget,
              );
              expect(
                find.byKey(const Key('radio_tuning_progress_pct')),
                findsOneWidget,
              );
            }
          }
        }

        expect(errors, isEmpty);
      },
    );
  });

  group('Pure 18s balanced 3-act choreography & throttle guards', () {
    test('uses pure 18s timeline / 3.6s breathe and continuous 2pi carrier wrap', () {
      expect(
        BraunRadioTuneChoreography.cycleDuration,
        equals(const Duration(milliseconds: 18000)),
      );
      expect(BraunRadioTuneChoreography.breathePeriodMs, equals(3600));

      for (final pal in [
        MorandiPalette.slateMist,
        MorandiPalette.celadonPorcelain,
      ]) {
        for (final t in [0.0, 0.15, 0.30, 0.38, 0.55, 0.68, 0.90, 1.0]) {
          final painter = BraunRadioTuneChoreographyPainter(
            palette: pal,
            fromFrequencyMhz: 88.4,
            targetFrequencyMhz: 102.0,
            staticProgress: t,
            staticBreathePhase: t >= 0.36 ? 1.2 : 0.0,
          );
          final recorder = ui.PictureRecorder();
          painter.paint(Canvas(recorder), const Size(320, 156));
          recorder.endRecording().dispose();
        }
      }

      final yAt0 = BraunRadioTuneChoreographyPainter.sampleCarrierYForTest(
        t: 0.40,
        breathePhase: 0.0,
        staticAmount: 0.85,
      );
      final yAtTwoPi = BraunRadioTuneChoreographyPainter.sampleCarrierYForTest(
        t: 0.40,
        breathePhase: math.pi * 2.0,
        staticAmount: 0.85,
      );
      var maxDiff = 0.0;
      for (var i = 0; i < yAt0.length; i++) {
        final d = (yAt0[i] - yAtTwoPi[i]).abs();
        if (d > maxDiff) maxDiff = d;
      }
      expect(maxDiff, lessThan(1e-6));
    });

    testWidgets(
      'timeline is decoupled from generationProgress (exact 18s split), resets on sessionKey change, and stops at 0fps on active=false / disableAnimations',
      (tester) async {
        Widget build({
          required String sessionKey,
          required double progress,
          bool active = true,
          bool disableAnimations = false,
        }) => _app(
          disableAnimations: disableAnimations,
          home: Scaffold(
            body: BraunRadioTuneChoreography(
              palette: MorandiPalette.slateMist,
              fromFrequencyMhz: 88.4,
              targetFrequencyMhz: 95.2,
              sessionKey: sessionKey,
              active: active,
              generationProgress: progress,
            ),
          ),
        );

        await tester.pumpWidget(build(sessionKey: 'seg_A', progress: 0.03));
        final state = tester.state<BraunRadioTuneChoreographyState>(
          find.byType(BraunRadioTuneChoreography),
        );
        expect(state.isTicking, isTrue);

        // At 6s, 9s, 18s progress matches pure 18s timeline regardless of generationProgress.
        state.handleTickForTest(const Duration(milliseconds: 6000));
        expect(state.currentProgress, closeTo(6 / 18, 1e-6));

        final countBefore = state.repaintCount;
        await tester.pumpWidget(build(sessionKey: 'seg_A', progress: 0.90));
        expect(state.repaintCount, equals(countBefore));
        expect(state.currentProgress, closeTo(6 / 18, 1e-6));

        state.handleTickForTest(const Duration(milliseconds: 9000));
        expect(state.currentProgress, closeTo(0.5, 1e-6));
        state.handleTickForTest(const Duration(milliseconds: 18000));
        expect(state.currentProgress, equals(1.0));

        // New sessionKey resets back to Act I (0.0).
        await tester.pumpWidget(build(sessionKey: 'seg_B', progress: 0.10));
        expect(state.currentProgress, equals(0.0));
        expect(state.repaintCount, equals(0));

        // 0/16/64ms blocked by 0us baseline; 70ms admitted.
        state.handleTickForTest(Duration.zero);
        state.handleTickForTest(const Duration(milliseconds: 16));
        state.handleTickForTest(const Duration(milliseconds: 64));
        expect(state.repaintCount, equals(0));
        state.handleTickForTest(const Duration(milliseconds: 70));
        expect(state.repaintCount, equals(1));

        // active=false -> 0 fps; disableAnimations=true -> 0 fps.
        await tester.pumpWidget(
          build(sessionKey: 'seg_B', progress: 0.10, active: false),
        );
        expect(state.isTicking, isFalse);

        await tester.pumpWidget(
          build(sessionKey: 'seg_B', progress: 0.10, disableAnimations: true),
        );
        expect(state.isTicking, isFalse);
        expect(state.currentProgress, equals(1.0));
      },
    );

    testWidgets(
      'same-polarity dark -> dark cold switch in BraunVoiceHome snaps palette immediately and obeys >=70ms paint gaps from t=0',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(engineStatus: _musicReady());
        final lang = AppLanguageController(AppLanguage.zh);
        bridge.musicFavorites = [
          const MusicFavorite(
            id: 'fav_lofi_seed',
            title: 'Lofi Seed',
            presetId: 'lofi_piano',
            seed: 101,
            bpm: 84,
            caption: 'lofi piano',
            durationMs: 28000,
            sizeBytes: 1024,
            createdAtMs: 1700000000000,
          ),
        ];

        await tester.pumpWidget(
          _app(
            home: AppLanguageScope(
              controller: lang,
              child: BraunVoiceHome(bridge: bridge),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('music_tune_btn')));
        await tester.pumpAndSettle();

        final applyBtn = find.byKey(const Key('radio_tune_apply_btn'));
        final ruler = tester.widget<BraunStationWheel>(
          find.byKey(const Key('radio_fm_ruler')),
        );
        ruler.onSelectStation!(FmStation.byId('city_pop'));
        await tester.pumpAndSettle();

        BraunRadioTuneChoreographyPainter.debugPaintCount = 0;
        addTearDown(() => BraunRadioTuneChoreographyPainter.debugPaintCount = 0);
        await tester.tap(applyBtn);
        await tester.pump();

        expect(find.byType(BraunRadioTuneChoreography), findsOneWidget);
        final scope = tester.widget<PaletteTransitionScope>(
          find.byType(PaletteTransitionScope),
        );
        expect(scope.instant, isTrue);

        final paintTimesMs = <int>[0];
        var prevCount = BraunRadioTuneChoreographyPainter.debugPaintCount;
        expect(prevCount, greaterThanOrEqualTo(1));

        for (var elapsed = 16; elapsed <= 500; elapsed += 16) {
          await tester.pump(const Duration(milliseconds: 16));
          final currentCount = BraunRadioTuneChoreographyPainter.debugPaintCount;
          if (currentCount > prevCount) {
            paintTimesMs.add(elapsed);
            prevCount = currentCount;
          }
        }

        expect(paintTimesMs.length, greaterThanOrEqualTo(2));
        for (var i = 1; i < paintTimesMs.length; i++) {
          final gapMs = paintTimesMs[i] - paintTimesMs[i - 1];
          expect(
            gapMs,
            greaterThanOrEqualTo(70),
            reason:
                'Paint gap #$i was ${gapMs}ms (${paintTimesMs[i - 1]} -> ${paintTimesMs[i]}), all=$paintTimesMs',
          );
        }

        await tester.tap(find.byKey(const Key('music_play_btn')));
        await tester.pump();
        expect(find.byType(BraunRadioTuneChoreography), findsNothing);
      },
    );
  });
}
