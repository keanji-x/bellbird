import 'package:bellbird/core/design/braun_play_button.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_localizations.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

EngineStatus _musicReadyStatus() => const EngineStatus(
  ready: true,
  modelName: 'music-test.qtts',
  htpActive: true,
  modality: 'music',
);

Widget _wrap({
  required Widget child,
  Locale locale = const Locale('en'),
  double width = 360,
  double textScale = 1.0,
}) => MaterialApp(
  locale: locale,
  supportedLocales: AppLocalizations.supportedLocales,
  localizationsDelegates: AppLocalizations.localizationsDelegates,
  home: MediaQuery(
    data: MediaQueryData(
      size: Size(width, 720),
      textScaler: TextScaler.linear(textScale),
    ),
    child: SizedBox(width: width, height: 720, child: Scaffold(body: child)),
  ),
);

void main() {
  group('Wave 4 Rolling continuous timecode & Up Next', () {
    test('accumulates timecode across 3 rolling segments and resets on switch/skip/stop/mode off', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus());
      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();

      await ctrl.applyTune(
        ctrl.tune.copyWith(rollingContinuation: true),
        startImmediately: true,
      );
      final seg1 = fake.musicStartCalls.last.segmentId;
      expect(ctrl.rollingAccumulatedMs, 0);
      expect(ctrl.rollingSegmentCount, 1);

      // Segment 1 plays up to 28.16s and releases NPU -> prebuffers seg2 in same rolling session.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg1,
          positionMs: 28160,
          durationMs: 28160,
          seekableMs: 28160,
          npuReleased: true,
          eventSeq: 1,
        ),
      );
      await pumpEventQueue();
      expect(fake.musicRenderToCacheCalls, isNotEmpty);
      final job2 = fake.musicRenderToCacheCalls.last;
      final seg2 = job2.segmentId;
      expect(ctrl.rollingAccumulatedMs, 0);
      expect(ctrl.rollingSegmentCount, 1);

      // Job 2 finishes committing to disk cache, then Segment 2 plays seamlessly.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: job2.jobId,
          segmentId: seg2,
          presetId: job2.presetId,
          seed: job2.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: job2.sessionEpoch,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg2,
          handoffTargetSegmentId: seg2,
          positionMs: 0,
          durationMs: 28160,
          seekableMs: 28160,
          eventSeq: 2,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.rollingAccumulatedMs, 28160);
      expect(ctrl.rollingSegmentCount, 2);

      // Segment 2 plays to 28160ms and renders seg3 in async queue.
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg2,
          positionMs: 28160,
          durationMs: 28160,
          seekableMs: 28160,
          npuReleased: true,
          eventSeq: 3,
        ),
      );
      await pumpEventQueue();
      final job3 = fake.musicRenderToCacheCalls.last;
      final seg3 = job3.segmentId;
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          productionJobEvent: true,
          productionJobId: job3.jobId,
          segmentId: seg3,
          presetId: job3.presetId,
          seed: job3.seed,
          productionJobState: 'cached',
          productionCacheCommitted: true,
          productionSessionEpoch: job3.sessionEpoch,
        ),
      );
      fake.emitMusicEvent(
        MusicPlaybackEvent(
          state: MusicPlaybackState.playing,
          segmentId: seg3,
          handoffTargetSegmentId: seg3,
          positionMs: 12000,
          durationMs: 28160,
          seekableMs: 28160,
          eventSeq: 4,
        ),
      );
      await pumpEventQueue();
      expect(ctrl.rollingAccumulatedMs, 56320);
      expect(ctrl.rollingSegmentCount, 3);
      expect(ctrl.rollingAccumulatedMs + ctrl.positionMs, 68320);

      // Manual skip resets accumulated timecode and segment count.
      await ctrl.skipNext();
      expect(ctrl.rollingAccumulatedMs, 0);
      expect(ctrl.rollingSegmentCount, 1);

      // Switching station resets counters.
      await ctrl.selectPreset('city_pop');
      expect(ctrl.rollingAccumulatedMs, 0);
      expect(ctrl.rollingSegmentCount, 1);

      // Turning rolling off clears counters completely.
      await ctrl.applyTune(
        ctrl.tune.copyWith(rollingContinuation: false),
        startImmediately: true,
      );
      expect(ctrl.rollingAccumulatedMs, 0);
      expect(ctrl.rollingSegmentCount, 0);

      // Stop clears everything cleanly.
      await ctrl.stop();
      expect(ctrl.rollingAccumulatedMs, 0);
      expect(ctrl.rollingSegmentCount, 0);
      ctrl.dispose();
    });

    testWidgets('renders continuous MM:SS ∞ timecode (02:14 ∞) and extended count when > 1', (tester) async {
      final viewState = InfinityFmViewState(
        station: FmStation.defaultStations.first,
        tune: const MusicTuneConfig(rollingContinuation: true),
        state: MusicPlaybackState.playing,
        rollingContinuation: true,
        rollingAccumulatedMs: 120000, // 02:00
        rollingSegmentCount: 5,
        positionMs: 14000, // +00:14 => 02:14 ∞
        durationMs: 28160,
        seekableMs: 28160,
      );
      await tester.pumpWidget(
        _wrap(
          locale: const Locale('zh'),
          child: InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: viewState,
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      expect(find.text('02:14 ∞'), findsOneWidget);
      expect(find.byKey(const Key('music_rolling_extended_text')), findsOneWidget);
      expect(find.text('已无缝延展 5 段'), findsOneWidget);

      // P2-3: Pure Replay ready (no bufferedNext / no prebuffering) shows ♥ / ↺ source badge.
      await tester.pumpWidget(
        _wrap(
          locale: const Locale('zh'),
          child: InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(),
              state: MusicPlaybackState.playing,
              bufferedNext: false,
              prebuffering: false,
              stagedReplayReady: true,
              upNextSource: 'cached',
              positionMs: 8000,
              durationMs: 29440,
              seekableMs: 29440,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      expect(find.byKey(const Key('music_up_next_source_badge')), findsOneWidget);
      expect(find.text('↺'), findsOneWidget);

      // Single rolling segment hides extended badge.
      await tester.pumpWidget(
        _wrap(
          locale: const Locale('zh'),
          child: InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(rollingContinuation: true),
              state: MusicPlaybackState.playing,
              rollingContinuation: true,
              rollingAccumulatedMs: 0,
              rollingSegmentCount: 1,
              positionMs: 8000,
              durationMs: 28160,
              seekableMs: 28160,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      expect(find.text('00:08 ∞'), findsOneWidget);
      expect(find.byKey(const Key('music_rolling_extended_text')), findsNothing);
    });

    testWidgets('Up Next shows preparing progress, ready >=48dp tappable chip calls onSkip, and respects banner precedence', (tester) async {
      // 1. Prebuffering progress text.
      await tester.pumpWidget(
        _wrap(
          locale: const Locale('zh'),
          child: InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(),
              state: MusicPlaybackState.playing,
              prebuffering: true,
              bufferedNext: false,
              prebufferStage: MusicGenStage.renderingFlow,
              prebufferStageCurrent: 68,
              prebufferStageTotal: 100,
              positionMs: 12000,
              durationMs: 28160,
              seekableMs: 28160,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      expect(find.byKey(const Key('music_up_next_preparing_text')), findsOneWidget);
      expect(find.text('正在编曲下一首 · 68%'), findsOneWidget);
      expect(find.byKey(const Key('music_up_next_ready_btn')), findsNothing);

      // 2. Ready tappable chip is >=48dp tall and invokes onSkip.
      var skipped = 0;
      await tester.pumpWidget(
        _wrap(
          locale: const Locale('zh'),
          child: InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(),
              state: MusicPlaybackState.playing,
              bufferedNext: true,
              bufferedMs: 28000,
              positionMs: 14000,
              durationMs: 28160,
              seekableMs: 28160,
            ),
            onOpenTune: () {},
            onFavorite: () {},
            onSkip: () => skipped++,
          ),
        ),
      );
      final readyBtn = find.byKey(const Key('music_up_next_ready_btn'));
      expect(readyBtn, findsOneWidget);
      expect(tester.getSize(readyBtn).height, greaterThanOrEqualTo(48.0));
      await tester.tap(readyBtn);
      await tester.pump();
      expect(skipped, 1);

      // 3. Saved banner takes precedence over Up Next ready chip.
      await tester.pumpWidget(
        _wrap(
          locale: const Locale('zh'),
          child: InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(),
              state: MusicPlaybackState.playing,
              bufferedNext: true,
              savedBannerActive: true,
              positionMs: 14000,
              durationMs: 28160,
              seekableMs: 28160,
            ),
            onOpenTune: () {},
            onFavorite: () {},
            onSkip: () => skipped++,
          ),
        ),
      );
      expect(find.byKey(const Key('music_saved_banner')), findsOneWidget);
      expect(find.byKey(const Key('music_up_next_ready_btn')), findsNothing);

      // 4. Playing favorite suppresses Up Next chip.
      await tester.pumpWidget(
        _wrap(
          locale: const Locale('zh'),
          child: InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(),
              state: MusicPlaybackState.playing,
              bufferedNext: true,
              playingFavoriteId: 'fav_1',
              positionMs: 5000,
              durationMs: 28160,
              seekableMs: 28160,
            ),
            onOpenTune: () {},
            onFavorite: () {},
            onSkip: () => skipped++,
          ),
        ),
      );
      expect(find.byKey(const Key('music_up_next_ready_btn')), findsNothing);
    });

    testWidgets('zero overflow at 320dp & 360dp across 4 locales at 1.35x in rolling+UpNext states and preserves bare 48px play with animation-free wave', (tester) async {
      addTearDown(tester.view.reset);

      final rollingReady = InfinityFmViewState(
        station: FmStation.defaultStations.first,
        tune: const MusicTuneConfig(rollingContinuation: true),
        state: MusicPlaybackState.playing,
        rollingContinuation: true,
        rollingAccumulatedMs: 112000,
        rollingSegmentCount: 4,
        bufferedNext: true,
        bufferedMs: 28000,
        positionMs: 22000,
        durationMs: 28160,
        seekableMs: 28160,
      );
      final radioPreparing = InfinityFmViewState(
        station: FmStation.defaultStations.first,
        tune: const MusicTuneConfig(),
        state: MusicPlaybackState.playing,
        prebuffering: true,
        prebufferStage: MusicGenStage.decodingAudio,
        prebufferStageCurrent: 45,
        prebufferStageTotal: 100,
        positionMs: 10000,
        durationMs: 28160,
        seekableMs: 28160,
      );

      for (final vs in [rollingReady, radioPreparing]) {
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
                        viewState: vs,
                        onOpenTune: () {},
                        onFavorite: () {},
                        onSkip: () {},
                      ),
                    ),
                    InfinityFmControls(
                      palette: MorandiPalette.slateMist,
                      compact: false,
                      viewState: vs,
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
            expect(
              tester.takeException(),
              isNull,
              reason: 'locale=$locale width=$width buffered=${vs.bufferedNext}',
            );
            final strings = AppStrings.of(tester.element(find.byType(InfinityFmCanvas)));
            expect(strings.radioUpNextReadyTap, isNotEmpty);
            // Verify bare 48px primary button remains uncircled.
            final primaryKeyFinder = find.byWidgetPredicate(
              (w) => w is TransportKey && w.primary,
            );
            expect(primaryKeyFinder, findsOneWidget);
            final icon = tester.widget<Icon>(
              find.descendant(of: primaryKeyFinder, matching: find.byType(Icon)),
            );
            expect(icon.size, 48.0);
          }
        }
      }
    });

    test('P1-2/P1-3: recreated controller restores native rollingAccumulatedMs & rollingSegmentIndex with zero double-count', () async {
      final fake = FakeVoicePlatformBridge(engineStatus: _musicReadyStatus());
      fake.musicState = MusicPlaybackEvent.fromMap(const {
        'state': 'playing',
        'segmentId': 'seg_r3',
        'presetId': 'lofi_piano',
        'positionMs': 8400,
        'durationMs': 28160,
        'seekableMs': 28160,
        'rollingSessionId': 'roll_native_99',
        'rollingAccumulatedMs': 55920, // 2 x (28160 - 200)
        'rollingSegmentIndex': 3,
        'eventSeq': 10,
      });

      final ctrl = MusicRadioController(bridge: fake);
      await ctrl.activate();

      // Exact restoration including tune.rollingContinuation = true!
      expect(ctrl.tune.rollingContinuation, isTrue);
      expect(ctrl.rollingSessionId, 'roll_native_99');
      expect(ctrl.rollingAccumulatedMs, 55920);
      expect(ctrl.rollingSegmentCount, 3);
      expect(ctrl.positionMs, 8400);

      // Subsequent native heartbeat for seg_r3 never drifts or double-counts.
      fake.emitMusicEvent(
        MusicPlaybackEvent.fromMap(const {
          'state': 'playing',
          'segmentId': 'seg_r3',
          'presetId': 'lofi_piano',
          'positionMs': 12000,
          'durationMs': 28160,
          'seekableMs': 28160,
          'rollingSessionId': 'roll_native_99',
          'rollingAccumulatedMs': 55920,
          'rollingSegmentIndex': 3,
          'eventSeq': 11,
        }),
      );
      await pumpEventQueue();
      expect(ctrl.rollingAccumulatedMs, 55920);
      expect(ctrl.rollingSegmentCount, 3);

      // Seamless transition to seg_r4 uses native exact value (zero double-count!).
      fake.emitMusicEvent(
        MusicPlaybackEvent.fromMap(const {
          'state': 'playing',
          'segmentId': 'seg_r4',
          'presetId': 'lofi_piano',
          'positionMs': 0,
          'durationMs': 28160,
          'seekableMs': 28160,
          'rollingSessionId': 'roll_native_99',
          'rollingAccumulatedMs': 83880, // 3 x (28160 - 200)
          'rollingSegmentIndex': 4,
          'eventSeq': 12,
        }),
      );
      await pumpEventQueue();
      expect(ctrl.rollingAccumulatedMs, 83880);
      expect(ctrl.rollingSegmentCount, 4);
      expect(ctrl.positionMs, 0);

      // Native stop/clear snapshot resets rolling session & counters cleanly.
      fake.emitMusicEvent(
        MusicPlaybackEvent.fromMap(const {
          'state': 'idle',
          'segmentId': 'seg_r4',
          'remoteAction': 'stop',
          'remoteHandled': true,
          'remoteActionSeq': 1,
          'rollingSessionId': '',
          'rollingAccumulatedMs': 0,
          'rollingSegmentIndex': 0,
          'eventSeq': 13,
        }),
      );
      await pumpEventQueue();
      expect(ctrl.rollingSessionId, isNull);
      expect(ctrl.rollingAccumulatedMs, 0);
      expect(ctrl.rollingSegmentCount, 0);
      ctrl.dispose();
    });

    testWidgets('R3 P2: rolling timecode stays steady at 00:56 ∞ during waitingForLatePrebuffer and isPromotedBuffering without flashing 00:00', (tester) async {
      // 1. Late prebuffer wait (state == idle, waitingForLatePrebuffer == true, positionMs == 0).
      await tester.pumpWidget(
        _wrap(
          locale: const Locale('zh'),
          child: InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(rollingContinuation: true),
              state: MusicPlaybackState.idle,
              waitingForLatePrebuffer: true,
              rollingContinuation: true,
              rollingAccumulatedMs: 56000,
              rollingSegmentCount: 3,
              positionMs: 0,
              durationMs: 28160,
              seekableMs: 0,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      expect(find.text('00:56 ∞'), findsOneWidget);
      expect(find.text('00:00'), findsNothing);

      // 2. Promoted buffering wait (state == generating, isPromotedBuffering == true, positionMs == 0).
      await tester.pumpWidget(
        _wrap(
          locale: const Locale('zh'),
          child: InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(rollingContinuation: true),
              state: MusicPlaybackState.generating,
              isPromotedBuffering: true,
              stage: MusicGenStage.decodingAudio,
              rollingContinuation: true,
              rollingAccumulatedMs: 56000,
              rollingSegmentCount: 3,
              positionMs: 0,
              durationMs: 28160,
              seekableMs: 0,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      expect(find.text('00:56 ∞'), findsOneWidget);
      expect(find.text('00:00'), findsNothing);

      // 3. Resume candidate must NOT mask rolling late-prebuffer wait.
      await tester.pumpWidget(
        _wrap(
          locale: const Locale('zh'),
          child: InfinityFmCanvas(
            palette: MorandiPalette.slateMist,
            viewState: InfinityFmViewState(
              station: FmStation.defaultStations.first,
              tune: const MusicTuneConfig(rollingContinuation: true),
              state: MusicPlaybackState.idle,
              waitingForLatePrebuffer: true,
              resumeCandidate: const MusicCachedTrack(
                id: 'cached_1',
                title: 'Old Track',
                presetId: 'lofi_piano',
                seed: 1,
                caption: 'warm piano',
                durationMs: 28160,
                sizeBytes: 5406720,
                createdAtMs: 1000,
              ),
              rollingContinuation: true,
              rollingAccumulatedMs: 56000,
              rollingSegmentCount: 3,
              positionMs: 0,
              durationMs: 28160,
              seekableMs: 0,
            ),
            onOpenTune: () {},
            onFavorite: () {},
          ),
        ),
      );
      expect(find.text('00:56 ∞'), findsOneWidget);
      expect(find.byKey(const Key('music_resume_hint')), findsNothing);
    });

  });
}
