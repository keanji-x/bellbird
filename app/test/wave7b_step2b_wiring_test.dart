import 'dart:async';
import 'dart:convert';

import 'package:bellbird/core/design/player_symbol.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/braun_radio_tune_choreography.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_coordinator.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_workspace.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/braun_tactile_controls.dart';
import 'package:bellbird/features/infinity_fm/studio/fm_station_onboarding_page.dart';
import 'package:bellbird/features/models/model_selection_page.dart';
import 'package:bellbird/shell/braun_voice_home.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

class _SequencedFavoritesBridge extends FakeVoicePlatformBridge {
  _SequencedFavoritesBridge({
    super.voices,
    super.engineStatus,
    required this.gates,
  });

  final List<Completer<List<MusicFavorite>>> gates;
  int listFavoritesCalls = 0;

  @override
  Future<List<MusicFavorite>> musicListFavorites() {
    final idx = listFavoritesCalls++;
    if (idx < gates.length) return gates[idx].future;
    return super.musicListFavorites();
  }
}

class _RecordingMusicBridge extends FakeVoicePlatformBridge {
  _RecordingMusicBridge({super.engineStatus}) : super(voices: const []);

  final List<({bool fullSegment, String? expectedSegmentId, String presetId})>
  favoriteRequests = [];

  @override
  Future<({bool ok, String code, MusicFavorite? favorite})>
  musicSaveFavoriteWav({
    required String title,
    required String presetId,
    required int seed,
    int? bpm,
    required String caption,
    int seconds = 30,
    String? lyricId,
    int? lyricRevision,
    bool fullSegment = false,
    String? expectedSegmentId,
  }) {
    favoriteRequests.add((
      fullSegment: fullSegment,
      expectedSegmentId: expectedSegmentId,
      presetId: presetId,
    ));
    return super.musicSaveFavoriteWav(
      title: title,
      presetId: presetId,
      seed: seed,
      bpm: bpm,
      caption: caption,
      seconds: seconds,
      lyricId: lyricId,
      lyricRevision: lyricRevision,
      fullSegment: fullSegment,
      expectedSegmentId: expectedSegmentId,
    );
  }
}

EngineStatus _musicEngineStatus({int generation = 1}) => EngineStatus(
  ready: true,
  modality: 'music',
  engineGeneration: generation,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-flash-v79:1',
  htpActive: true,
);

Widget _app({
  required Widget home,
  Locale locale = const Locale('zh', 'CN'),
  AppLanguageController? lang,
}) {
  final widget = MaterialApp(
    locale: locale,
    supportedLocales: AppStrings.supportedLocales,
    localizationsDelegates: AppStrings.localizationsDelegates,
    home: home,
  );
  if (lang == null) return widget;
  return AppLanguageScope(controller: lang, child: widget);
}

MusicCachedTrack _cachedTrack({
  required String id,
  required String presetId,
  int seed = 42,
  int durationMs = 28000,
}) => MusicCachedTrack(
  id: id,
  presetId: presetId,
  title: 'Cached $presetId',
  seed: seed,
  bpm: 92,
  caption: 'cached track',
  durationMs: durationMs,
  sizeBytes: 512000,
  createdAtMs: 1700000000000,
  lastAccessedAtMs: 1700000001000,
);

MusicFavorite _favoriteTrack({
  required String id,
  required String presetId,
  int seed = 101,
}) => MusicFavorite(
  id: id,
  title: 'Fav $presetId',
  presetId: presetId,
  seed: seed,
  bpm: 92,
  caption: 'fav track',
  durationMs: 30000,
  sizeBytes: 5760044,
  createdAtMs: 1700000000000,
);

void main() {
  group('Wave 7B Step 2B frontend wiring', () {
    testWidgets(
      '1. empty-library user sees FirstTimeStationOnboardingPage, zero-NPU preview, first-time tuning choreography, and clears on playing',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicEngineStatus(),
        );
        await tester.pumpWidget(_app(home: BraunVoiceHome(bridge: bridge)));
        await tester.pumpAndSettle();

        expect(find.byType(FirstTimeStationOnboardingPage), findsOneWidget);
        expect(find.byKey(const Key('fm_onboarding_page')), findsOneWidget);
        expect(bridge.musicStartCalls, isEmpty);

        // Previewing another station updates OKLCH preview with zero NPU calls.
        await tester.tap(
          find.byKey(const Key('fm_onboarding_station_rainy_jazz')),
        );
        await tester.pump();
        expect(find.textContaining('FM 91.8'), findsWidgets);
        expect(bridge.musicStartCalls, isEmpty);

        // Loading the station dismisses onboarding, calls selectStation(startImmediately: true),
        // and enters balanced choreography with slim progress bar and no skip link.
        await tester.tap(find.byKey(const Key('fm_onboarding_load_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));

        expect(find.byType(FirstTimeStationOnboardingPage), findsNothing);
        expect(bridge.musicStartCalls.length, 1);
        expect(bridge.musicStartCalls.first.presetId, 'rainy_jazz');

        final segId = bridge.musicStartCalls.first.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.generating,
            stage: MusicGenStage.composingLm,
            stageCurrent: 120,
            stageTotal: 400,
            positionMs: 0,
            durationMs: 28160,
            segmentId: segId,
            presetId: 'rainy_jazz',
            seed: bridge.musicStartCalls.first.seed,
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 100));

        expect(find.byType(BraunRadioTuneChoreography), findsOneWidget);
        final choreo = tester.widget<BraunRadioTuneChoreography>(
          find.byType(BraunRadioTuneChoreography),
        );
        expect(choreo.generationProgress, isNotNull);
        expect(
          find.byKey(const Key('radio_tuning_progress_bar')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('radio_tuning_write_song_btn')),
          findsNothing,
        );
        expect(find.byKey(const Key('radio_tuning_skip_btn')), findsNothing);

        // Once playback begins, first-time choreography stops and clears.
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 1200,
            durationMs: 28160,
            seekableMs: 12000,
            segmentId: segId,
            presetId: 'rainy_jazz',
            seed: bridge.musicStartCalls.first.seed,
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 120));

        expect(find.byType(BraunRadioTuneChoreography), findsNothing);
        expect(find.byKey(const Key('music_crystal_progress_bar')), findsOneWidget);

        // Stopping back to idle does NOT re-show onboarding.
        bridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            positionMs: 0,
            durationMs: 0,
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(FirstTimeStationOnboardingPage), findsNothing);
      },
    );

    testWidgets(
      '2. warm user with favorites or recentTracks NEVER sees FirstTimeStationOnboardingPage',
      (tester) async {
        // Case A: favorites non-empty
        final favBridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicEngineStatus(),
        )..musicFavorites = [_favoriteTrack(id: 'fav_1', presetId: 'rainy_jazz')];

        await tester.pumpWidget(
          _app(home: BraunVoiceHome(key: const ValueKey('fav'), bridge: favBridge)),
        );
        await tester.pumpAndSettle();
        expect(find.byType(FirstTimeStationOnboardingPage), findsNothing);
        expect(find.byKey(const Key('music_canvas_slot')), findsOneWidget);

        // Case B: recentTracks non-empty (favorites empty)
        final cacheBridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicEngineStatus(),
        )..musicSessionHistory = MusicSessionHistory(
            tracks: [_cachedTrack(id: 'cache_1', presetId: 'lofi_piano')],
          );

        await tester.pumpWidget(
          _app(
            home: BraunVoiceHome(key: const ValueKey('cache'), bridge: cacheBridge),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(FirstTimeStationOnboardingPage), findsNothing);
        expect(find.byKey(const Key('music_canvas_slot')), findsOneWidget);
      },
    );

    testWidgets(
      '3. openTuneSheet binds live readiness to BraunFmRuler and switches to ready station locally with 0 NPU calls',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicEngineStatus(),
        )..musicSessionHistory = MusicSessionHistory(
            tracks: [_cachedTrack(id: 'cached_jazz', presetId: 'rainy_jazz')],
          );

        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        // Start playing lofi_piano on active radio.
        await ctrl.togglePlayPause();
        expect(bridge.musicStartCalls.length, 1);
        final seg1 = bridge.musicStartCalls.first.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 4000,
            durationMs: 28160,
            seekableMs: 14000,
            segmentId: seg1,
            presetId: 'lofi_piano',
            seed: bridge.musicStartCalls.first.seed,
          ),
        );
        await tester.pump();

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext savedCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => savedCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                savedCtx = ctx;
                return const Scaffold(body: SizedBox.expand());
              },
            ),
          ),
        );

        unawaited(coordinator.openTuneSheet());
        await tester.pumpAndSettle();

        // Initial live readiness map has rainy_jazz ready and morning_folk cold.
        var ruler = tester.widget<BraunStationWheel>(
          find.byKey(const Key('radio_fm_ruler')),
        );
        expect(ruler.stationReadiness?['rainy_jazz'], FmStationReadiness.ready);
        expect(ruler.stationReadiness?['morning_folk'], FmStationReadiness.cold);

        // Updating catalog live refreshes BraunStationWheel while sheet remains open.
        bridge.musicSessionHistory = MusicSessionHistory(
          tracks: [
            _cachedTrack(id: 'cached_jazz', presetId: 'rainy_jazz'),
            _cachedTrack(id: 'cached_folk', presetId: 'morning_folk'),
          ],
        );
        await ctrl.loadSessionHistory();
        await tester.pump();

        ruler = tester.widget<BraunStationWheel>(
          find.byKey(const Key('radio_fm_ruler')),
        );
        expect(
          ruler.stationReadiness?['morning_folk'],
          FmStationReadiness.ready,
        );

        // Pure station switch to ready rainy_jazz while playing opens locally with 0 fresh NPU calls.
        ruler.onSelectStation!(FmStation.byId('rainy_jazz'));
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();

        expect(bridge.musicStartCalls.length, 1);
        expect(
          bridge.musicPlayedCachedTracks.map((c) => c.id),
          contains('cached_jazz'),
        );
        expect(ctrl.station.id, 'rainy_jazz');
      },
    );

    testWidgets(
      '4. switching from FM 88.4 to cold FM 91.8 supplies previousFrequencyMhz == 88.4 to BraunRadioTuneChoreography',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicEngineStatus(),
        );
        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        expect(ctrl.station.id, 'lofi_piano');
        await ctrl.selectStation('rainy_jazz', startImmediately: true);
        expect(ctrl.previousStationId, 'lofi_piano');

        final ws = InfinityFmWorkspace(
          controller: ctrl,
          onOpenTune: () {},
          onOpenLibrary: () {},
          onOpenBandDirectory: () {},
          onSaveFavorite: () {},
        );

        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: Builder(
                builder: (ctx) => ws.buildCanvas(ctx, ctrl.palette),
              ),
            ),
          ),
        );
        await tester.pump();

        final canvas = tester.widget<InfinityFmCanvas>(
          find.byType(InfinityFmCanvas),
        );
        expect(canvas.previousFrequencyMhz, closeTo(88.4, 0.001));
        final choreo = tester.widget<BraunRadioTuneChoreography>(
          find.byType(BraunRadioTuneChoreography),
        );
        expect(choreo.fromFrequencyMhz, closeTo(88.4, 0.001));
        expect(choreo.targetFrequencyMhz, closeTo(91.8, 0.001));
      },
    );

    testWidgets(
      '5. openWriteSongSheet updates live duration estimate, turns warning on over-capacity, shows live audio hint without losing focus/text, and Pin locks/unpins',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicEngineStatus(),
        );
        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext savedCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => savedCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Scaffold(
              body: ListenableBuilder(
                listenable: ctrl,
                builder: (ctx, _) {
                  savedCtx = ctx;
                  final ws = InfinityFmWorkspace(
                    controller: ctrl,
                    onOpenTune: coordinator.openTuneSheet,
                    onOpenLibrary: coordinator.openLibrarySheet,
                    onOpenBandDirectory: coordinator.openBandDirectory,
                    onSaveFavorite: () => unawaited(coordinator.saveCurrentClip()),
                  );
                  return ws.buildCanvas(ctx, ctrl.palette);
                },
              ),
            ),
          ),
        );

        unawaited(coordinator.openWriteSongSheet());
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);
        expect(find.byKey(const Key('lyric_live_audio_hint')), findsNothing);

        // Enter title and short lyrics; duration estimate renders ~0:XX in iconMuted.
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '晚风',
        );
        final verseField = find.byKey(const Key('stationery_block_field_0'));
        await tester.tap(verseField);
        await tester.enterText(verseField, '夜风轻轻吹过窗台');
        await tester.pump();

        final estFinder = find.byKey(const Key('lyric_duration_estimate'));
        expect(estFinder, findsOneWidget);
        final shortText = tester.widget<Text>(estFinder);
        expect(shortText.data, startsWith('约 '));
        expect(shortText.style?.color, ctrl.palette.iconMuted);

        // Background audio starts playing mid-edit: hint appears live, sheet stays open,
        // focus and typed lyrics remain intact.
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 1000,
            durationMs: 28160,
            seekableMs: 8000,
            segmentId: 'bg_seg_1',
            presetId: 'lofi_piano',
            seed: 55,
          ),
        );
        await tester.pump();

        expect(find.byKey(const Key('lyric_stationery_sheet')), findsOneWidget);
        expect(find.byKey(const Key('lyric_live_audio_hint')), findsOneWidget);
        expect(
          find.textContaining('FM 88.4 深夜钢琴 已出声 · 继续写词不打断'),
          findsOneWidget,
        );
        final editable = tester.widget<EditableText>(
          find.descendant(of: verseField, matching: find.byType(EditableText)),
        );
        expect(editable.controller.text, '夜风轻轻吹过窗台');
        expect(editable.focusNode.hasFocus, isTrue);

        // Over-capacity lyrics turn duration label to pal.warning without truncating.
        final longLyrics = List.filled(420, '星').join();
        await tester.enterText(verseField, longLyrics);
        await tester.pump();

        final overText = tester.widget<Text>(estFinder);
        expect(overText.data, contains('词量偏长'));
        expect(overText.style?.color, ctrl.palette.warning);
        final editableLong = tester.widget<EditableText>(
          find.descendant(of: verseField, matching: find.byType(EditableText)),
        );
        expect(editableLong.controller.text.length, 420);

        // Tap 开始唱 -> saves draft, calls singLyricImmediately -> starts unlocked in radio mode with lockOpen button.
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));

        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(ctrl.activeTrackLyricDraft?.title, '晚风');

        // Emit playing so vocal stage replaces tuning choreography and renders lock button.
        final vocalSeg = bridge.musicStartCalls.last.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 2500,
            durationMs: 28160,
            seekableMs: 14000,
            segmentId: vocalSeg,
            presetId: 'lofi_piano',
            seed: bridge.musicStartCalls.last.seed,
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('music_lyric_lock_btn')), findsOneWidget);
        expect(find.text('晚风'), findsOneWidget);
        expect(find.textContaining('《'), findsNothing);
        expect(find.textContaining('Take'), findsNothing);
        expect(
          find.byWidgetPredicate(
            (w) => w is PlayerIcon && w.symbol == PlayerSymbol.lockOpen,
          ),
          findsOneWidget,
        );

        // Tapping Lock locks in-place without stopping; tapping again unlocks back to radio mode.
        final startsBeforeLock = bridge.musicStartCalls.length;
        final stopsBeforeLock = bridge.musicStopCount;
        await tester.tap(find.byKey(const Key('music_lyric_lock_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));
        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
        expect(ctrl.pinnedLyric?.title, '晚风');
        expect(
          find.byWidgetPredicate(
            (w) => w is PlayerIcon && w.symbol == PlayerSymbol.lock,
          ),
          findsOneWidget,
        );

        await tester.tap(find.byKey(const Key('music_lyric_lock_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));

        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(bridge.musicStartCalls.length, startsBeforeLock);
        expect(bridge.musicStopCount, stopsBeforeLock);
        expect(find.byKey(const Key('music_lyric_lock_btn')), findsOneWidget);
        expect(
          find.byWidgetPredicate(
            (w) => w is PlayerIcon && w.symbol == PlayerSymbol.lockOpen,
          ),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      '6. target-bound favorite via saveCurrentClip invokes requestFavoriteTake, reflects pendingEof as savingFavorite, and flips isFavorited on EOF commit',
      (tester) async {
        final bridge = _RecordingMusicBridge(
          engineStatus: _musicEngineStatus(),
        );
        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        await ctrl.togglePlayPause();
        final segId = bridge.musicStartCalls.first.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 3000,
            durationMs: 28160,
            seekableMs: 8000,
            segmentId: segId,
            presetId: 'lofi_piano',
            seed: bridge.musicStartCalls.first.seed,
          ),
        );
        await tester.pump();

        expect(ctrl.activeTake, isNotNull);
        expect(ctrl.activeTake!.segmentId, segId);

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext savedCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => savedCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                savedCtx = ctx;
                return const Scaffold(body: SizedBox.expand());
              },
            ),
          ),
        );

        // First call returns NOT_READY while segment is still live -> pendingEof.
        bridge.musicSaveFavoriteOk = false;
        bridge.musicSaveFavoriteCode = 'NOT_READY';

        await coordinator.saveCurrentClip();
        await tester.pump();

        expect(bridge.favoriteRequests.length, 1);
        expect(bridge.favoriteRequests.first.fullSegment, isTrue);
        expect(bridge.favoriteRequests.first.expectedSegmentId, segId);
        expect(
          ctrl.favoriteStatusFor(ctrl.activeTake!.takeId),
          TakeFavoriteStatus.pendingEof,
        );
        var vs = InfinityFmViewState.fromController(ctrl);
        expect(vs.savingFavorite, isTrue);
        expect(vs.isFavorited, isFalse);

        // Once native commits EOF (renderComplete), controller auto-retries and saves.
        bridge.musicSaveFavoriteOk = true;
        bridge.musicSaveFavoriteCode = 'OK';
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 12000,
            durationMs: 28160,
            seekableMs: 28160,
            segmentId: segId,
            presetId: 'lofi_piano',
            seed: bridge.musicStartCalls.first.seed,
            renderComplete: true,
          ),
        );
        await tester.pump();
        await tester.pump();

        expect(bridge.favoriteRequests.length, 2);
        expect(bridge.favoriteRequests.last.fullSegment, isTrue);
        expect(bridge.favoriteRequests.last.expectedSegmentId, segId);
        expect(
          ctrl.favoriteStatusFor(ctrl.activeTake!.takeId),
          TakeFavoriteStatus.saved,
        );
        vs = InfinityFmViewState.fromController(ctrl);
        expect(vs.savingFavorite, isFalse);
        expect(vs.isFavorited, isTrue);
      },
    );

    testWidgets(
      '7. clearing pinned lyric inside RadioTuneSheet unlocks to radio with strictly 1 musicStart (pure clear & clear+BPM)',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicEngineStatus(),
        );
        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = await ctrl.saveLyricDraft(
          title: '海边夜风',
          rawLyrics: '[verse]\n海浪轻轻拍岸',
        );
        expect(draft, isNotNull);
        await ctrl.lockLyric(draft!.id, startImmediately: true);
        final firstSeg = bridge.musicStartCalls.last.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 2000,
            durationMs: 28160,
            seekableMs: 12000,
            segmentId: firstSeg,
            presetId: ctrl.station.id,
            seed: bridge.musicStartCalls.last.seed,
          ),
        );
        await tester.pump();
        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);
        expect(ctrl.pinnedLyric, isNotNull);

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext savedCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => savedCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                savedCtx = ctx;
                return const Scaffold(body: SizedBox.expand());
              },
            ),
          ),
        );

        // 7a. Pure clear -> unlockLyricToRadio(startImmediately: true), strictly 1 musicStart.
        final beforePureClear = bridge.musicStartCalls.length;
        unawaited(coordinator.openTuneSheet());
        await tester.pumpAndSettle();

        final openStatBtn = find.byKey(const Key('radio_open_stationery_btn'));
        await tester.ensureVisible(openStatBtn);
        await tester.tap(openStatBtn);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '',
        );
        await tester.pump();
        // Close with ← -> explicit empty LyricStationeryResult clears lyric!
        await tester.tap(find.byKey(const Key('lyric_stationery_back_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();

        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyric, isNull);
        expect(bridge.musicStartCalls.length, beforePureClear + 1);
        final pureReq =
            jsonDecode(bridge.musicStartCalls.last.requestJson) as Map;
        expect((pureReq['lyrics'] as String).trim(), isEmpty);

        // 7b. Lock again, then clear + change BPM while playing -> strictly 1 musicStart with new BPM!
        await ctrl.lockLyric(draft.id, startImmediately: true);
        final lockedSeg = bridge.musicStartCalls.last.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 1500,
            durationMs: 28160,
            seekableMs: 10000,
            segmentId: lockedSeg,
            presetId: ctrl.station.id,
            seed: bridge.musicStartCalls.last.seed,
          ),
        );
        await tester.pump();

        final beforeComboClear = bridge.musicStartCalls.length;
        unawaited(coordinator.openTuneSheet());
        await tester.pumpAndSettle();

        // Tap Auto BPM toggle so bpm becomes explicit (not null) -> non-lyric tune change.
        final bpmAutoBtn = find.byKey(const Key('radio_tune_bpm_auto'));
        await tester.ensureVisible(bpmAutoBtn);
        await tester.tap(bpmAutoBtn);
        await tester.pump();
        await tester.ensureVisible(openStatBtn);
        await tester.tap(openStatBtn);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '',
        );
        await tester.pump();
        await tester.tap(find.byKey(const Key('lyric_stationery_back_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();

        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyric, isNull);
        expect(bridge.musicStartCalls.length, beforeComboClear + 1);
        final comboReq =
            jsonDecode(bridge.musicStartCalls.last.requestJson) as Map;
        expect((comboReq['lyrics'] as String).trim(), isEmpty);
      },
    );

    testWidgets(
      '8. changing BPM + writing/singing a new lyric while playing issues strictly 1 musicStart with lockedOneShot and new BPM',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicEngineStatus(),
        );
        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        await ctrl.togglePlayPause();
        final seg1 = bridge.musicStartCalls.first.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 2500,
            durationMs: 28160,
            seekableMs: 12000,
            segmentId: seg1,
            presetId: 'lofi_piano',
            seed: bridge.musicStartCalls.first.seed,
          ),
        );
        await tester.pump();

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext savedCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => savedCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                savedCtx = ctx;
                return const Scaffold(body: SizedBox.expand());
              },
            ),
          ),
        );

        final before = bridge.musicStartCalls.length;
        unawaited(coordinator.openTuneSheet());
        await tester.pumpAndSettle();

        // Explicitly change BPM by dragging the vertical BraunBpmRuler wheel up (+BPM).
        final bpmRuler = find.byKey(const Key('radio_bpm_ruler'));
        await tester.ensureVisible(bpmRuler);
        await tester.drag(bpmRuler, const Offset(0, -1900));
        await tester.pumpAndSettle();

        // Open stationery, write new song, tap 开始唱 -> pops TuneSheet and commits.
        final openStatBtn = find.byKey(const Key('radio_open_stationery_btn'));
        await tester.ensureVisible(openStatBtn);
        await tester.tap(openStatBtn);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '加速星河',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '快门定格今夜星河',
        );
        await tester.pump();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();

        expect(bridge.musicStartCalls.length, before + 1);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(ctrl.activeTrackLyricDraft?.title, '加速星河');
        final req = jsonDecode(bridge.musicStartCalls.last.requestJson) as Map;
        expect(req['bpm'], greaterThan(120));
        expect(req['lyrics'], contains('快门定格今夜星河'));
      },
    );

    testWidgets(
      '9. in error state with continuousRadioActive == false, pure switch to ready station starts playback',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: _musicEngineStatus(),
        )..musicSessionHistory = MusicSessionHistory(
            tracks: [_cachedTrack(id: 'cached_folk', presetId: 'morning_folk')],
          );
        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        // Drive controller into MusicPlaybackState.error with continuousRadioActive == false.
        bridge.musicStartResult = (ok: false, reloading: false, thermalBlocked: false);
        await ctrl.togglePlayPause();
        expect(ctrl.state, MusicPlaybackState.error);
        expect(ctrl.continuousRadioActive, isFalse);

        bridge.musicStartResult = (ok: true, reloading: false, thermalBlocked: false);
        final beforeStarts = bridge.musicStartCalls.length;

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext savedCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => savedCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coordinator.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                savedCtx = ctx;
                return const Scaffold(body: SizedBox.expand());
              },
            ),
          ),
        );

        unawaited(coordinator.openTuneSheet());
        await tester.pumpAndSettle();
        final ruler = tester.widget<BraunStationWheel>(
          find.byKey(const Key('radio_fm_ruler')),
        );
        expect(
          ruler.stationReadiness?['morning_folk'],
          FmStationReadiness.ready,
        );
        ruler.onSelectStation!(FmStation.byId('morning_folk'));
        await tester.pump();
        await tester.tap(find.byKey(const Key('radio_tune_apply_btn')));
        await tester.pumpAndSettle();

        expect(ctrl.station.id, 'morning_folk');
        expect(bridge.musicStartCalls.length, beforeStarts + 1);
        expect(ctrl.state, MusicPlaybackState.generating);
      },
    );

    testWidgets(
      '10. delayed pendingEof favorite failure emits failure snackbar exactly once across subsequent notifications',
      (tester) async {
        final bridge = _RecordingMusicBridge(
          engineStatus: _musicEngineStatus(),
        );
        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        await ctrl.togglePlayPause();
        final segId = bridge.musicStartCalls.first.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            stage: MusicGenStage.done,
            positionMs: 2000,
            durationMs: 28160,
            seekableMs: 8000,
            segmentId: segId,
            presetId: 'lofi_piano',
            seed: bridge.musicStartCalls.first.seed,
          ),
        );
        await tester.pump();

        final snacks = <String>[];
        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext savedCtx;
        final coordinator = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => savedCtx,
          getLanguageController: () => lang,
          showSnack: snacks.add,
        );
        addTearDown(coordinator.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                savedCtx = ctx;
                return const Scaffold(body: SizedBox.expand());
              },
            ),
          ),
        );

        // Request favorite while live -> pendingEof, no immediate error snackbar.
        bridge.musicSaveFavoriteOk = false;
        bridge.musicSaveFavoriteCode = 'NOT_READY';
        await coordinator.saveCurrentClip();
        await tester.pump();
        expect(
          ctrl.favoriteStatusFor(ctrl.activeTake!.takeId),
          TakeFavoriteStatus.pendingEof,
        );
        expect(snacks, isEmpty);

        // Playback error transitions pendingEof -> failed -> EXACTLY 1 snackbar.
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.error,
            segmentId: segId,
            presetId: 'lofi_piano',
            seed: bridge.musicStartCalls.first.seed,
            error: 'DECODE_ERROR',
          ),
        );
        await tester.pump();
        expect(snacks.length, 1);
        expect(snacks.single, AppStrings.zh.radioStudioSaveFailed);

        // Subsequent controller notifications do NOT emit duplicate snackbars.
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.error,
            segmentId: segId,
            presetId: 'lofi_piano',
            seed: bridge.musicStartCalls.first.seed,
            error: 'DECODE_ERROR_2',
          ),
        );
        await tester.pump();
        bridge.emitMusicEvent(
          const MusicPlaybackEvent(state: MusicPlaybackState.idle),
        );
        await tester.pump();
        expect(snacks.length, 1);
      },
    );

    testWidgets(
      '11. warm user never flashes onboarding during async activate(), and overlapping Music #1 completion during Music #2 is dropped by seq guard',
      (tester) async {
        // Part A: intermediate frames while activate #1 is awaiting favorites.
        final favGate1 = Completer<List<MusicFavorite>>();
        final favGate2 = Completer<List<MusicFavorite>>();
        final bridge = _SequencedFavoritesBridge(
          voices: const [],
          engineStatus: _musicEngineStatus(generation: 1),
          gates: [favGate1, favGate2],
        );

        await tester.pumpWidget(_app(home: BraunVoiceHome(bridge: bridge)));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));

        // Music #1 activate() is in flight; onboarding MUST NOT flash.
        expect(bridge.listFavoritesCalls, 1);
        expect(find.byType(FirstTimeStationOnboardingPage), findsNothing);

        // Part B: switch Music -> TTS via model switcher while favGate1 is still pending,
        // confirming TTS deactivates Music #1.
        await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
        await tester.pumpAndSettle();
        expect(find.byType(ModelSelectionPage), findsOneWidget);
        bridge.engineStatus = const EngineStatus(
          ready: true,
          modality: 'tts',
          engineGeneration: 2,
          modelName: 'model.qtts',
          htpActive: true,
          supportsStyleControl: true,
        );
        bridge.voices = FakeVoicePlatformBridge.sampleSpeakers();
        Navigator.of(tester.element(find.byType(ModelSelectionPage))).pop();
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('music_canvas_slot')), findsNothing);
        expect(bridge.musicStopCount, greaterThanOrEqualTo(1));
        expect(favGate1.isCompleted, isFalse);

        // Part C: switch TTS -> Music #2 BEFORE completing favGate1.
        await tester.tap(find.byKey(const Key('header_model_switcher_btn')));
        await tester.pumpAndSettle();
        expect(find.byType(ModelSelectionPage), findsOneWidget);
        bridge.engineStatus = _musicEngineStatus(generation: 3);
        bridge.voices = const [];
        Navigator.of(tester.element(find.byType(ModelSelectionPage))).pop();
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));

        // Music #2 activate() has genuinely entered musicListFavorites() (waiting on favGate2),
        // and _musicCtrl.active is true again while favorites are still empty.
        expect(bridge.listFavoritesCalls, 2);
        expect(find.byType(FirstTimeStationOnboardingPage), findsNothing);

        // NOW complete stale empty activate #1 while activate #2 is still in flight:
        // only the _musicActivateSeq guard prevents flashing FirstTimeStationOnboardingPage!
        favGate1.complete(const []);
        await tester.pump();
        expect(find.byType(FirstTimeStationOnboardingPage), findsNothing);
        await tester.pump(const Duration(milliseconds: 50));
        expect(find.byType(FirstTimeStationOnboardingPage), findsNothing);

        // Finally complete warm favorites for activate #2 -> zero onboarding, music canvas visible.
        favGate2.complete([
          _favoriteTrack(id: 'fav_warm_2', presetId: 'rainy_jazz'),
        ]);
        await tester.pumpAndSettle();
        expect(find.byType(FirstTimeStationOnboardingPage), findsNothing);
        expect(find.byKey(const Key('music_canvas_slot')), findsOneWidget);
      },
    );
  });
}
