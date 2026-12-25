import 'dart:async';
import 'dart:convert';

import 'package:bellbird/core/design/braun_signal_triad.dart';
import 'package:bellbird/core/design/morandi_palettes.dart';
import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_canvas.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_coordinator.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_workspace.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:bellbird/features/infinity_fm/studio/braun_tactile_controls.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

const _musicReady = EngineStatus(
  ready: true,
  modality: 'music',
  engineGeneration: 1,
  modelName: 'ace_flash.qtts',
  modelSourceKey: 'bbpack:ace-flash-v79:1',
  htpActive: true,
);

class _Wave7FBridge extends FakeVoicePlatformBridge {
  _Wave7FBridge() : super(voices: const [], engineStatus: _musicReady);

  Completer<bool>? studioSaveGate;
  Completer<void>? stopGate;
  Completer<MusicSessionHistory>? historyGate;

  @override
  Future<bool> musicSaveStudioJson(String json) async {
    final gate = studioSaveGate;
    if (gate != null && !gate.isCompleted) {
      final ok = await gate.future;
      if (ok) musicStudioJson = json;
      return ok;
    }
    musicStudioJson = json;
    return true;
  }

  @override
  Future<void> musicStop() async {
    musicStopCount++;
    final gate = stopGate;
    if (gate != null && !gate.isCompleted) {
      await gate.future;
    }
  }

  @override
  Future<MusicSessionHistory> musicGetSessionHistory() {
    final gate = historyGate;
    historyGate = null;
    if (gate != null) return gate.future;
    return super.musicGetSessionHistory();
  }
}

class _PopTriggerObserver extends NavigatorObserver {
  _PopTriggerObserver(this.onPop);
  final VoidCallback onPop;

  @override
  void didPop(Route<dynamic> route, Route<dynamic>? previousRoute) {
    super.didPop(route, previousRoute);
    onPop();
  }
}

Widget _app({
  Key? key,
  required Widget home,
  AppLanguageController? lang,
  Locale locale = const Locale('zh', 'CN'),
  List<NavigatorObserver> navigatorObservers = const [],
}) {
  final controller = lang ?? AppLanguageController(AppLanguage.zh);
  return AppLanguageScope(
    key: key,
    controller: controller,
    child: MaterialApp(
      locale: locale,
      supportedLocales: AppStrings.supportedLocales,
      localizationsDelegates: AppStrings.localizationsDelegates,
      navigatorObservers: navigatorObservers,
      home: home,
    ),
  );
}

void main() {
  group('Wave 7F contract wiring', () {
    testWidgets(
      'F06: pending stop() during idle stationery save aborts delayed start & pool promotion; concurrent loadSessionHistory() does not abort',
      (tester) async {
        // Case 1: unawaited stop() called while idle before save resolves bumps opGen -> abort!
        final b1 = _Wave7FBridge();
        final c1 = MusicRadioController(
          bridge: b1,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(c1.dispose);
        await c1.activate();

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext ctx1;
        final coord1 = InfinityFmFlowCoordinator(
          controller: c1,
          bridge: b1,
          isMounted: () => true,
          getContext: () => ctx1,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coord1.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                ctx1 = ctx;
                return Scaffold(
                  body: TextButton(
                    key: const Key('open_write_1'),
                    onPressed: () => unawaited(coord1.openWriteSongSheet()),
                    child: const Text('write'),
                  ),
                );
              },
            ),
          ),
        );

        b1.studioSaveGate = Completer<bool>();
        await tester.tap(find.byKey(const Key('open_write_1')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '挂起停止',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '不要抢播',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pump();

        b1.stopGate = Completer<void>();
        final pendingStop = c1.stop();
        final startsBefore = b1.musicStartCalls.length;

        // Release save before musicStop completes.
        b1.studioSaveGate!.complete(true);
        await tester.pumpAndSettle();

        expect(b1.musicStartCalls.length, startsBefore);
        expect(c1.playbackMode, MusicPlaybackMode.radio);
        final saved1 = c1.lyricsNotebook
            .where((d) => d.title == '挂起停止')
            .firstOrNull;
        expect(saved1, isNotNull);
        expect(saved1!.inRadioPool, isFalse);

        b1.stopGate!.complete();
        await pendingStop;

        // Case 2: concurrent loadSessionHistory() does NOT bump opGen -> still starts & promotes!
        final b2 = _Wave7FBridge();
        final c2 = MusicRadioController(
          bridge: b2,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(c2.dispose);
        await c2.activate();

        late BuildContext ctx2;
        final coord2 = InfinityFmFlowCoordinator(
          controller: c2,
          bridge: b2,
          isMounted: () => true,
          getContext: () => ctx2,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coord2.dispose);

        await tester.pumpWidget(
          _app(
            key: const ValueKey('case2'),
            lang: lang,
            home: Builder(
              builder: (ctx) {
                ctx2 = ctx;
                return Scaffold(
                  body: TextButton(
                    key: const Key('open_write_2'),
                    onPressed: () => unawaited(coord2.openWriteSongSheet()),
                    child: const Text('write'),
                  ),
                );
              },
            ),
          ),
        );

        b2.studioSaveGate = Completer<bool>();
        final historyGate = Completer<MusicSessionHistory>();
        b2.historyGate = historyGate;
        await tester.tap(find.byKey(const Key('open_write_2')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '历史并发',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '正常开唱',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pump();

        final historyFuture = c2.loadSessionHistory();
        historyGate.complete(const MusicSessionHistory());
        await historyFuture;
        b2.studioSaveGate!.complete(true);
        await tester.pumpAndSettle();

        expect(b2.musicStartCalls.length, 1);
        expect(c2.playbackMode, MusicPlaybackMode.radio);
        expect(c2.pinnedLyricId, isNull);
        expect(c2.activeTrackLyricDraft?.title, '历史并发');
        final saved2 = c2.lyricsNotebook
            .where((d) => d.title == '历史并发')
            .firstOrNull;
        expect(saved2, isNotNull);
        expect(saved2!.inRadioPool, isTrue);
      },
    );

    testWidgets(
      'F06: combined Tune edit calls atomic singLyricImmediately(id, tune:) with zero stop() and respects remoteAction: stop',
      (tester) async {
        final bridge = _Wave7FBridge();
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        await ctrl.togglePlayPause();
        final segPlaying = ctrl.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: segPlaying,
            presetId: 'lofi_piano',
            positionMs: 1200,
            durationMs: 24000,
            seekableMs: 24000,
            eventSeq: 1,
          ),
        );
        await tester.pump();

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext rootCtx;
        final coord = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => rootCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coord.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                rootCtx = ctx;
                return Scaffold(
                  body: TextButton(
                    key: const Key('open_tune_atomic'),
                    onPressed: () => unawaited(coord.openTuneSheet()),
                    child: const Text('tune'),
                  ),
                );
              },
            ),
          ),
        );

        final stopsBefore = bridge.musicStopCount;
        await tester.tap(find.byKey(const Key('open_tune_atomic')));
        await tester.pumpAndSettle();
        final ruler = tester.widget<BraunStationWheel>(
          find.byKey(const Key('radio_fm_ruler')),
        );
        ruler.onSelectStation!(FmStation.byId('city_pop'));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('radio_tune_caption_field')),
          'atomic neon synth',
        );
        final openStat = find.byKey(const Key('radio_open_stationery_btn'));
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '原子演唱',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '霓虹夜雨不眠',
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();

        expect(bridge.musicStopCount, stopsBefore);
        expect(ctrl.station.id, 'city_pop');
        expect(ctrl.tune.customCaption, 'atomic neon synth');
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(ctrl.activeTrackLyricDraft?.title, '原子演唱');
        final lastReq =
            jsonDecode(bridge.musicStartCalls.last.requestJson)
                as Map<String, dynamic>;
        expect(lastReq['caption'], contains('atomic neon synth'));

        // Remote stop arriving while stationery save is pending inside Tune
        // prevents the stale combined singLyricImmediately(id, tune:) call.
        bridge.studioSaveGate = Completer<bool>();
        await tester.tap(find.byKey(const Key('open_tune_atomic')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('radio_tune_caption_field')),
          'should not override stop',
        );
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '锁屏打断词',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '不应覆盖锁屏停止',
        );
        await tester.pumpAndSettle();
        final startsBeforeRemoteStop = bridge.musicStartCalls.length;
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pump();

        bridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            remoteAction: 'stop',
            remoteActionSeq: 1,
            eventSeq: 2,
          ),
        );
        await tester.pump();
        bridge.studioSaveGate!.complete(true);
        await tester.pumpAndSettle();

        expect(bridge.musicStartCalls.length, startsBeforeRemoteStop);
        expect(ctrl.state, MusicPlaybackState.idle);
        expect(ctrl.tune.customCaption, isNot('should not override stop'));
      },
    );

    testWidgets(
      'F06: synchronous stop() inside didPop between stationery pop and Tune pop aborts auto-sing and promotion',
      (tester) async {
        final bridge = _Wave7FBridge();
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        var armedPopStop = false;
        final observer = _PopTriggerObserver(() {
          if (armedPopStop) {
            armedPopStop = false;
            unawaited(ctrl.stop());
          }
        });

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext rootCtx;
        final coord = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => rootCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coord.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            navigatorObservers: [observer],
            home: Builder(
              builder: (ctx) {
                rootCtx = ctx;
                return Scaffold(
                  body: TextButton(
                    key: const Key('open_tune_didpop'),
                    onPressed: () => unawaited(coord.openTuneSheet()),
                    child: const Text('tune'),
                  ),
                );
              },
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_tune_didpop')));
        await tester.pumpAndSettle();
        final openStat = find.byKey(const Key('radio_open_stationery_btn'));
        await tester.ensureVisible(openStat);
        await tester.tap(openStat);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('stationery_title_field')),
          '弹窗缝隙停止词',
        );
        await tester.enterText(
          find.byKey(const Key('stationery_block_field_0')),
          '关窗缝隙被停掉',
        );
        await tester.pumpAndSettle();

        final startsBefore = bridge.musicStartCalls.length;
        armedPopStop = true;
        await tester.tap(find.byKey(const Key('lyric_stationery_sing_btn')));
        await tester.pumpAndSettle();

        expect(bridge.musicStartCalls.length, startsBefore);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        final saved = ctrl.lyricsNotebook.firstWhere(
          (d) => d.title == '弹窗缝隙停止词',
        );
        expect(saved.inRadioPool, isFalse);
      },
    );

    testWidgets(
      'F07: library switch-to-instrumental calls switchToInstrumentalRadio and suppresses pooled vocals (with same-seed Pin unlock control)',
      (tester) async {
        const instHistory = MusicSessionHistory(
          tracks: [
            MusicCachedTrack(
              id: 'inst_cache_1',
              title: 'inst_cache_1',
              presetId: 'lofi_piano',
              seed: 1,
              caption: 'warm piano',
              durationMs: 29440,
              sizeBytes: 5800000,
              createdAtMs: 100,
            ),
          ],
        );

        // Control: with same-station instrumental cache and seed 10, normal Pin
        // unlock (unlockLyricToRadio) DOES sample the pooled vocal lyric in background.
        final controlBridge = _Wave7FBridge()
          ..musicSessionHistory = instHistory;
        final controlCtrl = MusicRadioController(
          bridge: controlBridge,
          channelWarmupDebounce: Duration.zero,
          initialSeed: 10,
          scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        );
        addTearDown(controlCtrl.dispose);
        await controlCtrl.activate();
        final controlDraft = (await controlCtrl.saveLyricDraft(
          title: 'Pool Song',
          rawLyrics: '[verse]\nShould stay suppressed',
        ))!;
        await controlCtrl.setLyricInRadioPool(controlDraft.id, true);
        await controlCtrl.lockLyric(controlDraft.id, startImmediately: false);
        await controlCtrl.unlockLyricToRadio(startImmediately: false);
        await controlCtrl.playCachedTrack('inst_cache_1', resumeRadioAfter: true);
        await tester.pump();
        expect(controlCtrl.explicitInstrumentalMode, isFalse);
        expect(controlBridge.musicRenderToCacheCalls.last.lyricId, controlDraft.id);

        // Subject: identical setup, but switching via library "Back to
        // instrumental" calls switchToInstrumentalRadio and suppresses vocals.
        final bridge = _Wave7FBridge()..musicSessionHistory = instHistory;
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
          initialSeed: 10,
          scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: 'Pool Song',
          rawLyrics: '[verse]\nShould stay suppressed',
        ))!;
        await ctrl.setLyricInRadioPool(draft.id, true);
        await ctrl.lockLyric(draft.id, startImmediately: false);
        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);

        final lang = AppLanguageController(AppLanguage.zh);
        late BuildContext rootCtx;
        final coord = InfinityFmFlowCoordinator(
          controller: ctrl,
          bridge: bridge,
          isMounted: () => true,
          getContext: () => rootCtx,
          getLanguageController: () => lang,
          showSnack: (_) {},
        );
        addTearDown(coord.dispose);

        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Builder(
              builder: (ctx) {
                rootCtx = ctx;
                return Scaffold(
                  body: TextButton(
                    key: const Key('open_lib_f07'),
                    onPressed: () =>
                        unawaited(coord.openLibrarySheet(initialTab: 1)),
                    child: const Text('lib'),
                  ),
                );
              },
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_lib_f07')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('radio_switch_instrumental_btn')));
        await tester.pumpAndSettle();

        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.explicitInstrumentalMode, isTrue);
        expect(ctrl.pinnedLyricId, isNull);

        await ctrl.playCachedTrack('inst_cache_1', resumeRadioAfter: true);
        await tester.pump();
        expect(bridge.musicRenderToCacheCalls.last.lyricId, isNull);
        expect(ctrl.activeTrackLyrics, isNull);
      },
    );

    testWidgets(
      'F09: InfinityFmViewState prioritizes frozen controller.activeTrackLyrics for pool radio & revision 1 playback after editing to revision 2',
      (tester) async {
        final bridge = _Wave7FBridge()
          ..musicSessionHistory = const MusicSessionHistory(
            tracks: [
              MusicCachedTrack(
                id: 'inst_1',
                title: 'inst_1',
                presetId: 'lofi_piano',
                seed: 1,
                caption: 'warm',
                durationMs: 29440,
                sizeBytes: 5800000,
                createdAtMs: 100,
              ),
            ],
          );
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
          initialSeed: 10,
          scheduler: EndlessRadioScheduler(nextRandom01: () => 0.01),
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: 'Frozen',
          rawLyrics: '[verse]\n冻结的旧词句',
        ))!;
        await ctrl.setLyricInRadioPool(draft.id, true);

        // Free radio renders pooled vocal in background to disk, then plays with frozen lyrics.
        await ctrl.playCachedTrack('inst_1', resumeRadioAfter: true);
        await tester.pump();
        final vocalJob = bridge.musicRenderToCacheCalls.last;
        expect(vocalJob.lyricId, draft.id);
        bridge.musicSessionHistory = MusicSessionHistory(
          tracks: [
            bridge.musicSessionHistory.tracks.first,
            MusicCachedTrack(
              id: vocalJob.segmentId,
              title: 'Frozen',
              presetId: ctrl.station.id,
              seed: vocalJob.seed,
              caption: 'warm',
              durationMs: 39040,
              sizeBytes: 7500000,
              createdAtMs: 200,
              isVocal: true,
              lyricId: draft.id,
            ),
          ],
        );
        await ctrl.loadSessionHistory();
        await ctrl.playCachedTrack(vocalJob.segmentId, resumeRadioAfter: true);
        final activeSeg = vocalJob.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: activeSeg,
            presetId: ctrl.station.id,
            positionMs: 1200,
            durationMs: 39040,
            seekableMs: 39040,
            activeTrackSource: 'cached',
            eventSeq: 1,
          ),
        );
        expect(ctrl.activeTrackLyrics, contains('冻结的旧词句'));
        var vs = InfinityFmViewState.fromController(ctrl);
        expect(vs.activeTrackLyrics, contains('冻结的旧词句'));

        // Edit lyric to revision 2 while revision 1 is active -> frozen snapshot wins!
        await ctrl.saveLyricDraft(
          id: draft.id,
          title: 'Frozen',
          rawLyrics: '[verse]\n已更新的第二版词',
        );
        vs = InfinityFmViewState.fromController(ctrl);
        expect(vs.activeTrackLyrics, contains('冻结的旧词句'));
        expect(vs.activeTrackLyrics, isNot(contains('已更新的第二版词')));

        await tester.pumpWidget(
          _app(
            home: Scaffold(
              body: InfinityFmCanvas(
                palette: MorandiPalette.slateMist,
                viewState: vs,
                onOpenTune: () {},
                onFavorite: () {},
              ),
            ),
          ),
        );
        await tester.pump();
        expect(find.textContaining('冻结的旧词句'), findsOneWidget);
        expect(find.textContaining('已更新的第二版词'), findsNothing);
      },
    );

    testWidgets(
      'F10: lockedOneShot shows restrained playing & completed copy instead of endless radio copy',
      (tester) async {
        final bridge = _Wave7FBridge();
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final draft = (await ctrl.saveLyricDraft(
          title: 'Single',
          rawLyrics: '[verse]\n只唱这一遍',
        ))!;
        await ctrl.lockLyric(draft.id);
        final seg = bridge.musicStartCalls.last.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: seg,
            durationMs: 20000,
            eventSeq: 2,
          ),
        );
        await tester.pump();

        final lang = AppLanguageController(AppLanguage.zh);
        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Scaffold(
              body: ListenableBuilder(
                listenable: ctrl,
                builder: (_, _) => InfinityFmCanvas(
                  palette: ctrl.palette,
                  viewState: InfinityFmViewState.fromController(ctrl),
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        final vsPlaying = InfinityFmViewState.fromController(ctrl);
        expect(vsPlaying.isLockedOneShot, isTrue);
        expect(vsPlaying.lockedTrackCompleted, isFalse);
        expect(find.text('单曲演唱中'), findsOneWidget);
        expect(find.textContaining('正在准备下一段'), findsNothing);

        // lockedOneShot never displays the endless ∞ glyph on playing or paused timecodes.
        await ctrl.applyTune(
          ctrl.tune,
          startImmediately: false,
        );
        final segLockedRolling = bridge.musicStartCalls.last.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: segLockedRolling,
            positionMs: 5000,
            durationMs: 20000,
            eventSeq: 10,
          ),
        );
        await tester.pump();
        expect(find.textContaining('∞'), findsNothing);

        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.paused,
            segmentId: segLockedRolling,
            positionMs: 5000,
            durationMs: 20000,
            eventSeq: 11,
          ),
        );
        await tester.pump();
        expect(find.textContaining('∞'), findsNothing);

        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.playing,
            segmentId: segLockedRolling,
            positionMs: 19500,
            durationMs: 20000,
            eventSeq: 12,
          ),
        );
        await tester.pump();

        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: segLockedRolling,
            renderComplete: true,
            eventSeq: 13,
          ),
        );
        await tester.pumpAndSettle();

        final vsDone = InfinityFmViewState.fromController(ctrl);
        expect(vsDone.isLockedOneShot, isTrue);
        expect(vsDone.lockedTrackCompleted, isTrue);
        expect(find.text('这一版已完成'), findsOneWidget);
        expect(find.textContaining('开启无尽电台'), findsNothing);
        expect(
          tester
              .widget<BraunSignalTriad>(find.byType(BraunSignalTriad))
              .states,
          const [TriadLedState.done, TriadLedState.done, TriadLedState.done],
        );

        // Verify EN / ES / TH localized strings exist cleanly.
        for (final entry in [
          (AppLanguage.en, const Locale('en'), 'Playing pinned song', 'This take finished'),
          (AppLanguage.es, const Locale('es'), 'Reproduciendo canción fijada', 'Esta toma terminó'),
          (AppLanguage.th, const Locale('th'), 'กำลังเล่นเพลงที่ปักหมุด', 'เวอร์ชันนี้เสร็จสิ้นแล้ว'),
        ]) {
          final l = AppLanguageController(entry.$1);
          await tester.pumpWidget(
            _app(
              lang: l,
              locale: entry.$2,
              home: Scaffold(
                body: InfinityFmCanvas(
                  palette: ctrl.palette,
                  viewState: vsPlaying,
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          );
          await tester.pump();
          expect(find.text(entry.$3), findsOneWidget);

          await tester.pumpWidget(
            _app(
              lang: l,
              locale: entry.$2,
              home: Scaffold(
                body: InfinityFmCanvas(
                  palette: ctrl.palette,
                  viewState: vsDone,
                  onOpenTune: () {},
                  onFavorite: () {},
                ),
              ),
            ),
          );
          await tester.pump();
          expect(find.text(entry.$4), findsOneWidget);
        }
      },
    );

    testWidgets(
      'F13/F14/F16: workspace exposes pooled #299 vocal cached station under critical thermal and switches with 0 NPU',
      (tester) async {
        final bridge = _Wave7FBridge();
        final ctrl = MusicRadioController(
          bridge: bridge,
          channelWarmupDebounce: Duration.zero,
        );
        addTearDown(ctrl.dispose);
        await ctrl.activate();

        final pooled = (await ctrl.saveLyricDraft(
          title: 'Pool Vocal',
          rawLyrics: '[verse]\n入池人声缓存',
        ))!;
        await ctrl.setLyricInRadioPool(pooled.id, true);
        bridge.musicFavorites = [
          MusicFavorite(
            id: 'fav_pooled_vocal',
            title: 'Pooled Vocal Fav',
            presetId: 'rainy_jazz',
            seed: 55,
            bpm: 92,
            caption: 'warm jazz',
            durationMs: 28000,
            sizeBytes: 5600000,
            createdAtMs: 1700000000000,
            isVocal: true,
            lyricId: pooled.id,
          ),
        ];
        await ctrl.loadFavorites();

        final lang = AppLanguageController(AppLanguage.zh);
        await tester.pumpWidget(
          _app(
            lang: lang,
            home: Scaffold(
              body: ListenableBuilder(
                listenable: ctrl,
                builder: (ctx, _) => InfinityFmWorkspace(
                  controller: ctrl,
                  onOpenTune: () {},
                  onOpenLibrary: () {},
                  onOpenBandDirectory: () {},
                  onSaveFavorite: () {},
                ).buildCanvas(ctx, ctrl.palette),
              ),
            ),
          ),
        );

        bridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            thermalLevel: 'critical',
            eventSeq: 2,
          ),
        );
        await tester.pumpAndSettle();

        expect(ctrl.thermalCooldownFallbackStationIds, ['rainy_jazz']);
        expect(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
          findsOneWidget,
        );

        final startsBefore = bridge.musicStartCalls.length;
        await tester.tap(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
        );
        await tester.pumpAndSettle();

        expect(ctrl.station.id, 'rainy_jazz');
        expect(bridge.musicPlayedFavoriteIds, ['fav_pooled_vocal']);
        expect(bridge.musicStartCalls.length, startsBefore);
      },
    );
  });
}
