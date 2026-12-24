import 'dart:async';

import 'package:bellbird/core/l10n/app_strings.dart';
import 'package:bellbird/core/platform/voice_models.dart';
import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/infinity_fm_workspace.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'fake_voice_platform_bridge.dart';

class _DelayedStopAndPerIdFavBridge extends FakeVoicePlatformBridge {
  _DelayedStopAndPerIdFavBridge({super.engineStatus})
    : super(voices: const []);

  Completer<void>? stopGate;
  Completer<({bool ok, String code})>? playFavoriteGate;
  String? gatedFavoriteId;
  final Set<String> failingFavoriteIds = <String>{};

  @override
  Future<void> musicStop() async {
    musicStopCount++;
    final gate = stopGate;
    if (gate != null && !gate.isCompleted) {
      await gate.future;
    }
  }

  @override
  Future<({bool ok, String code})> musicPlayFavorite(
    String id, {
    bool continuousRadio = false,
    String? presetId,
  }) async {
    if (gatedFavoriteId == id && playFavoriteGate != null) {
      musicPlayedFavoriteIds.add(id);
      return playFavoriteGate!.future;
    }
    if (failingFavoriteIds.contains(id)) {
      musicPlayedFavoriteIds.add(id);
      return (ok: false, code: 'FILE_MISSING');
    }
    return super.musicPlayFavorite(
      id,
      continuousRadio: continuousRadio,
      presetId: presetId,
    );
  }
}

MusicFavorite _favoriteTrack({
  required String id,
  required String presetId,
  String title = 'Cached Local Track',
  String? lyricId,
}) {
  return MusicFavorite(
    id: id,
    title: title,
    presetId: presetId,
    seed: 707,
    bpm: 92,
    caption: 'warm jazz chords',
    durationMs: 30000,
    sizeBytes: 5760044,
    createdAtMs: 1700000000000,
    lyricId: lyricId,
  );
}

MusicCachedTrack _cachedTrack({
  required String id,
  required String presetId,
  int earlySkipCount = 0,
  bool isVocal = false,
}) {
  return MusicCachedTrack(
    id: id,
    title: 'Cached $id',
    presetId: presetId,
    seed: 808,
    bpm: 102,
    caption: 'acoustic folk guitar',
    durationMs: 30000,
    sizeBytes: 5760044,
    createdAtMs: 1700000000000,
    lastAccessedAtMs: 1700000001000,
    isVocal: isVocal,
    stats: MusicTrackStats(earlySkipCount: earlySkipCount),
  );
}

Widget _wrapWorkspace(MusicRadioController ctrl) {
  final lang = AppLanguageController(AppLanguage.zh);
  return AppLanguageScope(
    controller: lang,
    child: MaterialApp(
      locale: const Locale('zh', 'CN'),
      localizationsDelegates: AppStrings.localizationsDelegates,
      supportedLocales: AppStrings.supportedLocales,
      home: Scaffold(
        body: ListenableBuilder(
          listenable: ctrl,
          builder: (context, _) {
            final ws = InfinityFmWorkspace(
              controller: ctrl,
              onOpenTune: () {},
              onOpenLibrary: () {},
              onOpenBandDirectory: () {},
              onSaveFavorite: () {},
            );
            return ws.buildCanvas(context, ctrl.palette);
          },
        ),
      ),
    ),
  );
}

void main() {
  const musicReadyStatus = EngineStatus(
    ready: true,
    modality: 'music',
    modelName: 'ace-flash-v79',
    htpActive: true,
  );

  group('Wave 7C: thermalCooldownBlocked -> pausedWaitingCooldown wiring', () {
    testWidgets(
      '1. critical thermal on cold station shows muted cooldown banner and switches to cached station with zero NPU calls',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: musicReadyStatus,
        )..musicFavorites = [
            _favoriteTrack(id: 'fav_jazz', presetId: 'rainy_jazz'),
          ];

        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate(engineGeneration: 1);

        expect(ctrl.station.id, 'lofi_piano');
        expect(ctrl.stationReadiness('lofi_piano'), StationReadiness.cold);
        expect(ctrl.stationReadiness('rainy_jazz'), StationReadiness.ready);

        await tester.pumpWidget(_wrapWorkspace(ctrl));
        await tester.pump();
        expect(
          find.byKey(const Key('music_thermal_cooldown_blocked')),
          findsNothing,
        );

        bridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            thermalLevel: 'critical',
          ),
        );
        await tester.pumpAndSettle();

        expect(ctrl.pausedWaitingCooldown, isTrue);
        expect(
          find.byKey(const Key('music_thermal_cooldown_blocked')),
          findsOneWidget,
        );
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
        expect(bridge.musicStartCalls.length, startsBefore);
        expect(bridge.musicPlayedFavoriteIds, contains('fav_jazz'));
        expect(ctrl.pausedWaitingCooldown, isFalse);
        expect(
          find.byKey(const Key('music_thermal_cooldown_blocked')),
          findsNothing,
        );
      },
    );

    testWidgets(
      '2. prefers previousStationId when eligible, hides switch button when zero cached stations exist, and clears on cooldown recovery',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: musicReadyStatus,
        )..musicFavorites = [
            _favoriteTrack(id: 'fav_jazz', presetId: 'rainy_jazz'),
            _favoriteTrack(id: 'fav_folk', presetId: 'morning_folk'),
          ];

        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate(engineGeneration: 1);

        await ctrl.selectStation('morning_folk', startImmediately: false);
        await ctrl.selectStation('lofi_piano', startImmediately: false);
        expect(ctrl.previousStationId, 'morning_folk');

        await tester.pumpWidget(_wrapWorkspace(ctrl));
        bridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            thermalLevel: 'critical',
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
          findsOneWidget,
        );
        final startsBefore = bridge.musicStartCalls.length;
        await tester.tap(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
        );
        await tester.pumpAndSettle();
        expect(ctrl.station.id, 'morning_folk');
        expect(bridge.musicStartCalls.length, startsBefore);
        expect(bridge.musicPlayedFavoriteIds, contains('fav_folk'));

        // Empty-cache controller: banner without dead button, clears on normal.
        final emptyBridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: musicReadyStatus,
        );
        final emptyCtrl = MusicRadioController(bridge: emptyBridge);
        addTearDown(emptyCtrl.dispose);
        await emptyCtrl.activate(engineGeneration: 1);

        await tester.pumpWidget(_wrapWorkspace(emptyCtrl));
        emptyBridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            thermalLevel: 'critical',
          ),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('music_thermal_cooldown_blocked')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
          findsNothing,
        );

        emptyBridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            thermalLevel: 'normal',
          ),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('music_thermal_cooldown_blocked')),
          findsNothing,
        );
      },
    );

    testWidgets(
      '3. switching from lockedOneShot + error under critical thermal unlocks and plays cached track with strictly 0 musicStart calls',
      (tester) async {
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: musicReadyStatus,
        )..musicFavorites = [
            _favoriteTrack(id: 'fav_city', presetId: 'city_pop'),
          ];

        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate(engineGeneration: 1);

        final draft = await ctrl.saveLyricDraft(
          title: 'Night Walk',
          rawLyrics: '[verse]\nNeon rain on glass',
        );
        expect(draft, isNotNull);
        await ctrl.lockLyric(draft!.id, startImmediately: false);
        expect(ctrl.playbackMode, MusicPlaybackMode.lockedOneShot);

        bridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.error,
            error: 'THERMAL_GUARD',
            thermalLevel: 'critical',
          ),
        );
        await tester.pumpWidget(_wrapWorkspace(ctrl));
        await tester.pumpAndSettle();

        expect(ctrl.pausedWaitingCooldown, isTrue);
        expect(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
          findsOneWidget,
        );

        final startsBefore = bridge.musicStartCalls.length;
        final stopsBefore = bridge.musicStopCount;
        await tester.tap(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
        );
        await tester.pumpAndSettle();

        expect(bridge.musicStopCount, greaterThan(stopsBefore));
        expect(bridge.musicStartCalls.length, startsBefore);
        expect(ctrl.playbackMode, MusicPlaybackMode.radio);
        expect(ctrl.pinnedLyricId, isNull);
        expect(ctrl.station.id, 'city_pop');
        expect(bridge.musicPlayedFavoriteIds, contains('fav_city'));
      },
    );

    testWidgets(
      '4. continuousRadioActive + broken favorite invokes stop, attempts broken favorite, falls back to next healthy cached station (or stays waiting) with 0 musicStart calls',
      (tester) async {
        // Part A: single broken cached station -> stop called, fav_broken attempted, stays waiting, 0 NPU.
        final brokenBridge = _DelayedStopAndPerIdFavBridge(
          engineStatus: musicReadyStatus,
        )
          ..musicFavorites = [
            _favoriteTrack(id: 'fav_broken', presetId: 'rainy_jazz'),
          ]
          ..failingFavoriteIds.add('fav_broken');

        final ctrlA = MusicRadioController(bridge: brokenBridge);
        addTearDown(ctrlA.dispose);
        await ctrlA.activate(engineGeneration: 1);

        await ctrlA.togglePlayPause();
        expect(ctrlA.continuousRadioActive, isTrue);
        final startsBeforeA = brokenBridge.musicStartCalls.length;
        final stopsBeforeA = brokenBridge.musicStopCount;
        brokenBridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            segmentId: brokenBridge.musicStartCalls.last.segmentId,
            thermalLevel: 'critical',
          ),
        );
        await tester.pumpWidget(_wrapWorkspace(ctrlA));
        await tester.pumpAndSettle();

        expect(ctrlA.continuousRadioActive, isTrue);
        expect(ctrlA.pausedWaitingCooldown, isTrue);
        expect(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
          findsOneWidget,
        );

        await tester.tap(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
        );
        await tester.pumpAndSettle();

        expect(brokenBridge.musicStopCount, greaterThan(stopsBeforeA));
        expect(brokenBridge.musicPlayedFavoriteIds, contains('fav_broken'));
        expect(ctrlA.station.id, 'rainy_jazz');
        expect(ctrlA.state, MusicPlaybackState.idle);
        expect(ctrlA.waitingForLatePrebuffer, isTrue);
        expect(ctrlA.waitingThermalRecovery, isTrue);
        expect(brokenBridge.musicStartCalls.length, startsBeforeA);

        // Part B: first cached station broken, second healthy -> falls through automatically with 0 NPU!
        final fallbackBridge = _DelayedStopAndPerIdFavBridge(
          engineStatus: musicReadyStatus,
        )
          ..musicFavorites = [
            _favoriteTrack(id: 'fav_broken_1', presetId: 'rainy_jazz'),
            _favoriteTrack(id: 'fav_healthy_2', presetId: 'morning_folk'),
          ]
          ..failingFavoriteIds.add('fav_broken_1');

        final ctrlB = MusicRadioController(bridge: fallbackBridge);
        addTearDown(ctrlB.dispose);
        await ctrlB.activate(engineGeneration: 1);

        await tester.pumpWidget(_wrapWorkspace(ctrlB));
        fallbackBridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            thermalLevel: 'critical',
          ),
        );
        await tester.pumpAndSettle();

        final startsBeforeB = fallbackBridge.musicStartCalls.length;
        await tester.tap(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
        );
        await tester.pumpAndSettle();

        expect(fallbackBridge.musicPlayedFavoriteIds, contains('fav_broken_1'));
        expect(fallbackBridge.musicPlayedFavoriteIds, contains('fav_healthy_2'));
        expect(ctrlB.station.id, 'morning_folk');
        expect(ctrlB.isPlaying, isTrue);
        expect(fallbackBridge.musicStartCalls.length, startsBeforeB);
      },
    );

    testWidgets(
      '5. filters candidates by scheduler eligibility (skips vocal-only mismatch & early-skipped history) and hides button when none eligible',
      (tester) async {
        // rainy_jazz has only a vocal favorite (mismatch for instrumental station);
        // morning_folk has only an early-skipped cached history track;
        // city_pop has an eligible instrumental favorite.
        final bridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: musicReadyStatus,
        )
          ..musicFavorites = [
            _favoriteTrack(
              id: 'fav_vocal_only',
              presetId: 'rainy_jazz',
              lyricId: 'lyr_1',
            ),
            _favoriteTrack(id: 'fav_city_ok', presetId: 'city_pop'),
          ]
          ..musicSessionHistory = MusicSessionHistory(
            tracks: [
              _cachedTrack(
                id: 'cached_early_skip',
                presetId: 'morning_folk',
                earlySkipCount: EndlessRadioScheduler.earlySkipBanThreshold,
              ),
            ],
          );

        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate(engineGeneration: 1);

        // Even though previousStationId is rainy_jazz (ready by presetId),
        // it is ineligible under instrumental filter, so city_pop must be selected!
        await ctrl.selectStation('rainy_jazz', startImmediately: false);
        await ctrl.selectStation('lofi_piano', startImmediately: false);
        expect(ctrl.previousStationId, 'rainy_jazz');
        expect(ctrl.stationReadiness('rainy_jazz'), StationReadiness.ready);
        expect(ctrl.stationReadiness('morning_folk'), StationReadiness.ready);

        await tester.pumpWidget(_wrapWorkspace(ctrl));
        bridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            thermalLevel: 'critical',
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
          findsOneWidget,
        );
        final startsBefore = bridge.musicStartCalls.length;
        await tester.tap(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
        );
        await tester.pumpAndSettle();

        expect(ctrl.station.id, 'city_pop');
        expect(bridge.musicPlayedFavoriteIds, contains('fav_city_ok'));
        expect(bridge.musicStartCalls.length, startsBefore);

        // When ONLY ineligible tracks exist across all other stations, switch CTA is hidden.
        final ineligibleBridge = FakeVoicePlatformBridge(
          voices: const [],
          engineStatus: musicReadyStatus,
        )
          ..musicFavorites = [
            _favoriteTrack(
              id: 'fav_vocal_only_2',
              presetId: 'rainy_jazz',
              lyricId: 'lyr_2',
            ),
          ]
          ..musicSessionHistory = MusicSessionHistory(
            tracks: [
              _cachedTrack(
                id: 'cached_early_skip_2',
                presetId: 'morning_folk',
                earlySkipCount: EndlessRadioScheduler.earlySkipBanThreshold,
              ),
            ],
          );
        final ineligibleCtrl = MusicRadioController(bridge: ineligibleBridge);
        addTearDown(ineligibleCtrl.dispose);
        await ineligibleCtrl.activate(engineGeneration: 1);

        await tester.pumpWidget(_wrapWorkspace(ineligibleCtrl));
        ineligibleBridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            thermalLevel: 'critical',
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('music_thermal_cooldown_blocked')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
          findsNothing,
        );
      },
    );

    testWidgets(
      '6. concurrent playFavorite taking over while delayed musicStop awaits aborts stale cooldown switch with strictly 0 musicStart calls',
      (tester) async {
        final stopGate = Completer<void>();
        final bridge = _DelayedStopAndPerIdFavBridge(
          engineStatus: musicReadyStatus,
        )
          ..stopGate = stopGate
          ..musicFavorites = [
            _favoriteTrack(id: 'fav_target_jazz', presetId: 'rainy_jazz'),
            _favoriteTrack(
              id: 'fav_concurrent_takeover',
              presetId: 'city_pop',
            ),
          ];

        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate(engineGeneration: 1);

        // Start generating on cold lofi_piano, then enter critical thermal while generating.
        await ctrl.togglePlayPause();
        final segId = bridge.musicStartCalls.last.segmentId;
        bridge.emitMusicEvent(
          MusicPlaybackEvent(
            state: MusicPlaybackState.generating,
            stage: MusicGenStage.renderingFlow,
            segmentId: segId,
            thermalLevel: 'critical',
          ),
        );
        await tester.pumpWidget(_wrapWorkspace(ctrl));
        await tester.pump();
        await tester.pump();

        expect(ctrl.isGenerating, isTrue);
        expect(ctrl.pausedWaitingCooldown, isTrue);
        expect(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
          findsOneWidget,
        );

        final startsBefore = bridge.musicStartCalls.length;
        final stopsBefore = bridge.musicStopCount;

        // Tap switch CTA -> enters await controller.stop(), blocked on stopGate.
        await tester.tap(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
        );
        await tester.pump();
        expect(bridge.musicStopCount, stopsBefore + 1);
        expect(stopGate.isCompleted, isFalse);

        // While stopGate is pending, a concurrent playFavorite takes over and begins playing!
        final played = await ctrl.playFavorite('fav_concurrent_takeover');
        expect(played, isTrue);
        expect(ctrl.isPlaying, isTrue);
        expect(ctrl.playingFavoriteId, 'fav_concurrent_takeover');

        // Now complete delayed musicStop -> stale cooldown callback MUST abort cleanly:
        // zero selectStation hijack, zero musicStart calls, concurrent favorite keeps playing!
        stopGate.complete();
        await tester.pumpAndSettle();

        expect(bridge.musicStartCalls.length, startsBefore);
        expect(ctrl.isPlaying, isTrue);
        expect(ctrl.playingFavoriteId, 'fav_concurrent_takeover');
        expect(
          bridge.musicPlayedFavoriteIds,
          isNot(contains('fav_target_jazz')),
        );
      },
    );

    testWidgets(
      '7. explicit stop() while first cached candidate is opening aborts fallback loop and never opens second candidate',
      (tester) async {
        final favGate = Completer<({bool ok, String code})>();
        final bridge = _DelayedStopAndPerIdFavBridge(
          engineStatus: musicReadyStatus,
        )
          ..gatedFavoriteId = 'fav_slow_1'
          ..playFavoriteGate = favGate
          ..musicFavorites = [
            _favoriteTrack(id: 'fav_slow_1', presetId: 'rainy_jazz'),
            _favoriteTrack(id: 'fav_second_2', presetId: 'morning_folk'),
          ];

        final ctrl = MusicRadioController(bridge: bridge);
        addTearDown(ctrl.dispose);
        await ctrl.activate(engineGeneration: 1);

        await tester.pumpWidget(_wrapWorkspace(ctrl));
        bridge.emitMusicEvent(
          const MusicPlaybackEvent(
            state: MusicPlaybackState.idle,
            thermalLevel: 'critical',
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
          findsOneWidget,
        );
        final startsBefore = bridge.musicStartCalls.length;

        // Tap switch CTA -> enters first candidate (rainy_jazz / fav_slow_1), blocked on favGate.
        await tester.tap(
          find.byKey(const Key('music_thermal_switch_cached_btn')),
        );
        await tester.pump();
        expect(bridge.musicPlayedFavoriteIds, contains('fav_slow_1'));
        expect(favGate.isCompleted, isFalse);

        // User explicitly calls stop() while first candidate is still opening.
        await ctrl.stop();
        expect(ctrl.state, MusicPlaybackState.idle);

        // Now release favGate -> fallback loop MUST abort cleanly without opening second candidate!
        favGate.complete((ok: true, code: 'OK'));
        await tester.pumpAndSettle();

        expect(ctrl.state, MusicPlaybackState.idle);
        expect(ctrl.isPlaying, isFalse);
        expect(bridge.musicPlayedFavoriteIds, isNot(contains('fav_second_2')));
        expect(bridge.musicStartCalls.length, startsBefore);
      },
    );
  });
}
