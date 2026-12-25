import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:flutter_test/flutter_test.dart';

RadioCatalogTrack _track({
  required String id,
  String presetId = 'lofi_piano',
  int seed = 100,
  String? lyricId,
  RadioSlotSource source = RadioSlotSource.cached,
  bool isVocal = false,
  int bpm = 84,
  int completeCount = 0,
  int replayCount = 0,
  int earlySkipCount = 0,
  int lastPlayedAtMs = 0,
  int lastAccessedAtMs = 1000,
}) {
  return RadioCatalogTrack(
    id: id,
    canonicalId: computeCanonicalTrackId(
      presetId: presetId,
      seed: seed,
      lyricId: lyricId,
    ),
    source: source,
    presetId: presetId,
    seed: seed,
    bpm: bpm,
    isVocal: isVocal,
    lastAccessedAtMs: lastAccessedAtMs,
    lyricId: lyricId,
    stats: RadioTrackStats(
      completeCount: completeCount,
      replayCount: replayCount,
      earlySkipCount: earlySkipCount,
      lastPlayedAtMs: lastPlayedAtMs,
    ),
  );
}

void main() {
  group('EndlessRadioScheduler', () {
    test('canonicalTrackId is deterministic, safe, and matches Kotlin UTF-8 FNV-1a golden', () {
      final a = computeCanonicalTrackId(
        presetId: 'lofi_piano',
        seed: 1001,
        lyricId: 'lyr_1',
      );
      final b = computeCanonicalTrackId(
        presetId: ' lofi_piano ',
        seed: 1001,
        lyricId: ' lyr_1 ',
      );
      final c = computeCanonicalTrackId(
        presetId: 'lofi_piano',
        seed: 1002,
        lyricId: 'lyr_1',
      );
      expect(a, equals(b));
      expect(a, isNot(equals(c)));
      expect(RegExp(r'^cid_[0-9a-f]{16}$').hasMatch(a), isTrue);

      // Golden cross-language UTF-8 sample (Chinese + ASCII) asserted identically in Kotlin.
      final utf8Key = computeCanonicalTrackId(
        presetId: 'lofi_piano',
        seed: 42,
        lyricId: '晚风_01',
      );
      expect(utf8Key, 'cid_45baefc279a2404c');
    });

    test('buildUnifiedCatalog deduplicates by canonicalId preferring favorites', () {
      final fav = _track(
        id: 'fav_1',
        presetId: 'lofi_piano',
        seed: 42,
        source: RadioSlotSource.favorite,
      );
      final dupCached = _track(
        id: 'seg_42',
        presetId: 'lofi_piano',
        seed: 42,
        source: RadioSlotSource.cached,
      );
      final otherCached = _track(
        id: 'seg_99',
        presetId: 'lofi_piano',
        seed: 99,
        source: RadioSlotSource.cached,
      );
      final unified = EndlessRadioScheduler.buildUnifiedCatalog(
        favorites: [fav],
        history: [dupCached, otherCached],
      );
      expect(unified.length, 2);
      expect(unified.firstWhere((t) => t.seed == 42).id, 'fav_1');
      expect(unified.firstWhere((t) => t.seed == 42).isFavorite, isTrue);
      expect(unified.firstWhere((t) => t.seed == 99).id, 'seg_99');
    });

    test('cold-start ramp curve enforces N=0/1 fresh, thermal-capped N=2..5, and N>=6 cooling table', () {
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 0,
          thermalLevel: 'normal',
          consecutiveReplayCount: 0,
        ),
        1.0,
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 1,
          thermalLevel: 'normal',
          consecutiveReplayCount: 0,
        ),
        1.0,
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 2,
          thermalLevel: 'normal',
          consecutiveReplayCount: 0,
        ),
        closeTo(0.75, 1e-9),
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 2,
          thermalLevel: 'moderate',
          consecutiveReplayCount: 0,
        ),
        closeTo(0.20, 1e-9),
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 2,
          thermalLevel: 'severe',
          consecutiveReplayCount: 0,
        ),
        0.0,
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 4,
          thermalLevel: 'normal',
          consecutiveReplayCount: 0,
        ),
        closeTo(0.50, 1e-9),
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 4,
          thermalLevel: 'moderate',
          consecutiveReplayCount: 0,
        ),
        closeTo(0.20, 1e-9),
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 4,
          thermalLevel: 'severe',
          consecutiveReplayCount: 0,
        ),
        0.0,
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 6,
          thermalLevel: 'normal',
          consecutiveReplayCount: 0,
        ),
        closeTo(0.35, 1e-9),
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 6,
          thermalLevel: 'moderate',
          consecutiveReplayCount: 0,
        ),
        closeTo(0.20, 1e-9),
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 6,
          thermalLevel: 'severe',
          consecutiveReplayCount: 0,
        ),
        0.0,
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 6,
          thermalLevel: 'critical',
          consecutiveReplayCount: 0,
        ),
        0.0,
      );
    });

    test('anti-streak guard forces Fresh after 3 consecutive replays outside severe/critical', () {
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 8,
          thermalLevel: 'normal',
          consecutiveReplayCount: 3,
        ),
        1.0,
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 8,
          thermalLevel: 'moderate',
          consecutiveReplayCount: 3,
        ),
        1.0,
      );
      // Severe and critical stay thermal-safe instead of forcing Fresh.
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 8,
          thermalLevel: 'severe',
          consecutiveReplayCount: 5,
        ),
        0.0,
      );
      expect(
        EndlessRadioScheduler.computeFreshProbability(
          totalStationPoolCount: 8,
          thermalLevel: 'critical',
          consecutiveReplayCount: 5,
        ),
        0.0,
      );
    });

    test('cooling keeps cold stations (N=0/1) playing while severe replays local 100%', () {
      final scheduler = EndlessRadioScheduler(nextRandom01: () => 0.0);
      for (final level in ['normal', 'moderate', 'severe']) {
        expect(
          EndlessRadioScheduler.computeFreshProbability(
            totalStationPoolCount: 0,
            thermalLevel: level,
            consecutiveReplayCount: 0,
          ),
          1.0,
        );
        expect(
          EndlessRadioScheduler.computeFreshProbability(
            totalStationPoolCount: 1,
            thermalLevel: level,
            consecutiveReplayCount: 0,
          ),
          1.0,
        );
        final cold = scheduler.scheduleNext(
          ctx: RadioSchedulerContext(
            presetId: 'lofi_piano',
            wantVocal: false,
            thermalLevel: level,
          ),
          catalog: const [],
        );
        expect(cold.source, RadioSlotSource.fresh);
      }

      final t1 = _track(id: 'seg_1', seed: 1);
      final t2 = _track(id: 'seg_2', seed: 2);
      final severeLocal = scheduler.scheduleNext(
        ctx: RadioSchedulerContext(
          presetId: 'lofi_piano',
          wantVocal: false,
          thermalLevel: 'severe',
          recentCanonicalIds: [t1.canonicalId],
        ),
        catalog: [t1, t2],
      );
      expect(severeLocal.source, RadioSlotSource.cached);
      expect(severeLocal.track?.id, 'seg_2');
    });

    test('N=1 cooldown prevents repeating track #1 unless thermal critical', () {
      final onlyTrack = _track(id: 'seg_1', seed: 1);
      final scheduler = EndlessRadioScheduler(nextRandom01: () => 0.0);

      final normal = scheduler.scheduleNext(
        ctx: RadioSchedulerContext(
          presetId: 'lofi_piano',
          wantVocal: false,
          thermalLevel: 'normal',
          recentCanonicalIds: [onlyTrack.canonicalId],
        ),
        catalog: [onlyTrack],
      );
      expect(normal.source, RadioSlotSource.fresh);

      final critical = scheduler.scheduleNext(
        ctx: RadioSchedulerContext(
          presetId: 'lofi_piano',
          wantVocal: false,
          thermalLevel: 'critical',
          recentCanonicalIds: [onlyTrack.canonicalId],
        ),
        catalog: [onlyTrack],
      );
      expect(critical.source, RadioSlotSource.cached);
      expect(critical.track?.id, 'seg_1');
    });

    test('earlySkipCount >= 2 bans cached tracks but keeps favorites eligible', () {
      final badCached = _track(
        id: 'seg_bad',
        seed: 1,
        source: RadioSlotSource.cached,
        earlySkipCount: 2,
      );
      final skippedFav = _track(
        id: 'fav_ok',
        seed: 2,
        source: RadioSlotSource.favorite,
        earlySkipCount: 2,
      );
      final pool = EndlessRadioScheduler.stationPool(
        catalog: [badCached, skippedFav],
        presetId: 'lofi_piano',
        wantVocal: false,
      );
      expect(pool.map((t) => t.id), ['fav_ok']);
    });

    test('strictly isolates station preset and vocal/instrumental matching', () {
      final sameInst = _track(id: 'ok', presetId: 'lofi_piano', seed: 1, isVocal: false);
      final wrongStation = _track(id: 'ws', presetId: 'city_pop', seed: 2, isVocal: false);
      final wrongVocal = _track(id: 'wv', presetId: 'lofi_piano', seed: 3, isVocal: true);
      final pool = EndlessRadioScheduler.stationPool(
        catalog: [sameInst, wrongStation, wrongVocal],
        presetId: 'lofi_piano',
        wantVocal: false,
      );
      expect(pool.map((t) => t.id), ['ok']);
    });

    test('cooldownWindowSize scales with pool size and caps at 6', () {
      expect(EndlessRadioScheduler.cooldownWindowSize(0), 0);
      expect(EndlessRadioScheduler.cooldownWindowSize(1), 1);
      expect(EndlessRadioScheduler.cooldownWindowSize(2), 1);
      expect(EndlessRadioScheduler.cooldownWindowSize(4), 2);
      expect(EndlessRadioScheduler.cooldownWindowSize(10), 5);
      expect(EndlessRadioScheduler.cooldownWindowSize(24), 6);
    });

    test('favorite carries 3x weight over identical cached track', () {
      final now = 100_000_000;
      final fav = _track(
        id: 'fav_1',
        seed: 1,
        source: RadioSlotSource.favorite,
        lastPlayedAtMs: now - 3600 * 1000,
      );
      final cached = _track(
        id: 'seg_2',
        seed: 2,
        source: RadioSlotSource.cached,
        lastPlayedAtMs: now - 3600 * 1000,
      );
      final wFav = EndlessRadioScheduler.replayWeight(fav, nowMs: now);
      final wCached = EndlessRadioScheduler.replayWeight(cached, nowMs: now);
      expect(wFav / wCached, closeTo(3.0, 1e-6));

      // Older track gets higher staleness boost than just-played track.
      final oldCached = _track(
        id: 'seg_old',
        seed: 3,
        source: RadioSlotSource.cached,
        lastPlayedAtMs: now - 24 * 3600 * 1000,
      );
      expect(
        EndlessRadioScheduler.replayWeight(oldCached, nowMs: now),
        greaterThan(wCached),
      );
    });

    test('EOF gap fill selects local replay when in-flight Fresh is not ready', () {
      final t1 = _track(id: 'seg_1', seed: 1);
      final t2 = _track(id: 'seg_2', seed: 2);
      final scheduler = EndlessRadioScheduler(nextRandom01: () => 0.01);

      final rescued = scheduler.scheduleNext(
        ctx: RadioSchedulerContext(
          presetId: 'lofi_piano',
          wantVocal: false,
          thermalLevel: 'normal',
          forceFreshIntent: true, // gap fill still rescues EOF!
          recentCanonicalIds: [t1.canonicalId],
        ),
        catalog: [t1, t2],
        isEofGapFill: true,
        inFlightFreshReady: false,
      );
      expect(rescued.isGapFill, isTrue);
      expect(rescued.source, RadioSlotSource.cached);
      expect(rescued.track?.id, 'seg_2');
      expect(rescued.transitionStyle, RadioTransitionStyle.harmonicSoftBlend);

      // When Fresh IS ready, EOF lets Fresh take over.
      final freshReady = scheduler.scheduleNext(
        ctx: RadioSchedulerContext(
          presetId: 'lofi_piano',
          wantVocal: false,
          thermalLevel: 'normal',
          recentCanonicalIds: [t1.canonicalId],
        ),
        catalog: [t1, t2],
        isEofGapFill: true,
        inFlightFreshReady: true,
      );
      expect(freshReady.source, RadioSlotSource.fresh);
    });

    test('forceFreshIntent and Rolling mode bypass local replay mixing', () {
      final tracks = List.generate(8, (i) => _track(id: 'seg_$i', seed: i + 1));
      final scheduler = EndlessRadioScheduler(nextRandom01: () => 0.99);

      final forced = scheduler.scheduleNext(
        ctx: const RadioSchedulerContext(
          presetId: 'lofi_piano',
          wantVocal: false,
          thermalLevel: 'normal',
          forceFreshIntent: true,
        ),
        catalog: tracks,
      );
      expect(forced.source, RadioSlotSource.fresh);

      // Vocal tracks always use album breathing gap (no overlapping vocals).
      final vocalTrack = _track(id: 'v1', seed: 10, isVocal: true);
      expect(
        EndlessRadioScheduler.transitionStyleFor(
          candidate: vocalTrack,
          currentPresetId: 'lofi_piano',
          currentIsVocal: true,
        ),
        RadioTransitionStyle.albumBreathingGap,
      );
    });

    test('advanceSeedPast wraps cleanly at 0x7FFFFFFF without collision', () {
      const maxSeed = 0x7FFFFFFF;
      expect(
        RadioPlaybackTracker.advanceSeedPast(maxSeed, [1, 2, maxSeed]),
        0,
      );
      expect(
        RadioPlaybackTracker.advanceSeedPast(maxSeed, [0, 1, 2, maxSeed]),
        3,
      );
      expect(
        RadioPlaybackTracker.advanceSeedPast(0, [1, 2]),
        0,
      );
      expect(
        RadioPlaybackTracker.advanceSeedPast(0, [0, 1, 2]),
        3,
      );
    });
  });
}
