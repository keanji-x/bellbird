import 'dart:math';

import 'package:bellbird/features/infinity_fm/player/endless_radio_scheduler.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_controller.dart';
import 'package:bellbird/features/infinity_fm/player/music_radio_models.dart';
import 'package:flutter_test/flutter_test.dart';

import '../fake_voice_platform_bridge.dart';

class _SimTrack {
  _SimTrack({
    required this.id,
    required this.canonicalId,
    required this.isVocal,
    required this.durationMs,
    required this.sizeBytes,
    required this.createdAtMs,
    required this.seed,
  });

  final String id;
  final String canonicalId;
  final bool isVocal;
  final int durationMs;
  final int sizeBytes;
  final int createdAtMs;
  final int seed;
  int lastPlayedAtMs = 0;

  RadioCatalogTrack toCatalog() => RadioCatalogTrack(
    id: id,
    canonicalId: canonicalId,
    source: RadioSlotSource.cached,
    presetId: 'lofi_piano',
    seed: seed,
    isVocal: isVocal,
    durationMs: durationMs,
    createdAtMs: createdAtMs,
    lastAccessedAtMs: lastPlayedAtMs > 0 ? lastPlayedAtMs : createdAtMs,
    stats: RadioTrackStats(lastPlayedAtMs: lastPlayedAtMs),
  );
}

class _SimMetrics {
  int totalTurns = 0;
  int freshTurns = 0;
  int localTurns = 0;
  int cooldownPauses = 0;
  int cooldownDurationMs = 0;
  int skipsHandled = 0;
  int npuBusyMs = 0;
  int npuIdleMs = 0;
  int npuWastedMs = 0;
  int npuCriticalMs = 0;
  int minSafeRunwayMs = 1 << 30;
  int peakCacheTracks = 0;
  int peakCacheBytes = 0;
  int maxInterludeRepeatStreak = 0;
  final List<int> transitionGapsMs = <int>[];

  double get freshRatio => totalTurns == 0 ? 0.0 : freshTurns / totalTurns;
  double get npuBusyRatio =>
      (npuBusyMs + npuIdleMs) == 0 ? 0.0 : npuBusyMs / (npuBusyMs + npuIdleMs);

  int percentileGapMs(double p) {
    if (transitionGapsMs.isEmpty) return 0;
    final sorted = List<int>.of(transitionGapsMs)..sort();
    final idx = ((sorted.length - 1) * p).round().clamp(0, sorted.length - 1);
    return sorted[idx];
  }
}

/// True event-driven 1-hour virtual-clock simulation exercising
/// [EndlessRadioScheduler.computeRunway] & [EndlessRadioScheduler.evaluateRunway].
///
/// Steps strictly to `min(trackEnd, npuDone, nextThermalBoundary, nextSkip,
/// nextStationSwitch, horizon)` so thermal transitions and skips are never
/// overshot, and accounts for `npuCriticalMs` & `npuWastedMs` genuinely without
/// pre-masking them inside the clock loop.
_SimMetrics _runOneHourSimulation({
  required double rtf,
  required int vocalDurationMs,
  required int interludeDurationMs,
  List<({int atMs, String level})> thermalSchedule = const [
    (atMs: 0, level: 'normal'),
  ],
  bool seedInitialBootstrapTrack = true,
  bool keepBootstrapInCache = true,
  bool seedInitialInterlude = false,
  List<int> userSkipAtMs = const <int>[],
  List<int> stationCancelAtMs = const <int>[],
  int totalHorizonMs = 3600000,
}) {
  const maxTracks = EndlessRadioScheduler.defaultMaxCacheTracks;
  const maxBytes = EndlessRadioScheduler.defaultMaxCacheBytes;
  const bytesPerMs = 192;

  final scheduler = EndlessRadioScheduler(nextRandom01: () => 0.35);
  final tracker = RadioPlaybackTracker();
  final metrics = _SimMetrics();
  final cache = <_SimTrack>[];
  final readyQueue = <_SimTrack>[];

  var nextSeed = 1;
  var clockMs = 0;
  var thermalIdx = 0;
  var thermal = thermalSchedule.first.level;
  var skipIdx = 0;
  var cancelIdx = 0;
  var npuSleeping = false;
  var curInterludeRepeat = 0;
  var lastInterludeId = '';

  _SimTrack? playing;
  var playRemainingMs = 0;
  var gapAccumMs = 0;

  _SimTrack? inFlightTrack;
  var inFlightElapsedMs = 0;
  var inFlightRemainingMs = 0;

  void addToCache(_SimTrack t) {
    cache.add(t);
    while (cache.length > maxTracks ||
        cache.fold<int>(0, (s, x) => s + x.sizeBytes) > maxBytes) {
      final interludes = cache.where((x) => !x.isVocal).length;
      final victimIdx = cache.indexWhere((x) => x.isVocal || interludes > 1);
      cache.removeAt(victimIdx >= 0 ? victimIdx : 0);
    }
    final bytes = cache.fold<int>(0, (s, x) => s + x.sizeBytes);
    metrics.peakCacheTracks = max(metrics.peakCacheTracks, cache.length);
    metrics.peakCacheBytes = max(metrics.peakCacheBytes, bytes);
  }

  _SimTrack makeTrack({required bool isVocal, required int durationMs}) {
    final seed = nextSeed++;
    final id = '${isVocal ? 'v' : 'i'}_$seed';
    return _SimTrack(
      id: id,
      canonicalId: computeCanonicalTrackId(
        presetId: 'lofi_piano',
        seed: seed,
        lyricId: isVocal ? 'lyr_pool' : null,
      ),
      isVocal: isVocal,
      durationMs: durationMs,
      sizeBytes: durationMs * bytesPerMs + 44,
      createdAtMs: clockMs,
      seed: seed,
    );
  }

  void cancelInFlightNpu() {
    if (inFlightTrack == null) return;
    metrics.npuWastedMs += inFlightElapsedMs;
    inFlightTrack = null;
    inFlightElapsedMs = 0;
    inFlightRemainingMs = 0;
  }

  RadioRunwayDecision evaluateCurrent() {
    final catalog = cache.map((t) => t.toCatalog()).toList(growable: false);
    final queuedMs = readyQueue.fold<int>(0, (s, x) => s + x.durationMs);
    final runway = EndlessRadioScheduler.computeRunway(
      catalog: catalog,
      presetId: 'lofi_piano',
      remainingCurrentMs: playRemainingMs,
      queuedLocalDurationMs: queuedMs,
      hasPendingTransition: readyQueue.isNotEmpty || playing != null,
      voiceSwitch: true,
      effectiveRtf: rtf,
      thermalLevel: thermal,
      cacheTrackCount: cache.length,
      cacheBytes: cache.fold<int>(0, (s, x) => s + x.sizeBytes),
    );
    if (metrics.totalTurns > 0) {
      metrics.minSafeRunwayMs = min(metrics.minSafeRunwayMs, runway.safeRunwayMs);
    }
    return scheduler.evaluateRunway(
      ctx: tracker.buildContext(
        presetId: 'lofi_piano',
        wantVocal: true,
        thermalLevel: thermal,
        targetBpm: 88,
        rollingContinuation: false,
        nowMs: clockMs,
      ),
      catalog: catalog,
      runway: runway,
      npuCurrentlySleeping: npuSleeping,
    );
  }

  void startNextNpuIfAllowed(RadioRunwayDecision decision) {
    npuSleeping = decision.shouldSleepNpu;
    if (decision.shouldSleepNpu || decision.directive == RunwayThermalDirective.pauseCooldown) {
      return;
    }
    if (inFlightTrack != null) return;
    final buildInterlude = decision.shouldBuildInterlude;
    final dur = buildInterlude ? interludeDurationMs : vocalDurationMs;
    inFlightTrack = makeTrack(isVocal: !buildInterlude, durationMs: dur);
    inFlightElapsedMs = 0;
    final prefillOverhead = !buildInterlude
        ? EndlessRadioScheduler.defaultVoiceSwitchPrefillMs
        : 0;
    // Charge H (voice-switch prefill) once on producer; 2F overlap is charged
    // once per playback boundary below so full cycle matches exact 2*2F + H.
    inFlightRemainingMs = (dur * rtf).round() + prefillOverhead;
  }

  void startPlayingTrack(_SimTrack track, {required bool isFresh}) {
    if (metrics.totalTurns > 0) {
      metrics.transitionGapsMs.add(gapAccumMs);
    }
    gapAccumMs = 0;
    playing = track;
    // Account for real 2F crossfade/breathing transition overlap on every turn boundary.
    playRemainingMs = max(
      1000,
      track.durationMs - EndlessRadioScheduler.defaultTransitionOverlapMs,
    );
    metrics.totalTurns++;
    if (isFresh) {
      metrics.freshTurns++;
    } else {
      metrics.localTurns++;
    }
    if (!track.isVocal) {
      curInterludeRepeat = (track.id == lastInterludeId) ? curInterludeRepeat + 1 : 1;
      lastInterludeId = track.id;
      metrics.maxInterludeRepeatStreak =
          max(metrics.maxInterludeRepeatStreak, curInterludeRepeat);
    } else {
      curInterludeRepeat = 0;
      lastInterludeId = '';
    }
    track.lastPlayedAtMs = clockMs;
    tracker.beginTurn(canonicalId: track.canonicalId, isReplay: !isFresh);
    startNextNpuIfAllowed(evaluateCurrent());
  }

  if (seedInitialInterlude) {
    addToCache(makeTrack(isVocal: false, durationMs: interludeDurationMs));
  }
  if (seedInitialBootstrapTrack) {
    final v1 = makeTrack(isVocal: true, durationMs: vocalDurationMs);
    if (keepBootstrapInCache) addToCache(v1);
    readyQueue.add(v1);
  }

  while (clockMs < totalHorizonMs) {
    // 1. Apply any thermal boundary reached at clockMs (critical immediately
    // cancels in-flight background NPU just like native ThermalMonitor!).
    while (thermalIdx + 1 < thermalSchedule.length &&
        thermalSchedule[thermalIdx + 1].atMs <= clockMs) {
      thermalIdx++;
      thermal = thermalSchedule[thermalIdx].level;
      if (thermal == 'critical') cancelInFlightNpu();
    }

    // 2. Apply explicit station-switch cancel events (verifies npuWastedMs).
    while (cancelIdx < stationCancelAtMs.length &&
        stationCancelAtMs[cancelIdx] <= clockMs) {
      cancelIdx++;
      cancelInFlightNpu();
    }

    // 3. Apply user skip_next events (switches track immediately WITHOUT
    // cancelling in-flight background NPU!).
    while (skipIdx < userSkipAtMs.length && userSkipAtMs[skipIdx] <= clockMs) {
      skipIdx++;
      metrics.skipsHandled++;
      playing = null;
      playRemainingMs = 0;
    }

    // 4. If idle, start next playable track or enter honest cooldown / wait.
    var inCooldownStep = false;
    if (playing == null) {
      final decision = evaluateCurrent();
      if (decision.directive == RunwayThermalDirective.pauseCooldown) {
        metrics.cooldownPauses++;
        inCooldownStep = true;
      } else if (readyQueue.isNotEmpty) {
        startPlayingTrack(readyQueue.removeAt(0), isFresh: true);
      } else if (decision.slot != null &&
          decision.slot!.source != RadioSlotSource.fresh &&
          decision.slot!.track != null) {
        final local = cache.firstWhere((t) => t.id == decision.slot!.track!.id);
        startPlayingTrack(local, isFresh: false);
      } else {
        startNextNpuIfAllowed(decision);
      }
    }

    // 5. Compute exact next event timestamp.
    var nextEventMs = totalHorizonMs;
    if (playing != null && playRemainingMs > 0) {
      nextEventMs = min(nextEventMs, clockMs + playRemainingMs);
    }
    if (inFlightTrack != null && inFlightRemainingMs > 0) {
      nextEventMs = min(nextEventMs, clockMs + inFlightRemainingMs);
    }
    if (thermalIdx + 1 < thermalSchedule.length) {
      nextEventMs = min(nextEventMs, thermalSchedule[thermalIdx + 1].atMs);
    }
    if (skipIdx < userSkipAtMs.length) {
      nextEventMs = min(nextEventMs, userSkipAtMs[skipIdx]);
    }
    if (cancelIdx < stationCancelAtMs.length) {
      nextEventMs = min(nextEventMs, stationCancelAtMs[cancelIdx]);
    }
    // If paused in cooldown with no active work, advance to next thermal event or 15s tick.
    if (nextEventMs == totalHorizonMs && playing == null && inFlightTrack == null) {
      nextEventMs = min(totalHorizonMs, clockMs + 15000);
    }
    final dt = max(0, nextEventMs - clockMs);
    if (dt == 0) break;

    clockMs += dt;
    if (inCooldownStep) metrics.cooldownDurationMs += dt;
    if (playing != null) {
      playRemainingMs -= dt;
      if (playRemainingMs <= 0) {
        playing = null;
        playRemainingMs = 0;
      }
    } else if (metrics.totalTurns > 0) {
      gapAccumMs += dt;
    }

    if (inFlightTrack != null) {
      metrics.npuBusyMs += dt;
      if (thermal == 'critical') metrics.npuCriticalMs += dt;
      inFlightElapsedMs += dt;
      inFlightRemainingMs -= dt;
      if (inFlightRemainingMs <= 0) {
        final finished = inFlightTrack!;
        inFlightTrack = null;
        inFlightElapsedMs = 0;
        inFlightRemainingMs = 0;
        addToCache(finished);
        readyQueue.add(finished);
      }
    } else {
      metrics.npuIdleMs += dt;
    }
  }

  return metrics;
}

void main() {
  test('computeRunway & computeInterludeNetSurplusMs clamp negatives/huge RTF and reflect 2F+H full cycle', () {
    // Exact full-cycle formula: 29440 - 0.30*58240 - (2*2000 + 1500) = +6468 ms.
    expect(
      EndlessRadioScheduler.computeInterludeNetSurplusMs(
        vocalDurationMs: 58240,
        interludeDurationMs: 29440,
        rtf: 1.30,
        voiceSwitch: true,
      ),
      6468,
    );
    // Exact full-cycle formula: 29440 - 0.30*96640 - (2*2000 + 1500) = -5052 ms.
    expect(
      EndlessRadioScheduler.computeInterludeNetSurplusMs(
        vocalDurationMs: 96640,
        interludeDurationMs: 29440,
        rtf: 1.30,
        voiceSwitch: true,
      ),
      -5052,
    );
    // Negative durations cannot fabricate positive surplus; huge finite RTF never overflows `.round()`.
    expect(
      EndlessRadioScheduler.computeInterludeNetSurplusMs(
        vocalDurationMs: -100000,
        interludeDurationMs: -5000,
        rtf: 1.30,
      ),
      lessThanOrEqualTo(0),
    );
    expect(
      EndlessRadioScheduler.computeInterludeNetSurplusMs(
        vocalDurationMs: 58240,
        interludeDurationMs: 29440,
        rtf: double.maxFinite,
      ),
      lessThan(0),
    );

    final snap = EndlessRadioScheduler.computeRunway(
      catalog: const [],
      presetId: 'lofi_piano',
      remainingCurrentMs: 20000,
      queuedLocalDurationMs: 29440,
      inFlightBufferedAudioMs: 12000,
      hasPendingTransition: true,
      voiceSwitch: true,
      cacheTrackCount: 18,
      cacheBytes: 90 * 1024 * 1024,
    );
    expect(snap.safeRunwayMs, 20000 + 29440 - 3500);
    expect(snap.forecastRunwayMs, snap.safeRunwayMs + 12000);
    expect(snap.recommendedInterludeTarget, 1);
  });

  test('evaluateRunway enforces severe local-first, maxReplayStreak, pauseCooldown, and hysteresis', () async {
    final sched = EndlessRadioScheduler(nextRandom01: () => 0.5);
    final vocalTrack = RadioCatalogTrack(
      id: 'v_1',
      canonicalId: computeCanonicalTrackId(presetId: 'lofi_piano', seed: 1, lyricId: 'l1'),
      source: RadioSlotSource.favorite,
      presetId: 'lofi_piano',
      seed: 1,
      isVocal: true,
      durationMs: 58240,
    );

    // R5: severe thermal with local vocal track (and 0 interludes) MUST recharge locally, not burn NPU.
    final severeWithVocal = sched.evaluateRunway(
      ctx: const RadioSchedulerContext(presetId: 'lofi_piano', wantVocal: true, thermalLevel: 'severe'),
      catalog: [vocalTrack],
      runway: EndlessRadioScheduler.computeRunway(
        catalog: [vocalTrack],
        presetId: 'lofi_piano',
        remainingCurrentMs: 20000,
        queuedLocalDurationMs: 0,
        thermalLevel: 'severe',
      ),
    );
    expect(severeWithVocal.directive, RunwayThermalDirective.rechargeLocal);
    expect(severeWithVocal.slot?.track?.id, 'v_1');

    // R5: low-runway vocal recharge honors maxReplayStreak under non-severe thermal.
    final interlude = RadioCatalogTrack(
      id: 'i_1',
      canonicalId: computeCanonicalTrackId(presetId: 'lofi_piano', seed: 2),
      source: RadioSlotSource.cached,
      presetId: 'lofi_piano',
      seed: 2,
      isVocal: false,
      durationMs: 29440,
    );
    final streakBroken = sched.evaluateRunway(
      ctx: const RadioSchedulerContext(
        presetId: 'lofi_piano',
        wantVocal: true,
        thermalLevel: 'normal',
        consecutiveReplayCount: EndlessRadioScheduler.maxReplayStreak,
      ),
      catalog: [interlude],
      runway: EndlessRadioScheduler.computeRunway(
        catalog: [interlude],
        presetId: 'lofi_piano',
        remainingCurrentMs: 10000,
        queuedLocalDurationMs: 0,
      ),
    );
    expect(streakBroken.slot?.source, RadioSlotSource.fresh);

    // Sleep/wake hysteresis: >=180s sleeps, stays sleeping at 130s, wakes at 95s.
    final sleep180 = sched.evaluateRunway(
      ctx: const RadioSchedulerContext(presetId: 'lofi_piano', wantVocal: true, thermalLevel: 'normal'),
      catalog: [interlude],
      runway: EndlessRadioScheduler.computeRunway(
        catalog: [interlude],
        presetId: 'lofi_piano',
        remainingCurrentMs: 185000,
        queuedLocalDurationMs: 0,
      ),
    );
    expect([sleep180.directive, sleep180.shouldSleepNpu], [RunwayThermalDirective.sleepCool, true]);
    expect(
      sched.evaluateRunway(
        ctx: const RadioSchedulerContext(presetId: 'lofi_piano', wantVocal: true, thermalLevel: 'normal'),
        catalog: [interlude],
        runway: EndlessRadioScheduler.computeRunway(
          catalog: [interlude],
          presetId: 'lofi_piano',
          remainingCurrentMs: 130000,
          queuedLocalDurationMs: 0,
        ),
        npuCurrentlySleeping: true,
      ).shouldSleepNpu,
      isTrue,
    );
    expect(
      sched.evaluateRunway(
        ctx: const RadioSchedulerContext(presetId: 'lofi_piano', wantVocal: true, thermalLevel: 'normal'),
        catalog: [interlude],
        runway: EndlessRadioScheduler.computeRunway(
          catalog: [interlude],
          presetId: 'lofi_piano',
          remainingCurrentMs: 95000,
          queuedLocalDurationMs: 0,
        ),
        npuCurrentlySleeping: true,
      ).shouldSleepNpu,
      isFalse,
    );

    // R2 & R3 controller invariants:
    // - R_safe uses seekableMs (not ungenerated durationMs) during live stream;
    // - pausedWaitingCooldown is false while playing, true when idle+critical+empty;
    // - tapping play on empty critical station does NOT start NPU!
    final fake = FakeVoicePlatformBridge();
    final ctrl = MusicRadioController(bridge: fake);
    addTearDown(ctrl.dispose);
    await ctrl.activate(engineGeneration: 1);

    await ctrl.togglePlayPause();
    final seg1 = fake.musicStartCalls.last.segmentId;
    fake.emitMusicEvent(MusicPlaybackEvent(
      state: MusicPlaybackState.playing,
      segmentId: seg1,
      positionMs: 4000,
      seekableMs: 12000,
      durationMs: 96640,
      thermalLevel: 'critical',
      eventSeq: 1,
    ));
    await pumpEventQueue();
    expect(ctrl.runwaySnapshot.safeRunwayMs, 8000);
    expect(ctrl.runwaySnapshot.forecastRunwayMs, 8000 + (96640 - 12000));
    expect(ctrl.pausedWaitingCooldown, isFalse);

    await ctrl.stop();
    fake.emitMusicEvent(const MusicPlaybackEvent(
      state: MusicPlaybackState.idle,
      segmentId: '',
      thermalLevel: 'critical',
      eventSeq: 2,
    ));
    await pumpEventQueue();
    expect(ctrl.runwaySnapshot.safeRunwayMs, 0);
    expect(ctrl.pausedWaitingCooldown, isTrue);
    // R3a: stop -> critical -> Play -> normal starts actual generation cleanly
    // in BOTH radio AND lockedOneShot, and Stop cancels pending start (no restart).
    final startsBefore = fake.musicStartCalls.length;
    await ctrl.togglePlayPause();
    expect(fake.musicStartCalls.length, startsBefore);
    expect([ctrl.pendingStartAfterCooldown, ctrl.waitingForLatePrebuffer], [true, false]);
    fake.emitMusicEvent(const MusicPlaybackEvent(
      state: MusicPlaybackState.idle,
      segmentId: '',
      thermalLevel: 'normal',
      eventSeq: 3,
    ));
    await pumpEventQueue();
    expect(ctrl.pausedWaitingCooldown, isFalse);
    expect(ctrl.pendingStartAfterCooldown, isFalse);
    expect(fake.musicStartCalls.length, startsBefore + 1);

    // R3a cancel check: Stop during pending cooldown cancels restart on cooling.
    await ctrl.stop();
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: '', thermalLevel: 'critical', eventSeq: 4));
    await pumpEventQueue();
    await ctrl.togglePlayPause();
    expect(ctrl.pendingStartAfterCooldown, isTrue);
    await ctrl.stop();
    expect(ctrl.pendingStartAfterCooldown, isFalse);
    final startsAfterCancel = fake.musicStartCalls.length;
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: '', thermalLevel: 'normal', eventSeq: 5));
    await pumpEventQueue();
    expect(fake.musicStartCalls.length, startsAfterCancel);

    // R3a: lockedOneShot recovery AND cancel-via-stop + localPreview invalidation.
    final lockDraft = (await ctrl.saveLyricDraft(title: 'L', rawLyrics: '[verse]\nCool down'))!;
    await ctrl.lockLyric(lockDraft.id, startImmediately: false);
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: '', thermalLevel: 'critical', eventSeq: 6));
    await pumpEventQueue();
    final startsBeforeLock = fake.musicStartCalls.length;
    await ctrl.togglePlayPause();
    expect(ctrl.pendingStartAfterCooldown, isTrue);
    await ctrl.stop();
    expect(ctrl.pendingStartAfterCooldown, isFalse);
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: '', thermalLevel: 'normal', eventSeq: 7));
    await pumpEventQueue();
    expect(fake.musicStartCalls.length, startsBeforeLock);

    // Locked recovery succeeds when not cancelled; direct local preview invalidates pending start.
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: '', thermalLevel: 'critical', eventSeq: 8));
    await pumpEventQueue();
    await ctrl.togglePlayPause();
    expect(ctrl.pendingStartAfterCooldown, isTrue);
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: '', thermalLevel: 'normal', eventSeq: 9));
    await pumpEventQueue();
    expect(fake.musicStartCalls.length, startsBeforeLock + 1);
    await ctrl.unlockLyricToRadio(startImmediately: false);
    await ctrl.stop();
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: '', thermalLevel: 'critical', eventSeq: 10));
    await pumpEventQueue();
    await ctrl.togglePlayPause();
    expect(ctrl.pendingStartAfterCooldown, isTrue);
    await ctrl.playFavorite('fav_preview');
    expect(ctrl.pendingStartAfterCooldown, isFalse);

    // R3a deletion check: deleting pinned lyric or selected custom station clears pending cooldown start!
    final delLyric = (await ctrl.saveLyricDraft(title: 'Del', rawLyrics: '[verse]\nBye'))!;
    await ctrl.lockLyric(delLyric.id, startImmediately: false);
    await ctrl.stop();
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: '', thermalLevel: 'critical', eventSeq: 11));
    await pumpEventQueue();
    await ctrl.togglePlayPause();
    expect(ctrl.pendingStartAfterCooldown, isTrue);
    final startsBeforeDelLyric = fake.musicStartCalls.length;
    await ctrl.deleteLyricDraft(delLyric.id);
    expect(ctrl.pendingStartAfterCooldown, isFalse);
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: '', thermalLevel: 'normal', eventSeq: 12));
    await pumpEventQueue();
    expect(fake.musicStartCalls.length, startsBeforeDelLyric);

    final customSt = (await ctrl.createCustomStation(name: 'TmpSt', frequencyMhz: 99.9, paletteIndex: 0, caption: 'soft piano', bpm: 88, select: false))!;
    await ctrl.selectStation(customSt.id, startImmediately: false);
    await ctrl.stop();
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: '', thermalLevel: 'critical', eventSeq: 13));
    await pumpEventQueue();
    await ctrl.togglePlayPause();
    expect(ctrl.pendingStartAfterCooldown, isTrue);
    final startsBeforeDelSt = fake.musicStartCalls.length;
    await ctrl.deleteCustomStation(customSt.id);
    expect(ctrl.pendingStartAfterCooldown, isFalse);
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: '', thermalLevel: 'normal', eventSeq: 14));
    await pumpEventQueue();
    expect(fake.musicStartCalls.length, startsBeforeDelSt);

    // R2 promoted: live A (28s seekable) -> unready promoted B (stale 28s nonzero!) -> Pause keeps R_safe==0 & R_forecast==29440!
    await ctrl.applyTune(const MusicTuneConfig(presetId: 'city_pop'), startImmediately: true);
    final segA = fake.musicStartCalls.last.segmentId;
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: segA, positionMs: 2000, seekableMs: 28000, durationMs: 29440, eventSeq: 15));
    await pumpEventQueue();
    expect(ctrl.runwaySnapshot.safeRunwayMs, 26000);
    fake.emitMusicEvent(const MusicPlaybackEvent(state: MusicPlaybackState.generating, segmentId: 'seg_promoted_b', handoffTargetSegmentId: 'seg_promoted_b', positionMs: 0, seekableMs: 28000, durationMs: 29440, promotedBuffering: true, eventSeq: 16));
    await pumpEventQueue();
    expect([ctrl.runwaySnapshot.safeRunwayMs, ctrl.runwaySnapshot.forecastRunwayMs], [0, 29440]);
    await ctrl.togglePlayPause();
    expect([ctrl.state, ctrl.runwaySnapshot.safeRunwayMs, ctrl.runwaySnapshot.forecastRunwayMs], [MusicPlaybackState.paused, 0, 29440]);

    // R3b: vocal station with ONLY local instrumental under critical thermal plays it immediately!
    final vocalDraft = (await ctrl.saveLyricDraft(title: 'V', rawLyrics: '[verse]\nHello vocal'))!;
    fake.musicSessionHistory = const MusicSessionHistory(tracks: [
      MusicCachedTrack(id: 'inst_1', title: 'Inst', presetId: 'city_pop', seed: 7, caption: 'c', durationMs: 29440, sizeBytes: 100, createdAtMs: 1),
    ]);
    await ctrl.loadSessionHistory();
    await ctrl.applyTune(MusicTuneConfig(presetId: 'city_pop', customLyrics: vocalDraft.rawLyrics, activeLyricId: vocalDraft.id), startImmediately: false);
    await ctrl.stop();
    fake.emitMusicEvent(const MusicPlaybackEvent(
      state: MusicPlaybackState.idle,
      segmentId: '',
      thermalLevel: 'critical',
      eventSeq: 17,
    ));
    await pumpEventQueue();
    expect(ctrl.pausedWaitingCooldown, isFalse);
    await ctrl.togglePlayPause();
    expect(fake.musicPlayedCachedTracks.last.id, 'inst_1');
  });

  test('R3 regressions: severe instrumental sleeps NPU, slot arbitration replaces pre-staged V with I, RTF ignores EOF fallback, and 1-cycle sim matches +6468/-5052ms', () async {
    // 1. Severe + instrumental + local + safe=20s sleeps NPU (0 prebuffer calls).
    final sched = EndlessRadioScheduler(nextRandom01: () => 0.0);
    final instTrack = RadioCatalogTrack(
      id: 'inst_sev',
      canonicalId: computeCanonicalTrackId(presetId: 'lofi_piano', seed: 11),
      source: RadioSlotSource.cached,
      presetId: 'lofi_piano',
      seed: 11,
      isVocal: false,
      durationMs: 29440,
    );
    final sevInstDecision = sched.evaluateRunway(
      ctx: const RadioSchedulerContext(presetId: 'lofi_piano', wantVocal: false, thermalLevel: 'severe'),
      catalog: [instTrack],
      runway: EndlessRadioScheduler.computeRunway(
        catalog: [instTrack],
        presetId: 'lofi_piano',
        remainingCurrentMs: 20000,
        queuedLocalDurationMs: 0,
        thermalLevel: 'severe',
      ),
    );
    expect([sevInstDecision.directive, sevInstDecision.shouldSleepNpu], [RunwayThermalDirective.rechargeLocal, true]);

    // 2. Controller: severe instrumental crosses 70% trigger -> stages inst_sev AND triggers 0 prebuffers.
    var fakeClockMs = 10000;
    final fake = FakeVoicePlatformBridge()
      ..musicSessionHistory = const MusicSessionHistory(tracks: [
        MusicCachedTrack(id: 'inst_sev', title: 'Inst', presetId: 'lofi_piano', seed: 11, caption: 'c', durationMs: 29440, sizeBytes: 100, createdAtMs: 1),
      ]);
    final ctrl = MusicRadioController(bridge: fake, nowMs: () => fakeClockMs);
    addTearDown(ctrl.dispose);
    await ctrl.activate(engineGeneration: 1);
    await ctrl.applyTune(const MusicTuneConfig(presetId: 'lofi_piano'), startImmediately: true);
    final s1 = fake.musicStartCalls.last.segmentId;
    final prebufBeforeSevere = fake.musicPrebufferCalls.length;
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: s1, positionMs: 22000, seekableMs: 29440, durationMs: 29440, thermalLevel: 'severe', eventSeq: 1));
    await pumpEventQueue();
    expect(fake.musicStageLocalNextCalls.any((c) => c.id == 'inst_sev'), isTrue);
    expect(fake.musicPrebufferCalls.length, prebufBeforeSevere);

    // Verified renderComplete updates observedRtf (36608/28160=1.30); a separate timed segment hitting EOF fallback does NOT pollute observedRtf!
    fakeClockMs += 36608;
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: s1, positionMs: 23000, durationMs: 29440, renderComplete: true, thermalLevel: 'normal', eventSeq: 2));
    await pumpEventQueue();
    expect(ctrl.observedRtf, closeTo(1.30, 0.02));
    await ctrl.applyTune(const MusicTuneConfig(presetId: 'rainy_jazz'), startImmediately: true);
    final s2 = fake.musicStartCalls.last.segmentId;
    fakeClockMs += 60000; // would yield RTF 2.13 if erroneously sampled by EOF fallback
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: s2, positionMs: 15000, durationMs: 28160, eventSeq: 3));
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.idle, segmentId: s2, positionMs: 28160, durationMs: 28160, eventSeq: 4));
    await pumpEventQueue();
    expect(ctrl.observedRtf, closeTo(1.30, 0.02));

    // Pre-staged vocal V is replaced by interlude I: ready clears immediately during loading, and failed staging leaves zero phantom readiness!
    fake.musicFavorites = const [
      MusicFavorite(id: 'fav_v1', title: 'Vocal1', presetId: 'city_pop', seed: 21, caption: 'c', durationMs: 58240, sizeBytes: 200, createdAtMs: 1, lyricId: 'lyr_1'),
    ];
    fake.musicSessionHistory = const MusicSessionHistory(tracks: [
      MusicCachedTrack(id: 'inst_c1', title: 'Inst1', presetId: 'city_pop', seed: 22, caption: 'c', durationMs: 29440, sizeBytes: 100, createdAtMs: 1),
    ]);
    await ctrl.loadFavorites();
    await ctrl.loadSessionHistory();
    await ctrl.applyTune(const MusicTuneConfig(presetId: 'city_pop', customLyrics: '[verse]\nTest vocal line', activeLyricId: 'lyr_1'), startImmediately: true);
    final vLive = fake.musicStartCalls.last.segmentId;
    fake.musicStageLocalNextResult = false;
    fake.emitMusicEvent(MusicPlaybackEvent(state: MusicPlaybackState.playing, segmentId: vLive, positionMs: 21000, seekableMs: 58240, durationMs: 58240, npuReleased: true, stagedReplayReady: true, stagedReplayGen: 1, stagedReplayTrackId: 'fav_v1', stagedReplaySource: 'favorite', eventSeq: 5));
    await pumpEventQueue();
    expect(fake.musicStageLocalNextCalls.any((c) => c.id == 'inst_c1'), isTrue);
    expect([ctrl.stagedReplayReady, ctrl.stagedReplayLoading], [false, false]);

    // 3. Single-cycle real simulation clock matches exact +6468 ms surplus & -5052 ms deficit!
    final simSurplus = _runOneHourSimulation(
      rtf: 1.30,
      vocalDurationMs: 58240,
      interludeDurationMs: 29440,
      seedInitialBootstrapTrack: true,
      seedInitialInterlude: true,
      totalHorizonMs: 83680, // V1 (56240) + I1 (27440)
    );
    expect(simSurplus.transitionGapsMs, [0]);
    expect(simSurplus.npuIdleMs, 6468);

    final simDeficit = _runOneHourSimulation(
      rtf: 1.30,
      vocalDurationMs: 96640,
      interludeDurationMs: 29440,
      seedInitialBootstrapTrack: true,
      keepBootstrapInCache: false,
      seedInitialInterlude: true,
      totalHorizonMs: 128000, // V1 (94640) + I1 (27440) + 5052ms gap -> V2 starts at 127132
    );
    expect(simDeficit.transitionGapsMs, [0, 5052]);
  });

  test('1-hour event-driven simulation: warm RTF=1.20 achieves 0ms P95 gap, bounded cache, and NPU sleep', () {
    final m = _runOneHourSimulation(
      rtf: 1.20,
      vocalDurationMs: 58240,
      interludeDurationMs: 29440,
    );
    expect(m.totalTurns, greaterThan(45));
    expect(m.freshRatio, greaterThan(0.45));
    expect(m.percentileGapMs(0.95), 0);
    expect(m.peakCacheTracks, lessThanOrEqualTo(EndlessRadioScheduler.defaultMaxCacheTracks));
    expect(m.peakCacheBytes, lessThanOrEqualTo(EndlessRadioScheduler.defaultMaxCacheBytes));
    expect(m.maxInterludeRepeatStreak, lessThanOrEqualTo(2));
    expect(m.npuBusyRatio, lessThan(0.99));
  });

  test('1-hour event-driven simulation: 41C hot RTF=1.30 long 96.64s songs stay bounded within cache caps', () {
    final m = _runOneHourSimulation(
      rtf: 1.30,
      vocalDurationMs: 96640,
      interludeDurationMs: 29440,
    );
    expect(m.totalTurns, greaterThan(35));
    expect(m.freshRatio, greaterThan(0.35));
    expect(m.percentileGapMs(0.50), 0);
    expect(m.percentileGapMs(0.95), lessThanOrEqualTo(15000));
    expect(m.peakCacheTracks, lessThanOrEqualTo(EndlessRadioScheduler.defaultMaxCacheTracks));
    expect(m.peakCacheBytes, lessThanOrEqualTo(EndlessRadioScheduler.defaultMaxCacheBytes));
  });

  test('1-hour event-driven simulation: thermal spike (RTF=1.35 -> critical -> normal) has 0 critical NPU & clean recovery', () {
    const spikeSchedule = [
      (atMs: 0, level: 'normal'),
      (atMs: 600000, level: 'moderate'),
      (atMs: 1200000, level: 'severe'),
      (atMs: 1800000, level: 'critical'),
      (atMs: 2400000, level: 'normal'),
    ];
    final withCache = _runOneHourSimulation(
      rtf: 1.35,
      vocalDurationMs: 58240,
      interludeDurationMs: 29440,
      thermalSchedule: spikeSchedule,
    );
    expect(withCache.npuCriticalMs, 0);
    expect(withCache.cooldownPauses, 0);
    expect(withCache.freshTurns, greaterThan(10));
    expect(withCache.percentileGapMs(0.50), 0);

    final emptyCritical = _runOneHourSimulation(
      rtf: 1.35,
      vocalDurationMs: 58240,
      interludeDurationMs: 29440,
      seedInitialBootstrapTrack: false,
      thermalSchedule: const [
        (atMs: 0, level: 'critical'),
        (atMs: 120000, level: 'normal'),
      ],
    );
    expect(emptyCritical.npuCriticalMs, 0);
    expect(emptyCritical.cooldownPauses, greaterThanOrEqualTo(1));
    expect(emptyCritical.cooldownDurationMs, 120000);
    expect(emptyCritical.freshTurns, greaterThan(20));
  });

  test('1-hour event-driven simulation: rapid skip_next wastes 0ms NPU while explicit cancel genuinely accounts waste', () {
    final skips = <int>[120000, 128000, 136000, 600000, 610000, 1200000, 1205000];
    final skipped = _runOneHourSimulation(
      rtf: 1.25,
      vocalDurationMs: 58240,
      interludeDurationMs: 29440,
      userSkipAtMs: skips,
    );
    expect(skipped.skipsHandled, skips.length);
    expect(skipped.npuWastedMs, 0);
    expect(skipped.percentileGapMs(0.95), lessThanOrEqualTo(5000));

    // Contrast check: mid-flight station cancel genuinely records wasted NPU time!
    final cancelled = _runOneHourSimulation(
      rtf: 1.25,
      vocalDurationMs: 58240,
      interludeDurationMs: 29440,
      stationCancelAtMs: const [15000],
    );
    expect(cancelled.npuWastedMs, greaterThan(0));
  });
}
