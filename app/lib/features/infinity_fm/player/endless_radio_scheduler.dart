/// Pure-Dart H-EARS (Heat-Aware Endless Adaptive Radio Scheduler) for
/// Infinity FM non-Rolling continuous radio playlists.
///
/// Intentionally free of Flutter UI and model imports so every scheduling
/// invariant is deterministically testable in pure Dart.
library;

import 'dart:convert';
import 'dart:math';

import '../../../core/platform/models/music_playback_state.dart';
import 'music_radio_policy.dart';

/// High-level thermal & inventory directive produced by [EndlessRadioScheduler.evaluateRunway].
enum RunwayThermalDirective {
  normal,
  rechargeLocal,
  pauseCooldown,
  sleepCool,
}

/// Deterministic safe/forecast runway & cache-headroom snapshot for a station.
class RadioRunwaySnapshot {
  const RadioRunwaySnapshot({
    required this.safeRunwayMs,
    required this.forecastRunwayMs,
    required this.interludeCount,
    this.effectiveRtf = 1.25,
    this.thermalLevel = 'normal',
    this.cacheTrackCount = 0,
    this.cacheBytes = 0,
    this.maxCacheTracks = EndlessRadioScheduler.defaultMaxCacheTracks,
    this.maxCacheBytes = EndlessRadioScheduler.defaultMaxCacheBytes,
  });

  final int safeRunwayMs;
  final int forecastRunwayMs;
  final int interludeCount;
  final double effectiveRtf;
  final String thermalLevel;
  final int cacheTrackCount;
  final int cacheBytes;
  final int maxCacheTracks;
  final int maxCacheBytes;

  bool hasCacheHeadroomFor(int estimatedBytes) =>
      cacheTrackCount < maxCacheTracks &&
      cacheBytes + (estimatedBytes > 0 ? estimatedBytes : 0) <= maxCacheBytes;

  /// Under tight global cache pressure (`>= 75%` of 24-track / 140 MiB cap),
  /// prioritize keeping 1 reusable interlude per station rather than expanding.
  int get recommendedInterludeTarget {
    final tightTracks = cacheTrackCount * 4 >= maxCacheTracks * 3;
    final tightBytes = cacheBytes * 4 >= maxCacheBytes * 3;
    return (tightTracks || tightBytes) ? 1 : 4;
  }
}

/// Immutable runway-aware scheduling decision emitted by [EndlessRadioScheduler.evaluateRunway].
class RadioRunwayDecision {
  const RadioRunwayDecision({
    required this.directive,
    required this.slot,
    required this.shouldBuildInterlude,
    required this.shouldSleepNpu,
    required this.snapshot,
  });

  final RunwayThermalDirective directive;
  final ScheduledRadioSlot? slot;
  final bool shouldBuildInterlude;
  final bool shouldSleepNpu;
  final RadioRunwaySnapshot snapshot;
}

/// Origin tier of a scheduled radio slot.
enum RadioSlotSource {
  fresh,
  favorite,
  cached;

  static RadioSlotSource fromWire(String? raw) => switch (raw?.trim().toLowerCase()) {
    'favorite' => RadioSlotSource.favorite,
    'cached' => RadioSlotSource.cached,
    _ => RadioSlotSource.fresh,
  };

  String get wireName => name;
}

/// Transition curve requested when staging a local replay track into native.
enum RadioTransitionStyle {
  albumBreathingGap('ALBUM_BREATHING_GAP'),
  harmonicSoftBlend('HARMONIC_SOFT_BLEND');

  const RadioTransitionStyle(this.wireName);
  final String wireName;
}

/// Lightweight per-track listening feedback counters persisted in sidecar JSON.
class RadioTrackStats {
  const RadioTrackStats({
    this.completeCount = 0,
    this.replayCount = 0,
    this.earlySkipCount = 0,
    this.lastPlayedAtMs = 0,
  });

  final int completeCount;
  final int replayCount;
  final int earlySkipCount;
  final int lastPlayedAtMs;

  static const RadioTrackStats empty = RadioTrackStats();
}

/// Unified catalog entry merging `MusicFavorite` (Tier F) and
/// `MusicCachedTrack` (Tier C), deduplicated by [canonicalId].
class RadioCatalogTrack {
  const RadioCatalogTrack({
    required this.id,
    required this.canonicalId,
    required this.source,
    required this.presetId,
    required this.seed,
    this.bpm,
    this.keyscale = '',
    this.isVocal = false,
    this.durationMs = 0,
    this.createdAtMs = 0,
    this.lastAccessedAtMs = 0,
    this.lyricId,
    this.stats = RadioTrackStats.empty,
  });

  final String id;
  final String canonicalId;
  final RadioSlotSource source;
  final String presetId;
  final int seed;
  final int? bpm;
  final String keyscale;
  final bool isVocal;
  final int durationMs;
  final int createdAtMs;
  final int lastAccessedAtMs;
  final String? lyricId;
  final RadioTrackStats stats;

  bool get isFavorite => source == RadioSlotSource.favorite;

  int get effectiveLastPlayedAtMs =>
      stats.lastPlayedAtMs > 0 ? stats.lastPlayedAtMs : lastAccessedAtMs;
}

/// Immutable decision emitted by [EndlessRadioScheduler.scheduleNext].
class ScheduledRadioSlot {
  const ScheduledRadioSlot({
    required this.source,
    this.track,
    this.transitionStyle = RadioTransitionStyle.albumBreathingGap,
    this.isGapFill = false,
  });

  const ScheduledRadioSlot.fresh()
    : source = RadioSlotSource.fresh,
      track = null,
      transitionStyle = RadioTransitionStyle.albumBreathingGap,
      isGapFill = false;

  final RadioSlotSource source;
  final RadioCatalogTrack? track;
  final RadioTransitionStyle transitionStyle;
  final bool isGapFill;
}

/// Input snapshot describing the active station, thermal state, and history.
class RadioSchedulerContext {
  const RadioSchedulerContext({
    required this.presetId,
    required this.wantVocal,
    required this.thermalLevel,
    this.targetBpm,
    this.rollingContinuation = false,
    this.forceFreshIntent = false,
    this.consecutiveReplayCount = 0,
    this.consecutiveFreshCount = 0,
    this.recentCanonicalIds = const [],
    this.allowedPoolLyricIds = const {},
    this.enforcePoolForVocals = false,
    this.nowMs = 0,
  });

  final String presetId;
  final bool wantVocal;
  final String thermalLevel;
  final int? targetBpm;
  final bool rollingContinuation;
  final bool forceFreshIntent;
  final int consecutiveReplayCount;
  final int consecutiveFreshCount;

  /// Canonical IDs played in this session, oldest first / newest last.
  final List<String> recentCanonicalIds;

  /// Committed `inRadioPool == true` lyric IDs eligible for vocal replay in
  /// free radio turns (empty when `allowsRandomVocals == false`).
  final Set<String> allowedPoolLyricIds;

  /// When true (free radio), every vocal candidate MUST match
  /// [allowedPoolLyricIds] even when [wantVocal] is true so private/revoked
  /// cached vocal tracks can never be auto-staged or auto-replayed.
  final bool enforcePoolForVocals;
  final int nowMs;
}

/// Deterministic, cross-platform (Kotlin & Dart identical) canonical track key.
/// Uses two independent 32-bit FNV-1a lanes encoded as `cid_<16 lowercase hex>`
/// so the output always satisfies `^[A-Za-z0-9_-]{1,64}$`.
String computeCanonicalTrackId({
  required String presetId,
  required int seed,
  String? lyricId,
}) {
  final p = presetId.trim();
  final s = seed < 0 ? 0 : seed;
  final l = lyricId?.trim() ?? '';
  final input = '$p|$s|$l';

  var h1 = 0x811c9dc5;
  var h2 = 0x050c5d1f;
  for (final byte in utf8.encode(input)) {
    final b = byte & 0xFF;
    h1 ^= b;
    h1 = (h1 * 0x01000193) & 0xFFFFFFFF;
    h2 ^= b;
    h2 = (h2 * 0x01000193) & 0xFFFFFFFF;
  }
  final hex1 = h1.toRadixString(16).padLeft(8, '0');
  final hex2 = h2.toRadixString(16).padLeft(8, '0');
  return 'cid_$hex1$hex2';
}

/// Pure-Dart playback turn tracker keeping monotonic `playTurnId`, per-turn
/// idempotent scheduling gates, recent canonical IDs, replay/fresh streaks, and
/// safe positive seed floor advancement out of `MusicRadioController`.
class RadioPlaybackTracker {
  RadioPlaybackTracker({this.maxRecent = 32});

  final int maxRecent;
  final List<String> _recentCanonicalIds = [];
  int _consecutiveReplayCount = 0;
  int _consecutiveFreshCount = 0;
  int _playTurnId = 0;
  int _scheduledPlayTurnId = -1;

  List<String> get recentCanonicalIds => List<String>.unmodifiable(_recentCanonicalIds);
  int get consecutiveReplayCount => _consecutiveReplayCount;
  int get consecutiveFreshCount => _consecutiveFreshCount;
  int get playTurnId => _playTurnId;
  int get scheduledPlayTurnId => _scheduledPlayTurnId;

  /// Advances to a brand-new playback turn (even when repeating the exact same
  /// track ID in `critical` thermal single-track loops).
  int beginTurn({
    required String canonicalId,
    required bool isReplay,
  }) {
    _playTurnId++;
    if (canonicalId.isNotEmpty) {
      _recentCanonicalIds.add(canonicalId);
      if (_recentCanonicalIds.length > maxRecent) {
        _recentCanonicalIds.removeRange(0, _recentCanonicalIds.length - maxRecent);
      }
    }
    if (isReplay) {
      _consecutiveReplayCount++;
      _consecutiveFreshCount = 0;
    } else {
      _consecutiveFreshCount++;
      _consecutiveReplayCount = 0;
    }
    return _playTurnId;
  }

  /// Backward-compatible alias for [beginTurn].
  void recordStarted({
    required String canonicalId,
    required bool isReplay,
  }) {
    beginTurn(canonicalId: canonicalId, isReplay: isReplay);
  }

  /// Strictly claims scheduling rights at most once per [playTurnId] so racing
  /// native `playing` events and method-channel receipts never double-schedule.
  bool tryClaimScheduleTurn() {
    if (_scheduledPlayTurnId == _playTurnId) return false;
    _scheduledPlayTurnId = _playTurnId;
    return true;
  }

  /// Releases the current turn's scheduling claim so retriable cancellations
  /// (e.g., `thermal_critical` recovery or bounded error retry) can reschedule.
  void releaseScheduleTurn() {
    if (_scheduledPlayTurnId == _playTurnId) {
      _scheduledPlayTurnId = -1;
    }
  }

  /// Returns a safe non-negative 31-bit seed avoiding any persisted seed in
  /// [existingSeeds] (and honoring legal `seed == 0` when unused), handling
  /// upper-bound wraparound without colliding against existing tracks.
  static int advanceSeedPast(int currentNextSeed, Iterable<int> existingSeeds) {
    const int maxSafeSeed = 0x7FFFFFFF;
    final used = <int>{};
    for (final s in existingSeeds) {
      if (s >= 0 && s <= maxSafeSeed) {
        used.add(s);
      }
    }
    var next = currentNextSeed.clamp(0, maxSafeSeed);
    if (next == 0 && !used.contains(0)) {
      return 0;
    }
    for (final s in used) {
      if (s < maxSafeSeed && s >= next) {
        next = s + 1;
      } else if (s == maxSafeSeed && next == maxSafeSeed) {
        next = 0;
      }
    }
    if (used.contains(next)) {
      for (var candidate = 0; candidate <= maxSafeSeed; candidate++) {
        if (!used.contains(candidate)) return candidate;
      }
    }
    return next;
  }

  RadioSchedulerContext buildContext({
    required String presetId,
    required bool wantVocal,
    required String thermalLevel,
    required int? targetBpm,
    required bool rollingContinuation,
    required int nowMs,
    bool forceFreshIntent = false,
    Set<String> allowedPoolLyricIds = const {},
    bool enforcePoolForVocals = false,
  }) => RadioSchedulerContext(
    presetId: presetId,
    wantVocal: wantVocal,
    thermalLevel: thermalLevel,
    targetBpm: targetBpm,
    rollingContinuation: rollingContinuation,
    forceFreshIntent: forceFreshIntent,
    consecutiveReplayCount: _consecutiveReplayCount,
    consecutiveFreshCount: _consecutiveFreshCount,
    recentCanonicalIds: recentCanonicalIds,
    allowedPoolLyricIds: allowedPoolLyricIds,
    enforcePoolForVocals: enforcePoolForVocals,
    nowMs: nowMs,
  );
}

/// Heat-aware endless radio scheduler balancing Fresh NPU creation, permanent
/// Favorites, and local History cache replay.
class EndlessRadioScheduler {
  EndlessRadioScheduler({double Function()? nextRandom01})
    : _nextRandom01 = nextRandom01 ?? _defaultRandom;

  static const int maxReplayStreak = 3;
  static const int maxCooldownSize = 6;
  static const int earlySkipBanThreshold = 2;
  static const double favoriteWeightMultiplier = 3.0;
  static const double historyWeightMultiplier = 1.0;

  static final Random _sharedRandom = Random();
  static double _defaultRandom() => _sharedRandom.nextDouble();

  final double Function() _nextRandom01;

  /// Merges [favorites] and [history] deduplicated by canonical ID.
  /// Favorites always take precedence over cached duplicates.
  static List<RadioCatalogTrack> buildUnifiedCatalog({
    required Iterable<RadioCatalogTrack> favorites,
    required Iterable<RadioCatalogTrack> history,
  }) {
    final byCanonical = <String, RadioCatalogTrack>{};
    for (final fav in favorites) {
      if (fav.id.isEmpty) continue;
      final key = fav.canonicalId.isNotEmpty
          ? fav.canonicalId
          : computeCanonicalTrackId(
              presetId: fav.presetId,
              seed: fav.seed,
              lyricId: fav.lyricId,
            );
      byCanonical[key] = fav;
    }
    for (final cached in history) {
      if (cached.id.isEmpty) continue;
      final key = cached.canonicalId.isNotEmpty
          ? cached.canonicalId
          : computeCanonicalTrackId(
              presetId: cached.presetId,
              seed: cached.seed,
              lyricId: cached.lyricId,
            );
      byCanonical.putIfAbsent(key, () => cached);
    }
    return byCanonical.values.toList(growable: false);
  }

  /// Dynamic anti-repetition cooldown window:
  /// - `N == 0` -> 0
  /// - `N == 1` -> 1 (prevents immediately replaying track #1)
  /// - `N >= 2` -> `min(6, max(1, floor(N / 2)))`
  static int cooldownWindowSize(int bucketSize) {
    if (bucketSize <= 0) return 0;
    if (bucketSize == 1) return 1;
    return min(maxCooldownSize, max(1, bucketSize ~/ 2));
  }

  /// Same-channel, same-vocal pool excluding non-favorite early-skipped tracks.
  static List<RadioCatalogTrack> stationPool({
    required List<RadioCatalogTrack> catalog,
    required String presetId,
    required bool wantVocal,
    Set<String> allowedPoolLyricIds = const {},
    bool enforcePoolForVocals = false,
  }) {
    final targetPreset = presetId.trim();
    if (targetPreset.isEmpty) return const [];
    return catalog
        .where((t) {
          if (t.presetId.trim() != targetPreset) return false;
          final isAllowedPoolVocal =
              t.isVocal &&
              t.lyricId != null &&
              allowedPoolLyricIds.contains(t.lyricId);
          final matchesPolarity = enforcePoolForVocals
              ? (t.isVocal ? isAllowedPoolVocal : !wantVocal)
              : (t.isVocal == wantVocal || (!wantVocal && isAllowedPoolVocal));
          if (!matchesPolarity) return false;
          if (!t.isFavorite && t.stats.earlySkipCount >= earlySkipBanThreshold) {
            return false;
          }
          return true;
        })
        .toList(growable: false);
  }

  /// Applies dynamic cooldown filtering over [stationPool].
  /// Under `'critical'` thermal throttling only, if cooldown removes every
  /// track in the station pool, falls back to allowing replay (still avoiding
  /// the exact last track when >= 2 tracks exist).
  static List<RadioCatalogTrack> filterEligibleCandidates({
    required List<RadioCatalogTrack> catalog,
    required String presetId,
    required bool wantVocal,
    required List<String> recentCanonicalIds,
    required String thermalLevel,
    Set<String> excludedTrackIds = const {},
    Set<String> allowedPoolLyricIds = const {},
    bool enforcePoolForVocals = false,
  }) {
    final pool = stationPool(
      catalog: catalog,
      presetId: presetId,
      wantVocal: wantVocal,
      allowedPoolLyricIds: allowedPoolLyricIds,
      enforcePoolForVocals: enforcePoolForVocals,
    ).where((t) => !excludedTrackIds.contains(t.id)).toList(growable: false);
    if (pool.isEmpty) return const [];

    final wCool = cooldownWindowSize(pool.length);
    final recentSlice = wCool > 0 && recentCanonicalIds.isNotEmpty
        ? recentCanonicalIds
              .sublist(max(0, recentCanonicalIds.length - wCool))
              .toSet()
        : const <String>{};

    final filtered = pool
        .where((t) => !recentSlice.contains(t.canonicalId))
        .toList(growable: false);
    if (filtered.isNotEmpty) return filtered;

    if (!allowsAutoPrebufferForThermal(thermalLevel)) {
      if (pool.length >= 2 && recentCanonicalIds.isNotEmpty) {
        final lastId = recentCanonicalIds.last;
        final withoutLast = pool
            .where((t) => t.canonicalId != lastId)
            .toList(growable: false);
        if (withoutLast.isNotEmpty) return withoutLast;
      }
      return pool;
    }
    return const [];
  }

  /// Thermal- and pool-abundance-adaptive probability of picking Fresh NPU generation:
  /// - `critical` -> `0.0` (100% local loop, never silent)
  /// - `N == 0` or `N == 1` -> `1.0` (bootstrap #1 and #2 as distinct Fresh tracks)
  /// - `replayStreak >= 3` (non-severe/critical) -> `1.0` (anti-streak guard)
  /// - `N == 2` -> `0.75` (capped by thermal)
  /// - `N in 3..5` -> `0.60` (capped by thermal)
  /// - `N >= 6` -> `normal 0.40 / moderate 0.25 / severe 0.10 / critical 0.00`
  static double computeFreshProbability({
    required int totalStationPoolCount,
    required String thermalLevel,
    required int consecutiveReplayCount,
  }) {
    if (!allowsAutoPrebufferForThermal(thermalLevel)) {
      return 0.0;
    }
    if (totalStationPoolCount <= 1) {
      return 1.0;
    }
    if (thermalLevel != 'severe' && consecutiveReplayCount >= maxReplayStreak) {
      return 1.0;
    }
    final thermalBase = switch (thermalLevel) {
      'moderate' => 0.25,
      'severe' => 0.10,
      'critical' => 0.00,
      _ => 0.40,
    };
    if (totalStationPoolCount == 2) {
      return thermalLevel == 'severe' ? min(0.75, thermalBase) : 0.75;
    }
    if (totalStationPoolCount <= 5) {
      return thermalLevel == 'severe' ? min(0.60, thermalBase) : 0.60;
    }
    return thermalBase;
  }

  /// Positive sampling weight: Favorite `3×` vs History `1×`, boosted for tracks
  /// that have not been heard recently and gently nudged by completion/skip counts.
  static double replayWeight(
    RadioCatalogTrack track, {
    required int nowMs,
  }) {
    final base = track.isFavorite
        ? favoriteWeightMultiplier
        : historyWeightMultiplier;
    final lastPlayed = track.effectiveLastPlayedAtMs;
    final hoursSince = (lastPlayed <= 0 || nowMs <= lastPlayed)
        ? (lastPlayed <= 0 ? 24.0 : 0.0)
        : min(48.0, (nowMs - lastPlayed) / 3600000.0);
    final stalenessBoost = 1.0 + (1.0 - exp(-hoursSince / 6.0));
    final completeBoost = 1.0 + 0.1 * min(5, max(0, track.stats.completeCount));
    final skipPenalty = track.stats.earlySkipCount == 1 ? 0.5 : 1.0;
    return max(0.01, base * stalenessBoost * completeBoost * skipPenalty);
  }

  /// Same-station instrumental pairs use soft harmonic blend; everything else
  /// preserves the Wave 4 album breathing gap so vocals never overlap.
  static RadioTransitionStyle transitionStyleFor({
    required RadioCatalogTrack candidate,
    required String currentPresetId,
    required bool currentIsVocal,
  }) {
    final sameStation =
        candidate.presetId.trim() == currentPresetId.trim();
    if (sameStation && !currentIsVocal && !candidate.isVocal) {
      return RadioTransitionStyle.harmonicSoftBlend;
    }
    return RadioTransitionStyle.albumBreathingGap;
  }

  /// Picks the best local replay track to pre-stage into native `stagedReplayNext`
  /// (or instant-start on cold start / channel switch). Returns `null` when
  /// Rolling mode should stay pure or no eligible local track exists.
  ScheduledRadioSlot? pickStageableReplay({
    required RadioSchedulerContext ctx,
    required List<RadioCatalogTrack> catalog,
    Set<String> excludedTrackIds = const {},
  }) {
    if (ctx.rollingContinuation && allowsAutoPrebufferForThermal(ctx.thermalLevel)) {
      return null;
    }
    final candidates = filterEligibleCandidates(
      catalog: catalog,
      presetId: ctx.presetId,
      wantVocal: ctx.wantVocal,
      recentCanonicalIds: ctx.recentCanonicalIds,
      thermalLevel: ctx.thermalLevel,
      excludedTrackIds: excludedTrackIds,
      allowedPoolLyricIds: ctx.allowedPoolLyricIds,
      enforcePoolForVocals: ctx.enforcePoolForVocals,
    );
    if (candidates.isNotEmpty) {
      return _pickWeighted(candidates, ctx, isGapFill: false);
    }
    // Under critical thermal, allow vocal stations to fall back to same-station
    // local instrumentals so pickInstantLocalSlot stays 100% aligned with
    // hasEligibleLocalForThermal / pausedWaitingCooldown.
    if (!allowsAutoPrebufferForThermal(ctx.thermalLevel) && ctx.wantVocal) {
      final interludes = filterEligibleCandidates(
        catalog: catalog,
        presetId: ctx.presetId,
        wantVocal: false,
        recentCanonicalIds: ctx.recentCanonicalIds,
        thermalLevel: ctx.thermalLevel,
        excludedTrackIds: excludedTrackIds,
      );
      if (interludes.isNotEmpty) {
        return _pickWeighted(interludes, ctx, isGapFill: false);
      }
    }
    return null;
  }

  /// Main scheduling entry point deciding the next radio slot.
  ScheduledRadioSlot scheduleNext({
    required RadioSchedulerContext ctx,
    required List<RadioCatalogTrack> catalog,
    bool isEofGapFill = false,
    bool inFlightFreshReady = false,
    Set<String> excludedTrackIds = const {},
  }) {
    // 1. Rolling continuation bypasses replay mixing unless thermal is critical.
    if (ctx.rollingContinuation && allowsAutoPrebufferForThermal(ctx.thermalLevel)) {
      return const ScheduledRadioSlot.fresh();
    }

    // 2. Explicit user creative intent always generates Fresh (outside EOF gap-fill).
    if (ctx.forceFreshIntent && !isEofGapFill) {
      return const ScheduledRadioSlot.fresh();
    }

    final pool = stationPool(
      catalog: catalog,
      presetId: ctx.presetId,
      wantVocal: ctx.wantVocal,
      allowedPoolLyricIds: ctx.allowedPoolLyricIds,
      enforcePoolForVocals: ctx.enforcePoolForVocals,
    );
    final candidates = filterEligibleCandidates(
      catalog: catalog,
      presetId: ctx.presetId,
      wantVocal: ctx.wantVocal,
      recentCanonicalIds: ctx.recentCanonicalIds,
      thermalLevel: ctx.thermalLevel,
      excludedTrackIds: excludedTrackIds,
      allowedPoolLyricIds: ctx.allowedPoolLyricIds,
      enforcePoolForVocals: ctx.enforcePoolForVocals,
    );

    // 3. Zero-gap EOF rescue: pop local replay without cancelling in-flight Fresh.
    if (isEofGapFill) {
      if (!inFlightFreshReady && candidates.isNotEmpty) {
        return _pickWeighted(candidates, ctx, isGapFill: true);
      }
      return const ScheduledRadioSlot.fresh();
    }

    // 4. No eligible local track -> must generate Fresh.
    if (candidates.isEmpty) {
      return const ScheduledRadioSlot.fresh();
    }

    // 5. Thermal- and abundance-adaptive exploration probability.
    final pFresh = computeFreshProbability(
      totalStationPoolCount: pool.length,
      thermalLevel: ctx.thermalLevel,
      consecutiveReplayCount: ctx.consecutiveReplayCount,
    );
    if (pFresh >= 1.0) return const ScheduledRadioSlot.fresh();
    if (pFresh > 0.0 && _nextRandom01() < pFresh) {
      return const ScheduledRadioSlot.fresh();
    }
    return _pickWeighted(candidates, ctx, isGapFill: false);
  }

  /// Helper matching [shouldTriggerEarlyPrebuffer] contract for tests/callers.
  bool shouldStayFreshForState({
    required MusicPlaybackState state,
    required bool rollingContinuation,
    required String thermalLevel,
  }) =>
      rollingContinuation &&
      allowsAutoPrebufferForThermal(thermalLevel) &&
      state != MusicPlaybackState.error;

  static const int defaultTransitionOverlapMs = 2000;
  static const int defaultVoiceSwitchPrefillMs = 1500;
  static const int lowRunwayWatermarkMs = 45000;
  static const int expandInterludeRunwayMs = 120000;
  static const int fullBankRunwayMs = 180000;
  static const int wakeRunwayMs = 110000;
  static const double highRtfThreshold = 1.32;
  static const double maxSafeRtf = 100.0;
  static const int estimatedInterludeWavBytes = 5800000;
  static const int defaultMaxCacheTracks = 24;
  static const int defaultMaxCacheBytes = 140 * 1024 * 1024;

  /// Single-transition overhead (ms): `2F` crossfade/breathing gap margin plus
  /// optional `H` voice-switch Prefill cost.
  static int computeTransitionOverheadMs({
    bool voiceSwitch = false,
    int overlapMarginMs = defaultTransitionOverlapMs,
    int prefillOverheadMs = defaultVoiceSwitchPrefillMs,
  }) =>
      (overlapMarginMs > 0 ? overlapMarginMs : 0) +
      (voiceSwitch && prefillOverheadMs > 0 ? prefillOverheadMs : 0);

  /// Full-cycle net runway surplus (ms) per `Vocal + Cached Interlude` cycle,
  /// deducting both transitions (`2 * overlapMarginMs`) plus `H` Prefill when
  /// [voiceSwitch] is true. Inputs are clamped so negative durations or huge
  /// finite RTFs cannot fabricate positive surplus or overflow `.round()`.
  static int computeInterludeNetSurplusMs({
    required int vocalDurationMs,
    required int interludeDurationMs,
    required double rtf,
    bool voiceSwitch = true,
  }) {
    final vocalMs = vocalDurationMs > 0 ? vocalDurationMs : 0;
    final interludeMs = interludeDurationMs > 0 ? interludeDurationMs : 0;
    final safeRtf = (rtf.isFinite && rtf >= 0.1)
        ? min(rtf, maxSafeRtf)
        : 1.25;
    final cycleOverhead =
        defaultTransitionOverlapMs * 2 +
        (voiceSwitch ? defaultVoiceSwitchPrefillMs : 0);
    return (interludeMs - (safeRtf - 1.0) * vocalMs - cycleOverhead).round();
  }

  /// Pure deterministic check (zero RNG) for whether any eligible local track
  /// exists to sustain playback under [thermalLevel] for [presetId].
  static bool hasEligibleLocalForThermal({
    required List<RadioCatalogTrack> catalog,
    required String presetId,
    required bool wantVocal,
    required List<String> recentCanonicalIds,
    required String thermalLevel,
    Set<String> excludedTrackIds = const {},
    Set<String> allowedPoolLyricIds = const {},
    bool enforcePoolForVocals = false,
  }) {
    if (filterEligibleCandidates(
      catalog: catalog,
      presetId: presetId,
      wantVocal: wantVocal,
      recentCanonicalIds: recentCanonicalIds,
      thermalLevel: thermalLevel,
      excludedTrackIds: excludedTrackIds,
      allowedPoolLyricIds: allowedPoolLyricIds,
      enforcePoolForVocals: enforcePoolForVocals,
    ).isNotEmpty) {
      return true;
    }
    if (!wantVocal) return false;
    return filterEligibleCandidates(
      catalog: catalog,
      presetId: presetId,
      wantVocal: false,
      recentCanonicalIds: recentCanonicalIds,
      thermalLevel: thermalLevel,
      excludedTrackIds: excludedTrackIds,
    ).isNotEmpty;
  }

  /// Computes deterministic `R_safe` (confirmed playable local runway) and
  /// `R_forecast` (including in-flight decoded audio) for [presetId].
  static RadioRunwaySnapshot computeRunway({
    required List<RadioCatalogTrack> catalog,
    required String presetId,
    required int remainingCurrentMs,
    required int queuedLocalDurationMs,
    int inFlightBufferedAudioMs = 0,
    bool hasPendingTransition = false,
    bool voiceSwitch = false,
    double effectiveRtf = 1.25,
    String thermalLevel = 'normal',
    int cacheTrackCount = 0,
    int cacheBytes = 0,
    int maxCacheTracks = defaultMaxCacheTracks,
    int maxCacheBytes = defaultMaxCacheBytes,
  }) {
    final rem = remainingCurrentMs > 0 ? remainingCurrentMs : 0;
    final queued = queuedLocalDurationMs > 0 ? queuedLocalDurationMs : 0;
    final inFlight = inFlightBufferedAudioMs > 0 ? inFlightBufferedAudioMs : 0;
    final overhead = (hasPendingTransition || queued > 0)
        ? computeTransitionOverheadMs(voiceSwitch: voiceSwitch)
        : 0;
    final safeMs = max(0, rem + queued - overhead);
    final interludes = stationPool(
      catalog: catalog,
      presetId: presetId,
      wantVocal: false,
    ).length;
    return RadioRunwaySnapshot(
      safeRunwayMs: safeMs,
      forecastRunwayMs: safeMs + inFlight,
      interludeCount: interludes,
      effectiveRtf: (effectiveRtf.isFinite && effectiveRtf >= 0.1)
          ? min(effectiveRtf, maxSafeRtf)
          : 1.25,
      thermalLevel: thermalLevel,
      cacheTrackCount: cacheTrackCount > 0 ? cacheTrackCount : 0,
      cacheBytes: cacheBytes > 0 ? cacheBytes : 0,
      maxCacheTracks: maxCacheTracks > 0 ? maxCacheTracks : defaultMaxCacheTracks,
      maxCacheBytes: maxCacheBytes > 0 ? maxCacheBytes : defaultMaxCacheBytes,
    );
  }

  /// Safe-inventory runway scheduler decision balancing fresh creation, local
  /// interlude rotation, cache budget (`24` tracks / `140 MiB`), NPU sleep
  /// hysteresis (`>= 180s` sleep, `< 110s` wake), and honest `pauseCooldown`
  /// when `critical` thermal hits a station with zero local assets.
  RadioRunwayDecision evaluateRunway({
    required RadioSchedulerContext ctx,
    required List<RadioCatalogTrack> catalog,
    required RadioRunwaySnapshot runway,
    bool npuCurrentlySleeping = false,
    Set<String> excludedTrackIds = const {},
  }) {
    final primaryCandidates = filterEligibleCandidates(
      catalog: catalog,
      presetId: ctx.presetId,
      wantVocal: ctx.wantVocal,
      recentCanonicalIds: ctx.recentCanonicalIds,
      thermalLevel: ctx.thermalLevel,
      excludedTrackIds: excludedTrackIds,
      allowedPoolLyricIds: ctx.allowedPoolLyricIds,
      enforcePoolForVocals: ctx.enforcePoolForVocals,
    );
    final interludeCandidates = ctx.wantVocal
        ? filterEligibleCandidates(
            catalog: catalog,
            presetId: ctx.presetId,
            wantVocal: false,
            recentCanonicalIds: ctx.recentCanonicalIds,
            thermalLevel: ctx.thermalLevel,
            excludedTrackIds: excludedTrackIds,
          )
        : primaryCandidates;
    final anyLocalCandidates = interludeCandidates.isNotEmpty
        ? interludeCandidates
        : primaryCandidates;

    // 1. Critical thermal: never run NPU. Replay locally if possible, else
    // surface honest Fail-Fast pauseCooldown (zero silent stall).
    if (!allowsAutoPrebufferForThermal(ctx.thermalLevel)) {
      if (anyLocalCandidates.isEmpty) {
        return RadioRunwayDecision(
          directive: RunwayThermalDirective.pauseCooldown,
          slot: null,
          shouldBuildInterlude: false,
          shouldSleepNpu: true,
          snapshot: runway,
        );
      }
      return RadioRunwayDecision(
        directive: RunwayThermalDirective.rechargeLocal,
        slot: _pickWeighted(anyLocalCandidates, ctx, isGapFill: false),
        shouldBuildInterlude: false,
        shouldSleepNpu: true,
        snapshot: runway,
      );
    }

    // 2. Rolling continuation stays pure when thermal allows NPU.
    if (ctx.rollingContinuation) {
      return RadioRunwayDecision(
        directive: RunwayThermalDirective.normal,
        slot: const ScheduledRadioSlot.fresh(),
        shouldBuildInterlude: false,
        shouldSleepNpu: false,
        snapshot: runway,
      );
    }

    final isSevere = ctx.thermalLevel == 'severe';
    final canBuildInterlude =
        !isSevere && runway.hasCacheHeadroomFor(estimatedInterludeWavBytes);

    // 3. Full runway bank hysteresis: put NPU to sleep to save battery & heat.
    final shouldSleep =
        runway.safeRunwayMs >= fullBankRunwayMs ||
        (npuCurrentlySleeping && runway.safeRunwayMs >= wakeRunwayMs);
    if (shouldSleep && anyLocalCandidates.isNotEmpty && !ctx.forceFreshIntent) {
      return RadioRunwayDecision(
        directive: RunwayThermalDirective.sleepCool,
        slot: _pickWeighted(anyLocalCandidates, ctx, isGapFill: false),
        shouldBuildInterlude: false,
        shouldSleepNpu: true,
        snapshot: runway,
      );
    }

    // 4. Severe thermal with ANY eligible local track (even if interludeCount==0)
    // ALWAYS recharges locally before bootstrapping new NPU interludes.
    if (isSevere && anyLocalCandidates.isNotEmpty && !ctx.forceFreshIntent) {
      return RadioRunwayDecision(
        directive: RunwayThermalDirective.rechargeLocal,
        slot: _pickWeighted(anyLocalCandidates, ctx, isGapFill: false),
        shouldBuildInterlude: false,
        // Severe instrumental replay always sleeps NPU regardless of low watermark;
        // only vocal mode below low watermark may overlap background vocal production.
        shouldSleepNpu:
            !ctx.wantVocal || runway.safeRunwayMs >= lowRunwayWatermarkMs,
        snapshot: runway,
      );
    }

    // 5. Cold/thin station (non-severe): build 1 reusable interlude first.
    if (runway.interludeCount == 0 && !ctx.forceFreshIntent) {
      return RadioRunwayDecision(
        directive: RunwayThermalDirective.normal,
        slot: const ScheduledRadioSlot.fresh(),
        shouldBuildInterlude: canBuildInterlude,
        shouldSleepNpu: false,
        snapshot: runway,
      );
    }

    // 6. Low runway (for vocal runway mode) or hot RTF: recharge via 0% NPU
    // local track while honoring maxReplayStreak so fresh generation never starves.
    final needsRecharge =
        (ctx.wantVocal && runway.safeRunwayMs < lowRunwayWatermarkMs) ||
        runway.effectiveRtf > highRtfThreshold;
    if (needsRecharge &&
        ctx.consecutiveReplayCount < maxReplayStreak &&
        anyLocalCandidates.isNotEmpty &&
        !ctx.forceFreshIntent) {
      return RadioRunwayDecision(
        directive: RunwayThermalDirective.rechargeLocal,
        slot: _pickWeighted(anyLocalCandidates, ctx, isGapFill: false),
        shouldBuildInterlude: false,
        // Pure instrumental high-RTF recharge rests NPU; vocal recharge overlaps
        // background fresh vocal generation during the short local interlude.
        shouldSleepNpu: !ctx.wantVocal,
        snapshot: runway,
      );
    }

    // 7. Steady-state: alternate fresh vocal with cached local interlude, and
    // expand interlude pool only when safe runway & cache headroom are healthy.
    final expandInterlude =
        ctx.thermalLevel == 'normal' &&
        runway.safeRunwayMs >= expandInterludeRunwayMs &&
        runway.interludeCount < runway.recommendedInterludeTarget &&
        runway.hasCacheHeadroomFor(estimatedInterludeWavBytes);

    if (ctx.wantVocal) {
      if (!ctx.forceFreshIntent &&
          ctx.consecutiveFreshCount >= 1 &&
          interludeCandidates.isNotEmpty) {
        return RadioRunwayDecision(
          directive: RunwayThermalDirective.normal,
          slot: _pickWeighted(interludeCandidates, ctx, isGapFill: false),
          shouldBuildInterlude: expandInterlude,
          shouldSleepNpu: false,
          snapshot: runway,
        );
      }
      return RadioRunwayDecision(
        directive: RunwayThermalDirective.normal,
        slot: const ScheduledRadioSlot.fresh(),
        shouldBuildInterlude: expandInterlude,
        shouldSleepNpu: false,
        snapshot: runway,
      );
    }

    final slot = scheduleNext(
      ctx: ctx,
      catalog: catalog,
      excludedTrackIds: excludedTrackIds,
    );
    return RadioRunwayDecision(
      directive: RunwayThermalDirective.normal,
      slot: slot,
      shouldBuildInterlude: expandInterlude,
      // When instrumental H-EARS intentionally picks a local replay turn, rest NPU.
      shouldSleepNpu: slot.source != RadioSlotSource.fresh,
      snapshot: runway,
    );
  }

  /// Pure policy guard: never allocate a new Fresh prebuffer when one is
  /// already buffered or in flight (including from the current event snapshot).
  static bool canStartFreshPrebuffer({
    required bool bufferedNext,
    required bool prebuffering,
    required String eventPrebufferSegmentId,
  }) => !bufferedNext && !prebuffering && eventPrebufferSegmentId.isEmpty;

  /// True when a native local-play failure code means the request was
  /// cancelled/superseded rather than a corrupt file on disk.
  static bool isLocalStartSupersededCode(String? code) =>
      code == 'SUPERSEDED' || code == 'CANCELLED' || code == 'DESTROYED';

  /// True when a native snapshot starts a new playback turn (including same-ID
  /// `R -> R` loops via monotonic `playbackInstanceId`).
  static bool isNewTurn({
    required bool segmentChanged,
    required int incomingInstanceId,
    required int currentInstanceId,
  }) =>
      segmentChanged ||
      (incomingInstanceId > 0 && incomingInstanceId != currentInstanceId);

  /// Remaining same-station candidates after excluding a failed track [excludeId].
  static List<RadioCatalogTrack> remainingLocalCandidates({
    required List<RadioCatalogTrack> catalog,
    required String presetId,
    required bool wantVocal,
    required String excludeId,
    Set<String> allowedPoolLyricIds = const {},
    bool enforcePoolForVocals = false,
  }) => stationPool(
    catalog: catalog,
    presetId: presetId,
    wantVocal: wantVocal,
    allowedPoolLyricIds: allowedPoolLyricIds,
    enforcePoolForVocals: enforcePoolForVocals,
  ).where((c) => c.id != excludeId).toList(growable: false);

  ScheduledRadioSlot _pickWeighted(
    List<RadioCatalogTrack> candidates,
    RadioSchedulerContext ctx, {
    required bool isGapFill,
  }) {
    if (candidates.length == 1) {
      final chosen = candidates.first;
      return ScheduledRadioSlot(
        source: chosen.source,
        track: chosen,
        transitionStyle: transitionStyleFor(
          candidate: chosen,
          currentPresetId: ctx.presetId,
          currentIsVocal: ctx.wantVocal,
        ),
        isGapFill: isGapFill,
      );
    }
    final weights = candidates
        .map((c) => replayWeight(c, nowMs: ctx.nowMs))
        .toList(growable: false);
    final total = weights.fold<double>(0.0, (a, b) => a + b);
    var target = _nextRandom01().clamp(0.0, 0.999999999) * total;
    RadioCatalogTrack chosen = candidates.last;
    for (var i = 0; i < candidates.length; i++) {
      target -= weights[i];
      if (target <= 0.0) {
        chosen = candidates[i];
        break;
      }
    }
    return ScheduledRadioSlot(
      source: chosen.source,
      track: chosen,
      transitionStyle: transitionStyleFor(
        candidate: chosen,
        currentPresetId: ctx.presetId,
        currentIsVocal: ctx.wantVocal,
      ),
      isGapFill: isGapFill,
    );
  }
}

/// Pure-Dart state holder for native H-EARS local replay staging, handoff
/// identity, active source tracking, feedback dedupe, and authoritative
/// continuous-radio / instance-ID snapshots. Keeps controller glue minimal.
class ReplaySlotState {
  String? trackId;
  String? source;
  bool ready = false;
  bool loading = false;
  String? handoffSegmentId;
  String? handoffSource;
  String activeTrackSource = 'fresh';
  bool feedbackSent = false;
  int playbackInstanceId = 0;
  int lastStagedGen = 0;
  int lastHandledFailedStageGen = 0;
  bool? authoritativeContinuousRadio;
  final Set<String> failedStageTrackIds = <String>{};

  void clearFailedStages() => failedStageTrackIds.clear();

  String? upNextSource({required bool bufferedNext}) => bufferedNext
      ? 'fresh'
      : (source != null && source!.isNotEmpty ? source : null);

  bool isReplayTakeover({
    required String incomingSegmentId,
    required String eventActiveTrackSource,
  }) =>
      (incomingSegmentId == handoffSegmentId && handoffSource != null) ||
      (incomingSegmentId == trackId && source != null) ||
      eventActiveTrackSource == 'favorite' ||
      eventActiveTrackSource == 'cached';

  void clearStagedOnly() {
    trackId = null;
    source = null;
    ready = false;
    loading = false;
  }

  void clearAll() {
    clearStagedOnly();
    handoffSegmentId = null;
    handoffSource = null;
  }

  void beginLocalStart(String src) {
    activeTrackSource = src;
    feedbackSent = false;
  }

  void beginLoading(RadioCatalogTrack track) {
    ready = false;
    loading = true;
    trackId = track.id;
    source = track.source.wireName;
  }

  void cancelLoadingIfMatch(String id) {
    if (trackId != id) return;
    loading = false;
    if (!ready) {
      trackId = null;
      source = null;
    }
  }

  bool canSkipStaging(RadioCatalogTrack track) =>
      trackId == track.id && (ready || loading);

  bool get isBusy => ready || loading || handoffSegmentId != null;

  void beginHandoff(String? targetId, {String? fallbackSource}) {
    if (targetId != null && targetId.isNotEmpty) {
      handoffSegmentId = targetId;
      handoffSource = fallbackSource ?? source;
    }
  }

  void onReplayTakeover(String eventActiveTrackSource) {
    activeTrackSource = eventActiveTrackSource.isNotEmpty
        ? eventActiveTrackSource
        : (handoffSource ?? source ?? 'cached');
    failedStageTrackIds.clear();
    clearAll();
  }

  void onFreshTurn() {
    activeTrackSource = 'fresh';
    handoffSegmentId = null;
    handoffSource = null;
    failedStageTrackIds.clear();
  }

  /// Applies a native snapshot to staged/handoff replay state.
  /// Returns `true` iff a fresh (non-stale, non-duplicate) `stagedReplayState == 'failed'`
  /// event was recorded on this snapshot.
  bool applySnapshot({
    required MusicPlaybackState state,
    required bool bufferedNext,
    required bool stagedReplayReady,
    required String stagedReplayState,
    required int stagedReplayGen,
    required String stagedReplayTrackId,
    required String stagedReplaySource,
    required bool stagedReplayHandoff,
    required String handoffTargetSegmentId,
    required String handoffTargetSource,
    required int incomingInstanceId,
    required bool? incomingContinuousRadio,
  }) {
    if (incomingInstanceId > 0) {
      playbackInstanceId = incomingInstanceId;
    }
    if (incomingContinuousRadio != null) {
      authoritativeContinuousRadio = incomingContinuousRadio;
    }
    if (handoffTargetSegmentId.isNotEmpty) {
      handoffSegmentId = handoffTargetSegmentId;
      if (handoffTargetSource.isNotEmpty) {
        handoffSource = handoffTargetSource;
      }
    }
    if (bufferedNext) {
      if (stagedReplayGen > lastStagedGen) {
        lastStagedGen = stagedReplayGen;
      }
      // Preserve handoffSegmentId until confirmed playing/turn change arrives!
      clearStagedOnly();
      return false;
    }
    if (stagedReplayHandoff && stagedReplayTrackId.isNotEmpty) {
      if (stagedReplayGen > lastStagedGen) {
        lastStagedGen = stagedReplayGen;
      }
      handoffSegmentId = stagedReplayTrackId;
      if (stagedReplaySource.isNotEmpty) {
        handoffSource = stagedReplaySource;
      }
      ready = false;
      loading = false;
      return false;
    }
    // Ignore stale staged-slot snapshots from an older stageGen.
    if (stagedReplayGen > 0 &&
        lastStagedGen > 0 &&
        stagedReplayGen < lastStagedGen) {
      return false;
    }
    if (stagedReplayGen > lastStagedGen) {
      lastStagedGen = stagedReplayGen;
    }
    if (stagedReplayState == 'failed') {
      if (stagedReplayGen > 0 && stagedReplayGen <= lastHandledFailedStageGen) {
        return false;
      }
      if (stagedReplayGen > 0) {
        lastHandledFailedStageGen = stagedReplayGen;
      }
      final failedId = stagedReplayTrackId.isNotEmpty
          ? stagedReplayTrackId
          : (trackId ?? '');
      if (failedId.isNotEmpty) {
        failedStageTrackIds.add(failedId);
      }
      clearStagedOnly();
      return true;
    }
    if (stagedReplayReady && stagedReplayTrackId.isNotEmpty) {
      ready = true;
      loading = false;
      trackId = stagedReplayTrackId;
      if (stagedReplaySource.isNotEmpty) {
        source = stagedReplaySource;
      }
    } else if (state == MusicPlaybackState.idle ||
        (stagedReplayState == 'idle' && !stagedReplayReady && !loading)) {
      clearStagedOnly();
    }
    return false;
  }
}
