import Foundation

public enum RunwayThermalDirective: String, Equatable, Sendable {
    case normal, rechargeLocal, pauseCooldown, sleepCool
}

/// Unified catalog entry merging favorite (Tier F) and cached (Tier C) tracks.
public struct RadioCatalogTrack: Equatable, Sendable {
    public let id, canonicalId, presetId, keyscale: String
    public let source: RadioSlotSource
    public let seed: UInt64
    public let bpm: Int?
    public let isVocal: Bool
    public let durationMs: Int
    public let createdAtMs, lastAccessedAtMs: Int64
    public let lyricId: String?
    public let stats: RadioTrackStats

    public var isFavorite: Bool { source == .favorite }
    public var effectiveLastPlayedAtMs: Int64 { stats.lastPlayedAtMs > 0 ? stats.lastPlayedAtMs : lastAccessedAtMs }

    public init(
        id: String, canonicalId: String, source: RadioSlotSource, presetId: String, seed: UInt64,
        bpm: Int? = nil, keyscale: String = "", isVocal: Bool = false, durationMs: Int = 0,
        createdAtMs: Int64 = 0, lastAccessedAtMs: Int64 = 0, lyricId: String? = nil, stats: RadioTrackStats = .empty
    ) {
        self.id = id; self.canonicalId = canonicalId; self.source = source; self.presetId = presetId
        self.seed = seed; self.bpm = bpm; self.keyscale = keyscale; self.isVocal = isVocal
        self.durationMs = durationMs; self.createdAtMs = createdAtMs
        self.lastAccessedAtMs = lastAccessedAtMs; self.lyricId = lyricId; self.stats = stats
    }
}

public struct RadioSchedulerContext: Equatable, Sendable {
    public let presetId: String
    public let wantVocal, forceFreshIntent: Bool
    public let thermalLevel: AppleThermalLevel
    public let consecutiveReplayCount, consecutiveFreshCount: Int
    public let recentCanonicalIds: [String]
    public let nowMs: Int64

    public init(
        presetId: String, wantVocal: Bool = false, thermalLevel: AppleThermalLevel = .nominal,
        forceFreshIntent: Bool = false, consecutiveReplayCount: Int = 0, consecutiveFreshCount: Int = 0,
        recentCanonicalIds: [String] = [], nowMs: Int64 = 0
    ) {
        self.presetId = presetId; self.wantVocal = wantVocal; self.thermalLevel = thermalLevel
        self.forceFreshIntent = forceFreshIntent; self.consecutiveReplayCount = consecutiveReplayCount
        self.consecutiveFreshCount = consecutiveFreshCount; self.recentCanonicalIds = recentCanonicalIds
        self.nowMs = nowMs
    }
}

public struct ScheduledRadioSlot: Equatable, Sendable {
    public let source: RadioSlotSource
    public let track: RadioCatalogTrack?
    public let transitionStyle: RadioTransitionStyle
    public let isGapFill: Bool
    public static let fresh = ScheduledRadioSlot(source: .fresh, track: nil, transitionStyle: .albumBreathingGap, isGapFill: false)
}

public struct RadioRunwaySnapshot: Equatable, Sendable {
    public let safeRunwayMs, interludeCount, cacheTrackCount, maxCacheTracks: Int
    public let effectiveRtf: Double
    public let thermalLevel: AppleThermalLevel
    public let cacheBytes, maxCacheBytes: Int64

    public init(
        safeRunwayMs: Int, interludeCount: Int, effectiveRtf: Double = 1.05, thermalLevel: AppleThermalLevel = .nominal,
        cacheTrackCount: Int = 0, cacheBytes: Int64 = 0,
        maxCacheTracks: Int = EndlessRadioScheduler.defaultMaxCacheTracks,
        maxCacheBytes: Int64 = EndlessRadioScheduler.defaultMaxCacheBytes
    ) {
        self.safeRunwayMs = max(0, safeRunwayMs); self.interludeCount = max(0, interludeCount)
        self.effectiveRtf = effectiveRtf.isFinite ? max(0.1, min(100.0, effectiveRtf)) : 1.05
        self.thermalLevel = thermalLevel; self.cacheTrackCount = max(0, cacheTrackCount)
        self.cacheBytes = max(0, cacheBytes); self.maxCacheTracks = max(1, maxCacheTracks)
        self.maxCacheBytes = max(1, maxCacheBytes)
    }

    public func hasCacheHeadroom(forBytes bytes: Int64) -> Bool {
        cacheTrackCount < maxCacheTracks && cacheBytes <= maxCacheBytes && max(0, bytes) <= maxCacheBytes - cacheBytes
    }
}

public struct RadioRunwayDecision: Equatable, Sendable {
    public let directive: RunwayThermalDirective
    public let slot: ScheduledRadioSlot?
    public let shouldBuildInterlude, shouldSleepEngine: Bool
    public let snapshot: RadioRunwaySnapshot
}

/// Pure, deterministic H-EARS (Heat-Aware Endless Adaptive Radio Scheduler).
public struct EndlessRadioScheduler: Sendable {
    public static let maxReplayStreak = 3, maxCooldownSize = 6, earlySkipBanThreshold = 2
    public static let favoriteWeightMultiplier = 3.0, historyWeightMultiplier = 1.0
    public static let lowRunwayWatermarkMs = 45_000, fullBankRunwayMs = 95_000, wakeRunwayMs = 60_000
    public static let highRtfThreshold = 1.32, defaultMaxCacheTracks = 24
    public static let estimatedInterludeWavBytes: Int64 = 5_800_000
    public static let defaultMaxCacheBytes: Int64 = 130 * 1024 * 1024

    private let nextRandom01: @Sendable () -> Double

    public init(nextRandom01: @escaping @Sendable () -> Double = { Double.random(in: 0..<1) }) {
        self.nextRandom01 = nextRandom01
    }

    public static func buildUnifiedCatalog(favorites: [RadioCatalogTrack], history: [RadioCatalogTrack]) -> [RadioCatalogTrack] {
        var map: [String: RadioCatalogTrack] = [:], order: [String] = []
        for t in favorites where !t.id.isEmpty {
            let k = t.canonicalId.isEmpty ? computeCanonicalTrackId(presetId: t.presetId, seed: t.seed, lyricId: t.lyricId) : t.canonicalId
            if map[k] == nil { order.append(k) }; map[k] = t
        }
        for t in history where !t.id.isEmpty {
            let k = t.canonicalId.isEmpty ? computeCanonicalTrackId(presetId: t.presetId, seed: t.seed, lyricId: t.lyricId) : t.canonicalId
            if map[k] == nil { order.append(k); map[k] = t }
        }
        return order.compactMap { map[$0] }
    }

    public static func cooldownWindowSize(bucketSize: Int) -> Int {
        bucketSize <= 0 ? 0 : (bucketSize == 1 ? 1 : min(maxCooldownSize, max(1, bucketSize / 2)))
    }

    public static func filterEligibleCandidates(
        catalog: [RadioCatalogTrack], presetId: String, wantVocal: Bool,
        recentCanonicalIds: [String], thermalLevel: AppleThermalLevel
    ) -> [RadioCatalogTrack] {
        let target = presetId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !target.isEmpty else { return [] }
        let pool = catalog.filter {
            $0.presetId.trimmingCharacters(in: .whitespacesAndNewlines) == target &&
                $0.isVocal == wantVocal && ($0.isFavorite || $0.stats.earlySkipCount < earlySkipBanThreshold)
        }
        guard !pool.isEmpty else { return [] }
        let recent = Set(recentCanonicalIds.suffix(cooldownWindowSize(bucketSize: pool.count)))
        let filtered = pool.filter { !recent.contains($0.canonicalId) }
        if !filtered.isEmpty { return filtered }
        if !thermalLevel.allowsAutoPrebuffer {
            if pool.count >= 2, let last = recentCanonicalIds.last {
                let woLast = pool.filter { $0.canonicalId != last }
                if !woLast.isEmpty { return woLast }
            }
            return pool
        }
        return []
    }

    public static func computeFreshProbability(totalStationPoolCount: Int, thermalLevel: AppleThermalLevel, consecutiveReplayCount: Int) -> Double {
        if !thermalLevel.allowsAutoPrebuffer { return 0.0 }
        if totalStationPoolCount <= 1 { return 1.0 }
        if thermalLevel != .serious && consecutiveReplayCount >= maxReplayStreak { return 1.0 }
        let base: Double = switch thermalLevel { case .nominal, .fair: 0.35; case .serious, .critical: 0.0 }
        let throttled = thermalLevel == .serious
        if totalStationPoolCount == 2 { return throttled ? min(0.75, base) : 0.75 }
        return totalStationPoolCount <= 5 ? (throttled ? min(0.50, base) : 0.50) : base
    }

    public static func replayWeight(for track: RadioCatalogTrack, nowMs: Int64) -> Double {
        let base = track.isFavorite ? favoriteWeightMultiplier : historyWeightMultiplier
        let last = track.effectiveLastPlayedAtMs
        let hours = (last <= 0 || nowMs <= last) ? (last <= 0 ? 24.0 : 0.0) : min(48.0, Double(nowMs - last) / 3_600_000.0)
        return max(0.01, base * (1.0 + (1.0 - exp(-hours / 6.0))) * (1.0 + 0.1 * Double(min(5, max(0, track.stats.completeCount)))) * (track.stats.earlySkipCount == 1 ? 0.5 : 1.0))
    }

    public static func transitionStyle(candidate: RadioCatalogTrack, currentPresetId: String, currentIsVocal: Bool) -> RadioTransitionStyle {
        let same = candidate.presetId.trimmingCharacters(in: .whitespacesAndNewlines) == currentPresetId.trimmingCharacters(in: .whitespacesAndNewlines)
        return (same && !currentIsVocal && !candidate.isVocal) ? .harmonicSoftBlend : .albumBreathingGap
    }

    public func scheduleNext(context: RadioSchedulerContext, catalog: [RadioCatalogTrack], isEofGapFill: Bool = false) -> ScheduledRadioSlot {
        if context.forceFreshIntent && !isEofGapFill { return .fresh }
        let poolCount = catalog.filter { $0.presetId == context.presetId && $0.isVocal == context.wantVocal && ($0.isFavorite || $0.stats.earlySkipCount < Self.earlySkipBanThreshold) }.count
        let candidates = Self.filterEligibleCandidates(catalog: catalog, presetId: context.presetId, wantVocal: context.wantVocal, recentCanonicalIds: context.recentCanonicalIds, thermalLevel: context.thermalLevel)
        if isEofGapFill { return candidates.isEmpty ? .fresh : pickWeighted(candidates, context, gapFill: true) }
        guard !candidates.isEmpty else { return .fresh }
        let pFresh = Self.computeFreshProbability(totalStationPoolCount: poolCount, thermalLevel: context.thermalLevel, consecutiveReplayCount: context.consecutiveReplayCount)
        return (pFresh >= 1.0 || (pFresh > 0.0 && nextRandom01() < pFresh)) ? .fresh : pickWeighted(candidates, context, gapFill: false)
    }

    public func evaluateRunway(context: RadioSchedulerContext, catalog: [RadioCatalogTrack], runway: RadioRunwaySnapshot, engineSleeping: Bool = false) -> RadioRunwayDecision {
        let primary = Self.filterEligibleCandidates(catalog: catalog, presetId: context.presetId, wantVocal: context.wantVocal, recentCanonicalIds: context.recentCanonicalIds, thermalLevel: context.thermalLevel)
        let interludes = context.wantVocal ? Self.filterEligibleCandidates(catalog: catalog, presetId: context.presetId, wantVocal: false, recentCanonicalIds: context.recentCanonicalIds, thermalLevel: context.thermalLevel) : primary
        let cands = interludes.isEmpty ? primary : interludes
        if !context.thermalLevel.allowsAutoPrebuffer {
            return cands.isEmpty
                ? RadioRunwayDecision(directive: .pauseCooldown, slot: nil, shouldBuildInterlude: false, shouldSleepEngine: true, snapshot: runway)
                : RadioRunwayDecision(directive: .rechargeLocal, slot: pickWeighted(cands, context, gapFill: false), shouldBuildInterlude: false, shouldSleepEngine: true, snapshot: runway)
        }
        let severe = context.thermalLevel == .serious
        if (runway.safeRunwayMs >= Self.fullBankRunwayMs || (engineSleeping && runway.safeRunwayMs >= Self.wakeRunwayMs)) && context.consecutiveReplayCount < Self.maxReplayStreak && !cands.isEmpty && !context.forceFreshIntent {
            return RadioRunwayDecision(directive: .sleepCool, slot: pickWeighted(cands, context, gapFill: false), shouldBuildInterlude: false, shouldSleepEngine: true, snapshot: runway)
        }
        if severe && !cands.isEmpty && !context.forceFreshIntent {
            return RadioRunwayDecision(directive: .rechargeLocal, slot: pickWeighted(cands, context, gapFill: false), shouldBuildInterlude: false, shouldSleepEngine: !context.wantVocal || runway.safeRunwayMs >= Self.lowRunwayWatermarkMs, snapshot: runway)
        }
        if runway.interludeCount == 0 && !context.forceFreshIntent {
            return RadioRunwayDecision(directive: .normal, slot: .fresh, shouldBuildInterlude: !severe && runway.hasCacheHeadroom(forBytes: Self.estimatedInterludeWavBytes), shouldSleepEngine: false, snapshot: runway)
        }
        if ((context.wantVocal && runway.safeRunwayMs < Self.lowRunwayWatermarkMs) || runway.effectiveRtf > Self.highRtfThreshold) && context.consecutiveReplayCount < Self.maxReplayStreak && !cands.isEmpty && !context.forceFreshIntent {
            return RadioRunwayDecision(directive: .rechargeLocal, slot: pickWeighted(cands, context, gapFill: false), shouldBuildInterlude: false, shouldSleepEngine: !context.wantVocal, snapshot: runway)
        }
        if context.wantVocal {
            if !context.forceFreshIntent && context.consecutiveFreshCount >= 1 && !interludes.isEmpty {
                return RadioRunwayDecision(directive: .normal, slot: pickWeighted(interludes, context, gapFill: false), shouldBuildInterlude: false, shouldSleepEngine: false, snapshot: runway)
            }
            return RadioRunwayDecision(directive: .normal, slot: .fresh, shouldBuildInterlude: false, shouldSleepEngine: false, snapshot: runway)
        }
        let slot = scheduleNext(context: context, catalog: catalog)
        return RadioRunwayDecision(directive: .normal, slot: slot, shouldBuildInterlude: false, shouldSleepEngine: slot.source != .fresh, snapshot: runway)
    }

    private func pickWeighted(_ candidates: [RadioCatalogTrack], _ ctx: RadioSchedulerContext, gapFill: Bool) -> ScheduledRadioSlot {
        let chosen: RadioCatalogTrack
        if candidates.count == 1 { chosen = candidates[0] } else {
            let weights = candidates.map { Self.replayWeight(for: $0, nowMs: ctx.nowMs) }
            var target = min(0.999_999_999, max(0.0, nextRandom01())) * weights.reduce(0, +)
            var picked = candidates[candidates.count - 1]
            for (i, w) in weights.enumerated() { target -= w; if target <= 0 { picked = candidates[i]; break } }
            chosen = picked
        }
        return ScheduledRadioSlot(source: chosen.source, track: chosen, transitionStyle: Self.transitionStyle(candidate: chosen, currentPresetId: ctx.presetId, currentIsVocal: ctx.wantVocal), isGapFill: gapFill)
    }
}
