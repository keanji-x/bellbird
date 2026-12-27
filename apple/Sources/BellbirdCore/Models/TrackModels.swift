import Foundation

public enum RadioSlotSource: String, Codable, Equatable, Sendable {
    case fresh, favorite, cached
}

/// Listening feedback counters persisted alongside track sidecar metadata.
public struct RadioTrackStats: Codable, Equatable, Hashable, Sendable {
    public var completeCount, replayCount, earlySkipCount: Int
    public var lastPlayedAtMs: Int64

    public init(completeCount: Int = 0, replayCount: Int = 0, earlySkipCount: Int = 0, lastPlayedAtMs: Int64 = 0) {
        self.completeCount = max(0, completeCount); self.replayCount = max(0, replayCount)
        self.earlySkipCount = max(0, earlySkipCount); self.lastPlayedAtMs = max(0, lastPlayedAtMs)
    }

    public static let empty = RadioTrackStats()
}

/// Deterministic dual-lane FNV-1a canonical key matching Kotlin/Dart (`cid_<16 hex>`).
public func computeCanonicalTrackId(presetId: String, seed: UInt64, lyricId: String?) -> String {
    let input = "\(presetId.trimmingCharacters(in: .whitespacesAndNewlines))|\(seed)|\(lyricId?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "")"
    var h1: UInt32 = 0x811c_9dc5, h2: UInt32 = 0x050c_5d1f
    let prime: UInt32 = 0x0100_0193
    for byte in input.utf8 {
        let b = UInt32(byte)
        h1 = (h1 ^ b) &* prime
        h2 = (h2 ^ b) &* prime
    }
    return String(format: "cid_%08x%08x", h1, h2)
}

/// Cached local track entry in the bounded LRU session pool.
public struct CachedTrack: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id, title, prompt, lyrics, keyscale, stationId: String
    public let bpm, durationMs: Int
    public let seed: UInt64
    public let renderMode: MusicRenderMode
    public let lyricId: String?
    public let createdAtMs, sizeBytes: Int64
    public var lastAccessedAtMs: Int64
    public var stats: RadioTrackStats
    public var lyricAlignment: LyricTimingPayload?

    public var isVocal: Bool { !lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    public var canonicalId: String { computeCanonicalTrackId(presetId: stationId, seed: seed, lyricId: lyricId) }

    public init(
        id: String, title: String, prompt: String, lyrics: String = "", bpm: Int, keyscale: String = "",
        durationMs: Int, seed: UInt64, renderMode: MusicRenderMode = .fast, stationId: String,
        lyricId: String? = nil, createdAtMs: Int64, lastAccessedAtMs: Int64? = nil, sizeBytes: Int64 = 0, stats: RadioTrackStats = .empty,
        lyricAlignment: LyricTimingPayload? = nil
    ) {
        self.id = id; self.title = title; self.prompt = prompt; self.lyrics = lyrics
        self.bpm = bpm; self.keyscale = keyscale; self.durationMs = max(0, durationMs)
        self.seed = seed; self.renderMode = renderMode; self.stationId = stationId
        self.lyricId = lyricId; self.createdAtMs = createdAtMs
        self.lastAccessedAtMs = lastAccessedAtMs ?? createdAtMs
        self.sizeBytes = max(0, sizeBytes); self.stats = stats
        self.lyricAlignment = lyricAlignment
    }

    public func toCatalogTrack() -> RadioCatalogTrack {
        RadioCatalogTrack(id: id, canonicalId: canonicalId, source: .cached, presetId: stationId, seed: seed,
            bpm: bpm, keyscale: keyscale, isVocal: isVocal, durationMs: durationMs,
            createdAtMs: createdAtMs, lastAccessedAtMs: lastAccessedAtMs, lyricId: lyricId, stats: stats)
    }
}

/// Permanently saved favorite clip retaining full untruncated generation parameters.
public struct FavoriteTrack: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id, title, prompt, lyrics, keyscale, stationId: String
    public let bpm, durationMs: Int
    public let seed: UInt64
    public let renderMode: MusicRenderMode
    public let lyricId: String?
    public let createdAtMs, sizeBytes: Int64
    public var stats: RadioTrackStats
    public var lyricAlignment: LyricTimingPayload?

    public var isVocal: Bool { !lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    public var canonicalId: String { computeCanonicalTrackId(presetId: stationId, seed: seed, lyricId: lyricId) }

    public init(
        id: String, title: String, prompt: String, lyrics: String = "", bpm: Int, keyscale: String = "",
        durationMs: Int, seed: UInt64, renderMode: MusicRenderMode = .fast, stationId: String,
        lyricId: String? = nil, createdAtMs: Int64, sizeBytes: Int64 = 0, stats: RadioTrackStats = .empty,
        lyricAlignment: LyricTimingPayload? = nil
    ) {
        self.id = id; self.title = title; self.prompt = prompt; self.lyrics = lyrics
        self.bpm = bpm; self.keyscale = keyscale; self.durationMs = max(0, durationMs)
        self.seed = seed; self.renderMode = renderMode; self.stationId = stationId
        self.lyricId = lyricId; self.createdAtMs = createdAtMs
        self.sizeBytes = max(0, sizeBytes); self.stats = stats
        self.lyricAlignment = lyricAlignment
    }

    public func toCatalogTrack() -> RadioCatalogTrack {
        RadioCatalogTrack(id: id, canonicalId: canonicalId, source: .favorite, presetId: stationId, seed: seed,
            bpm: bpm, keyscale: keyscale, isVocal: isVocal, durationMs: durationMs,
            createdAtMs: createdAtMs, lastAccessedAtMs: createdAtMs, lyricId: lyricId, stats: stats)
    }
}
