import Dispatch
import Foundation

public enum TrackStoreError: Error, Equatable, Sendable {
    case invalidId(String), invalidPath(String), symlinkNotAllowed(String)
    case invalidWavFormat(String), fileTooLarge(bytes: Int64, limit: Int64)
    case metadataTooLarge(bytes: Int, limit: Int), managedSourceNotMovable(String)
    case trackNotFound(String), builtInProtected(String), limitReached(String)
    case invalidData(String), ioFailure(String)
}

private protocol TrackRecord: Codable, Sendable {
    var id: String { get }
    var sizeBytes: Int64 { get }
    var stats: RadioTrackStats { get set }
    func withSize(_ n: Int64) -> Self
}

extension CachedTrack: TrackRecord {
    fileprivate func withSize(_ n: Int64) -> CachedTrack {
        CachedTrack(id: id, title: title, prompt: prompt, lyrics: lyrics, bpm: bpm, keyscale: keyscale, durationMs: durationMs, seed: seed, renderMode: renderMode, stationId: stationId, lyricId: lyricId, createdAtMs: createdAtMs, lastAccessedAtMs: lastAccessedAtMs, sizeBytes: n, stats: stats, lyricAlignment: lyricAlignment)
    }
}

extension FavoriteTrack: TrackRecord {
    fileprivate func withSize(_ n: Int64) -> FavoriteTrack {
        FavoriteTrack(id: id, title: title, prompt: prompt, lyrics: lyrics, bpm: bpm, keyscale: keyscale, durationMs: durationMs, seed: seed, renderMode: renderMode, stationId: stationId, lyricId: lyricId, createdAtMs: createdAtMs, sizeBytes: n, stats: stats, lyricAlignment: lyricAlignment)
    }
}

/// Persistent Infinity FM store backed by native Apple Foundation APIs (A4/A5/A7).
public final class AppleTrackStore: @unchecked Sendable {
    public static let defaultMaxCacheCount = 24
    public static let defaultMaxCacheBytes: Int64 = 130 * 1024 * 1024
    public static let defaultMaxTrackWavBytes: Int64 = 48 * 1024 * 1024
    public static let maxJsonBytes = 4 * 1024 * 1024
    public static let maxCustomStations = 24
    public static let maxUserLyrics = 64
    public static let minWavBytes: Int64 = 44

    private static let tempPrefix = ".bellbird_store_"
    private static let tempSuffix = ".tmp"
    private static let builtInStationIds = Set(FmStation.defaultStations.map(\.id))
    private static let builtInLyricIds = Set(LyricDraft.builtInSamples.map(\.id))
    private static let defaultPoolIds = Set(LyricDraft.builtInSamples.filter(\.inRadioPool).map(\.id))
    private struct TrackSidecar<T: Codable>: Codable {
        let version: Int
        let wavFileName: String
        let track: T
    }
    private struct StationsPayload: Codable { let customStations: [FmStation] }
    private struct LyricsPayload: Codable {
        let userLyrics: [LyricDraft]
        let builtInLyricsInRadioPool: [String]
    }
    private enum TrackTier { case cache, favorite }

    public let rootDirectory: URL
    public let maxCacheCount: Int
    public let maxCacheBytes: Int64
    public let maxTrackWavBytes: Int64
    private let fm = FileManager.default
    private let cacheDir: URL
    private let favoritesDir: URL
    private let ioQueue = DispatchQueue(label: "io.bellbird.apple.trackstore.io", qos: .utility)
    private let ioQueueKey = DispatchSpecificKey<Bool>()
    private var cachedEntries: [String: CachedTrack] = [:]
    private var favoriteEntries: [String: FavoriteTrack] = [:]
    private var cachedWavNames: [String: String] = [:]
    private var favoriteWavNames: [String: String] = [:]
    private var customStations: [FmStation] = []
    private var userLyrics: [LyricDraft] = []
    private var builtInPool: Set<String> = AppleTrackStore.defaultPoolIds
    private var _pinnedTrackId: String?

    public init(rootDirectory: URL, maxCacheCount: Int = AppleTrackStore.defaultMaxCacheCount, maxCacheBytes: Int64 = AppleTrackStore.defaultMaxCacheBytes, maxTrackWavBytes: Int64 = AppleTrackStore.defaultMaxTrackWavBytes) throws {
        try Self.validatePath(rootDirectory, rejectTrailingSlash: false, checkSelfSymlink: true)
        ioQueue.setSpecific(key: ioQueueKey, value: true)
        self.maxCacheCount = max(1, maxCacheCount)
        self.maxCacheBytes = max(Self.minWavBytes, maxCacheBytes)
        self.maxTrackWavBytes = max(Self.minWavBytes, maxTrackWavBytes)
        let resolved = try ioQueue.sync { () throws -> URL in
            try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
            let root = URL(fileURLWithPath: rootDirectory.path, isDirectory: true).resolvingSymlinksInPath()
            try FileManager.default.createDirectory(at: root.appendingPathComponent("cache", isDirectory: true), withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: root.appendingPathComponent("favorites", isDirectory: true), withIntermediateDirectories: true)
            return root
        }
        self.rootDirectory = resolved
        self.cacheDir = resolved.appendingPathComponent("cache", isDirectory: true)
        self.favoritesDir = resolved.appendingPathComponent("favorites", isDirectory: true)
        try onIoQueue { try loadAndHealLocked() }
    }

    public static func isSafeId(_ id: String) -> Bool {
        let bytes = id.utf8
        return !bytes.isEmpty && bytes.count <= 128 && bytes.allSatisfy { ($0 >= 0x41 && $0 <= 0x5A) || ($0 >= 0x61 && $0 <= 0x7A) || ($0 >= 0x30 && $0 <= 0x39) || $0 == 0x5F || $0 == 0x2D }
    }

    public static func safeFileStem(for id: String) -> String {
        let h = id.utf8.reduce(UInt64(0xcbf2_9ce4_8422_2325)) { ($0 ^ UInt64($1)) &* 0x0000_0100_0000_01b3 }
        let hex = String(h, radix: 16, uppercase: false)
        return "\(id.lowercased())_\(String(repeating: "0", count: max(0, 16 - hex.count)))\(hex)"
    }

    public var pinnedTrackId: String? { onIoQueue { _pinnedTrackId } }
    public func setPinnedTrackId(_ id: String?) { onIoQueue { _pinnedTrackId = id.flatMap { Self.isSafeId($0) ? $0 : nil } } }

    @discardableResult
    public func registerCachedTrack(_ track: CachedTrack, wavSourceUrl: URL, moveSource: Bool = false) throws -> CachedTrack {
        try onIoQueue {
            let (stored, wavName) = try persistTrack(track, tier: .cache, sourceUrl: wavSourceUrl, oldWavName: cachedWavNames[track.id], moveSource: moveSource)
            cachedEntries[track.id] = stored
            cachedWavNames[track.id] = wavName
            var keep: Set<String> = [track.id]
            if let pinned = _pinnedTrackId { keep.insert(pinned) }
            evictCacheLocked(protectedIds: keep)
            return stored
        }
    }

    @discardableResult
    public func touchCachedTrack(id: String, nowMs: Int64) throws -> CachedTrack? {
        try onIoQueue {
            try Self.requireSafeId(id)
            guard var entry = cachedEntries[id], let wavName = cachedWavNames[id] else { return nil }
            entry.lastAccessedAtMs = nowMs
            try Self.writeJson(TrackSidecar(version: 1, wavFileName: wavName, track: entry), to: fileUrl(id: id, tier: .cache, ext: "json"))
            cachedEntries[id] = entry
            return entry
        }
    }

    public func deleteCachedTrack(id: String) throws { try deleteTrack(id: id, tier: .cache) }
    public func cachedWavUrl(id: String) -> URL? { verifiedWavUrl(id: id, tier: .cache) }
    public func deleteFavorite(id: String) throws { try deleteTrack(id: id, tier: .favorite) }
    public func favoriteWavUrl(id: String) -> URL? { verifiedWavUrl(id: id, tier: .favorite) }
    public func isFavorite(id: String) -> Bool { onIoQueue { Self.isSafeId(id) && favoriteEntries[id] != nil } }

    public func listCachedTracks(stationId: String? = nil) -> [CachedTrack] {
        onIoQueue {
            let f = stationId?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let base = f.isEmpty ? Array(cachedEntries.values) : cachedEntries.values.filter { $0.stationId == f }
            return base.sorted { $0.lastAccessedAtMs != $1.lastAccessedAtMs ? $0.lastAccessedAtMs > $1.lastAccessedAtMs : ($0.createdAtMs != $1.createdAtMs ? $0.createdAtMs > $1.createdAtMs : $0.id < $1.id) }
        }
    }

    @discardableResult
    public func saveFavorite(fromCachedId id: String, nowMs: Int64? = nil) throws -> FavoriteTrack {
        try onIoQueue {
            try Self.requireSafeId(id)
            guard let c = cachedEntries[id], let srcName = cachedWavNames[id] else { throw TrackStoreError.trackNotFound(id) }
            let fav = FavoriteTrack(id: c.id, title: c.title, prompt: c.prompt, lyrics: c.lyrics, bpm: c.bpm, keyscale: c.keyscale, durationMs: c.durationMs, seed: c.seed, renderMode: c.renderMode, stationId: c.stationId, lyricId: c.lyricId, createdAtMs: nowMs ?? c.createdAtMs, sizeBytes: c.sizeBytes, stats: c.stats, lyricAlignment: c.lyricAlignment)
            let (stored, wavName) = try persistTrack(fav, tier: .favorite, sourceUrl: cacheDir.appendingPathComponent(srcName), oldWavName: favoriteWavNames[fav.id], moveSource: false)
            favoriteEntries[fav.id] = stored
            favoriteWavNames[fav.id] = wavName
            return stored
        }
    }

    @discardableResult
    public func saveFavorite(_ track: FavoriteTrack, wavSourceUrl: URL) throws -> FavoriteTrack {
        try onIoQueue {
            let (stored, wavName) = try persistTrack(track, tier: .favorite, sourceUrl: wavSourceUrl, oldWavName: favoriteWavNames[track.id], moveSource: false)
            favoriteEntries[track.id] = stored
            favoriteWavNames[track.id] = wavName
            return stored
        }
    }

    public func listFavorites(stationId: String? = nil) -> [FavoriteTrack] {
        onIoQueue {
            let f = stationId?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let base = f.isEmpty ? Array(favoriteEntries.values) : favoriteEntries.values.filter { $0.stationId == f }
            return base.sorted { $0.createdAtMs != $1.createdAtMs ? $0.createdAtMs > $1.createdAtMs : $0.id < $1.id }
        }
    }

    public func recordFeedback(id: String, source: RadioSlotSource, completeDelta: Int = 0, replayDelta: Int = 0, earlySkipDelta: Int = 0, nowMs: Int64) throws {
        try onIoQueue {
            try Self.requireSafeId(id)
            func apply(_ s: RadioTrackStats) -> RadioTrackStats {
                RadioTrackStats(completeCount: Self.satAdd(s.completeCount, completeDelta), replayCount: Self.satAdd(s.replayCount, replayDelta), earlySkipCount: Self.satAdd(s.earlySkipCount, earlySkipDelta), lastPlayedAtMs: nowMs > 0 ? max(s.lastPlayedAtMs, nowMs) : s.lastPlayedAtMs)
            }
            if source == .cached {
                guard var e = cachedEntries[id], let wavName = cachedWavNames[id] else { throw TrackStoreError.trackNotFound(id) }
                e.stats = apply(e.stats)
                try Self.writeJson(TrackSidecar(version: 1, wavFileName: wavName, track: e), to: fileUrl(id: id, tier: .cache, ext: "json"))
                cachedEntries[id] = e
            } else if source == .favorite {
                guard var e = favoriteEntries[id], let wavName = favoriteWavNames[id] else { throw TrackStoreError.trackNotFound(id) }
                e.stats = apply(e.stats)
                try Self.writeJson(TrackSidecar(version: 1, wavFileName: wavName, track: e), to: fileUrl(id: id, tier: .favorite, ext: "json"))
                favoriteEntries[id] = e
            }
        }
    }

    public func catalogTracks(stationId: String) -> [RadioCatalogTrack] {
        onIoQueue {
            let target = stationId.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !target.isEmpty else { return [] }
            return EndlessRadioScheduler.buildUnifiedCatalog(favorites: favoriteEntries.values.filter { $0.stationId == target }.map { $0.toCatalogTrack() }, history: cachedEntries.values.filter { $0.stationId == target }.map { $0.toCatalogTrack() })
        }
    }

    public func listStations() -> [FmStation] { onIoQueue { FmStation.defaultStations + customStations } }

    @discardableResult
    public func upsertCustomStation(_ s: FmStation) throws -> FmStation {
        try onIoQueue {
            try Self.requireSafeId(s.id)
            guard !Self.builtInStationIds.contains(s.id) else { throw TrackStoreError.builtInProtected(s.id) }
            let clean = Self.sanitizeStation(s)
            guard !clean.name.isEmpty, !clean.caption.isEmpty else { throw TrackStoreError.invalidData("station name and caption required") }
            var next = customStations
            if let i = next.firstIndex(where: { $0.id == s.id }) { next[i] = clean }
            else {
                guard next.count < Self.maxCustomStations else { throw TrackStoreError.limitReached("maxCustomStations reached") }
                next.append(clean)
            }
            try Self.writeJson(StationsPayload(customStations: next), to: rootDirectory.appendingPathComponent("stations.json"))
            customStations = next
            return clean
        }
    }

    public func deleteCustomStation(id: String) throws {
        try onIoQueue {
            try Self.requireSafeId(id)
            guard !Self.builtInStationIds.contains(id) else { throw TrackStoreError.builtInProtected(id) }
            let next = customStations.filter { $0.id != id }
            if next.count != customStations.count {
                try Self.writeJson(StationsPayload(customStations: next), to: rootDirectory.appendingPathComponent("stations.json"))
                customStations = next
            }
        }
    }

    public func listLyricDrafts() -> [LyricDraft] {
        onIoQueue {
            let builtIns = LyricDraft.builtInSamples.map { LyricDraft(id: $0.id, title: $0.title, text: $0.text, languageTag: $0.languageTag, isBuiltIn: true, inRadioPool: builtInPool.contains($0.id), updatedAtMs: $0.updatedAtMs, revision: $0.revision) }
            return builtIns + userLyrics.sorted { $0.updatedAtMs != $1.updatedAtMs ? $0.updatedAtMs > $1.updatedAtMs : $0.id < $1.id }
        }
    }

    @discardableResult
    public func upsertLyricDraft(_ d: LyricDraft) throws -> LyricDraft {
        try onIoQueue {
            try Self.requireSafeId(d.id)
            guard !Self.builtInLyricIds.contains(d.id) else { throw TrackStoreError.builtInProtected(d.id) }
            let text = d.text.trimmingCharacters(in: .whitespacesAndNewlines), title = d.title.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { throw TrackStoreError.invalidData("lyric draft text required") }
            let stored = LyricDraft(id: d.id, title: title.isEmpty ? "Untitled" : title, text: text, languageTag: d.languageTag, isBuiltIn: false, inRadioPool: d.inRadioPool, updatedAtMs: d.updatedAtMs, revision: d.revision)
            var next = userLyrics
            if let i = next.firstIndex(where: { $0.id == d.id }) { next[i] = stored }
            else {
                guard next.count < Self.maxUserLyrics else { throw TrackStoreError.limitReached("maxUserLyrics reached") }
                next.append(stored)
            }
            try Self.writeJson(LyricsPayload(userLyrics: next, builtInLyricsInRadioPool: builtInPool.sorted()), to: rootDirectory.appendingPathComponent("lyrics.json"))
            userLyrics = next
            return stored
        }
    }

    public func deleteLyricDraft(id: String) throws {
        try onIoQueue {
            try Self.requireSafeId(id)
            guard !Self.builtInLyricIds.contains(id) else { throw TrackStoreError.builtInProtected(id) }
            let next = userLyrics.filter { $0.id != id }
            if next.count != userLyrics.count {
                try Self.writeJson(LyricsPayload(userLyrics: next, builtInLyricsInRadioPool: builtInPool.sorted()), to: rootDirectory.appendingPathComponent("lyrics.json"))
                userLyrics = next
            }
        }
    }

    public func setLyricInRadioPool(id: String, inPool: Bool) throws {
        try onIoQueue {
            try Self.requireSafeId(id)
            var nextPool = builtInPool, nextUsers = userLyrics
            if Self.builtInLyricIds.contains(id) {
                if inPool { nextPool.insert(id) } else { nextPool.remove(id) }
            } else {
                guard let i = nextUsers.firstIndex(where: { $0.id == id }) else { throw TrackStoreError.trackNotFound(id) }
                let c = nextUsers[i]
                nextUsers[i] = LyricDraft(id: c.id, title: c.title, text: c.text, languageTag: c.languageTag, isBuiltIn: false, inRadioPool: inPool, updatedAtMs: c.updatedAtMs, revision: c.revision)
            }
            try Self.writeJson(LyricsPayload(userLyrics: nextUsers, builtInLyricsInRadioPool: nextPool.sorted()), to: rootDirectory.appendingPathComponent("lyrics.json"))
            builtInPool = nextPool
            userLyrics = nextUsers
        }
    }

    private func loadAndHealLocked() throws {
        cleanTmp(rootDirectory)
        let loadedCache = try loadTier(.cache, as: CachedTrack.self)
        cachedEntries = loadedCache.entries
        cachedWavNames = loadedCache.wavNames
        let loadedFavs = try loadTier(.favorite, as: FavoriteTrack.self)
        favoriteEntries = loadedFavs.entries
        favoriteWavNames = loadedFavs.wavNames
        evictCacheLocked(protectedIds: [])
        if let st = try loadConfig("stations.json", as: StationsPayload.self) {
            var seen = Self.builtInStationIds
            customStations = Array(st.customStations.filter { Self.isSafeId($0.id) && seen.insert($0.id).inserted }.map(Self.sanitizeStation).filter { !$0.name.isEmpty && !$0.caption.isEmpty }.prefix(Self.maxCustomStations))
        }
        if let ly = try loadConfig("lyrics.json", as: LyricsPayload.self) {
            var seen = Self.builtInLyricIds
            userLyrics = Array(ly.userLyrics.filter { Self.isSafeId($0.id) && seen.insert($0.id).inserted && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }.prefix(Self.maxUserLyrics))
            builtInPool = Set(ly.builtInLyricsInRadioPool).intersection(Self.builtInLyricIds)
        }
    }

    private func loadTier<T: TrackRecord>(_ tier: TrackTier, as _: T.Type) throws -> (entries: [String: T], wavNames: [String: String]) {
        let dir = dirUrl(for: tier), clean = (tier == .cache)
        cleanTmp(dir)
        let names = try fm.contentsOfDirectory(atPath: dir.path).sorted()
        var loaded: [String: T] = [:], wavMap: [String: String] = [:], used = Set<String>()
        let decoder = JSONDecoder()
        for name in names where name.hasSuffix(".json") {
            let stem = String(name.dropLast(5)), url = dir.appendingPathComponent(name)
            guard let data = try? Data(contentsOf: url), data.count <= Self.maxJsonBytes else {
                if clean { try? fm.removeItem(at: url) }
                continue
            }
            let decoded: (track: T, wavFileName: String)?
            if let sidecar = try? decoder.decode(TrackSidecar<T>.self, from: data) {
                decoded = (sidecar.track, sidecar.wavFileName)
            } else if let raw = try? decoder.decode(T.self, from: data) {
                decoded = (raw, "\(stem).wav")
            } else {
                decoded = nil
            }
            guard let pair = decoded, Self.isSafeId(pair.track.id), Self.safeFileStem(for: pair.track.id) == stem,
                  Self.isSafeWavName(pair.wavFileName, stem: stem),
                  let sz = try? Self.validateWav(dir.appendingPathComponent(pair.wavFileName), maxBytes: maxTrackWavBytes) else {
                if clean { try? fm.removeItem(at: url) }
                continue
            }
            used.insert(pair.wavFileName)
            loaded[pair.track.id] = pair.track.withSize(sz)
            wavMap[pair.track.id] = pair.wavFileName
        }
        if clean { for name in names where name.hasSuffix(".wav") && !used.contains(name) { try? fm.removeItem(at: dir.appendingPathComponent(name)) } }
        return (loaded, wavMap)
    }

    private func evictCacheLocked(protectedIds: Set<String>) {
        var bytes = cachedEntries.values.reduce(Int64(0)) { $0 + max(0, $1.sizeBytes) }
        guard cachedEntries.count > maxCacheCount || bytes > maxCacheBytes else { return }
        let victims = cachedEntries.values.filter { !protectedIds.contains($0.id) }.sorted {
            $0.lastAccessedAtMs != $1.lastAccessedAtMs ? $0.lastAccessedAtMs < $1.lastAccessedAtMs : ($0.createdAtMs != $1.createdAtMs ? $0.createdAtMs < $1.createdAtMs : $0.id < $1.id)
        }
        for v in victims where cachedEntries.count > maxCacheCount || bytes > maxCacheBytes {
            if let wavName = cachedWavNames.removeValue(forKey: v.id) { try? fm.removeItem(at: cacheDir.appendingPathComponent(wavName)) }
            try? fm.removeItem(at: fileUrl(id: v.id, tier: .cache, ext: "json"))
            cachedEntries.removeValue(forKey: v.id)
            bytes -= max(0, v.sizeBytes)
        }
    }

    private func persistTrack<T: TrackRecord>(_ track: T, tier: TrackTier, sourceUrl: URL, oldWavName: String?, moveSource: Bool) throws -> (T, String) {
        try Self.requireSafeId(track.id)
        try Self.validatePath(sourceUrl, rejectTrailingSlash: true, checkSelfSymlink: false)
        if moveSource && isManagedPath(sourceUrl) { throw TrackStoreError.managedSourceNotMovable(sourceUrl.path) }
        let stored = track.withSize(try Self.validateWav(sourceUrl, maxBytes: maxTrackWavBytes))
        let stem = Self.safeFileStem(for: track.id)
        let newWavName = "\(stem).\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(8).lowercased()).wav"
        let jsonData = try Self.encodeJson(TrackSidecar(version: 1, wavFileName: newWavName, track: stored))
        let dir = dirUrl(for: tier)
        let tmp = dir.appendingPathComponent("\(Self.tempPrefix)\(UUID().uuidString)\(Self.tempSuffix)")
        let dstWav = dir.appendingPathComponent(newWavName)
        var moved = false, committed = false
        defer {
            if !moved { try? fm.removeItem(at: tmp) }
            if moved && !committed { try? fm.removeItem(at: dstWav) }
        }
        try fm.copyItem(at: sourceUrl, to: tmp)
        try fm.moveItem(at: tmp, to: dstWav)
        moved = true
        try jsonData.write(to: fileUrl(id: track.id, tier: tier, ext: "json"), options: .atomic)
        committed = true
        if let oldWavName, oldWavName != newWavName { try? fm.removeItem(at: dir.appendingPathComponent(oldWavName)) }
        if moveSource { try? fm.removeItem(at: sourceUrl) }
        return (stored, newWavName)
    }

    private func deleteTrack(id: String, tier: TrackTier) throws {
        try onIoQueue {
            try Self.requireSafeId(id)
            let wavName: String?
            if tier == .cache {
                guard cachedEntries.removeValue(forKey: id) != nil else { return }
                wavName = cachedWavNames.removeValue(forKey: id)
            } else {
                guard favoriteEntries.removeValue(forKey: id) != nil else { return }
                wavName = favoriteWavNames.removeValue(forKey: id)
            }
            if let wavName { try? fm.removeItem(at: dirUrl(for: tier).appendingPathComponent(wavName)) }
            try? fm.removeItem(at: fileUrl(id: id, tier: tier, ext: "json"))
        }
    }

    private func verifiedWavUrl(id: String, tier: TrackTier) -> URL? {
        onIoQueue {
            let wavName = tier == .cache ? cachedWavNames[id] : favoriteWavNames[id]
            guard Self.isSafeId(id), let wavName else { return nil }
            let url = dirUrl(for: tier).appendingPathComponent(wavName)
            let vals = try? URL(fileURLWithPath: url.path, isDirectory: false).resourceValues(forKeys: [.isSymbolicLinkKey, .isRegularFileKey])
            return (vals?.isSymbolicLink != true && vals?.isRegularFile == true) ? url : nil
        }
    }

    private func loadConfig<T: Decodable>(_ name: String, as _: T.Type) throws -> T? {
        let url = rootDirectory.appendingPathComponent(name)
        guard fm.fileExists(atPath: url.path) else { return nil }
        let data = try Data(contentsOf: url)
        guard data.count <= Self.maxJsonBytes, let obj = try? JSONDecoder().decode(T.self, from: data) else { throw TrackStoreError.invalidData("corrupt \(name)") }
        return obj
    }

    private func cleanTmp(_ dir: URL) {
        for n in (try? fm.contentsOfDirectory(atPath: dir.path)) ?? [] where n.hasPrefix(Self.tempPrefix) && n.hasSuffix(Self.tempSuffix) { try? fm.removeItem(at: dir.appendingPathComponent(n)) }
    }

    private func isManagedPath(_ url: URL) -> Bool {
        let root = rootDirectory.path, p = URL(fileURLWithPath: url.path, isDirectory: false).resolvingSymlinksInPath().path
        return p == root || p.hasPrefix(root.hasSuffix("/") ? root : root + "/")
    }

    private static func validatePath(_ url: URL, rejectTrailingSlash: Bool, checkSelfSymlink: Bool) throws {
        guard url.isFileURL, !(rejectTrailingSlash && (url.hasDirectoryPath || url.absoluteString.hasSuffix("/"))) else { throw TrackStoreError.invalidPath(url.absoluteString) }
        let raw = url.absoluteString.hasPrefix("file://") ? (String(url.absoluteString.dropFirst(7).split(separator: "?", maxSplits: 1)[0]).removingPercentEncoding ?? url.path) : url.path
        if raw.split(separator: "/", omittingEmptySubsequences: true).contains(where: { $0 == "." || $0 == ".." }) { throw TrackStoreError.invalidPath(url.absoluteString) }
        let selfUrl = URL(fileURLWithPath: url.path, isDirectory: false)
        if checkSelfSymlink && (try? selfUrl.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true { throw TrackStoreError.symlinkNotAllowed(url.path) }
        let parentUrl = URL(fileURLWithPath: selfUrl.deletingLastPathComponent().path, isDirectory: false)
        if (try? parentUrl.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true { throw TrackStoreError.symlinkNotAllowed(parentUrl.path) }
    }

    private static func isSafeWavName(_ name: String, stem: String) -> Bool {
        if name == "\(stem).wav" { return true }
        let pfx = "\(stem)."
        guard name.hasPrefix(pfx), name.hasSuffix(".wav"), !name.contains("/"), !name.contains("\\") else { return false }
        let mid = name.dropFirst(pfx.count).dropLast(4)
        return !mid.isEmpty && mid.utf8.allSatisfy { ($0 >= 0x30 && $0 <= 0x39) || ($0 >= 0x41 && $0 <= 0x5A) || ($0 >= 0x61 && $0 <= 0x7A) || $0 == 0x5F || $0 == 0x2D }
    }

    private static func validateWav(_ url: URL, maxBytes: Int64) throws -> Int64 {
        let check = URL(fileURLWithPath: url.path, isDirectory: false)
        guard let v = try? check.resourceValues(forKeys: [.isSymbolicLinkKey, .isRegularFileKey, .fileSizeKey]) else { throw TrackStoreError.trackNotFound(url.path) }
        if v.isSymbolicLink == true { throw TrackStoreError.symlinkNotAllowed(url.path) }
        guard v.isRegularFile == true else { throw TrackStoreError.invalidPath(url.path) }
        let size = Int64(v.fileSize ?? 0)
        guard size >= minWavBytes else { throw TrackStoreError.invalidWavFormat("WAV smaller than 44 bytes: \(url.path)") }
        guard size <= maxBytes else { throw TrackStoreError.fileTooLarge(bytes: size, limit: maxBytes) }
        let raw = try Data(contentsOf: check, options: .mappedIfSafe)
        guard raw.count == Int(size) else { throw TrackStoreError.invalidWavFormat("WAV size mismatch: \(url.path)") }
        do { _ = try AppleAudioHost.parseStereoPcm16Wav(raw) }
        catch { throw TrackStoreError.invalidWavFormat("invalid 48kHz stereo PCM16 WAV: \(url.path)") }
        return size
    }

    private static func sanitizeStation(_ s: FmStation) -> FmStation {
        let k = s.keyscale.trimmingCharacters(in: .whitespacesAndNewlines), sig = s.timesignature.trimmingCharacters(in: .whitespacesAndNewlines)
        return FmStation(id: s.id, name: s.name.trimmingCharacters(in: .whitespacesAndNewlines), frequencyMhz: s.frequencyMhz, caption: s.caption.trimmingCharacters(in: .whitespacesAndNewlines), bpm: s.bpm, keyscale: k.isEmpty ? "C minor" : k, timesignature: sig.isEmpty ? "4" : sig, defaultLyrics: s.defaultLyrics.trimmingCharacters(in: .whitespacesAndNewlines), paletteIndex: s.paletteIndex, language: s.language, isBuiltIn: false, allowsRandomVocals: s.allowsRandomVocals, stationRevision: s.stationRevision)
    }

    private static func encodeJson<T: Encodable>(_ value: T) throws -> Data {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        let data = try enc.encode(value)
        guard data.count <= maxJsonBytes else { throw TrackStoreError.metadataTooLarge(bytes: data.count, limit: maxJsonBytes) }
        return data
    }

    private static func writeJson<T: Encodable>(_ value: T, to url: URL) throws { try encodeJson(value).write(to: url, options: .atomic) }
    private static func requireSafeId(_ id: String) throws { guard isSafeId(id) else { throw TrackStoreError.invalidId(id) } }
    private static func satAdd(_ a: Int, _ b: Int) -> Int {
        let (s, o) = a.addingReportingOverflow(b)
        return o ? (b >= 0 ? Int.max : 0) : max(0, s)
    }
    private func onIoQueue<T>(_ body: () throws -> T) rethrows -> T { DispatchQueue.getSpecific(key: ioQueueKey) == true ? try body() : try ioQueue.sync(execute: body) }
    private func dirUrl(for tier: TrackTier) -> URL { tier == .cache ? cacheDir : favoritesDir }
    private func fileUrl(id: String, tier: TrackTier, ext: String) -> URL { dirUrl(for: tier).appendingPathComponent("\(Self.safeFileStem(for: id)).\(ext)") }
}
