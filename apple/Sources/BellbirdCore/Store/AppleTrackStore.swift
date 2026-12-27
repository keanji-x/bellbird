import Dispatch
import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

/// Errors thrown by `AppleTrackStore` for validation, symlink safety, limits, and I/O failures.
public enum TrackStoreError: Error, Equatable, Sendable {
    case invalidId(String), invalidPath(String), symlinkNotAllowed(String)
    case invalidWavFormat(String), fileTooLarge(bytes: Int64, limit: Int64)
    case metadataTooLarge(bytes: Int, limit: Int), managedSourceNotMovable(String)
    case trackNotFound(String), builtInProtected(String), limitReached(String)
    case invalidData(String), ioFailure(String)
}

/// Persistent local store for Infinity FM bounded LRU cache, permanent favorites,
/// custom FM stations, and lyric drafts.
///
/// Concurrency invariant (A4/A5/A7): zero UI imports, zero external dependencies,
/// and zero locks across disk I/O. All index mutations and directory-FD-relative
/// file I/O run serialized on `ioQueue`.
public final class AppleTrackStore: @unchecked Sendable {
    public static let defaultMaxCacheCount = 24
    public static let defaultMaxCacheBytes: Int64 = 130 * 1024 * 1024
    public static let defaultMaxTrackWavBytes: Int64 = 48 * 1024 * 1024
    public static let maxJsonBytes = 4 * 1024 * 1024
    public static let maxCustomStations = 24
    public static let maxUserLyrics = 64
    public static let minWavBytes: Int64 = 44

    private static let schemaVersion = 1
    private static let copyChunkBytes = 64 * 1024
    private static let tempPrefix = ".bellbird_store_"
    private static let tempSuffix = ".tmp"
    private static let builtInStationIds = Set(FmStation.defaultStations.map(\.id))
    private static let builtInLyricIds = Set(LyricDraft.builtInSamples.map(\.id))
    private static let defaultBuiltInPoolIds = Set(LyricDraft.builtInSamples.filter(\.inRadioPool).map(\.id))

    private struct StationsPayload: Codable { let version: Int; let customStations: [FmStation] }
    private struct LyricsPayload: Codable { let version: Int; let userLyrics: [LyricDraft]; let builtInLyricsInRadioPool: [String] }
    private struct TrackSidecar<T: Codable>: Codable { let version: Int; let wavFileName: String; let track: T }
    private struct StoredTrack<T: Sendable>: Sendable { var track: T; let fileStem: String; let wavFileName: String }
    private struct ValidatedSourceInfo { let sizeBytes: Int64; let dev: dev_t; let ino: ino_t }
    private struct DirHandles { let rootUrl: URL; let rootFd: Int32; let cacheFd: Int32; let favoritesFd: Int32 }
    private enum TrackTier { case cache, favorite }

    public let rootDirectory: URL
    public let maxCacheCount: Int
    public let maxCacheBytes: Int64
    public let maxTrackWavBytes: Int64

    private let cacheDir: URL
    private let favoritesDir: URL
    private let stationsFileName = "stations.json"
    private let lyricsFileName = "lyrics.json"
    private let rootFd: Int32
    private let cacheFd: Int32
    private let favoritesFd: Int32
    private let ioQueue: DispatchQueue
    private let ioQueueKey: DispatchSpecificKey<Bool>

    private var cachedEntries: [String: StoredTrack<CachedTrack>] = [:]
    private var favoriteEntries: [String: StoredTrack<FavoriteTrack>] = [:]
    private var customStations: [FmStation] = []
    private var userLyrics: [LyricDraft] = []
    private var builtInLyricsInRadioPool: Set<String> = AppleTrackStore.defaultBuiltInPoolIds
    private var _pinnedTrackId: String?
    private var _testBeforeJsonCommit: (@Sendable () -> Bool)?

    var testBeforeJsonCommit: (@Sendable () -> Bool)? {
        get { onIoQueue { () -> (@Sendable () -> Bool)? in self._testBeforeJsonCommit } }
        set { onIoQueue { () -> Void in self._testBeforeJsonCommit = newValue } }
    }

    public init(
        rootDirectory: URL, maxCacheCount: Int = AppleTrackStore.defaultMaxCacheCount,
        maxCacheBytes: Int64 = AppleTrackStore.defaultMaxCacheBytes, maxTrackWavBytes: Int64 = AppleTrackStore.defaultMaxTrackWavBytes
    ) throws {
        let queue = DispatchQueue(label: "io.bellbird.apple.trackstore.io", qos: .utility), key = DispatchSpecificKey<Bool>()
        queue.setSpecific(key: key, value: true)
        let handles = try queue.sync { () throws -> DirHandles in try Self.openStoreDirectories(rootDirectory) }
        self.ioQueue = queue; self.ioQueueKey = key
        self.rootDirectory = handles.rootUrl; self.rootFd = handles.rootFd
        self.cacheFd = handles.cacheFd; self.favoritesFd = handles.favoritesFd
        self.cacheDir = handles.rootUrl.appendingPathComponent("cache", isDirectory: true)
        self.favoritesDir = handles.rootUrl.appendingPathComponent("favorites", isDirectory: true)
        self.maxCacheCount = max(1, maxCacheCount)
        self.maxCacheBytes = max(Self.minWavBytes, maxCacheBytes)
        self.maxTrackWavBytes = max(Self.minWavBytes, maxTrackWavBytes)
        try self.onIoQueue { () throws -> Void in try self.loadAndHealLocked() }
    }

    deinit {
        var f = self.favoritesFd, c = self.cacheFd, r = self.rootFd
        Self.closeOnce(&f)
        Self.closeOnce(&c)
        Self.closeOnce(&r)
    }

    // MARK: - Strict Safe ID & Case-Insensitive-Safe File Stem

    /// Returns true iff `id` is 1...128 ASCII characters matching `[A-Za-z0-9_-]`.
    public static func isSafeId(_ id: String) -> Bool {
        let bytes = id.utf8
        guard !bytes.isEmpty, bytes.count <= 128 else { return false }
        return bytes.allSatisfy {
            ($0 >= 0x41 && $0 <= 0x5A) || ($0 >= 0x61 && $0 <= 0x7A)
                || ($0 >= 0x30 && $0 <= 0x39) || $0 == 0x5F || $0 == 0x2D
        }
    }

    /// Deterministic case-insensitive-volume-safe stem: `<lowercased>_<fnv1a64hex(id)>`.
    public static func safeFileStem(for id: String) -> String {
        var h: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in id.utf8 {
            h ^= UInt64(byte)
            h = h &* 0x0000_0100_0000_01b3
        }
        let hex = String(h, radix: 16, uppercase: false)
        let pad = String(repeating: "0", count: max(0, 16 - hex.count))
        return "\(id.lowercased())_\(pad)\(hex)"
    }

    @inline(__always)
    private static func requireSafeId(_ id: String) throws {
        guard isSafeId(id) else { throw TrackStoreError.invalidId(id) }
    }

    // MARK: - Pin & Bounded LRU Cache Pool

    public var pinnedTrackId: String? {
        onIoQueue { () -> String? in self._pinnedTrackId }
    }

    /// Marks the currently playing/relaying cached track ID as exempt from LRU eviction.
    public func setPinnedTrackId(_ id: String?) {
        onIoQueue { () -> Void in
            self._pinnedTrackId = id.flatMap { Self.isSafeId($0) ? $0 : nil }
        }
    }

    @discardableResult
    public func registerCachedTrack(_ track: CachedTrack, wavSourceUrl: URL, moveSource: Bool = false) throws -> CachedTrack {
        try onIoQueue { () throws -> CachedTrack in
            try Self.requireSafeId(track.id)
            let stem = Self.safeFileStem(for: track.id)
            let committed = try self.persistTrackPair(
                externalSourceUrl: wavSourceUrl, internalSource: nil, tier: .cache,
                fileStem: stem, oldWavFileName: self.cachedEntries[track.id]?.wavFileName, moveSource: moveSource
            ) { (size: Int64, wavFileName: String) throws -> Data in
                try Self.encodeJson(TrackSidecar(version: Self.schemaVersion, wavFileName: wavFileName, track: Self.withSize(track, sizeBytes: size)))
            }
            let stored = Self.withSize(track, sizeBytes: committed.sizeBytes)
            self.cachedEntries[track.id] = StoredTrack(track: stored, fileStem: stem, wavFileName: committed.wavFileName)
            var protected = Set<String>([track.id])
            if let pinned = self._pinnedTrackId { protected.insert(pinned) }
            self.evictCacheLocked(protectedIds: protected)
            return stored
        }
    }

    @discardableResult
    public func touchCachedTrack(id: String, nowMs: Int64) throws -> CachedTrack? {
        try onIoQueue { () throws -> CachedTrack? in
            try Self.requireSafeId(id)
            guard var entry = self.cachedEntries[id] else { return nil }
            entry.track.lastAccessedAtMs = nowMs
            let data = try Self.encodeJson(TrackSidecar(version: Self.schemaVersion, wavFileName: entry.wavFileName, track: entry.track))
            try Self.writeFileAtomicAt(dirFd: self.cacheFd, fileName: "\(entry.fileStem).json", data: data)
            self.cachedEntries[id] = entry
            return entry.track
        }
    }

    public func deleteCachedTrack(id: String) throws { try self.deleteTrack(id: id, tier: .cache) }
    public func cachedWavUrl(id: String) -> URL? { self.verifiedWavUrl(id: id, tier: .cache) }

    public func listCachedTracks(stationId: String? = nil) -> [CachedTrack] {
        onIoQueue { () -> [CachedTrack] in
            let filter = stationId?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let all = self.cachedEntries.values.map(\.track)
            let base = filter.isEmpty ? all : all.filter { $0.stationId == filter }
            return base.sorted { a, b in
                if a.lastAccessedAtMs != b.lastAccessedAtMs { return a.lastAccessedAtMs > b.lastAccessedAtMs }
                return a.createdAtMs != b.createdAtMs ? a.createdAtMs > b.createdAtMs : a.id < b.id
            }
        }
    }

    // MARK: - Permanent Favorites & Feedback

    @discardableResult
    public func saveFavorite(fromCachedId id: String, nowMs: Int64? = nil) throws -> FavoriteTrack {
        try onIoQueue { () throws -> FavoriteTrack in
            try Self.requireSafeId(id)
            guard let entry = self.cachedEntries[id] else { throw TrackStoreError.trackNotFound(id) }
            let c = entry.track
            let fav = FavoriteTrack(
                id: c.id, title: c.title, prompt: c.prompt, lyrics: c.lyrics, bpm: c.bpm, keyscale: c.keyscale,
                durationMs: c.durationMs, seed: c.seed, renderMode: c.renderMode, stationId: c.stationId,
                lyricId: c.lyricId, createdAtMs: nowMs ?? c.createdAtMs, sizeBytes: c.sizeBytes, stats: c.stats
            )
            return try self.saveFavoriteLocked(fav, internalSource: (self.cacheFd, entry.wavFileName), externalSourceUrl: nil)
        }
    }

    @discardableResult
    public func saveFavorite(_ track: FavoriteTrack, wavSourceUrl: URL) throws -> FavoriteTrack {
        try onIoQueue { () throws -> FavoriteTrack in
            try Self.requireSafeId(track.id)
            return try self.saveFavoriteLocked(track, internalSource: nil, externalSourceUrl: wavSourceUrl)
        }
    }

    private func saveFavoriteLocked(
        _ track: FavoriteTrack,
        internalSource: (dirFd: Int32, name: String)?,
        externalSourceUrl: URL?
    ) throws -> FavoriteTrack {
        let stem = Self.safeFileStem(for: track.id)
        let committed = try self.persistTrackPair(
            externalSourceUrl: externalSourceUrl, internalSource: internalSource, tier: .favorite,
            fileStem: stem, oldWavFileName: self.favoriteEntries[track.id]?.wavFileName, moveSource: false
        ) { (size: Int64, wavFileName: String) throws -> Data in
            try Self.encodeJson(TrackSidecar(version: Self.schemaVersion, wavFileName: wavFileName, track: Self.withSize(track, sizeBytes: size)))
        }
        let stored = Self.withSize(track, sizeBytes: committed.sizeBytes)
        self.favoriteEntries[track.id] = StoredTrack(track: stored, fileStem: stem, wavFileName: committed.wavFileName)
        return stored
    }

    public func deleteFavorite(id: String) throws { try self.deleteTrack(id: id, tier: .favorite) }
    public func favoriteWavUrl(id: String) -> URL? { self.verifiedWavUrl(id: id, tier: .favorite) }
    public func isFavorite(id: String) -> Bool { onIoQueue { () -> Bool in Self.isSafeId(id) && self.favoriteEntries[id] != nil } }

    public func listFavorites(stationId: String? = nil) -> [FavoriteTrack] {
        onIoQueue { () -> [FavoriteTrack] in
            let filter = stationId?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let all = self.favoriteEntries.values.map(\.track)
            let base = filter.isEmpty ? all : all.filter { $0.stationId == filter }
            return base.sorted { a, b in a.createdAtMs != b.createdAtMs ? a.createdAtMs > b.createdAtMs : a.id < b.id }
        }
    }

    public func recordFeedback(
        id: String, source: RadioSlotSource,
        completeDelta: Int = 0, replayDelta: Int = 0, earlySkipDelta: Int = 0, nowMs: Int64
    ) throws {
        try onIoQueue { () throws -> Void in
            try Self.requireSafeId(id)
            func apply(_ s: RadioTrackStats) -> RadioTrackStats {
                RadioTrackStats(
                    completeCount: Self.saturatingAdd(s.completeCount, completeDelta),
                    replayCount: Self.saturatingAdd(s.replayCount, replayDelta),
                    earlySkipCount: Self.saturatingAdd(s.earlySkipCount, earlySkipDelta),
                    lastPlayedAtMs: nowMs > 0 ? max(s.lastPlayedAtMs, nowMs) : s.lastPlayedAtMs
                )
            }
            switch source {
            case .fresh:
                return
            case .cached:
                guard var entry = self.cachedEntries[id] else { throw TrackStoreError.trackNotFound(id) }
                entry.track.stats = apply(entry.track.stats)
                let data = try Self.encodeJson(TrackSidecar(version: Self.schemaVersion, wavFileName: entry.wavFileName, track: entry.track))
                try Self.writeFileAtomicAt(dirFd: self.cacheFd, fileName: "\(entry.fileStem).json", data: data)
                self.cachedEntries[id] = entry
            case .favorite:
                guard var entry = self.favoriteEntries[id] else { throw TrackStoreError.trackNotFound(id) }
                entry.track.stats = apply(entry.track.stats)
                let data = try Self.encodeJson(TrackSidecar(version: Self.schemaVersion, wavFileName: entry.wavFileName, track: entry.track))
                try Self.writeFileAtomicAt(dirFd: self.favoritesFd, fileName: "\(entry.fileStem).json", data: data)
                self.favoriteEntries[id] = entry
            }
        }
    }

    /// Merges favorites and cached tracks for `stationId` into scheduler-ready catalog entries.
    public func catalogTracks(stationId: String) -> [RadioCatalogTrack] {
        onIoQueue { () -> [RadioCatalogTrack] in
            let target = stationId.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !target.isEmpty else { return [] }
            let favs = self.favoriteEntries.values.map(\.track).filter { $0.stationId == target }.map { $0.toCatalogTrack() }
            let hist = self.cachedEntries.values.map(\.track).filter { $0.stationId == target }.map { $0.toCatalogTrack() }
            return EndlessRadioScheduler.buildUnifiedCatalog(favorites: favs, history: hist)
        }
    }

    // MARK: - Custom Stations & Lyric Drafts

    public func listStations() -> [FmStation] {
        onIoQueue { () -> [FmStation] in FmStation.defaultStations + self.customStations }
    }

    @discardableResult
    public func upsertCustomStation(_ station: FmStation) throws -> FmStation {
        try onIoQueue { () throws -> FmStation in
            try Self.requireSafeId(station.id)
            guard !Self.builtInStationIds.contains(station.id) else { throw TrackStoreError.builtInProtected(station.id) }
            let name = station.name.trimmingCharacters(in: .whitespacesAndNewlines)
            let caption = station.caption.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty, !caption.isEmpty else {
                throw TrackStoreError.invalidData("station name and caption must be non-empty")
            }
            let idx = self.customStations.firstIndex(where: { $0.id == station.id })
            if idx == nil && self.customStations.count >= Self.maxCustomStations {
                throw TrackStoreError.limitReached("maxCustomStations (\(Self.maxCustomStations)) reached")
            }
            let key = station.keyscale.trimmingCharacters(in: .whitespacesAndNewlines)
            let sig = station.timesignature.trimmingCharacters(in: .whitespacesAndNewlines)
            let stored = FmStation(
                id: station.id, name: name, frequencyMhz: station.frequencyMhz, caption: caption, bpm: station.bpm,
                keyscale: key.isEmpty ? "C minor" : key, timesignature: sig.isEmpty ? "4" : sig,
                defaultLyrics: station.defaultLyrics.trimmingCharacters(in: .whitespacesAndNewlines),
                paletteIndex: station.paletteIndex, language: station.language, isBuiltIn: false,
                allowsRandomVocals: station.allowsRandomVocals, stationRevision: station.stationRevision
            )
            var next = self.customStations
            if let idx { next[idx] = stored } else { next.append(stored) }
            try self.persistStationsLocked(next)
            self.customStations = next
            return stored
        }
    }

    public func deleteCustomStation(id: String) throws {
        try onIoQueue { () throws -> Void in
            try Self.requireSafeId(id)
            guard !Self.builtInStationIds.contains(id) else { throw TrackStoreError.builtInProtected(id) }
            let next = self.customStations.filter { $0.id != id }
            if next.count != self.customStations.count {
                try self.persistStationsLocked(next)
                self.customStations = next
            }
        }
    }

    public func listLyricDrafts() -> [LyricDraft] {
        onIoQueue { () -> [LyricDraft] in
            let builtIns = LyricDraft.builtInSamples.map { s in
                LyricDraft(
                    id: s.id, title: s.title, text: s.text, languageTag: s.languageTag, isBuiltIn: true,
                    inRadioPool: self.builtInLyricsInRadioPool.contains(s.id), updatedAtMs: s.updatedAtMs, revision: s.revision
                )
            }
            let users = self.userLyrics.sorted { a, b in
                a.updatedAtMs != b.updatedAtMs ? a.updatedAtMs > b.updatedAtMs : a.id < b.id
            }
            return builtIns + users
        }
    }

    @discardableResult
    public func upsertLyricDraft(_ draft: LyricDraft) throws -> LyricDraft {
        try onIoQueue { () throws -> LyricDraft in
            try Self.requireSafeId(draft.id)
            guard !Self.builtInLyricIds.contains(draft.id) else { throw TrackStoreError.builtInProtected(draft.id) }
            let text = draft.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { throw TrackStoreError.invalidData("lyric draft text must be non-empty") }
            let idx = self.userLyrics.firstIndex(where: { $0.id == draft.id })
            if idx == nil && self.userLyrics.count >= Self.maxUserLyrics {
                throw TrackStoreError.limitReached("maxUserLyrics (\(Self.maxUserLyrics)) reached")
            }
            let title = draft.title.trimmingCharacters(in: .whitespacesAndNewlines)
            let stored = LyricDraft(
                id: draft.id, title: title.isEmpty ? "Untitled" : title, text: text,
                languageTag: draft.languageTag, isBuiltIn: false, inRadioPool: draft.inRadioPool,
                updatedAtMs: draft.updatedAtMs, revision: draft.revision
            )
            var next = self.userLyrics
            if let idx { next[idx] = stored } else { next.append(stored) }
            try self.persistLyricsLocked(userLyrics: next, builtInPool: self.builtInLyricsInRadioPool)
            self.userLyrics = next
            return stored
        }
    }

    public func deleteLyricDraft(id: String) throws {
        try onIoQueue { () throws -> Void in
            try Self.requireSafeId(id)
            guard !Self.builtInLyricIds.contains(id) else { throw TrackStoreError.builtInProtected(id) }
            let next = self.userLyrics.filter { $0.id != id }
            if next.count != self.userLyrics.count {
                try self.persistLyricsLocked(userLyrics: next, builtInPool: self.builtInLyricsInRadioPool)
                self.userLyrics = next
            }
        }
    }

    public func setLyricInRadioPool(id: String, inPool: Bool) throws {
        try onIoQueue { () throws -> Void in
            try Self.requireSafeId(id)
            if Self.builtInLyricIds.contains(id) {
                var nextPool = self.builtInLyricsInRadioPool
                if inPool { nextPool.insert(id) } else { nextPool.remove(id) }
                try self.persistLyricsLocked(userLyrics: self.userLyrics, builtInPool: nextPool)
                self.builtInLyricsInRadioPool = nextPool
                return
            }
            guard let idx = self.userLyrics.firstIndex(where: { $0.id == id }) else {
                throw TrackStoreError.trackNotFound(id)
            }
            var next = self.userLyrics
            let c = next[idx]
            next[idx] = LyricDraft(
                id: c.id, title: c.title, text: c.text, languageTag: c.languageTag,
                isBuiltIn: false, inRadioPool: inPool, updatedAtMs: c.updatedAtMs, revision: c.revision
            )
            try self.persistLyricsLocked(userLyrics: next, builtInPool: self.builtInLyricsInRadioPool)
            self.userLyrics = next
        }
    }

    // MARK: - Startup Self-Healing & Eviction

    private func loadAndHealLocked() throws {
        for name in try Self.listDirNames(dirFd: self.rootFd) where name.hasPrefix(Self.tempPrefix) && name.hasSuffix(Self.tempSuffix) {
            Self.unlinkIfNotDirectoryAt(dirFd: self.rootFd, name: name)
        }
        self.cachedEntries = try self.loadTracksAndHealLocked(tier: .cache, as: CachedTrack.self)
        self.favoriteEntries = try self.loadTracksAndHealLocked(tier: .favorite, as: FavoriteTrack.self)
        self.evictCacheLocked(protectedIds: Set<String>())
        try self.loadStationsLocked()
        try self.loadLyricsLocked()
    }

    private func loadTracksAndHealLocked<T: Codable & Sendable>(tier: TrackTier, as type: T.Type) throws -> [String: StoredTrack<T>] {
        let dirFd = self.fd(for: tier), allowCleanup = (tier == .cache)
        var jsonNames: [String] = [], wavNames: [String] = []
        for name in try Self.listDirNames(dirFd: dirFd) {
            if name.hasPrefix(Self.tempPrefix) && name.hasSuffix(Self.tempSuffix) {
                Self.unlinkIfNotDirectoryAt(dirFd: dirFd, name: name)
            } else if name.hasSuffix(".json") {
                jsonNames.append(name)
            } else if name.hasSuffix(".wav") {
                wavNames.append(name)
            }
        }
        var loaded: [String: StoredTrack<T>] = [:], referencedWavs = Set<String>(), protectedStems = Set<String>()
        let decoder = JSONDecoder()
        for jsonName in jsonNames.sorted() {
            let stem = String(jsonName.dropLast(5))
            guard !stem.isEmpty else { continue }
            let jsonData: Data
            do { jsonData = try Self.readRegularFileAt(dirFd: dirFd, name: jsonName, maxBytes: Self.maxJsonBytes) }
            catch { protectedStems.insert(stem); continue }
            let sidecar: TrackSidecar<T>
            do { sidecar = try decoder.decode(TrackSidecar<T>.self, from: jsonData) }
            catch is DecodingError { if allowCleanup { Self.unlinkIfNotDirectoryAt(dirFd: dirFd, name: jsonName) }; continue }
            catch { protectedStems.insert(stem); continue }
            let trackId: String? = (sidecar.track as? CachedTrack)?.id ?? (sidecar.track as? FavoriteTrack)?.id
            guard let id = trackId, Self.isSafeId(id), Self.safeFileStem(for: id) == stem,
                  Self.isValidVersionedWavFileName(sidecar.wavFileName, fileStem: stem) else {
                if allowCleanup { Self.unlinkIfNotDirectoryAt(dirFd: dirFd, name: jsonName) }; continue
            }
            let wavInfo: ValidatedSourceInfo
            do { wavInfo = try Self.validateWavAt(dirFd: dirFd, name: sidecar.wavFileName, maxBytes: self.maxTrackWavBytes) }
            catch TrackStoreError.trackNotFound, TrackStoreError.invalidWavFormat {
                if allowCleanup { Self.unlinkIfNotDirectoryAt(dirFd: dirFd, name: jsonName) }; continue
            } catch {
                protectedStems.insert(stem); referencedWavs.insert(sidecar.wavFileName); continue
            }
            referencedWavs.insert(sidecar.wavFileName)
            if let c = sidecar.track as? CachedTrack, let t = Self.withSize(c, sizeBytes: wavInfo.sizeBytes) as? T {
                loaded[id] = StoredTrack(track: t, fileStem: stem, wavFileName: sidecar.wavFileName)
            } else if let f = sidecar.track as? FavoriteTrack, let t = Self.withSize(f, sizeBytes: wavInfo.sizeBytes) as? T {
                loaded[id] = StoredTrack(track: t, fileStem: stem, wavFileName: sidecar.wavFileName)
            }
        }
        // Favorites are never auto-deleted on load. Cache removes only unreferenced non-protected WAVs.
        if allowCleanup {
            for wavName in wavNames where !referencedWavs.contains(wavName) && !protectedStems.contains(where: { wavName.hasPrefix("\($0).") }) {
                Self.unlinkIfNotDirectoryAt(dirFd: dirFd, name: wavName)
            }
        }
        return loaded
    }

    private func evictCacheLocked(protectedIds: Set<String>) {
        var totalBytes = self.cachedEntries.values.reduce(Int64(0)) { $0 + max(0, $1.track.sizeBytes) }
        guard self.cachedEntries.count > self.maxCacheCount || totalBytes > self.maxCacheBytes else { return }
        let victims = self.cachedEntries.values
            .filter { !protectedIds.contains($0.track.id) }
            .sorted { a, b in
                if a.track.lastAccessedAtMs != b.track.lastAccessedAtMs { return a.track.lastAccessedAtMs < b.track.lastAccessedAtMs }
                if a.track.createdAtMs != b.track.createdAtMs { return a.track.createdAtMs < b.track.createdAtMs }
                return a.track.id < b.track.id
            }
        var removedAny = false
        for v in victims {
            guard self.cachedEntries.count > self.maxCacheCount || totalBytes > self.maxCacheBytes else { break }
            let wavRemoved = Self.unlinkRegularOrAbsentAt(dirFd: self.cacheFd, name: v.wavFileName)
            guard wavRemoved else { continue }
            _ = Self.unlinkRegularOrAbsentAt(dirFd: self.cacheFd, name: "\(v.fileStem).json")
            self.cachedEntries.removeValue(forKey: v.track.id)
            totalBytes -= max(0, v.track.sizeBytes)
            removedAny = true
        }
        if removedAny { _ = fsync(self.cacheFd) }
    }

    private func loadStationsLocked() throws {
        let data: Data
        do {
            data = try Self.readRegularFileAt(dirFd: self.rootFd, name: self.stationsFileName, maxBytes: Self.maxJsonBytes)
        } catch TrackStoreError.trackNotFound {
            self.customStations = []; return
        }
        let payload: StationsPayload
        do {
            payload = try JSONDecoder().decode(StationsPayload.self, from: data)
        } catch {
            throw TrackStoreError.invalidData("corrupt \(self.stationsFileName): \(error)")
        }
        var seen = Self.builtInStationIds, valid: [FmStation] = []
        for s in payload.customStations where Self.isSafeId(s.id) && seen.insert(s.id).inserted {
            let name = s.name.trimmingCharacters(in: .whitespacesAndNewlines), cap = s.caption.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty, !cap.isEmpty, valid.count < Self.maxCustomStations else { continue }
            valid.append(FmStation(
                id: s.id, name: name, frequencyMhz: s.frequencyMhz, caption: cap, bpm: s.bpm,
                keyscale: s.keyscale, timesignature: s.timesignature, defaultLyrics: s.defaultLyrics,
                paletteIndex: s.paletteIndex, language: s.language, isBuiltIn: false,
                allowsRandomVocals: s.allowsRandomVocals, stationRevision: s.stationRevision
            ))
        }
        self.customStations = valid
    }

    private func loadLyricsLocked() throws {
        let data: Data
        do {
            data = try Self.readRegularFileAt(dirFd: self.rootFd, name: self.lyricsFileName, maxBytes: Self.maxJsonBytes)
        } catch TrackStoreError.trackNotFound {
            self.userLyrics = []; self.builtInLyricsInRadioPool = Self.defaultBuiltInPoolIds; return
        }
        let payload: LyricsPayload
        do {
            payload = try JSONDecoder().decode(LyricsPayload.self, from: data)
        } catch {
            throw TrackStoreError.invalidData("corrupt \(self.lyricsFileName): \(error)")
        }
        var seen = Self.builtInLyricIds, valid: [LyricDraft] = []
        for d in payload.userLyrics where Self.isSafeId(d.id) && seen.insert(d.id).inserted {
            let text = d.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty, valid.count < Self.maxUserLyrics else { continue }
            valid.append(LyricDraft(
                id: d.id, title: d.title, text: text, languageTag: d.languageTag,
                isBuiltIn: false, inRadioPool: d.inRadioPool, updatedAtMs: d.updatedAtMs, revision: d.revision
            ))
        }
        self.userLyrics = valid
        self.builtInLyricsInRadioPool = Set(payload.builtInLyricsInRadioPool).intersection(Self.builtInLyricIds)
    }

    private func persistStationsLocked(_ stations: [FmStation]) throws {
        let data = try Self.encodeJson(StationsPayload(version: Self.schemaVersion, customStations: stations))
        try Self.writeFileAtomicAt(dirFd: self.rootFd, fileName: self.stationsFileName, data: data)
    }

    private func persistLyricsLocked(userLyrics: [LyricDraft], builtInPool: Set<String>) throws {
        let payload = LyricsPayload(
            version: Self.schemaVersion, userLyrics: userLyrics, builtInLyricsInRadioPool: builtInPool.sorted()
        )
        try Self.writeFileAtomicAt(dirFd: self.rootFd, fileName: self.lyricsFileName, data: try Self.encodeJson(payload))
    }

    // MARK: - Tier Helpers & Versioned Atomic Persistence

    private func deleteTrack(id: String, tier: TrackTier) throws {
        try onIoQueue { () throws -> Void in
            try Self.requireSafeId(id)
            let dirFd = self.fd(for: tier)
            guard let entry = self.entryWavAndStem(id: id, tier: tier) else { return }
            try Self.unlinkRegularOrAbsentThrowingAt(dirFd: dirFd, name: entry.wavFileName)
            try Self.unlinkRegularOrAbsentThrowingAt(dirFd: dirFd, name: "\(entry.fileStem).json")
            if tier == .cache { self.cachedEntries.removeValue(forKey: id) }
            else { self.favoriteEntries.removeValue(forKey: id) }
            _ = fsync(dirFd)
        }
    }

    private func verifiedWavUrl(id: String, tier: TrackTier) -> URL? {
        onIoQueue { () -> URL? in
            guard Self.isSafeId(id), let entry = self.entryWavAndStem(id: id, tier: tier) else { return nil }
            let dirFd = self.fd(for: tier), dirUrl = self.dirUrl(for: tier)
            let candidate = dirUrl.appendingPathComponent(entry.wavFileName, isDirectory: false)
            var pathSt = stat()
            guard Self.pathMatchesFd(self.rootDirectory.path, fd: self.rootFd, expectedMode: S_IFDIR),
                  Self.pathMatchesFd(dirUrl.path, fd: dirFd, expectedMode: S_IFDIR),
                  let fdSt = try? Self.fstatatIfPresent(dirFd: dirFd, name: entry.wavFileName),
                  (fdSt.st_mode & S_IFMT) == S_IFREG,
                  candidate.path.withCString({ lstat($0, &pathSt) }) == 0,
                  (pathSt.st_mode & S_IFMT) == S_IFREG,
                  pathSt.st_dev == fdSt.st_dev,
                  pathSt.st_ino == fdSt.st_ino else { return nil }
            return candidate
        }
    }

    private func entryWavAndStem(id: String, tier: TrackTier) -> (fileStem: String, wavFileName: String)? {
        if tier == .cache { return self.cachedEntries[id].map { ($0.fileStem, $0.wavFileName) } }
        return self.favoriteEntries[id].map { ($0.fileStem, $0.wavFileName) }
    }

    private func isManagedSourceLocked(normalizedPath: String, dev: dev_t, ino: ino_t) -> Bool {
        let rootPath = self.rootDirectory.path
        let rootPrefix = rootPath == "/" ? "/" : rootPath + "/"
        if normalizedPath == rootPath || normalizedPath.hasPrefix(rootPrefix) { return true }
        for e in self.cachedEntries.values {
            if let st = try? Self.fstatatIfPresent(dirFd: self.cacheFd, name: e.wavFileName),
               st.st_dev == dev && st.st_ino == ino { return true }
        }
        for e in self.favoriteEntries.values {
            if let st = try? Self.fstatatIfPresent(dirFd: self.favoritesFd, name: e.wavFileName),
               st.st_dev == dev && st.st_ino == ino { return true }
        }
        return false
    }

    private func persistTrackPair(
        externalSourceUrl: URL?, internalSource: (dirFd: Int32, name: String)?, tier: TrackTier,
        fileStem: String, oldWavFileName: String?, moveSource: Bool, makeJson: (Int64, String) throws -> Data
    ) throws -> (sizeBytes: Int64, wavFileName: String) {
        let destFd = self.fd(for: tier)
        var srcFd: Int32 = -1, srcParentFd: Int32 = -1, unlinkFileName: String?
        let srcInfo: ValidatedSourceInfo
        defer { Self.closeOnce(&srcFd); Self.closeOnce(&srcParentFd) }

        if let internalSource {
            srcFd = try Self.openRegularReadOnlyAt(dirFd: internalSource.dirFd, name: internalSource.name)
            srcInfo = try Self.validateWavDescriptor(srcFd, path: internalSource.name, maxBytes: self.maxTrackWavBytes)
        } else if let sourceUrl = externalSourceUrl {
            let opened = try Self.openValidatedExternalWav(sourceUrl, maxBytes: self.maxTrackWavBytes)
            srcFd = opened.fd; srcParentFd = opened.parentFd; srcInfo = opened.info; unlinkFileName = opened.fileName
            if moveSource && self.isManagedSourceLocked(normalizedPath: opened.normalizedPath, dev: srcInfo.dev, ino: srcInfo.ino) {
                throw TrackStoreError.managedSourceNotMovable(sourceUrl.path)
            }
        } else {
            throw TrackStoreError.invalidPath("missing WAV source")
        }

        let newWavName = "\(fileStem).\(Self.randomHexId()).wav", wavTmp = Self.makeTempName()
        let jsonData = try makeJson(srcInfo.sizeBytes, newWavName)
        var keepWavTmp = false, keepNewWav = false
        defer {
            if !keepWavTmp { _ = wavTmp.withCString { unlinkat(destFd, $0, 0) } }
            if keepWavTmp && !keepNewWav { _ = newWavName.withCString { unlinkat(destFd, $0, 0) } }
        }

        let copiedBytes = try Self.copyDescriptorToTempAt(srcFd: srcFd, expectedBytes: srcInfo.sizeBytes, dirFd: destFd, tempName: wavTmp)
        let finalJson = copiedBytes == srcInfo.sizeBytes ? jsonData : try makeJson(copiedBytes, newWavName)
        guard Self.renameAt(dirFd: destFd, from: wavTmp, to: newWavName) == 0 else {
            throw TrackStoreError.ioFailure("renameat WAV failed for \(newWavName) (errno \(errno))")
        }
        keepWavTmp = true
        if let hook = self._testBeforeJsonCommit, !hook() { throw TrackStoreError.ioFailure("injected failure before JSON commit") }
        try Self.writeFileAtomicAt(dirFd: destFd, fileName: "\(fileStem).json", data: finalJson)
        keepNewWav = true

        if let oldWav = oldWavFileName, oldWav != newWavName {
            _ = Self.unlinkRegularOrAbsentAt(dirFd: destFd, name: oldWav)
            _ = fsync(destFd)
        }
        if moveSource, let fileName = unlinkFileName,
           let st = try? Self.fstatatIfPresent(dirFd: srcParentFd, name: fileName),
           (st.st_mode & S_IFMT) == S_IFREG, st.st_dev == srcInfo.dev, st.st_ino == srcInfo.ino {
            _ = fileName.withCString { unlinkat(srcParentFd, $0, 0) }
        }
        return (copiedBytes, newWavName)
    }

    private func onIoQueue<T>(_ body: () throws -> T) rethrows -> T {
        if DispatchQueue.getSpecific(key: self.ioQueueKey) == true { return try body() }
        return try self.ioQueue.sync(execute: body)
    }

    private func fd(for tier: TrackTier) -> Int32 { tier == .cache ? self.cacheFd : self.favoritesFd }
    private func dirUrl(for tier: TrackTier) -> URL { tier == .cache ? self.cacheDir : self.favoritesDir }

    private static func withSize(_ t: CachedTrack, sizeBytes: Int64) -> CachedTrack {
        CachedTrack(id: t.id, title: t.title, prompt: t.prompt, lyrics: t.lyrics, bpm: t.bpm, keyscale: t.keyscale,
                    durationMs: t.durationMs, seed: t.seed, renderMode: t.renderMode, stationId: t.stationId,
                    lyricId: t.lyricId, createdAtMs: t.createdAtMs, lastAccessedAtMs: t.lastAccessedAtMs,
                    sizeBytes: sizeBytes, stats: t.stats)
    }
    private static func withSize(_ t: FavoriteTrack, sizeBytes: Int64) -> FavoriteTrack {
        FavoriteTrack(id: t.id, title: t.title, prompt: t.prompt, lyrics: t.lyrics, bpm: t.bpm, keyscale: t.keyscale,
                      durationMs: t.durationMs, seed: t.seed, renderMode: t.renderMode, stationId: t.stationId,
                      lyricId: t.lyricId, createdAtMs: t.createdAtMs, sizeBytes: sizeBytes, stats: t.stats)
    }
    private static func saturatingAdd(_ a: Int, _ b: Int) -> Int {
        let (sum, overflow) = a.addingReportingOverflow(b)
        return overflow ? (b >= 0 ? Int.max : 0) : max(0, sum)
    }

    private static func encodeJson<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(value)
        guard data.count <= Self.maxJsonBytes else {
            throw TrackStoreError.metadataTooLarge(bytes: data.count, limit: Self.maxJsonBytes)
        }
        return data
    }

    private static func randomHexId() -> String { UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased() }
    private static func makeTempName() -> String { "\(tempPrefix)\(UUID().uuidString)\(tempSuffix)" }
    private static func closeOnce(_ fd: inout Int32) { if fd >= 0 { _ = close(fd); fd = -1 } }
    private static func renameAt(dirFd: Int32, from src: String, to dst: String) -> Int32 { src.withCString { s in dst.withCString { d in renameat(dirFd, s, dirFd, d) } } }
    private static func unlinkIfNotDirectoryAt(dirFd: Int32, name: String) {
        guard let st = try? fstatatIfPresent(dirFd: dirFd, name: name), (st.st_mode & S_IFMT) != S_IFDIR else { return }
        _ = name.withCString { unlinkat(dirFd, $0, 0) }
    }

    private static func isValidVersionedWavFileName(_ name: String, fileStem: String) -> Bool {
        let prefix = "\(fileStem)."
        guard name.hasPrefix(prefix), name.hasSuffix(".wav"),
              !name.contains("/"), !name.contains("\\"), !name.utf8.contains(0) else { return false }
        let mid = name.dropFirst(prefix.count).dropLast(4)
        return !mid.isEmpty && mid.utf8.allSatisfy {
            ($0 >= 0x41 && $0 <= 0x5A) || ($0 >= 0x61 && $0 <= 0x7A)
                || ($0 >= 0x30 && $0 <= 0x39) || $0 == 0x5F || $0 == 0x2D
        }
    }

    // MARK: - Directory-FD POSIX Safety

    private static func finalizeTempFd(_ fd: inout Int32) throws {
        guard fsync(fd) == 0 else { throw TrackStoreError.ioFailure("fsync temp failed (errno \(errno))") }
        let target = fd
        fd = -1
        guard close(target) == 0 else { throw TrackStoreError.ioFailure("close temp failed (errno \(errno))") }
    }

    private static func fstatatIfPresent(dirFd: Int32, name: String) throws -> stat? {
        var st = stat()
        if name.withCString({ fstatat(dirFd, $0, &st, AT_SYMLINK_NOFOLLOW) }) == 0 { return st }
        if errno == ENOENT { return nil }
        throw TrackStoreError.ioFailure("fstatat failed for \(name) (errno \(errno))")
    }

    private static func requireMode(_ st: stat, expected: mode_t, path: String) throws {
        let mode = st.st_mode & S_IFMT
        if mode == S_IFLNK { throw TrackStoreError.symlinkNotAllowed(path) }
        guard mode == expected else { throw TrackStoreError.invalidPath(path) }
    }

    private static func normalizeAppleSystemPrefix(_ rawPath: String) -> String {
        for prefix in ["/var", "/tmp", "/etc"] where rawPath == prefix || rawPath.hasPrefix(prefix + "/") {
            var st = stat()
            if prefix.withCString({ lstat($0, &st) }) == 0, (st.st_mode & S_IFMT) == S_IFLNK,
               let resolved = prefix.withCString({ realpath($0, nil) }) {
                defer { free(resolved) }
                let target = String(cString: resolved)
                if target == "/private" + prefix { return target + String(rawPath.dropFirst(prefix.count)) }
            }
            break
        }
        return rawPath
    }

    private static func pathMatchesFd(_ path: String, fd: Int32, expectedMode: mode_t) -> Bool {
        var lst = stat(), fst = stat()
        guard path.withCString({ lstat($0, &lst) }) == 0, fstat(fd, &fst) == 0 else { return false }
        return (lst.st_mode & S_IFMT) == expectedMode && (fst.st_mode & S_IFMT) == expectedMode
            && lst.st_dev == fst.st_dev && lst.st_ino == fst.st_ino
    }

    private static func validateRawAbsolutePath(_ url: URL, rejectTrailingSlash: Bool) throws -> String {
        guard url.isFileURL else { throw TrackStoreError.invalidPath(url.absoluteString) }
        if rejectTrailingSlash && (url.hasDirectoryPath || url.absoluteString.hasSuffix("/")) {
            throw TrackStoreError.invalidPath(url.absoluteString)
        }
        let absStr = url.absoluteString
        if absStr.hasPrefix("file://") {
            let pathPart = String(absStr.dropFirst(7).split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false)[0])
            let decoded = pathPart.removingPercentEncoding ?? pathPart
            for comp in decoded.split(separator: "/", omittingEmptySubsequences: true) where comp == "." || comp == ".." {
                throw TrackStoreError.invalidPath(absStr)
            }
        }
        let raw = url.path
        guard raw.hasPrefix("/"), !raw.utf8.contains(0) else { throw TrackStoreError.invalidPath(raw) }
        if rejectTrailingSlash && raw.count > 1 && raw.hasSuffix("/") { throw TrackStoreError.invalidPath(raw) }
        let parts = raw.split(separator: "/", omittingEmptySubsequences: true)
        for comp in parts where comp == "." || comp == ".." { throw TrackStoreError.invalidPath(raw) }
        let collapsed = parts.isEmpty ? "/" : "/" + parts.joined(separator: "/")
        return normalizeAppleSystemPrefix(collapsed)
    }

    private static func mapOpenError(_ err: Int32, op: String, path: String) -> TrackStoreError {
        switch err {
        case ELOOP: return .symlinkNotAllowed(path)
        case ENOTDIR: return .invalidPath(path)
        case ENOENT: return .trackNotFound(path)
        default: return .ioFailure("\(op) failed for \(path) (errno \(err))")
        }
    }

    private static func openDirStep(parentFd: Int32, name: String, create: Bool, displayPath: String) throws -> Int32 {
        if let st = try fstatatIfPresent(dirFd: parentFd, name: name) {
            try requireMode(st, expected: S_IFDIR, path: displayPath)
        } else if create {
            guard name.withCString({ mkdirat(parentFd, $0, mode_t(0o755)) }) == 0 || errno == EEXIST else {
                throw TrackStoreError.ioFailure("mkdirat failed for \(displayPath) (errno \(errno))")
            }
        } else {
            throw TrackStoreError.trackNotFound(displayPath)
        }
        let fd = name.withCString { openat(parentFd, $0, O_RDONLY | O_DIRECTORY | O_NOFOLLOW) }
        guard fd >= 0 else { throw mapOpenError(errno, op: "openat dir", path: displayPath) }
        return fd
    }

    private static func resolveCanonicalPath(fd: Int32, fallbackPath: String) -> String {
        #if canImport(Darwin)
        var buf = [CChar](repeating: 0, count: Int(MAXPATHLEN))
        if fcntl(fd, F_GETPATH, &buf) >= 0 {
            let resolved = buf.withUnsafeBufferPointer { $0.baseAddress.map { String(cString: $0) } ?? "" }
            if !resolved.isEmpty { return resolved }
        }
        #endif
        if let resolved = fallbackPath.withCString({ realpath($0, nil) }) {
            defer { free(resolved) }
            let path = String(cString: resolved)
            if !path.isEmpty { return path }
        }
        return fallbackPath
    }

    private static func openDirectDirectoryNoFollow(_ path: String) throws -> Int32 {
        var lst = stat()
        guard path.withCString({ lstat($0, &lst) }) == 0 else { throw mapOpenError(errno, op: "lstat", path: path) }
        try requireMode(lst, expected: S_IFDIR, path: path)
        let fd = path.withCString { open($0, O_RDONLY | O_DIRECTORY | O_NOFOLLOW) }
        guard fd >= 0 else { throw mapOpenError(errno, op: "open dir", path: path) }
        return fd
    }

    private static func openStoreDirectories(_ url: URL) throws -> DirHandles {
        let normalized = try validateRawAbsolutePath(url, rejectTrailingSlash: false)
        var probe = normalized, missing: [String] = []
        while true {
            var st = stat()
            if probe.withCString({ lstat($0, &st) }) == 0 { try requireMode(st, expected: S_IFDIR, path: probe); break }
            guard errno == ENOENT else { throw mapOpenError(errno, op: "lstat", path: probe) }
            guard let slash = probe.lastIndex(of: "/"), slash > probe.startIndex else {
                if probe.count > 1 { missing.append(String(probe.dropFirst())) }
                probe = "/"; break
            }
            missing.append(String(probe[probe.index(after: slash)...]))
            probe = String(probe[..<slash])
        }
        if missing.isEmpty, let slash = normalized.lastIndex(of: "/"), slash > normalized.startIndex {
            let directParent = String(normalized[..<slash])
            var pst = stat()
            if directParent.withCString({ lstat($0, &pst) }) == 0, (pst.st_mode & S_IFMT) == S_IFLNK {
                throw TrackStoreError.symlinkNotAllowed(directParent)
            }
        }
        var rFd = try openDirectDirectoryNoFollow(probe)
        var curPath = probe == "/" ? "" : probe
        for comp in missing.reversed() {
            curPath += "/\(comp)"
            do {
                let nextFd = try openDirStep(parentFd: rFd, name: comp, create: true, displayPath: curPath)
                closeOnce(&rFd); rFd = nextFd
            } catch { closeOnce(&rFd); throw error }
        }
        let canonicalRoot = resolveCanonicalPath(fd: rFd, fallbackPath: normalized)
        var cFd: Int32 = -1, fFd: Int32 = -1
        do {
            cFd = try openDirStep(parentFd: rFd, name: "cache", create: true, displayPath: canonicalRoot + "/cache")
            fFd = try openDirStep(parentFd: rFd, name: "favorites", create: true, displayPath: canonicalRoot + "/favorites")
            return DirHandles(rootUrl: URL(fileURLWithPath: canonicalRoot, isDirectory: true), rootFd: rFd, cacheFd: cFd, favoritesFd: fFd)
        } catch { closeOnce(&fFd); closeOnce(&cFd); closeOnce(&rFd); throw error }
    }

    private static func openValidatedExternalWav(
        _ url: URL, maxBytes: Int64
    ) throws -> (fd: Int32, parentFd: Int32, fileName: String, normalizedPath: String, info: ValidatedSourceInfo) {
        let normalized = try validateRawAbsolutePath(url, rejectTrailingSlash: true)
        guard let slash = normalized.lastIndex(of: "/"), slash < normalized.index(before: normalized.endIndex) else {
            throw TrackStoreError.invalidPath(normalized)
        }
        let parentPath = slash == normalized.startIndex ? "/" : String(normalized[..<slash])
        let fileName = String(normalized[normalized.index(after: slash)...])
        var parentFd = try openDirectDirectoryNoFollow(parentPath), fd: Int32 = -1
        do {
            fd = try openRegularReadOnlyAt(dirFd: parentFd, name: fileName)
            let info = try validateWavDescriptor(fd, path: normalized, maxBytes: maxBytes)
            let canonicalParent = resolveCanonicalPath(fd: parentFd, fallbackPath: parentPath)
            let canonicalPath = canonicalParent == "/" ? "/\(fileName)" : "\(canonicalParent)/\(fileName)"
            return (fd, parentFd, fileName, canonicalPath, info)
        } catch { closeOnce(&fd); closeOnce(&parentFd); throw error }
    }

    private static func validateWavAt(dirFd: Int32, name: String, maxBytes: Int64) throws -> ValidatedSourceInfo {
        var fd = try openRegularReadOnlyAt(dirFd: dirFd, name: name)
        defer { closeOnce(&fd) }
        return try validateWavDescriptor(fd, path: name, maxBytes: maxBytes)
    }

    private static func openRegularReadOnlyAt(dirFd: Int32, name: String) throws -> Int32 {
        guard let lst = try fstatatIfPresent(dirFd: dirFd, name: name) else { throw TrackStoreError.trackNotFound(name) }
        try requireMode(lst, expected: S_IFREG, path: name)
        let fd = name.withCString { openat(dirFd, $0, O_RDONLY | O_NOFOLLOW | O_NONBLOCK) }
        guard fd >= 0 else { throw mapOpenError(errno, op: "openat", path: name) }
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { _ = close(fd); throw TrackStoreError.invalidPath(name) }
        return fd
    }

    private static func validateWavDescriptor(_ fd: Int32, path: String, maxBytes: Int64) throws -> ValidatedSourceInfo {
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { throw TrackStoreError.invalidPath(path) }
        let fileSize = Int64(st.st_size)
        guard fileSize >= minWavBytes else { throw TrackStoreError.invalidWavFormat("WAV smaller than 44 bytes: \(path)") }
        guard fileSize <= maxBytes else { throw TrackStoreError.fileTooLarge(bytes: fileSize, limit: maxBytes) }
        var hdr = [UInt8](repeating: 0, count: 12)
        guard try readExact(fd: fd, into: &hdr, count: 12),
              hdr[0] == 0x52, hdr[1] == 0x49, hdr[2] == 0x46, hdr[3] == 0x46,
              hdr[8] == 0x57, hdr[9] == 0x41, hdr[10] == 0x56, hdr[11] == 0x45 else {
            throw TrackStoreError.invalidWavFormat("missing RIFF/WAVE header: \(path)")
        }
        guard lseek(fd, 0, SEEK_SET) == 0 else { throw TrackStoreError.ioFailure("lseek failed for \(path) (errno \(errno))") }
        return ValidatedSourceInfo(sizeBytes: fileSize, dev: st.st_dev, ino: st.st_ino)
    }

    private static func listDirNames(dirFd: Int32) throws -> [String] {
        var scanFd = openat(dirFd, ".", O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
        guard scanFd >= 0 else { throw TrackStoreError.ioFailure("openat '.' failed (errno \(errno))") }
        guard let dirPtr = fdopendir(scanFd) else {
            let err = errno; closeOnce(&scanFd)
            throw TrackStoreError.ioFailure("fdopendir failed (errno \(err))")
        }
        scanFd = -1
        defer { _ = closedir(dirPtr) }
        var names: [String] = []
        while true {
            errno = 0
            guard let entry = readdir(dirPtr) else {
                if errno != 0 { throw TrackStoreError.ioFailure("readdir failed (errno \(errno))") }
                break
            }
            let name = withUnsafePointer(to: &entry.pointee.d_name) { ptr in
                ptr.withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
            }
            if name != "." && name != ".." { names.append(name) }
        }
        return names
    }

    private static func readExact(fd: Int32, into bytes: inout [UInt8], count: Int) throws -> Bool {
        var got = 0
        return try bytes.withUnsafeMutableBytes { buf -> Bool in
            guard let base = buf.baseAddress else { return count == 0 }
            while got < count {
                let n = read(fd, base.advanced(by: got), count - got)
                if n > 0 { got += n }
                else if n == 0 { break }
                else if errno != EINTR { throw TrackStoreError.ioFailure("read failed (errno \(errno))") }
            }
            return got == count
        }
    }

    private static func writeAll(fd: Int32, ptr: UnsafeRawPointer?, count: Int) throws {
        guard let ptr else { return }
        var written = 0
        while written < count {
            let n = write(fd, ptr.advanced(by: written), count - written)
            if n > 0 { written += n }
            else if n == 0 { throw TrackStoreError.ioFailure("short write") }
            else if errno != EINTR { throw TrackStoreError.ioFailure("write failed (errno \(errno))") }
        }
    }

    private static func openTempExclusiveAt(dirFd: Int32, name: String) throws -> Int32 {
        let fd = name.withCString { openat(dirFd, $0, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, mode_t(0o600)) }
        guard fd >= 0 else { throw TrackStoreError.ioFailure("openat temp failed for \(name) (errno \(errno))") }
        return fd
    }

    private static func copyDescriptorToTempAt(srcFd: Int32, expectedBytes: Int64, dirFd: Int32, tempName: String) throws -> Int64 {
        var dstFd = try openTempExclusiveAt(dirFd: dirFd, name: tempName)
        defer { closeOnce(&dstFd) }
        var buffer = [UInt8](repeating: 0, count: copyChunkBytes)
        var total: Int64 = 0
        while true {
            let nRead = buffer.withUnsafeMutableBytes { buf -> Int in
                guard let base = buf.baseAddress else { return -1 }
                while true {
                    let r = read(srcFd, base, buf.count)
                    if r < 0 && errno == EINTR { continue }
                    return r
                }
            }
            if nRead == 0 { break }
            if nRead < 0 { throw TrackStoreError.ioFailure("read failed (errno \(errno))") }
            try buffer.withUnsafeBytes { raw in try writeAll(fd: dstFd, ptr: raw.baseAddress, count: nRead) }
            total += Int64(nRead)
            if total > expectedBytes { throw TrackStoreError.ioFailure("source WAV grew during copy") }
        }
        guard total == expectedBytes else { throw TrackStoreError.ioFailure("short copy: got \(total), expected \(expectedBytes)") }
        try finalizeTempFd(&dstFd)
        return total
    }

    private static func writeFileAtomicAt(dirFd: Int32, fileName: String, data: Data) throws {
        let tmpName = makeTempName()
        var committed = false
        defer { if !committed { _ = tmpName.withCString { unlinkat(dirFd, $0, 0) } } }
        var fd = try openTempExclusiveAt(dirFd: dirFd, name: tmpName)
        defer { closeOnce(&fd) }
        try data.withUnsafeBytes { raw in try writeAll(fd: fd, ptr: raw.baseAddress, count: raw.count) }
        try finalizeTempFd(&fd)
        if let st = try fstatatIfPresent(dirFd: dirFd, name: fileName) {
            try requireMode(st, expected: S_IFREG, path: fileName)
        }
        guard renameAt(dirFd: dirFd, from: tmpName, to: fileName) == 0 else {
            throw TrackStoreError.ioFailure("renameat failed for \(fileName) (errno \(errno))")
        }
        committed = true
        _ = fsync(dirFd)
    }

    private static func readRegularFileAt(dirFd: Int32, name: String, maxBytes: Int) throws -> Data {
        var fd = try openRegularReadOnlyAt(dirFd: dirFd, name: name)
        defer { closeOnce(&fd) }
        var st = stat()
        guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { throw TrackStoreError.invalidPath(name) }
        let fileSize = Int64(st.st_size)
        guard fileSize >= 0, fileSize <= Int64(maxBytes) else {
            throw TrackStoreError.fileTooLarge(bytes: fileSize, limit: Int64(maxBytes))
        }
        let expected = Int(fileSize)
        var bytes = [UInt8](repeating: 0, count: expected)
        guard try readExact(fd: fd, into: &bytes, count: expected) else {
            throw TrackStoreError.ioFailure("incomplete read for \(name)")
        }
        return Data(bytes)
    }

    private static func unlinkRegularOrAbsentAt(dirFd: Int32, name: String) -> Bool {
        let st: stat?
        do { st = try fstatatIfPresent(dirFd: dirFd, name: name) } catch { return false }
        guard let st else { return true }
        guard (st.st_mode & S_IFMT) == S_IFREG else { return false }
        return name.withCString { unlinkat(dirFd, $0, 0) } == 0 || errno == ENOENT
    }

    private static func unlinkRegularOrAbsentThrowingAt(dirFd: Int32, name: String) throws {
        guard let st = try fstatatIfPresent(dirFd: dirFd, name: name) else { return }
        try requireMode(st, expected: S_IFREG, path: name)
        guard name.withCString({ unlinkat(dirFd, $0, 0) }) == 0 || errno == ENOENT else {
            throw TrackStoreError.ioFailure("unlinkat failed for \(name) (errno \(errno))")
        }
    }
}
