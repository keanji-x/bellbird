import Compression
import CryptoKit
import Dispatch
import Foundation
#if canImport(CoreML)
import CoreML
#endif

public enum ModelStoreError: Error, Equatable, Sendable {
    case invalidArgument(String), invalidPath(String), invalidArchive(String)
    case signatureInvalid(String), manifestInvalid(String), digestMismatch(String)
    case forbiddenContent(String), packNotFound(String), ioFailure(String)
    case cancelled, warmupUnavailable
}

public struct InstalledModelPack: Codable, Equatable, Identifiable, Sendable {
    public let id, modelId, packVersion, modelFile, modelFp, directoryName: String
    public let totalBytes, installedAtMs: Int64
    public var warmedUp: Bool
    public init(id: String, modelId: String, packVersion: String, modelFile: String, modelFp: String, directoryName: String, totalBytes: Int64, installedAtMs: Int64, warmedUp: Bool = false) {
        (self.id, self.modelId, self.packVersion, self.modelFile, self.modelFp, self.directoryName, self.totalBytes, self.installedAtMs, self.warmedUp) = (id, modelId, packVersion, modelFile, modelFp, directoryName, totalBytes, installedAtMs, warmedUp)
    }
}
public struct InstalledModelPaths: Equatable, Sendable {
    public let modelQttsUrl, accelBundleDirUrl, packDirUrl: URL
    public init(modelQttsUrl: URL, accelBundleDirUrl: URL, packDirUrl: URL) { (self.modelQttsUrl, self.accelBundleDirUrl, self.packDirUrl) = (modelQttsUrl, accelBundleDirUrl, packDirUrl) }
}
public protocol ModelWarmupPortProtocol: AnyObject, Sendable { func compileAndWarmupModel(at mlmodelcUrl: URL) throws }

#if canImport(CoreML)
/// Default CoreML warmup port locked to ANE (A6: `.cpuAndNeuralEngine`, zero GPU).
public final class CoreMLSequentialWarmupPort: ModelWarmupPortProtocol, @unchecked Sendable {
    public init() {}
    public func compileAndWarmupModel(at mlmodelcUrl: URL) throws {
        try autoreleasepool {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndNeuralEngine
            _ = try MLModel(contentsOf: mlmodelcUrl, configuration: cfg)
        }
    }
}
#endif

/// Minimal Apple model pack store: local directory link, signed `.bbpack` import
/// (ZIP32/ZIP64 + CryptoKit Ed25519 + SHA-256), and serial ANE warmup (A4/A5/A6/A7).
public final class AppleModelStore: @unchecked Sendable {
    public static let maxZipEntries = 4_096, maxManifestBytes = 256 * 1024, maxSignatureBytes = 256
    public static let maxCentralDirectoryBytes: UInt64 = 16 * 1024 * 1024, maxEntryBytes: UInt64 = 6 * 1024 * 1024 * 1024, maxTotalBytes: UInt64 = 12 * 1024 * 1024 * 1024
    private static let accelManifestRel = "accel/coreml/accel_bundle_manifest.json", catalogFile = "installed_packs.json", tempPrefix = ".bellbird_install_", tempSuffix = ".tmp"
    private static let forbiddenExts: Set<String> = ["dylib", "so", "framework", "sh", "py", "exe", "o", "a", "dll", "bundle", "app", "kext", "command", "bash", "zsh", "pl", "rb", "js", "wasm"]
    private static let forbiddenMagic: Set<[UInt8]> = [
        [0xfe, 0xed, 0xfa, 0xce], [0xce, 0xfa, 0xed, 0xfe], [0xfe, 0xed, 0xfa, 0xcf], [0xcf, 0xfa, 0xed, 0xfe], [0xca, 0xfe, 0xba, 0xbe],
        [0xbe, 0xba, 0xfe, 0xca], [0xca, 0xfe, 0xba, 0xbf], [0xbf, 0xba, 0xfe, 0xca], [0x7f, 0x45, 0x4c, 0x46],
    ]
    private struct LocalLink: Codable { let rootPath, accelSubdir: String }
    private struct Catalog: Codable {
        var activePackId: String?
        var packs: [InstalledModelPack]
        var localLinks: [String: LocalLink]
    }
    private struct PackManifest: Decodable {
        let packSchemaVersion: Int
        let packId, modelId, packVersion, targetArch, accelBackend, modelFile, modelFp: String
        let files: [String: String]
    }
    private struct ZipEntry {
        let name: String
        let method: UInt16
        let compSize, uncompSize, localHeaderOffset: UInt64
    }
    public let modelsRoot: URL
    private let warmupPort: (any ModelWarmupPortProtocol)?
    private let ioQueue: DispatchQueue, ioQueueKey = DispatchSpecificKey<Bool>()
    private let warmupQueue: DispatchQueue, warmupQueueKey = DispatchSpecificKey<Bool>()
    private var catalog = Catalog(activePackId: nil, packs: [], localLinks: [:])

    public init(modelsRoot: URL, warmupPort: (any ModelWarmupPortProtocol)? = nil) throws {
        let queue = DispatchQueue(label: "io.bellbird.apple.modelstore.io", qos: .utility)
        queue.setSpecific(key: ioQueueKey, value: true)
        self.ioQueue = queue
        let wQueue = DispatchQueue(label: "io.bellbird.apple.modelstore.warmup", qos: .utility)
        wQueue.setSpecific(key: warmupQueueKey, value: true)
        self.warmupQueue = wQueue
        #if canImport(CoreML)
        self.warmupPort = warmupPort ?? CoreMLSequentialWarmupPort()
        #else
        self.warmupPort = warmupPort
        #endif
        self.modelsRoot = try queue.sync {
            try FileManager.default.createDirectory(at: modelsRoot, withIntermediateDirectories: true)
            return URL(fileURLWithPath: modelsRoot.path, isDirectory: true).resolvingSymlinksInPath()
        }
        try onIoQueue {
            let items = (try? FileManager.default.contentsOfDirectory(at: self.modelsRoot, includingPropertiesForKeys: nil)) ?? []
            for item in items where item.lastPathComponent.hasPrefix(Self.tempPrefix) && item.lastPathComponent.hasSuffix(Self.tempSuffix) { try? FileManager.default.removeItem(at: item) }
            let url = self.modelsRoot.appendingPathComponent(Self.catalogFile)
            if FileManager.default.fileExists(atPath: url.path) { catalog = try JSONDecoder().decode(Catalog.self, from: try Data(contentsOf: url)) }
        }
    }
    public func installedPacks() -> [InstalledModelPack] { onIoQueue { catalog.packs } }
    public func activePack() -> InstalledModelPack? { onIoQueue { catalog.activePackId.flatMap { id in catalog.packs.first { $0.id == id } } } }
    public func modelPaths(packId: String? = nil) -> InstalledModelPaths? { onIoQueue { (packId ?? catalog.activePackId).flatMap { try? resolvePathsLocked(packId: $0) } } }
    public func setActivePack(packId: String) throws {
        try onIoQueue {
            guard catalog.packs.contains(where: { $0.id == packId }) else { throw ModelStoreError.packNotFound(packId) }
            try mutateCatalogLocked { catalog.activePackId = packId }
        }
    }
    public func deletePack(packId: String) throws {
        try onIoQueue {
            guard let idx = catalog.packs.firstIndex(where: { $0.id == packId }) else { throw ModelStoreError.packNotFound(packId) }
            let (removed, wasLinked) = try mutateCatalogLocked { () -> (InstalledModelPack, Bool) in
                let removed = catalog.packs.remove(at: idx), wasLinked = catalog.localLinks.removeValue(forKey: packId) != nil
                if catalog.activePackId == packId { catalog.activePackId = catalog.packs.first?.id }
                return (removed, wasLinked)
            }
            if !wasLinked, !removed.directoryName.isEmpty {
                let dir = modelsRoot.appendingPathComponent(removed.directoryName, isDirectory: true)
                if FileManager.default.fileExists(atPath: dir.path) { try FileManager.default.removeItem(at: dir) }
            }
        }
    }

    @discardableResult
    public func registerLocalDirectory(at dirUrl: URL, packId: String? = nil) throws -> InstalledModelPack {
        let resolved = URL(fileURLWithPath: dirUrl.path, isDirectory: true).resolvingSymlinksInPath(), fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: resolved.path, isDirectory: &isDir), isDir.boolValue else { throw ModelStoreError.invalidPath("Not a directory") }
        let id: String
        if let raw = packId {
            guard Self.isSafePackId(raw) else { throw ModelStoreError.invalidArgument("Invalid packId: \(raw)") }
            id = raw
        } else { id = Self.derivePackId(from: resolved.lastPathComponent) }
        let qttsFiles = try fm.contentsOfDirectory(at: resolved, includingPropertiesForKeys: [.isRegularFileKey])
            .filter { $0.pathExtension.lowercased() == "qtts" && (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true }
            .map(\.lastPathComponent)
            .sorted()
        guard let modelFile = qttsFiles.first(where: { $0.lowercased() != "cpu_stages.qtts" }) ?? qttsFiles.first else {
            throw ModelStoreError.manifestInvalid("No .qtts file found")
        }
        let accelSubdir = fm.fileExists(atPath: resolved.appendingPathComponent(Self.accelManifestRel).path) ? "accel/coreml"
            : fm.fileExists(atPath: resolved.appendingPathComponent("accel_bundle_manifest.json").path) ? "" : nil
        guard let accelSubdir else { throw ModelStoreError.manifestInvalid("Missing accel_bundle_manifest.json") }
        let pack = InstalledModelPack(id: id, modelId: id, packVersion: "local", modelFile: modelFile, modelFp: "", directoryName: "", totalBytes: Self.directorySizeBytes(at: resolved), installedAtMs: Self.nowMs())
        return try onIoQueue {
            let oldDir = try mutateCatalogLocked {
                upsertPackLocked(pack, localLink: LocalLink(rootPath: resolved.path, accelSubdir: accelSubdir))
            }
            if let oldDir { try? fm.removeItem(at: modelsRoot.appendingPathComponent(oldDir, isDirectory: true)) }
            return pack
        }
    }

    @discardableResult
    public func importBbpack(at url: URL, trustedPublicKeyHex: String, cancelToken: BellbirdCancelToken? = nil, onProgress: (@Sendable (Double, String) -> Void)? = nil) throws -> InstalledModelPack {
        guard Self.isLowerHex(trustedPublicKeyHex, count: 64), let pubData = Self.dataFromHex(trustedPublicKeyHex), let pubKey = try? Curve25519.Signing.PublicKey(rawRepresentation: pubData) else { throw ModelStoreError.signatureInvalid("Invalid Ed25519 public key") }
        if cancelToken?.isCancelled == true { throw ModelStoreError.cancelled }
        let fh = try FileHandle(forReadingFrom: url)
        defer { try? fh.close() }
        let fileSize = try fh.seekToEnd(), entries = try Self.parseCentralDirectory(handle: fh, fileSize: fileSize)
        guard let mEntry = entries["pack_manifest.json"], mEntry.uncompSize > 0, mEntry.uncompSize <= UInt64(Self.maxManifestBytes) else { throw ModelStoreError.manifestInvalid("Missing or oversized manifest") }
        guard let sEntry = entries["pack_manifest.sig"], sEntry.uncompSize > 0, sEntry.uncompSize <= UInt64(Self.maxSignatureBytes) else { throw ModelStoreError.signatureInvalid("Missing or oversized signature") }
        var manifestBytes = Data(capacity: Int(mEntry.uncompSize)), sigBytes = Data(capacity: Int(sEntry.uncompSize))
        _ = try Self.streamEntry(handle: fh, fileSize: fileSize, entry: mEntry, cancelToken: cancelToken) { manifestBytes.append($0) }
        _ = try Self.streamEntry(handle: fh, fileSize: fileSize, entry: sEntry, cancelToken: cancelToken) { sigBytes.append($0) }
        guard let sigText = String(data: sigBytes, encoding: .ascii)?.trimmingCharacters(in: .whitespacesAndNewlines), Self.isLowerHex(sigText, count: 128), let rawSig = Self.dataFromHex(sigText), pubKey.isValidSignature(rawSig, for: manifestBytes) else { throw ModelStoreError.signatureInvalid("Ed25519 verification failed") }
        let manifest = try Self.decodeAndValidateManifest(manifestBytes)
        let content = entries.filter { $0.key != "pack_manifest.json" && $0.key != "pack_manifest.sig" }
        guard Set(content.keys) == Set(manifest.files.keys) else { throw ModelStoreError.manifestInvalid("Archive entries do not match manifest 1:1") }
        let fm = FileManager.default, tmpDir = modelsRoot.appendingPathComponent("\(Self.tempPrefix)\(UUID().uuidString.lowercased())\(Self.tempSuffix)", isDirectory: true)
        var committed = false
        defer { if !committed { try? fm.removeItem(at: tmpDir) } }
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        let names = content.keys.sorted()
        var totalWritten: Int64 = 0
        for (i, name) in names.enumerated() {
            if cancelToken?.isCancelled == true { throw ModelStoreError.cancelled }
            guard let entry = content[name], let expected = manifest.files[name] else { throw ModelStoreError.manifestInvalid("Missing entry \(name)") }
            let dst = tmpDir.appendingPathComponent(name, isDirectory: false)
            try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
            guard try Self.extractEntryToFile(handle: fh, fileSize: fileSize, entry: entry, destination: dst, cancelToken: cancelToken) == expected else { throw ModelStoreError.digestMismatch("SHA-256 mismatch for \(name)") }
            totalWritten += Int64(entry.uncompSize)
            onProgress?(Double(i + 1) / Double(max(1, names.count)), name)
        }
        guard fm.fileExists(atPath: tmpDir.appendingPathComponent(manifest.modelFile).path),
              fm.fileExists(atPath: tmpDir.appendingPathComponent(Self.accelManifestRel).path) else { throw ModelStoreError.manifestInvalid("Missing model or accel manifest") }
        if cancelToken?.isCancelled == true { throw ModelStoreError.cancelled }
        let dirName = "\(manifest.packId).\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(8).lowercased())"
        let pack = InstalledModelPack(id: manifest.packId, modelId: manifest.modelId, packVersion: manifest.packVersion, modelFile: manifest.modelFile, modelFp: manifest.modelFp, directoryName: dirName, totalBytes: totalWritten, installedAtMs: Self.nowMs())
        return try onIoQueue {
            let finalUrl = modelsRoot.appendingPathComponent(dirName, isDirectory: true)
            try fm.moveItem(at: tmpDir, to: finalUrl)
            committed = true
            let oldDir: String?
            do {
                oldDir = try mutateCatalogLocked { upsertPackLocked(pack, localLink: nil) }
            } catch {
                try? fm.removeItem(at: finalUrl)
                throw error
            }
            if let oldDir, oldDir != dirName { try? fm.removeItem(at: modelsRoot.appendingPathComponent(oldDir, isDirectory: true)) }
            return pack
        }
    }

    public func warmupPack(packId: String, cancelToken: BellbirdCancelToken? = nil, onProgress: (@Sendable (Int, Int, String) -> Void)? = nil) throws {
        guard DispatchQueue.getSpecific(key: warmupQueueKey) != true else {
            throw ModelStoreError.invalidArgument("Reentrant warmupPack is not allowed")
        }
        try warmupQueue.sync {
            let paths = try onIoQueue { try resolvePathsLocked(packId: packId) }
            guard let port = warmupPort else { throw ModelStoreError.warmupUnavailable }
            let graphs = Self.discoverMlmodelcUrls(in: paths.accelBundleDirUrl)
            guard !graphs.isEmpty else { throw ModelStoreError.manifestInvalid("No .mlmodelc directories found") }
            for (i, url) in graphs.enumerated() {
                if cancelToken?.isCancelled == true { throw ModelStoreError.cancelled }
                #if canImport(ObjectiveC)
                try autoreleasepool { try port.compileAndWarmupModel(at: url) }
                #else
                try port.compileAndWarmupModel(at: url)
                #endif
                if cancelToken?.isCancelled == true { throw ModelStoreError.cancelled }
                onProgress?(i + 1, graphs.count, url.deletingPathExtension().lastPathComponent)
            }
            if cancelToken?.isCancelled == true { throw ModelStoreError.cancelled }
            try onIoQueue {
                guard let idx = catalog.packs.firstIndex(where: { $0.id == packId }),
                      (try? resolvePathsLocked(packId: packId))?.packDirUrl.path == paths.packDirUrl.path else {
                    throw ModelStoreError.cancelled
                }
                try mutateCatalogLocked { catalog.packs[idx].warmedUp = true }
            }
        }
    }

    private func onIoQueue<T>(_ body: () throws -> T) rethrows -> T { DispatchQueue.getSpecific(key: ioQueueKey) == true ? try body() : try ioQueue.sync(execute: body) }
    private func mutateCatalogLocked<T>(_ body: () throws -> T) throws -> T {
        let prev = catalog
        do {
            let value = try body()
            try saveCatalogLocked()
            return value
        } catch {
            catalog = prev
            throw error
        }
    }
    private func saveCatalogLocked() throws { try JSONEncoder().encode(catalog).write(to: modelsRoot.appendingPathComponent(Self.catalogFile), options: .atomic) }
    private func resolvePathsLocked(packId: String) throws -> InstalledModelPaths {
        guard let pack = catalog.packs.first(where: { $0.id == packId }) else { throw ModelStoreError.packNotFound(packId) }
        if let link = catalog.localLinks[packId] {
            let root = URL(fileURLWithPath: link.rootPath, isDirectory: true)
            let accel = link.accelSubdir.isEmpty ? root : root.appendingPathComponent(link.accelSubdir, isDirectory: true)
            return InstalledModelPaths(modelQttsUrl: root.appendingPathComponent(pack.modelFile), accelBundleDirUrl: accel, packDirUrl: root)
        }
        let dir = modelsRoot.appendingPathComponent(pack.directoryName, isDirectory: true)
        return InstalledModelPaths(modelQttsUrl: dir.appendingPathComponent(pack.modelFile), accelBundleDirUrl: dir.appendingPathComponent("accel/coreml", isDirectory: true), packDirUrl: dir)
    }
    private func upsertPackLocked(_ pack: InstalledModelPack, localLink: LocalLink?) -> String? {
        var oldDir: String?
        if let idx = catalog.packs.firstIndex(where: { $0.id == pack.id }) {
            if !catalog.packs[idx].directoryName.isEmpty { oldDir = catalog.packs[idx].directoryName }
            catalog.packs[idx] = pack
        } else { catalog.packs.append(pack) }
        catalog.localLinks[pack.id] = localLink
        if catalog.activePackId == nil { catalog.activePackId = pack.id }
        return oldDir
    }
    private static func decodeAndValidateManifest(_ data: Data) throws -> PackManifest {
        guard let m = try? JSONDecoder().decode(PackManifest.self, from: data), m.packSchemaVersion == 1, m.accelBackend == "coreml", m.targetArch.lowercased() == "ane", isSafePackId(m.packId), isSafeBasename(m.modelFile), m.modelFile.lowercased().hasSuffix(".qtts"), isLowerHex(m.modelFp, count: 32), !m.files.isEmpty, m.files[m.modelFile] != nil, m.files[accelManifestRel] != nil else { throw ModelStoreError.manifestInvalid("Invalid coreml/ane v1 manifest") }
        for (rel, sha) in m.files {
            try validateArchivePath(rel)
            guard rel == m.modelFile || rel.hasPrefix("accel/coreml/") else { throw ModelStoreError.forbiddenContent("Disallowed path: \(rel)") }
            guard isLowerHex(sha, count: 64) else { throw ModelStoreError.manifestInvalid("Invalid SHA-256 for \(rel)") }
        }
        return m
    }
    private static func parseCentralDirectory(handle: FileHandle, fileSize: UInt64) throws -> [String: ZipEntry] {
        guard fileSize >= 22 else { throw ModelStoreError.invalidArchive("Archive too small") }
        let tailLen = min(fileSize, UInt64(22 + 65_535)), tailStart = fileSize - tailLen
        let tail = try readBytes(handle: handle, offset: tailStart, count: Int(tailLen))
        guard let eocdRel = stride(from: tail.count - 22, through: 0, by: -1).first(where: { u32(tail, $0) == 0x0605_4b50 && $0 + 22 + Int(u16(tail, $0 + 20)) == tail.count }) else { throw ModelStoreError.invalidArchive("EOCD not found") }
        let eocdAbs = tailStart + UInt64(eocdRel)
        var (diskNo, cdDisk) = (UInt32(u16(tail, eocdRel + 4)), UInt32(u16(tail, eocdRel + 6)))
        var (totalEntries, cdSize, cdOffset) = (UInt64(u16(tail, eocdRel + 10)), UInt64(u32(tail, eocdRel + 12)), UInt64(u32(tail, eocdRel + 16)))
        if eocdAbs >= 20, let loc = try? readBytes(handle: handle, offset: eocdAbs - 20, count: 20), u32(loc, 0) == 0x0706_4b50 {
            let z64Off = u64(loc, 8)
            guard z64Off <= eocdAbs - 20, (eocdAbs - 20) - z64Off >= 56 else { throw ModelStoreError.invalidArchive("Invalid ZIP64 offset") }
            let z64 = try readBytes(handle: handle, offset: z64Off, count: 56)
            guard u32(z64, 0) == 0x0606_4b50 else { throw ModelStoreError.invalidArchive("Bad ZIP64 EOCD") }
            (diskNo, cdDisk, totalEntries, cdSize, cdOffset) = (u32(z64, 16), u32(z64, 20), u64(z64, 32), u64(z64, 40), u64(z64, 48))
        } else if totalEntries == 0xFFFF || cdSize == 0xFFFF_FFFF || cdOffset == 0xFFFF_FFFF { throw ModelStoreError.invalidArchive("Missing ZIP64 locator") }
        guard diskNo == 0, cdDisk == 0, totalEntries > 0, totalEntries <= UInt64(maxZipEntries), cdSize <= maxCentralDirectoryBytes, cdOffset <= eocdAbs, cdSize <= eocdAbs - cdOffset else { throw ModelStoreError.invalidArchive("CD bounds exceeded") }
        let cd = try readBytes(handle: handle, offset: cdOffset, count: Int(cdSize))
        var pos = 0, totalUncomp: UInt64 = 0, seenLower = Set<String>(), result: [String: ZipEntry] = [:]
        for _ in 0..<totalEntries {
            guard pos + 46 <= cd.count, u32(cd, pos) == 0x0201_4b50 else { throw ModelStoreError.invalidArchive("Corrupt CD entry") }
            let (flags, method) = (u16(cd, pos + 8), u16(cd, pos + 10))
            var (comp, uncomp, localOff) = (UInt64(u32(cd, pos + 20)), UInt64(u32(cd, pos + 24)), UInt64(u32(cd, pos + 42)))
            let (nameLen, extraLen, commentLen) = (Int(u16(cd, pos + 28)), Int(u16(cd, pos + 30)), Int(u16(cd, pos + 32)))
            let mode = (u32(cd, pos + 38) >> 16) & 0xFFFF, ftype = mode & 0o170000
            guard (flags & 0x0001) == 0, method == 0 || method == 8 else { throw ModelStoreError.invalidArchive("Encrypted or unsupported ZIP entry") }
            guard ftype != 0o120000, ftype == 0 || ftype == 0o100000, (mode & 0o111) == 0 else { throw ModelStoreError.forbiddenContent("Disallowed ZIP file mode") }
            let nameStart = pos + 46, extraStart = nameStart + nameLen, nextPos = extraStart + extraLen + commentLen
            guard nextPos <= cd.count, let name = String(data: Data(cd[nameStart..<extraStart]), encoding: .utf8) else { throw ModelStoreError.invalidArchive("Invalid CD entry name") }
            try validateArchivePath(name)
            guard seenLower.insert(name.lowercased()).inserted else { throw ModelStoreError.invalidArchive("Duplicate entry: \(name)") }
            var ep = extraStart
            while ep + 4 <= extraStart + extraLen {
                let (hid, fend) = (u16(cd, ep), ep + 4 + Int(u16(cd, ep + 2)))
                guard fend <= extraStart + extraLen else { throw ModelStoreError.invalidArchive("Truncated ZIP extra") }
                if hid == 0x0001 {
                    var fp = ep + 4
                    func nextU64() throws -> UInt64 {
                        guard fp + 8 <= fend else { throw ModelStoreError.invalidArchive("Truncated ZIP64 extra") }
                        defer { fp += 8 }
                        return u64(cd, fp)
                    }
                    if uncomp == 0xFFFF_FFFF { uncomp = try nextU64() }
                    if comp == 0xFFFF_FFFF { comp = try nextU64() }
                    if localOff == 0xFFFF_FFFF { localOff = try nextU64() }
                }
                ep = fend
            }
            guard comp <= maxEntryBytes, uncomp <= maxEntryBytes, uncomp <= maxTotalBytes - totalUncomp else { throw ModelStoreError.invalidArchive("ZIP size limit exceeded") }
            totalUncomp += uncomp
            result[name] = ZipEntry(name: name, method: method, compSize: comp, uncompSize: uncomp, localHeaderOffset: localOff)
            pos = nextPos
        }
        guard pos == cd.count else { throw ModelStoreError.invalidArchive("Trailing CD bytes") }
        return result
    }

    private static func extractEntryToFile(handle: FileHandle, fileSize: UInt64, entry: ZipEntry, destination: URL, cancelToken: BellbirdCancelToken?) throws -> String {
        guard FileManager.default.createFile(atPath: destination.path, contents: nil) else { throw ModelStoreError.ioFailure("Failed to create \(entry.name)") }
        let outHandle = try FileHandle(forWritingTo: destination)
        defer { try? outHandle.close() }
        var hasher = SHA256(), head: [UInt8] = []
        let written = try streamEntry(handle: handle, fileSize: fileSize, entry: entry, cancelToken: cancelToken) { chunk in
            if head.count < 4 { head.append(contentsOf: chunk.prefix(4 - head.count)) }
            if (head.count >= 2 && head[0] == 0x23 && head[1] == 0x21) || (head.count == 4 && forbiddenMagic.contains(head)) {
                throw ModelStoreError.forbiddenContent("Executable magic rejected in \(entry.name)")
            }
            hasher.update(data: chunk)
            try outHandle.write(contentsOf: chunk)
        }
        guard written == entry.uncompSize else { throw ModelStoreError.invalidArchive("Size mismatch for \(entry.name)") }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func streamEntry(handle: FileHandle, fileSize: UInt64, entry: ZipEntry, cancelToken: BellbirdCancelToken?, consume: (Data) throws -> Void) throws -> UInt64 {
        guard entry.localHeaderOffset <= fileSize, fileSize - entry.localHeaderOffset >= 30 else { throw ModelStoreError.invalidArchive("Bad local header offset") }
        let lh = try readBytes(handle: handle, offset: entry.localHeaderOffset, count: 30)
        let (nameLen, extraLen) = (Int(u16(lh, 26)), Int(u16(lh, 28))), headerBytes = 30 + UInt64(nameLen) + UInt64(extraLen)
        guard u32(lh, 0) == 0x0403_4b50, (u16(lh, 6) & 0x0001) == 0, u16(lh, 8) == entry.method,
              headerBytes <= fileSize - entry.localHeaderOffset,
              String(data: Data(try readBytes(handle: handle, offset: entry.localHeaderOffset + 30, count: nameLen)), encoding: .utf8) == entry.name,
              entry.compSize <= fileSize - (entry.localHeaderOffset + headerBytes) else { throw ModelStoreError.invalidArchive("Local header mismatch") }
        try handle.seek(toOffset: entry.localHeaderOffset + headerBytes)
        var written: UInt64 = 0, remaining = entry.compSize
        let chunkSize = 64 * 1024
        if entry.method == 0 {
            guard entry.compSize == entry.uncompSize else { throw ModelStoreError.invalidArchive("Stored size mismatch") }
            while remaining > 0 {
                if cancelToken?.isCancelled == true { throw ModelStoreError.cancelled }
                guard let chunk = try handle.read(upToCount: Int(min(remaining, UInt64(chunkSize)))), !chunk.isEmpty else { throw ModelStoreError.invalidArchive("Truncated stored entry") }
                (remaining, written) = (remaining - UInt64(chunk.count), written + UInt64(chunk.count))
                guard written <= entry.uncompSize else { throw ModelStoreError.invalidArchive("ZIP bomb detected") }
                try consume(chunk)
            }
            return written
        }
        guard entry.compSize > 0 else {
            guard entry.uncompSize == 0 else { throw ModelStoreError.invalidArchive("Empty deflate stream") }
            return 0
        }
        let streamPtr = UnsafeMutablePointer<compression_stream>.allocate(capacity: 1)
        let dummy = UnsafeMutablePointer<UInt8>.allocate(capacity: 1)
        dummy.initialize(to: 0)
        defer { dummy.deallocate() }
        defer { streamPtr.deallocate() }
        streamPtr.pointee = compression_stream(dst_ptr: dummy, dst_size: 0, src_ptr: dummy, src_size: 0, state: nil)
        guard compression_stream_init(streamPtr, COMPRESSION_STREAM_DECODE, COMPRESSION_ZLIB) == COMPRESSION_STATUS_OK else { throw ModelStoreError.invalidArchive("Zlib init failed") }
        defer { compression_stream_destroy(streamPtr) }
        var outBuf = [UInt8](repeating: 0, count: chunkSize), srcData = Data(), srcOff = 0
        while true {
            if cancelToken?.isCancelled == true { throw ModelStoreError.cancelled }
            if srcOff == srcData.count && remaining > 0 {
                guard let next = try handle.read(upToCount: Int(min(remaining, UInt64(chunkSize)))), !next.isEmpty else { throw ModelStoreError.invalidArchive("Truncated deflate entry") }
                (srcData, srcOff, remaining) = (next, 0, remaining - UInt64(next.count))
            }
            let flags = remaining == 0 ? Int32(COMPRESSION_STREAM_FINALIZE.rawValue) : Int32(0), avail = srcData.count - srcOff
            var (consumed, produced) = (0, 0)
            let status = srcData.withUnsafeBytes { sRaw in
                outBuf.withUnsafeMutableBytes { dRaw in
                    streamPtr.pointee.src_ptr = avail > 0 ? sRaw.baseAddress!.assumingMemoryBound(to: UInt8.self).advanced(by: srcOff) : UnsafePointer(dummy)
                    streamPtr.pointee.src_size = avail
                    streamPtr.pointee.dst_ptr = dRaw.baseAddress!.assumingMemoryBound(to: UInt8.self)
                    streamPtr.pointee.dst_size = dRaw.count
                    let st = compression_stream_process(streamPtr, flags)
                    (consumed, produced) = (avail - streamPtr.pointee.src_size, dRaw.count - streamPtr.pointee.dst_size)
                    return st
                }
            }
            srcOff += consumed
            if produced > 0 {
                written += UInt64(produced)
                guard written <= entry.uncompSize else { throw ModelStoreError.invalidArchive("ZIP bomb detected") }
                try consume(Data(outBuf[0..<produced]))
            }
            if status == COMPRESSION_STATUS_END { break }
            guard status == COMPRESSION_STATUS_OK, consumed > 0 || produced > 0 else { throw ModelStoreError.invalidArchive("Deflate error") }
        }
        guard written == entry.uncompSize else { throw ModelStoreError.invalidArchive("Deflate size mismatch") }
        return written
    }
    private static func validateArchivePath(_ path: String) throws {
        guard !path.isEmpty, path.utf8.count <= 256, !path.hasPrefix("/"), !path.hasSuffix("/"), !path.contains("\\"), !path.contains("\0"), !path.contains("\n"), !path.contains("\r"), !path.contains("//") else { throw ModelStoreError.invalidPath("Unsafe archive path") }
        let parts = path.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        for part in parts where part == "." || part == ".." || !isSafeBasename(part) { throw ModelStoreError.invalidPath("Unsafe segment") }
        if let ext = (parts.last as NSString?)?.pathExtension.lowercased(), forbiddenExts.contains(ext) { throw ModelStoreError.forbiddenContent("Forbidden extension") }
    }
    private static func discoverMlmodelcUrls(in dir: URL) -> [URL] {
        guard let en = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: [.isDirectoryKey]) else { return [] }
        var urls: [URL] = []
        for case let item as URL in en where item.pathExtension.lowercased() == "mlmodelc" && (try? item.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
            urls.append(item)
            en.skipDescendants()
        }
        return urls.sorted { $0.path < $1.path }
    }
    private static func directorySizeBytes(at dir: URL) -> Int64 {
        guard let en = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey]) else { return 0 }
        return en.reduce(Int64(0)) { acc, next in
            guard let u = next as? URL, let v = try? u.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]), v.isRegularFile == true, let sz = v.fileSize else { return acc }
            return acc + Int64(sz)
        }
    }
    private static func readBytes(handle: FileHandle, offset: UInt64, count: Int) throws -> [UInt8] {
        try handle.seek(toOffset: offset)
        let data = try handle.read(upToCount: count) ?? Data()
        guard data.count == count else { throw ModelStoreError.invalidArchive("Unexpected EOF") }
        return Array(data)
    }
    private static func u16(_ b: [UInt8], _ o: Int) -> UInt16 { UInt16(b[o]) | (UInt16(b[o + 1]) << 8) }
    private static func u32(_ b: [UInt8], _ o: Int) -> UInt32 { (0..<4).reduce(0) { $0 | (UInt32(b[o + $1]) << ($1 * 8)) } }
    private static func u64(_ b: [UInt8], _ o: Int) -> UInt64 { (0..<8).reduce(0) { $0 | (UInt64(b[o + $1]) << ($1 * 8)) } }
    private static func nowMs() -> Int64 { Int64(Date().timeIntervalSince1970 * 1_000) }
    private static func isLowerHex(_ s: String, count: Int) -> Bool { s.utf8.count == count && s.utf8.allSatisfy { (0x30...0x39).contains($0) || (0x61...0x66).contains($0) } }
    private static func dataFromHex(_ hex: String) -> Data? {
        let c = Array(hex.utf8)
        guard c.count % 2 == 0 else { return nil }
        var out = Data(capacity: c.count / 2)
        for i in stride(from: 0, to: c.count, by: 2) {
            guard let b = UInt8(String(decoding: c[i..<(i + 2)], as: UTF8.self), radix: 16) else { return nil }
            out.append(b)
        }
        return out
    }
    private static func isSafePackId(_ s: String) -> Bool {
        let low = s.lowercased(), b = Array(s.utf8)
        return !b.isEmpty && b.count <= 64 && !low.hasSuffix(".qtts") && !low.hasSuffix(".bbpack") && ((0x61...0x7a).contains(b[0]) || (0x30...0x39).contains(b[0])) && b.allSatisfy { (0x61...0x7a).contains($0) || (0x30...0x39).contains($0) || $0 == 0x5f || $0 == 0x2d }
    }
    private static func isSafeBasename(_ s: String) -> Bool {
        let b = Array(s.utf8)
        return !b.isEmpty && b.count <= 128 && !s.contains("..") && ((0x41...0x5a).contains(b[0]) || (0x61...0x7a).contains(b[0]) || (0x30...0x39).contains(b[0])) && b.allSatisfy { (0x41...0x5a).contains($0) || (0x61...0x7a).contains($0) || (0x30...0x39).contains($0) || $0 == 0x2e || $0 == 0x5f || $0 == 0x2d }
    }
    private static func derivePackId(from name: String) -> String {
        var base = name.lowercased()
        for ext in [".qtts", ".bbpack"] where base.hasSuffix(ext) { base = String(base.dropLast(ext.count)) }
        var s = String(base.map { ($0.isASCII && ($0.isLowercase || $0.isNumber || $0 == "_" || $0 == "-")) ? $0 : "_" }).trimmingCharacters(in: CharacterSet(charactersIn: "_-"))
        if let f = s.utf8.first, !(0x61...0x7a).contains(f) && !(0x30...0x39).contains(f) { s = "local_\(s)" }
        return s.isEmpty ? "local_model" : String(s.prefix(64))
    }
}
