import Compression
import CryptoKit
import Foundation
import XCTest
@testable import BellbirdCore

private struct TestZipItem {
    let name: String
    let data: Data
    var method: UInt16 = 0
    var unixMode: UInt32 = 0o100644
}
private func sha256Hex(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
private func rawHex(_ data: Data) -> String { data.map { String(format: "%02x", $0) }.joined() }
private func putLE(_ out: inout Data, _ pairs: [(UInt64, Int)]) { for (v, w) in pairs { for i in 0..<w { out.append(UInt8(truncatingIfNeeded: v >> (i * 8))) } } }
private func crc32(_ data: Data) -> UInt32 {
    var crc: UInt32 = 0xffff_ffff
    for byte in data {
        crc ^= UInt32(byte)
        for _ in 0..<8 {
            crc = (crc & 1) == 1 ? (crc >> 1) ^ 0xedb8_8320 : (crc >> 1)
        }
    }
    return crc ^ 0xffff_ffff
}

private func deflateRaw(_ input: Data) -> Data {
    if input.isEmpty { return Data([0x03, 0x00]) }
    let streamPtr = UnsafeMutablePointer<compression_stream>.allocate(capacity: 1)
    let dummy = UnsafeMutablePointer<UInt8>.allocate(capacity: 1)
    dummy.initialize(to: 0)
    defer { dummy.deallocate() }
    defer { streamPtr.deallocate() }
    streamPtr.pointee = compression_stream(dst_ptr: dummy, dst_size: 0, src_ptr: dummy, src_size: 0, state: nil)
    guard compression_stream_init(streamPtr, COMPRESSION_STREAM_ENCODE, COMPRESSION_ZLIB) == COMPRESSION_STATUS_OK else { fatalError("zlib init") }
    defer { compression_stream_destroy(streamPtr) }
    var out = Data(), buf = [UInt8](repeating: 0, count: 64 * 1024), srcOff = 0
    while true {
        let avail = input.count - srcOff
        var (consumed, produced) = (0, 0)
        let st = input.withUnsafeBytes { sRaw in
            buf.withUnsafeMutableBytes { dRaw in
                streamPtr.pointee.src_ptr = avail > 0 ? sRaw.baseAddress!.assumingMemoryBound(to: UInt8.self).advanced(by: srcOff) : UnsafePointer(dummy)
                streamPtr.pointee.src_size = avail
                streamPtr.pointee.dst_ptr = dRaw.baseAddress!.assumingMemoryBound(to: UInt8.self)
                streamPtr.pointee.dst_size = dRaw.count
                let status = compression_stream_process(streamPtr, Int32(COMPRESSION_STREAM_FINALIZE.rawValue))
                (consumed, produced) = (avail - streamPtr.pointee.src_size, dRaw.count - streamPtr.pointee.dst_size)
                return status
            }
        }
        srcOff += consumed
        if produced > 0 { out.append(contentsOf: buf[0..<produced]) }
        if st == COMPRESSION_STATUS_END { break }
        guard st == COMPRESSION_STATUS_OK else { fatalError("zlib encode") }
    }
    return out
}

private func buildZip(_ items: [TestZipItem], zip64: Bool = false) -> Data {
    var out = Data(), cd = Data()
    for item in items {
        let name = Data(item.name.utf8), payload = item.method == 8 ? deflateRaw(item.data) : item.data
        let crc = UInt64(crc32(item.data)), localOff = UInt64(out.count), ver: UInt64 = zip64 ? 45 : 20
        putLE(&out, [(0x0403_4b50, 4), (ver, 2), (0, 2), (UInt64(item.method), 2), (0, 2), (0, 2), (crc, 4), (UInt64(payload.count), 4), (UInt64(item.data.count), 4), (UInt64(name.count), 2), (0, 2)])
        out.append(name)
        out.append(payload)
        var extra = Data()
        if zip64 { putLE(&extra, [(0x0001, 2), (24, 2), (UInt64(item.data.count), 8), (UInt64(payload.count), 8), (localOff, 8)]) }
        let sentinel = UInt64(UInt32.max)
        putLE(&cd, [
            (0x0201_4b50, 4), ((3 << 8) | ver, 2), (ver, 2), (0, 2), (UInt64(item.method), 2), (0, 2), (0, 2), (crc, 4),
            (zip64 ? sentinel : UInt64(payload.count), 4), (zip64 ? sentinel : UInt64(item.data.count), 4),
            (UInt64(name.count), 2), (UInt64(extra.count), 2), (0, 2), (0, 2), (0, 2),
            (UInt64(item.unixMode) << 16, 4), (zip64 ? sentinel : localOff, 4),
        ])
        cd.append(name)
        cd.append(extra)
    }
    let cdOff = UInt64(out.count), cdSize = UInt64(cd.count), count = UInt64(items.count)
    out.append(cd)
    if zip64 {
        let z64Off = UInt64(out.count)
        putLE(&out, [(0x0606_4b50, 4), (44, 8), (45, 2), (45, 2), (0, 4), (0, 4), (count, 8), (count, 8), (cdSize, 8), (cdOff, 8)])
        putLE(&out, [(0x0706_4b50, 4), (0, 4), (z64Off, 8), (1, 4)])
    }
    putLE(&out, [(0x0605_4b50, 4), (0, 2), (0, 2), (zip64 ? 0xffff : count, 2), (zip64 ? 0xffff : count, 2), (zip64 ? 0xffff_ffff : cdSize, 4), (zip64 ? 0xffff_ffff : cdOff, 4), (0, 2)])
    return out
}

private final class StepRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Int] = []
    func append(_ v: Int) { lock.withLock { values.append(v) } }
    func snapshot() -> [Int] { lock.withLock { values } }
}

private final class FakeWarmupPort: ModelWarmupPortProtocol, @unchecked Sendable {
    private let lock = NSLock()
    private var active = 0
    var maxConcurrent = 0, order: [String] = []
    var onWarmup: (@Sendable (String) -> Void)?
    func compileAndWarmupModel(at mlmodelcUrl: URL) throws {
        let name = mlmodelcUrl.deletingPathExtension().lastPathComponent
        let cb = lock.withLock {
            active += 1
            maxConcurrent = max(maxConcurrent, active)
            order.append(name)
            return onWarmup
        }
        Thread.sleep(forTimeInterval: 0.01)
        cb?(name)
        lock.withLock { active -= 1 }
    }
}

final class AppleModelStoreTests: XCTestCase {
    private var tempRoot: URL!
    private let key = Curve25519.Signing.PrivateKey()
    private var pubHex: String { rawHex(key.publicKey.rawRepresentation) }

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempRoot = FileManager.default.temporaryDirectory.appendingPathComponent("bb_ms_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
    }
    override func tearDownWithError() throws {
        if let tempRoot { try? FileManager.default.removeItem(at: tempRoot) }
        try super.tearDownWithError()
    }
    private func makeBbpack(packId: String = "ace_ane_v1", extra: [TestZipItem] = [], method: UInt16 = 8, zip64: Bool = false, includeSig: Bool = true, signKey: Curve25519.Signing.PrivateKey? = nil, tamperFile: String? = nil) throws -> URL {
        var items = [TestZipItem(name: "model.qtts", data: Data("QTTS0001_TEST_MODEL".utf8), method: 0), TestZipItem(name: "accel/coreml/accel_bundle_manifest.json", data: Data("{\"schema_version\":1}".utf8), method: method)] + extra
        var files: [String: String] = [:]
        for item in items { files[item.name] = sha256Hex(item.data) }
        if let tamperFile, let idx = items.firstIndex(where: { $0.name == tamperFile }) { items[idx] = TestZipItem(name: items[idx].name, data: items[idx].data + Data([0xff]), method: items[idx].method, unixMode: items[idx].unixMode) }
        let manifestObj: [String: Any] = ["packSchemaVersion": 1, "packId": packId, "modelId": "ace_flash", "packVersion": "1.0.0", "targetArch": "ane", "accelBackend": "coreml", "modelFile": "model.qtts", "modelFp": String(repeating: "a", count: 32), "files": files]
        let manifestData = try JSONSerialization.data(withJSONObject: manifestObj, options: [.sortedKeys])
        var archive = [TestZipItem(name: "pack_manifest.json", data: manifestData, method: method)]
        if includeSig { archive.append(TestZipItem(name: "pack_manifest.sig", data: Data(rawHex(try (signKey ?? key).signature(for: manifestData)).utf8), method: method)) }
        archive.append(contentsOf: items)
        let url = tempRoot.appendingPathComponent("\(packId)_\(UUID().uuidString.prefix(6)).bbpack")
        try buildZip(archive, zip64: zip64).write(to: url)
        return url
    }
    private func assertNoTmp(in root: URL) throws {
        XCTAssertFalse(try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil).contains { $0.lastPathComponent.hasPrefix(".bellbird_install_") })
    }

    func testImportSignedBbpackZip32AndZip64AndReopen() throws {
        let root = tempRoot.appendingPathComponent("models", isDirectory: true)
        let store = try AppleModelStore(modelsRoot: root)
        XCTAssertEqual(try store.importBbpack(at: try makeBbpack(packId: "pack_z32", zip64: false), trustedPublicKeyHex: pubHex).id, "pack_z32")
        XCTAssertEqual(try store.importBbpack(at: try makeBbpack(packId: "pack_z64", zip64: true), trustedPublicKeyHex: pubHex).id, "pack_z64")
        let paths = try XCTUnwrap(store.modelPaths(packId: "pack_z64"))
        XCTAssertEqual(paths.modelQttsUrl, paths.packDirUrl.appendingPathComponent("model.qtts"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.accelBundleDirUrl.appendingPathComponent("accel_bundle_manifest.json").path))
        let reopened = try AppleModelStore(modelsRoot: root)
        XCTAssertEqual(reopened.installedPacks().map(\.id), ["pack_z32", "pack_z64"])
        XCTAssertEqual(reopened.activePack()?.id, "pack_z32")
    }

    func testRegisterLocalDirectoryNestedAndFlat() throws {
        let root = tempRoot.appendingPathComponent("models", isDirectory: true)
        let nested = tempRoot.appendingPathComponent("local_nested", isDirectory: true), flat = tempRoot.appendingPathComponent("local_flat", isDirectory: true)
        try FileManager.default.createDirectory(at: nested.appendingPathComponent("accel/coreml"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: flat, withIntermediateDirectories: true)
        try Data("q".utf8).write(to: nested.appendingPathComponent("a.qtts"))
        try Data("{}".utf8).write(to: nested.appendingPathComponent("accel/coreml/accel_bundle_manifest.json"))
        try Data("q".utf8).write(to: flat.appendingPathComponent("b.qtts"))
        try Data("{}".utf8).write(to: flat.appendingPathComponent("accel_bundle_manifest.json"))
        let store = try AppleModelStore(modelsRoot: root)
        try store.registerLocalDirectory(at: nested, packId: "dev_nested")
        try store.registerLocalDirectory(at: flat, packId: "dev_flat")
        XCTAssertEqual(store.modelPaths(packId: "dev_nested")?.accelBundleDirUrl.lastPathComponent, "coreml")
        XCTAssertEqual(store.modelPaths(packId: "dev_flat")?.accelBundleDirUrl.lastPathComponent, "local_flat")
        try store.deletePack(packId: "dev_flat")
        XCTAssertTrue(FileManager.default.fileExists(atPath: flat.appendingPathComponent("b.qtts").path))
    }

    func testRejectsBadSignaturesDigestsExecutablesAndTraversal() throws {
        let root = tempRoot.appendingPathComponent("models", isDirectory: true), store = try AppleModelStore(modelsRoot: root)
        let bad: [URL] = [
            try makeBbpack(includeSig: false),
            try makeBbpack(signKey: Curve25519.Signing.PrivateKey()),
            try makeBbpack(tamperFile: "model.qtts"),
            try makeBbpack(extra: [TestZipItem(name: "accel/coreml/m.bin", data: Data([0xcf, 0xfa, 0xed, 0xfe, 0, 0]))]),
            try makeBbpack(extra: [TestZipItem(name: "accel/coreml/e.bin", data: Data([0x7f, 0x45, 0x4c, 0x46, 0, 0]))]),
            try makeBbpack(extra: [TestZipItem(name: "accel/coreml/s.txt", data: Data("#!/bin/sh\necho hi".utf8))]),
            try makeBbpack(extra: [TestZipItem(name: "accel/coreml/x.bin", data: Data("ok".utf8), unixMode: 0o100755)]),
            try makeBbpack(extra: [TestZipItem(name: "accel/coreml/lib.dylib", data: Data("ok".utf8))]),
            try makeBbpack(extra: [TestZipItem(name: "voices/a.wav", data: Data("ok".utf8))]),
            try makeBbpack(extra: [TestZipItem(name: "../evil.bin", data: Data("ok".utf8))]),
            try makeBbpack(extra: [TestZipItem(name: "accel/coreml/link", data: Data("ok".utf8), unixMode: 0o120777)]),
        ]
        for url in bad { XCTAssertThrowsError(try store.importBbpack(at: url, trustedPublicKeyHex: pubHex), url.lastPathComponent) }
        try assertNoTmp(in: root)
        XCTAssertTrue(store.installedPacks().isEmpty)
    }

    func testWarmupPackSerialOrderCancellationAndPersistence() throws {
        let root = tempRoot.appendingPathComponent("models", isDirectory: true), port = FakeWarmupPort(), steps = StepRecorder()
        let extras = ["dit1", "dit0", "vocoder_256"].map { TestZipItem(name: "accel/coreml/\($0).mlmodelc/metadata.json", data: Data("{}".utf8)) }
        let store = try AppleModelStore(modelsRoot: root, warmupPort: port)
        try store.importBbpack(at: try makeBbpack(packId: "wp", extra: extras), trustedPublicKeyHex: pubHex)
        let token = BellbirdCancelToken()
        port.onWarmup = { [token] _ in token.cancel() }
        XCTAssertThrowsError(try store.warmupPack(packId: "wp", cancelToken: token)) { XCTAssertEqual($0 as? ModelStoreError, .cancelled) }
        XCTAssertEqual(store.activePack()?.warmedUp, false)
        port.onWarmup = nil
        port.order.removeAll()
        try store.warmupPack(packId: "wp", onProgress: { done, _, _ in
            steps.append(done)
            if done == 1 {
                do {
                    try store.warmupPack(packId: "wp")
                    XCTFail("Expected reentrant warmupPack to throw")
                } catch ModelStoreError.invalidArgument {
                    // Expected reentrancy guard error.
                } catch {
                    XCTFail("Expected invalidArgument, got \(error)")
                }
            }
        })
        XCTAssertEqual(port.maxConcurrent, 1)
        XCTAssertEqual(port.order, ["dit0", "dit1", "vocoder_256"])
        XCTAssertEqual(steps.snapshot(), [1, 2, 3])
        XCTAssertEqual(try AppleModelStore(modelsRoot: root, warmupPort: port).activePack()?.warmedUp, true)
    }
    func testSetActivePackDeletePackAndTempCleanup() throws {
        let root = tempRoot.appendingPathComponent("models", isDirectory: true)
        try FileManager.default.createDirectory(at: root.appendingPathComponent(".bellbird_install_stale.tmp", isDirectory: true), withIntermediateDirectories: true)
        let store = try AppleModelStore(modelsRoot: root)
        try assertNoTmp(in: root)
        let p1 = try store.importBbpack(at: try makeBbpack(packId: "p1"), trustedPublicKeyHex: pubHex)
        try store.importBbpack(at: try makeBbpack(packId: "p2"), trustedPublicKeyHex: pubHex)
        // Catalog save failure must roll back in-memory state cleanly.
        let catUrl = root.appendingPathComponent("installed_packs.json")
        try FileManager.default.removeItem(at: catUrl)
        try FileManager.default.createDirectory(at: catUrl, withIntermediateDirectories: true)
        XCTAssertThrowsError(try store.deletePack(packId: "p2"))
        XCTAssertEqual(store.installedPacks().map(\.id), ["p1", "p2"])
        try FileManager.default.removeItem(at: catUrl)
        try store.setActivePack(packId: "p2")
        XCTAssertEqual(store.activePack()?.id, "p2")
        try store.deletePack(packId: "p2")
        XCTAssertEqual(store.activePack()?.id, p1.id)
        XCTAssertThrowsError(try store.setActivePack(packId: "missing")) { XCTAssertEqual($0 as? ModelStoreError, .packNotFound("missing")) }
    }
}
