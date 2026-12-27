import Foundation
import XCTest
@testable import BellbirdCore

private func makeSine(_ frames: Int, freq: Double = 440.0) -> Data {
    var out = [UInt8]()
    out.reserveCapacity(frames * 4)
    for i in 0..<frames {
        let s = Int16((sin(2.0 * .pi * freq * Double(i) / 48_000.0) * 0.4 * 32_767.0).rounded())
        let lo = UInt8(truncatingIfNeeded: s), hi = UInt8(truncatingIfNeeded: s >> 8)
        out.append(contentsOf: [lo, hi, lo, hi])
    }
    return Data(out)
}

private func blendMid(_ tailA: Data, _ headB: Data) -> Data {
    let a = [UInt8](tailA), b = [UInt8](headB), frames = min(a.count / 4, b.count / 4), offA = a.count - frames * 4
    var out = [UInt8](repeating: 0, count: frames * 4)
    for i in 0..<(frames * 2) {
        let sa = Int(Int16(bitPattern: UInt16(a[offA + i * 2]) | (UInt16(a[offA + i * 2 + 1]) << 8)))
        let sb = Int(Int16(bitPattern: UInt16(b[i * 2]) | (UInt16(b[i * 2 + 1]) << 8)))
        let u = UInt16(bitPattern: Int16((sa + sb) / 2))
        out[i * 2] = UInt8(truncatingIfNeeded: u)
        out[i * 2 + 1] = UInt8(truncatingIfNeeded: u >> 8)
    }
    return Data(out)
}

private func makeWav(_ pcm: Data, extraChunk: Bool = false) -> Data {
    func le32(_ v: UInt32) -> [UInt8] { [UInt8(v & 0xFF), UInt8((v >> 8) & 0xFF), UInt8((v >> 16) & 0xFF), UInt8((v >> 24) & 0xFF)] }
    func le16(_ v: UInt16) -> [UInt8] { [UInt8(v & 0xFF), UInt8((v >> 8) & 0xFF)] }
    var body = Data("WAVE".utf8)
    if extraChunk {
        body.append(contentsOf: Data("JUNK".utf8))
        body.append(contentsOf: le32(3))
        body.append(contentsOf: [1, 2, 3, 0])
    }
    body.append(contentsOf: Data("fmt ".utf8))
    body.append(contentsOf: le32(16))
    body.append(contentsOf: le16(1))
    body.append(contentsOf: le16(2))
    body.append(contentsOf: le32(48_000))
    body.append(contentsOf: le32(192_000))
    body.append(contentsOf: le16(4))
    body.append(contentsOf: le16(16))
    body.append(contentsOf: Data("data".utf8))
    body.append(contentsOf: le32(UInt32(pcm.count)))
    body.append(pcm)
    var out = Data("RIFF".utf8)
    out.append(contentsOf: le32(UInt32(body.count)))
    out.append(body)
    return out
}

private final class FakePort: AudioOutputPortProtocol, @unchecked Sendable {
    private let lock = NSLock()
    private var queue: [(AudioScheduleCallbackMode, (@Sendable () -> Void)?)] = []
    private var onInterrupt: (@Sendable (AudioInterruptionEvent) -> Void)?
    var scheduledBytes = 0, chunks: [Data] = [], autoComplete = false, failNextResume = false
    func startIfNeeded() throws {}
    func pause() {}
    func stop() { withLock { queue.removeAll() } }
    func setInterruptionHandler(_ handler: (@Sendable (AudioInterruptionEvent) -> Void)?) { withLock { onInterrupt = handler } }
    func interrupt(_ event: AudioInterruptionEvent) { withLock { onInterrupt }?(event) }
    func recorded() -> [Data] { withLock { chunks } }
    func schedulePcm16(_ pcm: Data, callbackMode: AudioScheduleCallbackMode, completion: (@Sendable () -> Void)?) throws {
        let imm = withLock { () -> Bool in
            scheduledBytes += pcm.count
            chunks.append(pcm)
            if !autoComplete { queue.append((callbackMode, completion)) }
            return autoComplete
        }
        if imm { completion?() }
    }
    func resume() throws {
        let fail = withLock { () -> Bool in
            let f = failNextResume
            failNextResume = false
            return f
        }
        if fail { throw AudioPortError.engineStartFailed("resume fail") }
    }
    @discardableResult func complete(_ mode: AudioScheduleCallbackMode) -> Bool {
        let cb = withLock { () -> (@Sendable () -> Void)? in
            guard let i = queue.firstIndex(where: { $0.0 == mode }) else { return nil }
            return queue.remove(at: i).1
        }
        cb?()
        return cb != nil
    }
    @discardableResult func drain() -> Int {
        let batch = withLock { () -> [(AudioScheduleCallbackMode, (@Sendable () -> Void)?)] in
            let b = queue
            queue.removeAll()
            return b
        }
        batch.forEach { $0.1?() }
        return batch.count
    }
    private func withLock<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }
}

private final class FakeNowPlaying: NowPlayingPortProtocol, @unchecked Sendable {
    private let lock = NSLock()
    var clears = 0
    func updateNowPlaying(title: String, subtitle: String?, durationMs: Int, elapsedMs: Int, isPlaying: Bool) {}
    func clearNowPlaying() {
        lock.lock()
        clears += 1
        lock.unlock()
    }
    func configureRemoteCommands(onPlay: (@Sendable () -> Void)?, onPause: (@Sendable () -> Void)?, onNext: (@Sendable () -> Void)?, onSeekMs: (@Sendable (Int) -> Void)?) {}
}

private final class FakeStream: BellbirdMusicStreamProtocol, @unchecked Sendable {
    private let lock = NSLock()
    private var chunks: [MusicPcmChunk], idx = 0
    private let onIdx: (@Sendable (Int) -> Void)?
    init(_ chunks: [MusicPcmChunk], onIdx: (@Sendable (Int) -> Void)? = nil) {
        self.chunks = chunks
        self.onIdx = onIdx
    }
    func readPcm(maxBytes: Int) throws -> MusicPcmChunk {
        lock.lock()
        let n = idx
        idx += 1
        let c = chunks.isEmpty ? MusicPcmChunk(data: Data(), isFinal: true) : chunks.removeFirst()
        lock.unlock()
        onIdx?(n)
        return c
    }
    func progress() throws -> MusicProgressSnapshot { MusicProgressSnapshot(stage: .decodingAudio, current: 1, total: 1, emittedSamples: 48_000) }
    func close() {}
}

private final class FakeEngine: BellbirdEngineProtocol, @unchecked Sendable {
    private let lock = NSLock()
    var gen: UInt64 = 0, opens = 0, crossfades = 0, wavWrites: [String] = [], lastXf: (Data, Data)?
    var health = PcmHealthSnapshot(frameCount: 48_000, clipCount: 0, hardJumpCount: 0, rmsDb: -12, peakAbs: 12_000, isSilent: false, isClipped: false, isHealthy: true)
    var chunks: [MusicPcmChunk] = [], openErr: Error?, onIdx: (@Sendable (Int) -> Void)?
    func currentGeneration() -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return gen
    }
    func bump() {
        lock.lock()
        gen &+= 1
        lock.unlock()
    }
    func initModel(path: String, cacheDir: String) throws { bump() }
    func resetEngine() throws { bump() }
    func modelModality() -> UInt8 { 2 }
    func musicCapabilitiesJson() throws -> String? { nil }
    func recommendedDurationMs() -> UInt32 { 29_440 }
    func resolveDurationMs(requestJson: String) -> UInt32 { 29_440 }
    func openMusicStream(requestJson: String, cancelToken: BellbirdCancelToken?) throws -> any BellbirdMusicStreamProtocol {
        lock.lock()
        opens += 1
        let oe = openErr, c = chunks, cb = onIdx
        lock.unlock()
        if let oe { throw oe }
        return FakeStream(c, onIdx: cb)
    }
    func renderToWav(requestJson: String, outWavPath: String, cancelToken: BellbirdCancelToken?, onProgress: (@Sendable (MusicProgressSnapshot) -> Void)?) throws -> MusicRenderOutcome {
        MusicRenderOutcome(pcmBytesWritten: 192_000, sampleRate: 48_000, durationMs: 1_000, health: health)
    }
    func crossfadePcm16(tailA: Data, headB: Data, maxFrames: UInt32) throws -> Data {
        let cap = min(tailA.count, headB.count, Int(maxFrames) * 4), mix = blendMid(tailA.suffix(cap), headB.prefix(cap))
        lock.lock()
        crossfades += 1
        lastXf = (tailA, headB)
        lock.unlock()
        return mix
    }
    func fadeInPcm16(_ pcm: inout Data, startFrame: UInt32, totalFadeFrames: UInt32) throws {}
    func fadeOutPcm16(_ pcm: inout Data, fadeFrames: UInt32) throws {}
    func checkPcmHealth(_ pcm: Data) throws -> PcmHealthSnapshot {
        lock.lock()
        defer { lock.unlock() }
        return health
    }
    func writeWavAtomic(path: String, pcm: Data, sampleRate: UInt32) throws {
        lock.lock()
        wavWrites.append(path)
        lock.unlock()
        try makeWav(pcm).write(to: URL(fileURLWithPath: path))
    }
    func notifyThermalStatus(_ level: AppleThermalLevel) {}
}

private final class Recorder: @unchecked Sendable {
    private let lock = NSLock()
    private var list: [AudioHostEventEnvelope] = []
    func add(_ e: AudioHostEventEnvelope) {
        lock.lock()
        list.append(e)
        lock.unlock()
    }
    func all() -> [AudioHostEventEnvelope] {
        lock.lock()
        defer { lock.unlock() }
        return list
    }
    func maxPos(_ seg: String) -> Int { all().compactMap { if case .position(seg, let ms, _) = $0.event { return ms } else { return nil } }.max() ?? 0 }
    func hasArchived(_ seg: String) -> Bool { all().contains { if case .streamArchived(seg, _, _) = $0.event { return true } else { return false } } }
    func hasActivated(_ seg: String) -> Bool { all().contains { if case .stagedTrackActivated(seg, _, _) = $0.event { return true } else { return false } } }
}

final class AppleAudioHostTests: XCTestCase {
    private func makeDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("bb-audio-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }
    private func makeHost(_ e: FakeEngine = FakeEngine(), _ p: FakePort = FakePort(), _ r: Recorder = Recorder(), np: FakeNowPlaying = FakeNowPlaying()) -> (FakeEngine, FakePort, Recorder, AppleAudioHost) {
        (e, p, r, AppleAudioHost(engine: e, outputPort: p, nowPlayingPort: np, onEvent: r.add))
    }
    private func drain(_ h: AppleAudioHost, _ p: FakePort) {
        h.flushQueuesForTesting()
        while p.drain() > 0 { h.flushQueuesForTesting() }
    }

    func testSameStreamArchiveFiveConditions() throws {
        let dir = try makeDir(), c5s = makeSine(48_000 * 5), c2s = makeSine(48_000 * 2)
        let (e1, p1, r1, h1) = makeHost(), out1 = dir.appendingPathComponent("ok10.wav").path
        e1.chunks = [MusicPcmChunk(data: c5s, isFinal: false), MusicPcmChunk(data: c5s, isFinal: false), MusicPcmChunk(data: makeSine(48_000 * 15), isFinal: true)]
        h1.playStream(requestJson: "{}", segmentId: "s1", saveWavPath: out1)
        drain(h1, p1)
        XCTAssertEqual(e1.opens, 1)
        XCTAssertEqual(e1.wavWrites.count, 1)
        XCTAssertTrue(FileManager.default.fileExists(atPath: out1))
        XCTAssertFalse(FileManager.default.fileExists(atPath: e1.wavWrites[0]))
        XCTAssertTrue(r1.hasArchived("s1"))

        let (e2, p2, r2, h2) = makeHost(), out2 = dir.appendingPathComponent("ok50.wav").path
        e2.chunks = [MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: true)]
        h2.playStream(requestJson: "{}", segmentId: "s2", saveWavPath: out2)
        h2.flushQueuesForTesting()
        XCTAssertTrue(p2.complete(.playedBack))
        XCTAssertTrue(p2.complete(.playedBack))
        h2.flushQueuesForTesting()
        XCTAssertTrue(r2.hasArchived("s2"))

        for (name, badHealth, stale) in [("bad.wav", true, false), ("stale.wav", false, true)] {
            let (e, p, r, h) = makeHost(), out = dir.appendingPathComponent(name).path
            if badHealth { e.health = PcmHealthSnapshot(frameCount: 48_000, clipCount: 9, hardJumpCount: 0, rmsDb: -120, peakAbs: 0, isSilent: true, isClipped: false, isHealthy: false) }
            if stale { e.onIdx = { if $0 == 1 { e.bump() } } }
            e.chunks = [MusicPcmChunk(data: c5s, isFinal: false), MusicPcmChunk(data: c5s, isFinal: true)]
            p.autoComplete = true
            h.playStream(requestJson: "{}", segmentId: name, saveWavPath: out)
            h.flushQueuesForTesting()
            XCTAssertFalse(r.hasArchived(name))
            XCTAssertFalse(FileManager.default.fileExists(atPath: out))
        }
    }

    func testConsumedNeverTriggersArchiveOrProgress() throws {
        let dir = try makeDir(), out = dir.appendingPathComponent("sk.wav").path
        let (e, p, r, h) = makeHost(), c1s = makeSine(48_000)
        e.chunks = [MusicPcmChunk(data: c1s, isFinal: false), MusicPcmChunk(data: c1s, isFinal: true)]
        h.playStream(requestJson: "{}", segmentId: "sk", saveWavPath: out)
        h.flushQueuesForTesting()
        h.seek(ms: 0)
        h.flushQueuesForTesting()
        XCTAssertTrue(p.complete(.consumed))
        h.flushQueuesForTesting()
        XCTAssertFalse(r.hasArchived("sk"))
        XCTAssertEqual(r.maxPos("sk"), 0)
        drain(h, p)
        XCTAssertTrue(r.hasArchived("sk"))
    }

    func testSeamlessRelayAndNativeEmptyEof() throws {
        let dir = try makeDir(), wavA = dir.appendingPathComponent("a.wav"), wavS = dir.appendingPathComponent("s.wav"), wav08 = dir.appendingPathComponent("s08.wav")
        let tone08 = makeSine(38_400, freq: 440)
        try makeWav(makeSine(48_000 * 2, freq: 330), extraChunk: true).write(to: wavA)
        try makeWav(makeSine(24_000, freq: 660)).write(to: wavS)
        try makeWav(tone08).write(to: wav08)
        let (e1, p1, r1, h1) = makeHost()
        try h1.playWavFile(url: wavA, segmentId: "la", transitionStyle: .albumBreathingGap)
        try h1.stageNextWav(url: wavS, segmentId: "sb", transitionStyle: .harmonicSoftBlend)
        drain(h1, p1)
        XCTAssertEqual(p1.scheduledBytes, 96_000 * 4)
        XCTAssertEqual(e1.crossfades, 1)
        XCTAssertLessThanOrEqual(r1.maxPos("sb"), 500)

        let chunk = makeSine(9_600, freq: 330)
        for style in [RadioTransitionStyle.harmonicSoftBlend, .albumBreathingGap] {
            let (e, p, r, h) = makeHost(), hit = DispatchSemaphore(value: 0), rel = DispatchSemaphore(value: 0)
            e.chunks = (0..<4).map { _ in MusicPcmChunk(data: chunk, isFinal: false) } + [MusicPcmChunk(data: Data(), isFinal: true)]
            e.onIdx = {
                if $0 == 3 {
                    hit.signal()
                    _ = rel.wait(timeout: .now() + 2.0)
                }
            }
            h.playStream(requestJson: "{}", segmentId: "na")
            XCTAssertEqual(hit.wait(timeout: .now() + 2.0), .success)
            try h.stageNextWav(url: wav08, segmentId: "nb", transitionStyle: style)
            rel.signal()
            drain(h, p)
            XCTAssertTrue(r.hasActivated("nb"))
            XCTAssertLessThanOrEqual(r.maxPos("nb"), 800)
            let all = p.recorded().reduce(into: Data()) { $0.append($1) }
            if style == .harmonicSoftBlend {
                let xf = try XCTUnwrap(e.lastXf), mixed = blendMid(xf.0, xf.1)
                XCTAssertEqual(all, chunk + chunk + mixed + tone08.dropFirst(mixed.count))
            } else {
                let range = try XCTUnwrap(all.range(of: Data(count: AppleAudioHost.albumGapFrames * 4)))
                XCTAssertEqual(range.lowerBound, 4 * chunk.count)
                XCTAssertEqual(all[range.upperBound...], tone08)
            }
        }
    }

    func testPauseResumeCancelPortErrorAndInterruption() throws {
        let dir = try makeDir(), wav = dir.appendingPathComponent("ok.wav"), link = dir.appendingPathComponent("lk.wav"), big = dir.appendingPathComponent("big.wav")
        try makeWav(makeSine(48_000 * 2)).write(to: wav)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: wav)
        FileManager.default.createFile(atPath: big.path, contents: nil)
        let fh = try FileHandle(forWritingTo: big)
        try fh.truncate(atOffset: UInt64(AppleAudioHost.maxWavFileBytes + 64))
        try fh.close()
        let np = FakeNowPlaying(), (e, p, r, h) = makeHost(np: np)
        XCTAssertThrowsError(try h.playWavFile(url: link, segmentId: "lk")) { XCTAssertEqual($0 as? AudioHostError, .symlinkNotAllowed(link.path)) }
        XCTAssertThrowsError(try h.playWavFile(url: big, segmentId: "bg"))
        e.openErr = BellbirdEngineError.cancelled
        h.playStream(requestJson: "{}", segmentId: "cx")
        h.flushQueuesForTesting()
        XCTAssertEqual(h.currentState, .idle)
        XCTAssertFalse(r.all().contains { if case .failed = $0.event { return true } else { return false } })
        try h.playWavFile(url: wav, segmentId: "int")
        h.pause()
        h.seek(ms: 2_000)
        h.resume()
        h.flushQueuesForTesting()
        XCTAssertEqual(h.currentState, .idle)
        try h.playWavFile(url: wav, segmentId: "int2")
        p.interrupt(.began)
        h.flushQueuesForTesting()
        XCTAssertEqual(h.currentState, .paused)
        p.interrupt(.ended(shouldResume: true))
        h.flushQueuesForTesting()
        XCTAssertEqual(h.currentState, .playing)
        h.pause()
        p.failNextResume = true
        h.resume()
        h.flushQueuesForTesting()
        XCTAssertEqual(h.currentState, .error)
        XCTAssertGreaterThanOrEqual(np.clears, 2)
        let out = dir.appendingPathComponent("out.wav")
        h.renderToWavAsync(requestJson: "{}", outUrl: out)
        h.flushQueuesForTesting()
        XCTAssertTrue(r.all().contains { if case .renderedToWav(let u, _) = $0.event { return u == out } else { return false } })
    }

    #if canImport(BellbirdEngine)
    func testNativeBridgeAudioHostTransitionsEndToEnd() throws {
        let dir = try makeDir(), client = BellbirdEngineClient(), toneA = makeSine(48_000 * 2, freq: 330), toneB = makeSine(48_000 * 2, freq: 523.25)
        let wavA = dir.appendingPathComponent("na.wav"), wavB = dir.appendingPathComponent("nb.wav")
        try client.writeWavAtomic(path: wavA.path, pcm: toneA, sampleRate: 48_000)
        try client.writeWavAtomic(path: wavB.path, pcm: toneB, sampleRate: 48_000)
        let p = FakePort(), r = Recorder(), h = AppleAudioHost(engine: client, outputPort: p, nowPlayingPort: FakeNowPlaying(), onEvent: r.add)
        try h.playWavFile(url: wavA, segmentId: "na", transitionStyle: .albumBreathingGap)
        try h.stageNextWav(url: wavB, segmentId: "nb", transitionStyle: .harmonicSoftBlend)
        drain(h, p)
        XCTAssertTrue(r.hasActivated("nb"))
        XCTAssertLessThan(p.scheduledBytes, toneA.count + toneB.count)
    }
    #endif
}
