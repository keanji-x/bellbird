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
    var onSchedule: (@Sendable (Data) -> Void)?
    var scheduledBytes = 0, chunks: [Data] = [], autoComplete = false, failNextResume = false
    func startIfNeeded() throws {}
    func pause() {}
    func stop() { withLock { queue.removeAll() } }
    func setInterruptionHandler(_ handler: (@Sendable (AudioInterruptionEvent) -> Void)?) { withLock { onInterrupt = handler } }
    func interrupt(_ event: AudioInterruptionEvent) { withLock { onInterrupt }?(event) }
    func recorded() -> [Data] { withLock { chunks } }
    func schedulePcm16(_ pcm: Data, callbackMode: AudioScheduleCallbackMode, completion: (@Sendable () -> Void)?) throws {
        let (imm, hook) = withLock { () -> (Bool, (@Sendable (Data) -> Void)?) in
            scheduledBytes += pcm.count
            chunks.append(pcm)
            if !autoComplete { queue.append((callbackMode, completion)) }
            return (autoComplete, onSchedule)
        }
        hook?(pcm)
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
    private let progProvider: (@Sendable () -> MusicProgressSnapshot)?
    private let alignJson: String?
    private let onClose: (@Sendable () -> Void)?
    init(_ chunks: [MusicPcmChunk], onIdx: (@Sendable (Int) -> Void)? = nil, progProvider: (@Sendable () -> MusicProgressSnapshot)? = nil, alignJson: String? = nil, onClose: (@Sendable () -> Void)? = nil) {
        self.chunks = chunks
        self.onIdx = onIdx
        self.progProvider = progProvider
        self.alignJson = alignJson
        self.onClose = onClose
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
    func progress() throws -> MusicProgressSnapshot { progProvider?() ?? MusicProgressSnapshot(stage: .decodingAudio, current: 1, total: 1, emittedSamples: 48_000) }
    func lyricAlignmentJson() throws -> String? { alignJson }
    func close() { onClose?() }
}

private final class FakeEngine: BellbirdEngineProtocol, @unchecked Sendable {
    private let lock = NSLock()
    var gen: UInt64 = 0, opens = 0, crossfades = 0, wavWrites: [String] = [], lastXf: (Data, Data)?
    var health = PcmHealthSnapshot(frameCount: 48_000, clipCount: 0, hardJumpCount: 0, rmsDb: -12, peakAbs: 12_000, isSilent: false, isClipped: false, isHealthy: true)
    var chunks: [MusicPcmChunk] = [], openErr: Error?, onIdx: (@Sendable (Int) -> Void)?
    var streamFactory: (@Sendable (String, BellbirdCancelToken?) throws -> any BellbirdMusicStreamProtocol)?
    var onWriteWavAtomic: (@Sendable (String, Data) throws -> Void)?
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
        let oe = openErr, c = chunks, cb = onIdx, sf = streamFactory
        lock.unlock()
        if let sf { return try sf(requestJson, cancelToken) }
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
        let hook = onWriteWavAtomic
        lock.unlock()
        if let hook {
            try hook(path, pcm)
            return
        }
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
    func hasStreamActivated(_ seg: String) -> Bool { all().contains { if case .stagedStreamActivated(seg, _) = $0.event { return true } else { return false } } }
    func hasProducerFinished(_ seg: String) -> Bool { all().contains { if case .streamProducerFinished(seg) = $0.event { return true } else { return false } } }
    func hasCompleted(_ seg: String) -> Bool { all().contains { if case .trackCompleted(seg) = $0.event { return true } else { return false } } }
    func progresses(_ seg: String) -> [MusicProgressSnapshot] { all().compactMap { if case .progress(seg, let p) = $0.event { return p } else { return nil } } }
    func alignments(_ seg: String) -> [LyricTimingPayload] { all().compactMap { if case .lyricAlignment(seg, let a) = $0.event { return a } else { return nil } } }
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

    func testLiveProgressPollingDuringBlockingReadPcm() throws {
        let (e, p, r, h) = makeHost(), entered = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
        e.streamFactory = { _, _ in
            FakeStream([MusicPcmChunk(data: makeSine(48_000), isFinal: true)], onIdx: { _ in
                entered.signal()
                _ = release.wait(timeout: .now() + 2.0)
            }, progProvider: { MusicProgressSnapshot(stage: .composingLm, current: 1, total: 4, emittedSamples: 0) })
        }
        h.playStream(requestJson: "{}", segmentId: "lp")
        XCTAssertEqual(entered.wait(timeout: .now() + 2.0), .success)
        let deadline = Date().addingTimeInterval(1.5)
        while Date() < deadline && !r.progresses("lp").contains(where: { $0.stage == .composingLm }) {
            Thread.sleep(forTimeInterval: 0.02)
        }
        XCTAssertTrue(r.progresses("lp").contains(where: { $0.stage == .composingLm }))
        release.signal()
        drain(h, p)
        XCTAssertTrue(r.hasProducerFinished("lp"))
    }

    func testStageNextStreamZeroGapPromotionAndArchive() throws {
        let dir = try makeDir(), wavA = dir.appendingPathComponent("wa.wav"), outB = dir.appendingPathComponent("pb.wav").path
        try makeWav(makeSine(48_000)).write(to: wavA)
        let (e, p, r, h) = makeHost(), w1Ready = DispatchSemaphore(value: 0), gateW2 = DispatchSemaphore(value: 0)
        e.streamFactory = { _, _ in
            FakeStream([MusicPcmChunk(data: makeSine(48_000 * 3), isFinal: false), MusicPcmChunk(data: makeSine(48_000 * 3), isFinal: true)], onIdx: { n in
                if n == 1 {
                    w1Ready.signal()
                    _ = gateW2.wait(timeout: .now() + 2.0)
                }
            })
        }
        try h.playWavFile(url: wavA, segmentId: "wa")
        h.stageNextStream(requestJson: "{}", segmentId: "pb", saveWavPath: outB)
        XCTAssertEqual(w1Ready.wait(timeout: .now() + 2.0), .success)
        let deadline = Date().addingTimeInterval(2.0)
        while Date() < deadline && !r.hasStreamActivated("pb") {
            _ = p.drain()
            Thread.sleep(forTimeInterval: 0.01)
        }
        XCTAssertTrue(r.hasStreamActivated("pb"))
        XCTAssertEqual(h.currentState, .playing)
        XCTAssertFalse(r.hasProducerFinished("pb"))
        gateW2.signal()
        drain(h, p)
        XCTAssertTrue(r.hasProducerFinished("pb"))
        XCTAssertTrue(r.hasArchived("pb"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: outB))
    }

    func testStageNextStreamAlreadyEofAndSkipToStaged() throws {
        let dir = try makeDir(), wavA = dir.appendingPathComponent("wa2.wav")
        try makeWav(makeSine(48_000 * 2)).write(to: wavA)
        let (e, p, r, h) = makeHost(), closed = DispatchSemaphore(value: 0)
        e.streamFactory = { _, _ in
            FakeStream([MusicPcmChunk(data: makeSine(48_000 * 2), isFinal: false), MusicPcmChunk(data: makeSine(48_000), isFinal: true)], onClose: { closed.signal() })
        }
        try h.playWavFile(url: wavA, segmentId: "wa2")
        h.stageNextStream(requestJson: "{}", segmentId: "pa")
        XCTAssertEqual(closed.wait(timeout: .now() + 2.0), .success)
        XCTAssertTrue(h.skipToStagedNext())
        drain(h, p)
        XCTAssertTrue(r.hasStreamActivated("pa"))
        XCTAssertTrue(r.hasProducerFinished("pa"))
        XCTAssertFalse(r.hasCompleted("wa2"))
    }

    func testStageNextStreamSlowWindow1PromotesGenerating() throws {
        let dir = try makeDir(), wavA = dir.appendingPathComponent("wa3.wav")
        try makeWav(makeSine(48_000)).write(to: wavA)
        let (e, p, r, h) = makeHost(), entered = DispatchSemaphore(value: 0), gateW1 = DispatchSemaphore(value: 0)
        e.streamFactory = { _, _ in
            FakeStream([MusicPcmChunk(data: makeSine(48_000 * 3), isFinal: true)], onIdx: { _ in
                entered.signal()
                _ = gateW1.wait(timeout: .now() + 2.0)
            })
        }
        try h.playWavFile(url: wavA, segmentId: "wa3")
        h.stageNextStream(requestJson: "{}", segmentId: "pc")
        XCTAssertEqual(entered.wait(timeout: .now() + 2.0), .success)
        XCTAssertTrue(h.skipToStagedNext())
        XCTAssertEqual(h.currentState, .generating)
        XCTAssertEqual(e.opens, 1)
        gateW1.signal()
        drain(h, p)
        XCTAssertTrue(r.hasStreamActivated("pc"))
        XCTAssertTrue(r.hasProducerFinished("pc"))
    }

    func testBranchBHandoffWindowOrdersWindow1BeforeWindow2() throws {
        final class OneShotFlag: @unchecked Sendable {
            private let lock = NSLock()
            private var fired = false
            func tryFire() -> Bool {
                lock.lock()
                defer { lock.unlock() }
                if fired { return false }
                fired = true
                return true
            }
        }
        let dir = try makeDir(), wavA = dir.appendingPathComponent("ba.wav")
        try makeWav(makeSine(48_000, freq: 220)).write(to: wavA)
        let w1 = makeSine(48_000 * 3, freq: 440), w2 = makeSine(48_000 * 2, freq: 660), w3 = makeSine(48_000 * 2, freq: 880)
        let (e, p, r, h) = makeHost()
        let w1Ready = DispatchSemaphore(value: 0), releaseW2 = DispatchSemaphore(value: 0), w2Buffered = DispatchSemaphore(value: 0)
        let releaseW3 = DispatchSemaphore(value: 0), streamClosed = DispatchSemaphore(value: 0)
        let inStage2 = DispatchSemaphore(value: 0), releaseStage2 = DispatchSemaphore(value: 0), skipDone = DispatchSemaphore(value: 0)
        let once = OneShotFlag(), skipOk = OneShotFlag()
        e.streamFactory = { _, _ in
            FakeStream([MusicPcmChunk(data: w1, isFinal: false), MusicPcmChunk(data: w2, isFinal: false), MusicPcmChunk(data: w3, isFinal: true)], onIdx: { n in
                if n == 1 {
                    w1Ready.signal()
                    _ = releaseW2.wait(timeout: .now() + 2.0)
                } else if n == 2 {
                    w2Buffered.signal()
                    _ = releaseW3.wait(timeout: .now() + 2.0)
                }
            }, onClose: { streamClosed.signal() })
        }
        p.onSchedule = { data in
            if data.count == AppleAudioHost.streamChunkBytes, data.prefix(1024) == w1.prefix(1024), once.tryFire() {
                inStage2.signal()
                _ = releaseStage2.wait(timeout: .now() + 2.0)
            }
        }
        try h.playWavFile(url: wavA, segmentId: "ba")
        h.stageNextStream(requestJson: "{}", segmentId: "bb")
        XCTAssertEqual(w1Ready.wait(timeout: .now() + 2.0), .success)
        DispatchQueue.global().async {
            if h.skipToStagedNext() { _ = skipOk.tryFire() }
            skipDone.signal()
        }
        XCTAssertEqual(inStage2.wait(timeout: .now() + 2.0), .success)
        releaseW2.signal()
        XCTAssertEqual(w2Buffered.wait(timeout: .now() + 2.0), .success)
        releaseStage2.signal()
        XCTAssertEqual(skipDone.wait(timeout: .now() + 2.0), .success)
        releaseW3.signal()
        XCTAssertEqual(streamClosed.wait(timeout: .now() + 2.0), .success)
        XCTAssertFalse(skipOk.tryFire())
        drain(h, p)
        // Branch B & non-EOF handoff must slice multi-second windows into <= streamChunkBytes buffers for smooth 0.2s progress ticks
        XCTAssertTrue(p.recorded().allSatisfy { $0.count <= AppleAudioHost.streamChunkBytes })
        let posTicks = r.all().compactMap { if case .position("bb", let ms, _) = $0.event { return ms } else { return nil } }
        XCTAssertEqual(posTicks.first, 200)
        XCTAssertGreaterThan(posTicks.count, 20)
        // Each 0.2s slice advances by 200ms (with at most 400ms at the single EOF body->tail pendingBodyFrames flush)
        XCTAssertTrue(zip(posTicks, posTicks.dropFirst()).allSatisfy { $1 - $0 > 0 && $1 - $0 <= 450 })
        let all = p.recorded().reduce(into: Data()) { $0.append($1) }
        let idx1 = try XCTUnwrap(all.range(of: w1.prefix(1024))?.lowerBound)
        let idx2 = try XCTUnwrap(all.range(of: w2.prefix(1024))?.lowerBound)
        let idx3 = try XCTUnwrap(all.range(of: w3.prefix(1024))?.lowerBound)
        XCTAssertLessThan(idx1, idx2)
        XCTAssertLessThan(idx2, idx3)
        XCTAssertTrue(r.hasStreamActivated("bb"))
        XCTAssertTrue(r.hasProducerFinished("bb"))
        let evs = r.all().map(\.event)
        let actIdx = try XCTUnwrap(evs.firstIndex { if case .stagedStreamActivated("bb", _) = $0 { return true } else { return false } })
        let finIdx = try XCTUnwrap(evs.firstIndex { if case .streamProducerFinished("bb") = $0 { return true } else { return false } })
        XCTAssertLessThan(actIdx, finIdx)
    }

    func testHarmonicSoftBlendArchivesRetiringOnlyAfterPlayedBack() throws {
        let dir = try makeDir(), out1 = dir.appendingPathComponent("h1.wav").path, out2 = dir.appendingPathComponent("h2.wav").path
        let (e1, p1, r1, h1) = makeHost(), closed1 = DispatchSemaphore(value: 0), closed2 = DispatchSemaphore(value: 0)
        e1.streamFactory = { req, _ in
            if req.contains("h1") {
                return FakeStream([MusicPcmChunk(data: makeSine(48_000 * 2, freq: 330), isFinal: true)], onClose: { closed1.signal() })
            }
            return FakeStream([MusicPcmChunk(data: makeSine(48_000 * 2, freq: 440), isFinal: true)], onClose: { closed2.signal() })
        }
        h1.playStream(requestJson: "h1", segmentId: "h1", saveWavPath: out1)
        XCTAssertEqual(closed1.wait(timeout: .now() + 2.0), .success)
        h1.flushQueuesForTesting()
        h1.stageNextStream(requestJson: "h2", segmentId: "h2", saveWavPath: out2, transitionStyle: .harmonicSoftBlend)
        XCTAssertEqual(closed2.wait(timeout: .now() + 2.0), .success)
        drain(h1, p1)
        XCTAssertTrue(r1.hasStreamActivated("h2"))
        XCTAssertTrue(r1.hasArchived("h1"))
        XCTAssertTrue(r1.hasArchived("h2"))

        let out3 = dir.appendingPathComponent("h3.wav").path, out4 = dir.appendingPathComponent("h4.wav").path
        let (e2, p2, r2, h2) = makeHost(), closed3 = DispatchSemaphore(value: 0), closed4 = DispatchSemaphore(value: 0)
        e2.streamFactory = { req, _ in
            if req.contains("h3") {
                return FakeStream([MusicPcmChunk(data: makeSine(48_000 * 2, freq: 330), isFinal: true)], onClose: { closed3.signal() })
            }
            return FakeStream([MusicPcmChunk(data: makeSine(48_000 * 2, freq: 440), isFinal: true)], onClose: { closed4.signal() })
        }
        h2.playStream(requestJson: "h3", segmentId: "h3", saveWavPath: out3)
        XCTAssertEqual(closed3.wait(timeout: .now() + 2.0), .success)
        h2.flushQueuesForTesting()
        h2.stageNextStream(requestJson: "h4", segmentId: "h4", saveWavPath: out4, transitionStyle: .harmonicSoftBlend)
        XCTAssertEqual(closed4.wait(timeout: .now() + 2.0), .success)
        h2.flushQueuesForTesting()
        while p2.complete(.playedBack) {}
        XCTAssertTrue(p2.complete(.consumed))
        h2.flushQueuesForTesting()
        XCTAssertTrue(r2.hasStreamActivated("h4"))
        h2.stop()
        h2.flushQueuesForTesting()
        XCTAssertFalse(r2.hasArchived("h3"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: out3))

        // Unequal length 2.0s -> 1.6s (76,800 frames): retiring blend slice stays intact in body for stream EOF and stageNextWav
        let wav16 = dir.appendingPathComponent("short16.wav")
        try makeWav(makeSine(76_800, freq: 523.25)).write(to: wav16)
        for useWav in [false, true] {
            for earlyStop in [false, true] {
                let tag = "\(useWav ? "w" : "s")_\(earlyStop ? "e" : "f")", outA = dir.appendingPathComponent("u_\(tag)_a.wav").path, outB = dir.appendingPathComponent("u_\(tag)_b.wav").path
                let (e, p, r, h) = makeHost(), cA = DispatchSemaphore(value: 0), cB = DispatchSemaphore(value: 0)
                e.streamFactory = { req, _ in req.contains("a") ? FakeStream([MusicPcmChunk(data: makeSine(48_000 * 2, freq: 330), isFinal: true)], onClose: { cA.signal() }) : FakeStream([MusicPcmChunk(data: makeSine(76_800, freq: 440), isFinal: true)], onClose: { cB.signal() }) }
                h.playStream(requestJson: "a", segmentId: "ua_\(tag)", saveWavPath: outA)
                XCTAssertEqual(cA.wait(timeout: .now() + 2.0), .success)
                h.flushQueuesForTesting()
                if useWav { try h.stageNextWav(url: wav16, segmentId: "ub_\(tag)", transitionStyle: .harmonicSoftBlend) }
                else {
                    h.stageNextStream(requestJson: "b", segmentId: "ub_\(tag)", saveWavPath: outB, transitionStyle: .harmonicSoftBlend)
                    XCTAssertEqual(cB.wait(timeout: .now() + 2.0), .success)
                }
                if earlyStop {
                    h.flushQueuesForTesting()
                    while p.complete(.playedBack) {}
                    XCTAssertTrue(p.complete(.consumed))
                    h.flushQueuesForTesting()
                    h.stop()
                    h.flushQueuesForTesting()
                    XCTAssertFalse(r.hasArchived("ua_\(tag)"))
                    XCTAssertFalse(FileManager.default.fileExists(atPath: outA))
                } else {
                    drain(h, p)
                    XCTAssertTrue(r.hasArchived("ua_\(tag)"))
                    if !useWav { XCTAssertTrue(r.hasArchived("ub_\(tag)")) }
                }
            }
        }
    }

    func testShortStreamNaturalRelayArchivesBothTracks() throws {
        let dir = try makeDir(), out1 = dir.appendingPathComponent("t1.wav").path, out2 = dir.appendingPathComponent("t2.wav").path
        let (e, p, r, h) = makeHost(), closed1 = DispatchSemaphore(value: 0), closed2 = DispatchSemaphore(value: 0)
        e.streamFactory = { req, _ in
            if req.contains("t1") {
                return FakeStream([MusicPcmChunk(data: makeSine(48_000 * 2, freq: 330), isFinal: true)], onClose: { closed1.signal() })
            }
            return FakeStream([MusicPcmChunk(data: makeSine(48_000 * 2, freq: 440), isFinal: true)], onClose: { closed2.signal() })
        }
        h.playStream(requestJson: "t1", segmentId: "t1", saveWavPath: out1)
        XCTAssertEqual(closed1.wait(timeout: .now() + 2.0), .success)
        h.flushQueuesForTesting()
        h.stageNextStream(requestJson: "t2", segmentId: "t2", saveWavPath: out2)
        XCTAssertEqual(closed2.wait(timeout: .now() + 2.0), .success)
        drain(h, p)
        XCTAssertTrue(r.hasStreamActivated("t2"))
        XCTAssertTrue(r.hasArchived("t1"))
        XCTAssertTrue(r.hasArchived("t2"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: out1))
        XCTAssertTrue(FileManager.default.fileExists(atPath: out2))
    }

    func testLiveLyricAlignmentForegroundAndPrebufferAndGenerationEnvelope() throws {
        let alignJson = #"{"version":1,"source":"ace_lm","durationMs":4000,"confidence":0.95,"lines":[{"lineIndex":0,"sung":true,"startMs":500,"endMs":2000}]}"#
        let readyProg = MusicProgressSnapshot(stage: .composingLm, flags: 4, current: 4, total: 4, emittedSamples: 0)
        let notReadyProg = MusicProgressSnapshot(stage: .composingLm, flags: 0, current: 1, total: 4, emittedSamples: 0)

        // 1. Pre-promotion readiness: emitted ONCE across prebuffer -> promotion -> drain.
        let (e, p, r, h) = makeHost()
        let fgDone = DispatchSemaphore(value: 0), preDone = DispatchSemaphore(value: 0)
        e.streamFactory = { req, _ in
            if req.contains("fg") {
                return FakeStream([MusicPcmChunk(data: makeSine(48_000), isFinal: true)], progProvider: { readyProg }, alignJson: alignJson, onClose: { fgDone.signal() })
            }
            return FakeStream([MusicPcmChunk(data: makeSine(48_000), isFinal: true)], progProvider: { readyProg }, alignJson: alignJson, onClose: { preDone.signal() })
        }
        let gen1 = h.playStream(requestJson: "fg", segmentId: "fg1")
        XCTAssertEqual(fgDone.wait(timeout: .now() + 2.0), .success)
        h.flushQueuesForTesting()
        XCTAssertEqual(r.alignments("fg1").count, 1)
        XCTAssertEqual(r.alignments("fg1").first?.lines.first?.startMs, 500)
        XCTAssertTrue(r.all().filter { $0.generation == gen1 }.contains { if case .lyricAlignment("fg1", _) = $0.event { return true } else { return false } })

        h.stageNextStream(requestJson: "pre", segmentId: "pre2")
        XCTAssertEqual(preDone.wait(timeout: .now() + 2.0), .success)
        h.flushQueuesForTesting()
        XCTAssertEqual(r.alignments("pre2").count, 1)
        drain(h, p)
        XCTAssertTrue(r.hasStreamActivated("pre2"))
        XCTAssertEqual(r.alignments("pre2").count, 1)
        let promotedGen = r.all().compactMap { if case .stagedStreamActivated("pre2", _) = $0.event { return $0.generation } else { return nil } }.first
        XCTAssertEqual(promotedGen, gen1 + 1)

        // 2. Post-promotion readiness: emitted ONCE after promotion with promoted generation.
        final class AtomicBoolBox: @unchecked Sendable {
            private let lock = NSLock()
            private var flag = false
            func get() -> Bool { lock.withLock { flag } }
            func set() { lock.withLock { flag = true } }
        }
        let (e2, p2, r2, h2) = makeHost()
        let postReady = AtomicBoolBox(), enteredChunk1 = DispatchSemaphore(value: 0), postGate = DispatchSemaphore(value: 0)
        let pre2Done = DispatchSemaphore(value: 0)
        e2.streamFactory = { req, _ in
            if req.contains("fg") {
                return FakeStream([MusicPcmChunk(data: makeSine(48_000), isFinal: true)])
            }
            return FakeStream(
                [MusicPcmChunk(data: makeSine(48_000), isFinal: false), MusicPcmChunk(data: makeSine(48_000), isFinal: true)],
                onIdx: { if $0 == 1 { enteredChunk1.signal(); _ = postGate.wait(timeout: .now() + 2.0) } },
                progProvider: { postReady.get() ? readyProg : notReadyProg },
                alignJson: alignJson,
                onClose: { pre2Done.signal() }
            )
        }
        let gA = h2.playStream(requestJson: "fg", segmentId: "fgA")
        h2.stageNextStream(requestJson: "pre", segmentId: "prePost")
        // Wait until prebuffer stream is blocked inside onIdx(1) before promoting (never flush a blocked streamQueue!).
        XCTAssertEqual(enteredChunk1.wait(timeout: .now() + 2.0), .success)
        XCTAssertEqual(r2.alignments("prePost").count, 0)
        XCTAssertTrue(h2.skipToStagedNext())
        postReady.set()
        postGate.signal()
        XCTAssertEqual(pre2Done.wait(timeout: .now() + 2.0), .success)
        h2.flushQueuesForTesting()
        drain(h2, p2)
        XCTAssertEqual(r2.alignments("prePost").count, 1)
        let postEnvGen = r2.all().compactMap { if case .lyricAlignment("prePost", _) = $0.event { return $0.generation } else { return nil } }.first
        XCTAssertEqual(postEnvGen, gA + 1)
    }

    func testDelayedArchiveFailureAfterStopOrPromotionDoesNotEmitStaleFailed() throws {
        let dir = try makeDir(), c5s = makeSine(48_000 * 5)
        // 1. After stop()
        let (e1, p1, r1, h1) = makeHost(), writeEntered1 = DispatchSemaphore(value: 0), release1 = DispatchSemaphore(value: 0)
        e1.chunks = [MusicPcmChunk(data: c5s, isFinal: false), MusicPcmChunk(data: c5s, isFinal: false), MusicPcmChunk(data: makeSine(48_000 * 2), isFinal: true)]
        e1.onWriteWavAtomic = { _, _ in
            writeEntered1.signal()
            _ = release1.wait(timeout: .now() + 2.0)
            throw BellbirdEngineError.internalError(-1, "disk full")
        }
        p1.autoComplete = true
        h1.playStream(requestJson: "a", segmentId: "archStop", saveWavPath: dir.appendingPathComponent("stop.wav").path)
        XCTAssertEqual(writeEntered1.wait(timeout: .now() + 2.0), .success)
        h1.stop()
        release1.signal()
        h1.flushQueuesForTesting()
        XCTAssertFalse(r1.all().contains { if case .failed = $0.event { return true } else { return false } })

        // 2. After promotion to staged WAV
        let wavB = dir.appendingPathComponent("nextB.wav")
        try makeWav(makeSine(48_000)).write(to: wavB)
        let (e2, p2, r2, h2) = makeHost(), writeEntered2 = DispatchSemaphore(value: 0), release2 = DispatchSemaphore(value: 0)
        e2.chunks = [MusicPcmChunk(data: c5s, isFinal: false), MusicPcmChunk(data: c5s, isFinal: false), MusicPcmChunk(data: makeSine(48_000 * 2), isFinal: true)]
        e2.onWriteWavAtomic = { _, _ in
            writeEntered2.signal()
            _ = release2.wait(timeout: .now() + 2.0)
            throw BellbirdEngineError.internalError(-2, "io err")
        }
        p2.autoComplete = true
        h2.playStream(requestJson: "a", segmentId: "archPromo", saveWavPath: dir.appendingPathComponent("promo.wav").path)
        XCTAssertEqual(writeEntered2.wait(timeout: .now() + 2.0), .success)
        try h2.stageNextWav(url: wavB, segmentId: "segB")
        XCTAssertTrue(h2.skipToStagedNext())
        release2.signal()
        h2.flushQueuesForTesting()
        XCTAssertFalse(r2.all().contains { if case .failed = $0.event { return true } else { return false } })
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
