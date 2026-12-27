import Foundation
import XCTest
@testable import BellbirdCore

private func makeSinePcm16(frames: Int, frequency: Double = 440.0, amplitude: Double = 0.4) -> Data {
    var bytes = [UInt8](); bytes.reserveCapacity(frames * 4)
    for i in 0..<frames {
        let s = Int16((sin(2.0 * .pi * frequency * Double(i) / 48_000.0) * amplitude * 32_767.0).rounded())
        bytes.append(contentsOf: [UInt8(truncatingIfNeeded: s), UInt8(truncatingIfNeeded: s >> 8), UInt8(truncatingIfNeeded: s), UInt8(truncatingIfNeeded: s >> 8)])
    }
    return Data(bytes)
}

private func blendMid(_ tailA: Data, _ headB: Data) -> Data {
    let a = [UInt8](tailA), b = [UInt8](headB), frames = min(a.count / 4, b.count / 4), offA = a.count - frames * 4
    var out = [UInt8](repeating: 0, count: frames * 4)
    for i in 0..<(frames * 2) {
        let sa = Int(Int16(bitPattern: UInt16(a[offA + i * 2]) | (UInt16(a[offA + i * 2 + 1]) << 8)))
        let sb = Int(Int16(bitPattern: UInt16(b[i * 2]) | (UInt16(b[i * 2 + 1]) << 8)))
        let u = UInt16(bitPattern: Int16((sa + sb) / 2))
        out[i * 2] = UInt8(truncatingIfNeeded: u); out[i * 2 + 1] = UInt8(truncatingIfNeeded: u >> 8)
    }
    return Data(out)
}

private func makeWavData(pcm: Data, sampleRate: UInt32 = 48_000, extraChunk: Bool = false) -> Data {
    func le32(_ v: UInt32) -> [UInt8] { [UInt8(v & 0xFF), UInt8((v >> 8) & 0xFF), UInt8((v >> 16) & 0xFF), UInt8((v >> 24) & 0xFF)] }
    func le16(_ v: UInt16) -> [UInt8] { [UInt8(v & 0xFF), UInt8((v >> 8) & 0xFF)] }
    var body = Data("WAVE".utf8)
    if extraChunk { body.append(contentsOf: Data("JUNK".utf8)); body.append(contentsOf: le32(3)); body.append(contentsOf: [1, 2, 3, 0]) }
    body.append(contentsOf: Data("fmt ".utf8)); body.append(contentsOf: le32(16)); body.append(contentsOf: le16(1))
    body.append(contentsOf: le16(2)); body.append(contentsOf: le32(sampleRate)); body.append(contentsOf: le32(sampleRate * 4))
    body.append(contentsOf: le16(4)); body.append(contentsOf: le16(16))
    body.append(contentsOf: Data("data".utf8)); body.append(contentsOf: le32(UInt32(pcm.count))); body.append(pcm)
    var out = Data("RIFF".utf8); out.append(contentsOf: le32(UInt32(body.count))); out.append(body); return out
}

private final class FakeAudioOutputPort: AudioOutputPortProtocol, @unchecked Sendable {
    private struct Entry { let mode: AudioScheduleCallbackMode; let completion: (@Sendable () -> Void)? }
    private let lock = NSLock()
    private var queue: [Entry] = [], scheduleCalls = 0
    var scheduledBytes = 0, scheduledChunks: [Data] = [], pauseCalls = 0, resumeCalls = 0, stopCalls = 0, autoComplete = false
    var failNextResume = false, failNextSchedule = false, failScheduleOnCall: Int?
    var onStop: (@Sendable () -> Void)?
    private var interruptionHandler: (@Sendable (AudioInterruptionEvent) -> Void)?

    func startIfNeeded() throws {}
    func schedulePcm16(_ pcm: Data, callbackMode: AudioScheduleCallbackMode, completion: (@Sendable () -> Void)?) throws {
        lock.lock(); scheduleCalls += 1
        if failNextSchedule || failScheduleOnCall == scheduleCalls {
            failNextSchedule = false; failScheduleOnCall = nil; lock.unlock(); throw AudioPortError.engineStartFailed("injected schedule failure")
        }
        scheduledBytes += pcm.count; scheduledChunks.append(pcm); let immediate = autoComplete
        if !immediate { queue.append(Entry(mode: callbackMode, completion: completion)) }
        lock.unlock(); if immediate { completion?() }
    }
    func pause() { lock.lock(); pauseCalls += 1; lock.unlock() }
    func resume() throws {
        lock.lock(); resumeCalls += 1; let fail = failNextResume; failNextResume = false; lock.unlock()
        if fail { throw AudioPortError.engineStartFailed("injected resume failure") }
    }
    func stop() { lock.lock(); stopCalls += 1; queue.removeAll(); let hook = onStop; lock.unlock(); hook?() }
    func setInterruptionHandler(_ handler: (@Sendable (AudioInterruptionEvent) -> Void)?) { lock.lock(); interruptionHandler = handler; lock.unlock() }
    func triggerInterruption(_ event: AudioInterruptionEvent) { lock.lock(); let h = interruptionHandler; lock.unlock(); h?(event) }
    @discardableResult func completeNextConsumed() -> Bool { completeFirst(where: .consumed) }
    @discardableResult func completeNextPlayedBack() -> Bool { completeFirst(where: .playedBack) }
    @discardableResult func drainAll() -> Int {
        lock.lock(); let batch = queue; queue.removeAll(); lock.unlock()
        batch.forEach { $0.completion?() }; return batch.count
    }
    func scheduleCount() -> Int { lock.lock(); defer { lock.unlock() }; return scheduleCalls }
    func recordedChunks() -> [Data] { lock.lock(); defer { lock.unlock() }; return scheduledChunks }
    func pendingCount(mode: AudioScheduleCallbackMode? = nil) -> Int {
        lock.lock(); defer { lock.unlock() }; return mode == nil ? queue.count : queue.filter { $0.mode == mode }.count
    }
    private func completeFirst(where mode: AudioScheduleCallbackMode) -> Bool {
        lock.lock(); guard let idx = queue.firstIndex(where: { $0.mode == mode }) else { lock.unlock(); return false }
        let entry = queue.remove(at: idx); lock.unlock(); entry.completion?(); return true
    }
}

private final class FakeNowPlayingPort: NowPlayingPortProtocol, @unchecked Sendable {
    private let lock = NSLock(); var clearCalls = 0
    func updateNowPlaying(title: String, subtitle: String?, durationMs: Int, elapsedMs: Int, isPlaying: Bool) {}
    func clearNowPlaying() { lock.lock(); clearCalls += 1; lock.unlock() }
    func configureRemoteCommands(onPlay: (@Sendable () -> Void)?, onPause: (@Sendable () -> Void)?, onNext: (@Sendable () -> Void)?, onSeekMs: (@Sendable (Int) -> Void)?) {}
}

private final class FakeStreamHandle: BellbirdMusicStreamProtocol, @unchecked Sendable {
    private let lock = NSLock(); private var chunks: [MusicPcmChunk], index = 0, closed = false
    private let throwOnRead: Error?, onChunkIndex: (@Sendable (Int) -> Void)?
    init(chunks: [MusicPcmChunk], throwOnRead: Error? = nil, onChunkIndex: (@Sendable (Int) -> Void)? = nil) {
        self.chunks = chunks; self.throwOnRead = throwOnRead; self.onChunkIndex = onChunkIndex
    }
    func readPcm(maxBytes: Int) throws -> MusicPcmChunk {
        lock.lock(); if closed { lock.unlock(); throw BellbirdEngineError.streamClosed }
        if let err = throwOnRead { lock.unlock(); throw err }
        let idx = index; index += 1; let chunk = chunks.isEmpty ? MusicPcmChunk(data: Data(), isFinal: true) : chunks.removeFirst()
        lock.unlock(); onChunkIndex?(idx); return chunk
    }
    func progress() throws -> MusicProgressSnapshot { MusicProgressSnapshot(stage: .decodingAudio, current: 1, total: 1, emittedSamples: 48_000) }
    func close() { lock.lock(); closed = true; lock.unlock() }
}

private final class FakeStreamEngine: BellbirdEngineProtocol, @unchecked Sendable {
    private let lock = NSLock()
    var generation: UInt64 = 0, openCount = 0, crossfadeCalls = 0, writeWavCalls: [String] = [], fadeInTotalFrames: [UInt32] = []
    var lastCrossfadeInputs: (tailA: Data, headB: Data)?
    var healthResult = PcmHealthSnapshot(frameCount: 48_000, clipCount: 0, hardJumpCount: 0, rmsDb: -12.0, peakAbs: 12_000, isSilent: false, isClipped: false, isHealthy: true)
    var scriptChunks: [MusicPcmChunk] = [], throwOnOpen: Error?, throwOnRead: Error?, isResetting = false
    var onOpen: (@Sendable (Int) -> Void)?, onChunkIndex: (@Sendable (Int) -> Void)?, onResetEngine: (@Sendable () -> Void)?

    func currentGeneration() -> UInt64 { lock.lock(); defer { lock.unlock() }; return generation }
    func currentOpenCount() -> Int { lock.lock(); defer { lock.unlock() }; return openCount }
    func bumpGeneration() { lock.lock(); generation &+= 1; lock.unlock() }
    func initModel(path: String, cacheDir: String) throws { BellbirdLifecycleCoordinator.sync { bumpGeneration() } }
    func resetEngine() throws {
        lock.lock(); isResetting = true; let hook = onResetEngine; lock.unlock()
        defer { lock.lock(); isResetting = false; lock.unlock() }
        hook?(); BellbirdLifecycleCoordinator.sync { bumpGeneration() }
    }
    func modelModality() -> UInt8 { 2 }
    func musicCapabilitiesJson() throws -> String? { nil }
    func recommendedDurationMs() -> UInt32 { 29_440 }
    func resolveDurationMs(requestJson: String) -> UInt32 { 29_440 }
    func openMusicStream(requestJson: String, cancelToken: BellbirdCancelToken?) throws -> any BellbirdMusicStreamProtocol {
        lock.lock(); let resetting = isResetting; openCount += 1; let n = openCount, err = throwOnOpen, rErr = throwOnRead, c = scriptChunks, oh = onOpen, ch = onChunkIndex; lock.unlock()
        if resetting { throw BellbirdEngineError.busy }
        oh?(n); if let err { throw err }; return FakeStreamHandle(chunks: c, throwOnRead: rErr, onChunkIndex: ch)
    }
    func renderToWav(requestJson: String, outWavPath: String, cancelToken: BellbirdCancelToken?, onProgress: (@Sendable (MusicProgressSnapshot) -> Void)?) throws -> MusicRenderOutcome {
        onProgress?(MusicProgressSnapshot(stage: .done, current: 1, total: 1, emittedSamples: 48_000))
        return MusicRenderOutcome(pcmBytesWritten: 192_000, sampleRate: 48_000, durationMs: 1_000, health: healthResult)
    }
    func crossfadePcm16(tailA: Data, headB: Data, maxFrames: UInt32) throws -> Data {
        let cap = min(tailA.count, headB.count, Int(maxFrames) * 4), mixed = blendMid(tailA.suffix(cap), headB.prefix(cap))
        lock.lock(); crossfadeCalls += 1; lastCrossfadeInputs = (tailA, headB); lock.unlock(); return mixed
    }
    func fadeInPcm16(_ pcm: inout Data, startFrame: UInt32, totalFadeFrames: UInt32) throws { lock.lock(); fadeInTotalFrames.append(totalFadeFrames); lock.unlock() }
    func fadeOutPcm16(_ pcm: inout Data, fadeFrames: UInt32) throws {}
    func checkPcmHealth(_ pcm: Data) throws -> PcmHealthSnapshot { lock.lock(); defer { lock.unlock() }; return healthResult }
    func writeWavAtomic(path: String, pcm: Data, sampleRate: UInt32) throws {
        lock.lock(); writeWavCalls.append(path); lock.unlock(); try makeWavData(pcm: pcm, sampleRate: sampleRate).write(to: URL(fileURLWithPath: path))
    }
    func notifyThermalStatus(_ level: AppleThermalLevel) {}
}

private final class OnceFlag: @unchecked Sendable {
    private let lock = NSLock(); private var fired = false
    func take() -> Bool { lock.lock(); defer { lock.unlock() }; if fired { return false }; fired = true; return true }
}

private final class ErrorBox: @unchecked Sendable {
    private let lock = NSLock(); private var err: Error?
    func set(_ e: Error) { lock.lock(); err = e; lock.unlock() }
    func get() -> Error? { lock.lock(); defer { lock.unlock() }; return err }
}

private final class EventRecorder: @unchecked Sendable {
    private let lock = NSLock(); private var envelopes: [AudioHostEventEnvelope] = []
    private var waiters: [(predicate: (AudioHostEvent) -> Bool, exp: XCTestExpectation)] = []
    func record(_ env: AudioHostEventEnvelope) {
        lock.lock(); envelopes.append(env); var fired: [XCTestExpectation] = []
        waiters.removeAll { if $0.predicate(env.event) { fired.append($0.exp); return true }; return false }
        lock.unlock(); fired.forEach { $0.fulfill() }
    }
    func expect(_ test: XCTestCase, _ desc: String, where predicate: @escaping (AudioHostEvent) -> Bool) -> XCTestExpectation {
        let exp = test.expectation(description: desc); lock.lock()
        if envelopes.contains(where: { predicate($0.event) }) { lock.unlock(); exp.fulfill(); return exp }
        waiters.append((predicate, exp)); lock.unlock(); return exp
    }
    func all() -> [AudioHostEventEnvelope] { lock.lock(); defer { lock.unlock() }; return envelopes }
    func maxPos(_ seg: String) -> Int { all().compactMap { if case .position(seg, let ms, _) = $0.event { return ms }; return nil }.max() ?? 0 }
    func countActivated(_ seg: String) -> Int { all().filter { if case .stagedTrackActivated(seg, _, _) = $0.event { return true }; return false }.count }
    func hasArchived(_ seg: String? = nil) -> Bool { all().contains { if case .streamArchived(let s, _, _) = $0.event { return seg == nil || s == seg }; return false } }
}

final class AppleAudioHostTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("bellbird-audio-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }; return dir
    }
    private func makeHost(_ e: FakeStreamEngine = FakeStreamEngine(), _ p: FakeAudioOutputPort = FakeAudioOutputPort(), _ r: EventRecorder = EventRecorder(), np: FakeNowPlayingPort = FakeNowPlayingPort()) -> (FakeStreamEngine, FakeAudioOutputPort, EventRecorder, AppleAudioHost) {
        (e, p, r, AppleAudioHost(engine: e, outputPort: p, nowPlayingPort: np, onEvent: r.record))
    }
    private func drain(_ h: AppleAudioHost, _ p: FakeAudioOutputPort) { h.flushQueuesForTesting(); while p.drainAll() > 0 { h.flushQueuesForTesting() } }
    private func assertNoTmpLeftovers(in dir: URL) throws {
        let leftovers = try FileManager.default.contentsOfDirectory(atPath: dir.path).filter { $0.hasPrefix(".bellbird_archive_") }
        XCTAssertTrue(leftovers.isEmpty, "unexpected archive temp files: \(leftovers)")
    }

    func testSameStreamArchiveFiveConditionsAndCommitHook() throws {
        let dir = try makeTempDir(), c5s = makeSinePcm16(frames: 48_000 * 5), c2s = makeSinePcm16(frames: 48_000 * 2)
        let (e1, p1, r1, h1) = makeHost(), path1 = dir.appendingPathComponent("ok_10s.wav").path
        e1.scriptChunks = [MusicPcmChunk(data: c5s, isFinal: false), MusicPcmChunk(data: c5s, isFinal: false), MusicPcmChunk(data: makeSinePcm16(frames: 48_000 * 15), isFinal: true)]
        let exp1 = r1.expect(self, "archived10s") { if case .streamArchived("s1", _, _) = $0 { return true }; return false }
        h1.playStream(requestJson: "{}", segmentId: "s1", saveWavPath: path1); drain(h1, p1); wait(for: [exp1], timeout: 2.0)
        XCTAssertEqual(e1.openCount, 1); XCTAssertTrue(FileManager.default.fileExists(atPath: path1))
        XCTAssertTrue(e1.writeWavCalls.allSatisfy { $0.contains(".bellbird_archive_") })
        let seqs = r1.all().map(\.seq); XCTAssertEqual(seqs, seqs.sorted()); XCTAssertEqual(Set(seqs).count, seqs.count)

        let (e2, p2, r2, h2) = makeHost(), path2 = dir.appendingPathComponent("ok_half.wav").path
        e2.scriptChunks = [MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: true)]
        let exp2 = r2.expect(self, "archivedHalf") { if case .streamArchived("s2", _, _) = $0 { return true }; return false }
        h2.playStream(requestJson: "{}", segmentId: "s2", saveWavPath: path2); h2.flushQueuesForTesting()
        XCTAssertTrue(p2.completeNextPlayedBack()); XCTAssertTrue(p2.completeNextPlayedBack()); h2.flushQueuesForTesting(); wait(for: [exp2], timeout: 2.0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: path2))

        let (e3, p3, _, h3) = makeHost(), path3 = dir.appendingPathComponent("no_short.wav").path
        e3.scriptChunks = [MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: makeSinePcm16(frames: 48_000 * 8), isFinal: true)]
        h3.playStream(requestJson: "{}", segmentId: "s3", saveWavPath: path3); h3.flushQueuesForTesting()
        XCTAssertTrue(p3.completeNextPlayedBack()); h3.stop(); h3.flushQueuesForTesting(); XCTAssertFalse(FileManager.default.fileExists(atPath: path3))

        for (name, badHealth, bump) in [("no_bad.wav", true, false), ("no_stale.wav", false, true)] {
            let (e, p, _, h) = makeHost(), outPath = dir.appendingPathComponent(name).path
            if badHealth { e.healthResult = PcmHealthSnapshot(frameCount: 48_000, clipCount: 99, hardJumpCount: 0, rmsDb: -120, peakAbs: 0, isSilent: true, isClipped: false, isHealthy: false) }
            if bump { e.onChunkIndex = { if $0 == 1 { e.bumpGeneration() } } }
            e.scriptChunks = [MusicPcmChunk(data: c5s, isFinal: false), MusicPcmChunk(data: c5s, isFinal: true)]; p.autoComplete = true
            h.playStream(requestJson: "{}", segmentId: name, saveWavPath: outPath); h.flushQueuesForTesting(); XCTAssertFalse(FileManager.default.fileExists(atPath: outPath))
        }
        for mode in ["stop", "reset", "hostReset", "seekFail"] {
            let (e, p, r, h) = makeHost(), dst = dir.appendingPathComponent("sentinel_\(mode).wav"), sentinel = Data("KEEP".utf8)
            try sentinel.write(to: dst); e.scriptChunks = [MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: true)]
            let hit = DispatchSemaphore(value: 0), rel = DispatchSemaphore(value: 0)
            h.testBeforeArchiveCommit = { hit.signal(); _ = rel.wait(timeout: .now() + 2.0) }
            h.playStream(requestJson: "{}", segmentId: "hk_\(mode)", saveWavPath: dst.path); h.flushQueuesForTesting()
            XCTAssertTrue(p.completeNextPlayedBack()); XCTAssertTrue(p.completeNextPlayedBack()); XCTAssertEqual(hit.wait(timeout: .now() + 2.0), .success)
            if mode == "stop" { h.stop() } else if mode == "reset" { try e.resetEngine() } else if mode == "hostReset" { try h.resetEngine() } else { p.failNextSchedule = true; h.seek(ms: 0) }
            rel.signal(); h.flushQueuesForTesting(); XCTAssertEqual(try Data(contentsOf: dst), sentinel); XCTAssertFalse(r.hasArchived())
        }
        // Concurrent stop() & cross-host resetEngine() during testDuringArchiveCommit strictly linearize on BellbirdLifecycleCoordinator.
        for crossHost in [false, true] {
            let (ec, pc, rc, hc) = makeHost(), dstC = dir.appendingPathComponent("conc_\(crossHost).wav"), sentC = Data("OLD".utf8)
            try sentC.write(to: dstC); ec.scriptChunks = [MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: true)]
            let hostB = crossHost ? AppleAudioHost(engine: ec, outputPort: FakeAudioOutputPort(), nowPlayingPort: FakeNowPlayingPort()) : nil
            let hit = DispatchSemaphore(value: 0), rel = DispatchSemaphore(value: 0), done = DispatchSemaphore(value: 0)
            hc.testDuringArchiveCommit = { hit.signal(); _ = rel.wait(timeout: .now() + 2.0) }
            let gen0 = hc.playStream(requestJson: "{}", segmentId: "cc", saveWavPath: dstC.path); hc.flushQueuesForTesting()
            XCTAssertTrue(pc.completeNextPlayedBack()); XCTAssertTrue(pc.completeNextPlayedBack()); XCTAssertEqual(hit.wait(timeout: .now() + 2.0), .success)
            DispatchQueue.global().async { if let hostB { try? hostB.resetEngine() } else { hc.stop() }; done.signal() }
            usleep(15_000); rel.signal(); XCTAssertEqual(done.wait(timeout: .now() + 2.0), .success); hc.flushQueuesForTesting(); hostB?.flushQueuesForTesting()
            if crossHost { XCTAssertEqual(ec.currentGeneration(), 1) } else { XCTAssertGreaterThan(hc.currentGeneration, gen0) }
            XCTAssertEqual((try? Data(contentsOf: dstC)) != sentC, rc.hasArchived("cc"))
        }
        // P0(a): concurrent playStream while host.resetEngine() blocks waits for reset completion, binds to new engine generation & archives.
        let (er, pr, rr, hr) = makeHost(), dstR = dir.appendingPathComponent("reset_race.wav")
        let stopOnce = OnceFlag(), stopHit = DispatchSemaphore(value: 0), stopRel = DispatchSemaphore(value: 0)
        let resetHit = DispatchSemaphore(value: 0), resetRel = DispatchSemaphore(value: 0), resetErr = ErrorBox()
        let resetDone = DispatchGroup(), playDone = DispatchSemaphore(value: 0); resetDone.enter()
        er.scriptChunks = [MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: true)]
        hr.playStream(requestJson: "{}", segmentId: "old_s"); hr.flushQueuesForTesting()
        pr.onStop = { if stopOnce.take() { stopHit.signal(); _ = stopRel.wait(timeout: .now() + 2.0) } }
        er.onResetEngine = { resetHit.signal(); _ = resetRel.wait(timeout: .now() + 2.0) }
        DispatchQueue.global().async { do { try hr.resetEngine() } catch { resetErr.set(error) }; resetDone.leave() }
        XCTAssertEqual(stopHit.wait(timeout: .now() + 2.0), .success)
        er.scriptChunks = [MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: true)]
        DispatchQueue.global().async { hr.playStream(requestJson: "{}", segmentId: "new_s", saveWavPath: dstR.path); playDone.signal() }
        usleep(15_000); stopRel.signal()
        XCTAssertEqual(resetHit.wait(timeout: .now() + 2.0), .success); XCTAssertEqual(playDone.wait(timeout: .now() + 2.0), .success)
        usleep(20_000); XCTAssertEqual(er.currentOpenCount(), 1); resetRel.signal()
        XCTAssertEqual(resetDone.wait(timeout: .now() + 2.0), .success); XCTAssertNil(resetErr.get())
        let expR = rr.expect(self, "resetRaceArchived") { if case .streamArchived("new_s", _, _) = $0 { return true }; return false }
        drain(hr, pr); wait(for: [expR], timeout: 2.0); XCTAssertEqual(er.currentOpenCount(), 2); XCTAssertEqual(er.currentGeneration(), 1); XCTAssertTrue(FileManager.default.fileExists(atPath: dstR.path))
        // P1-1: release last host during testBeforeArchiveCommit; wait prep then commit before asserting .tmp cleanup.
        let ed = FakeStreamEngine(), pd = FakeAudioOutputPort(), dstD = dir.appendingPathComponent("deinit_arch.wav")
        ed.scriptChunks = [MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: false), MusicPcmChunk(data: c2s, isFinal: true)]
        let dHit = DispatchSemaphore(value: 0), dRel = DispatchSemaphore(value: 0)
        var hd: AppleAudioHost? = AppleAudioHost(engine: ed, outputPort: pd, nowPlayingPort: FakeNowPlayingPort())
        weak var weakH = hd; let qs = hd!.archiveQueuesForTesting()
        hd?.testBeforeArchiveCommit = { dHit.signal(); _ = dRel.wait(timeout: .now() + 2.0) }
        hd?.playStream(requestJson: "{}", segmentId: "da", saveWavPath: dstD.path); hd?.flushQueuesForTesting()
        XCTAssertTrue(pd.completeNextPlayedBack()); XCTAssertTrue(pd.completeNextPlayedBack()); XCTAssertEqual(dHit.wait(timeout: .now() + 2.0), .success)
        hd = nil; XCTAssertNil(weakH); dRel.signal(); qs.prep.sync {}; qs.commit.sync {}
        XCTAssertFalse(FileManager.default.fileExists(atPath: dstD.path)); try assertNoTmpLeftovers(in: dir)
    }

    func testConsumedNeverTriggersArchiveOrProgress() throws {
        let dir = try makeTempDir(), dst = dir.appendingPathComponent("seek_archive.wav").path
        let (e, p, r, h) = makeHost(), c1s = makeSinePcm16(frames: 48_000)
        e.scriptChunks = [MusicPcmChunk(data: c1s, isFinal: false), MusicPcmChunk(data: c1s, isFinal: true)]
        h.playStream(requestJson: "{}", segmentId: "sk", saveWavPath: dst); h.flushQueuesForTesting()
        h.seek(ms: 0); h.flushQueuesForTesting(); XCTAssertTrue(p.completeNextConsumed()); h.flushQueuesForTesting()
        XCTAssertFalse(FileManager.default.fileExists(atPath: dst)); XCTAssertFalse(r.hasArchived()); XCTAssertEqual(r.maxPos("sk"), 0)
        let exp = r.expect(self, "seekArchived") { if case .streamArchived("sk", _, _) = $0 { return true }; return false }
        drain(h, p); wait(for: [exp], timeout: 2.0); XCTAssertTrue(FileManager.default.fileExists(atPath: dst)); try assertNoTmpLeftovers(in: dir)
    }

    func testZeroMsRelayProgressIsolationShortWavAndStreamEof() throws {
        let dir = try makeTempDir()
        let toneA = makeSinePcm16(frames: 48_000 * 2, frequency: 330), toneB = makeSinePcm16(frames: 48_000 * 2, frequency: 523)
        let toneShort = makeSinePcm16(frames: 24_000, frequency: 660), tone08 = makeSinePcm16(frames: 38_400, frequency: 440)
        let wavA = dir.appendingPathComponent("a.wav"), wavB = dir.appendingPathComponent("b.wav")
        let wavShortB = dir.appendingPathComponent("short_b.wav"), wav08 = dir.appendingPathComponent("s08.wav")
        try makeWavData(pcm: toneA, extraChunk: true).write(to: wavA); try makeWavData(pcm: toneB).write(to: wavB)
        try makeWavData(pcm: toneShort).write(to: wavShortB); try makeWavData(pcm: tone08).write(to: wav08)

        let (e1, p1, r1, h1) = makeHost()
        try h1.playWavFile(url: wavA, segmentId: "la", transitionStyle: .albumBreathingGap)
        try h1.stageNextWav(url: wavShortB, segmentId: "sb", transitionStyle: .harmonicSoftBlend)
        XCTAssertEqual(e1.fadeInTotalFrames.first, UInt32(AppleAudioHost.albumHeadFadeFrames))
        while p1.completeNextPlayedBack() {}; XCTAssertTrue(p1.completeNextConsumed()); h1.flushQueuesForTesting()
        XCTAssertGreaterThan(p1.pendingCount(mode: .playedBack), 0); XCTAssertGreaterThan(p1.pendingCount(mode: .consumed), 0)
        drain(h1, p1); XCTAssertEqual(p1.scheduledBytes, (96_000 + 24_000 - 24_000) * 4); XCTAssertEqual(e1.crossfadeCalls, 1)
        XCTAssertLessThanOrEqual(r1.maxPos("sb"), 500)

        let (e2, p2, r2, h2) = makeHost()
        try h2.playWavFile(url: wavA, segmentId: "ga", transitionStyle: .harmonicSoftBlend)
        XCTAssertEqual(e2.fadeInTotalFrames.first, UInt32(AppleAudioHost.harmonicHeadFadeFrames))
        try h2.stageNextWav(url: wavB, segmentId: "gb", transitionStyle: .albumBreathingGap)
        drain(h2, p2); XCTAssertLessThanOrEqual(r2.maxPos("gb"), 2_000)

        let (_, p3, _, h3) = makeHost()
        try h3.playWavFile(url: wav08, segmentId: "sa", transitionStyle: .albumBreathingGap)
        XCTAssertGreaterThan(p3.pendingCount(mode: .consumed), 0)
        try h3.stageNextWav(url: wav08, segmentId: "sb2", transitionStyle: .harmonicSoftBlend)
        drain(h3, p3); XCTAssertEqual(p3.scheduledBytes, (38_400 + 38_400 - 28_800) * 4)

        let (e4, p4, r4, h4) = makeHost()
        e4.scriptChunks = [MusicPcmChunk(data: tone08, isFinal: false), MusicPcmChunk(data: tone08, isFinal: true)]
        let exp4 = r4.expect(self, "streamB") { if case .stagedTrackActivated("stream_b", _, _) = $0 { return true }; return false }
        h4.playStream(requestJson: "{}", segmentId: "stream_a"); h4.flushQueuesForTesting()
        XCTAssertTrue(p4.completeNextPlayedBack()); XCTAssertTrue(p4.completeNextConsumed()); h4.flushQueuesForTesting()
        let pendingBefore = p4.pendingCount()
        try h4.stageNextWav(url: wav08, segmentId: "stream_b", transitionStyle: .harmonicSoftBlend)
        XCTAssertGreaterThan(p4.pendingCount(), pendingBefore); drain(h4, p4); wait(for: [exp4], timeout: 2.0)

        // Native-style 0-byte EOF: .harmonicSoftBlend verifies real crossfade inputs & mixed output order; .albumBreathingGap verifies exact 28,800-frame zero gap.
        let nativeChunk = makeSinePcm16(frames: 9_600, frequency: 330)
        for style in [RadioTransitionStyle.harmonicSoftBlend, .albumBreathingGap] {
            let (e5, p5, r5, h5) = makeHost(), hit = DispatchSemaphore(value: 0), rel = DispatchSemaphore(value: 0)
            e5.scriptChunks = (0..<4).map { _ in MusicPcmChunk(data: nativeChunk, isFinal: false) } + [MusicPcmChunk(data: Data(), isFinal: true)]
            e5.onChunkIndex = { if $0 == 3 { hit.signal(); _ = rel.wait(timeout: .now() + 2.0) } }
            let exp5 = r5.expect(self, "eof_\(style)") { if case .stagedTrackActivated("nb", _, style) = $0 { return true }; return false }
            h5.playStream(requestJson: "{}", segmentId: "na"); XCTAssertEqual(hit.wait(timeout: .now() + 2.0), .success)
            try h5.stageNextWav(url: wav08, segmentId: "nb", transitionStyle: style); rel.signal()
            drain(h5, p5); wait(for: [exp5], timeout: 2.0); XCTAssertLessThanOrEqual(r5.maxPos("nb"), 800)
            let rec = p5.recordedChunks(), allPcm = rec.reduce(into: Data()) { $0.append($1) }
            if style == .harmonicSoftBlend {
                XCTAssertEqual(e5.crossfadeCalls, 1)
                let inputs = try XCTUnwrap(e5.lastCrossfadeInputs), expectedMixed = blendMid(inputs.tailA, inputs.headB)
                XCTAssertEqual(inputs.tailA, nativeChunk + nativeChunk); XCTAssertEqual(inputs.headB, tone08.prefix(inputs.tailA.count))
                XCTAssertEqual(rec[0].suffix(32), nativeChunk.suffix(32)); XCTAssertEqual(rec[1].suffix(32), nativeChunk.suffix(32))
                XCTAssertEqual(allPcm, nativeChunk + nativeChunk + expectedMixed + tone08.dropFirst(expectedMixed.count))
            } else {
                let gap = Data(count: AppleAudioHost.albumGapFrames * 4)
                let gapRange = try XCTUnwrap(allPcm.range(of: gap))
                XCTAssertEqual(gapRange.lowerBound, 4 * nativeChunk.count)
                XCTAssertEqual(allPcm[gapRange.upperBound...], tone08)
            }
        }
        // P1-2: late stageNextWav(B) during testBeforeScheduleTail must not interleave inside A tail.
        let (_, p6, _, h6) = makeHost(), tHit = DispatchSemaphore(value: 0), tRel = DispatchSemaphore(value: 0), sDone = DispatchSemaphore(value: 0)
        h6.testBeforeScheduleTail = { tHit.signal(); _ = tRel.wait(timeout: .now() + 2.0) }
        try h6.playWavFile(url: wavA, segmentId: "ta"); while p6.completeNextPlayedBack() {}; XCTAssertTrue(p6.completeNextConsumed())
        XCTAssertEqual(tHit.wait(timeout: .now() + 2.0), .success)
        DispatchQueue.global().async { try? h6.stageNextWav(url: wav08, segmentId: "tb", transitionStyle: .albumBreathingGap); sDone.signal() }
        XCTAssertEqual(sDone.wait(timeout: .now() + 2.0), .success); tRel.signal(); drain(h6, p6)
        let full6 = p6.recordedChunks().reduce(into: Data()) { $0.append($1) }, gap6 = Data(count: AppleAudioHost.albumGapFrames * 4)
        XCTAssertEqual(full6, toneA + gap6 + tone08)
    }

    func testPausedRelayResumeAndDspSlotReplacement() throws {
        let dir = try makeTempDir()
        let wavA = dir.appendingPathComponent("pa.wav"), wavB = dir.appendingPathComponent("pb.wav"), wavC = dir.appendingPathComponent("pc.wav")
        try makeWavData(pcm: makeSinePcm16(frames: 48_000 * 2, frequency: 330)).write(to: wavA)
        try makeWavData(pcm: makeSinePcm16(frames: 48_000, frequency: 440)).write(to: wavB)
        try makeWavData(pcm: makeSinePcm16(frames: 48_000, frequency: 660)).write(to: wavC)

        let (_, p1, r1, h1) = makeHost()
        try h1.playWavFile(url: wavA, segmentId: "pa"); try h1.stageNextWav(url: wavB, segmentId: "pb", transitionStyle: .harmonicSoftBlend)
        h1.pause(); XCTAssertTrue(p1.completeNextConsumed()); while p1.completeNextPlayedBack() {}; h1.flushQueuesForTesting()
        XCTAssertEqual(h1.currentState, .paused)
        let expB = r1.expect(self, "pb") { if case .stagedTrackActivated("pb", _, _) = $0 { return true }; return false }
        h1.resume(); drain(h1, p1); XCTAssertEqual(p1.resumeCalls, 1); wait(for: [expB], timeout: 2.0)

        let (_, p2, r2, h2) = makeHost()
        try h2.playWavFile(url: wavA, segmentId: "ra"); try h2.stageNextWav(url: wavB, segmentId: "rb", transitionStyle: .harmonicSoftBlend)
        let repOnce = OnceFlag(); h2.testDuringRelayDsp = { if repOnce.take() { try? h2.stageNextWav(url: wavC, segmentId: "rc", transitionStyle: .harmonicSoftBlend) } }
        let expC = r2.expect(self, "rc") { if case .stagedTrackActivated("rc", _, _) = $0 { return true }; return false }
        drain(h2, p2); wait(for: [expC], timeout: 2.0); XCTAssertEqual(r2.countActivated("rb"), 0)

        let (_, p3, r3, h3) = makeHost()
        try h3.playWavFile(url: wavA, segmentId: "pa2"); try h3.stageNextWav(url: wavB, segmentId: "pb2", transitionStyle: .harmonicSoftBlend)
        while p3.completeNextPlayedBack() {}; XCTAssertTrue(p3.completeNextConsumed()); h3.flushQueuesForTesting()
        h3.pause(); while p3.completeNextPlayedBack() {}; h3.flushQueuesForTesting()
        XCTAssertEqual(h3.currentState, .paused); XCTAssertEqual(r3.countActivated("pb2"), 0)
        h3.resume(); h3.flushQueuesForTesting(); XCTAssertEqual(p3.resumeCalls, 1); XCTAssertEqual(r3.countActivated("pb2"), 1)

        // P1-3(a)&(b): pause or replace B with C inside testDuringRelayDsp on the tail-end late-staged branch.
        for replace in [false, true] {
            let (_, p, r, h) = makeHost(), once = OnceFlag()
            try h.playWavFile(url: wavA, segmentId: "pt"); while p.completeNextPlayedBack() {}; XCTAssertTrue(p.completeNextConsumed()); h.flushQueuesForTesting()
            h.pause(); try h.stageNextWav(url: wavB, segmentId: "pb3", transitionStyle: .albumBreathingGap)
            while p.completeNextPlayedBack() {}; h.flushQueuesForTesting(); XCTAssertEqual(h.currentState, .paused)
            h.testDuringRelayDsp = { if once.take() { if replace { try? h.stageNextWav(url: wavC, segmentId: "pc3", transitionStyle: .albumBreathingGap) } else { h.pause() } } }
            h.resume(); h.flushQueuesForTesting()
            if replace {
                XCTAssertEqual(r.countActivated("pb3"), 0); XCTAssertEqual(r.countActivated("pc3"), 1)
            } else {
                XCTAssertEqual(h.currentState, .paused); XCTAssertEqual(r.countActivated("pb3"), 0)
                h.resume(); h.flushQueuesForTesting(); XCTAssertEqual(r.countActivated("pb3"), 1)
            }
            XCTAssertFalse(r.all().contains { if case .stateChanged(.idle, nil) = $0.event { return true }; return false })
        }
    }

    func testExplicitCancelAndPortErrorCleanup() throws {
        let dir = try makeTempDir(), wav = dir.appendingPathComponent("err.wav")
        try makeWavData(pcm: makeSinePcm16(frames: 48_000 * 2)).write(to: wav)
        for onOpen in [true, false] {
            let np = FakeNowPlayingPort(), (e, _, r, h) = makeHost(np: np)
            if onOpen { e.throwOnOpen = BellbirdEngineError.cancelled } else { e.throwOnRead = BellbirdEngineError.cancelled }
            let idleExp = r.expect(self, "cx_\(onOpen)") { if case .stateChanged(.idle, nil) = $0 { return true }; return false }
            h.playStream(requestJson: "{}", segmentId: "cx"); h.flushQueuesForTesting(); wait(for: [idleExp], timeout: 2.0)
            XCTAssertEqual(h.currentState, .idle); XCTAssertGreaterThanOrEqual(np.clearCalls, 1)
            XCTAssertFalse(r.all().contains { if case .failed = $0.event { return true }; return false })
        }
        let np2 = FakeNowPlayingPort(), (_, p2, r2, h2) = makeHost(np: np2)
        try h2.playWavFile(url: wav, segmentId: "re"); h2.pause()
        let genBefore = h2.currentGeneration, stopsBefore = p2.stopCalls; p2.failNextResume = true
        let errExp2 = r2.expect(self, "resumeErr") { if case .failed("re", _) = $0 { return true }; return false }
        h2.resume(); h2.flushQueuesForTesting(); wait(for: [errExp2], timeout: 2.0)
        XCTAssertEqual(h2.currentState, .error); XCTAssertGreaterThan(h2.currentGeneration, genBefore)
        XCTAssertGreaterThan(p2.stopCalls, stopsBefore); XCTAssertGreaterThanOrEqual(np2.clearCalls, 1)

        let np3 = FakeNowPlayingPort(), (_, p3, r3, h3) = makeHost(np: np3); p3.failScheduleOnCall = 2
        let errExp3 = r3.expect(self, "schedErr") { if case .failed("se", _) = $0 { return true }; return false }
        try h3.playWavFile(url: wav, segmentId: "se"); h3.flushQueuesForTesting(); wait(for: [errExp3], timeout: 2.0)
        XCTAssertEqual(h3.currentState, .error); XCTAssertGreaterThanOrEqual(np3.clearCalls, 1)

        let (_, p4, _, h4) = makeHost()
        try h4.playWavFile(url: wav, segmentId: "cb"); let stops4 = p4.stopCalls
        p4.failScheduleOnCall = p4.scheduleCount() + 1; while p4.completeNextPlayedBack() {}; XCTAssertTrue(p4.completeNextConsumed())
        h4.flushQueuesForTesting(); XCTAssertEqual(h4.currentState, .error); XCTAssertGreaterThan(p4.stopCalls, stops4)

        let (e5, _, r5, h5) = makeHost(), hit = DispatchSemaphore(value: 0), rel = DispatchSemaphore(value: 0)
        e5.scriptChunks = [MusicPcmChunk(data: makeSinePcm16(frames: 9_600), isFinal: false), MusicPcmChunk(data: Data(), isFinal: true)]
        e5.onChunkIndex = { _ in hit.signal(); _ = rel.wait(timeout: .now() + 2.0) }
        h5.playStream(requestJson: "{}", segmentId: "st"); XCTAssertEqual(hit.wait(timeout: .now() + 2.0), .success)
        h5.stop(); rel.signal(); h5.flushQueuesForTesting()
        let evs = r5.all(), idleIdx = evs.firstIndex { if case .stateChanged(.idle, nil) = $0.event { return true }; return false }
        XCTAssertNotNil(idleIdx)
        if let idx = idleIdx { XCTAssertFalse(evs[(idx + 1)...].contains { if case .progress("st", _) = $0.event { return true }; return false }) }
    }

    func testWavRejectionsInterruptionAutoResumeAndAsyncRender() throws {
        let dir = try makeTempDir(), wav = dir.appendingPathComponent("ok.wav")
        try makeWavData(pcm: makeSinePcm16(frames: 48_000)).write(to: wav)
        let link = dir.appendingPathComponent("link.wav"), big = dir.appendingPathComponent("big.wav")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: wav)
        FileManager.default.createFile(atPath: big.path, contents: nil)
        let fh = try FileHandle(forWritingTo: big); try fh.truncate(atOffset: UInt64(AppleAudioHost.maxWavFileBytes + 64)); try fh.close()

        let (_, p, r, h) = makeHost()
        XCTAssertThrowsError(try h.playWavFile(url: link, segmentId: "lk")) { XCTAssertEqual($0 as? AudioHostError, .symlinkNotAllowed(link.path)) }
        XCTAssertThrowsError(try h.playWavFile(url: big, segmentId: "bg")) { if case .fileTooLarge = $0 as? AudioHostError {} else { XCTFail("\($0)") } }
        try h.playWavFile(url: wav, segmentId: "int")
        p.triggerInterruption(.began); h.flushQueuesForTesting(); XCTAssertEqual(h.currentState, .paused)
        p.triggerInterruption(.ended(shouldResume: true)); h.flushQueuesForTesting()
        XCTAssertEqual(h.currentState, .playing); XCTAssertEqual(p.resumeCalls, 1)
        let outUrl = dir.appendingPathComponent("render.wav")
        let renderExp = r.expect(self, "renderNil") { if case .renderedToWav(let u, _) = $0, u == outUrl { return true }; return false }
        h.renderToWavAsync(requestJson: "{}", outUrl: outUrl, completion: nil); h.flushQueuesForTesting(); wait(for: [renderExp], timeout: 2.0)
    }

    #if canImport(BellbirdEngine)
    func testNativeBridgeAudioHostTransitionsEndToEnd() throws {
        let dir = try makeTempDir(), client = BellbirdEngineClient()
        let toneA = makeSinePcm16(frames: 48_000 * 2, frequency: 330), toneB = makeSinePcm16(frames: 48_000 * 2, frequency: 523.25)
        let wavA = dir.appendingPathComponent("nat_a.wav"), wavB = dir.appendingPathComponent("nat_b.wav")
        try client.writeWavAtomic(path: wavA.path, pcm: toneA, sampleRate: 48_000); try client.writeWavAtomic(path: wavB.path, pcm: toneB, sampleRate: 48_000)
        XCTAssertTrue(try client.checkPcmHealth(toneA).isHealthy)
        let p = FakeAudioOutputPort(), r = EventRecorder()
        let h = AppleAudioHost(engine: client, outputPort: p, nowPlayingPort: FakeNowPlayingPort(), onEvent: r.record)
        try h.playWavFile(url: wavA, segmentId: "nat_a", transitionStyle: .albumBreathingGap, title: "Native A")
        try h.stageNextWav(url: wavB, segmentId: "nat_b", transitionStyle: .harmonicSoftBlend, title: "Native B")
        let exp = r.expect(self, "nativeRelay") { if case .stagedTrackActivated("nat_b", _, .harmonicSoftBlend) = $0 { return true }; return false }
        while p.completeNextPlayedBack() {}; XCTAssertTrue(p.completeNextConsumed())
        h.flushQueuesForTesting(); wait(for: [exp], timeout: 2.0)
        XCTAssertLessThan(p.scheduledBytes, toneA.count + toneB.count); h.stop()
    }
    #endif
}
