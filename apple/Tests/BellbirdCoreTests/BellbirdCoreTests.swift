import Foundation
import XCTest
@testable import BellbirdCore
#if BELLBIRD_REQUIRE_NATIVE_BRIDGE && !canImport(BellbirdEngine)
#error("BELLBIRD_REQUIRE_NATIVE_BRIDGE is set but BellbirdEngine XCFramework was not imported")
#endif

private final class FakeMusicStream: BellbirdMusicStreamProtocol, @unchecked Sendable {
    private let lock = NSLock()
    private var chunks: [MusicPcmChunk]
    private var closed = false
    init(chunks: [MusicPcmChunk]) { self.chunks = chunks }
    func readPcm(maxBytes: Int) throws -> MusicPcmChunk {
        lock.lock(); defer { lock.unlock() }
        if closed { throw BellbirdEngineError.streamClosed }
        return chunks.isEmpty ? MusicPcmChunk(data: Data(), isFinal: true) : chunks.removeFirst()
    }
    func progress() throws -> MusicProgressSnapshot { MusicProgressSnapshot(stage: .renderingFlow, current: 2, total: 4, emittedSamples: 48_000) }
    func close() { lock.lock(); closed = true; lock.unlock() }
}

private final class FakeEngine: BellbirdEngineProtocol, @unchecked Sendable {
    private let queue = DispatchQueue(label: "io.bellbird.test.fake")
    private let lock = NSLock()
    private var generation: UInt64 = 0, activeCalls = 0
    private(set) var maxConcurrentCalls = 0
    private(set) var lastThermal: AppleThermalLevel?

    func currentGeneration() -> UInt64 { lock.lock(); defer { lock.unlock() }; return generation }
    private func bump() { lock.lock(); generation &+= 1; lock.unlock() }
    private func serialized<T>(_ body: () throws -> T) rethrows -> T {
        try queue.sync {
            lock.lock(); activeCalls += 1; maxConcurrentCalls = max(maxConcurrentCalls, activeCalls); lock.unlock()
            defer { lock.lock(); activeCalls -= 1; lock.unlock() }
            return try body()
        }
    }

    func initModel(path: String, cacheDir: String) throws { bump(); serialized { Thread.sleep(forTimeInterval: 0.005) } }
    func resetEngine() throws { bump(); serialized {} }
    func modelModality() -> UInt8 { 2 }
    func musicCapabilitiesJson() throws -> String? { nil }
    func recommendedDurationMs() -> UInt32 { 29_440 }
    func resolveDurationMs(requestJson: String) -> UInt32 { 29_440 }
    func openMusicStream(requestJson: String, cancelToken: BellbirdCancelToken?) throws -> any BellbirdMusicStreamProtocol {
        try serialized {
            if cancelToken?.isCancelled == true { throw BellbirdEngineError.cancelled }
            return FakeMusicStream(chunks: [MusicPcmChunk(data: Data(repeating: 1, count: 16), isFinal: false), MusicPcmChunk(data: Data(repeating: 2, count: 16), isFinal: true)])
        }
    }
    func renderToWav(requestJson: String, outWavPath: String, cancelToken: BellbirdCancelToken?, onProgress: (@Sendable (MusicProgressSnapshot) -> Void)?) throws -> MusicRenderOutcome {
        try serialized {
            if cancelToken?.isCancelled == true { throw BellbirdEngineError.cancelled }
            onProgress?(MusicProgressSnapshot(stage: .done, current: 1, total: 1, emittedSamples: 48_000))
            return MusicRenderOutcome(pcmBytesWritten: 192_000, sampleRate: 48_000, durationMs: 1_000, health: PcmHealthSnapshot(frameCount: 48_000, clipCount: 0, hardJumpCount: 0, rmsDb: -12.0, peakAbs: 12_000, isSilent: false, isClipped: false, isHealthy: true))
        }
    }
    func crossfadePcm16(tailA: Data, headB: Data, maxFrames: UInt32) throws -> Data { tailA }
    func fadeInPcm16(_ pcm: inout Data, startFrame: UInt32, totalFadeFrames: UInt32) throws {}
    func fadeOutPcm16(_ pcm: inout Data, fadeFrames: UInt32) throws {}
    func checkPcmHealth(_ pcm: Data) throws -> PcmHealthSnapshot {
        PcmHealthSnapshot(frameCount: UInt64(pcm.count / 4), clipCount: 0, hardJumpCount: 0, rmsDb: -14.0, peakAbs: 10_000, isSilent: false, isClipped: false, isHealthy: true)
    }
    func writeWavAtomic(path: String, pcm: Data, sampleRate: UInt32) throws {}
    func notifyThermalStatus(_ level: AppleThermalLevel) { lock.lock(); lastThermal = level; lock.unlock() }
}

final class BellbirdCoreTests: XCTestCase {
    func testFakeEngineGenerationSerializationAndCancel() throws {
        let engine = FakeEngine()
        XCTAssertEqual(engine.currentGeneration(), 0)
        try engine.initModel(path: "model", cacheDir: "cache")
        let group = DispatchGroup()
        for _ in 0..<8 {
            group.enter()
            DispatchQueue.global().async { try? engine.initModel(path: "m", cacheDir: "c"); group.leave() }
        }
        group.wait()
        XCTAssertEqual(engine.currentGeneration(), 9)
        XCTAssertEqual(engine.maxConcurrentCalls, 1)

        let cancel = BellbirdCancelToken()
        cancel.cancel()
        XCTAssertTrue(cancel.isCancelled)
        XCTAssertThrowsError(try engine.openMusicStream(requestJson: "{}", cancelToken: cancel)) {
            XCTAssertEqual($0 as? BellbirdEngineError, .cancelled)
        }
        try engine.resetEngine()
        XCTAssertEqual(engine.currentGeneration(), 10)
    }

    func testMusicCapabilitiesDecodesSnakeCaseJson() throws {
        let json = #"{"capacity":3072,"window_frames":256,"window_overlap_frames":16,"window_stride_frames":240,"recommended_segment_ms":29440,"max_duration_ms":115840,"prompt_max_tokens":256,"lyrics_max_tokens":384,"text_budget_tokens":510,"short_dit_text_budget_tokens":126,"uses_npu_decoder":true,"supports_intra_song_streaming":true}"#
        XCTAssertEqual(try MusicCapabilities.decode(from: json), .defaultAllNpu)
    }

    func testPromptCompilerDeterministicJsonAndLocaleFiltering() throws {
        let station = FmStation.byId("lofi_piano")
        let instPlan = try MusicPromptCompiler.compile(station: station, seed: 42, renderMode: .balanced)
        let json1 = try instPlan.toRequestJson()
        XCTAssertEqual(json1, try instPlan.toRequestJson())
        XCTAssertFalse(instPlan.isVocal)
        XCTAssertTrue(instPlan.compiledCaption.hasSuffix("instrumental"))
        let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json1.utf8)) as? [String: Any])
        XCTAssertEqual(obj["quality_profile"] as? String, "balanced")
        XCTAssertEqual(obj["bpm"] as? Int, 84)
        XCTAssertEqual((obj["seed"] as? NSNumber)?.uint64Value, 42)
        XCTAssertEqual(obj["continue_rolling"] as? Bool, false)
        XCTAssertNil(obj["max_duration_secs"])

        let userCjk = LyricDraft(id: "user_zh", title: "自定义", text: "[verse]\n晚风吹过街角", languageTag: "zh-CN", isBuiltIn: false, inRadioPool: true)
        XCTAssertEqual(MusicPromptCompiler.filterRadioPoolDrafts(LyricDraft.builtInSamples + [userCjk], localeIdentifier: "en-US").map(\.id), ["lyric_builtin_twilight_hum", "user_zh"])
        XCTAssertEqual(MusicPromptCompiler.filterRadioPoolDrafts(LyricDraft.builtInSamples + [userCjk], localeIdentifier: "zh-CN").count, 4)

        let blocked = try MusicPromptCompiler.compile(station: station, seed: 7, lyrics: "[verse]\n末班车开过长街", isBuiltInLyric: true, explicitlySelectedLyric: false, localeIdentifier: "en-US")
        XCTAssertFalse(blocked.isVocal)

        let vocal = try MusicPromptCompiler.compile(station: FmStation(id: "c", name: "C", frequencyMhz: 90.0, caption: "soft piano, instrumental", bpm: 90, keyscale: "C major"), seed: 9, lyrics: "[verse]\nSoft light on the floor", lyricId: "l1", explicitlySelectedLyric: true)
        XCTAssertTrue(vocal.isVocal)
        XCTAssertFalse(vocal.compiledCaption.lowercased().contains("instrumental"))
        XCTAssertNotNil(vocal.maxDurationSecs)

        let decodedStation = try JSONDecoder().decode(FmStation.self, from: Data(#"{"id":"x","name":"X","frequencyMhz":99.0,"caption":"piano","bpm":999,"keyscale":"C major"}"#.utf8))
        XCTAssertEqual(decodedStation.bpm, 240)
        XCTAssertThrowsError(try MusicPromptCompiler.compile(station: station, seed: 1, bpmOverride: 0))
        XCTAssertThrowsError(try MusicPromptCompiler.compile(station: station, seed: 1, lyrics: String(repeating: "a", count: 70_000)))
    }

    func testEndlessRadioSchedulerInvariants() {
        XCTAssertEqual(FmStation.defaultStations.count, 7)
        XCTAssertEqual(AppleThermalLevel.serious.rawValue, 2)
        XCTAssertEqual(AppleThermalLevel.serious.cAbiLevel, 2)
        XCTAssertEqual(AppleThermalLevel.critical.rawValue, 3)
        XCTAssertEqual(AppleThermalLevel.critical.cAbiLevel, 4)
        XCTAssertEqual(EndlessRadioScheduler.computeFreshProbability(totalStationPoolCount: 0, thermalLevel: .nominal, consecutiveReplayCount: 0), 1.0)
        XCTAssertEqual(EndlessRadioScheduler.computeFreshProbability(totalStationPoolCount: 1, thermalLevel: .nominal, consecutiveReplayCount: 0), 1.0)
        XCTAssertEqual(EndlessRadioScheduler.computeFreshProbability(totalStationPoolCount: 8, thermalLevel: .nominal, consecutiveReplayCount: 0), 0.35)
        XCTAssertEqual(EndlessRadioScheduler.computeFreshProbability(totalStationPoolCount: 8, thermalLevel: .serious, consecutiveReplayCount: 0), 0.0)
        XCTAssertEqual(EndlessRadioScheduler.computeFreshProbability(totalStationPoolCount: 8, thermalLevel: .critical, consecutiveReplayCount: 0), 0.0)

        let now: Int64 = 10_000_000
        let fav = RadioCatalogTrack(id: "f1", canonicalId: "cf1", source: .favorite, presetId: "lofi_piano", seed: 1, createdAtMs: now, lastAccessedAtMs: now)
        let cached = RadioCatalogTrack(id: "c1", canonicalId: "cc1", source: .cached, presetId: "lofi_piano", seed: 2, createdAtMs: now, lastAccessedAtMs: now)
        XCTAssertGreaterThan(EndlessRadioScheduler.replayWeight(for: fav, nowMs: now), EndlessRadioScheduler.replayWeight(for: cached, nowMs: now) * 2.9)

        let catalog = [fav, cached]
        XCTAssertEqual(EndlessRadioScheduler.filterEligibleCandidates(catalog: catalog, presetId: "lofi_piano", wantVocal: false, recentCanonicalIds: ["cf1"], thermalLevel: .nominal).map(\.id), ["c1"])

        let sched = EndlessRadioScheduler(nextRandom01: { 0.5 })
        let pause = sched.evaluateRunway(context: RadioSchedulerContext(presetId: "lofi_piano", thermalLevel: .critical), catalog: [], runway: RadioRunwaySnapshot(safeRunwayMs: 0, interludeCount: 0, thermalLevel: .critical))
        XCTAssertEqual(pause.directive, .pauseCooldown)
        XCTAssertTrue(pause.shouldSleepEngine)

        let sleep = sched.evaluateRunway(context: RadioSchedulerContext(presetId: "lofi_piano", thermalLevel: .nominal), catalog: catalog, runway: RadioRunwaySnapshot(safeRunwayMs: 100_000, interludeCount: 2))
        XCTAssertEqual(sleep.directive, .sleepCool)
        XCTAssertTrue(sleep.shouldSleepEngine)

        let tight = sched.evaluateRunway(context: RadioSchedulerContext(presetId: "lofi_piano", thermalLevel: .nominal), catalog: [], runway: RadioRunwaySnapshot(safeRunwayMs: 10_000, interludeCount: 0, cacheTrackCount: 24, cacheBytes: EndlessRadioScheduler.defaultMaxCacheBytes))
        XCTAssertFalse(tight.shouldBuildInterlude)
        XCTAssertEqual(sched.evaluateRunway(context: RadioSchedulerContext(presetId: "lofi_piano", wantVocal: true, consecutiveFreshCount: 1), catalog: catalog, runway: RadioRunwaySnapshot(safeRunwayMs: 60_000, interludeCount: 2)).slot?.source, .favorite)

        let cid = computeCanonicalTrackId(presetId: "lofi_piano", seed: 42, lyricId: nil)
        XCTAssertTrue(cid.hasPrefix("cid_") && cid.count == 20)
    }

    #if canImport(BellbirdEngine)
    func testNativeBridgeDspAndAtomicWav() throws {
        let client = BellbirdEngineClient()
        var sineBytes = [UInt8](); sineBytes.reserveCapacity(4800 * 4)
        for i in 0..<4800 {
            let v = Int16((sin(2.0 * .pi * 440.0 * Double(i) / 48_000.0) * 0.4 * 32767.0).rounded())
            sineBytes.append(contentsOf: [UInt8(truncatingIfNeeded: v), UInt8(truncatingIfNeeded: v >> 8), UInt8(truncatingIfNeeded: v), UInt8(truncatingIfNeeded: v >> 8)])
        }
        let sine = Data(sineBytes)
        let health = try client.checkPcmHealth(sine)
        XCTAssertTrue(health.isHealthy && !health.isSilent && !health.isClipped)
        XCTAssertTrue(try client.checkPcmHealth(Data(count: 4800 * 4)).isSilent)
        let clipFrame: [UInt8] = [0xFF, 0x7F, 0xFF, 0x7F]
        XCTAssertTrue(try client.checkPcmHealth(Data(Array(repeating: clipFrame, count: 4800).joined())).isClipped)

        XCTAssertEqual(try client.crossfadePcm16(tailA: sine, headB: sine, maxFrames: 2400).count, 2400 * 4)
        var faded = sine
        try client.fadeInPcm16(&faded, startFrame: 0, totalFadeFrames: 1200)
        try client.fadeOutPcm16(&faded, fadeFrames: 1200)
        XCTAssertEqual(faded.count, sine.count)

        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("bellbird-core-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let wavPath = tmpDir.appendingPathComponent("tone.wav").path
        try client.writeWavAtomic(path: wavPath, pcm: sine, sampleRate: 48_000)
        let wavData = try Data(contentsOf: URL(fileURLWithPath: wavPath))
        XCTAssertEqual(wavData.count, 44 + sine.count)
        XCTAssertEqual(String(decoding: wavData.prefix(4), as: UTF8.self), "RIFF")
        let linkPath = tmpDir.appendingPathComponent("link.wav").path
        try FileManager.default.createSymbolicLink(atPath: linkPath, withDestinationPath: wavPath)
        XCTAssertThrowsError(try client.writeWavAtomic(path: linkPath, pcm: sine, sampleRate: 48_000))
    }
    #endif
}
