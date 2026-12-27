import Foundation
import XCTest
@testable import BellbirdCore

private func makeMinimalWav(totalBytes: Int = 256, fill: UInt8 = 0x11) -> Data {
    let size = max(48, (totalBytes / 4) * 4)
    var data = Data(count: 44)
    data.append(Data(repeating: fill, count: size - 44))
    func put(_ s: String, at o: Int) { data.replaceSubrange(o..<(o + 4), with: s.utf8) }
    func u32(_ v: UInt32, at o: Int) { for i in 0..<4 { data[o + i] = UInt8(truncatingIfNeeded: v >> (i * 8)) } }
    put("RIFF", at: 0)
    u32(UInt32(size - 8), at: 4)
    put("WAVE", at: 8)
    put("fmt ", at: 12)
    u32(16, at: 16)
    data[20] = 1
    data[22] = 2
    u32(48_000, at: 24)
    u32(192_000, at: 28)
    data[32] = 4
    data[34] = 16
    put("data", at: 36)
    u32(UInt32(size - 44), at: 40)
    return data
}

private func makeCached(id: String, stationId: String = "lofi_piano", seed: UInt64 = 1, createdAtMs: Int64 = 1_000, lastAccessedAtMs: Int64? = nil, prompt: String = "warm piano", lyrics: String = "", lyricId: String? = nil, stats: RadioTrackStats = .empty) -> CachedTrack {
    CachedTrack(id: id, title: "Title \(id)", prompt: prompt, lyrics: lyrics, bpm: 88, keyscale: "C minor", durationMs: 12_000, seed: seed, renderMode: .studio, stationId: stationId, lyricId: lyricId, createdAtMs: createdAtMs, lastAccessedAtMs: lastAccessedAtMs ?? createdAtMs, stats: stats)
}

final class AppleTrackStoreTests: XCTestCase {
    private var tempRoot: URL!
    override func setUpWithError() throws {
        try super.setUpWithError()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("bb_store_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        tempRoot = url
    }
    override func tearDownWithError() throws {
        if let tempRoot { try? FileManager.default.removeItem(at: tempRoot) }
        try super.tearDownWithError()
    }
    private func writeWav(_ name: String = "src.wav", bytes: Int = 256, fill: UInt8 = 0x22) throws -> URL {
        let url = tempRoot.appendingPathComponent(name)
        try makeMinimalWav(totalBytes: bytes, fill: fill).write(to: url)
        return url
    }

    func testDefaultConstantsMatchArchitectureSpec() {
        XCTAssertEqual(AppleTrackStore.defaultMaxCacheCount, EndlessRadioScheduler.defaultMaxCacheTracks)
        XCTAssertEqual(AppleTrackStore.defaultMaxCacheBytes, EndlessRadioScheduler.defaultMaxCacheBytes)
        XCTAssertEqual(AppleTrackStore.defaultMaxCacheCount, 24)
        XCTAssertEqual(AppleTrackStore.defaultMaxCacheBytes, 130 * 1024 * 1024)
        XCTAssertEqual(AppleTrackStore.defaultMaxTrackWavBytes, 48 * 1024 * 1024)
        XCTAssertEqual(AppleTrackStore.maxJsonBytes, 4 * 1024 * 1024)
    }

    func testSafeIdAndCaseInsensitiveStemIsolation() throws {
        XCTAssertTrue(AppleTrackStore.isSafeId("track_01-AB"))
        for bad in ["", ".", "..", "../x", "a/b", "a\\b", ".hidden", "bad id", "音轨"] { XCTAssertFalse(AppleTrackStore.isSafeId(bad)) }
        XCTAssertNotEqual(AppleTrackStore.safeFileStem(for: "Mix"), AppleTrackStore.safeFileStem(for: "mix"))
        let root = tempRoot.appendingPathComponent("case", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: root)
        try store.saveFavorite(FavoriteTrack(id: "Mix", title: "U", prompt: "u", bpm: 80, keyscale: "C", durationMs: 1_000, seed: 1, stationId: "lofi_piano", createdAtMs: 10), wavSourceUrl: try writeWav("u.wav", bytes: 200))
        try store.saveFavorite(FavoriteTrack(id: "mix", title: "L", prompt: "l", bpm: 90, keyscale: "D", durationMs: 1_000, seed: 2, stationId: "lofi_piano", createdAtMs: 20), wavSourceUrl: try writeWav("l.wav", bytes: 240))
        XCTAssertEqual(Set(store.listFavorites().map(\.id)), Set(["Mix", "mix"]))
        XCTAssertNotEqual(store.favoriteWavUrl(id: "Mix"), store.favoriteWavUrl(id: "mix"))
        let reopened = try AppleTrackStore(rootDirectory: root)
        try reopened.deleteFavorite(id: "mix")
        XCTAssertTrue(reopened.isFavorite(id: "Mix"))
        XCTAssertFalse(reopened.isFavorite(id: "mix"))
    }

    func testLruEvictionByCountBytesTouchAndPinProtection() throws {
        let countStore = try AppleTrackStore(rootDirectory: tempRoot.appendingPathComponent("cnt", isDirectory: true), maxCacheCount: 2, maxCacheBytes: 100_000)
        let s200 = try writeWav("s200.wav", bytes: 200)
        try countStore.registerCachedTrack(makeCached(id: "t_b", createdAtMs: 100), wavSourceUrl: s200)
        try countStore.registerCachedTrack(makeCached(id: "t_a", createdAtMs: 100), wavSourceUrl: s200)
        try countStore.registerCachedTrack(makeCached(id: "t_c", createdAtMs: 200), wavSourceUrl: s200)
        XCTAssertEqual(countStore.listCachedTracks().map(\.id), ["t_c", "t_b"])
        let root = tempRoot.appendingPathComponent("lru", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: root, maxCacheCount: 10, maxCacheBytes: 1_000)
        let src = try writeWav(bytes: 400)
        XCTAssertEqual(try store.registerCachedTrack(makeCached(id: "t1", createdAtMs: 1, lastAccessedAtMs: 10), wavSourceUrl: src).sizeBytes, 400)
        try store.registerCachedTrack(makeCached(id: "t2", createdAtMs: 2, lastAccessedAtMs: 20), wavSourceUrl: src)
        XCTAssertEqual(try store.touchCachedTrack(id: "t1", nowMs: 50)?.lastAccessedAtMs, 50)
        try store.registerCachedTrack(makeCached(id: "t3", createdAtMs: 3, lastAccessedAtMs: 30), wavSourceUrl: src)
        XCTAssertEqual(Set(store.listCachedTracks().map(\.id)), Set(["t1", "t3"]))
        store.setPinnedTrackId("t3")
        try store.registerCachedTrack(makeCached(id: "t4", createdAtMs: 4, lastAccessedAtMs: 60), wavSourceUrl: src)
        XCTAssertEqual(Set(store.listCachedTracks().map(\.id)), Set(["t3", "t4"]))
        try store.registerCachedTrack(makeCached(id: "t5", createdAtMs: 5, lastAccessedAtMs: 70), wavSourceUrl: try writeWav("huge.wav", bytes: 1_500))
        XCTAssertEqual(Set(try AppleTrackStore(rootDirectory: root, maxCacheCount: 10, maxCacheBytes: 2_000).listCachedTracks().map(\.id)), Set(["t3", "t5"]))
    }

    func testFavoritesPreserveFullParametersAndSurviveEviction() throws {
        let root = tempRoot.appendingPathComponent("fav", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: root, maxCacheCount: 1, maxCacheBytes: 10_000)
        let longPrompt = String(repeating: "silky Rhodes electric piano, ", count: 25)
        let longLyrics = "[verse]\n" + String(repeating: "Soft amber rain\n", count: 20)
        let stats = RadioTrackStats(completeCount: 3, replayCount: 2, earlySkipCount: 0, lastPlayedAtMs: 7_777)
        try store.registerCachedTrack(makeCached(id: "fav_src", stationId: "rainy_jazz", seed: 9_876_543_210_123, prompt: longPrompt, lyrics: longLyrics, lyricId: "lyric_1", stats: stats), wavSourceUrl: try writeWav(bytes: 512))
        XCTAssertEqual(try store.saveFavorite(fromCachedId: "fav_src", nowMs: 5_000).sizeBytes, 512)
        try store.registerCachedTrack(makeCached(id: "other", stationId: "rainy_jazz", createdAtMs: 9_000), wavSourceUrl: try writeWav("o.wav", bytes: 256))
        XCTAssertNil(store.cachedWavUrl(id: "fav_src"))
        let loaded = try XCTUnwrap(try AppleTrackStore(rootDirectory: root, maxCacheCount: 1, maxCacheBytes: 10_000).listFavorites(stationId: "rainy_jazz").first)
        XCTAssertEqual(loaded.prompt, longPrompt)
        XCTAssertEqual(loaded.lyrics, longLyrics)
        XCTAssertEqual(loaded.stats, stats)
        XCTAssertEqual(loaded.createdAtMs, 5_000)
    }

    func testFeedbackPersistenceAndSchedulerIntegration() throws {
        let root = tempRoot.appendingPathComponent("sched", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: root)
        let src = try writeWav(bytes: 300)
        try store.registerCachedTrack(makeCached(id: "c_skip", seed: 101), wavSourceUrl: src)
        try store.saveFavorite(FavoriteTrack(id: "f_dup", title: "Fav", prompt: "p", bpm: 84, keyscale: "C minor", durationMs: 10_000, seed: 202, stationId: "lofi_piano", createdAtMs: 30), wavSourceUrl: src)
        try store.recordFeedback(id: "c_skip", source: .cached, earlySkipDelta: 2, nowMs: 500)
        try store.recordFeedback(id: "f_dup", source: .favorite, completeDelta: 1, replayDelta: 1, nowMs: 600)
        try store.recordFeedback(id: "f_dup", source: .favorite, completeDelta: Int.max, nowMs: 700)
        let catalog = try AppleTrackStore(rootDirectory: root).catalogTracks(stationId: "lofi_piano")
        XCTAssertEqual(try XCTUnwrap(catalog.first { $0.id == "f_dup" }).stats.completeCount, Int.max)
        let scheduler = EndlessRadioScheduler(nextRandom01: { 0.99 })
        let serious = RadioSchedulerContext(presetId: "lofi_piano", wantVocal: false, thermalLevel: .serious, nowMs: 1_000)
        XCTAssertEqual(scheduler.scheduleNext(context: serious, catalog: catalog).source, .fresh)
        XCTAssertEqual(scheduler.scheduleNext(context: RadioSchedulerContext(presetId: "lofi_piano", wantVocal: false, thermalLevel: .critical, nowMs: 1_000), catalog: catalog).track?.id, "f_dup")
        XCTAssertEqual(scheduler.scheduleNext(context: serious, catalog: catalog, isEofGapFill: true).track?.id, "f_dup")
    }

    func testCustomStationsAndLyricDraftsCrudAndBuiltInProtection() throws {
        let root = tempRoot.appendingPathComponent("studio", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: root)
        XCTAssertThrowsError(try store.upsertCustomStation(FmStation(id: "lofi_piano", name: "H", frequencyMhz: 88.4, caption: "c", bpm: 90, keyscale: "C")))
        XCTAssertThrowsError(try store.deleteCustomStation(id: "lofi_piano"))
        XCTAssertThrowsError(try store.upsertLyricDraft(LyricDraft(id: "lyric_builtin_last_train", title: "H", text: "n")))
        XCTAssertThrowsError(try store.deleteLyricDraft(id: "lyric_builtin_last_train"))
        XCTAssertFalse(try store.upsertCustomStation(FmStation(id: "fm_tape", name: "Tape", frequencyMhz: 93.4, caption: "analog", bpm: 96, keyscale: "A minor", isBuiltIn: true)).isBuiltIn)
        XCTAssertFalse(try store.upsertLyricDraft(LyricDraft(id: "lyric_u1", title: "Rain", text: "Drops", isBuiltIn: true, inRadioPool: false, updatedAtMs: 99)).isBuiltIn)
        try store.setLyricInRadioPool(id: "lyric_builtin_last_train", inPool: false)
        try store.setLyricInRadioPool(id: "lyric_u1", inPool: true)
        let reopened = try AppleTrackStore(rootDirectory: root)
        XCTAssertTrue(reopened.listStations().contains { $0.id == "fm_tape" && !$0.isBuiltIn })
        XCTAssertFalse(try XCTUnwrap(reopened.listLyricDrafts().first { $0.id == "lyric_builtin_last_train" }).inRadioPool)
        XCTAssertTrue(try XCTUnwrap(reopened.listLyricDrafts().first { $0.id == "lyric_u1" }).inRadioPool)
        try reopened.deleteCustomStation(id: "fm_tape")
        try reopened.deleteLyricDraft(id: "lyric_u1")
        XCTAssertEqual(reopened.listStations().count, FmStation.defaultStations.count)
    }

    func testSecuritySymlinksWavValidationAndMoveSourceGuard() throws {
        let store = try AppleTrackStore(rootDirectory: tempRoot.appendingPathComponent("sec", isDirectory: true), maxTrackWavBytes: 512)
        let valid = try writeWav(bytes: 256)
        let realParent = tempRoot.appendingPathComponent("real_parent", isDirectory: true)
        try FileManager.default.createDirectory(at: realParent, withIntermediateDirectories: true)
        let linkParent = tempRoot.appendingPathComponent("link_parent")
        try FileManager.default.createSymbolicLink(at: linkParent, withDestinationURL: realParent)
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "bad_p"), wavSourceUrl: linkParent.appendingPathComponent("s.wav")))
        XCTAssertThrowsError(try AppleTrackStore(rootDirectory: linkParent.appendingPathComponent("sub", isDirectory: true)))
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "dot"), wavSourceUrl: URL(fileURLWithPath: realParent.path + "/../real_parent/s.wav")))
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "meta", prompt: String(repeating: "x", count: AppleTrackStore.maxJsonBytes + 128)), wavSourceUrl: valid))
        let shortWav = tempRoot.appendingPathComponent("short.wav")
        try Data(repeating: 0, count: 20).write(to: shortWav)
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "short"), wavSourceUrl: shortWav))
        let badWav = tempRoot.appendingPathComponent("bad.wav")
        try Data(repeating: 0x41, count: 128).write(to: badWav)
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "bad"), wavSourceUrl: badWav))
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "big"), wavSourceUrl: try writeWav("big.wav", bytes: 1_024)))
        let ext = try writeWav("move.wav", bytes: 320)
        try store.registerCachedTrack(makeCached(id: "moved"), wavSourceUrl: ext, moveSource: true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ext.path))
        let managed = try XCTUnwrap(store.cachedWavUrl(id: "moved"))
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "steal"), wavSourceUrl: managed, moveSource: true))
        XCTAssertNotNil(store.cachedWavUrl(id: "moved"))
    }

    func testStartupSelfHealingAndCorruptConfigThrows() throws {
        let root = tempRoot.appendingPathComponent("heal", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: root)
        try store.registerCachedTrack(makeCached(id: "good"), wavSourceUrl: try writeWav(bytes: 200))
        // Truncated 44-byte WAV claiming non-empty data chunk must be rejected.
        let truncUrl = tempRoot.appendingPathComponent("trunc.wav")
        try Data(makeMinimalWav(totalBytes: 128).prefix(44)).write(to: truncUrl)
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "trunc"), wavSourceUrl: truncUrl))
        let cache = store.rootDirectory.appendingPathComponent("cache", isDirectory: true)
        let fav = store.rootDirectory.appendingPathComponent("favorites", isDirectory: true)
        let tmp = cache.appendingPathComponent(".bellbird_store_dead.tmp")
        let favBad = fav.appendingPathComponent("fav_corrupt.json")
        try Data("tmp".utf8).write(to: tmp)
        try makeMinimalWav(totalBytes: 128).write(to: cache.appendingPathComponent("orphan.wav"))
        try Data("{broken".utf8).write(to: favBad)
        XCTAssertEqual(try AppleTrackStore(rootDirectory: root).listCachedTracks().map(\.id), ["good"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: tmp.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: favBad.path))
        for name in ["stations.json", "lyrics.json"] {
            let badFile = root.appendingPathComponent(name)
            try Data("{broken".utf8).write(to: badFile)
            XCTAssertThrowsError(try AppleTrackStore(rootDirectory: root)) { err in
                if case TrackStoreError.invalidData = err { return }
                XCTFail("expected invalidData, got \(err)")
            }
            XCTAssertEqual(try Data(contentsOf: badFile), Data("{broken".utf8))
            try FileManager.default.removeItem(at: badFile)
        }
    }

    func testConcurrentAccessIsSerializedAndConsistent() throws {
        let store = try AppleTrackStore(rootDirectory: tempRoot.appendingPathComponent("conc", isDirectory: true), maxCacheCount: 16)
        let src = try writeWav(bytes: 160)
        let group = DispatchGroup()
        for i in 0..<12 {
            group.enter()
            DispatchQueue.global().async {
                _ = try? store.registerCachedTrack(makeCached(id: "conc_\(i)", createdAtMs: Int64(i)), wavSourceUrl: src)
                try? store.recordFeedback(id: "conc_\(i)", source: .cached, completeDelta: 1, nowMs: Int64(200 + i))
                group.leave()
            }
        }
        group.wait()
        XCTAssertEqual(store.listCachedTracks().count, 12)
        XCTAssertTrue(store.listCachedTracks().allSatisfy { $0.stats.completeCount == 1 })
    }

    func testLyricTimingPayloadValidationLegacyDecodeAndPersistence() throws {
        // Matches Rust sha256_hex(normalize_lyrics_for_hash("  Line 1\r\nLine 2  "))
        XCTAssertEqual(
            LyricTimingPayload.lyricsSha256Hex(for: "  Line 1\r\nLine 2  "),
            LyricTimingPayload.lyricsSha256Hex(for: "Line 1\nLine 2")
        )
        XCTAssertEqual(
            LyricTimingPayload.lyricsSha256Hex(for: "abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )

        // Legacy JSON omitting `sung` and `lyricsSha256` decodes cleanly with `sung == true`.
        let legacyJson = #"{"version":1,"source":"ace_lm","durationMs":9000,"confidence":0.8,"lines":[{"lineIndex":0,"startMs":1000,"endMs":3000}]}"#
        let legacy = try LyricTimingPayload.decode(from: legacyJson)
        XCTAssertNil(legacy.lyricsSha256)
        XCTAssertEqual(legacy.lines, [LyricLineTiming(lineIndex: 0, startMs: 1000, endMs: 3000, sung: true)])

        let lyrics = "[verse]\nHello world\r\nUnsung line"
        let hash = LyricTimingPayload.lyricsSha256Hex(for: lyrics)
        let richJson = """
        {"version":1,"source":"ace_lm","lyricsSha256":"\(hash)","durationMs":10000,"confidence":0.9,"lines":[
          {"lineIndex":0,"text":"Hello world","sung":true,"startMs":1200,"endMs":3200,"words":[{"text":"Hello","startMs":1200,"endMs":2000}]},
          {"lineIndex":1,"text":"Unsung line","sung":false,"startMs":0,"endMs":0,"words":[]}
        ]}
        """
        let payload = try LyricTimingPayload.decode(from: richJson)
        XCTAssertEqual(payload.validatedSungLines(for: lyrics, lineCount: 2)?.count, 1)
        XCTAssertEqual(payload.validatedSungLines(for: lyrics, lineCount: 2)?.first?.lineIndex, 0)
        // Hash mismatch rejected
        XCTAssertNil(payload.validatedSungLines(for: "Different lyrics", lineCount: 2))
        // Wrong version rejected
        let badVer = LyricTimingPayload(version: 2, source: "ace_lm", lyricsSha256: hash, durationMs: 10000, confidence: 0.9, lines: payload.lines)
        XCTAssertNil(badVer.validatedSungLines(for: lyrics, lineCount: 2))
        // Degenerate sung bounds return nil, whereas explicitly all-unsung returns Some([]).
        let badBounds = LyricTimingPayload(version: 1, source: "ace_lm", lyricsSha256: hash, durationMs: 10000, confidence: 0.9, lines: [LyricLineTiming(lineIndex: 0, startMs: 2000, endMs: 2000, sung: true)])
        XCTAssertNil(badBounds.validatedSungLines(for: lyrics, lineCount: 2))
        let outOfRange = LyricTimingPayload(version: 1, source: "ace_lm", lyricsSha256: hash, durationMs: 10000, confidence: 0.9, lines: [LyricLineTiming(lineIndex: 5, startMs: 0, endMs: 0, sung: false)])
        XCTAssertNil(outOfRange.validatedSungLines(for: lyrics, lineCount: 2))
        let allUnsung = LyricTimingPayload(version: 1, source: "ace_lm", lyricsSha256: hash, durationMs: 10000, confidence: 0.9, lines: [
            LyricLineTiming(lineIndex: 0, startMs: 0, endMs: 0, sung: false),
            LyricLineTiming(lineIndex: 1, startMs: 0, endMs: 0, sung: false),
        ])
        XCTAssertEqual(allUnsung.validatedSungLines(for: lyrics, lineCount: 2), [])

        // Persist in AppleTrackStore, verify Hashable conformance, and confirm favorite promotion preserves lyricAlignment.
        let root = tempRoot.appendingPathComponent("align_persist", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: root)
        let cached = CachedTrack(id: "al_1", title: "Aligned", prompt: "pop", lyrics: lyrics, bpm: 100, durationMs: 10_000, seed: 7, stationId: "lofi_piano", createdAtMs: 100, lyricAlignment: payload)
        let cachedSet: Set<CachedTrack> = [cached]
        XCTAssertEqual(cachedSet.count, 1)
        try store.registerCachedTrack(cached, wavSourceUrl: try writeWav("al.wav", bytes: 256))
        let fav = try store.saveFavorite(fromCachedId: "al_1", nowMs: 200)
        let favSet: Set<FavoriteTrack> = [fav]
        XCTAssertEqual(favSet.count, 1)
        let reopened = try AppleTrackStore(rootDirectory: root)
        XCTAssertEqual(reopened.listCachedTracks().first?.lyricAlignment, payload)
        XCTAssertEqual(reopened.listFavorites().first?.lyricAlignment, payload)

        // Legacy CachedTrack & FavoriteTrack sidecars omitting lyricAlignment still decode cleanly.
        let legacyCachedJson = #"{"id":"leg_c","title":"Legacy C","prompt":"piano","lyrics":"","bpm":80,"keyscale":"C","durationMs":5000,"seed":1,"renderMode":"fast","stationId":"lofi_piano","createdAtMs":10,"lastAccessedAtMs":10,"sizeBytes":256,"stats":{"completeCount":0,"replayCount":0,"earlySkipCount":0,"lastPlayedAtMs":0}}"#
        let decodedCached = try JSONDecoder().decode(CachedTrack.self, from: Data(legacyCachedJson.utf8))
        XCTAssertNil(decodedCached.lyricAlignment)
        let legacyFavJson = #"{"id":"leg_f","title":"Legacy F","prompt":"piano","lyrics":"","bpm":80,"keyscale":"C","durationMs":5000,"seed":2,"renderMode":"fast","stationId":"lofi_piano","createdAtMs":10,"sizeBytes":256,"stats":{"completeCount":0,"replayCount":0,"earlySkipCount":0,"lastPlayedAtMs":0}}"#
        let decodedFav = try JSONDecoder().decode(FavoriteTrack.self, from: Data(legacyFavJson.utf8))
        XCTAssertNil(decodedFav.lyricAlignment)
    }
}
