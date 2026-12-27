import Foundation
import XCTest
@testable import BellbirdCore

private func makeMinimalWav(totalBytes: Int = 256, fill: UInt8 = 0x11) -> Data {
    let size = max(44, totalBytes)
    var data = Data(repeating: fill, count: size)
    func put(_ s: String, at o: Int) { let b = Array(s.utf8); for i in 0..<4 { data[o + i] = b[i] } }
    func putU32(_ v: UInt32, at o: Int) { for i in 0..<4 { data[o + i] = UInt8(truncatingIfNeeded: v >> (i * 8)) } }
    put("RIFF", at: 0); putU32(UInt32(size - 8), at: 4); put("WAVE", at: 8); put("fmt ", at: 12)
    putU32(16, at: 16); data[20] = 1; data[21] = 0; data[22] = 2; data[23] = 0
    putU32(48_000, at: 24); putU32(192_000, at: 28); data[32] = 4; data[33] = 0; data[34] = 16; data[35] = 0
    put("data", at: 36); putU32(UInt32(size - 44), at: 40)
    return data
}

private func makeCached(
    id: String, stationId: String = "lofi_piano", seed: UInt64 = 1,
    createdAtMs: Int64 = 1_000, lastAccessedAtMs: Int64? = nil,
    prompt: String = "warm piano", lyrics: String = "", lyricId: String? = nil, stats: RadioTrackStats = .empty
) -> CachedTrack {
    CachedTrack(
        id: id, title: "Title \(id)", prompt: prompt, lyrics: lyrics, bpm: 88, keyscale: "C minor",
        durationMs: 12_000, seed: seed, renderMode: .studio, stationId: stationId, lyricId: lyricId,
        createdAtMs: createdAtMs, lastAccessedAtMs: lastAccessedAtMs ?? createdAtMs, sizeBytes: 0, stats: stats
    )
}

final class AppleTrackStoreTests: XCTestCase {
    private var tempRoot: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("bellbird_store_tests_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        tempRoot = url
    }

    override func tearDownWithError() throws {
        if let tempRoot {
            try? FileManager.default.removeItem(at: tempRoot)
        }
        try super.tearDownWithError()
    }

    private func writeWav(named name: String = "src.wav", bytes: Int = 256, fill: UInt8 = 0x22) throws -> URL {
        let url = tempRoot.appendingPathComponent(name, isDirectory: false)
        try makeMinimalWav(totalBytes: bytes, fill: fill).write(to: url)
        return url
    }

    func testDefaultConstantsMatchArchitectureSpec() {
        XCTAssertEqual(AppleTrackStore.defaultMaxCacheCount, 24)
        XCTAssertEqual(AppleTrackStore.defaultMaxCacheBytes, 130 * 1024 * 1024)
        XCTAssertEqual(AppleTrackStore.defaultMaxTrackWavBytes, 48 * 1024 * 1024)
        XCTAssertEqual(AppleTrackStore.maxJsonBytes, 4 * 1024 * 1024)
        XCTAssertEqual(AppleTrackStore.defaultMaxCacheCount, EndlessRadioScheduler.defaultMaxCacheTracks)
        XCTAssertEqual(AppleTrackStore.defaultMaxCacheBytes, EndlessRadioScheduler.defaultMaxCacheBytes)
    }

    func testSafeIdAndCaseInsensitiveStemIsolation() throws {
        XCTAssertTrue(AppleTrackStore.isSafeId("track_01-AB"))
        XCTAssertTrue(AppleTrackStore.isSafeId(String(repeating: "a", count: 128)))
        for bad in ["", ".", "..", "../x", "a/b", "a\\b", ".hidden", "bad id", "bad\0id", String(repeating: "a", count: 129), "音轨"] {
            XCTAssertFalse(AppleTrackStore.isSafeId(bad), "expected invalid id: \(bad)")
        }
        XCTAssertNotEqual(AppleTrackStore.safeFileStem(for: "Mix"), AppleTrackStore.safeFileStem(for: "mix"))

        let storeRoot = tempRoot.appendingPathComponent("case_store", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: storeRoot)
        let wavUpper = try writeWav(named: "upper.wav", bytes: 200, fill: 0x33)
        let wavLower = try writeWav(named: "lower.wav", bytes: 240, fill: 0x44)
        let favUpper = FavoriteTrack(id: "Mix", title: "Upper", prompt: "upper", bpm: 80, keyscale: "C", durationMs: 1_000, seed: 1, stationId: "lofi_piano", createdAtMs: 10)
        let favLower = FavoriteTrack(id: "mix", title: "Lower", prompt: "lower", bpm: 90, keyscale: "D", durationMs: 1_000, seed: 2, stationId: "lofi_piano", createdAtMs: 20)

        try store.saveFavorite(favUpper, wavSourceUrl: wavUpper)
        try store.deleteFavorite(id: "mix")
        XCTAssertTrue(store.isFavorite(id: "Mix"))
        XCTAssertNotNil(store.favoriteWavUrl(id: "Mix"))

        try store.saveFavorite(favLower, wavSourceUrl: wavLower)
        XCTAssertEqual(Set(store.listFavorites().map(\.id)), Set(["Mix", "mix"]))
        XCTAssertNotEqual(store.favoriteWavUrl(id: "Mix"), store.favoriteWavUrl(id: "mix"))

        let reopened = try AppleTrackStore(rootDirectory: storeRoot)
        XCTAssertEqual(Set(reopened.listFavorites().map(\.id)), Set(["Mix", "mix"]))
        try reopened.deleteFavorite(id: "mix")
        XCTAssertTrue(reopened.isFavorite(id: "Mix"))
        XCTAssertFalse(reopened.isFavorite(id: "mix"))
    }

    func testLruEvictionByCountBytesTouchAndPinProtection() throws {
        let storeRoot = tempRoot.appendingPathComponent("lru_store", isDirectory: true)
        let countStore = try AppleTrackStore(rootDirectory: tempRoot.appendingPathComponent("cnt", isDirectory: true), maxCacheCount: 2, maxCacheBytes: 100_000)
        let src200 = try writeWav(named: "s200.wav", bytes: 200)
        try countStore.registerCachedTrack(makeCached(id: "t_b", createdAtMs: 100, lastAccessedAtMs: 100), wavSourceUrl: src200)
        try countStore.registerCachedTrack(makeCached(id: "t_a", createdAtMs: 100, lastAccessedAtMs: 100), wavSourceUrl: src200)
        try countStore.registerCachedTrack(makeCached(id: "t_c", createdAtMs: 200, lastAccessedAtMs: 200), wavSourceUrl: src200)
        XCTAssertEqual(countStore.listCachedTracks().map(\.id), ["t_c", "t_b"])
        XCTAssertNil(countStore.cachedWavUrl(id: "t_a"))

        let store = try AppleTrackStore(rootDirectory: storeRoot, maxCacheCount: 10, maxCacheBytes: 1_000)
        let src = try writeWav(bytes: 400)
        let r1 = try store.registerCachedTrack(makeCached(id: "t1", createdAtMs: 1, lastAccessedAtMs: 10), wavSourceUrl: src)
        XCTAssertEqual(r1.sizeBytes, 400)
        try store.registerCachedTrack(makeCached(id: "t2", createdAtMs: 2, lastAccessedAtMs: 20), wavSourceUrl: src)
        XCTAssertEqual(try store.touchCachedTrack(id: "t1", nowMs: 50)?.lastAccessedAtMs, 50)
        try store.registerCachedTrack(makeCached(id: "t3", createdAtMs: 3, lastAccessedAtMs: 30), wavSourceUrl: src)
        XCTAssertEqual(Set(store.listCachedTracks().map(\.id)), Set(["t1", "t3"]))

        store.setPinnedTrackId("t3")
        try store.registerCachedTrack(makeCached(id: "t4", createdAtMs: 4, lastAccessedAtMs: 60), wavSourceUrl: src)
        XCTAssertEqual(Set(store.listCachedTracks().map(\.id)), Set(["t3", "t4"]))

        let huge = try writeWav(named: "huge.wav", bytes: 1_500)
        try store.registerCachedTrack(makeCached(id: "t5", createdAtMs: 5, lastAccessedAtMs: 70), wavSourceUrl: huge)
        XCTAssertEqual(Set(store.listCachedTracks().map(\.id)), Set(["t3", "t5"]))

        let reopened = try AppleTrackStore(rootDirectory: storeRoot, maxCacheCount: 10, maxCacheBytes: 2_000)
        XCTAssertEqual(Set(reopened.listCachedTracks().map(\.id)), Set(["t3", "t5"]))
    }

    func testOverwriteCrashConsistencyAndVersionedWav() throws {
        let storeRoot = tempRoot.appendingPathComponent("overwrite_store", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: storeRoot)
        let wavV1 = try writeWav(named: "v1.wav", bytes: 200, fill: 0x11)
        let wavV2 = try writeWav(named: "v2.wav", bytes: 260, fill: 0x55)

        try store.registerCachedTrack(makeCached(id: "ov_1", prompt: "prompt_v1"), wavSourceUrl: wavV1)
        let oldWavUrl = try XCTUnwrap(store.cachedWavUrl(id: "ov_1"))

        store.testBeforeJsonCommit = { false }
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "ov_1", prompt: "prompt_v2"), wavSourceUrl: wavV2))
        store.testBeforeJsonCommit = nil

        let reopened = try AppleTrackStore(rootDirectory: storeRoot)
        let loaded = try XCTUnwrap(reopened.listCachedTracks().first)
        XCTAssertEqual(loaded.prompt, "prompt_v1")
        XCTAssertEqual(loaded.sizeBytes, 200)
        let loadedUrl = try XCTUnwrap(reopened.cachedWavUrl(id: "ov_1"))
        XCTAssertEqual(loadedUrl.lastPathComponent, oldWavUrl.lastPathComponent)
        XCTAssertEqual(try Data(contentsOf: loadedUrl)[100], 0x11)

        // Successful overwrite commits new versioned WAV and removes old WAV.
        try reopened.registerCachedTrack(makeCached(id: "ov_1", prompt: "prompt_v2"), wavSourceUrl: wavV2)
        let newWavUrl = try XCTUnwrap(reopened.cachedWavUrl(id: "ov_1"))
        XCTAssertNotEqual(newWavUrl.lastPathComponent, oldWavUrl.lastPathComponent)
        XCTAssertFalse(FileManager.default.fileExists(atPath: oldWavUrl.path))
        XCTAssertEqual(try Data(contentsOf: newWavUrl)[100], 0x55)
    }

    func testMetadataTooLargeRejectedWithoutDamagingExistingData() throws {
        let storeRoot = tempRoot.appendingPathComponent("meta_limit_store", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: storeRoot)
        let src = try writeWav(bytes: 200, fill: 0x19)
        try store.registerCachedTrack(makeCached(id: "m_1", prompt: "ok_prompt"), wavSourceUrl: src)
        let hugePrompt = String(repeating: "x", count: AppleTrackStore.maxJsonBytes + 1_024)
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "m_1", prompt: hugePrompt), wavSourceUrl: src)) { error in
            guard case TrackStoreError.metadataTooLarge = error else {
                XCTFail("expected metadataTooLarge, got \(error)"); return
            }
        }
        let reopened = try AppleTrackStore(rootDirectory: storeRoot)
        XCTAssertEqual(reopened.listCachedTracks().first?.prompt, "ok_prompt")
    }

    func testMoveSourceAllowedExternallyAndBlockedForManagedFiles() throws {
        let store = try AppleTrackStore(rootDirectory: tempRoot.appendingPathComponent("move_store", isDirectory: true))
        let ext = try writeWav(named: "move_me.wav", bytes: 320, fill: 0x2A)
        try store.registerCachedTrack(makeCached(id: "moved_1"), wavSourceUrl: ext, moveSource: true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ext.path))

        let favSrc = try writeWav(named: "fav_ext.wav", bytes: 300, fill: 0x3B)
        let fav = FavoriteTrack(id: "fav_guard", title: "Guard", prompt: "p", bpm: 84, keyscale: "C", durationMs: 1_000, seed: 7, stationId: "lofi_piano", createdAtMs: 1)
        try store.saveFavorite(fav, wavSourceUrl: favSrc)
        let favUrl = try XCTUnwrap(store.favoriteWavUrl(id: "fav_guard"))

        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "steal"), wavSourceUrl: favUrl, moveSource: true)) { error in
            guard case TrackStoreError.managedSourceNotMovable = error else {
                XCTFail("expected managedSourceNotMovable, got \(error)"); return
            }
        }
        XCTAssertTrue(store.isFavorite(id: "fav_guard"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: favUrl.path))

        // Copying from a managed file with moveSource: false stays allowed.
        try store.registerCachedTrack(makeCached(id: "copy_ok"), wavSourceUrl: favUrl, moveSource: false)
        XCTAssertNotNil(store.cachedWavUrl(id: "copy_ok"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: favUrl.path))
    }

    func testFavoritesPreserveFullParametersAndSurviveEviction() throws {
        let storeRoot = tempRoot.appendingPathComponent("fav_store", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: storeRoot, maxCacheCount: 1, maxCacheBytes: 10_000)
        let longPrompt = String(repeating: "silky Rhodes electric piano, warm tape saturation, ", count: 25)
        let longLyrics = "[verse]\n" + String(repeating: "Soft amber rain across the wooden windowpane\n", count: 20)
        let stats = RadioTrackStats(completeCount: 3, replayCount: 2, earlySkipCount: 0, lastPlayedAtMs: 7_777)
        let cached = makeCached(
            id: "fav_src", stationId: "rainy_jazz", seed: 9_876_543_210_123,
            createdAtMs: 1_234, lastAccessedAtMs: 2_345, prompt: longPrompt,
            lyrics: longLyrics, lyricId: "lyric_custom_1", stats: stats
        )
        let src = try writeWav(bytes: 512)
        try store.registerCachedTrack(cached, wavSourceUrl: src)
        let fav = try store.saveFavorite(fromCachedId: "fav_src", nowMs: 5_000)
        XCTAssertEqual(fav.sizeBytes, 512)
        try store.registerCachedTrack(makeCached(id: "other_1", stationId: "rainy_jazz", createdAtMs: 9_000), wavSourceUrl: src)
        XCTAssertNil(store.cachedWavUrl(id: "fav_src"))
        XCTAssertNotNil(store.favoriteWavUrl(id: "fav_src"))

        let reopened = try AppleTrackStore(rootDirectory: storeRoot, maxCacheCount: 1, maxCacheBytes: 10_000)
        let loaded = try XCTUnwrap(reopened.listFavorites(stationId: "rainy_jazz").first)
        XCTAssertEqual(loaded.prompt, longPrompt)
        XCTAssertEqual(loaded.lyrics, longLyrics)
        XCTAssertEqual(loaded.seed, 9_876_543_210_123)
        XCTAssertEqual(loaded.lyricId, "lyric_custom_1")
        XCTAssertEqual(loaded.stats, stats)
        XCTAssertEqual(loaded.createdAtMs, 5_000)
    }

    func testFeedbackPersistenceAndSchedulerIntegration() throws {
        let storeRoot = tempRoot.appendingPathComponent("sched_store", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: storeRoot)
        let src = try writeWav(bytes: 300)
        try store.registerCachedTrack(makeCached(id: "c_skip", stationId: "lofi_piano", seed: 101, createdAtMs: 10), wavSourceUrl: src)
        try store.registerCachedTrack(makeCached(id: "c_dup", stationId: "lofi_piano", seed: 202, createdAtMs: 20), wavSourceUrl: src)
        let fav = FavoriteTrack(
            id: "f_dup", title: "Fav", prompt: "p", lyrics: "", bpm: 84, keyscale: "C minor",
            durationMs: 10_000, seed: 202, renderMode: .fast, stationId: "lofi_piano", createdAtMs: 30
        )
        try store.saveFavorite(fav, wavSourceUrl: src)
        try store.recordFeedback(id: "c_skip", source: .cached, earlySkipDelta: 2, nowMs: 500)
        try store.recordFeedback(id: "f_dup", source: .favorite, completeDelta: 1, replayDelta: 1, nowMs: 600)
        // Saturating overflow protection.
        try store.recordFeedback(id: "f_dup", source: .favorite, completeDelta: Int.max, nowMs: 700)

        let reopened = try AppleTrackStore(rootDirectory: storeRoot)
        let catalog = reopened.catalogTracks(stationId: "lofi_piano")
        XCTAssertEqual(catalog.count, 2)
        let favEntry = try XCTUnwrap(catalog.first(where: { $0.id == "f_dup" }))
        XCTAssertTrue(favEntry.isFavorite)
        XCTAssertEqual(favEntry.stats.completeCount, Int.max)
        XCTAssertEqual(favEntry.stats.replayCount, 1)
        XCTAssertEqual(favEntry.stats.lastPlayedAtMs, 700)

        let scheduler = EndlessRadioScheduler(nextRandom01: { 0.99 })
        // Single eligible candidate under .serious -> pFresh == 1.0 -> .fresh.
        let seriousCtx = RadioSchedulerContext(presetId: "lofi_piano", wantVocal: false, thermalLevel: .serious, nowMs: 1_000)
        let seriousSlot = scheduler.scheduleNext(context: seriousCtx, catalog: catalog)
        XCTAssertEqual(seriousSlot.source, .fresh)
        XCTAssertNil(seriousSlot.track)

        // Under .critical -> must fall back to favorite f_dup.
        let criticalCtx = RadioSchedulerContext(presetId: "lofi_piano", wantVocal: false, thermalLevel: .critical, nowMs: 1_000)
        let criticalSlot = scheduler.scheduleNext(context: criticalCtx, catalog: catalog)
        XCTAssertEqual(criticalSlot.source, .favorite)
        XCTAssertEqual(criticalSlot.track?.id, "f_dup")

        // Under .serious with isEofGapFill: true -> must pick favorite f_dup.
        let gapSlot = scheduler.scheduleNext(context: seriousCtx, catalog: catalog, isEofGapFill: true)
        XCTAssertEqual(gapSlot.source, .favorite)
        XCTAssertEqual(gapSlot.track?.id, "f_dup")
    }

    func testCustomStationsAndLyricDraftsCrudAndBuiltInProtection() throws {
        let storeRoot = tempRoot.appendingPathComponent("studio_store", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: storeRoot)
        XCTAssertThrowsError(try store.upsertCustomStation(FmStation(id: "lofi_piano", name: "H", frequencyMhz: 88.4, caption: "c", bpm: 90, keyscale: "C")))
        XCTAssertThrowsError(try store.deleteCustomStation(id: "lofi_piano"))
        XCTAssertThrowsError(try store.upsertLyricDraft(LyricDraft(id: "lyric_builtin_last_train", title: "H", text: "n")))
        XCTAssertThrowsError(try store.deleteLyricDraft(id: "lyric_builtin_last_train"))

        let savedStation = try store.upsertCustomStation(FmStation(id: "fm_midnight_tape", name: "Midnight Tape", frequencyMhz: 93.4, caption: "analog tape synth", bpm: 96, keyscale: "A minor", isBuiltIn: true))
        XCTAssertFalse(savedStation.isBuiltIn)
        let savedDraft = try store.upsertLyricDraft(LyricDraft(id: "lyric_user_01", title: "Rain Note", text: "[verse]\nDrops on glass", isBuiltIn: true, inRadioPool: false, updatedAtMs: 99))
        XCTAssertFalse(savedDraft.isBuiltIn)
        try store.setLyricInRadioPool(id: "lyric_builtin_last_train", inPool: false)
        try store.setLyricInRadioPool(id: "lyric_user_01", inPool: true)

        let reopened = try AppleTrackStore(rootDirectory: storeRoot)
        XCTAssertTrue(reopened.listStations().contains(where: { $0.id == "fm_midnight_tape" && !$0.isBuiltIn }))
        XCTAssertFalse(try XCTUnwrap(reopened.listLyricDrafts().first(where: { $0.id == "lyric_builtin_last_train" })).inRadioPool)
        XCTAssertTrue(try XCTUnwrap(reopened.listLyricDrafts().first(where: { $0.id == "lyric_user_01" })).inRadioPool)
        try reopened.deleteCustomStation(id: "fm_midnight_tape")
        try reopened.deleteLyricDraft(id: "lyric_user_01")
        XCTAssertEqual(reopened.listStations().count, FmStation.defaultStations.count)
        XCTAssertEqual(reopened.listLyricDrafts().count, LyricDraft.builtInSamples.count)
    }

    func testSecuritySymlinksParentDirRootSwapAndWavValidation() throws {
        let realRoot = tempRoot.appendingPathComponent("real_store", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: realRoot, maxTrackWavBytes: 512)
        let validWav = try writeWav(bytes: 256)

        for badId in ["../escape", "a/b", ".hidden", "..", ""] {
            XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: badId), wavSourceUrl: validWav))
            XCTAssertThrowsError(try store.deleteCachedTrack(id: badId))
        }

        // Source with symlink parent directory (linkDir/song.wav) and store roots under direct symlink parent must be rejected.
        let realParent = tempRoot.appendingPathComponent("real_parent", isDirectory: true)
        try FileManager.default.createDirectory(at: realParent, withIntermediateDirectories: true)
        let insideWav = realParent.appendingPathComponent("song.wav")
        try makeMinimalWav(totalBytes: 200).write(to: insideWav)
        let linkParent = tempRoot.appendingPathComponent("link_parent")
        try FileManager.default.createSymbolicLink(at: linkParent, withDestinationURL: realParent)
        let existingUnderReal = realParent.appendingPathComponent("existing_store", isDirectory: true)
        try FileManager.default.createDirectory(at: existingUnderReal, withIntermediateDirectories: true)
        for p in [linkParent.path + "/song.wav", linkParent.path + "//song.wav"] {
            XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "parent_sym"), wavSourceUrl: URL(fileURLWithPath: p))) {
                guard case TrackStoreError.symlinkNotAllowed = $0 else { XCTFail("expected symlinkNotAllowed, got \($0)"); return }
            }
        }
        for p in [linkParent.path + "/new_store", linkParent.path + "//new_store", linkParent.path + "/existing_store", linkParent.path + "//existing_store"] {
            XCTAssertThrowsError(try AppleTrackStore(rootDirectory: URL(fileURLWithPath: p, isDirectory: true))) {
                guard case TrackStoreError.symlinkNotAllowed = $0 else { XCTFail("expected symlinkNotAllowed, got \($0)"); return }
            }
        }

        // Sandbox-compatible OS-style symlink ancestor (os_ancestor_link/real_container/...) must work cleanly.
        let realContainer = tempRoot.appendingPathComponent("real_container/sub", isDirectory: true)
        try FileManager.default.createDirectory(at: realContainer, withIntermediateDirectories: true)
        let osAncestorLink = tempRoot.appendingPathComponent("os_ancestor_link")
        try FileManager.default.createSymbolicLink(at: osAncestorLink, withDestinationURL: tempRoot.appendingPathComponent("real_container", isDirectory: true))
        let ancestorSrc = osAncestorLink.appendingPathComponent("sub/src.wav")
        try makeMinimalWav(totalBytes: 200).write(to: realContainer.appendingPathComponent("src.wav"))
        let ancestorStore = try AppleTrackStore(rootDirectory: osAncestorLink.appendingPathComponent("sub/sandbox_store", isDirectory: true))
        try ancestorStore.registerCachedTrack(makeCached(id: "sandbox_ok"), wavSourceUrl: ancestorSrc)
        XCTAssertNotNil(ancestorStore.cachedWavUrl(id: "sandbox_ok"))
        let ancestorReopened = try AppleTrackStore(rootDirectory: osAncestorLink.appendingPathComponent("sub/sandbox_store", isDirectory: true))
        XCTAssertEqual(ancestorReopened.listCachedTracks().map(\.id), ["sandbox_ok"])

        // Path with dot/dotdot segments or trailing slash (isDirectory: true) rejected.
        let dotDotUrl = URL(fileURLWithPath: realParent.path + "/../real_parent/song.wav")
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "dotdot"), wavSourceUrl: dotDotUrl))
        let dotUrl = URL(fileURLWithPath: realParent.path + "/./song.wav")
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "dot"), wavSourceUrl: dotUrl))
        let trailingSlashUrl = URL(fileURLWithPath: insideWav.path, isDirectory: true)
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "dirflag"), wavSourceUrl: trailingSlashUrl))

        // Post-init root replacement with symlink must still write safely to original verified dirFd
        // and cachedWavUrl must return nil once the public path no longer matches rootFd/cacheFd.
        let movedRealRoot = tempRoot.appendingPathComponent("moved_real_store", isDirectory: true)
        let decoyDir = tempRoot.appendingPathComponent("decoy_store", isDirectory: true)
        try FileManager.default.createDirectory(at: decoyDir.appendingPathComponent("cache"), withIntermediateDirectories: true)
        try FileManager.default.moveItem(at: realRoot, to: movedRealRoot)
        try FileManager.default.createSymbolicLink(at: realRoot, withDestinationURL: decoyDir)
        try store.registerCachedTrack(makeCached(id: "after_swap"), wavSourceUrl: validWav)
        XCTAssertNil(store.cachedWavUrl(id: "after_swap"))
        let decoyCache = try FileManager.default.contentsOfDirectory(atPath: decoyDir.appendingPathComponent("cache").path)
        XCTAssertTrue(decoyCache.isEmpty, "write must never escape through swapped root symlink")
        let movedStore = try AppleTrackStore(rootDirectory: movedRealRoot)
        XCTAssertEqual(movedStore.listCachedTracks().map(\.id), ["after_swap"])

        // Invalid WAV sizes & header.
        let shortWav = tempRoot.appendingPathComponent("short.wav"); try Data(repeating: 0, count: 20).write(to: shortWav)
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "short"), wavSourceUrl: shortWav))
        let badWav = tempRoot.appendingPathComponent("bad.wav"); try Data(repeating: 0x41, count: 128).write(to: badWav)
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "bad"), wavSourceUrl: badWav))
        let bigWav = try writeWav(named: "big.wav", bytes: 1_024)
        XCTAssertThrowsError(try store.registerCachedTrack(makeCached(id: "big"), wavSourceUrl: bigWav)) { error in
            guard case TrackStoreError.fileTooLarge = error else {
                XCTFail("expected fileTooLarge, got \(error)"); return
            }
        }
    }

    func testStartupSelfHealingCleansCacheOnlyAndNeverDeletesFavorites() throws {
        let storeRoot = tempRoot.appendingPathComponent("heal_store", isDirectory: true)
        let store = try AppleTrackStore(rootDirectory: storeRoot)
        let src = try writeWav(bytes: 200)
        try store.registerCachedTrack(makeCached(id: "good_track"), wavSourceUrl: src)

        let cacheDir = store.rootDirectory.appendingPathComponent("cache", isDirectory: true)
        let favDir = store.rootDirectory.appendingPathComponent("favorites", isDirectory: true)
        let cacheTmp = cacheDir.appendingPathComponent(".bellbird_store_deadbeef.tmp")
        let cacheOrphanWav = cacheDir.appendingPathComponent("orphan_wav.1234.wav")
        let cacheCorruptJson = cacheDir.appendingPathComponent("corrupt_stem.json")
        let favCorruptJson = favDir.appendingPathComponent("fav_corrupt.json")
        let favOrphanWav = favDir.appendingPathComponent("fav_corrupt.abcd.wav")
        let favTmp = favDir.appendingPathComponent(".bellbird_store_favtmp.tmp")

        try Data("tmp".utf8).write(to: cacheTmp)
        try makeMinimalWav(totalBytes: 128).write(to: cacheOrphanWav)
        try Data("{not valid json".utf8).write(to: cacheCorruptJson)
        try Data("{broken fav json".utf8).write(to: favCorruptJson)
        try makeMinimalWav(totalBytes: 128).write(to: favOrphanWav)
        try Data("tmp".utf8).write(to: favTmp)

        let healed = try AppleTrackStore(rootDirectory: storeRoot)
        XCTAssertEqual(healed.listCachedTracks().map(\.id), ["good_track"])
        for dead in [cacheTmp, cacheOrphanWav, cacheCorruptJson, favTmp] {
            XCTAssertFalse(FileManager.default.fileExists(atPath: dead.path), "expected removal: \(dead.lastPathComponent)")
        }
        // Corrupt/unreadable favorites must NEVER be deleted on startup.
        XCTAssertTrue(FileManager.default.fileExists(atPath: favCorruptJson.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: favOrphanWav.path))

        // Corrupt stations.json or lyrics.json must throw invalidData rather than silently resetting to empty.
        for fileName in ["stations.json", "lyrics.json"] {
            let badRoot = tempRoot.appendingPathComponent("corrupt_\(fileName)", isDirectory: true)
            _ = try AppleTrackStore(rootDirectory: badRoot)
            let badFile = badRoot.appendingPathComponent(fileName)
            try Data("{broken".utf8).write(to: badFile)
            XCTAssertThrowsError(try AppleTrackStore(rootDirectory: badRoot)) { error in
                guard case TrackStoreError.invalidData = error else { XCTFail("expected invalidData, got \(error)"); return }
            }
            XCTAssertEqual(try Data(contentsOf: badFile), Data("{broken".utf8))
        }
    }

    func testConcurrentAccessIsSerializedAndConsistent() throws {
        let store = try AppleTrackStore(rootDirectory: tempRoot.appendingPathComponent("conc_store", isDirectory: true), maxCacheCount: 16)
        let src = try writeWav(bytes: 160)
        let group = DispatchGroup()
        for i in 0..<12 {
            group.enter()
            DispatchQueue.global().async {
                let id = "conc_\(i)"
                try? store.registerCachedTrack(makeCached(id: id, createdAtMs: Int64(i)), wavSourceUrl: src)
                _ = try? store.touchCachedTrack(id: id, nowMs: Int64(100 + i))
                try? store.recordFeedback(id: id, source: .cached, completeDelta: 1, nowMs: Int64(200 + i))
                _ = store.listCachedTracks()
                group.leave()
            }
        }
        group.wait()
        let tracks = store.listCachedTracks()
        XCTAssertEqual(tracks.count, 12)
        XCTAssertTrue(tracks.allSatisfy { $0.stats.completeCount == 1 })
    }
}
