import BellbirdCore
import Foundation
import XCTest
@testable import BellbirdUI

private final class SilentAudioPort: AudioOutputPortProtocol, @unchecked Sendable {
    private let q = DispatchQueue(label: "test.silent.audio")
    private let lock = NSLock()
    private var delayMs = 15
    private var epoch = 0
    private var hold = false
    private var held: [(Int, @Sendable () -> Void)] = []
    func setCompletionDelayMs(_ ms: Int) { lock.withLock { delayMs = ms } }
    func setHoldCompletions(_ enabled: Bool) {
        let toRun = lock.withLock { () -> [@Sendable () -> Void] in
            hold = enabled
            guard !enabled else { return [] }
            let cur = epoch
            let batch = held.compactMap { $0.0 == cur ? $0.1 : nil }
            held.removeAll()
            return batch
        }
        toRun.forEach { cb in q.async(execute: cb) }
    }
    func startIfNeeded() throws {}
    func schedulePcm16(_ pcm: Data, callbackMode: AudioScheduleCallbackMode, completion: (@Sendable () -> Void)?) throws {
        let (expected, delay, isHeld) = lock.withLock { () -> (Int, Int, Bool) in
            if hold {
                if let completion { held.append((epoch, completion)) }
                return (epoch, delayMs, true)
            }
            return (epoch, delayMs, false)
        }
        if isHeld { return }
        q.asyncAfter(deadline: .now() + .milliseconds(delay)) { [weak self] in
            guard let self, self.lock.withLock({ self.epoch }) == expected else { return }
            completion?()
        }
    }
    func pause() {}
    func resume() throws {}
    func stop() {
        lock.withLock {
            epoch &+= 1
            held.removeAll()
        }
    }
    func setInterruptionHandler(_ handler: (@Sendable (AudioInterruptionEvent) -> Void)?) {}
}

private final class SilentNowPlayingPort: NowPlayingPortProtocol, @unchecked Sendable {
    func updateNowPlaying(title: String, subtitle: String?, durationMs: Int, elapsedMs: Int, isPlaying: Bool) {}
    func clearNowPlaying() {}
    func configureRemoteCommands(onPlay: (@Sendable () -> Void)?, onPause: (@Sendable () -> Void)?, onNext: (@Sendable () -> Void)?, onSeekMs: (@Sendable (Int) -> Void)?) {}
}

private final class FakeWarmupPort: ModelWarmupPortProtocol, @unchecked Sendable {
    private let lock = NSLock()
    private var warmedNames: [String] = []
    func compileAndWarmupModel(at mlmodelcUrl: URL) throws { lock.withLock { warmedNames.append(mlmodelcUrl.deletingPathExtension().lastPathComponent) } }
    func names() -> [String] { lock.withLock { warmedNames } }
}

private final class InitRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var calls: [(String, String)] = []
    func record(_ p: String, _ c: String) { lock.withLock { calls.append((p, c)) } }
    func snapshot() -> [(String, String)] { lock.withLock { calls } }
}

private final class CountingStream: BellbirdMusicStreamProtocol, @unchecked Sendable {
    private let inner: any BellbirdMusicStreamProtocol
    private let onClose: @Sendable () -> Void
    init(_ inner: any BellbirdMusicStreamProtocol, onClose: @escaping @Sendable () -> Void) {
        self.inner = inner
        self.onClose = onClose
    }
    func readPcm(maxBytes: Int) throws -> MusicPcmChunk { try inner.readPcm(maxBytes: maxBytes) }
    func progress() throws -> MusicProgressSnapshot { try inner.progress() }
    func close() {
        inner.close()
        onClose()
    }
}

private final class CountingDemoEngine: BellbirdEngineProtocol, @unchecked Sendable {
    private let lock = NSLock()
    private let base: DemoBellbirdEngine
    private let onInit: (@Sendable () -> Void)?
    private var openCount = 0
    private var closedCount = 0
    private var initCount = 0
    init(durationSecs: Double = 2.0, onInit: (@Sendable () -> Void)? = nil) {
        self.base = DemoBellbirdEngine(durationSecs: durationSecs)
        self.onInit = onInit
    }
    func opens() -> Int { lock.withLock { openCount } }
    func closed() -> Int { lock.withLock { closedCount } }
    func inits() -> Int { lock.withLock { initCount } }
    func initModel(path: String, cacheDir: String) throws {
        lock.withLock { initCount += 1 }
        onInit?()
        try base.initModel(path: path, cacheDir: cacheDir)
    }
    func resetEngine() throws { try base.resetEngine() }
    func modelModality() -> UInt8 { base.modelModality() }
    func musicCapabilitiesJson() throws -> String? { try base.musicCapabilitiesJson() }
    func recommendedDurationMs() -> UInt32 { base.recommendedDurationMs() }
    func resolveDurationMs(requestJson: String) -> UInt32 { base.resolveDurationMs(requestJson: requestJson) }
    func notifyThermalStatus(_ level: AppleThermalLevel) { base.notifyThermalStatus(level) }
    func currentGeneration() -> UInt64 { base.currentGeneration() }
    func crossfadePcm16(tailA: Data, headB: Data, maxFrames: UInt32) throws -> Data { try base.crossfadePcm16(tailA: tailA, headB: headB, maxFrames: maxFrames) }
    func fadeInPcm16(_ pcm: inout Data, startFrame: UInt32, totalFadeFrames: UInt32) throws { try base.fadeInPcm16(&pcm, startFrame: startFrame, totalFadeFrames: totalFadeFrames) }
    func fadeOutPcm16(_ pcm: inout Data, fadeFrames: UInt32) throws { try base.fadeOutPcm16(&pcm, fadeFrames: fadeFrames) }
    func renderToWav(requestJson: String, outWavPath: String, cancelToken: BellbirdCancelToken?, onProgress: (@Sendable (MusicProgressSnapshot) -> Void)?) throws -> MusicRenderOutcome { try base.renderToWav(requestJson: requestJson, outWavPath: outWavPath, cancelToken: cancelToken, onProgress: onProgress) }
    func checkPcmHealth(_ pcm: Data) throws -> PcmHealthSnapshot { try base.checkPcmHealth(pcm) }
    func writeWavAtomic(path: String, pcm: Data, sampleRate: UInt32) throws { try base.writeWavAtomic(path: path, pcm: pcm, sampleRate: sampleRate) }
    func openMusicStream(requestJson: String, cancelToken: BellbirdCancelToken?) throws -> any BellbirdMusicStreamProtocol {
        lock.withLock { openCount += 1 }
        let stream = try base.openMusicStream(requestJson: requestJson, cancelToken: cancelToken)
        return CountingStream(stream) { [weak self] in self?.lock.withLock { self?.closedCount += 1 } }
    }
}

final class BellbirdUITests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("bellbird_ui_test_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @MainActor
    private func waitUntil(_ timeout: TimeInterval = 3.0, condition: @MainActor () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(25))
        }
        return false
    }

    func testMorandiPalettesAndStationMapping() {
        XCTAssertEqual(MorandiPalette.allPalettes.count, 8)
        XCTAssertEqual(MorandiPalette.byIndex(0).key, "dusty_rose")
        XCTAssertTrue(MorandiPalette.byIndex(3).key == "oat_khaki" && MorandiPalette.byIndex(3).isLight)
        XCTAssertTrue(MorandiPalette.byIndex(6).key == "celadon_porcelain" && MorandiPalette.byIndex(6).isLight)
        XCTAssertFalse(MorandiPalette.byIndex(1).isLight)
        XCTAssertEqual(MorandiPalette.byKey("oat_aluminum")?.paletteIndex, 3)
        XCTAssertEqual(MorandiPalette.byIndex(8).key, "dusty_rose")
        XCTAssertEqual(Set(FmStation.defaultStations.map(\.paletteIndex)).count, 7)
        XCTAssertTrue(FmStation.defaultStations.allSatisfy { (0..<8).contains($0.paletteIndex) })
    }

    func testVisibleVocalLinesAndLyricTimings() {
        let raw = "[intro]\n\n[verse]\nLine one\n[instrumental solo with warm electric guitar]\n[chorus]\nSecond longer line\n[outro]\n"
        let lines = RadioViewModel.visibleVocalLines(from: raw)
        XCTAssertEqual(lines, ["Line one", "Second longer line"])
        let timings = [
            LyricLineTiming(lineIndex: 0, startMs: 4_000, endMs: 7_500),
            LyricLineTiming(lineIndex: 1, startMs: 8_000, endMs: 12_000),
        ]
        XCTAssertNil(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 1_500, durationMs: 15_000, timings: timings))
        XCTAssertEqual(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 4_000, durationMs: 15_000, timings: timings), 0)
        XCTAssertEqual(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 9_000, durationMs: 15_000, timings: timings), 1)
        // Validated empty timings (all-unsung) stay nil instead of falling back proportionally.
        XCTAssertNil(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 5_000, durationMs: 10_000, timings: []))
        // Fallback linear interpolation without timings (nil)
        XCTAssertEqual(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 1_000, durationMs: 10_000, timings: nil), 0)
        XCTAssertEqual(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 8_000, durationMs: 10_000, timings: nil), 1)
    }

    @MainActor
    func testRadioViewModelDemoPlaybackFavoriteAndCrud() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let warmup = FakeWarmupPort(), initRec = InitRecorder()
        let realEngine = DemoBellbirdEngine(durationSecs: 1.5) { initRec.record($0, $1) }
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: warmup)
        let vm = RadioViewModel(realEngine: realEngine, demoEngine: DemoBellbirdEngine(durationSecs: 1.5), trackStore: trackStore, modelStore: modelStore, outputPort: SilentAudioPort(), nowPlayingPort: SilentNowPlayingPort())
        XCTAssertTrue(vm.isDemoMode)

        // Play demo track, verify archive + natural endless continuation + unique IDs
        vm.togglePlayPause()
        let continued = await waitUntil { vm.recentTracks.count >= 2 }
        XCTAssertTrue(continued)
        XCTAssertEqual(Set(vm.recentTracks.map(\.id)).count, vm.recentTracks.count)
        let latest = try XCTUnwrap(vm.recentTracks.first)
        vm.playCachedTrack(latest)
        vm.toggleFavoriteCurrent()
        XCTAssertTrue(vm.currentTrackIsFavorite)
        XCTAssertEqual(vm.favorites.count, 1)
        let fav = vm.favorites[0]
        vm.playFavorite(fav)
        vm.playMoreLike(fav)

        vm.selectStation(vm.stations[2])
        XCTAssertEqual(vm.currentStation.id, vm.stations[2].id)
        vm.seek(ms: 500)
        XCTAssertEqual(vm.elapsedMs, 500)

        // Custom station & lyric draft CRUD
        let custom = FmStation(id: "custom_rain", name: "Rain", frequencyMhz: 100.4, caption: "rainy vinyl keys", bpm: 80, keyscale: "D minor", paletteIndex: 6)
        vm.saveCustomStation(custom)
        XCTAssertTrue(vm.stations.contains { $0.id == "custom_rain" })
        vm.deleteCustomStation(id: "custom_rain")
        XCTAssertFalse(vm.stations.contains { $0.id == "custom_rain" })

        let draft = LyricDraft(id: "draft_test", title: "Test", text: "[verse]\nHello night", inRadioPool: false, updatedAtMs: 100)
        vm.saveLyricDraft(draft)
        vm.toggleLyricInRadioPool(id: "draft_test")
        XCTAssertTrue(vm.lyricDrafts.first { $0.id == "draft_test" }?.inRadioPool == true)
        vm.deleteLyricDraft(id: "draft_test")
        XCTAssertFalse(vm.lyricDrafts.contains { $0.id == "draft_test" })

        // Local model import resets playbackState, warms up, and calls realEngine.initModel
        let localModel = root.appendingPathComponent("local_ace")
        let coremlDir = localModel.appendingPathComponent("accel/coreml/stage_a.mlmodelc")
        try FileManager.default.createDirectory(at: coremlDir, withIntermediateDirectories: true)
        try Data("stub".utf8).write(to: localModel.appendingPathComponent("model.qtts"))
        try Data("{}".utf8).write(to: localModel.appendingPathComponent("accel/coreml/accel_bundle_manifest.json"))
        vm.importLocalModelDirectory(at: localModel)
        XCTAssertEqual(vm.playbackState, .idle)
        XCTAssertFalse(vm.isDemoMode)
        vm.warmupActiveModel()
        let warmed = await waitUntil { vm.activePack?.warmedUp == true && !vm.isWarmingUp }
        XCTAssertTrue(warmed)
        XCTAssertEqual(warmup.names(), ["stage_a"])
        vm.togglePlayPause()
        let inited = await waitUntil { !initRec.snapshot().isEmpty }
        XCTAssertTrue(inited)
        XCTAssertTrue(initRec.snapshot()[0].0.hasSuffix("/model.qtts"))
        XCTAssertTrue(initRec.snapshot()[0].1.hasSuffix("/accel/coreml"))
    }

    func testLocalizedStationDisplayNamesAndCleanLyricPreview() {
        let expected: [String: String] = [
            "lofi_piano": "深夜钢琴", "rainy_jazz": "雨夜爵士", "morning_folk": "晨光木吉他",
            "focus_ambient": "专注白噪", "city_pop": "日落合成器", "tea_chamber": "茶室弦乐", "indie_vocal": "轻吟民谣",
        ]
        for st in FmStation.defaultStations {
            XCTAssertEqual(st.localizedDisplayName, expected[st.id])
        }
        let custom = FmStation(id: "custom_my_tape", name: "My Tape", frequencyMhz: 99.2, caption: "warm tape", bpm: 88, keyscale: "C major")
        XCTAssertEqual(custom.localizedDisplayName, "My Tape")
        let inlinePreview = RadioViewModel.cleanLyricPreview("[verse] 第一行 [instrumental] [chorus] 第二行")
        XCTAssertEqual(inlinePreview, "第一行 · 第二行")
        XCTAssertFalse(inlinePreview.contains("["))
    }

    @MainActor
    func testInChassisNavigationComposerTuneLyricAndBootLifecycle() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let vm = RadioViewModel(realEngine: DemoBellbirdEngine(durationSecs: 1.5), demoEngine: DemoBellbirdEngine(durationSecs: 1.5), trackStore: trackStore, modelStore: modelStore, outputPort: SilentAudioPort(), nowPlayingPort: SilentNowPlayingPort())

        XCTAssertEqual(vm.currentRoute, .stage)
        vm.navigate(to: .composer)
        XCTAssertEqual(vm.currentRoute, .composer)
        XCTAssertTrue(vm.lastNavigationForward)
        vm.navigate(to: .library(.playlist))
        vm.navigate(to: .library(.favorites))
        XCTAssertEqual(vm.routeStack.count, 3)
        vm.popRoute()
        XCTAssertEqual(vm.currentRoute, .library(.playlist))
        XCTAssertFalse(vm.lastNavigationForward)
        vm.navigate(to: .composer)
        XCTAssertEqual(vm.currentRoute, .composer)
        XCTAssertEqual(vm.routeStack.count, 1)
        vm.popToRoot()
        XCTAssertEqual(vm.currentRoute, .stage)

        let target = vm.stations[3]
        vm.navigate(to: .composer)
        vm.applyComposerTune(station: target, bpm: 108, caption: "crisp tape synth", renderMode: .studio, playNow: true)
        XCTAssertEqual(vm.currentRoute, .stage)
        XCTAssertEqual(vm.currentStation.id, target.id)
        XCTAssertEqual(vm.previousStationFrequencyMhz, vm.stations[0].frequencyMhz)
        XCTAssertEqual(vm.customBpmOverride, 108)
        XCTAssertEqual(vm.customCaptionOverride, "crisp tape synth")
        XCTAssertEqual(vm.renderMode, .studio)

        vm.navigate(to: .lyrics(nil))
        vm.saveAndSingLyric(id: vm.lyricDrafts.first?.id, title: "雨夜来信", rawLyrics: "[verse]\n灯影落在窗台")
        XCTAssertEqual(vm.currentRoute, .stage)
        XCTAssertTrue(vm.lyricDrafts.contains { $0.title == "雨夜来信" && !$0.isBuiltIn })

        vm.previewChoreographyProgress = 0.55
        XCTAssertEqual(vm.generationProgressFraction, 0.55, accuracy: 0.001)
        vm.previewChoreographyProgress = nil

        let localModel = root.appendingPathComponent("local_boot")
        try FileManager.default.createDirectory(at: localModel.appendingPathComponent("accel/coreml/stage_a.mlmodelc"), withIntermediateDirectories: true)
        try Data("stub".utf8).write(to: localModel.appendingPathComponent("model.qtts"))
        try Data("{}".utf8).write(to: localModel.appendingPathComponent("accel/coreml/accel_bundle_manifest.json"))
        vm.importLocalModelDirectory(at: localModel)
        vm.togglePlayPause()
        let settled = await waitUntil { !vm.isBootstrappingModel && vm.bootProgress == 1.0 }
        XCTAssertTrue(settled)
        XCTAssertEqual(vm.bootStepIndex, 2)
    }

    @MainActor
    func testRound2OverridesReturnBoolsAndBootstrapReset() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let vm = RadioViewModel(realEngine: DemoBellbirdEngine(durationSecs: 1.5), demoEngine: DemoBellbirdEngine(durationSecs: 1.5), trackStore: trackStore, modelStore: modelStore, outputPort: SilentAudioPort(), nowPlayingPort: SilentNowPlayingPort())

        let badStation = FmStation(id: vm.stations[0].id, name: "Dup", frequencyMhz: 101.2, caption: "cap", bpm: 90, keyscale: "C major")
        XCTAssertFalse(vm.saveCustomStation(badStation))
        XCTAssertFalse(vm.deleteCustomStation(id: vm.stations[0].id))
        XCTAssertFalse(vm.saveAndSingLyric(id: nil, title: "空", rawLyrics: "   "))

        vm.navigate(to: .composer)
        vm.applyComposerTune(station: vm.stations[0], bpm: 112, caption: "warm tape", renderMode: .balanced, playNow: false, popToRoot: false)
        XCTAssertEqual(vm.currentRoute, .composer)
        XCTAssertEqual(vm.customBpmOverride, 112)
        XCTAssertEqual(vm.customCaptionOverride, "warm tape")

        vm.togglePlayPause()
        let archived = await waitUntil { !vm.recentTracks.isEmpty }
        XCTAssertTrue(archived)
        let cached = try XCTUnwrap(vm.recentTracks.first)
        vm.playCachedTrack(cached)
        vm.toggleFavoriteCurrent()
        let fav = try XCTUnwrap(vm.favorites.first)
        vm.selectStation(vm.stations[2])
        vm.applyComposerTune(station: vm.stations[2], bpm: 120, caption: "bright", renderMode: .fast, playNow: false, popToRoot: true)
        vm.playFavorite(fav)
        XCTAssertEqual(vm.currentStation.id, fav.stationId)
        XCTAssertEqual(vm.previousStationFrequencyMhz, vm.stations[2].frequencyMhz)
        XCTAssertNil(vm.customBpmOverride)
        XCTAssertNil(vm.customCaptionOverride)

        let okLyric = vm.saveAndSingLyric(id: nil, title: "锁定测试", rawLyrics: "[verse]\n静夜微风")
        XCTAssertTrue(okLyric)
        vm.toggleLyricLock()
        vm.nextTrack()
        XCTAssertTrue(vm.currentLyrics.contains("静夜微风"))

        let localModel = root.appendingPathComponent("local_cancel")
        try FileManager.default.createDirectory(at: localModel.appendingPathComponent("accel/coreml/stage_a.mlmodelc"), withIntermediateDirectories: true)
        try Data("stub".utf8).write(to: localModel.appendingPathComponent("model.qtts"))
        try Data("{}".utf8).write(to: localModel.appendingPathComponent("accel/coreml/accel_bundle_manifest.json"))
        vm.importLocalModelDirectory(at: localModel)
        vm.togglePlayPause()
        vm.cancelBootstrap()
        XCTAssertFalse(vm.isBootstrappingModel)
        XCTAssertEqual(vm.playbackState, .idle)
        vm.togglePlayPause()
        vm.playCachedTrack(cached)
        XCTAssertFalse(vm.isBootstrappingModel)
    }

    func testDisplayTitleStripsLegacySeedSuffixAndPreservesCustomTitles() {
        let piano = FmStation.defaultStations[0]
        XCTAssertEqual(RadioViewModel.displayTitle(for: "深夜钢琴 · #2048", station: piano, seed: 2048), "深夜钢琴")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "深夜钢琴 · #2048", station: piano, seed: 999), "深夜钢琴 · #2048")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Lo-Fi Piano · #42", station: piano), "深夜钢琴")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Rainy Jazz · #7", station: piano), "雨夜爵士")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Lo-Fi Piano", station: piano), "Lo-Fi Piano")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "雨夜来信 · #12", station: piano), "雨夜来信 · #12")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "   ", station: piano), "")
        let custom = FmStation(id: "custom_tape", name: "晚间磁带", frequencyMhz: 100.2, caption: "tape", bpm: 84, keyscale: "C minor")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "晚间磁带 · #991", station: custom), "晚间磁带")
        let err = RadioViewModel.friendlyModelError(ModelStoreError.invalidPath("/secret/stage.mlmodelc"), fallback: "加载失败")
        XCTAssertFalse(err.contains("mlmodelc") || err.contains("/secret"))
    }

    @MainActor
    func testComposerDraftUnfavoriteConfirmationAndDebounceRegression() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let audioPort = SilentAudioPort()
        let vm = RadioViewModel(realEngine: DemoBellbirdEngine(durationSecs: 1.5), demoEngine: DemoBellbirdEngine(durationSecs: 1.5), trackStore: trackStore, modelStore: modelStore, outputPort: audioPort, nowPlayingPort: SilentNowPlayingPort())

        // Preview palette & draft stay isolated from active station and playback
        let baseStationId = vm.currentStation.id
        vm.composerDraft = ComposerDraft(station: vm.stations[3], bpm: 96, caption: "soft glass", renderMode: .studio)
        vm.previewPaletteIndex = vm.stations[3].paletteIndex
        XCTAssertEqual(vm.palette.paletteIndex, vm.stations[3].paletteIndex)
        XCTAssertEqual(vm.currentStation.id, baseStationId)
        let custom = FmStation(id: "custom_no_hijack", name: "夜晚电台", frequencyMhz: 100.6, caption: "warm tape", bpm: 88, keyscale: "C minor")
        XCTAssertTrue(vm.saveCustomStation(custom))
        XCTAssertEqual(vm.currentStation.id, baseStationId)
        vm.composerDraft = nil
        vm.previewPaletteIndex = nil
        XCTAssertEqual(vm.currentStation.id, baseStationId)
        XCTAssertNil(vm.customBpmOverride)

        // Lyric validation rejects pure punctuation/instrumental and preserves inRadioPool on edit
        XCTAssertFalse(vm.saveAndSingLyric(id: nil, title: "间奏", rawLyrics: "[instrumental]"))
        XCTAssertFalse(vm.saveAndSingLyric(id: nil, title: "标点", rawLyrics: "[verse]\n……？！"))
        let manual = LyricDraft(id: "draft_manual", title: "手动词", text: "[verse]\n原句", inRadioPool: false, updatedAtMs: 100)
        XCTAssertTrue(vm.saveLyricDraft(manual))
        XCTAssertTrue(vm.saveAndSingLyric(id: "draft_manual", title: "手动词", rawLyrics: "[verse]\n灯塔照亮海面"))
        XCTAssertEqual(vm.lyricDrafts.first { $0.id == "draft_manual" }?.inRadioPool, false)
        XCTAssertEqual(vm.currentTitle, "手动词")

        // Unified unfavorite confirmation protects against bypass deletion
        let archived = await waitUntil { !vm.recentTracks.isEmpty }
        XCTAssertTrue(archived)
        vm.playCachedTrack(vm.recentTracks[0])
        vm.requestToggleFavoriteCurrent()
        XCTAssertEqual(vm.favorites.count, 1)
        vm.requestToggleFavoriteCurrent()
        XCTAssertNotNil(vm.pendingUnfavorite)
        XCTAssertEqual(vm.favorites.count, 1)
        vm.confirmRemoveFavorite()
        XCTAssertTrue(vm.favorites.isEmpty)
        XCTAssertNil(vm.pendingUnfavorite)

        // applyComposerTune cancels pending selectStation debounce without spawning a second track
        audioPort.setCompletionDelayMs(800)
        vm.playCachedTrack(vm.recentTracks[0])
        let playing = await waitUntil { vm.playbackState == .playing }
        XCTAssertTrue(playing)
        let sessionBefore = vm.currentTrackSessionKey
        vm.selectStation(vm.stations[2])
        vm.applyComposerTune(station: vm.stations[4], bpm: 116, caption: "bright synth", renderMode: .balanced, playNow: false, popToRoot: true)
        try? await Task.sleep(for: .milliseconds(320))
        XCTAssertEqual(vm.currentStation.id, vm.stations[4].id)
        XCTAssertEqual(vm.currentTrackSessionKey, sessionBefore)
    }

    @MainActor
    func testBackgroundPrebufferAndInstantSkipToStagedStream() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let demo = CountingDemoEngine(durationSecs: 2.0), audioPort = SilentAudioPort()
        audioPort.setCompletionDelayMs(250)
        let vm = RadioViewModel(realEngine: demo, demoEngine: demo, trackStore: trackStore, modelStore: modelStore, outputPort: audioPort, nowPlayingPort: SilentNowPlayingPort())

        vm.togglePlayPause()
        let firstPrebuffered = await waitUntil(4.0) { vm.playbackState == .playing && demo.opens() >= 2 }
        XCTAssertTrue(firstPrebuffered)
        let firstKey = vm.currentTrackSessionKey

        // Instant skip switches to prebuffered track and triggers the next prebuffer
        vm.nextTrack()
        let skipped = await waitUntil(4.0) { vm.currentTrackSessionKey != firstKey && vm.playbackState == .playing && demo.opens() >= 3 }
        XCTAssertTrue(skipped)

        // Local WAV playback also triggers background prebuffer
        let archived = await waitUntil(4.0) { !vm.recentTracks.isEmpty }
        XCTAssertTrue(archived)
        let cached = try XCTUnwrap(vm.recentTracks.first)
        let opensBeforeLocal = demo.opens()
        vm.playCachedTrack(cached)
        let localPrebuffered = await waitUntil(4.0) { demo.opens() > opensBeforeLocal }
        XCTAssertTrue(localPrebuffered)
    }

    @MainActor
    func testPauseAndSwitchStationClearsStagedPrebuffer() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let demo = CountingDemoEngine(durationSecs: 2.0), audioPort = SilentAudioPort()
        audioPort.setCompletionDelayMs(120)
        let vm = RadioViewModel(realEngine: demo, demoEngine: demo, trackStore: trackStore, modelStore: modelStore, outputPort: audioPort, nowPlayingPort: SilentNowPlayingPort())

        vm.togglePlayPause()
        let prebuffered = await waitUntil(4.0) { vm.playbackState == .playing && demo.opens() >= 2 }
        XCTAssertTrue(prebuffered)
        let sessionA = vm.currentTrackSessionKey

        // Pause on station A, switch to station B, then resume: after A finishes, B's new track must play instead of A's prebuffer
        vm.togglePlayPause()
        let paused = await waitUntil(2.0) { vm.playbackState == .paused }
        XCTAssertTrue(paused)
        let stationB = vm.stations[1]
        vm.selectStation(stationB)
        XCTAssertEqual(vm.currentStation.id, stationB.id)
        vm.togglePlayPause()
        let switchedToB = await waitUntil(4.0) { vm.currentTrackSessionKey != sessionA && vm.currentTrackSessionKey.hasPrefix("trk_\(stationB.id)_") }
        XCTAssertTrue(switchedToB)
    }

    @MainActor
    func testReserveStageTokenRejectsStaleTokenAcrossClearAndRebuild() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let wav = root.appendingPathComponent("slot.wav")
        let pcm2s = Data(count: 48_000 * 2 * 4)
        try DemoBellbirdEngine().writeWavAtomic(path: wav.path, pcm: pcm2s, sampleRate: 48_000)

        let host1 = AppleAudioHost(engine: DemoBellbirdEngine(), outputPort: SilentAudioPort(), nowPlayingPort: SilentNowPlayingPort())
        let staleTok = host1.reserveStageToken()
        host1.clearStagedNext()
        let freshTok = host1.reserveStageToken()
        XCTAssertNotEqual(staleTok, freshTok)
        XCTAssertFalse(try host1.stageNextWav(url: wav, segmentId: "stale", expectedGeneration: host1.currentGeneration, expectedStageToken: staleTok))
        XCTAssertFalse(host1.hasStagedNext)
        XCTAssertTrue(try host1.stageNextWav(url: wav, segmentId: "fresh", expectedGeneration: host1.currentGeneration, expectedStageToken: freshTok))
        XCTAssertTrue(host1.hasStagedNext)

        // End-to-end RadioViewModel check: stale detached stageNextWav rollback from an old Host
        // must never wipe the same-numbered token slot reserved on a rebuilt Host.
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let localModel = root.appendingPathComponent("local_rebuild")
        try FileManager.default.createDirectory(at: localModel.appendingPathComponent("accel/coreml/stage_a.mlmodelc"), withIntermediateDirectories: true)
        try Data("stub".utf8).write(to: localModel.appendingPathComponent("model.qtts"))
        try Data("{}".utf8).write(to: localModel.appendingPathComponent("accel/coreml/accel_bundle_manifest.json"))
        let pack = try modelStore.registerLocalDirectory(at: localModel)

        let wav1 = root.appendingPathComponent("c1.wav"), wav2 = root.appendingPathComponent("c2.wav")
        try DemoBellbirdEngine().writeWavAtomic(path: wav1.path, pcm: pcm2s, sampleRate: 48_000)
        try DemoBellbirdEngine().writeWavAtomic(path: wav2.path, pcm: pcm2s, sampleRate: 48_000)
        let c1 = CachedTrack(id: "c1_track", title: "Track 1", prompt: "piano", bpm: 84, keyscale: "C minor", durationMs: 2_000, seed: 11, stationId: "lofi_piano", createdAtMs: 100)
        let f2 = FavoriteTrack(id: "f2_track", title: "Track 2", prompt: "piano", bpm: 84, keyscale: "C minor", durationMs: 2_000, seed: 22, stationId: "lofi_piano", createdAtMs: 200)
        _ = try trackStore.registerCachedTrack(c1, wavSourceUrl: wav1, moveSource: false)
        _ = try trackStore.saveFavorite(f2, wavSourceUrl: wav2)

        let audioPort = SilentAudioPort()
        audioPort.setCompletionDelayMs(80)
        final class AlternatingRoll: @unchecked Sendable {
            private let lock = NSLock()
            private var flip = false
            func next() -> Double {
                lock.lock()
                defer { lock.unlock() }
                flip.toggle()
                return flip ? 0.99 : 0.0
            }
        }
        let roll = AlternatingRoll()
        let vm = RadioViewModel(
            realEngine: DemoBellbirdEngine(durationSecs: 2.0),
            demoEngine: DemoBellbirdEngine(durationSecs: 2.0),
            trackStore: trackStore,
            modelStore: modelStore,
            scheduler: EndlessRadioScheduler(nextRandom01: { roll.next() }),
            outputPort: audioPort,
            nowPlayingPort: SilentNowPlayingPort()
        )
        XCTAssertFalse(vm.isDemoMode)
        let storedC1 = try XCTUnwrap(vm.recentTracks.first { $0.id == "c1_track" })

        // Kick off detached stageNextWav (tok=1) on host1, immediately rebuild host2 (also tok=1) and play c1
        vm.playCachedTrack(storedC1)
        vm.activateModelPack(id: pack.id)
        vm.playCachedTrack(storedC1)

        // When c1 finishes on host2, f2 must still seamlessly activate via host2's intact stagedMeta/stagedToken
        let activatedF2 = await waitUntil(4.0) { vm.currentTrackSessionKey == "f2_track" && vm.playbackState == .playing }
        XCTAssertTrue(activatedF2)
    }

    @MainActor
    func testDraftLifecycleComposerIsolationAndFullBpmRange() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let vm = RadioViewModel(realEngine: DemoBellbirdEngine(durationSecs: 1.5), demoEngine: DemoBellbirdEngine(durationSecs: 1.5), trackStore: trackStore, modelStore: modelStore, outputPort: SilentAudioPort(), nowPlayingPort: SilentNowPlayingPort())

        // 1. Per-station edits persist while composer stays in stack and clear when popped
        vm.navigate(to: .composer)
        vm.previewPaletteIndex = vm.stations[1].paletteIndex
        vm.composerStationEdits[vm.stations[0].id] = StationEditDraft(bpm: 50, caption: "slow piano")
        vm.composerStationEdits[vm.stations[1].id] = StationEditDraft(bpm: 180, caption: "fast jazz")
        vm.composerDraft = ComposerDraft(station: vm.stations[1], bpm: 180, caption: "fast jazz", renderMode: .studio)
        XCTAssertEqual(vm.composerStationEdits[vm.stations[0].id]?.bpm, 50)
        XCTAssertEqual(vm.composerStationEdits[vm.stations[1].id]?.bpm, 180)
        vm.popRoute()
        XCTAssertNil(vm.composerDraft)
        XCTAssertNil(vm.previewPaletteIndex)
        XCTAssertTrue(vm.composerStationEdits.isEmpty)

        // 2. Onboarding keeps previewPaletteIndex until popped
        vm.navigate(to: .onboarding)
        vm.previewPaletteIndex = 5
        XCTAssertEqual(vm.previewPaletteIndex, 5)
        vm.popRoute()
        XCTAssertNil(vm.previewPaletteIndex)

        // 3. Mixed stack with .composer buried under library does NOT commit composerDraft,
        //    whereas direct [.composer, .lyrics(nil)] DOES commit it.
        let baseStation = vm.currentStation
        vm.navigate(to: .composer)
        vm.composerDraft = ComposerDraft(station: vm.stations[3], bpm: 132, caption: "stale draft", renderMode: .studio)
        vm.navigate(to: .library(.playlist))
        vm.navigate(to: .library(.lyrics))
        vm.navigate(to: .lyrics(nil))
        XCTAssertTrue(vm.saveAndSingLyric(id: nil, title: "混合栈新词", rawLyrics: "[verse]\n夜色安静下来"))
        XCTAssertEqual(vm.currentStation.id, baseStation.id)
        XCTAssertNil(vm.customBpmOverride)
        XCTAssertNil(vm.customCaptionOverride)
        XCTAssertNil(vm.composerDraft)

        vm.navigate(to: .composer)
        vm.composerDraft = ComposerDraft(station: vm.stations[3], bpm: 132, caption: "direct draft", renderMode: .studio)
        vm.navigate(to: .lyrics(nil))
        XCTAssertTrue(vm.saveAndSingLyric(id: nil, title: "直达新词", rawLyrics: "[verse]\n微风轻轻吹"))
        XCTAssertEqual(vm.currentStation.id, vm.stations[3].id)
        XCTAssertEqual(vm.customBpmOverride, 132)
        XCTAssertEqual(vm.customCaptionOverride, "direct draft")

        // 4. Keyed lyric drafts survive nested dual-draft editing and pop independently
        let draftA = LyricDraft(id: "draft_a", title: "词稿A", text: "[verse]\n旧句A", updatedAtMs: 1)
        let draftB = LyricDraft(id: "draft_b", title: "词稿B", text: "[verse]\n旧句B", updatedAtMs: 2)
        let keyA = ChassisRoute.lyrics(draftA).id
        let keyB = ChassisRoute.lyrics(draftB).id
        vm.navigate(to: .lyrics(draftA))
        vm.lyricEditorDrafts[keyA] = LyricEditorDraft(routeKey: keyA, title: "未存A", blocks: [LyricBlock(kind: .verse, text: "保留A")])
        vm.navigate(to: .lyrics(draftB))
        vm.lyricEditorDrafts[keyB] = LyricEditorDraft(routeKey: keyB, title: "未存B", blocks: [LyricBlock(kind: .verse, text: "保留B")])
        vm.popRoute()
        XCTAssertNil(vm.lyricEditorDrafts[keyB])
        XCTAssertEqual(vm.lyricEditorDrafts[keyA]?.title, "未存A")
        XCTAssertEqual(vm.lyricEditorDrafts[keyA]?.blocks.first?.text, "保留A")
        vm.popRoute()
        XCTAssertTrue(vm.lyricEditorDrafts.isEmpty)

        let editorKey = ChassisRoute.stationEditor(nil).id
        vm.navigate(to: .stationEditor(nil))
        vm.stationEditorDraft = StationEditorDraft(routeKey: editorKey, name: "慢速磁带", caption: "warm tape", freq: 101.4, bpm: 50, paletteIndex: 6)
        vm.navigate(to: .modelSetup)
        XCTAssertEqual(vm.stationEditorDraft?.bpm, 50)
        vm.popRoute()
        XCTAssertEqual(vm.stationEditorDraft?.name, "慢速磁带")
        vm.popRoute()
        XCTAssertNil(vm.stationEditorDraft)

        // 5. Custom 50 BPM and 180 BPM stations save, tune without clamping, and restore via resolvedComposerDraft
        let slowStation = FmStation(id: "custom_slow50", name: "慢板", frequencyMhz: 102.2, caption: "slow felt", bpm: 50, keyscale: "C minor")
        let fastStation = FmStation(id: "custom_fast180", name: "疾走", frequencyMhz: 102.6, caption: "fast break", bpm: 180, keyscale: "D minor")
        XCTAssertTrue(vm.saveCustomStation(slowStation))
        XCTAssertTrue(vm.saveCustomStation(fastStation))
        vm.applyComposerTune(station: slowStation, bpm: 50, caption: "slow felt", renderMode: .fast, playNow: false)
        XCTAssertEqual(vm.customBpmOverride, 50)
        vm.applyComposerTune(station: fastStation, bpm: 180, caption: "fast break", renderMode: .balanced, playNow: false)
        XCTAssertEqual(vm.customBpmOverride, 180)
        vm.navigate(to: .composer)
        XCTAssertEqual(vm.resolvedComposerDraft(for: fastStation).bpm, 180)
        vm.composerStationEdits[fastStation.id] = StationEditDraft(bpm: 180, caption: "fast break")
        vm.composerDraft = ComposerDraft(station: slowStation, bpm: 50, caption: "slow felt", renderMode: .balanced)
        XCTAssertEqual(vm.resolvedComposerDraft(for: fastStation).bpm, 180)
        vm.popRoute()
    }

    @MainActor
    private func makePreloadFixture(root: URL, engine: CountingDemoEngine, holdCompletions: Bool = true) throws -> (RadioViewModel, CachedTrack, SilentAudioPort) {
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let localModel = root.appendingPathComponent("local_preload")
        try FileManager.default.createDirectory(at: localModel.appendingPathComponent("accel/coreml/stage_a.mlmodelc"), withIntermediateDirectories: true)
        try Data("stub".utf8).write(to: localModel.appendingPathComponent("model.qtts"))
        try Data("{}".utf8).write(to: localModel.appendingPathComponent("accel/coreml/accel_bundle_manifest.json"))
        _ = try modelStore.registerLocalDirectory(at: localModel)

        let wav = root.appendingPathComponent("seed_cached.wav")
        try DemoBellbirdEngine().writeWavAtomic(path: wav.path, pcm: Data(count: 48_000 * 2 * 4), sampleRate: 48_000)
        let cached = CachedTrack(id: "cached_cold_start", title: "Cold Cached", prompt: "piano", bpm: 84, keyscale: "C minor", durationMs: 2_000, seed: 42, stationId: "lofi_piano", createdAtMs: 100)
        _ = try trackStore.registerCachedTrack(cached, wavSourceUrl: wav, moveSource: false)

        let audioPort = SilentAudioPort()
        audioPort.setCompletionDelayMs(20)
        audioPort.setHoldCompletions(holdCompletions)
        let vm = RadioViewModel(
            realEngine: engine,
            demoEngine: DemoBellbirdEngine(durationSecs: 2.0),
            trackStore: trackStore,
            modelStore: modelStore,
            scheduler: EndlessRadioScheduler(nextRandom01: { 0.99 }),
            outputPort: audioPort,
            nowPlayingPort: SilentNowPlayingPort()
        )
        return (vm, try XCTUnwrap(vm.recentTracks.first { $0.id == "cached_cold_start" }), audioPort)
    }

    @MainActor
    func testCachedPlaybackSilentlyPreloadsModelAndPrebuffersNextFreshTrack() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = CountingDemoEngine(durationSecs: 2.0)
        let (vm, cached, audioPort) = try makePreloadFixture(root: root, engine: engine)
        XCTAssertFalse(vm.isDemoMode)

        // Hold cached WAV completions so cached track CANNOT end before background preload + prebuffer finish.
        vm.playCachedTrack(cached)
        XCTAssertFalse(vm.isBootstrappingModel)
        XCTAssertNil(vm.errorMessage)

        let preloadedWhileStillPlayingCached = await waitUntil(4.0) {
            vm.currentTrackSessionKey == cached.id && vm.playbackState == .playing && engine.inits() == 1 && engine.opens() == 1 && engine.closed() == 1
        }
        XCTAssertTrue(preloadedWhileStillPlayingCached)
        XCTAssertFalse(vm.isBootstrappingModel)

        // Release cached track completion: must seamlessly relay to the already-completed prebuffered fresh track directly in .playing without a second init.
        audioPort.setHoldCompletions(false)
        let transitionedToFresh = await waitUntil(4.0) {
            vm.currentTrackSessionKey != cached.id && vm.currentTrackSessionKey.hasPrefix("trk_lofi_piano_") && vm.playbackState == .playing
        }
        XCTAssertTrue(transitionedToFresh)
        XCTAssertEqual(vm.playbackState, .playing)
        XCTAssertEqual(engine.inits(), 1)
        XCTAssertNil(vm.errorMessage)
    }

    @MainActor
    func testForegroundLaunchJoinsInFlightSilentPreloadWithoutDuplicateInit() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let releaseInit = DispatchSemaphore(value: 0)
        defer { releaseInit.signal() }
        let engine = CountingDemoEngine(durationSecs: 2.0) {
            _ = releaseInit.wait(timeout: .now() + 5)
        }
        let (vm, cached, audioPort) = try makePreloadFixture(root: root, engine: engine)

        vm.playCachedTrack(cached)
        let initStarted = await waitUntil(3.0) { engine.inits() == 1 && vm.currentTrackSessionKey == cached.id }
        XCTAssertTrue(initStarted)
        XCTAssertFalse(vm.isBootstrappingModel)

        vm.nextTrack()
        XCTAssertTrue(vm.isBootstrappingModel)
        XCTAssertEqual(engine.inits(), 1)
        XCTAssertEqual(engine.opens(), 0)

        audioPort.setHoldCompletions(false)
        releaseInit.signal()
        let launched = await waitUntil(4.0) {
            !vm.isBootstrappingModel && vm.playbackState == .playing && engine.opens() >= 1 && vm.currentTrackSessionKey != cached.id
        }
        XCTAssertTrue(launched)
        XCTAssertEqual(engine.inits(), 1)
        XCTAssertEqual(vm.bootProgress, 1.0)
        XCTAssertNil(vm.errorMessage)
    }

    @MainActor
    func testLanguagePreferencePersistenceRadioPoolAndBilingualTitles() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let suiteName = "bellbird.l10n.test.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let vm = RadioViewModel(
            realEngine: DemoBellbirdEngine(durationSecs: 1.5),
            demoEngine: DemoBellbirdEngine(durationSecs: 1.5),
            trackStore: trackStore, modelStore: modelStore,
            outputPort: SilentAudioPort(), nowPlayingPort: SilentNowPlayingPort(),
            localeIdentifier: "ja-JP", defaults: defaults, languagePreferenceKey: "lang.key"
        )

        // Auto falls back to US English on non-Chinese system locales
        XCTAssertEqual(vm.languagePreference, .auto)
        XCTAssertEqual(vm.resolvedLanguage, .english)
        XCTAssertEqual(vm.effectiveLocaleIdentifier, "en-US")
        let englishPool = MusicPromptCompiler.filterRadioPoolDrafts(vm.lyricDrafts, localeIdentifier: vm.effectiveLocaleIdentifier)
        XCTAssertFalse(englishPool.contains { $0.isBuiltIn && MusicPromptCompiler.containsCJK($0.text) })
        XCTAssertTrue(englishPool.contains { $0.id == "lyric_builtin_twilight_hum" })

        // Switching to Chinese persists and enables built-in Chinese lyrics in the random pool
        vm.languagePreference = .chinese
        XCTAssertEqual(defaults.string(forKey: "lang.key"), "chinese")
        XCTAssertEqual(vm.resolvedLanguage, .chinese)
        XCTAssertEqual(vm.effectiveLocaleIdentifier, "zh-Hans")
        let chinesePool = MusicPromptCompiler.filterRadioPoolDrafts(vm.lyricDrafts, localeIdentifier: vm.effectiveLocaleIdentifier)
        XCTAssertTrue(chinesePool.contains { $0.id == "lyric_builtin_last_train" })

        // Reloading restores persisted preference even on English system locale
        let vmReloaded = RadioViewModel(
            realEngine: DemoBellbirdEngine(durationSecs: 1.5),
            demoEngine: DemoBellbirdEngine(durationSecs: 1.5),
            trackStore: trackStore, modelStore: modelStore,
            outputPort: SilentAudioPort(), nowPlayingPort: SilentNowPlayingPort(),
            localeIdentifier: "en-US", defaults: defaults, languagePreferenceKey: "lang.key"
        )
        XCTAssertEqual(vmReloaded.languagePreference, .chinese)
        XCTAssertEqual(vmReloaded.resolvedLanguage, .chinese)

        // Bilingual displayTitle, station names, and mood summaries
        let piano = FmStation.defaultStations[0]
        XCTAssertEqual(piano.displayName(in: .english), "Lo-Fi Piano")
        XCTAssertEqual(piano.displayName(in: .chinese), "深夜钢琴")
        XCTAssertNotNil(piano.moodSummary(in: .english))
        XCTAssertFalse(MusicPromptCompiler.containsCJK(piano.moodSummary(in: .english) ?? ""))
        XCTAssertNotNil(piano.moodSummary(in: .chinese))
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Lo-Fi Piano · #2048", station: piano, seed: 2048, language: .english), "Lo-Fi Piano")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "深夜钢琴 · #2048", station: piano, seed: 2048, language: .english), "Lo-Fi Piano")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Lo-Fi Piano · #2048", station: piano, seed: 2048, language: .chinese), "深夜钢琴")
    }

    @MainActor
    func testR3HotSwitchTitlesPrebufferPoolBiasAndDynamicNotices() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let suiteName = "bellbird.l10n.r3.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let audioPort = SilentAudioPort()
        audioPort.setCompletionDelayMs(200)
        let piano = FmStation.defaultStations[0]

        // 1. Bare instrumental auto-titles hot-switch with language while user vocal titles stay intact
        XCTAssertEqual(RadioViewModel.displayTitle(for: "深夜钢琴", station: piano, language: .english, isInstrumentalAutoTitle: true), "Lo-Fi Piano")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Lo-Fi Piano", station: piano, language: .chinese, isInstrumentalAutoTitle: true), "深夜钢琴")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Lo-Fi Piano", station: piano, language: .chinese, isInstrumentalAutoTitle: false), "Lo-Fi Piano")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Untitled", station: piano, language: .english), "Untitled Lyric")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Untitled", station: piano, language: .chinese), "未命名词稿")

        // 2. Radio pool index selection uses (seed / 3) % count to cover all 3 built-in drafts evenly
        let pickedIndices = Set([0, 3, 6].map { RadioViewModel.pickRadioPoolIndex(seed: UInt64($0), count: 3) })
        XCTAssertEqual(pickedIndices, [0, 1, 2])

        // 3. Language switch invalidates ineligible built-in Chinese vocal prebuffer without interrupting playback
        let localModel = root.appendingPathComponent("local_r3")
        try FileManager.default.createDirectory(at: localModel.appendingPathComponent("accel/coreml/stage_a.mlmodelc"), withIntermediateDirectories: true)
        try Data("stub".utf8).write(to: localModel.appendingPathComponent("model.qtts"))
        try Data("{}".utf8).write(to: localModel.appendingPathComponent("accel/coreml/accel_bundle_manifest.json"))
        _ = try modelStore.registerLocalDirectory(at: localModel)

        let pcm2s = Data(count: 48_000 * 2 * 4)
        let wavPlay = root.appendingPathComponent("play.wav"), wavZh = root.appendingPathComponent("zh.wav")
        try DemoBellbirdEngine().writeWavAtomic(path: wavPlay.path, pcm: pcm2s, sampleRate: 48_000)
        try DemoBellbirdEngine().writeWavAtomic(path: wavZh.path, pcm: pcm2s, sampleRate: 48_000)
        let zhDraft = try XCTUnwrap(LyricDraft.builtInSamples.first { $0.id == "lyric_builtin_last_train" })
        let cPlay = CachedTrack(id: "c_play", title: "深夜钢琴", prompt: "piano", bpm: 84, keyscale: "C minor", durationMs: 2_000, seed: 11, stationId: "lofi_piano", createdAtMs: 100)
        let cZh = CachedTrack(id: "c_zh", title: zhDraft.title, prompt: "piano", lyrics: zhDraft.text, bpm: 84, keyscale: "C minor", durationMs: 2_000, seed: 22, stationId: "lofi_piano", lyricId: zhDraft.id, createdAtMs: 200)
        _ = try trackStore.registerCachedTrack(cPlay, wavSourceUrl: wavPlay, moveSource: false)
        _ = try trackStore.registerCachedTrack(cZh, wavSourceUrl: wavZh, moveSource: false)

        let vm = RadioViewModel(
            realEngine: DemoBellbirdEngine(durationSecs: 2.0),
            demoEngine: DemoBellbirdEngine(durationSecs: 2.0),
            trackStore: trackStore, modelStore: modelStore,
            scheduler: EndlessRadioScheduler(nextRandom01: { 0.99 }),
            outputPort: audioPort, nowPlayingPort: SilentNowPlayingPort(),
            localeIdentifier: "zh-Hans-CN", defaults: defaults, languagePreferenceKey: "lang.r3"
        )
        let storedPlay = try XCTUnwrap(vm.recentTracks.first { $0.id == "c_play" })
        vm.playCachedTrack(storedPlay)
        let started = await waitUntil(2.0) { vm.playbackState == .playing }
        XCTAssertTrue(started)
        try? await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(vm.currentDisplayTitle, "深夜钢琴")
        vm.languagePreference = .english
        XCTAssertEqual(vm.currentTrackSessionKey, "c_play")
        XCTAssertEqual(vm.currentDisplayTitle, "Lo-Fi Piano")
        XCTAssertEqual(vm.playbackState, .playing)

        // 4. Existing errors and untitled lyric drafts hot-switch dynamically with language
        XCTAssertFalse(vm.deleteCustomStation(id: vm.stations[0].id))
        let enErr = try XCTUnwrap(vm.errorMessage)
        XCTAssertTrue(enErr.contains("Built-in"))
        XCTAssertFalse(enErr.contains("内置"))
        vm.languagePreference = .chinese
        let zhErr = try XCTUnwrap(vm.errorMessage)
        XCTAssertTrue(zhErr.contains("内置"))

        XCTAssertTrue(vm.saveLyricDraft(LyricDraft(id: "draft_untitled_r3", title: "", text: "[verse]\nHello world", updatedAtMs: 300)))
        let storedDraft = try XCTUnwrap(vm.lyricDrafts.first { $0.id == "draft_untitled_r3" })
        XCTAssertEqual(storedDraft.title, "Untitled")
        XCTAssertEqual(vm.strings.draftTitle(for: storedDraft.title), "未命名词稿")
        vm.languagePreference = .english
        XCTAssertEqual(vm.strings.draftTitle(for: storedDraft.title), "Untitled Lyric")

        // 5. Persisted preference is readable via AppLanguagePreference.loadFromDefaults
        XCTAssertEqual(AppLanguagePreference.loadFromDefaults(defaults, key: "lang.r3"), .english)
    }

    @MainActor
    func testR4PrebufferInvalidationAndStructuredNotices() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let suiteName = "bellbird.l10n.r4.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let demo = CountingDemoEngine(durationSecs: 2.0), audioPort = SilentAudioPort()
        audioPort.setHoldCompletions(true)

        // Seed 0 -> 0 % 3 == 0 and (0 / 3) % 3 == 0:
        // Chinese pool picks built-in "lyric_builtin_last_train" (末班车)
        // English pool drops built-in Chinese drafts and picks "lyric_builtin_twilight_hum"
        let vm = RadioViewModel(
            realEngine: demo, demoEngine: demo,
            trackStore: trackStore, modelStore: modelStore,
            outputPort: audioPort, nowPlayingPort: SilentNowPlayingPort(),
            localeIdentifier: "zh-Hans-CN", defaults: defaults, languagePreferenceKey: "lang.r4",
            seedGenerator: { 0 }
        )
        vm.togglePlayPause()
        let prebufferedZh = await waitUntil(4.0) { vm.playbackState == .playing && demo.opens() >= 2 }
        XCTAssertTrue(prebufferedZh)
        let playingKey = vm.currentTrackSessionKey
        XCTAssertTrue(vm.currentLyrics.contains("末班车"))

        // Switching to English while playing invalidates the staged built-in Chinese stream
        // without interrupting active playback, and immediately re-stages an English stream
        vm.languagePreference = .english
        XCTAssertEqual(vm.currentTrackSessionKey, playingKey)
        XCTAssertEqual(vm.playbackState, .playing)
        let restagedEn = await waitUntil(4.0) { demo.opens() >= 3 }
        XCTAssertTrue(restagedEn)
        XCTAssertEqual(vm.currentTrackSessionKey, playingKey)

        vm.nextTrack()
        let skippedToEn = await waitUntil(4.0) { vm.currentTrackSessionKey != playingKey && vm.playbackState == .playing }
        XCTAssertTrue(skippedToEn)
        XCTAssertFalse(vm.currentLyrics.contains("末班车"))
        XCTAssertTrue(vm.currentLyrics.contains("Soft light falls"))

        // Structured startup mount error & status notices hot-switch across languages
        vm.reportModelError(ModelStoreError.signatureInvalid("bad"), action: .mount)
        XCTAssertTrue(vm.errorMessage?.contains("Signature") == true)
        vm.languagePreference = .chinese
        XCTAssertTrue(vm.errorMessage?.contains("签名校验") == true)

        vm.reportStatusNotice(.invalidPublicKey)
        XCTAssertTrue(vm.statusMessage?.contains("公钥") == true)
        vm.languagePreference = .english
        XCTAssertTrue(vm.statusMessage?.contains("key format") == true)

        vm.reportStatusNotice(.invalidDroppedModel)
        XCTAssertTrue(vm.statusMessage?.contains(".bbpack") == true)
        vm.reportStatusNotice(.missingAudioFile)
        XCTAssertEqual(vm.statusMessage, BellbirdStrings.english.audioFileMissing)
        vm.languagePreference = .chinese
        XCTAssertEqual(vm.statusMessage, BellbirdStrings.chinese.audioFileMissing)
    }

    @MainActor
    func testLiveLyricAlignmentCachedReplayAndRapidSameTrackReplayFence() async throws {
        final class AlignedStream: BellbirdMusicStreamProtocol, @unchecked Sendable {
            let lyrics: String
            let base: any BellbirdMusicStreamProtocol
            init(lyrics: String, base: any BellbirdMusicStreamProtocol) { (self.lyrics, self.base) = (lyrics, base) }
            func readPcm(maxBytes: Int) throws -> MusicPcmChunk { try base.readPcm(maxBytes: maxBytes) }
            func progress() throws -> MusicProgressSnapshot {
                let p = try base.progress()
                return MusicProgressSnapshot(stage: p.stage, flags: p.flags | 4, current: p.current, total: p.total, emittedSamples: p.emittedSamples)
            }
            func lyricAlignmentJson() throws -> String? {
                let hash = LyricTimingPayload.lyricsSha256Hex(for: lyrics)
                return """
                {"version":1,"source":"ace_lm","lyricsSha256":"\(hash)","durationMs":2000,"confidence":0.95,"lines":[
                  {"lineIndex":0,"text":"First line","sung":true,"startMs":800,"endMs":1500},
                  {"lineIndex":1,"text":"Second line","sung":false,"startMs":0,"endMs":0}
                ]}
                """
            }
            func close() { base.close() }
        }
        final class AlignedDemoEngine: BellbirdEngineProtocol, @unchecked Sendable {
            let base = DemoBellbirdEngine(durationSecs: 1.5)
            let lyrics: String
            init(lyrics: String) { self.lyrics = lyrics }
            func initModel(path: String, cacheDir: String) throws { try base.initModel(path: path, cacheDir: cacheDir) }
            func resetEngine() throws { try base.resetEngine() }
            func modelModality() -> UInt8 { base.modelModality() }
            func musicCapabilitiesJson() throws -> String? { try base.musicCapabilitiesJson() }
            func recommendedDurationMs() -> UInt32 { base.recommendedDurationMs() }
            func resolveDurationMs(requestJson: String) -> UInt32 { base.resolveDurationMs(requestJson: requestJson) }
            func notifyThermalStatus(_ level: AppleThermalLevel) { base.notifyThermalStatus(level) }
            func currentGeneration() -> UInt64 { base.currentGeneration() }
            func crossfadePcm16(tailA: Data, headB: Data, maxFrames: UInt32) throws -> Data { try base.crossfadePcm16(tailA: tailA, headB: headB, maxFrames: maxFrames) }
            func fadeInPcm16(_ pcm: inout Data, startFrame: UInt32, totalFadeFrames: UInt32) throws { try base.fadeInPcm16(&pcm, startFrame: startFrame, totalFadeFrames: totalFadeFrames) }
            func fadeOutPcm16(_ pcm: inout Data, fadeFrames: UInt32) throws { try base.fadeOutPcm16(&pcm, fadeFrames: fadeFrames) }
            func renderToWav(requestJson: String, outWavPath: String, cancelToken: BellbirdCancelToken?, onProgress: (@Sendable (MusicProgressSnapshot) -> Void)?) throws -> MusicRenderOutcome { try base.renderToWav(requestJson: requestJson, outWavPath: outWavPath, cancelToken: cancelToken, onProgress: onProgress) }
            func checkPcmHealth(_ pcm: Data) throws -> PcmHealthSnapshot { try base.checkPcmHealth(pcm) }
            func writeWavAtomic(path: String, pcm: Data, sampleRate: UInt32) throws { try base.writeWavAtomic(path: path, pcm: pcm, sampleRate: sampleRate) }
            func openMusicStream(requestJson: String, cancelToken: BellbirdCancelToken?) throws -> any BellbirdMusicStreamProtocol {
                AlignedStream(lyrics: lyrics, base: try base.openMusicStream(requestJson: requestJson, cancelToken: cancelToken))
            }
        }

        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let audioPort = SilentAudioPort()
        let lyrics = "[verse]\nFirst line\nSecond line"
        let engine = AlignedDemoEngine(lyrics: lyrics)
        let vm = RadioViewModel(realEngine: engine, demoEngine: engine, trackStore: trackStore, modelStore: modelStore, outputPort: audioPort, nowPlayingPort: SilentNowPlayingPort())

        audioPort.setCompletionDelayMs(150)
        XCTAssertTrue(vm.saveAndSingLyric(id: "al_draft", title: "Aligned Song", rawLyrics: lyrics))
        let aligned = await waitUntil(4.0) { vm.currentLyricTimings?.count == 1 }
        XCTAssertTrue(aligned)
        let lines = RadioViewModel.visibleVocalLines(from: lyrics)
        // Pre-intro before 800ms returns nil (calm intro, no premature hero highlight).
        XCTAssertNil(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 200, durationMs: 2_000, timings: vm.currentLyricTimings))
        XCTAssertEqual(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 900, durationMs: 2_000, timings: vm.currentLyricTimings), 0)

        // Cached track sidecar retained lyricAlignment and replays with validated timings.
        let archived = await waitUntil(4.0) { vm.recentTracks.contains { $0.lyricAlignment != nil } }
        XCTAssertTrue(archived)
        let cached = try XCTUnwrap(vm.recentTracks.first { $0.lyricAlignment != nil })
        audioPort.setCompletionDelayMs(15)
        vm.playCachedTrack(cached)
        XCTAssertEqual(vm.currentLyricTimings?.count, 1)

        // Rapid same-track replay regression: stale `.idle` from gen 1 must not hijack gen 2.
        audioPort.setCompletionDelayMs(600)
        vm.playCachedTrack(cached)
        let stayedPlaying = await waitUntil(2.0) { vm.playbackState == .playing }
        XCTAssertTrue(stayedPlaying)
        let activeKey = vm.currentTrackSessionKey
        vm.toggleLyricLock()

        // Deterministic event-barrier stale-generation fencing:
        // stale trackCompleted, stateChanged(.idle), failed, and stagedStreamActivated never hijack active track or state.
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 901, event: .trackCompleted(segmentId: activeKey), generation: 1))
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 902, event: .stateChanged(.idle, segmentId: nil), generation: 1))
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 903, event: .failed(segmentId: activeKey, message: "stale"), generation: 1))
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 904, event: .stagedStreamActivated(segmentId: "stale_staged", transitionStyle: .albumBreathingGap), generation: 1))
        XCTAssertEqual(vm.currentTrackSessionKey, activeKey)
        XCTAssertEqual(vm.playbackState, .playing)
        XCTAssertNil(vm.errorMessage)
        // Mismatched current-gen staged activation must not trigger lyric-lock stop either.
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 905, event: .stagedStreamActivated(segmentId: "unknown_staged", transitionStyle: .albumBreathingGap), generation: 999))
        XCTAssertEqual(vm.currentTrackSessionKey, activeKey)
        XCTAssertEqual(vm.playbackState, .playing)

        // Across stop: stale gen-1 events must not resurrect playback or overwrite errorMessage.
        vm.cancelBootstrap()
        XCTAssertEqual(vm.playbackState, .idle)
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 906, event: .stateChanged(.playing, segmentId: activeKey), generation: 1))
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 907, event: .failed(segmentId: activeKey, message: "stale"), generation: 1))
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 908, event: .trackCompleted(segmentId: activeKey), generation: 1))
        XCTAssertEqual(vm.playbackState, .idle)
        XCTAssertNil(vm.errorMessage)

        // Across host rebuild: active track identity clears and host stays idle.
        vm.toggleDemoMode()
        XCTAssertEqual(vm.playbackState, .idle)
        XCTAssertNil(vm.errorMessage)
    }

    @MainActor
    func testAllUnsungAlignmentPersistsAndStaysCalmOnLiveAndCachedReplay() async throws {
        final class UnsungStream: BellbirdMusicStreamProtocol, @unchecked Sendable {
            let lyrics: String
            let base: any BellbirdMusicStreamProtocol
            init(lyrics: String, base: any BellbirdMusicStreamProtocol) { (self.lyrics, self.base) = (lyrics, base) }
            func readPcm(maxBytes: Int) throws -> MusicPcmChunk { try base.readPcm(maxBytes: maxBytes) }
            func progress() throws -> MusicProgressSnapshot {
                let p = try base.progress()
                return MusicProgressSnapshot(stage: p.stage, flags: p.flags | 4, current: p.current, total: p.total, emittedSamples: p.emittedSamples)
            }
            func lyricAlignmentJson() throws -> String? {
                let hash = LyricTimingPayload.lyricsSha256Hex(for: lyrics)
                return """
                {"version":1,"source":"ace_lm","lyricsSha256":"\(hash)","durationMs":2000,"confidence":0.9,"lines":[
                  {"lineIndex":0,"text":"First line","sung":false,"startMs":0,"endMs":0},
                  {"lineIndex":1,"text":"Second line","sung":false,"startMs":0,"endMs":0}
                ]}
                """
            }
            func close() { base.close() }
        }
        final class UnsungDemoEngine: BellbirdEngineProtocol, @unchecked Sendable {
            let base = DemoBellbirdEngine(durationSecs: 1.5)
            let lyrics: String
            init(lyrics: String) { self.lyrics = lyrics }
            func initModel(path: String, cacheDir: String) throws { try base.initModel(path: path, cacheDir: cacheDir) }
            func resetEngine() throws { try base.resetEngine() }
            func modelModality() -> UInt8 { base.modelModality() }
            func musicCapabilitiesJson() throws -> String? { try base.musicCapabilitiesJson() }
            func recommendedDurationMs() -> UInt32 { base.recommendedDurationMs() }
            func resolveDurationMs(requestJson: String) -> UInt32 { base.resolveDurationMs(requestJson: requestJson) }
            func notifyThermalStatus(_ level: AppleThermalLevel) { base.notifyThermalStatus(level) }
            func currentGeneration() -> UInt64 { base.currentGeneration() }
            func crossfadePcm16(tailA: Data, headB: Data, maxFrames: UInt32) throws -> Data { try base.crossfadePcm16(tailA: tailA, headB: headB, maxFrames: maxFrames) }
            func fadeInPcm16(_ pcm: inout Data, startFrame: UInt32, totalFadeFrames: UInt32) throws { try base.fadeInPcm16(&pcm, startFrame: startFrame, totalFadeFrames: totalFadeFrames) }
            func fadeOutPcm16(_ pcm: inout Data, fadeFrames: UInt32) throws { try base.fadeOutPcm16(&pcm, fadeFrames: fadeFrames) }
            func renderToWav(requestJson: String, outWavPath: String, cancelToken: BellbirdCancelToken?, onProgress: (@Sendable (MusicProgressSnapshot) -> Void)?) throws -> MusicRenderOutcome { try base.renderToWav(requestJson: requestJson, outWavPath: outWavPath, cancelToken: cancelToken, onProgress: onProgress) }
            func checkPcmHealth(_ pcm: Data) throws -> PcmHealthSnapshot { try base.checkPcmHealth(pcm) }
            func writeWavAtomic(path: String, pcm: Data, sampleRate: UInt32) throws { try base.writeWavAtomic(path: path, pcm: pcm, sampleRate: sampleRate) }
            func openMusicStream(requestJson: String, cancelToken: BellbirdCancelToken?) throws -> any BellbirdMusicStreamProtocol {
                UnsungStream(lyrics: lyrics, base: try base.openMusicStream(requestJson: requestJson, cancelToken: cancelToken))
            }
        }

        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let audioPort = SilentAudioPort()
        let lyrics = "[verse]\nFirst line\nSecond line"
        let engine = UnsungDemoEngine(lyrics: lyrics)
        let vm = RadioViewModel(realEngine: engine, demoEngine: engine, trackStore: trackStore, modelStore: modelStore, outputPort: audioPort, nowPlayingPort: SilentNowPlayingPort())

        audioPort.setCompletionDelayMs(150)
        XCTAssertTrue(vm.saveAndSingLyric(id: "unsung_draft", title: "Unsung Song", rawLyrics: lyrics))
        let received = await waitUntil(4.0) { vm.currentLyricTimings == [] }
        XCTAssertTrue(received)
        let lines = RadioViewModel.visibleVocalLines(from: lyrics)
        XCTAssertNil(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 1_200, durationMs: 2_000, timings: vm.currentLyricTimings))

        let archived = await waitUntil(4.0) { vm.recentTracks.contains { $0.lyricAlignment != nil } }
        XCTAssertTrue(archived)
        let cached = try XCTUnwrap(vm.recentTracks.first { $0.lyricAlignment != nil })
        vm.playCachedTrack(cached)
        XCTAssertEqual(vm.currentLyricTimings, [])
        XCTAssertNil(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 1_200, durationMs: 2_000, timings: vm.currentLyricTimings))
    }

    @MainActor
    func testStaleMatchingStagedEventsValidPromotionRetiringArchiveAndHostRebuild() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let audioPort = SilentAudioPort()
        audioPort.setCompletionDelayMs(500)
        let engine = DemoBellbirdEngine(durationSecs: 2.0)
        let vm = RadioViewModel(realEngine: engine, demoEngine: engine, trackStore: trackStore, modelStore: modelStore, outputPort: audioPort, nowPlayingPort: SilentNowPlayingPort())

        // 1. Start track 0, then advance to track A so activeHostGeneration >= 2 unconditionally,
        //    and wait for real background prebuffer to stage track B.
        vm.togglePlayPause()
        let startedFirst = await waitUntil(4.0) { vm.playbackState == .playing }
        XCTAssertTrue(startedFirst)
        let firstSeg = vm.currentTrackSessionKey
        vm.nextTrack()
        let stagedB = await waitUntil(4.0) { vm.currentTrackSessionKey != firstSeg && vm.playbackState == .playing && vm.stagedSegmentIdForTesting != nil }
        XCTAssertTrue(stagedB)
        let segA = vm.currentTrackSessionKey
        let segB = try XCTUnwrap(vm.stagedSegmentIdForTesting)
        let activeGen = vm.activeHostGenerationForTesting
        XCTAssertGreaterThanOrEqual(activeGen, 2)

        // 2. Stale events with MATCHING staged segment ID (and lyric lock armed!) must be dropped by generation fence.
        vm.toggleLyricLock()
        let staleGen = activeGen - 1
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 601, event: .stagedStreamActivated(segmentId: segB, transitionStyle: .albumBreathingGap), generation: staleGen))
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 602, event: .stagedTrackActivated(segmentId: segB, url: root, transitionStyle: .albumBreathingGap), generation: staleGen))
        XCTAssertEqual(vm.currentTrackSessionKey, segA)
        XCTAssertEqual(vm.playbackState, .playing)
        XCTAssertEqual(vm.stagedSegmentIdForTesting, segB)
        vm.toggleLyricLock()

        // 3. Real staged promotion via nextTrack() promotes segB through AppleAudioHost and advances activeHostGeneration.
        vm.nextTrack()
        let promotedB = await waitUntil(4.0) { vm.currentTrackSessionKey == segB && vm.activeHostGenerationForTesting > activeGen && vm.playbackState == .playing }
        XCTAssertTrue(promotedB)
        let promotedGen = vm.activeHostGenerationForTesting

        // 4. Stale events from activeGen (< promotedGen) cannot hijack segB.
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 701, event: .trackCompleted(segmentId: segA), generation: activeGen))
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 702, event: .stateChanged(.idle, segmentId: nil), generation: activeGen))
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 703, event: .failed(segmentId: segA, message: "old"), generation: activeGen))
        XCTAssertEqual(vm.currentTrackSessionKey, segB)
        XCTAssertEqual(vm.playbackState, .playing)
        XCTAssertNil(vm.errorMessage)

        // 5. Late retiring .streamArchived for segA persists into recentTracks without hijacking segB or playbackState.
        let archUrl = root.appendingPathComponent("retiring_a.wav")
        try DemoBellbirdEngine().writeWavAtomic(path: archUrl.path, pcm: Data(count: 48_000 * 4), sampleRate: 48_000)
        vm.handleHostEvent(AudioHostEventEnvelope(seq: 704, event: .streamArchived(segmentId: segA, path: archUrl.path, durationMs: 1_000), generation: activeGen))
        let archivedA = await waitUntil(3.0) { vm.recentTracks.contains { $0.id == segA } }
        XCTAssertTrue(archivedA)
        XCTAssertEqual(vm.currentTrackSessionKey, segB)
        XCTAssertEqual(vm.playbackState, .playing)

        // 6. Queued old-host failure dispatched after host rebuild is deterministically dropped by hostEpoch fence.
        let oldEpoch = vm.hostEpochForTesting
        vm.toggleDemoMode()
        XCTAssertGreaterThan(vm.hostEpochForTesting, oldEpoch)
        XCTAssertEqual(vm.playbackState, .idle)
        vm.dispatchHostEvent(
            AudioHostEventEnvelope(seq: 999, event: .failed(segmentId: segB, message: "old host failure"), generation: promotedGen + 10),
            epoch: oldEpoch
        )
        XCTAssertEqual(vm.playbackState, .idle)
        XCTAssertNil(vm.errorMessage)
        XCTAssertNotEqual(vm.currentTrackSessionKey, segB)
    }
}
