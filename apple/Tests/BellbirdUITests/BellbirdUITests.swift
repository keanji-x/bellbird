import BellbirdCore
import Foundation
import XCTest
@testable import BellbirdUI

private final class SilentAudioPort: AudioOutputPortProtocol, @unchecked Sendable {
    private let q = DispatchQueue(label: "test.silent.audio")
    func startIfNeeded() throws {}
    func schedulePcm16(_ pcm: Data, callbackMode: AudioScheduleCallbackMode, completion: (@Sendable () -> Void)?) throws {
        q.asyncAfter(deadline: .now() + .milliseconds(15)) { completion?() }
    }
    func pause() {}
    func resume() throws {}
    func stop() {}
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
        let raw = "[intro]\n\n[verse]\nLine one\n[interlude]\n[chorus]\nSecond longer line\n[outro]\n"
        let lines = RadioViewModel.visibleVocalLines(from: raw)
        XCTAssertEqual(lines, ["Line one", "Second longer line"])
        let timings = [
            LyricLineTiming(lineIndex: 0, startMs: 4_000, endMs: 7_500),
            LyricLineTiming(lineIndex: 1, startMs: 8_000, endMs: 12_000),
        ]
        XCTAssertNil(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 1_500, durationMs: 15_000, timings: timings))
        XCTAssertEqual(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 4_000, durationMs: 15_000, timings: timings), 0)
        XCTAssertEqual(RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: 9_000, durationMs: 15_000, timings: timings), 1)
        // Fallback linear interpolation without timings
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
        XCTAssertEqual(RadioViewModel.displayTitle(for: "深夜钢琴 · #2048", station: piano), "深夜钢琴")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Lo-Fi Piano · #42", station: piano), "深夜钢琴")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Rainy Jazz · #7", station: piano), "雨夜爵士")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "Lo-Fi Piano", station: piano), "深夜钢琴")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "雨夜来信", station: piano), "雨夜来信")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "雨夜来信 · #12", station: piano), "雨夜来信 · #12")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "   ", station: piano), "")
        let custom = FmStation(id: "custom_tape", name: "晚间磁带", frequencyMhz: 100.2, caption: "tape", bpm: 84, keyscale: "C minor")
        XCTAssertEqual(RadioViewModel.displayTitle(for: "晚间磁带 · #991", station: custom), "晚间磁带")
    }

    @MainActor
    func testPreviewPaletteIndexLyricValidationAndApplyCancelsDebounce() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let trackStore = try AppleTrackStore(rootDirectory: root.appendingPathComponent("tracks"))
        let modelStore = try AppleModelStore(modelsRoot: root.appendingPathComponent("models"), warmupPort: FakeWarmupPort())
        let vm = RadioViewModel(realEngine: DemoBellbirdEngine(durationSecs: 1.5), demoEngine: DemoBellbirdEngine(durationSecs: 1.5), trackStore: trackStore, modelStore: modelStore, outputPort: SilentAudioPort(), nowPlayingPort: SilentNowPlayingPort())

        // Preview palette overrides active palette without changing currentStation
        let initialStationId = vm.currentStation.id
        let initialPalIdx = vm.palette.paletteIndex
        vm.previewPaletteIndex = 3
        XCTAssertEqual(vm.palette.paletteIndex, 3)
        XCTAssertEqual(vm.currentStation.id, initialStationId)
        vm.previewPaletteIndex = nil
        XCTAssertEqual(vm.palette.paletteIndex, initialPalIdx)

        // Pure instrumental or blank lyrics cannot be sung
        XCTAssertFalse(vm.saveAndSingLyric(id: nil, title: "间奏", rawLyrics: "[instrumental]"))
        XCTAssertFalse(vm.saveAndSingLyric(id: nil, title: "空前奏", rawLyrics: "[intro]\n\n[instrumental]"))
        XCTAssertTrue(vm.saveAndSingLyric(id: nil, title: "夜航船", rawLyrics: "[verse]\n灯塔照亮海面"))
        XCTAssertEqual(vm.currentTitle, "夜航船")
        XCTAssertFalse(vm.currentTitle.contains("#"))

        // applyComposerTune clears previewPaletteIndex and cancels pending selectStation debounce
        vm.togglePlayPause()
        let started = await waitUntil { vm.playbackState == .playing || vm.playbackState == .generating }
        XCTAssertTrue(started)
        vm.selectStation(vm.stations[2])
        vm.previewPaletteIndex = 6
        vm.applyComposerTune(station: vm.stations[4], bpm: 116, caption: "bright synth", renderMode: .balanced, playNow: false, popToRoot: true)
        XCTAssertNil(vm.previewPaletteIndex)
        XCTAssertEqual(vm.currentStation.id, vm.stations[4].id)
        try? await Task.sleep(for: .milliseconds(320))
        // Pending debounced switch to stations[2] must not have fired
        XCTAssertEqual(vm.currentStation.id, vm.stations[4].id)

        // Mood summary exists for all 7 built-in stations and is nil for custom stations
        for st in FmStation.defaultStations {
            XCTAssertNotNil(st.localizedMoodSummary)
        }
        let custom = FmStation(id: "custom_mood", name: "自定义", frequencyMhz: 101.0, caption: "warm", bpm: 90, keyscale: "C major")
        XCTAssertNil(custom.localizedMoodSummary)
        XCTAssertTrue(vm.importStatusLabel.isEmpty)
        XCTAssertTrue(vm.warmupLabel.isEmpty)
    }
}
