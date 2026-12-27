import BellbirdCore
import SwiftUI
import XCTest
@testable import BellbirdUI

final class BraunDesignSystemTests: XCTestCase {
    func testMonotonicProgressLatchAndTriadStates() {
        var latch = MonotonicProgressLatch()
        XCTAssertEqual(latch.value, 0)
        XCTAssertEqual(latch.update(0.42), 0.42, accuracy: 1e-9)
        XCTAssertEqual(latch.update(0.18), 0.42, accuracy: 1e-9)
        XCTAssertEqual(latch.update(.nan), 0.42, accuracy: 1e-9)
        XCTAssertEqual(latch.update(.infinity), 0.42, accuracy: 1e-9)
        XCTAssertEqual(latch.update(1.8), 1.0, accuracy: 1e-9)
        latch.reset()
        XCTAssertEqual(latch.value, 0)

        XCTAssertEqual(triadStatesForProgress(0.0), [.active, .idle, .idle])
        XCTAssertEqual(triadStatesForProgress(0.29), [.active, .idle, .idle])
        XCTAssertEqual(triadStatesForProgress(0.30), [.done, .active, .idle])
        XCTAssertEqual(triadStatesForProgress(0.75), [.done, .done, .active])
        XCTAssertEqual(triadStatesForProgress(0.99), [.done, .done, .done])
        XCTAssertEqual(triadStatesForProgress(0.1, allReady: true), [.done, .done, .done])
        XCTAssertEqual(triadStatesForProgress(.nan), [.active, .idle, .idle])
    }

    func testTuneChoreographyTimelineAndContinuity() {
        XCTAssertEqual(TuneChoreographyTimeline.cycleDurationSeconds, 18.0)
        XCTAssertEqual(TuneChoreographyTimeline.breathePeriodSeconds, 3.6)
        XCTAssertEqual(TuneChoreographyTimeline.smoothstep(0.2, 0.8, 0.1), 0.0, accuracy: 1e-9)
        XCTAssertEqual(TuneChoreographyTimeline.smoothstep(0.2, 0.8, 0.9), 1.0, accuracy: 1e-9)
        XCTAssertEqual(TuneChoreographyTimeline.smoothstep(0.2, 0.8, 0.5), 0.5, accuracy: 1e-9)

        XCTAssertEqual(TuneChoreographyTimeline.dampedLock(0.0), 0.0, accuracy: 1e-9)
        XCTAssertEqual(TuneChoreographyTimeline.dampedLock(1.0), 1.0, accuracy: 1e-9)
        XCTAssertGreaterThan(TuneChoreographyTimeline.dampedLock(0.45), 1.0)

        let f0 = TuneChoreographyTimeline.frame(elapsedSeconds: 0.0)
        XCTAssertEqual(f0.introProgress, 0.0, accuracy: 1e-9)
        XCTAssertEqual(f0.breathePhase, 0.0, accuracy: 1e-9)

        let fMid = TuneChoreographyTimeline.frame(elapsedSeconds: 9.0)
        XCTAssertEqual(fMid.introProgress, 0.5, accuracy: 1e-9)

        let fEnd = TuneChoreographyTimeline.frame(elapsedSeconds: 25.0)
        XCTAssertEqual(fEnd.introProgress, 1.0, accuracy: 1e-9)

        let fBreath = TuneChoreographyTimeline.frame(elapsedSeconds: 1.8, startInBreathing: true)
        XCTAssertEqual(fBreath.introProgress, 1.0, accuracy: 1e-9)
        XCTAssertEqual(fBreath.breathePhase, .pi, accuracy: 1e-9)

        // Verify strict 2π continuity across carrier waveform samples.
        for i in 0...TuneChoreographyTimeline.carrierSamples {
            let u = Double(i) / Double(TuneChoreographyTimeline.carrierSamples)
            let y0 = TuneChoreographyTimeline.carrierY(u: u, cy: 80, t: 0.5, breathePhase: 0, staticAmount: 0.4)
            let y2Pi = TuneChoreographyTimeline.carrierY(u: u, cy: 80, t: 0.5, breathePhase: .pi * 2.0, staticAmount: 0.4)
            XCTAssertEqual(y0, y2Pi, accuracy: 1e-9)
        }
    }

    func testLyricParserRoundTripAndGuillemets() {
        XCTAssertEqual(stripOuterGuillemets("《末班车》"), "末班车")
        XCTAssertEqual(stripOuterGuillemets(" 《《海边来信》》 "), "海边来信")
        XCTAssertEqual(stripOuterGuillemets("Twilight Hum"), "Twilight Hum")

        let raw = "[intro]\n\n[verse]\nLine A\nLine B [pre_chorus] Rising line\n\n[chorus]\nBright sky\n\n[instrumental]\n\n[bridge]\n   \n\n[outro]\nQuiet fade"
        let blocks = parseLyricsToBlocks(raw)
        XCTAssertEqual(blocks.map(\.kind), [.intro, .verse, .preChorus, .chorus, .instrumental, .outro])
        XCTAssertEqual(blocks[1].text, "Line A\nLine B")
        XCTAssertEqual(blocks[2].text, "Rising line")
        XCTAssertTrue(blocks.allSatisfy { !$0.text.contains("[") && !$0.text.contains("]") })

        let compiled = compileBlocksToLyrics(blocks)
        XCTAssertEqual(compiled, "[intro]\n\n[verse]\nLine A\nLine B\n\n[pre-chorus]\nRising line\n\n[chorus]\nBright sky\n\n[instrumental]\n\n[outro]\nQuiet fade")
        XCTAssertEqual(parseLyricsToBlocks(compiled).map(\.kind), blocks.map(\.kind))
        XCTAssertEqual(parseLyricsToBlocks("   \n  "), [])
    }

    func testBraunSymbolPathsAndRulerHelpers() {
        XCTAssertEqual(BraunSymbol.allCases.count, 26)
        let box = CGRect(x: 0, y: 0, width: 24, height: 24)
        for symbol in BraunSymbol.allCases {
            let path = BraunSymbolShape(symbol: symbol).path(in: box)
            XCTAssertFalse(path.isEmpty, "Path for \(symbol) must not be empty")
            let bounds = path.boundingRect
            XCTAssertTrue(bounds.width > 0 && bounds.height > 0, "Bounds for \(symbol) must be positive")
        }
        XCTAssertTrue(BraunSymbol.npuBolt.isFilled)
        XCTAssertTrue(BraunSymbol.heartFilled.isFilled)
        XCTAssertTrue(BraunSymbol.more.isFilled)
        XCTAssertFalse(BraunSymbol.heart.isFilled)
        XCTAssertFalse(BraunSymbol.music.isFilled)
        XCTAssertFalse(BraunSymbol.edit.isFilled)

        XCTAssertEqual(BraunCrystalProgressBar.clampedProgress(-0.5), 0)
        XCTAssertEqual(BraunCrystalProgressBar.clampedProgress(1.5), 1)
        XCTAssertEqual(BraunCrystalProgressBar.clampedProgress(.nan), 0)
        XCTAssertEqual(BraunCrystalProgressBar.clampedProgress(0.37), 0.37, accuracy: 1e-9)

        XCTAssertEqual(BraunFmRulerMath.normalize(88.0), 0.0, accuracy: 1e-9)
        XCTAssertEqual(BraunFmRulerMath.normalize(98.0), 0.5, accuracy: 1e-9)
        XCTAssertEqual(BraunFmRulerMath.normalize(108.0), 1.0, accuracy: 1e-9)
        XCTAssertEqual(BraunFmRulerMath.snapFrequency(91.73), 91.8, accuracy: 1e-9)
        XCTAssertEqual(BraunFmRulerMath.snapFrequency(120.0), 108.0, accuracy: 1e-9)
        XCTAssertEqual(BraunFmRulerMath.pickAvailableFrequency(near: 95.2, occupied: [95.2]), 95.4, accuracy: 1e-9)
        XCTAssertEqual(BraunFmRulerMath.pickAvailableFrequency(near: 108.0, occupied: [108.0]), 107.8, accuracy: 1e-9)
    }

    func testMorandiPaletteByIndexHandlesIntMinWithoutOverflow() {
        let pMin = MorandiPalette.byIndex(Int.min)
        XCTAssertTrue((0..<MorandiPalette.allPalettes.count).contains(pMin.paletteIndex))
        let pNeg = MorandiPalette.byIndex(-3)
        XCTAssertEqual(pNeg.paletteIndex, 3)
        XCTAssertEqual(MorandiPalette.byIndex(Int.max).paletteIndex, Int(Int.max.magnitude % UInt(MorandiPalette.allPalettes.count)))
    }

    func testChassisLayoutModeResolveBoundaries() {
        XCTAssertEqual(ChassisLayoutMode.resolve(size: CGSize(width: 440, height: 164)), .mini)
        XCTAssertEqual(ChassisLayoutMode.resolve(size: CGSize(width: 820, height: 359)), .mini)
        XCTAssertEqual(ChassisLayoutMode.resolve(size: CGSize(width: 340, height: 360)), .compact)
        XCTAssertEqual(ChassisLayoutMode.resolve(size: CGSize(width: 759, height: 700)), .compact)
        XCTAssertEqual(ChassisLayoutMode.resolve(size: CGSize(width: 760, height: 360)), .expanded)
        XCTAssertEqual(ChassisLayoutMode.resolve(size: CGSize(width: 1024, height: 760)), .expanded)
    }

    func testBraunTumblerMathSteppedAndWrappedIndex() {
        XCTAssertEqual(BraunTumblerMath.steppedIndex(current: 0, delta: 1, count: 5), 1)
        XCTAssertEqual(BraunTumblerMath.steppedIndex(current: 3, delta: -2, count: 5), 1)
        XCTAssertEqual(BraunTumblerMath.steppedIndex(current: 0, delta: -1, count: 5), 0)
        XCTAssertEqual(BraunTumblerMath.steppedIndex(current: 4, delta: 3, count: 5), 4)
        XCTAssertEqual(BraunTumblerMath.steppedIndex(current: -10, delta: 1, count: 5), 1)
        XCTAssertEqual(BraunTumblerMath.steppedIndex(current: 99, delta: -1, count: 5), 3)
        XCTAssertEqual(BraunTumblerMath.steppedIndex(current: 2, delta: 1, count: 0), 0)
        XCTAssertEqual(BraunTumblerMath.steppedIndex(current: 2, delta: -1, count: -3), 0)

        XCTAssertEqual(BraunTumblerMath.wrappedIndex(current: 0, delta: -1, count: 7), 6)
        XCTAssertEqual(BraunTumblerMath.wrappedIndex(current: 6, delta: 1, count: 7), 0)
        XCTAssertEqual(BraunTumblerMath.wrappedIndex(current: 1, delta: 14, count: 7), 1)
        XCTAssertEqual(BraunTumblerMath.wrappedIndex(current: 2, delta: -10, count: 7), 6)
        XCTAssertEqual(BraunTumblerMath.wrappedIndex(current: 8, delta: 1, count: 7), 2)
        XCTAssertEqual(BraunTumblerMath.wrappedIndex(current: -1, delta: -2, count: 5), 2)
        XCTAssertEqual(BraunTumblerMath.wrappedIndex(current: 2, delta: 1, count: 0), 0)
        XCTAssertEqual(BraunTumblerMath.wrappedIndex(current: 2, delta: -1, count: -3), 0)
    }

    func testLanguageResolutionAndBilingualMetadata() {
        XCTAssertEqual(AppLanguagePreference.resolve(preference: .auto, systemLocaleIdentifier: "en-US"), .english)
        XCTAssertEqual(AppLanguagePreference.resolve(preference: .auto, systemLocaleIdentifier: "ja-JP"), .english)
        XCTAssertEqual(AppLanguagePreference.resolve(preference: .auto, systemLocaleIdentifier: "de-DE"), .english)
        XCTAssertEqual(AppLanguagePreference.resolve(preference: .auto, systemLocaleIdentifier: "fr_FR"), .english)
        XCTAssertEqual(AppLanguagePreference.resolve(preference: .auto, systemLocaleIdentifier: "zh-Hans-CN"), .chinese)
        XCTAssertEqual(AppLanguagePreference.resolve(preference: .auto, systemLocaleIdentifier: "zh-Hant-TW"), .chinese)
        XCTAssertEqual(AppLanguagePreference.resolve(preference: .auto, systemLocaleIdentifier: "  ZH_CN  "), .chinese)
        XCTAssertEqual(AppLanguagePreference.resolve(preference: .english, systemLocaleIdentifier: "zh-Hans-CN"), .english)
        XCTAssertEqual(AppLanguagePreference.resolve(preference: .chinese, systemLocaleIdentifier: "en-US"), .chinese)

        XCTAssertEqual(ResolvedAppLanguage.english.localeIdentifier, "en-US")
        XCTAssertEqual(ResolvedAppLanguage.chinese.localeIdentifier, "zh-Hans")
        XCTAssertFalse(BellbirdStrings.forLanguage(.english).isChinese)
        XCTAssertTrue(BellbirdStrings.forLanguage(.chinese).isChinese)
        XCTAssertEqual(LyricSectionKind.verse.localizedName(in: .english), "Verse")
        XCTAssertEqual(LyricSectionKind.preChorus.localizedName(in: .english), "Pre-Chorus")
        XCTAssertEqual(LyricSectionKind.chorus.localizedName(in: .chinese), "副歌")
        XCTAssertEqual(MorandiPalette.dustyRose.displayName(in: .english), "Dusty Rose")
        XCTAssertEqual(MorandiPalette.oatKhaki.displayName(in: .english), "Oat Khaki")
        XCTAssertEqual(MorandiPalette.celadonPorcelain.displayName(in: .chinese), "陶瓷青白")
    }

    func testBalancedLinesEliminatesOrphanTrailingWord() {
        XCTAssertEqual(BraunScriptStageView.balancedLines(for: ""), "")
        XCTAssertEqual(BraunScriptStageView.balancedLines(for: "Midnight"), "Midnight")
        XCTAssertEqual(BraunScriptStageView.balancedLines(for: "Quiet rain"), "Quiet rain")
        XCTAssertEqual(BraunScriptStageView.balancedLines(for: "灯影落在窗台静静摇晃"), "灯影落在窗台静静摇晃")
        let multiline = "First line\nSecond line"
        XCTAssertEqual(BraunScriptStageView.balancedLines(for: multiline), multiline)

        let balanced = BraunScriptStageView.balancedLines(for: "Someone left the light on by the door")
        let rows = balanced.components(separatedBy: "\n")
        XCTAssertEqual(rows.count, 2)
        XCTAssertEqual(rows.joined(separator: " "), "Someone left the light on by the door")
        XCTAssertGreaterThan(rows[1].split(separator: " ").count, 1)
    }

    func testModelRowSubtitlesDisambiguateMultiplePacks() {
        let s = BellbirdStrings.forLanguage(.english)

        let single = InstalledModelPack(
            id: "fake_model_123456", modelId: "ace_flash", packVersion: "1.0.0",
            modelFile: "model.qtts", modelFp: "abc", directoryName: "",
            totalBytes: 10, installedAtMs: 1, warmedUp: true
        )
        let singleSubs = ModelDeckView.rowSubtitles(for: [single], strings: s)
        XCTAssertEqual(singleSubs, [s.modelReady])
        XCTAssertFalse(singleSubs[0].contains("fake_model"))

        let localA = InstalledModelPack(
            id: "local_mount_aaa111", modelId: "local", packVersion: "local",
            modelFile: "model.qtts", modelFp: "f1", directoryName: "",
            totalBytes: 10, installedAtMs: 1, warmedUp: true
        )
        let localB = InstalledModelPack(
            id: "local_mount_bbb222", modelId: "local", packVersion: "local",
            modelFile: "model.qtts", modelFp: "f2", directoryName: "",
            totalBytes: 10, installedAtMs: 2, warmedUp: true
        )
        let localSubs = ModelDeckView.rowSubtitles(for: [localA, localB], strings: s)
        XCTAssertEqual(localSubs.count, 2)
        XCTAssertEqual(Set(localSubs).count, 2)
        XCTAssertFalse(localSubs.contains { $0.contains("vlocal") })

        let packV1 = InstalledModelPack(
            id: "ace_flash_16slot_ane_v1", modelId: "ace_flash", packVersion: "1.0.0",
            modelFile: "model.qtts", modelFp: "f1", directoryName: "ace_flash_16slot_ane_v1",
            totalBytes: 10, installedAtMs: 1, warmedUp: false
        )
        let packV2 = InstalledModelPack(
            id: "ace_flash_16slot_ane_v2", modelId: "ace_flash", packVersion: "1.0.0",
            modelFile: "model.qtts", modelFp: "f2", directoryName: "ace_flash_16slot_ane_v2",
            totalBytes: 10, installedAtMs: 2, warmedUp: false
        )
        let packSubs = ModelDeckView.rowSubtitles(for: [packV1, packV2], strings: s)
        XCTAssertEqual(packSubs.count, 2)
        XCTAssertEqual(Set(packSubs).count, 2)
        XCTAssertTrue(packSubs[0].contains("_ane_v1"))
        XCTAssertTrue(packSubs[1].contains("_ane_v2"))

        // Even identical IDs/fields fall back to #1 / #2 ordinals
        let dupA = localA
        let dupB = localA
        let dupSubs = ModelDeckView.rowSubtitles(for: [dupA, dupB], strings: s)
        XCTAssertEqual(Set(dupSubs).count, 2)
        XCTAssertTrue(dupSubs[0].contains("#1"))
        XCTAssertTrue(dupSubs[1].contains("#2"))
    }
}
