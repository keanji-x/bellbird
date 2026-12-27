import BellbirdCore
import Foundation
import Observation

public struct ComposerDraft: Equatable, Sendable {
    public var station: FmStation
    public var bpm: Int
    public var caption: String
    public var renderMode: MusicRenderMode
    public init(station: FmStation, bpm: Int, caption: String, renderMode: MusicRenderMode) {
        (self.station, self.bpm, self.caption, self.renderMode) = (station, bpm, caption, renderMode)
    }
}
public struct StationEditDraft: Equatable, Sendable {
    public var bpm: Int
    public var caption: String
    public init(bpm: Int, caption: String) {
        (self.bpm, self.caption) = (bpm, caption)
    }
}
public struct LyricEditorDraft: Equatable, Sendable {
    public var routeKey: String
    public var title: String
    public var blocks: [LyricBlock]
    public init(routeKey: String, title: String, blocks: [LyricBlock]) {
        (self.routeKey, self.title, self.blocks) = (routeKey, title, blocks)
    }
}
public struct StationEditorDraft: Equatable, Sendable {
    public var routeKey: String
    public var name: String
    public var caption: String
    public var freq: Double
    public var bpm: Int
    public var paletteIndex: Int
    public init(routeKey: String, name: String, caption: String, freq: Double, bpm: Int, paletteIndex: Int) {
        (self.routeKey, self.name, self.caption, self.freq, self.bpm, self.paletteIndex) = (routeKey, name, caption, freq, bpm, paletteIndex)
    }
}
public struct PendingUnfavorite: Equatable, Sendable {
    public let id, title: String
    public init(id: String, title: String) { (self.id, self.title) = (id, title) }
}
public enum LibrarySection: String, CaseIterable, Hashable, Sendable {
    case playlist, favorites, lyrics
}
public enum ChassisRoute: Hashable, Identifiable, Sendable {
    case stage, composer, stationEditor(FmStation?), lyrics(LyricDraft?), library(LibrarySection), modelSetup, onboarding
    public var id: String {
        switch self {
        case .stage: "stage"
        case .composer: "composer"
        case .stationEditor(let st): "stationEditor_\(st?.id ?? "new")"
        case .lyrics(let d): "lyrics_\(d?.id ?? "new")"
        case .library(let sec): "library_\(sec.rawValue)"
        case .modelSetup: "modelSetup"
        case .onboarding: "onboarding"
        }
    }
}
private struct PendingInitLaunch: Sendable {
    let modelKey, qtts, accel, req, segId, wav, title, sub: String
    let epoch: UInt64
}
private struct SilentModelLoadRequest: Sendable {
    let modelKey, qtts, accel: String
}
public enum ModelFailAction: Equatable, Sendable {
    case mount, activate, delete, importPack, prepare, load
    func fallback(in s: BellbirdStrings) -> String {
        switch self {
        case .mount: s.failMountModel
        case .activate: s.failSwitchModel
        case .delete: s.failDeleteModel
        case .importPack: s.failImportPack
        case .prepare: s.failPrepareModel
        case .load: s.failLoadModel
        }
    }
}
public enum RadioStatusNotice: Equatable, Sendable {
    case invalidPublicKey, invalidDroppedModel, missingAudioFile
}
private enum TrackFailAction: Equatable, Sendable {
    case favorite, unfavorite, saveStation, deleteStation, saveDraft, deleteDraft, updateDraft
    func fallback(in s: BellbirdStrings) -> String {
        switch self {
        case .favorite: s.failFavorite
        case .unfavorite: s.failUnfavorite
        case .saveStation: s.failSaveStation
        case .deleteStation: s.failDeleteStation
        case .saveDraft: s.failSaveDraft
        case .deleteDraft: s.failDeleteDraft
        case .updateDraft: s.failUpdateDraft
        }
    }
}
private enum LocalizedNotice: Equatable, Sendable {
    case archiveBeforeFavorite, favorited, unfavorited, savedStation(String), draftSaved
    case waitForModelOp, modelMounted, modelSwitched, modelImported, modelReady
    case switchedToDemo, switchedToLocal, importPackFirst, preparingMusic
    case invalidPublicKey, invalidDroppedModel, missingAudioFile
    case compileFailed, generationFailed, noInstalledModel
    case modelError(ModelFailAction, String)
    case trackError(TrackFailAction, String)

    func resolve(in s: BellbirdStrings) -> String {
        switch self {
        case .archiveBeforeFavorite: s.archiveBeforeFavorite
        case .favorited: s.favoritedToast
        case .unfavorited: s.unfavoritedToast
        case .savedStation(let name): s.stationSavedMessage(name)
        case .draftSaved: s.draftSavedToast
        case .waitForModelOp: s.waitForModelOp
        case .modelMounted: s.modelMountedToast
        case .modelSwitched: s.modelSwitchedToast
        case .modelImported: s.modelImportedToast
        case .modelReady: s.modelReadyToast
        case .switchedToDemo: s.switchedToDemoToast
        case .switchedToLocal: s.switchedToLocalToast
        case .importPackFirst: s.importPackFirstToast
        case .preparingMusic: s.preparingMusic
        case .invalidPublicKey: s.invalidPublicKey
        case .invalidDroppedModel: s.invalidDroppedModel
        case .missingAudioFile: s.audioFileMissing
        case .compileFailed: s.compileFailed
        case .generationFailed: s.generationFailed
        case .noInstalledModel: s.noInstalledModel
        case .modelError(let action, let detailKey):
            RadioViewModel.formatNotice(fallback: action.fallback(in: s), detailKey: detailKey, isChinese: s.isChinese)
        case .trackError(let action, let detailKey):
            RadioViewModel.formatNotice(fallback: action.fallback(in: s), detailKey: detailKey, isChinese: s.isChinese)
        }
    }
}
private struct ActiveTrackMeta: Sendable {
    var id, title, prompt, lyrics, keyscale, stationId: String
    var bpm, durationMs: Int
    var seed: UInt64
    var renderMode: MusicRenderMode
    var lyricId: String?
    var source: RadioSlotSource
    var wavUrl: URL?
    var lyricAlignment: LyricTimingPayload?
    static func from(_ f: FavoriteTrack, wavUrl: URL?) -> ActiveTrackMeta {
        ActiveTrackMeta(id: f.id, title: f.title, prompt: f.prompt, lyrics: f.lyrics, keyscale: f.keyscale, stationId: f.stationId, bpm: f.bpm, durationMs: f.durationMs, seed: f.seed, renderMode: f.renderMode, lyricId: f.lyricId, source: .favorite, wavUrl: wavUrl, lyricAlignment: f.lyricAlignment)
    }
    static func from(_ c: CachedTrack, wavUrl: URL?) -> ActiveTrackMeta {
        ActiveTrackMeta(id: c.id, title: c.title, prompt: c.prompt, lyrics: c.lyrics, keyscale: c.keyscale, stationId: c.stationId, bpm: c.bpm, durationMs: c.durationMs, seed: c.seed, renderMode: c.renderMode, lyricId: c.lyricId, source: .cached, wavUrl: wavUrl, lyricAlignment: c.lyricAlignment)
    }
}

/// Shared `@MainActor` Infinity FM coordinator bridging `BellbirdCore` and Braun/Morandi views.
@MainActor
@Observable
public final class RadioViewModel {
    public var stations = FmStation.defaultStations
    public var currentStation = FmStation.defaultStations[0]
    public var previewPaletteIndex: Int?
    public var composerDraft: ComposerDraft?
    public var composerStationEdits: [String: StationEditDraft] = [:]
    public var lyricEditorDrafts: [String: LyricEditorDraft] = [:]
    public var stationEditorDraft: StationEditorDraft?
    public var pendingUnfavorite: PendingUnfavorite?
    public var languagePreference: AppLanguagePreference = .auto {
        didSet {
            defaults.set(languagePreference.rawValue, forKey: languagePreferenceKey)
            let oldLang = AppLanguagePreference.resolve(preference: oldValue, systemLocaleIdentifier: systemLocaleIdentifier)
            if oldLang != resolvedLanguage {
                handleResolvedLanguageChanged()
            }
        }
    }
    public var resolvedLanguage: ResolvedAppLanguage {
        AppLanguagePreference.resolve(preference: languagePreference, systemLocaleIdentifier: systemLocaleIdentifier)
    }
    public var effectiveLocaleIdentifier: String { resolvedLanguage.localeIdentifier }
    public var strings: BellbirdStrings { .forLanguage(resolvedLanguage) }
    public var palette: MorandiPalette { MorandiPalette.byIndex(previewPaletteIndex ?? currentStation.paletteIndex) }
    public var playbackState: MusicPlaybackState = .idle
    public var progress = MusicProgressSnapshot()
    public var elapsedMs = 0
    public var durationMs = 0
    public var cumulativeListeningMs = 0
    public var currentTitle = ""
    public var currentLyrics = ""
    public var currentLyricTimings: [LyricLineTiming]?
    public var currentTrackIsFavorite = false
    public var isWarmingUp = false
    public var isImportingModel = false
    public var isModelBusy: Bool { isImportingModel || isWarmingUp }
    public var currentTrackIsInstrumentalAutoTitle: Bool {
        activeMeta.map { $0.lyrics.isEmpty && $0.lyricId == nil } ?? currentLyrics.isEmpty
    }
    public var currentDisplayTitle: String {
        Self.displayTitle(
            for: currentTitle,
            station: activeMeta.map { station(forId: $0.stationId) } ?? currentStation,
            seed: activeMeta?.seed,
            language: resolvedLanguage,
            isInstrumentalAutoTitle: currentTrackIsInstrumentalAutoTitle
        )
    }
    public var importProgress = 0.0
    public var importStatusLabel: String { isImportingModel ? strings.importingModelEllipsis : "" }
    public var isDemoMode: Bool
    public var warmupProgress = 0.0
    private var warmupStepDone = 0
    private var warmupStepTotal = 0
    public var warmupLabel: String {
        guard isWarmingUp else { return "" }
        return warmupStepTotal > 0 ? strings.preparingModelProgress(warmupStepDone, warmupStepTotal) : strings.preparingMusic
    }
    public var renderMode: MusicRenderMode = .fast
    public var favorites: [FavoriteTrack] = []
    public var recentTracks: [CachedTrack] = []
    public var lyricDrafts = LyricDraft.builtInSamples
    public var installedPacks: [InstalledModelPack] = []
    public var activePack: InstalledModelPack?
    private var statusNotice: LocalizedNotice?
    private var errorNotice: LocalizedNotice?
    private var rawStatusOverride: String?
    private var rawErrorOverride: String?
    public var statusMessage: String? {
        get { rawStatusOverride ?? statusNotice?.resolve(in: strings) }
        set {
            statusNotice = nil
            rawStatusOverride = newValue
        }
    }
    public var errorMessage: String? {
        get { rawErrorOverride ?? errorNotice?.resolve(in: strings) }
        set {
            errorNotice = nil
            rawErrorOverride = newValue
        }
    }
    public var thermalLevel: AppleThermalLevel = .nominal
    public var routeStack: [ChassisRoute] = []
    public var currentRoute: ChassisRoute { routeStack.last ?? .stage }
    public var lastNavigationForward = true
    public var isBootstrappingModel = false
    public var bootProgress = 0.0
    public var bootStageCaption = ""
    public var bootStepIndex = 0
    public var previousStationFrequencyMhz: Double?
    public var isLyricLocked = false
    public var customCaptionOverride: String?
    public var customBpmOverride: Int?
    public var previewChoreographyProgress: Double?
    public var currentTrackSessionKey: String { activeMeta?.id ?? (currentTitle.isEmpty ? currentStation.id : currentTitle) }
    public var generationProgressFraction: Double {
        if let preview = previewChoreographyProgress { return min(1, max(0, preview)) }
        let ratio = progress.total > 0 ? min(1, max(0, Double(progress.current) / Double(progress.total))) : 0.35
        switch progress.stage {
        case .encodingText: return 0.06
        case .composingLm: return 0.12 + 0.23 * ratio
        case .renderingFlow: return 0.35 + 0.45 * ratio
        case .decodingAudio: return 0.80 + 0.18 * ratio
        case .done: return 1.0
        }
    }
    public var hasKnownGenerationProgress: Bool {
        previewChoreographyProgress != nil || progress.total > 0 || progress.stage == .done
    }
    public var generationStageLabel: String {
        let s = strings
        switch progress.stage {
        case .encodingText, .composingLm: return s.tuning
        case .renderingFlow: return s.composing
        case .decodingAudio: return s.preparing
        case .done: return s.almostReady
        }
    }
    @ObservationIgnored private let realEngine: any BellbirdEngineProtocol
    @ObservationIgnored private let demoEngine: any BellbirdEngineProtocol
    @ObservationIgnored private let trackStore: AppleTrackStore
    @ObservationIgnored private let modelStore: AppleModelStore
    @ObservationIgnored private let scheduler: EndlessRadioScheduler
    @ObservationIgnored private let systemLocaleIdentifier: String
    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let languagePreferenceKey: String
    @ObservationIgnored private let seedGenerator: @Sendable () -> UInt64
    @ObservationIgnored private let outputPort: (any AudioOutputPortProtocol)?
    @ObservationIgnored private let nowPlayingPort: (any NowPlayingPortProtocol)?
    @ObservationIgnored private var audioHost: AppleAudioHost?
    @ObservationIgnored private var hostEpoch: UInt64 = 0
    @ObservationIgnored private var activeHostGeneration: UInt64 = 0
    @ObservationIgnored private var activeMeta: ActiveTrackMeta?
    @ObservationIgnored private var stagedMeta: ActiveTrackMeta?
    var stagedSegmentIdForTesting: String? { stagedMeta?.id }
    var activeHostGenerationForTesting: UInt64 { activeHostGeneration }
    @ObservationIgnored private var stagedToken: UInt64?
    @ObservationIgnored private var stagedHostGeneration: UInt64?
    @ObservationIgnored private var needsPrebufferOnResume = false
    @ObservationIgnored private var trackMetas: [String: ActiveTrackMeta] = [:]
    @ObservationIgnored private var loadedModelKey: String?
    @ObservationIgnored private var lastCompletedSegId: String?
    @ObservationIgnored private var initConsumerRunning = false
    @ObservationIgnored private var activeModelOpId: UUID?
    @ObservationIgnored private var desiredLaunch: PendingInitLaunch?
    @ObservationIgnored private var pendingSilentModelLoad: SilentModelLoadRequest?
    @ObservationIgnored private var stationSwitchTask: Task<Void, Never>?
    @ObservationIgnored private var lastElapsedReportedMs = 0
    @ObservationIgnored private var userStopped = true
    @ObservationIgnored private var recentCanonicalIds: [String] = []
    @ObservationIgnored private var historyStack: [ActiveTrackMeta] = []

    public init(
        realEngine: any BellbirdEngineProtocol = BellbirdEngineClient(),
        demoEngine: any BellbirdEngineProtocol = DemoBellbirdEngine(),
        trackStore: AppleTrackStore, modelStore: AppleModelStore,
        scheduler: EndlessRadioScheduler = EndlessRadioScheduler(),
        outputPort: (any AudioOutputPortProtocol)? = nil,
        nowPlayingPort: (any NowPlayingPortProtocol)? = nil,
        localeIdentifier: String = Locale.current.identifier,
        defaults: UserDefaults = .standard,
        languagePreferenceKey: String = AppLanguagePreference.defaultStorageKey,
        seedGenerator: (@Sendable () -> UInt64)? = nil
    ) {
        (self.realEngine, self.demoEngine, self.trackStore, self.modelStore) = (realEngine, demoEngine, trackStore, modelStore)
        (self.scheduler, self.outputPort, self.nowPlayingPort, self.systemLocaleIdentifier) = (scheduler, outputPort, nowPlayingPort, localeIdentifier)
        (self.defaults, self.languagePreferenceKey) = (defaults, languagePreferenceKey)
        self.seedGenerator = seedGenerator ?? { UInt64.random(in: 1...UInt64(UInt32.max)) }
        let active = modelStore.activePack()
        (installedPacks, activePack, isDemoMode) = (modelStore.installedPacks(), active, active == nil)
        if let savedRaw = defaults.string(forKey: languagePreferenceKey), let saved = AppLanguagePreference(rawValue: savedRaw) {
            languagePreference = saved
        }
        stations = trackStore.listStations()
        currentStation = stations.first ?? FmStation.defaultStations[0]
        (favorites, recentTracks, lyricDrafts) = (trackStore.listFavorites(), trackStore.listCachedTracks(), trackStore.listLyricDrafts())
        rebuildAudioHost()
    }

    nonisolated public static func visibleVocalLines(from lyrics: String) -> [String] {
        lyrics.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
            .split(separator: "\n", omittingEmptySubsequences: false).compactMap { raw in
                let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                let isTag = line.count >= 2 && line.hasPrefix("[") && line.hasSuffix("]")
                return (!line.isEmpty && !isTag) ? line : nil
            }
    }

    nonisolated public static func activeLyricLineIndex(lines: [String], elapsedMs: Int, durationMs: Int, timings: [LyricLineTiming]?) -> Int? {
        guard !lines.isEmpty else { return nil }
        if let timings {
            guard !timings.isEmpty else { return nil }
            let valid = timings.filter { $0.lineIndex >= 0 && $0.lineIndex < lines.count }.sorted { $0.startMs != $1.startMs ? $0.startMs < $1.startMs : $0.lineIndex < $1.lineIndex }
            if !valid.isEmpty {
                guard elapsedMs >= valid[0].startMs else { return nil }
                var lo = 0, hi = valid.count - 1, best = 0
                while lo <= hi {
                    let mid = (lo + hi) / 2
                    if valid[mid].startMs <= elapsedMs { (best, lo) = (mid, mid + 1) } else { hi = mid - 1 }
                }
                return valid[best].lineIndex
            }
            return nil
        }
        guard durationMs > 0 else { return 0 }
        var total = 0
        for line in lines { total += max(1, line.count) }
        let target = min(1.0, max(0.0, Double(elapsedMs) / Double(durationMs))) * Double(total)
        var acc = 0.0
        for (i, line) in lines.enumerated() {
            acc += Double(max(1, line.count))
            if target < acc { return i }
        }
        return lines.count - 1
    }

    private nonisolated static let builtInTitleAliases: [String: FmStation] = {
        var map: [String: FmStation] = [:]
        for st in FmStation.defaultStations {
            map[st.name] = st
            map[st.displayName(in: .chinese)] = st
        }
        return map
    }()

    nonisolated public static func pickRadioPoolIndex(seed: UInt64, count: Int) -> Int {
        guard count > 0 else { return 0 }
        return Int((seed / 3) % UInt64(count))
    }

    nonisolated public static func displayTitle(
        for rawTitle: String,
        station: FmStation,
        seed: UInt64? = nil,
        language: ResolvedAppLanguage = .chinese,
        isInstrumentalAutoTitle: Bool = false
    ) -> String {
        let trimmed = rawTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if let range = trimmed.range(of: #" · #\d+$"#, options: .regularExpression) {
            let digits = String(trimmed[trimmed.index(range.lowerBound, offsetBy: 4)..<range.upperBound])
            if let seed, digits != String(seed % 10_000) { return trimmed }
            let base = String(trimmed[..<range.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            if let builtIn = builtInTitleAliases[base] { return builtIn.displayName(in: language) }
            return (base == station.name || base == station.displayName(in: .chinese)) ? station.displayName(in: language) : trimmed
        }
        if isInstrumentalAutoTitle {
            if let builtIn = builtInTitleAliases[trimmed] { return builtIn.displayName(in: language) }
            if trimmed == station.name || trimmed == station.displayName(in: .chinese) || trimmed == station.displayName(in: .english) {
                return station.displayName(in: language)
            }
        }
        if trimmed == "Untitled" || trimmed == "未命名词稿" {
            return BellbirdStrings.forLanguage(language).untitledLyric
        }
        return trimmed
    }

    fileprivate nonisolated static func modelErrorKey(_ error: Error) -> String {
        guard let storeError = error as? ModelStoreError else { return "" }
        switch storeError {
        case .signatureInvalid: return "m_sig"
        case .invalidArchive, .manifestInvalid, .digestMismatch: return "m_damaged"
        case .forbiddenContent: return "m_forbidden"
        case .packNotFound: return "m_missing"
        case .cancelled: return "m_cancel"
        case .warmupUnavailable: return "m_warmup"
        case .invalidPath, .invalidArgument, .ioFailure: return "m_io"
        }
    }

    fileprivate nonisolated static func trackErrorKey(_ error: Error) -> String {
        guard let storeError = error as? TrackStoreError else { return "" }
        switch storeError {
        case .builtInProtected: return "t_builtin"
        case .limitReached: return "t_limit"
        case .trackNotFound: return "t_missing"
        case .invalidWavFormat: return "t_audio"
        case .fileTooLarge, .metadataTooLarge: return "t_size"
        case .invalidId, .invalidPath, .symlinkNotAllowed, .managedSourceNotMovable, .invalidData, .ioFailure: return "t_io"
        }
    }

    fileprivate nonisolated static func formatNotice(fallback: String, detailKey: String, isChinese: Bool) -> String {
        let sep = isChinese ? "：" : ": "
        switch detailKey {
        case "m_sig": return "\(fallback)\(sep)\(isChinese ? "签名校验未通过" : "Signature check failed")"
        case "m_damaged": return "\(fallback)\(sep)\(isChinese ? "模型包损坏或格式不支持" : "Damaged or unsupported model pack")"
        case "m_forbidden": return "\(fallback)\(sep)\(isChinese ? "模型包包含不允许的文件" : "Model pack contains unexpected files")"
        case "m_missing": return "\(fallback)\(sep)\(isChinese ? "未找到对应模型" : "Model pack not found")"
        case "m_cancel": return "\(fallback)\(sep)\(isChinese ? "已取消" : "Cancelled")"
        case "m_warmup": return "\(fallback)\(sep)\(isChinese ? "当前环境暂不支持预热" : "Setup unavailable on this system")"
        case "m_io": return "\(fallback)\(sep)\(isChinese ? "请检查文件权限或存储空间" : "Check file permissions or disk space")"
        case "t_builtin": return "\(fallback)\(sep)\(isChinese ? "内置项目不可修改或删除" : "Built-in items can’t be modified or removed")"
        case "t_limit": return "\(fallback)\(sep)\(isChinese ? "已达到保存上限" : "Storage limit reached")"
        case "t_missing": return "\(fallback)\(sep)\(isChinese ? "未找到对应内容" : "Item not found")"
        case "t_audio": return "\(fallback)\(sep)\(isChinese ? "音频格式不受支持" : "Unsupported audio format")"
        case "t_size": return "\(fallback)\(sep)\(isChinese ? "文件超出大小限制" : "File exceeds size limit")"
        case "t_io": return "\(fallback)\(sep)\(isChinese ? "请检查存储权限或可用空间" : "Check storage permissions or available space")"
        default: return fallback
        }
    }

    nonisolated public static func friendlyModelError(_ error: Error, fallback: String, language: ResolvedAppLanguage = .chinese) -> String {
        formatNotice(fallback: fallback, detailKey: modelErrorKey(error), isChinese: language == .chinese)
    }

    nonisolated public static func friendlyTrackError(_ error: Error, fallback: String, language: ResolvedAppLanguage = .chinese) -> String {
        formatNotice(fallback: fallback, detailKey: trackErrorKey(error), isChinese: language == .chinese)
    }

    public func reportModelError(_ error: Error, action: ModelFailAction = .mount) {
        setError(.modelError(action, Self.modelErrorKey(error)))
    }

    public func reportStatusNotice(_ notice: RadioStatusNotice) {
        switch notice {
        case .invalidPublicKey: setStatus(.invalidPublicKey)
        case .invalidDroppedModel: setStatus(.invalidDroppedModel)
        case .missingAudioFile: setStatus(.missingAudioFile)
        }
    }

    private func setStatus(_ notice: LocalizedNotice?) {
        rawStatusOverride = nil
        statusNotice = notice
    }

    private func setError(_ notice: LocalizedNotice?) {
        rawErrorOverride = nil
        errorNotice = notice
    }

    private func handleResolvedLanguageChanged() {
        guard let staged = stagedMeta, let lid = staged.lyricId else { return }
        guard let draft = lyricDrafts.first(where: { $0.id == lid }), draft.isBuiltIn else { return }
        if isLyricLocked && staged.lyrics == currentLyrics { return }
        let allowedIds = Set(MusicPromptCompiler.filterRadioPoolDrafts(lyricDrafts, localeIdentifier: effectiveLocaleIdentifier).map(\.id))
        guard !allowedIds.contains(lid) else { return }
        guard let host = audioHost, let stagedGen = stagedHostGeneration, host.currentGeneration == stagedGen else { return }
        host.clearStagedNext()
        guard host.currentGeneration == stagedGen else { return }
        (stagedMeta, stagedToken, stagedHostGeneration) = (nil, nil, nil)
        needsPrebufferOnResume = true
        if host.currentState == .playing {
            scheduleBackgroundPrebufferIfEligible()
        }
    }

    public func station(forId id: String) -> FmStation {
        stations.first(where: { $0.id == id }) ?? FmStation.byId(id)
    }

    nonisolated public static func cleanLyricPreview(_ raw: String) -> String {
        parseLyricsToBlocks(raw).filter(\.kind.isVocal)
            .flatMap { $0.text.components(separatedBy: "\n") }
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: " · ")
    }

    private func syncDraftsWithRouteStack() {
        let hasComposer = routeStack.contains(.composer)
        let hasOnboarding = routeStack.contains(.onboarding)
        if !hasComposer {
            composerDraft = nil
            composerStationEdits.removeAll()
        }
        if !hasComposer && !hasOnboarding {
            previewPaletteIndex = nil
        }
        let activeIds = Set(routeStack.map(\.id))
        lyricEditorDrafts = lyricEditorDrafts.filter { activeIds.contains($0.key) }
        if let stationDraft = stationEditorDraft {
            let stillOpen = routeStack.contains { route in
                if case .stationEditor = route { return route.id == stationDraft.routeKey }
                return false
            }
            if !stillOpen { stationEditorDraft = nil }
        }
    }

    public func navigate(to route: ChassisRoute) {
        if route == .stage {
            popToRoot()
            return
        }
        guard currentRoute != route else { return }
        if let idx = routeStack.firstIndex(of: route) {
            lastNavigationForward = false
            routeStack = Array(routeStack.prefix(idx + 1))
        } else {
            lastNavigationForward = true
            routeStack.append(route)
        }
        syncDraftsWithRouteStack()
    }

    public func popRoute() {
        guard !routeStack.isEmpty else { return }
        lastNavigationForward = false
        routeStack.removeLast()
        syncDraftsWithRouteStack()
    }

    public func popToRoot() {
        if !routeStack.isEmpty {
            lastNavigationForward = false
            routeStack.removeAll()
        }
        syncDraftsWithRouteStack()
    }

    public func toggleLyricLock() { isLyricLocked.toggle() }

    public func cancelBootstrap() {
        stationSwitchTask?.cancel()
        (userStopped, desiredLaunch, isBootstrappingModel, bootProgress, bootStepIndex, bootStageCaption, statusMessage) = (true, nil, false, 0, 0, "", nil)
        audioHost?.stop()
        activeHostGeneration = audioHost?.currentGeneration ?? 0
        playbackState = .idle
    }

    public func selectStation(_ station: FmStation) {
        (previewPaletteIndex, composerDraft) = (nil, nil)
        if station.id != currentStation.id {
            previousStationFrequencyMhz = currentStation.frequencyMhz
            (customCaptionOverride, customBpmOverride) = (nil, nil)
        }
        (currentStation, errorMessage) = (station, nil)
        stationSwitchTask?.cancel()
        audioHost?.clearStagedNext()
        (stagedMeta, stagedToken, stagedHostGeneration, needsPrebufferOnResume) = (nil, nil, nil, false)
        guard playbackState == .playing || playbackState == .generating else { return }
        stationSwitchTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(220))
            guard !Task.isCancelled, let self else { return }
            self.startFreshTrack(for: station, overrideLyrics: nil, overrideLyricId: nil, forceFresh: true)
        }
    }

    public func resolvedComposerDraft(for station: FmStation, renderMode: MusicRenderMode? = nil) -> ComposerDraft {
        let edit = composerStationEdits[station.id]
        let isCurrent = station.id == currentStation.id
        let bpm = edit?.bpm ?? (isCurrent ? (customBpmOverride ?? station.bpm) : station.bpm)
        let caption = edit?.caption ?? (isCurrent ? (customCaptionOverride ?? station.caption) : station.caption)
        return ComposerDraft(station: station, bpm: bpm, caption: caption, renderMode: renderMode ?? composerDraft?.renderMode ?? self.renderMode)
    }

    public func applyComposerTune(station: FmStation, bpm: Int?, caption: String?, renderMode: MusicRenderMode, playNow: Bool, popToRoot: Bool = true) {
        stationSwitchTask?.cancel()
        audioHost?.clearStagedNext()
        (stagedMeta, stagedToken, stagedHostGeneration, needsPrebufferOnResume) = (nil, nil, nil, false)
        (previewPaletteIndex, composerDraft) = (nil, nil)
        composerStationEdits.removeAll()
        if station.id != currentStation.id { previousStationFrequencyMhz = currentStation.frequencyMhz }
        let trimmed = caption?.trimmingCharacters(in: .whitespacesAndNewlines)
        (currentStation, self.renderMode, errorMessage) = (station, renderMode, nil)
        (customBpmOverride, customCaptionOverride) = (bpm, (trimmed?.isEmpty == false) ? trimmed : nil)
        if popToRoot { self.popToRoot() }
        if playNow { startFreshTrack(for: station, overrideLyrics: nil, overrideLyricId: nil, forceFresh: true) }
    }

    @discardableResult
    public func saveAndSingLyric(id: String?, title: String, rawLyrics: String) -> Bool {
        let body = rawLyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasSingable = parseLyricsToBlocks(body).contains { $0.kind.isVocal && $0.text.contains { $0.isLetter || $0.isNumber } }
        guard hasSingable else { return false }
        let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        let existing = id.flatMap { key in lyricDrafts.first(where: { $0.id == key }) }
        let targetId = (id != nil && existing?.isBuiltIn != true) ? id! : "lyric_\(Self.nowMs())"
        let hasCjk = body.unicodeScalars.contains { (0x4E00...0x9FFF).contains($0.value) }
        let draft = LyricDraft(id: targetId, title: cleanTitle, text: body, languageTag: hasCjk ? "zh-CN" : "en-US", isBuiltIn: false, inRadioPool: existing?.inRadioPool ?? true, updatedAtMs: Self.nowMs())
        guard saveLyricDraft(draft) else { return false }
        let fromComposer = routeStack.count >= 2 && routeStack[routeStack.count - 2] == .composer
        if fromComposer, let pending = composerDraft {
            applyComposerTune(station: pending.station, bpm: pending.bpm, caption: pending.caption, renderMode: pending.renderMode, playNow: false, popToRoot: false)
        } else {
            stationSwitchTask?.cancel()
            (previewPaletteIndex, composerDraft) = (nil, nil)
            composerStationEdits.removeAll()
        }
        popToRoot()
        startFreshTrack(for: currentStation, overrideLyrics: body, overrideLyricId: targetId, forceFresh: true)
        return true
    }

    public func tunePreviousStation() { stepStation(-1) }
    public func tuneNextStation() { stepStation(1) }
    public func favoriteWavUrl(id: String) -> URL? { trackStore.favoriteWavUrl(id: id) }
    public func cachedWavUrl(id: String) -> URL? { trackStore.cachedWavUrl(id: id) }

    public func togglePlayPause() {
        errorMessage = nil
        stationSwitchTask?.cancel()
        switch playbackState {
        case .playing: audioHost?.pause()
        case .paused: audioHost?.resume()
        case .generating:
            (userStopped, desiredLaunch, isBootstrappingModel, bootProgress, bootStepIndex, bootStageCaption) = (true, nil, false, 0, 0, "")
            audioHost?.stop()
            activeHostGeneration = audioHost?.currentGeneration ?? 0
            playbackState = .idle
        case .idle, .error: startFreshTrack(for: currentStation, overrideLyrics: nil, overrideLyricId: nil, forceFresh: false)
        }
    }
    public func nextTrack() {
        errorMessage = nil
        stationSwitchTask?.cancel()
        if let cur = activeMeta {
            let skip = durationMs > 0 && elapsedMs < min(10_000, durationMs / 3) ? 1 : 0
            try? trackStore.recordFeedback(id: cur.id, source: cur.source, earlySkipDelta: skip, nowMs: Self.nowMs())
        }
        let lockConflict = isLyricLocked && !currentLyrics.isEmpty && stagedMeta?.lyrics != currentLyrics
        if stagedMeta?.stationId == currentStation.id && !lockConflict && audioHost?.skipToStagedNext() == true {
            activeHostGeneration = max(activeHostGeneration, audioHost?.currentGeneration ?? 0)
            return
        }
        startFreshTrack(for: currentStation, overrideLyrics: nil, overrideLyricId: nil, forceFresh: true)
    }
    public func previousTrack() {
        errorMessage = nil
        stationSwitchTask?.cancel()
        if elapsedMs <= 3_000, let prev = historyStack.popLast() { playMeta(prev) } else { seek(ms: 0) }
    }
    public func seek(ms: Int) {
        let clamped = max(0, durationMs > 0 ? min(durationMs, ms) : ms)
        (elapsedMs, lastElapsedReportedMs) = (clamped, clamped)
        audioHost?.seek(ms: clamped)
    }
    public func requestRemoveFavorite(id: String, title: String) {
        pendingUnfavorite = PendingUnfavorite(id: id, title: title)
    }
    public func requestToggleFavoriteCurrent() {
        guard let meta = activeMeta else { return }
        if trackStore.isFavorite(id: meta.id) {
            requestRemoveFavorite(
                id: meta.id,
                title: Self.displayTitle(
                    for: meta.title,
                    station: station(forId: meta.stationId),
                    seed: meta.seed,
                    language: resolvedLanguage,
                    isInstrumentalAutoTitle: meta.lyrics.isEmpty && meta.lyricId == nil
                )
            )
        } else { addFavoriteCurrent(meta) }
    }
    public func confirmRemoveFavorite() {
        guard let target = pendingUnfavorite else { return }
        pendingUnfavorite = nil
        removeFavorite(id: target.id)
    }
    public func toggleFavoriteCurrent() { requestToggleFavoriteCurrent() }
    private func addFavoriteCurrent(_ meta: ActiveTrackMeta) {
        guard let wavUrl = meta.wavUrl ?? trackStore.cachedWavUrl(id: meta.id) else {
            setStatus(.archiveBeforeFavorite)
            return
        }
        let fav = FavoriteTrack(id: meta.id, title: meta.title, prompt: meta.prompt, lyrics: meta.lyrics, bpm: meta.bpm, keyscale: meta.keyscale, durationMs: max(meta.durationMs, durationMs), seed: meta.seed, renderMode: meta.renderMode, stationId: meta.stationId, lyricId: meta.lyricId, createdAtMs: Self.nowMs(), lyricAlignment: meta.lyricAlignment)
        runOp(.favorite, .favorited) {
            _ = try trackStore.saveFavorite(fav, wavSourceUrl: wavUrl)
            (currentTrackIsFavorite, favorites) = (true, trackStore.listFavorites())
        }
    }
    public func removeFavorite(id: String) {
        runOp(.unfavorite, .unfavorited) {
            try trackStore.deleteFavorite(id: id)
            favorites = trackStore.listFavorites()
            if activeMeta?.id == id { currentTrackIsFavorite = false }
        }
    }
    public func playFavorite(_ track: FavoriteTrack) {
        switchStationForTrack(track.stationId)
        try? trackStore.recordFeedback(id: track.id, source: .favorite, replayDelta: 1, nowMs: Self.nowMs())
        playMeta(.from(track, wavUrl: trackStore.favoriteWavUrl(id: track.id)))
    }
    public func playCachedTrack(_ track: CachedTrack) {
        switchStationForTrack(track.stationId)
        playMeta(.from(track, wavUrl: trackStore.cachedWavUrl(id: track.id)))
    }
    public func playMoreLike(_ track: FavoriteTrack) {
        switchStationForTrack(track.stationId)
        startFreshTrack(for: currentStation, overrideLyrics: track.lyrics, overrideLyricId: track.lyricId, forceFresh: true)
    }

    @discardableResult
    public func saveCustomStation(_ station: FmStation) -> Bool {
        runOp(.saveStation, .savedStation(station.name)) {
            let stored = try trackStore.upsertCustomStation(station)
            stations = trackStore.listStations()
            if currentStation.id == stored.id { (currentStation, customCaptionOverride, customBpmOverride) = (stored, nil, nil) }
        }
    }
    @discardableResult
    public func deleteCustomStation(id: String) -> Bool {
        runOp(.deleteStation) {
            try trackStore.deleteCustomStation(id: id)
            stations = trackStore.listStations()
            if currentStation.id == id { (currentStation, customCaptionOverride, customBpmOverride) = (stations.first ?? FmStation.defaultStations[0], nil, nil) }
        }
    }
    @discardableResult
    public func saveLyricDraft(_ draft: LyricDraft) -> Bool {
        mutateDrafts(.saveDraft, .draftSaved) { _ = try trackStore.upsertLyricDraft(draft) }
    }
    public func deleteLyricDraft(id: String) { mutateDrafts(.deleteDraft, nil) { try trackStore.deleteLyricDraft(id: id) } }
    public func toggleLyricInRadioPool(id: String) {
        guard let d = lyricDrafts.first(where: { $0.id == id }) else { return }
        mutateDrafts(.updateDraft, nil) { try trackStore.setLyricInRadioPool(id: id, inPool: !d.inRadioPool) }
    }
    @discardableResult
    private func mutateDrafts(_ fail: TrackFailAction, _ ok: LocalizedNotice?, _ body: () throws -> Void) -> Bool {
        runOp(fail, ok) {
            try body()
            lyricDrafts = trackStore.listLyricDrafts()
        }
    }
    private func ensureModelIdle() -> Bool {
        guard !isModelBusy else {
            setStatus(.waitForModelOp)
            return false
        }
        return true
    }
    public func importLocalModelDirectory(at url: URL) {
        guard ensureModelIdle() else { return }
        do {
            _ = try modelStore.registerLocalDirectory(at: url)
            syncPacks(demo: false, notice: .modelMounted)
        } catch { setError(.modelError(.mount, Self.modelErrorKey(error))) }
    }
    public func activateModelPack(id: String) {
        guard ensureModelIdle() else { return }
        do {
            try modelStore.setActivePack(packId: id)
            syncPacks(demo: false, notice: .modelSwitched)
        } catch { setError(.modelError(.activate, Self.modelErrorKey(error))) }
    }
    public func deleteModelPack(id: String) {
        guard ensureModelIdle() else { return }
        do {
            try modelStore.deletePack(packId: id)
            syncPacks(demo: modelStore.activePack() == nil, notice: nil)
        } catch { setError(.modelError(.delete, Self.modelErrorKey(error))) }
    }

    public func importBbpack(at url: URL, trustedPublicKeyHex: String) {
        guard ensureModelIdle() else { return }
        let store = modelStore
        runAsyncModelTask(isImport: true, targetPackId: nil, failAction: .importPack) { onProg in
            try store.importBbpack(at: url, trustedPublicKeyHex: trustedPublicKeyHex) { p, _ in onProg(p, 0, 0) }.id
        } onSuccess: { [weak self] _ in
            self?.syncPacks(demo: false, notice: .modelImported)
        }
    }

    public func warmupActiveModel() {
        guard ensureModelIdle(), let pack = activePack else { return }
        let store = modelStore, packId = pack.id
        runAsyncModelTask(isImport: false, targetPackId: packId, failAction: .prepare) { onProg in
            try store.warmupPack(packId: packId) { done, total, _ in onProg(Double(done) / Double(max(1, total)), done, total) }
            return packId
        } onSuccess: { [weak self] _ in
            self?.setStatus(.modelReady)
        }
    }

    public func toggleDemoMode() {
        if !isDemoMode {
            isDemoMode = true
            setStatus(.switchedToDemo)
        } else if activePack != nil {
            isDemoMode = false
            setStatus(.switchedToLocal)
        } else {
            setStatus(.importPackFirst)
        }
        rebuildAudioHost()
    }
    private func runAsyncModelTask(
        isImport: Bool, targetPackId: String?, failAction: ModelFailAction,
        work: @escaping @Sendable (@escaping @Sendable (Double, Int, Int) -> Void) throws -> String,
        onSuccess: @escaping @MainActor (String) -> Void
    ) {
        let opId = UUID(), store = modelStore
        activeModelOpId = opId
        setError(nil)
        if isImport {
            (isImportingModel, isWarmingUp, importProgress) = (true, false, 0)
        } else {
            (isWarmingUp, isImportingModel, warmupProgress, warmupStepDone, warmupStepTotal) = (true, false, 0, 0, 0)
        }
        let report: @Sendable (Double, Int, Int) -> Void = { [weak self] p, done, total in
            Task { @MainActor in
                guard let self, self.activeModelOpId == opId, (targetPackId == nil || self.activePack?.id == targetPackId) else { return }
                if isImport {
                    self.importProgress = p
                } else {
                    (self.warmupProgress, self.warmupStepDone, self.warmupStepTotal) = (p, done, total)
                }
            }
        }
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let res = try work(report)
                await MainActor.run { [weak self] in
                    guard let self, self.activeModelOpId == opId, (targetPackId == nil || self.activePack?.id == targetPackId) else { return }
                    self.activeModelOpId = nil
                    (self.installedPacks, self.activePack) = (store.installedPacks(), store.activePack())
                    if isImport { (self.isImportingModel, self.importProgress) = (false, 1.0) } else { (self.isWarmingUp, self.warmupProgress, self.warmupStepDone, self.warmupStepTotal) = (false, 1.0, 0, 0) }
                    onSuccess(res)
                }
            } catch {
                await MainActor.run { [weak self] in
                    guard let self, self.activeModelOpId == opId, (targetPackId == nil || self.activePack?.id == targetPackId) else { return }
                    self.activeModelOpId = nil
                    (self.installedPacks, self.activePack) = (store.installedPacks(), store.activePack())
                    if isImport { self.isImportingModel = false } else { (self.isWarmingUp, self.warmupStepDone, self.warmupStepTotal) = (false, 0, 0) }
                    self.setError(.modelError(failAction, Self.modelErrorKey(error)))
                }
            }
        }
    }
    private func switchStationForTrack(_ stationId: String) {
        guard let st = stations.first(where: { $0.id == stationId }), st.id != currentStation.id else { return }
        previousStationFrequencyMhz = currentStation.frequencyMhz
        (customCaptionOverride, customBpmOverride, currentStation) = (nil, nil, st)
    }
    private func stepStation(_ delta: Int) {
        guard !stations.isEmpty else { return }
        selectStation(stations[((stations.firstIndex(where: { $0.id == currentStation.id }) ?? 0) + delta + stations.count) % stations.count])
    }
    @discardableResult
    private func runOp(_ failAction: TrackFailAction, _ okNotice: LocalizedNotice? = nil, _ body: () throws -> Void) -> Bool {
        do {
            try body()
            if let okNotice { setStatus(okNotice) }
            setError(nil)
            return true
        } catch {
            setError(.trackError(failAction, Self.trackErrorKey(error)))
            return false
        }
    }
    private func syncPacks(demo: Bool, notice: LocalizedNotice?) {
        (installedPacks, activePack, isDemoMode) = (modelStore.installedPacks(), modelStore.activePack(), demo)
        setError(nil)
        if let notice { setStatus(notice) }
        rebuildAudioHost()
    }

    private func rebuildAudioHost() {
        stationSwitchTask?.cancel()
        audioHost?.stop()
        hostEpoch &+= 1
        activeHostGeneration = 0
        let expected = hostEpoch
        (desiredLaunch, pendingSilentModelLoad, activeMeta, stagedMeta, stagedToken, lastCompletedSegId, userStopped) = (nil, nil, nil, nil, nil, nil, true)
        (stagedHostGeneration, needsPrebufferOnResume) = (nil, false)
        (playbackState, elapsedMs, lastElapsedReportedMs, durationMs, currentTrackIsFavorite) = (.idle, 0, 0, 0, false)
        (isBootstrappingModel, bootProgress, bootStepIndex, bootStageCaption) = (false, 0, 0, "")
        audioHost = AppleAudioHost(
            engine: isDemoMode ? demoEngine : realEngine,
            outputPort: outputPort ?? AVAudioEngineOutputPort(),
            nowPlayingPort: nowPlayingPort ?? SystemNowPlayingPort(),
            onRemoteNext: { [weak self] in DispatchQueue.main.async { MainActor.assumeIsolated { self?.nextTrack() } } },
            onEvent: { [weak self] env in
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        self?.dispatchHostEvent(env, epoch: expected)
                    }
                }
            }
        )
    }

    internal var hostEpochForTesting: UInt64 { hostEpoch }

    internal func dispatchHostEvent(_ env: AudioHostEventEnvelope, epoch: UInt64) {
        guard hostEpoch == epoch else { return }
        handleHostEvent(env)
    }

    private struct FreshTrackSpec {
        let meta: ActiveTrackMeta
        let requestJson, saveWavPath, canonicalId: String
    }

    private func currentPathsKey() -> String? {
        guard let paths = modelStore.modelPaths() else { return nil }
        return "\(paths.modelQttsUrl.path)|\(paths.accelBundleDirUrl.path)"
    }

    private func prepareFreshTrackSpec(for station: FmStation, overrideLyrics: String?, overrideLyricId: String?) -> FreshTrackSpec? {
        let seed = seedGenerator()
        var (lyrics, lyricId) = (overrideLyrics ?? station.defaultLyrics, overrideLyricId)
        if overrideLyrics == nil && isLyricLocked && !currentLyrics.isEmpty {
            (lyrics, lyricId) = (currentLyrics, activeMeta?.lyricId)
        } else if overrideLyrics == nil && station.allowsRandomVocals {
            let pool = MusicPromptCompiler.filterRadioPoolDrafts(lyricDrafts, localeIdentifier: effectiveLocaleIdentifier)
            if !pool.isEmpty && seed % 3 == 0 {
                let d = pool[Self.pickRadioPoolIndex(seed: seed, count: pool.count)]
                (lyrics, lyricId) = (d.text, d.id)
            }
        }
        let applyOverrides = station.id == currentStation.id && (customBpmOverride != nil || customCaptionOverride != nil)
        let effectiveStation = !applyOverrides ? station : FmStation(
            id: station.id, name: station.name, frequencyMhz: station.frequencyMhz,
            caption: customCaptionOverride ?? station.caption, bpm: customBpmOverride ?? station.bpm,
            keyscale: station.keyscale, timesignature: station.timesignature, defaultLyrics: station.defaultLyrics,
            paletteIndex: station.paletteIndex, language: station.language, isBuiltIn: station.isBuiltIn,
            allowsRandomVocals: station.allowsRandomVocals, stationRevision: station.stationRevision
        )
        guard let plan = try? MusicPromptCompiler.compile(station: effectiveStation, seed: seed, renderMode: renderMode, lyrics: lyrics, lyricId: lyricId, explicitlySelectedLyric: overrideLyrics != nil, localeIdentifier: effectiveLocaleIdentifier),
              let reqJson = try? plan.toRequestJson() else { return nil }
        let tag = UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(8).lowercased()
        let segId = "trk_\(station.id)_\(tag)"
        let draftTitle = plan.lyricId.flatMap { id in lyricDrafts.first(where: { $0.id == id })?.title }?.trimmingCharacters(in: .whitespacesAndNewlines)
        let title = (draftTitle?.isEmpty == false) ? draftTitle! : station.displayName(in: resolvedLanguage)
        let tmpWav = FileManager.default.temporaryDirectory.appendingPathComponent("bellbird_arch_\(segId).wav")
        let meta = ActiveTrackMeta(id: segId, title: title, prompt: plan.compiledCaption, lyrics: plan.compiledLyrics, keyscale: plan.keyscale, stationId: station.id, bpm: plan.bpm, durationMs: Int(plan.durationSecs * 1_000), seed: seed, renderMode: renderMode, lyricId: plan.lyricId, source: .fresh, wavUrl: nil)
        let canonical = computeCanonicalTrackId(presetId: station.id, seed: seed, lyricId: plan.lyricId)
        return FreshTrackSpec(meta: meta, requestJson: reqJson, saveWavPath: tmpWav.path, canonicalId: canonical)
    }

    private func recordCanonical(_ id: String) {
        recentCanonicalIds.append(id)
        if recentCanonicalIds.count > 12 { recentCanonicalIds.removeFirst(recentCanonicalIds.count - 12) }
    }

    private func cacheTrackMeta(_ meta: ActiveTrackMeta) {
        trackMetas[meta.id] = meta
        if trackMetas.count > 24, let drop = trackMetas.keys.first(where: { $0 != activeMeta?.id && $0 != stagedMeta?.id }) {
            trackMetas.removeValue(forKey: drop)
        }
    }

    private func startFreshTrack(for station: FmStation, overrideLyrics: String?, overrideLyricId: String?, forceFresh: Bool) {
        (userStopped, stagedMeta, stagedToken, desiredLaunch, lastCompletedSegId) = (false, nil, nil, nil, nil)
        (stagedHostGeneration, needsPrebufferOnResume) = (nil, false)
        if let prev = activeMeta { historyStack.append(prev) }
        let lockActive = isLyricLocked && !currentLyrics.isEmpty
        if !forceFresh && !isDemoMode && !lockActive, let next = pickScheduledLocalMeta(stationId: station.id, excludeId: nil) {
            playMeta(next)
            return
        }
        guard let spec = prepareFreshTrackSpec(for: station, overrideLyrics: overrideLyrics, overrideLyricId: overrideLyricId) else {
            setError(.compileFailed)
            return
        }
        activeMeta = spec.meta
        cacheTrackMeta(spec.meta)
        recordCanonical(spec.canonicalId)
        (currentTitle, currentLyrics, currentLyricTimings, currentTrackIsFavorite) = (spec.meta.title, spec.meta.lyrics, nil, false)
        (elapsedMs, lastElapsedReportedMs, durationMs, progress) = (0, 0, spec.meta.durationMs, MusicProgressSnapshot())
        launchStream(requestJson: spec.requestJson, segId: spec.meta.id, saveWavPath: spec.saveWavPath, title: spec.meta.title, subtitle: station.displayName(in: resolvedLanguage))
    }

    private func scheduleBackgroundPrebufferIfEligible() {
        guard !userStopped, stagedMeta == nil, audioHost?.currentState == .playing, audioHost?.hasStagedNext == false,
              thermalLevel.allowsAutoPrebuffer, !isBootstrappingModel, !initConsumerRunning else { return }
        let station = currentStation
        if !isDemoMode && !(isLyricLocked && !currentLyrics.isEmpty),
           let next = pickScheduledLocalMeta(stationId: station.id, excludeId: activeMeta?.id),
           let url = next.wavUrl, let host = audioHost {
            let expectedGen = host.currentGeneration, expEpoch = hostEpoch, expSegId = activeMeta?.id, expStationId = station.id
            let tok = host.reserveStageToken()
            let title = Self.displayTitle(
                for: next.title,
                station: station,
                seed: next.seed,
                language: resolvedLanguage,
                isInstrumentalAutoTitle: next.lyrics.isEmpty && next.lyricId == nil
            )
            let subtitle = station.displayName(in: resolvedLanguage)
            (stagedMeta, stagedToken, stagedHostGeneration, needsPrebufferOnResume) = (next, tok, expectedGen, false)
            cacheTrackMeta(next)
            Task.detached(priority: .utility) { [weak self] in
                let ok = (try? host.stageNextWav(url: url, segmentId: next.id, transitionStyle: .albumBreathingGap, title: title, subtitle: subtitle, expectedGeneration: expectedGen, expectedStageToken: tok)) ?? false
                await MainActor.run { [weak self] in
                    guard let self, self.hostEpoch == expEpoch, self.stagedToken == tok else { return }
                    if !ok || self.currentStation.id != expStationId || self.activeMeta?.id != expSegId {
                        (self.stagedMeta, self.stagedToken, self.stagedHostGeneration) = (nil, nil, nil)
                    }
                }
            }
            return
        }
        guard isDemoMode || (currentPathsKey().map { loadedModelKey == $0 } == true) else {
            ensureModelPreloadedInBackground()
            return
        }
        guard let spec = prepareFreshTrackSpec(for: station, overrideLyrics: nil, overrideLyricId: nil) else { return }
        (stagedMeta, stagedToken, stagedHostGeneration, needsPrebufferOnResume) = (spec.meta, nil, audioHost?.currentGeneration, false)
        cacheTrackMeta(spec.meta)
        audioHost?.stageNextStream(requestJson: spec.requestJson, segmentId: spec.meta.id, saveWavPath: spec.saveWavPath, transitionStyle: .albumBreathingGap, title: spec.meta.title, subtitle: station.displayName(in: resolvedLanguage))
    }

    private func ensureModelPreloadedInBackground() {
        guard !isDemoMode, !isModelBusy, !userStopped, audioHost?.currentState == .playing,
              let paths = modelStore.modelPaths() else { return }
        let key = "\(paths.modelQttsUrl.path)|\(paths.accelBundleDirUrl.path)"
        guard loadedModelKey != key else { return }
        pendingSilentModelLoad = SilentModelLoadRequest(modelKey: key, qtts: paths.modelQttsUrl.path, accel: paths.accelBundleDirUrl.path)
        runInitConsumerIfNeeded()
    }

    private func runInitConsumerIfNeeded() {
        guard !initConsumerRunning else { return }
        initConsumerRunning = true
        Task { @MainActor [weak self] in
            var completedSilentKey: String?
            defer {
                self?.initConsumerRunning = false
                if let self, let key = completedSilentKey,
                   self.desiredLaunch == nil, !self.isDemoMode,
                   self.currentPathsKey() == key {
                    self.scheduleBackgroundPrebufferIfEligible()
                }
            }
            while let self {
                if let req = self.desiredLaunch {
                    self.pendingSilentModelLoad = nil
                    let isCurrent = self.hostEpoch == req.epoch && !self.userStopped && self.activeMeta?.id == req.segId && self.desiredLaunch?.segId == req.segId
                    guard isCurrent else {
                        if self.desiredLaunch?.segId == req.segId && self.desiredLaunch?.epoch == req.epoch { self.desiredLaunch = nil }
                        if self.desiredLaunch == nil { (self.isBootstrappingModel, self.bootProgress, self.bootStepIndex, self.bootStageCaption) = (false, 0, 0, "") }
                        continue
                    }
                    if self.loadedModelKey == req.modelKey {
                        self.desiredLaunch = nil
                        (self.isBootstrappingModel, self.bootProgress, self.bootStepIndex, self.bootStageCaption, self.statusMessage) = (false, 1.0, 2, self.strings.modelReady, nil)
                        if let gen = self.audioHost?.playStream(requestJson: req.req, segmentId: req.segId, saveWavPath: req.wav, title: req.title, subtitle: req.sub) {
                            self.activeHostGeneration = gen
                        }
                        break
                    }
                    (self.bootProgress, self.bootStepIndex, self.bootStageCaption) = (0.62, 1, self.strings.loadingEngineEllipsis)
                    let engine = self.realEngine
                    do {
                        try await Task.detached(priority: .userInitiated) { try engine.initModel(path: req.qtts, cacheDir: req.accel) }.value
                        self.loadedModelKey = req.modelKey
                        if self.hostEpoch == req.epoch && !self.userStopped && self.activeMeta?.id == req.segId && self.desiredLaunch?.segId == req.segId {
                            (self.bootProgress, self.bootStepIndex, self.bootStageCaption) = (1.0, 2, self.strings.modelReady)
                        } else if self.desiredLaunch == nil {
                            (self.isBootstrappingModel, self.bootProgress, self.bootStepIndex, self.bootStageCaption) = (false, 0, 0, "")
                        }
                    } catch {
                        if self.desiredLaunch?.segId == req.segId && self.desiredLaunch?.epoch == req.epoch {
                            self.desiredLaunch = nil
                            (self.isBootstrappingModel, self.bootProgress, self.bootStepIndex, self.bootStageCaption) = (false, 0, 0, "")
                            if self.hostEpoch == req.epoch && !self.userStopped && self.activeMeta?.id == req.segId {
                                self.playbackState = .error
                                self.setError(.modelError(.load, Self.modelErrorKey(error)))
                            }
                        } else if self.desiredLaunch == nil {
                            (self.isBootstrappingModel, self.bootProgress, self.bootStepIndex, self.bootStageCaption) = (false, 0, 0, "")
                        }
                    }
                    continue
                }
                guard let silent = self.pendingSilentModelLoad else { break }
                self.pendingSilentModelLoad = nil
                if self.loadedModelKey == silent.modelKey || self.isDemoMode || self.isModelBusy { continue }
                let engine = self.realEngine
                do {
                    try await Task.detached(priority: .utility) { try engine.initModel(path: silent.qtts, cacheDir: silent.accel) }.value
                    self.loadedModelKey = silent.modelKey
                    completedSilentKey = silent.modelKey
                } catch {
                    // Silent background preload never interrupts local WAV playback or surfaces an error banner.
                }
            }
        }
    }

    private func launchStream(requestJson: String, segId: String, saveWavPath: String, title: String, subtitle: String) {
        if isDemoMode {
            if let gen = audioHost?.playStream(requestJson: requestJson, segmentId: segId, saveWavPath: saveWavPath, title: title, subtitle: subtitle) {
                activeHostGeneration = gen
            }
            return
        }
        guard let paths = modelStore.modelPaths() else {
            playbackState = .error
            setError(.noInstalledModel)
            return
        }
        let key = "\(paths.modelQttsUrl.path)|\(paths.accelBundleDirUrl.path)"
        if loadedModelKey == key && !initConsumerRunning {
            if let gen = audioHost?.playStream(requestJson: requestJson, segmentId: segId, saveWavPath: saveWavPath, title: title, subtitle: subtitle) {
                activeHostGeneration = gen
            }
            return
        }
        desiredLaunch = PendingInitLaunch(modelKey: key, qtts: paths.modelQttsUrl.path, accel: paths.accelBundleDirUrl.path, req: requestJson, segId: segId, wav: saveWavPath, title: title, sub: subtitle, epoch: hostEpoch)
        playbackState = .generating
        setStatus(.preparingMusic)
        (isBootstrappingModel, bootProgress, bootStepIndex, bootStageCaption) = (true, 0.22, 0, strings.checkingModelEllipsis)
        runInitConsumerIfNeeded()
    }

    private func pickScheduledLocalMeta(stationId: String, excludeId: String?) -> ActiveTrackMeta? {
        let slot = scheduler.scheduleNext(context: RadioSchedulerContext(presetId: stationId, wantVocal: false, thermalLevel: thermalLevel, recentCanonicalIds: recentCanonicalIds, nowMs: Self.nowMs()), catalog: trackStore.catalogTracks(stationId: stationId))
        guard slot.source != .fresh, let id = slot.track?.id, id != excludeId else { return nil }
        if let f = favorites.first(where: { $0.id == id }), let u = trackStore.favoriteWavUrl(id: id) { return .from(f, wavUrl: u) }
        if let c = recentTracks.first(where: { $0.id == id }), let u = trackStore.cachedWavUrl(id: id) { return .from(c, wavUrl: u) }
        return nil
    }

    private func validatedTimings(for meta: ActiveTrackMeta) -> [LyricLineTiming]? {
        meta.lyricAlignment?.validatedSungLines(for: meta.lyrics, lineCount: Self.visibleVocalLines(from: meta.lyrics).count)
    }

    private func playMeta(_ meta: ActiveTrackMeta) {
        stationSwitchTask?.cancel()
        switchStationForTrack(meta.stationId)
        (userStopped, stagedMeta, stagedToken, desiredLaunch, activeMeta, lastCompletedSegId) = (false, nil, nil, nil, meta, nil)
        (stagedHostGeneration, needsPrebufferOnResume) = (nil, false)
        cacheTrackMeta(meta)
        (isBootstrappingModel, bootProgress, bootStepIndex, bootStageCaption) = (false, 0, 0, "")
        (currentTitle, currentLyrics, currentLyricTimings, currentTrackIsFavorite) = (meta.title, meta.lyrics, validatedTimings(for: meta), trackStore.isFavorite(id: meta.id))
        (elapsedMs, lastElapsedReportedMs, durationMs) = (0, 0, meta.durationMs)
        let shownTitle = Self.displayTitle(
            for: meta.title,
            station: currentStation,
            seed: meta.seed,
            language: resolvedLanguage,
            isInstrumentalAutoTitle: meta.lyrics.isEmpty && meta.lyricId == nil
        )
        if let wavUrl = meta.wavUrl, let gen = try? audioHost?.playWavFile(url: wavUrl, segmentId: meta.id, title: shownTitle, subtitle: currentStation.displayName(in: resolvedLanguage)) {
            activeHostGeneration = gen
            scheduleBackgroundPrebufferIfEligible()
            ensureModelPreloadedInBackground()
            return
        }
        startFreshTrack(for: currentStation, overrideLyrics: meta.lyrics.isEmpty ? nil : meta.lyrics, overrideLyricId: meta.lyricId, forceFresh: true)
    }

    func handleHostEvent(_ env: AudioHostEventEnvelope) {
        let isStale = env.generation > 0 && env.generation < activeHostGeneration
        switch env.event {
        case .stateChanged(let next, let segId):
            if isStale { return }
            if next == .idle {
                if !userStopped, let curId = activeMeta?.id, lastCompletedSegId == curId {
                    (stagedMeta, stagedToken, stagedHostGeneration, needsPrebufferOnResume) = (nil, nil, nil, false)
                    startFreshTrack(for: currentStation, overrideLyrics: nil, overrideLyricId: nil, forceFresh: false)
                    return
                }
                needsPrebufferOnResume = false
                playbackState = .idle
                return
            }
            if let segId, let cur = activeMeta?.id, segId != cur && stagedMeta?.id != segId { return }
            playbackState = next
            if next == .playing && needsPrebufferOnResume {
                scheduleBackgroundPrebufferIfEligible()
            }
        case .progress(_, let snap):
            if isStale { return }
            progress = snap
        case .lyricAlignment(let segId, let payload):
            guard var meta = (activeMeta?.id == segId ? activeMeta : (stagedMeta?.id == segId ? stagedMeta : trackMetas[segId])) else { return }
            guard let validated = payload.validatedSungLines(for: meta.lyrics, lineCount: Self.visibleVocalLines(from: meta.lyrics).count) else { return }
            meta.lyricAlignment = payload
            cacheTrackMeta(meta)
            if stagedMeta?.id == segId { stagedMeta = meta }
            if activeMeta?.id == segId {
                activeMeta = meta
                currentLyricTimings = validated
            }
        case .position(_, let elapsed, let duration):
            if isStale { return }
            let delta = max(0, elapsed - lastElapsedReportedMs)
            if delta < 5_000 { cumulativeListeningMs += delta }
            (lastElapsedReportedMs, elapsedMs) = (elapsed, elapsed)
            if duration > 0 { durationMs = duration }
        case .streamArchived(let segId, let path, let dur):
            guard let meta = (activeMeta?.id == segId ? activeMeta : trackMetas[segId]) else { return }
            let alignment = trackMetas[segId]?.lyricAlignment ?? meta.lyricAlignment
            let cached = CachedTrack(id: meta.id, title: meta.title, prompt: meta.prompt, lyrics: meta.lyrics, bpm: meta.bpm, keyscale: meta.keyscale, durationMs: dur, seed: meta.seed, renderMode: meta.renderMode, stationId: meta.stationId, lyricId: meta.lyricId, createdAtMs: Self.nowMs(), lyricAlignment: alignment)
            let store = trackStore, expEpoch = hostEpoch
            Task.detached(priority: .utility) { [weak self] in
                guard (try? store.registerCachedTrack(cached, wavSourceUrl: URL(fileURLWithPath: path), moveSource: true)) != nil else { return }
                let wavUrl = store.cachedWavUrl(id: segId)
                await MainActor.run { [weak self] in
                    guard let self, self.hostEpoch == expEpoch else { return }
                    var updated = self.trackMetas[segId] ?? meta
                    (updated.wavUrl, updated.durationMs) = (wavUrl, dur)
                    if updated.lyricAlignment == nil { updated.lyricAlignment = alignment }
                    self.trackMetas[segId] = updated
                    if self.activeMeta?.id == segId { self.activeMeta = updated }
                    self.recentTracks = store.listCachedTracks()
                }
            }
        case .streamProducerFinished(let segId):
            if isStale { return }
            if segId == activeMeta?.id { scheduleBackgroundPrebufferIfEligible() }
        case .stagedTrackActivated(let segId, _, _):
            if isStale { return }
            if handleStagedActivation(segId: segId, isStream: false, generation: env.generation) {
                scheduleBackgroundPrebufferIfEligible()
                ensureModelPreloadedInBackground()
            }
        case .stagedStreamActivated(let segId, _):
            if isStale { return }
            _ = handleStagedActivation(segId: segId, isStream: true, generation: env.generation)
        case .trackCompleted(let segId):
            if isStale { return }
            lastCompletedSegId = segId
            if let meta = (activeMeta?.id == segId ? activeMeta : trackMetas[segId]) {
                try? trackStore.recordFeedback(id: segId, source: meta.source, completeDelta: 1, nowMs: Self.nowMs())
            }
        case .failed:
            if isStale { return }
            playbackState = .error
            setError(.generationFailed)
        case .renderedToWav: break
        }
    }

    private func handleStagedActivation(segId: String, isStream: Bool, generation: UInt64) -> Bool {
        guard let next = stagedMeta, next.id == segId else { return false }
        if isLyricLocked && !currentLyrics.isEmpty && next.lyrics != currentLyrics {
            (stagedMeta, stagedToken, stagedHostGeneration, needsPrebufferOnResume) = (nil, nil, nil, false)
            audioHost?.stop()
            activeHostGeneration = audioHost?.currentGeneration ?? 0
            startFreshTrack(for: currentStation, overrideLyrics: currentLyrics, overrideLyricId: activeMeta?.lyricId, forceFresh: true)
            return false
        }
        activeHostGeneration = max(activeHostGeneration, generation)
        if next.stationId != currentStation.id {
            (stagedMeta, stagedToken, stagedHostGeneration) = (nil, nil, nil)
            return false
        }
        if let prev = activeMeta { historyStack.append(prev) }
        (activeMeta, stagedMeta, stagedToken, stagedHostGeneration, lastCompletedSegId) = (next, nil, nil, nil, nil)
        (currentTitle, currentLyrics, currentLyricTimings, currentTrackIsFavorite) = (next.title, next.lyrics, validatedTimings(for: next), trackStore.isFavorite(id: next.id))
        (elapsedMs, lastElapsedReportedMs, durationMs) = (0, 0, next.durationMs)
        if isStream {
            progress = MusicProgressSnapshot()
            recordCanonical(computeCanonicalTrackId(presetId: next.stationId, seed: next.seed, lyricId: next.lyricId))
        }
        return true
    }

    private static func nowMs() -> Int64 { Int64(Date().timeIntervalSince1970 * 1_000) }
}
