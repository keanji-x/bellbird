import BellbirdCore
import Foundation

public enum AppLanguagePreference: String, CaseIterable, Codable, Hashable, Sendable {
    public static let defaultStorageKey = "bellbird.app.language"

    case auto
    case english
    case chinese

    public nonisolated static func loadFromDefaults(
        _ defaults: UserDefaults = .standard,
        key: String = defaultStorageKey
    ) -> AppLanguagePreference {
        defaults.string(forKey: key).flatMap(AppLanguagePreference.init(rawValue:)) ?? .auto
    }

    public nonisolated static func resolve(
        preference: AppLanguagePreference,
        systemLocaleIdentifier: String
    ) -> ResolvedAppLanguage {
        switch preference {
        case .english: return .english
        case .chinese: return .chinese
        case .auto:
            let norm = systemLocaleIdentifier.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            return norm.hasPrefix("zh") ? .chinese : .english
        }
    }

    public nonisolated func label(in strings: BellbirdStrings) -> String {
        switch self {
        case .auto: strings.langAuto
        case .english: strings.langEnglish
        case .chinese: strings.langChinese
        }
    }
}

public enum ResolvedAppLanguage: Equatable, Sendable {
    case english
    case chinese

    public nonisolated var localeIdentifier: String {
        switch self {
        case .english: "en-US"
        case .chinese: "zh-Hans"
        }
    }

    public nonisolated var locale: Locale {
        Locale(identifier: localeIdentifier)
    }
}

public struct BellbirdStrings: Equatable, Sendable {
    public let isChinese: Bool

    // Common
    public let back, close, cancel, delete, keep, reset, edit, more: String
    public let language, langAuto, langEnglish, langChinese: String

    // Main stage & mini bar
    public let playing, paused, signalLost, tapPlayToBegin: String
    public let tuning, composing, preparing, almostReady: String
    public let demoMode, demoImportModel, chooseDefaultStation, modelsAndEngine: String
    public let play, pause, stop, stopGenerating, prevTrack, nextTrack: String
    public let composer, library, favorite, unfavorite, pullToClose: String
    public let switchOrTuneLabel, importOrSwitchEngineLabel, moreActionsLabel: String
    public let lyricsLockedLabel, lyricsUnlockedLabel, waveformMatrixLabel, playProgressLabel: String

    // Composer & Station Editor
    public let composerFullTitle, composerCompactTitle, newStationFull, newStationCompact, editStationTitle: String
    public let stationFrequency, tempo, soundDescription, editPrompt, collapse, promptPlaceholder: String
    public let quality, qualityFast, qualityBalanced, qualityStudio: String
    public let generateAndPlay, writeLyrics: String
    public let stationNamePlaceholder, soundEditorPlaceholder, chassisColor: String
    public let saveStation, deleteStation, cannotUndo: String
    public let allStations, allStationsLabel, fmRulerLabel, scaleLabel: String

    // Library, Favorites & Lyrics
    public let recentSuffix, favorites, lyrics: String
    public let recentEmpty, favoritesEmpty, lyricsEmpty: String
    public let singAgainWithLyrics, moreLikeThis, revealInFinder: String
    public let autoPick, manualOnly, blankDraft, deleteDraft, audioFileMissing: String

    // Lyric Stationery
    public let writeSongTitle, saveDraft, songTitlePlaceholder, lyricLinePlaceholder: String
    public let instrumentalHint, demoVocalNote, singNow, untitledLyric: String
    public let selectSectionKindLabel, deleteSectionLabel: String

    // Boot, Model Deck & Onboarding
    public let preparingMusic, stepCheck, stepLoad, stepReady, stepPrepare: String
    public let checkingModelEllipsis, loadingEngineEllipsis, importingModelEllipsis: String
    public let changeModel, modelsTitle, installedModels, noModelInstalled: String
    public let localMusicEngine, modelReady, modelPending, activeLabel, activateLabel: String
    public let importModelPack, advancedOptions, localEngineMode, demoSynthMode: String
    public let mountLocalDir, prepareEngineAgain, packIdLabel, versionLabel, fingerprintLabel: String
    public let unlinkLocalModel, deleteModelPackTitle, unlinkAction, deletePackAction: String
    public let unlinkMessage, deletePackMessage, selectStationCta: String
    public let progressLabel, importProgressLabel, modelPrepProgressLabel: String

    // Toasts & Status
    public let invalidPublicKey, invalidDroppedModel: String
    public let archiveBeforeFavorite, favoritedToast, unfavoritedToast: String
    public let draftSavedToast, waitForModelOp, modelMountedToast, modelSwitchedToast: String
    public let modelImportedToast, modelReadyToast, switchedToDemoToast, switchedToLocalToast: String
    public let importPackFirstToast, noInstalledModel, compileFailed, generationFailed: String

    // Failure Prefixes
    public let failFavorite, failUnfavorite, failSaveStation, failDeleteStation: String
    public let failSaveDraft, failDeleteDraft, failUpdateDraft: String
    public let failMountModel, failSwitchModel, failDeleteModel, failImportPack, failPrepareModel, failLoadModel: String

    // Mac Menu Commands
    public let menuMountModelDir, menuImportBbpack, menuModelSettings: String
    public let menuPlayback, menuPlayPause, menuPrevStation, menuNextStation, menuToggleFavorite: String

    public nonisolated var frequencyLabel: String {
        isChinese ? "频点" : "Frequency"
    }

    public nonisolated func frequencyHeader(_ formatted: String) -> String {
        isChinese ? "频点 \(formatted) MHz" : "Frequency \(formatted) MHz"
    }

    public nonisolated func recentHeader(_ stationName: String) -> String {
        isChinese ? "\(stationName) · \(recentSuffix)" : "\(stationName) · \(recentSuffix)"
    }

    public nonisolated func confirmUnfavoriteTitle(_ title: String) -> String {
        isChinese ? "取消收藏「\(title)」？" : "Remove “\(title)” from Favorites?"
    }

    public nonisolated func confirmDeleteDraftTitle(_ title: String) -> String {
        isChinese ? "删除词稿「\(title)」？" : "Delete “\(title)”?"
    }

    public nonisolated func confirmDeleteStationTitle(_ name: String) -> String {
        isChinese ? "删除电台「\(name)」？" : "Delete “\(name)”?"
    }

    public nonisolated func stationSavedMessage(_ name: String) -> String {
        isChinese ? "已保存电台 \(name)" : "Saved “\(name)”"
    }

    public nonisolated func preparingModelProgress(_ done: Int, _ total: Int) -> String {
        isChinese ? "正在准备模型 · \(done)/\(total)" : "Preparing model · \(done)/\(total)"
    }

    public nonisolated func bootStepValue(_ index: Int) -> String {
        switch min(2, max(0, index)) {
        case 0: isChinese ? "检查模型" : "Checking model"
        case 1: isChinese ? "加载引擎" : "Loading engine"
        default: isChinese ? "准备就绪" : "Ready"
        }
    }

    public nonisolated func draftTitle(for raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed == "Untitled" || trimmed == "未命名词稿" {
            return untitledLyric
        }
        return raw
    }

    public nonisolated static func forLanguage(_ language: ResolvedAppLanguage) -> BellbirdStrings {
        language == .chinese ? .chinese : .english
    }

    public static let english = BellbirdStrings(
        isChinese: false,
        back: "Back", close: "Close", cancel: "Cancel", delete: "Delete", keep: "Keep", reset: "Reset", edit: "Edit", more: "More",
        language: "Language", langAuto: "Auto", langEnglish: "English", langChinese: "简体中文",
        playing: "Playing", paused: "Paused", signalLost: "Signal Interrupted", tapPlayToBegin: "Tap play to begin",
        tuning: "Tuning", composing: "Composing", preparing: "Preparing", almostReady: "Starting",
        demoMode: "Demo Mode", demoImportModel: "Demo · Import Model", chooseDefaultStation: "Choose Station…", modelsAndEngine: "Models & Engine…",
        play: "Play", pause: "Pause", stop: "Stop", stopGenerating: "Stop", prevTrack: "Previous", nextTrack: "Next",
        composer: "Tune", library: "Library", favorite: "Favorite", unfavorite: "Remove Favorite", pullToClose: "Pull down to close",
        switchOrTuneLabel: "Switch or tune station", importOrSwitchEngineLabel: "Import model or switch engine", moreActionsLabel: "More options",
        lyricsLockedLabel: "Lyrics locked", lyricsUnlockedLabel: "Lyrics unlocked", waveformMatrixLabel: "Instrumental waveform", playProgressLabel: "Playback progress",
        composerFullTitle: "Tune Studio", composerCompactTitle: "Tune", newStationFull: "New Station", newStationCompact: "New", editStationTitle: "Edit Station",
        stationFrequency: "Station", tempo: "Tempo", soundDescription: "Sound", editPrompt: "Edit Prompt", collapse: "Hide", promptPlaceholder: "Describe instruments, space, and mood…",
        quality: "Quality", qualityFast: "Fast", qualityBalanced: "Balanced", qualityStudio: "Studio",
        generateAndPlay: "Generate & Play", writeLyrics: "Write Lyrics",
        stationNamePlaceholder: "Station name", soundEditorPlaceholder: "Describe instruments and mood…", chassisColor: "Chassis",
        saveStation: "Save Station", deleteStation: "Delete Station", cannotUndo: "This cannot be undone.",
        allStations: "All", allStationsLabel: "All stations", fmRulerLabel: "FM tuning scale", scaleLabel: "Scale",
        recentSuffix: "Recent", favorites: "Favorites", lyrics: "Lyrics",
        recentEmpty: "Songs you listen to will appear here.",
        favoritesEmpty: "No favorites yet. Tap the heart while listening to save a track.",
        lyricsEmpty: "No lyrics yet. Write a song to get started.",
        singAgainWithLyrics: "Sing Again", moreLikeThis: "More Like This", revealInFinder: "Reveal in Finder",
        autoPick: "Auto-Pick", manualOnly: "Manual", blankDraft: "Empty draft", deleteDraft: "Delete Lyric", audioFileMissing: "Audio file not found",
        writeSongTitle: "Write a Song", saveDraft: "Save Draft", songTitlePlaceholder: "Song title (optional)", lyricLinePlaceholder: "Write lyrics here…",
        instrumentalHint: "Instrumental break — no vocals",
        demoVocalNote: "Demo mode plays melody only. Your lyrics can still be saved.",
        singNow: "Sing Now", untitledLyric: "Untitled Lyric", selectSectionKindLabel: "Section type", deleteSectionLabel: "Remove section",
        preparingMusic: "Preparing Music", stepCheck: "Check", stepLoad: "Load", stepReady: "Ready", stepPrepare: "Prepare",
        checkingModelEllipsis: "Checking model…", loadingEngineEllipsis: "Loading engine…", importingModelEllipsis: "Importing model…",
        changeModel: "Switch Model", modelsTitle: "Models", installedModels: "Installed",
        noModelInstalled: "No model pack installed yet. Try Demo Mode anytime.",
        localMusicEngine: "Local Music Engine", modelReady: "Ready", modelPending: "Needs Setup", activeLabel: "Active", activateLabel: "Use",
        importModelPack: "Import Model Pack", advancedOptions: "Advanced", localEngineMode: "Local Engine", demoSynthMode: "Demo Synth",
        mountLocalDir: "Mount Local Directory", prepareEngineAgain: "Prepare Engine Again", packIdLabel: "Pack ID", versionLabel: "Version", fingerprintLabel: "Fingerprint",
        unlinkLocalModel: "Unlink Local Model?", deleteModelPackTitle: "Delete Model Pack?", unlinkAction: "Unlink", deletePackAction: "Delete Pack",
        unlinkMessage: "Removes the link only. Local files remain untouched.",
        deletePackMessage: "Removes the imported model files from app storage.",
        selectStationCta: "Select Station", progressLabel: "Preparation progress", importProgressLabel: "Import progress", modelPrepProgressLabel: "Model preparation progress",
        invalidPublicKey: "Cancelled or invalid key format (64 lowercase hex chars required)",
        invalidDroppedModel: "Drop a local model directory or .bbpack file",
        archiveBeforeFavorite: "Available to favorite once archived", favoritedToast: "Added to Favorites", unfavoritedToast: "Removed from Favorites",
        draftSavedToast: "Draft saved", waitForModelOp: "Wait for the current model operation to finish",
        modelMountedToast: "Local model mounted", modelSwitchedToast: "Model switched", modelImportedToast: "Model imported", modelReadyToast: "Model ready",
        switchedToDemoToast: "Switched to Demo Mode", switchedToLocalToast: "Switched to Local Engine",
        importPackFirstToast: "Import a model pack first", noInstalledModel: "No installed model found",
        compileFailed: "Could not prepare track settings", generationFailed: "Generation hit a snag. Please try again.",
        failFavorite: "Couldn’t favorite", failUnfavorite: "Couldn’t remove favorite", failSaveStation: "Couldn’t save station", failDeleteStation: "Couldn’t delete station",
        failSaveDraft: "Couldn’t save lyric", failDeleteDraft: "Couldn’t delete lyric", failUpdateDraft: "Couldn’t update lyric",
        failMountModel: "Couldn’t mount model", failSwitchModel: "Couldn’t switch model", failDeleteModel: "Couldn’t delete model",
        failImportPack: "Couldn’t import model pack", failPrepareModel: "Couldn’t prepare model", failLoadModel: "Couldn’t load model",
        menuMountModelDir: "Mount Local Model Directory…", menuImportBbpack: "Import Model Pack…", menuModelSettings: "Models & Engine…",
        menuPlayback: "Playback", menuPlayPause: "Play / Pause", menuPrevStation: "Previous Station", menuNextStation: "Next Station", menuToggleFavorite: "Toggle Favorite"
    )

    public static let chinese = BellbirdStrings(
        isChinese: true,
        back: "返回", close: "关闭", cancel: "取消", delete: "删除", keep: "保留", reset: "还原", edit: "编辑", more: "更多",
        language: "语言", langAuto: "自动", langEnglish: "English", langChinese: "简体中文",
        playing: "播放中", paused: "已暂停", signalLost: "信号中断", tapPlayToBegin: "点播放开始",
        tuning: "调频中", composing: "编织旋律", preparing: "准备播放", almostReady: "即将播放",
        demoMode: "演示模式", demoImportModel: "演示模式 · 导入模型", chooseDefaultStation: "重选初始电台…", modelsAndEngine: "模型与引擎…",
        play: "播放", pause: "暂停", stop: "停止", stopGenerating: "停止生成", prevTrack: "上一首", nextTrack: "下一首",
        composer: "创作台", library: "电台库", favorite: "收藏", unfavorite: "取消收藏", pullToClose: "下拉关闭",
        switchOrTuneLabel: "切换或调制电台", importOrSwitchEngineLabel: "导入模型或切换引擎", moreActionsLabel: "更多操作",
        lyricsLockedLabel: "已锁定词稿", lyricsUnlockedLabel: "未锁定词稿", waveformMatrixLabel: "器乐声波点阵", playProgressLabel: "播放进度",
        composerFullTitle: "调频创作台", composerCompactTitle: "创作台", newStationFull: "新建电台", newStationCompact: "新建", editStationTitle: "编辑电台",
        stationFrequency: "电台频率", tempo: "速度", soundDescription: "声音描述", editPrompt: "编辑提示词", collapse: "收起", promptPlaceholder: "描述乐器、氛围与空间感…",
        quality: "音质档位", qualityFast: "极速", qualityBalanced: "均衡", qualityStudio: "录音室",
        generateAndPlay: "生成并播放", writeLyrics: "写歌词",
        stationNamePlaceholder: "电台名称", soundEditorPlaceholder: "描述乐器与情绪…", chassisColor: "机身颜色",
        saveStation: "保存电台", deleteStation: "删除此电台", cannotUndo: "删除后无法恢复。",
        allStations: "全部", allStationsLabel: "全部电台", fmRulerLabel: "调频刻度尺", scaleLabel: "刻度",
        recentSuffix: "最近播放", favorites: "收藏", lyrics: "词稿",
        recentEmpty: "听过的歌会留在这里。",
        favoritesEmpty: "暂无收藏曲目。播放时轻点右上心形即可留存。",
        lyricsEmpty: "暂无词稿，写一首歌开始创作。",
        singAgainWithLyrics: "用这首词再唱", moreLikeThis: "同台再作", revealInFinder: "在访达中显示",
        autoPick: "随机选用", manualOnly: "仅手动", blankDraft: "空白词稿", deleteDraft: "删除词稿", audioFileMissing: "未找到音频文件",
        writeSongTitle: "写一首歌", saveDraft: "存草稿", songTitlePlaceholder: "曲目名称（可选）", lyricLinePlaceholder: "在此书写歌词…",
        instrumentalHint: "纯器乐间奏，不填人声",
        demoVocalNote: "演示模式暂不支持人声演唱，词稿可先保存。",
        singNow: "开始唱", untitledLyric: "未命名词稿", selectSectionKindLabel: "选择段落类型", deleteSectionLabel: "删除段落",
        preparingMusic: "正在准备音乐", stepCheck: "检查", stepLoad: "加载", stepReady: "就绪", stepPrepare: "准备",
        checkingModelEllipsis: "正在检查模型…", loadingEngineEllipsis: "正在加载引擎…", importingModelEllipsis: "正在导入模型…",
        changeModel: "更换模型", modelsTitle: "模型", installedModels: "已安装模型",
        noModelInstalled: "尚未导入模型包。可先使用演示模式体验。",
        localMusicEngine: "本地音乐引擎", modelReady: "已就绪", modelPending: "待准备", activeLabel: "当前", activateLabel: "启用",
        importModelPack: "导入模型包", advancedOptions: "高级选项", localEngineMode: "本地引擎", demoSynthMode: "演示合成",
        mountLocalDir: "挂载本地模型目录", prepareEngineAgain: "重新准备引擎", packIdLabel: "包 ID", versionLabel: "版本", fingerprintLabel: "指纹",
        unlinkLocalModel: "解除本地模型关联？", deleteModelPackTitle: "删除模型安装包？", unlinkAction: "解除关联", deletePackAction: "删除安装包",
        unlinkMessage: "仅解除目录关联，不会删除硬盘上的原始文件。",
        deletePackMessage: "将从应用目录中永久删除该模型包文件。",
        selectStationCta: "选定电台", progressLabel: "准备进度", importProgressLabel: "导入进度", modelPrepProgressLabel: "模型准备进度",
        invalidPublicKey: "已取消或公钥格式无效（需 64 位小写十六进制）",
        invalidDroppedModel: "请拖放本地模型目录或 .bbpack 文件",
        archiveBeforeFavorite: "音频归档后可收藏", favoritedToast: "已收藏", unfavoritedToast: "已取消收藏",
        draftSavedToast: "已保存词稿", waitForModelOp: "请等待当前模型操作完成",
        modelMountedToast: "已挂载本地模型", modelSwitchedToast: "已切换模型", modelImportedToast: "模型已导入", modelReadyToast: "模型已就绪",
        switchedToDemoToast: "已切换至演示模式", switchedToLocalToast: "已切换至本地引擎",
        importPackFirstToast: "请先导入模型包", noInstalledModel: "未找到已安装的模型文件",
        compileFailed: "无法编译曲目参数", generationFailed: "生成遇到问题，请重试",
        failFavorite: "收藏失败", failUnfavorite: "取消收藏失败", failSaveStation: "保存电台失败", failDeleteStation: "删除电台失败",
        failSaveDraft: "保存词稿失败", failDeleteDraft: "删除词稿失败", failUpdateDraft: "更新词稿失败",
        failMountModel: "挂载模型失败", failSwitchModel: "切换模型失败", failDeleteModel: "删除模型失败",
        failImportPack: "导入模型包失败", failPrepareModel: "准备模型失败", failLoadModel: "加载模型失败",
        menuMountModelDir: "挂载本地模型目录…", menuImportBbpack: "导入 .bbpack 模型包…", menuModelSettings: "模型与引擎…",
        menuPlayback: "播放", menuPlayPause: "播放 / 暂停", menuPrevStation: "上一频点", menuNextStation: "下一频点", menuToggleFavorite: "收藏 / 取消收藏"
    )
}

public extension FmStation {
    nonisolated func displayName(in language: ResolvedAppLanguage) -> String {
        guard language == .chinese else { return name }
        switch id {
        case "lofi_piano": return "深夜钢琴"
        case "rainy_jazz": return "雨夜爵士"
        case "morning_folk": return "晨光木吉他"
        case "focus_ambient": return "专注白噪"
        case "city_pop": return "日落合成器"
        case "tea_chamber": return "茶室弦乐"
        case "indie_vocal": return "轻吟民谣"
        default: return name
        }
    }

    nonisolated func moodSummary(in language: ResolvedAppLanguage) -> String? {
        switch (id, language) {
        case ("lofi_piano", .english): "Warm felt piano · soft vinyl dust · late-night study"
        case ("rainy_jazz", .english): "Rainy trio · Rhodes keys & upright bass · relaxed lounge"
        case ("morning_folk", .english): "Sunlit fingerstyle guitar · soft cello · morning breeze"
        case ("focus_ambient", .english): "Minimal analog drone · glass chords · deep calm focus"
        case ("city_pop", .english): "Sunset city pop · silky synth & bass · breezy evening"
        case ("tea_chamber", .english): "Quiet chamber strings · pizzicato & cello · serene waltz"
        case ("indie_vocal", .english): "Soft indie folk · strummed guitar · dreamy twilight"
        case ("lofi_piano", .chinese): "柔和毛毡钢琴 · 轻微黑胶底噪 · 深夜书房氛围"
        case ("rainy_jazz", .chinese): "雨夜爵士三重奏 · 电钢琴与低音提琴 · 舒缓微醺"
        case ("morning_folk", .chinese): "晨光木吉他 · 轻柔大提琴铺底 · 清爽咖啡气息"
        case ("focus_ambient", .chinese): "极简模拟氛围 · 玻璃感合成和弦 · 沉静专注"
        case ("city_pop", .chinese): "日落城市流行 · 丝滑合成器与贝斯 · 复古晚风"
        case ("tea_chamber", .chinese): "静谧茶室弦乐 · 拨弦与独奏大提琴 · 温润克制"
        case ("indie_vocal", .chinese): "柔和独立民谣 · 轻扫木吉他 · 梦幻暮色"
        default: nil
        }
    }

    nonisolated var localizedDisplayName: String { displayName(in: .chinese) }
    nonisolated var localizedMoodSummary: String? { moodSummary(in: .chinese) }
}

public extension MorandiPalette {
    nonisolated func displayName(in language: ResolvedAppLanguage) -> String {
        guard language == .english else { return name }
        switch key {
        case "dusty_rose": return "Dusty Rose"
        case "slate_mist": return "Slate Mist"
        case "sage_ash": return "Sage Ash"
        case "oat_khaki", "oat_aluminum": return "Oat Khaki"
        case "lilac_smoke": return "Lilac Smoke"
        case "terracotta": return "Terracotta"
        case "celadon_porcelain": return "Celadon Porcelain"
        case "indigo_ink": return "Indigo Ink"
        default: return name
        }
    }
}

public extension LyricSectionKind {
    nonisolated func localizedName(in language: ResolvedAppLanguage) -> String {
        if language == .chinese {
            switch self {
            case .intro: return "前奏"
            case .verse: return "主歌"
            case .preChorus: return "导歌"
            case .chorus: return "副歌"
            case .bridge: return "桥段"
            case .outro: return "尾声"
            case .instrumental: return "间奏"
            }
        }
        switch self {
        case .intro: return "Intro"
        case .verse: return "Verse"
        case .preChorus: return "Pre-Chorus"
        case .chorus: return "Chorus"
        case .bridge: return "Bridge"
        case .outro: return "Outro"
        case .instrumental: return "Instrumental"
        }
    }
}
