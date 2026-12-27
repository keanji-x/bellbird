import Foundation

/// Quality profile forwarded to Rust `MusicRequestParams.quality_profile`.
public enum MusicRenderMode: String, Codable, CaseIterable, Sendable {
    case fast, balanced, studio
}

/// Unified FM station model for the 7 built-in presets and user custom stations.
public struct FmStation: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public let name: String
    public let frequencyMhz: Double
    public let caption: String
    public let bpm: Int
    public let keyscale: String
    public let timesignature: String
    public let defaultLyrics: String
    public let paletteIndex: Int
    public let language: String
    public let isBuiltIn: Bool
    public let allowsRandomVocals: Bool
    public let stationRevision: Int

    public init(
        id: String, name: String, frequencyMhz: Double, caption: String, bpm: Int, keyscale: String,
        timesignature: String = "4", defaultLyrics: String = "", paletteIndex: Int = 1,
        language: String = "auto", isBuiltIn: Bool = false, allowsRandomVocals: Bool = true, stationRevision: Int = 1
    ) {
        self.id = id; self.name = name
        self.frequencyMhz = min(108.0, max(88.0, frequencyMhz))
        self.caption = caption; self.bpm = min(240, max(40, bpm))
        self.keyscale = keyscale; self.timesignature = timesignature
        self.defaultLyrics = defaultLyrics; self.paletteIndex = paletteIndex
        self.language = language; self.isBuiltIn = isBuiltIn
        self.allowsRandomVocals = allowsRandomVocals; self.stationRevision = max(1, stationRevision)
    }

    public var formattedFrequency: String { String(format: "%.1f", frequencyMhz) }

    private enum CodingKeys: String, CodingKey {
        case id, name, frequencyMhz, caption, bpm, keyscale, timesignature, defaultLyrics, paletteIndex, language, isBuiltIn, allowsRandomVocals, stationRevision
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            id: try c.decode(String.self, forKey: .id), name: try c.decode(String.self, forKey: .name),
            frequencyMhz: try c.decode(Double.self, forKey: .frequencyMhz), caption: try c.decode(String.self, forKey: .caption),
            bpm: try c.decode(Int.self, forKey: .bpm), keyscale: try c.decode(String.self, forKey: .keyscale),
            timesignature: try c.decodeIfPresent(String.self, forKey: .timesignature) ?? "4", defaultLyrics: try c.decodeIfPresent(String.self, forKey: .defaultLyrics) ?? "",
            paletteIndex: try c.decodeIfPresent(Int.self, forKey: .paletteIndex) ?? 1, language: try c.decodeIfPresent(String.self, forKey: .language) ?? "auto",
            isBuiltIn: try c.decodeIfPresent(Bool.self, forKey: .isBuiltIn) ?? false, allowsRandomVocals: try c.decodeIfPresent(Bool.self, forKey: .allowsRandomVocals) ?? true,
            stationRevision: try c.decodeIfPresent(Int.self, forKey: .stationRevision) ?? 1
        )
    }

    public static let defaultStations: [FmStation] = [
        FmStation(id: "lofi_piano", name: "Lo-Fi Piano", frequencyMhz: 88.4,
            caption: "warm mellow lofi felt piano, soft vinyl crackle, dusty brushed drums, cozy late night study ambience, gentle tape saturation",
            bpm: 84, keyscale: "C minor", paletteIndex: 1, isBuiltIn: true),
        FmStation(id: "rainy_jazz", name: "Rainy Jazz", frequencyMhz: 91.8,
            caption: "intimate rainy night jazz trio, smoky Rhodes electric piano, warm upright bass, delicate ride cymbal brush groove, relaxed nocturnal lounge mood",
            bpm: 92, keyscale: "F major", paletteIndex: 4, isBuiltIn: true),
        FmStation(id: "morning_folk", name: "Morning Folk", frequencyMhz: 95.2,
            caption: "sunlit acoustic fingerstyle folk guitar, soft shaker percussion, warm mellow cello pad, peaceful morning coffee breeze, organic studio recording",
            bpm: 102, keyscale: "G major", paletteIndex: 3, isBuiltIn: true),
        FmStation(id: "focus_ambient", name: "Focus Ambient", frequencyMhz: 98.6,
            caption: "minimalist warm analog ambient drone, soft evolving glass synthesizer chords, subtle distant rain texture, deep calm concentration atmosphere, slow breathing rhythm",
            bpm: 72, keyscale: "D minor", paletteIndex: 6, isBuiltIn: true, allowsRandomVocals: false),
        FmStation(id: "city_pop", name: "City Pop", frequencyMhz: 102.0,
            caption: "nostalgic sunset city pop groove, silky FM synth chords, funky slap bassline, crisp vintage drum machine, shimmering electric guitar rhythm, breezy Tokyo evening vibe",
            bpm: 112, keyscale: "A minor", paletteIndex: 0, isBuiltIn: true),
        FmStation(id: "tea_chamber", name: "Tea Chamber", frequencyMhz: 104.8,
            caption: "serene minimalist chamber ensemble, delicate pizzicato strings, lyrical solo cello and warm viola harmony, quiet wooden tea room acoustics, refined contemplative waltz feel",
            bpm: 78, keyscale: "E minor", timesignature: "3", paletteIndex: 2, isBuiltIn: true, allowsRandomVocals: false),
        FmStation(id: "indie_vocal", name: "Indie Acoustic", frequencyMhz: 107.4,
            caption: "soft indie acoustic ballad, gentle strummed acoustic guitar, subtle warm upright bass, delicate room reverb, dreamy twilight atmosphere",
            bpm: 96, keyscale: "D major", paletteIndex: 5, isBuiltIn: true),
    ]

    public static func byId(_ id: String?) -> FmStation {
        guard let id, !id.isEmpty else { return defaultStations[0] }
        return defaultStations.first(where: { $0.id == id }) ?? defaultStations[0]
    }
}

/// Built-in or user-authored lyric draft in the notebook.
public struct LyricDraft: Codable, Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public let title: String
    public let text: String
    public let languageTag: String
    public let isBuiltIn: Bool
    public let inRadioPool: Bool
    public let updatedAtMs: Int64
    public let revision: Int

    public init(
        id: String, title: String, text: String, languageTag: String = "en-US",
        isBuiltIn: Bool = false, inRadioPool: Bool = false, updatedAtMs: Int64 = 0, revision: Int = 1
    ) {
        self.id = id; self.title = title; self.text = text; self.languageTag = languageTag
        self.isBuiltIn = isBuiltIn; self.inRadioPool = inRadioPool
        self.updatedAtMs = updatedAtMs; self.revision = max(1, revision)
    }

    public static let builtInSamples: [LyricDraft] = [
        LyricDraft(id: "lyric_builtin_last_train", title: "末班车",
            text: "[verse]\n末班车开过微凉的长街\n车窗里亮起淡淡的月色\n\n[chorus]\n晚风穿过旧街角亮起的窗\n把整座城市的喧嚣轻轻放凉\n耳机里留住这一刻温柔的微光",
            languageTag: "zh-CN", isBuiltIn: true, inRadioPool: true),
        LyricDraft(id: "lyric_builtin_sea_letter", title: "海边来信",
            text: "[verse]\n潮水退去后的白色长堤\n风把未寄出的信折叠在手心\n\n[chorus]\n听远方灯塔慢慢数着星光\n所有走散的话都顺着海浪回响",
            languageTag: "zh-CN", isBuiltIn: true, inRadioPool: true),
        LyricDraft(id: "lyric_builtin_twilight_hum", title: "Twilight Hum",
            text: "[verse]\nSoft light falls across the quiet floor\nEvening drifts outside the open door\n\n[chorus]\nStay a little longer in this amber haze\nLet the vinyl turn through the quiet days",
            languageTag: "en-US", isBuiltIn: true, inRadioPool: true),
    ]
}
