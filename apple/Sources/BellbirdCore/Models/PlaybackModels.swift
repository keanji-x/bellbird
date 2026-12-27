import CryptoKit
import Foundation

/// Single lyric line timing decoded from engine alignment JSON or legacy sidecars.
public struct LyricLineTiming: Codable, Equatable, Hashable, Sendable {
    public let lineIndex, startMs, endMs: Int
    public let sung: Bool

    enum CodingKeys: String, CodingKey {
        case lineIndex, startMs, endMs, sung
    }

    public init(lineIndex: Int, startMs: Int, endMs: Int, sung: Bool = true) {
        (self.lineIndex, self.startMs, self.endMs, self.sung) = (lineIndex, startMs, endMs, sung)
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        lineIndex = try c.decode(Int.self, forKey: .lineIndex)
        startMs = try c.decode(Int.self, forKey: .startMs)
        endMs = try c.decode(Int.self, forKey: .endMs)
        sung = try c.decodeIfPresent(Bool.self, forKey: .sung) ?? true
    }
}

/// Anti-poisoning lyric alignment payload bound to normalized lyrics SHA-256.
public struct LyricTimingPayload: Codable, Equatable, Hashable, Sendable {
    public let version, durationMs: Int
    public let source: String
    public let lyricsSha256: String?
    public let confidence: Double
    public let lines: [LyricLineTiming]

    public init(
        version: Int = 1,
        source: String,
        lyricsSha256: String? = nil,
        durationMs: Int,
        confidence: Double,
        lines: [LyricLineTiming]
    ) {
        (self.version, self.source, self.lyricsSha256, self.durationMs, self.confidence, self.lines) = (
            version, source, lyricsSha256, durationMs, confidence, lines
        )
    }

    public static func lyricsSha256Hex(for lyrics: String) -> String {
        let normalized = lyrics
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return SHA256.hash(data: Data(normalized.utf8))
            .map { String(format: "%02x", $0) }
            .joined()
    }

    public static func decode(from json: String) throws -> LyricTimingPayload {
        try JSONDecoder().decode(LyricTimingPayload.self, from: Data(json.utf8))
    }

    public func validatedSungLines(for lyrics: String, lineCount: Int) -> [LyricLineTiming]? {
        guard version == 1, lineCount > 0, !lines.isEmpty else { return nil }
        if let expectedHash = lyricsSha256 {
            guard expectedHash.lowercased() == Self.lyricsSha256Hex(for: lyrics) else {
                return nil
            }
        }
        guard lines.allSatisfy({ $0.lineIndex >= 0 && $0.lineIndex < lineCount }) else {
            return nil
        }
        let sungLines = lines.filter { $0.sung && $0.startMs < $0.endMs }
        if !sungLines.isEmpty {
            return sungLines
        }
        return lines.allSatisfy({ !$0.sung }) ? [] : nil
    }
}

/// Pipeline stages matching `BELLBIRD_MUSIC_STAGE_*` (0..4).
public enum MusicPlaybackStage: UInt8, Codable, Equatable, Sendable {
    case encodingText = 0, composingLm = 1, renderingFlow = 2, decodingAudio = 3, done = 4

    public var uiStepIndex: Int {
        switch self {
        case .encodingText, .composingLm: 0
        case .renderingFlow: 1
        case .decodingAudio: 2
        case .done: 3
        }
    }
}

/// Generation progress snapshot mirroring `BellbirdMusicProgress`.
public struct MusicProgressSnapshot: Equatable, Sendable {
    public let stage: MusicPlaybackStage
    public let flags: UInt8
    public let current: UInt32
    public let total: UInt32
    public let emittedSamples: UInt64

    public init(stage: MusicPlaybackStage = .encodingText, flags: UInt8 = 0, current: UInt32 = 0, total: UInt32 = 0, emittedSamples: UInt64 = 0) {
        self.stage = stage; self.flags = flags; self.current = current; self.total = total; self.emittedSamples = emittedSamples
    }

    public var isNpuReleased: Bool { (flags & 1) != 0 }
    public var usesDecoder256: Bool { (flags & 2) != 0 }
    public var hasLyricAlignment: Bool { (flags & 4) != 0 }
}

/// Model capabilities decoded from `bellbird_music_capabilities_json` (snake_case).
public struct MusicCapabilities: Codable, Equatable, Sendable {
    public let capacity: Int
    public let windowFrames: Int
    public let windowOverlapFrames: Int
    public let windowStrideFrames: Int
    public let recommendedSegmentMs: Int
    public let maxDurationMs: Int
    public let promptMaxTokens: Int
    public let lyricsMaxTokens: Int
    public let textBudgetTokens: Int
    public let shortDitTextBudgetTokens: Int?
    public let usesNpuDecoder: Bool
    public let supportsIntraSongStreaming: Bool

    enum CodingKeys: String, CodingKey {
        case capacity, windowFrames = "window_frames", windowOverlapFrames = "window_overlap_frames"
        case windowStrideFrames = "window_stride_frames", recommendedSegmentMs = "recommended_segment_ms"
        case maxDurationMs = "max_duration_ms", promptMaxTokens = "prompt_max_tokens"
        case lyricsMaxTokens = "lyrics_max_tokens", textBudgetTokens = "text_budget_tokens"
        case shortDitTextBudgetTokens = "short_dit_text_budget_tokens"
        case usesNpuDecoder = "uses_npu_decoder", supportsIntraSongStreaming = "supports_intra_song_streaming"
    }

    public init(
        capacity: Int, windowFrames: Int, windowOverlapFrames: Int, windowStrideFrames: Int,
        recommendedSegmentMs: Int, maxDurationMs: Int, promptMaxTokens: Int, lyricsMaxTokens: Int,
        textBudgetTokens: Int, shortDitTextBudgetTokens: Int? = nil, usesNpuDecoder: Bool, supportsIntraSongStreaming: Bool
    ) {
        self.capacity = capacity; self.windowFrames = windowFrames
        self.windowOverlapFrames = windowOverlapFrames; self.windowStrideFrames = windowStrideFrames
        self.recommendedSegmentMs = recommendedSegmentMs; self.maxDurationMs = maxDurationMs
        self.promptMaxTokens = promptMaxTokens; self.lyricsMaxTokens = lyricsMaxTokens
        self.textBudgetTokens = textBudgetTokens; self.shortDitTextBudgetTokens = shortDitTextBudgetTokens
        self.usesNpuDecoder = usesNpuDecoder; self.supportsIntraSongStreaming = supportsIntraSongStreaming
    }

    public static let defaultAllNpu = MusicCapabilities(
        capacity: 3072, windowFrames: 256, windowOverlapFrames: 16, windowStrideFrames: 240,
        recommendedSegmentMs: 29_440, maxDurationMs: 115_840, promptMaxTokens: 256,
        lyricsMaxTokens: 384, textBudgetTokens: 510, shortDitTextBudgetTokens: 126,
        usesNpuDecoder: true, supportsIntraSongStreaming: true
    )

    public static func decode(from json: String) throws -> MusicCapabilities {
        try JSONDecoder().decode(MusicCapabilities.self, from: Data(json.utf8))
    }
}

/// Thermal pressure level (0..3) matching `ProcessInfo.ThermalState` / `voice-apple-coreml`.
public enum AppleThermalLevel: UInt8, Codable, Comparable, Sendable {
    case nominal = 0, fair = 1, serious = 2, critical = 3
    public static func < (lhs: AppleThermalLevel, rhs: AppleThermalLevel) -> Bool { lhs.rawValue < rhs.rawValue }
    public var allowsAutoPrebuffer: Bool { self != .critical }
    /// Frozen C-ABI `voice_notify_thermal_status` level (`0=None, 1=Light, 2=Moderate, 4=Critical`).
    public var cAbiLevel: UInt8 { self == .critical ? 4 : rawValue }
    public init(processInfoState: ProcessInfo.ThermalState) {
        switch processInfoState {
        case .nominal: self = .nominal
        case .fair: self = .fair
        case .serious: self = .serious
        case .critical: self = .critical
        @unknown default: self = .nominal
        }
    }
}

/// Stereo PCM16 LE health summary mirroring `BellbirdPcmHealth`.
public struct PcmHealthSnapshot: Equatable, Sendable {
    public let frameCount, clipCount, hardJumpCount: UInt64
    public let rmsDb: Double
    public let peakAbs: UInt32
    public let isSilent, isClipped, isHealthy: Bool
    public init(frameCount: UInt64, clipCount: UInt64, hardJumpCount: UInt64, rmsDb: Double, peakAbs: UInt32, isSilent: Bool, isClipped: Bool, isHealthy: Bool) {
        self.frameCount = frameCount; self.clipCount = clipCount; self.hardJumpCount = hardJumpCount
        self.rmsDb = rmsDb; self.peakAbs = peakAbs
        self.isSilent = isSilent; self.isClipped = isClipped; self.isHealthy = isHealthy
    }
}

/// Completion summary returned by `renderToWav`, mirroring `BellbirdMusicRenderResult`.
public struct MusicRenderOutcome: Equatable, Sendable {
    public let pcmBytesWritten: UInt64
    public let sampleRate, durationMs: UInt32
    public let health: PcmHealthSnapshot
    public init(pcmBytesWritten: UInt64, sampleRate: UInt32, durationMs: UInt32, health: PcmHealthSnapshot) {
        self.pcmBytesWritten = pcmBytesWritten; self.sampleRate = sampleRate
        self.durationMs = durationMs; self.health = health
    }
}

public enum RadioTransitionStyle: String, Codable, Sendable { case albumBreathingGap, harmonicSoftBlend }
public enum MusicPlaybackState: String, Codable, Equatable, Sendable { case idle, generating, playing, paused, error }
