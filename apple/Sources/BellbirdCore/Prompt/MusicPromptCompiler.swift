import Foundation

/// Immutable compiled track generation plan ready for Rust `MusicRequestParams`.
public struct MusicTrackPlan: Equatable, Sendable {
    public let planId, stationId, compiledCaption, compiledLyrics, keyscale, timesignature: String
    public let stationRevision, bpm: Int
    public let durationSecs: Double
    public let maxDurationSecs: Double?
    public let seed: UInt64
    public let renderMode: MusicRenderMode
    public let lyricId: String?
    public let isVocal: Bool

    /// Deterministic sorted-key JSON matching Rust `parse_music_request_json` (<= 64 KiB).
    public func toRequestJson(warmupOnly: Bool = false) throws -> String {
        var payload: [String: Any] = [
            "caption": compiledCaption, "lyrics": compiledLyrics, "duration_secs": durationSecs,
            "quality_profile": renderMode.rawValue, "bpm": bpm, "keyscale": keyscale,
            "timesignature": timesignature, "language": "auto", "seed": seed, "continue_rolling": false,
        ]
        if !warmupOnly, let maxDurationSecs { payload["max_duration_secs"] = maxDurationSecs }
        if warmupOnly { payload["warmup_only"] = true }
        let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        guard data.count <= MusicPromptCompiler.maxRequestJsonBytes else {
            throw BellbirdEngineError.invalidArgument("request JSON exceeds \(MusicPromptCompiler.maxRequestJsonBytes) bytes")
        }
        return String(decoding: data, as: UTF8.self)
    }
}

/// Pure compiler translating station acoustics + optional lyrics + locale into `MusicTrackPlan`.
public enum MusicPromptCompiler {
    public static let maxRequestJsonBytes = 65_536
    public static let framesPerSecond = 25.0
    public static let defaultWindowFrames = 256
    public static let defaultWindowStrideFrames = 240
    public static let defaultInstrumentalDurationSecs = 28.16
    public static let defaultFullInstrumentalDurationSecs = 58.24
    public static let defaultMinVocalWindowSecs = 29.44
    public static let defaultMaxVocalDurationSecs = 106.24
    public static let defaultVocalEosHeadroomSecs = 28.8

    public static func containsCJK(_ text: String) -> Bool {
        text.unicodeScalars.contains { s in
            switch s.value {
            case 0x3040...0x30FF, 0x3400...0x4DBF, 0x4E00...0x9FFF,
                 0xAC00...0xD7AF, 0xF900...0xFAFF, 0xFF66...0xFF9D, 0x20000...0x2A6DF: true
            default: false
            }
        }
    }

    public static func isChineseLocale(_ localeIdentifier: String) -> Bool {
        localeIdentifier.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().hasPrefix("zh")
    }

    /// Drops built-in CJK drafts in non-Chinese locales (e.g. `en-US`) while preserving user drafts.
    public static func filterRadioPoolDrafts(_ drafts: [LyricDraft], localeIdentifier: String = "en-US") -> [LyricDraft] {
        let allowBuiltInCJK = isChineseLocale(localeIdentifier)
        return drafts.filter { d in
            guard d.inRadioPool else { return false }
            return allowBuiltInCJK || !d.isBuiltIn || (!containsCJK(d.title) && !containsCJK(d.text))
        }
    }

    public static func stripInstrumentalPolarity(_ rawCaption: String) -> String {
        let seps = CharacterSet(charactersIn: ",;\u{FF0C}\u{FF1B}")
        let standaloneRe = #"^(?:(?:purely|strictly|entirely|fully|100%|all)\s+)?instrumental(?:\s+(?:only|track|version))?\.?$|^(?:no|without)\s+vocals?\.?$|^vocal[\s-]?free\.?$|^no\s+singing\.?$"#
        return rawCaption.components(separatedBy: seps).compactMap { part in
            let cleaned = part.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cleaned.isEmpty, cleaned.lowercased().range(of: standaloneRe, options: .regularExpression) == nil else { return nil }
            return cleaned
        }.joined(separator: ", ")
    }

    public static func compileCaption(baseCaption: String, isVocal: Bool) -> String {
        let trimmed = baseCaption.trimmingCharacters(in: .whitespacesAndNewlines)
        if !isVocal {
            if trimmed.isEmpty { return "instrumental" }
            let trailingRe = #"(?:^|[,;(]\s*)(?:(?:(?:purely|strictly|entirely|fully|100%|all)\s+)?instrumental(?:\s+(?:only|track|version))?|(?:no|without)\s+vocals?|vocal[\s-]?free|no\s+singing)[.)\s]*$"#
            if trimmed.lowercased().range(of: trailingRe, options: .regularExpression) != nil { return trimmed }
            let base = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: ",; \t\n"))
            return base.isEmpty ? "instrumental" : "\(base), instrumental"
        }
        let cleaned = stripInstrumentalPolarity(trimmed)
        if cleaned.isEmpty { return "expressive lead vocal, clear singing" }
        let cueRe = #"\b(?:vocals?|singing|singer|sung|voice|choir|rap|rapping|rapper|vocalist)\b"#
        return cleaned.lowercased().range(of: cueRe, options: .regularExpression) != nil ? cleaned : "\(cleaned), expressive lead vocal, clear singing"
    }

    public static func compile(
        station: FmStation, seed: UInt64, renderMode: MusicRenderMode = .fast,
        lyrics: String? = nil, lyricId: String? = nil, isBuiltInLyric: Bool = false,
        explicitlySelectedLyric: Bool = false, localeIdentifier: String = "en-US",
        capabilities: MusicCapabilities? = nil, durationSecsOverride: Double? = nil, bpmOverride: Int? = nil
    ) throws -> MusicTrackPlan {
        let bpm = bpmOverride ?? station.bpm
        guard (40...240).contains(bpm) else {
            throw BellbirdEngineError.invalidArgument("bpm \(bpm) must be within 40...240")
        }
        var norm = (lyrics ?? "").replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        if isBuiltInLyric && !explicitlySelectedLyric && !isChineseLocale(localeIdentifier) && containsCJK(norm) {
            norm = ""
        }
        let isVocal = hasSingableText(norm)
        let compiledLyrics = isVocal ? norm : ""
        let maxSecs = (capabilities?.maxDurationMs ?? 0) > 0 ? min(120.0, max(2.0, Double(capabilities!.maxDurationMs) / 1000.0)) : 120.0
        let winF = (capabilities?.windowFrames ?? 0) > 0 ? capabilities!.windowFrames : defaultWindowFrames
        let strF = (capabilities?.windowStrideFrames ?? 0) > 0 ? capabilities!.windowStrideFrames : defaultWindowStrideFrames
        let durationSecs: Double
        if let override = durationSecsOverride, override.isFinite {
            durationSecs = min(maxSecs, max(2.0, override))
        } else if isVocal {
            let lines = compiledLyrics.split(separator: "\n", omittingEmptySubsequences: true).filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("[") }.count
            durationSecs = roundHundredths(snap(max(defaultMinVocalWindowSecs, 12.0 + Double(lines) * 3.5), winF, strF, maxSecs))
        } else if let capabilities, Double(capabilities.maxDurationMs) >= defaultFullInstrumentalDurationSecs * 1000.0 {
            durationSecs = roundHundredths(snap(defaultFullInstrumentalDurationSecs, winF, strF, maxSecs))
        } else {
            durationSecs = min(defaultInstrumentalDurationSecs, maxSecs)
        }
        var maxDurationSecs: Double?
        if isVocal {
            let ceilSec = max(durationSecs, min(defaultMaxVocalDurationSecs, maxSecs))
            let snapped = snap(min(ceilSec, durationSecs + defaultVocalEosHeadroomSecs), winF, strF, ceilSec)
            if snapped > durationSecs + 0.01 { maxDurationSecs = roundHundredths(snapped) }
        }
        let cleanLyricId = (isVocal ? lyricId?.trimmingCharacters(in: .whitespacesAndNewlines) : nil).flatMap { $0.isEmpty ? nil : $0 }
        let plan = MusicTrackPlan(
            planId: "\(station.id):r\(station.stationRevision):\(cleanLyricId ?? "inst"):s\(seed)",
            stationId: station.id,
            compiledCaption: compileCaption(baseCaption: station.caption, isVocal: isVocal),
            compiledLyrics: compiledLyrics,
            keyscale: station.keyscale.isEmpty ? "C minor" : station.keyscale,
            timesignature: station.timesignature.isEmpty ? "4" : station.timesignature,
            stationRevision: station.stationRevision, bpm: bpm,
            durationSecs: durationSecs, maxDurationSecs: maxDurationSecs,
            seed: seed, renderMode: renderMode, lyricId: cleanLyricId, isVocal: isVocal
        )
        _ = try plan.toRequestJson()
        return plan
    }

    private static func hasSingableText(_ text: String) -> Bool {
        let tagRe = #"^\[(intro|verse|pre[-_]?chorus|chorus|bridge|outro|instrumental)\]$"#
        return text.split(separator: "\n").contains { line in
            let t = line.trimmingCharacters(in: .whitespaces)
            guard !t.isEmpty, t.range(of: tagRe, options: [.regularExpression, .caseInsensitive]) == nil else { return false }
            return t.unicodeScalars.contains { CharacterSet.alphanumerics.contains($0) }
        }
    }

    private static func snap(_ target: Double, _ winF: Int, _ strF: Int, _ maxSecs: Double) -> Double {
        let tf = target * framesPerSecond
        let k = tf <= Double(winF) + 1e-6 ? 1 : 1 + Int(ceil((tf - Double(winF) - 1e-6) / Double(strF)))
        let cand = Double(winF + (k - 1) * strF) / framesPerSecond
        if cand <= maxSecs + 1e-6 { return cand }
        let prev = k > 1 ? Double(winF + (k - 2) * strF) / framesPerSecond : 0.0
        return (prev > 0 && prev <= maxSecs + 1e-6) ? prev : maxSecs
    }

    private static func roundHundredths(_ v: Double) -> Double { (v * 100.0).rounded() / 100.0 }
}
