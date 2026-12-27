import BellbirdCore
import Foundation

/// Pure-Swift synthesized ambient engine for demo playback without a `.bbpack` model.
public final class DemoBellbirdEngine: BellbirdEngineProtocol, @unchecked Sendable {
    public static let sampleRate: UInt32 = 48_000
    public let durationSecs: Double
    private let lock = NSLock()
    private let onInitModel: (@Sendable (String, String) -> Void)?
    private var generation: UInt64 = 1
    public init(durationSecs: Double = 12.0, onInitModel: (@Sendable (String, String) -> Void)? = nil) {
        self.durationSecs = max(1.0, min(60.0, durationSecs))
        self.onInitModel = onInitModel
    }
    public func initModel(path: String, cacheDir: String) throws { onInitModel?(path, cacheDir) }
    public func resetEngine() throws { lock.withLock { generation &+= 1 } }
    public func modelModality() -> UInt8 { 1 }
    public func musicCapabilitiesJson() throws -> String? { nil }
    public func recommendedDurationMs() -> UInt32 { UInt32((durationSecs * 1_000.0).rounded()) }
    public func resolveDurationMs(requestJson: String) -> UInt32 { recommendedDurationMs() }
    public func notifyThermalStatus(_ level: AppleThermalLevel) { _ = level }
    public func currentGeneration() -> UInt64 { lock.withLock { generation } }
    public func crossfadePcm16(tailA: Data, headB: Data, maxFrames: UInt32) throws -> Data { throw BellbirdEngineError.nativeBridgeUnavailable }
    public func fadeInPcm16(_ pcm: inout Data, startFrame: UInt32, totalFadeFrames: UInt32) throws { throw BellbirdEngineError.nativeBridgeUnavailable }
    public func fadeOutPcm16(_ pcm: inout Data, fadeFrames: UInt32) throws { throw BellbirdEngineError.nativeBridgeUnavailable }

    public func openMusicStream(requestJson: String, cancelToken: BellbirdCancelToken?) throws -> any BellbirdMusicStreamProtocol {
        if cancelToken?.isCancelled == true { throw BellbirdEngineError.cancelled }
        return DemoStream(pcm: Self.synth(durationSecs, seed: Self.parseSeed(requestJson)), cancelToken: cancelToken)
    }

    public func renderToWav(requestJson: String, outWavPath: String, cancelToken: BellbirdCancelToken?, onProgress: (@Sendable (MusicProgressSnapshot) -> Void)?) throws -> MusicRenderOutcome {
        if cancelToken?.isCancelled == true { throw BellbirdEngineError.cancelled }
        onProgress?(MusicProgressSnapshot(stage: .encodingText, current: 1, total: 3))
        let pcm = Self.synth(durationSecs, seed: Self.parseSeed(requestJson))
        onProgress?(MusicProgressSnapshot(stage: .renderingFlow, current: 2, total: 3))
        try writeWavAtomic(path: outWavPath, pcm: pcm, sampleRate: Self.sampleRate)
        let durMs = UInt32((Double(pcm.count / 4) * 1_000.0 / Double(Self.sampleRate)).rounded())
        onProgress?(MusicProgressSnapshot(stage: .done, current: 3, total: 3, emittedSamples: UInt64(pcm.count / 4)))
        return MusicRenderOutcome(pcmBytesWritten: UInt64(pcm.count), sampleRate: Self.sampleRate, durationMs: durMs, health: try checkPcmHealth(pcm))
    }

    public func checkPcmHealth(_ pcm: Data) throws -> PcmHealthSnapshot {
        let frames = pcm.count / 4
        var peak: UInt32 = 0, sumSq = 0.0
        pcm.withUnsafeBytes { raw in
            for i in 0..<(frames * 2) {
                let s = Int16(bitPattern: UInt16(raw[i * 2]) | (UInt16(raw[i * 2 + 1]) << 8))
                peak = max(peak, UInt32(abs(Int(s))))
                let n = Double(s) / 32_768.0
                sumSq += n * n
            }
        }
        let rms = frames > 0 ? sqrt(sumSq / Double(frames * 2)) : 0
        return PcmHealthSnapshot(frameCount: UInt64(frames), clipCount: 0, hardJumpCount: 0, rmsDb: rms > 1e-6 ? 20 * log10(rms) : -120, peakAbs: peak, isSilent: peak == 0, isClipped: false, isHealthy: peak > 0)
    }

    public func writeWavAtomic(path: String, pcm: Data, sampleRate: UInt32) throws {
        func le(_ v: UInt32, _ n: Int) -> [UInt8] { (0..<n).map { UInt8((v >> ($0 * 8)) & 0xFF) } }
        var wav = Data("RIFF".utf8) + Data(le(UInt32(36 + pcm.count), 4)) + Data("WAVEfmt ".utf8)
        wav.append(contentsOf: le(16, 4) + le(1, 2) + le(2, 2) + le(sampleRate, 4) + le(sampleRate * 4, 4) + le(4, 2) + le(16, 2))
        wav.append(contentsOf: Array("data".utf8) + le(UInt32(pcm.count), 4))
        wav.append(pcm)
        try wav.write(to: URL(fileURLWithPath: path), options: .atomic)
    }

    private static func parseSeed(_ json: String) -> UInt64 {
        guard let d = json.data(using: .utf8), let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let n = obj["seed"] as? NSNumber else { return 42 }
        return n.uint64Value
    }

    private static func synth(_ durationSecs: Double, seed: UInt64) -> Data {
        let frames = Int(durationSecs * Double(sampleRate)), sr = Double(sampleRate), fade = min(frames / 4, Int(0.3 * sr))
        let chords = [[220.0, 261.63, 329.63, 392.0], [174.61, 220.0, 261.63, 329.63], [196.0, 246.94, 293.66, 392.0], [261.63, 329.63, 392.0, 493.88]]
        let c = chords[Int(seed % UInt64(chords.count))]
        var out = [UInt8]()
        out.reserveCapacity(frames * 4)
        for i in 0..<frames {
            let t = Double(i) / sr, env = 0.14 * (Double(min(i, frames - 1 - i, fade)) / Double(max(1, fade))) * (0.85 + 0.15 * sin(2 * .pi * 0.25 * t))
            let l = UInt16(bitPattern: Int16(max(-32_767, min(32_767, Int(((sin(2 * .pi * c[0] * t) + 0.65 * sin(2 * .pi * c[1] * t) + 0.45 * sin(2 * .pi * c[2] * t)) * env * 32_767).rounded())))))
            let r = UInt16(bitPattern: Int16(max(-32_767, min(32_767, Int(((sin(2 * .pi * c[0] * t) + 0.55 * sin(2 * .pi * c[2] * t) + 0.50 * sin(2 * .pi * c[3] * t)) * env * 32_767).rounded())))))
            out.append(contentsOf: [UInt8(l & 0xFF), UInt8(l >> 8), UInt8(r & 0xFF), UInt8(r >> 8)])
        }
        return Data(out)
    }

    private final class DemoStream: BellbirdMusicStreamProtocol, @unchecked Sendable {
        private let lock = NSLock(), pcm: Data, cancelToken: BellbirdCancelToken?
        private var offset = 0, closed = false
        init(pcm: Data, cancelToken: BellbirdCancelToken?) { (self.pcm, self.cancelToken) = (pcm, cancelToken) }
        func readPcm(maxBytes: Int) throws -> MusicPcmChunk {
            try lock.withLock {
                if cancelToken?.isCancelled == true { throw BellbirdEngineError.cancelled }
                if closed { throw BellbirdEngineError.streamClosed }
                let end = min(pcm.count, offset + max(4, maxBytes & ~3))
                let slice = offset < end ? Data(pcm[offset..<end]) : Data()
                offset = end
                return MusicPcmChunk(data: slice, isFinal: offset >= pcm.count)
            }
        }
        func progress() throws -> MusicProgressSnapshot {
            lock.withLock {
                let r = pcm.isEmpty ? 1.0 : Double(offset) / Double(pcm.count)
                let stage: MusicPlaybackStage = r < 0.2 ? .encodingText : (r < 0.5 ? .composingLm : (r < 0.85 ? .renderingFlow : (r < 1 ? .decodingAudio : .done)))
                return MusicProgressSnapshot(stage: stage, current: UInt32(offset / 4), total: UInt32(pcm.count / 4), emittedSamples: UInt64(offset / 4))
            }
        }
        func close() { lock.withLock { closed = true } }
    }
}
