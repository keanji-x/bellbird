import Foundation
#if canImport(BellbirdEngine)
import BellbirdEngine
#endif

public enum BellbirdEngineError: Error, Equatable, Sendable {
    case nativeBridgeUnavailable, notInitialized, cancelled, streamClosed, busy, reentrantCall
    case invalidArgument(String), invalidModel(String), unknownVoice(String), internalError(Int, String)
}

/// Thread-safe cancellation token bridging `VoiceCancelToken` when `BellbirdEngine` is linked.
public final class BellbirdCancelToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    #if canImport(BellbirdEngine)
    let rawPointer: OpaquePointer?
    #endif

    public init() {
        #if canImport(BellbirdEngine)
        self.rawPointer = voice_cancel_token_new()
        #endif
    }

    deinit {
        #if canImport(BellbirdEngine)
        if let ptr = rawPointer { voice_cancel_token_free(ptr) }
        #endif
    }

    public var isCancelled: Bool {
        lock.lock(); defer { lock.unlock() }; return cancelled
    }

    public func cancel() {
        lock.lock(); let forward = !cancelled; cancelled = true; lock.unlock()
        #if canImport(BellbirdEngine)
        if forward, let ptr = rawPointer { voice_cancel(ptr) }
        #else
        _ = forward
        #endif
    }
}

public struct MusicPcmChunk: Equatable, Sendable {
    public let data: Data
    public let isFinal: Bool
    public init(data: Data, isFinal: Bool) { self.data = data; self.isFinal = isFinal }
}

public protocol BellbirdMusicStreamProtocol: AnyObject, Sendable {
    func readPcm(maxBytes: Int) throws -> MusicPcmChunk
    func progress() throws -> MusicProgressSnapshot
    func lyricAlignmentJson() throws -> String?
    func close()
}

public extension BellbirdMusicStreamProtocol {
    func lyricAlignmentJson() throws -> String? { nil }
}

/// Abstract engine contract enabling headless `FakeEngine` tests and real C-ABI execution.
public protocol BellbirdEngineProtocol: AnyObject, Sendable {
    func initModel(path: String, cacheDir: String) throws
    func resetEngine() throws
    func modelModality() -> UInt8
    func musicCapabilitiesJson() throws -> String?
    func recommendedDurationMs() -> UInt32
    func resolveDurationMs(requestJson: String) -> UInt32
    func openMusicStream(requestJson: String, cancelToken: BellbirdCancelToken?) throws -> any BellbirdMusicStreamProtocol
    func renderToWav(
        requestJson: String, outWavPath: String, cancelToken: BellbirdCancelToken?,
        onProgress: (@Sendable (MusicProgressSnapshot) -> Void)?
    ) throws -> MusicRenderOutcome
    func crossfadePcm16(tailA: Data, headB: Data, maxFrames: UInt32) throws -> Data
    func fadeInPcm16(_ pcm: inout Data, startFrame: UInt32, totalFadeFrames: UInt32) throws
    func fadeOutPcm16(_ pcm: inout Data, fadeFrames: UInt32) throws
    func checkPcmHealth(_ pcm: Data) throws -> PcmHealthSnapshot
    func writeWavAtomic(path: String, pcm: Data, sampleRate: UInt32) throws
    func notifyThermalStatus(_ level: AppleThermalLevel)
    func currentGeneration() -> UInt64
}
