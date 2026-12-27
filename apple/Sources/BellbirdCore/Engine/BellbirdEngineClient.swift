import Dispatch
import Foundation
#if canImport(BellbirdEngine)
import BellbirdEngine
#endif

/// Process-wide serial coordinator linearizing lifecycle bumps with host archive commits (A7: no FFI/I/O inside `sync`).
internal enum BellbirdLifecycleCoordinator {
    private static let queueKey = DispatchSpecificKey<Bool>()
    static let commitQueue: DispatchQueue = { let q = DispatchQueue(label: "io.bellbird.apple.lifecycle.commit", qos: .userInitiated); q.setSpecific(key: queueKey, value: true); return q }()
    static var queueForTesting: DispatchQueue { commitQueue }
    static func sync<T>(_ body: () throws -> T) rethrows -> T { DispatchQueue.getSpecific(key: queueKey) == true ? try body() : try commitQueue.sync(execute: body) }
}

/// Process-wide single-lane serial ANE engine client wrapping the `BellbirdEngine` C-ABI.
/// Invariant (A7): `stateLock` guards only metadata/generation and never spans FFI, I/O, or ARC token drops.
public final class BellbirdEngineClient: BellbirdEngineProtocol, @unchecked Sendable {
    private static let frameBytes = 4, maxReadBytes = 4 * 1024 * 1024
    private static let aneQueueKey = DispatchSpecificKey<Bool>()
    private struct ActiveSlot { let id: UInt64; let cancelToken: BellbirdCancelToken; let generation: UInt64; let isStream: Bool }
    private final class Coordinator: @unchecked Sendable {
        let aneQueue = DispatchQueue(label: "io.bellbird.apple.ane.serial", qos: .userInitiated)
        let progressQueue = DispatchQueue(label: "io.bellbird.apple.ane.progress", qos: .utility)
        let stateLock = NSLock()
        var generation: UInt64 = 0, nextSlotId: UInt64 = 0
        var activeSlot: ActiveSlot?, mutatingLifecycle = false
        init() { aneQueue.setSpecific(key: BellbirdEngineClient.aneQueueKey, value: true) }
        func releaseSlot(id: UInt64) {
            var dropped: ActiveSlot?
            stateLock.lock()
            if activeSlot?.id == id { dropped = activeSlot; activeSlot = nil }
            stateLock.unlock()
            _ = dropped
        }
    }
    private static let sharedCoordinator = Coordinator()
    private let coord = BellbirdEngineClient.sharedCoordinator

    #if canImport(BellbirdEngine)
    private static let registerOnce: Void = { bellbird_register_apple_backends() }()
    #endif

    public init() {
        #if canImport(BellbirdEngine)
        _ = Self.registerOnce
        #endif
    }

    public func currentGeneration() -> UInt64 {
        coord.stateLock.lock(); defer { coord.stateLock.unlock() }; return coord.generation
    }

    private func withAneQueue<T>(_ body: () throws -> T) throws -> T {
        guard DispatchQueue.getSpecific(key: Self.aneQueueKey) != true else { throw BellbirdEngineError.reentrantCall }
        return try coord.aneQueue.sync(execute: body)
    }

    private func acquireSlot(cancelToken: BellbirdCancelToken, isStream: Bool) throws -> (id: UInt64, gen: UInt64) {
        coord.stateLock.lock(); defer { coord.stateLock.unlock() }
        guard !coord.mutatingLifecycle, coord.activeSlot == nil else { throw BellbirdEngineError.busy }
        coord.nextSlotId &+= 1
        coord.activeSlot = ActiveSlot(id: coord.nextSlotId, cancelToken: cancelToken, generation: coord.generation, isStream: isStream)
        return (coord.nextSlotId, coord.generation)
    }

    private func releaseSlot(id: UInt64) { coord.releaseSlot(id: id) }

    private func withLifecycleMutation(_ body: () throws -> Void) throws {
        guard DispatchQueue.getSpecific(key: Self.aneQueueKey) != true else { throw BellbirdEngineError.reentrantCall }
        let (prev, busyStream): (ActiveSlot?, Bool) = try BellbirdLifecycleCoordinator.sync {
            coord.stateLock.lock(); defer { coord.stateLock.unlock() }
            if coord.mutatingLifecycle { throw BellbirdEngineError.busy }
            coord.generation &+= 1; let prev = coord.activeSlot
            if prev?.isStream == true { return (prev, true) }
            coord.mutatingLifecycle = true; return (prev, false)
        }
        prev?.cancelToken.cancel(); if busyStream { throw BellbirdEngineError.busy }
        defer { coord.stateLock.lock(); coord.mutatingLifecycle = false; coord.stateLock.unlock() }
        try withAneQueue(body)
    }

    public func initModel(path: String, cacheDir: String) throws {
        try withLifecycleMutation {
            #if canImport(BellbirdEngine)
            let st = path.withCString { p in cacheDir.withCString { c in voice_init_from_path(p, c) } }
            try Self.checkStatus(st, "voice_init_from_path")
            #else
            _ = (path, cacheDir); throw BellbirdEngineError.nativeBridgeUnavailable
            #endif
        }
    }

    public func resetEngine() throws {
        try withLifecycleMutation {
            #if canImport(BellbirdEngine)
            try Self.checkStatus(bellbird_reset_engine(), "bellbird_reset_engine")
            #else
            throw BellbirdEngineError.nativeBridgeUnavailable
            #endif
        }
    }

    public func modelModality() -> UInt8 {
        #if canImport(BellbirdEngine)
        bellbird_model_modality()
        #else
        0
        #endif
    }

    public func musicCapabilitiesJson() throws -> String? {
        #if canImport(BellbirdEngine)
        guard let ptr = bellbird_music_capabilities_json() else { return nil }
        defer { voice_free_string(ptr) }
        return String(cString: ptr)
        #else
        throw BellbirdEngineError.nativeBridgeUnavailable
        #endif
    }

    public func recommendedDurationMs() -> UInt32 {
        #if canImport(BellbirdEngine)
        bellbird_music_recommended_duration_ms()
        #else
        0
        #endif
    }

    public func resolveDurationMs(requestJson: String) -> UInt32 {
        #if canImport(BellbirdEngine)
        requestJson.withCString { bellbird_music_resolve_duration_ms($0) }
        #else
        _ = requestJson; return 0
        #endif
    }

    public func openMusicStream(requestJson: String, cancelToken: BellbirdCancelToken?) throws -> any BellbirdMusicStreamProtocol {
        let token = cancelToken ?? BellbirdCancelToken()
        let slot = try acquireSlot(cancelToken: token, isStream: true)
        var handedOff = false
        defer { if !handedOff { releaseSlot(id: slot.id) } }
        return try withAneQueue {
            guard currentGeneration() == slot.gen else { throw BellbirdEngineError.cancelled }
            #if canImport(BellbirdEngine)
            var outHandle: OpaquePointer?
            let st = requestJson.withCString { bellbird_music_open_stream($0, token.rawPointer, &outHandle) }
            try Self.checkStatus(st, "bellbird_music_open_stream")
            guard let handle = outHandle else { throw BellbirdEngineError.internalError(-1, "null stream handle") }
            guard currentGeneration() == slot.gen else { bellbird_music_stream_free(handle); throw BellbirdEngineError.cancelled }
            handedOff = true
            return NativeMusicStream(
                handle: handle, streamId: slot.id, generation: slot.gen,
                isCurrent: { [coord] in coord.stateLock.lock(); defer { coord.stateLock.unlock() }; return coord.generation == slot.gen },
                onRelease: { [coord] id in coord.releaseSlot(id: id) }
            )
            #else
            _ = (requestJson, token); throw BellbirdEngineError.nativeBridgeUnavailable
            #endif
        }
    }

    public func renderToWav(
        requestJson: String, outWavPath: String, cancelToken: BellbirdCancelToken?,
        onProgress: (@Sendable (MusicProgressSnapshot) -> Void)?
    ) throws -> MusicRenderOutcome {
        let token = cancelToken ?? BellbirdCancelToken()
        let slot = try acquireSlot(cancelToken: token, isStream: false)
        defer { releaseSlot(id: slot.id) }
        return try withAneQueue {
            guard currentGeneration() == slot.gen else { throw BellbirdEngineError.cancelled }
            #if canImport(BellbirdEngine)
            let isCurrent: @Sendable () -> Bool = { [coord] in coord.stateLock.lock(); defer { coord.stateLock.unlock() }; return coord.generation == slot.gen }
            let box = onProgress.map { ProgressBox(queue: coord.progressQueue, isCurrent: isCurrent, handler: $0) }
            let cb: BellbirdMusicProgressFn? = box == nil ? nil : { ptr, data in
                guard let ptr, let data else { return }
                let b = Unmanaged<ProgressBox>.fromOpaque(data).takeUnretainedValue()
                let snap = BellbirdEngineClient.mapProgress(ptr.pointee)
                b.queue.async { if b.isCurrent() { b.handler(snap) } }
            }
            var raw = BellbirdMusicRenderResult()
            let st: VoiceStatus
            if let box {
                st = withExtendedLifetime(box) {
                    let ud = Unmanaged.passUnretained(box).toOpaque()
                    return requestJson.withCString { req in outWavPath.withCString { path in bellbird_music_render_to_wav(req, path, token.rawPointer, cb, ud, &raw) } }
                }
            } else {
                st = requestJson.withCString { req in outWavPath.withCString { path in bellbird_music_render_to_wav(req, path, token.rawPointer, nil, nil, &raw) } }
            }
            try Self.checkStatus(st, "bellbird_music_render_to_wav")
            guard isCurrent() else { throw BellbirdEngineError.cancelled }
            return MusicRenderOutcome(pcmBytesWritten: raw.pcm_bytes_written, sampleRate: raw.sample_rate, durationMs: raw.duration_ms, health: Self.mapHealth(raw.health))
            #else
            _ = (requestJson, outWavPath, token, onProgress); throw BellbirdEngineError.nativeBridgeUnavailable
            #endif
        }
    }

    public func crossfadePcm16(tailA: Data, headB: Data, maxFrames: UInt32) throws -> Data {
        #if canImport(BellbirdEngine)
        guard tailA.count % Self.frameBytes == 0, headB.count % Self.frameBytes == 0 else {
            throw BellbirdEngineError.invalidArgument("PCM buffer length must be a multiple of 4")
        }
        let cap = min(tailA.count / Self.frameBytes, headB.count / Self.frameBytes, Int(maxFrames)) * Self.frameBytes
        if cap == 0 { return Data() }
        var out = Data(count: cap), written = 0
        let st = tailA.withUnsafeBytes { a in headB.withUnsafeBytes { b in out.withUnsafeMutableBytes { o in
            bellbird_music_dsp_crossfade_pcm16(a.baseAddress?.assumingMemoryBound(to: UInt8.self), a.count, b.baseAddress?.assumingMemoryBound(to: UInt8.self), b.count, maxFrames, o.baseAddress?.assumingMemoryBound(to: UInt8.self), o.count, &written)
        } } }
        try Self.checkStatus(st, "bellbird_music_dsp_crossfade_pcm16")
        if written < out.count { out.removeSubrange(written..<out.count) }
        return out
        #else
        _ = (tailA, headB, maxFrames); throw BellbirdEngineError.nativeBridgeUnavailable
        #endif
    }

    public func fadeInPcm16(_ pcm: inout Data, startFrame: UInt32, totalFadeFrames: UInt32) throws {
        #if canImport(BellbirdEngine)
        try Self.checkStatus(pcm.withUnsafeMutableBytes { bellbird_music_dsp_fade_in_pcm16($0.baseAddress?.assumingMemoryBound(to: UInt8.self), $0.count, startFrame, totalFadeFrames) }, "bellbird_music_dsp_fade_in_pcm16")
        #else
        _ = (pcm, startFrame, totalFadeFrames); throw BellbirdEngineError.nativeBridgeUnavailable
        #endif
    }

    public func fadeOutPcm16(_ pcm: inout Data, fadeFrames: UInt32) throws {
        #if canImport(BellbirdEngine)
        try Self.checkStatus(pcm.withUnsafeMutableBytes { bellbird_music_dsp_fade_out_pcm16($0.baseAddress?.assumingMemoryBound(to: UInt8.self), $0.count, fadeFrames) }, "bellbird_music_dsp_fade_out_pcm16")
        #else
        _ = (pcm, fadeFrames); throw BellbirdEngineError.nativeBridgeUnavailable
        #endif
    }

    public func checkPcmHealth(_ pcm: Data) throws -> PcmHealthSnapshot {
        #if canImport(BellbirdEngine)
        var raw = BellbirdPcmHealth()
        let st = pcm.withUnsafeBytes { bellbird_music_dsp_check_pcm_health($0.baseAddress?.assumingMemoryBound(to: UInt8.self), $0.count, &raw) }
        try Self.checkStatus(st, "bellbird_music_dsp_check_pcm_health")
        return Self.mapHealth(raw)
        #else
        _ = pcm; throw BellbirdEngineError.nativeBridgeUnavailable
        #endif
    }

    public func writeWavAtomic(path: String, pcm: Data, sampleRate: UInt32) throws {
        #if canImport(BellbirdEngine)
        let st = path.withCString { p in pcm.withUnsafeBytes { bellbird_music_write_wav_atomic(p, $0.baseAddress?.assumingMemoryBound(to: UInt8.self), $0.count, sampleRate) } }
        try Self.checkStatus(st, "bellbird_music_write_wav_atomic")
        #else
        _ = (path, pcm, sampleRate); throw BellbirdEngineError.nativeBridgeUnavailable
        #endif
    }

    public func notifyThermalStatus(_ level: AppleThermalLevel) {
        #if canImport(BellbirdEngine)
        voice_notify_thermal_status(level.cAbiLevel)
        #else
        _ = level
        #endif
    }

    #if canImport(BellbirdEngine)
    private final class ProgressBox: @unchecked Sendable {
        let queue: DispatchQueue
        let isCurrent: @Sendable () -> Bool
        let handler: @Sendable (MusicProgressSnapshot) -> Void
        init(queue: DispatchQueue, isCurrent: @escaping @Sendable () -> Bool, handler: @escaping @Sendable (MusicProgressSnapshot) -> Void) {
            self.queue = queue; self.isCurrent = isCurrent; self.handler = handler
        }
    }

    /// Reference-counted stream wrapper: never holds a lock across FFI calls and frees before releasing slot.
    private final class NativeMusicStream: BellbirdMusicStreamProtocol, @unchecked Sendable {
        private let lock = NSLock()
        private let streamId, generation: UInt64
        private let isCurrent: @Sendable () -> Bool
        private let onRelease: @Sendable (UInt64) -> Void
        private var handle: OpaquePointer?
        private var activeCalls = 0
        private var closed = false, released = false

        init(handle: OpaquePointer, streamId: UInt64, generation: UInt64, isCurrent: @escaping @Sendable () -> Bool, onRelease: @escaping @Sendable (UInt64) -> Void) {
            self.handle = handle; self.streamId = streamId; self.generation = generation
            self.isCurrent = isCurrent; self.onRelease = onRelease
        }

        deinit {
            let h = handle; let shouldRelease = !released
            if let h { bellbird_music_stream_free(h) }
            if shouldRelease { onRelease(streamId) }
        }

        private func freeAndRelease(_ h: OpaquePointer?, _ notify: Bool) {
            if let h { bellbird_music_stream_free(h) }
            if notify { onRelease(streamId) }
        }

        private func withHandle<T>(_ body: (OpaquePointer) throws -> T) throws -> T {
            lock.lock()
            guard !closed, let ptr = handle else { lock.unlock(); throw BellbirdEngineError.streamClosed }
            activeCalls += 1; lock.unlock()
            defer {
                var toFree: OpaquePointer?; var notify = false
                lock.lock(); activeCalls -= 1
                if closed && activeCalls == 0 { toFree = handle; handle = nil; if !released { released = true; notify = true } }
                lock.unlock()
                freeAndRelease(toFree, notify)
            }
            return try body(ptr)
        }

        func readPcm(maxBytes: Int) throws -> MusicPcmChunk {
            guard isCurrent() else { throw BellbirdEngineError.cancelled }
            guard maxBytes >= BellbirdEngineClient.frameBytes else { throw BellbirdEngineError.invalidArgument("maxBytes must be >= 4") }
            let cap = min(maxBytes, BellbirdEngineClient.maxReadBytes) & ~(BellbirdEngineClient.frameBytes - 1)
            return try withHandle { ptr in
                var buf = Data(count: cap), meta = VoiceChunkMeta(bytes_written: 0, is_final: 0)
                let st = buf.withUnsafeMutableBytes { bellbird_music_read_pcm_into(ptr, $0.baseAddress?.assumingMemoryBound(to: UInt8.self), $0.count, &meta) }
                try BellbirdEngineClient.checkStatus(st, "bellbird_music_read_pcm_into")
                let n = min(Int(meta.bytes_written), cap)
                if n < buf.count { buf.removeSubrange(n..<buf.count) }
                guard isCurrent() else { throw BellbirdEngineError.cancelled }
                return MusicPcmChunk(data: buf, isFinal: meta.is_final != 0)
            }
        }

        func progress() throws -> MusicProgressSnapshot {
            try withHandle { ptr in
                var raw = BellbirdMusicProgress()
                try BellbirdEngineClient.checkStatus(bellbird_music_get_progress(ptr, &raw), "bellbird_music_get_progress")
                return BellbirdEngineClient.mapProgress(raw)
            }
        }

        func close() {
            var toFree: OpaquePointer?; var notify = false
            lock.lock(); closed = true
            if activeCalls == 0 { toFree = handle; handle = nil; if !released { released = true; notify = true } }
            lock.unlock()
            freeAndRelease(toFree, notify)
        }
    }

    fileprivate static func mapProgress(_ r: BellbirdMusicProgress) -> MusicProgressSnapshot {
        MusicProgressSnapshot(stage: MusicPlaybackStage(rawValue: r.stage) ?? .encodingText, flags: r.flags, current: r.current, total: r.total, emittedSamples: r.emitted_samples)
    }

    fileprivate static func mapHealth(_ r: BellbirdPcmHealth) -> PcmHealthSnapshot {
        PcmHealthSnapshot(frameCount: r.frame_count, clipCount: r.clip_count, hardJumpCount: r.hard_jump_count, rmsDb: r.rms_db, peakAbs: r.peak_abs, isSilent: r.is_silent != 0, isClipped: r.is_clipped != 0, isHealthy: r.is_healthy != 0)
    }

    fileprivate static func checkStatus(_ status: VoiceStatus, _ ctx: String) throws {
        switch status {
        case VOICE_OK: return
        case VOICE_ERR_NOT_INIT: throw BellbirdEngineError.notInitialized
        case VOICE_ERR_INVALID_ARG: throw BellbirdEngineError.invalidArgument(ctx)
        case VOICE_ERR_INVALID_MODEL: throw BellbirdEngineError.invalidModel(ctx)
        case VOICE_ERR_UNKNOWN_VOICE: throw BellbirdEngineError.unknownVoice(ctx)
        case VOICE_ERR_CANCELLED: throw BellbirdEngineError.cancelled
        default: throw BellbirdEngineError.internalError(Int(status.rawValue), ctx)
        }
    }
    #endif
}
