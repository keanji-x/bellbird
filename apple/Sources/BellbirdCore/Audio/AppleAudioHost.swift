import Dispatch
import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

/// Validation and I/O errors thrown by `AppleAudioHost`.
public enum AudioHostError: Error, Equatable, Sendable {
    case invalidWavPath(String), symlinkNotAllowed(String)
    case fileTooLarge(bytes: Int, limit: Int), invalidWavFormat(String), ioFailure(String)
}

/// Ordered events emitted by `AppleAudioHost` on its serial event queue.
public enum AudioHostEvent: Equatable, Sendable {
    case stateChanged(MusicPlaybackState, segmentId: String?), progress(segmentId: String, MusicProgressSnapshot)
    case position(segmentId: String, elapsedMs: Int, durationMs: Int), streamArchived(segmentId: String, path: String, durationMs: Int)
    case stagedTrackActivated(segmentId: String, url: URL, transitionStyle: RadioTransitionStyle), trackCompleted(segmentId: String)
    case renderedToWav(outUrl: URL, outcome: MusicRenderOutcome), failed(segmentId: String?, message: String)
}

/// Monotonically sequenced envelope wrapping every `AudioHostEvent`.
public struct AudioHostEventEnvelope: Equatable, Sendable {
    public let seq: UInt64; public let event: AudioHostEvent
    public init(seq: UInt64, event: AudioHostEvent) { self.seq = seq; self.event = event }
}

/// Dumb 5-primitive audio speaker (no station presets, lyrics, or scheduler rules).
/// Invariant (A7): `stateLock` guards only metadata swaps; zero locks span FFI, disk I/O, port calls, or heavy ARC drops.
public final class AppleAudioHost: @unchecked Sendable {
    public static let sampleRate: UInt32 = 48_000, channels: UInt16 = 2, bitsPerSample: UInt16 = 16
    public static let frameBytes = 4, streamChunkBytes = 38_400, streamTailHoldBytes = 76_800
    public static let maxWavFileBytes = 24 * 1024 * 1024, maxStreamArchiveBytes = 48 * 1024 * 1024
    public static let minArchivePlayedFrames = 480_000
    public static let harmonicCrossfadeFrames = 72_000, albumTailFadeFrames = 57_600
    public static let albumGapFrames = 28_800, albumHeadFadeFrames = 7_200, harmonicHeadFadeFrames = 1_920
    public static let tailRetentionBytes = harmonicCrossfadeFrames * frameBytes
    private static let outputQueueKey = DispatchSpecificKey<Bool>()

    private struct StagedTrack: Sendable {
        let version: UInt64; let segmentId: String; let url: URL; let pcm: Data
        let transitionStyle: RadioTransitionStyle; let title: String; let subtitle: String?
    }
    private struct PrecommittedTrack: Sendable {
        let track: StagedTrack; let gen: UInt64; let epoch: UInt64; let totalFrames: Int; let tailPcm: Data?; let hasTail: Bool
        var inFlightChunks: Int; var earlyBodyConsumedFrames = 0; var earlyBodyDone = false; var earlyPlayedFrames = 0
    }
    private struct TransitionPlan: Sendable { let leadOutA: Data; let silenceGapFrames: Int; let trackBPcm: Data }
    private struct TrackMetadata: Sendable { var segmentId: String?; var title = ""; var subtitle: String?; var durationMs = 0; var elapsedMs = 0 }
    private struct StreamArchiveState: Sendable {
        let segmentId: String; let saveWavPath: String; let hostGeneration: UInt64; let cancelToken: BellbirdCancelToken
        var engineGeneration: UInt64? = nil; var pcm = Data(); var eofReached = false; var finalizing = false; var finalized = false
        var totalFrames = 0; var playedFrames = 0
    }
    private struct ArchiveCandidate: Sendable {
        let segmentId: String; let saveWavPath: String; let pcm: Data; let hostGeneration: UInt64; let engineGeneration: UInt64
        let cancelToken: BellbirdCancelToken; let durationMs: Int
    }
    private struct InvalidatedResources: Sendable {
        let token: BellbirdCancelToken?; let pcm: Data?; let tail: Data?; let archive: StreamArchiveState?; let staged: StagedTrack?; let precommitted: PrecommittedTrack?
    }
    private struct SplitPcm: Sendable { let body: Data; let tail: Data?; let hasTail: Bool }
    private struct OutputSlice: Sendable {
        let data: Data; let hostGen: UInt64; let epoch: UInt64; let segmentId: String
        let isStreamChunk: Bool; var lastUsesConsumed = false; var countsTowardProgress = true; var allowPrecommitted = false; var singleChunk = false
    }
    private enum TrackPhase: Sendable { case streaming, wavBody, wavTail, done }

    private let engine: any BellbirdEngineProtocol, outputPort: any AudioOutputPortProtocol, nowPlayingPort: any NowPlayingPortProtocol
    private let onRemoteNext: (@Sendable () -> Void)?, onEvent: (@Sendable (AudioHostEventEnvelope) -> Void)?
    private let stateLock = NSLock()
    private let outputQueue = DispatchQueue(label: "io.bellbird.apple.audio.output", qos: .userInitiated)
    private let controlQueue = DispatchQueue(label: "io.bellbird.apple.audio.control", qos: .userInitiated)
    private let streamQueue = DispatchQueue(label: "io.bellbird.apple.audio.stream", qos: .userInitiated)
    private let archivePrepQueue = DispatchQueue(label: "io.bellbird.apple.audio.archive.prep", qos: .utility)
    private let renderQueue = DispatchQueue(label: "io.bellbird.apple.audio.render", qos: .utility)
    private let eventQueue = DispatchQueue(label: "io.bellbird.apple.audio.events", qos: .userInitiated)

    private var eventSeq: UInt64 = 0, nextGeneration: UInt64 = 0, nextEpoch: UInt64 = 0, nextStageVersion: UInt64 = 0
    private var hostGeneration: UInt64 = 0, playbackEpoch: UInt64 = 0, completedEpoch: UInt64 = 0
    private var state: MusicPlaybackState = .idle, phase: TrackPhase = .done, track = TrackMetadata()
    private var isPausedByUserOrInterruption = false, pausedByInterruption = false, isStreamTrack = false
    private var producerFinished = false, schedulingTail = false, hasEmittedPlaying = false, pendingRelay = false, pendingPrecommittedActivation = false
    private var activeCancelToken: BellbirdCancelToken?, activeArchive: StreamArchiveState?, activeResetGroups: [DispatchGroup] = []
    private var activeSeekablePcm: Data?, reservedTailPcm: Data?, pausedSeekOffsetBytes: Int?
    private var stagedNext: StagedTrack?, precommittedNext: PrecommittedTrack?
    private var inFlightChunks = 0, elapsedBaseFrames = 0, playedEpochFrames = 0, pendingAudibleBodyFrames = 0, totalStreamFrames = 0
    private var _testBeforeArchiveCommit: (@Sendable () -> Void)?, _testDuringArchiveCommit: (@Sendable () -> Void)?
    private var _testDuringRelayDsp: (@Sendable () -> Void)?, _testBeforeScheduleTail: (@Sendable () -> Void)?

    var testBeforeArchiveCommit: (@Sendable () -> Void)? { get { withStateLock { _testBeforeArchiveCommit } } set { withStateLock { _testBeforeArchiveCommit = newValue } } }
    var testDuringArchiveCommit: (@Sendable () -> Void)? { get { withStateLock { _testDuringArchiveCommit } } set { withStateLock { _testDuringArchiveCommit = newValue } } }
    var testDuringRelayDsp: (@Sendable () -> Void)? { get { withStateLock { _testDuringRelayDsp } } set { withStateLock { _testDuringRelayDsp = newValue } } }
    var testBeforeScheduleTail: (@Sendable () -> Void)? { get { withStateLock { _testBeforeScheduleTail } } set { withStateLock { _testBeforeScheduleTail = newValue } } }

    public init(
        engine: any BellbirdEngineProtocol = BellbirdEngineClient(), outputPort: any AudioOutputPortProtocol = AVAudioEngineOutputPort(),
        nowPlayingPort: any NowPlayingPortProtocol = SystemNowPlayingPort(),
        onRemoteNext: (@Sendable () -> Void)? = nil, onEvent: (@Sendable (AudioHostEventEnvelope) -> Void)? = nil
    ) {
        self.engine = engine; self.outputPort = outputPort; self.nowPlayingPort = nowPlayingPort
        self.onRemoteNext = onRemoteNext; self.onEvent = onEvent
        outputQueue.setSpecific(key: Self.outputQueueKey, value: true)
        outputPort.setInterruptionHandler { [weak self] in self?.handleInterruption($0) }
        nowPlayingPort.configureRemoteCommands(
            onPlay: { [weak self] in self?.resume() }, onPause: { [weak self] in self?.pause() },
            onNext: { [weak self] in self?.onRemoteNext?() }, onSeekMs: { [weak self] in self?.seek(ms: $0) }
        )
    }

    deinit {
        activeCancelToken?.cancel(); outputPort.setInterruptionHandler(nil)
        nowPlayingPort.configureRemoteCommands(onPlay: nil, onPause: nil, onNext: nil, onSeekMs: nil)
    }

    public var currentState: MusicPlaybackState { withStateLock { state } }
    public var currentGeneration: UInt64 { withStateLock { hostGeneration } }
    public var hasStagedNext: Bool { withStateLock { stagedNext != nil } }
    func archiveQueuesForTesting() -> (prep: DispatchQueue, commit: DispatchQueue) { (archivePrepQueue, BellbirdLifecycleCoordinator.commitQueue) }
    func flushQueuesForTesting() {
        for _ in 0..<2 { streamQueue.sync {}; outputQueue.sync {}; controlQueue.sync {}; archivePrepQueue.sync {}; BellbirdLifecycleCoordinator.queueForTesting.sync {}; renderQueue.sync {} }
        eventQueue.sync {}
    }

    @inline(__always) private func withStateLock<T>(_ body: () -> T) -> T { stateLock.lock(); defer { stateLock.unlock() }; return body() }
    private func allocGen() -> UInt64 { nextGeneration &+= 1; return nextGeneration }
    private func allocEpoch() -> UInt64 { nextEpoch &+= 1; return nextEpoch }
    private func updateNowPlaying(_ m: TrackMetadata, isPlaying: Bool) { nowPlayingPort.updateNowPlaying(title: m.title, subtitle: m.subtitle, durationMs: m.durationMs, elapsedMs: m.elapsedMs, isPlaying: isPlaying) }
    private func stopPortIfCurrent(_ gen: UInt64) { onOutputQueue { if withStateLock({ hostGeneration == gen }) { outputPort.stop() } } }
    private func canPrecommitLateLocked() -> Bool { producerFinished && !schedulingTail && inFlightChunks > 0 && precommittedNext == nil && phase != .wavBody && !isPausedByUserOrInterruption && state == .playing }
    private func finishTailScheduling(hostGen: UInt64, epoch: UInt64) {
        let late = withStateLock { () -> StagedTrack? in guard hostGeneration == hostGen, playbackEpoch == epoch else { return nil }; schedulingTail = false; return canPrecommitLateLocked() ? stagedNext : nil }
        if let late { precommitLateStagedB(hostGen: hostGen, epoch: epoch, candidate: late) }
    }

    // MARK: - Primitive 1: playStream
    @discardableResult
    public func playStream(requestJson: String, segmentId: String, saveWavPath: String? = nil, title: String? = nil, subtitle: String? = nil, transitionStyle: RadioTransitionStyle = .albumBreathingGap) -> UInt64 {
        let token = BellbirdCancelToken(), meta = TrackMetadata(segmentId: segmentId, title: title ?? segmentId, subtitle: subtitle)
        let (old, gen, epoch) = BellbirdLifecycleCoordinator.sync {
            withStateLock { () -> (InvalidatedResources, UInt64, UInt64) in
                let old = captureAndClearLocked(keepStaged: false), g = allocGen(), e = allocEpoch()
                hostGeneration = g; playbackEpoch = e; activeCancelToken = token
                activeArchive = saveWavPath.flatMap { $0.isEmpty ? nil : StreamArchiveState(segmentId: segmentId, saveWavPath: $0, hostGeneration: g, cancelToken: token) }
                state = .generating; phase = .streaming; isStreamTrack = true; isPausedByUserOrInterruption = false; pausedByInterruption = false; track = meta; return (old, g, e)
            }
        }
        old.token?.cancel(); stopPortIfCurrent(gen); Self.dropOutsideLock(old)
        if withStateLock({ hostGeneration == gen }) { updateNowPlaying(meta, isPlaying: false); emit(.stateChanged(.generating, segmentId: segmentId)) }
        let fadeFrames = Self.headFadeFrames(for: transitionStyle)
        streamQueue.async { [weak self] in self?.runStreamLoop(requestJson: requestJson, segmentId: segmentId, meta: meta, headFadeFrames: fadeFrames, hostGen: gen, epoch: epoch, cancelToken: token) }
        return gen
    }

    private func runStreamLoop(requestJson: String, segmentId: String, meta: TrackMetadata, headFadeFrames: UInt32, hostGen: UInt64, epoch: UInt64, cancelToken: BellbirdCancelToken) {
        while true {
            guard isStreamActive(hostGen: hostGen, token: cancelToken) else { return }
            let pendingResets = withStateLock { activeResetGroups }
            if pendingResets.isEmpty { break }
            for g in pendingResets { g.wait() }
        }
        guard isStreamActive(hostGen: hostGen, token: cancelToken) else { return }
        let stream: any BellbirdMusicStreamProtocol
        do { stream = try engine.openMusicStream(requestJson: requestJson, cancelToken: cancelToken) } catch { handleStreamFailure(error, segmentId: segmentId, hostGen: hostGen, token: cancelToken); return }
        defer { stream.close() }
        let openedEngineGen = BellbirdLifecycleCoordinator.sync { engine.currentGeneration() }
        guard withStateLock({ () -> Bool in
            guard hostGeneration == hostGen, !cancelToken.isCancelled else { return false }
            if var arch = activeArchive, arch.hostGeneration == hostGen { arch.engineGeneration = openedEngineGen; activeArchive = arch }; return true
        }) else { handleExternalCancelIfStillCurrent(hostGen: hostGen, token: cancelToken); return }
        var fadeCursor: UInt32 = 0, localPcm = Data(), pendingTail = Data(), overflowed = false
        while isStreamActive(hostGen: hostGen, token: cancelToken) {
            let chunk: MusicPcmChunk
            do { chunk = try stream.readPcm(maxBytes: Self.streamChunkBytes) } catch { handleStreamFailure(error, segmentId: segmentId, hostGen: hostGen, token: cancelToken); return }
            let prog = isStreamActive(hostGen: hostGen, token: cancelToken) ? (try? stream.progress()) : nil
            guard isStreamActive(hostGen: hostGen, token: cancelToken) else { handleExternalCancelIfStillCurrent(hostGen: hostGen, token: cancelToken); return }
            if let prog { emit(.progress(segmentId: segmentId, prog), guardHostGen: hostGen) }
            let aligned = chunk.data.count & ~(Self.frameBytes - 1), rawChunk = aligned == chunk.data.count ? chunk.data : Data(chunk.data.prefix(aligned)), frames = rawChunk.count / Self.frameBytes
            if !rawChunk.isEmpty {
                pendingTail.append(rawChunk)
                if !overflowed { if localPcm.count + rawChunk.count <= Self.maxStreamArchiveBytes { localPcm.append(rawChunk) } else { overflowed = true; localPcm = Data() } }
            }
            var playChunk = Data(), tailSplit: SplitPcm?
            if !chunk.isFinal {
                if pendingTail.count > Self.streamTailHoldBytes {
                    let emitBytes = (pendingTail.count - Self.streamTailHoldBytes) & ~(Self.frameBytes - 1)
                    if emitBytes > 0 { playChunk = Data(pendingTail.prefix(emitBytes)); pendingTail = Data(pendingTail.dropFirst(emitBytes)) }
                }
            } else if !pendingTail.isEmpty {
                if fadeCursor < headFadeFrames { prepareFadeIn(&pendingTail, startFrame: fadeCursor, totalFadeFrames: headFadeFrames); fadeCursor = fadeCursor &+ UInt32(pendingTail.count / Self.frameBytes) }
                tailSplit = Self.splitBodyAndTail(pcm: pendingTail)
            }
            let eofPayload = (chunk.isFinal && !overflowed && !localPcm.isEmpty) ? localPcm : nil
            var emitPlaying = false, streamDurMs = 0, pausedNow = false, relayAtEof = false, eofSingleBody: Data?
            let stillValid = withStateLock { () -> Bool in
                guard hostGeneration == hostGen, playbackEpoch == epoch else { return false }
                totalStreamFrames += frames; pausedNow = isPausedByUserOrInterruption || state == .paused
                if (!playChunk.isEmpty || (chunk.isFinal && !pendingTail.isEmpty)) && !hasEmittedPlaying && !pausedNow { hasEmittedPlaying = true; if state == .generating { state = .playing; emitPlaying = true } }
                if chunk.isFinal {
                    streamDurMs = Self.framesToMs(totalStreamFrames); track.durationMs = streamDurMs; if let eofPayload { activeSeekablePcm = eofPayload }
                    if var arch = activeArchive, arch.hostGeneration == hostGen { arch.eofReached = true; arch.totalFrames = totalStreamFrames; if let eofPayload { arch.pcm = eofPayload }; activeArchive = arch }
                    if stagedNext != nil { reservedTailPcm = pendingTail; phase = .wavBody; producerFinished = true; relayAtEof = true }
                    else if let split = tailSplit {
                        reservedTailPcm = split.tail; phase = split.hasTail ? .wavBody : .wavTail; producerFinished = !split.hasTail
                        if !split.hasTail && !split.body.isEmpty { schedulingTail = true }
                        pendingAudibleBodyFrames = 0; pendingRelay = false; inFlightChunks += Self.chunkCount(forByteLength: split.body.count); eofSingleBody = split.body
                    } else { producerFinished = true }
                } else if !playChunk.isEmpty { inFlightChunks += 1 }
                return true
            }
            guard stillValid else { return }
            if emitPlaying { updateNowPlaying(meta, isPlaying: true); emit(.stateChanged(.playing, segmentId: segmentId)) }
            if !chunk.isFinal && !playChunk.isEmpty {
                if fadeCursor < headFadeFrames { prepareFadeIn(&playChunk, startFrame: fadeCursor, totalFadeFrames: headFadeFrames); fadeCursor = fadeCursor &+ UInt32(playChunk.count / Self.frameBytes) }
                if !scheduleSlicesOnOutputQueue([OutputSlice(data: playChunk, hostGen: hostGen, epoch: epoch, segmentId: segmentId, isStreamChunk: true, singleChunk: true)], pauseBeforeFirst: pausedNow) { return }
            }
            if chunk.isFinal {
                if let body = eofSingleBody, !body.isEmpty {
                    let markTail = !(tailSplit?.hasTail ?? false); if markTail { testBeforeScheduleTail?() }
                    if !scheduleSlicesOnOutputQueue([OutputSlice(data: body, hostGen: hostGen, epoch: epoch, segmentId: segmentId, isStreamChunk: true, lastUsesConsumed: tailSplit?.hasTail ?? false)], pauseBeforeFirst: pausedNow) { return }
                    if markTail { finishTailScheduling(hostGen: hostGen, epoch: epoch) }
                }
                pendingTail = Data(); var finalMeta = meta; finalMeta.durationMs = streamDurMs; updateNowPlaying(finalMeta, isPlaying: !pausedNow)
                let (canArch, idleNow) = withStateLock { (eofPayload != nil && activeArchive?.hostGeneration == hostGen && activeArchive?.engineGeneration == openedEngineGen, !relayAtEof && eofSingleBody == nil && inFlightChunks == 0 && hostGeneration == hostGen && playbackEpoch == epoch) }
                if canArch { evaluateArchiveNow(hostGen: hostGen, expectedEngineGen: openedEngineGen) }
                if relayAtEof { driveRelay(hostGen: hostGen, epoch: epoch) } else if idleNow { finishTrackIfStillActive(hostGen: hostGen, epoch: epoch, segmentId: segmentId) }
                return
            }
        }
        handleExternalCancelIfStillCurrent(hostGen: hostGen, token: cancelToken)
    }

    // MARK: - Primitive 2–5: WAV, Staging, Transport & Render
    @discardableResult
    public func playWavFile(url: URL, segmentId: String, transitionStyle: RadioTransitionStyle = .albumBreathingGap, title: String? = nil, subtitle: String? = nil) throws -> UInt64 {
        let rawPcm = try Self.loadAndValidateWav(url: url), durMs = Self.framesToMs(rawPcm.count / Self.frameBytes)
        let meta = TrackMetadata(segmentId: segmentId, title: title ?? url.deletingPathExtension().lastPathComponent, subtitle: subtitle, durationMs: durMs)
        let (old, gen, epoch) = BellbirdLifecycleCoordinator.sync {
            withStateLock { () -> (InvalidatedResources, UInt64, UInt64) in
                let old = captureAndClearLocked(keepStaged: false), g = allocGen(), e = allocEpoch()
                hostGeneration = g; playbackEpoch = e; activeSeekablePcm = rawPcm; isPausedByUserOrInterruption = false; pausedByInterruption = false; totalStreamFrames = rawPcm.count / Self.frameBytes; state = .playing; track = meta; return (old, g, e)
            }
        }
        old.token?.cancel(); stopPortIfCurrent(gen); Self.dropOutsideLock(old)
        var headPcm = rawPcm; prepareFadeIn(&headPcm, startFrame: 0, totalFadeFrames: Self.headFadeFrames(for: transitionStyle))
        if withStateLock({ hostGeneration == gen }) { updateNowPlaying(meta, isPlaying: true); emit(.stateChanged(.playing, segmentId: segmentId)) }
        scheduleWavWithReservedTail(pcm: headPcm, startOffset: 0, hostGen: gen, epoch: epoch, segmentId: segmentId); return gen
    }
    public func stageNextWav(url: URL, segmentId: String, transitionStyle: RadioTransitionStyle = .albumBreathingGap, title: String? = nil, subtitle: String? = nil) throws {
        let entryGen = currentGeneration, pcm = try Self.loadAndValidateWav(url: url)
        let result = withStateLock { () -> (StagedTrack?, StagedTrack?, UInt64?) in
            guard hostGeneration == entryGen else { return (nil, nil, nil) }
            nextStageVersion &+= 1; let s = StagedTrack(version: nextStageVersion, segmentId: segmentId, url: url, pcm: pcm, transitionStyle: transitionStyle, title: title ?? url.deletingPathExtension().lastPathComponent, subtitle: subtitle)
            let old = stagedNext; stagedNext = s; return (s, old, canPrecommitLateLocked() ? playbackEpoch : nil)
        }
        guard let staged = result.0 else { Self.dropOutsideLock(pcm); return }
        Self.dropOutsideLock(result.1); if let preEpoch = result.2 { precommitLateStagedB(hostGen: entryGen, epoch: preEpoch, candidate: staged) }
    }
    public func pause() {
        let meta = withStateLock { () -> TrackMetadata? in guard state == .playing || state == .generating else { return nil }; state = .paused; isPausedByUserOrInterruption = true; pausedByInterruption = false; return track }
        guard let meta else { return }; onOutputQueue { outputPort.pause() }; updateNowPlaying(meta, isPlaying: false); emit(.stateChanged(.paused, segmentId: meta.segmentId))
    }
    public func resume() {
        let snap = withStateLock { () -> (TrackMetadata, Int?, Data?, UInt64, UInt64, Bool, PrecommittedTrack?, StagedTrack?, Int, Bool)? in
            guard state == .paused else { return nil }; state = .playing; isPausedByUserOrInterruption = false; pausedByInterruption = false
            let off = pausedSeekOffsetBytes; pausedSeekOffsetBytes = nil
            if off != nil {
                let e = allocEpoch(); playbackEpoch = e; inFlightChunks = 0; producerFinished = false; schedulingTail = false; pendingRelay = false; pendingPrecommittedActivation = false; pendingAudibleBodyFrames = 0
                return (track, off, activeSeekablePcm, hostGeneration, e, false, nil, nil, 0, false)
            }
            if pendingPrecommittedActivation, let pre = precommittedNext { pendingPrecommittedActivation = false; return (track, nil, nil, hostGeneration, playbackEpoch, false, pre, nil, 0, false) }
            let drive = pendingRelay; pendingRelay = false; let isBody = (phase == .wavBody)
            let late = (precommittedNext == nil && producerFinished && !schedulingTail && !isBody) ? stagedNext : nil
            return (track, nil, nil, hostGeneration, playbackEpoch, drive && late == nil, nil, late, inFlightChunks, isBody)
        }
        guard let (meta, off, pcm, gen, epoch, shouldDrive, preToActivate, lateStaged, lateInFlight, isWavBody) = snap else { return }
        if let off, let pcm, let seg = meta.segmentId {
            onOutputQueue { outputPort.stop() }
            if off >= pcm.count { withStateLock { if hostGeneration == gen && playbackEpoch == epoch { phase = .done; producerFinished = true } }; finishTrackIfStillActive(hostGen: gen, epoch: epoch, segmentId: seg); return }
            updateNowPlaying(meta, isPlaying: true); emit(.stateChanged(.playing, segmentId: seg)); scheduleWavWithReservedTail(pcm: pcm, startOffset: off, hostGen: gen, epoch: epoch, segmentId: seg); return
        }
        do { try onOutputQueue { try outputPort.resume() } } catch { failOrCancel(hostGen: gen, epoch: epoch, expectedGenOnly: false, segmentId: meta.segmentId, isCancel: false, message: String(describing: error)); return }
        if let pre = preToActivate { activatePrecommitted(pre, fromHostGen: gen, fromEpoch: epoch); return }
        if lateStaged != nil && lateInFlight == 0 { driveRelay(hostGen: gen, epoch: epoch, tailEnded: true); return }
        updateNowPlaying(meta, isPlaying: true); emit(.stateChanged(.playing, segmentId: meta.segmentId))
        if let late = lateStaged { precommitLateStagedB(hostGen: gen, epoch: epoch, candidate: late) } else if shouldDrive { driveRelay(hostGen: gen, epoch: epoch, tailEnded: !isWavBody) }
    }
    public func seek(ms: Int) {
        let snap = withStateLock { () -> (Data, TrackMetadata, UInt64, UInt64, Int, Bool, Data?, PrecommittedTrack?)? in
            guard let seekable = activeSeekablePcm, state == .playing || state == .paused else { return nil }
            let durMs = Self.framesToMs(seekable.count / Self.frameBytes), clamped = min(max(0, ms), durMs)
            let off = min(seekable.count, Int((Int64(clamped) * Int64(Self.sampleRate)) / 1000) * Self.frameBytes) & ~(Self.frameBytes - 1)
            let e = allocEpoch(); playbackEpoch = e; let oldTail = reservedTailPcm, oldPre = precommittedNext; reservedTailPcm = nil; precommittedNext = nil
            schedulingTail = false; pendingRelay = false; pendingPrecommittedActivation = false; pendingAudibleBodyFrames = 0; elapsedBaseFrames = off / Self.frameBytes; playedEpochFrames = 0; inFlightChunks = 0
            track.elapsedMs = Self.framesToMs(elapsedBaseFrames); track.durationMs = durMs
            let paused = (state == .paused || isPausedByUserOrInterruption); pausedSeekOffsetBytes = paused ? off : nil; producerFinished = (off >= seekable.count)
            return (seekable, track, hostGeneration, e, off, paused, oldTail, oldPre)
        }
        guard let (pcm, meta, gen, epoch, off, paused, oldTail, oldPre) = snap, let seg = meta.segmentId else { return }
        Self.dropOutsideLock((oldTail, oldPre)); onOutputQueue { outputPort.stop() }
        updateNowPlaying(meta, isPlaying: !paused); emit(.position(segmentId: seg, elapsedMs: meta.elapsedMs, durationMs: meta.durationMs)); if paused { return }
        if off >= pcm.count { withStateLock { if hostGeneration == gen && playbackEpoch == epoch { phase = .done } }; finishTrackIfStillActive(hostGen: gen, epoch: epoch, segmentId: seg); return }
        scheduleWavWithReservedTail(pcm: pcm, startOffset: off, hostGen: gen, epoch: epoch, segmentId: seg)
    }
    private func invalidateToIdle(resetEngine: Bool) throws {
        let resetGroup: DispatchGroup? = resetEngine ? DispatchGroup() : nil
        resetGroup?.enter()
        let (old, gen) = BellbirdLifecycleCoordinator.sync {
            withStateLock { () -> (InvalidatedResources, UInt64) in
                completedEpoch = playbackEpoch; let c = captureAndClearLocked(keepStaged: false), g = allocGen()
                hostGeneration = g; playbackEpoch = allocEpoch(); isPausedByUserOrInterruption = false; pausedByInterruption = false; state = .idle; track = TrackMetadata()
                if let resetGroup { activeResetGroups.append(resetGroup) }
                return (c, g)
            }
        }
        defer {
            if let resetGroup {
                withStateLock { activeResetGroups.removeAll { $0 === resetGroup } }
                resetGroup.leave()
            }
        }
        old.token?.cancel(); stopPortIfCurrent(gen)
        if withStateLock({ hostGeneration == gen }) { nowPlayingPort.clearNowPlaying(); emit(.stateChanged(.idle, segmentId: nil)) }
        Self.dropOutsideLock(old); if resetEngine { try engine.resetEngine() }
    }
    public func stop() { try? invalidateToIdle(resetEngine: false) }
    public func resetEngine() throws { try invalidateToIdle(resetEngine: true) }
    @discardableResult
    public func renderToWav(requestJson: String, outUrl: URL, cancelToken: BellbirdCancelToken? = nil, onProgress: (@Sendable (MusicProgressSnapshot) -> Void)? = nil) throws -> MusicRenderOutcome {
        let outcome = try engine.renderToWav(requestJson: requestJson, outWavPath: outUrl.path, cancelToken: cancelToken, onProgress: onProgress); emit(.renderedToWav(outUrl: outUrl, outcome: outcome)); return outcome
    }
    public func renderToWavAsync(requestJson: String, outUrl: URL, cancelToken: BellbirdCancelToken? = nil, onProgress: (@Sendable (MusicProgressSnapshot) -> Void)? = nil, completion: (@Sendable (Result<MusicRenderOutcome, Error>) -> Void)? = nil) {
        renderQueue.async { [weak self] in
            guard let self else { return }
            let result = Result { try self.renderToWav(requestJson: requestJson, outUrl: outUrl, cancelToken: cancelToken, onProgress: onProgress) }
            if case .failure(let error) = result { self.emit(.failed(segmentId: nil, message: String(describing: error))) }; completion?(result)
        }
    }

    // MARK: - Unified Invalidation, Scheduling & Relay
    private func captureAndClearLocked(keepStaged: Bool) -> InvalidatedResources {
        let old = InvalidatedResources(token: activeCancelToken, pcm: activeSeekablePcm, tail: reservedTailPcm, archive: activeArchive, staged: keepStaged ? nil : stagedNext, precommitted: precommittedNext)
        activeCancelToken = nil; activeSeekablePcm = nil; reservedTailPcm = nil; pausedSeekOffsetBytes = nil; activeArchive = nil; precommittedNext = nil; if !keepStaged { stagedNext = nil }
        schedulingTail = false; pendingRelay = false; pendingPrecommittedActivation = false; pendingAudibleBodyFrames = 0; isStreamTrack = false; producerFinished = false; hasEmittedPlaying = false; phase = .done; inFlightChunks = 0; elapsedBaseFrames = 0; playedEpochFrames = 0; totalStreamFrames = 0; return old
    }
    private func failOrCancel(hostGen: UInt64, epoch: UInt64, expectedGenOnly: Bool, segmentId: String?, isCancel: Bool, message: String) {
        let res = BellbirdLifecycleCoordinator.sync {
            withStateLock { () -> (InvalidatedResources, UInt64)? in
                guard expectedGenOnly ? (hostGeneration == hostGen) : (hostGeneration == hostGen && playbackEpoch == epoch) else { return nil }
                completedEpoch = playbackEpoch; let c = captureAndClearLocked(keepStaged: false), g = allocGen()
                hostGeneration = g; playbackEpoch = allocEpoch(); isPausedByUserOrInterruption = false; pausedByInterruption = false
                state = isCancel ? .idle : .error; if isCancel { track = TrackMetadata() }; return (c, g)
            }
        }
        guard let (old, gen) = res else { return }
        old.token?.cancel(); stopPortIfCurrent(gen)
        if withStateLock({ hostGeneration == gen }) {
            nowPlayingPort.clearNowPlaying()
            if isCancel { emit(.stateChanged(.idle, segmentId: nil)) } else { emit(.stateChanged(.error, segmentId: segmentId)); emit(.failed(segmentId: segmentId, message: message)) }
        }
        Self.dropOutsideLock(old)
    }
    private func handleExternalCancelIfStillCurrent(hostGen: UInt64, token: BellbirdCancelToken) { if token.isCancelled { failOrCancel(hostGen: hostGen, epoch: 0, expectedGenOnly: true, segmentId: nil, isCancel: true, message: "") } }
    private func handleStreamFailure(_ error: Error, segmentId: String, hostGen: UInt64, token: BellbirdCancelToken) {
        let isCancel: Bool = { if case BellbirdEngineError.cancelled = error { return true }; return token.isCancelled }()
        failOrCancel(hostGen: hostGen, epoch: 0, expectedGenOnly: true, segmentId: isCancel ? nil : segmentId, isCancel: isCancel, message: isCancel ? "" : String(describing: error))
    }
    private func onOutputQueue<T>(_ body: () throws -> T) rethrows -> T { DispatchQueue.getSpecific(key: Self.outputQueueKey) == true ? try body() : try outputQueue.sync(execute: body) }

    @discardableResult
    private func scheduleSlicesOnOutputQueue(_ slices: [OutputSlice], pauseBeforeFirst: Bool = false) -> Bool {
        guard !slices.isEmpty else { return true }; let ctrlQ = controlQueue
        var failure: (err: any Error, hGen: UInt64, ep: UInt64, segId: String)?
        onOutputQueue {
            var didPause = false
            for slice in slices where !slice.data.isEmpty {
                guard withStateLock({ (hostGeneration == slice.hostGen && playbackEpoch == slice.epoch) || (slice.allowPrecommitted && precommittedNext?.gen == slice.hostGen && precommittedNext?.epoch == slice.epoch) }) else { return }
                if pauseBeforeFirst && !didPause { outputPort.pause(); didPause = true }
                var offset = 0
                while offset < slice.data.count {
                    let end = slice.singleChunk ? slice.data.count : min(offset + Self.streamChunkBytes, slice.data.count)
                    let chunk = (offset == 0 && end == slice.data.count) ? slice.data : Data(slice.data[offset..<end])
                    let useConsumed = (end == slice.data.count) && slice.lastUsesConsumed, frames = (useConsumed || slice.countsTowardProgress) ? (chunk.count / Self.frameBytes) : 0
                    let hGen = slice.hostGen, ep = slice.epoch, isSt = slice.isStreamChunk; offset = end
                    let cb: @Sendable () -> Void
                    if useConsumed { cb = { [weak self] in self?.handleBodyLastChunkConsumed(hostGen: hGen, epoch: ep, frameCount: frames) } }
                    else { cb = { [weak self] in self?.handleChunkPlayedBack(hostGen: hGen, epoch: ep, frameCount: frames, isStreamChunk: isSt) } }
                    do { try outputPort.schedulePcm16(chunk, callbackMode: useConsumed ? .consumed : .playedBack) { ctrlQ.async { cb() } } }
                    catch { failure = (error, hGen, ep, slice.segmentId); return }
                }
            }
        }
        guard let fail = failure else { return true }
        let target = withStateLock { (precommittedNext?.gen == fail.hGen && precommittedNext?.epoch == fail.ep) ? (hostGeneration, playbackEpoch) : (fail.hGen, fail.ep) }
        failOrCancel(hostGen: target.0, epoch: target.1, expectedGenOnly: false, segmentId: fail.segId, isCancel: false, message: String(describing: fail.err)); return false
    }
    private static func splitBodyAndTail(pcm: Data) -> SplitPcm {
        let len = pcm.count, tailBytes = len < 2 * frameBytes ? 0 : len > tailRetentionBytes ? tailRetentionBytes
            : len > streamChunkBytes ? min(tailRetentionBytes, len - streamChunkBytes) & ~(frameBytes - 1) : ((len / frameBytes) / 2) * frameBytes
        return tailBytes > 0 ? SplitPcm(body: Data(pcm.prefix(len - tailBytes)), tail: Data(pcm[(len - tailBytes)..<len]), hasTail: true) : SplitPcm(body: pcm, tail: nil, hasTail: false)
    }
    private static func chunkCount(forByteLength n: Int) -> Int { n > 0 ? (n + streamChunkBytes - 1) / streamChunkBytes : 0 }
    private func scheduleWavWithReservedTail(pcm: Data, startOffset: Int, hostGen: UInt64, epoch: UInt64, segmentId: String) {
        guard startOffset < pcm.count else { return }
        let split = Self.splitBodyAndTail(pcm: startOffset == 0 ? pcm : Data(pcm[startOffset..<pcm.count]))
        let isStreamCopy = withStateLock { () -> Bool? in
            guard hostGeneration == hostGen, playbackEpoch == epoch else { return nil }
            reservedTailPcm = split.tail; phase = split.hasTail ? .wavBody : .wavTail; producerFinished = !split.hasTail
            pendingAudibleBodyFrames = 0; pendingRelay = false; inFlightChunks = Self.chunkCount(forByteLength: split.body.count); return isStreamTrack
        }
        if let isStreamCopy { scheduleSlicesOnOutputQueue([OutputSlice(data: split.body, hostGen: hostGen, epoch: epoch, segmentId: segmentId, isStreamChunk: isStreamCopy, lastUsesConsumed: split.hasTail)]) }
    }
    private func handleBodyLastChunkConsumed(hostGen: UInt64, epoch: UInt64, frameCount: Int) {
        let shouldDrive = withStateLock { () -> Bool in
            if var pre = precommittedNext, pre.gen == hostGen, pre.epoch == epoch {
                if pre.inFlightChunks > 0 { pre.inFlightChunks -= 1 }
                pre.earlyBodyConsumedFrames += frameCount; pre.earlyBodyDone = true; precommittedNext = pre; return false
            }
            guard hostGeneration == hostGen, playbackEpoch == epoch else { return false }
            if inFlightChunks > 0 { inFlightChunks -= 1 }
            pendingAudibleBodyFrames += frameCount // .consumed never advances playedEpochFrames / elapsedMs / archive.
            guard inFlightChunks == 0, phase == .wavBody else { return false }
            if isPausedByUserOrInterruption || state == .paused { pendingRelay = true; return false }; return true
        }
        if shouldDrive { driveRelay(hostGen: hostGen, epoch: epoch) }
    }
    private func handleChunkPlayedBack(hostGen: UInt64, epoch: UInt64, frameCount: Int, isStreamChunk: Bool) {
        var posEvent: (String, Int, Int)?, archiveEngineGen: UInt64?, shouldDrive = false, tailEndedDrive = false, finishedSeg: String?, preToActivate: PrecommittedTrack?
        withStateLock {
            if var pre = precommittedNext, pre.gen == hostGen, pre.epoch == epoch {
                if pre.inFlightChunks > 0 { pre.inFlightChunks -= 1 }; pre.earlyPlayedFrames += frameCount; precommittedNext = pre; return
            }
            guard hostGeneration == hostGen, playbackEpoch == epoch else { return }
            if inFlightChunks > 0 { inFlightChunks -= 1 }
            var audible = frameCount; if phase == .wavTail && frameCount > 0 && pendingAudibleBodyFrames > 0 { audible += pendingAudibleBodyFrames; pendingAudibleBodyFrames = 0 }
            if audible > 0 {
                playedEpochFrames += audible; let elMs = Self.framesToMs(elapsedBaseFrames + playedEpochFrames); track.elapsedMs = elMs
                if isStreamChunk, var arch = activeArchive, arch.hostGeneration == hostGen {
                    arch.playedFrames += audible; activeArchive = arch
                    if arch.eofReached && !arch.finalized && !arch.finalizing, let eg = arch.engineGeneration { archiveEngineGen = eg }
                }
                if let seg = track.segmentId { posEvent = (seg, elMs, track.durationMs) }
            }
            if inFlightChunks == 0 {
                let pausedNow = isPausedByUserOrInterruption || state == .paused
                if phase == .wavBody { if pausedNow { pendingRelay = true } else { shouldDrive = true } }
                else if producerFinished {
                    if let pre = precommittedNext { if pausedNow { pendingPrecommittedActivation = true } else { preToActivate = pre } }
                    else if stagedNext != nil { if pausedNow { pendingRelay = true } else { shouldDrive = true; tailEndedDrive = true } }
                    else { finishedSeg = track.segmentId }
                }
            }
        }
        if let p = posEvent { emit(.position(segmentId: p.0, elapsedMs: p.1, durationMs: p.2)) }
        if let eg = archiveEngineGen { evaluateArchiveNow(hostGen: hostGen, expectedEngineGen: eg) }
        if shouldDrive { driveRelay(hostGen: hostGen, epoch: epoch, tailEnded: tailEndedDrive) }
        else if let pre = preToActivate { activatePrecommitted(pre, fromHostGen: hostGen, fromEpoch: epoch) }
        else if let seg = finishedSeg { finishTrackIfStillActive(hostGen: hostGen, epoch: epoch, segmentId: seg) }
    }
    private func makeRelaySlices(leadOutA: Data = Data(), gapFrames: Int, hostGenA: UInt64, epochA: UInt64, segA: String, isStreamA: Bool, bSplit: SplitPcm, cand: StagedTrack, gB: UInt64, eB: UInt64, allowPrecommitted: Bool) -> [OutputSlice] {
        var s: [OutputSlice] = []
        if !leadOutA.isEmpty { s.append(OutputSlice(data: leadOutA, hostGen: hostGenA, epoch: epochA, segmentId: segA, isStreamChunk: isStreamA)) }
        if gapFrames > 0 { s.append(OutputSlice(data: Data(count: gapFrames * Self.frameBytes), hostGen: hostGenA, epoch: epochA, segmentId: segA, isStreamChunk: isStreamA, countsTowardProgress: false)) }
        s.append(OutputSlice(data: bSplit.body, hostGen: gB, epoch: eB, segmentId: cand.segmentId, isStreamChunk: false, lastUsesConsumed: bSplit.hasTail, allowPrecommitted: allowPrecommitted)); return s
    }
    private func driveRelay(hostGen: UInt64, epoch: UInt64, tailEnded: Bool = false) {
        enum Step { case stop, finish(String), flushTail(Data, Bool, String), relay(Data, StagedTrack, Bool, String) }
        enum Action { case stop, retry, precommit(Data, StagedTrack, UInt64, UInt64, Bool, String), immediate(InvalidatedResources, Data, StagedTrack, UInt64, UInt64, String) }
        func phaseOk() -> Bool { tailEnded ? (phase != .wavBody && producerFinished && inFlightChunks == 0) : (phase == .wavBody) }
        while true {
            let step: Step = withStateLock {
                guard hostGeneration == hostGen, playbackEpoch == epoch, phaseOk(), precommittedNext == nil else { return .stop }
                if isPausedByUserOrInterruption || state == .paused { pendingRelay = true; return .stop }
                let seg = track.segmentId ?? "", isStream = isStreamTrack
                guard let cand = stagedNext else {
                    if tailEnded { return .finish(seg) }
                    let tail = reservedTailPcm ?? Data(); reservedTailPcm = nil; pendingRelay = false; phase = .wavTail; producerFinished = true
                    if !tail.isEmpty { schedulingTail = true; inFlightChunks += Self.chunkCount(forByteLength: tail.count) }
                    return .flushTail(tail, isStream, seg)
                }
                return .relay(tailEnded ? Data() : (reservedTailPcm ?? Data()), cand, isStream, seg)
            }
            let (tail, cand, isStreamCopy, segId): (Data, StagedTrack, Bool, String)
            switch step {
            case .stop: return
            case .finish(let s): finishTrackIfStillActive(hostGen: hostGen, epoch: epoch, segmentId: s); return
            case .flushTail(let t, let isSt, let s):
                if t.isEmpty { finishTrackIfStillActive(hostGen: hostGen, epoch: epoch, segmentId: s); return }
                testBeforeScheduleTail?()
                if scheduleSlicesOnOutputQueue([OutputSlice(data: t, hostGen: hostGen, epoch: epoch, segmentId: s, isStreamChunk: isSt)]) { finishTailScheduling(hostGen: hostGen, epoch: epoch) }; return
            case .relay(let t, let c, let isSt, let s): (tail, cand, isStreamCopy, segId) = (t, c, isSt, s)
            }
            testDuringRelayDsp?()
            let plan = buildTransitionPlan(tailA: tail, pcmB: cand.pcm, style: cand.transitionStyle), bSplit = Self.splitBodyAndTail(pcm: plan.trackBPcm)
            let action: Action = BellbirdLifecycleCoordinator.sync {
                withStateLock {
                    guard hostGeneration == hostGen, playbackEpoch == epoch, phaseOk(), precommittedNext == nil else { return .stop }
                    if isPausedByUserOrInterruption || state == .paused { pendingRelay = true; return .stop }
                    guard stagedNext?.version == cand.version else { return .retry }
                    let leadChunks = Self.chunkCount(forByteLength: plan.leadOutA.count), gapChunks = Self.chunkCount(forByteLength: plan.silenceGapFrames * Self.frameBytes)
                    if !tailEnded && (leadChunks > 0 || gapChunks > 0 || inFlightChunks > 0) {
                        reservedTailPcm = nil; pendingRelay = false; stagedNext = nil; phase = .wavTail; producerFinished = true; inFlightChunks += leadChunks + gapChunks
                        let gB = allocGen(), eB = allocEpoch()
                        precommittedNext = PrecommittedTrack(track: cand, gen: gB, epoch: eB, totalFrames: plan.trackBPcm.count / Self.frameBytes, tailPcm: bSplit.tail, hasTail: bSplit.hasTail, inFlightChunks: Self.chunkCount(forByteLength: bSplit.body.count))
                        return .precommit(tail, cand, gB, eB, isStreamCopy, segId)
                    }
                    let old = captureAndClearLocked(keepStaged: false), gB = allocGen(), eB = allocEpoch()
                    hostGeneration = gB; playbackEpoch = eB; installTrackBMetadataLocked(cand, totalFrames: plan.trackBPcm.count / Self.frameBytes)
                    reservedTailPcm = bSplit.tail; phase = bSplit.hasTail ? .wavBody : .wavTail; producerFinished = !bSplit.hasTail
                    inFlightChunks = gapChunks + Self.chunkCount(forByteLength: bSplit.body.count); return .immediate(old, tail, cand, gB, eB, segId)
                }
            }
            switch action {
            case .stop: Self.dropOutsideLock((plan, tail)); return
            case .retry: Self.dropOutsideLock(plan); continue
            case .precommit(let t, let c, let gB, let eB, let isSt, let sA):
                scheduleSlicesOnOutputQueue(makeRelaySlices(leadOutA: plan.leadOutA, gapFrames: plan.silenceGapFrames, hostGenA: hostGen, epochA: epoch, segA: sA, isStreamA: isSt, bSplit: bSplit, cand: c, gB: gB, eB: eB, allowPrecommitted: true))
                Self.dropOutsideLock(t); return
            case .immediate(let old, let t, let c, let gB, let eB, let sA):
                old.token?.cancel(); Self.dropOutsideLock((old, t)); if !sA.isEmpty { emit(.trackCompleted(segmentId: sA)) }; emitTrackBActivated(c)
                scheduleSlicesOnOutputQueue(makeRelaySlices(gapFrames: plan.silenceGapFrames, hostGenA: gB, epochA: eB, segA: c.segmentId, isStreamA: false, bSplit: bSplit, cand: c, gB: gB, eB: eB, allowPrecommitted: false)); return
            }
        }
    }
    private func precommitLateStagedB(hostGen: UInt64, epoch: UInt64, candidate: StagedTrack) {
        let plan = buildTransitionPlan(tailA: Data(), pcmB: candidate.pcm, style: candidate.transitionStyle), bSplit = Self.splitBodyAndTail(pcm: plan.trackBPcm)
        let reserved = withStateLock { () -> (UInt64, UInt64, String)? in
            guard hostGeneration == hostGen, playbackEpoch == epoch, canPrecommitLateLocked(), stagedNext?.version == candidate.version else { return nil }
            stagedNext = nil; inFlightChunks += Self.chunkCount(forByteLength: plan.silenceGapFrames * Self.frameBytes); let gB = allocGen(), eB = allocEpoch()
            precommittedNext = PrecommittedTrack(track: candidate, gen: gB, epoch: eB, totalFrames: plan.trackBPcm.count / Self.frameBytes, tailPcm: bSplit.tail, hasTail: bSplit.hasTail, inFlightChunks: Self.chunkCount(forByteLength: bSplit.body.count))
            return (gB, eB, track.segmentId ?? "")
        }
        guard let (gB, eB, segA) = reserved else { Self.dropOutsideLock(plan); return }
        scheduleSlicesOnOutputQueue(makeRelaySlices(gapFrames: plan.silenceGapFrames, hostGenA: hostGen, epochA: epoch, segA: segA, isStreamA: false, bSplit: bSplit, cand: candidate, gB: gB, eB: eB, allowPrecommitted: true))
    }
    private func activatePrecommitted(_ pre: PrecommittedTrack, fromHostGen: UInt64, fromEpoch: UInt64) {
        let snap: (InvalidatedResources, String?, PrecommittedTrack, Bool, Bool)? = BellbirdLifecycleCoordinator.sync {
            withStateLock {
                guard hostGeneration == fromHostGen, playbackEpoch == fromEpoch, let latest = precommittedNext, latest.gen == pre.gen else { return nil }
                if isPausedByUserOrInterruption || state == .paused { pendingPrecommittedActivation = true; return nil }
                let fromSeg = track.segmentId, old = captureAndClearLocked(keepStaged: stagedNext != nil && stagedNext?.version != latest.track.version)
                hostGeneration = latest.gen; playbackEpoch = latest.epoch; installTrackBMetadataLocked(latest.track, totalFrames: latest.totalFrames)
                reservedTailPcm = latest.tailPcm; phase = latest.hasTail ? .wavBody : .wavTail; producerFinished = !latest.hasTail
                inFlightChunks = latest.inFlightChunks; pendingAudibleBodyFrames = latest.earlyBodyConsumedFrames
                playedEpochFrames = latest.earlyPlayedFrames; track.elapsedMs = Self.framesToMs(playedEpochFrames)
                return (old, fromSeg, latest, latest.hasTail && inFlightChunks == 0 && (latest.earlyBodyDone || latest.earlyPlayedFrames > 0), !latest.hasTail && inFlightChunks == 0)
            }
        }
        guard let (old, fromSeg, latest, driveB, doneNow) = snap else { return }
        old.token?.cancel(); Self.dropOutsideLock(old); if let fromSeg { emit(.trackCompleted(segmentId: fromSeg)) }; emitTrackBActivated(latest.track)
        if latest.earlyPlayedFrames > 0 { emit(.position(segmentId: latest.track.segmentId, elapsedMs: Self.framesToMs(latest.earlyPlayedFrames), durationMs: Self.framesToMs(latest.totalFrames))) }
        if driveB { driveRelay(hostGen: latest.gen, epoch: latest.epoch) } else if doneNow { finishTrackIfStillActive(hostGen: latest.gen, epoch: latest.epoch, segmentId: latest.track.segmentId) }
    }
    private func installTrackBMetadataLocked(_ s: StagedTrack, totalFrames: Int) {
        activeSeekablePcm = s.pcm; isStreamTrack = false; elapsedBaseFrames = 0; playedEpochFrames = 0; totalStreamFrames = totalFrames
        state = .playing; track = TrackMetadata(segmentId: s.segmentId, title: s.title, subtitle: s.subtitle, durationMs: Self.framesToMs(totalFrames))
    }
    private func emitTrackBActivated(_ s: StagedTrack) {
        updateNowPlaying(TrackMetadata(segmentId: s.segmentId, title: s.title, subtitle: s.subtitle, durationMs: Self.framesToMs(s.pcm.count / Self.frameBytes)), isPlaying: true)
        emit(.stagedTrackActivated(segmentId: s.segmentId, url: s.url, transitionStyle: s.transitionStyle)); emit(.stateChanged(.playing, segmentId: s.segmentId))
    }
    private func finishTrackIfStillActive(hostGen: UInt64, epoch: UInt64, segmentId: String) {
        let done = withStateLock { () -> Bool in guard hostGeneration == hostGen, playbackEpoch == epoch, completedEpoch != epoch, producerFinished, inFlightChunks == 0 else { return false }; completedEpoch = epoch; phase = .done; state = .idle; track.elapsedMs = track.durationMs; isStreamTrack = false; return true }
        if done { nowPlayingPort.clearNowPlaying(); emit(.trackCompleted(segmentId: segmentId)); emit(.stateChanged(.idle, segmentId: nil)) }
    }

    // MARK: - Lock-Free Two-Queue Archive Commit
    private func evaluateArchiveNow(hostGen: UInt64, expectedEngineGen: UInt64) {
        let candidate = withStateLock { () -> ArchiveCandidate? in
            guard var arch = activeArchive, arch.hostGeneration == hostGen, let archEngineGen = arch.engineGeneration, archEngineGen == expectedEngineGen,
                  arch.eofReached, !arch.finalized, !arch.finalizing, !arch.pcm.isEmpty, !arch.cancelToken.isCancelled,
                  arch.playedFrames >= Self.minArchivePlayedFrames || (arch.totalFrames > 0 && arch.playedFrames * 2 >= arch.totalFrames) else { return nil }
            arch.finalizing = true; activeArchive = arch
            return ArchiveCandidate(segmentId: arch.segmentId, saveWavPath: arch.saveWavPath, pcm: arch.pcm, hostGeneration: arch.hostGeneration, engineGeneration: archEngineGen, cancelToken: arch.cancelToken, durationMs: Self.framesToMs(arch.totalFrames))
        }
        if let candidate {
            let eng = engine, beforeCommit = testBeforeArchiveCommit, hostRef: @Sendable () -> AppleAudioHost? = { [weak self] in self }
            let onError: @Sendable (String) -> Void = { [weak self] msg in self?.emit(.failed(segmentId: candidate.segmentId, message: msg)) }
            archivePrepQueue.async { Self.prepareArchiveOnQueue(candidate, hostRef: hostRef, engine: eng, commitQueue: BellbirdLifecycleCoordinator.commitQueue, beforeCommit: beforeCommit, onError: onError) }
        }
    }
    private static func isHostArchiveValid(_ hostRef: @Sendable () -> AppleAudioHost?, _ c: ArchiveCandidate) -> Bool { hostRef()?.isArchiveStillValid(c) ?? false }
    private static func prepareArchiveOnQueue(_ c: ArchiveCandidate, hostRef: @escaping @Sendable () -> AppleAudioHost?, engine: any BellbirdEngineProtocol, commitQueue: DispatchQueue, beforeCommit: (@Sendable () -> Void)?, onError: @escaping @Sendable (String) -> Void) {
        let stagedPath = URL(fileURLWithPath: c.saveWavPath).deletingLastPathComponent().appendingPathComponent(".bellbird_archive_\(UUID().uuidString).tmp").path
        var handedOff = false; defer { if !handedOff { _ = stagedPath.withCString { unlink($0) }; hostRef()?.clearArchiveIfMatches(hostGen: c.hostGeneration) } }
        guard isHostArchiveValid(hostRef, c), let health = try? engine.checkPcmHealth(c.pcm), health.isHealthy, isHostArchiveValid(hostRef, c) else { return }
        do { try engine.writeWavAtomic(path: stagedPath, pcm: c.pcm, sampleRate: sampleRate) } catch { onError(String(describing: error)); return }
        syncFile(path: stagedPath); beforeCommit?(); handedOff = true
        commitQueue.async { var keep = false; defer { if !keep { _ = stagedPath.withCString { unlink($0) } } }; if let host = hostRef() { keep = host.commitArchiveOnQueue(c, stagedPath: stagedPath) } }
    }
    private func commitArchiveOnQueue(_ c: ArchiveCandidate, stagedPath: String) -> Bool {
        testDuringArchiveCommit?(); let genOk = withStateLock { hostGeneration == c.hostGeneration && activeArchive?.hostGeneration == c.hostGeneration && activeArchive?.finalized == false }
        var rc: Int32 = -1
        if genOk && !c.cancelToken.isCancelled && engine.currentGeneration() == c.engineGeneration && !Self.isSymlink(path: c.saveWavPath) { rc = stagedPath.withCString { src in c.saveWavPath.withCString { dst in rename(src, dst) } } }
        let (shouldEmit, dropped) = withStateLock { () -> (Bool, StreamArchiveState?) in
            guard var arch = activeArchive, arch.hostGeneration == c.hostGeneration else { return (false, nil) }
            activeArchive = nil; if rc == 0 { arch.finalized = true; return (hostGeneration == c.hostGeneration, arch) }; return (false, arch)
        }
        Self.dropOutsideLock(dropped); if shouldEmit { emit(.streamArchived(segmentId: c.segmentId, path: c.saveWavPath, durationMs: c.durationMs)) }; return rc == 0
    }
    private func clearArchiveIfMatches(hostGen: UInt64) { Self.dropOutsideLock(withStateLock { () -> StreamArchiveState? in guard activeArchive?.hostGeneration == hostGen else { return nil }; defer { activeArchive = nil }; return activeArchive }) }
    private func isArchiveStillValid(_ c: ArchiveCandidate) -> Bool { withStateLock { hostGeneration == c.hostGeneration } && !c.cancelToken.isCancelled && engine.currentGeneration() == c.engineGeneration }

    // MARK: - Interruptions, Events, DSP & WAV Utilities
    private func handleInterruption(_ event: AudioInterruptionEvent) {
        switch event {
        case .began, .routeUnavailable:
            let meta = withStateLock { () -> TrackMetadata? in guard state == .playing || state == .generating else { return nil }; state = .paused; isPausedByUserOrInterruption = true; pausedByInterruption = (event == .began); return track }
            if let meta { onOutputQueue { outputPort.pause() }; updateNowPlaying(meta, isPlaying: false); emit(.stateChanged(.paused, segmentId: meta.segmentId)) }
        case .ended(let shouldResume): if shouldResume && withStateLock({ let a = pausedByInterruption && state == .paused; pausedByInterruption = false; return a }) { resume() }
        }
    }
    private func isStreamActive(hostGen: UInt64, token: BellbirdCancelToken) -> Bool { withStateLock { hostGeneration == hostGen } && !token.isCancelled }
    private func emit(_ event: AudioHostEvent, guardHostGen: UInt64? = nil) {
        guard let handler = withStateLock({ onEvent }) else { return }
        eventQueue.async { [weak self] in
            guard let self else { return }
            let seq = self.withStateLock { () -> UInt64? in if let g = guardHostGen, self.hostGeneration != g { return nil }; self.eventSeq &+= 1; return self.eventSeq }
            if let seq { handler(AudioHostEventEnvelope(seq: seq, event: event)) }
        }
    }
    private func buildTransitionPlan(tailA: Data, pcmB: Data, style: RadioTransitionStyle) -> TransitionPlan {
        if style == .albumBreathingGap {
            var head = pcmB; prepareFadeIn(&head, startFrame: 0, totalFadeFrames: UInt32(Self.albumHeadFadeFrames))
            guard !tailA.isEmpty else { return TransitionPlan(leadOutA: Data(), silenceGapFrames: Self.albumGapFrames, trackBPcm: head) }
            var faded = tailA; prepareFadeOut(&faded, fadeFrames: UInt32(min(faded.count / Self.frameBytes, Self.albumTailFadeFrames)))
            return TransitionPlan(leadOutA: faded, silenceGapFrames: Self.albumGapFrames, trackBPcm: head)
        }
        let framesA = tailA.count / Self.frameBytes, blend = min(framesA, pcmB.count / Self.frameBytes, Self.harmonicCrossfadeFrames)
        guard blend > 0 else { var head = pcmB; prepareFadeIn(&head, startFrame: 0, totalFadeFrames: Self.headFadeFrames(for: style)); return TransitionPlan(leadOutA: Data(), silenceGapFrames: 0, trackBPcm: head) }
        let prefixBytes = (framesA - blend) * Self.frameBytes, blendBytes = blend * Self.frameBytes
        let mixed = prepareCrossfade(tailA: Data(tailA.suffix(blendBytes)), headB: Data(pcmB.prefix(blendBytes)), maxFrames: UInt32(blend))
        return TransitionPlan(leadOutA: prefixBytes > 0 ? Data(tailA.prefix(prefixBytes)) : Data(), silenceGapFrames: 0, trackBPcm: mixed + pcmB.dropFirst(blendBytes))
    }
    private static func headFadeFrames(for style: RadioTransitionStyle) -> UInt32 { UInt32(style == .albumBreathingGap ? albumHeadFadeFrames : harmonicHeadFadeFrames) }
    private func prepareCrossfade(tailA: Data, headB: Data, maxFrames: UInt32) -> Data {
        do { return try engine.crossfadePcm16(tailA: tailA, headB: headB, maxFrames: maxFrames) }
        catch BellbirdEngineError.nativeBridgeUnavailable { return Self.swiftCrossfadePcm16(tailA: tailA, headB: headB, maxFrames: Int(maxFrames)) } catch { return Data(headB.prefix(Int(maxFrames) * Self.frameBytes)) }
    }
    private func prepareFadeIn(_ pcm: inout Data, startFrame: UInt32, totalFadeFrames: UInt32) {
        do { try engine.fadeInPcm16(&pcm, startFrame: startFrame, totalFadeFrames: totalFadeFrames) }
        catch BellbirdEngineError.nativeBridgeUnavailable { Self.swiftFadeInPcm16(&pcm, startFrame: Int(startFrame), totalFadeFrames: Int(totalFadeFrames)) } catch {}
    }
    private func prepareFadeOut(_ pcm: inout Data, fadeFrames: UInt32) {
        do { try engine.fadeOutPcm16(&pcm, fadeFrames: fadeFrames) }
        catch BellbirdEngineError.nativeBridgeUnavailable { Self.swiftFadeOutPcm16(&pcm, fadeFrames: Int(fadeFrames)) } catch {}
    }
    private static func syncFile(path: String) { let fd = path.withCString { open($0, O_RDONLY | O_NOFOLLOW | O_NONBLOCK) }; if fd >= 0 { defer { _ = close(fd) }; _ = fsync(fd) } }
    private static func isSymlink(path: String) -> Bool { var st = stat(); return path.withCString { lstat($0, &st) } == 0 && (st.st_mode & S_IFMT) == S_IFLNK }
    private static func loadAndValidateWav(url: URL) throws -> Data {
        guard url.isFileURL else { throw AudioHostError.invalidWavPath(url.absoluteString) }; let path = url.path; var lst = stat()
        guard let lstRc = url.withUnsafeFileSystemRepresentation({ $0.map { lstat($0, &lst) } }) else { throw AudioHostError.invalidWavPath(path) }
        guard lstRc == 0 else { throw AudioHostError.ioFailure("lstat failed for \(path) (errno \(errno))") }
        let lmode = lst.st_mode & S_IFMT; if lmode == S_IFLNK { throw AudioHostError.symlinkNotAllowed(path) }; guard lmode == S_IFREG else { throw AudioHostError.invalidWavPath(path) }
        guard let fd = url.withUnsafeFileSystemRepresentation({ $0.map { open($0, O_RDONLY | O_NOFOLLOW | O_NONBLOCK) } }) else { throw AudioHostError.invalidWavPath(path) }
        if fd < 0 { if errno == ELOOP { throw AudioHostError.symlinkNotAllowed(path) }; throw AudioHostError.ioFailure("open failed for \(path) (errno \(errno))") }; defer { _ = close(fd) }
        var st = stat(); guard fstat(fd, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { throw AudioHostError.invalidWavPath(path) }
        guard st.st_size >= 44 else { throw AudioHostError.invalidWavFormat("file smaller than 44-byte WAV header") }
        guard st.st_size <= Int64(maxWavFileBytes) else { throw AudioHostError.fileTooLarge(bytes: Int(st.st_size), limit: maxWavFileBytes) }
        let expected = Int(st.st_size); var data = Data(count: expected), totalRead = 0
        let ok = data.withUnsafeMutableBytes { buf -> Bool in
            guard let base = buf.baseAddress else { return false }
            while totalRead < expected { let n = read(fd, base.advanced(by: totalRead), expected - totalRead); if n > 0 { totalRead += n } else if n == 0 { break } else if errno != EINTR { return false } }; return true
        }
        guard ok, totalRead == expected else { throw AudioHostError.ioFailure("incomplete read for \(path)") }; return try parseStereoPcm16Wav(data)
    }
    static func parseStereoPcm16Wav(_ raw: Data) throws -> Data {
        guard raw.count >= 44, raw.asciiEquals(at: 0, "RIFF"), raw.asciiEquals(at: 8, "WAVE") else { throw AudioHostError.invalidWavFormat("missing RIFF/WAVE header") }
        var offset = 12, fmtValid = false
        while offset + 8 <= raw.count {
            let chunkSize = Int(raw.readU32LE(at: offset + 4)), start = offset + 8; guard chunkSize >= 0, chunkSize <= raw.count - start else { throw AudioHostError.invalidWavFormat("chunk exceeds file bounds") }
            if raw.asciiEquals(at: offset, "fmt ") {
                guard chunkSize >= 16, raw.readU16LE(at: start) == 1, raw.readU16LE(at: start + 2) == channels, raw.readU32LE(at: start + 4) == sampleRate,
                      raw.readU16LE(at: start + 12) == UInt16(frameBytes), raw.readU16LE(at: start + 14) == bitsPerSample else { throw AudioHostError.invalidWavFormat("expected 48kHz stereo PCM16 LE") }
                fmtValid = true
            } else if raw.asciiEquals(at: offset, "data") {
                guard fmtValid, chunkSize > 0, chunkSize % frameBytes == 0 else { throw AudioHostError.invalidWavFormat("invalid or empty data chunk") }; return Data(raw[start..<(start + chunkSize)])
            }
            offset = start + chunkSize + (chunkSize & 1)
        }
        throw AudioHostError.invalidWavFormat("missing data chunk")
    }
    @inline(__always) private static func dropOutsideLock<T>(_ value: T) { withExtendedLifetime(value) {} }
    private static func framesToMs(_ frames: Int) -> Int { Int((Int64(max(0, frames)) * 1000) / Int64(sampleRate)) }
    private static func clampI16(_ v: Double) -> Int16 { v.isFinite ? Int16(max(Double(Int16.min), min(Double(Int16.max), v.rounded()))) : 0 }
    private static func swiftCrossfadePcm16(tailA: Data, headB: Data, maxFrames: Int) -> Data {
        let frames = min(tailA.count / frameBytes, headB.count / frameBytes, maxFrames); guard frames > 0 else { return Data() }
        var out = Data(count: frames * frameBytes); let sA = (tailA.count / frameBytes - frames) * frameBytes, d = frames > 1 ? Double(frames - 1) : 1.0
        for i in 0..<frames {
            let a = (frames > 1 ? Double(i) / d : 0.5) * (.pi / 2.0), gA = cos(a), gB = sin(a), off = i * frameBytes
            for ch in 0..<2 { let s = off + ch * 2; out.writeI16LE(clampI16(Double(tailA.readI16LE(at: sA + s)) * gA + Double(headB.readI16LE(at: s)) * gB), at: s) }
        }; return out
    }
    private static func swiftFadeInPcm16(_ pcm: inout Data, startFrame: Int, totalFadeFrames: Int) {
        let n = pcm.count / frameBytes; guard n > 0, totalFadeFrames > 0, startFrame < totalFadeFrames else { return }; let d = totalFadeFrames > 1 ? Double(totalFadeFrames - 1) : 1.0
        for i in 0..<n { let g = startFrame + i; if g >= totalFadeFrames { break }; let k = sin((totalFadeFrames > 1 ? Double(g) / d : 0.0) * (.pi / 2.0)), o = i * frameBytes
            pcm.writeI16LE(clampI16(Double(pcm.readI16LE(at: o)) * k), at: o); pcm.writeI16LE(clampI16(Double(pcm.readI16LE(at: o + 2)) * k), at: o + 2) }
    }
    private static func swiftFadeOutPcm16(_ pcm: inout Data, fadeFrames: Int) {
        let t = pcm.count / frameBytes, a = min(fadeFrames, t); guard a > 0 else { return }; let s = t - a, d = a > 1 ? Double(a - 1) : 1.0
        for i in 0..<a { let k = cos((a > 1 ? Double(i) / d : 1.0) * (.pi / 2.0)), o = (s + i) * frameBytes
            pcm.writeI16LE(clampI16(Double(pcm.readI16LE(at: o)) * k), at: o); pcm.writeI16LE(clampI16(Double(pcm.readI16LE(at: o + 2)) * k), at: o + 2) }
    }
}

private extension Data {
    func asciiEquals(at offset: Int, _ expected: StaticString) -> Bool {
        let len = expected.utf8CodeUnitCount; guard offset >= 0, offset + len <= count else { return false }
        return expected.withUTF8Buffer { ptr in (0..<len).allSatisfy { self[startIndex + offset + $0] == ptr[$0] } }
    }
    func readU16LE(at offset: Int) -> UInt16 { let i = startIndex + offset; return UInt16(self[i]) | (UInt16(self[i + 1]) << 8) }
    func readI16LE(at offset: Int) -> Int16 { Int16(bitPattern: readU16LE(at: offset)) }
    func readU32LE(at offset: Int) -> UInt32 { let i = startIndex + offset; return UInt32(self[i]) | (UInt32(self[i + 1]) << 8) | (UInt32(self[i + 2]) << 16) | (UInt32(self[i + 3]) << 24) }
    mutating func writeI16LE(_ value: Int16, at offset: Int) { let b = UInt16(bitPattern: value), i = startIndex + offset; self[i] = UInt8(truncatingIfNeeded: b); self[i + 1] = UInt8(truncatingIfNeeded: b >> 8) }
}
