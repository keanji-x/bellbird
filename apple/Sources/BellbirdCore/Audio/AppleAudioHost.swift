import Dispatch
import Foundation

public enum AudioHostError: Error, Equatable, Sendable {
    case invalidWavPath(String), symlinkNotAllowed(String)
    case fileTooLarge(bytes: Int, limit: Int), invalidWavFormat(String), ioFailure(String)
}

public enum AudioHostEvent: Equatable, Sendable {
    case stateChanged(MusicPlaybackState, segmentId: String?)
    case progress(segmentId: String, MusicProgressSnapshot)
    case lyricAlignment(segmentId: String, LyricTimingPayload)
    case position(segmentId: String, elapsedMs: Int, durationMs: Int)
    case streamArchived(segmentId: String, path: String, durationMs: Int)
    case streamProducerFinished(segmentId: String)
    case stagedTrackActivated(segmentId: String, url: URL, transitionStyle: RadioTransitionStyle)
    case stagedStreamActivated(segmentId: String, transitionStyle: RadioTransitionStyle)
    case trackCompleted(segmentId: String)
    case renderedToWav(outUrl: URL, outcome: MusicRenderOutcome)
    case failed(segmentId: String?, message: String)
}

public struct AudioHostEventEnvelope: Equatable, Sendable {
    public let seq: UInt64
    public let event: AudioHostEvent
    public let generation: UInt64
    public init(seq: UInt64, event: AudioHostEvent, generation: UInt64 = 0) {
        self.seq = seq
        self.event = event
        self.generation = generation
    }
}

/// Minimal 5-primitive audio speaker (no presets, lyrics, or scheduler rules; A7 lock-free I/O).
public final class AppleAudioHost: @unchecked Sendable {
    public static let sampleRate: UInt32 = 48_000, channels: UInt16 = 2, bitsPerSample: UInt16 = 16
    public static let frameBytes = 4, streamChunkBytes = 38_400, streamTailHoldBytes = 76_800
    public static let maxWavFileBytes = 24 * 1024 * 1024, maxStreamArchiveBytes = 48 * 1024 * 1024
    public static let minArchivePlayedFrames = 480_000, harmonicCrossfadeFrames = 72_000
    public static let albumTailFadeFrames = 57_600, albumGapFrames = 28_800
    public static let albumHeadFadeFrames = 7_200, harmonicHeadFadeFrames = 1_920
    public static let tailRetentionBytes = harmonicCrossfadeFrames * frameBytes
    private static let outputQueueKey = DispatchSpecificKey<Bool>()

    private struct TrackMeta: Sendable {
        var segId: String?
        var title = ""
        var subtitle: String?
        var durationMs = 0
        var elapsedMs = 0
    }
    private struct StagedTrack: Sendable {
        let version: UInt64
        let segId: String
        let url: URL
        let pcm: Data
        let style: RadioTransitionStyle
        let title: String
        let subtitle: String?
    }
    private final class LockedFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var flag = false
        var value: Bool { lock.withLock { flag } }
        func set() { lock.withLock { flag = true } }
        func tryClaim() -> Bool {
            lock.withLock {
                guard !flag else { return false }
                flag = true
                return true
            }
        }
    }
    private final class ProgressTracker: @unchecked Sendable {
        private let lock = NSLock()
        private var last: MusicProgressSnapshot?
        func accept(_ snap: MusicProgressSnapshot) -> Bool {
            lock.withLock {
                guard snap != last else { return false }
                last = snap
                return true
            }
        }
    }
    private final class PrebufferStream: @unchecked Sendable {
        let version: UInt64
        let segId: String
        let saveWavPath: String?
        let style: RadioTransitionStyle
        let title: String
        let subtitle: String?
        let token: BellbirdCancelToken
        var engineGen: UInt64?
        var bufferedPcm = Data()
        var fullPcm = Data()
        var overflow = false
        var totalFrames = 0
        var fadeCursor: UInt32 = 0
        var lastProgress: MusicProgressSnapshot?
        let alignClaimed = LockedFlag()
        var alignEmitted = false
        var eof = false
        var promotedGen: UInt64?
        var promotedEpoch: UInt64?
        var handoffDone = false
        init(version: UInt64, segId: String, saveWavPath: String?, style: RadioTransitionStyle, title: String, subtitle: String?, token: BellbirdCancelToken) {
            (self.version, self.segId, self.saveWavPath, self.style, self.title, self.subtitle, self.token) = (version, segId, saveWavPath, style, title, subtitle, token)
        }
    }
    private struct ArchiveState: Sendable {
        let segId: String, path: String, hostGen: UInt64, archiveEpoch: UInt64, token: BellbirdCancelToken
        var engineGen: UInt64?, pcm = Data(), eof = false, busy = false, totalFrames = 0, playedFrames = 0
    }
    private struct OutputSlice: Sendable {
        let data: Data, hostGen: UInt64, epoch: UInt64, segId: String, isStream: Bool
        var lastConsumed = false, counts = true, single = false, retiringArchiveGen: UInt64? = nil
    }
    private enum TrackPhase: Sendable { case streaming, wavBody, wavTail, done }

    private let engine: any BellbirdEngineProtocol
    private let outputPort: any AudioOutputPortProtocol
    private let nowPlayingPort: any NowPlayingPortProtocol
    private let onRemoteNext: (@Sendable () -> Void)?
    private let onEvent: (@Sendable (AudioHostEventEnvelope) -> Void)?
    private let stateLock = NSLock()
    private let outputQueue = DispatchQueue(label: "io.bellbird.apple.audio.output", qos: .userInitiated)
    private let controlQueue = DispatchQueue(label: "io.bellbird.apple.audio.control", qos: .userInitiated)
    private let streamQueue = DispatchQueue(label: "io.bellbird.apple.audio.stream", qos: .userInitiated)
    private let progressPollQueue = DispatchQueue(label: "io.bellbird.apple.audio.progressPoll", qos: .utility)
    private let archiveQueue = DispatchQueue(label: "io.bellbird.apple.audio.archive", qos: .utility)
    private let renderQueue = DispatchQueue(label: "io.bellbird.apple.audio.render", qos: .utility)
    private let eventQueue = DispatchQueue(label: "io.bellbird.apple.audio.events", qos: .userInitiated)

    private var eventSeq: UInt64 = 0, hostGeneration: UInt64 = 0, playbackEpoch: UInt64 = 0, stageVer: UInt64 = 0, archiveEpoch: UInt64 = 0
    private var state: MusicPlaybackState = .idle, phase: TrackPhase = .done, meta = TrackMeta()
    private var pausedByInterruption = false, isStreamTrack = false, producerFinished = false, pendingRelay = false
    private var activeToken: BellbirdCancelToken?, activeArchive: ArchiveState?, retiringArchive: (state: ArchiveState, pendingBodyFrames: Int)?
    private var seekablePcm: Data?, tailPcm: Data?, pausedSeekOff: Int?, stagedNext: StagedTrack?, stagedStream: PrebufferStream?
    private var inFlight = 0, playedFrames = 0, pendingBodyFrames = 0

    public init(engine: any BellbirdEngineProtocol = BellbirdEngineClient(), outputPort: any AudioOutputPortProtocol = AVAudioEngineOutputPort(), nowPlayingPort: any NowPlayingPortProtocol = SystemNowPlayingPort(), onRemoteNext: (@Sendable () -> Void)? = nil, onEvent: (@Sendable (AudioHostEventEnvelope) -> Void)? = nil) {
        self.engine = engine
        self.outputPort = outputPort
        self.nowPlayingPort = nowPlayingPort
        self.onRemoteNext = onRemoteNext
        self.onEvent = onEvent
        outputQueue.setSpecific(key: Self.outputQueueKey, value: true)
        outputPort.setInterruptionHandler { [weak self] in self?.handleInterruption($0) }
        nowPlayingPort.configureRemoteCommands(onPlay: { [weak self] in self?.resume() }, onPause: { [weak self] in self?.pause() }, onNext: { [weak self] in self?.onRemoteNext?() }, onSeekMs: { [weak self] in self?.seek(ms: $0) })
    }

    deinit {
        activeToken?.cancel()
        retiringArchive?.state.token.cancel()
        stagedStream?.token.cancel()
        outputPort.setInterruptionHandler(nil)
        nowPlayingPort.configureRemoteCommands(onPlay: nil, onPause: nil, onNext: nil, onSeekMs: nil)
    }

    public var currentState: MusicPlaybackState { withLock { state } }
    public var currentGeneration: UInt64 { withLock { hostGeneration } }
    public var hasStagedNext: Bool { withLock { hasStagedLocked } }
    private var hasStagedLocked: Bool { stagedNext != nil || stagedStream != nil }

    func flushQueuesForTesting() {
        for _ in 0..<2 {
            streamQueue.sync {}
            progressPollQueue.sync {}
            outputQueue.sync {}
            controlQueue.sync {}
            archiveQueue.sync {}
            renderQueue.sync {}
        }
        eventQueue.sync {}
    }

    @discardableResult
    public func playStream(requestJson: String, segmentId: String, saveWavPath: String? = nil, title: String? = nil, subtitle: String? = nil, transitionStyle: RadioTransitionStyle = .albumBreathingGap) -> UInt64 {
        let token = BellbirdCancelToken(), display = title ?? segmentId
        let (gen, epoch) = beginTrack(.generating, meta: TrackMeta(segId: segmentId, title: display, subtitle: subtitle), isStream: true, token: token, savePath: saveWavPath)
        let fade = Self.headFade(transitionStyle)
        streamQueue.async { [weak self] in self?.runStream(requestJson, seg: segmentId, fade: fade, gen: gen, epoch: epoch, token: token) }
        return gen
    }

    @discardableResult
    public func playWavFile(url: URL, segmentId: String, transitionStyle: RadioTransitionStyle = .albumBreathingGap, title: String? = nil, subtitle: String? = nil) throws -> UInt64 {
        let raw = try Self.loadAndValidateWav(url: url), dur = Self.framesToMs(raw.count / Self.frameBytes)
        let (gen, epoch) = beginTrack(.playing, meta: TrackMeta(segId: segmentId, title: title ?? url.deletingPathExtension().lastPathComponent, subtitle: subtitle, durationMs: dur), isStream: false, pcm: raw)
        var head = raw
        prepareFadeIn(&head, start: 0, total: Self.headFade(transitionStyle))
        scheduleSplit(head, offset: 0, gen: gen, epoch: epoch, seg: segmentId)
        return gen
    }

    @discardableResult
    public func stageNextWav(url: URL, segmentId: String, transitionStyle: RadioTransitionStyle = .albumBreathingGap, title: String? = nil, subtitle: String? = nil, expectedGeneration: UInt64? = nil, expectedStageToken: UInt64? = nil) throws -> Bool {
        let targetGen = expectedGeneration ?? currentGeneration, pcm = try Self.loadAndValidateWav(url: url)
        let (ok, replaced) = withLock { () -> (Bool, BellbirdCancelToken?) in
            guard hostGeneration == targetGen else { return (false, nil) }
            if let expectedStageToken, stageVer != expectedStageToken { return (false, nil) }
            let old = stagedStream?.token
            stagedStream = nil
            stageVer &+= 1
            stagedNext = StagedTrack(version: stageVer, segId: segmentId, url: url, pcm: pcm, style: transitionStyle, title: title ?? url.deletingPathExtension().lastPathComponent, subtitle: subtitle)
            return (true, old)
        }
        replaced?.cancel()
        return ok
    }

    @discardableResult
    public func reserveStageToken() -> UInt64 {
        let (tok, old) = withLock { () -> (UInt64, BellbirdCancelToken?) in
            stageVer &+= 1
            stagedNext = nil
            let tok = stagedStream?.token
            stagedStream = nil
            return (stageVer, tok)
        }
        old?.cancel()
        return tok
    }

    public func clearStagedNext() {
        _ = reserveStageToken()
    }

    public func stageNextStream(requestJson: String, segmentId: String, saveWavPath: String? = nil, transitionStyle: RadioTransitionStyle = .albumBreathingGap, title: String? = nil, subtitle: String? = nil) {
        let token = BellbirdCancelToken()
        let (pre, replaced) = withLock { () -> (PrebufferStream, BellbirdCancelToken?) in
            let old = stagedStream?.token
            stagedNext = nil
            stageVer &+= 1
            let next = PrebufferStream(version: stageVer, segId: segmentId, saveWavPath: saveWavPath, style: transitionStyle, title: title ?? segmentId, subtitle: subtitle, token: token)
            stagedStream = next
            return (next, old)
        }
        replaced?.cancel()
        streamQueue.async { [weak self] in self?.runPrebufferStream(requestJson: requestJson, pre: pre) }
    }

    @discardableResult
    public func skipToStagedNext() -> Bool {
        let kind = withLock { () -> (StagedTrack?, PrebufferStream?) in
            if let wav = stagedNext { return (wav, nil) }
            if let pre = stagedStream { return (nil, pre) }
            return (nil, nil)
        }
        if let wav = kind.0 {
            let plan = headFadePlan(pcmB: wav.pcm, style: wav.style)
            let bSplit = Self.splitPcm(plan.trackB)
            let res = withLock { () -> ([BellbirdCancelToken], UInt64, UInt64)? in
                guard stagedNext?.version == wav.version else { return nil }
                let oldToks = clearLocked(cancelActive: activeArchive?.busy != true)
                hostGeneration &+= 1
                playbackEpoch &+= 1
                seekablePcm = wav.pcm
                isStreamTrack = false
                state = .playing
                meta = TrackMeta(segId: wav.segId, title: wav.title, subtitle: wav.subtitle, durationMs: Self.framesToMs(plan.trackB.count / Self.frameBytes))
                tailPcm = bSplit.tail
                phase = bSplit.hasTail ? .wavBody : .wavTail
                producerFinished = !bSplit.hasTail
                inFlight = Self.chunks(bSplit.body.count)
                return (oldToks, hostGeneration, playbackEpoch)
            }
            guard let (oldToks, newGen, newEpoch) = res else { return false }
            oldToks.forEach { $0.cancel() }
            stopPortIfCurrent(newGen)
            syncNowPlaying(TrackMeta(segId: wav.segId, title: wav.title, subtitle: wav.subtitle, durationMs: Self.framesToMs(wav.pcm.count / Self.frameBytes)), isPlaying: true)
            emit(.stagedTrackActivated(segmentId: wav.segId, url: wav.url, transitionStyle: wav.style), generation: newGen)
            emit(.stateChanged(.playing, segmentId: wav.segId), generation: newGen)
            scheduleSlices([OutputSlice(data: bSplit.body, hostGen: newGen, epoch: newEpoch, segId: wav.segId, isStream: false, lastConsumed: bSplit.hasTail)])
            return true
        }
        if let pre = kind.1 {
            return promotePrebuffer(pre, tailA: Data(), naturalRelay: false, prevSeg: "")
        }
        return false
    }

    public func pause() { applyPause(byInterruption: false) }

    public func resume() {
        let snap = withLock { () -> (TrackMeta, Int?, Data?, UInt64, UInt64, Bool, Bool)? in
            guard state == .paused else { return nil }
            state = .playing
            pausedByInterruption = false
            if let off = pausedSeekOff {
                pausedSeekOff = nil
                playbackEpoch &+= 1
                inFlight = 0
                let atEnd = off >= (seekablePcm?.count ?? 0)
                producerFinished = atEnd
                phase = atEnd ? .wavTail : .wavBody
                pendingRelay = false
                pendingBodyFrames = 0
                return (meta, off, seekablePcm, hostGeneration, playbackEpoch, false, false)
            }
            let drive = pendingRelay
            pendingRelay = false
            let tailRelay = producerFinished && inFlight == 0 && phase != .wavBody && hasStagedLocked
            return (meta, nil, nil, hostGeneration, playbackEpoch, drive || tailRelay, tailRelay || phase != .wavBody)
        }
        guard let (m, off, pcm, gen, epoch, shouldDrive, tailEnded) = snap else { return }
        if let off, let pcm, let seg = m.segId {
            startFromOffset(pcm, offset: off, gen: gen, epoch: epoch, seg: seg, meta: m, emitPlaying: true)
            return
        }
        do { try onOutputQueue { try outputPort.resume() } }
        catch {
            resetState(to: .error, seg: m.segId, error: String(describing: error), gen: gen, epoch: epoch)
            return
        }
        syncNowPlaying(m, isPlaying: true)
        emit(.stateChanged(.playing, segmentId: m.segId), guardGen: gen)
        if shouldDrive { driveRelay(gen: gen, epoch: epoch, tailEnded: tailEnded) }
    }

    public func seek(ms: Int) {
        let snap = withLock { () -> (Data, String, TrackMeta, UInt64, UInt64, Int, Bool)? in
            guard let pcm = seekablePcm, let seg = meta.segId, state == .playing || state == .paused else { return nil }
            let dur = Self.framesToMs(pcm.count / Self.frameBytes), clamped = min(max(0, ms), dur)
            let off = min(pcm.count, Int((Int64(clamped) * Int64(Self.sampleRate)) / 1000) * Self.frameBytes) & ~(Self.frameBytes - 1)
            playbackEpoch &+= 1
            tailPcm = nil
            pendingRelay = false
            pendingBodyFrames = 0
            playedFrames = off / Self.frameBytes
            inFlight = 0
            meta.elapsedMs = Self.framesToMs(playedFrames)
            meta.durationMs = dur
            let paused = state == .paused
            pausedSeekOff = paused ? off : nil
            producerFinished = off >= pcm.count
            return (pcm, seg, meta, hostGeneration, playbackEpoch, off, paused)
        }
        guard let (pcm, seg, m, gen, epoch, off, paused) = snap else { return }
        emit(.position(segmentId: seg, elapsedMs: m.elapsedMs, durationMs: m.durationMs), guardGen: gen)
        if paused {
            onOutputQueue { outputPort.stop() }
            syncNowPlaying(m, isPlaying: false)
            return
        }
        startFromOffset(pcm, offset: off, gen: gen, epoch: epoch, seg: seg, meta: m)
    }

    public func stop() { resetState(to: .idle) }
    public func resetEngine() throws {
        resetState(to: .idle)
        try engine.resetEngine()
    }

    @discardableResult
    public func renderToWav(requestJson: String, outUrl: URL, cancelToken: BellbirdCancelToken? = nil, onProgress: (@Sendable (MusicProgressSnapshot) -> Void)? = nil) throws -> MusicRenderOutcome {
        let out = try engine.renderToWav(requestJson: requestJson, outWavPath: outUrl.path, cancelToken: cancelToken, onProgress: onProgress)
        emit(.renderedToWav(outUrl: outUrl, outcome: out))
        return out
    }

    public func renderToWavAsync(requestJson: String, outUrl: URL, cancelToken: BellbirdCancelToken? = nil, onProgress: (@Sendable (MusicProgressSnapshot) -> Void)? = nil, completion: (@Sendable (Result<MusicRenderOutcome, Error>) -> Void)? = nil) {
        renderQueue.async { [weak self] in
            guard let self else { return }
            let result = Result { try self.renderToWav(requestJson: requestJson, outUrl: outUrl, cancelToken: cancelToken, onProgress: onProgress) }
            if case .failure(let err) = result { self.emit(.failed(segmentId: nil, message: String(describing: err))) }
            completion?(result)
        }
    }

    private func beginTrack(_ target: MusicPlaybackState, meta m: TrackMeta, isStream: Bool, token: BellbirdCancelToken? = nil, savePath: String? = nil, pcm: Data? = nil) -> (UInt64, UInt64) {
        let (oldToks, gen, epoch) = withLock { () -> ([BellbirdCancelToken], UInt64, UInt64) in
            let prev = clearLocked()
            hostGeneration &+= 1
            playbackEpoch &+= 1
            archiveEpoch &+= 1
            activeToken = token
            if let savePath, !savePath.isEmpty, let token, let seg = m.segId {
                activeArchive = ArchiveState(segId: seg, path: savePath, hostGen: hostGeneration, archiveEpoch: archiveEpoch, token: token)
            }
            seekablePcm = pcm
            isStreamTrack = isStream
            phase = isStream ? .streaming : .done
            state = target
            pausedByInterruption = false
            meta = m
            return (prev, hostGeneration, playbackEpoch)
        }
        oldToks.forEach { $0.cancel() }
        stopPortIfCurrent(gen)
        if withLock({ hostGeneration == gen }) {
            syncNowPlaying(m, isPlaying: target == .playing)
            emit(.stateChanged(target, segmentId: m.segId), generation: gen)
        }
        return (gen, epoch)
    }

    private func startFromOffset(_ pcm: Data, offset: Int, gen: UInt64, epoch: UInt64, seg: String, meta m: TrackMeta, emitPlaying: Bool = false) {
        onOutputQueue { outputPort.stop() }
        if offset >= pcm.count {
            finishTrack(gen: gen, epoch: epoch, seg: seg)
            return
        }
        syncNowPlaying(m, isPlaying: true)
        if emitPlaying { emit(.stateChanged(.playing, segmentId: seg), guardGen: gen) }
        scheduleSplit(pcm, offset: offset, gen: gen, epoch: epoch, seg: seg)
    }

    private func startProgressTimer(token: BellbirdCancelToken, closed: LockedFlag, poll: @escaping @Sendable () -> Void) -> DispatchSourceTimer {
        let timer = DispatchSource.makeTimerSource(queue: progressPollQueue)
        timer.schedule(deadline: .now(), repeating: .milliseconds(150), leeway: .milliseconds(50))
        timer.setEventHandler { if !closed.value && !token.isCancelled { poll() } }
        timer.resume()
        return timer
    }

    private func stopProgressTimer(_ timer: DispatchSourceTimer, closed: LockedFlag) {
        closed.set()
        timer.cancel()
        progressPollQueue.sync {}
    }

    private func runStream(_ requestJson: String, seg: String, fade: UInt32, gen: UInt64, epoch: UInt64, token: BellbirdCancelToken) {
        guard isStreamActive(gen: gen, token: token) else { return }
        if let g = runStreamLoop(requestJson, seg: seg, fade: fade, gen: gen, epoch: epoch, token: token), withLock({ hostGeneration == g }) {
            emit(.streamProducerFinished(segmentId: seg), guardGen: g)
        }
    }

    private func runStreamLoop(_ requestJson: String, seg: String, fade: UInt32, gen: UInt64, epoch: UInt64, token: BellbirdCancelToken) -> UInt64? {
        let stream: any BellbirdMusicStreamProtocol
        do { stream = try engine.openMusicStream(requestJson: requestJson, cancelToken: token) }
        catch {
            handleStreamError(error, seg: seg, gen: gen, token: token)
            return nil
        }
        defer { stream.close() }
        let engGen = engine.currentGeneration()
        let bound = withLock { () -> Bool in
            guard hostGeneration == gen, !token.isCancelled else { return false }
            if var a = activeArchive, a.hostGen == gen {
                a.engineGen = engGen
                activeArchive = a
            }
            return true
        }
        guard bound else {
            if token.isCancelled { resetState(to: .idle, gen: gen) }
            return nil
        }
        let tracker = ProgressTracker(), closed = LockedFlag(), alignFetched = LockedFlag()
        let maybeFetchAlign: @Sendable (MusicProgressSnapshot) -> Void = { [weak self] prog in
            guard let self, !alignFetched.value, prog.hasLyricAlignment,
                  self.isStreamActive(gen: gen, token: token),
                  alignFetched.tryClaim() else { return }
            guard let json = try? stream.lyricAlignmentJson(),
                  let payload = try? LyricTimingPayload.decode(from: json),
                  self.isStreamActive(gen: gen, token: token) else { return }
            self.emit(.lyricAlignment(segmentId: seg, payload), guardGen: gen)
        }
        let timer = startProgressTimer(token: token, closed: closed) { [weak self] in
            guard let self, self.isStreamActive(gen: gen, token: token), let prog = try? stream.progress() else { return }
            maybeFetchAlign(prog)
            if self.isStreamActive(gen: gen, token: token), tracker.accept(prog) {
                self.emit(.progress(segmentId: seg, prog), guardGen: gen)
            }
        }
        defer { stopProgressTimer(timer, closed: closed) }
        var fadeCursor: UInt32 = 0, totalFrames = 0, full = Data(), hold = Data(), overflow = false
        while isStreamActive(gen: gen, token: token) {
            let chunk: MusicPcmChunk
            do { chunk = try stream.readPcm(maxBytes: Self.streamChunkBytes) }
            catch {
                handleStreamError(error, seg: seg, gen: gen, token: token)
                return nil
            }
            if let prog = isStreamActive(gen: gen, token: token) ? (try? stream.progress()) : nil {
                maybeFetchAlign(prog)
                if tracker.accept(prog) {
                    emit(.progress(segmentId: seg, prog), guardGen: gen)
                }
            }
            guard isStreamActive(gen: gen, token: token) else {
                if token.isCancelled { resetState(to: .idle, gen: gen) }
                return nil
            }
            let raw = Data(chunk.data.prefix(chunk.data.count & ~(Self.frameBytes - 1)))
            totalFrames += raw.count / Self.frameBytes
            if !raw.isEmpty {
                hold.append(raw)
                if !overflow {
                    if full.count + raw.count <= Self.maxStreamArchiveBytes { full.append(raw) }
                    else {
                        overflow = true
                        full = Data()
                    }
                }
            }
            if !chunk.isFinal {
                guard hold.count > Self.streamTailHoldBytes else { continue }
                let n = (hold.count - Self.streamTailHoldBytes) & ~(Self.frameBytes - 1)
                guard n > 0 else { continue }
                var play = Data(hold.prefix(n))
                hold = Data(hold.dropFirst(n))
                if fadeCursor < fade {
                    prepareFadeIn(&play, start: fadeCursor, total: fade)
                    fadeCursor &+= UInt32(play.count / Self.frameBytes)
                }
                let step = withLock { () -> (Bool, Bool, Bool, TrackMeta) in
                    guard hostGeneration == gen, playbackEpoch == epoch else { return (false, false, false, meta) }
                    inFlight += 1
                    let shouldPlay = state == .generating
                    if shouldPlay { state = .playing }
                    return (true, shouldPlay, state == .paused, meta)
                }
                guard step.0 else { return nil }
                if step.1 {
                    syncNowPlaying(step.3, isPlaying: true)
                    emit(.stateChanged(.playing, segmentId: seg), generation: gen)
                }
                if !scheduleSlices([OutputSlice(data: play, hostGen: gen, epoch: epoch, segId: seg, isStream: true, single: true)], pauseFirst: step.2) { return nil }
                continue
            }
            if !hold.isEmpty, fadeCursor < fade { prepareFadeIn(&hold, start: fadeCursor, total: fade) }
            let split = hold.isEmpty ? nil : Self.splitPcm(hold)
            let eofPcm = (!overflow && !full.isEmpty) ? full : nil
            let dur = Self.framesToMs(totalFrames)
            let fin = withLock { () -> (Bool, Bool, Bool, Bool, Bool, Data?, TrackMeta)? in
                guard hostGeneration == gen, playbackEpoch == epoch else { return nil }
                meta.durationMs = dur
                if let eofPcm { seekablePcm = eofPcm }
                if var a = activeArchive, a.hostGen == gen {
                    a.eof = true
                    a.totalFrames = totalFrames
                    if let eofPcm { a.pcm = eofPcm }
                    activeArchive = a
                }
                let emitPlay = !hold.isEmpty && state == .generating
                if emitPlay { state = .playing }
                if hasStagedLocked {
                    tailPcm = hold
                    phase = .wavBody
                    producerFinished = true
                    return (emitPlay, state == .paused, inFlight == 0, inFlight > 0, eofPcm != nil && activeArchive?.hostGen == gen, nil, meta)
                }
                if let s = split {
                    tailPcm = s.tail
                    phase = s.hasTail ? .wavBody : .wavTail
                    producerFinished = !s.hasTail
                    pendingBodyFrames = 0
                    pendingRelay = false
                    inFlight += Self.chunks(s.body.count)
                    return (emitPlay, state == .paused, false, false, eofPcm != nil && activeArchive?.hostGen == gen, s.body, meta)
                }
                producerFinished = true
                return (emitPlay, state == .paused, false, false, eofPcm != nil && activeArchive?.hostGen == gen, nil, meta)
            }
            guard let (emitPlay, pausedNow, relayAtEof, deferRelay, archNow, eofBody, finalMeta) = fin else { return nil }
            if emitPlay { emit(.stateChanged(.playing, segmentId: seg), generation: gen) }
            if let body = eofBody, !body.isEmpty,
               !scheduleSlices([OutputSlice(data: body, hostGen: gen, epoch: epoch, segId: seg, isStream: true, lastConsumed: split?.hasTail ?? false)], pauseFirst: pausedNow) { return nil }
            syncNowPlaying(finalMeta, isPlaying: !pausedNow)
            if archNow { evaluateArchive(gen: gen, engGen: engGen) }
            if relayAtEof { driveRelay(gen: gen, epoch: epoch) }
            else if !deferRelay && eofBody == nil && withLock({ inFlight == 0 && hostGeneration == gen && playbackEpoch == epoch }) { finishTrack(gen: gen, epoch: epoch, seg: seg) }
            return gen
        }
        if token.isCancelled { resetState(to: .idle, gen: gen) }
        return nil
    }

    private enum PrebufferStep {
        case stop, cont
        case playChunk(Data, fadeCursor: UInt32, gen: UInt64, epoch: UInt64, emitPlay: Bool, pauseFirst: Bool, meta: TrackMeta)
        case eof(hold: Data, fadeCursor: UInt32, gen: UInt64, epoch: UInt64, engGen: UInt64?, emitPlay: Bool, pauseFirst: Bool, relayAtEof: Bool, deferRelay: Bool, archNow: Bool, body: Data?, hasTail: Bool, meta: TrackMeta)
    }

    private func isPrebufferActive(_ pre: PrebufferStream) -> Bool {
        withLock { !pre.token.isCancelled && (pre.promotedGen.map { hostGeneration == $0 } ?? (stagedStream?.version == pre.version)) }
    }

    private func runPrebufferStream(requestJson: String, pre: PrebufferStream) {
        guard isPrebufferActive(pre) else { return }
        var finishedGen: UInt64?
        do {
            let stream: any BellbirdMusicStreamProtocol
            do { stream = try engine.openMusicStream(requestJson: requestJson, cancelToken: pre.token) }
            catch {
                handlePrebufferError(error, pre: pre)
                return
            }
            defer { stream.close() }
            let engGen = engine.currentGeneration()
            let bound = withLock { () -> Bool in
                guard !pre.token.isCancelled else { return false }
                if let pGen = pre.promotedGen {
                    guard hostGeneration == pGen else { return false }
                    pre.engineGen = engGen
                    if var a = activeArchive, a.hostGen == pGen {
                        a.engineGen = engGen
                        activeArchive = a
                    }
                    return true
                }
                guard stagedStream?.version == pre.version else { return false }
                pre.engineGen = engGen
                return true
            }
            guard bound else { return }
            let tracker = ProgressTracker(), closed = LockedFlag()
            let maybeFetchAlign: @Sendable (MusicProgressSnapshot) -> Void = { [weak self] prog in
                guard let self, !pre.alignClaimed.value, prog.hasLyricAlignment,
                      self.isPrebufferActive(pre),
                      pre.alignClaimed.tryClaim() else { return }
                guard let json = try? stream.lyricAlignmentJson(),
                      let payload = try? LyricTimingPayload.decode(from: json) else { return }
                let emitGen = self.withLock { () -> (Bool, UInt64?) in
                    guard !pre.token.isCancelled, !pre.alignEmitted else { return (false, nil) }
                    if let pGen = pre.promotedGen {
                        guard self.hostGeneration == pGen else { return (false, nil) }
                        pre.alignEmitted = true
                        return (true, pGen)
                    }
                    guard self.stagedStream?.version == pre.version else { return (false, nil) }
                    pre.alignEmitted = true
                    return (true, nil)
                }
                if emitGen.0 {
                    self.emit(.lyricAlignment(segmentId: pre.segId, payload), guardGen: emitGen.1, guardPrebuffer: pre)
                }
            }
            let reportProg: @Sendable (MusicProgressSnapshot) -> Void = { [weak self] prog in
                guard let self else { return }
                maybeFetchAlign(prog)
                let emitGen = self.withLock { () -> UInt64? in
                    guard !pre.token.isCancelled else { return nil }
                    if let pGen = pre.promotedGen {
                        guard self.hostGeneration == pGen else { return nil }
                        pre.lastProgress = prog
                        return pre.handoffDone ? pGen : nil
                    }
                    guard self.stagedStream?.version == pre.version else { return nil }
                    pre.lastProgress = prog
                    return nil
                }
                if let emitGen, tracker.accept(prog) {
                    self.emit(.progress(segmentId: pre.segId, prog), guardGen: emitGen)
                }
            }
            let timer = startProgressTimer(token: pre.token, closed: closed) { [weak self] in
                guard let self, self.isPrebufferActive(pre), let prog = try? stream.progress() else { return }
                reportProg(prog)
            }
            defer { stopProgressTimer(timer, closed: closed) }
            let fade = Self.headFade(pre.style)
            while isPrebufferActive(pre) {
                let chunk: MusicPcmChunk
                do { chunk = try stream.readPcm(maxBytes: Self.streamChunkBytes) }
                catch {
                    handlePrebufferError(error, pre: pre)
                    return
                }
                if let prog = try? stream.progress() { reportProg(prog) }
                let raw = Data(chunk.data.prefix(chunk.data.count & ~(Self.frameBytes - 1)))
                let step = withLock { () -> PrebufferStep in
                    guard !pre.token.isCancelled else { return .stop }
                    let isPromoted = pre.promotedGen != nil
                    if isPromoted {
                        guard let g = pre.promotedGen, hostGeneration == g else { return .stop }
                    } else {
                        guard stagedStream?.version == pre.version else { return .stop }
                    }
                    if !raw.isEmpty {
                        pre.bufferedPcm.append(raw)
                        pre.totalFrames += raw.count / Self.frameBytes
                        if !pre.overflow {
                            if pre.fullPcm.count + raw.count <= Self.maxStreamArchiveBytes { pre.fullPcm.append(raw) }
                            else {
                                pre.overflow = true
                                pre.fullPcm = Data()
                            }
                        }
                    }
                    guard let pGen = pre.promotedGen, let pEpoch = pre.promotedEpoch else {
                        if chunk.isFinal {
                            pre.eof = true
                            return .stop
                        }
                        return .cont
                    }
                    guard pre.handoffDone else {
                        if chunk.isFinal {
                            pre.eof = true
                            return .stop
                        }
                        return .cont
                    }
                    guard hostGeneration == pGen, playbackEpoch == pEpoch else { return .stop }
                    return self.consumePrebufferLocked(pre, isFinal: chunk.isFinal, pGen: pGen, pEpoch: pEpoch)
                }
                if case .stop = step { return }
                if case .cont = step { continue }
                if let doneGen = executePrebufferStep(step, pre: pre, fade: fade) {
                    finishedGen = doneGen
                    break
                }
            }
            if finishedGen == nil, pre.token.isCancelled, let pGen = pre.promotedGen {
                resetState(to: .idle, gen: pGen)
            }
        }
        if let g = finishedGen, withLock({ hostGeneration == g }) {
            emit(.streamProducerFinished(segmentId: pre.segId), guardGen: g)
        }
    }

    private func consumePrebufferLocked(_ pre: PrebufferStream, isFinal: Bool, pGen: UInt64, pEpoch: UInt64) -> PrebufferStep {
        if !isFinal {
            guard pre.bufferedPcm.count > Self.streamTailHoldBytes else { return .cont }
            let n = (pre.bufferedPcm.count - Self.streamTailHoldBytes) & ~(Self.frameBytes - 1)
            guard n > 0 else { return .cont }
            let play = Data(pre.bufferedPcm.prefix(n))
            pre.bufferedPcm = Data(pre.bufferedPcm.dropFirst(n))
            let fc = pre.fadeCursor
            pre.fadeCursor &+= UInt32(play.count / Self.frameBytes)
            inFlight += Self.chunks(play.count)
            let emitPlay = state == .generating
            if emitPlay { state = .playing }
            return .playChunk(play, fadeCursor: fc, gen: pGen, epoch: pEpoch, emitPlay: emitPlay, pauseFirst: state == .paused, meta: meta)
        }
        pre.eof = true
        let hold = pre.bufferedPcm
        pre.bufferedPcm = Data()
        let fc = pre.fadeCursor
        pre.fadeCursor &+= UInt32(hold.count / Self.frameBytes)
        let eofPcm = (!pre.overflow && !pre.fullPcm.isEmpty) ? pre.fullPcm : nil
        meta.durationMs = Self.framesToMs(pre.totalFrames)
        if let eofPcm { seekablePcm = eofPcm }
        if var a = activeArchive, a.hostGen == pGen {
            a.eof = true
            a.totalFrames = pre.totalFrames
            if let eofPcm { a.pcm = eofPcm }
            activeArchive = a
        }
        let emitPlay = !hold.isEmpty && state == .generating
        if emitPlay { state = .playing }
        if hasStagedLocked {
            tailPcm = hold
            phase = .wavBody
            producerFinished = true
            return .eof(hold: hold, fadeCursor: fc, gen: pGen, epoch: pEpoch, engGen: pre.engineGen, emitPlay: emitPlay, pauseFirst: state == .paused, relayAtEof: inFlight == 0, deferRelay: inFlight > 0, archNow: eofPcm != nil && activeArchive?.hostGen == pGen, body: nil, hasTail: false, meta: meta)
        }
        if !hold.isEmpty {
            let s = Self.splitPcm(hold)
            tailPcm = s.tail
            phase = s.hasTail ? .wavBody : .wavTail
            producerFinished = !s.hasTail
            pendingBodyFrames = 0
            pendingRelay = false
            inFlight += Self.chunks(s.body.count)
            return .eof(hold: hold, fadeCursor: fc, gen: pGen, epoch: pEpoch, engGen: pre.engineGen, emitPlay: emitPlay, pauseFirst: state == .paused, relayAtEof: false, deferRelay: false, archNow: eofPcm != nil && activeArchive?.hostGen == pGen, body: s.body, hasTail: s.hasTail, meta: meta)
        }
        producerFinished = true
        return .eof(hold: Data(), fadeCursor: fc, gen: pGen, epoch: pEpoch, engGen: pre.engineGen, emitPlay: emitPlay, pauseFirst: state == .paused, relayAtEof: false, deferRelay: false, archNow: eofPcm != nil && activeArchive?.hostGen == pGen, body: nil, hasTail: false, meta: meta)
    }

    private func executePrebufferStep(_ step: PrebufferStep, pre: PrebufferStream, fade: UInt32) -> UInt64? {
        switch step {
        case .stop, .cont: return nil
        case .playChunk(var play, let fc, let pGen, let pEpoch, let emitPlay, let pauseFirst, let m):
            if fc < fade { prepareFadeIn(&play, start: fc, total: fade) }
            if emitPlay {
                syncNowPlaying(m, isPlaying: true)
                emit(.stateChanged(.playing, segmentId: pre.segId), generation: pGen)
            }
            _ = scheduleSlices([OutputSlice(data: play, hostGen: pGen, epoch: pEpoch, segId: pre.segId, isStream: true, single: false)], pauseFirst: pauseFirst)
            return nil
        case .eof(_, let fc, let pGen, let pEpoch, let eGen, let emitPlay, let pauseFirst, let relayAtEof, let deferRelay, let archNow, var body, let hasTail, let finalMeta):
            if emitPlay { emit(.stateChanged(.playing, segmentId: pre.segId), generation: pGen) }
            if var b = body, !b.isEmpty {
                if fc < fade { prepareFadeIn(&b, start: fc, total: fade) }
                body = b
                if !scheduleSlices([OutputSlice(data: b, hostGen: pGen, epoch: pEpoch, segId: pre.segId, isStream: true, lastConsumed: hasTail)], pauseFirst: pauseFirst) { return nil }
            }
            syncNowPlaying(finalMeta, isPlaying: !pauseFirst)
            if archNow, let eGen { evaluateArchive(gen: pGen, engGen: eGen) }
            if relayAtEof { driveRelay(gen: pGen, epoch: pEpoch) }
            else if !deferRelay && body == nil && withLock({ inFlight == 0 && hostGeneration == pGen && playbackEpoch == pEpoch }) { finishTrack(gen: pGen, epoch: pEpoch, seg: pre.segId) }
            return pGen
        }
    }

    private func scheduleSplit(_ pcm: Data, offset: Int, gen: UInt64, epoch: UInt64, seg: String) {
        guard offset < pcm.count else { return }
        let s = Self.splitPcm(offset == 0 ? pcm : Data(pcm[offset..<pcm.count]))
        let isStream = withLock { () -> Bool? in
            guard hostGeneration == gen, playbackEpoch == epoch else { return nil }
            tailPcm = s.tail
            phase = s.hasTail ? .wavBody : .wavTail
            producerFinished = !s.hasTail
            pendingBodyFrames = 0
            pendingRelay = false
            inFlight = Self.chunks(s.body.count)
            return isStreamTrack
        }
        if let isStream { scheduleSlices([OutputSlice(data: s.body, hostGen: gen, epoch: epoch, segId: seg, isStream: isStream, lastConsumed: s.hasTail)]) }
    }

    @discardableResult
    private func scheduleSlices(_ slices: [OutputSlice], pauseFirst: Bool = false) -> Bool {
        let ctrlQ = controlQueue
        var failure: (err: any Error, gen: UInt64, ep: UInt64, seg: String)?
        onOutputQueue {
            var didPause = false
            for slice in slices where !slice.data.isEmpty {
                guard withLock({ hostGeneration == slice.hostGen && playbackEpoch == slice.epoch }) else { return }
                if pauseFirst && !didPause {
                    outputPort.pause()
                    didPause = true
                }
                var off = 0
                while off < slice.data.count {
                    let end = slice.single ? slice.data.count : min(off + Self.streamChunkBytes, slice.data.count)
                    let chunk = (off == 0 && end == slice.data.count) ? slice.data : Data(slice.data[off..<end])
                    let consumed = end == slice.data.count && slice.lastConsumed
                    let frames = (consumed || slice.counts) ? (chunk.count / Self.frameBytes) : 0
                    let retiringFrames = (slice.retiringArchiveGen != nil) ? (chunk.count / Self.frameBytes) : 0
                    let g = slice.hostGen, ep = slice.epoch, isSt = slice.isStream, rg = slice.retiringArchiveGen
                    off = end
                    let cb: @Sendable () -> Void
                    if consumed { cb = { [weak self] in self?.onConsumed(gen: g, epoch: ep, frames: frames) } }
                    else { cb = { [weak self] in self?.onPlayed(gen: g, epoch: ep, frames: frames, isStream: isSt, retiringGen: rg, retiringFrames: retiringFrames) } }
                    do { try outputPort.schedulePcm16(chunk, callbackMode: consumed ? .consumed : .playedBack) { ctrlQ.async { cb() } } }
                    catch {
                        failure = (error, g, ep, slice.segId)
                        return
                    }
                }
            }
        }
        if let f = failure {
            resetState(to: .error, seg: f.seg, error: String(describing: f.err), gen: f.gen, epoch: f.ep)
            return false
        }
        return true
    }

    private func onConsumed(gen: UInt64, epoch: UInt64, frames: Int) {
        let drive = withLock { () -> Bool in
            guard hostGeneration == gen, playbackEpoch == epoch else { return false }
            if inFlight > 0 { inFlight -= 1 }
            pendingBodyFrames += frames
            guard inFlight == 0, phase == .wavBody else { return false }
            if state == .paused {
                pendingRelay = true
                return false
            }
            return true
        }
        if drive { driveRelay(gen: gen, epoch: epoch) }
    }

    private func onPlayed(gen: UInt64, epoch: UInt64, frames: Int, isStream: Bool, retiringGen: UInt64? = nil, retiringFrames: Int = 0) {
        var pos: (String, Int, Int)?, archEg: UInt64?, retiringArch: (ArchiveState, UInt64)?, drive = false, tailEnd = false, doneSeg: String?
        withLock {
            guard hostGeneration == gen, playbackEpoch == epoch else { return }
            if inFlight > 0 { inFlight -= 1 }
            if let rg = retiringGen, var r = retiringArchive, r.state.hostGen == rg {
                let cred = retiringFrames + r.pendingBodyFrames
                r.pendingBodyFrames = 0
                if cred > 0 { r.state.playedFrames += cred }
                retiringArchive = r
                if Self.isArchiveEligible(r.state), let eg = r.state.engineGen {
                    r.state.busy = true
                    retiringArchive = r
                    retiringArch = (r.state, eg)
                }
            }
            var audible = frames
            if phase == .wavTail && frames > 0 && pendingBodyFrames > 0 {
                audible += pendingBodyFrames
                pendingBodyFrames = 0
            }
            if audible > 0 {
                playedFrames += audible
                meta.elapsedMs = Self.framesToMs(playedFrames)
                if isStream, var a = activeArchive, a.hostGen == gen {
                    a.playedFrames += audible
                    activeArchive = a
                    if a.eof && !a.busy, let eg = a.engineGen { archEg = eg }
                }
                if let seg = meta.segId { pos = (seg, meta.elapsedMs, meta.durationMs) }
            }
            if inFlight == 0 {
                if phase == .wavBody { if state == .paused { pendingRelay = true } else { drive = true } }
                else if producerFinished {
                    if hasStagedLocked {
                        if state == .paused {
                            pendingRelay = true
                        } else {
                            drive = true
                            tailEnd = true
                        }
                    }
                    else { doneSeg = meta.segId }
                }
            }
        }
        if let p = pos { emit(.position(segmentId: p.0, elapsedMs: p.1, durationMs: p.2), generation: gen) }
        if let ra = retiringArch { dispatchArchive(ra.0, engGen: ra.1) }
        if let eg = archEg { evaluateArchive(gen: gen, engGen: eg) }
        if drive { driveRelay(gen: gen, epoch: epoch, tailEnded: tailEnd) } else if let s = doneSeg { finishTrack(gen: gen, epoch: epoch, seg: s) }
    }

    private func relayPhaseOk(_ tailEnded: Bool) -> Bool {
        tailEnded ? (phase != .wavBody && producerFinished && inFlight == 0) : (phase == .wavBody)
    }

    private func driveRelay(gen: UInt64, epoch: UInt64, tailEnded: Bool = false) {
        while true {
            let next = withLock { () -> (Data, StagedTrack?, PrebufferStream?, String, Bool) in
                guard hostGeneration == gen, playbackEpoch == epoch, relayPhaseOk(tailEnded) else { return (Data(), nil, nil, "", false) }
                if state == .paused {
                    pendingRelay = true
                    return (Data(), nil, nil, "", false)
                }
                let seg = meta.segId ?? ""
                if let c = stagedNext {
                    return (tailEnded ? Data() : (tailPcm ?? Data()), c, nil, seg, true)
                }
                if let p = stagedStream {
                    return (tailEnded ? Data() : (tailPcm ?? Data()), nil, p, seg, true)
                }
                if tailEnded { return (Data(), nil, nil, seg, true) }
                let t = tailPcm ?? Data()
                tailPcm = nil
                pendingRelay = false
                phase = .wavTail
                producerFinished = true
                if !t.isEmpty { inFlight += Self.chunks(t.count) }
                return (t, nil, nil, seg, true)
            }
            guard next.4 else { return }
            if let pre = next.2 {
                if promotePrebuffer(pre, tailA: next.0, naturalRelay: true, prevSeg: next.3, expectedGen: gen, expectedEpoch: epoch, tailEnded: tailEnded) {
                    return
                }
                continue
            }
            guard let cand = next.1 else {
                if next.0.isEmpty {
                    finishTrack(gen: gen, epoch: epoch, seg: next.3)
                    return
                }
                scheduleSlices([OutputSlice(data: next.0, hostGen: gen, epoch: epoch, segId: next.3, isStream: withLock { isStreamTrack })])
                return
            }
            let plan = buildTransition(tailA: next.0, pcmB: cand.pcm, style: cand.style)
            let bSplit = Self.splitTransition(plan)
            var slices: [OutputSlice] = []
            let res = withLock { () -> (Int, [BellbirdCancelToken], UInt64, UInt64, UInt64?) in
                guard hostGeneration == gen, playbackEpoch == epoch, relayPhaseOk(tailEnded) else { return (0, [], 0, 0, nil) }
                if state == .paused {
                    pendingRelay = true
                    return (0, [], 0, 0, nil)
                }
                guard stagedNext?.version == cand.version else { return (1, [], 0, 0, nil) }
                let (retiredGen, keepTok, droppedTok) = retireNaturalRelayArchiveLocked(prevGen: gen, hasRetiringSlice: !plan.leadOut.isEmpty || plan.retiringTailBytes > 0)
                var oldToks = clearLocked(cancelActive: !keepTok, clearRetiring: retiredGen == nil)
                if let droppedTok { oldToks.append(droppedTok) }
                hostGeneration &+= 1
                playbackEpoch &+= 1
                seekablePcm = cand.pcm
                isStreamTrack = false
                state = .playing
                meta = TrackMeta(segId: cand.segId, title: cand.title, subtitle: cand.subtitle, durationMs: Self.framesToMs(plan.trackB.count / Self.frameBytes))
                tailPcm = bSplit.tail
                phase = bSplit.hasTail ? .wavBody : .wavTail
                producerFinished = !bSplit.hasTail
                Self.appendTransitionSlices(to: &slices, plan: plan, body: bSplit.body, hostGen: hostGeneration, epoch: playbackEpoch, segId: cand.segId, isStream: false, lastConsumed: bSplit.hasTail, singleBody: false, retiringGen: retiredGen)
                inFlight = Self.sliceChunks(slices)
                return (2, oldToks, hostGeneration, playbackEpoch, retiredGen)
            }
            if res.0 == 0 { return }
            if res.0 == 1 { continue }
            res.1.forEach { $0.cancel() }
            if plan.leadOut.isEmpty && plan.retiringTailBytes == 0, let rg = res.4 { flushRetiringArchiveIfEligible(hostGen: rg) }
            if !next.3.isEmpty { emit(.trackCompleted(segmentId: next.3), generation: gen) }
            syncNowPlaying(TrackMeta(segId: cand.segId, title: cand.title, subtitle: cand.subtitle, durationMs: Self.framesToMs(cand.pcm.count / Self.frameBytes)), isPlaying: true)
            emit(.stagedTrackActivated(segmentId: cand.segId, url: cand.url, transitionStyle: cand.style), generation: res.2)
            emit(.stateChanged(.playing, segmentId: cand.segId), generation: res.2)
            scheduleSlices(slices)
            return
        }
    }

    @discardableResult
    private func promotePrebuffer(_ pre: PrebufferStream, tailA: Data, naturalRelay: Bool, prevSeg: String, expectedGen: UInt64? = nil, expectedEpoch: UInt64? = nil, tailEnded: Bool = false) -> Bool {
        enum Promo {
            case retry, abort, playTailFirst(Data, UInt64, UInt64, String, Bool)
            case branchA(oldToks: [BellbirdCancelToken], newGen: UInt64, newEpoch: UInt64, durMs: Int, fullPcm: Data, eofReady: Bool, retiringGen: UInt64?)
            case branchB(oldToks: [BellbirdCancelToken], newGen: UInt64, newEpoch: UInt64, ready: Data, retiringGen: UInt64?)
            case branchC(oldToks: [BellbirdCancelToken], newGen: UInt64, newEpoch: UInt64, lastProg: MusicProgressSnapshot?, retiringGen: UInt64?)
        }
        let outcome = withLock { () -> Promo in
            if let eg = expectedGen, let ee = expectedEpoch {
                guard hostGeneration == eg, playbackEpoch == ee, relayPhaseOk(tailEnded) else { return .abort }
                if state == .paused {
                    pendingRelay = true
                    return .abort
                }
            }
            guard stagedStream?.version == pre.version else { return .retry }
            if pre.eof {
                let pcm = pre.fullPcm, dur = Self.framesToMs(pre.totalFrames)
                let (oldToks, newGen, newEpoch, retGen) = commitPrebufferPromotionLocked(pre, tailA: tailA, naturalRelay: naturalRelay, expectedGen: expectedGen, hasRetiringSlice: !tailA.isEmpty, state: .playing, durationMs: dur, seekable: (!pre.overflow && !pcm.isEmpty) ? pcm : nil, archiveEof: true, archivePcm: pre.overflow ? Data() : pcm, archiveTotalFrames: pre.totalFrames, handoffDone: true)
                return .branchA(oldToks: oldToks, newGen: newGen, newEpoch: newEpoch, durMs: dur, fullPcm: pcm, eofReady: !pcm.isEmpty, retiringGen: retGen)
            }
            if pre.bufferedPcm.count > Self.streamTailHoldBytes {
                let n = (pre.bufferedPcm.count - Self.streamTailHoldBytes) & ~(Self.frameBytes - 1)
                if n > 0 {
                    let ready = Data(pre.bufferedPcm.prefix(n))
                    pre.bufferedPcm = Data(pre.bufferedPcm.dropFirst(n))
                    let (oldToks, newGen, newEpoch, retGen) = commitPrebufferPromotionLocked(pre, tailA: tailA, naturalRelay: naturalRelay, expectedGen: expectedGen, hasRetiringSlice: !tailA.isEmpty, state: .playing, durationMs: 0, handoffDone: false, fadeCursor: Self.headFade(pre.style))
                    return .branchB(oldToks: oldToks, newGen: newGen, newEpoch: newEpoch, ready: ready, retiringGen: retGen)
                }
            }
            if naturalRelay, !tailEnded, !tailA.isEmpty, let eg = expectedGen, let ee = expectedEpoch {
                tailPcm = nil
                pendingRelay = false
                phase = .wavTail
                producerFinished = true
                inFlight += Self.chunks(tailA.count)
                return .playTailFirst(tailA, eg, ee, prevSeg, isStreamTrack)
            }
            let (oldToks, newGen, newEpoch, retGen) = commitPrebufferPromotionLocked(pre, tailA: tailA, naturalRelay: naturalRelay, expectedGen: expectedGen, hasRetiringSlice: false, state: .generating, durationMs: 0, handoffDone: false)
            return .branchC(oldToks: oldToks, newGen: newGen, newEpoch: newEpoch, lastProg: pre.lastProgress, retiringGen: retGen)
        }
        switch outcome {
        case .retry: return false
        case .abort: return true
        case .playTailFirst(let tail, let eg, let ee, let seg, let isSt):
            scheduleSlices([OutputSlice(data: tail, hostGen: eg, epoch: ee, segId: seg, isStream: isSt)])
            return true
        case .branchA(let oldToks, let newGen, let newEpoch, let durMs, let pcm, let eofReady, let retGen):
            oldToks.forEach { $0.cancel() }
            if !naturalRelay { stopPortIfCurrent(newGen) }
            if naturalRelay && !prevSeg.isEmpty { emit(.trackCompleted(segmentId: prevSeg), generation: expectedGen) }
            let plan = naturalRelay ? buildTransition(tailA: tailA, pcmB: pcm, style: pre.style) : headFadePlan(pcmB: pcm, style: pre.style)
            let bSplit = Self.splitTransition(plan)
            var slices: [OutputSlice] = []
            let valid = withLock { () -> Bool in
                guard hostGeneration == newGen, playbackEpoch == newEpoch else { return false }
                tailPcm = bSplit.tail
                phase = bSplit.hasTail ? .wavBody : .wavTail
                producerFinished = !bSplit.hasTail
                if eofReady {
                    Self.appendTransitionSlices(to: &slices, plan: plan, body: bSplit.body, hostGen: newGen, epoch: newEpoch, segId: pre.segId, isStream: true, lastConsumed: bSplit.hasTail, singleBody: false, retiringGen: retGen)
                    inFlight += Self.sliceChunks(slices)
                }
                return true
            }
            guard valid else { return true }
            if (!eofReady || (plan.leadOut.isEmpty && plan.retiringTailBytes == 0)), let rg = retGen { flushRetiringArchiveIfEligible(hostGen: rg) }
            syncNowPlaying(TrackMeta(segId: pre.segId, title: pre.title, subtitle: pre.subtitle, durationMs: durMs), isPlaying: true)
            emit(.stagedStreamActivated(segmentId: pre.segId, transitionStyle: pre.style), generation: newGen)
            emit(.stateChanged(.playing, segmentId: pre.segId), generation: newGen)
            emit(.streamProducerFinished(segmentId: pre.segId), guardGen: newGen)
            if eofReady {
                scheduleSlices(slices)
            } else {
                finishTrack(gen: newGen, epoch: newEpoch, seg: pre.segId)
            }
            return true
        case .branchB(let oldToks, let newGen, let newEpoch, let ready, let retGen):
            oldToks.forEach { $0.cancel() }
            if !naturalRelay { stopPortIfCurrent(newGen) }
            if naturalRelay && !prevSeg.isEmpty { emit(.trackCompleted(segmentId: prevSeg), generation: expectedGen) }
            let plan = naturalRelay ? buildTransition(tailA: tailA, pcmB: ready, style: pre.style) : headFadePlan(pcmB: ready, style: pre.style)
            var slices: [OutputSlice] = []
            let valid = withLock { () -> Bool in
                guard hostGeneration == newGen, playbackEpoch == newEpoch else { return false }
                Self.appendTransitionSlices(to: &slices, plan: plan, body: plan.trackB, hostGen: newGen, epoch: newEpoch, segId: pre.segId, isStream: true, lastConsumed: false, singleBody: false, retiringGen: retGen)
                inFlight += Self.sliceChunks(slices)
                return true
            }
            guard valid else { return true }
            if plan.leadOut.isEmpty && plan.retiringTailBytes == 0, let rg = retGen { flushRetiringArchiveIfEligible(hostGen: rg) }
            syncNowPlaying(TrackMeta(segId: pre.segId, title: pre.title, subtitle: pre.subtitle, durationMs: 0), isPlaying: true)
            emit(.stagedStreamActivated(segmentId: pre.segId, transitionStyle: pre.style), generation: newGen)
            emit(.stateChanged(.playing, segmentId: pre.segId), generation: newGen)
            scheduleSlices(slices)
            finishPrebufferHandoff(pre, gen: newGen, epoch: newEpoch)
            return true
        case .branchC(let oldToks, let newGen, let newEpoch, let lastProg, let retGen):
            oldToks.forEach { $0.cancel() }
            if !naturalRelay { stopPortIfCurrent(newGen) }
            if naturalRelay && !prevSeg.isEmpty { emit(.trackCompleted(segmentId: prevSeg), generation: expectedGen) }
            if let rg = retGen { flushRetiringArchiveIfEligible(hostGen: rg) }
            syncNowPlaying(TrackMeta(segId: pre.segId, title: pre.title, subtitle: pre.subtitle, durationMs: 0), isPlaying: false)
            emit(.stagedStreamActivated(segmentId: pre.segId, transitionStyle: pre.style), generation: newGen)
            emit(.stateChanged(.generating, segmentId: pre.segId), generation: newGen)
            if let lastProg { emit(.progress(segmentId: pre.segId, lastProg), guardGen: newGen) }
            finishPrebufferHandoff(pre, gen: newGen, epoch: newEpoch)
            return true
        }
    }

    private func finishPrebufferHandoff(_ pre: PrebufferStream, gen: UInt64, epoch: UInt64) {
        let fade = Self.headFade(pre.style)
        while true {
            let step = withLock { () -> PrebufferStep in
                guard pre.promotedGen == gen, hostGeneration == gen, playbackEpoch == epoch, !pre.token.isCancelled else { return .stop }
                if pre.eof {
                    let s = consumePrebufferLocked(pre, isFinal: true, pGen: gen, pEpoch: epoch)
                    pre.handoffDone = true
                    return s
                }
                if pre.bufferedPcm.count > Self.streamTailHoldBytes {
                    let s = consumePrebufferLocked(pre, isFinal: false, pGen: gen, pEpoch: epoch)
                    if case .cont = s {
                        pre.handoffDone = true
                        return .stop
                    }
                    return s
                }
                pre.handoffDone = true
                return .stop
            }
            if case .stop = step { return }
            if case .cont = step { continue }
            if let doneGen = executePrebufferStep(step, pre: pre, fade: fade) {
                if withLock({ hostGeneration == doneGen }) {
                    emit(.streamProducerFinished(segmentId: pre.segId), guardGen: doneGen)
                }
                return
            }
            if case .eof = step { return }
        }
    }

    private func commitPrebufferPromotionLocked(_ pre: PrebufferStream, tailA: Data, naturalRelay: Bool, expectedGen: UInt64?, hasRetiringSlice: Bool, state nextState: MusicPlaybackState, durationMs: Int, seekable: Data? = nil, archiveEof: Bool = false, archivePcm: Data = Data(), archiveTotalFrames: Int = 0, handoffDone: Bool, fadeCursor: UInt32? = nil) -> ([BellbirdCancelToken], UInt64, UInt64, UInt64?) {
        let (retGen, keepTok, dropTok) = naturalRelay ? expectedGen.map { retireNaturalRelayArchiveLocked(prevGen: $0, hasRetiringSlice: hasRetiringSlice) } ?? (nil, activeArchive?.busy == true, nil) : (nil, activeArchive?.busy == true, nil)
        stagedStream = nil
        var oldToks = clearLocked(cancelActive: !keepTok, clearRetiring: retGen == nil)
        if let dropTok { oldToks.append(dropTok) }
        hostGeneration &+= 1
        playbackEpoch &+= 1
        if !naturalRelay { archiveEpoch &+= 1 }
        let newGen = hostGeneration, newEpoch = playbackEpoch
        activeToken = pre.token
        seekablePcm = seekable
        isStreamTrack = true
        phase = .streaming
        producerFinished = false
        state = nextState
        meta = TrackMeta(segId: pre.segId, title: pre.title, subtitle: pre.subtitle, durationMs: durationMs)
        if let savePath = pre.saveWavPath, !savePath.isEmpty {
            activeArchive = ArchiveState(segId: pre.segId, path: savePath, hostGen: newGen, archiveEpoch: archiveEpoch, token: pre.token, engineGen: pre.engineGen, pcm: archivePcm, eof: archiveEof, busy: false, totalFrames: archiveTotalFrames, playedFrames: 0)
        }
        pre.promotedGen = newGen
        pre.promotedEpoch = newEpoch
        pre.handoffDone = handoffDone
        if let fadeCursor { pre.fadeCursor = fadeCursor }
        return (oldToks, newGen, newEpoch, retGen)
    }

    private func retireNaturalRelayArchiveLocked(prevGen: UInt64, hasRetiringSlice: Bool) -> (retiringGen: UInt64?, keepActiveTok: Bool, droppedTok: BellbirdCancelToken?) {
        guard let a = activeArchive, a.hostGen == prevGen else { return (nil, false, nil) }
        if a.busy { return (nil, true, nil) }
        guard a.eof, !a.pcm.isEmpty, !a.token.isCancelled else { return (nil, false, nil) }
        let dropped = retiringArchive?.state.token
        retiringArchive = (a, hasRetiringSlice ? pendingBodyFrames : 0)
        activeArchive = nil
        return (prevGen, true, dropped)
    }

    private static func isArchiveEligible(_ a: ArchiveState) -> Bool {
        a.eof && !a.busy && !a.pcm.isEmpty && !a.token.isCancelled
            && (a.playedFrames >= minArchivePlayedFrames || (a.totalFrames > 0 && a.playedFrames * 2 >= a.totalFrames))
    }

    private func flushRetiringArchiveIfEligible(hostGen: UInt64) {
        let pair = withLock { () -> (ArchiveState, UInt64)? in
            guard var r = retiringArchive, r.state.hostGen == hostGen, !r.state.busy else { return nil }
            guard Self.isArchiveEligible(r.state), let eg = r.state.engineGen else {
                retiringArchive = nil
                return nil
            }
            r.state.busy = true
            retiringArchive = r
            return (r.state, eg)
        }
        if let pair { dispatchArchive(pair.0, engGen: pair.1) }
    }

    private func evaluateArchive(gen: UInt64, engGen: UInt64) {
        let arch = withLock { () -> ArchiveState? in
            guard var a = activeArchive, a.hostGen == gen, a.engineGen == engGen, Self.isArchiveEligible(a) else { return nil }
            a.busy = true
            activeArchive = a
            return a
        }
        guard let a = arch else { return }
        dispatchArchive(a, engGen: engGen)
    }

    private func dispatchArchive(_ a: ArchiveState, engGen: UInt64) {
        let eng = engine
        archiveQueue.async { [weak self] in
            guard let self else { return }
            let valid: () -> Bool = { self.withLock { self.archiveEpoch == a.archiveEpoch } && !a.token.isCancelled && eng.currentGeneration() == engGen }
            let dstUrl = URL(fileURLWithPath: a.path, isDirectory: false)
            let isLink = { (try? dstUrl.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true }
            guard valid(), let h = try? eng.checkPcmHealth(a.pcm), h.isHealthy, valid(), !isLink() else {
                self.withLock {
                    if self.activeArchive?.hostGen == a.hostGen { self.activeArchive = nil }
                    if self.retiringArchive?.state.hostGen == a.hostGen { self.retiringArchive = nil }
                }
                return
            }
            let tmpUrl = dstUrl.deletingLastPathComponent().appendingPathComponent(".bellbird_arch_\(UUID().uuidString).tmp")
            var published = false
            defer {
                if !published { try? FileManager.default.removeItem(at: tmpUrl) }
                self.withLock {
                    if self.activeArchive?.hostGen == a.hostGen { self.activeArchive = nil }
                    if self.retiringArchive?.state.hostGen == a.hostGen { self.retiringArchive = nil }
                }
            }
            do { try eng.writeWavAtomic(path: tmpUrl.path, pcm: a.pcm, sampleRate: Self.sampleRate) }
            catch {
                if valid() { self.emit(.failed(segmentId: a.segId, message: String(describing: error)), guardGen: a.hostGen) }
                return
            }
            guard valid(), !isLink() else { return }
            do {
                if FileManager.default.fileExists(atPath: dstUrl.path) { _ = try FileManager.default.replaceItemAt(dstUrl, withItemAt: tmpUrl) }
                else { try FileManager.default.moveItem(at: tmpUrl, to: dstUrl) }
                published = true
                if valid() { self.emit(.streamArchived(segmentId: a.segId, path: a.path, durationMs: Self.framesToMs(a.totalFrames)), generation: a.hostGen) }
            } catch {
                if valid() { self.emit(.failed(segmentId: a.segId, message: String(describing: error)), guardGen: a.hostGen) }
            }
        }
    }

    private func applyPause(byInterruption: Bool) {
        let snap = withLock { () -> (TrackMeta, UInt64)? in
            guard state == .playing || state == .generating else { return nil }
            state = .paused
            pausedByInterruption = byInterruption
            return (meta, hostGeneration)
        }
        guard let (m, gen) = snap else { return }
        onOutputQueue { outputPort.pause() }
        syncNowPlaying(m, isPlaying: false)
        emit(.stateChanged(.paused, segmentId: m.segId), guardGen: gen)
    }

    private func resetState(to target: MusicPlaybackState, seg: String? = nil, error: String? = nil, gen expectedGen: UInt64? = nil, epoch expectedEp: UInt64? = nil) {
        let res = withLock { () -> ([BellbirdCancelToken], UInt64)? in
            if let eg = expectedGen, hostGeneration != eg { return nil }
            if let ee = expectedEp, playbackEpoch != ee { return nil }
            let toks = clearLocked()
            hostGeneration &+= 1
            playbackEpoch &+= 1
            archiveEpoch &+= 1
            pausedByInterruption = false
            state = target
            if target == .idle { meta.segId = nil }
            return (toks, hostGeneration)
        }
        guard let (oldToks, g) = res else { return }
        oldToks.forEach { $0.cancel() }
        stopPortIfCurrent(g)
        if withLock({ hostGeneration == g }) {
            nowPlayingPort.clearNowPlaying()
            emit(.stateChanged(target, segmentId: target == .idle ? nil : seg), generation: g)
            if let error { emit(.failed(segmentId: seg, message: error), generation: g) }
        }
    }

    private func clearLocked(cancelActive: Bool = true, clearRetiring: Bool = true) -> [BellbirdCancelToken] {
        var toks: [BellbirdCancelToken] = []
        if cancelActive, let tok = activeToken { toks.append(tok) }
        activeToken = nil
        if clearRetiring, let ret = retiringArchive {
            toks.append(ret.state.token)
            retiringArchive = nil
        }
        if let pre = stagedStream { toks.append(pre.token) }
        stagedStream = nil
        stageVer &+= 1
        seekablePcm = nil
        tailPcm = nil
        pausedSeekOff = nil
        activeArchive = nil
        stagedNext = nil
        pendingRelay = false
        pendingBodyFrames = 0
        isStreamTrack = false
        producerFinished = false
        phase = .done
        inFlight = 0
        playedFrames = 0
        return toks
    }

    private func finishTrack(gen: UInt64, epoch: UInt64, seg: String) {
        let done = withLock { () -> Bool in
            guard hostGeneration == gen, playbackEpoch == epoch, phase != .done, producerFinished, inFlight == 0 else { return false }
            phase = .done
            state = .idle
            meta.elapsedMs = meta.durationMs
            isStreamTrack = false
            return true
        }
        if done {
            nowPlayingPort.clearNowPlaying()
            emit(.trackCompleted(segmentId: seg), generation: gen)
            emit(.stateChanged(.idle, segmentId: nil), generation: gen)
        }
    }

    private func handleStreamError(_ err: Error, seg: String, gen: UInt64, token: BellbirdCancelToken) {
        let cancel: Bool = {
            if case BellbirdEngineError.cancelled = err { return true }
            return token.isCancelled
        }()
        resetState(to: cancel ? .idle : .error, seg: cancel ? nil : seg, error: cancel ? nil : String(describing: err), gen: gen)
    }

    private func handlePrebufferError(_ err: Error, pre: PrebufferStream) {
        let pGen = withLock { () -> UInt64? in
            if let g = pre.promotedGen { return g }
            if stagedStream?.version == pre.version { stagedStream = nil }
            return nil
        }
        if let pGen { handleStreamError(err, seg: pre.segId, gen: pGen, token: pre.token) }
    }

    private struct TransitionPlan: Sendable {
        let leadOut: Data
        let gapFrames: Int
        let trackB: Data
        let retiringTailBytes: Int
    }

    private func headFadePlan(pcmB: Data, style: RadioTransitionStyle) -> TransitionPlan {
        var head = pcmB
        prepareFadeIn(&head, start: 0, total: Self.headFade(style))
        return TransitionPlan(leadOut: Data(), gapFrames: 0, trackB: head, retiringTailBytes: 0)
    }

    private func handleInterruption(_ event: AudioInterruptionEvent) {
        switch event {
        case .began: applyPause(byInterruption: true)
        case .routeUnavailable: applyPause(byInterruption: false)
        case .ended(let shouldResume):
            let should = withLock { () -> Bool in
                let ok = shouldResume && pausedByInterruption && state == .paused
                pausedByInterruption = false
                return ok
            }
            if should { resume() }
        }
    }

    private func buildTransition(tailA: Data, pcmB: Data, style: RadioTransitionStyle) -> TransitionPlan {
        if style == .albumBreathingGap {
            var head = pcmB
            prepareFadeIn(&head, start: 0, total: UInt32(Self.albumHeadFadeFrames))
            guard !tailA.isEmpty else { return TransitionPlan(leadOut: Data(), gapFrames: Self.albumGapFrames, trackB: head, retiringTailBytes: 0) }
            var faded = tailA
            prepareFadeOut(&faded, frames: UInt32(min(faded.count / Self.frameBytes, Self.albumTailFadeFrames)))
            return TransitionPlan(leadOut: faded, gapFrames: Self.albumGapFrames, trackB: head, retiringTailBytes: 0)
        }
        let framesA = tailA.count / Self.frameBytes, blend = min(framesA, pcmB.count / Self.frameBytes, Self.harmonicCrossfadeFrames)
        guard blend > 0 else {
            var head = pcmB
            prepareFadeIn(&head, start: 0, total: Self.headFade(style))
            return TransitionPlan(leadOut: Data(), gapFrames: 0, trackB: head, retiringTailBytes: 0)
        }
        let prefix = (framesA - blend) * Self.frameBytes, n = blend * Self.frameBytes, tail = Data(tailA.suffix(n)), head = Data(pcmB.prefix(n))
        let mixed: Data
        do { mixed = try engine.crossfadePcm16(tailA: tail, headB: head, maxFrames: UInt32(blend)) }
        catch BellbirdEngineError.nativeBridgeUnavailable { mixed = Self.swiftCrossfade(tail, head, frames: blend) }
        catch { mixed = head }
        return TransitionPlan(leadOut: prefix > 0 ? Data(tailA.prefix(prefix)) : Data(), gapFrames: 0, trackB: mixed + pcmB.dropFirst(n), retiringTailBytes: mixed.count)
    }

    private static func appendTransitionSlices(to slices: inout [OutputSlice], plan: TransitionPlan, body: Data, hostGen: UInt64, epoch: UInt64, segId: String, isStream: Bool, lastConsumed: Bool, singleBody: Bool, retiringGen: UInt64?) {
        if !plan.leadOut.isEmpty {
            slices.append(OutputSlice(data: plan.leadOut, hostGen: hostGen, epoch: epoch, segId: segId, isStream: isStream, counts: false, retiringArchiveGen: retiringGen))
        }
        if plan.gapFrames > 0 {
            slices.append(OutputSlice(data: Data(count: plan.gapFrames * Self.frameBytes), hostGen: hostGen, epoch: epoch, segId: segId, isStream: isStream, counts: false))
        }
        guard !body.isEmpty else { return }
        if plan.retiringTailBytes > 0 && retiringGen != nil {
            let split = min(plan.retiringTailBytes, body.count)
            let rest = body.count - split
            if split > 0 {
                slices.append(OutputSlice(data: Data(body.prefix(split)), hostGen: hostGen, epoch: epoch, segId: segId, isStream: isStream, lastConsumed: false, counts: true, single: singleBody, retiringArchiveGen: retiringGen))
            }
            if rest > 0 {
                slices.append(OutputSlice(data: Data(body.suffix(rest)), hostGen: hostGen, epoch: epoch, segId: segId, isStream: isStream, lastConsumed: lastConsumed, counts: true, single: singleBody))
            }
        } else {
            slices.append(OutputSlice(data: body, hostGen: hostGen, epoch: epoch, segId: segId, isStream: isStream, lastConsumed: lastConsumed, counts: true, single: singleBody))
        }
    }

    private static func sliceChunks(_ slices: [OutputSlice]) -> Int {
        slices.reduce(0) { $0 + ($1.data.isEmpty ? 0 : ($1.single ? 1 : chunks($1.data.count))) }
    }

    private func prepareFadeIn(_ pcm: inout Data, start: UInt32, total: UInt32) {
        do { try engine.fadeInPcm16(&pcm, startFrame: start, totalFadeFrames: total) }
        catch BellbirdEngineError.nativeBridgeUnavailable { Self.applyGain(&pcm, startFrame: Int(start), total: Int(total), fadeOut: false) }
        catch {}
    }

    private func prepareFadeOut(_ pcm: inout Data, frames: UInt32) {
        do { try engine.fadeOutPcm16(&pcm, fadeFrames: frames) }
        catch BellbirdEngineError.nativeBridgeUnavailable { Self.applyGain(&pcm, startFrame: 0, total: Int(frames), fadeOut: true) }
        catch {}
    }

    private static func loadAndValidateWav(url: URL) throws -> Data {
        guard url.isFileURL else { throw AudioHostError.invalidWavPath(url.absoluteString) }
        let check = URL(fileURLWithPath: url.path, isDirectory: false)
        guard let v = try? check.resourceValues(forKeys: [.isSymbolicLinkKey, .isRegularFileKey, .fileSizeKey]) else { throw AudioHostError.ioFailure("cannot stat \(url.path)") }
        if v.isSymbolicLink == true { throw AudioHostError.symlinkNotAllowed(url.path) }
        guard v.isRegularFile == true else { throw AudioHostError.invalidWavPath(url.path) }
        let size = v.fileSize ?? 0
        guard size >= 44 else { throw AudioHostError.invalidWavFormat("file smaller than 44-byte WAV header") }
        guard size <= maxWavFileBytes else { throw AudioHostError.fileTooLarge(bytes: size, limit: maxWavFileBytes) }
        return try parseStereoPcm16Wav(try Data(contentsOf: check, options: [.mappedIfSafe]))
    }

    static func parseStereoPcm16Wav(_ raw: Data) throws -> Data {
        guard raw.count >= 44, raw.asciiEq(0, "RIFF"), raw.asciiEq(8, "WAVE") else { throw AudioHostError.invalidWavFormat("missing RIFF/WAVE header") }
        var off = 12, fmtOk = false
        while off + 8 <= raw.count {
            let size = Int(raw.u32(off + 4)), start = off + 8
            guard size >= 0, size <= raw.count - start else { throw AudioHostError.invalidWavFormat("chunk exceeds bounds") }
            if raw.asciiEq(off, "fmt ") {
                guard size >= 16, raw.u16(start) == 1, raw.u16(start + 2) == channels, raw.u32(start + 4) == sampleRate,
                      raw.u16(start + 12) == UInt16(frameBytes), raw.u16(start + 14) == bitsPerSample else { throw AudioHostError.invalidWavFormat("expected 48kHz stereo PCM16 LE") }
                fmtOk = true
            } else if raw.asciiEq(off, "data") {
                guard fmtOk, size > 0, size % frameBytes == 0 else { throw AudioHostError.invalidWavFormat("invalid data chunk") }
                return Data(raw[start..<(start + size)])
            }
            off = start + size + (size & 1)
        }
        throw AudioHostError.invalidWavFormat("missing data chunk")
    }

    private static func splitPcm(_ pcm: Data) -> (body: Data, tail: Data?, hasTail: Bool) {
        let len = pcm.count
        let tail = len < 2 * frameBytes ? 0 : (len > tailRetentionBytes ? tailRetentionBytes : (len > streamChunkBytes ? min(tailRetentionBytes, len - streamChunkBytes) & ~(frameBytes - 1) : ((len / frameBytes) / 2) * frameBytes))
        return tail > 0 ? (Data(pcm.prefix(len - tail)), Data(pcm[(len - tail)..<len]), true) : (pcm, nil, false)
    }

    private static func splitTransition(_ plan: TransitionPlan) -> (body: Data, tail: Data?, hasTail: Bool) {
        let normal = splitPcm(plan.trackB)
        guard plan.retiringTailBytes > normal.body.count else { return normal }
        let cut = min(plan.trackB.count, plan.retiringTailBytes)
        let tail = Data(plan.trackB.dropFirst(cut))
        return (Data(plan.trackB.prefix(cut)), tail.isEmpty ? nil : tail, !tail.isEmpty)
    }

    private func emit(_ event: AudioHostEvent, guardGen: UInt64? = nil, generation: UInt64? = nil, guardPrebuffer pre: PrebufferStream? = nil) {
        let (handler, capturedGen) = withLock { (onEvent, hostGeneration) }
        guard let handler else { return }
        let envGen = generation ?? guardGen ?? capturedGen
        eventQueue.async { [weak self] in
            guard let self else { return }
            let seq = self.withLock { () -> UInt64? in
                if let g = guardGen, self.hostGeneration != g { return nil }
                if let pre {
                    guard !pre.token.isCancelled else { return nil }
                    if let pGen = pre.promotedGen {
                        guard self.hostGeneration == pGen else { return nil }
                    } else {
                        guard self.stagedStream?.version == pre.version else { return nil }
                    }
                }
                self.eventSeq &+= 1
                return self.eventSeq
            }
            if let seq { handler(AudioHostEventEnvelope(seq: seq, event: event, generation: envGen)) }
        }
    }

    private func syncNowPlaying(_ m: TrackMeta, isPlaying: Bool) { nowPlayingPort.updateNowPlaying(title: m.title, subtitle: m.subtitle, durationMs: m.durationMs, elapsedMs: m.elapsedMs, isPlaying: isPlaying) }
    private func onOutputQueue<T>(_ body: () throws -> T) rethrows -> T { DispatchQueue.getSpecific(key: Self.outputQueueKey) == true ? try body() : try outputQueue.sync(execute: body) }
    private func isStreamActive(gen: UInt64, token: BellbirdCancelToken) -> Bool { withLock { hostGeneration == gen } && !token.isCancelled }
    private func stopPortIfCurrent(_ gen: UInt64) { onOutputQueue { if withLock({ hostGeneration == gen }) { outputPort.stop() } } }
    private func withLock<T>(_ body: () -> T) -> T {
        stateLock.lock()
        defer { stateLock.unlock() }
        return body()
    }
    private static func chunks(_ n: Int) -> Int { n > 0 ? (n + streamChunkBytes - 1) / streamChunkBytes : 0 }
    private static func headFade(_ style: RadioTransitionStyle) -> UInt32 { UInt32(style == .albumBreathingGap ? albumHeadFadeFrames : harmonicHeadFadeFrames) }
    private static func framesToMs(_ f: Int) -> Int { Int((Int64(max(0, f)) * 1000) / Int64(sampleRate)) }
    private static func clampI16(_ v: Double) -> Int16 { v.isFinite ? Int16(max(Double(Int16.min), min(Double(Int16.max), v.rounded()))) : 0 }

    private static func swiftCrossfade(_ tailA: Data, _ headB: Data, frames: Int) -> Data {
        let n = min(tailA.count / frameBytes, headB.count / frameBytes, frames)
        guard n > 0 else { return Data() }
        var out = Data(count: n * frameBytes)
        let sA = (tailA.count / frameBytes - n) * frameBytes, d = n > 1 ? Double(n - 1) : 1.0
        for i in 0..<n {
            let a = (n > 1 ? Double(i) / d : 0.5) * (.pi / 2.0)
            for ch in 0..<2 {
                let s = i * frameBytes + ch * 2
                out.writeI16(clampI16(Double(tailA.i16(sA + s)) * cos(a) + Double(headB.i16(s)) * sin(a)), at: s)
            }
        }
        return out
    }

    private static func applyGain(_ pcm: inout Data, startFrame: Int, total: Int, fadeOut: Bool) {
        let n = pcm.count / frameBytes, span = fadeOut ? min(total, n) : total
        guard n > 0, span > 0, fadeOut || startFrame < span else { return }
        let startIdx = fadeOut ? n - span : 0, d = span > 1 ? Double(span - 1) : 1.0
        for i in 0..<(fadeOut ? span : n) where fadeOut || startFrame + i < span {
            let t = fadeOut ? (span > 1 ? Double(i) / d : 1.0) : (span > 1 ? Double(startFrame + i) / d : 0.0)
            let k = fadeOut ? cos(t * .pi / 2.0) : sin(t * .pi / 2.0), o = (startIdx + i) * frameBytes
            pcm.writeI16(clampI16(Double(pcm.i16(o)) * k), at: o)
            pcm.writeI16(clampI16(Double(pcm.i16(o + 2)) * k), at: o + 2)
        }
    }
}

private extension Data {
    func asciiEq(_ off: Int, _ s: StaticString) -> Bool {
        off >= 0 && off + s.utf8CodeUnitCount <= count && s.withUTF8Buffer { p in (0..<s.utf8CodeUnitCount).allSatisfy { self[startIndex + off + $0] == p[$0] } }
    }
    func u16(_ off: Int) -> UInt16 { UInt16(self[startIndex + off]) | (UInt16(self[startIndex + off + 1]) << 8) }
    func i16(_ off: Int) -> Int16 { Int16(bitPattern: u16(off)) }
    func u32(_ off: Int) -> UInt32 { UInt32(u16(off)) | (UInt32(u16(off + 2)) << 16) }
    mutating func writeI16(_ v: Int16, at off: Int) {
        let b = UInt16(bitPattern: v)
        self[startIndex + off] = UInt8(truncatingIfNeeded: b)
        self[startIndex + off + 1] = UInt8(truncatingIfNeeded: b >> 8)
    }
}
