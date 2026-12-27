import Dispatch
import Foundation

public enum AudioHostError: Error, Equatable, Sendable {
    case invalidWavPath(String), symlinkNotAllowed(String)
    case fileTooLarge(bytes: Int, limit: Int), invalidWavFormat(String), ioFailure(String)
}

public enum AudioHostEvent: Equatable, Sendable {
    case stateChanged(MusicPlaybackState, segmentId: String?)
    case progress(segmentId: String, MusicProgressSnapshot)
    case position(segmentId: String, elapsedMs: Int, durationMs: Int)
    case streamArchived(segmentId: String, path: String, durationMs: Int)
    case stagedTrackActivated(segmentId: String, url: URL, transitionStyle: RadioTransitionStyle)
    case trackCompleted(segmentId: String)
    case renderedToWav(outUrl: URL, outcome: MusicRenderOutcome)
    case failed(segmentId: String?, message: String)
}

public struct AudioHostEventEnvelope: Equatable, Sendable {
    public let seq: UInt64
    public let event: AudioHostEvent
    public init(seq: UInt64, event: AudioHostEvent) {
        self.seq = seq
        self.event = event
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
    private struct ArchiveState: Sendable {
        let segId: String, path: String, hostGen: UInt64, archiveEpoch: UInt64, token: BellbirdCancelToken
        var engineGen: UInt64?, pcm = Data(), eof = false, busy = false, totalFrames = 0, playedFrames = 0
    }
    private struct OutputSlice: Sendable {
        let data: Data, hostGen: UInt64, epoch: UInt64, segId: String, isStream: Bool
        var lastConsumed = false, counts = true, single = false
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
    private let archiveQueue = DispatchQueue(label: "io.bellbird.apple.audio.archive", qos: .utility)
    private let renderQueue = DispatchQueue(label: "io.bellbird.apple.audio.render", qos: .utility)
    private let eventQueue = DispatchQueue(label: "io.bellbird.apple.audio.events", qos: .userInitiated)

    private var eventSeq: UInt64 = 0, hostGeneration: UInt64 = 0, playbackEpoch: UInt64 = 0, stageVer: UInt64 = 0, archiveEpoch: UInt64 = 0
    private var state: MusicPlaybackState = .idle, phase: TrackPhase = .done, meta = TrackMeta()
    private var pausedByInterruption = false, isStreamTrack = false, producerFinished = false, pendingRelay = false
    private var activeToken: BellbirdCancelToken?, activeArchive: ArchiveState?, seekablePcm: Data?, tailPcm: Data?, pausedSeekOff: Int?, stagedNext: StagedTrack?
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
        outputPort.setInterruptionHandler(nil)
        nowPlayingPort.configureRemoteCommands(onPlay: nil, onPause: nil, onNext: nil, onSeekMs: nil)
    }

    public var currentState: MusicPlaybackState { withLock { state } }
    public var currentGeneration: UInt64 { withLock { hostGeneration } }
    public var hasStagedNext: Bool { withLock { stagedNext != nil } }

    func flushQueuesForTesting() {
        for _ in 0..<2 {
            streamQueue.sync {}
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

    public func stageNextWav(url: URL, segmentId: String, transitionStyle: RadioTransitionStyle = .albumBreathingGap, title: String? = nil, subtitle: String? = nil) throws {
        let entryGen = currentGeneration, pcm = try Self.loadAndValidateWav(url: url)
        withLock {
            guard hostGeneration == entryGen else { return }
            stageVer &+= 1
            stagedNext = StagedTrack(version: stageVer, segId: segmentId, url: url, pcm: pcm, style: transitionStyle, title: title ?? url.deletingPathExtension().lastPathComponent, subtitle: subtitle)
        }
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
            let tailRelay = producerFinished && inFlight == 0 && phase != .wavBody && stagedNext != nil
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
        emit(.stateChanged(.playing, segmentId: m.segId))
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
        emit(.position(segmentId: seg, elapsedMs: m.elapsedMs, durationMs: m.durationMs))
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
        let (oldTok, gen, epoch) = withLock { () -> (BellbirdCancelToken?, UInt64, UInt64) in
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
        oldTok?.cancel()
        stopPortIfCurrent(gen)
        if withLock({ hostGeneration == gen }) {
            syncNowPlaying(m, isPlaying: target == .playing)
            emit(.stateChanged(target, segmentId: m.segId))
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
        if emitPlaying { emit(.stateChanged(.playing, segmentId: seg)) }
        scheduleSplit(pcm, offset: offset, gen: gen, epoch: epoch, seg: seg)
    }

    private func runStream(_ requestJson: String, seg: String, fade: UInt32, gen: UInt64, epoch: UInt64, token: BellbirdCancelToken) {
        guard isStreamActive(gen: gen, token: token) else { return }
        let stream: any BellbirdMusicStreamProtocol
        do { stream = try engine.openMusicStream(requestJson: requestJson, cancelToken: token) }
        catch {
            handleStreamError(error, seg: seg, gen: gen, token: token)
            return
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
            return
        }
        var fadeCursor: UInt32 = 0, totalFrames = 0, full = Data(), hold = Data(), overflow = false
        while isStreamActive(gen: gen, token: token) {
            let chunk: MusicPcmChunk
            do { chunk = try stream.readPcm(maxBytes: Self.streamChunkBytes) }
            catch {
                handleStreamError(error, seg: seg, gen: gen, token: token)
                return
            }
            if let prog = isStreamActive(gen: gen, token: token) ? (try? stream.progress()) : nil { emit(.progress(segmentId: seg, prog), guardGen: gen) }
            guard isStreamActive(gen: gen, token: token) else {
                if token.isCancelled { resetState(to: .idle, gen: gen) }
                return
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
                guard step.0 else { return }
                if step.1 {
                    syncNowPlaying(step.3, isPlaying: true)
                    emit(.stateChanged(.playing, segmentId: seg))
                }
                if !scheduleSlices([OutputSlice(data: play, hostGen: gen, epoch: epoch, segId: seg, isStream: true, single: true)], pauseFirst: step.2) { return }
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
                if stagedNext != nil {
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
            guard let (emitPlay, pausedNow, relayAtEof, deferRelay, archNow, eofBody, finalMeta) = fin else { return }
            if emitPlay { emit(.stateChanged(.playing, segmentId: seg)) }
            if let body = eofBody, !body.isEmpty,
               !scheduleSlices([OutputSlice(data: body, hostGen: gen, epoch: epoch, segId: seg, isStream: true, lastConsumed: split?.hasTail ?? false)], pauseFirst: pausedNow) { return }
            syncNowPlaying(finalMeta, isPlaying: !pausedNow)
            if archNow { evaluateArchive(gen: gen, engGen: engGen) }
            if relayAtEof { driveRelay(gen: gen, epoch: epoch) }
            else if !deferRelay && eofBody == nil && withLock({ inFlight == 0 && hostGeneration == gen && playbackEpoch == epoch }) { finishTrack(gen: gen, epoch: epoch, seg: seg) }
            return
        }
        if token.isCancelled { resetState(to: .idle, gen: gen) }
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
                    let g = slice.hostGen, ep = slice.epoch, isSt = slice.isStream
                    off = end
                    let cb: @Sendable () -> Void
                    if consumed { cb = { [weak self] in self?.onConsumed(gen: g, epoch: ep, frames: frames) } }
                    else { cb = { [weak self] in self?.onPlayed(gen: g, epoch: ep, frames: frames, isStream: isSt) } }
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

    private func onPlayed(gen: UInt64, epoch: UInt64, frames: Int, isStream: Bool) {
        var pos: (String, Int, Int)?, archEg: UInt64?, drive = false, tailEnd = false, doneSeg: String?
        withLock {
            guard hostGeneration == gen, playbackEpoch == epoch else { return }
            if inFlight > 0 { inFlight -= 1 }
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
                    if stagedNext != nil {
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
        if let p = pos { emit(.position(segmentId: p.0, elapsedMs: p.1, durationMs: p.2)) }
        if let eg = archEg { evaluateArchive(gen: gen, engGen: eg) }
        if drive { driveRelay(gen: gen, epoch: epoch, tailEnded: tailEnd) } else if let s = doneSeg { finishTrack(gen: gen, epoch: epoch, seg: s) }
    }

    private func relayPhaseOk(_ tailEnded: Bool) -> Bool {
        tailEnded ? (phase != .wavBody && producerFinished && inFlight == 0) : (phase == .wavBody)
    }

    private func driveRelay(gen: UInt64, epoch: UInt64, tailEnded: Bool = false) {
        while true {
            let next = withLock { () -> (Data, StagedTrack?, String, Bool) in
                guard hostGeneration == gen, playbackEpoch == epoch, relayPhaseOk(tailEnded) else { return (Data(), nil, "", false) }
                if state == .paused {
                    pendingRelay = true
                    return (Data(), nil, "", false)
                }
                let seg = meta.segId ?? ""
                guard let c = stagedNext else {
                    if tailEnded { return (Data(), nil, seg, true) }
                    let t = tailPcm ?? Data()
                    tailPcm = nil
                    pendingRelay = false
                    phase = .wavTail
                    producerFinished = true
                    if !t.isEmpty { inFlight += Self.chunks(t.count) }
                    return (t, nil, seg, true)
                }
                return (tailEnded ? Data() : (tailPcm ?? Data()), c, seg, true)
            }
            guard next.3 else { return }
            guard let cand = next.1 else {
                if next.0.isEmpty {
                    finishTrack(gen: gen, epoch: epoch, seg: next.2)
                    return
                }
                scheduleSlices([OutputSlice(data: next.0, hostGen: gen, epoch: epoch, segId: next.2, isStream: withLock { isStreamTrack })])
                return
            }
            let plan = buildTransition(tailA: next.0, pcmB: cand.pcm, style: cand.style)
            let bSplit = Self.splitPcm(plan.trackB)
            let res = withLock { () -> (Int, BellbirdCancelToken?, UInt64, UInt64) in
                guard hostGeneration == gen, playbackEpoch == epoch, relayPhaseOk(tailEnded) else { return (0, nil, 0, 0) }
                if state == .paused {
                    pendingRelay = true
                    return (0, nil, 0, 0)
                }
                guard stagedNext?.version == cand.version else { return (1, nil, 0, 0) }
                let keepArchiving = activeArchive?.busy == true
                let oldTok = clearLocked()
                hostGeneration &+= 1
                playbackEpoch &+= 1
                seekablePcm = cand.pcm
                isStreamTrack = false
                state = .playing
                meta = TrackMeta(segId: cand.segId, title: cand.title, subtitle: cand.subtitle, durationMs: Self.framesToMs(plan.trackB.count / Self.frameBytes))
                tailPcm = bSplit.tail
                phase = bSplit.hasTail ? .wavBody : .wavTail
                producerFinished = !bSplit.hasTail
                inFlight = Self.chunks(plan.leadOut.count) + Self.chunks(plan.gapFrames * Self.frameBytes) + Self.chunks(bSplit.body.count)
                return (2, keepArchiving ? nil : oldTok, hostGeneration, playbackEpoch)
            }
            if res.0 == 0 { return }
            if res.0 == 1 { continue }
            res.1?.cancel()
            if !next.2.isEmpty { emit(.trackCompleted(segmentId: next.2)) }
            syncNowPlaying(TrackMeta(segId: cand.segId, title: cand.title, subtitle: cand.subtitle, durationMs: Self.framesToMs(cand.pcm.count / Self.frameBytes)), isPlaying: true)
            emit(.stagedTrackActivated(segmentId: cand.segId, url: cand.url, transitionStyle: cand.style))
            emit(.stateChanged(.playing, segmentId: cand.segId))
            var slices: [OutputSlice] = []
            if !plan.leadOut.isEmpty { slices.append(OutputSlice(data: plan.leadOut, hostGen: res.2, epoch: res.3, segId: cand.segId, isStream: false, counts: false)) }
            if plan.gapFrames > 0 { slices.append(OutputSlice(data: Data(count: plan.gapFrames * Self.frameBytes), hostGen: res.2, epoch: res.3, segId: cand.segId, isStream: false, counts: false)) }
            slices.append(OutputSlice(data: bSplit.body, hostGen: res.2, epoch: res.3, segId: cand.segId, isStream: false, lastConsumed: bSplit.hasTail))
            scheduleSlices(slices)
            return
        }
    }

    private func evaluateArchive(gen: UInt64, engGen: UInt64) {
        let arch = withLock { () -> ArchiveState? in
            guard var a = activeArchive, a.hostGen == gen, a.engineGen == engGen, a.eof, !a.busy, !a.pcm.isEmpty, !a.token.isCancelled,
                  a.playedFrames >= Self.minArchivePlayedFrames || (a.totalFrames > 0 && a.playedFrames * 2 >= a.totalFrames) else { return nil }
            a.busy = true
            activeArchive = a
            return a
        }
        guard let a = arch else { return }
        let eng = engine
        archiveQueue.async { [weak self] in
            guard let self else { return }
            let valid: () -> Bool = { self.withLock { self.archiveEpoch == a.archiveEpoch } && !a.token.isCancelled && eng.currentGeneration() == engGen }
            let dstUrl = URL(fileURLWithPath: a.path, isDirectory: false)
            let isLink = { (try? dstUrl.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true }
            guard valid(), let h = try? eng.checkPcmHealth(a.pcm), h.isHealthy, valid(), !isLink() else {
                self.withLock { if self.activeArchive?.hostGen == a.hostGen { self.activeArchive = nil } }
                return
            }
            let tmpUrl = dstUrl.deletingLastPathComponent().appendingPathComponent(".bellbird_arch_\(UUID().uuidString).tmp")
            var published = false
            defer {
                if !published { try? FileManager.default.removeItem(at: tmpUrl) }
                self.withLock { if self.activeArchive?.hostGen == a.hostGen { self.activeArchive = nil } }
            }
            do { try eng.writeWavAtomic(path: tmpUrl.path, pcm: a.pcm, sampleRate: Self.sampleRate) }
            catch {
                self.emit(.failed(segmentId: a.segId, message: String(describing: error)))
                return
            }
            guard valid(), !isLink() else { return }
            do {
                if FileManager.default.fileExists(atPath: dstUrl.path) { _ = try FileManager.default.replaceItemAt(dstUrl, withItemAt: tmpUrl) }
                else { try FileManager.default.moveItem(at: tmpUrl, to: dstUrl) }
                published = true
                if valid() { self.emit(.streamArchived(segmentId: a.segId, path: a.path, durationMs: Self.framesToMs(a.totalFrames))) }
            } catch {
                self.emit(.failed(segmentId: a.segId, message: String(describing: error)))
            }
        }
    }

    private func applyPause(byInterruption: Bool) {
        let m = withLock { () -> TrackMeta? in
            guard state == .playing || state == .generating else { return nil }
            state = .paused
            pausedByInterruption = byInterruption
            return meta
        }
        guard let m else { return }
        onOutputQueue { outputPort.pause() }
        syncNowPlaying(m, isPlaying: false)
        emit(.stateChanged(.paused, segmentId: m.segId))
    }

    private func resetState(to target: MusicPlaybackState, seg: String? = nil, error: String? = nil, gen expectedGen: UInt64? = nil, epoch expectedEp: UInt64? = nil) {
        let res = withLock { () -> (BellbirdCancelToken?, UInt64)? in
            if let eg = expectedGen, hostGeneration != eg { return nil }
            if let ee = expectedEp, playbackEpoch != ee { return nil }
            let tok = clearLocked()
            hostGeneration &+= 1
            playbackEpoch &+= 1
            archiveEpoch &+= 1
            pausedByInterruption = false
            state = target
            if target == .idle { meta.segId = nil }
            return (tok, hostGeneration)
        }
        guard let (oldTok, g) = res else { return }
        oldTok?.cancel()
        stopPortIfCurrent(g)
        if withLock({ hostGeneration == g }) {
            nowPlayingPort.clearNowPlaying()
            emit(.stateChanged(target, segmentId: target == .idle ? nil : seg))
            if let error { emit(.failed(segmentId: seg, message: error)) }
        }
    }

    private func clearLocked() -> BellbirdCancelToken? {
        let tok = activeToken
        activeToken = nil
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
        return tok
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
            emit(.trackCompleted(segmentId: seg))
            emit(.stateChanged(.idle, segmentId: nil))
        }
    }

    private func handleStreamError(_ err: Error, seg: String, gen: UInt64, token: BellbirdCancelToken) {
        let cancel: Bool = {
            if case BellbirdEngineError.cancelled = err { return true }
            return token.isCancelled
        }()
        resetState(to: cancel ? .idle : .error, seg: cancel ? nil : seg, error: cancel ? nil : String(describing: err), gen: gen)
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

    private func buildTransition(tailA: Data, pcmB: Data, style: RadioTransitionStyle) -> (leadOut: Data, gapFrames: Int, trackB: Data) {
        if style == .albumBreathingGap {
            var head = pcmB
            prepareFadeIn(&head, start: 0, total: UInt32(Self.albumHeadFadeFrames))
            guard !tailA.isEmpty else { return (Data(), Self.albumGapFrames, head) }
            var faded = tailA
            prepareFadeOut(&faded, frames: UInt32(min(faded.count / Self.frameBytes, Self.albumTailFadeFrames)))
            return (faded, Self.albumGapFrames, head)
        }
        let framesA = tailA.count / Self.frameBytes, blend = min(framesA, pcmB.count / Self.frameBytes, Self.harmonicCrossfadeFrames)
        guard blend > 0 else {
            var head = pcmB
            prepareFadeIn(&head, start: 0, total: Self.headFade(style))
            return (Data(), 0, head)
        }
        let prefix = (framesA - blend) * Self.frameBytes, n = blend * Self.frameBytes, tail = Data(tailA.suffix(n)), head = Data(pcmB.prefix(n))
        let mixed: Data
        do { mixed = try engine.crossfadePcm16(tailA: tail, headB: head, maxFrames: UInt32(blend)) }
        catch BellbirdEngineError.nativeBridgeUnavailable { mixed = Self.swiftCrossfade(tail, head, frames: blend) }
        catch { mixed = head }
        return (prefix > 0 ? Data(tailA.prefix(prefix)) : Data(), 0, mixed + pcmB.dropFirst(n))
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

    private func emit(_ event: AudioHostEvent, guardGen: UInt64? = nil) {
        guard let handler = withLock({ onEvent }) else { return }
        eventQueue.async { [weak self] in
            guard let self else { return }
            let seq = self.withLock { () -> UInt64? in
                if let g = guardGen, self.hostGeneration != g { return nil }
                self.eventSeq &+= 1
                return self.eventSeq
            }
            if let seq { handler(AudioHostEventEnvelope(seq: seq, event: event)) }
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
