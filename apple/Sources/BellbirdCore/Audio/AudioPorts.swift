import AVFoundation
import Dispatch
import Foundation
import MediaPlayer

/// Hardware or OS audio interruption events forwarded from `AudioOutputPortProtocol`.
public enum AudioInterruptionEvent: Equatable, Sendable {
    case began
    case ended(shouldResume: Bool)
    case routeUnavailable
}

/// Errors thrown by `AudioOutputPortProtocol` implementations.
public enum AudioPortError: Error, Equatable, Sendable {
    case invalidPcmAlignment(Int), bufferAllocationFailed, engineStartFailed(String)
}

/// Explicit completion callback semantics for scheduled PCM buffers.
public enum AudioScheduleCallbackMode: Equatable, Sendable {
    case playedBack, consumed
}

/// Dumb stereo PCM16 LE output port contract (48 kHz, 2ch, 4-byte aligned frames).
public protocol AudioOutputPortProtocol: AnyObject, Sendable {
    func startIfNeeded() throws
    func schedulePcm16(
        _ pcm: Data,
        callbackMode: AudioScheduleCallbackMode,
        completion: (@Sendable () -> Void)?
    ) throws
    func pause()
    func resume() throws
    func stop()
    func setInterruptionHandler(_ handler: (@Sendable (AudioInterruptionEvent) -> Void)?)
}

/// System Now Playing & remote command port contract (lock screen / Control Center / media keys).
public protocol NowPlayingPortProtocol: AnyObject, Sendable {
    func updateNowPlaying(title: String, subtitle: String?, durationMs: Int, elapsedMs: Int, isPlaying: Bool)
    func clearNowPlaying()
    func configureRemoteCommands(
        onPlay: (@Sendable () -> Void)?, onPause: (@Sendable () -> Void)?,
        onNext: (@Sendable () -> Void)?, onSeekMs: (@Sendable (Int) -> Void)?
    )
}

/// Default `AVAudioEngine` + `AVAudioPlayerNode` output port fixed at 48 kHz stereo Float32.
/// All AVAudioEngine/AVAudioPlayerNode calls serialize on `audioQueue`; `lock` guards only `interruptionHandler`.
public final class AVAudioEngineOutputPort: AudioOutputPortProtocol, @unchecked Sendable {
    public static let sampleRate: Double = 48_000
    public static let channels: AVAudioChannelCount = 2
    public static let frameBytes = 4

    private static let audioQueueKey = DispatchSpecificKey<Bool>()
    private let engine = AVAudioEngine(), player = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private let audioQueue = DispatchQueue(label: "io.bellbird.apple.audio.engine", qos: .userInitiated)
    private let callbackQueue = DispatchQueue(label: "io.bellbird.apple.audio.callbacks", qos: .userInitiated)
    private let lock = NSLock()
    private var attached = false, started = false, paused = false // owned exclusively by audioQueue
    private var interruptionHandler: (@Sendable (AudioInterruptionEvent) -> Void)?
    private var observers: [NSObjectProtocol] = []

    public init() {
        guard let fmt = AVAudioFormat(standardFormatWithSampleRate: Self.sampleRate, channels: Self.channels) else {
            preconditionFailure("Unable to construct 48 kHz stereo standard AVAudioFormat")
        }
        self.format = fmt
        audioQueue.setSpecific(key: Self.audioQueueKey, value: true)
        installPlatformObservers()
    }

    deinit {
        for token in observers { NotificationCenter.default.removeObserver(token) }
        observers.removeAll()
        let eng = engine, plr = player, isAttached = attached
        let cleanup = { if isAttached { plr.stop() }; eng.stop() }
        if DispatchQueue.getSpecific(key: Self.audioQueueKey) == true { cleanup() } else { audioQueue.sync(execute: cleanup) }
    }

    public func setInterruptionHandler(_ handler: (@Sendable (AudioInterruptionEvent) -> Void)?) {
        lock.lock(); let old = interruptionHandler; interruptionHandler = handler; lock.unlock()
        withExtendedLifetime(old) {}
    }

    public func startIfNeeded() throws { try audioQueue.sync { try startOnQueue() } }

    public func schedulePcm16(
        _ pcm: Data, callbackMode: AudioScheduleCallbackMode, completion: (@Sendable () -> Void)?
    ) throws {
        if pcm.isEmpty { if let completion { callbackQueue.async(execute: completion) }; return }
        let buffer = try Self.makePcmBuffer(from: pcm, format: format)
        let cbType: AVAudioPlayerNodeCompletionCallbackType = callbackMode == .consumed ? .dataConsumed : .dataPlayedBack
        let cbQ = callbackQueue
        try audioQueue.sync {
            try startOnQueue()
            let shouldPlay = !paused && !player.isPlaying
            player.scheduleBuffer(buffer, completionCallbackType: cbType) { _ in if let completion { cbQ.async(execute: completion) } }
            if shouldPlay { player.play() }
        }
    }

    public func pause() { audioQueue.sync { paused = true; if attached { player.pause() } } }
    public func resume() throws { try audioQueue.sync { paused = false; try startOnQueue(); if !player.isPlaying { player.play() } } }
    public func stop() { audioQueue.sync { paused = false; if attached { player.stop(); player.reset() } } }

    private func startOnQueue() throws {
        if !attached {
            engine.attach(player); engine.connect(player, to: engine.mainMixerNode, format: format)
            attached = true
        }
        if !started || !engine.isRunning {
            do { try engine.start(); started = true } catch {
                started = false; throw AudioPortError.engineStartFailed(error.localizedDescription)
            }
        }
    }

    /// Pure-Swift bounds-safe 48 kHz stereo PCM16 LE → non-interleaved Float32 conversion.
    static func makePcmBuffer(from pcm: Data, format: AVAudioFormat) throws -> AVAudioPCMBuffer {
        guard pcm.count % frameBytes == 0 else { throw AudioPortError.invalidPcmAlignment(pcm.count) }
        let frameCount = pcm.count / frameBytes
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frameCount)),
              let channelData = buffer.floatChannelData else { throw AudioPortError.bufferAllocationFailed }
        buffer.frameLength = AVAudioFrameCount(frameCount)
        let left = channelData[0], right = channelData[1], scale: Float = 1.0 / 32_768.0
        pcm.withUnsafeBytes { raw in
            for i in 0..<frameCount {
                let off = i * frameBytes
                let lBits = UInt16(raw[off]) | (UInt16(raw[off + 1]) << 8)
                let rBits = UInt16(raw[off + 2]) | (UInt16(raw[off + 3]) << 8)
                left[i] = Float(Int16(bitPattern: lBits)) * scale
                right[i] = Float(Int16(bitPattern: rBits)) * scale
            }
        }
        return buffer
    }

    private func handlePlatformEvent(_ event: AudioInterruptionEvent, pauseOutput: Bool, markStopped: Bool = false) {
        if pauseOutput || markStopped {
            audioQueue.async { [weak self] in
                guard let self else { return }
                if markStopped { self.started = false }
                if pauseOutput { self.paused = true; if self.attached { self.player.pause() } }
            }
        }
        lock.lock(); let handler = interruptionHandler; lock.unlock(); handler?(event)
    }

    private func installPlatformObservers() {
        let center = NotificationCenter.default
        #if os(iOS)
        let interruptionToken = center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: nil) { [weak self] note in
            guard let self, let info = note.userInfo, let raw = info[AVAudioSessionInterruptionTypeKey] as? UInt,
                  let type = AVAudioSession.InterruptionType(rawValue: raw) else { return }
            switch type {
            case .began: self.handlePlatformEvent(.began, pauseOutput: true)
            case .ended:
                let optRaw = info[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0
                self.handlePlatformEvent(.ended(shouldResume: AVAudioSession.InterruptionOptions(rawValue: optRaw).contains(.shouldResume)), pauseOutput: false)
            @unknown default: break
            }
        }
        let routeToken = center.addObserver(forName: AVAudioSession.routeChangeNotification, object: nil, queue: nil) { [weak self] note in
            guard let self, let info = note.userInfo, let raw = info[AVAudioSessionRouteChangeReasonKey] as? UInt,
                  AVAudioSession.RouteChangeReason(rawValue: raw) == .oldDeviceUnavailable else { return }
            self.handlePlatformEvent(.routeUnavailable, pauseOutput: true)
        }
        observers.append(contentsOf: [interruptionToken, routeToken])
        #elseif os(macOS)
        observers.append(center.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) { [weak self] _ in
            self?.handlePlatformEvent(.routeUnavailable, pauseOutput: true, markStopped: true)
        })
        #endif
    }
}

/// Default `MPNowPlayingInfoCenter` + `MPRemoteCommandCenter` bridge (no UIKit/AppKit imports).
public final class SystemNowPlayingPort: NowPlayingPortProtocol, @unchecked Sendable {
    private final class CommandTargetBox: @unchecked Sendable {
        var targets: [(command: MPRemoteCommand, token: Any)] = []
        func clearAll() {
            for entry in targets { entry.command.removeTarget(entry.token); entry.command.isEnabled = false }
            targets.removeAll()
        }
    }
    private let targetBox = CommandTargetBox()

    public init() {}
    deinit {
        let box = targetBox
        if Thread.isMainThread { box.clearAll() } else { DispatchQueue.main.async { box.clearAll() } }
    }

    public func updateNowPlaying(title: String, subtitle: String?, durationMs: Int, elapsedMs: Int, isPlaying: Bool) {
        let dur = max(0.0, Double(durationMs) / 1000.0), el = max(0.0, Double(elapsedMs) / 1000.0)
        DispatchQueue.main.async {
            let center = MPNowPlayingInfoCenter.default()
            var info: [String: Any] = [
                MPMediaItemPropertyTitle: title, MPMediaItemPropertyPlaybackDuration: dur,
                MPNowPlayingInfoPropertyElapsedPlaybackTime: el, MPNowPlayingInfoPropertyPlaybackRate: isPlaying ? 1.0 : 0.0
            ]
            if let subtitle, !subtitle.isEmpty { info[MPMediaItemPropertyArtist] = subtitle }
            center.nowPlayingInfo = info
            #if os(macOS)
            center.playbackState = isPlaying ? .playing : .paused
            #endif
        }
    }

    public func clearNowPlaying() {
        DispatchQueue.main.async {
            let center = MPNowPlayingInfoCenter.default(); center.nowPlayingInfo = nil
            #if os(macOS)
            center.playbackState = .stopped
            #endif
        }
    }

    public func configureRemoteCommands(
        onPlay: (@Sendable () -> Void)?, onPause: (@Sendable () -> Void)?,
        onNext: (@Sendable () -> Void)?, onSeekMs: (@Sendable (Int) -> Void)?
    ) {
        let box = targetBox
        let apply: @Sendable () -> Void = {
            box.clearAll(); let cmds = MPRemoteCommandCenter.shared()
            if let onPlay { cmds.playCommand.isEnabled = true; box.targets.append((cmds.playCommand, cmds.playCommand.addTarget { _ in onPlay(); return .success })) }
            if let onPause { cmds.pauseCommand.isEnabled = true; box.targets.append((cmds.pauseCommand, cmds.pauseCommand.addTarget { _ in onPause(); return .success })) }
            if let onNext { cmds.nextTrackCommand.isEnabled = true; box.targets.append((cmds.nextTrackCommand, cmds.nextTrackCommand.addTarget { _ in onNext(); return .success })) }
            if let onSeekMs {
                cmds.changePlaybackPositionCommand.isEnabled = true
                let tok = cmds.changePlaybackPositionCommand.addTarget { event in
                    guard let pos = event as? MPChangePlaybackPositionCommandEvent else { return .commandFailed }
                    onSeekMs(max(0, Int((pos.positionTime * 1000.0).rounded()))); return .success
                }
                box.targets.append((cmds.changePlaybackPositionCommand, tok))
            }
        }
        if Thread.isMainThread { apply() } else { DispatchQueue.main.async(execute: apply) }
    }
}
