import AVFoundation
import Dispatch
import Foundation
import MediaPlayer

public enum AudioInterruptionEvent: Equatable, Sendable { case began, ended(shouldResume: Bool), routeUnavailable }
public enum AudioPortError: Error, Equatable, Sendable { case invalidPcmAlignment(Int), bufferAllocationFailed, engineStartFailed(String) }
public enum AudioScheduleCallbackMode: Equatable, Sendable { case playedBack, consumed }

/// Dumb stereo PCM16 LE output port contract (48 kHz, 2ch, 4-byte aligned frames).
public protocol AudioOutputPortProtocol: AnyObject, Sendable {
    func startIfNeeded() throws
    func schedulePcm16(_ pcm: Data, callbackMode: AudioScheduleCallbackMode, completion: (@Sendable () -> Void)?) throws
    func pause()
    func resume() throws
    func stop()
    func setInterruptionHandler(_ handler: (@Sendable (AudioInterruptionEvent) -> Void)?)
}

/// System Now Playing & remote command port contract.
public protocol NowPlayingPortProtocol: AnyObject, Sendable {
    func updateNowPlaying(title: String, subtitle: String?, durationMs: Int, elapsedMs: Int, isPlaying: Bool)
    func clearNowPlaying()
    func configureRemoteCommands(onPlay: (@Sendable () -> Void)?, onPause: (@Sendable () -> Void)?, onNext: (@Sendable () -> Void)?, onSeekMs: (@Sendable (Int) -> Void)?)
}

/// Default `AVAudioEngine` + `AVAudioPlayerNode` output port fixed at 48 kHz stereo Float32.
public final class AVAudioEngineOutputPort: AudioOutputPortProtocol, @unchecked Sendable {
    public static let sampleRate: Double = 48_000, channels: AVAudioChannelCount = 2, frameBytes = 4
    private static let audioQueueKey = DispatchSpecificKey<Bool>()
    private let engine = AVAudioEngine(), player = AVAudioPlayerNode(), format: AVAudioFormat
    private let audioQueue = DispatchQueue(label: "io.bellbird.apple.audio.engine", qos: .userInitiated)
    private let callbackQueue = DispatchQueue(label: "io.bellbird.apple.audio.callbacks", qos: .userInitiated)
    private let lock = NSLock()
    private var attached = false, started = false, paused = false
    private var interruptionHandler: (@Sendable (AudioInterruptionEvent) -> Void)?
    private var observers: [NSObjectProtocol] = []

    public init() {
        guard let fmt = AVAudioFormat(standardFormatWithSampleRate: Self.sampleRate, channels: Self.channels) else {
            preconditionFailure("Unable to construct 48 kHz stereo AVAudioFormat")
        }
        format = fmt
        audioQueue.setSpecific(key: Self.audioQueueKey, value: true)
        installPlatformObservers()
    }

    deinit {
        observers.forEach { NotificationCenter.default.removeObserver($0) }
        let eng = engine, plr = player, isAttached = attached
        let cleanup = {
            if isAttached { plr.stop() }
            eng.stop()
        }
        if DispatchQueue.getSpecific(key: Self.audioQueueKey) == true { cleanup() } else { audioQueue.sync(execute: cleanup) }
    }

    public func setInterruptionHandler(_ handler: (@Sendable (AudioInterruptionEvent) -> Void)?) {
        lock.lock()
        let old = interruptionHandler
        interruptionHandler = handler
        lock.unlock()
        withExtendedLifetime(old) {}
    }

    public func startIfNeeded() throws { try audioQueue.sync { try startOnQueue() } }

    public func schedulePcm16(_ pcm: Data, callbackMode: AudioScheduleCallbackMode, completion: (@Sendable () -> Void)?) throws {
        if pcm.isEmpty {
            if let completion { callbackQueue.async(execute: completion) }
            return
        }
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

    public func pause() {
        audioQueue.sync {
            paused = true
            if attached { player.pause() }
        }
    }
    public func resume() throws {
        try audioQueue.sync {
            paused = false
            try startOnQueue()
            if !player.isPlaying { player.play() }
        }
    }
    public func stop() {
        audioQueue.sync {
            paused = false
            if attached {
                player.stop()
                player.reset()
            }
        }
    }

    private func startOnQueue() throws {
        if !attached {
            engine.attach(player)
            engine.connect(player, to: engine.mainMixerNode, format: format)
            attached = true
        }
        if !started || !engine.isRunning {
            do {
                try engine.start()
                started = true
            } catch {
                started = false
                throw AudioPortError.engineStartFailed(error.localizedDescription)
            }
        }
    }

    static func makePcmBuffer(from pcm: Data, format: AVAudioFormat) throws -> AVAudioPCMBuffer {
        guard pcm.count % frameBytes == 0 else { throw AudioPortError.invalidPcmAlignment(pcm.count) }
        let frames = pcm.count / frameBytes
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)), let ch = buffer.floatChannelData else { throw AudioPortError.bufferAllocationFailed }
        buffer.frameLength = AVAudioFrameCount(frames)
        let left = ch[0], right = ch[1], scale: Float = 1.0 / 32_768.0
        pcm.withUnsafeBytes { raw in
            for i in 0..<frames {
                let off = i * frameBytes
                left[i] = Float(Int16(bitPattern: UInt16(raw[off]) | (UInt16(raw[off + 1]) << 8))) * scale
                right[i] = Float(Int16(bitPattern: UInt16(raw[off + 2]) | (UInt16(raw[off + 3]) << 8))) * scale
            }
        }
        return buffer
    }

    private func handlePlatformEvent(_ event: AudioInterruptionEvent, pauseOutput: Bool, markStopped: Bool = false) {
        if pauseOutput || markStopped {
            audioQueue.async { [weak self] in
                guard let self else { return }
                if markStopped { self.started = false }
                if pauseOutput {
                    self.paused = true
                    if self.attached { self.player.pause() }
                }
            }
        }
        lock.lock()
        let handler = interruptionHandler
        lock.unlock()
        handler?(event)
    }

    private func installPlatformObservers() {
        let center = NotificationCenter.default
        #if os(iOS)
        observers.append(center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: nil) { [weak self] note in
            guard let self, let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt, let type = AVAudioSession.InterruptionType(rawValue: raw) else { return }
            if type == .began { self.handlePlatformEvent(.began, pauseOutput: true) }
            else if type == .ended {
                let opt = AVAudioSession.InterruptionOptions(rawValue: note.userInfo?[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0)
                self.handlePlatformEvent(.ended(shouldResume: opt.contains(.shouldResume)), pauseOutput: false)
            }
        })
        observers.append(center.addObserver(forName: AVAudioSession.routeChangeNotification, object: nil, queue: nil) { [weak self] note in
            guard let raw = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt, AVAudioSession.RouteChangeReason(rawValue: raw) == .oldDeviceUnavailable else { return }
            self?.handlePlatformEvent(.routeUnavailable, pauseOutput: true)
        })
        #elseif os(macOS)
        observers.append(center.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) { [weak self] _ in
            self?.handlePlatformEvent(.routeUnavailable, pauseOutput: true, markStopped: true)
        })
        #endif
    }
}

/// Default `MPNowPlayingInfoCenter` + `MPRemoteCommandCenter` bridge (no UIKit/AppKit imports).
public final class SystemNowPlayingPort: NowPlayingPortProtocol, @unchecked Sendable {
    private final class Targets: @unchecked Sendable {
        var entries: [(MPRemoteCommand, Any)] = []
        func clear() {
            entries.forEach {
                $0.0.removeTarget($0.1)
                $0.0.isEnabled = false
            }
            entries.removeAll()
        }
    }
    private let targets = Targets()
    public init() {}
    deinit {
        let box = targets
        if Thread.isMainThread { box.clear() } else { DispatchQueue.main.async { box.clear() } }
    }

    public func updateNowPlaying(title: String, subtitle: String?, durationMs: Int, elapsedMs: Int, isPlaying: Bool) {
        let dur = max(0.0, Double(durationMs) / 1000.0), el = max(0.0, Double(elapsedMs) / 1000.0)
        DispatchQueue.main.async {
            let center = MPNowPlayingInfoCenter.default()
            var info: [String: Any] = [MPMediaItemPropertyTitle: title, MPMediaItemPropertyPlaybackDuration: dur, MPNowPlayingInfoPropertyElapsedPlaybackTime: el, MPNowPlayingInfoPropertyPlaybackRate: isPlaying ? 1.0 : 0.0]
            if let subtitle, !subtitle.isEmpty { info[MPMediaItemPropertyArtist] = subtitle }
            center.nowPlayingInfo = info
            #if os(macOS)
            center.playbackState = isPlaying ? .playing : .paused
            #endif
        }
    }

    public func clearNowPlaying() {
        DispatchQueue.main.async {
            let center = MPNowPlayingInfoCenter.default()
            center.nowPlayingInfo = nil
            #if os(macOS)
            center.playbackState = .stopped
            #endif
        }
    }

    public func configureRemoteCommands(onPlay: (@Sendable () -> Void)?, onPause: (@Sendable () -> Void)?, onNext: (@Sendable () -> Void)?, onSeekMs: (@Sendable (Int) -> Void)?) {
        let box = targets
        let apply: @Sendable () -> Void = {
            box.clear()
            let cmds = MPRemoteCommandCenter.shared()
            func bind(_ cmd: MPRemoteCommand, _ action: (@Sendable () -> Void)?) {
                guard let action else { return }
                cmd.isEnabled = true
                box.entries.append((cmd, cmd.addTarget { _ in
                    action()
                    return .success
                }))
            }
            bind(cmds.playCommand, onPlay)
            bind(cmds.pauseCommand, onPause)
            bind(cmds.nextTrackCommand, onNext)
            if let onSeekMs {
                cmds.changePlaybackPositionCommand.isEnabled = true
                box.entries.append((cmds.changePlaybackPositionCommand, cmds.changePlaybackPositionCommand.addTarget { ev in
                    guard let pos = ev as? MPChangePlaybackPositionCommandEvent else { return .commandFailed }
                    onSeekMs(max(0, Int((pos.positionTime * 1000.0).rounded())))
                    return .success
                }))
            }
        }
        if Thread.isMainThread { apply() } else { DispatchQueue.main.async(execute: apply) }
    }
}
