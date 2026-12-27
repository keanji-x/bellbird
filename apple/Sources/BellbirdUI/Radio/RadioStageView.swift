import BellbirdCore
import SwiftUI

/// Primary Infinity FM stage obeying "one screen, one focal hero":
/// 3-act choreography while generating, Swiss editorial lyrics for vocals,
/// or pure 48×9 dot-matrix wave for instrumentals, anchored by the crystal progress bar.
public struct RadioStageView: View {
    public let viewModel: RadioViewModel
    public let isStageVisible: Bool
    @Environment(\.braunPalette) private var pal

    public init(viewModel: RadioViewModel, isStageVisible: Bool = true) {
        self.viewModel = viewModel
        self.isStageVisible = isStageVisible
    }

    public var body: some View {
        let isGenerating = viewModel.playbackState == .generating
        let showBanner = viewModel.isDemoMode || viewModel.installedPacks.isEmpty
        GeometryReader { geo in
            let isTight = geo.size.height < 420
            let heroHeight: CGFloat = isTight
                ? max(112, min(184, geo.size.height - (showBanner ? 176 : 152)))
                : 184
            let scriptMaxHeight: CGFloat = isTight
                ? max(96, geo.size.height - (showBanner ? 210 : 188))
                : 310
            VStack(spacing: 0) {
                topHeader
                    .padding(.horizontal, 24)
                Spacer(minLength: isTight ? 6 : 20)
                heroStage(isGenerating: isGenerating, choreographyHeight: heroHeight, scriptMaxHeight: scriptMaxHeight, isTight: isTight)
                Spacer(minLength: isTight ? 4 : 16)
                if !isGenerating {
                    playbackTelemetry(isTight: isTight)
                        .padding(.horizontal, 24)
                        .padding(.bottom, isTight ? 8 : 18)
                }
                bottomTransportDeck(isTight: isTight)
                    .padding(.horizontal, 24)
            }
            .padding(.top, isTight ? 4 : 10)
            .padding(.bottom, isTight ? 8 : 18)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var topHeader: some View {
        VStack(alignment: .leading, spacing: 8) {
            if viewModel.isDemoMode || viewModel.installedPacks.isEmpty {
                Button { viewModel.navigate(to: .modelSetup) } label: {
                    HStack(spacing: 4) {
                        Text(viewModel.installedPacks.isEmpty ? "演示模式 · 导入模型" : "演示模式")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(pal.warning)
                        BraunIcon(.chevronRight, size: 10, color: pal.warning)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("导入模型或切换引擎")
            }

            HStack(spacing: 12) {
                Button { viewModel.navigate(to: .composer) } label: {
                    HStack(spacing: 6) {
                        Text(viewModel.currentStation.localizedDisplayName)
                            .font(.system(size: 28, weight: .semibold))
                            .foregroundStyle(pal.ink)
                            .lineLimit(1)
                        BraunIcon(.chevronDown, size: 16, color: pal.iconMuted)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("切换或调制电台")

                Spacer(minLength: 8)

                Button { viewModel.requestToggleFavoriteCurrent() } label: {
                    BraunIcon(viewModel.currentTrackIsFavorite ? .heartFilled : .heart, size: 20, color: viewModel.currentTrackIsFavorite ? pal.accent : pal.iconMuted)
                        .frame(width: 36, height: 36)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(viewModel.currentTrackIsFavorite ? "取消收藏" : "收藏当前曲目")
            }
        }
    }

    @ViewBuilder
    private func heroStage(isGenerating: Bool, choreographyHeight: CGFloat, scriptMaxHeight: CGFloat, isTight: Bool) -> some View {
        let lines = RadioViewModel.visibleVocalLines(from: viewModel.currentLyrics)
        if isGenerating {
            let frac = viewModel.generationProgressFraction
            BraunTuneChoreographyView(
                targetFrequencyMhz: viewModel.currentStation.frequencyMhz,
                fromFrequencyMhz: viewModel.previousStationFrequencyMhz,
                sessionKey: viewModel.currentTrackSessionKey,
                active: true,
                isVisible: isStageVisible,
                height: choreographyHeight,
                generationProgress: frac,
                showPercentage: viewModel.hasKnownGenerationProgress,
                statusLabel: viewModel.generationStageLabel,
                triadStates: triadStatesForProgress(frac, allReady: viewModel.progress.stage == .done),
                staticProgress: viewModel.previewChoreographyProgress
            )
            .padding(.horizontal, 24)
        } else if !lines.isEmpty {
            let activeIdx = RadioViewModel.activeLyricLineIndex(
                lines: lines,
                elapsedMs: viewModel.elapsedMs,
                durationMs: viewModel.durationMs,
                timings: viewModel.currentLyricTimings
            ) ?? 0
            let clamped = min(max(0, activeIdx), lines.count - 1)
            let display = viewModel.currentDisplayTitle
            BraunScriptStageView(
                title: display.isEmpty ? viewModel.currentStation.localizedDisplayName : display,
                takeIndex: nil,
                isLocked: viewModel.isLyricLocked,
                onToggleLock: { viewModel.toggleLyricLock() },
                prevLines: Array(lines[max(0, clamped - 2)..<clamped]),
                heroLines: [lines[clamped]],
                nextLines: clamped + 1 < lines.count ? Array(lines[(clamped + 1)..<min(lines.count, clamped + 4)]) : [],
                activeScrollToken: clamped
            )
            .frame(maxWidth: .infinity, maxHeight: scriptMaxHeight)
        } else {
            let display = viewModel.currentDisplayTitle
            VStack(spacing: isTight ? 6 : 14) {
                DotMatrixWaveView(
                    seedKey: viewModel.currentTrackSessionKey,
                    elapsedMs: viewModel.elapsedMs,
                    durationMs: viewModel.durationMs,
                    canSeek: viewModel.playbackState == .playing || viewModel.playbackState == .paused,
                    seekSessionKey: viewModel.currentTrackSessionKey,
                    onSeekMs: { viewModel.seek(ms: $0) }
                )
                if !display.isEmpty && display != viewModel.currentStation.localizedDisplayName {
                    Text(display)
                        .font(.system(size: 13.5, weight: .medium))
                        .foregroundStyle(pal.inkSecondary)
                        .lineLimit(1)
                }
            }
            .padding(.horizontal, 24)
        }
    }

    private func playbackTelemetry(isTight: Bool) -> some View {
        let canSeek = (viewModel.playbackState == .playing || viewModel.playbackState == .paused) && viewModel.durationMs > 0
        let progress = viewModel.durationMs > 0 ? Double(viewModel.elapsedMs) / Double(viewModel.durationMs) : 0
        let showCrystalBar = !(viewModel.playbackState == .idle && viewModel.durationMs <= 0)
        let triad: ([TriadLedState], String, Color?) = {
            switch viewModel.playbackState {
            case .playing: ([.done, .done, .done], "播放中", nil)
            case .paused: ([.done, .done, .idle], "已暂停", nil)
            case .error: ([.active, .idle, .idle], "信号中断", pal.danger)
            case .idle, .generating: ([.idle, .idle, .idle], "点播放开始", nil)
            }
        }()
        return VStack(alignment: .leading, spacing: isTight ? 6 : 10) {
            if showCrystalBar {
                BraunCrystalProgressBar(
                    progress: progress,
                    currentLabel: DotMatrixWaveView.formatTime(viewModel.elapsedMs),
                    endLabel: DotMatrixWaveView.formatTime(viewModel.durationMs),
                    divisions: 32,
                    seekSessionKey: viewModel.currentTrackSessionKey,
                    onSeekEnd: canSeek ? { ratio in
                        viewModel.seek(ms: Int((ratio * Double(viewModel.durationMs)).rounded()))
                    } : nil
                )
            }
            BraunSignalTriad(states: triad.0, label: triad.1, emphasizeLabel: viewModel.playbackState == .error, colorOverride: triad.2)
                .frame(maxWidth: .infinity, alignment: .center)
        }
    }

    private func bottomTransportDeck(isTight: Bool) -> some View {
        let sec = pal.ink.opacity(0.84)
        let targetH: CGFloat = isTight ? 44 : BraunMetrics.controlTargetHeight
        let playSymbol: BraunSymbol = viewModel.playbackState == .playing ? .pause : (viewModel.playbackState == .generating ? .stop : .play)
        let playLabel = viewModel.playbackState == .playing ? "暂停" : (viewModel.playbackState == .generating ? "停止生成" : "播放")
        return HStack(spacing: 0) {
            deckButton(.sliders, "创作台", sec, targetH) { viewModel.navigate(to: .composer) }
            deckButton(.skipPrevious, "上一首", sec, targetH) { viewModel.previousTrack() }
            BraunTransportPlayButton(symbol: playSymbol, label: playLabel, color: pal.ink) { viewModel.togglePlayPause() }
                .frame(maxWidth: .infinity, minHeight: targetH)
            deckButton(.skipNext, "下一首", sec, targetH) { viewModel.nextTrack() }
            deckButton(.musicList, "电台库", sec, targetH) { viewModel.navigate(to: .library(.playlist)) }
        }
    }

    private func deckButton(_ symbol: BraunSymbol, _ label: String, _ color: Color, _ targetH: CGFloat, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            BraunIcon(symbol, size: 22, color: color)
                .frame(maxWidth: .infinity, minHeight: targetH)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }
}

/// Compact desktop mini-radio bar displayed when chassis height is below 360pt.
public struct MiniRadioBarView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal

    public init(viewModel: RadioViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        let isBooting = viewModel.isBootstrappingModel
        let isGenerating = viewModel.playbackState == .generating
        let progress = viewModel.durationMs > 0
            ? min(1, max(0, Double(viewModel.elapsedMs) / Double(viewModel.durationMs)))
            : 0
        let triad: ([TriadLedState], String, Color?) = {
            if isBooting {
                return (triadStatesForProgress(viewModel.bootProgress), viewModel.bootStageCaption.isEmpty ? "正在准备" : viewModel.bootStageCaption, nil)
            }
            switch viewModel.playbackState {
            case .generating:
                let pct = viewModel.hasKnownGenerationProgress ? " · \(Int((viewModel.generationProgressFraction * 100).rounded()))%" : ""
                return (triadStatesForProgress(viewModel.generationProgressFraction, allReady: viewModel.progress.stage == .done), "\(viewModel.generationStageLabel)\(pct)", nil)
            case .playing:
                return ([.done, .done, .done], "播放中", nil)
            case .paused:
                return ([.done, .done, .idle], "已暂停", nil)
            case .error:
                return ([.active, .idle, .idle], "信号中断", pal.danger)
            case .idle:
                return ([.idle, .idle, .idle], "已就绪", nil)
            }
        }()

        let statusDotColor: Color = {
            if isBooting || isGenerating { return pal.accent }
            switch viewModel.playbackState {
            case .playing, .generating: return pal.accent
            case .paused: return pal.iconMuted
            case .error: return pal.danger
            case .idle: return pal.ink.opacity(0.24)
            }
        }()

        let playSymbol: BraunSymbol = viewModel.playbackState == .playing ? .pause : ((isGenerating || isBooting) ? .stop : .play)
        let playLabel = viewModel.playbackState == .playing ? "暂停" : ((isGenerating || isBooting) ? "停止" : "播放")

        VStack(spacing: 6) {
            HStack(spacing: 8) {
                Circle()
                    .fill(statusDotColor)
                    .frame(width: 6, height: 6)
                Text(viewModel.currentStation.localizedDisplayName)
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(pal.ink)
                    .lineLimit(1)
                if !isGenerating && !isBooting {
                    Text(triad.1)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(triad.2 ?? pal.iconMuted)
                        .lineLimit(1)
                }
                Spacer(minLength: 6)
                Button { viewModel.requestToggleFavoriteCurrent() } label: {
                    BraunIcon(viewModel.currentTrackIsFavorite ? .heartFilled : .heart, size: 17, color: viewModel.currentTrackIsFavorite ? pal.accent : pal.iconMuted)
                        .frame(width: 30, height: 30)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(viewModel.currentTrackIsFavorite ? "取消收藏" : "收藏当前曲目")
            }

            if isBooting || isGenerating {
                BraunSignalTriad(states: triad.0, label: triad.1, emphasizeLabel: false, colorOverride: triad.2)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .frame(height: 20)
            } else {
                HStack(spacing: 8) {
                    Text(DotMatrixWaveView.formatTime(viewModel.elapsedMs))
                        .font(.system(size: 10.5))
                        .monospacedDigit()
                        .foregroundStyle(pal.iconMuted)
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Capsule()
                                .fill(pal.ink.opacity(pal.isLight ? 0.14 : 0.16))
                            Capsule()
                                .fill(pal.accent)
                                .frame(width: max(0, geo.size.width * progress))
                        }
                    }
                    .frame(height: 3)
                    Text(DotMatrixWaveView.formatTime(viewModel.durationMs))
                        .font(.system(size: 10.5))
                        .monospacedDigit()
                        .foregroundStyle(pal.iconMuted)
                }
                .frame(height: 20)
                .opacity(viewModel.durationMs > 0 ? 1 : 0.45)
            }

            HStack(spacing: 28) {
                Button { viewModel.previousTrack() } label: {
                    BraunIcon(.skipPrevious, size: 19, color: pal.ink.opacity(0.84))
                        .frame(width: 34, height: 34)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("上一首")

                Button {
                    if isBooting { viewModel.cancelBootstrap() } else { viewModel.togglePlayPause() }
                } label: {
                    BraunIcon(playSymbol, size: 24, color: pal.ink)
                        .frame(width: 38, height: 38)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(playLabel)

                Button { viewModel.nextTrack() } label: {
                    BraunIcon(.skipNext, size: 19, color: pal.ink.opacity(0.84))
                        .frame(width: 34, height: 34)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("下一首")
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
    }
}
