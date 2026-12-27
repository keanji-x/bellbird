import BellbirdCore
import SwiftUI

/// Primary Infinity FM stage obeying "one screen, one focal hero":
/// 3-act choreography while generating, Swiss editorial lyrics for vocals,
/// or pure 48×9 dot-matrix wave for instrumentals, anchored by the crystal progress bar.
public struct RadioStageView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal

    public init(viewModel: RadioViewModel) { self.viewModel = viewModel }

    public var body: some View {
        let isGenerating = viewModel.playbackState == .generating
        VStack(spacing: 0) {
            topHeader
                .padding(.horizontal, 24)
            Spacer(minLength: 20)
            heroStage(isGenerating: isGenerating)
            Spacer(minLength: 16)
            if !isGenerating {
                playbackTelemetry
                    .padding(.horizontal, 24)
                    .padding(.bottom, 18)
            }
            bottomTransportDeck
                .padding(.horizontal, 24)
        }
        .padding(.top, 10)
        .padding(.bottom, 18)
    }

    private var topHeader: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button { viewModel.navigate(to: .modelSetup) } label: {
                HStack(spacing: 5) {
                    BraunIcon(.music, size: 12, color: pal.inkSecondary)
                    Text(viewModel.isDemoMode ? "DEMO · FM \(viewModel.currentStation.formattedFrequency)" : "ACE Flash · FM \(viewModel.currentStation.formattedFrequency)")
                        .font(.system(size: 11.5, weight: .semibold))
                        .monospacedDigit()
                        .tracking(0.3)
                        .foregroundStyle(viewModel.isDemoMode ? pal.warning : pal.inkSecondary)
                    BraunIcon(.npuBolt, size: 12, color: viewModel.isDemoMode ? pal.warning : pal.accent)
                    BraunIcon(.chevronRight, size: 11, color: pal.iconMuted)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("模型与算力设置")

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

                Button { viewModel.toggleFavoriteCurrent() } label: {
                    BraunIcon(viewModel.currentTrackIsFavorite ? .heartFilled : .heart, size: 20, color: viewModel.currentTrackIsFavorite ? pal.accent : pal.iconMuted)
                        .frame(width: 36, height: 36)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(viewModel.currentTrackIsFavorite ? "取消收藏" : "收藏当前曲目")

                Button { viewModel.navigate(to: .modelSetup) } label: {
                    BraunIcon(.settings, size: 20, color: pal.iconMuted)
                        .frame(width: 36, height: 36)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("设置与模型管理")
            }
        }
    }

    @ViewBuilder
    private func heroStage(isGenerating: Bool) -> some View {
        let lines = RadioViewModel.visibleVocalLines(from: viewModel.currentLyrics)
        if isGenerating {
            let frac = viewModel.generationProgressFraction
            BraunTuneChoreographyView(
                targetFrequencyMhz: viewModel.currentStation.frequencyMhz,
                fromFrequencyMhz: viewModel.previousStationFrequencyMhz,
                sessionKey: viewModel.currentTrackSessionKey,
                active: true,
                height: 184,
                generationProgress: frac,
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
            let split = splitTitleAndTake(viewModel.currentTitle)
            BraunScriptStageView(
                title: split.title.isEmpty ? viewModel.currentStation.localizedDisplayName : split.title,
                takeIndex: split.take,
                isLocked: viewModel.isLyricLocked,
                onToggleLock: { viewModel.toggleLyricLock() },
                prevLines: Array(lines[max(0, clamped - 2)..<clamped]),
                heroLines: [lines[clamped]],
                nextLines: clamped + 1 < lines.count ? Array(lines[(clamped + 1)..<min(lines.count, clamped + 4)]) : [],
                activeScrollToken: clamped
            )
            .frame(maxWidth: .infinity, maxHeight: 310)
        } else {
            VStack(spacing: 14) {
                DotMatrixWaveView(
                    seedKey: viewModel.currentTrackSessionKey,
                    elapsedMs: viewModel.elapsedMs,
                    durationMs: viewModel.durationMs,
                    canSeek: viewModel.playbackState == .playing || viewModel.playbackState == .paused,
                    seekSessionKey: viewModel.currentTrackSessionKey,
                    onSeekMs: { viewModel.seek(ms: $0) }
                )
                if !viewModel.currentTitle.isEmpty {
                    Text(viewModel.currentTitle)
                        .font(.system(size: 13.5, weight: .medium))
                        .foregroundStyle(pal.inkSecondary)
                        .lineLimit(1)
                }
            }
            .padding(.horizontal, 24)
        }
    }

    private var playbackTelemetry: some View {
        let canSeek = (viewModel.playbackState == .playing || viewModel.playbackState == .paused) && viewModel.durationMs > 0
        let progress = viewModel.durationMs > 0 ? Double(viewModel.elapsedMs) / Double(viewModel.durationMs) : 0
        let triad: ([TriadLedState], String, Color?) = {
            switch viewModel.playbackState {
            case .playing: ([.done, .done, .done], "播放中 · \(viewModel.currentStation.bpm) BPM", nil)
            case .paused: ([.done, .done, .idle], "已暂停 · \(viewModel.currentStation.formattedFrequency) MHz", nil)
            case .error: ([.active, .idle, .idle], "信号中断", pal.danger)
            case .idle, .generating: ([.idle, .idle, .idle], "就绪 · 轻按播放开启电台", nil)
            }
        }()
        return VStack(alignment: .leading, spacing: 10) {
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
            BraunSignalTriad(states: triad.0, label: triad.1, emphasizeLabel: viewModel.playbackState == .error, colorOverride: triad.2)
                .frame(maxWidth: .infinity, alignment: .center)
        }
    }

    private var bottomTransportDeck: some View {
        let sec = pal.ink.opacity(0.84)
        let playSymbol: BraunSymbol = viewModel.playbackState == .playing ? .pause : (viewModel.playbackState == .generating ? .stop : .play)
        let playLabel = viewModel.playbackState == .playing ? "暂停" : (viewModel.playbackState == .generating ? "停止生成" : "播放")
        return HStack(spacing: 0) {
            deckButton(.sliders, "创作台", sec) { viewModel.navigate(to: .composer) }
            deckButton(.skipPrevious, "上一首", sec) { viewModel.previousTrack() }
            BraunTransportPlayButton(symbol: playSymbol, label: playLabel, color: pal.ink) { viewModel.togglePlayPause() }
                .frame(maxWidth: .infinity, minHeight: BraunMetrics.controlTargetHeight)
            deckButton(.skipNext, "下一首", sec) { viewModel.nextTrack() }
            deckButton(.musicList, "电台库", sec) { viewModel.navigate(to: .library(.playlist)) }
        }
    }

    private func deckButton(_ symbol: BraunSymbol, _ label: String, _ color: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            BraunIcon(symbol, size: 22, color: color)
                .frame(maxWidth: .infinity, minHeight: BraunMetrics.controlTargetHeight)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }

    private func splitTitleAndTake(_ raw: String) -> (title: String, take: Int?) {
        let parts = raw.components(separatedBy: " · #")
        if parts.count == 2, let n = Int(parts[1]) { return (parts[0], n) }
        return (raw, nil)
    }
}
