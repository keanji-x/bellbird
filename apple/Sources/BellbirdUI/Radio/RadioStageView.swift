import BellbirdCore
import SwiftUI

/// Primary Infinity FM stage: top badge + station title, recessed dial,
/// perforated dot-matrix wave, 3-step composing bar, lyrics, and 5-key deck.
public struct RadioStageView: View {
    public let viewModel: RadioViewModel
    public init(viewModel: RadioViewModel) { self.viewModel = viewModel }
    private var palette: MorandiPalette { viewModel.palette }

    public var body: some View {
        VStack(spacing: 0) {
            topBar
            Spacer(minLength: 14)
            BraunDialView(stations: viewModel.stations, currentStation: viewModel.currentStation, palette: palette) {
                viewModel.selectStation($0)
            }
            Spacer(minLength: 18)
            DotMatrixWaveView(
                seedKey: viewModel.currentTitle.isEmpty ? viewModel.currentStation.id : viewModel.currentTitle,
                elapsedMs: viewModel.elapsedMs, durationMs: viewModel.durationMs,
                cumulativeListeningMs: viewModel.cumulativeListeningMs,
                isFavorite: viewModel.currentTrackIsFavorite,
                canSeek: viewModel.playbackState == .playing || viewModel.playbackState == .paused,
                palette: palette, onSeekMs: { viewModel.seek(ms: $0) },
                onToggleFavorite: { viewModel.toggleFavoriteCurrent() }
            )
            if viewModel.playbackState == .generating {
                composingStepsBar.padding(.top, 14)
            }
            lyricsPreview.padding(.top, 16)
            Spacer(minLength: 16)
            BraunHairlineDivider(color: palette.hairline)
            bottomTransportDeck.padding(.top, 10)
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 18)
    }

    private var topBar: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button { viewModel.activeSheet = .modelSetup } label: {
                HStack(spacing: 4) {
                    Text(viewModel.isDemoMode ? "DEMO" : "ACE Flash ⚡")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .tracking(0.8)
                    Image(systemName: "chevron.right").font(.system(size: 9, weight: .semibold))
                }
                .foregroundStyle(viewModel.isDemoMode ? palette.warning : palette.accent)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("模型与算力设置")

            HStack(alignment: .firstTextBaseline) {
                Button { viewModel.activeSheet = .tune } label: {
                    HStack(spacing: 6) {
                        Text(viewModel.currentStation.name).font(.system(size: 28, weight: .medium)).foregroundStyle(palette.ink)
                        Image(systemName: "chevron.down").font(.system(size: 13, weight: .medium)).foregroundStyle(palette.iconMuted)
                    }
                }
                .buttonStyle(.plain)
                Spacer()
                Text("\(viewModel.currentStation.formattedFrequency) MHz")
                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                    .foregroundStyle(palette.inkSecondary)
            }
        }
    }

    private var composingStepsBar: some View {
        let activeStep = viewModel.progress.stage.uiStepIndex
        let labels = ["编排", "合成", "解码"]
        return HStack(spacing: 8) {
            ForEach(0..<labels.count, id: \.self) { idx in
                VStack(alignment: .leading, spacing: 4) {
                    Rectangle().fill(idx <= activeStep ? palette.accent : palette.hairline).frame(height: 1.5)
                    Text(labels[idx])
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(idx == activeStep ? palette.ink : palette.inkSecondary.opacity(0.65))
                }
            }
        }
    }

    private var lyricsPreview: some View {
        let lines = RadioViewModel.visibleVocalLines(from: viewModel.currentLyrics)
        let activeIdx = RadioViewModel.activeLyricLineIndex(lines: lines, elapsedMs: viewModel.elapsedMs, durationMs: viewModel.durationMs, timings: viewModel.currentLyricTimings)
        return Button { viewModel.activeSheet = .lyrics } label: {
            VStack(spacing: 6) {
                if lines.isEmpty {
                    Text(viewModel.currentTitle.isEmpty ? "准备就绪，轻按播放开启电台" : viewModel.currentTitle)
                        .font(.system(size: 14)).foregroundStyle(palette.inkSecondary).lineLimit(1)
                    Text("轻点管理词稿与电台池").font(.system(size: 11)).foregroundStyle(palette.iconMuted.opacity(0.8))
                } else {
                    let start = max(0, (activeIdx ?? 0) - 1)
                    let end = min(lines.count, start + 3)
                    ForEach(start..<end, id: \.self) { idx in
                        Text(lines[idx])
                            .font(.system(size: idx == activeIdx ? 15 : 13, weight: idx == activeIdx ? .medium : .regular))
                            .foregroundStyle(idx == activeIdx ? palette.ink : palette.inkSecondary.opacity(0.65))
                            .lineLimit(1)
                    }
                }
            }
            .frame(maxWidth: .infinity, minHeight: 58)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private var bottomTransportDeck: some View {
        let sec = palette.ink.opacity(0.82)
        let playIcon = viewModel.playbackState == .playing ? "pause.fill" : (viewModel.playbackState == .generating ? "stop.fill" : "play.fill")
        let playLabel = viewModel.playbackState == .playing ? "暂停" : (viewModel.playbackState == .generating ? "停止生成" : "播放")
        return HStack {
            deckButton("slider.horizontal.3", "调频", sec) { viewModel.activeSheet = .tune }
            deckButton("backward.end", "上一首", sec) { viewModel.previousTrack() }
            BraunPlayButton(systemName: playIcon, label: playLabel, color: palette.ink) { viewModel.togglePlayPause() }
                .frame(maxWidth: .infinity, minHeight: BraunMetrics.controlTargetHeight)
            deckButton("forward.end", "下一首", sec) { viewModel.nextTrack() }
            deckButton("music.note.list", "电台库", sec) { viewModel.activeSheet = .library }
        }
    }

    private func deckButton(_ icon: String, _ label: String, _ color: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.system(size: 19, weight: .light))
                .foregroundStyle(color)
                .frame(maxWidth: .infinity, minHeight: BraunMetrics.controlTargetHeight)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }
}
