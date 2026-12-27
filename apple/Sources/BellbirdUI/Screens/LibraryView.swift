import BellbirdCore
import SwiftUI

/// In-chassis 3-subview archive: playlist hub with dual glass tiles drilling
/// into favorites or zero-bracket lyric drafts.
public struct LibraryView: View {
    public let viewModel: RadioViewModel
    public let section: LibrarySection
    public let onRevealFile: ((URL) -> Void)?
    @Environment(\.braunPalette) private var pal

    public init(viewModel: RadioViewModel, section: LibrarySection, onRevealFile: ((URL) -> Void)? = nil) {
        (self.viewModel, self.section, self.onRevealFile) = (viewModel, section, onRevealFile)
    }

    public var body: some View {
        switch section {
        case .playlist: playlistHub
        case .favorites: favoritesView
        case .lyrics: lyricsView
        }
    }

    private var playlistHub: some View {
        let stationTracks = viewModel.recentTracks.filter { $0.stationId == viewModel.currentStation.id }
        return VStack(spacing: 0) {
            ChassisHeaderBar("电台库") { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 14) {
                    HStack(spacing: 10) {
                        glassTile(.heart, "我的收藏", viewModel.favorites.count) { viewModel.navigate(to: .library(.favorites)) }
                        glassTile(.music, "词稿", viewModel.lyricDrafts.count) { viewModel.navigate(to: .library(.lyrics)) }
                    }
                    BraunSectionHeader("本台播放列表", trailingTitle: "\(stationTracks.count) 首")
                    if stationTracks.isEmpty {
                        emptyHint("暂无已缓存曲目，播放后将自动归档至此。")
                    } else {
                        VStack(spacing: 0) {
                            ForEach(stationTracks) { trk in
                                let isPlaying = trk.id == viewModel.currentTrackSessionKey
                                Button {
                                    viewModel.playCachedTrack(trk)
                                    viewModel.popToRoot()
                                } label: {
                                    HStack(spacing: 12) {
                                        if isPlaying { BraunIcon(.waveform, size: 16, color: pal.accent).frame(width: 20) }
                                        trackMeta(title: trk.title, bpm: trk.bpm, durationMs: trk.durationMs, createdAtMs: trk.createdAtMs, highlight: isPlaying)
                                        Spacer()
                                        if viewModel.favorites.contains(where: { $0.id == trk.id }) { BraunIcon(.heartFilled, size: 14, color: pal.accent) }
                                    }
                                    .padding(.horizontal, isPlaying ? 12 : 4).padding(.vertical, 12)
                                    .background { if isPlaying { RoundedRectangle(cornerRadius: 10, style: .continuous).fill(pal.isLight ? Color.white.opacity(0.55) : Color.white.opacity(0.08)) } }
                                    .overlay(alignment: .bottom) { if !isPlaying { BraunHairlineDivider(color: pal.hairline) } }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                }
                .padding(.horizontal, 20).padding(.bottom, 24)
            }
        }
    }

    private var favoritesView: some View {
        VStack(spacing: 0) {
            ChassisHeaderBar("我的收藏") { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                VStack(spacing: 0) {
                    if viewModel.favorites.isEmpty { emptyHint("暂无收藏曲目。播放时轻点右上心形即可留存。") }
                    ForEach(viewModel.favorites) { fav in
                        HStack(spacing: 10) {
                            Button {
                                viewModel.playFavorite(fav)
                                viewModel.popToRoot()
                            } label: {
                                trackMeta(title: fav.title, bpm: fav.bpm, durationMs: fav.durationMs, createdAtMs: fav.createdAtMs, highlight: false)
                                    .frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            pillButton("再来一首", accent: true) {
                                viewModel.playMoreLike(fav)
                                viewModel.popToRoot()
                            }
                            if let onRevealFile, let url = viewModel.favoriteWavUrl(id: fav.id) {
                                iconButton(.folder, pal.iconMuted, "在访达中显示") { onRevealFile(url) }
                            }
                            iconButton(.trash, pal.danger, "取消收藏") { viewModel.removeFavorite(id: fav.id) }
                        }
                        .padding(.vertical, 12).overlay(alignment: .bottom) { BraunHairlineDivider(color: pal.hairline) }
                    }
                }
                .padding(.horizontal, 20).padding(.bottom, 24)
            }
        }
    }

    private var lyricsView: some View {
        VStack(spacing: 0) {
            ChassisHeaderBar("词稿", onBack: { viewModel.popRoute() }) {
                Button { viewModel.navigate(to: .lyrics(nil)) } label: {
                    HStack(spacing: 4) {
                        BraunIcon(.plus, size: 14, color: pal.accent)
                        Text("写一首歌").font(.system(size: 13.5, weight: .medium)).foregroundStyle(pal.accent)
                    }
                }
                .buttonStyle(.plain)
            }
            ScrollView(showsIndicators: false) {
                VStack(spacing: 0) {
                    ForEach(viewModel.lyricDrafts) { draft in
                        let preview = RadioViewModel.cleanLyricPreview(draft.text)
                        HStack(alignment: .top, spacing: 10) {
                            Button { viewModel.navigate(to: .lyrics(draft)) } label: {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(draft.title).font(.system(size: 15, weight: .medium)).foregroundStyle(pal.ink)
                                    Text(preview.isEmpty ? "空白词稿" : preview).font(.system(size: 12.5)).foregroundStyle(pal.iconMuted).lineLimit(2)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            pillButton(draft.inRadioPool ? "电台池" : "加入池", accent: draft.inRadioPool) { viewModel.toggleLyricInRadioPool(id: draft.id) }
                            if !draft.isBuiltIn {
                                iconButton(.trash, pal.danger, "删除词稿") { viewModel.deleteLyricDraft(id: draft.id) }
                            }
                        }
                        .padding(.vertical, 12).overlay(alignment: .bottom) { BraunHairlineDivider(color: pal.hairline) }
                    }
                }
                .padding(.horizontal, 20).padding(.bottom, 24)
            }
        }
    }

    private func trackMeta(title: String, bpm: Int, durationMs: Int, createdAtMs: Int64, highlight: Bool) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.system(size: 14.5, weight: highlight ? .semibold : .medium)).foregroundStyle(highlight ? pal.accent : pal.ink).lineLimit(1)
            Text("\(bpm) BPM · \(DotMatrixWaveView.formatTime(durationMs)) · \(formatDate(createdAtMs))").font(.system(size: 12)).monospacedDigit().foregroundStyle(pal.iconMuted)
        }
    }

    private func glassTile(_ icon: BraunSymbol, _ title: String, _ count: Int, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 8) {
                BraunIcon(icon, size: 16, color: pal.accent)
                Text(title).font(.system(size: 13.5, weight: .medium)).foregroundStyle(pal.ink).lineLimit(1)
                Spacer(minLength: 4)
                Text("\(count)").font(.system(size: 12.5)).monospacedDigit().foregroundStyle(pal.iconMuted)
                BraunIcon(.chevronRight, size: 12, color: pal.iconMuted)
            }
            .padding(.horizontal, 12).frame(height: 46).frame(maxWidth: .infinity)
            .braunGlassSurface(cornerRadius: 12).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func pillButton(_ label: String, accent: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(label).font(.system(size: 11.5, weight: .medium)).foregroundStyle(accent ? pal.accent : pal.iconMuted)
                .padding(.horizontal, 8).frame(height: 28).braunGlassSurface(cornerRadius: 8)
        }
        .buttonStyle(.plain)
    }

    private func iconButton(_ icon: BraunSymbol, _ color: Color, _ label: String, action: @escaping () -> Void) -> some View {
        Button(action: action) { BraunIcon(icon, size: 15, color: color).frame(width: 28, height: 28) }
            .buttonStyle(.plain).accessibilityLabel(label)
    }

    private func emptyHint(_ text: String) -> some View {
        Text(text).font(.system(size: 13)).foregroundStyle(pal.iconMuted).frame(maxWidth: .infinity, alignment: .leading).padding(.vertical, 20)
    }

    private static let dateFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "MM-dd HH:mm"
        return df
    }()

    private func formatDate(_ ms: Int64) -> String {
        ms > 0 ? Self.dateFormatter.string(from: Date(timeIntervalSince1970: Double(ms) / 1_000)) : ""
    }
}
