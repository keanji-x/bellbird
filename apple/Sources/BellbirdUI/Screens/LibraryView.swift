import BellbirdCore
import SwiftUI

/// In-chassis 3-subview archive: station recent plays hub with compact glass
/// links into favorites and zero-bracket lyric drafts.
public struct LibraryView: View {
    public let viewModel: RadioViewModel
    public let section: LibrarySection
    public let onRevealFile: ((URL) -> Void)?
    @Environment(\.braunPalette) private var pal
    @State private var pendingUnfavorite: FavoriteTrack?
    @State private var pendingDeleteDraft: LyricDraft?

    public init(viewModel: RadioViewModel, section: LibrarySection, onRevealFile: ((URL) -> Void)? = nil) {
        self.viewModel = viewModel
        self.section = section
        self.onRevealFile = onRevealFile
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
        let favoriteIds = Set(viewModel.favorites.map(\.id))
        return VStack(spacing: 0) {
            ChassisHeaderBar("\(viewModel.currentStation.localizedDisplayName) · 最近播放") { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 14) {
                    BraunGlassContainer(spacing: 10) {
                        HStack(spacing: 10) {
                            glassTile(.heart, "收藏", viewModel.favorites.count) { viewModel.navigate(to: .library(.favorites)) }
                            glassTile(.music, "词稿", viewModel.lyricDrafts.count) { viewModel.navigate(to: .library(.lyrics)) }
                        }
                    }
                    if stationTracks.isEmpty {
                        emptyHint("听过的歌会留在这里")
                    } else {
                        LazyVStack(spacing: 0) {
                            ForEach(stationTracks) { trk in
                                let isPlaying = trk.id == viewModel.currentTrackSessionKey
                                let display = RadioViewModel.displayTitle(for: trk.title, station: viewModel.station(forId: trk.stationId))
                                Button {
                                    viewModel.playCachedTrack(trk)
                                    viewModel.popToRoot()
                                } label: {
                                    HStack(spacing: 12) {
                                        if isPlaying { BraunIcon(.waveform, size: 16, color: pal.accent).frame(width: 20) }
                                        trackMeta(title: display, durationMs: trk.durationMs, createdAtMs: trk.createdAtMs, highlight: isPlaying)
                                        Spacer()
                                        if favoriteIds.contains(trk.id) {
                                            BraunIcon(.heartFilled, size: 14, color: pal.accent)
                                        }
                                    }
                                    .padding(.horizontal, isPlaying ? 12 : 4)
                                    .padding(.vertical, 12)
                                    .background {
                                        if isPlaying {
                                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                                .fill(pal.isLight ? Color.white.opacity(0.50) : Color.white.opacity(0.08))
                                        }
                                    }
                                    .overlay(alignment: .bottom) { if !isPlaying { BraunHairlineDivider(color: pal.hairline) } }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 24)
            }
        }
    }

    private var favoritesView: some View {
        VStack(spacing: 0) {
            ChassisHeaderBar("收藏") { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                LazyVStack(spacing: 0) {
                    if viewModel.favorites.isEmpty {
                        emptyHint("播放时点右上心形即可留存")
                    }
                    ForEach(viewModel.favorites) { fav in
                        let display = RadioViewModel.displayTitle(for: fav.title, station: viewModel.station(forId: fav.stationId))
                        let hasLyrics = !fav.lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        HStack(spacing: 10) {
                            Button {
                                viewModel.playFavorite(fav)
                                viewModel.popToRoot()
                            } label: {
                                trackMeta(title: display, durationMs: fav.durationMs, createdAtMs: fav.createdAtMs, highlight: false)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)

                            Menu {
                                Button(hasLyrics ? "用这首词再唱" : "同台再作") {
                                    viewModel.playMoreLike(fav)
                                    viewModel.popToRoot()
                                }
                                if let onRevealFile {
                                    Button("在访达中显示") {
                                        if let url = viewModel.favoriteWavUrl(id: fav.id) {
                                            onRevealFile(url)
                                        } else {
                                            viewModel.statusMessage = "未找到音频文件"
                                        }
                                    }
                                }
                                Divider()
                                Button("取消收藏", role: .destructive) {
                                    pendingUnfavorite = fav
                                }
                            } label: {
                                Text("⋯")
                                    .font(.system(size: 16, weight: .semibold))
                                    .foregroundStyle(pal.iconMuted)
                                    .frame(width: 32, height: 32)
                                    .contentShape(Rectangle())
                            }
                            #if os(macOS)
                            .menuStyle(.borderlessButton)
                            #endif
                            .menuIndicator(.hidden)
                            .fixedSize()
                            .accessibilityLabel("更多操作")
                        }
                        .padding(.vertical, 12)
                        .overlay(alignment: .bottom) { BraunHairlineDivider(color: pal.hairline) }
                    }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 24)
            }
        }
        .confirmationDialog(
            "取消收藏「\(pendingUnfavorite.map { RadioViewModel.displayTitle(for: $0.title, station: viewModel.station(forId: $0.stationId)) } ?? "")」？",
            isPresented: Binding(get: { pendingUnfavorite != nil }, set: { if !$0 { pendingUnfavorite = nil } }),
            titleVisibility: .visible
        ) {
            if let fav = pendingUnfavorite {
                Button("取消收藏", role: .destructive) {
                    viewModel.removeFavorite(id: fav.id)
                    pendingUnfavorite = nil
                }
            }
            Button("保留", role: .cancel) { pendingUnfavorite = nil }
        }
    }

    private var lyricsView: some View {
        VStack(spacing: 0) {
            ChassisHeaderBar("词稿", onBack: { viewModel.popRoute() }) {
                Button { viewModel.navigate(to: .lyrics(nil)) } label: {
                    HStack(spacing: 4) {
                        BraunIcon(.plus, size: 14, color: pal.accent)
                        Text("写一首歌")
                            .font(.system(size: 13.5, weight: .medium))
                            .foregroundStyle(pal.accent)
                    }
                }
                .buttonStyle(.plain)
            }
            ScrollView(showsIndicators: false) {
                LazyVStack(spacing: 0) {
                    ForEach(viewModel.lyricDrafts) { draft in
                        let preview = RadioViewModel.cleanLyricPreview(draft.text)
                        HStack(alignment: .top, spacing: 10) {
                            Button { viewModel.navigate(to: .lyrics(draft)) } label: {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(draft.title)
                                        .font(.system(size: 15, weight: .medium))
                                        .foregroundStyle(pal.ink)
                                    Text(preview.isEmpty ? "空白词稿" : preview)
                                        .font(.system(size: 12.5))
                                        .foregroundStyle(pal.iconMuted)
                                        .lineLimit(2)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)

                            Button { viewModel.toggleLyricInRadioPool(id: draft.id) } label: {
                                Text(draft.inRadioPool ? "随机选用" : "仅手动")
                                    .font(.system(size: 11.5, weight: .medium))
                                    .foregroundStyle(draft.inRadioPool ? pal.accent : pal.iconMuted)
                                    .padding(.horizontal, 8)
                                    .frame(height: 28)
                                    .braunGlassSurface(cornerRadius: 8, interactive: true)
                            }
                            .buttonStyle(.plain)

                            if !draft.isBuiltIn {
                                Button { pendingDeleteDraft = draft } label: {
                                    BraunIcon(.trash, size: 15, color: pal.danger)
                                        .frame(width: 28, height: 28)
                                        .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel("删除词稿")
                            }
                        }
                        .padding(.vertical, 12)
                        .overlay(alignment: .bottom) { BraunHairlineDivider(color: pal.hairline) }
                    }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 24)
            }
        }
        .confirmationDialog(
            "删除词稿「\(pendingDeleteDraft?.title ?? "")」？",
            isPresented: Binding(get: { pendingDeleteDraft != nil }, set: { if !$0 { pendingDeleteDraft = nil } }),
            titleVisibility: .visible
        ) {
            if let draft = pendingDeleteDraft {
                Button("删除", role: .destructive) {
                    viewModel.deleteLyricDraft(id: draft.id)
                    pendingDeleteDraft = nil
                }
            }
            Button("取消", role: .cancel) { pendingDeleteDraft = nil }
        } message: {
            Text("删除后无法恢复。")
        }
    }

    private func trackMeta(title: String, durationMs: Int, createdAtMs: Int64, highlight: Bool) -> some View {
        let dateText = formatDate(createdAtMs)
        let subtitle = dateText.isEmpty
            ? DotMatrixWaveView.formatTime(durationMs)
            : "\(DotMatrixWaveView.formatTime(durationMs)) · \(dateText)"
        return VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 14.5, weight: highlight ? .semibold : .medium))
                .foregroundStyle(highlight ? pal.accent : pal.ink)
                .lineLimit(1)
            Text(subtitle)
                .font(.system(size: 12))
                .monospacedDigit()
                .foregroundStyle(pal.iconMuted)
        }
    }

    private func glassTile(_ icon: BraunSymbol, _ title: String, _ count: Int, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 8) {
                BraunIcon(icon, size: 16, color: pal.accent)
                Text(title)
                    .font(.system(size: 13.5, weight: .medium))
                    .foregroundStyle(pal.ink)
                    .lineLimit(1)
                Spacer(minLength: 4)
                if count > 0 {
                    Text("\(count)")
                        .font(.system(size: 12.5))
                        .monospacedDigit()
                        .foregroundStyle(pal.iconMuted)
                }
                BraunIcon(.chevronRight, size: 12, color: pal.iconMuted)
            }
            .padding(.horizontal, 12)
            .frame(height: 46)
            .frame(maxWidth: .infinity)
            .braunGlassSurface(cornerRadius: 12, interactive: true)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func emptyHint(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 13))
            .foregroundStyle(pal.iconMuted)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.vertical, 20)
    }

    private func formatDate(_ ms: Int64) -> String {
        guard ms > 0 else { return "" }
        return Date(timeIntervalSince1970: Double(ms) / 1_000)
            .formatted(.dateTime.month().day())
    }
}
