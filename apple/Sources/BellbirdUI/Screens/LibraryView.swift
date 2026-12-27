import BellbirdCore
import SwiftUI

/// In-chassis 3-subview archive: station recent plays hub with compact glass
/// links into favorites and zero-bracket lyric drafts.
public struct LibraryView: View {
    public let viewModel: RadioViewModel
    public let section: LibrarySection
    public let onRevealFile: ((URL) -> Void)?
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    @Environment(\.braunLanguage) private var lang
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
            ChassisHeaderBar(s.recentHeader(viewModel.currentStation.displayName(in: lang))) { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 14) {
                    BraunGlassContainer(spacing: 10) {
                        HStack(spacing: 10) {
                            glassTile(.heart, s.favorites, viewModel.favorites.count) { viewModel.navigate(to: .library(.favorites)) }
                            glassTile(.music, s.lyrics, viewModel.lyricDrafts.count) { viewModel.navigate(to: .library(.lyrics)) }
                        }
                    }
                    if stationTracks.isEmpty {
                        emptyHint(s.recentEmpty)
                    } else {
                        LazyVStack(spacing: 0) {
                            ForEach(stationTracks) { trk in
                                let isPlaying = trk.id == viewModel.currentTrackSessionKey
                                let display = RadioViewModel.displayTitle(
                                    for: trk.title,
                                    station: viewModel.station(forId: trk.stationId),
                                    seed: trk.seed,
                                    language: lang,
                                    isInstrumentalAutoTitle: trk.lyrics.isEmpty && trk.lyricId == nil
                                )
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
            ChassisHeaderBar(s.favorites) { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                LazyVStack(spacing: 0) {
                    if viewModel.favorites.isEmpty {
                        emptyHint(s.favoritesEmpty)
                    }
                    ForEach(viewModel.favorites) { fav in
                        let display = RadioViewModel.displayTitle(
                            for: fav.title,
                            station: viewModel.station(forId: fav.stationId),
                            seed: fav.seed,
                            language: lang,
                            isInstrumentalAutoTitle: fav.lyrics.isEmpty && fav.lyricId == nil
                        )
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
                                Button(hasLyrics ? s.singAgainWithLyrics : s.moreLikeThis) {
                                    viewModel.playMoreLike(fav)
                                    viewModel.popToRoot()
                                }
                                if let onRevealFile {
                                    Button(s.revealInFinder) {
                                        if let url = viewModel.favoriteWavUrl(id: fav.id) {
                                            onRevealFile(url)
                                        } else {
                                            viewModel.reportStatusNotice(.missingAudioFile)
                                        }
                                    }
                                }
                                Divider()
                                Button(s.unfavorite, role: .destructive) {
                                    viewModel.requestRemoveFavorite(id: fav.id, title: display)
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
                            .accessibilityLabel(s.moreActionsLabel)
                        }
                        .padding(.vertical, 12)
                        .overlay(alignment: .bottom) { BraunHairlineDivider(color: pal.hairline) }
                    }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 24)
            }
        }
    }

    private var lyricsView: some View {
        VStack(spacing: 0) {
            ChassisHeaderBar(s.lyrics, onBack: { viewModel.popRoute() }) {
                Button { viewModel.navigate(to: .lyrics(nil)) } label: {
                    HStack(spacing: 4) {
                        BraunIcon(.plus, size: 14, color: pal.accent)
                        Text(s.writeSongTitle)
                            .font(.system(size: 13.5, weight: .medium))
                            .foregroundStyle(pal.accent)
                    }
                }
                .buttonStyle(.plain)
            }
            ScrollView(showsIndicators: false) {
                LazyVStack(spacing: 0) {
                    if viewModel.lyricDrafts.isEmpty {
                        emptyHint(s.lyricsEmpty)
                    }
                    ForEach(viewModel.lyricDrafts) { draft in
                        let preview = RadioViewModel.cleanLyricPreview(draft.text)
                        HStack(alignment: .top, spacing: 10) {
                            Button { viewModel.navigate(to: .lyrics(draft)) } label: {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(s.draftTitle(for: draft.title))
                                        .font(.system(size: 15, weight: .medium))
                                        .foregroundStyle(pal.ink)
                                    Text(preview.isEmpty ? s.blankDraft : preview)
                                        .font(.system(size: 12.5))
                                        .foregroundStyle(pal.iconMuted)
                                        .lineLimit(2)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)

                            Button { viewModel.toggleLyricInRadioPool(id: draft.id) } label: {
                                Text(draft.inRadioPool ? s.autoPick : s.manualOnly)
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
                                .accessibilityLabel(s.deleteDraft)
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
            s.confirmDeleteDraftTitle(pendingDeleteDraft.map { s.draftTitle(for: $0.title) } ?? ""),
            isPresented: Binding(get: { pendingDeleteDraft != nil }, set: { if !$0 { pendingDeleteDraft = nil } }),
            titleVisibility: .visible
        ) {
            if let draft = pendingDeleteDraft {
                Button(s.delete, role: .destructive) {
                    viewModel.deleteLyricDraft(id: draft.id)
                    pendingDeleteDraft = nil
                }
            }
            Button(s.cancel, role: .cancel) { pendingDeleteDraft = nil }
        } message: {
            Text(s.cannotUndo)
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
            .formatted(.dateTime.month().day().locale(lang.locale))
    }
}
