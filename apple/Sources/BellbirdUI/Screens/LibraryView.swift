import BellbirdCore
import SwiftUI

/// In-chassis 3-subview archive: station recent plays hub with tonal
/// links into favorites and zero-bracket lyric drafts.
public struct LibraryView: View {
    public let viewModel: RadioViewModel
    public let section: LibrarySection
    public let onRevealFile: ((URL) -> Void)?
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    @Environment(\.braunLanguage) private var lang
    @Environment(\.braunPanelStyle) private var panelStyle
    @Environment(\.braunMaxDrawerHeight) private var maxDrawerHeight
    @State private var pendingDeleteDraft: LyricDraft?
    @State private var measuredContentHeight: CGFloat?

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

    private func stationDotColor(for stationId: String, isPlaying: Bool) -> Color {
        if isPlaying { return pal.accent }
        guard let st = viewModel.stations.first(where: { $0.id == stationId }) else { return pal.iconMuted.opacity(0.6) }
        let targetPal = MorandiPalette.byIndex(st.paletteIndex)
        return (targetPal.isLight && !pal.isLight) ? targetPal.surfaceTop : targetPal.accent
    }

    private func adaptiveScroll<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        let maxScroll: CGFloat? = (panelStyle == .drawer)
            ? maxDrawerHeight.map { max(96, $0 - 44) }
            : nil
        let resolvedHeight: CGFloat? = {
            guard let maxScroll, let measured = measuredContentHeight else { return nil }
            return min(maxScroll, max(64, measured))
        }()

        return ScrollView(showsIndicators: false) {
            content()
                .padding(.horizontal, 20)
                .padding(.bottom, 20)
        }
        .braunSoftScrollEdge(.vertical)
        .onScrollGeometryChange(for: CGFloat.self, of: { $0.contentSize.height }) { _, newHeight in
            guard panelStyle == .drawer, newHeight > 0 else { return }
            if let current = measuredContentHeight, abs(current - newHeight) < 0.5 { return }
            measuredContentHeight = newHeight
        }
        .frame(height: resolvedHeight)
        .frame(maxHeight: maxScroll)
    }

    private var playlistHub: some View {
        let stationTracks = viewModel.recentTracks.filter { $0.stationId == viewModel.currentStation.id }
        let favoriteIds = Set(viewModel.favorites.map(\.id))
        return VStack(spacing: 0) {
            ChassisHeaderBar(s.recentHeader(viewModel.currentStation.displayName(in: lang))) { viewModel.popRoute() }
            adaptiveScroll {
                VStack(alignment: .leading, spacing: 14) {
                    HStack(spacing: 10) {
                        tonalTile(.heart, s.favorites, viewModel.favorites.count) { viewModel.navigate(to: .library(.favorites)) }
                        tonalTile(.music, s.lyrics, viewModel.lyricDrafts.count) { viewModel.navigate(to: .library(.lyrics)) }
                    }
                    .padding(.top, 2)

                    if stationTracks.isEmpty {
                        emptyHint(s.recentEmpty)
                    } else {
                        LazyVStack(spacing: 0) {
                            ForEach(Array(stationTracks.enumerated()), id: \.element.id) { index, trk in
                                let isPlaying = trk.id == viewModel.currentTrackSessionKey
                                let isLast = index == stationTracks.count - 1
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
                                        leadingDot(color: stationDotColor(for: trk.stationId, isPlaying: isPlaying), isPlaying: isPlaying)
                                        trackTitleDate(title: display, createdAtMs: trk.createdAtMs, highlight: isPlaying)
                                        Spacer(minLength: 8)
                                        if favoriteIds.contains(trk.id) {
                                            BraunIcon(.heartFilled, size: 13, color: pal.accent)
                                        }
                                        Text(DotMatrixWaveView.formatTime(trk.durationMs))
                                            .font(.system(size: 12, weight: .medium))
                                            .monospacedDigit()
                                            .foregroundStyle(isPlaying ? pal.accent : pal.iconMuted)
                                            .lineLimit(1)
                                    }
                                    .padding(.vertical, 12)
                                    .overlay(alignment: .bottom) {
                                        if !isLast { insetDivider }
                                    }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                }
            }
        }
    }

    private var favoritesView: some View {
        VStack(spacing: 0) {
            ChassisHeaderBar(s.favorites) { viewModel.popRoute() }
            adaptiveScroll {
                LazyVStack(spacing: 0) {
                    if viewModel.favorites.isEmpty {
                        emptyHint(s.favoritesEmpty)
                    }
                    ForEach(Array(viewModel.favorites.enumerated()), id: \.element.id) { index, fav in
                        let isPlaying = fav.id == viewModel.currentTrackSessionKey
                        let isLast = index == viewModel.favorites.count - 1
                        let display = RadioViewModel.displayTitle(
                            for: fav.title,
                            station: viewModel.station(forId: fav.stationId),
                            seed: fav.seed,
                            language: lang,
                            isInstrumentalAutoTitle: fav.lyrics.isEmpty && fav.lyricId == nil
                        )
                        let hasLyrics = !fav.lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        HStack(spacing: 12) {
                            Button {
                                viewModel.playFavorite(fav)
                                viewModel.popToRoot()
                            } label: {
                                HStack(spacing: 12) {
                                    leadingDot(color: stationDotColor(for: fav.stationId, isPlaying: isPlaying), isPlaying: isPlaying)
                                    trackTitleDate(title: display, createdAtMs: fav.createdAtMs, highlight: isPlaying)
                                    Spacer(minLength: 8)
                                    Text(DotMatrixWaveView.formatTime(fav.durationMs))
                                        .font(.system(size: 12, weight: .medium))
                                        .monospacedDigit()
                                        .foregroundStyle(isPlaying ? pal.accent : pal.iconMuted)
                                        .lineLimit(1)
                                }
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
                                BraunIcon(.more, size: 16, color: pal.iconMuted)
                                    .braunBareIconHover(size: 30)
                            }
                            .braunPlainMenu()
                            .fixedSize()
                            .padding(.trailing, -7)
                            .accessibilityLabel(s.moreActionsLabel)
                        }
                        .padding(.vertical, 10)
                        .overlay(alignment: .bottom) {
                            if !isLast { insetDivider }
                        }
                    }
                }
            }
        }
    }

    private var lyricsView: some View {
        VStack(spacing: 0) {
            ChassisHeaderBar(s.lyrics, onBack: { viewModel.popRoute() }) {
                Button { viewModel.navigate(to: .lyrics(nil)) } label: {
                    BraunIcon(.plus, size: 16, color: pal.accent)
                        .braunBareIconHover(size: 32)
                }
                .buttonStyle(.plain)
                .help(s.writeSongTitle)
                .accessibilityLabel(s.writeSongTitle)
            }
            adaptiveScroll {
                LazyVStack(spacing: 0) {
                    if viewModel.lyricDrafts.isEmpty {
                        emptyHint(s.lyricsEmpty)
                    }
                    ForEach(Array(viewModel.lyricDrafts.enumerated()), id: \.element.id) { index, draft in
                        let isLast = index == viewModel.lyricDrafts.count - 1
                        let preview = firstLyricLine(draft.text)
                        HStack(alignment: .center, spacing: 10) {
                            Button { viewModel.navigate(to: .lyrics(draft)) } label: {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(s.draftTitle(for: draft.title))
                                        .font(.system(size: 14.5, weight: .medium))
                                        .foregroundStyle(pal.ink)
                                        .lineLimit(1)
                                    Text(preview.isEmpty ? s.blankDraft : preview)
                                        .font(.system(size: 12.5))
                                        .foregroundStyle(pal.iconMuted)
                                        .lineLimit(1)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)

                            Button { viewModel.toggleLyricInRadioPool(id: draft.id) } label: {
                                HStack(spacing: 5) {
                                    Circle()
                                        .fill(draft.inRadioPool ? pal.accent : pal.iconMuted.opacity(0.45))
                                        .frame(width: 5.5, height: 5.5)
                                    Text(draft.inRadioPool ? s.autoPick : s.manualOnly)
                                        .font(.system(size: 11.5, weight: .medium))
                                        .foregroundStyle(draft.inRadioPool ? pal.inkSecondary : pal.iconMuted)
                                        .lineLimit(1)
                                }
                                .padding(.horizontal, 9)
                                .frame(height: 26)
                                .background(Capsule().fill(draft.inRadioPool ? pal.ink.opacity(pal.isLight ? 0.055 : 0.075) : .clear))
                                .contentShape(Capsule())
                            }
                            .buttonStyle(.plain)

                            if !draft.isBuiltIn {
                                LibraryHoverTrashButton(label: s.deleteDraft) {
                                    pendingDeleteDraft = draft
                                }
                            }
                        }
                        .padding(.vertical, 12)
                        .overlay(alignment: .bottom) {
                            if !isLast {
                                Rectangle()
                                    .fill(pal.ink.opacity(0.07))
                                    .frame(height: 0.5)
                            }
                        }
                    }
                }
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

    private func leadingDot(color: Color, isPlaying: Bool) -> some View {
        ZStack {
            if isPlaying {
                Circle()
                    .fill(color.opacity(0.22))
                    .frame(width: 13, height: 13)
            }
            Circle()
                .fill(color)
                .frame(width: 7, height: 7)
        }
        .frame(width: 13, height: 13)
    }

    private var insetDivider: some View {
        Rectangle()
            .fill(pal.ink.opacity(0.07))
            .frame(height: 0.5)
            .padding(.leading, 25)
    }

    private func trackTitleDate(title: String, createdAtMs: Int64, highlight: Bool) -> some View {
        let dateText = formatDate(createdAtMs)
        return VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(size: 14.5, weight: highlight ? .semibold : .medium))
                .foregroundStyle(highlight ? pal.accent : pal.ink)
                .lineLimit(1)
            if !dateText.isEmpty {
                Text(dateText)
                    .font(.system(size: 11.5))
                    .monospacedDigit()
                    .foregroundStyle(pal.iconMuted)
                    .lineLimit(1)
            }
        }
    }

    private func tonalTile(_ icon: BraunSymbol, _ title: String, _ count: Int, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 8) {
                BraunIcon(icon, size: 15.5, color: pal.accent)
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
                BraunIcon(.chevronRight, size: 11.5, color: pal.iconMuted)
            }
            .padding(.horizontal, 12)
            .frame(height: 46)
            .frame(maxWidth: .infinity)
            .braunTonalWell()
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func emptyHint(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 13))
            .foregroundStyle(pal.iconMuted)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.vertical, 18)
    }

    private func firstLyricLine(_ raw: String) -> String {
        for block in parseLyricsToBlocks(raw) where block.kind.isVocal {
            let line = block.text
                .components(separatedBy: .newlines)
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .first { !$0.isEmpty }
            if let line { return line }
        }
        return ""
    }

    private func formatDate(_ ms: Int64) -> String {
        guard ms > 0 else { return "" }
        return Date(timeIntervalSince1970: Double(ms) / 1_000)
            .formatted(.dateTime.month().day().locale(lang.locale))
    }
}

private struct LibraryHoverTrashButton: View {
    let label: String
    let action: () -> Void
    @Environment(\.braunPalette) private var pal
    @State private var isHovered = false

    var body: some View {
        Button(action: action) {
            BraunIcon(.trash, size: 14.5, color: isHovered ? pal.danger : pal.iconMuted.opacity(0.28))
                .braunBareIconHover(size: 28)
        }
        .buttonStyle(.plain)
        .onHover { isHovered = $0 }
        .accessibilityLabel(label)
    }
}
