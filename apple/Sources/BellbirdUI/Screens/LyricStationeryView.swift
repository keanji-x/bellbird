import BellbirdCore
import SwiftUI

/// Zero-bracket structured lyric stationery editor compiling back to wire tags on save.
public struct LyricStationeryView: View {
    private enum FocusField: Hashable {
        case title
        case block(UUID)
    }

    public let viewModel: RadioViewModel
    public let editingDraft: LyricDraft?
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    @Environment(\.braunLanguage) private var lang
    @FocusState private var focusField: FocusField?
    @State private var title: String
    @State private var blocks: [LyricBlock]
    @State private var pendingRevealBlockId: UUID?

    public init(viewModel: RadioViewModel, editingDraft: LyricDraft? = nil) {
        self.viewModel = viewModel
        self.editingDraft = editingDraft
        let routeKey = ChassisRoute.lyrics(editingDraft).id
        if let saved = viewModel.lyricEditorDrafts[routeKey] {
            _title = State(initialValue: saved.title)
            _blocks = State(initialValue: saved.blocks)
        } else {
            let rawTitle = editingDraft?.title.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let initialTitle = (rawTitle == "Untitled" || rawTitle == "未命名词稿") ? "" : (editingDraft?.title ?? "")
            _title = State(initialValue: initialTitle)
            let parsed = editingDraft.map { parseLyricsToBlocks($0.text) } ?? []
            _blocks = State(initialValue: parsed.isEmpty ? [LyricBlock(kind: .verse), LyricBlock(kind: .chorus)] : parsed)
        }
    }

    private var routeKey: String { ChassisRoute.lyrics(editingDraft).id }

    private func syncDraft() {
        viewModel.lyricEditorDrafts[routeKey] = LyricEditorDraft(routeKey: routeKey, title: title, blocks: blocks)
    }

    private var compiledText: String { compileBlocksToLyrics(blocks) }

    private var hasSingableLyrics: Bool {
        blocks.contains { $0.kind.isVocal && $0.text.contains { $0.isLetter || $0.isNumber } }
    }

    private func saveDraftOnly() {
        let body = compiledText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !body.isEmpty else { return }
        let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        let isBuiltIn = editingDraft?.isBuiltIn ?? false
        let targetId = (editingDraft != nil && !isBuiltIn)
            ? editingDraft!.id
            : "lyric_\(Int64(Date().timeIntervalSince1970 * 1_000))"
        let hasCjk = body.unicodeScalars.contains { (0x4E00...0x9FFF).contains($0.value) }
        let draft = LyricDraft(
            id: targetId,
            title: cleanTitle,
            text: body,
            languageTag: hasCjk ? "zh-CN" : "en-US",
            isBuiltIn: false,
            inRadioPool: editingDraft?.inRadioPool ?? true,
            updatedAtMs: Int64(Date().timeIntervalSince1970 * 1_000)
        )
        if viewModel.saveLyricDraft(draft) {
            viewModel.popRoute()
        }
    }

    public var body: some View {
        VStack(spacing: 0) {
            ChassisHeaderBar(s.writeSongTitle, onBack: { viewModel.popRoute() }) {
                Button(s.saveDraft) { saveDraftOnly() }
                    .font(.system(size: 13.5, weight: .medium))
                    .foregroundStyle(compiledText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? pal.iconMuted.opacity(0.5) : pal.accent)
                    .buttonStyle(.plain)
                    .disabled(compiledText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }

            ScrollViewReader { proxy in
                ScrollView(showsIndicators: false) {
                    VStack(alignment: .leading, spacing: 18) {
                        TextField(s.songTitlePlaceholder, text: $title)
                            .braunEtchedField(isFocused: focusField == .title, font: .system(size: 22, weight: .medium))
                            .focused($focusField, equals: .title)
                        ForEach($blocks) { $block in
                            let idx = blocks.firstIndex(where: { $0.id == block.id }) ?? 0
                            blockRow(index: idx, block: $block)
                                .id(block.id)
                                .onAppear {
                                    let mountedId = block.id
                                    guard pendingRevealBlockId == mountedId else { return }
                                    pendingRevealBlockId = nil
                                    if block.kind != .instrumental {
                                        focusField = .block(mountedId)
                                    }
                                    withAnimation(.easeInOut(duration: 0.2)) {
                                        proxy.scrollTo(mountedId, anchor: .bottom)
                                    }
                                }
                        }
                    }
                    .padding(.horizontal, 20)
                    .padding(.top, 4)
                    .padding(.bottom, 20)
                }
                .braunSoftScrollEdge(.vertical)

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(LyricSectionKind.allCases, id: \.self) { kind in
                            Button {
                                let newBlock = LyricBlock(kind: kind)
                                blocks.append(newBlock)
                                pendingRevealBlockId = newBlock.id
                                if kind == .instrumental {
                                    focusField = nil
                                }
                            } label: {
                                Text("+ \(kind.localizedName(in: lang))")
                                    .font(.system(size: 12.5, weight: .medium))
                                    .foregroundStyle(pal.inkSecondary)
                                    .padding(.horizontal, 12)
                                    .frame(height: 32)
                                    .braunGlassCapsule(interactive: true)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.horizontal, 20)
                }
                .braunSoftScrollEdge(.horizontal)
                .compositingGroup()
                .mask {
                    HStack(spacing: 0) {
                        Color.black
                        LinearGradient(
                            stops: [
                                .init(color: .black, location: 0),
                                .init(color: .black.opacity(0.35), location: 0.55),
                                .init(color: .clear, location: 1),
                            ],
                            startPoint: .leading,
                            endPoint: .trailing
                        )
                        .frame(width: 22)
                    }
                }
                .padding(.vertical, 8)
            }

            if viewModel.isDemoMode {
                Text(s.demoVocalNote)
                    .font(.system(size: 12))
                    .foregroundStyle(pal.iconMuted)
                    .padding(.horizontal, 20)
                    .padding(.top, 2)
            }

            Button(s.singNow) {
                viewModel.saveAndSingLyric(id: editingDraft?.id, title: title, rawLyrics: compiledText)
            }
            .buttonStyle(BraunPrimaryButtonStyle())
            .disabled(!hasSingableLyrics || viewModel.isDemoMode)
            .padding(.horizontal, 20)
            .padding(.bottom, 16)
            .padding(.top, 6)
        }
        .onAppear { syncDraft() }
        .onChange(of: title) { _, _ in syncDraft() }
        .onChange(of: blocks) { _, _ in syncDraft() }
    }

    private func blockRow(index: Int, block: Binding<LyricBlock>) -> some View {
        let currentKind = block.wrappedValue.kind
        let blockId = block.wrappedValue.id
        let isFocused = currentKind != .instrumental && focusField == .block(blockId)
        return HStack(alignment: .top, spacing: 12) {
            RoundedRectangle(cornerRadius: 1.5)
                .fill(isFocused ? pal.accent : pal.ink.opacity(0.28))
                .frame(width: 2)
                .padding(.vertical, 2)
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Menu {
                        ForEach(LyricSectionKind.allCases, id: \.self) { kind in
                            Button {
                                block.wrappedValue.kind = kind
                                if kind == .instrumental && focusField == .block(blockId) {
                                    focusField = nil
                                }
                            } label: {
                                if kind == currentKind {
                                    Label(kind.localizedName(in: lang), systemImage: "checkmark")
                                } else {
                                    Text(kind.localizedName(in: lang))
                                }
                            }
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Text(String(format: "%02d · %@", index + 1, currentKind.localizedName(in: lang)))
                                .font(.system(size: 12, weight: .semibold))
                                .monospacedDigit()
                                .tracking(0.3)
                                .foregroundStyle(isFocused ? pal.accent : pal.iconMuted)
                            BraunIcon(.chevronDown, size: 10, color: isFocused ? pal.accent : pal.iconMuted)
                        }
                    }
                    .braunPlainMenu()
                    .fixedSize()
                    .accessibilityLabel(s.selectSectionKindLabel)

                    Spacer()

                    if blocks.count > 1 {
                        SectionDeleteButton(label: s.deleteSectionLabel) {
                            if focusField == .block(blockId) {
                                focusField = nil
                            }
                            if let idx = blocks.firstIndex(where: { $0.id == blockId }) {
                                blocks.remove(at: idx)
                            }
                        }
                    }
                }
                if currentKind == .instrumental {
                    Text(s.instrumentalHint)
                        .font(.system(size: 13))
                        .foregroundStyle(pal.iconMuted.opacity(0.8))
                        .padding(.vertical, 6)
                } else {
                    TextField(s.lyricLinePlaceholder, text: block.text, axis: .vertical)
                        .textFieldStyle(.plain)
                        .font(.system(size: 15))
                        .lineSpacing(6)
                        .foregroundStyle(pal.ink)
                        .tint(pal.accent)
                        .lineLimit(2...10)
                        .padding(.vertical, 2)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .focused($focusField, equals: .block(blockId))
                }
            }
        }
        .padding(.vertical, 4)
        .animation(.easeInOut(duration: 0.18), value: isFocused)
    }
}

private struct SectionDeleteButton: View {
    let label: String
    let action: () -> Void
    @Environment(\.braunPalette) private var pal
    @State private var isHovered = false

    var body: some View {
        Button(action: action) {
            BraunIcon(.trash, size: 14, color: isHovered ? pal.danger : pal.iconMuted.opacity(0.26))
                .braunBareIconHover(size: 26)
        }
        .buttonStyle(.plain)
        .onHover { isHovered = $0 }
        .accessibilityLabel(label)
    }
}
