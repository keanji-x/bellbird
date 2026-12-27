import BellbirdCore
import SwiftUI

/// Zero-bracket structured lyric stationery editor compiling back to wire tags on save.
public struct LyricStationeryView: View {
    public let viewModel: RadioViewModel
    public let editingDraft: LyricDraft?
    @Environment(\.braunPalette) private var pal
    @FocusState private var titleFocused: Bool
    @State private var title: String
    @State private var blocks: [LyricBlock]

    public init(viewModel: RadioViewModel, editingDraft: LyricDraft? = nil) {
        self.viewModel = viewModel
        self.editingDraft = editingDraft
        _title = State(initialValue: editingDraft?.title ?? "")
        let parsed = editingDraft.map { parseLyricsToBlocks($0.text) } ?? []
        _blocks = State(initialValue: parsed.isEmpty ? [LyricBlock(kind: .verse), LyricBlock(kind: .chorus)] : parsed)
    }

    private var estimatedDurationText: String {
        let lineCount = blocks.reduce(0) { sum, block in
            guard block.kind.isVocal else { return sum + 2 }
            let count = block.text.components(separatedBy: "\n").filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }.count
            return sum + max(0, count)
        }
        let secs = max(30, min(180, lineCount * 6 + 18))
        return String(format: "%02d:%02d", secs / 60, secs % 60)
    }

    private var compiledText: String { compileBlocksToLyrics(blocks) }

    public var body: some View {
        VStack(spacing: 0) {
            ChassisHeaderBar("写一首歌", onBack: { viewModel.popRoute() }) {
                HStack(spacing: 6) {
                    if viewModel.playbackState == .playing {
                        Circle().fill(pal.success).frame(width: 6, height: 6)
                    }
                    Text("预计 \(estimatedDurationText)")
                        .font(.system(size: 12, weight: .medium))
                        .monospacedDigit()
                        .foregroundStyle(pal.iconMuted)
                }
            }
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 16) {
                    TextField("曲目名称（可选）", text: $title)
                        .braunEtchedField(isFocused: titleFocused)
                        .focused($titleFocused)
                    ForEach(Array(blocks.enumerated()), id: \.element.id) { idx, block in
                        blockRow(index: idx, block: block)
                    }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 16)
            }
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(LyricSectionKind.allCases, id: \.self) { kind in
                        Button {
                            blocks.append(LyricBlock(kind: kind))
                        } label: {
                            Text("+ \(kind.displayName)")
                                .font(.system(size: 12.5, weight: .medium))
                                .foregroundStyle(pal.inkSecondary)
                                .padding(.horizontal, 12)
                                .frame(height: 32)
                                .braunGlassSurface(cornerRadius: 16)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 20)
            }
            .padding(.vertical, 8)
            Button("开始唱") {
                viewModel.saveAndSingLyric(id: editingDraft?.id, title: title, rawLyrics: compiledText)
            }
            .buttonStyle(BraunPrimaryButtonStyle())
            .disabled(compiledText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            .padding(.horizontal, 20)
            .padding(.bottom, 16)
            .padding(.top, 6)
        }
    }

    private func blockRow(index: Int, block: LyricBlock) -> some View {
        let isEmphasis = block.kind == .chorus || block.kind == .preChorus
        return HStack(alignment: .top, spacing: 12) {
            RoundedRectangle(cornerRadius: 1.5)
                .fill(isEmphasis ? pal.accent : pal.ink.opacity(0.28))
                .frame(width: 2)
                .padding(.vertical, 2)
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Button { cycleKind(id: block.id) } label: {
                        Text(String(format: "%02d · %@", index + 1, block.kind.displayName))
                            .font(.system(size: 12, weight: .semibold))
                            .monospacedDigit()
                            .tracking(0.3)
                            .foregroundStyle(isEmphasis ? pal.accent : pal.iconMuted)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("切换段落类型")
                    Spacer()
                    if blocks.count > 1 {
                        Button {
                            if let idx = blocks.firstIndex(where: { $0.id == block.id }) { blocks.remove(at: idx) }
                        } label: {
                            BraunIcon(.trash, size: 14, color: pal.iconMuted)
                                .frame(width: 28, height: 24)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("删除段落")
                    }
                }
                if block.kind == .instrumental {
                    Text("纯器乐间奏，不填人声")
                        .font(.system(size: 13))
                        .foregroundStyle(pal.iconMuted.opacity(0.8))
                        .padding(.vertical, 6)
                } else {
                    TextField("在此书写歌词…", text: blockTextBinding(id: block.id), axis: .vertical)
                        .textFieldStyle(.plain)
                        .font(.system(size: 15))
                        .lineSpacing(6)
                        .foregroundStyle(pal.ink)
                        .tint(pal.accent)
                        .lineLimit(2...10)
                        .padding(.vertical, 2)
                }
            }
        }
        .padding(.vertical, 6)
        .overlay(alignment: .bottom) { BraunHairlineDivider(color: pal.hairline) }
    }

    private func blockTextBinding(id: UUID) -> Binding<String> {
        Binding(
            get: { blocks.first(where: { $0.id == id })?.text ?? "" },
            set: { value in if let idx = blocks.firstIndex(where: { $0.id == id }) { blocks[idx].text = value } }
        )
    }

    private func cycleKind(id: UUID) {
        let all = LyricSectionKind.allCases
        guard let idx = blocks.firstIndex(where: { $0.id == id }),
              let cur = all.firstIndex(of: blocks[idx].kind) else { return }
        blocks[idx].kind = all[(cur + 1) % all.count]
    }
}
