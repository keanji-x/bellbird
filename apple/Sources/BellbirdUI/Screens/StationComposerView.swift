import BellbirdCore
import SwiftUI

/// Desktop-first FM tuning composer with horizontal etched ruler, single-row
/// Liquid Glass station rail, precision BPM linear scale, and preview/commit separation.
public struct StationComposerView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal
    @State private var selectedStation: FmStation
    @State private var bpm: Int
    @State private var caption: String
    @State private var renderMode: MusicRenderMode
    @State private var isPromptExpanded: Bool

    public init(viewModel: RadioViewModel) {
        self.viewModel = viewModel
        let draft = viewModel.composerDraft
        let cur = draft?.station ?? viewModel.currentStation
        let initialCaption = draft?.caption ?? viewModel.customCaptionOverride ?? cur.caption
        _selectedStation = State(initialValue: cur)
        _bpm = State(initialValue: draft?.bpm ?? viewModel.customBpmOverride ?? cur.bpm)
        _caption = State(initialValue: initialCaption)
        _renderMode = State(initialValue: draft?.renderMode ?? viewModel.renderMode)
        _isPromptExpanded = State(initialValue: !cur.isBuiltIn || initialCaption != cur.caption)
    }

    private static let minBpm = 60.0
    private static let maxBpm = 160.0

    private func stageDraft() {
        viewModel.composerDraft = ComposerDraft(station: selectedStation, bpm: bpm, caption: caption, renderMode: renderMode)
    }

    private func previewStation(_ st: FmStation) {
        guard st.id != selectedStation.id else { return }
        selectedStation = st
        bpm = st.bpm
        caption = st.caption
        isPromptExpanded = !st.isBuiltIn
        viewModel.previewPaletteIndex = st.paletteIndex
        stageDraft()
    }

    private func bumpBpm(_ delta: Int) {
        bpm = min(Int(Self.maxBpm), max(Int(Self.minBpm), bpm + delta))
    }

    public var body: some View {
        let bpmNorm = min(1, max(0, (Double(bpm) - Self.minBpm) / (Self.maxBpm - Self.minBpm)))
        let isCaptionModified = caption != selectedStation.caption
        let showSummary = selectedStation.isBuiltIn && !isCaptionModified && !isPromptExpanded && selectedStation.localizedMoodSummary != nil

        VStack(spacing: 0) {
            ChassisHeaderBar("调频创作台", onBack: {
                (viewModel.previewPaletteIndex, viewModel.composerDraft) = (nil, nil)
                viewModel.popRoute()
            }) {
                Button {
                    stageDraft()
                    viewModel.navigate(to: .stationEditor(nil))
                } label: {
                    HStack(spacing: 4) {
                        BraunIcon(.plus, size: 14, color: pal.accent)
                        Text("新建电台")
                            .font(.system(size: 13.5, weight: .medium))
                            .foregroundStyle(pal.accent)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }

            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 16) {
                    VStack(alignment: .leading, spacing: 8) {
                        BraunFmRulerView(
                            frequencyMhz: selectedStation.frequencyMhz,
                            stations: viewModel.stations,
                            activeStationId: selectedStation.id,
                            height: 48,
                            onSelectStation: { previewStation($0) }
                        )
                        StationGlassRail(
                            stations: viewModel.stations,
                            selectedStationId: selectedStation.id,
                            showFrequency: true,
                            onSelect: { previewStation($0) }
                        )
                        if !selectedStation.isBuiltIn {
                            HStack {
                                Spacer()
                                Button("编辑") {
                                    stageDraft()
                                    viewModel.navigate(to: .stationEditor(selectedStation))
                                }
                                .font(.system(size: 12.5, weight: .medium))
                                .foregroundStyle(pal.accent)
                                .buttonStyle(.plain)
                            }
                        }
                    }

                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader(
                            "速度",
                            trailingTitle: bpm == selectedStation.bpm ? nil : "还原",
                            onTrailingAction: bpm == selectedStation.bpm ? nil : { bpm = selectedStation.bpm }
                        )
                        HStack(spacing: 12) {
                            Text("\(bpm)")
                                .font(.system(size: 28, weight: .bold))
                                .monospacedDigit()
                                .foregroundStyle(pal.ink)
                                .contentTransition(.numericText(value: Double(bpm)))
                            Text("BPM")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(pal.iconMuted)
                            Spacer()
                            stepButton("−") { bumpBpm(-2) }
                                .accessibilityLabel("降低速度")
                            stepButton("+") { bumpBpm(2) }
                                .accessibilityLabel("提高速度")
                        }
                        BraunLinearScale(
                            value: bpmNorm,
                            divisions: 40,
                            height: 32,
                            onChanged: { bpm = Int((Self.minBpm + $0 * (Self.maxBpm - Self.minBpm)).rounded()) },
                            semanticLabel: "速度",
                            accessibilityValueText: "\(bpm) BPM",
                            onIncrement: { bumpBpm(2) },
                            onDecrement: { bumpBpm(-2) }
                        )
                    }

                    VStack(alignment: .leading, spacing: 6) {
                        if showSummary {
                            BraunSectionHeader("声音描述", trailingTitle: "编辑提示词") {
                                withAnimation(.easeOut(duration: 0.2)) { isPromptExpanded = true }
                            }
                            Text(selectedStation.localizedMoodSummary ?? "")
                                .font(.system(size: 13.5))
                                .foregroundStyle(pal.inkSecondary)
                                .lineLimit(2)
                                .padding(.vertical, 6)
                        } else {
                            let trailing: String? = isCaptionModified
                                ? "还原"
                                : (selectedStation.isBuiltIn && selectedStation.localizedMoodSummary != nil ? "收起" : nil)
                            BraunSectionHeader("声音描述", trailingTitle: trailing, onTrailingAction: trailing == nil ? nil : {
                                if isCaptionModified {
                                    caption = selectedStation.caption
                                    isPromptExpanded = !selectedStation.isBuiltIn
                                } else {
                                    withAnimation(.easeOut(duration: 0.2)) { isPromptExpanded = false }
                                }
                            })
                            TextField("描述乐器、氛围与空间感…", text: $caption, axis: .vertical)
                                .textFieldStyle(.plain)
                                .font(.system(size: 13.5))
                                .foregroundStyle(pal.ink)
                                .tint(pal.accent)
                                .lineLimit(2...4)
                                .padding(12)
                                .braunGlassSurface(cornerRadius: 12, interactive: false)
                        }
                    }

                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader("音质档位")
                        BraunDetentBar(
                            options: [
                                BraunDetentOption(value: MusicRenderMode.fast, label: "极速"),
                                BraunDetentOption(value: MusicRenderMode.balanced, label: "均衡"),
                                BraunDetentOption(value: MusicRenderMode.studio, label: "录音室"),
                            ],
                            selection: $renderMode,
                            borderless: true
                        )
                    }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 18)
            }

            HStack(spacing: 10) {
                Button("生成并播放") {
                    viewModel.applyComposerTune(
                        station: selectedStation,
                        bpm: bpm,
                        caption: caption,
                        renderMode: renderMode,
                        playNow: true
                    )
                }
                .buttonStyle(BraunPrimaryButtonStyle())

                Button("写歌词") {
                    stageDraft()
                    viewModel.navigate(to: .lyrics(nil))
                }
                .buttonStyle(BraunGlassButtonStyle())
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
        }
        .onAppear {
            viewModel.previewPaletteIndex = selectedStation.paletteIndex
        }
        .onDisappear {
            (viewModel.previewPaletteIndex, viewModel.composerDraft) = (nil, nil)
        }
        .onChange(of: viewModel.composerDraft) { _, draft in
            guard let draft, draft != ComposerDraft(station: selectedStation, bpm: bpm, caption: caption, renderMode: renderMode) else { return }
            (selectedStation, bpm, caption, renderMode) = (draft.station, draft.bpm, draft.caption, draft.renderMode)
            isPromptExpanded = !draft.station.isBuiltIn || draft.caption != draft.station.caption
            viewModel.previewPaletteIndex = draft.station.paletteIndex
        }
        .onChange(of: viewModel.currentStation) { _, updated in
            guard viewModel.composerDraft == nil, selectedStation.id != updated.id else { return }
            selectedStation = updated
            bpm = viewModel.customBpmOverride ?? updated.bpm
            caption = viewModel.customCaptionOverride ?? updated.caption
            isPromptExpanded = !updated.isBuiltIn || caption != updated.caption
        }
        .onChange(of: viewModel.stations) { _, list in
            if let fresh = list.first(where: { $0.id == selectedStation.id }) {
                if fresh != selectedStation {
                    selectedStation = fresh
                    bpm = fresh.bpm
                    caption = fresh.caption
                    isPromptExpanded = !fresh.isBuiltIn
                    viewModel.previewPaletteIndex = fresh.paletteIndex
                }
            } else {
                let fallback = viewModel.currentStation
                selectedStation = fallback
                bpm = fallback.bpm
                caption = fallback.caption
                isPromptExpanded = !fallback.isBuiltIn
                viewModel.previewPaletteIndex = fallback.paletteIndex
                viewModel.composerDraft = ComposerDraft(station: fallback, bpm: fallback.bpm, caption: fallback.caption, renderMode: renderMode)
            }
        }
    }

    private func stepButton(_ glyph: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(glyph)
                .font(.system(size: 18, weight: .light))
                .foregroundStyle(pal.ink)
                .frame(width: 34, height: 34)
                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(pal.hairline, lineWidth: BraunMetrics.hairlineWidth))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

/// Custom station creation / edit view sharing the continuous Morandi chassis.
public struct StationEditorView: View {
    public let viewModel: RadioViewModel
    public let editingStation: FmStation?
    @Environment(\.braunPalette) private var pal
    @FocusState private var nameFocused: Bool
    @State private var name: String
    @State private var caption: String
    @State private var freq: Double
    @State private var bpm: Int
    @State private var paletteIndex: Int
    @State private var confirmDelete = false

    public init(viewModel: RadioViewModel, editingStation: FmStation? = nil) {
        self.viewModel = viewModel
        self.editingStation = editingStation
        let occupied = viewModel.stations.map(\.frequencyMhz)
        _name = State(initialValue: editingStation?.name ?? "")
        _caption = State(initialValue: editingStation?.caption ?? "")
        _freq = State(initialValue: editingStation?.frequencyMhz ?? BraunFmRulerMath.pickAvailableFrequency(near: 99.6, occupied: occupied))
        _bpm = State(initialValue: editingStation?.bpm ?? 92)
        _paletteIndex = State(initialValue: editingStation?.paletteIndex ?? 1)
    }

    public var body: some View {
        let occupied = viewModel.stations.filter { $0.id != editingStation?.id }.map(\.frequencyMhz)
        let canSave = !name.trimmingCharacters(in: .whitespaces).isEmpty && !caption.trimmingCharacters(in: .whitespaces).isEmpty
        VStack(spacing: 0) {
            ChassisHeaderBar(editingStation == nil ? "新建电台" : "编辑电台") { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 16) {
                    TextField("电台名称", text: $name)
                        .braunEtchedField(isFocused: nameFocused)
                        .focused($nameFocused)
                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader("频点 \(String(format: "%.1f", freq)) MHz")
                        BraunFmRulerView(frequencyMhz: freq, occupiedFrequencies: occupied, height: 48, onPickFrequency: { freq = $0 })
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader("声音描述")
                        TextField("描述乐器与情绪…", text: $caption, axis: .vertical)
                            .textFieldStyle(.plain)
                            .font(.system(size: 13.5))
                            .foregroundStyle(pal.ink)
                            .tint(pal.accent)
                            .lineLimit(2...4)
                            .padding(12)
                            .braunGlassSurface(cornerRadius: 12, interactive: false)
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader("速度", trailingTitle: "\(bpm) BPM")
                        BraunLinearScale(
                            value: min(1, max(0, Double(bpm - 60) / 100.0)),
                            divisions: 40,
                            height: 32,
                            onChanged: { bpm = Int((60 + $0 * 100).rounded()) },
                            semanticLabel: "速度",
                            accessibilityValueText: "\(bpm) BPM",
                            onIncrement: { bpm = min(160, bpm + 2) },
                            onDecrement: { bpm = max(60, bpm - 2) }
                        )
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        BraunSectionHeader("机身颜色", trailingTitle: MorandiPalette.byIndex(paletteIndex).name)
                        HStack(spacing: 10) {
                            ForEach(MorandiPalette.allPalettes, id: \.paletteIndex) { item in
                                let selected = item.paletteIndex == paletteIndex
                                Button { paletteIndex = item.paletteIndex } label: {
                                    Circle()
                                        .fill(item.surfaceMid)
                                        .frame(width: 26, height: 26)
                                        .overlay(Circle().strokeBorder(item.accent, lineWidth: 2))
                                        .overlay {
                                            if selected {
                                                BraunIcon(.check, size: 12, color: item.ink, strokeWidth: 2.2)
                                            }
                                        }
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel(item.name)
                                .accessibilityAddTraits(selected ? .isSelected : [])
                            }
                        }
                    }
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 18)
            }
            VStack(spacing: 10) {
                Button("保存电台") {
                    let saved = FmStation(
                        id: editingStation?.id ?? "custom_\(UUID().uuidString.prefix(8).lowercased())",
                        name: name.trimmingCharacters(in: .whitespaces),
                        frequencyMhz: freq,
                        caption: caption.trimmingCharacters(in: .whitespaces),
                        bpm: bpm,
                        keyscale: editingStation?.keyscale ?? "C minor",
                        timesignature: editingStation?.timesignature ?? "4",
                        defaultLyrics: editingStation?.defaultLyrics ?? "",
                        paletteIndex: paletteIndex,
                        language: editingStation?.language ?? "auto",
                        isBuiltIn: false,
                        allowsRandomVocals: editingStation?.allowsRandomVocals ?? true,
                        stationRevision: editingStation?.stationRevision ?? 1
                    )
                    if viewModel.saveCustomStation(saved) {
                        viewModel.composerDraft = ComposerDraft(station: saved, bpm: saved.bpm, caption: saved.caption, renderMode: viewModel.composerDraft?.renderMode ?? viewModel.renderMode)
                        viewModel.previewPaletteIndex = saved.paletteIndex
                        viewModel.popRoute()
                    }
                }
                .buttonStyle(BraunPrimaryButtonStyle())
                .disabled(!canSave)

                if let editingStation, !editingStation.isBuiltIn {
                    Button("删除此电台") {
                        confirmDelete = true
                    }
                    .buttonStyle(BraunGlassButtonStyle())
                    .confirmationDialog("删除电台「\(editingStation.name)」？", isPresented: $confirmDelete, titleVisibility: .visible) {
                        Button("删除", role: .destructive) {
                            if viewModel.deleteCustomStation(id: editingStation.id) {
                                let fallback = viewModel.currentStation
                                viewModel.composerDraft = ComposerDraft(station: fallback, bpm: fallback.bpm, caption: fallback.caption, renderMode: viewModel.composerDraft?.renderMode ?? viewModel.renderMode)
                                viewModel.previewPaletteIndex = fallback.paletteIndex
                                viewModel.popRoute()
                            }
                        }
                        Button("取消", role: .cancel) {}
                    } message: {
                        Text("删除后无法恢复。")
                    }
                }
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
        }
    }
}
