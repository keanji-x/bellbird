import BellbirdCore
import SwiftUI

/// Compact FM tuning composer built around side-by-side Liquid Glass
/// mechanical tumbler wheels for station frequency and BPM.
public struct StationComposerView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunPanelStyle) private var panelStyle
    @State private var selectedStation: FmStation
    @State private var bpm: Int
    @State private var caption: String
    @State private var renderMode: MusicRenderMode
    @State private var isPromptExpanded: Bool

    private static let minBpm = 40
    private static let maxBpm = 240
    private static let bpmValues = Array(minBpm...maxBpm)

    public init(viewModel: RadioViewModel) {
        self.viewModel = viewModel
        let draft = viewModel.composerDraft
        let cur = draft?.station ?? viewModel.currentStation
        let savedEdit = viewModel.composerStationEdits[cur.id]
        let initialCaption = draft?.caption ?? savedEdit?.caption ?? viewModel.customCaptionOverride ?? cur.caption
        let rawBpm = draft?.bpm ?? savedEdit?.bpm ?? viewModel.customBpmOverride ?? cur.bpm
        _selectedStation = State(initialValue: cur)
        _bpm = State(initialValue: min(Self.maxBpm, max(Self.minBpm, rawBpm)))
        _caption = State(initialValue: initialCaption)
        _renderMode = State(initialValue: draft?.renderMode ?? viewModel.renderMode)
        _isPromptExpanded = State(initialValue: !cur.isBuiltIn || initialCaption != cur.caption)
    }

    private func clampBpm(_ value: Int) -> Int {
        min(Self.maxBpm, max(Self.minBpm, value))
    }

    private func syncStationEdit() {
        if bpm == clampBpm(selectedStation.bpm) && caption == selectedStation.caption {
            viewModel.composerStationEdits.removeValue(forKey: selectedStation.id)
        } else {
            viewModel.composerStationEdits[selectedStation.id] = StationEditDraft(bpm: bpm, caption: caption)
        }
    }

    private func stageDraft() {
        viewModel.composerDraft = ComposerDraft(
            station: selectedStation,
            bpm: bpm,
            caption: caption,
            renderMode: renderMode
        )
    }

    private func previewStation(_ st: FmStation) {
        guard st.id != selectedStation.id else { return }
        syncStationEdit()
        selectedStation = st
        if let savedEdit = viewModel.composerStationEdits[st.id] {
            bpm = clampBpm(savedEdit.bpm)
            caption = savedEdit.caption
            isPromptExpanded = !st.isBuiltIn || savedEdit.caption != st.caption
        } else {
            bpm = clampBpm(st.bpm)
            caption = st.caption
            isPromptExpanded = !st.isBuiltIn
        }
        viewModel.previewPaletteIndex = st.paletteIndex
        stageDraft()
    }

    private var stationBinding: Binding<FmStation> {
        Binding(
            get: { selectedStation },
            set: { previewStation($0) }
        )
    }

    private var bpmBinding: Binding<Int> {
        Binding(
            get: { bpm },
            set: { next in
                let clamped = clampBpm(next)
                guard clamped != bpm else { return }
                bpm = clamped
                syncStationEdit()
                stageDraft()
            }
        )
    }

    public var body: some View {
        let sortedStations = viewModel.stations.sorted { $0.frequencyMhz < $1.frequencyMhz }
        let headerTitle = panelStyle == .fullPage ? "调频创作台" : "创作台"
        let createTitle = panelStyle == .fullPage ? "新建电台" : "新建"

        VStack(spacing: 0) {
            ChassisHeaderBar(headerTitle, onBack: {
                (viewModel.previewPaletteIndex, viewModel.composerDraft) = (nil, nil)
                viewModel.popRoute()
            }) {
                Button {
                    stageDraft()
                    viewModel.navigate(to: .stationEditor(nil))
                } label: {
                    HStack(spacing: 4) {
                        BraunIcon(.plus, size: 13, color: pal.accent)
                        Text(createTitle)
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(pal.accent)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }

            ViewThatFits(in: .vertical) {
                composerBody(sortedStations: sortedStations)
                ScrollView(showsIndicators: false) {
                    composerBody(sortedStations: sortedStations)
                }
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
            .padding(.vertical, 12)
        }
        .onAppear {
            viewModel.previewPaletteIndex = selectedStation.paletteIndex
        }
        .onChange(of: caption) { _, _ in
            syncStationEdit()
            stageDraft()
        }
        .onChange(of: renderMode) { _, _ in
            stageDraft()
        }
        .onChange(of: viewModel.composerDraft) { _, draft in
            guard let draft, draft != ComposerDraft(station: selectedStation, bpm: bpm, caption: caption, renderMode: renderMode) else { return }
            selectedStation = draft.station
            bpm = clampBpm(draft.bpm)
            caption = draft.caption
            renderMode = draft.renderMode
            isPromptExpanded = !draft.station.isBuiltIn || draft.caption != draft.station.caption
            viewModel.previewPaletteIndex = draft.station.paletteIndex
        }
        .onChange(of: viewModel.currentStation) { _, updated in
            guard viewModel.composerDraft == nil, selectedStation.id != updated.id else { return }
            selectedStation = updated
            bpm = clampBpm(viewModel.customBpmOverride ?? updated.bpm)
            caption = viewModel.customCaptionOverride ?? updated.caption
            isPromptExpanded = !updated.isBuiltIn || caption != updated.caption
        }
        .onChange(of: viewModel.stations) { _, list in
            if let fresh = list.first(where: { $0.id == selectedStation.id }) {
                if fresh != selectedStation {
                    viewModel.composerStationEdits.removeValue(forKey: fresh.id)
                    selectedStation = fresh
                    bpm = clampBpm(fresh.bpm)
                    caption = fresh.caption
                    isPromptExpanded = !fresh.isBuiltIn
                    viewModel.previewPaletteIndex = fresh.paletteIndex
                }
            } else {
                viewModel.composerStationEdits.removeValue(forKey: selectedStation.id)
                let fallback = viewModel.currentStation
                let restored = viewModel.resolvedComposerDraft(for: fallback, renderMode: renderMode)
                selectedStation = fallback
                bpm = clampBpm(restored.bpm)
                caption = restored.caption
                isPromptExpanded = !fallback.isBuiltIn || restored.caption != fallback.caption
                viewModel.previewPaletteIndex = fallback.paletteIndex
                stageDraft()
            }
        }
    }

    private func composerBody(sortedStations: [FmStation]) -> some View {
        let isCaptionModified = caption != selectedStation.caption
        let showSummary = selectedStation.isBuiltIn && !isCaptionModified && !isPromptExpanded && selectedStation.localizedMoodSummary != nil

        return VStack(alignment: .leading, spacing: 14) {
            dualTumblerSection(sortedStations: sortedStations)

            VStack(alignment: .leading, spacing: 4) {
                if showSummary {
                    compactSectionHeader("声音描述", trailingTitle: "编辑提示词") {
                        withAnimation(.easeOut(duration: 0.2)) { isPromptExpanded = true }
                    }
                    Text(selectedStation.localizedMoodSummary ?? "")
                        .font(.system(size: 13))
                        .foregroundStyle(pal.inkSecondary)
                        .lineLimit(2)
                        .padding(.vertical, 2)
                } else {
                    let trailing: String? = isCaptionModified
                        ? "还原"
                        : (selectedStation.isBuiltIn && selectedStation.localizedMoodSummary != nil ? "收起" : nil)
                    compactSectionHeader("声音描述", trailingTitle: trailing, onTrailingAction: trailing == nil ? nil : {
                        if isCaptionModified {
                            caption = selectedStation.caption
                            isPromptExpanded = !selectedStation.isBuiltIn
                            syncStationEdit()
                            stageDraft()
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
                        .padding(10)
                        .braunGlassSurface(cornerRadius: 12, interactive: false)
                }
            }

            VStack(alignment: .leading, spacing: 6) {
                compactSectionHeader("音质档位")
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
        .padding(.top, 4)
        .padding(.bottom, 8)
    }

    private func dualTumblerSection(sortedStations: [FmStation]) -> some View {
        let bpmChanged = bpm != clampBpm(selectedStation.bpm)
        return GeometryReader { geo in
            let gap: CGFloat = 10
            let leftWidth = max(120, (geo.size.width - gap) * 0.62)
            let rightWidth = max(80, geo.size.width - gap - leftWidth)
            BraunGlassContainer(spacing: gap) {
                HStack(alignment: .top, spacing: gap) {
                    VStack(alignment: .leading, spacing: 6) {
                        compactSectionHeader(
                            "电台频率",
                            trailingTitle: selectedStation.isBuiltIn ? nil : "编辑",
                            onTrailingAction: selectedStation.isBuiltIn ? nil : {
                                stageDraft()
                                viewModel.navigate(to: .stationEditor(selectedStation))
                            }
                        )
                        BraunTumblerWheel(
                            items: sortedStations,
                            selection: stationBinding,
                            rowHeight: 44,
                            visibleRows: 3,
                            semanticLabel: "电台频率",
                            valueLabel: { "\($0.localizedDisplayName) \($0.formattedFrequency) MHz" }
                        ) { st, isSelected in
                            stationWheelRow(st, isSelected: isSelected)
                        }
                    }
                    .frame(width: leftWidth)

                    VStack(alignment: .leading, spacing: 6) {
                        compactSectionHeader(
                            "速度",
                            trailingTitle: bpmChanged ? "还原" : nil,
                            onTrailingAction: bpmChanged ? {
                                bpm = clampBpm(selectedStation.bpm)
                                syncStationEdit()
                                stageDraft()
                            } : nil
                        )
                        BraunTumblerWheel(
                            items: Self.bpmValues,
                            selection: bpmBinding,
                            rowHeight: 44,
                            visibleRows: 3,
                            semanticLabel: "速度",
                            valueLabel: { "\($0) BPM" }
                        ) { value, isSelected in
                            bpmWheelRow(value, isSelected: isSelected)
                        }
                    }
                    .frame(width: rightWidth)
                }
            }
        }
        .frame(height: 156)
    }

    private func stationWheelRow(_ st: FmStation, isSelected: Bool) -> some View {
        let targetPal = MorandiPalette.byIndex(st.paletteIndex)
        let dotColor = (targetPal.isLight && !pal.isLight) ? targetPal.surfaceTop : targetPal.accent
        return HStack(spacing: 6) {
            Circle()
                .fill(dotColor.opacity(isSelected ? 1.0 : 0.72))
                .frame(width: isSelected ? 7 : 6, height: isSelected ? 7 : 6)
            Text(st.localizedDisplayName)
                .font(.system(size: 13.5, weight: isSelected ? .semibold : .regular))
                .foregroundStyle(isSelected ? pal.ink : pal.iconMuted)
                .lineLimit(1)
            Spacer(minLength: 4)
            Text(st.formattedFrequency)
                .font(.system(size: 11.5, weight: isSelected ? .semibold : .regular))
                .monospacedDigit()
                .foregroundStyle(isSelected ? pal.accent : pal.iconMuted)
                .lineLimit(1)
        }
        .padding(.horizontal, 10)
    }

    @ViewBuilder
    private func bpmWheelRow(_ value: Int, isSelected: Bool) -> some View {
        if isSelected {
            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text("\(value)")
                    .font(.system(size: 18, weight: .bold))
                    .monospacedDigit()
                    .foregroundStyle(pal.ink)
                Text("BPM")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(pal.accent)
            }
        } else {
            Text("\(value)")
                .font(.system(size: 14))
                .monospacedDigit()
                .foregroundStyle(pal.iconMuted)
        }
    }

    private func compactSectionHeader(_ title: String, trailingTitle: String? = nil, onTrailingAction: (() -> Void)? = nil) -> some View {
        HStack(spacing: 8) {
            Text(title)
                .font(.system(size: 12, weight: .semibold))
                .tracking(0.3)
                .foregroundStyle(pal.iconMuted)
                .lineLimit(1)
            Spacer(minLength: 4)
            if let trailingTitle, !trailingTitle.isEmpty {
                if let onTrailingAction {
                    Button(action: onTrailingAction) {
                        Text(trailingTitle)
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(pal.accent)
                            .lineLimit(1)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                } else {
                    Text(trailingTitle)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(pal.iconMuted)
                        .lineLimit(1)
                }
            }
        }
        .frame(height: 18)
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
        let routeKey = ChassisRoute.stationEditor(editingStation).id
        if let saved = viewModel.stationEditorDraft, saved.routeKey == routeKey {
            _name = State(initialValue: saved.name)
            _caption = State(initialValue: saved.caption)
            _freq = State(initialValue: saved.freq)
            _bpm = State(initialValue: saved.bpm)
            _paletteIndex = State(initialValue: saved.paletteIndex)
        } else {
            let occupied = viewModel.stations.map(\.frequencyMhz)
            _name = State(initialValue: editingStation?.name ?? "")
            _caption = State(initialValue: editingStation?.caption ?? "")
            _freq = State(initialValue: editingStation?.frequencyMhz ?? BraunFmRulerMath.pickAvailableFrequency(near: 99.6, occupied: occupied))
            _bpm = State(initialValue: editingStation?.bpm ?? 92)
            _paletteIndex = State(initialValue: editingStation?.paletteIndex ?? 1)
        }
    }

    private var routeKey: String { ChassisRoute.stationEditor(editingStation).id }

    private func syncDraft() {
        viewModel.stationEditorDraft = StationEditorDraft(
            routeKey: routeKey,
            name: name,
            caption: caption,
            freq: freq,
            bpm: bpm,
            paletteIndex: paletteIndex
        )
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
                            value: min(1, max(0, Double(bpm - 40) / 200.0)),
                            divisions: 40,
                            height: 32,
                            onChanged: { bpm = Int((40 + $0 * 200).rounded()) },
                            semanticLabel: "速度",
                            accessibilityValueText: "\(bpm) BPM",
                            onIncrement: { bpm = min(240, bpm + 2) },
                            onDecrement: { bpm = max(40, bpm - 2) }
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
                        viewModel.composerStationEdits.removeValue(forKey: saved.id)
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
                                viewModel.composerStationEdits.removeValue(forKey: editingStation.id)
                                let fallback = viewModel.currentStation
                                viewModel.composerDraft = viewModel.resolvedComposerDraft(for: fallback)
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
        .onAppear { syncDraft() }
        .onChange(of: name) { _, _ in syncDraft() }
        .onChange(of: caption) { _, _ in syncDraft() }
        .onChange(of: freq) { _, _ in syncDraft() }
        .onChange(of: bpm) { _, _ in syncDraft() }
        .onChange(of: paletteIndex) { _, _ in syncDraft() }
    }
}
