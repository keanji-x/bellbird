import BellbirdCore
import SwiftUI

/// Compact FM tuning composer built around side-by-side Liquid Glass
/// mechanical tumbler wheels for station frequency and BPM.
public struct StationComposerView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    @Environment(\.braunLanguage) private var lang
    @Environment(\.braunPanelStyle) private var panelStyle
    @State private var selectedStation: FmStation
    @State private var bpm: Int
    @State private var caption: String
    @State private var renderMode: MusicRenderMode
    @State private var isPromptExpanded: Bool
    @State private var palettePreviewTask: Task<Void, Never>?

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

    private func cancelPalettePreview() {
        palettePreviewTask?.cancel()
        palettePreviewTask = nil
    }

    private func flushPreviewPalette() {
        cancelPalettePreview()
        viewModel.previewPaletteIndex = selectedStation.paletteIndex
    }

    private func schedulePalettePreview(_ index: Int) {
        palettePreviewTask?.cancel()
        palettePreviewTask = Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(120))
            guard !Task.isCancelled else { return }
            withAnimation(.easeInOut(duration: 0.35)) {
                viewModel.previewPaletteIndex = index
            }
        }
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
        schedulePalettePreview(st.paletteIndex)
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
        let headerTitle = panelStyle == .fullPage ? s.composerFullTitle : s.composerCompactTitle

        VStack(spacing: 0) {
            ChassisHeaderBar(headerTitle, onBack: {
                cancelPalettePreview()
                (viewModel.previewPaletteIndex, viewModel.composerDraft) = (nil, nil)
                viewModel.popRoute()
            })

            ViewThatFits(in: .vertical) {
                composerBody(sortedStations: sortedStations)
                ScrollView(showsIndicators: false) {
                    composerBody(sortedStations: sortedStations)
                }
                .braunSoftScrollEdge(.vertical)
            }

            if panelStyle == .sideInspector {
                Spacer(minLength: 0)
            }

            HStack(spacing: 10) {
                Button(s.generateAndPlay) {
                    cancelPalettePreview()
                    viewModel.applyComposerTune(
                        station: selectedStation,
                        bpm: bpm,
                        caption: caption,
                        renderMode: renderMode,
                        playNow: true
                    )
                }
                .buttonStyle(BraunPrimaryButtonStyle())

                Button(s.writeLyrics) {
                    flushPreviewPalette()
                    stageDraft()
                    viewModel.navigate(to: .lyrics(nil))
                }
                .buttonStyle(BraunGlassButtonStyle())
            }
            .padding(.horizontal, 20)
            .padding(.top, 10)
            .padding(.bottom, 14)
        }
        .onAppear {
            viewModel.previewPaletteIndex = selectedStation.paletteIndex
        }
        .onDisappear {
            cancelPalettePreview()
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
            cancelPalettePreview()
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
            cancelPalettePreview()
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
        let moodText = selectedStation.moodSummary(in: lang)
        let showSummary = selectedStation.isBuiltIn && !isCaptionModified && !isPromptExpanded && moodText != nil

        return VStack(alignment: .leading, spacing: 18) {
            dualTumblerSection(sortedStations: sortedStations)

            GroupBox {
                if showSummary {
                    Text(moodText ?? "")
                        .font(.system(size: 13))
                        .foregroundStyle(pal.inkSecondary)
                        .lineLimit(2)
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    TextField(s.promptPlaceholder, text: $caption, axis: .vertical)
                        .textFieldStyle(.plain)
                        .font(.system(size: 13.5))
                        .foregroundStyle(pal.ink)
                        .tint(pal.accent)
                        .lineLimit(3...6)
                }
            } label: {
                HStack(spacing: 6) {
                    Text(s.soundDescription)
                    if showSummary {
                        Button {
                            withAnimation(.easeOut(duration: 0.2)) { isPromptExpanded = true }
                        } label: {
                            BraunIcon(.edit, size: 13, color: pal.accent)
                                .braunBareIconHover(size: 24)
                        }
                        .buttonStyle(.plain)
                        .help(s.editPrompt)
                        .accessibilityLabel(s.editPrompt)
                    }
                    Spacer(minLength: 4)
                    if !showSummary {
                        let trailing: String? = isCaptionModified
                            ? s.reset
                            : (selectedStation.isBuiltIn && moodText != nil ? s.collapse : nil)
                        if let trailing {
                            Button(trailing) {
                                if isCaptionModified {
                                    caption = selectedStation.caption
                                    isPromptExpanded = !selectedStation.isBuiltIn
                                    syncStationEdit()
                                    stageDraft()
                                } else {
                                    withAnimation(.easeOut(duration: 0.2)) { isPromptExpanded = false }
                                }
                            }
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(pal.accent)
                            .buttonStyle(.plain)
                        }
                    }
                }
                .frame(height: 20)
            }
            .groupBoxStyle(.braun(padding: 12))

            GroupBox(s.quality) {
                BraunDetentBar(
                    options: [
                        BraunDetentOption(value: MusicRenderMode.fast, label: s.qualityFast),
                        BraunDetentOption(value: MusicRenderMode.balanced, label: s.qualityBalanced),
                        BraunDetentOption(value: MusicRenderMode.studio, label: s.qualityStudio),
                    ],
                    selection: $renderMode,
                    borderless: true
                )
            }
            .groupBoxStyle(.braun(padding: 4))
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
                    GroupBox {
                        BraunTumblerWheel(
                            items: sortedStations,
                            selection: stationBinding,
                            rowHeight: 38,
                            visibleRows: 3,
                            wrapAround: true,
                            semanticLabel: s.stationFrequency,
                            valueLabel: { "\($0.displayName(in: lang)) \($0.formattedFrequency) MHz" }
                        ) { st, isSelected in
                            stationWheelRow(st, isSelected: isSelected)
                        }
                    } label: {
                        HStack(spacing: 6) {
                            Text(s.stationFrequency)
                            Button {
                                flushPreviewPalette()
                                stageDraft()
                                viewModel.navigate(to: .stationEditor(nil))
                            } label: {
                                BraunIcon(.plus, size: 13, color: pal.accent)
                                    .braunBareIconHover(size: 24)
                            }
                            .buttonStyle(.plain)
                            .help(s.newStationFull)
                            .accessibilityLabel(s.newStationFull)
                            if !selectedStation.isBuiltIn {
                                Button {
                                    flushPreviewPalette()
                                    stageDraft()
                                    viewModel.navigate(to: .stationEditor(selectedStation))
                                } label: {
                                    BraunIcon(.edit, size: 12.5, color: pal.accent)
                                        .braunBareIconHover(size: 24)
                                }
                                .buttonStyle(.plain)
                                .help(s.editStationTitle)
                                .accessibilityLabel(s.editStationTitle)
                            }
                            Spacer(minLength: 0)
                        }
                        .frame(height: 20)
                    }
                    .groupBoxStyle(.braun(padding: 6))
                    .frame(width: leftWidth)

                    GroupBox {
                        BraunTumblerWheel(
                            items: Self.bpmValues,
                            selection: bpmBinding,
                            rowHeight: 38,
                            visibleRows: 3,
                            semanticLabel: s.tempo,
                            valueLabel: { "\($0) BPM" }
                        ) { value, isSelected in
                            bpmWheelRow(value, isSelected: isSelected)
                        }
                    } label: {
                        HStack(spacing: 6) {
                            Text(s.tempo)
                            Spacer(minLength: 4)
                            if bpmChanged {
                                Button(s.reset) {
                                    bpm = clampBpm(selectedStation.bpm)
                                    syncStationEdit()
                                    stageDraft()
                                }
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(pal.accent)
                                .buttonStyle(.plain)
                            }
                        }
                        .frame(height: 20)
                    }
                    .groupBoxStyle(.braun(padding: 6))
                    .frame(width: rightWidth)
                }
            }
        }
        .frame(height: 154)
    }

    private func stationWheelRow(_ st: FmStation, isSelected: Bool) -> some View {
        let targetPal = MorandiPalette.byIndex(st.paletteIndex)
        let dotColor = (targetPal.isLight && !pal.isLight) ? targetPal.surfaceTop : targetPal.accent
        return HStack(spacing: 6) {
            Circle()
                .fill(dotColor.opacity(isSelected ? 1.0 : 0.72))
                .frame(width: isSelected ? 7 : 6, height: isSelected ? 7 : 6)
            Text(st.displayName(in: lang))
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
}

/// Custom station creation / edit view sharing the continuous Morandi chassis.
public struct StationEditorView: View {
    public let viewModel: RadioViewModel
    public let editingStation: FmStation?
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    @Environment(\.braunLanguage) private var lang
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
            ChassisHeaderBar(editingStation == nil ? s.newStationFull : s.editStationTitle) { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 20) {
                    TextField(s.stationNamePlaceholder, text: $name)
                        .braunEtchedField(isFocused: nameFocused, font: .system(size: 20, weight: .medium))
                        .focused($nameFocused)

                    GroupBox {
                        BraunFmRulerView(frequencyMhz: freq, occupiedFrequencies: occupied, height: 48, onPickFrequency: { freq = $0 })
                    } label: {
                        LabeledContent(s.frequencyLabel) {
                            Text(String(format: "%.1f MHz", freq))
                        }
                        .labeledContentStyle(.braun)
                    }
                    .groupBoxStyle(.braun(padding: 10))

                    GroupBox(s.soundDescription) {
                        TextField(
                            s.soundEditorPlaceholder,
                            text: $caption,
                            prompt: Text(s.soundEditorPlaceholder).foregroundStyle(pal.iconMuted.opacity(0.85)),
                            axis: .vertical
                        )
                        .textFieldStyle(.plain)
                        .font(.system(size: 14))
                        .lineSpacing(5)
                        .foregroundStyle(pal.ink)
                        .tint(pal.accent)
                        .lineLimit(3...6)
                    }
                    .groupBoxStyle(.braun(padding: 12))

                    GroupBox {
                        BraunLinearScale(
                            value: min(1, max(0, Double(bpm - 40) / 200.0)),
                            divisions: 40,
                            height: 32,
                            onChanged: { bpm = Int((40 + $0 * 200).rounded()) },
                            semanticLabel: s.tempo,
                            accessibilityValueText: "\(bpm) BPM",
                            onIncrement: { bpm = min(240, bpm + 2) },
                            onDecrement: { bpm = max(40, bpm - 2) }
                        )
                        .padding(.horizontal, 6)
                    } label: {
                        LabeledContent(s.tempo) {
                            Text("\(bpm) BPM")
                        }
                        .labeledContentStyle(.braun)
                    }
                    .groupBoxStyle(.braun(padding: 10))

                    GroupBox {
                        HStack(spacing: 0) {
                            ForEach(MorandiPalette.allPalettes, id: \.paletteIndex) { item in
                                let selected = item.paletteIndex == paletteIndex
                                Button { paletteIndex = item.paletteIndex } label: {
                                    Circle()
                                        .fill(item.surfaceMid)
                                        .frame(width: 26, height: 26)
                                        .overlay {
                                            if selected {
                                                BraunIcon(.check, size: 11.5, color: item.ink, strokeWidth: 2.2)
                                            } else {
                                                Circle().strokeBorder(pal.ink.opacity(0.14), lineWidth: 0.5)
                                            }
                                        }
                                        .padding(2)
                                        .overlay {
                                            if selected {
                                                Circle().strokeBorder(pal.accent, lineWidth: 1.5)
                                            }
                                        }
                                        .frame(width: 30, height: 30)
                                        .frame(maxWidth: .infinity)
                                        .contentShape(Circle())
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel(item.displayName(in: lang))
                                .accessibilityAddTraits(selected ? .isSelected : [])
                            }
                        }
                    } label: {
                        LabeledContent(s.chassisColor) {
                            Text(MorandiPalette.byIndex(paletteIndex).displayName(in: lang))
                        }
                        .labeledContentStyle(.braun)
                    }
                    .groupBoxStyle(.braun(padding: 12))
                }
                .padding(.horizontal, 20)
                .padding(.top, 4)
                .padding(.bottom, 18)
            }
            .braunSoftScrollEdge(.vertical)
            VStack(spacing: 10) {
                Button(s.saveStation) {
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
                    Button(s.deleteStation) {
                        confirmDelete = true
                    }
                    .buttonStyle(BraunGlassButtonStyle())
                    .confirmationDialog(s.confirmDeleteStationTitle(editingStation.name), isPresented: $confirmDelete, titleVisibility: .visible) {
                        Button(s.delete, role: .destructive) {
                            if viewModel.deleteCustomStation(id: editingStation.id) {
                                viewModel.composerStationEdits.removeValue(forKey: editingStation.id)
                                let fallback = viewModel.currentStation
                                viewModel.composerDraft = viewModel.resolvedComposerDraft(for: fallback)
                                viewModel.previewPaletteIndex = fallback.paletteIndex
                                viewModel.popRoute()
                            }
                        }
                        Button(s.cancel, role: .cancel) {}
                    } message: {
                        Text(s.cannotUndo)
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
