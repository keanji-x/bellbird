import BellbirdCore
import SwiftUI

/// Desktop-first FM tuning composer with horizontal etched ruler, glanceable
/// station grid, precision BPM linear scale, glass prompt surface, and detent bar.
public struct StationComposerView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal
    @State private var selectedStation: FmStation
    @State private var bpm: Int
    @State private var caption: String
    @State private var renderMode: MusicRenderMode

    public init(viewModel: RadioViewModel) {
        self.viewModel = viewModel
        let cur = viewModel.currentStation
        _selectedStation = State(initialValue: cur)
        _bpm = State(initialValue: viewModel.customBpmOverride ?? cur.bpm)
        _caption = State(initialValue: viewModel.customCaptionOverride ?? cur.caption)
        _renderMode = State(initialValue: viewModel.renderMode)
    }

    private static let minBpm = 60.0
    private static let maxBpm = 160.0

    private func pickStation(_ st: FmStation) {
        (selectedStation, bpm, caption) = (st, st.bpm, st.caption)
        viewModel.selectStation(st)
    }

    public var body: some View {
        let bpmNorm = min(1, max(0, (Double(bpm) - Self.minBpm) / (Self.maxBpm - Self.minBpm)))
        VStack(spacing: 0) {
            ChassisHeaderBar("调频创作台", onBack: { viewModel.popRoute() }) {
                Button { viewModel.navigate(to: .stationEditor(nil)) } label: {
                    HStack(spacing: 4) {
                        BraunIcon(.plus, size: 14, color: pal.accent)
                        Text("刻录").font(.system(size: 13.5, weight: .medium)).foregroundStyle(pal.accent)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 14) {
                    BraunFmRulerView(frequencyMhz: selectedStation.frequencyMhz, stations: viewModel.stations, activeStationId: selectedStation.id, height: 48, onSelectStation: { pickStation($0) })
                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader("频段台位", trailingTitle: selectedStation.isBuiltIn ? nil : "编辑当前台", onTrailingAction: selectedStation.isBuiltIn ? nil : { viewModel.navigate(to: .stationEditor(selectedStation)) })
                        LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                            ForEach(viewModel.stations) { st in
                                StationChipButton(station: st, isActive: st.id == selectedStation.id, height: 38) { pickStation(st) }
                            }
                        }
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader("节奏速度", trailingTitle: bpm == selectedStation.bpm ? "默认" : "自动") { bpm = selectedStation.bpm }
                        HStack(spacing: 12) {
                            Text("\(bpm)").font(.system(size: 28, weight: .bold)).monospacedDigit().foregroundStyle(pal.ink)
                            Text("BPM").font(.system(size: 12, weight: .semibold)).foregroundStyle(pal.iconMuted)
                            Spacer()
                            stepButton("−") { bpm = max(Int(Self.minBpm), bpm - 2) }
                            stepButton("+") { bpm = min(Int(Self.maxBpm), bpm + 2) }
                        }
                        BraunLinearScale(value: bpmNorm, divisions: 40, height: 32, onChanged: { bpm = Int((Self.minBpm + $0 * (Self.maxBpm - Self.minBpm)).rounded()) }, semanticLabel: "速度 BPM")
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader("声音描述", trailingTitle: caption == selectedStation.caption ? nil : "重置") { caption = selectedStation.caption }
                        TextField("描述乐器、氛围与空间感…", text: $caption, axis: .vertical)
                            .textFieldStyle(.plain).font(.system(size: 13.5)).foregroundStyle(pal.ink).tint(pal.accent)
                            .lineLimit(2...4).padding(12).braunGlassSurface(cornerRadius: 12)
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader("音质档位")
                        BraunDetentBar(
                            options: [BraunDetentOption(value: MusicRenderMode.fast, label: "I 极速"), BraunDetentOption(value: MusicRenderMode.balanced, label: "II 均衡"), BraunDetentOption(value: MusicRenderMode.studio, label: "III 录音室")],
                            selection: $renderMode, borderless: true
                        )
                    }
                }
                .padding(.horizontal, 20).padding(.bottom, 18)
            }
            HStack(spacing: 10) {
                Button("写一首歌") {
                    viewModel.applyComposerTune(station: selectedStation, bpm: bpm, caption: caption, renderMode: renderMode, playNow: false, popToRoot: false)
                    viewModel.navigate(to: .lyrics(nil))
                }.buttonStyle(BraunPrimaryButtonStyle())
                Button("应用并播放") {
                    viewModel.applyComposerTune(station: selectedStation, bpm: bpm, caption: caption, renderMode: renderMode, playNow: true)
                }
                .buttonStyle(BraunGlassButtonStyle())
            }
            .padding(.horizontal, 20).padding(.vertical, 14)
        }
        .onChange(of: viewModel.currentStation) { _, updated in
            if selectedStation != updated { (selectedStation, bpm, caption) = (updated, viewModel.customBpmOverride ?? updated.bpm, viewModel.customCaptionOverride ?? updated.caption) }
        }
        .onChange(of: viewModel.stations) { _, list in
            if let fresh = list.first(where: { $0.id == selectedStation.id }) {
                if fresh != selectedStation { (selectedStation, bpm, caption) = (fresh, fresh.bpm, fresh.caption) }
            } else {
                let fallback = viewModel.currentStation
                (selectedStation, bpm, caption) = (fallback, fallback.bpm, fallback.caption)
            }
        }
    }

    private func stepButton(_ glyph: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(glyph).font(.system(size: 18, weight: .light)).foregroundStyle(pal.ink)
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
            ChassisHeaderBar(editingStation == nil ? "刻录新电台" : "编辑电台") { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 16) {
                    TextField("电台名称", text: $name).braunEtchedField(isFocused: nameFocused).focused($nameFocused)
                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader("频点 \(String(format: "%.1f", freq)) MHz")
                        BraunFmRulerView(frequencyMhz: freq, occupiedFrequencies: occupied, height: 48, onPickFrequency: { freq = $0 })
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader("声学描述")
                        TextField("描述乐器与情绪…", text: $caption, axis: .vertical)
                            .textFieldStyle(.plain).font(.system(size: 13.5)).foregroundStyle(pal.ink).tint(pal.accent)
                            .lineLimit(2...4).padding(12).braunGlassSurface(cornerRadius: 12)
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        BraunSectionHeader("默认速度", trailingTitle: "\(bpm) BPM")
                        BraunLinearScale(value: min(1, max(0, Double(bpm - 60) / 100.0)), divisions: 40, height: 32, onChanged: { bpm = Int((60 + $0 * 100).rounded()) }, semanticLabel: "默认速度")
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        BraunSectionHeader("机身色板", trailingTitle: MorandiPalette.byIndex(paletteIndex).name)
                        HStack(spacing: 10) {
                            ForEach(MorandiPalette.allPalettes, id: \.paletteIndex) { item in
                                Button { paletteIndex = item.paletteIndex } label: {
                                    Circle().fill(item.accent).frame(width: 24, height: 24)
                                        .overlay(Circle().strokeBorder(item.paletteIndex == paletteIndex ? pal.ink : .clear, lineWidth: 2).padding(-3))
                                }
                                .buttonStyle(.plain).accessibilityLabel(item.name)
                            }
                        }
                    }
                }
                .padding(.horizontal, 20).padding(.bottom, 18)
            }
            VStack(spacing: 10) {
                Button("保存电台") {
                    let saved = FmStation(id: editingStation?.id ?? "custom_\(Int(Date().timeIntervalSince1970))", name: name.trimmingCharacters(in: .whitespaces), frequencyMhz: freq, caption: caption.trimmingCharacters(in: .whitespaces), bpm: bpm, keyscale: editingStation?.keyscale ?? "C minor", paletteIndex: paletteIndex)
                    if viewModel.saveCustomStation(saved) {
                        viewModel.selectStation(saved)
                        viewModel.popRoute()
                    }
                }
                .buttonStyle(BraunPrimaryButtonStyle()).disabled(!canSave)
                if let editingStation, !editingStation.isBuiltIn {
                    Button("删除此电台") {
                        if viewModel.deleteCustomStation(id: editingStation.id) { viewModel.popRoute() }
                    }
                    .buttonStyle(BraunGlassButtonStyle())
                }
            }
            .padding(.horizontal, 20).padding(.vertical, 14)
        }
    }
}
