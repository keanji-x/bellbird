import BellbirdCore
import SwiftUI

private struct BraunSheet<Content: View>: View {
    let title: String
    let palette: MorandiPalette
    let onDismiss: () -> Void
    let content: Content
    init(title: String, palette: MorandiPalette, onDismiss: @escaping () -> Void, @ViewBuilder content: () -> Content) {
        (self.title, self.palette, self.onDismiss, self.content) = (title, palette, onDismiss, content())
    }
    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(title).font(.system(size: 17, weight: .medium)).foregroundStyle(palette.ink)
                Spacer()
                Button("完成", action: onDismiss).buttonStyle(.plain).font(.system(size: 14, weight: .medium)).foregroundStyle(palette.accent)
            }
            .padding(.horizontal, 20).padding(.vertical, 14)
            BraunHairlineDivider(color: palette.hairline)
            ScrollView { VStack(alignment: .leading, spacing: 12) { content }.padding(20) }
        }
        .frame(minWidth: 340, minHeight: 380)
        .background(palette.sheetBackground)
        .foregroundStyle(palette.ink)
    }
}

public struct StationTuneSheet: View {
    @Bindable public var viewModel: RadioViewModel
    @State private var name = ""
    @State private var caption = ""
    @State private var freq = 99.9
    @State private var bpm = 92
    @State private var paletteIndex = 1
    public init(viewModel: RadioViewModel) { self.viewModel = viewModel }

    public var body: some View {
        let p = viewModel.palette
        BraunSheet(title: "调频与自建电台", palette: p, onDismiss: { viewModel.activeSheet = nil }) {
            HStack {
                Text("生成档位").font(.system(size: 13)).foregroundStyle(p.inkSecondary)
                Spacer()
                Picker("生成档位", selection: $viewModel.renderMode) {
                    ForEach(MusicRenderMode.allCases, id: \.self) { Text($0.rawValue.uppercased()).tag($0) }
                }.pickerStyle(.segmented).frame(maxWidth: 220)
            }
            BraunHairlineDivider(color: p.hairline)
            ForEach(viewModel.stations) { st in
                HStack {
                    Button {
                        viewModel.selectStation(st)
                        viewModel.activeSheet = nil
                    } label: {
                        HStack(spacing: 10) {
                            Circle().fill(MorandiPalette.byIndex(st.paletteIndex).accent).frame(width: 8, height: 8)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(st.name).font(.system(size: 14, weight: .medium)).foregroundStyle(p.ink)
                                Text("\(st.formattedFrequency) MHz · \(st.bpm) BPM · \(st.keyscale)").font(.system(size: 11, design: .monospaced)).foregroundStyle(p.inkSecondary)
                            }
                            Spacer()
                            if st.id == viewModel.currentStation.id { Image(systemName: "checkmark").foregroundStyle(p.accent) }
                        }
                    }.buttonStyle(.plain)
                    if !st.isBuiltIn {
                        Button(role: .destructive) { viewModel.deleteCustomStation(id: st.id) } label: { Image(systemName: "trash").foregroundStyle(p.danger) }.buttonStyle(.plain)
                    }
                }
                BraunHairlineDivider(color: p.hairline)
            }
            Text("新建自建电台").font(.system(size: 13, weight: .medium)).foregroundStyle(p.inkSecondary)
            TextField("电台名称", text: $name).textFieldStyle(.roundedBorder)
            TextField("声学描述（英文提示词）", text: $caption).textFieldStyle(.roundedBorder)
            HStack {
                Text("频点 \(String(format: "%.1f", freq))").font(.system(size: 12, design: .monospaced))
                Slider(value: $freq, in: 88.0...108.0, step: 0.2)
            }
            HStack {
                Stepper("BPM \(bpm)", value: $bpm, in: 40...200)
                Picker("色板", selection: $paletteIndex) {
                    ForEach(MorandiPalette.allPalettes, id: \.paletteIndex) { Text($0.name).tag($0.paletteIndex) }
                }
            }
            Button("保存电台") {
                viewModel.saveCustomStation(FmStation(id: "custom_\(Int(Date().timeIntervalSince1970))", name: name, frequencyMhz: freq, caption: caption, bpm: bpm, keyscale: "C minor", paletteIndex: paletteIndex))
                (name, caption) = ("", "")
            }
            .buttonStyle(.borderedProminent).tint(p.accent)
            .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty || caption.trimmingCharacters(in: .whitespaces).isEmpty)
        }
    }
}

public struct LyricsSheet: View {
    public let viewModel: RadioViewModel
    @State private var title = ""
    @State private var bodyText = ""
    public init(viewModel: RadioViewModel) { self.viewModel = viewModel }

    public var body: some View {
        let p = viewModel.palette
        BraunSheet(title: "词稿本", palette: p, onDismiss: { viewModel.activeSheet = nil }) {
            ForEach(viewModel.lyricDrafts) { d in
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(d.title).font(.system(size: 14, weight: .medium))
                        Text(d.languageTag).font(.system(size: 10, design: .monospaced)).foregroundStyle(p.inkSecondary)
                        Spacer()
                        Button(d.inRadioPool ? "在池中" : "加入电台池") { viewModel.toggleLyricInRadioPool(id: d.id) }
                            .buttonStyle(.plain).font(.system(size: 12)).foregroundStyle(d.inRadioPool ? p.accent : p.inkSecondary)
                        if !d.isBuiltIn {
                            Button(role: .destructive) { viewModel.deleteLyricDraft(id: d.id) } label: { Image(systemName: "trash").foregroundStyle(p.danger) }.buttonStyle(.plain)
                        }
                    }
                    Text(d.text).font(.system(size: 12)).foregroundStyle(p.inkSecondary).lineLimit(3)
                }
                BraunHairlineDivider(color: p.hairline)
            }
            Text("新增词稿").font(.system(size: 13, weight: .medium)).foregroundStyle(p.inkSecondary)
            TextField("标题", text: $title).textFieldStyle(.roundedBorder)
            TextEditor(text: $bodyText).frame(minHeight: 88).overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(p.hairline))
            Button("保存词稿") {
                viewModel.saveLyricDraft(LyricDraft(id: "lyric_\(Int(Date().timeIntervalSince1970))", title: title, text: bodyText, languageTag: "zh-CN", inRadioPool: true, updatedAtMs: Int64(Date().timeIntervalSince1970 * 1_000)))
                (title, bodyText) = ("", "")
            }
            .buttonStyle(.borderedProminent).tint(p.accent)
            .disabled(bodyText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
    }
}

public struct LibrarySheet: View {
    public let viewModel: RadioViewModel
    public let onRevealFile: ((URL) -> Void)?
    @State private var tab = 0
    public init(viewModel: RadioViewModel, onRevealFile: ((URL) -> Void)? = nil) { (self.viewModel, self.onRevealFile) = (viewModel, onRevealFile) }

    public var body: some View {
        let p = viewModel.palette
        BraunSheet(title: "电台库", palette: p, onDismiss: { viewModel.activeSheet = nil }) {
            Picker("分类", selection: $tab) {
                Text("收藏 (\(viewModel.favorites.count))").tag(0)
                Text("最近 (\(viewModel.recentTracks.count))").tag(1)
                Text("词稿 (\(viewModel.lyricDrafts.count))").tag(2)
            }.pickerStyle(.segmented)
            if tab == 0 {
                if viewModel.favorites.isEmpty { Text("暂无收藏曲目").font(.system(size: 13)).foregroundStyle(p.inkSecondary) }
                ForEach(viewModel.favorites) { fav in
                    trackRow(title: fav.title, bpm: fav.bpm, durationMs: fav.durationMs, palette: p, wavUrl: viewModel.favoriteWavUrl(id: fav.id), onPlay: { viewModel.playFavorite(fav) }, onMoreLike: { viewModel.playMoreLike(fav) })
                }
            } else if tab == 1 {
                if viewModel.recentTracks.isEmpty { Text("暂无最近缓存").font(.system(size: 13)).foregroundStyle(p.inkSecondary) }
                ForEach(viewModel.recentTracks) { trk in
                    trackRow(title: trk.title, bpm: trk.bpm, durationMs: trk.durationMs, palette: p, wavUrl: viewModel.cachedWavUrl(id: trk.id), onPlay: { viewModel.playCachedTrack(trk) }, onMoreLike: nil)
                }
            } else {
                ForEach(viewModel.lyricDrafts) { d in
                    HStack {
                        Text(d.title).font(.system(size: 14))
                        Spacer()
                        Text(d.inRadioPool ? "电台池" : "草稿").font(.system(size: 11)).foregroundStyle(p.inkSecondary)
                    }
                    BraunHairlineDivider(color: p.hairline)
                }
            }
        }
    }

    @ViewBuilder
    private func trackRow(title: String, bpm: Int, durationMs: Int, palette p: MorandiPalette, wavUrl: URL?, onPlay: @escaping () -> Void, onMoreLike: (() -> Void)?) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 14, weight: .medium))
                Text("\(bpm) BPM · \(DotMatrixWaveView.formatTime(durationMs))").font(.system(size: 11, design: .monospaced)).foregroundStyle(p.inkSecondary)
            }
            Spacer()
            Button {
                onPlay()
                viewModel.activeSheet = nil
            } label: { Image(systemName: "play.fill") }.buttonStyle(.plain)
            if let onMoreLike {
                Button {
                    onMoreLike()
                    viewModel.activeSheet = nil
                } label: { Image(systemName: "sparkles") }.buttonStyle(.plain)
            }
            if let onRevealFile, let wavUrl { Button { onRevealFile(wavUrl) } label: { Image(systemName: "folder") }.buttonStyle(.plain) }
        }
        BraunHairlineDivider(color: p.hairline)
    }
}

public struct ModelSetupSheet: View {
    public let viewModel: RadioViewModel
    public let onPickLocalDirectory: (() -> Void)?
    public let onPickBbpack: (() -> Void)?
    public init(viewModel: RadioViewModel, onPickLocalDirectory: (() -> Void)? = nil, onPickBbpack: (() -> Void)? = nil) {
        (self.viewModel, self.onPickLocalDirectory, self.onPickBbpack) = (viewModel, onPickLocalDirectory, onPickBbpack)
    }

    public var body: some View {
        let p = viewModel.palette
        BraunSheet(title: "模型与 ANE 预热", palette: p, onDismiss: { viewModel.activeSheet = nil }) {
            HStack {
                Text(viewModel.isDemoMode ? "当前：DEMO 演示合成" : "当前：CoreML ANE 模式").font(.system(size: 13, weight: .medium))
                Spacer()
                Button(viewModel.isDemoMode ? "切至真实模型" : "切至演示模式") { viewModel.toggleDemoMode() }.buttonStyle(.bordered)
            }
            BraunHairlineDivider(color: p.hairline)
            HStack(spacing: 12) {
                if let onPickLocalDirectory { Button("挂载本地目录", action: onPickLocalDirectory).buttonStyle(.bordered) }
                if let onPickBbpack { Button("导入 .bbpack", action: onPickBbpack).buttonStyle(.bordered) }
            }
            if viewModel.isWarmingUp || !viewModel.warmupLabel.isEmpty {
                ProgressView(value: viewModel.warmupProgress).tint(p.accent)
                Text(viewModel.warmupLabel).font(.system(size: 11, design: .monospaced)).foregroundStyle(p.inkSecondary)
            }
            ForEach(viewModel.installedPacks) { pack in
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(pack.id).font(.system(size: 14, weight: .medium))
                        Text("\(pack.packVersion) · \(pack.warmedUp ? "已预热" : "待预热")").font(.system(size: 11, design: .monospaced)).foregroundStyle(pack.warmedUp ? p.success : p.inkSecondary)
                    }
                    Spacer()
                    if viewModel.activePack?.id != pack.id {
                        Button("启用") { viewModel.activateModelPack(id: pack.id) }.buttonStyle(.bordered)
                    } else {
                        Button("预热 ANE") { viewModel.warmupActiveModel() }.buttonStyle(.borderedProminent).tint(p.accent).disabled(viewModel.isWarmingUp)
                    }
                    Button(role: .destructive) { viewModel.deleteModelPack(id: pack.id) } label: { Image(systemName: "trash").foregroundStyle(p.danger) }.buttonStyle(.plain)
                }
                BraunHairlineDivider(color: p.hairline)
            }
        }
    }
}
