import BellbirdCore
import SwiftUI

private func friendlyModelName(for pack: InstalledModelPack) -> String {
    let lower = pack.id.lowercased()
    let modelLower = pack.modelId.lowercased()
    if lower.hasPrefix("ace_flash") || lower.hasPrefix("ace-flash") || modelLower.hasPrefix("ace_flash") || modelLower.hasPrefix("ace-flash") {
        return "ACE Flash 音乐引擎"
    }
    return pack.id
}

/// RT 20 sculptural calibration stage shown during initial model load.
public struct TerminalBootView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal

    public init(viewModel: RadioViewModel) { self.viewModel = viewModel }

    public var body: some View {
        VStack(spacing: 0) {
            Spacer(minLength: 40)
            BraunIcon(.music, size: 44, color: pal.ink)
                .padding(.bottom, 18)
            Text("正在准备音乐")
                .font(.system(size: 20, weight: .semibold))
                .foregroundStyle(pal.ink)
                .lineLimit(1)
                .padding(.bottom, 26)
            BraunLinearScale(
                value: viewModel.bootProgress,
                divisions: 40,
                labels: ["检查", "加载", "就绪"],
                activeLabelIndex: min(2, max(0, viewModel.bootStepIndex)),
                height: 42,
                semanticLabel: "准备进度",
                accessibilityValueText: ["检查模型", "加载引擎", "准备就绪"][min(2, max(0, viewModel.bootStepIndex))]
            )
            .padding(.horizontal, 8)
            if !viewModel.bootStageCaption.isEmpty {
                Text(viewModel.bootStageCaption)
                    .font(.system(size: 12.5))
                    .foregroundStyle(pal.iconMuted)
                    .lineLimit(2)
                    .multilineTextAlignment(.center)
                    .padding(.top, 14)
            }
            Spacer(minLength: 40)
            Button {
                viewModel.cancelBootstrap()
                viewModel.navigate(to: .modelSetup)
            } label: {
                HStack(spacing: 4) {
                    Text("更换模型")
                        .font(.system(size: 13, weight: .medium))
                    BraunIcon(.chevronRight, size: 12, color: pal.iconMuted)
                }
                .foregroundStyle(pal.iconMuted)
                .padding(.vertical, 10)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 28)
        .padding(.bottom, 20)
    }
}

/// Minimal in-chassis model deck with engineering controls folded inside "高级选项".
public struct ModelDeckView: View {
    public let viewModel: RadioViewModel
    public let onPickLocalDirectory: (() -> Void)?
    public let onPickBbpack: (() -> Void)?
    @Environment(\.braunPalette) private var pal
    @State private var showAdvanced = false
    @State private var pendingDeletePack: InstalledModelPack?

    public init(viewModel: RadioViewModel, onPickLocalDirectory: (() -> Void)? = nil, onPickBbpack: (() -> Void)? = nil) {
        self.viewModel = viewModel
        self.onPickLocalDirectory = onPickLocalDirectory
        self.onPickBbpack = onPickBbpack
    }

    private var modeBinding: Binding<Bool> {
        Binding(get: { viewModel.isDemoMode }, set: { if $0 != viewModel.isDemoMode { viewModel.toggleDemoMode() } })
    }

    public var body: some View {
        VStack(spacing: 0) {
            ChassisHeaderBar("模型") { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 14) {
                    if viewModel.isImportingModel {
                        VStack(alignment: .leading, spacing: 8) {
                            BraunLinearScale(
                                value: viewModel.importProgress,
                                divisions: 40,
                                height: 32,
                                semanticLabel: "导入进度"
                            )
                            Text(viewModel.importStatusLabel.isEmpty ? "正在导入模型…" : viewModel.importStatusLabel)
                                .font(.system(size: 12))
                                .monospacedDigit()
                                .foregroundStyle(pal.iconMuted)
                        }
                        .padding(.top, 4)
                    }

                    if viewModel.isWarmingUp {
                        VStack(alignment: .leading, spacing: 8) {
                            BraunLinearScale(
                                value: viewModel.warmupProgress,
                                divisions: 40,
                                labels: ["检查", "准备", "就绪"],
                                activeLabelIndex: viewModel.warmupProgress < 0.35 ? 0 : (viewModel.warmupProgress < 0.99 ? 1 : 2),
                                height: 36,
                                semanticLabel: "模型准备进度"
                            )
                            Text(viewModel.warmupLabel)
                                .font(.system(size: 12))
                                .monospacedDigit()
                                .foregroundStyle(pal.iconMuted)
                        }
                        .padding(.top, 4)
                    }

                    BraunSectionHeader("已安装模型")
                    if viewModel.installedPacks.isEmpty {
                        Text("尚未导入模型包。可先使用演示模式体验。")
                            .font(.system(size: 13))
                            .foregroundStyle(pal.iconMuted)
                            .padding(.vertical, 8)
                    } else {
                        VStack(spacing: 0) {
                            ForEach(viewModel.installedPacks) { pack in
                                let isActive = viewModel.activePack?.id == pack.id
                                BraunEtchedRow(
                                    title: friendlyModelName(for: pack),
                                    subtitle: pack.warmedUp ? "已就绪" : "待准备",
                                    leadingDotColor: isActive ? pal.accent : (pack.warmedUp ? pal.success : pal.iconMuted.opacity(0.45)),
                                    trailingText: isActive ? "当前" : "启用",
                                    isActiveState: isActive,
                                    onTap: { if !isActive && !viewModel.isModelBusy { viewModel.activateModelPack(id: pack.id) } }
                                )
                            }
                        }
                    }

                    if let onPickBbpack {
                        Button("导入模型包", action: onPickBbpack)
                            .buttonStyle(BraunPrimaryButtonStyle())
                            .disabled(viewModel.isModelBusy)
                            .padding(.top, 6)
                    }

                    DisclosureGroup("高级选项", isExpanded: $showAdvanced) {
                        VStack(alignment: .leading, spacing: 14) {
                            BraunDetentBar(
                                options: [
                                    BraunDetentOption(value: false, label: "CoreML ANE"),
                                    BraunDetentOption(value: true, label: "演示合成"),
                                ],
                                selection: modeBinding,
                                borderless: true
                            )

                            if let onPickLocalDirectory {
                                Button("挂载本地模型目录", action: onPickLocalDirectory)
                                    .buttonStyle(BraunGlassButtonStyle())
                                    .disabled(viewModel.isModelBusy)
                            }

                            if let active = viewModel.activePack {
                                HStack(spacing: 10) {
                                    Button("手动预热 ANE") { viewModel.warmupActiveModel() }
                                        .buttonStyle(BraunGlassButtonStyle())
                                        .disabled(viewModel.isModelBusy)
                                    Button { pendingDeletePack = active } label: {
                                        BraunIcon(.trash, size: 18, color: pal.danger)
                                            .frame(width: 48, height: 48)
                                            .braunGlassSurface(cornerRadius: 12, interactive: true)
                                    }
                                    .buttonStyle(.plain)
                                    .disabled(viewModel.isModelBusy)
                                    .accessibilityLabel(active.directoryName.isEmpty ? "解除关联" : "删除模型")
                                }

                                VStack(alignment: .leading, spacing: 4) {
                                    detailLine("包 ID", active.id)
                                    detailLine("版本", active.packVersion)
                                    if !active.modelFp.isEmpty {
                                        detailLine("指纹", active.modelFp.uppercased())
                                    }
                                }
                                .padding(.top, 2)
                            }
                            Button { viewModel.navigate(to: .onboarding) } label: {
                                HStack {
                                    Text("重选初始电台").font(.system(size: 13))
                                    Spacer()
                                    BraunIcon(.chevronRight, size: 12, color: pal.iconMuted)
                                }
                                .foregroundStyle(pal.inkSecondary)
                                .padding(.vertical, 4)
                            }
                            .buttonStyle(.plain)
                        }
                        .padding(.top, 12)
                    }
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(pal.inkSecondary)
                    .tint(pal.accent)
                    .padding(.top, 10)
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 28)
            }
        }
        .confirmationDialog(
            pendingDeletePack.map { $0.directoryName.isEmpty ? "解除本地模型关联？" : "删除模型安装包？" } ?? "",
            isPresented: Binding(get: { pendingDeletePack != nil }, set: { if !$0 { pendingDeletePack = nil } }),
            titleVisibility: .visible
        ) {
            if let pack = pendingDeletePack {
                Button(pack.directoryName.isEmpty ? "解除关联" : "删除安装包", role: .destructive) {
                    viewModel.deleteModelPack(id: pack.id)
                    pendingDeletePack = nil
                }
            }
            Button("取消", role: .cancel) { pendingDeletePack = nil }
        } message: {
            if let pack = pendingDeletePack {
                Text(pack.directoryName.isEmpty
                     ? "仅移除目录引用，不会删除磁盘上的原始文件。"
                     : "将删除已导入的模型文件，删除后需重新导入。")
            }
        }
    }

    private func detailLine(_ label: String, _ value: String) -> some View {
        HStack(spacing: 8) {
            Text(label)
                .font(.system(size: 11.5))
                .foregroundStyle(pal.iconMuted)
                .frame(width: 40, alignment: .leading)
            Text(value)
                .font(.system(size: 11.5))
                .monospaced()
                .foregroundStyle(pal.inkSecondary)
                .lineLimit(1)
        }
    }
}

/// First-run sculptural FM picker using the shared `StationGlassRail`.
public struct StationOnboardingView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal
    @State private var previewStation: FmStation

    public init(viewModel: RadioViewModel) {
        self.viewModel = viewModel
        _previewStation = State(initialValue: viewModel.currentStation)
    }

    public var body: some View {
        VStack(spacing: 0) {
            Spacer(minLength: 48)
            Text("FM \(previewStation.formattedFrequency)")
                .font(.system(size: 52, weight: .bold))
                .monospacedDigit()
                .tracking(-1.2)
                .foregroundStyle(pal.ink)
                .contentTransition(.numericText())
            Text(previewStation.localizedDisplayName)
                .font(.system(size: 24, weight: .semibold))
                .foregroundStyle(pal.ink.opacity(0.92))
                .padding(.top, 8)
            Spacer(minLength: 40)
            StationGlassRail(
                stations: viewModel.stations,
                selectedStationId: previewStation.id,
                showFrequency: false,
                onSelect: { st in
                    previewStation = st
                    viewModel.previewPaletteIndex = st.paletteIndex
                }
            )
            Spacer(minLength: 40)
            Button("选定电台") {
                viewModel.previewPaletteIndex = nil
                viewModel.selectStation(previewStation)
                viewModel.popToRoot()
            }
            .buttonStyle(BraunPrimaryButtonStyle())
        }
        .padding(.horizontal, 24)
        .padding(.bottom, 26)
        .onAppear {
            viewModel.previewPaletteIndex = previewStation.paletteIndex
        }
        .onDisappear {
            viewModel.previewPaletteIndex = nil
        }
    }
}
