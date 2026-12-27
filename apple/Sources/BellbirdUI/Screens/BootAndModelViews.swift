import BellbirdCore
import SwiftUI

/// Reusable compact station chip shared by `StationOnboardingView` and `StationComposerView`.
struct StationChipButton: View {
    let station: FmStation
    let isActive: Bool
    let height: CGFloat
    let onTap: () -> Void
    @Environment(\.braunPalette) private var pal

    var body: some View {
        let targetPal = MorandiPalette.byIndex(station.paletteIndex)
        let dotColor = (targetPal.isLight && !pal.isLight) ? targetPal.surfaceTop : targetPal.accent
        Button(action: onTap) {
            HStack(spacing: 7) {
                Circle().fill(dotColor).frame(width: 7, height: 7)
                Text(station.localizedDisplayName)
                    .font(.system(size: height >= 42 ? 13.5 : 13, weight: isActive ? .semibold : .medium))
                    .foregroundStyle(pal.ink)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(station.formattedFrequency)
                    .font(.system(size: 11))
                    .monospacedDigit()
                    .foregroundStyle(isActive ? pal.accent : pal.iconMuted)
            }
            .padding(.horizontal, 10)
            .frame(height: height)
            .braunGlassSurface(cornerRadius: 10)
            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(isActive ? pal.accent.opacity(0.75) : .clear, lineWidth: 1))
        }
        .buttonStyle(.plain)
    }
}

/// RT 20 sculptural calibration stage shown during initial CoreML ANE model load.
public struct TerminalBootView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal

    public init(viewModel: RadioViewModel) { self.viewModel = viewModel }

    public var body: some View {
        let pct = Int((min(1, max(0, viewModel.bootProgress)) * 100).rounded())
        VStack(spacing: 0) {
            Spacer(minLength: 40)
            BraunIcon(.music, size: 44, color: pal.ink).padding(.bottom, 18)
            Text(viewModel.activePack?.id ?? "ACE Flash")
                .font(.system(size: 20, weight: .semibold)).foregroundStyle(pal.ink).lineLimit(1).padding(.bottom, 6)
            Text("校准中 · \(pct)%")
                .font(.system(size: 13.5, weight: .medium)).monospacedDigit().foregroundStyle(pal.inkSecondary).padding(.bottom, 26)
            BraunLinearScale(
                value: viewModel.bootProgress, divisions: 40,
                labels: ["01 校验模型", "02 装载引擎", "03 就绪"],
                activeLabelIndex: min(2, max(0, viewModel.bootStepIndex)), height: 42, semanticLabel: "模型校准进度"
            )
            .padding(.horizontal, 8)
            if !viewModel.bootStageCaption.isEmpty {
                Text(viewModel.bootStageCaption)
                    .font(.system(size: 12.5)).foregroundStyle(pal.iconMuted)
                    .lineLimit(2).multilineTextAlignment(.center).padding(.top, 14)
            }
            Spacer(minLength: 40)
            Button {
                viewModel.cancelBootstrap()
                viewModel.navigate(to: .modelSetup)
            } label: {
                HStack(spacing: 4) {
                    Text("切换其他模型").font(.system(size: 13, weight: .medium))
                    BraunIcon(.chevronRight, size: 12, color: pal.iconMuted)
                }
                .foregroundStyle(pal.iconMuted).padding(.vertical, 10)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 28).padding(.bottom, 20)
    }
}

/// In-chassis model & ANE compute deck replacing the legacy modal sheet.
public struct ModelDeckView: View {
    public let viewModel: RadioViewModel
    public let onPickLocalDirectory: (() -> Void)?
    public let onPickBbpack: (() -> Void)?
    @Environment(\.braunPalette) private var pal

    public init(viewModel: RadioViewModel, onPickLocalDirectory: (() -> Void)? = nil, onPickBbpack: (() -> Void)? = nil) {
        (self.viewModel, self.onPickLocalDirectory, self.onPickBbpack) = (viewModel, onPickLocalDirectory, onPickBbpack)
    }

    private var modeBinding: Binding<Bool> {
        Binding(get: { viewModel.isDemoMode }, set: { if $0 != viewModel.isDemoMode { viewModel.toggleDemoMode() } })
    }

    public var body: some View {
        VStack(spacing: 0) {
            ChassisHeaderBar("模型与算力") { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 14) {
                    BraunSectionHeader("运行模式")
                    BraunDetentBar(
                        options: [BraunDetentOption(value: false, label: "CoreML ANE"), BraunDetentOption(value: true, label: "演示合成")],
                        selection: modeBinding, borderless: true
                    )
                    if viewModel.isWarmingUp || !viewModel.warmupLabel.isEmpty {
                        VStack(alignment: .leading, spacing: 8) {
                            BraunSectionHeader("ANE 预热进度")
                            BraunLinearScale(
                                value: viewModel.warmupProgress, divisions: 40,
                                labels: ["01 编译图", "02 预热中", "03 就绪"],
                                activeLabelIndex: viewModel.warmupProgress < 0.35 ? 0 : (viewModel.warmupProgress < 0.99 ? 1 : 2),
                                height: 36, semanticLabel: "ANE 预热进度"
                            )
                            Text(viewModel.warmupLabel).font(.system(size: 12)).monospacedDigit().foregroundStyle(pal.iconMuted)
                        }
                        .padding(.top, 4)
                    }
                    BraunSectionHeader("已安装模型", trailingTitle: "\(viewModel.installedPacks.count) 个")
                    if viewModel.installedPacks.isEmpty {
                        Text("尚未导入模型包。当前可使用演示合成模式体验全部调频交互。")
                            .font(.system(size: 13)).foregroundStyle(pal.iconMuted).padding(.vertical, 8)
                    }
                    VStack(spacing: 0) {
                        ForEach(viewModel.installedPacks) { pack in
                            let isActive = viewModel.activePack?.id == pack.id
                            BraunEtchedRow(
                                title: pack.id,
                                subtitle: "\(pack.packVersion) · \(pack.warmedUp ? "已预热" : "待预热") · \(pack.modelFp.uppercased())",
                                leadingDotColor: isActive ? pal.accent : (pack.warmedUp ? pal.success : pal.iconMuted.opacity(0.45)),
                                trailingText: isActive ? "当前" : "启用", isActiveState: isActive,
                                onTap: { if !isActive { viewModel.activateModelPack(id: pack.id) } }
                            )
                            if isActive {
                                HStack(spacing: 10) {
                                    Button("预热 ANE") { viewModel.warmupActiveModel() }
                                        .buttonStyle(BraunGlassButtonStyle()).disabled(viewModel.isWarmingUp)
                                    Button { viewModel.deleteModelPack(id: pack.id) } label: {
                                        BraunIcon(.trash, size: 18, color: pal.danger)
                                            .frame(width: 48, height: 48).braunGlassSurface(cornerRadius: 12)
                                    }
                                    .buttonStyle(.plain).accessibilityLabel("删除模型 \(pack.id)")
                                }
                                .padding(.vertical, 10)
                            }
                        }
                    }
                    if onPickLocalDirectory != nil || onPickBbpack != nil {
                        VStack(spacing: 10) {
                            if let onPickLocalDirectory { Button("挂载本地模型目录", action: onPickLocalDirectory).buttonStyle(BraunPrimaryButtonStyle()) }
                            if let onPickBbpack { Button("导入 .bbpack 模型包", action: onPickBbpack).buttonStyle(BraunGlassButtonStyle()) }
                        }
                        .padding(.top, 6)
                    }
                    Button { viewModel.navigate(to: .onboarding) } label: {
                        HStack(spacing: 4) {
                            Text("浏览首启选频引导").font(.system(size: 13, weight: .medium))
                            BraunIcon(.chevronRight, size: 12, color: pal.iconMuted)
                        }
                        .foregroundStyle(pal.iconMuted).frame(maxWidth: .infinity).padding(.vertical, 10)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 20).padding(.bottom, 28)
            }
        }
    }
}

/// First-run sculptural FM picker previewing each station's OKLCH chassis live.
public struct StationOnboardingView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal

    public init(viewModel: RadioViewModel) { self.viewModel = viewModel }

    public var body: some View {
        let st = viewModel.currentStation
        VStack(spacing: 0) {
            Spacer(minLength: 36)
            Text("FM \(st.formattedFrequency)")
                .font(.system(size: 52, weight: .bold)).monospacedDigit().tracking(-1.2).foregroundStyle(pal.ink)
            Text(st.localizedDisplayName)
                .font(.system(size: 24, weight: .semibold)).foregroundStyle(pal.ink.opacity(0.92)).padding(.top, 8)
            Text("\(st.bpm) BPM · \(st.keyscale)")
                .font(.system(size: 12.5, weight: .medium)).monospacedDigit().foregroundStyle(pal.iconMuted).padding(.top, 6)
            Spacer(minLength: 28)
            ScrollView(showsIndicators: false) {
                LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)], spacing: 10) {
                    ForEach(viewModel.stations) { item in
                        StationChipButton(station: item, isActive: item.id == st.id, height: 44) { viewModel.selectStation(item) }
                    }
                }
            }
            .frame(maxHeight: 280)
            Spacer(minLength: 28)
            Button("加载频段") { viewModel.popToRoot() }.buttonStyle(BraunPrimaryButtonStyle())
        }
        .padding(.horizontal, 24).padding(.bottom, 26)
    }
}
