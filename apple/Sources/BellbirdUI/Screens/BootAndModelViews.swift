import BellbirdCore
import SwiftUI

private func friendlyModelName(for pack: InstalledModelPack, strings s: BellbirdStrings) -> String {
    _ = pack
    return s.localMusicEngine
}

private struct ModelTonalButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        ModelTonalButtonBody(label: configuration.label, isPressed: configuration.isPressed)
    }
}

private struct ModelTonalButtonBody<Content: View>: View {
    let label: Content
    let isPressed: Bool
    @Environment(\.braunPalette) private var pal
    @Environment(\.isEnabled) private var enabled

    var body: some View {
        label
            .font(.system(size: 15, weight: .medium))
            .foregroundStyle(enabled ? pal.ink : pal.iconMuted.opacity(0.55))
            .frame(maxWidth: .infinity, minHeight: 48)
            .padding(.horizontal, 16)
            .background(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(pal.ink.opacity(pal.isLight ? 0.08 : 0.11))
            )
            .scaleEffect(isPressed && enabled ? 0.985 : 1.0)
            .animation(.spring(duration: 0.2, bounce: 0.12), value: isPressed)
            .contentShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
    }
}

/// RT 20 sculptural calibration stage shown during initial model load.
public struct TerminalBootView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s

    public init(viewModel: RadioViewModel) { self.viewModel = viewModel }

    public var body: some View {
        let clampedStep = min(2, max(0, viewModel.bootStepIndex))
        let stepCaption: String = {
            guard !viewModel.bootStageCaption.isEmpty else { return "" }
            switch clampedStep {
            case 0: return s.checkingModelEllipsis
            case 1: return s.loadingEngineEllipsis
            default: return s.modelReady
            }
        }()
        VStack(spacing: 0) {
            Spacer(minLength: 48)
            BraunIcon(.music, size: 42, color: pal.ink)
                .padding(.bottom, 18)
            Text(s.preparingMusic)
                .font(.system(size: 21, weight: .semibold))
                .foregroundStyle(pal.ink)
                .lineLimit(1)
                .padding(.bottom, 8)
            if !stepCaption.isEmpty {
                Text(stepCaption)
                    .font(.system(size: 13))
                    .foregroundStyle(pal.accent)
                    .lineLimit(2)
                    .multilineTextAlignment(.center)
                    .padding(.bottom, 28)
            } else {
                Spacer().frame(height: 24)
            }
            BraunLinearScale(
                value: viewModel.bootProgress,
                divisions: 40,
                labels: [s.stepCheck, s.stepLoad, s.stepReady],
                activeLabelIndex: clampedStep,
                height: 40,
                semanticLabel: s.progressLabel,
                accessibilityValueText: s.bootStepValue(clampedStep)
            )
            .padding(.horizontal, 12)
            Spacer(minLength: 48)
            Button {
                viewModel.cancelBootstrap()
                viewModel.navigate(to: .modelSetup)
            } label: {
                HStack(spacing: 4) {
                    Text(s.changeModel)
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

/// Minimal in-chassis model deck with engineering controls folded inside Advanced.
public struct ModelDeckView: View {
    public let viewModel: RadioViewModel
    public let onPickLocalDirectory: (() -> Void)?
    public let onPickBbpack: (() -> Void)?
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    @State private var showAdvanced = false
    @State private var pendingDeletePack: InstalledModelPack?

    public init(viewModel: RadioViewModel, onPickLocalDirectory: (() -> Void)? = nil, onPickBbpack: (() -> Void)? = nil) {
        self.viewModel = viewModel
        self.onPickLocalDirectory = onPickLocalDirectory
        self.onPickBbpack = onPickBbpack
    }

    /// Computes concise row subtitles that hide raw IDs for single installs and
    /// mathematically guarantee distinct labels across multiple installed packs.
    public nonisolated static func rowSubtitles(for packs: [InstalledModelPack], strings s: BellbirdStrings) -> [String] {
        guard !packs.isEmpty else { return [] }
        let statuses = packs.map { $0.warmedUp ? s.modelReady : s.modelPending }
        guard packs.count > 1 else { return statuses }

        func middleEllipsis(_ raw: String) -> String {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.count > 18 else { return trimmed }
            return String(trimmed.prefix(9)) + "…" + String(trimmed.suffix(7))
        }

        func tailSegment(_ raw: String) -> String {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return "" }
            return trimmed.split(whereSeparator: { $0 == "/" || $0 == "\\" }).last.map(String.init) ?? trimmed
        }

        let baseDetails = packs.map { pack -> String in
            let leaf = tailSegment(pack.directoryName)
            let modelTail = tailSegment(pack.modelId)
            let idTail = tailSegment(pack.id)
            let primaryRaw = !leaf.isEmpty ? leaf : (!modelTail.isEmpty ? modelTail : idTail)
            let token = middleEllipsis(primaryRaw)
            let ver = pack.packVersion.trimmingCharacters(in: .whitespacesAndNewlines)
            if !ver.isEmpty && ver.lowercased() != "local" && !primaryRaw.contains(ver) {
                return token.isEmpty ? "v\(ver)" : "\(token) · v\(ver)"
            }
            return token
        }

        var baseCounts: [String: Int] = [:]
        for detail in baseDetails { baseCounts[detail, default: 0] += 1 }

        var resolved = packs.enumerated().map { index, pack -> String in
            let base = baseDetails[index]
            if baseCounts[base, default: 0] <= 1 && !base.isEmpty {
                return base
            }
            let suffix = String(pack.id.trimmingCharacters(in: .whitespacesAndNewlines).suffix(6))
            guard !suffix.isEmpty else { return base }
            return base.isEmpty ? suffix : "\(base) · \(suffix)"
        }

        var resolvedCounts: [String: Int] = [:]
        for detail in resolved { resolvedCounts[detail, default: 0] += 1 }
        var seenOrdinal: [String: Int] = [:]
        var used: Set<String> = []
        for i in resolved.indices {
            let key = resolved[i]
            if key.isEmpty || resolvedCounts[key, default: 0] > 1 || used.contains(key) {
                var n = seenOrdinal[key, default: 0] + 1
                var candidate = key.isEmpty ? "#\(n)" : "\(key) · #\(n)"
                while used.contains(candidate) {
                    n += 1
                    candidate = key.isEmpty ? "#\(n)" : "\(key) · #\(n)"
                }
                seenOrdinal[key] = n
                resolved[i] = candidate
            }
            used.insert(resolved[i])
        }

        return packs.indices.map { "\(statuses[$0]) · \(resolved[$0])" }
    }

    private var modeBinding: Binding<Bool> {
        Binding(get: { viewModel.isDemoMode }, set: { if $0 != viewModel.isDemoMode { viewModel.toggleDemoMode() } })
    }

    public var body: some View {
        let hasPacks = !viewModel.installedPacks.isEmpty
        VStack(spacing: 0) {
            ChassisHeaderBar(s.modelsTitle) { viewModel.popRoute() }
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 18) {
                    if viewModel.isImportingModel {
                        GroupBox {
                            VStack(alignment: .leading, spacing: 8) {
                                BraunLinearScale(
                                    value: viewModel.importProgress,
                                    divisions: 40,
                                    height: 30,
                                    semanticLabel: s.importProgressLabel
                                )
                                Text(viewModel.importStatusLabel.isEmpty ? s.importingModelEllipsis : viewModel.importStatusLabel)
                                    .font(.system(size: 12))
                                    .monospacedDigit()
                                    .foregroundStyle(pal.iconMuted)
                            }
                        } label: {
                            Text(s.importingModelEllipsis)
                        }
                        .groupBoxStyle(.braun(padding: 12))
                    }

                    if viewModel.isWarmingUp {
                        GroupBox {
                            VStack(alignment: .leading, spacing: 8) {
                                BraunLinearScale(
                                    value: viewModel.warmupProgress,
                                    divisions: 40,
                                    labels: [s.stepCheck, s.stepPrepare, s.stepReady],
                                    activeLabelIndex: viewModel.warmupProgress < 0.35 ? 0 : (viewModel.warmupProgress < 0.99 ? 1 : 2),
                                    height: 34,
                                    semanticLabel: s.modelPrepProgressLabel
                                )
                                Text(viewModel.warmupLabel)
                                    .font(.system(size: 12))
                                    .monospacedDigit()
                                    .foregroundStyle(pal.iconMuted)
                            }
                        } label: {
                            Text(s.preparingMusic)
                        }
                        .groupBoxStyle(.braun(padding: 12))
                    }

                    GroupBox(s.installedModels) {
                        if viewModel.installedPacks.isEmpty {
                            Text(s.noModelInstalled)
                                .font(.system(size: 13))
                                .foregroundStyle(pal.iconMuted)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.vertical, 6)
                        } else {
                            let subtitles = Self.rowSubtitles(for: viewModel.installedPacks, strings: s)
                            VStack(spacing: 0) {
                                ForEach(Array(viewModel.installedPacks.enumerated()), id: \.element.id) { index, pack in
                                    let isActive = viewModel.activePack?.id == pack.id
                                    let isLast = index == viewModel.installedPacks.count - 1
                                    let title = friendlyModelName(for: pack, strings: s)
                                    let subtitle = subtitles[index]
                                    BraunEtchedRow(
                                        title: title,
                                        subtitle: subtitle,
                                        leadingDotColor: isActive ? pal.accent : (pack.warmedUp ? pal.success : pal.iconMuted.opacity(0.45)),
                                        trailingText: isActive ? s.activeLabel : s.activateLabel,
                                        isActiveState: isActive,
                                        showBottomBorder: !isLast,
                                        onTap: { if !isActive && !viewModel.isModelBusy { viewModel.activateModelPack(id: pack.id) } }
                                    )
                                    .accessibilityLabel("\(title), \(subtitle)")
                                }
                            }
                            .padding(.horizontal, 10)
                        }
                    }
                    .groupBoxStyle(.braun(padding: hasPacks ? 4 : 14))

                    if let onPickBbpack {
                        if hasPacks {
                            Button(s.importModelPack, action: onPickBbpack)
                                .buttonStyle(ModelTonalButtonStyle())
                                .disabled(viewModel.isModelBusy)
                        } else {
                            Button(s.importModelPack, action: onPickBbpack)
                                .buttonStyle(BraunPrimaryButtonStyle())
                                .disabled(viewModel.isModelBusy)
                        }
                    }

                    VStack(alignment: .leading, spacing: 12) {
                        Button {
                            withAnimation(.easeOut(duration: 0.2)) { showAdvanced.toggle() }
                        } label: {
                            HStack(spacing: 6) {
                                BraunIcon(.chevronRight, size: 11.5, color: pal.iconMuted)
                                    .rotationEffect(.degrees(showAdvanced ? 90 : 0))
                                Text(s.advancedOptions)
                                    .font(.system(size: 13, weight: .medium))
                                    .foregroundStyle(pal.inkSecondary)
                                Spacer()
                            }
                            .padding(.vertical, 4)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)

                        if showAdvanced {
                            VStack(alignment: .leading, spacing: 14) {
                                BraunDetentBar(
                                    options: [
                                        BraunDetentOption(value: false, label: s.localEngineMode),
                                        BraunDetentOption(value: true, label: s.demoSynthMode),
                                    ],
                                    selection: modeBinding,
                                    borderless: true
                                )

                                if let onPickLocalDirectory {
                                    Button(s.mountLocalDir, action: onPickLocalDirectory)
                                        .buttonStyle(BraunGlassButtonStyle())
                                        .disabled(viewModel.isModelBusy)
                                }

                                if let active = viewModel.activePack {
                                    HStack(spacing: 10) {
                                        Button(s.prepareEngineAgain) { viewModel.warmupActiveModel() }
                                            .buttonStyle(BraunGlassButtonStyle())
                                            .disabled(viewModel.isModelBusy)
                                        Button { pendingDeletePack = active } label: {
                                            BraunIcon(.trash, size: 18, color: pal.danger)
                                                .frame(width: 48, height: 48)
                                                .braunGlassSurface(cornerRadius: 12, interactive: true)
                                        }
                                        .buttonStyle(.plain)
                                        .disabled(viewModel.isModelBusy)
                                        .accessibilityLabel(active.directoryName.isEmpty ? s.unlinkAction : s.deletePackAction)
                                    }

                                    GroupBox {
                                        VStack(alignment: .leading, spacing: 6) {
                                            LabeledContent(s.packIdLabel, value: active.id)
                                            LabeledContent(s.versionLabel, value: active.packVersion)
                                            if !active.modelFp.isEmpty {
                                                LabeledContent(s.fingerprintLabel, value: active.modelFp.uppercased())
                                            }
                                        }
                                        .labeledContentStyle(.braun)
                                    }
                                    .groupBoxStyle(.braun(padding: 12))
                                }

                                Button { viewModel.navigate(to: .onboarding) } label: {
                                    HStack {
                                        Text(s.chooseDefaultStation).font(.system(size: 13))
                                        Spacer()
                                        BraunIcon(.chevronRight, size: 12, color: pal.iconMuted)
                                    }
                                    .foregroundStyle(pal.inkSecondary)
                                    .padding(.vertical, 4)
                                }
                                .buttonStyle(.plain)
                            }
                            .transition(.opacity.combined(with: .move(edge: .top)))
                        }
                    }
                    .padding(.top, 4)
                }
                .padding(.horizontal, 20)
                .padding(.top, 4)
                .padding(.bottom, 28)
            }
            .braunSoftScrollEdge(.vertical)
        }
        .confirmationDialog(
            pendingDeletePack.map { $0.directoryName.isEmpty ? s.unlinkLocalModel : s.deleteModelPackTitle } ?? "",
            isPresented: Binding(get: { pendingDeletePack != nil }, set: { if !$0 { pendingDeletePack = nil } }),
            titleVisibility: .visible
        ) {
            if let pack = pendingDeletePack {
                Button(pack.directoryName.isEmpty ? s.unlinkAction : s.deletePackAction, role: .destructive) {
                    viewModel.deleteModelPack(id: pack.id)
                    pendingDeletePack = nil
                }
            }
            Button(s.cancel, role: .cancel) { pendingDeletePack = nil }
        } message: {
            if let pack = pendingDeletePack {
                Text(pack.directoryName.isEmpty ? s.unlinkMessage : s.deletePackMessage)
            }
        }
    }
}

/// First-run sculptural station picker built on the wrap-around `BraunTumblerWheel`.
public struct StationOnboardingView: View {
    public let viewModel: RadioViewModel
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    @Environment(\.braunLanguage) private var lang
    @State private var previewStation: FmStation

    public init(viewModel: RadioViewModel) {
        self.viewModel = viewModel
        _previewStation = State(initialValue: viewModel.currentStation)
    }

    private var stationBinding: Binding<FmStation> {
        Binding(
            get: { previewStation },
            set: { next in
                guard next.id != previewStation.id else { return }
                previewStation = next
                withAnimation(.easeInOut(duration: 0.35)) {
                    viewModel.previewPaletteIndex = next.paletteIndex
                }
            }
        )
    }

    public var body: some View {
        let sortedStations = viewModel.stations.sorted { $0.frequencyMhz < $1.frequencyMhz }
        let mood = previewStation.moodSummary(in: lang)
        GeometryReader { geo in
            let isShort = geo.size.height < 460
            VStack(spacing: 0) {
                Spacer(minLength: isShort ? 8 : 36)
                Text(previewStation.displayName(in: lang))
                    .font(.system(size: isShort ? 28 : 34, weight: .semibold))
                    .tracking(-0.5)
                    .foregroundStyle(pal.ink)
                    .lineLimit(1)
                if let mood {
                    Text(mood)
                        .font(.system(size: isShort ? 12.5 : 13.5))
                        .foregroundStyle(pal.inkSecondary)
                        .multilineTextAlignment(.center)
                        .lineLimit(isShort ? 1 : 2)
                        .padding(.top, isShort ? 4 : 8)
                        .padding(.horizontal, 12)
                }
                Spacer(minLength: isShort ? 8 : 28)
                BraunTumblerWheel(
                    items: sortedStations,
                    selection: stationBinding,
                    rowHeight: isShort ? 36 : 44,
                    visibleRows: isShort ? 3 : 5,
                    wrapAround: true,
                    semanticLabel: s.stationFrequency,
                    valueLabel: { $0.displayName(in: lang) }
                ) { st, isSelected in
                    onboardingWheelRow(st, isSelected: isSelected)
                }
                Spacer(minLength: isShort ? 8 : 36)
                Button(s.selectStationCta) {
                    viewModel.previewPaletteIndex = nil
                    viewModel.selectStation(previewStation)
                    viewModel.popToRoot()
                }
                .buttonStyle(BraunPrimaryButtonStyle())
            }
            .padding(.horizontal, 24)
            .padding(.bottom, isShort ? 14 : 26)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .onAppear {
            viewModel.previewPaletteIndex = previewStation.paletteIndex
        }
        .onDisappear {
            viewModel.previewPaletteIndex = nil
        }
    }

    private func onboardingWheelRow(_ st: FmStation, isSelected: Bool) -> some View {
        let targetPal = MorandiPalette.byIndex(st.paletteIndex)
        let dotColor = (targetPal.isLight && !pal.isLight) ? targetPal.surfaceTop : targetPal.accent
        return HStack(spacing: 10) {
            Circle()
                .fill(dotColor.opacity(isSelected ? 1.0 : 0.65))
                .frame(width: isSelected ? 8 : 6, height: isSelected ? 8 : 6)
            Text(st.displayName(in: lang))
                .font(.system(size: isSelected ? 16 : 14.5, weight: isSelected ? .semibold : .regular))
                .foregroundStyle(isSelected ? pal.ink : pal.iconMuted)
                .lineLimit(1)
        }
        .padding(.horizontal, 16)
    }
}
