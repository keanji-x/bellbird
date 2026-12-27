import SwiftUI

/// Platform-injected callbacks keeping `BellbirdUI` free of AppKit / UIKit imports.
public struct RadioPlatformActions: Sendable {
    public let onPickLocalModelDirectory: (@MainActor @Sendable () -> Void)?
    public let onPickBbpackFile: (@MainActor @Sendable () -> Void)?
    public let onRevealWavFile: (@MainActor @Sendable (URL) -> Void)?
    public init(
        onPickLocalModelDirectory: (@MainActor @Sendable () -> Void)? = nil,
        onPickBbpackFile: (@MainActor @Sendable () -> Void)? = nil,
        onRevealWavFile: (@MainActor @Sendable (URL) -> Void)? = nil
    ) {
        (self.onPickLocalModelDirectory, self.onPickBbpackFile, self.onRevealWavFile) = (onPickLocalModelDirectory, onPickBbpackFile, onRevealWavFile)
    }
}

/// Shared top navigation bar for secondary in-chassis screens.
struct ChassisHeaderBar<Trailing: View>: View {
    let title: String
    let onBack: () -> Void
    private let trailing: Trailing
    @Environment(\.braunPalette) private var pal

    init(_ title: String, onBack: @escaping () -> Void, @ViewBuilder trailing: () -> Trailing) {
        (self.title, self.onBack, self.trailing) = (title, onBack, trailing())
    }

    var body: some View {
        HStack(spacing: 8) {
            Button(action: onBack) {
                BraunIcon(.back, size: 17, color: pal.ink)
                    .frame(width: 28, height: 36, alignment: .leading)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("返回")

            Text(title)
                .font(.system(size: 18, weight: .semibold))
                .foregroundStyle(pal.ink)
                .lineLimit(1)
                .accessibilityAddTraits(.isHeader)

            Spacer(minLength: 8)
            trailing
        }
        .frame(height: 44)
        .padding(.horizontal, 20)
    }
}

extension ChassisHeaderBar where Trailing == EmptyView {
    init(_ title: String, onBack: @escaping () -> Void) {
        self.init(title, onBack: onBack) { EmptyView() }
    }
}

/// Single continuous anodized-aluminum / ceramic chassis hosting every screen via
/// `ChassisRoute` without modal sheets.
public struct RadioRootView: View {
    public let viewModel: RadioViewModel
    public let actions: RadioPlatformActions
    public let topSafeInset: CGFloat
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(viewModel: RadioViewModel, actions: RadioPlatformActions = RadioPlatformActions(), topSafeInset: CGFloat = 0) {
        self.viewModel = viewModel
        self.actions = actions
        self.topSafeInset = max(0, topSafeInset)
    }

    private var activeTransition: AnyTransition {
        if reduceMotion { return .opacity }
        let forward = viewModel.lastNavigationForward
        return .asymmetric(
            insertion: .move(edge: forward ? .trailing : .leading).combined(with: .opacity),
            removal: .move(edge: forward ? .leading : .trailing).combined(with: .opacity)
        )
    }

    public var body: some View {
        let pal = viewModel.palette
        let isStageTop = viewModel.routeStack.isEmpty && !viewModel.isBootstrappingModel
        ZStack(alignment: .bottom) {
            pal.backgroundGradient
                .ignoresSafeArea()
                .animation(.easeInOut(duration: 0.45), value: pal.paletteIndex)

            ZStack {
                RadioStageView(viewModel: viewModel, isStageVisible: isStageTop)
                    .padding(.top, topSafeInset)
                    .disabled(!isStageTop)
                    .allowsHitTesting(isStageTop)
                    .accessibilityHidden(!isStageTop)
                ForEach(Array(viewModel.routeStack.enumerated()), id: \.element.id) { idx, route in
                    let isTop = idx == viewModel.routeStack.count - 1 && !viewModel.isBootstrappingModel
                    ZStack {
                        pal.backgroundGradient.ignoresSafeArea()
                        routeView(for: route).padding(.top, topSafeInset)
                    }
                    .disabled(!isTop)
                    .allowsHitTesting(isTop)
                    .accessibilityHidden(!isTop)
                    .transition(activeTransition)
                }
                if viewModel.isBootstrappingModel {
                    ZStack {
                        pal.backgroundGradient.ignoresSafeArea()
                        TerminalBootView(viewModel: viewModel).padding(.top, topSafeInset)
                    }
                    .transition(.opacity)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .animation(.spring(duration: 0.34, bounce: 0.06), value: viewModel.routeStack)
            .animation(.easeInOut(duration: 0.24), value: viewModel.isBootstrappingModel)

            if let message = viewModel.errorMessage ?? viewModel.statusMessage {
                let isErr = viewModel.errorMessage != nil
                Group {
                    if isErr {
                        Text(message)
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(pal.danger)
                            .lineLimit(2)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 7)
                            .background(Capsule().fill(pal.sheetBackground.opacity(pal.isLight ? 0.94 : 0.90)))
                            .overlay(Capsule().strokeBorder(pal.danger.opacity(0.45), lineWidth: BraunMetrics.hairlineWidth))
                    } else {
                        Text(message)
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(pal.ink)
                            .lineLimit(2)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 7)
                            .braunGlassCapsule(interactive: false)
                    }
                }
                .padding(.horizontal, 24)
                .padding(.bottom, 86)
                .transition(.move(edge: .bottom).combined(with: .opacity))
                .onTapGesture {
                    viewModel.errorMessage = nil
                    viewModel.statusMessage = nil
                }
            }
        }
        .environment(\.braunPalette, pal)
        .preferredColorScheme(pal.preferredColorScheme)
        .focusable()
        .focusEffectDisabled()
        .onKeyPress(.escape) {
            guard !viewModel.routeStack.isEmpty, !viewModel.isBootstrappingModel else { return .ignored }
            viewModel.popRoute()
            return .handled
        }
        .animation(.easeOut(duration: 0.2), value: viewModel.errorMessage ?? viewModel.statusMessage)
        .task(id: viewModel.statusMessage) {
            guard let shown = viewModel.statusMessage else { return }
            try? await Task.sleep(for: .seconds(3))
            if !Task.isCancelled && viewModel.statusMessage == shown {
                viewModel.statusMessage = nil
            }
        }
        .confirmationDialog(
            "取消收藏「\(viewModel.pendingUnfavorite?.title ?? "")」？",
            isPresented: Binding(get: { viewModel.pendingUnfavorite != nil }, set: { if !$0 { viewModel.pendingUnfavorite = nil } }),
            titleVisibility: .visible
        ) {
            Button("取消收藏", role: .destructive) { viewModel.confirmRemoveFavorite() }
            Button("保留", role: .cancel) { viewModel.pendingUnfavorite = nil }
        }
    }

    @ViewBuilder
    private func routeView(for route: ChassisRoute) -> some View {
        switch route {
        case .stage:
            RadioStageView(viewModel: viewModel)
        case .composer:
            StationComposerView(viewModel: viewModel)
        case .stationEditor(let station):
            StationEditorView(viewModel: viewModel, editingStation: station)
        case .lyrics(let draft):
            LyricStationeryView(viewModel: viewModel, editingDraft: draft)
        case .library(let section):
            LibraryView(viewModel: viewModel, section: section, onRevealFile: actions.onRevealWavFile)
        case .modelSetup:
            ModelDeckView(viewModel: viewModel, onPickLocalDirectory: actions.onPickLocalModelDirectory, onPickBbpack: actions.onPickBbpackFile)
        case .onboarding:
            StationOnboardingView(viewModel: viewModel)
        }
    }
}
