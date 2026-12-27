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

@MainActor
@Observable
private final class DrawerDragController {
    var offset: CGFloat = 0

    func changed(_ dy: CGFloat) {
        offset = dy >= 0 ? dy : dy * 0.18
    }

    func ended(_ dy: CGFloat, predictedDy: CGFloat, reduceMotion: Bool, onDismiss: (() -> Void)?) {
        if dy > 85 || predictedDy > 140 {
            offset = 0
            onDismiss?()
        } else {
            let anim: Animation = reduceMotion ? .linear(duration: 0.1) : .spring(duration: 0.3, bounce: 0.14)
            withAnimation(anim) { offset = 0 }
        }
    }
}

private struct DrawerDragControllerKey: EnvironmentKey {
    static let defaultValue: DrawerDragController? = nil
}

private extension EnvironmentValues {
    var drawerDragController: DrawerDragController? {
        get { self[DrawerDragControllerKey.self] }
        set { self[DrawerDragControllerKey.self] = newValue }
    }
}

/// Shared top navigation bar for secondary in-chassis screens, drawers, and side inspectors.
struct ChassisHeaderBar<Trailing: View>: View {
    let title: String
    let onBack: () -> Void
    private let trailing: Trailing
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunPanelStyle) private var panelStyle
    @Environment(\.braunPanelIsRoot) private var isPanelRoot
    @Environment(\.braunClosePanel) private var closePanel
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.drawerDragController) private var drawerDrag

    init(_ title: String, onBack: @escaping () -> Void, @ViewBuilder trailing: () -> Trailing) {
        (self.title, self.onBack, self.trailing) = (title, onBack, trailing())
    }

    var body: some View {
        let showBack = panelStyle == .fullPage || !isPanelRoot
        HStack(spacing: 8) {
            if showBack {
                Button(action: onBack) {
                    BraunIcon(.back, size: 17, color: pal.ink)
                        .frame(width: 28, height: 36, alignment: .leading)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("返回")
            }

            Text(title)
                .font(.system(size: panelStyle == .fullPage ? 18 : 16.5, weight: .semibold))
                .foregroundStyle(pal.ink)
                .lineLimit(1)
                .accessibilityAddTraits(.isHeader)

            Spacer(minLength: 8)
            trailing

            if panelStyle != .fullPage, let closePanel {
                Button(action: closePanel) {
                    BraunIcon(.close, size: 15, color: pal.iconMuted)
                        .frame(width: 30, height: 30)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("关闭")
            }
        }
        .frame(height: 44)
        .padding(.horizontal, 20)
        .contentShape(Rectangle())
        .simultaneousGesture(
            DragGesture(minimumDistance: 8, coordinateSpace: .global)
                .onChanged { value in
                    drawerDrag?.changed(value.translation.height)
                }
                .onEnded { value in
                    drawerDrag?.ended(value.translation.height, predictedDy: value.predictedEndTranslation.height, reduceMotion: reduceMotion, onDismiss: closePanel)
                },
            isEnabled: drawerDrag != nil
        )
    }
}

extension ChassisHeaderBar where Trailing == EmptyView {
    init(_ title: String, onBack: @escaping () -> Void) {
        self.init(title, onBack: onBack) { EmptyView() }
    }
}

/// Elastic bottom Liquid Glass drawer used in `.compact` vertical chassis mode.
private struct ChassisGlassDrawer<Content: View>: View {
    let onDismiss: () -> Void
    private let content: Content
    @Environment(\.braunPalette) private var pal
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var drag = DrawerDragController()

    init(onDismiss: @escaping () -> Void, @ViewBuilder content: () -> Content) {
        self.onDismiss = onDismiss
        self.content = content()
    }

    private var drawerShape: UnevenRoundedRectangle {
        UnevenRoundedRectangle(
            topLeadingRadius: 24,
            bottomLeadingRadius: 0,
            bottomTrailingRadius: 0,
            topTrailingRadius: 24,
            style: .continuous
        )
    }

    private var dismissGesture: some Gesture {
        DragGesture(minimumDistance: 6, coordinateSpace: .global)
            .onChanged { drag.changed($0.translation.height) }
            .onEnded { drag.ended($0.translation.height, predictedDy: $0.predictedEndTranslation.height, reduceMotion: reduceMotion, onDismiss: onDismiss) }
    }

    var body: some View {
        VStack(spacing: 0) {
            Capsule()
                .fill(pal.ink.opacity(pal.isLight ? 0.22 : 0.28))
                .frame(width: 36, height: 4)
                .frame(maxWidth: .infinity)
                .frame(height: 24)
                .contentShape(Rectangle())
                .highPriorityGesture(dismissGesture)
                .accessibilityLabel("下拉关闭")

            content
                .environment(\.drawerDragController, drag)
        }
        .background {
            drawerShape.fill(
                reduceTransparency
                    ? pal.sheetBackground
                    : pal.sheetBackground.opacity(pal.isLight ? 0.72 : 0.68)
            )
        }
        .overlay(alignment: .top) {
            drawerShape
                .strokeBorder(
                    LinearGradient(
                        colors: [pal.seamLight.opacity(pal.isLight ? 0.92 : 0.70), .clear],
                        startPoint: .top,
                        endPoint: .center
                    ),
                    lineWidth: BraunMetrics.hairlineWidth
                )
                .allowsHitTesting(false)
        }
        .clipShape(drawerShape)
        .modifier(BraunGlassSurface(shape: drawerShape, interactive: false))
        .offset(y: drag.offset)
        .onDisappear { drag.offset = 0 }
    }
}

/// Single continuous anodized-aluminum / ceramic chassis hosting every screen across
/// mini bar, compact vertical radio with Liquid Glass drawer, and expanded dual-column studio.
public struct RadioRootView: View {
    public let viewModel: RadioViewModel
    public let actions: RadioPlatformActions
    public let topSafeInset: CGFloat
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    public init(viewModel: RadioViewModel, actions: RadioPlatformActions = RadioPlatformActions(), topSafeInset: CGFloat = 0) {
        self.viewModel = viewModel
        self.actions = actions
        self.topSafeInset = max(0, topSafeInset)
    }

    private func isDrawerRoute(_ route: ChassisRoute) -> Bool {
        switch route {
        case .composer, .library: true
        default: false
        }
    }

    private var activeTransition: AnyTransition {
        if reduceMotion { return .opacity }
        let forward = viewModel.lastNavigationForward
        return .asymmetric(
            insertion: .move(edge: forward ? .trailing : .leading).combined(with: .opacity),
            removal: .move(edge: forward ? .leading : .trailing).combined(with: .opacity)
        )
    }

    private var drawerTransition: AnyTransition {
        reduceMotion ? .opacity : .move(edge: .bottom).combined(with: .opacity)
    }

    public var body: some View {
        let pal = viewModel.palette
        GeometryReader { geo in
            let layout = ChassisLayoutMode.resolve(size: geo.size)
            let showDrawer = layout == .compact
                && !viewModel.isBootstrappingModel
                && !viewModel.routeStack.isEmpty
                && viewModel.routeStack.allSatisfy(isDrawerRoute)

            ZStack(alignment: .bottom) {
                pal.backgroundGradient
                    .ignoresSafeArea()
                    .animation(.easeInOut(duration: 0.45), value: pal.paletteIndex)

                switch layout {
                case .mini:
                    MiniRadioBarView(viewModel: viewModel)
                        .padding(.top, topSafeInset)
                case .compact:
                    compactBody(size: geo.size, pal: pal, showDrawer: showDrawer)
                case .expanded:
                    expandedBody(pal: pal)
                }

                if let message = viewModel.errorMessage ?? viewModel.statusMessage {
                    toastCapsule(message: message, isError: viewModel.errorMessage != nil, pal: pal)
                        .padding(.horizontal, 24)
                        .padding(.bottom, showDrawer ? 16 : (layout == .mini ? 10 : 86))
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                        .zIndex(10)
                        .onTapGesture {
                            viewModel.errorMessage = nil
                            viewModel.statusMessage = nil
                        }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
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

    private func compactBody(size: CGSize, pal: MorandiPalette, showDrawer: Bool) -> some View {
        let isStageTop = viewModel.routeStack.isEmpty && !viewModel.isBootstrappingModel
        let showFullPages = !showDrawer && !viewModel.routeStack.isEmpty
        let maxDrawerHeight = max(320, size.height - max(48, topSafeInset + 36))
        let isLibraryTop: Bool = {
            if case .library = viewModel.routeStack.last { return true }
            return false
        }()

        return ZStack(alignment: .bottom) {
            RadioStageView(viewModel: viewModel, isStageVisible: isStageTop)
                .padding(.top, topSafeInset)
                .scaleEffect(showDrawer && !reduceMotion ? 0.965 : 1.0)
                .disabled(!isStageTop)
                .allowsHitTesting(isStageTop)
                .accessibilityHidden(!isStageTop)

            if showDrawer {
                Color.black.opacity(pal.isLight ? 0.14 : 0.30)
                    .ignoresSafeArea()
                    .onTapGesture { viewModel.popToRoot() }
                    .transition(.opacity)

                ChassisGlassDrawer(onDismiss: { viewModel.popToRoot() }) {
                    drawerRouteStack
                        .frame(
                            height: isLibraryTop ? min(max(360, size.height * 0.70), maxDrawerHeight) : nil
                        )
                        .frame(maxHeight: maxDrawerHeight)
                        .environment(\.braunPanelStyle, .drawer)
                        .environment(\.braunPanelIsRoot, viewModel.routeStack.count == 1)
                        .environment(\.braunClosePanel, { viewModel.popToRoot() })
                }
                .transition(drawerTransition)
            }

            if showFullPages {
                ForEach(Array(viewModel.routeStack.enumerated()), id: \.element.id) { idx, route in
                    let isTop = idx == viewModel.routeStack.count - 1 && !viewModel.isBootstrappingModel
                    ZStack {
                        pal.backgroundGradient.ignoresSafeArea()
                        routeView(for: route).padding(.top, topSafeInset)
                    }
                    .environment(\.braunPanelStyle, .fullPage)
                    .environment(\.braunPanelIsRoot, true)
                    .environment(\.braunClosePanel, nil)
                    .disabled(!isTop)
                    .allowsHitTesting(isTop)
                    .accessibilityHidden(!isTop)
                    .transition(activeTransition)
                }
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
        .animation(.spring(duration: 0.36, bounce: 0.10), value: showDrawer)
        .animation(.spring(duration: 0.34, bounce: 0.06), value: viewModel.routeStack)
        .animation(.easeInOut(duration: 0.24), value: viewModel.isBootstrappingModel)
    }

    private func expandedBody(pal: MorandiPalette) -> some View {
        let panelShape = RoundedRectangle(cornerRadius: 20, style: .continuous)
        return ZStack {
            if viewModel.isBootstrappingModel {
                TerminalBootView(viewModel: viewModel)
                    .frame(maxWidth: 500)
                    .padding(.top, topSafeInset)
                    .transition(.opacity)
            } else if viewModel.routeStack.isEmpty {
                RadioStageView(viewModel: viewModel, isStageVisible: true)
                    .frame(maxWidth: 500)
                    .padding(.top, topSafeInset)
            } else {
                HStack(spacing: 12) {
                    Spacer(minLength: 0)
                    RadioStageView(viewModel: viewModel, isStageVisible: true)
                        .frame(minWidth: 360, maxWidth: 460)
                        .padding(.top, topSafeInset)

                    ZStack {
                        ForEach(Array(viewModel.routeStack.enumerated()), id: \.element.id) { idx, route in
                            let isTop = idx == viewModel.routeStack.count - 1
                            routeView(for: route)
                                .disabled(!isTop)
                                .allowsHitTesting(isTop)
                                .accessibilityHidden(!isTop)
                                .transition(activeTransition)
                        }
                    }
                    .environment(\.braunPanelStyle, .sideInspector)
                    .environment(\.braunPanelIsRoot, viewModel.routeStack.count == 1)
                    .environment(\.braunClosePanel, { viewModel.popToRoot() })
                    .background(
                        panelShape.fill(
                            reduceTransparency
                                ? pal.sheetBackground
                                : pal.sheetBackground.opacity(pal.isLight ? 0.68 : 0.62)
                        )
                    )
                    .clipShape(panelShape)
                    .modifier(BraunGlassSurface(shape: panelShape, interactive: false))
                    .frame(minWidth: 340, maxWidth: 460)
                    .padding(.top, topSafeInset + 12)
                    .padding(.bottom, 18)
                    .transition(reduceMotion ? .opacity : .move(edge: .trailing).combined(with: .opacity))
                    Spacer(minLength: 0)
                }
                .padding(.horizontal, 16)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .animation(.spring(duration: 0.34, bounce: 0.06), value: viewModel.routeStack)
        .animation(.easeInOut(duration: 0.24), value: viewModel.isBootstrappingModel)
    }

    @ViewBuilder
    private var drawerRouteStack: some View {
        if let topRoute = viewModel.routeStack.last {
            routeView(for: topRoute)
                .id(topRoute.id)
                .transition(activeTransition)
        }
    }

    @ViewBuilder
    private func toastCapsule(message: String, isError: Bool, pal: MorandiPalette) -> some View {
        if isError {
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
