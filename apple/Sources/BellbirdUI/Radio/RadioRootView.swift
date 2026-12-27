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

    func update(translationY dy: CGFloat) {
        offset = dy >= 0 ? dy : max(-16, dy * 0.18)
    }

    func reset(reduceMotion: Bool) {
        let anim: Animation = reduceMotion ? .linear(duration: 0.1) : .spring(duration: 0.3, bounce: 0.14)
        withAnimation(anim) { offset = 0 }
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
    @Environment(\.braunStrings) private var s
    @Environment(\.braunPanelStyle) private var panelStyle
    @Environment(\.braunPanelIsRoot) private var isPanelRoot
    @Environment(\.braunClosePanel) private var closePanel
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.drawerDragController) private var drawerDrag
    @GestureState private var headerDragDy: CGFloat = 0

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
                .accessibilityLabel(s.back)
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
                .accessibilityLabel(s.close)
            }
        }
        .frame(height: 44)
        .padding(.horizontal, 20)
        .contentShape(Rectangle())
        .simultaneousGesture(
            DragGesture(minimumDistance: 8, coordinateSpace: .global)
                .updating($headerDragDy) { value, state, _ in
                    state = value.translation.height
                }
                .onEnded { value in
                    if value.translation.height > 85 || value.predictedEndTranslation.height > 140 {
                        drawerDrag?.offset = 0
                        closePanel?()
                    }
                },
            isEnabled: drawerDrag != nil
        )
        .onChange(of: headerDragDy) { _, dy in
            guard let drawerDrag else { return }
            if dy == 0 {
                drawerDrag.reset(reduceMotion: reduceMotion)
            } else {
                drawerDrag.update(translationY: dy)
            }
        }
    }
}

extension ChassisHeaderBar where Trailing == EmptyView {
    init(_ title: String, onBack: @escaping () -> Void) {
        self.init(title, onBack: onBack) { EmptyView() }
    }
}

/// Elastic bottom Liquid Glass drawer used in `.compact` vertical chassis mode.
private struct ChassisGlassDrawer<Content: View>: View {
    static var grabberHeight: CGFloat { 24 }
    let onDismiss: () -> Void
    private let content: Content
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @GestureState private var handleDragOffset: CGFloat = 0
    @State private var headerDrag = DrawerDragController()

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
            .updating($handleDragOffset) { value, state, _ in
                let dy = value.translation.height
                state = dy >= 0 ? dy : max(-16, dy * 0.18)
            }
            .onEnded { value in
                if value.translation.height > 85 || value.predictedEndTranslation.height > 140 {
                    headerDrag.offset = 0
                    onDismiss()
                }
            }
    }

    var body: some View {
        let returnAnim: Animation = reduceMotion ? .linear(duration: 0.1) : .spring(duration: 0.3, bounce: 0.14)
        VStack(spacing: 0) {
            Capsule()
                .fill(pal.ink.opacity(pal.isLight ? 0.22 : 0.28))
                .frame(width: 36, height: 4)
                .frame(maxWidth: .infinity)
                .frame(height: Self.grabberHeight)
                .contentShape(Rectangle())
                .highPriorityGesture(dismissGesture)
                .accessibilityLabel(s.pullToClose)

            content
                .environment(\.drawerDragController, headerDrag)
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
        .offset(y: max(-16, handleDragOffset + headerDrag.offset))
        .animation(handleDragOffset == 0 ? returnAnim : nil, value: handleDragOffset)
        .onDisappear { headerDrag.offset = 0 }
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
    @State private var isMiniLayout = false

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
        let lang = viewModel.resolvedLanguage
        let s = viewModel.strings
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
            .onChange(of: layout, initial: true) { _, next in
                isMiniLayout = next == .mini
            }
        }
        .environment(\.braunPalette, pal)
        .environment(\.braunStrings, s)
        .environment(\.braunLanguage, lang)
        .environment(\.locale, lang.locale)
        .preferredColorScheme(pal.preferredColorScheme)
        .focusable()
        .focusEffectDisabled()
        .onKeyPress(.escape) {
            guard !isMiniLayout, !viewModel.routeStack.isEmpty, !viewModel.isBootstrappingModel else { return .ignored }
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
            s.confirmUnfavoriteTitle(viewModel.pendingUnfavorite?.title ?? ""),
            isPresented: Binding(get: { viewModel.pendingUnfavorite != nil }, set: { if !$0 { viewModel.pendingUnfavorite = nil } }),
            titleVisibility: .visible
        ) {
            Button(s.unfavorite, role: .destructive) { viewModel.confirmRemoveFavorite() }
            Button(s.keep, role: .cancel) { viewModel.pendingUnfavorite = nil }
        }
    }

    private func compactBody(size: CGSize, pal: MorandiPalette, showDrawer: Bool) -> some View {
        let isStageTop = viewModel.routeStack.isEmpty && !viewModel.isBootstrappingModel
        let showFullPages = !showDrawer && !viewModel.routeStack.isEmpty
        let maxDrawerHeight = max(200, size.height - topSafeInset - 20)
        let maxDrawerContentHeight = max(176, maxDrawerHeight - ChassisGlassDrawer<AnyView>.grabberHeight)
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

                VStack(spacing: 0) {
                    Spacer(minLength: topSafeInset + 20)
                        .allowsHitTesting(false)

                    ChassisGlassDrawer(onDismiss: { viewModel.popToRoot() }) {
                        Group {
                            if isLibraryTop {
                                drawerRouteStack
                                    .frame(height: min(max(220, size.height * 0.62), maxDrawerContentHeight))
                            } else {
                                ViewThatFits(in: .vertical) {
                                    drawerRouteStack
                                        .fixedSize(horizontal: false, vertical: true)
                                    drawerRouteStack
                                        .frame(height: maxDrawerContentHeight)
                                }
                            }
                        }
                        .environment(\.braunPanelStyle, .drawer)
                        .environment(\.braunPanelIsRoot, viewModel.routeStack.count == 1)
                        .environment(\.braunClosePanel, { viewModel.popToRoot() })
                    }
                }
                .ignoresSafeArea(edges: .bottom)
                .transition(drawerTransition)
            }

            if showFullPages, let topRoute = viewModel.routeStack.last {
                ZStack {
                    pal.backgroundGradient.ignoresSafeArea()
                    routeView(for: topRoute)
                        .id(topRoute.id)
                        .padding(.top, topSafeInset)
                }
                .environment(\.braunPanelStyle, .fullPage)
                .environment(\.braunPanelIsRoot, true)
                .environment(\.braunClosePanel, nil)
                .disabled(viewModel.isBootstrappingModel)
                .allowsHitTesting(!viewModel.isBootstrappingModel)
                .accessibilityHidden(viewModel.isBootstrappingModel)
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
                        if let topRoute = viewModel.routeStack.last {
                            routeView(for: topRoute)
                                .id(topRoute.id)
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
