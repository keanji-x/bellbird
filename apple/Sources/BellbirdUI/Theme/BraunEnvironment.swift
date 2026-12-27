import SwiftUI

public enum ChassisLayoutMode: Equatable, Sendable {
    case mini
    case compact
    case expanded

    public nonisolated static func resolve(size: CGSize) -> ChassisLayoutMode {
        if size.height < 360 { return .mini }
        if size.width >= 760 { return .expanded }
        return .compact
    }
}

public enum BraunPanelStyle: Equatable, Sendable {
    case fullPage
    case drawer
    case sideInspector
}

public extension EnvironmentValues {
    @Entry var braunPalette: MorandiPalette = .slateMist
    @Entry var braunStrings: BellbirdStrings = .english
    @Entry var braunLanguage: ResolvedAppLanguage = .english
    @Entry var braunPanelStyle: BraunPanelStyle = .fullPage
    @Entry var braunPanelIsRoot: Bool = true
    @Entry var braunClosePanel: (@MainActor @Sendable () -> Void)? = nil
    @Entry var braunSelectionHaptic: (@MainActor @Sendable () -> Void)? = nil
    @Entry var braunMaxDrawerHeight: CGFloat? = nil
}

private struct BraunPrimaryStyleBody<Content: View>: View {
    let label: Content
    let isPressed: Bool
    @Environment(\.braunPalette) private var pal
    @Environment(\.isEnabled) private var enabled

    var body: some View {
        label
            .font(.system(size: 15.5, weight: .semibold))
            .foregroundStyle(enabled ? pal.ctaInk : pal.iconMuted.opacity(0.55))
            .frame(maxWidth: .infinity, minHeight: 48)
            .padding(.horizontal, 16)
            .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(enabled ? pal.ctaFill : pal.ink.opacity(pal.isLight ? 0.08 : 0.10)))
            .scaleEffect(isPressed && enabled ? 0.985 : 1.0)
            .animation(.spring(duration: 0.2, bounce: 0.12), value: isPressed)
            .contentShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
    }
}

private struct BraunGlassStyleBody<Content: View>: View {
    let label: Content
    let isPressed: Bool
    @Environment(\.braunPalette) private var pal
    @Environment(\.isEnabled) private var enabled

    var body: some View {
        let base = label
            .font(.system(size: 15, weight: .medium))
            .foregroundStyle(enabled ? pal.ink : pal.iconMuted.opacity(0.55))
            .frame(maxWidth: .infinity, minHeight: 48)
            .padding(.horizontal, 16)
            .braunGlassSurface(cornerRadius: 12, interactive: enabled)
            .contentShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        #if compiler(>=6.2)
        if #available(macOS 26.0, iOS 26.0, *) {
            base
        } else {
            base.scaleEffect(isPressed && enabled ? 0.985 : 1.0)
                .animation(.spring(duration: 0.2, bounce: 0.12), value: isPressed)
        }
        #else
        base.scaleEffect(isPressed && enabled ? 0.985 : 1.0)
            .animation(.spring(duration: 0.2, bounce: 0.12), value: isPressed)
        #endif
    }
}

public struct BraunPrimaryButtonStyle: ButtonStyle {
    public init() {}
    public func makeBody(configuration: Configuration) -> some View {
        BraunPrimaryStyleBody(label: configuration.label, isPressed: configuration.isPressed)
    }
}

public struct BraunGlassButtonStyle: ButtonStyle {
    public init() {}
    public func makeBody(configuration: Configuration) -> some View {
        BraunGlassStyleBody(label: configuration.label, isPressed: configuration.isPressed)
    }
}

public struct BraunEtchedFieldModifier: ViewModifier {
    public let isFocused: Bool
    public let font: Font
    @Environment(\.braunPalette) private var pal

    public init(isFocused: Bool = false, font: Font = .system(size: 15.5)) {
        self.isFocused = isFocused
        self.font = font
    }

    public func body(content: Content) -> some View {
        content
            .textFieldStyle(.plain)
            .font(font)
            .foregroundStyle(pal.ink)
            .tint(pal.accent)
            .padding(.vertical, 8)
            .overlay(alignment: .bottom) {
                Rectangle()
                    .fill(isFocused ? pal.accent : .clear)
                    .frame(height: 1)
                    .animation(.easeOut(duration: 0.16), value: isFocused)
            }
    }
}

private struct BraunGroupBoxBody: View {
    let configuration: GroupBoxStyleConfiguration
    let padding: CGFloat
    @Environment(\.braunPalette) private var pal

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            configuration.label
                .font(.system(size: 12, weight: .semibold))
                .tracking(0.3)
                .foregroundStyle(pal.iconMuted)

            well
        }
    }

    @ViewBuilder
    private var well: some View {
        configuration.content
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .braunTonalWell()
    }
}

public struct BraunGroupBoxStyle: GroupBoxStyle {
    public let padding: CGFloat

    public init(padding: CGFloat = 12) {
        self.padding = padding
    }

    public func makeBody(configuration: Configuration) -> some View {
        BraunGroupBoxBody(configuration: configuration, padding: padding)
    }
}

public extension GroupBoxStyle where Self == BraunGroupBoxStyle {
    static var braun: BraunGroupBoxStyle { BraunGroupBoxStyle() }
    static func braun(padding: CGFloat) -> BraunGroupBoxStyle { BraunGroupBoxStyle(padding: padding) }
}

private struct BraunLabeledContentBody: View {
    let configuration: LabeledContentStyleConfiguration
    @Environment(\.braunPalette) private var pal

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            configuration.label
                .font(.system(size: 12, weight: .semibold))
                .tracking(0.3)
                .foregroundStyle(pal.iconMuted)
                .lineLimit(1)
            Spacer(minLength: 8)
            configuration.content
                .font(.system(size: 12.5, weight: .medium))
                .monospacedDigit()
                .foregroundStyle(pal.inkSecondary)
                .lineLimit(1)
        }
    }
}

public struct BraunLabeledContentStyle: LabeledContentStyle {
    public init() {}

    public func makeBody(configuration: Configuration) -> some View {
        BraunLabeledContentBody(configuration: configuration)
    }
}

public extension LabeledContentStyle where Self == BraunLabeledContentStyle {
    static var braun: BraunLabeledContentStyle { BraunLabeledContentStyle() }
}

private struct BraunSoftScrollEdgeModifier: ViewModifier {
    let edges: Edge.Set

    @ViewBuilder
    func body(content: Content) -> some View {
        #if compiler(>=6.2)
        if #available(macOS 26.0, iOS 26.0, *) {
            content.scrollEdgeEffectStyle(.soft, for: edges)
        } else {
            content
        }
        #else
        content
        #endif
    }
}

private struct BraunConcentricContainerModifier: ViewModifier {
    let cornerRadius: CGFloat

    @ViewBuilder
    func body(content: Content) -> some View {
        #if compiler(>=6.2)
        if #available(macOS 26.0, iOS 26.0, *) {
            content.containerShape(.rect(cornerRadius: cornerRadius))
        } else {
            content
        }
        #else
        content
        #endif
    }
}

private struct BraunBareIconHoverModifier: ViewModifier {
    let size: CGFloat
    @Environment(\.braunPalette) private var pal
    @State private var isHovered = false

    func body(content: Content) -> some View {
        content
            .frame(width: size, height: size)
            .background {
                Circle().fill(isHovered ? pal.ink.opacity(0.06) : .clear)
            }
            .contentShape(Circle())
            .onHover { isHovered = $0 }
            .animation(.easeOut(duration: 0.14), value: isHovered)
    }
}

private struct BraunTonalWellModifier: ViewModifier {
    let cornerRadius: CGFloat
    @Environment(\.braunPalette) private var pal

    @ViewBuilder
    func body(content: Content) -> some View {
        let base = content.background(pal.ink.opacity(pal.isLight ? 0.042 : 0.055))
        #if compiler(>=6.2)
        if #available(macOS 26.0, iOS 26.0, *) {
            base.clipShape(.rect(corners: .concentric(minimum: 12), isUniform: true))
        } else {
            base.clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        }
        #else
        base.clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        #endif
    }
}

public extension View {
    func braunTonalWell(cornerRadius: CGFloat = 14) -> some View {
        modifier(BraunTonalWellModifier(cornerRadius: cornerRadius))
    }

    func braunEtchedField(isFocused: Bool = false, font: Font = .system(size: 15.5)) -> some View {
        modifier(BraunEtchedFieldModifier(isFocused: isFocused, font: font))
    }

    func braunSoftScrollEdge(_ edges: Edge.Set = .vertical) -> some View {
        modifier(BraunSoftScrollEdgeModifier(edges: edges))
    }

    func braunConcentricContainer(cornerRadius: CGFloat) -> some View {
        modifier(BraunConcentricContainerModifier(cornerRadius: cornerRadius))
    }

    func braunPlainMenu() -> some View {
        self
            .menuStyle(.button)
            .buttonStyle(.plain)
            .menuIndicator(.hidden)
    }

    func braunBareIconHover(size: CGFloat = 32) -> some View {
        modifier(BraunBareIconHoverModifier(size: size))
    }
}

public struct BraunGlassContainer<Content: View>: View {
    public let spacing: CGFloat
    private let content: Content
    public init(spacing: CGFloat = 8, @ViewBuilder content: () -> Content) {
        self.spacing = spacing
        self.content = content()
    }
    public var body: some View {
        #if compiler(>=6.2)
        if #available(macOS 26.0, iOS 26.0, *) { GlassEffectContainer(spacing: spacing) { content } } else { content }
        #else
        content
        #endif
    }
}

public struct BraunGlassSurface<S: InsettableShape>: ViewModifier {
    public let shape: S
    public let interactive: Bool
    public let tint: Color?
    @Environment(\.braunPalette) private var pal
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    public init(shape: S, interactive: Bool = false, tint: Color? = nil) {
        self.shape = shape
        self.interactive = interactive
        self.tint = tint
    }
    @ViewBuilder
    public func body(content: Content) -> some View {
        if reduceTransparency {
            content.background(shape.fill(pal.sheetBackground)).overlay(shape.strokeBorder(pal.hairline, lineWidth: BraunMetrics.hairlineWidth))
        } else {
            #if compiler(>=6.2)
            if #available(macOS 26.0, iOS 26.0, *) {
                if let tint {
                    content.glassEffect(.regular.tint(tint).interactive(interactive), in: shape)
                } else {
                    content.glassEffect(.regular.interactive(interactive), in: shape)
                }
            } else {
                fallbackGlass(content)
            }
            #else
            fallbackGlass(content)
            #endif
        }
    }
    private func fallbackGlass(_ content: Content) -> some View {
        content.background {
            ZStack {
                shape.fill(.ultraThinMaterial)
                if let tint {
                    shape.fill(tint)
                }
            }
        }
    }
}

private struct BraunGlassSelectionIDModifier<ID: Hashable & Sendable>: ViewModifier {
    let id: ID
    let namespace: Namespace.ID
    @ViewBuilder
    func body(content: Content) -> some View {
        #if compiler(>=6.2)
        if #available(macOS 26.0, iOS 26.0, *) { content.glassEffectID(id, in: namespace) } else { content.matchedGeometryEffect(id: id, in: namespace) }
        #else
        content.matchedGeometryEffect(id: id, in: namespace)
        #endif
    }
}

public extension View {
    func braunGlassSurface(cornerRadius: CGFloat = 12, interactive: Bool = false, tint: Color? = nil) -> some View {
        modifier(BraunGlassSurface(shape: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous), interactive: interactive, tint: tint))
    }
    func braunGlassCapsule(interactive: Bool = false, tint: Color? = nil) -> some View {
        modifier(BraunGlassSurface(shape: Capsule(), interactive: interactive, tint: tint))
    }
    func braunGlassSelectionID(_ id: some Hashable & Sendable, in namespace: Namespace.ID) -> some View {
        modifier(BraunGlassSelectionIDModifier(id: id, namespace: namespace))
    }
}

public struct BraunSectionHeader: View {
    public let title: String
    public let trailingTitle: String?
    public let onTrailingAction: (() -> Void)?
    @Environment(\.braunPalette) private var pal
    public init(_ title: String, trailingTitle: String? = nil, onTrailingAction: (() -> Void)? = nil) {
        (self.title, self.trailingTitle, self.onTrailingAction) = (title, trailingTitle, onTrailingAction)
    }
    public var body: some View {
        HStack(spacing: 12) {
            Text(title).font(.system(size: 12, weight: .semibold)).tracking(0.3).foregroundStyle(pal.iconMuted).lineLimit(1)
            Spacer(minLength: 8)
            if let trailingTitle, !trailingTitle.isEmpty {
                if let onTrailingAction {
                    Button(action: onTrailingAction) {
                        Text(trailingTitle).font(.system(size: 12.5, weight: .medium)).foregroundStyle(pal.accent).lineLimit(1).contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                } else {
                    Text(trailingTitle).font(.system(size: 12.5, weight: .medium)).foregroundStyle(pal.iconMuted).lineLimit(1)
                }
            }
        }
        .padding(.top, 12)
        .padding(.bottom, 6)
    }
}

public struct BraunEtchedRow<Leading: View>: View {
    public let title: String
    public let subtitle: String?
    public let leadingDotColor: Color?
    public let trailingText: String?
    public let isActiveState: Bool
    public let showChevron: Bool
    public let showTopBorder: Bool
    public let showBottomBorder: Bool
    public let onTap: (() -> Void)?
    private let leading: Leading
    @Environment(\.braunPalette) private var pal
    @State private var isHovered = false

    public init(
        title: String, subtitle: String? = nil, leadingDotColor: Color? = nil, trailingText: String? = nil,
        isActiveState: Bool = false, showChevron: Bool = false, showTopBorder: Bool = false,
        showBottomBorder: Bool = true, onTap: (() -> Void)? = nil, @ViewBuilder leading: () -> Leading
    ) {
        (self.title, self.subtitle, self.leadingDotColor, self.trailingText) = (title, subtitle, leadingDotColor, trailingText)
        (self.isActiveState, self.showChevron, self.showTopBorder, self.showBottomBorder) = (isActiveState, showChevron, showTopBorder, showBottomBorder)
        (self.onTap, self.leading) = (onTap, leading())
    }

    public var body: some View {
        let row = HStack(spacing: 12) {
            if Leading.self != EmptyView.self { leading.frame(width: 22) } else if let leadingDotColor { Circle().fill(leadingDotColor).frame(width: 8, height: 8) }
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.system(size: 15.5, weight: .medium)).foregroundStyle(pal.ink).lineLimit(2)
                if let subtitle, !subtitle.isEmpty { Text(subtitle).font(.system(size: 13)).foregroundStyle(pal.iconMuted).lineLimit(2) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if (trailingText?.isEmpty == false) || showChevron {
                HStack(spacing: 4) {
                    if let trailingText, !trailingText.isEmpty {
                        Text(trailingText).font(.system(size: 13, weight: isActiveState ? .semibold : .regular)).monospacedDigit().foregroundStyle(isActiveState ? pal.accent : pal.iconMuted).lineLimit(1)
                    }
                    if showChevron { BraunIcon(.chevronRight, size: 14, color: pal.iconMuted.opacity(0.85)) }
                }
            }
        }
        .padding(.vertical, 12)
        .frame(minHeight: 52)
        .background(isHovered && onTap != nil ? pal.ink.opacity(pal.isLight ? 0.04 : 0.05) : .clear)
        .overlay(alignment: .top) { if showTopBorder { BraunHairlineDivider(color: pal.hairline) } }
        .overlay(alignment: .bottom) { if showBottomBorder { BraunHairlineDivider(color: pal.hairline) } }
        .contentShape(Rectangle())
        .onHover { isHovered = $0 }
        if let onTap { Button(action: onTap) { row }.buttonStyle(.plain) } else { row }
    }
}

public extension BraunEtchedRow where Leading == EmptyView {
    init(
        title: String, subtitle: String? = nil, leadingDotColor: Color? = nil, trailingText: String? = nil,
        isActiveState: Bool = false, showChevron: Bool = false, showTopBorder: Bool = false,
        showBottomBorder: Bool = true, onTap: (() -> Void)? = nil
    ) {
        self.init(title: title, subtitle: subtitle, leadingDotColor: leadingDotColor, trailingText: trailingText, isActiveState: isActiveState, showChevron: showChevron, showTopBorder: showTopBorder, showBottomBorder: showBottomBorder, onTap: onTap) { EmptyView() }
    }
}

public struct BraunDetentOption<Value: Hashable & Sendable>: Identifiable, Sendable {
    public let value: Value
    public let label: String
    public var id: Value { value }
    public init(value: Value, label: String) { (self.value, self.label) = (value, label) }
}

public struct BraunDetentBar<Value: Hashable & Sendable>: View {
    public let options: [BraunDetentOption<Value>]
    @Binding public var selection: Value
    public let borderless: Bool
    public let height: CGFloat
    @Environment(\.braunPalette) private var pal
    @Environment(\.isEnabled) private var enabled
    @Namespace private var thumbSpace

    public init(options: [BraunDetentOption<Value>], selection: Binding<Value>, borderless: Bool = false, height: CGFloat = 40) {
        (self.options, self._selection, self.borderless, self.height) = (options, selection, borderless, max(40, height))
    }

    public var body: some View {
        let trackFill = pal.isLight ? pal.ink.opacity(0.05) : Color.white.opacity(0.05)
        let borderColor = enabled ? pal.hairline : pal.hairline.opacity(0.45)
        BraunGlassContainer(spacing: 4) {
            HStack(spacing: 0) {
                ForEach(Array(options.enumerated()), id: \.element.id) { index, option in
                    let selected = option.value == selection
                    if !borderless && index > 0 { Rectangle().fill(borderColor).frame(width: BraunMetrics.hairlineWidth) }
                    Button {
                        guard !selected else { return }
                        withAnimation(.spring(duration: 0.28, bounce: 0.08)) { selection = option.value }
                    } label: {
                        Text(option.label)
                            .font(.system(size: 13, weight: selected ? .semibold : .medium))
                            .foregroundStyle(enabled ? (selected ? pal.ink : pal.iconMuted) : pal.iconMuted.opacity(0.52))
                            .lineLimit(1)
                            .padding(.horizontal, 8)
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .background {
                                if selected {
                                    Color.clear
                                        .braunGlassSurface(cornerRadius: borderless ? 8 : 0, interactive: false)
                                        .braunGlassSelectionID("detentThumb", in: thumbSpace)
                                }
                            }
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
        }
        .padding(borderless ? 3 : 0)
        .frame(height: height)
        .background(RoundedRectangle(cornerRadius: 11, style: .continuous).fill(borderless ? trackFill : .clear))
        .overlay { if !borderless { RoundedRectangle(cornerRadius: 11, style: .continuous).strokeBorder(borderColor, lineWidth: BraunMetrics.hairlineWidth) } }
        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
    }
}

public enum TriadLedState: Equatable, Sendable { case idle, active, done }

public struct MonotonicProgressLatch: Sendable {
    public private(set) var value: Double = 0
    public init() {}
    @discardableResult
    public mutating func update(_ raw: Double) -> Double {
        guard raw.isFinite else { return value }
        value = max(value, min(1, max(0, raw)))
        return value
    }
    public mutating func reset() { value = 0 }
}

public func triadStatesForProgress(_ progress: Double, allReady: Bool = false) -> [TriadLedState] {
    if allReady { return [.done, .done, .done] }
    let p = progress.isFinite ? min(1, max(0, progress)) : 0
    if p < 0.30 { return [.active, .idle, .idle] }
    if p < 0.75 { return [.done, .active, .idle] }
    if p < 0.99 { return [.done, .done, .active] }
    return [.done, .done, .done]
}

public struct BraunSignalTriad: View {
    public let states: [TriadLedState]
    public let label: String
    public let emphasizeLabel: Bool
    public let colorOverride: Color?
    @Environment(\.braunPalette) private var pal

    public init(states: [TriadLedState], label: String, emphasizeLabel: Bool = false, colorOverride: Color? = nil) {
        (self.states, self.label, self.emphasizeLabel, self.colorOverride) = (states, label, emphasizeLabel, colorOverride)
    }

    public var body: some View {
        let active = colorOverride ?? pal.accent
        HStack(spacing: 5) {
            ForEach(0..<3, id: \.self) { i in
                let st = i < states.count ? states[i] : .idle
                Circle()
                    .fill(st == .idle ? pal.ink.opacity(pal.isLight ? 0.14 : 0.16) : active.opacity(st == .done ? 1 : 0.72))
                    .overlay { if st == .idle { Circle().strokeBorder(pal.seamDark.opacity(0.25), lineWidth: 0.5) } }
                    .shadow(color: st == .idle ? .clear : active.opacity(st == .done ? 0.45 : 0.35), radius: st == .done ? 2.5 : 2)
                    .frame(width: 6, height: 6)
            }
            Text(label).font(.system(size: 12.5, weight: emphasizeLabel ? .semibold : .medium)).monospacedDigit().foregroundStyle(emphasizeLabel ? active : pal.inkSecondary).lineLimit(1).padding(.leading, 5)
        }
    }
}
