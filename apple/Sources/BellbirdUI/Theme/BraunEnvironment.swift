import SwiftUI

public extension EnvironmentValues {
    @Entry var braunPalette: MorandiPalette = .slateMist
}

private struct BraunPressableStyleBody<Content: View>: View {
    let label: Content
    let isPressed: Bool
    let isPrimary: Bool
    @Environment(\.braunPalette) private var pal
    @Environment(\.isEnabled) private var enabled

    var body: some View {
        let glassIdle = pal.isLight ? pal.ink.opacity(0.08) : Color.white.opacity(0.11)
        let glassPressed = pal.isLight ? pal.ink.opacity(0.13) : Color.white.opacity(0.17)
        let fill = isPrimary ? (enabled ? pal.ctaFill : pal.ctaFill.opacity(0.62)) : (isPressed && enabled ? glassPressed : glassIdle)
        let fg = isPrimary ? (enabled ? pal.ctaInk : pal.ctaInk.opacity(0.92)) : (enabled ? pal.ink : pal.iconMuted.opacity(0.55))
        label
            .font(.system(size: isPrimary ? 15.5 : 15, weight: isPrimary ? .semibold : .medium))
            .foregroundStyle(fg)
            .frame(maxWidth: .infinity, minHeight: 48)
            .padding(.horizontal, 16)
            .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(fill))
            .scaleEffect(isPressed && enabled ? 0.985 : 1.0)
            .animation(.spring(duration: 0.2, bounce: 0.12), value: isPressed)
            .contentShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
    }
}

public struct BraunPrimaryButtonStyle: ButtonStyle {
    public init() {}
    public func makeBody(configuration: Configuration) -> some View {
        BraunPressableStyleBody(label: configuration.label, isPressed: configuration.isPressed, isPrimary: true)
    }
}

public struct BraunGlassButtonStyle: ButtonStyle {
    public init() {}
    public func makeBody(configuration: Configuration) -> some View {
        BraunPressableStyleBody(label: configuration.label, isPressed: configuration.isPressed, isPrimary: false)
    }
}

public struct BraunEtchedTextFieldStyle: TextFieldStyle {
    public var isFocused: Bool
    public init(isFocused: Bool = false) { self.isFocused = isFocused }
    public func _body(configuration: TextField<Self._Label>) -> some View {
        BodyView(configuration: configuration, isFocused: isFocused)
    }
    private struct BodyView<Content: View>: View {
        let configuration: Content
        let isFocused: Bool
        @Environment(\.braunPalette) private var pal
        var body: some View {
            configuration
                .textFieldStyle(.plain)
                .font(.system(size: 15.5))
                .foregroundStyle(pal.ink)
                .tint(pal.accent)
                .padding(.vertical, 10)
                .overlay(alignment: .bottom) {
                    Rectangle()
                        .fill(isFocused ? pal.accent : pal.hairline)
                        .frame(height: isFocused ? 1.5 : BraunMetrics.hairlineWidth)
                        .animation(.easeOut(duration: 0.16), value: isFocused)
                }
        }
    }
}

public struct BraunGlassSurface: ViewModifier {
    public let cornerRadius: CGFloat
    @Environment(\.braunPalette) private var pal
    public init(cornerRadius: CGFloat = 12) { self.cornerRadius = cornerRadius }
    public func body(content: Content) -> some View {
        content.background(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous).fill(pal.isLight ? Color.white.opacity(0.50) : Color.white.opacity(0.052)))
    }
}

public extension View {
    func braunGlassSurface(cornerRadius: CGFloat = 12) -> some View { modifier(BraunGlassSurface(cornerRadius: cornerRadius)) }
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
                Button { onTrailingAction?() } label: {
                    Text(trailingTitle).font(.system(size: 12.5, weight: .medium)).foregroundStyle(pal.iconMuted).lineLimit(1)
                }
                .buttonStyle(.plain)
                .disabled(onTrailingAction == nil)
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
        let trackFill = pal.isLight ? pal.ink.opacity(0.06) : Color.white.opacity(0.055)
        let activeFill = borderless ? (pal.isLight ? Color.white.opacity(enabled ? 0.86 : 0.45) : Color.white.opacity(enabled ? 0.13 : 0.06)) : pal.ink.opacity(enabled ? 0.13 : 0.06)
        let borderColor = enabled ? pal.hairline : pal.hairline.opacity(0.45)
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
                                RoundedRectangle(cornerRadius: borderless ? 8 : 0, style: .continuous).fill(activeFill).matchedGeometryEffect(id: "detentThumb", in: thumbSpace)
                            }
                        }
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selected ? .isSelected : [])
            }
        }
        .padding(borderless ? 2.5 : 0)
        .frame(height: height)
        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(borderless ? trackFill : .clear))
        .overlay { if !borderless { RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(borderColor, lineWidth: BraunMetrics.hairlineWidth) } }
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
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
