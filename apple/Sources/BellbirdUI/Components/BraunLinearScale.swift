import SwiftUI

public struct BraunLinearScale: View {
    public let value: Double
    public let divisions: Int
    public let labels: [String]?
    public let activeLabelIndex: Int?
    public let height: CGFloat
    public let onChanged, onChangeEnd: ((Double) -> Void)?
    public let semanticLabel: String?
    public let accessibilityValueText: String?
    public let onIncrement: (() -> Void)?
    public let onDecrement: (() -> Void)?

    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    @State private var lastDragValue: Double?
    private static let sideInset: CGFloat = 4

    public init(
        value: Double, divisions: Int = 40, labels: [String]? = nil, activeLabelIndex: Int? = nil,
        height: CGFloat = 40, onChanged: ((Double) -> Void)? = nil, onChangeEnd: ((Double) -> Void)? = nil,
        semanticLabel: String? = nil, accessibilityValueText: String? = nil,
        onIncrement: (() -> Void)? = nil, onDecrement: (() -> Void)? = nil
    ) {
        self.value = value
        self.divisions = max(2, divisions)
        self.labels = labels
        self.activeLabelIndex = activeLabelIndex
        self.height = height
        self.onChanged = onChanged
        self.onChangeEnd = onChangeEnd
        self.semanticLabel = semanticLabel
        self.accessibilityValueText = accessibilityValueText
        self.onIncrement = onIncrement
        self.onDecrement = onDecrement
    }

    private var normalized: Double { value.isFinite ? min(1, max(0, value)) : 0 }

    private func posToVal(_ x: CGFloat, width: CGFloat) -> Double {
        let span = width - Self.sideInset * 2
        return span > 0 ? min(1, max(0, Double((x - Self.sideInset) / span))) : 0
    }

    public var body: some View {
        let interactive = onChanged != nil || onChangeEnd != nil
        VStack(spacing: 6) {
            GeometryReader { proxy in
                let width = max(0, proxy.size.width)
                Canvas { ctx, size in drawScale(in: &ctx, size: size) }
                    .contentShape(Rectangle())
                    .gesture(DragGesture(minimumDistance: 0)
                        .onChanged { g in
                            guard interactive else { return }
                            let next = posToVal(g.location.x, width: width)
                            lastDragValue = next
                            onChanged?(next)
                        }
                        .onEnded { g in
                            guard interactive else { return }
                            let finalVal = lastDragValue ?? posToVal(g.location.x, width: width)
                            lastDragValue = nil
                            onChangeEnd?(finalVal)
                        })
            }
            .frame(height: height)
            if let labels, labels.count == 3 {
                HStack(spacing: 0) {
                    ForEach(0..<3, id: \.self) { i in
                        let active = activeLabelIndex == i
                        Text(labels[i]).font(.system(size: 10.5, weight: active ? .semibold : .regular)).tracking(0.2)
                            .foregroundStyle(active ? pal.ink.opacity(0.92) : pal.iconMuted).lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: i == 0 ? .leading : (i == 1 ? .center : .trailing))
                    }
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(semanticLabel ?? s.scaleLabel)
        .accessibilityValue(accessibilityValueText ?? "\(Int((normalized * 100).rounded()))%")
        .modifier(OptionalAdjustableAction(onIncrement: onIncrement, onDecrement: onDecrement))
    }

    private func drawScale(in ctx: inout GraphicsContext, size: CGSize) {
        let (top, bottom, left) = (CGFloat(6), size.height - 2, Self.sideInset)
        let (railH, span) = (bottom - top, size.width - left * 2)
        guard span > 0, railH > 0 else { return }
        let needleX = left + span * CGFloat(normalized)
        var rails = Path()
        rails.addLines([CGPoint(x: left, y: top), CGPoint(x: left + span, y: top)])
        rails.move(to: CGPoint(x: left, y: bottom))
        rails.addLine(to: CGPoint(x: left + span, y: bottom))
        ctx.stroke(rails, with: .color(pal.ink.opacity(pal.isLight ? 0.28 : 0.24)), lineWidth: BraunMetrics.hairlineWidth)
        if normalized > 0 {
            var passed = Path()
            passed.addLines([CGPoint(x: left, y: bottom), CGPoint(x: needleX, y: bottom)])
            ctx.stroke(passed, with: .color(pal.accent.opacity(pal.isLight ? 0.72 : 0.65)), lineWidth: 1.1)
        }
        let yCenter = (top + bottom) * 0.5
        let midStep = divisions % 8 == 0 ? divisions / 8 : (divisions % 5 == 0 ? 5 : max(1, divisions / 4))
        for i in 0...divisions {
            let t = Double(i) / Double(divisions)
            let x = left + span * CGFloat(t)
            let major = i == 0 || i == divisions || i * 2 == divisions
            let mid = !major && i % midStep == 0
            let h = major ? railH : railH * (mid ? 0.56 : 0.34)
            let alpha = (t <= normalized + 0.0001) ? (major ? 0.86 : (mid ? 0.62 : 0.44)) : (major ? 0.52 : (mid ? 0.30 : 0.19))
            var tick = Path()
            tick.addLines([CGPoint(x: x, y: major ? top : yCenter - h * 0.5), CGPoint(x: x, y: major ? bottom : yCenter + h * 0.5)])
            ctx.stroke(tick, with: .color(pal.ink.opacity(alpha)), style: StrokeStyle(lineWidth: major ? 1.1 : 0.8, lineCap: .round))
        }
        let (nTop, nBot, r) = (top - 3, bottom + 2, CGFloat(3.2))
        var needle = Path()
        needle.addLines([CGPoint(x: needleX, y: nTop), CGPoint(x: needleX, y: nBot)])
        ctx.stroke(needle, with: .color(pal.accent.opacity(0.22)), style: StrokeStyle(lineWidth: 4.2, lineCap: .round))
        ctx.stroke(needle, with: .color(pal.accent), style: StrokeStyle(lineWidth: 1.8, lineCap: .round))
        var diamond = Path()
        diamond.addLines([CGPoint(x: needleX, y: nTop - r), CGPoint(x: needleX + r, y: nTop), CGPoint(x: needleX, y: nTop + r), CGPoint(x: needleX - r, y: nTop)])
        diamond.closeSubpath()
        ctx.fill(diamond, with: .color(pal.accent))
    }
}

private struct OptionalAdjustableAction: ViewModifier {
    let onIncrement: (() -> Void)?
    let onDecrement: (() -> Void)?

    @ViewBuilder
    func body(content: Content) -> some View {
        if onIncrement != nil || onDecrement != nil {
            content.accessibilityAdjustableAction { direction in
                switch direction {
                case .increment: onIncrement?()
                case .decrement: onDecrement?()
                @unknown default: break
                }
            }
        } else {
            content
        }
    }
}
