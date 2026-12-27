import SwiftUI

public enum BraunSymbol: CaseIterable, Sendable {
    case music, npuBolt, cpu, sliders, skipPrevious, skipNext
    case heart, heartFilled, musicList, settings, lock, lockOpen
    case back, plus, trash, waveform, folder, check, edit
    case close, chevronDown, chevronRight, play, pause, stop, more

    public var isFilled: Bool {
        switch self {
        case .npuBolt, .heartFilled, .play, .pause, .stop, .more: true
        default: false
        }
    }
}

public struct BraunSymbolShape: Shape {
    public let symbol: BraunSymbol
    public init(symbol: BraunSymbol) { self.symbol = symbol }

    public func path(in rect: CGRect) -> Path {
        var p = Path()
        let pt: (Double, Double) -> CGPoint = { CGPoint(x: $0, y: $1) }
        func ln(_ x1: Double, _ y1: Double, _ x2: Double, _ y2: Double) { p.addLines([pt(x1, y1), pt(x2, y2)]) }
        func q(_ x: Double, _ y: Double, _ cx: Double, _ cy: Double) { p.addQuadCurve(to: pt(x, y), control: pt(cx, cy)) }
        func oval(_ cx: Double, _ cy: Double, _ w: Double, _ h: Double, _ a: Double) {
            p.addPath(Path(ellipseIn: CGRect(x: -w / 2, y: -h / 2, width: w, height: h)).applying(CGAffineTransform(translationX: cx, y: cy).rotated(by: a)))
        }
        func lockBody() {
            p.addRoundedRect(in: CGRect(x: 5.2, y: 10.6, width: 13.6, height: 9.8), cornerSize: CGSize(width: 2.6, height: 2.6))
            ln(12, 15.8, 12, 17.5)
            p.addEllipse(in: CGRect(x: 10.9, y: 13.7, width: 2.2, height: 2.2))
        }
        switch symbol {
        case .music:
            oval(7.1, 17.6, 5.0, 3.6, -0.35)
            oval(16.9, 15.6, 5.0, 3.6, -0.35)
            p.addLines([pt(9.53, 17.25), pt(9.53, 6.6), pt(19.33, 4.6), pt(19.33, 15.25)])
        case .npuBolt:
            p.move(to: pt(14.3, 1.2))
            q(15.2, 2.2, 15.6, 0.4)
            p.addLine(to: pt(13.5, 9.5))
            p.addLine(to: pt(19.4, 9.5))
            q(19.9, 10.8, 20.8, 9.5)
            p.addLine(to: pt(9.7, 22.8))
            q(8.8, 21.8, 8.4, 23.6)
            p.addLine(to: pt(10.5, 14.5))
            p.addLine(to: pt(4.6, 14.5))
            q(4.1, 13.2, 3.2, 14.5)
            p.closeSubpath()
        case .cpu:
            p.addRoundedRect(in: CGRect(x: 4, y: 4, width: 16, height: 16), cornerSize: CGSize(width: 3.5, height: 3.5))
            for pin in [8.0, 12.0, 16.0] {
                ln(pin, 1.5, pin, 4)
                ln(pin, 20, pin, 22.5)
                ln(1.5, pin, 4, pin)
                ln(20, pin, 22.5, pin)
            }
            p.addRoundedRect(in: CGRect(x: 8.5, y: 8.5, width: 7, height: 7), cornerSize: CGSize(width: 1.4, height: 1.4))
        case .sliders:
            for (y, kx) in [(6.5, 9.8), (12.0, 15.0), (17.5, 8.5)] {
                ln(4, y, kx - 2.2, y)
                p.addEllipse(in: CGRect(x: kx - 2.1, y: y - 2.1, width: 4.2, height: 4.2))
                ln(kx + 2.2, y, 20, y)
            }
        case .skipPrevious:
            ln(5.8, 6, 5.8, 18)
            p.move(to: pt(17.8, 6))
            q(16.8, 5.5, 17.8, 4.9)
            p.addLine(to: pt(8.7, 11.1))
            q(8.7, 12.9, 7.9, 12)
            p.addLine(to: pt(16.8, 18.5))
            q(17.8, 18, 17.8, 19.1)
            p.closeSubpath()
        case .skipNext:
            p.move(to: pt(6.2, 6))
            q(7.2, 5.5, 6.2, 4.9)
            p.addLine(to: pt(15.3, 11.1))
            q(15.3, 12.9, 16.1, 12)
            p.addLine(to: pt(7.2, 18.5))
            q(6.2, 18, 6.2, 19.1)
            p.closeSubpath()
            ln(18.2, 6, 18.2, 18)
        case .heart, .heartFilled:
            p.move(to: pt(12, 19.5))
            p.addCurve(to: pt(3.6, 8.7), control1: pt(6, 15.4), control2: pt(3.6, 12.1))
            p.addCurve(to: pt(8.1, 4.2), control1: pt(3.6, 6), control2: pt(5.7, 4.2))
            p.addCurve(to: pt(12, 6.4), control1: pt(9.8, 4.2), control2: pt(11.2, 5.1))
            p.addCurve(to: pt(15.9, 4.2), control1: pt(12.8, 5.1), control2: pt(14.2, 4.2))
            p.addCurve(to: pt(20.4, 8.7), control1: pt(18.3, 4.2), control2: pt(20.4, 6))
            p.addCurve(to: pt(12, 19.5), control1: pt(20.4, 12.1), control2: pt(18, 15.4))
            p.closeSubpath()
        case .musicList:
            oval(6.6, 16.5, 4.8, 3.4, -0.32)
            p.addLines([pt(8.9, 16.2), pt(8.9, 6.5), pt(12.2, 7.6)])
            for y in [10.6, 14.6, 18.6] { ln(13.8, y, 20.4, y) }
        case .settings:
            p.addEllipse(in: CGRect(x: 8.9, y: 8.9, width: 6.2, height: 6.2))
            var tooth = Path()
            tooth.move(to: pt(-4, -6.93))
            tooth.addQuadCurve(to: pt(-2.2, -8.6), control: pt(-2.5, -7.4))
            tooth.addQuadCurve(to: pt(-0.9, -10), control: pt(-2, -10))
            tooth.addLine(to: pt(0.9, -10))
            tooth.addQuadCurve(to: pt(2.2, -8.6), control: pt(2, -10))
            tooth.addQuadCurve(to: pt(4, -6.93), control: pt(2.5, -7.4))
            for i in 0..<6 { p.addPath(tooth.applying(CGAffineTransform(translationX: 12, y: 12).rotated(by: Double(i) * .pi / 3))) }
        case .lock:
            ln(8.2, 10.6, 8.2, 7.8)
            p.addArc(center: pt(12, 7.8), radius: 3.8, startAngle: .degrees(180), endAngle: .degrees(360), clockwise: false)
            ln(15.8, 7.8, 15.8, 10.6)
            lockBody()
        case .lockOpen:
            ln(8.2, 10.6, 8.2, 6.2)
            p.addArc(center: pt(12, 6.2), radius: 3.8, startAngle: .degrees(180), endAngle: .degrees(333), clockwise: false)
            lockBody()
        case .back: p.addLines([pt(14.6, 5.2), pt(7.8, 12), pt(14.6, 18.8)])
        case .plus:
            ln(12, 5.2, 12, 18.8)
            ln(5.2, 12, 18.8, 12)
        case .trash:
            ln(4.4, 6.8, 19.6, 6.8)
            p.addLines([pt(9.1, 6.8), pt(9.8, 4.4), pt(14.2, 4.4), pt(14.9, 6.8)])
            p.addLines([pt(6.1, 6.8), pt(7.1, 17.8)])
            q(9, 19.5, 7.25, 19.5)
            p.addLine(to: pt(15, 19.5))
            q(16.9, 17.8, 16.75, 19.5)
            p.addLine(to: pt(17.9, 6.8))
            ln(10.2, 10.5, 10.5, 16.1)
            ln(13.8, 10.5, 13.5, 16.1)
        case .waveform:
            for (x, h) in [(4.0, 2.0), (8.0, 6.0), (12.0, 9.0), (16.0, 4.0), (20.0, 6.5)] { ln(x, 12 - h, x, 12 + h) }
        case .folder:
            p.move(to: pt(3.4, 7.4))
            q(5.4, 5.4, 3.4, 5.4)
            p.addLines([pt(9.4, 5.4), pt(11.4, 7.8), pt(18.6, 7.8)])
            q(20.6, 9.8, 20.6, 7.8)
            p.addLine(to: pt(20.6, 17))
            q(18.6, 19, 20.6, 19)
            p.addLine(to: pt(5.4, 19))
            q(3.4, 17, 3.4, 19)
            p.closeSubpath()
        case .check: p.addLines([pt(5.4, 12.6), pt(10, 17.2), pt(18.8, 7.4)])
        case .edit:
            p.move(to: pt(4.3, 19.7))
            p.addLine(to: pt(5.4, 15.3))
            p.addLine(to: pt(15.9, 4.8))
            q(19.2, 8.1, 19.75, 4.25)
            p.addLine(to: pt(8.7, 18.6))
            p.closeSubpath()
            ln(14.1, 6.6, 17.4, 9.9)
        case .close:
            ln(6.5, 6.5, 17.5, 17.5)
            ln(17.5, 6.5, 6.5, 17.5)
        case .chevronDown: p.addLines([pt(6.2, 9.2), pt(12, 15), pt(17.8, 9.2)])
        case .chevronRight: p.addLines([pt(9.2, 6.2), pt(15, 12), pt(9.2, 17.8)])
        case .play:
            p.move(to: pt(7.2, 5.4))
            q(8.6, 4.8, 7.2, 4)
            p.addLine(to: pt(18.4, 11.1))
            q(18.4, 12.9, 19.4, 12)
            p.addLine(to: pt(8.6, 19.2))
            q(7.2, 18.6, 7.2, 20)
            p.closeSubpath()
        case .pause:
            p.addRoundedRect(in: CGRect(x: 6.8, y: 5.2, width: 3.6, height: 13.6), cornerSize: CGSize(width: 1.2, height: 1.2))
            p.addRoundedRect(in: CGRect(x: 13.6, y: 5.2, width: 3.6, height: 13.6), cornerSize: CGSize(width: 1.2, height: 1.2))
        case .stop:
            p.addRoundedRect(in: CGRect(x: 6, y: 6, width: 12, height: 12), cornerSize: CGSize(width: 2.2, height: 2.2))
        case .more:
            for cx in [6.0, 12.0, 18.0] {
                p.addEllipse(in: CGRect(x: cx - 1.45, y: 12.0 - 1.45, width: 2.9, height: 2.9))
            }
        }
        let scale = min(rect.width, rect.height) / 24.0
        return p.applying(CGAffineTransform(translationX: rect.midX - 12 * scale, y: rect.midY - 12 * scale).scaledBy(x: scale, y: scale))
    }
}

public struct BraunIcon: View {
    public let symbol: BraunSymbol
    public let size: CGFloat
    public let color: Color?
    public let strokeWidth: CGFloat

    public init(_ symbol: BraunSymbol, size: CGFloat = 20, color: Color? = nil, strokeWidth: CGFloat = BraunMetrics.iconStrokeWidth) {
        (self.symbol, self.size, self.color, self.strokeWidth) = (symbol, size, color, strokeWidth)
    }

    public var body: some View {
        let baseStroke = symbol == .waveform ? 2.2 : strokeWidth
        Group {
            if symbol.isFilled { BraunSymbolShape(symbol: symbol).fill(color ?? .primary) } else {
                BraunSymbolShape(symbol: symbol).stroke(color ?? .primary, style: StrokeStyle(lineWidth: baseStroke * (size / 24), lineCap: .round, lineJoin: .round))
            }
        }
        .frame(width: size, height: size)
    }
}

public struct BraunTransportPlayButton: View {
    public let symbol: BraunSymbol
    public let label: String
    public let color: Color
    public let action: () -> Void
    public init(symbol: BraunSymbol, label: String, color: Color, action: @escaping () -> Void) {
        (self.symbol, self.label, self.color, self.action) = (symbol, label, color, action)
    }
    public var body: some View {
        Button(action: action) {
            BraunIcon(symbol, size: 32, color: color)
                .frame(width: BraunMetrics.playButtonSize, height: BraunMetrics.playButtonSize)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }
}
