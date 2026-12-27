import BellbirdCore
import SwiftUI

public enum FmStationReadiness: Equatable, Sendable { case ready, cold, loading }

public enum BraunFmRulerMath {
    public static let minFrequencyMhz: Double = 88.0
    public static let maxFrequencyMhz: Double = 108.0

    public static func normalize(_ freq: Double) -> Double {
        let clamped = freq.isFinite ? min(maxFrequencyMhz, max(minFrequencyMhz, freq)) : minFrequencyMhz
        return (clamped - minFrequencyMhz) / (maxFrequencyMhz - minFrequencyMhz)
    }

    public static func snapFrequency(_ raw: Double, step: Double = 0.2) -> Double {
        let s = step > 0 ? step : 0.2
        let clamped = raw.isFinite ? min(maxFrequencyMhz, max(minFrequencyMhz, raw)) : minFrequencyMhz
        return (min(maxFrequencyMhz, max(minFrequencyMhz, (clamped / s).rounded() * s)) * 10).rounded() / 10
    }

    public static func pickAvailableFrequency(near raw: Double, occupied: [Double]) -> Double {
        let base = snapFrequency(raw)
        let taken: (Double) -> Bool = { f in occupied.contains { abs($0 - f) < 0.15 } }
        guard taken(base) else { return base }
        for d in 1...100 {
            let up = snapFrequency(base + Double(d) * 0.2)
            if up <= maxFrequencyMhz && !taken(up) { return up }
            let down = snapFrequency(base - Double(d) * 0.2)
            if down >= minFrequencyMhz && !taken(down) { return down }
        }
        return base
    }
}

public struct BraunFmRulerView: View {
    public let frequencyMhz: Double
    public let stations: [FmStation]
    public let activeStationId: String?
    public let stationReadiness: [String: FmStationReadiness]
    public let occupiedFrequencies: [Double]?
    public let height: CGFloat
    public let onSelectStation: ((FmStation) -> Void)?
    public let onPickFrequency: ((Double) -> Void)?
    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    private static let sideInset: CGFloat = 10
    private static let axisLabels = [88, 92, 96, 100, 104, 108]

    public init(
        frequencyMhz: Double, stations: [FmStation] = [], activeStationId: String? = nil,
        stationReadiness: [String: FmStationReadiness] = [:], occupiedFrequencies: [Double]? = nil,
        height: CGFloat = 46, onSelectStation: ((FmStation) -> Void)? = nil, onPickFrequency: ((Double) -> Void)? = nil
    ) {
        (self.frequencyMhz, self.stations, self.activeStationId, self.stationReadiness) = (frequencyMhz, stations, activeStationId, stationReadiness)
        (self.occupiedFrequencies, self.height, self.onSelectStation, self.onPickFrequency) = (occupiedFrequencies, max(44, height), onSelectStation, onPickFrequency)
    }

    private func handleInput(x: CGFloat, width: CGFloat) {
        let norm = min(1, max(0, Double((x - Self.sideInset) / max(1, width - Self.sideInset * 2))))
        let target = BraunFmRulerMath.minFrequencyMhz + norm * (BraunFmRulerMath.maxFrequencyMhz - BraunFmRulerMath.minFrequencyMhz)
        if let occupied = occupiedFrequencies {
            guard let onPickFrequency else { return }
            let picked = BraunFmRulerMath.pickAvailableFrequency(near: target, occupied: occupied)
            if abs(picked - frequencyMhz) >= 0.05 { onPickFrequency(picked) }
        } else if let onSelectStation, let hit = stations.min(by: { abs($0.frequencyMhz - target) < abs($1.frequencyMhz - target) }), hit.id != activeStationId {
            onSelectStation(hit)
        }
    }

    public var body: some View {
        let interactive = onSelectStation != nil || onPickFrequency != nil
        GeometryReader { proxy in
            let width = max(1, proxy.size.width)
            Canvas { ctx, size in drawRuler(in: &ctx, size: size) }
                .contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance: 0).onChanged { if interactive { handleInput(x: $0.location.x, width: width) } })
        }
        .frame(height: height)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(s.fmRulerLabel)
        .accessibilityValue(String(format: "%.1f MHz", frequencyMhz))
        .accessibilityAdjustableAction { direction in
            let step: Int
            switch direction {
            case .increment: step = 1
            case .decrement: step = -1
            @unknown default: return
            }
            if let occupied = occupiedFrequencies, let onPickFrequency {
                let taken: (Double) -> Bool = { f in occupied.contains { abs($0 - f) < 0.15 } }
                for d in 1...100 {
                    let raw = frequencyMhz + Double(step * d) * 0.2
                    guard raw >= BraunFmRulerMath.minFrequencyMhz - 0.01 && raw <= BraunFmRulerMath.maxFrequencyMhz + 0.01 else { break }
                    let cand = BraunFmRulerMath.snapFrequency(raw)
                    if abs(cand - frequencyMhz) >= 0.05 && !taken(cand) {
                        onPickFrequency(cand)
                        break
                    }
                }
            } else if let onSelectStation, !stations.isEmpty {
                let sorted = stations.sorted { $0.frequencyMhz < $1.frequencyMhz }
                let curIdx = sorted.firstIndex { $0.id == activeStationId } ?? 0
                let nextIdx = min(sorted.count - 1, max(0, curIdx + step))
                if sorted[nextIdx].id != activeStationId { onSelectStation(sorted[nextIdx]) }
            }
        }
    }

    private func drawRuler(in ctx: inout GraphicsContext, size: CGSize) {
        let (left, usable, cy) = (Self.sideInset, size.width - Self.sideInset * 2, CGFloat(15))
        guard usable > 0 else { return }
        let needleX = left + usable * CGFloat(BraunFmRulerMath.normalize(frequencyMhz))
        var base = Path()
        base.addLines([CGPoint(x: left, y: cy), CGPoint(x: left + usable, y: cy)])
        ctx.stroke(base, with: .color(pal.ink.opacity(pal.isLight ? 0.24 : 0.16)), lineWidth: BraunMetrics.hairlineWidth)
        for i in 0...40 {
            let x = left + usable * CGFloat(Double(i) / 40.0)
            let (major, mid) = (i % 8 == 0, i % 8 != 0 && i % 4 == 0)
            let hh: CGFloat = major ? 7.0 : (mid ? 4.5 : 2.6)
            var tick = Path()
            tick.addLines([CGPoint(x: x, y: cy - hh), CGPoint(x: x, y: cy + hh)])
            ctx.stroke(tick, with: .color(pal.ink.opacity(major ? 0.44 : (mid ? 0.26 : 0.16))), style: StrokeStyle(lineWidth: major ? 1.0 : 0.8, lineCap: .round))
        }
        if let occupied = occupiedFrequencies {
            for f in occupied {
                let x = left + usable * CGFloat(BraunFmRulerMath.normalize(f))
                ctx.fill(Path(ellipseIn: CGRect(x: x - 2.8, y: cy - 2.8, width: 5.6, height: 5.6)), with: .color(pal.ink.opacity(0.34)))
            }
        } else {
            for st in stations {
                let x = left + usable * CGFloat(BraunFmRulerMath.normalize(st.frequencyMhz))
                let active = st.id == activeStationId
                let color = active ? pal.accent : pal.ink.opacity(st.isBuiltIn ? 0.56 : 0.84)
                let r: CGFloat = active ? 3.2 : 2.5
                let dot = Path(ellipseIn: CGRect(x: x - r, y: cy - r, width: r * 2, height: r * 2))
                if !st.isBuiltIn { ctx.stroke(Path(ellipseIn: CGRect(x: x - 5, y: cy - 5, width: 10, height: 10)), with: .color(active ? pal.accent : pal.ink.opacity(0.72)), lineWidth: 1.1) }
                switch stationReadiness[st.id] {
                case .none, .ready: ctx.fill(dot, with: .color(color))
                case .cold:
                    ctx.fill(dot, with: .color(pal.sheetBackground))
                    ctx.stroke(dot, with: .color(color), lineWidth: 1.2)
                case .loading:
                    ctx.fill(dot, with: .color(pal.sheetBackground))
                    var half = Path()
                    half.addArc(center: CGPoint(x: x, y: cy), radius: r, startAngle: .degrees(90), endAngle: .degrees(270), clockwise: false)
                    half.closeSubpath()
                    ctx.fill(half, with: .color(color))
                    ctx.stroke(dot, with: .color(color), lineWidth: 1.2)
                }
            }
        }
        var needle = Path()
        needle.addLines([CGPoint(x: needleX, y: 3), CGPoint(x: needleX, y: 26)])
        ctx.stroke(needle, with: .color(pal.accent.opacity(0.24)), style: StrokeStyle(lineWidth: 4.0, lineCap: .round))
        ctx.stroke(needle, with: .color(pal.accent), style: StrokeStyle(lineWidth: 1.7, lineCap: .round))
        for val in Self.axisLabels {
            let x = left + usable * CGFloat(BraunFmRulerMath.normalize(Double(val)))
            let text: Text = Text("\(val)").font(.system(size: 10)).monospacedDigit().foregroundStyle(pal.iconMuted)
            ctx.draw(text, at: CGPoint(x: x, y: 37), anchor: .center)
        }
    }
}
