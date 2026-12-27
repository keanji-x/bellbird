import BellbirdCore
import SwiftUI

/// Recessed optical FM tuning dial (88.0–108.0 MHz) with drag-to-tune and VoiceOver adjustment.
public struct BraunDialView: View {
    public let stations: [FmStation]
    public let currentStation: FmStation
    public let palette: MorandiPalette
    public let onSelectStation: (FmStation) -> Void
    @State private var dragFreq: Double?
    private static let minFreq = 88.0, maxFreq = 108.0
    public init(stations: [FmStation], currentStation: FmStation, palette: MorandiPalette, onSelectStation: @escaping (FmStation) -> Void) {
        (self.stations, self.currentStation, self.palette, self.onSelectStation) = (stations, currentStation, palette, onSelectStation)
    }
    private var displayedFreq: Double { dragFreq ?? currentStation.frequencyMhz }

    public var body: some View {
        GeometryReader { proxy in
            let pad: CGFloat = 18
            let span = max(1, max(1, proxy.size.width) - pad * 2)
            ZStack {
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(LinearGradient(colors: [palette.dialBedTop, palette.dialBedMid, palette.dialBedBot], startPoint: .top, endPoint: .bottom))
                    .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(palette.seamDark, lineWidth: BraunMetrics.hairlineWidth))
                Canvas { ctx, size in drawScale(in: &ctx, size: size, pad: pad, span: span) }
                Rectangle()
                    .fill(palette.dialNeedle)
                    .frame(width: 2, height: proxy.size.height - 14)
                    .position(x: xFor(displayedFreq, pad: pad, span: span), y: proxy.size.height / 2)
                    .animation(.interactiveSpring(response: 0.25, dampingFraction: 0.86), value: displayedFreq)
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        let norm = min(1, max(0, Double((value.location.x - pad) / span)))
                        dragFreq = Self.minFreq + norm * (Self.maxFreq - Self.minFreq)
                    }
                    .onEnded { _ in
                        if let freq = dragFreq, let nearest = nearestStation(to: freq) {
                            onSelectStation(nearest)
                        }
                        dragFreq = nil
                    }
            )
        }
        .frame(height: BraunMetrics.dialHeight)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("FM 调频刻度")
        .accessibilityValue("\(currentStation.name) \(currentStation.formattedFrequency) MHz")
        .accessibilityAdjustableAction { direction in
            guard let idx = stations.firstIndex(where: { $0.id == currentStation.id }) else { return }
            switch direction {
            case .increment: onSelectStation(stations[(idx + 1) % stations.count])
            case .decrement: onSelectStation(stations[(idx - 1 + stations.count) % stations.count])
            @unknown default: break
            }
        }
    }

    private func xFor(_ freq: Double, pad: CGFloat, span: CGFloat) -> CGFloat {
        let norm = min(1, max(0, (freq - Self.minFreq) / (Self.maxFreq - Self.minFreq)))
        return pad + CGFloat(norm) * span
    }

    private func nearestStation(to freq: Double) -> FmStation? {
        stations.min { abs($0.frequencyMhz - freq) < abs($1.frequencyMhz - freq) }
    }

    private func drawScale(in ctx: inout GraphicsContext, size: CGSize, pad: CGFloat, span: CGFloat) {
        let baseY = size.height * 0.54
        for step in 0...40 {
            let freq = Self.minFreq + Double(step) * 0.5
            let x = xFor(freq, pad: pad, span: span)
            let isMajor = step % 4 == 0
            let h: CGFloat = isMajor ? 14 : (step % 2 == 0 ? 9 : 5)
            let rect = CGRect(x: x - 0.5, y: baseY - h, width: isMajor ? 1.2 : 0.8, height: h)
            ctx.fill(Path(rect), with: .color(palette.dialInk.opacity(isMajor ? 0.82 : 0.36)))
            if isMajor {
                let label = Text("\(Int(freq))")
                    .font(.system(size: 10, weight: .regular, design: .monospaced))
                    .foregroundStyle(palette.dialInk.opacity(0.68))
                ctx.draw(label, at: CGPoint(x: x, y: size.height - 14))
            }
        }
        for st in stations {
            let x = xFor(st.frequencyMhz, pad: pad, span: span)
            let active = st.id == currentStation.id
            let d: CGFloat = active ? 6 : 4
            let dot = CGRect(x: x - d / 2, y: 12 - d / 2, width: d, height: d)
            ctx.fill(Path(ellipseIn: dot), with: .color(active ? palette.dialNeedle : palette.dialInk.opacity(0.55)))
        }
    }
}
