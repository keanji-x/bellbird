import SwiftUI

public struct BraunCrystalProgressBar: View {
    public let progress: Double
    public let currentLabel, endLabel: String
    public let divisions: Int
    public let seekSessionKey: AnyHashable?
    public let onSeekStart, onSeekChanged, onSeekEnd: ((Double) -> Void)?

    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s

    public init(
        progress: Double, currentLabel: String, endLabel: String, divisions: Int = 32,
        seekSessionKey: AnyHashable? = nil, onSeekStart: ((Double) -> Void)? = nil,
        onSeekChanged: ((Double) -> Void)? = nil, onSeekEnd: ((Double) -> Void)? = nil
    ) {
        (self.progress, self.currentLabel, self.endLabel, self.divisions) = (progress, currentLabel, endLabel, max(2, divisions))
        (self.seekSessionKey, self.onSeekStart, self.onSeekChanged, self.onSeekEnd) = (seekSessionKey, onSeekStart, onSeekChanged, onSeekEnd)
    }

    public nonisolated static func clampedProgress(_ raw: Double) -> Double { raw.isFinite ? min(1, max(0, raw)) : 0 }

    public var body: some View {
        let clamped = Self.clampedProgress(progress)
        let seekEnabled = onSeekStart != nil || onSeekChanged != nil || onSeekEnd != nil
        VStack(spacing: 2) {
            HStack(spacing: 8) {
                Text(currentLabel).lineLimit(1)
                Spacer(minLength: 8)
                Text(endLabel).lineLimit(1)
            }
            .font(.system(size: 11.5, weight: .medium)).monospacedDigit().tracking(0.4).foregroundStyle(pal.inkSecondary)

            CrystalTrackSurface(
                progress: clamped, divisions: divisions, seekEnabled: seekEnabled,
                onSeekStart: onSeekStart, onSeekChanged: onSeekChanged, onSeekEnd: onSeekEnd
            )
            .id(seekSessionKey)
            .frame(height: 44)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(s.playProgressLabel)
        .accessibilityValue("\(currentLabel) / \(endLabel)")
        .accessibilityAdjustableAction { direction in
            guard let onSeekEnd else { return }
            let delta: Double
            switch direction {
            case .increment: delta = 0.05
            case .decrement: delta = -0.05
            @unknown default: return
            }
            onSeekEnd(Self.clampedProgress(clamped + delta))
        }
    }
}

private struct CrystalTrackSurface: View {
    let progress: Double
    let divisions: Int
    let seekEnabled: Bool
    let onSeekStart, onSeekChanged, onSeekEnd: ((Double) -> Void)?

    @Environment(\.braunPalette) private var pal
    @State private var isDragging = false
    @State private var lastDragProgress: Double?
    private static let trackInset: CGFloat = 10

    private func dxToProgress(_ x: CGFloat, width: CGFloat) -> Double {
        let span = width - Self.trackInset * 2
        return span > 0 ? BraunCrystalProgressBar.clampedProgress(Double((x - Self.trackInset) / span)) : 0
    }

    var body: some View {
        GeometryReader { proxy in
            let width = max(0, proxy.size.width)
            let activeProgress = lastDragProgress ?? progress
            Canvas { ctx, size in drawCrystal(in: &ctx, size: size, progress: activeProgress) }
                .frame(height: 28)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        guard seekEnabled else { return }
                        let next = dxToProgress(value.location.x, width: width)
                        if !isDragging {
                            isDragging = true
                            onSeekStart?(next)
                        }
                        lastDragProgress = next
                        onSeekChanged?(next)
                    }
                    .onEnded { value in
                        guard seekEnabled, isDragging else { return }
                        let finalVal = lastDragProgress ?? dxToProgress(value.location.x, width: width)
                        (isDragging, lastDragProgress) = (false, nil)
                        onSeekEnd?(finalVal)
                    })
        }
    }

    private func strokeLine(_ ctx: inout GraphicsContext, _ a: CGPoint, _ b: CGPoint, _ color: Color, _ width: CGFloat) {
        var p = Path()
        p.addLines([a, b])
        ctx.stroke(p, with: .color(color), style: StrokeStyle(lineWidth: width, lineCap: .round))
    }

    private func drawCrystal(in ctx: inout GraphicsContext, size: CGSize, progress: Double) {
        guard size.width > 0, size.height > 0 else { return }
        let rect = CGRect(origin: .zero, size: size)
        let rrect = Path(roundedRect: rect, cornerRadius: 9, style: .continuous)
        ctx.drawLayer { layer in
            layer.clip(to: rrect)
            let bed = Gradient(stops: [.init(color: pal.dialBedTop, location: 0), .init(color: pal.dialBedMid, location: 0.52), .init(color: pal.dialBedBot, location: 1)])
            layer.fill(Path(rect), with: .linearGradient(bed, startPoint: .zero, endPoint: CGPoint(x: 0, y: size.height)))
            let span = size.width - Self.trackInset * 2
            if span > 0 {
                let needleX = Self.trackInset + span * CGFloat(progress)
                let midY = size.height * 0.54
                if progress > 0 { layer.fill(Path(CGRect(x: 0, y: 0, width: needleX, height: size.height)), with: .color(pal.dialNeedle.opacity(pal.isLight ? 0.11 : 0.10))) }
                strokeLine(&layer, CGPoint(x: Self.trackInset, y: midY), CGPoint(x: size.width - Self.trackInset, y: midY), pal.dialInk.opacity(pal.isLight ? 0.22 : 0.18), 0.7)
                for i in 0...divisions {
                    let t = Double(i) / Double(divisions)
                    let x = Self.trackInset + span * CGFloat(t)
                    let (major, mid) = (i % 8 == 0, i % 8 != 0 && i % 4 == 0)
                    let halfH: CGFloat = major ? 7.2 : (mid ? 4.8 : 2.9)
                    let alpha = (t <= progress + 0.0001) ? (major ? 0.78 : (mid ? 0.54 : 0.34)) : (major ? 0.42 : (mid ? 0.26 : 0.15))
                    strokeLine(&layer, CGPoint(x: x, y: midY - halfH), CGPoint(x: x, y: midY + halfH), pal.dialInk.opacity(alpha), major ? 1.0 : 0.7)
                }
                for (dx, col, w) in [(1.8, pal.shadowColor.opacity(pal.isLight ? 0.26 : 0.45), 2.2), (-1.1, pal.dispCool.opacity(pal.isLight ? 0.42 : 0.52), 0.7), (1.1, pal.dispWarm.opacity(pal.isLight ? 0.38 : 0.46), 0.7), (0.0, pal.dialNeedle.opacity(0.24), 4.0), (0.0, pal.dialNeedle, 1.6)] as [(CGFloat, Color, CGFloat)] {
                    strokeLine(&layer, CGPoint(x: needleX + dx, y: 0), CGPoint(x: needleX + dx, y: size.height), col, w)
                }
                layer.fill(Path(ellipseIn: CGRect(x: needleX - 2.1, y: midY - 2.1, width: 4.2, height: 4.2)), with: .color(pal.dialNeedle))
            }
            var arc = Path()
            arc.move(to: CGPoint(x: 0, y: size.height * 0.28))
            arc.addQuadCurve(to: CGPoint(x: size.width, y: size.height * 0.28), control: CGPoint(x: size.width * 0.5, y: size.height * 0.28 + 1.2))
            layer.stroke(arc, with: .color(pal.seamLight.opacity(pal.isLight ? 0.55 : 0.32)), lineWidth: 0.9)
            strokeLine(&layer, CGPoint(x: 0, y: 0.5), CGPoint(x: size.width, y: 0.5), pal.seamDark.opacity(pal.isLight ? 0.45 : 0.85), 1.0)
            strokeLine(&layer, CGPoint(x: 0, y: size.height - 0.5), CGPoint(x: size.width, y: size.height - 0.5), pal.seamLight.opacity(pal.isLight ? 0.72 : 0.42), 0.8)
        }
        ctx.stroke(Path(roundedRect: rect.insetBy(dx: 0.4, dy: 0.4), cornerRadius: 8.6, style: .continuous), with: .color(pal.hairline), lineWidth: BraunMetrics.hairlineWidth)
    }
}
