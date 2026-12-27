import SwiftUI

/// Pure 48×9 Braun SK 4 / T3 perforated speaker dot-matrix wave with crisp vertical
/// playhead line and drag scrubbing. Reads `@Environment(\.braunPalette)`.
public struct DotMatrixWaveView: View {
    public let seedKey: String
    public let elapsedMs, durationMs: Int
    public let canSeek: Bool
    public let seekSessionKey: AnyHashable?
    public let onSeekMs: (Int) -> Void

    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s

    public init(
        seedKey: String,
        elapsedMs: Int,
        durationMs: Int,
        canSeek: Bool,
        seekSessionKey: AnyHashable? = nil,
        onSeekMs: @escaping (Int) -> Void
    ) {
        (self.seedKey, self.elapsedMs, self.durationMs) = (seedKey, elapsedMs, durationMs)
        (self.canSeek, self.seekSessionKey, self.onSeekMs) = (canSeek, seekSessionKey, onSeekMs)
    }

    public var body: some View {
        DotMatrixTrackSurface(
            seedKey: seedKey, elapsedMs: elapsedMs, durationMs: durationMs,
            canSeek: canSeek, onSeekMs: onSeekMs
        )
        .id(seekSessionKey)
        .frame(height: 116)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(s.waveformMatrixLabel)
        .accessibilityValue(Self.formatTime(elapsedMs))
    }

    public static func formatTime(_ ms: Int) -> String {
        let secs = max(0, ms / 1_000)
        return String(format: "%02d:%02d", secs / 60, secs % 60)
    }
}

private struct DotMatrixTrackSurface: View {
    let seedKey: String
    let elapsedMs, durationMs: Int
    let canSeek: Bool
    let onSeekMs: (Int) -> Void

    @Environment(\.braunPalette) private var pal
    @State private var scrubRatio: Double?
    private static let cols = 48
    private static let rows = 9

    private var activeRatio: Double {
        if let scrubRatio { return scrubRatio }
        return durationMs > 0 ? min(1, max(0, Double(elapsedMs) / Double(durationMs))) : 0
    }

    var body: some View {
        GeometryReader { proxy in
            let width = max(1, proxy.size.width)
            Canvas { ctx, size in drawMatrix(in: &ctx, size: size) }
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in
                            guard canSeek, durationMs > 0 else { return }
                            scrubRatio = min(1, max(0, Double(value.location.x / width)))
                        }
                        .onEnded { value in
                            guard canSeek, durationMs > 0 else {
                                scrubRatio = nil
                                return
                            }
                            let norm = min(1, max(0, Double(value.location.x / width)))
                            scrubRatio = nil
                            onSeekMs(Int((norm * Double(durationMs)).rounded()))
                        }
                )
        }
    }

    private func drawMatrix(in ctx: inout GraphicsContext, size: CGSize) {
        let cellW = size.width / CGFloat(Self.cols)
        let cellH = size.height / CGFloat(Self.rows)
        let r = min(cellW, cellH) * 0.27
        let midRow = CGFloat(Self.rows - 1) / 2
        let headX = size.width * CGFloat(activeRatio)
        var hash = seedKey.utf8.reduce(UInt64(0xcbf2_9ce4_8422_2325)) { ($0 ^ UInt64($1)) &* 0x0000_0100_0000_01b3 }
        for col in 0..<Self.cols {
            hash = hash &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let wave = 0.26 + 0.74 * (0.38 + 0.62 * sin(Double(col) * 0.27)) * (Double((hash >> 32) & 0xFFFF) / 65_535.0)
            let span = max(1, Int((wave * midRow).rounded()))
            let cx = (CGFloat(col) + 0.5) * cellW
            let played = cx <= headX + 0.01 && activeRatio > 0
            for row in 0..<Self.rows {
                let lit = abs(CGFloat(row) - midRow) <= CGFloat(span)
                let color: Color = lit
                    ? (played ? pal.accent : pal.ink.opacity(pal.isLight ? 0.34 : 0.30))
                    : pal.ink.opacity(pal.isLight ? 0.09 : 0.075)
                let cy = (CGFloat(row) + 0.5) * cellH
                ctx.fill(Path(ellipseIn: CGRect(x: cx - r, y: cy - r, width: r * 2, height: r * 2)), with: .color(color))
            }
        }
        if activeRatio > 0.002 && activeRatio < 0.998 {
            var line = Path()
            line.addLines([CGPoint(x: headX, y: 4), CGPoint(x: headX, y: size.height - 4)])
            ctx.stroke(line, with: .color(pal.accent.opacity(0.24)), style: StrokeStyle(lineWidth: 3.6, lineCap: .round))
            ctx.stroke(line, with: .color(pal.accent), style: StrokeStyle(lineWidth: 1.4, lineCap: .round))
        }
    }
}
