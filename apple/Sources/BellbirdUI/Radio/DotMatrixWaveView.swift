import SwiftUI

/// Static Braun SK 4 / T3 perforated dot-matrix waveform with drag scrubbing,
/// monospaced `MM:SS ∞` cumulative readout, and the favorite heart toggle.
public struct DotMatrixWaveView: View {
    public let seedKey: String
    public let elapsedMs, durationMs, cumulativeListeningMs: Int
    public let isFavorite, canSeek: Bool
    public let palette: MorandiPalette
    public let onSeekMs: (Int) -> Void
    public let onToggleFavorite: () -> Void
    @State private var scrubRatio: Double?
    private static let cols = 48, rows = 9

    public init(seedKey: String, elapsedMs: Int, durationMs: Int, cumulativeListeningMs: Int, isFavorite: Bool, canSeek: Bool, palette: MorandiPalette, onSeekMs: @escaping (Int) -> Void, onToggleFavorite: @escaping () -> Void) {
        (self.seedKey, self.elapsedMs, self.durationMs, self.cumulativeListeningMs) = (seedKey, elapsedMs, durationMs, cumulativeListeningMs)
        (self.isFavorite, self.canSeek, self.palette, self.onSeekMs, self.onToggleFavorite) = (isFavorite, canSeek, palette, onSeekMs, onToggleFavorite)
    }

    private var activeRatio: Double {
        if let scrubRatio { return scrubRatio }
        return durationMs > 0 ? min(1, max(0, Double(elapsedMs) / Double(durationMs))) : 0
    }

    public var body: some View {
        VStack(spacing: 10) {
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
            .frame(height: 112)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("波形进度")
            .accessibilityValue(Self.formatTime(elapsedMs))

            HStack {
                Text("\(Self.formatTime(cumulativeListeningMs)) ∞")
                    .font(.system(size: 13, weight: .medium, design: .monospaced))
                    .foregroundStyle(palette.inkSecondary)
                Spacer()
                Button(action: onToggleFavorite) {
                    Image(systemName: isFavorite ? "heart.fill" : "heart")
                        .font(.system(size: 18))
                        .foregroundStyle(isFavorite ? palette.accent : palette.iconMuted)
                        .frame(width: 40, height: 32)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(isFavorite ? "取消收藏" : "收藏当前曲目")
            }
        }
    }

    private func drawMatrix(in ctx: inout GraphicsContext, size: CGSize) {
        let cellW = size.width / CGFloat(Self.cols), cellH = size.height / CGFloat(Self.rows)
        let r = min(cellW, cellH) * 0.28, midRow = CGFloat(Self.rows - 1) / 2
        let playedCol = Int((activeRatio * Double(Self.cols)).rounded())
        var hash = seedKey.utf8.reduce(UInt64(0xcbf2_9ce4_8422_2325)) { ($0 ^ UInt64($1)) &* 0x0000_0100_0000_01b3 }
        for col in 0..<Self.cols {
            hash = hash &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let wave = 0.28 + 0.72 * (0.4 + 0.6 * sin(Double(col) * 0.27)) * (Double((hash >> 32) & 0xFFFF) / 65_535.0)
            let span = max(1, Int((wave * midRow).rounded()))
            let played = col < playedCol
            for row in 0..<Self.rows {
                let lit = abs(CGFloat(row) - midRow) <= CGFloat(span)
                let color: Color = lit ? (played ? palette.accent : palette.ink.opacity(0.32)) : palette.ink.opacity(0.08)
                let c = CGPoint(x: (CGFloat(col) + 0.5) * cellW, y: (CGFloat(row) + 0.5) * cellH)
                ctx.fill(Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: r * 2, height: r * 2)), with: .color(color))
            }
        }
    }

    public static func formatTime(_ ms: Int) -> String {
        let secs = max(0, ms / 1_000)
        return String(format: "%02d:%02d", secs / 60, secs % 60)
    }
}
