import SwiftUI

public enum TuneChoreographyTimeline {
    public static let cycleDurationSeconds: Double = 18.0
    public static let breathePeriodSeconds: Double = 3.6
    public static let grilleRows = 9
    public static let grilleCols = 25
    public static let carrierSamples = 96
    public static let carrierStrokeWidth: CGFloat = 1.2
    public static let officialFrequencies: [Double] = [88.4, 91.8, 95.2, 98.6, 102.0, 104.8, 107.4]

    public static func smoothstep(_ edge0: Double, _ edge1: Double, _ x: Double) -> Double {
        guard abs(edge1 - edge0) > 1e-9 else { return x >= edge1 ? 1 : 0 }
        let u = min(1, max(0, (x - edge0) / (edge1 - edge0)))
        return u * u * (3.0 - 2.0 * u)
    }

    public static func dampedLock(_ u: Double) -> Double {
        let cu = min(1, max(0, u))
        return cu >= 1.0 ? 1.0 : 1.0 - exp(-5.4 * cu) * cos(cu * .pi * 2.6)
    }

    public static func frame(elapsedSeconds: Double, startInBreathing: Bool = false) -> (introProgress: Double, breathePhase: Double) {
        let safe = elapsedSeconds.isFinite ? max(0, elapsedSeconds) : 0
        let twoPi = Double.pi * 2.0
        return (startInBreathing ? 1.0 : min(1, safe / cycleDurationSeconds), (safe / breathePeriodSeconds * twoPi).truncatingRemainder(dividingBy: twoPi))
    }

    public static func carrierY(u: Double, cy: Double, t: Double, breathePhase: Double, staticAmount: Double) -> Double {
        let phase = t * 14.0 + breathePhase * 2.0
        let sine = sin(u * .pi * 6.0 - phase) * 8.5 * (1.0 - staticAmount * 0.45)
        let noise = (sin(u * 83.0 + phase * 3.0) * 0.55 + cos(u * 149.0 - phase * 5.0) * 0.45) * 10.0 * staticAmount
        return cy + (sine + noise) * sin(u * .pi)
    }
}

public struct BraunTuneChoreographyView: View {
    public let targetFrequencyMhz: Double
    public let fromFrequencyMhz: Double?
    public let sessionKey: String?
    public let active, startInBreathing: Bool
    public let isVisible: Bool
    public let height: CGFloat
    public let generationProgress: Double?
    public let showPercentage: Bool
    public let statusLabel: String?
    public let triadStates: [TriadLedState]?
    public let staticProgress: Double?
    public let staticBreathePhase: Double

    @Environment(\.braunPalette) private var pal
    @Environment(\.braunStrings) private var s
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @State private var startDate: Date = .now

    public init(
        targetFrequencyMhz: Double, fromFrequencyMhz: Double? = nil, sessionKey: String? = nil,
        active: Bool = true, isVisible: Bool = true, startInBreathing: Bool = false, height: CGFloat = 156,
        generationProgress: Double? = nil, showPercentage: Bool = true, statusLabel: String? = nil,
        triadStates: [TriadLedState]? = nil, staticProgress: Double? = nil, staticBreathePhase: Double = 0
    ) {
        self.targetFrequencyMhz = targetFrequencyMhz
        self.fromFrequencyMhz = fromFrequencyMhz
        self.sessionKey = sessionKey
        self.active = active
        self.isVisible = isVisible
        self.startInBreathing = startInBreathing
        self.height = height
        self.generationProgress = generationProgress
        self.showPercentage = showPercentage
        self.statusLabel = statusLabel
        self.triadStates = triadStates
        self.staticProgress = staticProgress
        self.staticBreathePhase = staticBreathePhase
    }

    private var shouldAnimate: Bool {
        active && isVisible && scenePhase == .active && !reduceMotion && staticProgress == nil
    }
    private var clampedTarget: Double { min(108.0, max(88.0, targetFrequencyMhz)) }
    private var resolvedFromFreq: Double {
        if let from = fromFrequencyMhz, abs(from - clampedTarget) >= 0.4 { return min(108.0, max(88.0, from)) }
        return clampedTarget >= 96.0 ? max(88.0, clampedTarget - 6.8) : min(108.0, clampedTarget + 6.8)
    }

    private func currentFrame(at date: Date) -> (intro: Double, breathe: Double) {
        if let staticProgress { return (min(1, max(0, staticProgress)), staticBreathePhase) }
        if reduceMotion && active { return (1.0, 0.0) }
        let f = TuneChoreographyTimeline.frame(elapsedSeconds: max(0, date.timeIntervalSince(startDate)), startInBreathing: startInBreathing)
        return (f.introProgress, f.breathePhase)
    }

    public var body: some View {
        VStack(spacing: 12) {
            TimelineView(.animation(minimumInterval: 1.0 / 60.0, paused: !shouldAnimate)) { context in
                let f = currentFrame(at: context.date)
                Canvas { ctx, size in drawChoreography(in: &ctx, size: size, t: f.intro, breathePhase: f.breathe) }
            }
            .frame(height: height)
            .onChange(of: sessionKey) { startDate = .now }
            .onChange(of: targetFrequencyMhz) { startDate = .now }
            .onChange(of: startInBreathing) { startDate = .now }
            .onChange(of: active) { if active { startDate = .now } }
            if let generationProgress { progressStrip(generationProgress) }
        }
    }

    private func progressStrip(_ raw: Double) -> some View {
        let clamped = raw.isFinite ? min(1, max(0, raw)) : 0
        let pct = Int((clamped * 100).rounded())
        let label = statusLabel?.trimmingCharacters(in: .whitespacesAndNewlines).nilIfEmpty ?? s.composing
        let states = (triadStates?.count == 3 ? triadStates : nil) ?? triadStatesForProgress(clamped, allReady: clamped >= 1.0)
        return VStack(spacing: 8) {
            GeometryReader { proxy in
                ZStack(alignment: .leading) {
                    Capsule().fill(pal.isLight ? pal.ink.opacity(0.08) : pal.hairline)
                    Capsule().fill(pal.accent).frame(width: proxy.size.width * CGFloat(clamped))
                }
            }
            .frame(height: 2.5)
            HStack(spacing: 8) {
                BraunSignalTriad(states: states, label: label)
                Spacer(minLength: 8)
                if showPercentage {
                    Text("\(pct)%")
                        .font(.system(size: 12.5, weight: .medium))
                        .monospacedDigit()
                        .foregroundStyle(pal.inkSecondary)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(showPercentage ? "\(label) \(pct)%" : label)
    }

    private func drawChoreography(in ctx: inout GraphicsContext, size: CGSize, t: Double, breathePhase: Double) {
        guard size.width > 0, size.height > 0 else { return }
        let (cx, cy) = (size.width * 0.5, size.height * 0.56)
        let lock = t <= 0.28 ? TuneChoreographyTimeline.dampedLock(min(1, max(0, t / 0.28))) : 1.0
        let freq = min(108.6, max(87.4, resolvedFromFreq + (clampedTarget - resolvedFromFreq) * lock))
        let foldU = TuneChoreographyTimeline.smoothstep(0.26, 0.38, t)
        let winAlpha = 1.0 - TuneChoreographyTimeline.smoothstep(0.34, 0.40, t)
        if winAlpha > 0.01 { drawVernierAct(in: &ctx, size: size, cx: cx, cy: cy, t: t, freq: freq, foldU: foldU, alpha: winAlpha, sweepGlow: 1.0 - TuneChoreographyTimeline.smoothstep(0.22, 0.32, t)) }
        let carrierAlpha = TuneChoreographyTimeline.smoothstep(0.35, 0.41, t) * (1.0 - TuneChoreographyTimeline.smoothstep(0.64, 0.74, t))
        if carrierAlpha > 0.01 { drawCarrierWave(in: &ctx, size: size, cy: cy, t: t, breathePhase: breathePhase, staticAmount: 1.0 - TuneChoreographyTimeline.smoothstep(0.39, 0.62, t), alpha: carrierAlpha) }
        let bloomIn = TuneChoreographyTimeline.smoothstep(0.66, 0.72, t)
        if bloomIn > 0.01 { drawAcousticBloom(in: &ctx, size: size, cx: cx, cy: cy, t: t, bloomIn: bloomIn, breathePhase: breathePhase) }
    }

    private func drawVernierAct(in ctx: inout GraphicsContext, size: CGSize, cx: CGFloat, cy: CGFloat, t: Double, freq: Double, foldU: Double, alpha: Double, sweepGlow: Double) {
        let readoutAlpha = min(1, max(0, alpha * (1.0 - TuneChoreographyTimeline.smoothstep(0.24, 0.35, t))))
        if readoutAlpha > 0.01 {
            let lift = CGFloat(TuneChoreographyTimeline.smoothstep(0.24, 0.36, t) * 16.0)
            let label: Text = Text(String(format: "%.1f MHz", freq)).font(.system(size: 34, weight: .bold)).monospacedDigit().foregroundStyle(pal.ink.opacity(readoutAlpha))
            ctx.draw(label, at: CGPoint(x: cx, y: max(20, cy - 58 - lift)), anchor: .center)
        }
        let winW = min(size.width, 312) * CGFloat(1.0 - foldU * 0.06)
        let winH = max(TuneChoreographyTimeline.carrierStrokeWidth, 52 + (TuneChoreographyTimeline.carrierStrokeWidth - 52) * CGFloat(foldU))
        let rect = CGRect(x: cx - winW * 0.5, y: cy - winH * 0.5, width: winW, height: winH)
        let rrect = Path(roundedRect: rect, cornerRadius: max(1, 10 * CGFloat(1.0 - foldU)), style: .continuous)
        ctx.drawLayer { layer in
            layer.clip(to: rrect)
            let bed = Gradient(colors: [pal.dialBedTop.opacity(alpha), pal.dialBedMid.opacity(alpha), pal.dialBedBot.opacity(alpha)])
            layer.fill(Path(rect), with: .linearGradient(bed, startPoint: CGPoint(x: cx, y: rect.minY), endPoint: CGPoint(x: cx, y: rect.maxY)))
            if foldU < 0.88 {
                let (pxPerMhz, tickAlpha) = (24.0, min(1, max(0, alpha * (1.0 - foldU))))
                let halfSpan = Double(winW) / (2 * pxPerMhz) + 0.6
                for step in Int((floor(freq - halfSpan) * 5).rounded())...Int((ceil(freq + halfSpan) * 5).rounded()) {
                    let f = Double(step) / 5.0
                    let x = cx + CGFloat((f - freq) * pxPerMhz)
                    guard f >= 87.5 && f <= 108.5 && x >= rect.minX - 2 && x <= rect.maxX + 2 else { continue }
                    let (major, mid) = (step % 10 == 0, step % 10 != 0 && step % 5 == 0)
                    let hh = CGFloat((major ? 11.0 : (mid ? 7.0 : 4.0)) * (1.0 - foldU * 0.7))
                    var tick = Path()
                    tick.addLines([CGPoint(x: x, y: cy - hh), CGPoint(x: x, y: cy + hh)])
                    layer.stroke(tick, with: .color(pal.dialInk.opacity((major ? 0.66 : (mid ? 0.36 : 0.20)) * tickAlpha)), style: StrokeStyle(lineWidth: major ? 1.15 : 0.8, lineCap: .round))
                }
                for stFreq in TuneChoreographyTimeline.officialFrequencies {
                    let x = cx + CGFloat((stFreq - freq) * pxPerMhz)
                    guard x >= rect.minX - 6 && x <= rect.maxX + 6 else { continue }
                    let glint = max(0, 1.0 - min(1, abs(stFreq - freq) / 0.9)) * sweepGlow
                    let r = CGFloat(2.1 + glint * 1.4)
                    let dot = Path(ellipseIn: CGRect(x: x - r, y: cy + winH * 0.30 - r, width: r * 2, height: r * 2))
                    layer.fill(dot, with: .color(pal.dialInk.opacity(0.45 * tickAlpha)))
                    if glint > 0.02 { layer.fill(dot, with: .color(pal.dialNeedle.opacity(glint * tickAlpha))) }
                }
                for (dx, col, w) in [(-1.5, pal.dispCool.opacity(0.38 * tickAlpha), 2.6), (1.5, pal.dispWarm.opacity(0.32 * tickAlpha), 2.6), (0.0, pal.dialNeedle.opacity(tickAlpha), 1.7)] as [(CGFloat, Color, CGFloat)] {
                    var needle = Path()
                    needle.addLines([CGPoint(x: cx + dx, y: rect.minY + 2.5), CGPoint(x: cx + dx, y: rect.maxY - 2.5)])
                    layer.stroke(needle, with: .color(col), style: StrokeStyle(lineWidth: w, lineCap: .round))
                }
            } else {
                var seam = Path()
                seam.addLines([CGPoint(x: rect.minX, y: cy), CGPoint(x: rect.maxX, y: cy)])
                layer.stroke(seam, with: .color(pal.ink.opacity(alpha)), lineWidth: TuneChoreographyTimeline.carrierStrokeWidth)
            }
        }
        if foldU < 0.92 { ctx.stroke(rrect, with: .color(pal.ink.opacity((pal.isLight ? 0.24 : 0.20) * alpha)), lineWidth: 0.9) }
    }

    private func drawCarrierWave(in ctx: inout GraphicsContext, size: CGSize, cy: CGFloat, t: Double, breathePhase: Double, staticAmount: Double, alpha: Double) {
        let halfW = min(size.width, 312) * 0.5
        let left = size.width * 0.5 - halfW
        var path = Path()
        for i in 0...TuneChoreographyTimeline.carrierSamples {
            let u = Double(i) / Double(TuneChoreographyTimeline.carrierSamples)
            let pt = CGPoint(x: left + CGFloat(u) * halfW * 2, y: CGFloat(TuneChoreographyTimeline.carrierY(u: u, cy: Double(cy), t: t, breathePhase: breathePhase, staticAmount: staticAmount)))
            if i == 0 { path.move(to: pt) } else { path.addLine(to: pt) }
        }
        ctx.stroke(path, with: .color(pal.ink.opacity(0.14 * alpha)), style: StrokeStyle(lineWidth: 3.4, lineCap: .round, lineJoin: .round))
        ctx.stroke(path, with: .color(pal.ink.opacity(0.94 * alpha)), style: StrokeStyle(lineWidth: TuneChoreographyTimeline.carrierStrokeWidth, lineCap: .round, lineJoin: .round))
    }

    private func drawAcousticBloom(in ctx: inout GraphicsContext, size: CGSize, cx: CGFloat, cy: CGFloat, t: Double, bloomIn: Double, breathePhase: Double) {
        let (cols, rows) = (TuneChoreographyTimeline.grilleCols, TuneChoreographyTimeline.grilleRows)
        let (waveW, waveH) = (min(size.width, 312), min(size.height * 0.68, 98))
        let (colStep, rowStep) = (waveW / CGFloat(cols - 1), waveH / CGFloat(rows - 1))
        let dotR = min(2.5, max(1.7, min(colStep, rowStep) * 0.27))
        let bloomU = min(1, max(0, (t - 0.66) / 0.34))
        let frontR = bloomU >= 1.0 ? 2.0 : bloomU * 1.38
        for r in 0..<rows {
            let ny = (Double(r) / Double(rows - 1) - 0.5) * 2.0
            for c in 0..<cols {
                let nx = (Double(c) / Double(cols - 1) - 0.5) * 2.0
                let dist = sqrt(nx * nx + ny * ny * 0.72)
                let wake = bloomU >= 1.0 ? 1.0 : TuneChoreographyTimeline.smoothstep(frontR + 0.08, frontR - 0.14, dist)
                if wake <= 0.01 { continue }
                let crest = (0.28 + 0.72 * (0.5 + 0.5 * cos(dist * 6.4 - breathePhase))) * min(1.0, max(0.32, 1.0 - dist * 0.26))
                let alpha = min(0.90, max(0, ((pal.isLight ? 0.12 : 0.10) + (pal.isLight ? 0.64 : 0.78) * crest) * wake * bloomIn))
                ctx.fill(Path(ellipseIn: CGRect(x: cx - waveW * 0.5 + CGFloat(c) * colStep - dotR, y: cy - waveH * 0.5 + CGFloat(r) * rowStep - dotR, width: dotR * 2, height: dotR * 2)), with: .color(pal.ink.opacity(alpha)))
            }
        }
    }
}

private extension String {
    var nilIfEmpty: String? { isEmpty ? nil : self }
}
