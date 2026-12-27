import SwiftUI

public extension Color {
    /// Initializes an sRGB color from a `0xAARRGGBB` integer literal.
    init(argb: UInt32) {
        self.init(.sRGB, red: Double((argb >> 16) & 0xFF) / 255, green: Double((argb >> 8) & 0xFF) / 255, blue: Double(argb & 0xFF) / 255, opacity: Double((argb >> 24) & 0xFF) / 255)
    }
}

/// Core geometry constants for the Braun / Morandi v4 visual grammar.
public enum BraunMetrics {
    public static let hairlineWidth: CGFloat = 0.8
    public static let iconStrokeWidth: CGFloat = 1.5
    public static let playButtonSize: CGFloat = 48
    public static let controlTargetHeight: CGFloat = 56
    public static let dialHeight: CGFloat = 78
}

/// Exact 8-palette OKLCH anodized-aluminum / Braun-ceramic system mirrored
/// from `app/lib/core/design/morandi_palettes.dart`.
public struct MorandiPalette: Equatable, Sendable {
    public let paletteIndex: Int
    public let isLight: Bool
    public let seedHue: Double
    public let key, name: String
    public let surfaceTop, surfaceMid, surfaceBottom, sheetBackground: Color
    public let accent, ink, inkSecondary, hairline, iconMuted: Color
    public let ctaFill, ctaInk: Color
    public let dialBedTop, dialBedMid, dialBedBot, dialInk, dialNeedle: Color
    public let dispCool, dispWarm, shadowColor, seamDark, seamLight: Color
    public let danger, warning, success: Color

    private init(_ i: Int, _ key: String, _ name: String, _ hue: Double, _ light: Bool, _ c: [UInt32]) {
        (paletteIndex, self.key, self.name, seedHue, isLight) = (i, key, name, hue, light)
        (surfaceTop, surfaceMid, surfaceBottom, sheetBackground) = (Color(argb: c[0]), Color(argb: c[1]), Color(argb: c[2]), Color(argb: c[3]))
        (accent, ink, inkSecondary, hairline, iconMuted) = (Color(argb: c[4]), Color(argb: c[5]), Color(argb: c[6]), Color(argb: c[7]), Color(argb: c[8]))
        (ctaFill, ctaInk) = (Color(argb: c[9]), Color(argb: c[10]))
        (dialBedTop, dialBedMid, dialBedBot, dialInk, dialNeedle) = (Color(argb: c[11]), Color(argb: c[12]), Color(argb: c[13]), Color(argb: c[14]), Color(argb: c[15]))
        (dispCool, dispWarm, shadowColor, seamDark, seamLight) = (Color(argb: c[16]), Color(argb: c[17]), Color(argb: c[18]), Color(argb: c[19]), Color(argb: c[20]))
        (danger, warning, success) = (Color(argb: c[21]), Color(argb: c[22]), Color(argb: c[23]))
    }

    public static func == (lhs: MorandiPalette, rhs: MorandiPalette) -> Bool {
        lhs.paletteIndex == rhs.paletteIndex && lhs.key == rhs.key && lhs.isLight == rhs.isLight
    }
    public var preferredColorScheme: ColorScheme { isLight ? .light : .dark }
    public var backgroundGradient: LinearGradient {
        LinearGradient(colors: [surfaceTop, surfaceMid, surfaceBottom], startPoint: .top, endPoint: .bottom)
    }

    public static let dustyRose = MorandiPalette(0, "dusty_rose", "暮玫瑰", 14, false, [
        0xFF644345, 0xFF43272A, 0xFF291315, 0xFF241314, 0xFFF6AACD, 0xFFF7EBEC, 0xFFD1BFC0, 0x24F2E8E9, 0xFFCEBCBD, 0xFFF5ECEC, 0xFF1E0F10, 0xFF301F1C,
        0xFF231411, 0xFF180C09, 0xFFE9DAD7, 0xFFF6AACD, 0xFF75CBEC, 0xFFF1B68A, 0xFF070202, 0xFF0E0505, 0x388B7C7D, 0xFFFFB5AB, 0xFFF5C989, 0xFF9DE4B7,
    ])
    public static let slateMist = MorandiPalette(1, "slate_mist", "雾海蓝", 235, false, [
        0xFF355162, 0xFF1B3442, 0xFF091D28, 0xFF0A1A23, 0xFF74D5E7, 0xFFE7F0F5, 0xFFB8C7CF, 0x24E5ECF1, 0xFFB5C3CC, 0xFFE8F0F4, 0xFF08161D, 0xFF1B2530,
        0xFF101923, 0xFF081019, 0xFFD7DFE9, 0xFF74D5E7, 0xFF75CBEC, 0xFFF1B68A, 0xFF010407, 0xFF02080D, 0x3876828A, 0xFFFFB5AB, 0xFFF5C989, 0xFF9DE4B7,
    ])
    public static let sageAsh = MorandiPalette(2, "sage_ash", "松石绿", 168, false, [
        0xFF345548, 0xFF1A372C, 0xFF082018, 0xFF0A1C16, 0xFF9FD59D, 0xFFE7F1ED, 0xFFB8C8C2, 0x24E5EDEA, 0xFFB5C5BE, 0xFFE8F1ED, 0xFF081712, 0xFF152826,
        0xFF0A1C1A, 0xFF041311, 0xFFD3E2DF, 0xFF9FD59D, 0xFF75CBEC, 0xFFF1B68A, 0xFF010403, 0xFF020906, 0x3876847E, 0xFFFFB5AB, 0xFFF5C989, 0xFF9DE4B7,
    ])
    public static let oatKhaki = MorandiPalette(3, "oat_khaki", "暖檀褐", 78, true, [
        0xFFF2E6D5, 0xFFE1D6C5, 0xFFCEC2B0, 0xFFE9E0D3, 0xFF874201, 0xFF1E170B, 0xFF443C2F, 0x241A150E, 0xFF574E41, 0xFF1E170B, 0xFFF6F1EA, 0xFFD1CEC1,
        0xFFC4C1B3, 0xFFB8B4A5, 0xFF201D10, 0xFF874201, 0xFF1687A9, 0xFFB46A4C, 0xFF332D23, 0x476A6257, 0xB8FBF8F3, 0xFF881A1B, 0xFF714400, 0xFF005936,
    ])
    public static let lilacSmoke = MorandiPalette(4, "lilac_smoke", "暮烟紫", 295, false, [
        0xFF4F4863, 0xFF322C43, 0xFF1C1729, 0xFF191624, 0xFFAEC1FF, 0xFFEFEDF6, 0xFFC5C2D0, 0x24EBEAF1, 0xFFC1BFCD, 0xFFEFEDF5, 0xFF14121D, 0xFF28202D,
        0xFF1C1520, 0xFF130D16, 0xFFE2DBE6, 0xFFAEC1FF, 0xFF75CBEC, 0xFFF1B68A, 0xFF040307, 0xFF08060E, 0x38817E8A, 0xFFFFB5AB, 0xFFF5C989, 0xFF9DE4B7,
    ])
    public static let terracotta = MorandiPalette(5, "terracotta", "焦糖陶土", 46, false, [
        0xFF634538, 0xFF42291E, 0xFF28150C, 0xFF24140D, 0xFFFEAAA7, 0xFFF6ECE8, 0xFFD0C0B9, 0x24F2E9E5, 0xFFCDBDB6, 0xFFF5ECE9, 0xFF1D100A, 0xFF2D2116,
        0xFF20160C, 0xFF160D05, 0xFFE6DCD3, 0xFFFEAAA7, 0xFF75CBEC, 0xFFF1B68A, 0xFF070201, 0xFF0D0503, 0x388A7D77, 0xFFFFB5AB, 0xFFF5C989, 0xFF9DE4B7,
    ])
    public static let celadonPorcelain = MorandiPalette(6, "celadon_porcelain", "陶瓷青白", 200, true, [
        0xFFDAECED, 0xFFCADBDC, 0xFFB6C8C9, 0xFFD7E4E5, 0xFF0B6756, 0xFF0F1B1B, 0xFF334041, 0x24101818, 0xFF455353, 0xFF0F1B1B, 0xFFEDF3F4, 0xFFC5D0D3,
        0xFFB7C3C7, 0xFFAAB7BB, 0xFF141F22, 0xFF0B6756, 0xFF1687A9, 0xFFB46A4C, 0xFF263031, 0x475A6666, 0xB8F4FAFA, 0xFF881A1B, 0xFF714400, 0xFF005936,
    ])
    public static let indigoInk = MorandiPalette(7, "indigo_ink", "黛青墨", 260, false, [
        0xFF404E63, 0xFF263143, 0xFF121B29, 0xFF111824, 0xFF8DCDF4, 0xFFEAEFF6, 0xFFBDC5D0, 0x24E8EBF1, 0xFFBAC1CD, 0xFFEBEFF5, 0xFF0E141E, 0xFF21232F,
        0xFF161722, 0xFF0D0F18, 0xFFDBDDE8, 0xFF8DCDF4, 0xFF75CBEC, 0xFFF1B68A, 0xFF020307, 0xFF04070E, 0x387B818A, 0xFFFFB5AB, 0xFFF5C989, 0xFF9DE4B7,
    ])

    public static let allPalettes = [dustyRose, slateMist, sageAsh, oatKhaki, lilacSmoke, terracotta, celadonPorcelain, indigoInk]
    public static func byIndex(_ index: Int) -> MorandiPalette { allPalettes[abs(index) % allPalettes.count] }
    public static func byKey(_ key: String?) -> MorandiPalette? {
        guard let key, !key.isEmpty else { return nil }
        return allPalettes.first { $0.key == (key == "oat_aluminum" ? "oat_khaki" : key) }
    }
}

/// Naked 48pt primary play/pause/stop transport glyph (no outer circle, border, or fill).
public struct BraunPlayButton: View {
    public let systemName, label: String
    public let color: Color
    public let action: () -> Void
    public init(systemName: String, label: String, color: Color, action: @escaping () -> Void) {
        (self.systemName, self.label, self.color, self.action) = (systemName, label, color, action)
    }
    public var body: some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 36, weight: .regular))
                .frame(width: BraunMetrics.playButtonSize, height: BraunMetrics.playButtonSize)
                .foregroundStyle(color)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }
}

public struct BraunHairlineDivider: View {
    public let color: Color
    public init(color: Color) { self.color = color }
    public var body: some View { Rectangle().fill(color).frame(height: BraunMetrics.hairlineWidth) }
}
