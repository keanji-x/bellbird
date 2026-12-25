import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

/// Converts cylindrical OKLCH (`l` in `[0, 1]`, `c >= 0`, `hDeg` arbitrary
/// degrees) to a gamut-safe sRGB [Color] using Björn Ottosson's exact OKLab
/// matrices and 14-step chroma binary search clipping.
Color oklchToColor(double l, double c, double hDeg, {double alpha = 1.0}) {
  final cl = l.isFinite ? l.clamp(0.0, 1.0) : 0.0;
  final cc = c.isFinite ? math.max(0.0, c) : 0.0;
  final hue = hDeg.isFinite ? (hDeg % 360.0 + 360.0) % 360.0 : 0.0;
  final rad = hue * (math.pi / 180.0);
  final cosH = math.cos(rad);
  final sinH = math.sin(rad);

  (double, double, double) toLinear(double chroma) {
    final a = chroma * cosH;
    final b = chroma * sinH;
    final l_ = cl + 0.3963377774 * a + 0.2158037573 * b;
    final m_ = cl - 0.1055613458 * a - 0.0638541728 * b;
    final s_ = cl - 0.0894841775 * a - 1.2914855480 * b;
    final ls = l_ * l_ * l_;
    final ms = m_ * m_ * m_;
    final ss = s_ * s_ * s_;
    return (
      4.0767416621 * ls - 3.3077115913 * ms + 0.2309699292 * ss,
      -1.2684380046 * ls + 2.6097574011 * ms - 0.3413193965 * ss,
      -0.0041960863 * ls - 0.7034186147 * ms + 1.7076147010 * ss,
    );
  }

  bool inGamut((double, double, double) rgb) =>
      rgb.$1 >= 0.0 &&
      rgb.$1 <= 1.0 &&
      rgb.$2 >= 0.0 &&
      rgb.$2 <= 1.0 &&
      rgb.$3 >= 0.0 &&
      rgb.$3 <= 1.0;

  var rgb = toLinear(cc);
  if (!inGamut(rgb)) {
    var lo = 0.0;
    var hi = cc.clamp(0.0, 0.5);
    for (var i = 0; i < 14; i++) {
      final mid = (lo + hi) * 0.5;
      final cand = toLinear(mid);
      if (inGamut(cand)) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    rgb = toLinear(lo);
  }

  int toByte(double linear) {
    final v = linear.clamp(0.0, 1.0);
    final srgb = v <= 0.0031308
        ? 12.92 * v
        : 1.055 * math.pow(v, 1.0 / 2.4).toDouble() - 0.055;
    return (srgb.clamp(0.0, 1.0) * 255.0).round();
  }

  final aByte = ((alpha.isFinite ? alpha : 1.0).clamp(0.0, 1.0) * 255.0).round();
  return Color.fromARGB(aByte, toByte(rgb.$1), toByte(rgb.$2), toByte(rgb.$3));
}

/// Single-seed OKLCH anodized-aluminum / Braun-ceramic palette system.
///
/// Preserves full backward compatibility with legacy Morandi fields while
/// exposing the unified 8-palette shell tokens, high-contrast CTA polarity,
/// and recessed optical crystal dial tokens.
@immutable
class MorandiPalette {
  const MorandiPalette({
    required this.key,
    required this.name,
    required this.surfaceTop,
    required this.surfaceBottom,
    required this.accent,
    required this.ink,
    required this.inkSecondary,
    this.paletteIndex = 0,
    this.isLight = false,
    this.seedHue = 235.0,
    this.surfaceMid = const Color(0xFF1B3442),
    this.sheetBackground = const Color(0xFF0A1A23),
    this.hairline = const Color(0x24E5ECF1),
    this.iconMuted = const Color(0xFFB5C3CC),
    this.ctaFill = const Color(0xFFE8F0F4),
    this.ctaInk = const Color(0xFF08161D),
    this.dialBedTop = const Color(0xFF1B2530),
    this.dialBedMid = const Color(0xFF101923),
    this.dialBedBot = const Color(0xFF081019),
    this.dialInk = const Color(0xFFD7DFE9),
    this.dialNeedle = const Color(0xFF74D5E7),
    this.dispCool = const Color(0xFF75CBEC),
    this.dispWarm = const Color(0xFFF1B68A),
    this.shadowColor = const Color(0xFF010407),
    this.seamDark = const Color(0xFF02080D),
    this.seamLight = const Color(0x3876828A),
    this.danger = const Color(0xFFFFB5AB),
    this.warning = const Color(0xFFF5C989),
    this.success = const Color(0xFF9DE4B7),
  });

  /// Derives a complete shell and optical-crystal palette from a single OKLCH
  /// hue seed, polarity (`isLight`), and chroma multiplier.
  factory MorandiPalette.fromSeed({
    required int paletteIndex,
    required String key,
    required String name,
    required double seedHue,
    bool isLight = false,
    double chromaMul = 1.0,
  }) {
    final hGlass = (seedHue + 18.0) % 360.0;
    final hAccent = (seedHue - 24.0) % 360.0;
    if (!isLight) {
      final accent = oklchToColor(0.82, 0.095 * chromaMul, hAccent);
      return MorandiPalette(
        paletteIndex: paletteIndex,
        key: key,
        name: name,
        seedHue: seedHue,
        isLight: false,
        surfaceTop: oklchToColor(0.42, 0.044 * chromaMul, seedHue),
        surfaceMid: oklchToColor(0.31, 0.040 * chromaMul, seedHue),
        surfaceBottom: oklchToColor(0.22, 0.034 * chromaMul, seedHue),
        sheetBackground: oklchToColor(0.21, 0.028 * chromaMul, seedHue),
        accent: accent,
        ink: oklchToColor(0.95, 0.012 * chromaMul, seedHue),
        inkSecondary: oklchToColor(0.82, 0.020 * chromaMul, seedHue),
        hairline: oklchToColor(0.94, 0.010 * chromaMul, seedHue, alpha: 0.14),
        iconMuted: oklchToColor(0.81, 0.020 * chromaMul, seedHue),
        ctaFill: oklchToColor(0.95, 0.010 * chromaMul, seedHue),
        ctaInk: oklchToColor(0.19, 0.024 * chromaMul, seedHue),
        dialBedTop: oklchToColor(0.26, 0.026 * chromaMul, hGlass),
        dialBedMid: oklchToColor(0.21, 0.024 * chromaMul, hGlass),
        dialBedBot: oklchToColor(0.17, 0.022 * chromaMul, hGlass),
        dialInk: oklchToColor(0.90, 0.016 * chromaMul, hGlass),
        dialNeedle: accent,
        dispCool: oklchToColor(0.80, 0.095, 225.0),
        dispWarm: oklchToColor(0.82, 0.090, 58.0),
        shadowColor: oklchToColor(0.10, 0.016 * chromaMul, seedHue),
        seamDark: oklchToColor(0.13, 0.018 * chromaMul, seedHue),
        seamLight: oklchToColor(0.60, 0.018 * chromaMul, seedHue, alpha: 0.22),
        danger: oklchToColor(0.84, 0.115, 28.0),
        warning: oklchToColor(0.86, 0.095, 76.0),
        success: oklchToColor(0.86, 0.095, 156.0),
      );
    }

    final accent = oklchToColor(0.46, 0.115 * chromaMul, hAccent);
    return MorandiPalette(
      paletteIndex: paletteIndex,
      key: key,
      name: name,
      seedHue: seedHue,
      isLight: true,
      surfaceTop: oklchToColor(0.93, 0.026 * chromaMul, seedHue),
      surfaceMid: oklchToColor(0.88, 0.026 * chromaMul, seedHue),
      surfaceBottom: oklchToColor(0.82, 0.028 * chromaMul, seedHue),
      sheetBackground: oklchToColor(0.91, 0.020 * chromaMul, seedHue),
      accent: accent,
      ink: oklchToColor(0.21, 0.024 * chromaMul, seedHue),
      inkSecondary: oklchToColor(0.36, 0.024 * chromaMul, seedHue),
      hairline: oklchToColor(0.20, 0.015 * chromaMul, seedHue, alpha: 0.14),
      iconMuted: oklchToColor(0.43, 0.024 * chromaMul, seedHue),
      ctaFill: oklchToColor(0.21, 0.024 * chromaMul, seedHue),
      ctaInk: oklchToColor(0.96, 0.010 * chromaMul, seedHue),
      dialBedTop: oklchToColor(0.85, 0.018 * chromaMul, hGlass),
      dialBedMid: oklchToColor(0.81, 0.020 * chromaMul, hGlass),
      dialBedBot: oklchToColor(0.77, 0.022 * chromaMul, hGlass),
      dialInk: oklchToColor(0.23, 0.024 * chromaMul, hGlass),
      dialNeedle: accent,
      dispCool: oklchToColor(0.58, 0.105, 225.0),
      dispWarm: oklchToColor(0.60, 0.105, 42.0),
      shadowColor: oklchToColor(0.30, 0.020 * chromaMul, seedHue),
      seamDark: oklchToColor(0.50, 0.020 * chromaMul, seedHue, alpha: 0.28),
      seamLight: oklchToColor(0.98, 0.008 * chromaMul, seedHue, alpha: 0.72),
      danger: oklchToColor(0.41, 0.145, 26.0),
      warning: oklchToColor(0.43, 0.115, 68.0),
      success: oklchToColor(0.41, 0.115, 158.0),
    );
  }

  final int paletteIndex;
  final bool isLight;
  final double seedHue;
  final String key;
  final String name;
  final Color surfaceTop;
  final Color surfaceMid;
  final Color surfaceBottom;
  final Color sheetBackground;
  final Color accent;
  final Color ink;
  final Color inkSecondary;
  final Color hairline;
  final Color iconMuted;
  final Color ctaFill;
  final Color ctaInk;
  final Color dialBedTop;
  final Color dialBedMid;
  final Color dialBedBot;
  final Color dialInk;
  final Color dialNeedle;
  final Color dispCool;
  final Color dispWarm;
  final Color shadowColor;
  final Color seamDark;
  final Color seamLight;
  final Color danger;
  final Color warning;
  final Color success;

  Color get surfaceFlat => Color.lerp(surfaceTop, surfaceBottom, 0.36)!;

  LinearGradient get editorGradient => LinearGradient(
    begin: const Alignment(-.2, -1),
    end: const Alignment(.2, 1),
    colors: [Color.lerp(surfaceTop, surfaceBottom, .56)!, surfaceBottom],
  );

  /// 1 · 雾海蓝 (H=235°, dark, cMul=1.00)
  static const MorandiPalette slateMist = MorandiPalette(
    paletteIndex: 1,
    key: 'slate_mist',
    name: '雾海蓝',
    seedHue: 235.0,
    isLight: false,
    surfaceTop: Color(0xFF355162),
    surfaceMid: Color(0xFF1B3442),
    surfaceBottom: Color(0xFF091D28),
    sheetBackground: Color(0xFF0A1A23),
    accent: Color(0xFF74D5E7),
    ink: Color(0xFFE7F0F5),
    inkSecondary: Color(0xFFB8C7CF),
    hairline: Color(0x24E5ECF1),
    iconMuted: Color(0xFFB5C3CC),
    ctaFill: Color(0xFFE8F0F4),
    ctaInk: Color(0xFF08161D),
    dialBedTop: Color(0xFF1B2530),
    dialBedMid: Color(0xFF101923),
    dialBedBot: Color(0xFF081019),
    dialInk: Color(0xFFD7DFE9),
    dialNeedle: Color(0xFF74D5E7),
    dispCool: Color(0xFF75CBEC),
    dispWarm: Color(0xFFF1B68A),
    shadowColor: Color(0xFF010407),
    seamDark: Color(0xFF02080D),
    seamLight: Color(0x3876828A),
    danger: Color(0xFFFFB5AB),
    warning: Color(0xFFF5C989),
    success: Color(0xFF9DE4B7),
  );

  /// 4 · 暮烟紫 (H=295°, dark, cMul=1.00)
  static const MorandiPalette lilacSmoke = MorandiPalette(
    paletteIndex: 4,
    key: 'lilac_smoke',
    name: '暮烟紫',
    seedHue: 295.0,
    isLight: false,
    surfaceTop: Color(0xFF4F4863),
    surfaceMid: Color(0xFF322C43),
    surfaceBottom: Color(0xFF1C1729),
    sheetBackground: Color(0xFF191624),
    accent: Color(0xFFAEC1FF),
    ink: Color(0xFFEFEDF6),
    inkSecondary: Color(0xFFC5C2D0),
    hairline: Color(0x24EBEAF1),
    iconMuted: Color(0xFFC1BFCD),
    ctaFill: Color(0xFFEFEDF5),
    ctaInk: Color(0xFF14121D),
    dialBedTop: Color(0xFF28202D),
    dialBedMid: Color(0xFF1C1520),
    dialBedBot: Color(0xFF130D16),
    dialInk: Color(0xFFE2DBE6),
    dialNeedle: Color(0xFFAEC1FF),
    dispCool: Color(0xFF75CBEC),
    dispWarm: Color(0xFFF1B68A),
    shadowColor: Color(0xFF040307),
    seamDark: Color(0xFF08060E),
    seamLight: Color(0x38817E8A),
    danger: Color(0xFFFFB5AB),
    warning: Color(0xFFF5C989),
    success: Color(0xFF9DE4B7),
  );

  /// 3 · 暖檀褐 (H=78°, classic Braun T3 light aluminum, cMul=1.00)
  static const MorandiPalette oatKhaki = MorandiPalette(
    paletteIndex: 3,
    key: 'oat_khaki',
    name: '暖檀褐',
    seedHue: 78.0,
    isLight: true,
    surfaceTop: Color(0xFFF2E6D5),
    surfaceMid: Color(0xFFE1D6C5),
    surfaceBottom: Color(0xFFCEC2B0),
    sheetBackground: Color(0xFFE9E0D3),
    accent: Color(0xFF874201),
    ink: Color(0xFF1E170B),
    inkSecondary: Color(0xFF443C2F),
    hairline: Color(0x241A150E),
    iconMuted: Color(0xFF574E41),
    ctaFill: Color(0xFF1E170B),
    ctaInk: Color(0xFFF6F1EA),
    dialBedTop: Color(0xFFD1CEC1),
    dialBedMid: Color(0xFFC4C1B3),
    dialBedBot: Color(0xFFB8B4A5),
    dialInk: Color(0xFF201D10),
    dialNeedle: Color(0xFF874201),
    dispCool: Color(0xFF1687A9),
    dispWarm: Color(0xFFB46A4C),
    shadowColor: Color(0xFF332D23),
    seamDark: Color(0x476A6257),
    seamLight: Color(0xB8FBF8F3),
    danger: Color(0xFF881A1B),
    warning: Color(0xFF714400),
    success: Color(0xFF005936),
  );

  /// 2 · 松石绿 (H=168°, dark, cMul=1.00)
  static const MorandiPalette sageAsh = MorandiPalette(
    paletteIndex: 2,
    key: 'sage_ash',
    name: '松石绿',
    seedHue: 168.0,
    isLight: false,
    surfaceTop: Color(0xFF345548),
    surfaceMid: Color(0xFF1A372C),
    surfaceBottom: Color(0xFF082018),
    sheetBackground: Color(0xFF0A1C16),
    accent: Color(0xFF9FD59D),
    ink: Color(0xFFE7F1ED),
    inkSecondary: Color(0xFFB8C8C2),
    hairline: Color(0x24E5EDEA),
    iconMuted: Color(0xFFB5C5BE),
    ctaFill: Color(0xFFE8F1ED),
    ctaInk: Color(0xFF081712),
    dialBedTop: Color(0xFF152826),
    dialBedMid: Color(0xFF0A1C1A),
    dialBedBot: Color(0xFF041311),
    dialInk: Color(0xFFD3E2DF),
    dialNeedle: Color(0xFF9FD59D),
    dispCool: Color(0xFF75CBEC),
    dispWarm: Color(0xFFF1B68A),
    shadowColor: Color(0xFF010403),
    seamDark: Color(0xFF020906),
    seamLight: Color(0x3876847E),
    danger: Color(0xFFFFB5AB),
    warning: Color(0xFFF5C989),
    success: Color(0xFF9DE4B7),
  );

  /// 0 · 暮玫瑰 (H=14°, dark, cMul=1.05)
  static const MorandiPalette dustyRose = MorandiPalette(
    paletteIndex: 0,
    key: 'dusty_rose',
    name: '暮玫瑰',
    seedHue: 14.0,
    isLight: false,
    surfaceTop: Color(0xFF644345),
    surfaceMid: Color(0xFF43272A),
    surfaceBottom: Color(0xFF291315),
    sheetBackground: Color(0xFF241314),
    accent: Color(0xFFF6AACD),
    ink: Color(0xFFF7EBEC),
    inkSecondary: Color(0xFFD1BFC0),
    hairline: Color(0x24F2E8E9),
    iconMuted: Color(0xFFCEBCBD),
    ctaFill: Color(0xFFF5ECEC),
    ctaInk: Color(0xFF1E0F10),
    dialBedTop: Color(0xFF301F1C),
    dialBedMid: Color(0xFF231411),
    dialBedBot: Color(0xFF180C09),
    dialInk: Color(0xFFE9DAD7),
    dialNeedle: Color(0xFFF6AACD),
    dispCool: Color(0xFF75CBEC),
    dispWarm: Color(0xFFF1B68A),
    shadowColor: Color(0xFF070202),
    seamDark: Color(0xFF0E0505),
    seamLight: Color(0x388B7C7D),
    danger: Color(0xFFFFB5AB),
    warning: Color(0xFFF5C989),
    success: Color(0xFF9DE4B7),
  );

  /// 5 · 焦糖陶土 (H=46°, dark, cMul=1.05)
  static const MorandiPalette terracotta = MorandiPalette(
    paletteIndex: 5,
    key: 'terracotta',
    name: '焦糖陶土',
    seedHue: 46.0,
    isLight: false,
    surfaceTop: Color(0xFF634538),
    surfaceMid: Color(0xFF42291E),
    surfaceBottom: Color(0xFF28150C),
    sheetBackground: Color(0xFF24140D),
    accent: Color(0xFFFEAAA7),
    ink: Color(0xFFF6ECE8),
    inkSecondary: Color(0xFFD0C0B9),
    hairline: Color(0x24F2E9E5),
    iconMuted: Color(0xFFCDBDB6),
    ctaFill: Color(0xFFF5ECE9),
    ctaInk: Color(0xFF1D100A),
    dialBedTop: Color(0xFF2D2116),
    dialBedMid: Color(0xFF20160C),
    dialBedBot: Color(0xFF160D05),
    dialInk: Color(0xFFE6DCD3),
    dialNeedle: Color(0xFFFEAAA7),
    dispCool: Color(0xFF75CBEC),
    dispWarm: Color(0xFFF1B68A),
    shadowColor: Color(0xFF070201),
    seamDark: Color(0xFF0D0503),
    seamLight: Color(0x388A7D77),
    danger: Color(0xFFFFB5AB),
    warning: Color(0xFFF5C989),
    success: Color(0xFF9DE4B7),
  );

  /// 6 · 陶瓷青白 (H=200°, light ceramic, cMul=0.72)
  static const MorandiPalette celadonPorcelain = MorandiPalette(
    paletteIndex: 6,
    key: 'celadon_porcelain',
    name: '陶瓷青白',
    seedHue: 200.0,
    isLight: true,
    surfaceTop: Color(0xFFDAECED),
    surfaceMid: Color(0xFFCADBDC),
    surfaceBottom: Color(0xFFB6C8C9),
    sheetBackground: Color(0xFFD7E4E5),
    accent: Color(0xFF0B6756),
    ink: Color(0xFF0F1B1B),
    inkSecondary: Color(0xFF334041),
    hairline: Color(0x24101818),
    iconMuted: Color(0xFF455353),
    ctaFill: Color(0xFF0F1B1B),
    ctaInk: Color(0xFFEDF3F4),
    dialBedTop: Color(0xFFC5D0D3),
    dialBedMid: Color(0xFFB7C3C7),
    dialBedBot: Color(0xFFAAB7BB),
    dialInk: Color(0xFF141F22),
    dialNeedle: Color(0xFF0B6756),
    dispCool: Color(0xFF1687A9),
    dispWarm: Color(0xFFB46A4C),
    shadowColor: Color(0xFF263031),
    seamDark: Color(0x475A6666),
    seamLight: Color(0xB8F4FAFA),
    danger: Color(0xFF881A1B),
    warning: Color(0xFF714400),
    success: Color(0xFF005936),
  );

  /// 7 · 黛青墨 (H=260°, dark, cMul=0.90)
  static const MorandiPalette indigoInk = MorandiPalette(
    paletteIndex: 7,
    key: 'indigo_ink',
    name: '黛青墨',
    seedHue: 260.0,
    isLight: false,
    surfaceTop: Color(0xFF404E63),
    surfaceMid: Color(0xFF263143),
    surfaceBottom: Color(0xFF121B29),
    sheetBackground: Color(0xFF111824),
    accent: Color(0xFF8DCDF4),
    ink: Color(0xFFEAEFF6),
    inkSecondary: Color(0xFFBDC5D0),
    hairline: Color(0x24E8EBF1),
    iconMuted: Color(0xFFBAC1CD),
    ctaFill: Color(0xFFEBEFF5),
    ctaInk: Color(0xFF0E141E),
    dialBedTop: Color(0xFF21232F),
    dialBedMid: Color(0xFF161722),
    dialBedBot: Color(0xFF0D0F18),
    dialInk: Color(0xFFDBDDE8),
    dialNeedle: Color(0xFF8DCDF4),
    dispCool: Color(0xFF75CBEC),
    dispWarm: Color(0xFFF1B68A),
    shadowColor: Color(0xFF020307),
    seamDark: Color(0xFF04070E),
    seamLight: Color(0x387B818A),
    danger: Color(0xFFFFB5AB),
    warning: Color(0xFFF5C989),
    success: Color(0xFF9DE4B7),
  );

  /// Neutral model-agnostic default surface used during fresh cold start and
  /// missing-model setup states.
  static const MorandiPalette defaultSurface = slateMist;

  /// Single-source 8-palette OKLCH registry (`0..7`), preserving 100% index
  /// compatibility with legacy Wave 5 posters (`0..4`) while promoting
  /// light Braun aluminum [oatKhaki] at index 3 and ceramic [celadonPorcelain]
  /// at index 6.
  static const List<MorandiPalette> allPalettes = [
    dustyRose,
    slateMist,
    sageAsh,
    oatKhaki,
    lilacSmoke,
    terracotta,
    celadonPorcelain,
    indigoInk,
  ];

  /// Alias pointing to the single 8-palette registry [allPalettes].
  static const List<MorandiPalette> orderedFallbacks = allPalettes;

  /// Resolves a palette from the single 8-palette registry [allPalettes] with
  /// safe modulo indexing for out-of-range values.
  static MorandiPalette byIndex(int index) {
    return allPalettes[index.abs() % allPalettes.length];
  }

  /// Resolves a palette key from the single 8-palette registry [allPalettes].
  /// Maps legacy persisted `'oat_aluminum'` keys to the unified [oatKhaki].
  static MorandiPalette? byKey(String? key) {
    if (key == null || key.isEmpty) return null;
    final normalized = key == 'oat_aluminum' ? 'oat_khaki' : key;
    for (final palette in allPalettes) {
      if (palette.key == normalized) return palette;
    }
    return null;
  }

  /// Single source of truth for resolving any voice or style preset ID to a
  /// deterministic Morandi palette without coupling to a single model family.
  static MorandiPalette forVoiceId(String voiceId) {
    if (voiceId.isEmpty ||
        voiceId == 'default' ||
        voiceId.endsWith('_default')) {
      return defaultSurface;
    }
    switch (voiceId) {
      case 'natural':
        return slateMist;
      case 'brisk':
        return sageAsh;
      case 'fast_crisp':
        return oatKhaki;
      case 'calm_low':
        return lilacSmoke;
      case 'warm_gentle':
        return dustyRose;
      default:
        final hash = voiceId.codeUnits.fold<int>(0, (acc, c) => acc * 31 + c);
        return allPalettes[hash.abs() % allPalettes.length];
    }
  }

  static MorandiPalette lerp(MorandiPalette a, MorandiPalette b, double t) {
    final ct = t.clamp(0.0, 1.0);
    // Avoid muddy mid-gray contrast collapse when transitioning between dark
    // anodized aluminum and light Braun aluminum/ceramic shells.
    if (a.isLight != b.isLight) {
      return ct < 0.5 ? a : b;
    }
    return MorandiPalette(
      paletteIndex: ct < 0.5 ? a.paletteIndex : b.paletteIndex,
      isLight: ct < 0.5 ? a.isLight : b.isLight,
      seedHue: a.seedHue + (b.seedHue - a.seedHue) * ct,
      key: ct < 0.5 ? a.key : b.key,
      name: ct < 0.5 ? a.name : b.name,
      surfaceTop: Color.lerp(a.surfaceTop, b.surfaceTop, ct)!,
      surfaceMid: Color.lerp(a.surfaceMid, b.surfaceMid, ct)!,
      surfaceBottom: Color.lerp(a.surfaceBottom, b.surfaceBottom, ct)!,
      sheetBackground: Color.lerp(a.sheetBackground, b.sheetBackground, ct)!,
      accent: Color.lerp(a.accent, b.accent, ct)!,
      ink: Color.lerp(a.ink, b.ink, ct)!,
      inkSecondary: Color.lerp(a.inkSecondary, b.inkSecondary, ct)!,
      hairline: Color.lerp(a.hairline, b.hairline, ct)!,
      iconMuted: Color.lerp(a.iconMuted, b.iconMuted, ct)!,
      ctaFill: Color.lerp(a.ctaFill, b.ctaFill, ct)!,
      ctaInk: Color.lerp(a.ctaInk, b.ctaInk, ct)!,
      dialBedTop: Color.lerp(a.dialBedTop, b.dialBedTop, ct)!,
      dialBedMid: Color.lerp(a.dialBedMid, b.dialBedMid, ct)!,
      dialBedBot: Color.lerp(a.dialBedBot, b.dialBedBot, ct)!,
      dialInk: Color.lerp(a.dialInk, b.dialInk, ct)!,
      dialNeedle: Color.lerp(a.dialNeedle, b.dialNeedle, ct)!,
      dispCool: Color.lerp(a.dispCool, b.dispCool, ct)!,
      dispWarm: Color.lerp(a.dispWarm, b.dispWarm, ct)!,
      shadowColor: Color.lerp(a.shadowColor, b.shadowColor, ct)!,
      seamDark: Color.lerp(a.seamDark, b.seamDark, ct)!,
      seamLight: Color.lerp(a.seamLight, b.seamLight, ct)!,
      danger: Color.lerp(a.danger, b.danger, ct)!,
      warning: Color.lerp(a.warning, b.warning, ct)!,
      success: Color.lerp(a.success, b.success, ct)!,
    );
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) return true;
    return other is MorandiPalette &&
        other.paletteIndex == paletteIndex &&
        other.isLight == isLight &&
        other.seedHue == seedHue &&
        other.key == key &&
        other.name == name &&
        other.surfaceTop == surfaceTop &&
        other.surfaceMid == surfaceMid &&
        other.surfaceBottom == surfaceBottom &&
        other.sheetBackground == sheetBackground &&
        other.accent == accent &&
        other.ink == ink &&
        other.inkSecondary == inkSecondary &&
        other.hairline == hairline &&
        other.iconMuted == iconMuted &&
        other.ctaFill == ctaFill &&
        other.ctaInk == ctaInk &&
        other.dialBedTop == dialBedTop &&
        other.dialBedMid == dialBedMid &&
        other.dialBedBot == dialBedBot &&
        other.dialInk == dialInk &&
        other.dialNeedle == dialNeedle &&
        other.dispCool == dispCool &&
        other.dispWarm == dispWarm &&
        other.shadowColor == shadowColor &&
        other.seamDark == seamDark &&
        other.seamLight == seamLight &&
        other.danger == danger &&
        other.warning == warning &&
        other.success == success;
  }

  @override
  int get hashCode => Object.hashAll([
    paletteIndex,
    isLight,
    seedHue,
    key,
    name,
    surfaceTop,
    surfaceMid,
    surfaceBottom,
    sheetBackground,
    accent,
    ink,
    inkSecondary,
    hairline,
    iconMuted,
    ctaFill,
    ctaInk,
    dialBedTop,
    dialBedMid,
    dialBedBot,
    dialInk,
    dialNeedle,
    dispCool,
    dispWarm,
    shadowColor,
    seamDark,
    seamLight,
    danger,
    warning,
    success,
  ]);
}

class MorandiPaletteTween extends Tween<MorandiPalette> {
  MorandiPaletteTween({super.begin, super.end});

  @override
  MorandiPalette lerp(double t) => MorandiPalette.lerp(begin!, end!, t);
}
