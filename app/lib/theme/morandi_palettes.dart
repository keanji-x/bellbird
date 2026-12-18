import 'package:material_ui/material_ui.dart';

/// Curated Giorgio Morandi matte architectural palettes for voices and roles.
/// Single source of truth for palette identity, startup persistence keys, and
/// deterministic voice/role color resolution.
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
  });

  final String key;
  final String name;
  final Color surfaceTop;
  final Color surfaceBottom;
  final Color accent;
  final Color ink;
  final Color inkSecondary;

  Color get surfaceFlat => Color.lerp(surfaceTop, surfaceBottom, 0.36)!;

  LinearGradient get editorGradient => LinearGradient(
    begin: const Alignment(-.2, -1),
    end: const Alignment(.2, 1),
    colors: [Color.lerp(surfaceTop, surfaceBottom, .56)!, surfaceBottom],
  );

  static const MorandiPalette dustyRose = MorandiPalette(
    key: 'dusty_rose',
    name: '暮玫瑰',
    surfaceTop: Color(0xFF895F67),
    surfaceBottom: Color(0xFF30212B),
    accent: Color(0xFFF3B6A5),
    ink: Color(0xFFFFF3EF),
    inkSecondary: Color(0xFFE4C9C6),
  );

  static const MorandiPalette slateMist = MorandiPalette(
    key: 'slate_mist',
    name: '雾海蓝',
    surfaceTop: Color(0xFF426E89),
    surfaceBottom: Color(0xFF112A40),
    accent: Color(0xFFA2D8F3),
    ink: Color(0xFFEDF8FF),
    inkSecondary: Color(0xFFC3DCEB),
  );

  static const MorandiPalette sageAsh = MorandiPalette(
    key: 'sage_ash',
    name: '松石绿',
    surfaceTop: Color(0xFF50786E),
    surfaceBottom: Color(0xFF162F2D),
    accent: Color(0xFFB4E4C9),
    ink: Color(0xFFF2FFF7),
    inkSecondary: Color(0xFFC2DBCE),
  );

  static const MorandiPalette oatKhaki = MorandiPalette(
    key: 'oat_khaki',
    name: '暖檀褐',
    surfaceTop: Color(0xFF846E5A),
    surfaceBottom: Color(0xFF302623),
    accent: Color(0xFFF0D1A0),
    ink: Color(0xFFFFF7EA),
    inkSecondary: Color(0xFFE4D2BB),
  );

  static const MorandiPalette lilacSmoke = MorandiPalette(
    key: 'lilac_smoke',
    name: '暮烟紫',
    surfaceTop: Color(0xFF71668B),
    surfaceBottom: Color(0xFF2C243E),
    accent: Color(0xFFD1BAEF),
    ink: Color(0xFFF9F4FF),
    inkSecondary: Color(0xFFDCD2EC),
  );

  /// Neutral model-agnostic default surface used during fresh cold start and
  /// missing-model setup states.
  static const MorandiPalette defaultSurface = slateMist;

  static const List<MorandiPalette> orderedFallbacks = [
    dustyRose,
    slateMist,
    sageAsh,
    oatKhaki,
    lilacSmoke,
  ];

  static MorandiPalette? byKey(String? key) {
    if (key == null || key.isEmpty) return null;
    for (final palette in orderedFallbacks) {
      if (palette.key == key) return palette;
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
        return orderedFallbacks[hash.abs() % orderedFallbacks.length];
    }
  }

  static MorandiPalette lerp(MorandiPalette a, MorandiPalette b, double t) {
    return MorandiPalette(
      key: t < 0.5 ? a.key : b.key,
      name: t < 0.5 ? a.name : b.name,
      surfaceTop: Color.lerp(a.surfaceTop, b.surfaceTop, t)!,
      surfaceBottom: Color.lerp(a.surfaceBottom, b.surfaceBottom, t)!,
      accent: Color.lerp(a.accent, b.accent, t)!,
      ink: Color.lerp(a.ink, b.ink, t)!,
      inkSecondary: Color.lerp(a.inkSecondary, b.inkSecondary, t)!,
    );
  }
}

class MorandiPaletteTween extends Tween<MorandiPalette> {
  MorandiPaletteTween({super.begin, super.end});

  @override
  MorandiPalette lerp(double t) => MorandiPalette.lerp(begin!, end!, t);
}
