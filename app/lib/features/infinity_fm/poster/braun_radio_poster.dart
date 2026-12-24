import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/rendering.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/l10n/app_strings.dart';
import 'braun_punch_codec.dart';

/// Physical anodized chassis color tokens matching `BraunPunchOpticalDecoder`
/// luminance invariants across all 5 Morandi palettes.
@immutable
class BraunRadioChassisTheme {
  const BraunRadioChassisTheme({
    required this.isLight,
    required this.backdrop,
    required this.bodyTop,
    required this.bodyBottom,
    required this.bevelEdge,
    required this.grillePlate,
    required this.grilleBorder,
    required this.dotOnOuter,
    required this.dotOnCenter,
    required this.dotOff,
    required this.rivetGroove,
    required this.rivetCap,
    required this.rivetHex,
    required this.accent,
    required this.ink,
    required this.inkMuted,
    required this.glassBg,
    required this.glassEdge,
    required this.metalHandle,
    required this.dialRing,
    required this.dialFace,
  });

  final bool isLight;
  final Color backdrop;
  final Color bodyTop;
  final Color bodyBottom;
  final Color bevelEdge;
  final Color grillePlate;
  final Color grilleBorder;
  final Color dotOnOuter;
  final Color dotOnCenter;
  final Color dotOff;
  final Color rivetGroove;
  final Color rivetCap;
  final Color rivetHex;
  final Color accent;
  final Color ink;
  final Color inkMuted;
  final Color glassBg;
  final Color glassEdge;
  final Color metalHandle;
  final Color dialRing;
  final Color dialFace;

  /// Index mapping matches `MorandiPalette.orderedFallbacks`:
  /// 0=dustyRose, 1=slateMist, 2=sageAsh, 3=oatKhaki (Braun T3 light), 4=lilacSmoke.
  static BraunRadioChassisTheme forPaletteIndex(int index) {
    switch (index.abs() % 5) {
      case 0: // dustyRose (暮玫瑰)
        return const BraunRadioChassisTheme(
          isLight: false,
          backdrop: Color(0xFF140D11),
          bodyTop: Color(0xFF6B4851),
          bodyBottom: Color(0xFF2B1C24),
          bevelEdge: Color(0x38FFF1EC),
          grillePlate: Color(0xFF281920),
          grilleBorder: Color(0xFF150C10),
          dotOnOuter: Color(0xFFF5E6E1),
          dotOnCenter: Color(0xFFF3B6A5),
          dotOff: Color(0xFF3E2933),
          rivetGroove: Color(0xFF0E080B),
          rivetCap: Color(0xFFA27B83),
          rivetHex: Color(0xFF120A0D),
          accent: Color(0xFFF3B6A5),
          ink: Color(0xFFFFF3EF),
          inkMuted: Color(0xFFE0C2BE),
          glassBg: Color(0xFF160E12),
          glassEdge: Color(0x40F3B6A5),
          metalHandle: Color(0xFFB5A3A6),
          dialRing: Color(0xFF1B1015),
          dialFace: Color(0xFF432D35),
        );
      case 2: // sageAsh (松石绿)
        return const BraunRadioChassisTheme(
          isLight: false,
          backdrop: Color(0xFF0B1413),
          bodyTop: Color(0xFF3F6158),
          bodyBottom: Color(0xFF132826),
          bevelEdge: Color(0x36EFFFF6),
          grillePlate: Color(0xFF122624),
          grilleBorder: Color(0xFF081211),
          dotOnOuter: Color(0xFFE6F5EE),
          dotOnCenter: Color(0xFFB4E4C9),
          dotOff: Color(0xFF1E3936),
          rivetGroove: Color(0xFF070F0E),
          rivetCap: Color(0xFF72988E),
          rivetHex: Color(0xFF091211),
          accent: Color(0xFFB4E4C9),
          ink: Color(0xFFF2FFF7),
          inkMuted: Color(0xFFBDD8CB),
          glassBg: Color(0xFF0B1817),
          glassEdge: Color(0x40B4E4C9),
          metalHandle: Color(0xFF9EB5AE),
          dialRing: Color(0xFF0B1917),
          dialFace: Color(0xFF213C38),
        );
      case 3: // oatKhaki (暖檀褐 — Classic Braun T3 light warm aluminum + amber orange!)
        return const BraunRadioChassisTheme(
          isLight: true,
          backdrop: Color(0xFF1B1712),
          bodyTop: Color(0xFFEEE8DC),
          bodyBottom: Color(0xFFDCD3C2),
          bevelEdge: Color(0xCCFFFFFF),
          grillePlate: Color(0xFFE8E2D6),
          grilleBorder: Color(0xFFC2B7A3),
          dotOnOuter: Color(0xFF1C1A17),
          dotOnCenter: Color(0xFF963B11), // rich Braun amber, luma ~81 vs bg ~227
          dotOff: Color(0xFFD7D0C1),
          rivetGroove: Color(0xFF1B1916),
          rivetCap: Color(0xFFE1DAD0),
          rivetHex: Color(0xFF201D1A),
          accent: Color(0xFFD96B27), // iconic Braun orange needle & Leica dot
          ink: Color(0xFF1F1B16),
          inkMuted: Color(0xFF6B6153),
          glassBg: Color(0xFF1E1C19),
          glassEdge: Color(0xFFABA08D),
          metalHandle: Color(0xFFC6C0B4),
          dialRing: Color(0xFFC4B9A6),
          dialFace: Color(0xFFE5DFD2),
        );
      case 4: // lilacSmoke (暮烟紫)
        return const BraunRadioChassisTheme(
          isLight: false,
          backdrop: Color(0xFF100E16),
          bodyTop: Color(0xFF5A5172),
          bodyBottom: Color(0xFF231C33),
          bevelEdge: Color(0x36F6F0FF),
          grillePlate: Color(0xFF201930),
          grilleBorder: Color(0xFF110D1B),
          dotOnOuter: Color(0xFFEEE8F9),
          dotOnCenter: Color(0xFFD1BAEF),
          dotOff: Color(0xFF332A48),
          rivetGroove: Color(0xFF0A0810),
          rivetCap: Color(0xFF8C81A6),
          rivetHex: Color(0xFF0D0A14),
          accent: Color(0xFFD1BAEF),
          ink: Color(0xFFF9F4FF),
          inkMuted: Color(0xFFD5CBE6),
          glassBg: Color(0xFF120E1B),
          glassEdge: Color(0x40D1BAEF),
          metalHandle: Color(0xFFABA4BD),
          dialRing: Color(0xFF140F1F),
          dialFace: Color(0xFF352C4B),
        );
      case 1: // slateMist (雾海蓝)
      default:
        return const BraunRadioChassisTheme(
          isLight: false,
          backdrop: Color(0xFF091119),
          bodyTop: Color(0xFF355970),
          bodyBottom: Color(0xFF0F2437),
          bevelEdge: Color(0x38EBF7FF),
          grillePlate: Color(0xFF102233),
          grilleBorder: Color(0xFF07111A),
          dotOnOuter: Color(0xFFE6F3FC),
          dotOnCenter: Color(0xFFA2D8F3),
          dotOff: Color(0xFF1E364A),
          rivetGroove: Color(0xFF060E15),
          rivetCap: Color(0xFF6D8EA3),
          rivetHex: Color(0xFF08121B),
          accent: Color(0xFFA2D8F3),
          ink: Color(0xFFEDF8FF),
          inkMuted: Color(0xFFBFD7E8),
          glassBg: Color(0xFF0A1622),
          glassEdge: Color(0x40A2D8F3),
          metalHandle: Color(0xFF9FB5C4),
          dialRing: Color(0xFF091622),
          dialFace: Color(0xFF1D364B),
        );
    }
  }
}

/// Renders a PNG byte array from a mounted [RepaintBoundary] keyed by [boundaryKey].
Future<Uint8List?> captureBraunRadioPosterPng(
  GlobalKey boundaryKey, {
  double pixelRatio = 3.0,
}) async {
  final ctx = boundaryKey.currentContext;
  if (ctx == null) return null;
  final renderObject = ctx.findRenderObject();
  if (renderObject is! RenderRepaintBoundary) return null;
  final image = await renderObject.toImage(pixelRatio: pixelRatio);
  try {
    final byteData = await image.toByteData(format: ui.ImageByteFormat.png);
    return byteData?.buffer.asUint8List();
  } finally {
    image.dispose();
  }
}

/// Collector-grade 3:4 Braun portable FM radio poster widget.
/// The perforated speaker grille encodes the exact [matrix] optical score.
class BraunRadioPoster extends StatelessWidget {
  const BraunRadioPoster({
    super.key,
    required this.payload,
    required this.matrix,
    this.isCustomStation = false,
  });

  final PunchPayload payload;
  final PunchMatrix matrix;
  final bool isCustomStation;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final t = BraunRadioChassisTheme.forPaletteIndex(payload.paletteIndex);
    final freqStr = payload.frequencyMhz.toStringAsFixed(1);
    final bandTag = isCustomStation
        ? 'CUSTOM FM · $freqStr'
        : 'PORTABLE FM · $freqStr';
    final lyricLines = payload.lyrics
        .split('\n')
        .map((line) => line.replaceAll(RegExp(r'^\[[^\]]+\]\s*'), '').trim())
        .where((line) => line.isNotEmpty)
        .take(3)
        .toList(growable: false);

    final bottomLeftLabel = payload.isTrack
        ? 'SEED #${payload.seed} · OFFLINE NPU'
        : 'T${matrix.tier.id} · ${matrix.tier.cols}×${matrix.tier.rows} · RS-ECC';
    final bottomRightLabel = payload.isTrack
        ? s.radioPosterScanCaption
        : s.radioPosterScanStationCaption;
    final captionText = payload.caption.trim().isNotEmpty
        ? payload.caption.trim()
        : (payload.stationName.trim().isNotEmpty ? payload.stationName.trim() : 'Offline NPU Radio');

    return AspectRatio(
      aspectRatio: 3 / 4,
      child: Container(
        key: const Key('braun_radio_poster_card'),
        color: t.backdrop,
        child: LayoutBuilder(
          builder: (context, constraints) {
            final w = constraints.maxWidth;
            final scale = w / 360.0;
            return Stack(
              fit: StackFit.expand,
              children: [
                // Hardware silhouette: folding handle, telescoping antenna cap, knurled wheel.
                CustomPaint(painter: _RadioHardwarePainter(theme: t)),
                // Main rounded anodized chassis.
                Positioned(
                  left: 26 * scale,
                  right: 26 * scale,
                  top: 52 * scale,
                  bottom: 24 * scale,
                  child: Container(
                    decoration: BoxDecoration(
                      borderRadius: BorderRadius.circular(24 * scale),
                      gradient: LinearGradient(
                        begin: const Alignment(-0.2, -1),
                        end: const Alignment(0.25, 1),
                        colors: [t.bodyTop, t.bodyBottom],
                      ),
                      border: Border.all(
                        color: t.bevelEdge,
                        width: (1.0 * scale).clamp(0.7, 1.8),
                      ),
                      boxShadow: [
                        BoxShadow(
                          color: Colors.black.withValues(alpha: 0.45),
                          blurRadius: 22 * scale,
                          offset: Offset(0, 10 * scale),
                        ),
                      ],
                    ),
                    padding: EdgeInsets.fromLTRB(
                      18 * scale,
                      15 * scale,
                      18 * scale,
                      13 * scale,
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        // Top silkscreen: bellbird wordmark + frequency tag.
                        Row(
                          crossAxisAlignment: CrossAxisAlignment.baseline,
                          textBaseline: TextBaseline.alphabetic,
                          children: [
                            Text(
                              'bellbird',
                              style: TextStyle(
                                color: t.ink,
                                fontSize: 16.5 * scale,
                                fontWeight: FontWeight.w700,
                                letterSpacing: -0.4 * scale,
                              ),
                            ),
                            SizedBox(width: 8 * scale),
                            Expanded(
                              child: Align(
                                alignment: Alignment.centerRight,
                                child: FittedBox(
                                  fit: BoxFit.scaleDown,
                                  child: Text(
                                    bandTag,
                                    maxLines: 1,
                                    style: TextStyle(
                                      color: t.inkMuted.withValues(alpha: 0.85),
                                      fontSize: 8.6 * scale,
                                      fontWeight: FontWeight.w600,
                                      letterSpacing: 1.0 * scale,
                                      fontFeatures: const [FontFeature.tabularFigures()],
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          ],
                        ),
                        SizedBox(height: 11 * scale),
                        // Perforated speaker grille (IS the optical RS-ECC punch matrix!).
                        AspectRatio(
                          aspectRatio: matrix.tier.cols / matrix.tier.rows,
                          child: Container(
                            decoration: BoxDecoration(
                              color: t.grillePlate,
                              borderRadius: BorderRadius.circular(10 * scale),
                              border: Border.all(
                                color: t.grilleBorder,
                                width: (1.0 * scale).clamp(0.7, 1.6),
                              ),
                            ),
                            padding: EdgeInsets.all(4.5 * scale),
                            child: CustomPaint(
                              key: const Key('braun_radio_poster_grille'),
                              painter: BraunPunchGrillePainter(
                                matrix: matrix,
                                theme: t,
                              ),
                            ),
                          ),
                        ),
                        SizedBox(height: 14 * scale),
                        // Recessed backlit FM glass window.
                        SizedBox(
                          height: 62 * scale,
                          child: CustomPaint(
                            painter: _FmGlassWindowPainter(
                              theme: t,
                              frequencyMhz: payload.frequencyMhz,
                              isRolling: payload.isRolling,
                              statusText: payload.isRolling
                                  ? s.radioPosterRollingBadge
                                  : s.radioPosterOnAirBadge,
                            ),
                          ),
                        ),
                        SizedBox(height: 14 * scale),
                        // Lower panel silkscreen + recessed TUNING rotary dial wheel.
                        Expanded(
                          child: Row(
                            crossAxisAlignment: CrossAxisAlignment.center,
                            children: [
                              Expanded(
                                child: Column(
                                  mainAxisAlignment: MainAxisAlignment.center,
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Row(
                                      crossAxisAlignment: CrossAxisAlignment.baseline,
                                      textBaseline: TextBaseline.alphabetic,
                                      children: [
                                        Flexible(
                                          child: Text(
                                            payload.title.isNotEmpty
                                                ? payload.title
                                                : (payload.stationName.isNotEmpty
                                                      ? payload.stationName
                                                      : 'FM $freqStr'),
                                            maxLines: 1,
                                            overflow: TextOverflow.ellipsis,
                                            style: TextStyle(
                                              color: t.ink,
                                              fontSize: 19 * scale,
                                              fontWeight: FontWeight.w700,
                                              letterSpacing: -0.3 * scale,
                                            ),
                                          ),
                                        ),
                                        SizedBox(width: 7 * scale),
                                        Text(
                                          '${payload.bpm} BPM',
                                          style: TextStyle(
                                            color: t.accent,
                                            fontSize: 9.2 * scale,
                                            fontWeight: FontWeight.w700,
                                            letterSpacing: 0.4 * scale,
                                            fontFeatures: const [FontFeature.tabularFigures()],
                                          ),
                                        ),
                                      ],
                                    ),
                                    SizedBox(height: 3 * scale),
                                    Text(
                                      captionText,
                                      maxLines: 2,
                                      overflow: TextOverflow.ellipsis,
                                      style: TextStyle(
                                        color: t.inkMuted.withValues(alpha: 0.9),
                                        fontSize: 8.8 * scale,
                                        height: 1.35,
                                      ),
                                    ),
                                    if (lyricLines.isNotEmpty) ...[
                                      SizedBox(height: 8 * scale),
                                      Container(
                                        padding: EdgeInsets.only(left: 7 * scale),
                                        decoration: BoxDecoration(
                                          border: Border(
                                            left: BorderSide(
                                              color: t.accent.withValues(alpha: 0.78),
                                              width: 1.6 * scale,
                                            ),
                                          ),
                                        ),
                                        child: Column(
                                          crossAxisAlignment: CrossAxisAlignment.start,
                                          children: [
                                            for (final line in lyricLines)
                                              Text(
                                                line,
                                                maxLines: 1,
                                                overflow: TextOverflow.ellipsis,
                                                style: TextStyle(
                                                  color: t.ink.withValues(alpha: 0.86),
                                                  fontSize: 8.8 * scale,
                                                  height: 1.45,
                                                ),
                                              ),
                                          ],
                                        ),
                                      ),
                                    ],
                                  ],
                                ),
                              ),
                              SizedBox(width: 10 * scale),
                              // Classic recessed Braun TUNING wheel.
                              Column(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  SizedBox(
                                    width: 56 * scale,
                                    height: 56 * scale,
                                    child: CustomPaint(
                                      painter: _TuningDialPainter(theme: t),
                                    ),
                                  ),
                                  SizedBox(height: 4 * scale),
                                  Text(
                                    'TUNING',
                                    style: TextStyle(
                                      color: t.inkMuted.withValues(alpha: 0.75),
                                      fontSize: 6.8 * scale,
                                      fontWeight: FontWeight.w600,
                                      letterSpacing: 1.2 * scale,
                                    ),
                                  ),
                                ],
                              ),
                            ],
                          ),
                        ),
                        // Bottom laser-etched nameplate.
                        Container(
                          padding: EdgeInsets.only(top: 8 * scale),
                          decoration: BoxDecoration(
                            border: Border(
                              top: BorderSide(
                                color: t.ink.withValues(alpha: t.isLight ? 0.14 : 0.12),
                                width: 0.6 * scale,
                              ),
                            ),
                          ),
                          child: Row(
                            children: [
                              Expanded(
                                child: Text(
                                  bottomLeftLabel,
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: TextStyle(
                                    color: t.inkMuted.withValues(alpha: 0.74),
                                    fontSize: 6.8 * scale,
                                    fontWeight: FontWeight.w600,
                                    letterSpacing: 0.8 * scale,
                                    fontFeatures: const [FontFeature.tabularFigures()],
                                  ),
                                ),
                              ),
                              SizedBox(width: 6 * scale),
                              Flexible(
                                child: FittedBox(
                                  fit: BoxFit.scaleDown,
                                  alignment: Alignment.centerRight,
                                  child: Text(
                                    bottomRightLabel,
                                    maxLines: 1,
                                    style: TextStyle(
                                      color: t.accent.withValues(alpha: t.isLight ? 0.95 : 0.82),
                                      fontSize: 7.0 * scale,
                                      fontWeight: FontWeight.w600,
                                      letterSpacing: 0.4 * scale,
                                    ),
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}

/// Paints the machine-readable perforated grille and 4 CNC anodized corner rivets.
class BraunPunchGrillePainter extends CustomPainter {
  const BraunPunchGrillePainter({
    required this.matrix,
    required this.theme,
  });

  final PunchMatrix matrix;
  final BraunRadioChassisTheme theme;

  @override
  void paint(Canvas canvas, Size size) {
    final tier = matrix.tier;
    final pitch = math.min(size.width / tier.cols, size.height / tier.rows);
    final ox = (size.width - pitch * tier.cols) * 0.5;
    final oy = (size.height - pitch * tier.rows) * 0.5;

    final onOuterPaint = Paint()..color = theme.dotOnOuter;
    final onCenterPaint = Paint()..color = theme.dotOnCenter;
    final offPaint = Paint()..color = theme.dotOff;

    final onRadius = pitch * 0.36;
    final offRadius = pitch * 0.14;
    final midY = tier.rows * 0.5;

    for (var y = 0; y < tier.rows; y++) {
      // Soft acoustic wave band in the vertical center (~28% height) uses accent tint
      // while strictly keeping high luminance separation from bit=0.
      final distFromMid = (y + 0.5 - midY).abs() / midY;
      for (var x = 0; x < tier.cols; x++) {
        if (tier.isAnchorCell(x, y)) continue;
        final cx = ox + (x + 0.5) * pitch;
        final cy = oy + (y + 0.5) * pitch;
        final bit = matrix.bitAt(x, y);
        if (bit == 1) {
          final waveEnv = 0.34 + 0.22 * math.sin(x * 0.24).abs();
          final useCenter = distFromMid < waveEnv;
          canvas.drawCircle(
            Offset(cx, cy),
            onRadius,
            useCenter ? onCenterPaint : onOuterPaint,
          );
        } else {
          canvas.drawCircle(Offset(cx, cy), offRadius, offPaint);
        }
      }
    }

    // 4 matte CNC flush-anodized hex rivets (exact centers match BraunPunchOpticalDecoder).
    final a = tier.anchorSize;
    final rivetR = a * pitch * 0.46;
    final corners = [
      (Offset(ox + a * 0.5 * pitch, oy + a * 0.5 * pitch), false), // TL
      (Offset(ox + (tier.cols - a * 0.5) * pitch, oy + a * 0.5 * pitch), false), // TR
      (Offset(ox + a * 0.5 * pitch, oy + (tier.rows - a * 0.5) * pitch), false), // BL
      (Offset(ox + (tier.cols - a * 0.5) * pitch, oy + (tier.rows - a * 0.5) * pitch), true), // BR (Leica dot)
    ];

    final groovePaint = Paint()..color = theme.rivetGroove;
    final capPaint = Paint()..color = theme.rivetCap;
    final hexPaint = Paint()..color = theme.rivetHex;
    final leicaPaint = Paint()..color = theme.accent;

    for (final (center, isBr) in corners) {
      // Dark countersink groove (concentric optical ring!).
      canvas.drawCircle(center, rivetR * 0.90, groovePaint);
      // Same-hue matte anodized flat cap.
      canvas.drawCircle(center, rivetR * 0.62, capPaint);
      if (isBr) {
        // Leica-style matte accent micro-dot (orientation anchor).
        canvas.drawCircle(center, rivetR * 0.29, leicaPaint);
      } else {
        // Inner CNC hex socket.
        final hexPath = Path();
        for (var i = 0; i < 6; i++) {
          final ang = i * math.pi / 3.0;
          final px = center.dx + math.cos(ang) * rivetR * 0.28;
          final py = center.dy + math.sin(ang) * rivetR * 0.28;
          if (i == 0) {
            hexPath.moveTo(px, py);
          } else {
            hexPath.lineTo(px, py);
          }
        }
        hexPath.close();
        canvas.drawPath(hexPath, hexPaint);
      }
    }
  }

  @override
  bool shouldRepaint(BraunPunchGrillePainter old) =>
      old.matrix != matrix || old.theme != theme;
}

class _RadioHardwarePainter extends CustomPainter {
  const _RadioHardwarePainter({required this.theme});

  final BraunRadioChassisTheme theme;

  @override
  void paint(Canvas canvas, Size size) {
    final s = size.width / 360.0;
    final bodyLeft = 26.0 * s;
    final bodyRight = size.width - 26.0 * s;
    final bodyTop = 52.0 * s;

    // Brushed metal folding carry handle arching behind top of chassis.
    final handlePaint = Paint()
      ..color = theme.metalHandle
      ..style = PaintingStyle.stroke
      ..strokeWidth = 7.5 * s
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;
    final handleRect = Rect.fromLTRB(
      bodyLeft + 34 * s,
      19 * s,
      bodyRight - 34 * s,
      bodyTop + 14 * s,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(handleRect, Radius.circular(18 * s)),
      handlePaint,
    );

    // Subtle anodized highlight on top bar of handle.
    canvas.drawLine(
      Offset(bodyLeft + 52 * s, 17.5 * s),
      Offset(bodyRight - 52 * s, 17.5 * s),
      Paint()
        ..color = Colors.white.withValues(alpha: theme.isLight ? 0.45 : 0.28)
        ..strokeWidth = 1.4 * s
        ..strokeCap = StrokeCap.round,
    );

    // Right-shoulder telescoping antenna stub & cap.
    final antX = bodyRight - 42 * s;
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromLTRB(antX - 3.2 * s, 32 * s, antX + 3.2 * s, bodyTop + 2 * s),
        Radius.circular(2 * s),
      ),
      Paint()..color = theme.metalHandle.withValues(alpha: 0.9),
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromLTRB(antX - 5.2 * s, 27 * s, antX + 5.2 * s, 34 * s),
        Radius.circular(2.8 * s),
      ),
      Paint()..color = theme.isLight ? const Color(0xFF9C9486) : theme.rivetCap,
    );

    // Right-edge knurled volume thumbwheel silhouette.
    final wheelRect = Rect.fromLTRB(
      bodyRight - 2 * s,
      bodyTop + 132 * s,
      bodyRight + 6.5 * s,
      bodyTop + 190 * s,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(wheelRect, Radius.circular(3 * s)),
      Paint()..color = theme.isLight ? const Color(0xFFB3A996) : theme.rivetCap.withValues(alpha: 0.55),
    );
    final groove = Paint()
      ..color = Colors.black.withValues(alpha: 0.28)
      ..strokeWidth = 0.8 * s;
    for (var y = wheelRect.top + 5 * s; y < wheelRect.bottom - 3 * s; y += 5 * s) {
      canvas.drawLine(Offset(wheelRect.left + 1 * s, y), Offset(wheelRect.right - 0.5 * s, y), groove);
    }
  }

  @override
  bool shouldRepaint(_RadioHardwarePainter old) => old.theme != theme;
}

class _FmGlassWindowPainter extends CustomPainter {
  const _FmGlassWindowPainter({
    required this.theme,
    required this.frequencyMhz,
    required this.isRolling,
    required this.statusText,
  });

  final BraunRadioChassisTheme theme;
  final double frequencyMhz;
  final bool isRolling;
  final String statusText;

  @override
  void paint(Canvas canvas, Size size) {
    final s = size.height / 62.0;
    final rect = RRect.fromRectAndRadius(
      Offset.zero & size,
      Radius.circular(8 * s),
    );
    canvas.drawRRect(rect, Paint()..color = theme.glassBg);
    canvas.drawRRect(
      rect,
      Paint()
        ..color = theme.glassEdge
        ..style = PaintingStyle.stroke
        ..strokeWidth = 0.9 * s,
    );

    // Top row: FM · MHz + ON AIR / ∞ ROLLING status dot.
    final tpStyle = TextStyle(
      color: const Color(0xFFE6EDF2).withValues(alpha: 0.55),
      fontSize: 6.5 * s,
      fontWeight: FontWeight.w600,
      letterSpacing: 1.0 * s,
    );
    _drawText(canvas, 'FM  ·  MHz', Offset(11 * s, 8 * s), tpStyle);

    final statusColor = isRolling ? theme.accent : const Color(0xFFE2F1FA);
    final dotCenter = Offset(size.width - (isRolling ? 62 : 50) * s, 12.2 * s);
    canvas.drawCircle(dotCenter, 2.3 * s, Paint()..color = theme.accent);
    _drawText(
      canvas,
      statusText,
      Offset(dotCenter.dx + 5.5 * s, 8 * s),
      TextStyle(
        color: statusColor.withValues(alpha: 0.85),
        fontSize: 6.5 * s,
        fontWeight: FontWeight.w700,
        letterSpacing: 0.8 * s,
      ),
    );

    // Tick scale: 88.0..108.0 MHz.
    final left = 12 * s;
    final right = size.width - 12 * s;
    final span = right - left;
    final axisY = 34 * s;
    canvas.drawLine(
      Offset(left, axisY),
      Offset(right, axisY),
      Paint()
        ..color = const Color(0xFFFFFFFF).withValues(alpha: 0.22)
        ..strokeWidth = 0.8 * s,
    );

    final tickPaint = Paint()
      ..color = const Color(0xFFFFFFFF).withValues(alpha: 0.42)
      ..strokeWidth = 0.8 * s;
    final minorPaint = Paint()
      ..color = const Color(0xFFFFFFFF).withValues(alpha: 0.18)
      ..strokeWidth = 0.6 * s;

    for (var f = 88; f <= 108; f++) {
      final frac = (f - 88) / 20.0;
      final x = left + frac * span;
      final isMajor = (f - 88) % 4 == 0;
      canvas.drawLine(
        Offset(x, axisY - (isMajor ? 6.5 : 3.2) * s),
        Offset(x, axisY + (isMajor ? 4.2 : 2.0) * s),
        isMajor ? tickPaint : minorPaint,
      );
      if (isMajor) {
        _drawTextCentered(
          canvas,
          '$f',
          Offset(x, 45 * s),
          TextStyle(
            color: const Color(0xFFFFFFFF).withValues(alpha: 0.62),
            fontSize: 7.4 * s,
            fontWeight: FontWeight.w500,
            fontFeatures: const [FontFeature.tabularFigures()],
          ),
        );
      }
    }

    // Glowing needle at exact frequencyMhz.
    final needleFrac = ((frequencyMhz.clamp(88.0, 108.0) - 88.0) / 20.0);
    final nx = left + needleFrac * span;
    canvas.drawLine(
      Offset(nx, 19 * s),
      Offset(nx, 42 * s),
      Paint()
        ..color = theme.accent.withValues(alpha: 0.35)
        ..strokeWidth = 4.2 * s
        ..strokeCap = StrokeCap.round,
    );
    canvas.drawLine(
      Offset(nx, 19 * s),
      Offset(nx, 42 * s),
      Paint()
        ..color = theme.accent
        ..strokeWidth = 1.8 * s
        ..strokeCap = StrokeCap.round,
    );
  }

  void _drawText(Canvas canvas, String text, Offset offset, TextStyle style) {
    final tp = TextPainter(
      text: TextSpan(text: text, style: style),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, offset);
  }

  void _drawTextCentered(Canvas canvas, String text, Offset center, TextStyle style) {
    final tp = TextPainter(
      text: TextSpan(text: text, style: style),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, Offset(center.dx - tp.width * 0.5, center.dy));
  }

  @override
  bool shouldRepaint(_FmGlassWindowPainter old) =>
      old.theme != theme ||
      (old.frequencyMhz - frequencyMhz).abs() > 0.01 ||
      old.isRolling != isRolling ||
      old.statusText != statusText;
}

class _TuningDialPainter extends CustomPainter {
  const _TuningDialPainter({required this.theme});

  final BraunRadioChassisTheme theme;

  @override
  void paint(Canvas canvas, Size size) {
    final c = size.center(Offset.zero);
    final r = size.shortestSide * 0.5;
    // Outer recessed shadow groove.
    canvas.drawCircle(c, r, Paint()..color = theme.dialRing);
    // Anodized rotary face.
    canvas.drawCircle(c, r * 0.84, Paint()..color = theme.dialFace);
    // Fine inner machined circle.
    canvas.drawCircle(
      c,
      r * 0.62,
      Paint()
        ..color = theme.ink.withValues(alpha: theme.isLight ? 0.14 : 0.18)
        ..style = PaintingStyle.stroke
        ..strokeWidth = math.max(0.7, r * 0.03),
    );
    // Finger dimple indicator at ~10:30 o'clock (classic Braun T3 touch).
    canvas.drawCircle(
      Offset(c.dx - r * 0.34, c.dy - r * 0.28),
      r * 0.10,
      Paint()..color = theme.accent.withValues(alpha: 0.85),
    );
  }

  @override
  bool shouldRepaint(_TuningDialPainter old) => old.theme != theme;
}
