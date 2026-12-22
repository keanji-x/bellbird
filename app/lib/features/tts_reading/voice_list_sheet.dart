import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';
import 'package:flutter/foundation.dart';

import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';
import '../../core/design/player_symbol.dart';
import '../../core/design/sheet_container.dart';

/// One tap target per voice. Dismissing the sheet leaves playback untouched.
Future<void> showVoiceListSheet({
  required BuildContext context,
  required List<VoiceItem> voices,
  required ValueListenable<VoicePlayback> playback,
  required ValueChanged<VoiceItem> onTap,
  VoidCallback? onCreate,
  ValueChanged<VoiceItem>? onManage,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (_) {
      final content = ValueListenableBuilder<VoicePlayback>(
        valueListenable: playback,
        builder: (context, state, _) {
          final s = AppStrings.of(context);
          final dividerColor = sheetInk.withValues(alpha: 0.09);
          final customVoices = voices
              .where((v) => v.style?.custom ?? false)
              .toList(growable: false);
          final builtinVoices = voices
              .where((v) => !(v.style?.custom ?? false))
              .toList(growable: false);
          final sections = <(bool, List<VoiceItem>)>[
            if (customVoices.isNotEmpty) (true, customVoices),
            if (builtinVoices.isNotEmpty) (false, builtinVoices),
          ];
          return SheetContainer(
            tint: state.voice.palette.surfaceFlat,
            title: onCreate == null ? s.selectVoiceTitle : s.selectRoleTitle,
            action: onCreate == null
                ? null
                : TextButton.icon(
                    key: const Key('create_role'),
                    onPressed: onCreate,
                    icon: PlayerIcon(
                      PlayerSymbol.add,
                      color: state.voice.palette.accent,
                      size: 17,
                    ),
                    label: Text(
                      s.createRoleAction,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                    style: TextButton.styleFrom(
                      foregroundColor: state.voice.palette.accent,
                      minimumSize: const Size(48, 44),
                      tapTargetSize: MaterialTapTargetSize.padded,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 10,
                        vertical: 8,
                      ),
                    ),
                  ),
            child: Material(
              type: MaterialType.transparency,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  for (var sIdx = 0; sIdx < sections.length; sIdx++) ...[
                    if (sIdx > 0) const SizedBox(height: 16),
                    if (onCreate != null)
                      Padding(
                        padding: const EdgeInsets.fromLTRB(2, 4, 0, 8),
                        child: Text(
                          sections[sIdx].$1
                              ? s.myRolesSection
                              : s.builtinStylesSection,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: const TextStyle(
                            fontSize: 12.5,
                            fontWeight: FontWeight.w500,
                            color: sheetMuted,
                          ),
                        ),
                      ),
                    Divider(height: 1, thickness: 0.8, color: dividerColor),
                    for (var i = 0; i < sections[sIdx].$2.length; i++) ...[
                      _VoiceSheetRow(
                        voice: sections[sIdx].$2[i],
                        selected:
                            sections[sIdx].$2[i].voiceId == state.voice.voiceId,
                        phase:
                            sections[sIdx].$2[i].voiceId == state.voice.voiceId
                            ? state.phase
                            : PreviewPhase.ready,
                        amplitude: state.amplitude,
                        onTap: () => onTap(sections[sIdx].$2[i]),
                        onManage: sections[sIdx].$1 && onManage != null
                            ? () => onManage(sections[sIdx].$2[i])
                            : null,
                      ),
                      Divider(height: 1, thickness: 0.8, color: dividerColor),
                    ],
                  ],
                ],
              ),
            ),
          );
        },
      );
      return languageController == null
          ? content
          : AppLanguageScope(controller: languageController, child: content);
    },
  );
}

class _VoiceSheetRow extends StatelessWidget {
  const _VoiceSheetRow({
    required this.voice,
    required this.selected,
    required this.phase,
    required this.amplitude,
    required this.onTap,
    this.onManage,
  });

  final VoiceItem voice;
  final bool selected;
  final PreviewPhase phase;
  bool get playing => phase == PreviewPhase.playing;
  final double amplitude;
  final VoidCallback onTap;
  final VoidCallback? onManage;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final accent = voice.palette.accent;
    final title = s.voiceTitle(voice);
    final hint = switch (phase) {
      PreviewPhase.queued || PreviewPhase.generating => s.cancelPreviewLabel,
      PreviewPhase.failed => s.retry,
      PreviewPhase.playing => s.voiceRowPauseHint,
      _ => selected ? s.voiceRowPlayHint : s.voiceRowSwitchAndPlayHint,
    };

    Widget leadingAndTitle() => Row(
      children: [
        ExcludeSemantics(
          child: _RoleAvatar(voice: voice, selected: selected),
        ),
        const SizedBox(width: 13),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                title,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  color: selected ? accent : sheetInk,
                  fontSize: 15.5,
                  fontWeight: selected ? FontWeight.w600 : FontWeight.w400,
                ),
              ),
              if (phase == PreviewPhase.failed)
                Text(
                  s.retry,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(color: accent, fontSize: 12.5),
                ),
            ],
          ),
        ),
      ],
    );

    return Material(
      key: ValueKey('voice_row_${voice.voiceId}'),
      color: selected ? accent.withValues(alpha: 0.05) : Colors.transparent,
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 56),
        child: Stack(
          children: [
            if (selected)
              Positioned(
                left: 0,
                top: 0,
                bottom: 0,
                child: ExcludeSemantics(
                  child: Center(
                    child: Container(
                      key: ValueKey('voice_active_bar_${voice.voiceId}'),
                      width: 2.5,
                      height: 20,
                      decoration: BoxDecoration(
                        color: accent,
                        borderRadius: BorderRadius.circular(2),
                      ),
                    ),
                  ),
                ),
              ),
            onManage == null
                ? Semantics(
                    selected: selected,
                    button: true,
                    hint: hint,
                    child: InkWell(
                      onTap: onTap,
                      child: ConstrainedBox(
                        constraints: const BoxConstraints(minHeight: 56),
                        child: Padding(
                          padding: const EdgeInsets.fromLTRB(12, 10, 10, 10),
                          child: Row(
                            children: [
                              Expanded(child: leadingAndTitle()),
                              const SizedBox(width: 4),
                              SizedBox(
                                height: 34,
                                width: 30,
                                child: Center(child: _symbol(accent)),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  )
                : Row(
                    children: [
                      Expanded(
                        child: Semantics(
                          selected: selected,
                          button: true,
                          hint: hint,
                          child: InkWell(
                            onTap: onTap,
                            child: ConstrainedBox(
                              constraints: const BoxConstraints(minHeight: 56),
                              child: Padding(
                                padding: const EdgeInsets.fromLTRB(12, 10, 4, 10),
                                child: leadingAndTitle(),
                              ),
                            ),
                          ),
                        ),
                      ),
                      IconButton(
                        key: ValueKey('manage_${voice.voiceId}'),
                        tooltip: s.manageRoleTooltip(title),
                        onPressed: onManage,
                        padding: EdgeInsets.zero,
                        constraints: const BoxConstraints.tightFor(
                          width: 48,
                          height: 56,
                        ),
                        icon: _MoreDotsIcon(
                          color: sheetMuted.withValues(alpha: 0.78),
                          size: 20,
                        ),
                      ),
                      ExcludeSemantics(
                        child: InkWell(
                          onTap: onTap,
                          child: SizedBox(
                            width: 44,
                            height: 56,
                            child: Padding(
                              padding: const EdgeInsets.fromLTRB(4, 0, 10, 0),
                              child: Center(child: _symbol(accent)),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
          ],
        ),
      ),
    );
  }

  Widget _symbol(Color accent) {
    final color = playing || selected || phase != PreviewPhase.ready
        ? accent
        : sheetMuted.withValues(alpha: 0.62);
    if (!playing) {
      return _VoiceRowStateGlyph(
        key: ValueKey('voice_row_symbol_${voice.voiceId}'),
        phase: phase,
        color: color,
        size: 19,
      );
    }
    return RepaintBoundary(
      key: ValueKey('voice_row_symbol_${voice.voiceId}'),
      child: TweenAnimationBuilder<double>(
        tween: Tween(end: 0.75 + amplitude.clamp(0.0, 1.0) * 0.55),
        duration: const Duration(milliseconds: 90),
        builder: (_, value, child) =>
            Transform.scale(scaleY: value, child: child),
        child: PlayerIcon(PlayerSymbol.waveform, color: color, size: 20),
      ),
    );
  }
}

/// Restrained 3-dot geometric manage glyph aligned to the shared 24-unit grid.
class _MoreDotsIcon extends StatelessWidget {
  const _MoreDotsIcon({required this.color, this.size = 20});

  final Color color;
  final double size;

  @override
  Widget build(BuildContext context) => CustomPaint(
    size: Size.square(size),
    painter: _MoreDotsPainter(color),
  );
}

class _MoreDotsPainter extends CustomPainter {
  const _MoreDotsPainter(this.color);

  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.save();
    canvas.scale(size.width / 24);
    final paint = Paint()
      ..color = color
      ..style = PaintingStyle.fill;
    for (final x in const [6.2, 12.0, 17.8]) {
      canvas.drawCircle(Offset(x, 12.0), 1.4, paint);
    }
    canvas.restore();
  }

  @override
  bool shouldRepaint(_MoreDotsPainter oldDelegate) =>
      oldDelegate.color != color;
}

/// 1.5px Braun geometric play / stop / retry glyph on the shared 24-unit grid.
class _VoiceRowStateGlyph extends StatelessWidget {
  const _VoiceRowStateGlyph({
    super.key,
    required this.phase,
    required this.color,
    this.size = 19,
  });

  final PreviewPhase phase;
  final Color color;
  final double size;

  @override
  Widget build(BuildContext context) => CustomPaint(
    size: Size.square(size),
    painter: _VoiceRowStateGlyphPainter(phase, color),
  );
}

class _VoiceRowStateGlyphPainter extends CustomPainter {
  const _VoiceRowStateGlyphPainter(this.phase, this.color);

  final PreviewPhase phase;
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.save();
    canvas.scale(size.width / 24);
    final stroke = Paint()
      ..color = color
      ..strokeWidth = 1.5
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;

    switch (phase) {
      case PreviewPhase.queued || PreviewPhase.generating:
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            const Rect.fromLTWH(6.8, 6.8, 10.4, 10.4),
            const Radius.circular(2.2),
          ),
          stroke,
        );
      case PreviewPhase.failed:
        canvas.drawArc(
          Rect.fromCircle(center: const Offset(12.0, 12.0), radius: 6.8),
          -math.pi * 0.15,
          math.pi * 1.55,
          false,
          stroke,
        );
        canvas.drawPath(
          Path()
            ..moveTo(15.2, 5.2)
            ..lineTo(18.1, 8.1)
            ..lineTo(14.0, 8.8),
          stroke,
        );
      default:
        canvas.drawPath(
          Path()
            ..moveTo(8.0, 6.1)
            ..quadraticBezierTo(8.0, 4.9, 9.1, 5.6)
            ..lineTo(17.8, 11.1)
            ..quadraticBezierTo(18.7, 12.0, 17.8, 12.9)
            ..lineTo(9.1, 18.4)
            ..quadraticBezierTo(8.0, 19.1, 8.0, 17.9)
            ..close(),
          stroke,
        );
    }
    canvas.restore();
  }

  @override
  bool shouldRepaint(_VoiceRowStateGlyphPainter oldDelegate) =>
      oldDelegate.phase != phase || oldDelegate.color != color;
}

/// Flat, matte Swiss/Bauhaus geometric medallion avatar unique to each voice.
/// Zero gloss, zero borders — purely composed from each voice's Morandi tones.
class _RoleAvatar extends StatelessWidget {
  const _RoleAvatar({required this.voice, required this.selected});

  final VoiceItem voice;
  final bool selected;

  int _variantIndex() {
    switch (voice.voiceId) {
      case 'natural':
        return 0;
      case 'brisk':
        return 1;
      case 'fast_crisp':
        return 2;
      case 'calm_low':
        return 3;
      case 'warm_gentle':
        return 4;
      default:
        final hash = voice.voiceId.codeUnits.fold<int>(
          19,
          (acc, u) => (acc * 37 + u) & 0x7fffffff,
        );
        const variants = [5, 6, 7, 4, 0, 1, 2, 3];
        return variants[hash % variants.length];
    }
  }

  @override
  Widget build(BuildContext context) {
    return RepaintBoundary(
      child: ClipOval(
        child: SizedBox.square(
          dimension: 36,
          child: CustomPaint(
            painter: _BauhausAvatarPainter(
              surfaceTop: voice.palette.surfaceTop,
              surfaceBottom: voice.palette.surfaceBottom,
              accent: voice.palette.accent,
              ink: voice.palette.ink,
              selected: selected,
              variant: _variantIndex(),
            ),
          ),
        ),
      ),
    );
  }
}

class _BauhausAvatarPainter extends CustomPainter {
  const _BauhausAvatarPainter({
    required this.surfaceTop,
    required this.surfaceBottom,
    required this.accent,
    required this.ink,
    required this.selected,
    required this.variant,
  });

  final Color surfaceTop;
  final Color surfaceBottom;
  final Color accent;
  final Color ink;
  final bool selected;
  final int variant;

  @override
  void paint(Canvas canvas, Size size) {
    final w = size.width;
    final h = size.height;
    final rect = Offset.zero & size;

    // Opaque flat matte Morandi pigments — zero specular gloss, zero alpha bleed.
    final bg = Color.lerp(surfaceBottom, surfaceTop, selected ? 0.52 : 0.36)!;
    final mid = Color.lerp(surfaceTop, accent, selected ? 0.32 : 0.20)!;
    final hi = selected
        ? Color.lerp(accent, ink, 0.22)!
        : Color.lerp(bg, accent, 0.88)!;
    final softInk = Color.lerp(bg, ink, selected ? 0.92 : 0.76)!;

    final bgPaint = Paint()..color = bg;
    final midPaint = Paint()..color = mid;
    final hiPaint = Paint()..color = hi;
    final inkPaint = Paint()..color = softInk;

    canvas.drawRect(rect, bgPaint);

    switch (variant) {
      case 0:
        // Natural — Swiss balanced twin discs (calm equilibrium)
        canvas.drawCircle(Offset(w * 0.28, h * 0.34), w * 0.40, midPaint);
        canvas.drawCircle(Offset(w * 0.74, h * 0.68), w * 0.34, hiPaint);
      case 1:
        // Brisk — Ascending Bauhaus kinetic arcs
        canvas.drawCircle(Offset(w * 0.88, h * 0.88), w * 0.78, midPaint);
        canvas.drawCircle(Offset(w * 0.94, h * 0.94), w * 0.50, hiPaint);
        canvas.drawCircle(Offset(w * 0.28, h * 0.28), w * 0.12, inkPaint);
      case 2:
        // Fast & Crisp — Braun precision acoustic pill bars
        canvas.drawRect(Rect.fromLTWH(0, h * 0.64, w, h * 0.36), midPaint);
        for (final (cx, barH, p) in [
          (0.30, 0.34, hiPaint),
          (0.50, 0.54, inkPaint),
          (0.70, 0.42, hiPaint),
        ]) {
          canvas.drawRRect(
            RRect.fromRectAndRadius(
              Rect.fromCenter(
                center: Offset(w * cx, h * 0.50),
                width: w * 0.13,
                height: h * barH,
              ),
              Radius.circular(w * 0.065),
            ),
            p,
          );
        }
      case 3:
        // Calm & Deep — Low horizon block with poised half-moon
        canvas.drawRect(Rect.fromLTWH(0, h * 0.56, w, h * 0.44), midPaint);
        canvas.drawArc(
          Rect.fromCircle(center: Offset(w * 0.50, h * 0.56), radius: w * 0.28),
          math.pi,
          math.pi,
          true,
          hiPaint,
        );
      case 4:
        // Warm & Gentle — Nested architectural sanctuary arches
        canvas.drawArc(
          Rect.fromCircle(center: Offset(w * 0.50, h * 0.86), radius: w * 0.56),
          math.pi,
          math.pi,
          true,
          midPaint,
        );
        canvas.drawArc(
          Rect.fromCircle(center: Offset(w * 0.50, h * 0.86), radius: w * 0.34),
          math.pi,
          math.pi,
          true,
          hiPaint,
        );
        canvas.drawRect(Rect.fromLTWH(0, h * 0.85, w, h * 0.16), midPaint);
      case 5:
        // Night / Custom — Flat Swiss crescent (overdraw cutout, zero path ops) & horizon
        canvas.drawCircle(Offset(w * 0.48, h * 0.42), w * 0.26, hiPaint);
        canvas.drawCircle(Offset(w * 0.60, h * 0.35), w * 0.23, bgPaint);
        canvas.drawRect(Rect.fromLTWH(0, h * 0.68, w, h * 0.32), midPaint);
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            Rect.fromCenter(
              center: Offset(w * 0.50, h * 0.79),
              width: w * 0.42,
              height: h * 0.065,
            ),
            Radius.circular(h * 0.035),
          ),
          inkPaint,
        );
      case 6:
        // Dawn / Custom — Floating sun disc over sweeping Morandi hill
        canvas.drawCircle(Offset(w * 0.36, h * 0.96), w * 0.56, midPaint);
        canvas.drawCircle(Offset(w * 0.68, h * 0.34), w * 0.17, hiPaint);
      default:
        // Studio / Custom — Braun speaker-grille dot matrix motif
        canvas.drawRect(Rect.fromLTWH(w * 0.50, 0, w * 0.50, h), midPaint);
        for (var row = 0; row < 3; row++) {
          for (var col = 0; col < 3; col++) {
            final x = w * (0.28 + col * 0.22);
            final y = h * (0.28 + row * 0.22);
            final isDiagonal = row == col;
            canvas.drawCircle(
              Offset(x, y),
              w * (isDiagonal ? 0.072 : 0.048),
              isDiagonal ? hiPaint : inkPaint,
            );
          }
        }
    }
  }

  @override
  bool shouldRepaint(_BauhausAvatarPainter old) =>
      old.surfaceTop != surfaceTop ||
      old.surfaceBottom != surfaceBottom ||
      old.accent != accent ||
      old.ink != ink ||
      old.selected != selected ||
      old.variant != variant;
}
