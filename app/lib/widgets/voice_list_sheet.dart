import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';
import 'package:flutter/foundation.dart';

import '../l10n/app_strings.dart';
import '../models/voice_models.dart';
import 'player_symbol.dart';
import 'sheet_container.dart';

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
          return SheetContainer(
            tint: state.voice.palette.surfaceFlat,
            title: onCreate == null ? s.selectVoiceTitle : s.selectRoleTitle,
            action: onCreate == null
                ? null
                : TextButton.icon(
                    key: const Key('create_role'),
                    onPressed: onCreate,
                    icon: const Icon(Icons.add_rounded, size: 19),
                    label: Text(s.createRoleAction),
                    style: TextButton.styleFrom(
                      foregroundColor: state.voice.palette.accent,
                    ),
                  ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                for (final custom in [true, false])
                  if (voices.any((v) => (v.style?.custom ?? false) == custom)) ...[
                    if (onCreate != null)
                      Padding(
                        padding: const EdgeInsets.fromLTRB(6, 10, 0, 6),
                        child: Text(
                          custom ? s.myRolesSection : s.builtinStylesSection,
                          style: const TextStyle(fontSize: 13, color: sheetMuted),
                        ),
                      ),
                    for (final voice in voices.where(
                      (v) => (v.style?.custom ?? false) == custom,
                    ))
                      _VoiceSheetRow(
                        voice: voice,
                        selected: voice.voiceId == state.voice.voiceId,
                        phase: voice.voiceId == state.voice.voiceId
                            ? state.phase
                            : PreviewPhase.ready,
                        amplitude: state.amplitude,
                        onTap: () => onTap(voice),
                        onManage: custom && onManage != null
                            ? () => onManage(voice)
                            : null,
                      ),
                    if (custom)
                      Divider(
                        height: 16,
                        color: sheetInk.withValues(alpha: 0.1),
                      ),
                  ],
              ],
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
          child: Text(
            title,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: TextStyle(
              color: selected ? accent : sheetInk,
              fontSize: 15.5,
              fontWeight: selected ? FontWeight.w600 : FontWeight.w400,
            ),
          ),
        ),
        if (phase == PreviewPhase.failed) ...[
          const SizedBox(width: 6),
          Flexible(
            flex: 0,
            child: Text(
              s.retry,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(color: accent, fontSize: 13),
            ),
          ),
        ],
      ],
    );

    return Material(
      key: ValueKey('voice_row_${voice.voiceId}'),
      color: selected ? accent.withValues(alpha: 0.10) : Colors.transparent,
      borderRadius: BorderRadius.circular(18),
      clipBehavior: Clip.antiAlias,
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 56),
        child: onManage == null
            ? Semantics(
                selected: selected,
                button: true,
                hint: hint,
                child: InkWell(
                  onTap: onTap,
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(minHeight: 56),
                    child: Padding(
                      padding: const EdgeInsets.fromLTRB(10, 10, 10, 10),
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
                            padding: const EdgeInsets.fromLTRB(10, 10, 4, 10),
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
                    icon: Icon(
                      Icons.more_horiz_rounded,
                      size: 20,
                      color: sheetMuted.withValues(alpha: 0.78),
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
      ),
    );
  }

  Widget _symbol(Color accent) {
    final color = playing || selected || phase != PreviewPhase.ready
        ? accent
        : sheetMuted.withValues(alpha: 0.62);
    if (!playing) {
      final icon = switch (phase) {
        PreviewPhase.queued || PreviewPhase.generating => Icons.stop_rounded,
        PreviewPhase.failed => Icons.refresh_rounded,
        _ => Icons.play_arrow_rounded,
      };
      return Icon(icon, color: color, size: 22);
    }
    return RepaintBoundary(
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
      case 'zh_narrator_calm':
        return 3;
      case 'warm_gentle':
      case 'zh_story_warm':
        return 4;
      case 'zh_night_soft':
        return 5;
      case 'zh_youth_clear':
        return 6;
      case 'en_narrator_studio':
        return 7;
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
