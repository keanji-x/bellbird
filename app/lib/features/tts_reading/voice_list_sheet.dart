import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/braun_primitives.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';

/// Unified voice / role selector sheet (Element 3 + Element 10).
/// Dismissing the sheet leaves playback untouched.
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
          final pal = state.voice.palette;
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
          return BraunSheetScaffold(
            palette: pal,
            title: onCreate == null ? s.selectVoiceTitle : s.selectRoleTitle,
            primaryButtonLabel: onCreate == null ? null : s.createRoleAction,
            primaryButtonKey: onCreate == null ? null : const Key('create_role'),
            onPrimaryPressed: onCreate,
            child: Material(
              type: MaterialType.transparency,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  for (var sIdx = 0; sIdx < sections.length; sIdx++) ...[
                    if (sIdx > 0) const SizedBox(height: 12),
                    if (onCreate != null) ...[
                      BraunSectionLabel(
                        palette: pal,
                        label: sections[sIdx].$1
                            ? s.myRolesSection
                            : s.builtinStylesSection,
                        padding: const EdgeInsets.only(top: 4, bottom: 6),
                      ),
                      Divider(height: 1, thickness: 0.8, color: pal.hairline),
                    ] else if (sIdx == 0)
                      Divider(height: 1, thickness: 0.8, color: pal.hairline),
                    for (final voice in sections[sIdx].$2)
                      _VoiceSheetRow(
                        palette: pal,
                        voice: voice,
                        selected: voice.voiceId == state.voice.voiceId,
                        phase: voice.voiceId == state.voice.voiceId
                            ? state.phase
                            : PreviewPhase.ready,
                        onTap: () => onTap(voice),
                        onManage: sections[sIdx].$1 && onManage != null
                            ? () => onManage(voice)
                            : null,
                      ),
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
    required this.palette,
    required this.voice,
    required this.selected,
    required this.phase,
    required this.onTap,
    this.onManage,
  });

  final MorandiPalette palette;
  final VoiceItem voice;
  final bool selected;
  final PreviewPhase phase;
  final VoidCallback onTap;
  final VoidCallback? onManage;

  bool get _playing => phase == PreviewPhase.playing;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final title = s.voiceTitle(voice);
    final activeState = selected || _playing || phase != PreviewPhase.ready;
    final symbolColor = activeState ? palette.accent : palette.iconMuted;
    final dotColor = voice.palette.accent;
    final hint = switch (phase) {
      PreviewPhase.queued || PreviewPhase.generating => s.cancelPreviewLabel,
      PreviewPhase.failed => s.retry,
      PreviewPhase.playing => s.voiceRowPauseHint,
      _ => selected ? s.voiceRowPlayHint : s.voiceRowSwitchAndPlayHint,
    };

    final leadingAndTitle = Row(
      children: [
        Container(
          width: 8,
          height: 8,
          decoration: BoxDecoration(
            color: dotColor,
            shape: BoxShape.circle,
          ),
        ),
        const SizedBox(width: 12),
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
                  color: activeState ? palette.accent : palette.ink,
                  fontSize: 15.5,
                  fontWeight: selected ? FontWeight.w600 : FontWeight.w500,
                ),
              ),
              if (phase == PreviewPhase.failed)
                Text(
                  s.retry,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(color: palette.accent, fontSize: 12),
                ),
            ],
          ),
        ),
      ],
    );

    final stateGlyph = SizedBox(
      width: 44,
      height: 56,
      child: Center(
        child: _playing
            ? RepaintBoundary(
                key: ValueKey('voice_row_symbol_${voice.voiceId}'),
                child: PlayerIcon(
                  PlayerSymbol.waveform,
                  color: symbolColor,
                  size: 20,
                ),
              )
            : _VoiceRowStateGlyph(
                key: ValueKey('voice_row_symbol_${voice.voiceId}'),
                phase: phase,
                color: symbolColor,
                size: 18,
              ),
      ),
    );

    return Container(
      key: ValueKey('voice_row_${voice.voiceId}'),
      constraints: const BoxConstraints(minHeight: 56),
      decoration: BoxDecoration(
        border: Border(
          bottom: BorderSide(color: palette.hairline, width: 0.8),
        ),
      ),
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
                      color: palette.accent,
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
                  child: Material(
                    color: Colors.transparent,
                    child: InkWell(
                      onTap: onTap,
                      splashColor: palette.ink.withValues(alpha: 0.08),
                      highlightColor: palette.ink.withValues(alpha: 0.05),
                      child: Padding(
                        padding: EdgeInsets.only(left: selected ? 10 : 0),
                        child: Row(
                          children: [
                            Expanded(child: leadingAndTitle),
                            stateGlyph,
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
                        child: Material(
                          color: Colors.transparent,
                          child: InkWell(
                            onTap: onTap,
                            splashColor: palette.ink.withValues(alpha: 0.08),
                            highlightColor: palette.ink.withValues(alpha: 0.05),
                            child: ConstrainedBox(
                              constraints: const BoxConstraints(minHeight: 56),
                              child: Padding(
                                padding: EdgeInsets.only(
                                  left: selected ? 10 : 0,
                                  right: 4,
                                ),
                                child: leadingAndTitle,
                              ),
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
                        color: palette.iconMuted,
                        size: 18,
                      ),
                    ),
                    ExcludeSemantics(
                      child: InkWell(
                        onTap: onTap,
                        child: stateGlyph,
                      ),
                    ),
                  ],
                ),
        ],
      ),
    );
  }
}

/// Restrained 3-dot geometric manage glyph aligned to the shared 24-unit grid.
class _MoreDotsIcon extends StatelessWidget {
  const _MoreDotsIcon({required this.color, this.size = 18});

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
    this.size = 18,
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
