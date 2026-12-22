import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/sheet_container.dart';

/// Edit a passage or select a preset for audition.
Future<void> showExcerptEditorSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required SamplePassage currentPassage,
  required ValueChanged<SamplePassage> onSelectPassage,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    builder: (ctx) {
      final sheet = _ExcerptEditorSheetContent(
        palette: palette,
        currentPassage: currentPassage,
        onSelectPassage: (p) {
          onSelectPassage(p);
          Navigator.of(ctx).pop();
        },
      );
      return languageController == null
          ? sheet
          : AppLanguageScope(controller: languageController, child: sheet);
    },
  );
}

class _ExcerptEditorSheetContent extends StatefulWidget {
  const _ExcerptEditorSheetContent({
    required this.palette,
    required this.currentPassage,
    required this.onSelectPassage,
  });

  final MorandiPalette palette;
  final SamplePassage currentPassage;
  final ValueChanged<SamplePassage> onSelectPassage;

  @override
  State<_ExcerptEditorSheetContent> createState() =>
      _ExcerptEditorSheetContentState();
}

class _ExcerptEditorSheetContentState
    extends State<_ExcerptEditorSheetContent> {
  late final TextEditingController _controller;

  @override
  void initState() {
    super.initState();
    _controller = TextEditingController(
      text: widget.currentPassage.isCustom
          ? widget.currentPassage.fullText
          : '',
    );
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _submitCustom() {
    final text = _controller.text.trim();
    if (text.isEmpty) return;
    HapticFeedback.lightImpact();
    widget.onSelectPassage(
      SamplePassage.custom(text, title: AppStrings.of(context).customPassageTitle),
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final bottomInset = MediaQuery.of(context).viewInsets.bottom;
    final curated = SamplePassage.curatedForLanguage(
      languageCode: s.languageCode,
    );
    final dividerColor = sheetInk.withValues(alpha: 0.09);
    return Padding(
      padding: EdgeInsets.only(bottom: bottomInset),
      child: SheetContainer(
        tint: widget.palette.surfaceFlat,
        title: s.excerptSheetTitle,
        child: Material(
          type: MaterialType.transparency,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // v4 cardless hairline custom text input area
              Container(
                padding: const EdgeInsets.fromLTRB(14, 12, 12, 10),
                decoration: BoxDecoration(
                  color: Colors.transparent,
                  borderRadius: BorderRadius.circular(10),
                  border: Border.all(
                    color: sheetInk.withValues(alpha: 0.14),
                    width: 0.8,
                  ),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    TextField(
                      key: const Key('custom_audition_text_field'),
                      controller: _controller,
                      maxLines: 3,
                      minLines: 2,
                      style: const TextStyle(
                        color: sheetInk,
                        fontSize: 14.5,
                        height: 1.5,
                      ),
                      decoration: InputDecoration(
                        hintText: s.excerptInputHint,
                        hintStyle: TextStyle(
                          color: sheetMuted.withValues(alpha: 0.72),
                          fontSize: 14,
                        ),
                        border: InputBorder.none,
                        isDense: true,
                        contentPadding: EdgeInsets.zero,
                      ),
                    ),
                    const SizedBox(height: 10),
                    Row(
                      mainAxisAlignment: MainAxisAlignment.end,
                      children: [
                        Flexible(
                          child: FilledButton(
                            key: const Key('audition_custom_text_btn'),
                            onPressed: _submitCustom,
                            style: FilledButton.styleFrom(
                              backgroundColor: widget.palette.accent,
                              foregroundColor: const Color(0xFF282127),
                              minimumSize: const Size(64, 44),
                              tapTargetSize: MaterialTapTargetSize.padded,
                              padding: const EdgeInsets.symmetric(
                                horizontal: 16,
                                vertical: 10,
                              ),
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(10),
                              ),
                              textStyle: TextStyle(
                                fontFamily: DefaultTextStyle.of(context)
                                    .style
                                    .fontFamily,
                                fontSize: 13,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                            child: Text(
                              s.excerptPreviewAction,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 20),
              Padding(
                padding: const EdgeInsets.only(left: 2, bottom: 8),
                child: Text(
                  s.curatedPassagesTitle,
                  style: const TextStyle(
                    color: sheetMuted,
                    fontSize: 12.5,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ),
              Divider(height: 1, thickness: 0.8, color: dividerColor),
              for (final passage in curated) ...[
                _PassageRow(
                  passage: passage,
                  isSelected:
                      !widget.currentPassage.isCustom &&
                      widget.currentPassage.id == passage.id,
                  accent: widget.palette.accent,
                  onTap: () {
                    HapticFeedback.selectionClick();
                    widget.onSelectPassage(passage);
                  },
                ),
                Divider(height: 1, thickness: 0.8, color: dividerColor),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

class _PassageRow extends StatelessWidget {
  const _PassageRow({
    required this.passage,
    required this.isSelected,
    required this.accent,
    required this.onTap,
  });

  final SamplePassage passage;
  final bool isSelected;
  final Color accent;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final preview = passage.lines.length >= 2
        ? (RegExp(r'[，。！？,.!?]$').hasMatch(passage.lines[0]) ||
                  passage.isThai ||
                  passage.isEnglish ||
                  passage.isSpanish
              ? '${passage.lines[0]} ${passage.lines[1]}'
              : '${passage.lines[0]}，${passage.lines[1]}')
        : passage.lines.first;
    final langTag = switch (passage.languageCode) {
      'en' => 'EN',
      'es' => 'ES',
      'th' => 'ไทย',
      _ => '中文',
    };
    return Semantics(
      selected: isSelected,
      button: true,
      child: Material(
        color: isSelected ? accent.withValues(alpha: 0.06) : Colors.transparent,
        child: InkWell(
          onTap: onTap,
          child: Stack(
            children: [
              if (isSelected)
                Positioned(
                  left: 0,
                  top: 0,
                  bottom: 0,
                  child: ExcludeSemantics(
                    child: Center(
                      child: Container(
                        key: ValueKey('passage_active_bar_${passage.id}'),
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
              ConstrainedBox(
                constraints: const BoxConstraints(minHeight: 48),
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(12, 11, 10, 11),
                  child: Row(
                    children: [
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Row(
                              children: [
                                Flexible(
                                  child: Text(
                                    passage.title,
                                    maxLines: 2,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      color: isSelected ? accent : sheetInk,
                                      fontSize: 14.5,
                                      fontWeight: isSelected
                                          ? FontWeight.w600
                                          : FontWeight.w500,
                                    ),
                                  ),
                                ),
                                const SizedBox(width: 6),
                                Container(
                                  key: ValueKey('passage_lang_${passage.id}'),
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 5,
                                    vertical: 1.5,
                                  ),
                                  decoration: BoxDecoration(
                                    borderRadius: BorderRadius.circular(4),
                                    border: Border.all(
                                      color: (isSelected ? accent : sheetMuted)
                                          .withValues(alpha: 0.35),
                                      width: 0.8,
                                    ),
                                  ),
                                  child: Text(
                                    langTag,
                                    maxLines: 1,
                                    style: TextStyle(
                                      color: isSelected ? accent : sheetMuted,
                                      fontSize: 10.5,
                                      fontWeight: FontWeight.w500,
                                      height: 1.2,
                                    ),
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 2),
                            Text(
                              preview,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: const TextStyle(
                                color: sheetMuted,
                                fontSize: 12.5,
                              ),
                            ),
                          ],
                        ),
                      ),
                      if (isSelected) ...[
                        const SizedBox(width: 10),
                        _HairlineCheckIcon(
                          key: ValueKey('passage_check_${passage.id}'),
                          color: accent,
                          size: 18,
                        ),
                      ],
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// 1.5px Braun geometric checkmark aligned to the shared 24-unit grid.
class _HairlineCheckIcon extends StatelessWidget {
  const _HairlineCheckIcon({
    super.key,
    required this.color,
    this.size = 18,
  });

  final Color color;
  final double size;

  @override
  Widget build(BuildContext context) => CustomPaint(
    size: Size.square(size),
    painter: _HairlineCheckPainter(color),
  );
}

class _HairlineCheckPainter extends CustomPainter {
  const _HairlineCheckPainter(this.color);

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
    canvas.drawPath(
      Path()
        ..moveTo(5.2, 12.6)
        ..lineTo(10.0, 17.4)
        ..lineTo(18.8, 7.2),
      stroke,
    );
    canvas.restore();
  }

  @override
  bool shouldRepaint(_HairlineCheckPainter oldDelegate) =>
      oldDelegate.color != color;
}
