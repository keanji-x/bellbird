import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/braun_primitives.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/voice_models.dart';

/// Edit a passage or select a preset for audition using the unified
/// [BraunSheetScaffold], [BraunEtchedField], and [BraunEtchedRow] primitives.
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
    useSafeArea: true,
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
      SamplePassage.custom(
        text,
        title: AppStrings.of(context).customPassageTitle,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final bottomInset = MediaQuery.of(context).viewInsets.bottom;
    final curated = SamplePassage.curatedForLanguage(
      languageCode: s.languageCode,
    );

    return Padding(
      padding: EdgeInsets.only(bottom: bottomInset),
      child: BraunSheetScaffold(
        palette: pal,
        title: s.excerptSheetTitle,
        primaryButtonLabel: s.excerptPreviewAction,
        primaryButtonKey: const Key('audition_custom_text_btn'),
        onPrimaryPressed: _submitCustom,
        child: Material(
          type: MaterialType.transparency,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              BraunEtchedField(
                palette: pal,
                fieldKey: const Key('custom_audition_text_field'),
                controller: _controller,
                hintText: s.excerptInputHint,
                maxLines: 3,
                minLines: 2,
              ),
              const SizedBox(height: 16),
              BraunSectionLabel(
                palette: pal,
                label: s.curatedPassagesTitle,
                padding: const EdgeInsets.only(top: 4, bottom: 6),
              ),
              Divider(height: 1, thickness: 0.8, color: pal.hairline),
              for (final passage in curated) ...[
                _PassageRow(
                  palette: pal,
                  passage: passage,
                  isSelected:
                      !widget.currentPassage.isCustom &&
                      widget.currentPassage.id == passage.id,
                  onTap: () {
                    HapticFeedback.selectionClick();
                    widget.onSelectPassage(passage);
                  },
                ),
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
    required this.palette,
    required this.passage,
    required this.isSelected,
    required this.onTap,
  });

  final MorandiPalette palette;
  final SamplePassage passage;
  final bool isSelected;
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
      child: Stack(
        children: [
          BraunEtchedRow(
            palette: palette,
            title: passage.title,
            subtitle: preview,
            trailingText: langTag,
            trailingKey: ValueKey('passage_lang_${passage.id}'),
            isActiveState: isSelected,
            contentPadding: EdgeInsets.fromLTRB(
              isSelected ? 10 : 0,
              11,
              0,
              11,
            ),
            onTap: onTap,
          ),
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
                      color: palette.accent,
                      borderRadius: BorderRadius.circular(2),
                    ),
                  ),
                ),
              ),
            ),
        ],
      ),
    );
  }
}
