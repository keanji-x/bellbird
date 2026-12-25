import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/braun_primitives.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/models/language_registry_gen.dart';
import '../../core/platform/voice_models.dart';
import 'reading_language_picker_sheet.dart';
import 'reading_language_policy.dart';

/// Edit a passage or select a preset for audition using the unified
/// [BraunSheetScaffold], [BraunEtchedField], and [BraunEtchedRow] primitives.
Future<void> showExcerptEditorSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required SamplePassage currentPassage,
  required ValueChanged<SamplePassage> onSelectPassage,
  AppLanguageController? languageController,
  List<String> supportedLanguages = const [],
  String? activeReadingLanguageCode,
  String? fallbackFromLanguageCode,
  ValueChanged<String>? onSelectReadingLanguage,
  ValueChanged<BuildContext>? onSheetContext,
  ValueChanged<BuildContext>? onNestedLanguagePickerContext,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      onSheetContext?.call(ctx);
      final sheet = _ExcerptEditorSheetContent(
        palette: palette,
        currentPassage: currentPassage,
        languageController: languageController,
        supportedLanguages: supportedLanguages,
        activeReadingLanguageCode: activeReadingLanguageCode,
        fallbackFromLanguageCode: fallbackFromLanguageCode,
        onSelectReadingLanguage: onSelectReadingLanguage,
        onNestedLanguagePickerContext: onNestedLanguagePickerContext,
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
    this.languageController,
    this.supportedLanguages = const [],
    this.activeReadingLanguageCode,
    this.fallbackFromLanguageCode,
    this.onSelectReadingLanguage,
    this.onNestedLanguagePickerContext,
  });

  final MorandiPalette palette;
  final SamplePassage currentPassage;
  final ValueChanged<SamplePassage> onSelectPassage;
  final AppLanguageController? languageController;
  final List<String> supportedLanguages;
  final String? activeReadingLanguageCode;
  final String? fallbackFromLanguageCode;
  final ValueChanged<String>? onSelectReadingLanguage;
  final ValueChanged<BuildContext>? onNestedLanguagePickerContext;

  @override
  State<_ExcerptEditorSheetContent> createState() =>
      _ExcerptEditorSheetContentState();
}

class _ExcerptEditorSheetContentState
    extends State<_ExcerptEditorSheetContent> {
  late final TextEditingController _controller;
  late String? _activeReadingLanguage;
  late String? _fallbackFrom;
  late String? _selectedPassageId;
  bool _lastFieldRtl = false;

  @override
  void initState() {
    super.initState();
    _activeReadingLanguage = widget.activeReadingLanguageCode;
    _fallbackFrom = widget.fallbackFromLanguageCode;
    _selectedPassageId = widget.currentPassage.isCustom
        ? null
        : widget.currentPassage.id;
    _controller = TextEditingController(
      text: widget.currentPassage.isCustom
          ? widget.currentPassage.fullText
          : '',
    );
    _lastFieldRtl = isRtlLanguageOrText(
      _activeReadingLanguage,
      _controller.text.isEmpty ? const [] : [_controller.text],
    );
    _controller.addListener(_onTextChanged);
  }

  @override
  void didUpdateWidget(covariant _ExcerptEditorSheetContent oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.currentPassage.id != widget.currentPassage.id ||
        oldWidget.currentPassage.isCustom != widget.currentPassage.isCustom) {
      _selectedPassageId = widget.currentPassage.isCustom
          ? null
          : widget.currentPassage.id;
    }
    if (oldWidget.activeReadingLanguageCode !=
        widget.activeReadingLanguageCode) {
      _activeReadingLanguage = widget.activeReadingLanguageCode;
      _lastFieldRtl = isRtlLanguageOrText(
        _activeReadingLanguage,
        _controller.text.isEmpty ? const [] : [_controller.text],
      );
    }
    if (oldWidget.fallbackFromLanguageCode != widget.fallbackFromLanguageCode) {
      _fallbackFrom = widget.fallbackFromLanguageCode;
    }
  }

  void _onTextChanged() {
    final nowRtl = isRtlLanguageOrText(
      _activeReadingLanguage,
      _controller.text.isEmpty ? const [] : [_controller.text],
    );
    if (nowRtl != _lastFieldRtl && mounted) {
      setState(() => _lastFieldRtl = nowRtl);
    }
  }

  @override
  void dispose() {
    _controller.removeListener(_onTextChanged);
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

  void _openLanguagePicker(BuildContext context, String currentCode) {
    showReadingLanguagePickerSheet(
      context: context,
      palette: widget.palette,
      supportedLanguages: widget.supportedLanguages,
      activeLanguageCode: currentCode,
      languageController: widget.languageController,
      onSheetContext: widget.onNestedLanguagePickerContext,
      onSelectLanguage: (code) {
        if (!mounted) return;
        final nextSample = SamplePassage.forReadingLanguage(code);
        setState(() {
          _activeReadingLanguage = code;
          _fallbackFrom = null;
          _selectedPassageId = nextSample.hasContent ? nextSample.id : null;
          _lastFieldRtl = isRtlLanguageOrText(
            code,
            _controller.text.isEmpty ? const [] : [_controller.text],
          );
        });
        widget.onSelectReadingLanguage?.call(code);
      },
    );
  }

  List<SamplePassage> _visiblePassages(String activeCode) {
    final base = SamplePassage.curatedForLanguage(languageCode: activeCode);
    if (widget.supportedLanguages.isEmpty) return base;
    final supportedSet = LanguageRegistryGen.normalizeSupportedLanguages(
      widget.supportedLanguages,
    ).toSet();
    final filtered = base.where((p) {
      final pCode =
          LanguageRegistryGen.canonicalCode(p.languageCode) ??
          LanguageRegistryGen.primarySubtag(p.languageCode) ??
          p.languageCode;
      return supportedSet.contains(pCode);
    }).toList();
    final normActive =
        LanguageRegistryGen.canonicalCode(activeCode) ??
        LanguageRegistryGen.primarySubtag(activeCode) ??
        activeCode;
    final hasActiveCurated = filtered.any((p) => p.languageCode == normActive);
    if (!hasActiveCurated && supportedSet.contains(normActive)) {
      final candidate = SamplePassage.forReadingLanguage(normActive);
      if (candidate.hasContent) {
        return [candidate, ...filtered];
      }
    }
    return filtered;
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = widget.palette;
    final bottomInset = MediaQuery.of(context).viewInsets.bottom;
    final hasSupported = widget.supportedLanguages.isNotEmpty;
    final activeCode = _activeReadingLanguage ?? s.languageCode;
    final curated = _visiblePassages(activeCode);
    final activeIsUnlisted =
        hasSupported &&
        !SamplePassage.forReadingLanguage(activeCode).hasContent;
    final fieldIsRtl = isRtlLanguageOrText(
      activeCode,
      _controller.text.isEmpty ? const [] : [_controller.text],
    );

    // Always keep the same Directionality ancestor so toggling RTL/LTR while
    // typing or changing reading language never rebuilds the field or drops focus.
    final Widget inputField = Directionality(
      textDirection: fieldIsRtl ? TextDirection.rtl : Directionality.of(context),
      child: BraunEtchedField(
        palette: pal,
        fieldKey: const Key('custom_audition_text_field'),
        controller: _controller,
        hintText: s.excerptInputHint,
        maxLines: 3,
        minLines: 2,
      ),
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
              if (hasSupported) ...[
                BraunEtchedRow(
                  key: const Key('excerpt_reading_language_row'),
                  palette: pal,
                  leading: PlayerIcon(
                    PlayerSymbol.globe,
                    size: 16,
                    color: pal.iconMuted,
                  ),
                  title: s.readingLanguageSheetTitle,
                  trailingText: readingLanguageEndonym(activeCode),
                  showChevron: true,
                  showBottomBorder: true,
                  onTap: () => _openLanguagePicker(context, activeCode),
                ),
                if (_fallbackFrom != null && _fallbackFrom!.isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.only(top: 6, bottom: 2),
                    child: Text(
                      s.readingLanguageFallbackNotice(
                        readingLanguageEndonym(_fallbackFrom!),
                        readingLanguageEndonym(activeCode),
                      ),
                      key: const Key('excerpt_reading_language_fallback'),
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: pal.iconMuted,
                        fontSize: 12,
                        height: 1.35,
                      ),
                    ),
                  ),
                const SizedBox(height: 8),
              ],
              inputField,
              if (activeIsUnlisted)
                Padding(
                  padding: const EdgeInsets.only(top: 8),
                  child: Text(
                    s.unlistedLanguageCustomHint(
                      readingLanguageEndonym(activeCode),
                    ),
                    key: const Key('excerpt_unlisted_language_hint'),
                    style: TextStyle(
                      color: pal.iconMuted,
                      fontSize: 12.5,
                      height: 1.38,
                    ),
                  ),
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
                  isSelected: _selectedPassageId == passage.id,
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
      'zh' => '中文',
      _ => passage.languageCode.toUpperCase(),
    };
    final isRtl = isRtlLanguageOrText(passage.languageCode, passage.lines);

    Widget row = BraunEtchedRow(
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
    );
    if (isRtl) {
      row = Directionality(textDirection: TextDirection.rtl, child: row);
    }

    return Semantics(
      selected: isSelected,
      button: true,
      child: Stack(
        children: [
          row,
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
