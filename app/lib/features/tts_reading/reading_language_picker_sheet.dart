import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/braun_primitives.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/models/language_registry_gen.dart';
import 'reading_language_policy.dart';

/// Scrollable bottom-sheet picker for selecting the active TTS reading language.
///
/// Renders every language reported by the active model (7, 30, or future N)
/// using unified Braun primitives with zero persistent animations.
Future<void> showReadingLanguagePickerSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required List<String> supportedLanguages,
  required String activeLanguageCode,
  required ValueChanged<String> onSelectLanguage,
  AppLanguageController? languageController,
  ValueChanged<BuildContext>? onSheetContext,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      onSheetContext?.call(ctx);
      final sheet = _ReadingLanguagePickerContent(
        palette: palette,
        supportedLanguages: supportedLanguages,
        activeLanguageCode: activeLanguageCode,
        onSelectLanguage: (code) {
          onSelectLanguage(code);
          Navigator.of(ctx).pop();
        },
      );
      return languageController == null
          ? sheet
          : AppLanguageScope(controller: languageController, child: sheet);
    },
  );
}

class _ReadingLanguagePickerContent extends StatelessWidget {
  const _ReadingLanguagePickerContent({
    required this.palette,
    required this.supportedLanguages,
    required this.activeLanguageCode,
    required this.onSelectLanguage,
  });

  final MorandiPalette palette;
  final List<String> supportedLanguages;
  final String activeLanguageCode;
  final ValueChanged<String> onSelectLanguage;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final activeNorm =
        LanguageRegistryGen.canonicalCode(activeLanguageCode) ??
        LanguageRegistryGen.primarySubtag(activeLanguageCode) ??
        activeLanguageCode.trim().toLowerCase();

    return BraunSheetScaffold(
      key: const Key('reading_language_picker_sheet'),
      palette: palette,
      title: s.readingLanguageSheetTitle,
      scrollable: false,
      contentPadding: const EdgeInsets.fromLTRB(20, 8, 20, 0),
      child: Material(
        type: MaterialType.transparency,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Padding(
              padding: const EdgeInsets.only(top: 4, bottom: 10),
              child: Row(
                children: [
                  PlayerIcon(
                    PlayerSymbol.globe,
                    size: 14,
                    color: palette.iconMuted,
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      s.readingLanguageCountSummary(supportedLanguages.length),
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: palette.iconMuted,
                        fontSize: 12.5,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                ],
              ),
            ),
            Divider(height: 1, thickness: 0.8, color: palette.hairline),
            Flexible(
              child: ListView.builder(
                key: const Key('reading_language_list'),
                shrinkWrap: true,
                padding: EdgeInsets.zero,
                itemCount: supportedLanguages.length,
                itemBuilder: (context, index) {
                  final code = supportedLanguages[index];
                  final norm =
                      LanguageRegistryGen.canonicalCode(code) ??
                      LanguageRegistryGen.primarySubtag(code) ??
                      code.trim().toLowerCase();
                  final isSelected = norm == activeNorm;
                  final endonym = readingLanguageEndonym(code);
                  final upperCode = norm.toUpperCase();
                  final trailing = isSelected ? '$upperCode  ✓' : upperCode;

                  return Semantics(
                    selected: isSelected,
                    button: true,
                    child: Stack(
                      children: [
                        BraunEtchedRow(
                          key: ValueKey('reading_language_option_$norm'),
                          palette: palette,
                          title: endonym,
                          trailingText: trailing,
                          isActiveState: isSelected,
                          minHeight: 48,
                          contentPadding: EdgeInsets.fromLTRB(
                            isSelected ? 10 : 0,
                            11,
                            0,
                            11,
                          ),
                          onTap: () {
                            HapticFeedback.selectionClick();
                            onSelectLanguage(norm);
                          },
                        ),
                        if (isSelected)
                          Positioned(
                            left: 0,
                            top: 0,
                            bottom: 0,
                            child: ExcludeSemantics(
                              child: Center(
                                child: Container(
                                  width: 2.5,
                                  height: 18,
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
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}
