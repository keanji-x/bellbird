import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../core/l10n/app_strings.dart';
import '../features/tts_reading/reading_setup.dart';
import '../core/platform/voice_models.dart';
import '../core/design/morandi_palettes.dart';
import '../features/models/model_info_sheet.dart';
import '../core/design/player_symbol.dart';
import '../core/design/sheet_container.dart';

const String kBellbirdDisplayVersion = String.fromEnvironment(
  'BELLBIRD_VERSION',
  defaultValue: 'v0.2.0',
);

enum ReadingSettingsAction { models, benchmark, system, guide, diagnostics }

Future<ReadingSettingsAction?> showReadingSettings({
  required BuildContext context,
  required MorandiPalette palette,
  required ReadingSetup setup,
  required Future<bool> Function() openBattery,
  required Future<bool> Function() openAutoStart,
  bool systemTtsEligible = true,
  EngineStatus? engineStatus,
  AppLanguageController? languageController,
  ValueChanged<AppLanguage>? onSelectLanguage,
}) {
  return showModalBottomSheet<ReadingSettingsAction>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      Widget buildSheet(BuildContext sheetCtx) {
        final s = AppStrings.of(sheetCtx);
        final activeLang =
            AppLanguageScope.maybeOf(sheetCtx)?.preference ??
            languageController?.preference ??
            AppLanguage.system;

        Future<void> openHelp(Future<bool> Function() launch) async {
          if (!await launch() && sheetCtx.mounted) {
            Navigator.pop(sheetCtx);
            ScaffoldMessenger.of(context).showSnackBar(
              SnackBar(content: Text(s.openAppInfoFallbackSnack)),
            );
          }
        }

        final accent = palette.accent;
        final hairline = sheetInk.withValues(alpha: 0.09);
        final modelsSubtitle = (engineStatus != null && engineStatus.ready)
            ? safeModelDisplayLabel(engineStatus, s)
            : s.settingsModelsSubtitle;

        Widget hairlineDivider() =>
            Divider(height: 1, thickness: 0.8, color: hairline);

        return SheetContainer(
          tint: palette.surfaceFlat,
          title: s.voiceSettingsTitle,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // 1. Engine & Compute
              _SectionLabel(s.settingsEngineSectionTitle),
              hairlineDivider(),
              _SettingsRow(
                key: const Key('settings_models_row'),
                symbol: PlayerSymbol.layers,
                title: s.settingsModelsTitle,
                subtitle: modelsSubtitle,
                onTap: () =>
                    Navigator.pop(sheetCtx, ReadingSettingsAction.models),
              ),
              hairlineDivider(),
              _SettingsRow(
                key: const Key('settings_benchmark_row'),
                symbol: PlayerSymbol.gauge,
                title: s.settingsBenchmarkTitle,
                subtitle: s.settingsBenchmarkSubtitle,
                onTap: () =>
                    Navigator.pop(sheetCtx, ReadingSettingsAction.benchmark),
              ),
              hairlineDivider(),
              // 2. System Reading (TTS-eligible engines only)
              if (systemTtsEligible) ...[
                const SizedBox(height: 20),
                _SectionLabel(s.settingsSystemReadingSectionTitle),
                hairlineDivider(),
                _SystemTtsRow(
                  setup: setup,
                  accent: accent,
                  onTap: () =>
                      Navigator.pop(sheetCtx, ReadingSettingsAction.system),
                  onOpenGuide: () =>
                      Navigator.pop(sheetCtx, ReadingSettingsAction.guide),
                ),
                hairlineDivider(),
                _SettingsRow(
                  symbol: PlayerSymbol.battery,
                  title: s.batterySettingsTitle,
                  subtitle: s.batterySettingsSubtitle,
                  onTap: () => openHelp(openBattery),
                ),
                hairlineDivider(),
                if (setup.autoStart) ...[
                  _SettingsRow(
                    symbol: PlayerSymbol.power,
                    title: s.autoStartTitle,
                    subtitle: s.autoStartSubtitle,
                    onTap: () => openHelp(openAutoStart),
                  ),
                  hairlineDivider(),
                ],
              ],
              // 3. General & Support
              const SizedBox(height: 20),
              _SectionLabel(s.settingsGeneralSectionTitle),
              hairlineDivider(),
              _SettingsRow(
                symbol: PlayerSymbol.diagnostics,
                title: s.diagnostics,
                subtitle: s.diagnosticsHint,
                onTap: () =>
                    Navigator.pop(sheetCtx, ReadingSettingsAction.diagnostics),
              ),
              hairlineDivider(),
              if (onSelectLanguage != null) ...[
                const SizedBox(height: 14),
                _LanguageSwitcherBar(
                  selected: activeLang,
                  accent: accent,
                  onSelect: onSelectLanguage,
                ),
              ],
              const SizedBox(height: 18),
              Center(
                child: Text(
                  'Bellbird $kBellbirdDisplayVersion',
                  style: TextStyle(
                    color: sheetMuted.withValues(alpha: 0.72),
                    fontSize: 11.5,
                    letterSpacing: 0.25,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
              ),
            ],
          ),
        );
      }

      if (languageController == null) return buildSheet(ctx);
      return AppLanguageScope(
        controller: languageController,
        child: Builder(builder: buildSheet),
      );
    },
  );
}

/// True only after an explicit tap. Dismissing the sheet never opens Android.
Future<bool?> showReadingGuide({
  required BuildContext context,
  required MorandiPalette palette,
  SettingsDestination? fallback,
  AppLanguageController? languageController,
}) {
  final failed = fallback == SettingsDestination.failed;
  final manual = fallback == SettingsDestination.manual;
  return showModalBottomSheet<bool>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      Widget buildGuide(BuildContext guideCtx) {
        final s = AppStrings.of(guideCtx);
        final steps = [
          if (failed || manual)
            (s.guideStepSearchTitle, s.guideStepSearchDesc)
          else
            (s.guideStepPreferredTitle, s.guideStepPreferredDesc),
          (s.guideStepSelectTitle, s.guideStepSelectDesc),
          (s.guideStepReaderTitle, s.guideStepReaderDesc),
        ];
        return SheetContainer(
          tint: palette.surfaceFlat,
          title: failed
              ? s.guideTitleFailed
              : manual
              ? s.guideTitleManual
              : s.guideTitleDefault,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                failed
                    ? s.guideSubtitleFailed
                    : manual
                    ? s.guideSubtitleManual
                    : s.guideSubtitleDefault,
                style: const TextStyle(color: sheetMuted, fontSize: 14),
              ),
              const SizedBox(height: 14),
              for (final (i, step) in steps.indexed)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 12),
                  child: Row(
                    children: [
                      Container(
                        width: 32,
                        height: 32,
                        alignment: Alignment.center,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: palette.accent.withValues(alpha: 0.12),
                        ),
                        child: Text(
                          '${i + 1}',
                          style: TextStyle(
                            color: palette.accent,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ),
                      const SizedBox(width: 15),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              step.$1,
                              style: const TextStyle(
                                color: sheetInk,
                                fontSize: 16,
                                fontWeight: FontWeight.w500,
                              ),
                            ),
                            const SizedBox(height: 3),
                            Text(
                              step.$2,
                              style: const TextStyle(
                                color: sheetMuted,
                                fontSize: 12.5,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
              const SizedBox(height: 18),
              FilledButton(
                key: const Key('launch_reading_settings'),
                style: FilledButton.styleFrom(
                  foregroundColor: palette.surfaceBottom,
                  backgroundColor: palette.accent,
                  minimumSize: const Size.fromHeight(50),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(16),
                  ),
                ),
                onPressed: () => Navigator.pop(guideCtx, true),
                child: Text(
                  failed
                      ? s.retry
                      : manual
                      ? s.guideActionManual
                      : s.guideActionDefault,
                ),
              ),
            ],
          ),
        );
      }

      if (languageController == null) return buildGuide(ctx);
      return AppLanguageScope(
        controller: languageController,
        child: Builder(builder: buildGuide),
      );
    },
  );
}

class _LanguageSwitcherBar extends StatelessWidget {
  const _LanguageSwitcherBar({
    required this.selected,
    required this.accent,
    required this.onSelect,
  });

  final AppLanguage selected;
  final Color accent;
  final ValueChanged<AppLanguage> onSelect;

  Widget _buildOption(
    AppLanguage lang,
    String label,
    String keyName, {
    required bool compact,
  }) {
    final isSelected = selected == lang;
    return Expanded(
      child: Semantics(
        selected: isSelected,
        button: true,
        child: Material(
          color: isSelected
              ? accent.withValues(alpha: 0.18)
              : Colors.transparent,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(10),
            side: isSelected
                ? BorderSide(
                    color: accent.withValues(alpha: 0.30),
                    width: 0.8,
                  )
                : BorderSide.none,
          ),
          child: InkWell(
            key: Key(keyName),
            borderRadius: BorderRadius.circular(10),
            onTap: () {
              if (!isSelected) {
                HapticFeedback.selectionClick();
              }
              onSelect(lang);
            },
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 44),
              child: Padding(
                padding: EdgeInsets.symmetric(
                  horizontal: compact ? 4 : 6,
                  vertical: 6,
                ),
                child: Center(
                  child: FittedBox(
                    fit: BoxFit.scaleDown,
                    child: Text(
                      label,
                      maxLines: 1,
                      style: TextStyle(
                        color: isSelected ? accent : sheetMuted,
                        fontSize: compact ? 12.5 : 13,
                        fontWeight: isSelected
                            ? FontWeight.w600
                            : FontWeight.w400,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final options = [
      (AppLanguage.system, s.languageSystemLabel, 'language_option_system'),
      (AppLanguage.en, 'English', 'language_option_en'),
      (AppLanguage.es, 'Español', 'language_option_es'),
      (AppLanguage.zh, '简体中文', 'language_option_zh'),
    ];
    final scaledFont = MediaQuery.textScalerOf(context).scale(12.5);
    return Semantics(
      label: s.languageSectionTitle,
      container: true,
      child: LayoutBuilder(
        builder: (context, constraints) {
          // Use a crisp 1x4 bar when all four native labels fit comfortably,
          // and switch to a balanced 2x2 tactile grid on narrow/large-text viewports.
          final minSingleRowWidth = 44.0 + 4 * (scaledFont * 4.4 + 10.0);
          final useTwoRows = constraints.maxWidth < minSingleRowWidth;
          return Container(
            key: const Key('language_switcher'),
            padding: const EdgeInsets.all(4),
            decoration: BoxDecoration(
              color: Colors.transparent,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(
                color: sheetInk.withValues(alpha: 0.11),
                width: 0.8,
              ),
            ),
            child: Row(
              children: [
                Tooltip(
                  message: s.languageSectionTitle,
                  child: Padding(
                    padding: const EdgeInsets.only(left: 8, right: 7),
                    child: PlayerIcon(
                      PlayerSymbol.globe,
                      size: 16,
                      color: sheetMuted.withValues(alpha: 0.88),
                    ),
                  ),
                ),
                Container(
                  width: 0.8,
                  height: useTwoRows ? 64 : 20,
                  margin: const EdgeInsets.only(right: 4),
                  color: sheetInk.withValues(alpha: 0.11),
                ),
                if (!useTwoRows)
                  for (final (lang, label, keyName) in options)
                    _buildOption(lang, label, keyName, compact: true)
                else
                  Expanded(
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Row(
                          children: [
                            _buildOption(
                              options[0].$1,
                              options[0].$2,
                              options[0].$3,
                              compact: false,
                            ),
                            const SizedBox(width: 4),
                            _buildOption(
                              options[1].$1,
                              options[1].$2,
                              options[1].$3,
                              compact: false,
                            ),
                          ],
                        ),
                        const SizedBox(height: 4),
                        Row(
                          children: [
                            _buildOption(
                              options[2].$1,
                              options[2].$2,
                              options[2].$3,
                              compact: false,
                            ),
                            const SizedBox(width: 4),
                            _buildOption(
                              options[3].$1,
                              options[3].$2,
                              options[3].$3,
                              compact: false,
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
              ],
            ),
          );
        },
      ),
    );
  }
}

class _SectionLabel extends StatelessWidget {
  const _SectionLabel(this.text);

  final String text;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(left: 2, bottom: 7),
      child: Text(
        text,
        style: TextStyle(
          color: sheetMuted.withValues(alpha: 0.82),
          fontSize: 12,
          fontWeight: FontWeight.w500,
          letterSpacing: 0.25,
        ),
      ),
    );
  }
}

class _SystemTtsRow extends StatelessWidget {
  const _SystemTtsRow({
    required this.setup,
    required this.accent,
    required this.onTap,
    required this.onOpenGuide,
  });

  final ReadingSetup setup;
  final Color accent;
  final VoidCallback onTap;
  final VoidCallback onOpenGuide;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final actionLabel = switch (setup.enabled) {
      true => s.systemTtsEnabledShort,
      false => s.systemTtsSelectAction,
      null => s.systemTtsRecheckAction,
    };
    final subtitle = switch (setup.enabled) {
      true => s.systemTtsSubtitleEnabled,
      false => s.systemTtsSubtitleDisabled,
      null => s.systemTtsSubtitleUnknown,
    };
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Material(
          color: Colors.transparent,
          child: InkWell(
            onTap: onTap,
            child: Padding(
              padding: const EdgeInsets.fromLTRB(2, 13, 2, 10),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Padding(
                    padding: const EdgeInsets.only(top: 1),
                    child: SizedBox(
                      width: 22,
                      child: Center(
                        child: PlayerIcon(
                          PlayerSymbol.broadcast,
                          size: 20,
                          color: setup.enabled == true
                              ? accent
                              : sheetInk.withValues(alpha: 0.84),
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 14),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          crossAxisAlignment: CrossAxisAlignment.center,
                          children: [
                            Expanded(
                              child: Text(
                                s.systemTtsEngineTitle,
                                maxLines: 2,
                                overflow: TextOverflow.ellipsis,
                                style: const TextStyle(
                                  color: sheetInk,
                                  fontSize: 15,
                                  fontWeight: FontWeight.w500,
                                ),
                              ),
                            ),
                            const SizedBox(width: 8),
                            Flexible(
                              flex: 0,
                              child: ConstrainedBox(
                                constraints: const BoxConstraints(
                                  maxWidth: 108,
                                ),
                                child: FittedBox(
                                  fit: BoxFit.scaleDown,
                                  alignment: Alignment.centerRight,
                                  child: Row(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      if (setup.enabled == true) ...[
                                        Icon(
                                          Icons.check_rounded,
                                          size: 15,
                                          color: accent,
                                        ),
                                        const SizedBox(width: 3),
                                      ],
                                      Text(
                                        actionLabel,
                                        maxLines: 1,
                                        style: TextStyle(
                                          color: accent,
                                          fontSize: 13,
                                          fontWeight: FontWeight.w500,
                                        ),
                                      ),
                                      const SizedBox(width: 2),
                                      Icon(
                                        Icons.chevron_right_rounded,
                                        size: 17,
                                        color: accent,
                                      ),
                                    ],
                                  ),
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 3),
                        Text(
                          subtitle,
                          style: const TextStyle(
                            color: sheetMuted,
                            fontSize: 12.5,
                            height: 1.35,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
        Align(
          alignment: Alignment.centerLeft,
          child: Padding(
            padding: const EdgeInsets.only(left: 34, bottom: 2),
            child: TextButton.icon(
              onPressed: onOpenGuide,
              style: TextButton.styleFrom(
                foregroundColor: accent,
                padding: const EdgeInsets.symmetric(horizontal: 4),
                minimumSize: const Size(48, 44),
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              ),
              icon: const Icon(Icons.help_outline_rounded, size: 15),
              label: Text(
                s.viewSetupSteps,
                style: const TextStyle(fontSize: 12.5),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class _SettingsRow extends StatelessWidget {
  const _SettingsRow({
    super.key,
    required this.symbol,
    required this.title,
    required this.subtitle,
    required this.onTap,
  });

  final PlayerSymbol symbol;
  final String title;
  final String subtitle;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 2, vertical: 13),
          child: Row(
            children: [
              SizedBox(
                width: 22,
                child: Center(
                  child: PlayerIcon(
                    symbol,
                    color: sheetInk.withValues(alpha: 0.84),
                    size: 20,
                  ),
                ),
              ),
              const SizedBox(width: 14),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      title,
                      style: const TextStyle(
                        color: sheetInk,
                        fontSize: 15,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      subtitle,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: sheetMuted,
                        fontSize: 12.5,
                        height: 1.32,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 8),
              Icon(
                Icons.chevron_right_rounded,
                size: 19,
                color: sheetMuted.withValues(alpha: 0.65),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
