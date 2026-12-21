import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import '../models/reading_setup.dart';
import '../theme/morandi_palettes.dart';
import 'sheet_container.dart';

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
        return SheetContainer(
          tint: palette.surfaceFlat,
          title: s.voiceSettingsTitle,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (onSelectLanguage != null) ...[
                _LanguageSwitcherBar(
                  selected: activeLang,
                  accent: accent,
                  onSelect: onSelectLanguage,
                ),
                const SizedBox(height: 14),
              ],
              if (systemTtsEligible) ...[
                Material(
                  color: accent.withValues(alpha: 0.10),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(18),
                    side: BorderSide(
                      color: accent.withValues(alpha: 0.16),
                      width: 0.8,
                    ),
                  ),
                  child: InkWell(
                    borderRadius: BorderRadius.circular(18),
                    onTap: () =>
                        Navigator.pop(sheetCtx, ReadingSettingsAction.system),
                    child: Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 16,
                        vertical: 16,
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            children: [
                              Expanded(
                                child: Text(
                                  s.systemTtsEngineTitle,
                                  style: TextStyle(
                                    color: palette.ink,
                                    fontSize: 16,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                              ),
                              const SizedBox(width: 8),
                              if (setup.enabled == true) ...[
                                Icon(
                                  Icons.check_rounded,
                                  size: 17,
                                  color: accent,
                                ),
                                const SizedBox(width: 4),
                              ],
                              Text(
                                switch (setup.enabled) {
                                  true => s.systemTtsEnabledShort,
                                  false => s.systemTtsSelectAction,
                                  null => s.systemTtsRecheckAction,
                                },
                                style: TextStyle(
                                  color: accent,
                                  fontSize: 13,
                                  fontWeight: FontWeight.w500,
                                ),
                              ),
                              const SizedBox(width: 3),
                              Icon(
                                Icons.chevron_right_rounded,
                                size: 18,
                                color: accent,
                              ),
                            ],
                          ),
                          const SizedBox(height: 6),
                          Text(
                            switch (setup.enabled) {
                              true => s.systemTtsSubtitleEnabled,
                              false => s.systemTtsSubtitleDisabled,
                              null => s.systemTtsSubtitleUnknown,
                            },
                            style: TextStyle(
                              color: palette.inkSecondary,
                              fontSize: 13,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 4),
                Align(
                  alignment: Alignment.centerLeft,
                  child: TextButton.icon(
                    onPressed: () =>
                        Navigator.pop(sheetCtx, ReadingSettingsAction.guide),
                    style: TextButton.styleFrom(
                      foregroundColor: accent,
                      padding: const EdgeInsets.fromLTRB(4, 8, 10, 8),
                      minimumSize: const Size(48, 38),
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    ),
                    icon: const Icon(Icons.help_outline_rounded, size: 16),
                    label: Text(s.viewSetupSteps),
                  ),
                ),
                Divider(
                  height: 24,
                  thickness: 0.8,
                  color: sheetInk.withValues(alpha: 0.09),
                ),
                Padding(
                  padding: const EdgeInsets.only(left: 2, bottom: 10),
                  child: Text(
                    s.lockScreenSectionTitle,
                    style: const TextStyle(color: sheetMuted, fontSize: 13),
                  ),
                ),
                _SettingsRow(
                  icon: Icons.battery_charging_full_rounded,
                  title: s.batterySettingsTitle,
                  subtitle: s.batterySettingsSubtitle,
                  accent: accent,
                  onTap: () => openHelp(openBattery),
                ),
                if (setup.autoStart) ...[
                  const SizedBox(height: 10),
                  _SettingsRow(
                    icon: Icons.power_settings_new_rounded,
                    title: s.autoStartTitle,
                    subtitle: s.autoStartSubtitle,
                    accent: accent,
                    onTap: () => openHelp(openAutoStart),
                  ),
                ],
                const SizedBox(height: 10),
              ],
              _SettingsRow(
                key: const Key('settings_models_row'),
                icon: Icons.layers_outlined,
                title: s.settingsModelsTitle,
                subtitle: s.settingsModelsSubtitle,
                accent: accent,
                onTap: () =>
                    Navigator.pop(sheetCtx, ReadingSettingsAction.models),
              ),
              const SizedBox(height: 10),
              _SettingsRow(
                key: const Key('settings_benchmark_row'),
                icon: Icons.speed_rounded,
                title: s.settingsBenchmarkTitle,
                subtitle: s.settingsBenchmarkSubtitle,
                accent: accent,
                onTap: () =>
                    Navigator.pop(sheetCtx, ReadingSettingsAction.benchmark),
              ),
              const SizedBox(height: 10),
              _SettingsRow(
                icon: Icons.monitor_heart_outlined,
                title: s.diagnostics,
                subtitle: s.diagnosticsHint,
                accent: accent,
                onTap: () =>
                    Navigator.pop(sheetCtx, ReadingSettingsAction.diagnostics),
              ),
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
            child: Padding(
              padding: EdgeInsets.symmetric(
                horizontal: compact ? 4 : 6,
                vertical: 8,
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
              color: sheetInk.withValues(alpha: 0.055),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(
                color: sheetInk.withValues(alpha: 0.08),
                width: 0.8,
              ),
            ),
            child: Row(
              children: [
                Tooltip(
                  message: s.languageSectionTitle,
                  child: Padding(
                    padding: const EdgeInsets.only(left: 8, right: 7),
                    child: Icon(
                      Icons.translate_rounded,
                      size: 16,
                      color: sheetMuted.withValues(alpha: 0.88),
                    ),
                  ),
                ),
                Container(
                  width: 0.8,
                  height: useTwoRows ? 44 : 16,
                  margin: const EdgeInsets.only(right: 4),
                  color: sheetInk.withValues(alpha: 0.12),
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

class _SettingsRow extends StatelessWidget {
  const _SettingsRow({
    super.key,
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.accent,
    required this.onTap,
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final Color accent;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Material(
      color: sheetCardBg,
      borderRadius: BorderRadius.circular(15),
      child: InkWell(
        borderRadius: BorderRadius.circular(15),
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 13),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(15),
            border: Border.all(color: sheetInk.withValues(alpha: 0.07)),
          ),
          child: Row(
            children: [
              Container(
                width: 34,
                height: 34,
                decoration: BoxDecoration(
                  color: accent.withValues(alpha: 0.12),
                  borderRadius: BorderRadius.circular(10),
                ),
                alignment: Alignment.center,
                child: Icon(icon, color: accent, size: 20),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      title,
                      style: const TextStyle(
                        color: sheetInk,
                        fontSize: 14.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      subtitle,
                      style: const TextStyle(color: sheetMuted, fontSize: 12),
                    ),
                  ],
                ),
              ),
              Icon(
                Icons.chevron_right_rounded,
                size: 20,
                color: sheetMuted.withValues(alpha: 0.75),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
