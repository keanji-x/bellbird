import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../core/design/braun_primitives.dart';
import '../core/design/morandi_palettes.dart';
import '../core/design/player_symbol.dart';
import '../core/design/sheet_container.dart';
import '../core/l10n/app_strings.dart';
import '../core/platform/models/reading_setup.dart';
import '../core/platform/voice_models.dart';
import '../features/models/model_display_label.dart';

const String kBellbirdDisplayVersion = String.fromEnvironment(
  'BELLBIRD_VERSION',
  defaultValue: 'v0.2.0',
);

enum ReadingSettingsAction {
  models,
  benchmark,
  importPoster,
  system,
  guide,
  diagnostics,
}

Future<ReadingSettingsAction?> showReadingSettings({
  required BuildContext context,
  required MorandiPalette palette,
  required ReadingSetup setup,
  required Future<bool> Function() openBattery,
  required Future<bool> Function() openAutoStart,
  bool systemTtsEligible = true,
  bool showImportPoster = false,
  EngineStatus? engineStatus,
  bool hasModelUpdates = false,
  Listenable? modelUpdatesListenable,
  bool Function()? resolveHasModelUpdates,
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

        final modelsSubtitle = (engineStatus != null && engineStatus.ready)
            ? safeModelDisplayLabel(engineStatus, s)
            : s.settingsModelsSubtitle;
        final iconColor = palette.ink.withValues(alpha: 0.84);

        final systemActionLabel = switch (setup.enabled) {
          true => s.systemTtsEnabledShort,
          false => s.systemTtsSelectAction,
          null => s.systemTtsRecheckAction,
        };
        final systemSubtitle = switch (setup.enabled) {
          true => s.systemTtsSubtitleEnabled,
          false => s.systemTtsSubtitleDisabled,
          null => s.systemTtsSubtitleUnknown,
        };

        Widget buildModelsRow() {
          final hasUpdates = resolveHasModelUpdates?.call() ?? hasModelUpdates;
          return BraunEtchedRow(
            key: const Key('settings_models_row'),
            palette: palette,
            leading: PlayerIcon(
              PlayerSymbol.layers,
              color: iconColor,
              size: 20,
            ),
            title: s.settingsModelsTitle,
            subtitle: modelsSubtitle,
            trailingText: hasUpdates ? s.settingsModelsUpdateAvailable : null,
            trailingKey: hasUpdates
                ? const Key('settings_models_update_hint')
                : null,
            isActiveState: hasUpdates,
            showTopBorder: true,
            showChevron: true,
            onTap: () => Navigator.pop(sheetCtx, ReadingSettingsAction.models),
          );
        }

        return BraunSheetScaffold(
          palette: palette,
          title: s.voiceSettingsTitle,
          contentPadding: const EdgeInsets.fromLTRB(20, 8, 20, 8),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // 1. Engine & Compute
              BraunSectionLabel(
                palette: palette,
                label: s.settingsEngineSectionTitle,
                padding: const EdgeInsets.only(top: 6, bottom: 6),
              ),
              if (modelUpdatesListenable != null)
                ListenableBuilder(
                  listenable: modelUpdatesListenable,
                  builder: (_, _) => buildModelsRow(),
                )
              else
                buildModelsRow(),
              BraunEtchedRow(
                key: const Key('settings_benchmark_row'),
                palette: palette,
                leading: PlayerIcon(
                  PlayerSymbol.gauge,
                  color: iconColor,
                  size: 20,
                ),
                title: s.settingsBenchmarkTitle,
                subtitle: s.settingsBenchmarkSubtitle,
                showChevron: true,
                onTap: () =>
                    Navigator.pop(sheetCtx, ReadingSettingsAction.benchmark),
              ),
              if (showImportPoster)
                BraunEtchedRow(
                  key: const Key('settings_import_poster_row'),
                  palette: palette,
                  leading: PlayerIcon(
                    PlayerSymbol.importPoster,
                    color: iconColor,
                    size: 20,
                  ),
                  title: s.settingsImportPosterTitle,
                  subtitle: s.settingsImportPosterSubtitle,
                  showChevron: true,
                  onTap: () => Navigator.pop(
                    sheetCtx,
                    ReadingSettingsAction.importPoster,
                  ),
                ),
              // 2. System Reading (TTS-eligible engines only)
              if (systemTtsEligible) ...[
                const SizedBox(height: 16),
                BraunSectionLabel(
                  palette: palette,
                  label: s.settingsSystemReadingSectionTitle,
                  padding: const EdgeInsets.only(top: 4, bottom: 6),
                ),
                Container(
                  decoration: BoxDecoration(
                    border: Border(
                      top: BorderSide(color: palette.hairline, width: 0.8),
                      bottom: BorderSide(color: palette.hairline, width: 0.8),
                    ),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      BraunEtchedRow(
                        palette: palette,
                        leading: PlayerIcon(
                          PlayerSymbol.broadcast,
                          size: 20,
                          color: setup.enabled == true
                              ? palette.accent
                              : iconColor,
                        ),
                        title: s.systemTtsEngineTitle,
                        subtitle: systemSubtitle,
                        trailingText: systemActionLabel,
                        isActiveState: setup.enabled == true,
                        showChevron: true,
                        showBottomBorder: false,
                        contentPadding: const EdgeInsets.fromLTRB(0, 12, 0, 6),
                        onTap: () => Navigator.pop(
                          sheetCtx,
                          ReadingSettingsAction.system,
                        ),
                      ),
                      Align(
                        alignment: Alignment.centerLeft,
                        child: Padding(
                          padding: const EdgeInsets.only(left: 32, bottom: 4),
                          child: TextButton.icon(
                            onPressed: () => Navigator.pop(
                              sheetCtx,
                              ReadingSettingsAction.guide,
                            ),
                            style: TextButton.styleFrom(
                              foregroundColor: palette.iconMuted,
                              padding: const EdgeInsets.symmetric(
                                horizontal: 4,
                              ),
                              minimumSize: const Size(48, 44),
                              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                            ),
                            icon: const Icon(
                              Icons.help_outline_rounded,
                              size: 15,
                            ),
                            label: Text(
                              s.viewSetupSteps,
                              style: const TextStyle(
                                fontSize: 12.5,
                                decoration: TextDecoration.none,
                              ),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
                BraunEtchedRow(
                  palette: palette,
                  leading: PlayerIcon(
                    PlayerSymbol.battery,
                    color: iconColor,
                    size: 20,
                  ),
                  title: s.batterySettingsTitle,
                  subtitle: s.batterySettingsSubtitle,
                  showChevron: true,
                  onTap: () => openHelp(openBattery),
                ),
                if (setup.autoStart)
                  BraunEtchedRow(
                    palette: palette,
                    leading: PlayerIcon(
                      PlayerSymbol.power,
                      color: iconColor,
                      size: 20,
                    ),
                    title: s.autoStartTitle,
                    subtitle: s.autoStartSubtitle,
                    showChevron: true,
                    onTap: () => openHelp(openAutoStart),
                  ),
              ],
              // 3. General & Support
              const SizedBox(height: 16),
              BraunSectionLabel(
                palette: palette,
                label: s.settingsGeneralSectionTitle,
                padding: const EdgeInsets.only(top: 4, bottom: 6),
              ),
              BraunEtchedRow(
                palette: palette,
                leading: PlayerIcon(
                  PlayerSymbol.diagnostics,
                  color: iconColor,
                  size: 20,
                ),
                title: s.diagnostics,
                subtitle: s.diagnosticsHint,
                showTopBorder: true,
                showChevron: true,
                onTap: () =>
                    Navigator.pop(sheetCtx, ReadingSettingsAction.diagnostics),
              ),
              if (onSelectLanguage != null)
                BraunEtchedRow(
                  key: const Key('language_switcher'),
                  palette: palette,
                  leading: PlayerIcon(
                    PlayerSymbol.globe,
                    color: iconColor,
                    size: 20,
                  ),
                  title: s.languageSectionTitle,
                  subtitle: _languageDisplayLabel(activeLang, s),
                  showChevron: true,
                  onTap: () => _showLanguagePickerSheet(
                    context: sheetCtx,
                    palette: palette,
                    selected: activeLang,
                    languageController: languageController,
                    onSelect: onSelectLanguage,
                  ),
                ),
              const SizedBox(height: 18),
              Center(
                child: Text(
                  'bellbird $kBellbirdDisplayVersion',
                  style: TextStyle(
                    color: palette.iconMuted,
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
        return BraunSheetScaffold(
          palette: palette,
          title: failed
              ? s.guideTitleFailed
              : manual
              ? s.guideTitleManual
              : s.guideTitleDefault,
          primaryButtonKey: const Key('launch_reading_settings'),
          primaryButtonLabel: failed
              ? s.retry
              : manual
              ? s.guideActionManual
              : s.guideActionDefault,
          onPrimaryPressed: () => Navigator.pop(guideCtx, true),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                failed
                    ? s.guideSubtitleFailed
                    : manual
                    ? s.guideSubtitleManual
                    : s.guideSubtitleDefault,
                style: TextStyle(color: palette.inkSecondary, fontSize: 14),
              ),
              const SizedBox(height: 14),
              for (final (i, step) in steps.indexed)
                BraunEtchedRow(
                  palette: palette,
                  leading: Container(
                    width: 24,
                    height: 24,
                    alignment: Alignment.center,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: palette.accent.withValues(alpha: 0.14),
                    ),
                    child: Text(
                      '${i + 1}',
                      style: TextStyle(
                        color: palette.accent,
                        fontSize: 12.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  title: step.$1,
                  subtitle: step.$2,
                  showTopBorder: i == 0,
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

String _languageDisplayLabel(AppLanguage lang, AppStrings s) =>
    switch (lang) {
      AppLanguage.system => s.languageSystemLabel,
      AppLanguage.en => 'English',
      AppLanguage.es => 'Español',
      AppLanguage.zh => '简体中文',
      AppLanguage.th => 'ไทย',
    };

Future<void> _showLanguagePickerSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required AppLanguage selected,
  required ValueChanged<AppLanguage> onSelect,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      Widget buildPicker(BuildContext pickerCtx) {
        final s = AppStrings.of(pickerCtx);
        final active =
            AppLanguageScope.maybeOf(pickerCtx)?.preference ??
            languageController?.preference ??
            selected;
        final options = [
          (AppLanguage.system, s.languageSystemLabel, 'language_option_system'),
          (AppLanguage.en, 'English', 'language_option_en'),
          (AppLanguage.es, 'Español', 'language_option_es'),
          (AppLanguage.zh, '简体中文', 'language_option_zh'),
          (AppLanguage.th, 'ไทย', 'language_option_th'),
        ];

        return BraunSheetScaffold(
          palette: palette,
          title: s.languageSectionTitle,
          contentPadding: const EdgeInsets.fromLTRB(20, 6, 20, 8),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              for (final (i, (lang, label, keyName)) in options.indexed)
                Semantics(
                  selected: active == lang,
                  button: true,
                  child: BraunEtchedRow(
                    key: Key(keyName),
                    palette: palette,
                    title: label,
                    trailingText: active == lang ? '✓' : null,
                    isActiveState: active == lang,
                    showTopBorder: i == 0,
                    onTap: () {
                      if (active != lang) {
                        HapticFeedback.selectionClick();
                      }
                      onSelect(lang);
                      Navigator.pop(pickerCtx);
                    },
                  ),
                ),
            ],
          ),
        );
      }

      if (languageController == null) return buildPicker(ctx);
      return AppLanguageScope(
        controller: languageController,
        child: Builder(builder: buildPicker),
      );
    },
  );
}
