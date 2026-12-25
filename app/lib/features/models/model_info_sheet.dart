import 'package:material_ui/material_ui.dart';

import '../../core/capabilities/model_capabilities.dart';
import '../../core/design/braun_primitives.dart';
import '../../core/design/morandi_palettes.dart';
import '../../core/design/player_symbol.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import '../../core/platform/models/language_registry_gen.dart';
import '../../core/platform/voice_models.dart';
import 'model_display_label.dart';

export 'model_display_label.dart' show safeModelDisplayLabel;

String _formatModelLanguagesPreview(List<String> codes, {int maxShown = 4}) {
  final endonyms = codes.take(maxShown).map((code) {
    return LanguageRegistryGen.lookup(code)?.endonym ?? code.toUpperCase();
  });
  final joined = endonyms.join(' · ');
  return codes.length > maxShown ? '$joined…' : joined;
}

/// Shows a unified [BraunSheetScaffold] summary sheet for single-voice
/// read-only or non-TTS models. Returns `true` when the user asks to switch
/// models.
Future<bool?> showModelInfoSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required VoiceItem voice,
  required EngineStatus engineStatus,
  required ModelCapabilities capabilities,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<bool>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      Widget buildSheet(BuildContext sheetCtx) {
        final s = AppStrings.of(sheetCtx);
        final isMusic = capabilities.modality == ModelModality.music;
        final modelDisplay = safeModelDisplayLabel(engineStatus, s);
        final htpActive = engineStatus.ready ? engineStatus.htpActive : null;
        final note = isMusic
            ? s.modelInfoMusicNote
            : capabilities.supportsVoiceCloning
            ? s.modelInfoSingleVoiceCloningUnavailableNote
            : s.modelInfoSingleVoiceNote;

        return BraunSheetScaffold(
          key: const Key('model_info_sheet'),
          palette: palette,
          title: s.modelInfoTitle,
          primaryButtonLabel: s.modelInfoSwitchModelBtn,
          primaryButtonKey: const Key('model_info_switch_model_btn'),
          onPrimaryPressed: () => Navigator.pop(sheetCtx, true),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (!isMusic && !voice.isPlaceholder)
                BraunEtchedRow(
                  palette: palette,
                  title: s.modelInfoActiveVoiceLabel,
                  trailingText: s.voiceTitle(voice),
                ),
              BraunEtchedRow(
                palette: palette,
                leading: PlayerIcon(
                  isMusic ? PlayerSymbol.music : PlayerSymbol.broadcast,
                  key: Key(
                    isMusic
                        ? 'model_info_modality_music'
                        : 'model_info_modality_tts',
                  ),
                  size: 16,
                  color: palette.accent,
                ),
                title: s.modelInfoActiveModelLabel,
                trailingText: modelDisplay,
              ),
              if (!isMusic && capabilities.hasSupportedLanguages)
                BraunEtchedRow(
                  key: const Key('model_info_languages_row'),
                  palette: palette,
                  leading: PlayerIcon(
                    PlayerSymbol.globe,
                    size: 16,
                    color: palette.accent,
                  ),
                  title: s.modelInfoLanguagesLabel,
                  subtitle: _formatModelLanguagesPreview(
                    capabilities.supportedLanguages,
                  ),
                  trailingText: s.modelLanguageCount(
                    capabilities.supportedLanguages.length,
                  ),
                ),
              if (htpActive != null)
                BraunEtchedRow(
                  palette: palette,
                  leading: PlayerIcon(
                    htpActive ? PlayerSymbol.npu : PlayerSymbol.cpu,
                    size: 16,
                    color: htpActive ? palette.accent : palette.iconMuted,
                  ),
                  title: s.modelInfoBackendLabel,
                  trailingText: htpActive ? 'NPU' : 'CPU',
                  isActiveState: htpActive,
                ),
              const SizedBox(height: 14),
              Text(
                note,
                style: TextStyle(
                  color: palette.iconMuted,
                  fontSize: 13.5,
                  height: 1.48,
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
