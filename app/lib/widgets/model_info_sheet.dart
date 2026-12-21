import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import '../models/model_capabilities.dart';
import '../models/model_catalog.dart';
import '../models/voice_models.dart';
import '../theme/morandi_palettes.dart';
import 'player_symbol.dart';
import 'sheet_container.dart';

final RegExp _safePackIdPattern = RegExp(r'^[a-z0-9][a-z0-9_-]{0,63}$');
const Set<String> _officialBundledModelNames = {
  'model.qtts',
  'voxcpm2.qtts',
  'voxcpm_1.5.qtts',
};

String _stemOf(String raw, String extension) {
  final normalized = raw.trim().replaceAll('\\', '/');
  final slash = normalized.lastIndexOf('/');
  var base = slash >= 0 ? normalized.substring(slash + 1) : normalized;
  final lowerExt = extension.toLowerCase();
  if (base.toLowerCase().endsWith(lowerExt)) {
    base = base.substring(0, base.length - lowerExt.length);
  }
  return base.trim().toLowerCase();
}

String _catalogDisplayName(ModelCatalogEntry entry, AppStrings s) =>
    entry.isComingSoonMusicPlaceholder ? s.modelCapMusicGen : entry.name;

/// Returns a privacy-safe display label for the active model.
///
/// Official packs resolve against [ModelCatalog.active] for friendly display
/// names. User-imported filenames (`private_files`, `external_files`, or
/// unknown sources) are never surfaced because they may contain personal
/// information.
String safeModelDisplayLabel(EngineStatus status, AppStrings s) {
  final source = status.modelSourceKey.trim();
  if (source.startsWith('bbpack:')) {
    final parts = source.split(':');
    if (parts.length == 3 && _safePackIdPattern.hasMatch(parts[1])) {
      final packId = parts[1];
      final packIdLower = packId.toLowerCase();
      for (final entry in ModelCatalog.active.models) {
        if (entry.id.trim().toLowerCase() == packIdLower) {
          return _catalogDisplayName(entry, s);
        }
        for (final target in entry.targets.values) {
          final targetStem = _stemOf(target.fileName, '.bbpack');
          if (targetStem.isNotEmpty && targetStem == packIdLower) {
            return _catalogDisplayName(entry, s);
          }
        }
      }
      return packId;
    }
    return s.modelInfoLocalModelFallback;
  }
  if (source == 'local_apk') {
    final raw = status.modelName.trim();
    final lastSlash = raw.lastIndexOf('/');
    final lastBackslash = raw.lastIndexOf('\\');
    final cut = lastSlash > lastBackslash ? lastSlash : lastBackslash;
    final base = (cut >= 0 ? raw.substring(cut + 1) : raw).trim();
    if (_officialBundledModelNames.contains(base)) {
      final stem = base.endsWith('.qtts')
          ? base.substring(0, base.length - 5)
          : base;
      final stemLower = stem.toLowerCase();
      for (final entry in ModelCatalog.active.models) {
        if (entry.id.trim().toLowerCase() == stemLower) {
          return _catalogDisplayName(entry, s);
        }
      }
      return stem;
    }
    return s.modelInfoLocalModelFallback;
  }
  return s.modelInfoLocalModelFallback;
}

/// Shows a restrained Morandi summary sheet for single-voice read-only or
/// non-TTS models. Returns `true` when the user asks to switch models.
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

        return SheetContainer(
          key: const Key('model_info_sheet'),
          tint: palette.surfaceFlat,
          title: s.modelInfoTitle,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (!isMusic && !voice.isPlaceholder) ...[
                _InfoRow(
                  label: s.modelInfoActiveVoiceLabel,
                  value: s.voiceTitle(voice),
                ),
                _hairline(),
              ],
              _InfoRow(
                label: s.modelInfoActiveModelLabel,
                valueWidget: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    PlayerIcon(
                      isMusic ? PlayerSymbol.music : PlayerSymbol.broadcast,
                      key: Key(
                        isMusic
                            ? 'model_info_modality_music'
                            : 'model_info_modality_tts',
                      ),
                      size: 14,
                      color: palette.accent,
                    ),
                    const SizedBox(width: 5),
                    Flexible(
                      child: Text(
                        modelDisplay,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        textAlign: TextAlign.right,
                        style: const TextStyle(
                          color: sheetInk,
                          fontSize: 14,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              if (htpActive != null) ...[
                _hairline(),
                _InfoRow(
                  label: s.modelInfoBackendLabel,
                  valueWidget: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      PlayerIcon(
                        htpActive ? PlayerSymbol.npu : PlayerSymbol.cpu,
                        size: 14,
                        color: htpActive ? palette.accent : sheetMuted,
                      ),
                      const SizedBox(width: 5),
                      Text(
                        htpActive ? 'NPU' : 'CPU',
                        style: TextStyle(
                          color: htpActive ? palette.accent : sheetInk,
                          fontSize: 14,
                          fontWeight: FontWeight.w500,
                          letterSpacing: 0.3,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
              _hairline(),
              const SizedBox(height: 6),
              Text(
                note,
                style: const TextStyle(
                  color: sheetMuted,
                  fontSize: 13.5,
                  height: 1.48,
                ),
              ),
              const SizedBox(height: 20),
              FilledButton(
                key: const Key('model_info_switch_model_btn'),
                style: FilledButton.styleFrom(
                  foregroundColor: palette.surfaceBottom,
                  backgroundColor: palette.accent,
                  minimumSize: const Size.fromHeight(50),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(16),
                  ),
                ),
                onPressed: () => Navigator.pop(sheetCtx, true),
                child: Text(
                  s.modelInfoSwitchModelBtn,
                  textAlign: TextAlign.center,
                  style: const TextStyle(
                    fontSize: 15,
                    fontWeight: FontWeight.w600,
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

Widget _hairline() => Divider(
  height: 20,
  thickness: 0.8,
  color: sheetInk.withValues(alpha: 0.09),
);

class _InfoRow extends StatelessWidget {
  const _InfoRow({
    required this.label,
    this.value,
    this.valueWidget,
  });

  final String label;
  final String? value;
  final Widget? valueWidget;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Flexible(
            flex: 2,
            child: Text(
              label,
              style: const TextStyle(
                color: sheetMuted,
                fontSize: 13,
              ),
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            flex: 3,
            child: Align(
              alignment: Alignment.centerRight,
              child:
                  valueWidget ??
                  Text(
                    value ?? '',
                    textAlign: TextAlign.right,
                    style: const TextStyle(
                      color: sheetInk,
                      fontSize: 14,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
            ),
          ),
        ],
      ),
    );
  }
}
