import 'package:material_ui/material_ui.dart';

import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/sheet_container.dart';
import '../../../core/l10n/app_strings.dart';
import 'braun_punch_codec.dart';
import '../player/music_radio_models.dart';

/// User choice from the decoded punch-recipe confirmation sheet.
enum BraunPosterImportAction {
  importAndPlay,
  saveOnly,
}

/// Parses a decoded platform map from `musicPickAndDecodePoster` or
/// `musicConsumePendingImportedPoster` into a validated [PunchPayload].
PunchPayload? parseDecodedPunchPayload(Map<String, Object?>? map) {
  if (map == null) return null;
  int parseInt(Object? raw, int fallback) =>
      raw is num && raw.isFinite ? raw.toInt() : fallback;
  double parseDouble(Object? raw, double fallback) =>
      raw is num && raw.isFinite ? raw.toDouble() : fallback;

  final freq = parseDouble(map['frequencyMhz'], 95.2).clamp(88.0, 108.0);
  final bpm = parseInt(map['bpm'], 92).clamp(60, 160);
  final paletteIdx = parseInt(map['paletteIndex'], 1).clamp(0, 4);
  final rawStationIdx = parseInt(map['builtinStationIdx'], 255);
  final builtinIdx = (rawStationIdx >= 0 && rawStationIdx <= 6)
      ? rawStationIdx
      : BraunPunchCodec.customStationIdx;
  final usesBuiltinCaption = map['usesBuiltinCaption'] == true;
  if (usesBuiltinCaption &&
      builtinIdx == BraunPunchCodec.customStationIdx) {
    return null;
  }
  final seed = parseInt(map['seed'], 0) & 0xFFFFFFFF;
  return PunchPayload(
    isTrack: map['isTrack'] == true,
    isRolling: map['isRolling'] == true,
    usesBuiltinCaption: usesBuiltinCaption,
    paletteIndex: paletteIdx,
    frequencyMhz: double.parse(freq.toStringAsFixed(1)),
    bpm: bpm,
    builtinStationIdx: builtinIdx,
    seed: seed,
    title: sanitizeFavoriteTitle((map['title'] as String?) ?? ''),
    stationName: sanitizeFavoriteTitle((map['stationName'] as String?) ?? ''),
    caption: ((map['caption'] as String?) ?? '').trim(),
    lyrics: ((map['lyrics'] as String?) ?? '').trim(),
  );
}

/// Confirmation sheet shown after optically decoding a Braun radio poster.
Future<BraunPosterImportAction?> showBraunRadioImportSheet({
  required BuildContext context,
  required PunchPayload payload,
  required int tierId,
  required double resolvedFrequencyMhz,
  required bool frequencyRelocated,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<BraunPosterImportAction>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      final sheet = _BraunRadioImportSheetContent(
        payload: payload,
        tierId: tierId,
        resolvedFrequencyMhz: resolvedFrequencyMhz,
        frequencyRelocated: frequencyRelocated,
      );
      return languageController == null
          ? sheet
          : AppLanguageScope(controller: languageController, child: sheet);
    },
  );
}

class _BraunRadioImportSheetContent extends StatelessWidget {
  const _BraunRadioImportSheetContent({
    required this.payload,
    required this.tierId,
    required this.resolvedFrequencyMhz,
    required this.frequencyRelocated,
  });

  final PunchPayload payload;
  final int tierId;
  final double resolvedFrequencyMhz;
  final bool frequencyRelocated;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = MorandiPalette.orderedFallbacks[payload.paletteIndex % 5];
    final tier = PunchTier.byId(tierId) ?? PunchTier.t0;
    final origFreq = payload.frequencyMhz.toStringAsFixed(1);
    final nextFreq = resolvedFrequencyMhz.toStringAsFixed(1);
    final builtin =
        (payload.builtinStationIdx >= 0 && payload.builtinStationIdx <= 6)
        ? FmStation.defaultStations[payload.builtinStationIdx]
        : null;
    final displayTitle = payload.title.isNotEmpty
        ? payload.title
        : (payload.stationName.isNotEmpty
              ? payload.stationName
              : (builtin?.displayName(s) ?? 'FM $nextFreq'));
    final displayCaption = payload.caption.isNotEmpty
        ? payload.caption
        : (builtin?.caption ?? '');
    final metaLine = payload.isTrack
        ? '${payload.bpm} BPM · SEED #${payload.seed}'
            '${payload.isRolling ? ' · ∞ ROLLING' : ''}'
        : '${payload.bpm} BPM${payload.isRolling ? ' · ∞ ROLLING' : ''}';

    return SheetContainer(
      key: const Key('braun_radio_import_sheet'),
      tint: pal.surfaceFlat,
      title: s.radioImportConfirmTitle,
      action: Text(
        s.radioImportTierBadge(tier.id, tier.cols, tier.rows),
        style: TextStyle(
          color: sheetMuted.withValues(alpha: 0.78),
          fontSize: 11,
          fontFeatures: const [FontFeature.tabularFigures()],
        ),
      ),
      child: Material(
        type: MaterialType.transparency,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                Container(
                  width: 9,
                  height: 9,
                  decoration: BoxDecoration(
                    color: pal.accent,
                    shape: BoxShape.circle,
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    frequencyRelocated
                        ? s.radioImportFreqRelocated(origFreq, nextFreq)
                        : s.radioImportFreqAvailable(nextFreq),
                    key: const Key('radio_import_freq_label'),
                    style: TextStyle(
                      color: pal.accent,
                      fontSize: 12.5,
                      fontWeight: FontWeight.w600,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            Text(
              displayTitle,
              key: const Key('radio_import_title'),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(
                color: sheetInk,
                fontSize: 20,
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: 4),
            Text(
              metaLine,
              key: const Key('radio_import_meta_line'),
              style: const TextStyle(
                color: sheetMuted,
                fontSize: 12,
                fontFeatures: [FontFeature.tabularFigures()],
              ),
            ),
            if (displayCaption.isNotEmpty) ...[
              const SizedBox(height: 10),
              Text(
                displayCaption,
                maxLines: 3,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  color: sheetInk.withValues(alpha: 0.85),
                  fontSize: 13,
                  height: 1.45,
                ),
              ),
            ],
            const SizedBox(height: 12),
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: Colors.black.withValues(alpha: 0.2),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(
                  color: Colors.white.withValues(alpha: 0.1),
                  width: 0.7,
                ),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    s.radioImportLyricsLabel,
                    style: TextStyle(
                      color: sheetMuted.withValues(alpha: 0.82),
                      fontSize: 11.5,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 6),
                  Text(
                    payload.lyrics.isNotEmpty
                        ? payload.lyrics
                        : s.radioImportNoLyricsHint,
                    key: const Key('radio_import_lyrics_preview'),
                    maxLines: 6,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      color: payload.lyrics.isNotEmpty
                          ? sheetInk.withValues(alpha: 0.9)
                          : sheetMuted.withValues(alpha: 0.72),
                      fontSize: 13,
                      height: 1.5,
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 16),
            FilledButton(
              key: const Key('radio_import_play_now_btn'),
              onPressed: () =>
                  Navigator.of(context).pop(BraunPosterImportAction.importAndPlay),
              style: FilledButton.styleFrom(
                backgroundColor: pal.accent,
                foregroundColor: const Color(0xFF14181C),
                minimumSize: const Size.fromHeight(48),
              ),
              child: Text(
                s.radioImportPlayNowAction,
                style: const TextStyle(fontWeight: FontWeight.w600),
              ),
            ),
            const SizedBox(height: 8),
            OutlinedButton(
              key: const Key('radio_import_save_only_btn'),
              onPressed: () =>
                  Navigator.of(context).pop(BraunPosterImportAction.saveOnly),
              style: OutlinedButton.styleFrom(
                foregroundColor: sheetInk,
                side: BorderSide(color: Colors.white.withValues(alpha: 0.2)),
                minimumSize: const Size.fromHeight(46),
              ),
              child: Text(s.radioImportSaveOnlyAction),
            ),
          ],
        ),
      ),
    );
  }
}
