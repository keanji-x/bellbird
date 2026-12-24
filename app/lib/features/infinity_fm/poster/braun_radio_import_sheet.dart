import 'package:material_ui/material_ui.dart';

import '../../../core/design/braun_primitives.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/sheet_container.dart';
import '../../../core/l10n/app_strings.dart';
import '../player/music_radio_models.dart';
import 'braun_punch_codec.dart';

/// User choice from the decoded punch-recipe confirmation sheet.
enum BraunPosterImportAction {
  importAndPlay,
  saveOnly,
}

/// Parses a decoded platform map from `musicPickAndDecodePoster` into a
/// validated [PunchPayload].
PunchPayload? parseDecodedPunchPayload(Map<String, Object?>? map) {
  if (map == null) return null;
  int parseInt(Object? raw, int fallback) =>
      raw is num && raw.isFinite ? raw.toInt() : fallback;
  double parseDouble(Object? raw, double fallback) =>
      raw is num && raw.isFinite ? raw.toDouble() : fallback;

  final freq = parseDouble(map['frequencyMhz'], 95.2).clamp(88.0, 108.0);
  final bpm = parseInt(map['bpm'], 92).clamp(60, 160);
  final paletteIdx = parseInt(
    map['paletteIndex'],
    1,
  ).clamp(0, BraunPunchCodec.maxPaletteIndex);
  final rawStationIdx = parseInt(map['builtinStationIdx'], 255);
  final builtinIdx = (rawStationIdx >= 0 && rawStationIdx <= 6)
      ? rawStationIdx
      : BraunPunchCodec.customStationIdx;
  final usesBuiltinCaption = map['usesBuiltinCaption'] == true;
  if (usesBuiltinCaption && builtinIdx == BraunPunchCodec.customStationIdx) {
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

/// Confirmation sheet shown after optically decoding a Braun radio poster
/// (`24 导入收音机海报`).
Future<BraunPosterImportAction?> showBraunRadioImportSheet({
  required BuildContext context,
  required PunchPayload payload,
  required int tierId,
  required double resolvedFrequencyMhz,
  required bool frequencyRelocated,
  MorandiPalette? palette,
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
        paletteOverride: palette,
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
    this.paletteOverride,
  });

  final PunchPayload payload;
  final int tierId;
  final double resolvedFrequencyMhz;
  final bool frequencyRelocated;
  final MorandiPalette? paletteOverride;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = paletteOverride ?? MorandiPalette.byIndex(payload.paletteIndex);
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

    return BraunSheetScaffold(
      key: const Key('braun_radio_import_sheet'),
      palette: pal,
      title: s.radioImportConfirmTitle,
      primaryButtonLabel: s.radioImportPlayNowAction,
      primaryButtonKey: const Key('radio_import_play_now_btn'),
      onPrimaryPressed: () =>
          Navigator.of(context).pop(BraunPosterImportAction.importAndPlay),
      secondaryLinkLabel: '${s.radioImportSaveOnlyAction} ›',
      secondaryLinkKey: const Key('radio_import_save_only_btn'),
      onSecondaryLink: () =>
          Navigator.of(context).pop(BraunPosterImportAction.saveOnly),
      child: Material(
        type: MaterialType.transparency,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            KeyedSubtree(
              key: const Key('radio_import_freq_label'),
              child: BraunEtchedRow(
                palette: pal,
                leadingDotColor: pal.accent,
                title: frequencyRelocated
                    ? s.radioImportFreqRelocated(origFreq, nextFreq)
                    : s.radioImportFreqAvailable(nextFreq),
                subtitle: s.radioImportTierBadge(
                  tier.id,
                  tier.cols,
                  tier.rows,
                ),
                isActiveState: true,
              ),
            ),
            Container(
              padding: const EdgeInsets.symmetric(vertical: 12),
              decoration: BoxDecoration(
                border: Border(
                  bottom: BorderSide(color: pal.hairline, width: 0.8),
                ),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    displayTitle,
                    key: const Key('radio_import_title'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      color: pal.ink,
                      fontSize: 18,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    metaLine,
                    key: const Key('radio_import_meta_line'),
                    style: TextStyle(
                      color: pal.iconMuted,
                      fontSize: 12.5,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                  if (displayCaption.isNotEmpty) ...[
                    const SizedBox(height: 8),
                    Text(
                      displayCaption,
                      maxLines: 3,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: pal.inkSecondary,
                        fontSize: 13.5,
                        height: 1.48,
                      ),
                    ),
                  ],
                ],
              ),
            ),
            const SizedBox(height: 6),
            KeyedSubtree(
              key: const Key('radio_import_lyrics_preview'),
              child: BraunEtchedField(
                palette: pal,
                label: s.radioImportLyricsLabel,
                readOnly: true,
                readOnlyText: payload.lyrics.isNotEmpty
                    ? payload.lyrics
                    : s.radioImportNoLyricsHint,
                maxLines: 6,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
