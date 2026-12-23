import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/morandi_palettes.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import 'braun_tactile_controls.dart';
import 'fm_station_store.dart';
import 'music_radio_models.dart';

/// Compact v4 hairline FM Band Directory showing all 7 official stations and
/// all user-authored custom stations (`◉`). One tap jumps; trailing icon edits.
Future<void> showFmBandDirectorySheet({
  required BuildContext context,
  required MorandiPalette palette,
  required List<FmStation> stations,
  required String activeStationId,
  required ValueChanged<FmStation> onSelect,
  required ValueChanged<FmStation> onEdit,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<void>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      final s = AppStrings.of(ctx);
      final hairline = sheetInk.withValues(alpha: 0.12);
      final content = SheetContainer(
        key: const Key('fm_band_directory_sheet'),
        tint: palette.surfaceFlat,
        title: s.radioBandDirectoryTitle,
        child: Material(
          type: MaterialType.transparency,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              for (int i = 0; i < stations.length; i++) ...[
                if (i > 0) Divider(height: 1, thickness: 0.7, color: hairline),
                _BandStationRow(
                  station: stations[i],
                  active: stations[i].id == activeStationId,
                  accent: palette.accent,
                  onTap: () {
                    HapticFeedback.selectionClick();
                    Navigator.of(ctx).pop();
                    onSelect(stations[i]);
                  },
                  onEdit: () {
                    HapticFeedback.selectionClick();
                    Navigator.of(ctx).pop();
                    onEdit(stations[i]);
                  },
                ),
              ],
            ],
          ),
        ),
      );
      return languageController == null
          ? content
          : AppLanguageScope(controller: languageController, child: content);
    },
  );
}

class _BandStationRow extends StatelessWidget {
  const _BandStationRow({
    required this.station,
    required this.active,
    required this.accent,
    required this.onTap,
    required this.onEdit,
  });

  final FmStation station;
  final bool active;
  final Color accent;
  final VoidCallback onTap;
  final VoidCallback onEdit;

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    return Row(
      children: [
        Expanded(
          child: InkWell(
            key: Key('fm_band_station_${station.id}'),
            onTap: onTap,
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 52),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 10),
                child: Row(
                  children: [
                    SizedBox(
                      width: 74,
                      child: FittedBox(
                        fit: BoxFit.scaleDown,
                        alignment: Alignment.centerLeft,
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Text(
                              station.isBuiltIn ? 'FM' : '◉',
                              style: TextStyle(
                                color: active
                                    ? accent
                                    : sheetMuted.withValues(alpha: 0.8),
                                fontSize: station.isBuiltIn ? 10 : 12,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                            const SizedBox(width: 4),
                            Text(
                              station.formattedFrequency,
                              style: TextStyle(
                                color: active ? accent : sheetInk,
                                fontSize: 13.5,
                                fontWeight: FontWeight.w600,
                                fontFeatures: const [FontFeature.tabularFigures()],
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            station.displayName(s),
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: active ? accent : sheetInk,
                              fontSize: 14.5,
                              fontWeight:
                                  active ? FontWeight.w600 : FontWeight.w500,
                            ),
                          ),
                          const SizedBox(height: 1),
                          Text(
                            '${station.bpm} BPM · ${station.isBuiltIn ? s.radioStationBuiltinTag : s.radioStationCustomTag}',
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: const TextStyle(
                              color: sheetMuted,
                              fontSize: 11.5,
                              fontFeatures: [FontFeature.tabularFigures()],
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
        ),
        IconButton(
          key: Key('fm_band_edit_${station.id}'),
          tooltip: s.radioStationEditTitle,
          onPressed: onEdit,
          constraints: const BoxConstraints.tightFor(width: 48, height: 48),
          icon: Icon(
            Icons.tune_rounded,
            size: 18,
            color: sheetMuted.withValues(alpha: 0.8),
          ),
        ),
      ],
    );
  }
}

/// Result emitted by [showFmStationEditorSheet].
sealed class FmStationEditorResult {
  const FmStationEditorResult();
}

final class FmStationSaved extends FmStationEditorResult {
  const FmStationSaved({
    required this.frequencyMhz,
    required this.name,
    required this.caption,
    required this.bpm,
    required this.paletteIndex,
  });

  final double frequencyMhz;
  final String name;
  final String caption;
  final int bpm;
  final int paletteIndex;
}

final class FmStationDeleted extends FmStationEditorResult {
  const FmStationDeleted();
}

final class FmStationRestored extends FmStationEditorResult {
  const FmStationRestored();
}

/// Unified Create (`existingStation == null`) or Edit sheet for both built-in
/// and custom FM stations.
Future<FmStationEditorResult?> showFmStationEditorSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required List<FmStation> allStations,
  FmStation? existingStation,
  bool hasBuiltInOverride = false,
  double? initialFrequencyMhz,
  String initialCaption = '',
  int initialBpm = 92,
  int initialPaletteIndex = 1,
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<FmStationEditorResult>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      final sheet = _FmStationEditorContent(
        palette: palette,
        allStations: allStations,
        existingStation: existingStation,
        hasBuiltInOverride: hasBuiltInOverride,
        initialFrequencyMhz: initialFrequencyMhz,
        initialCaption: initialCaption,
        initialBpm: initialBpm,
        initialPaletteIndex: initialPaletteIndex,
      );
      return languageController == null
          ? sheet
          : AppLanguageScope(controller: languageController, child: sheet);
    },
  );
}

class _FmStationEditorContent extends StatefulWidget {
  const _FmStationEditorContent({
    required this.palette,
    required this.allStations,
    required this.existingStation,
    required this.hasBuiltInOverride,
    required this.initialFrequencyMhz,
    required this.initialCaption,
    required this.initialBpm,
    required this.initialPaletteIndex,
  });

  final MorandiPalette palette;
  final List<FmStation> allStations;
  final FmStation? existingStation;
  final bool hasBuiltInOverride;
  final double? initialFrequencyMhz;
  final String initialCaption;
  final int initialBpm;
  final int initialPaletteIndex;

  @override
  State<_FmStationEditorContent> createState() =>
      _FmStationEditorContentState();
}

class _FmStationEditorContentState extends State<_FmStationEditorContent> {
  static const int _maxNameChars = 12;

  late double _freqMhz;
  late int _paletteIndex;
  late int _bpm;
  late final TextEditingController _nameCtrl;
  late final TextEditingController _captionCtrl;
  late final List<double> _occupiedFreqs;

  bool get _isCreate => widget.existingStation == null;
  bool get _isBuiltInEdit => widget.existingStation?.isBuiltIn == true;

  @override
  void initState() {
    super.initState();
    final ex = widget.existingStation;
    _occupiedFreqs = widget.allStations
        .where((s) => ex == null || s.id != ex.id)
        .map((s) => s.frequencyMhz)
        .toList(growable: false);
    if (ex != null) {
      _freqMhz = ex.frequencyMhz;
      _paletteIndex = ex.paletteIndex;
      _bpm = ex.bpm;
      _nameCtrl = TextEditingController(text: ex.customName ?? '');
      _captionCtrl = TextEditingController(text: ex.caption);
    } else {
      final preferred = widget.initialFrequencyMhz ?? 93.6;
      _freqMhz = _findFreeFreq(preferred);
      _paletteIndex = widget.initialPaletteIndex.abs() % 5;
      _bpm = widget.initialBpm.clamp(60, 160);
      _nameCtrl = TextEditingController();
      _captionCtrl = TextEditingController(text: widget.initialCaption);
    }
  }

  double _findFreeFreq(double preferred) {
    final base = FmStationStore.snapFrequency(preferred);
    bool taken(double f) => _occupiedFreqs.any((o) => (o - f).abs() < 0.15);
    if (!taken(base)) return base;
    for (int d = 1; d <= 100; d++) {
      final up = FmStationStore.snapFrequency(
        base + d * FmStationStore.frequencyStepMhz,
      );
      if (up <= FmStationStore.maxFrequencyMhz && !taken(up)) return up;
      final down = FmStationStore.snapFrequency(
        base - d * FmStationStore.frequencyStepMhz,
      );
      if (down >= FmStationStore.minFrequencyMhz && !taken(down)) return down;
    }
    return base;
  }

  @override
  void dispose() {
    _nameCtrl.dispose();
    _captionCtrl.dispose();
    super.dispose();
  }

  void _commit(AppStrings s) {
    final cleanName = _nameCtrl.text.trim();
    if (_isCreate && cleanName.isEmpty) return;
    HapticFeedback.lightImpact();
    final fallbackName = widget.existingStation?.displayName(s) ?? '';
    Navigator.of(context).pop(
      FmStationSaved(
        frequencyMhz: _freqMhz,
        name: cleanName.isNotEmpty ? cleanName : fallbackName,
        caption: _captionCtrl.text.trim(),
        bpm: _bpm,
        paletteIndex: _paletteIndex,
      ),
    );
  }

  String _paletteName(AppStrings s, int index) => switch (index % 5) {
    0 => s.radioPaletteDustyRose,
    1 => s.radioPaletteSlateMist,
    2 => s.radioPaletteSageAsh,
    3 => s.radioPaletteOatKhaki,
    _ => s.radioPaletteLilacSmoke,
  };

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final hairline = sheetInk.withValues(alpha: 0.14);
    final activePal = MorandiPalette.orderedFallbacks[_paletteIndex % 5];
    final canCommit = !_isCreate || _nameCtrl.text.trim().isNotEmpty;
    final bottomInset = MediaQuery.of(context).viewInsets.bottom;

    return Padding(
      padding: EdgeInsets.only(bottom: bottomInset),
      child: SheetContainer(
        key: const Key('fm_station_editor_sheet'),
        tint: activePal.surfaceFlat,
        title: _isCreate
            ? s.radioStationCreateTitle
            : s.radioStationEditTitle,
        action: TextButton(
          key: const Key('fm_station_commit_btn'),
          onPressed: canCommit ? () => _commit(s) : null,
          child: Text(
            _isCreate ? s.radioStationCommitAction : s.radioStationSaveAction,
            style: TextStyle(
              color: canCommit
                  ? activePal.accent
                  : sheetMuted.withValues(alpha: 0.45),
              fontSize: 14.5,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
        child: Material(
          type: MaterialType.transparency,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Free frequency selector (custom) or fixed readout (built-in)
              Row(
                children: [
                  Expanded(
                    child: Text(
                      s.radioStationPickFreeFreq,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: sheetMuted,
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  Text(
                    'FM ${_freqMhz.toStringAsFixed(1)} MHz',
                    key: const Key('fm_station_freq_readout'),
                    style: TextStyle(
                      color: activePal.accent,
                      fontSize: 13.5,
                      fontWeight: FontWeight.w600,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                ],
              ),
              if (!_isBuiltInEdit) ...[
                const SizedBox(height: 6),
                BraunFmRuler(
                  key: const Key('fm_station_free_ruler'),
                  accent: activePal.accent,
                  frequencyMhz: _freqMhz,
                  occupiedFrequencies: _occupiedFreqs,
                  onPickFrequency: (f) => setState(() => _freqMhz = f),
                ),
                const SizedBox(height: 2),
                Text(
                  s.radioStationPickFreeFreqHint,
                  style: TextStyle(
                    color: sheetMuted.withValues(alpha: 0.72),
                    fontSize: 11.5,
                  ),
                ),
              ],
              const SizedBox(height: 16),
              // Name field with counter
              Row(
                children: [
                  Expanded(
                    child: Text(
                      s.radioStationNameLabel,
                      style: const TextStyle(
                        color: sheetMuted,
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  Text(
                    '${_nameCtrl.text.characters.length}/$_maxNameChars',
                    style: TextStyle(
                      color: sheetMuted.withValues(alpha: 0.72),
                      fontSize: 11.5,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                ],
              ),
              TextField(
                key: const Key('fm_station_name_field'),
                controller: _nameCtrl,
                maxLength: _maxNameChars,
                onChanged: (_) => setState(() {}),
                style: const TextStyle(
                  color: sheetInk,
                  fontSize: 16,
                  fontWeight: FontWeight.w600,
                ),
                decoration: InputDecoration(
                  hintText: widget.existingStation?.displayName(s) ?? '',
                  hintStyle: TextStyle(
                    color: sheetMuted.withValues(alpha: 0.50),
                    fontWeight: FontWeight.w400,
                  ),
                  counterText: '',
                  enabledBorder: UnderlineInputBorder(
                    borderSide: BorderSide(color: hairline, width: 0.9),
                  ),
                  focusedBorder: UnderlineInputBorder(
                    borderSide: BorderSide(color: activePal.accent, width: 1.2),
                  ),
                  isDense: true,
                  contentPadding: const EdgeInsets.symmetric(vertical: 10),
                ),
              ),
              const SizedBox(height: 16),
              // 5 Morandi palette dots
              Row(
                children: [
                  Expanded(
                    child: Text(
                      s.radioStationPaletteLabel,
                      style: const TextStyle(
                        color: sheetMuted,
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  Text(
                    _paletteName(s, _paletteIndex),
                    style: const TextStyle(color: sheetMuted, fontSize: 12),
                  ),
                ],
              ),
              const SizedBox(height: 4),
              BraunPaletteDots(
                selectedIndex: _paletteIndex,
                onSelect: (idx) => setState(() => _paletteIndex = idx),
              ),
              const SizedBox(height: 14),
              // Inherited caption & BPM
              Row(
                children: [
                  Expanded(
                    child: Text(
                      s.radioStationDescAndBpmLabel,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: sheetMuted,
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  Text(
                    '$_bpm BPM',
                    style: const TextStyle(
                      color: sheetMuted,
                      fontSize: 12,
                      fontFeatures: [FontFeature.tabularFigures()],
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(10),
                  border: Border.all(color: hairline, width: 0.8),
                ),
                child: TextField(
                  key: const Key('fm_station_caption_field'),
                  controller: _captionCtrl,
                  minLines: 2,
                  maxLines: 3,
                  style: const TextStyle(color: sheetInk, fontSize: 13.5),
                  decoration: InputDecoration(
                    border: InputBorder.none,
                    isDense: true,
                    hintText: s.radioTunePromptHint,
                    hintStyle: TextStyle(
                      color: sheetMuted.withValues(alpha: 0.55),
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 14),
              if (_isCreate)
                Text(
                  s.radioStationCreateFooterHint,
                  style: TextStyle(
                    color: sheetMuted.withValues(alpha: 0.68),
                    fontSize: 11.5,
                    height: 1.4,
                  ),
                )
              else if (_isBuiltInEdit && widget.hasBuiltInOverride)
                Align(
                  alignment: Alignment.centerLeft,
                  child: TextButton(
                    key: const Key('fm_station_restore_btn'),
                    onPressed: () {
                      HapticFeedback.selectionClick();
                      Navigator.of(context).pop(const FmStationRestored());
                    },
                    child: Text(
                      s.radioStationRestoreDefault,
                      style: TextStyle(color: activePal.accent, fontSize: 13),
                    ),
                  ),
                )
              else if (!_isBuiltInEdit)
                Align(
                  alignment: Alignment.centerLeft,
                  child: TextButton(
                    key: const Key('fm_station_delete_btn'),
                    onPressed: () {
                      HapticFeedback.mediumImpact();
                      Navigator.of(context).pop(const FmStationDeleted());
                    },
                    child: Text(
                      s.radioStationDelete,
                      style: const TextStyle(
                        color: Color(0xFFF3B6A5),
                        fontSize: 13,
                      ),
                    ),
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }
}
