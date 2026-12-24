import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/braun_primitives.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/player_symbol.dart';
import '../../../core/design/sheet_container.dart';
import '../../../core/l10n/app_strings.dart';
import '../player/music_radio_models.dart';
import 'braun_tactile_controls.dart';
import 'fm_station_store.dart';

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

/// Unified Create (`existingStation == null`) or Edit sheet (`19 刻录 FM 电台`).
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
  VoidCallback? onShareStation,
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
        onShareStation: onShareStation,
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
    this.onShareStation,
  });

  final MorandiPalette palette;
  final List<FmStation> allStations;
  final FmStation? existingStation;
  final bool hasBuiltInOverride;
  final double? initialFrequencyMhz;
  final String initialCaption;
  final int initialBpm;
  final int initialPaletteIndex;
  final VoidCallback? onShareStation;

  @override
  State<_FmStationEditorContent> createState() =>
      _FmStationEditorContentState();
}

class _FmStationEditorContentState extends State<_FmStationEditorContent> {
  static const int _maxNameChars = 12;

  late double _freqMhz;
  late int _paletteIndex;
  bool _palettePickedByUser = false;
  late int _bpm;
  late final TextEditingController _nameCtrl;
  late final TextEditingController _captionCtrl;
  late final List<double> _occupiedFreqs;

  bool get _isCreate => widget.existingStation == null;
  bool get _isBuiltInEdit => widget.existingStation?.isBuiltIn == true;
  bool get _canCommit =>
      (!_isCreate || _nameCtrl.text.trim().isNotEmpty) &&
      _captionCtrl.text.trim().isNotEmpty;

  @override
  void initState() {
    super.initState();
    final ex = widget.existingStation;
    _occupiedFreqs = widget.allStations
        .where((s) => ex == null || s.id != ex.id)
        .map((s) => s.frequencyMhz)
        .toList(growable: false);
    _paletteIndex =
        (ex?.paletteIndex ?? widget.initialPaletteIndex).abs() %
        MorandiPalette.allPalettes.length;
    _bpm = (ex?.bpm ?? widget.initialBpm).clamp(60, 160);
    _freqMhz =
        ex?.frequencyMhz ?? _findFreeFreq(widget.initialFrequencyMhz ?? 93.6);
    _nameCtrl = TextEditingController(text: ex?.customName ?? '');
    _captionCtrl = TextEditingController(
      text: ex?.caption ?? widget.initialCaption,
    );
  }

  double _findFreeFreq(double preferred) {
    final base = FmStationStore.snapFrequency(preferred);
    bool taken(double f) => _occupiedFreqs.any((o) => (o - f).abs() < 0.15);
    if (!taken(base)) return base;
    for (var d = 1; d <= 100; d++) {
      final up = FmStationStore.snapFrequency(base + d * 0.2);
      if (up <= FmStationStore.maxFrequencyMhz && !taken(up)) return up;
      final dn = FmStationStore.snapFrequency(base - d * 0.2);
      if (dn >= FmStationStore.minFrequencyMhz && !taken(dn)) return dn;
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
    if (!_canCommit) return;
    HapticFeedback.lightImpact();
    final name = _nameCtrl.text.trim();
    Navigator.of(context).pop(
      FmStationSaved(
        frequencyMhz: _freqMhz,
        name: name.isNotEmpty
            ? name
            : (widget.existingStation?.displayName(s) ?? ''),
        caption: _captionCtrl.text.trim(),
        bpm: _bpm,
        paletteIndex: _paletteIndex,
      ),
    );
  }

  String _paletteName(AppStrings s, int i) => [
    s.radioPaletteDustyRose,
    s.radioPaletteSlateMist,
    s.radioPaletteSageAsh,
    s.radioPaletteOatKhaki,
    s.radioPaletteLilacSmoke,
    s.radioPaletteTerracotta,
    s.radioPaletteCeladonPorcelain,
    s.radioPaletteIndigoInk,
  ][i.abs() % MorandiPalette.allPalettes.length];

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = _palettePickedByUser
        ? MorandiPalette.byIndex(_paletteIndex)
        : widget.palette;
    final canCommit = _canCommit;

    return Padding(
      padding: EdgeInsets.only(bottom: MediaQuery.of(context).viewInsets.bottom),
      child: BraunSheetScaffold(
        key: const Key('fm_station_editor_sheet'),
        palette: pal,
        title: _isCreate ? s.radioStationCreateTitle : s.radioStationEditTitle,
        headerExtra: (!_isCreate && widget.onShareStation != null)
            ? IconButton(
                key: const Key('fm_station_share_btn'),
                tooltip: s.radioSharePosterTooltip,
                onPressed: widget.onShareStation,
                padding: EdgeInsets.zero,
                constraints: const BoxConstraints.tightFor(
                  width: 44,
                  height: 44,
                ),
                icon: PlayerIcon(
                  PlayerSymbol.share,
                  size: 19,
                  color: pal.iconMuted,
                ),
              )
            : null,
        primaryButtonLabel: _isCreate
            ? s.radioStationCommitAction
            : s.radioStationSaveAction,
        primaryButtonKey: const Key('fm_station_commit_btn'),
        primaryEnabled: canCommit,
        onPrimaryPressed: canCommit ? () => _commit(s) : null,
        secondaryLinkLabel:
            (_isBuiltInEdit && widget.hasBuiltInOverride)
                ? s.radioStationRestoreDefault
                : (!_isCreate && !_isBuiltInEdit ? s.radioStationDelete : null),
        secondaryLinkKey:
            (_isBuiltInEdit && widget.hasBuiltInOverride)
                ? const Key('fm_station_restore_btn')
                : (!_isCreate && !_isBuiltInEdit
                      ? const Key('fm_station_delete_btn')
                      : null),
        onSecondaryLink: (_isBuiltInEdit && widget.hasBuiltInOverride)
            ? () => Navigator.of(context).pop(const FmStationRestored())
            : (!_isCreate && !_isBuiltInEdit
                  ? () => Navigator.of(context).pop(const FmStationDeleted())
                  : null),
        child: Material(
          type: MaterialType.transparency,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              BraunSectionLabel(
                palette: pal,
                label: s.radioStationPickFreeFreq,
                trailingActionLabel: 'FM ${_freqMhz.toStringAsFixed(1)} MHz',
                trailingKey: const Key('fm_station_freq_readout'),
                padding: const EdgeInsets.only(top: 2, bottom: 6),
              ),
              if (!_isBuiltInEdit) ...[
                BraunFmRuler(
                  key: const Key('fm_station_free_ruler'),
                  palette: pal,
                  frequencyMhz: _freqMhz,
                  occupiedFrequencies: _occupiedFreqs,
                  onPickFrequency: (f) => setState(() => _freqMhz = f),
                ),
                const SizedBox(height: 4),
                Text(
                  s.radioStationPickFreeFreqHint,
                  style: TextStyle(color: pal.iconMuted, fontSize: 11.5),
                ),
              ],
              const SizedBox(height: 10),
              BraunEtchedField(
                palette: pal,
                fieldKey: const Key('fm_station_name_field'),
                label: s.radioStationNameLabel,
                trailingActionLabel:
                    '${_nameCtrl.text.characters.length}/$_maxNameChars',
                controller: _nameCtrl,
                maxLength: _maxNameChars,
                hintText: widget.existingStation?.displayName(s) ?? '',
                onChanged: (_) => setState(() {}),
              ),
              const SizedBox(height: 12),
              BraunSectionLabel(
                palette: pal,
                label: s.radioStationPaletteLabel,
                trailingActionLabel: _paletteName(s, _paletteIndex),
                padding: const EdgeInsets.only(top: 4, bottom: 4),
              ),
              BraunPaletteDots(
                palette: pal,
                selectedIndex: _paletteIndex,
                onSelect: (i) => setState(() {
                  _paletteIndex = i;
                  _palettePickedByUser = true;
                }),
              ),
              const SizedBox(height: 8),
              BraunEtchedField(
                palette: pal,
                fieldKey: const Key('fm_station_caption_field'),
                label: s.radioStationDescAndBpmLabel,
                trailingActionLabel: '$_bpm BPM',
                controller: _captionCtrl,
                hintText: s.radioTunePromptHint,
                minLines: 2,
                maxLines: 3,
                onChanged: (_) => setState(() {}),
              ),
              if (_isCreate) ...[
                const SizedBox(height: 10),
                Text(
                  s.radioStationCreateFooterHint,
                  style: TextStyle(
                    color: pal.iconMuted,
                    fontSize: 11.5,
                    height: 1.4,
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
