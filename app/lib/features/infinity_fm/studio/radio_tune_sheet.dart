import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/player_symbol.dart';
import '../../../core/design/sheet_container.dart';
import '../../../core/l10n/app_strings.dart';
import 'braun_tactile_controls.dart';
import 'fm_station_sheets.dart';
import 'fm_station_store.dart';
import 'lyric_stationery_sheet.dart';
import 'lyrics_notebook.dart';
import '../player/music_radio_models.dart';

/// Callback bundle connecting the Composer sheet to [MusicRadioController].
class RadioComposerHooks {
  const RadioComposerHooks({
    this.stations = FmStation.defaultStations,
    this.hasBuiltInOverride,
    this.lyricsNotebook = LyricDraft.builtInSamples,
    this.probeRecords = const {},
    this.onCreateStation,
    this.onSaveStationEdit,
    this.onRestoreBuiltInStation,
    this.onDeleteCustomStation,
    this.onSaveLyricDraft,
    this.onProbeRenderMode,
    this.onImportPoster,
    this.onShareStation,
  });

  final List<FmStation> stations;
  final bool Function(String id)? hasBuiltInOverride;
  final List<LyricDraft> lyricsNotebook;
  final Map<MusicRenderMode, MusicQualityProbeRecord> probeRecords;
  final Future<FmStation?> Function(
    FmStationSaved data,
    int paletteIndex,
    String keyscale,
    String timesignature,
  )? onCreateStation;
  final Future<FmStation?> Function(String id, FmStationSaved data)?
  onSaveStationEdit;
  final Future<bool> Function(String id)? onRestoreBuiltInStation;
  final Future<bool> Function(String id)? onDeleteCustomStation;
  final Future<LyricDraft?> Function({
    String? id,
    required String title,
    required String rawLyrics,
  })? onSaveLyricDraft;
  final Future<void> Function(MusicRenderMode mode, MusicTuneConfig draftTune)?
  onProbeRenderMode;
  final VoidCallback? onImportPoster;
  final ValueChanged<FmStation>? onShareStation;
}

/// Braun functionalist Composer drawer (`创作台`).
/// Zero duration picker, zero `fastStart` switch, zero code brackets on stationery.
Future<MusicTuneConfig?> showRadioTuneSheet({
  required BuildContext context,
  required MorandiPalette palette,
  required MusicTuneConfig currentTune,
  RadioComposerHooks hooks = const RadioComposerHooks(),
  AppLanguageController? languageController,
}) {
  return showModalBottomSheet<MusicTuneConfig>(
    context: context,
    backgroundColor: Colors.transparent,
    isScrollControlled: true,
    useSafeArea: true,
    builder: (ctx) {
      final sheet = _RadioComposerSheetContent(
        initialTune: currentTune,
        hooks: hooks,
        languageController: languageController,
      );
      return languageController == null
          ? sheet
          : AppLanguageScope(controller: languageController, child: sheet);
    },
  );
}

class _RadioComposerSheetContent extends StatefulWidget {
  const _RadioComposerSheetContent({
    required this.initialTune,
    required this.hooks,
    this.languageController,
  });

  final MusicTuneConfig initialTune;
  final RadioComposerHooks hooks;
  final AppLanguageController? languageController;

  @override
  State<_RadioComposerSheetContent> createState() =>
      _RadioComposerSheetContentState();
}

class _RadioComposerSheetContentState
    extends State<_RadioComposerSheetContent> {
  late List<FmStation> _stations;
  late String _presetId;
  late int? _bpm;
  late String? _customLyrics;
  late String? _activeLyricId;
  late String? _activeLyricTitle;
  late String? _keyscale;
  late bool _rollingContinuation;
  late MusicRenderMode _renderMode;
  String? _saveError;
  late final TextEditingController _captionCtrl;

  @override
  void initState() {
    super.initState();
    _stations = widget.hooks.stations.isEmpty
        ? List<FmStation>.of(FmStation.defaultStations)
        : List<FmStation>.of(widget.hooks.stations);
    _presetId = widget.initialTune.presetId;
    _bpm = widget.initialTune.bpm;
    _customLyrics = widget.initialTune.customLyrics;
    _activeLyricId = widget.initialTune.activeLyricId;
    _activeLyricTitle = widget.hooks.lyricsNotebook
        .where((d) => d.id == _activeLyricId)
        .firstOrNull
        ?.title;
    _keyscale = widget.initialTune.keyscale;
    _rollingContinuation = widget.initialTune.rollingContinuation;
    _renderMode = widget.initialTune.renderMode;
    _captionCtrl = TextEditingController(text: widget.initialTune.customCaption);
  }

  @override
  void dispose() {
    _captionCtrl.dispose();
    super.dispose();
  }

  FmStation get _activeStation =>
      _stations.where((s) => s.id == _presetId).firstOrNull ??
      widget.initialTune.stationSnapshot ??
      _stations.first;

  bool get _atCustomStationLimit =>
      _stations.where((s) => !s.isBuiltIn).length >= FmStationStore.maxCustomStations;

  MusicTuneConfig _buildDraftTune() => MusicTuneConfig(
    presetId: _presetId,
    stationSnapshot: _activeStation,
    customCaption: _captionCtrl.text.trim(),
    customLyrics: _customLyrics,
    activeLyricId: _activeLyricId,
    bpm: _bpm,
    keyscale: _keyscale,
    durationSecs: widget.initialTune.durationSecs,
    rollingContinuation: _rollingContinuation,
    renderMode: _renderMode,
  );

  void _apply() {
    HapticFeedback.lightImpact();
    Navigator.of(context).pop(_buildDraftTune());
  }

  void _selectStation(FmStation st) {
    if (st.id == _presetId) return;
    setState(() {
      _presetId = st.id;
      _bpm = null;
      _keyscale = null;
      _captionCtrl.clear();
      if (_activeLyricId == null) _customLyrics = null;
    });
  }

  Future<void> _openBandDirectory() => showFmBandDirectorySheet(
    context: context,
    palette: _activeStation.palette,
    stations: _stations,
    activeStationId: _presetId,
    languageController: widget.languageController,
    onSelect: _selectStation,
    onEdit: (st) => _openStationEditor(existing: st),
  );

  Future<void> _openStationEditor({FmStation? existing}) async {
    if (existing == null && _atCustomStationLimit) return;
    final active = _activeStation;
    final res = await showFmStationEditorSheet(
      context: context,
      palette: (existing ?? active).palette,
      allStations: _stations,
      existingStation: existing,
      hasBuiltInOverride:
          existing != null && (widget.hooks.hasBuiltInOverride?.call(existing.id) ?? false),
      initialFrequencyMhz: active.frequencyMhz + 0.8,
      initialCaption: _captionCtrl.text.trim().isNotEmpty ? _captionCtrl.text.trim() : active.caption,
      initialBpm: (_bpm ?? active.bpm).clamp(60, 160),
      initialPaletteIndex: active.paletteIndex,
      onShareStation: existing != null && widget.hooks.onShareStation != null
          ? () => widget.hooks.onShareStation!(existing)
          : null,
      languageController: widget.languageController,
    );
    if (!mounted || res == null) return;

    if (existing == null && res is FmStationSaved) {
      final inheritedKey = (_keyscale?.trim().isNotEmpty == true)
          ? _keyscale!.trim()
          : active.keyscale;
      final created = widget.hooks.onCreateStation != null
          ? await widget.hooks.onCreateStation!(
              res,
              res.paletteIndex,
              inheritedKey,
              active.timesignature,
            )
          : FmStation(
              id: 'fm_local_${DateTime.now().millisecondsSinceEpoch}',
              frequencyMhz: FmStationStore.snapFrequency(res.frequencyMhz),
              customName: res.name,
              caption: res.caption,
              bpm: res.bpm,
              keyscale: inheritedKey,
              timesignature: active.timesignature,
              paletteIndex: res.paletteIndex,
              isBuiltIn: false,
            );
      if (!mounted) return;
      if (created == null) {
        setState(() => _saveError = AppStrings.of(context).radioStudioSaveFailed);
        return;
      }
      setState(() {
        _saveError = null;
        _stations = [..._stations, created]
          ..sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz));
        _presetId = created.id;
        _captionCtrl.clear();
        _bpm = null;
      });
    } else if (existing != null && res is FmStationSaved) {
      final updated = widget.hooks.onSaveStationEdit != null
          ? await widget.hooks.onSaveStationEdit!(existing.id, res)
          : existing.copyWith(
              frequencyMhz: existing.isBuiltIn
                  ? existing.frequencyMhz
                  : FmStationStore.snapFrequency(res.frequencyMhz),
              customName: res.name,
              caption: res.caption,
              bpm: res.bpm,
              paletteIndex: res.paletteIndex,
            );
      if (!mounted) return;
      if (updated == null) {
        setState(() => _saveError = AppStrings.of(context).radioStudioSaveFailed);
        return;
      }
      setState(() {
        _saveError = null;
        _stations = [for (final s in _stations) s.id == existing.id ? updated : s]
          ..sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz));
      });
    } else if (existing != null && res is FmStationRestored) {
      if (widget.hooks.onRestoreBuiltInStation != null &&
          !await widget.hooks.onRestoreBuiltInStation!(existing.id)) {
        if (mounted) {
          setState(() => _saveError = AppStrings.of(context).radioStudioSaveFailed);
        }
        return;
      }
      if (!mounted) return;
      setState(() {
        _saveError = null;
        _stations = [for (final s in _stations) s.id == existing.id ? FmStation.byId(existing.id) : s]
          ..sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz));
      });
    } else if (existing != null && res is FmStationDeleted) {
      if (widget.hooks.onDeleteCustomStation != null &&
          !await widget.hooks.onDeleteCustomStation!(existing.id)) {
        if (mounted) {
          setState(() => _saveError = AppStrings.of(context).radioStudioSaveFailed);
        }
        return;
      }
      if (!mounted) return;
      setState(() {
        _saveError = null;
        _stations = _stations.where((s) => s.id != existing.id).toList();
        if (_presetId == existing.id && _stations.isNotEmpty) {
          _presetId = _stations.first.id;
          _bpm = null;
        }
      });
    }
  }

  Future<void> _openStationery() async {
    final active = _activeStation;
    final res = await showLyricStationerySheet(
      context: context,
      palette: active.palette,
      initialTitle: _activeLyricTitle ?? '',
      initialRawLyrics: _customLyrics ?? active.defaultLyrics,
      existingDraftId: _activeLyricId,
      languageController: widget.languageController,
    );
    if (!mounted || res == null) return;
    String? savedId = res.existingDraftId;
    if (res.rawLyrics.isNotEmpty && widget.hooks.onSaveLyricDraft != null) {
      final draft = await widget.hooks.onSaveLyricDraft!(
        id: res.existingDraftId,
        title: res.title,
        rawLyrics: res.rawLyrics,
      );
      if (!mounted) return;
      if (draft == null) {
        setState(() => _saveError = AppStrings.of(context).radioStudioSaveFailed);
        return;
      }
      savedId = draft.id;
    }
    setState(() {
      _saveError = null;
      _customLyrics = res.rawLyrics;
      _activeLyricId = res.rawLyrics.isEmpty ? null : savedId;
      _activeLyricTitle = res.rawLyrics.isEmpty ? null : res.title;
    });
    if (res.saveAndSing) _apply();
  }

  Future<void> _runProbe() async {
    final cb = widget.hooks.onProbeRenderMode;
    if (cb == null) return;
    HapticFeedback.lightImpact();
    final draft = _buildDraftTune();
    Navigator.of(context).pop();
    await cb(_renderMode, draft);
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final active = _activeStation;
    final pal = active.palette;
    final activeBpm = (_bpm ?? active.bpm).clamp(60, 160);
    final activeProbe = widget.hooks.probeRecords[_renderMode];
    final effectiveLyrics = (_customLyrics ?? active.defaultLyrics).trim();
    String subFor(MusicRenderMode m) =>
        widget.hooks.probeRecords[m]?.formattedDuration ?? '—';

    return Padding(
      padding: EdgeInsets.only(bottom: MediaQuery.of(context).viewInsets.bottom),
      child: SheetContainer(
        key: const Key('radio_tune_sheet'),
        tint: pal.surfaceFlat,
        title: s.radioComposerTitle,
        action: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (widget.hooks.onImportPoster != null)
              IconButton(
                key: const Key('radio_tune_import_poster_btn'),
                tooltip: s.radioImportPosterTooltip,
                onPressed: () {
                  HapticFeedback.selectionClick();
                  Navigator.of(context).pop();
                  widget.hooks.onImportPoster?.call();
                },
                padding: EdgeInsets.zero,
                constraints: const BoxConstraints.tightFor(width: 44, height: 44),
                icon: PlayerIcon(
                  PlayerSymbol.importPoster,
                  size: 19,
                  color: sheetInk.withValues(alpha: 0.88),
                ),
              ),
            TextButton(
              key: const Key('radio_tune_apply_btn'),
              onPressed: _apply,
              child: Text(
                s.radioComposerGenerate,
                style: TextStyle(color: pal.accent, fontSize: 15, fontWeight: FontWeight.w600),
              ),
            ),
          ],
        ),
        child: Material(
          type: MaterialType.transparency,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (_saveError != null) ...[
                Text(
                  _saveError!,
                  key: const Key('radio_composer_save_error'),
                  style: const TextStyle(color: Color(0xFFF3B6A5), fontSize: 12),
                ),
                const SizedBox(height: 8),
              ],
              BraunPromptBox(
                fieldKey: const Key('radio_tune_caption_field'),
                controller: _captionCtrl,
                hintText: s.radioTunePromptHint,
              ),
              const SizedBox(height: 15),
              BraunSectionRow(
                label: s.radioFmFrequencyLabel,
                trailing: InkWell(
                  key: const Key('radio_band_directory_btn'),
                  onTap: _openBandDirectory,
                  borderRadius: BorderRadius.circular(8),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 3),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Flexible(
                          child: Text(
                            'FM ${active.formattedFrequency} · ${active.displayName(s)}',
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: pal.accent,
                              fontSize: 12.5,
                              fontWeight: FontWeight.w600,
                              fontFeatures: kTabularNums,
                            ),
                          ),
                        ),
                        Icon(Icons.keyboard_arrow_down_rounded, size: 16, color: pal.accent),
                      ],
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 6),
              Row(
                children: [
                  _StructuralPlusKey(
                    key: const Key('radio_add_station_btn'),
                    tooltip: s.radioStationCreateTitle,
                    enabled: !_atCustomStationLimit,
                    onTap: () {
                      HapticFeedback.selectionClick();
                      _openStationEditor();
                    },
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: BraunFmRuler(
                      key: const Key('radio_fm_ruler'),
                      accent: pal.accent,
                      frequencyMhz: active.frequencyMhz,
                      stations: _stations,
                      activeStationId: _presetId,
                      onSelectStation: _selectStation,
                      onLongPressStation: (st) => _openStationEditor(existing: st),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 14),
              BraunSectionRow(
                label: s.radioTuneBpmLabel,
                trailing: InkWell(
                  key: const Key('radio_tune_bpm_auto'),
                  onTap: () {
                    HapticFeedback.selectionClick();
                    setState(() => _bpm = _bpm == null ? active.bpm : null);
                  },
                  borderRadius: BorderRadius.circular(8),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 3),
                    child: Text(
                      _bpm == null ? '$activeBpm BPM · ${s.radioBpmAutoTag}' : '$activeBpm BPM',
                      key: const Key('radio_tune_bpm_value'),
                      style: TextStyle(
                        color: _bpm == null ? sheetMuted : pal.accent,
                        fontSize: 12.5,
                        fontWeight: FontWeight.w600,
                        fontFeatures: kTabularNums,
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 4),
              BraunBpmRuler(
                key: const Key('radio_bpm_ruler'),
                accent: pal.accent,
                bpm: activeBpm,
                onChanged: (next) => setState(() => _bpm = next),
              ),
              const SizedBox(height: 14),
              BraunSectionRow(
                label: s.radioPlayModeLabel,
                trailing: Text(
                  s.radioAutoTailHint,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(color: sheetMuted.withValues(alpha: 0.68), fontSize: 11),
                ),
              ),
              const SizedBox(height: 8),
              BraunDetentToggle<bool>(
                key: const Key('radio_play_mode_toggle'),
                accent: pal.accent,
                selected: _rollingContinuation,
                options: [
                  DetentOption(key: const Key('radio_play_mode_radio'), value: false, label: s.radioPlayModeRadio),
                  DetentOption(key: const Key('radio_play_mode_rolling'), value: true, label: s.radioPlayModeRolling),
                ],
                onChanged: (v) => setState(() => _rollingContinuation = v),
              ),
              const SizedBox(height: 12),
              BraunSectionRow(
                label: s.radioTuneRenderModeLabel,
                trailing: FittedBox(
                  fit: BoxFit.scaleDown,
                  alignment: Alignment.centerRight,
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(
                        activeProbe?.formattedRtf ?? '—',
                        key: const Key('radio_probe_rtf_readout'),
                        style: const TextStyle(color: sheetMuted, fontSize: 12, fontFeatures: kTabularNums),
                      ),
                      Text('  |  ', style: TextStyle(color: sheetMuted.withValues(alpha: 0.35), fontSize: 11)),
                      InkWell(
                        key: const Key('radio_probe_btn'),
                        onTap: widget.hooks.onProbeRenderMode != null ? _runProbe : null,
                        borderRadius: BorderRadius.circular(6),
                        child: Padding(
                          padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 3),
                          child: Text(
                            '${s.radioProbeAction} ›',
                            style: TextStyle(
                              color: widget.hooks.onProbeRenderMode != null ? pal.accent : sheetMuted.withValues(alpha: 0.45),
                              fontSize: 12,
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 8),
              BraunDetentToggle<MusicRenderMode>(
                key: const Key('radio_render_mode_toggle'),
                accent: pal.accent,
                selected: _renderMode,
                options: [
                  DetentOption(key: const Key('radio_tune_render_extreme'), value: MusicRenderMode.extreme, label: s.radioQualityI, sublabel: subFor(MusicRenderMode.extreme)),
                  DetentOption(key: const Key('radio_tune_render_turbo'), value: MusicRenderMode.turbo, label: s.radioQualityII, sublabel: subFor(MusicRenderMode.turbo)),
                  DetentOption(key: const Key('radio_tune_render_studio'), value: MusicRenderMode.studio, label: s.radioQualityIII, sublabel: subFor(MusicRenderMode.studio)),
                ],
                onChanged: (m) => setState(() => _renderMode = m),
              ),
              const SizedBox(height: 8),
              Divider(height: 1, thickness: 0.8, color: braunHairline()),
              InkWell(
                key: const Key('radio_open_stationery_btn'),
                onTap: _openStationery,
                borderRadius: BorderRadius.circular(10),
                child: ConstrainedBox(
                  constraints: const BoxConstraints(minHeight: 54),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(vertical: 8),
                    child: Row(
                      children: [
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Text(
                                effectiveLyrics.isEmpty
                                    ? s.radioWriteLyricsEntry
                                    : s.radioCurrentLyricEntry(_activeLyricTitle ?? stripLyricStructureTags(effectiveLyrics)),
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: const TextStyle(color: sheetInk, fontSize: 14, fontWeight: FontWeight.w500),
                              ),
                              const SizedBox(height: 2),
                              Text(
                                effectiveLyrics.isEmpty ? s.radioCurrentInstrumental : stripLyricStructureTags(effectiveLyrics),
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: TextStyle(color: sheetMuted.withValues(alpha: 0.78), fontSize: 12),
                              ),
                            ],
                          ),
                        ),
                        Icon(Icons.chevron_right_rounded, color: sheetMuted.withValues(alpha: 0.8), size: 20),
                      ],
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

class _StructuralPlusKey extends StatelessWidget {
  const _StructuralPlusKey({super.key, required this.tooltip, required this.enabled, required this.onTap});
  final String tooltip;
  final bool enabled;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      enabled: enabled,
      label: tooltip,
      child: Tooltip(
        message: tooltip,
        child: InkWell(
          onTap: enabled ? onTap : null,
          borderRadius: BorderRadius.circular(10),
          child: SizedBox(
            width: 38,
            height: 44,
            child: Center(
              child: Container(
                width: 32,
                height: 32,
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(color: braunHairline(enabled ? 0.16 : 0.08), width: 0.9),
                ),
                child: CustomPaint(painter: _PlusIconPainter(alpha: enabled ? 0.88 : 0.30)),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _PlusIconPainter extends CustomPainter {
  const _PlusIconPainter({required this.alpha});
  final double alpha;

  @override
  void paint(Canvas canvas, Size size) {
    final c = Offset(size.width / 2, size.height / 2);
    final p = Paint()
      ..color = sheetInk.withValues(alpha: alpha)
      ..strokeWidth = 1.5
      ..strokeCap = StrokeCap.round;
    canvas.drawLine(Offset(c.dx - 5.5, c.dy), Offset(c.dx + 5.5, c.dy), p);
    canvas.drawLine(Offset(c.dx, c.dy - 5.5), Offset(c.dx, c.dy + 5.5), p);
  }

  @override
  bool shouldRepaint(_PlusIconPainter old) => old.alpha != alpha;
}
