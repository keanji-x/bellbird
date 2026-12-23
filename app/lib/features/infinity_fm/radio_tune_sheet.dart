import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../core/design/morandi_palettes.dart';
import '../../core/design/sheet_container.dart';
import '../../core/l10n/app_strings.dart';
import 'braun_tactile_controls.dart';
import 'fm_station_sheets.dart';
import 'fm_station_store.dart';
import 'lyric_stationery_sheet.dart';
import 'lyrics_notebook.dart';
import 'music_radio_models.dart';

/// Callback bundle connecting the Composer sheet to [MusicRadioController]
/// while keeping the widget cleanly testable in isolation.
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
  });

  final List<FmStation> stations;
  final bool Function(String id)? hasBuiltInOverride;
  final List<LyricDraft> lyricsNotebook;
  final Map<MusicRenderMode, MusicQualityProbeRecord> probeRecords;
  final Future<FmStation?> Function(FmStationSaved data, int paletteIndex, String keyscale)?
  onCreateStation;
  final Future<FmStation?> Function(String id, FmStationSaved data)?
  onSaveStationEdit;
  final Future<bool> Function(String id)? onRestoreBuiltInStation;
  final Future<bool> Function(String id)? onDeleteCustomStation;
  final Future<LyricDraft> Function({
    String? id,
    required String title,
    required String rawLyrics,
  })? onSaveLyricDraft;
  final Future<void> Function(MusicRenderMode mode, MusicTuneConfig draftTune)?
  onProbeRenderMode;
}

/// Braun functionalist Composer drawer (`创作台`) replacing the old chip-cloud
/// tune sheet. Zero duration controls, zero `fastStart` toggle, zero code
/// brackets on the lyric stationery.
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
        palette: palette,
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
    required this.palette,
    required this.initialTune,
    required this.hooks,
    this.languageController,
  });

  final MorandiPalette palette;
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
  late Map<MusicRenderMode, MusicQualityProbeRecord> _probeRecords;
  late final TextEditingController _captionCtrl;

  @override
  void initState() {
    super.initState();
    _stations = List<FmStation>.of(widget.hooks.stations);
    if (_stations.isEmpty) {
      _stations = List<FmStation>.of(FmStation.defaultStations);
    }
    _presetId = widget.initialTune.presetId;
    _bpm = widget.initialTune.bpm;
    _customLyrics = widget.initialTune.customLyrics;
    _activeLyricId = widget.initialTune.activeLyricId;
    _activeLyricTitle = _lookupLyricTitle(_activeLyricId);
    _keyscale = widget.initialTune.keyscale;
    _rollingContinuation = widget.initialTune.rollingContinuation;
    _renderMode = widget.initialTune.renderMode;
    _probeRecords = Map<MusicRenderMode, MusicQualityProbeRecord>.of(
      widget.hooks.probeRecords,
    );
    _captionCtrl = TextEditingController(text: widget.initialTune.customCaption);
  }

  @override
  void dispose() {
    _captionCtrl.dispose();
    super.dispose();
  }

  FmStation get _activeStation {
    for (final s in _stations) {
      if (s.id == _presetId) return s;
    }
    return widget.initialTune.stationSnapshot ?? _stations.first;
  }

  String? _lookupLyricTitle(String? id) {
    if (id == null || id.isEmpty) return null;
    for (final d in widget.hooks.lyricsNotebook) {
      if (d.id == id) return d.title;
    }
    return null;
  }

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
      if (_activeLyricId == null) {
        _customLyrics = null;
      }
    });
  }

  Future<void> _openBandDirectory() async {
    await showFmBandDirectorySheet(
      context: context,
      palette: _activeStation.palette,
      stations: _stations,
      activeStationId: _presetId,
      languageController: widget.languageController,
      onSelect: _selectStation,
      onEdit: (st) => _openStationEditor(existing: st),
    );
  }

  Future<void> _openStationEditor({FmStation? existing}) async {
    final active = _activeStation;
    final res = await showFmStationEditorSheet(
      context: context,
      palette: (existing ?? active).palette,
      allStations: _stations,
      existingStation: existing,
      hasBuiltInOverride:
          existing != null &&
          (widget.hooks.hasBuiltInOverride?.call(existing.id) ?? false),
      initialFrequencyMhz: active.frequencyMhz + 0.8,
      initialCaption: _captionCtrl.text.trim().isNotEmpty
          ? _captionCtrl.text.trim()
          : active.caption,
      initialBpm: (_bpm ?? active.bpm).clamp(60, 160),
      initialPaletteIndex: active.paletteIndex,
      languageController: widget.languageController,
    );
    if (!mounted || res == null) return;

    if (existing == null && res is FmStationSaved) {
      final created = await widget.hooks.onCreateStation?.call(
        res,
        res.paletteIndex,
        active.keyscale,
      );
      if (!mounted) return;
      final station =
          created ??
          FmStation(
            id: 'fm_local_${DateTime.now().millisecondsSinceEpoch}',
            frequencyMhz: FmStationStore.snapFrequency(res.frequencyMhz),
            customName: res.name,
            caption: res.caption,
            bpm: res.bpm,
            keyscale: active.keyscale,
            paletteIndex: res.paletteIndex,
            isBuiltIn: false,
          );
      setState(() {
        _stations = [..._stations, station]
          ..sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz));
        _presetId = station.id;
        _captionCtrl.clear();
        _bpm = null;
      });
    } else if (existing != null && res is FmStationSaved) {
      final updated = await widget.hooks.onSaveStationEdit?.call(
        existing.id,
        res,
      );
      if (!mounted) return;
      final next =
          updated ??
          existing.copyWith(
            frequencyMhz: existing.isBuiltIn
                ? existing.frequencyMhz
                : FmStationStore.snapFrequency(res.frequencyMhz),
            customName: res.name,
            caption: res.caption,
            bpm: res.bpm,
            paletteIndex: res.paletteIndex,
          );
      setState(() {
        _stations = [
          for (final s in _stations) s.id == existing.id ? next : s,
        ]..sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz));
      });
    } else if (existing != null && res is FmStationRestored) {
      await widget.hooks.onRestoreBuiltInStation?.call(existing.id);
      if (!mounted) return;
      final def = FmStation.byId(existing.id);
      setState(() {
        _stations = [
          for (final s in _stations) s.id == existing.id ? def : s,
        ]..sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz));
      });
    } else if (existing != null && res is FmStationDeleted) {
      await widget.hooks.onDeleteCustomStation?.call(existing.id);
      if (!mounted) return;
      setState(() {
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
    final initialLyrics = _customLyrics ?? active.defaultLyrics;
    final res = await showLyricStationerySheet(
      context: context,
      palette: active.palette,
      initialTitle: _activeLyricTitle ?? '',
      initialRawLyrics: initialLyrics,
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
      savedId = draft.id;
    }
    if (!mounted) return;
    setState(() {
      _customLyrics = res.rawLyrics;
      _activeLyricId = res.rawLyrics.isEmpty ? null : savedId;
      _activeLyricTitle = res.rawLyrics.isEmpty ? null : res.title;
    });
    if (res.saveAndSing) {
      _apply();
    }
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
    final hairline = sheetInk.withValues(alpha: 0.14);
    final activeBpm = (_bpm ?? active.bpm).clamp(60, 160);
    final activeProbe = _probeRecords[_renderMode];
    final effectiveLyrics = (_customLyrics ?? active.defaultLyrics).trim();
    final bottomInset = MediaQuery.of(context).viewInsets.bottom;

    String? probeSub(MusicRenderMode mode) {
      final rec = _probeRecords[mode];
      return rec == null ? '—' : rec.formattedDuration;
    }

    return Padding(
      padding: EdgeInsets.only(bottom: bottomInset),
      child: SheetContainer(
        key: const Key('radio_tune_sheet'),
        tint: pal.surfaceFlat,
        title: s.radioComposerTitle,
        action: TextButton(
          key: const Key('radio_tune_apply_btn'),
          onPressed: _apply,
          child: Text(
            s.radioComposerGenerate,
            style: TextStyle(
              color: pal.accent,
              fontSize: 15,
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
              // Single hairline prompt box
              Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 14,
                  vertical: 10,
                ),
                decoration: BoxDecoration(
                  color: sheetInk.withValues(alpha: 0.04),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: hairline, width: 0.8),
                ),
                child: TextField(
                  key: const Key('radio_tune_caption_field'),
                  controller: _captionCtrl,
                  minLines: 2,
                  maxLines: 3,
                  style: const TextStyle(
                    color: sheetInk,
                    fontSize: 14,
                    height: 1.45,
                  ),
                  decoration: InputDecoration(
                    border: InputBorder.none,
                    isDense: true,
                    contentPadding: EdgeInsets.zero,
                    hintText: s.radioTunePromptHint,
                    hintStyle: TextStyle(
                      color: sheetMuted.withValues(alpha: 0.58),
                      fontSize: 13.5,
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 16),
              // FM Frequency row: label left + tappable band directory readout right
              Row(
                children: [
                  Text(
                    s.radioFmFrequencyLabel,
                    style: const TextStyle(
                      color: sheetMuted,
                      fontSize: 12,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Align(
                      alignment: Alignment.centerRight,
                      child: InkWell(
                        key: const Key('radio_band_directory_btn'),
                        onTap: _openBandDirectory,
                        borderRadius: BorderRadius.circular(8),
                        child: Padding(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 4,
                            vertical: 4,
                          ),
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
                                    fontFeatures: const [
                                      FontFeature.tabularFigures(),
                                    ],
                                  ),
                                ),
                              ),
                              const SizedBox(width: 2),
                              Icon(
                                Icons.keyboard_arrow_down_rounded,
                                size: 16,
                                color: pal.accent.withValues(alpha: 0.85),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              // Structural `+` icon left of linear FM ruler (zero redundant text!)
              Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: [
                  _StructuralPlusKey(
                    key: const Key('radio_add_station_btn'),
                    tooltip: s.radioStationCreateTitle,
                    hairline: hairline,
                    accent: pal.accent,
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
                      onLongPressStation: (st) =>
                          _openStationEditor(existing: st),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 16),
              // BPM linear ruler
              Row(
                children: [
                  Expanded(
                    child: Text(
                      s.radioTuneBpmLabel,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: sheetMuted,
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  InkWell(
                    key: const Key('radio_tune_bpm_auto'),
                    onTap: () {
                      HapticFeedback.selectionClick();
                      setState(() {
                        _bpm = _bpm == null ? active.bpm : null;
                      });
                    },
                    borderRadius: BorderRadius.circular(8),
                    child: Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6,
                        vertical: 4,
                      ),
                      child: Text(
                        _bpm == null
                            ? '$activeBpm BPM · ${s.radioBpmAutoTag}'
                            : '$activeBpm BPM',
                        key: const Key('radio_tune_bpm_value'),
                        style: TextStyle(
                          color: _bpm == null ? sheetMuted : pal.accent,
                          fontSize: 12.5,
                          fontWeight: FontWeight.w600,
                          fontFeatures: const [FontFeature.tabularFigures()],
                        ),
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 4),
              BraunBpmRuler(
                key: const Key('radio_bpm_ruler'),
                accent: pal.accent,
                bpm: activeBpm,
                onChanged: (next) => setState(() => _bpm = next),
              ),
              const SizedBox(height: 16),
              // Play mode — 2-stop mechanical detent toggle (zero duration picker!)
              Row(
                children: [
                  Expanded(
                    child: Text(
                      s.radioPlayModeLabel,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: sheetMuted,
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Flexible(
                    child: Text(
                      s.radioAutoTailHint,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: sheetMuted.withValues(alpha: 0.68),
                        fontSize: 11,
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              BraunDetentToggle<bool>(
                key: const Key('radio_play_mode_toggle'),
                accent: pal.accent,
                selected: _rollingContinuation,
                options: [
                  DetentOption(
                    key: const Key('radio_play_mode_radio'),
                    value: false,
                    label: s.radioPlayModeRadio,
                  ),
                  DetentOption(
                    key: const Key('radio_play_mode_rolling'),
                    value: true,
                    label: s.radioPlayModeRolling,
                  ),
                ],
                onChanged: (v) => setState(() => _rollingContinuation = v),
              ),
              const SizedBox(height: 14),
              // Render quality — 3-stop detent toggle + on-device 256f (10.24s) probe
              Row(
                children: [
                  Expanded(
                    child: Text(
                      s.radioTuneRenderModeLabel,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: sheetMuted,
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    activeProbe == null ? '—' : activeProbe.formattedRtf,
                    key: const Key('radio_probe_rtf_readout'),
                    style: const TextStyle(
                      color: sheetMuted,
                      fontSize: 12,
                      fontFeatures: [FontFeature.tabularFigures()],
                    ),
                  ),
                  Text(
                    '  |  ',
                    style: TextStyle(
                      color: sheetMuted.withValues(alpha: 0.35),
                      fontSize: 11,
                    ),
                  ),
                  InkWell(
                    key: const Key('radio_probe_btn'),
                    onTap: widget.hooks.onProbeRenderMode != null
                        ? _runProbe
                        : null,
                    borderRadius: BorderRadius.circular(6),
                    child: Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 4,
                        vertical: 4,
                      ),
                      child: Text(
                        '${s.radioProbeAction} ›',
                        style: TextStyle(
                          color: widget.hooks.onProbeRenderMode != null
                              ? pal.accent
                              : sheetMuted.withValues(alpha: 0.45),
                          fontSize: 12,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              BraunDetentToggle<MusicRenderMode>(
                key: const Key('radio_render_mode_toggle'),
                accent: pal.accent,
                selected: _renderMode,
                options: [
                  DetentOption(
                    key: const Key('radio_tune_render_extreme'),
                    value: MusicRenderMode.extreme,
                    label: s.radioQualityI,
                    sublabel: probeSub(MusicRenderMode.extreme),
                  ),
                  DetentOption(
                    key: const Key('radio_tune_render_turbo'),
                    value: MusicRenderMode.turbo,
                    label: s.radioQualityII,
                    sublabel: probeSub(MusicRenderMode.turbo),
                  ),
                  DetentOption(
                    key: const Key('radio_tune_render_studio'),
                    value: MusicRenderMode.studio,
                    label: s.radioQualityIII,
                    sublabel: probeSub(MusicRenderMode.studio),
                  ),
                ],
                onChanged: (m) => setState(() => _renderMode = m),
              ),
              const SizedBox(height: 10),
              Divider(height: 1, thickness: 0.8, color: hairline),
              const SizedBox(height: 4),
              // Clean entry into bracket-free lyric stationery editor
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
                                    : s.radioCurrentLyricEntry(
                                        _activeLyricTitle ??
                                            stripLyricStructureTags(
                                              effectiveLyrics,
                                            ),
                                      ),
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: const TextStyle(
                                  color: sheetInk,
                                  fontSize: 14,
                                  fontWeight: FontWeight.w500,
                                ),
                              ),
                              const SizedBox(height: 2),
                              Text(
                                effectiveLyrics.isEmpty
                                    ? s.radioCurrentInstrumental
                                    : stripLyricStructureTags(effectiveLyrics),
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: TextStyle(
                                  color: sheetMuted.withValues(alpha: 0.78),
                                  fontSize: 12,
                                ),
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(width: 8),
                        Icon(
                          Icons.chevron_right_rounded,
                          color: sheetMuted.withValues(alpha: 0.8),
                          size: 20,
                        ),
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

/// Crisp `1.5px` geometric `+` button anchored directly to the left of the
/// FM tuning ruler (zero redundant label text).
class _StructuralPlusKey extends StatelessWidget {
  const _StructuralPlusKey({
    super.key,
    required this.tooltip,
    required this.hairline,
    required this.accent,
    required this.onTap,
  });

  final String tooltip;
  final Color hairline;
  final Color accent;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: tooltip,
      child: Tooltip(
        message: tooltip,
        child: InkWell(
          onTap: onTap,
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
                  border: Border.all(color: hairline, width: 0.9),
                ),
                child: CustomPaint(painter: _PlusIconPainter(color: sheetInk)),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _PlusIconPainter extends CustomPainter {
  const _PlusIconPainter({required this.color});

  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final c = Offset(size.width / 2, size.height / 2);
    final p = Paint()
      ..color = color.withValues(alpha: 0.88)
      ..strokeWidth = 1.5
      ..strokeCap = StrokeCap.round;
    canvas.drawLine(Offset(c.dx - 5.5, c.dy), Offset(c.dx + 5.5, c.dy), p);
    canvas.drawLine(Offset(c.dx, c.dy - 5.5), Offset(c.dx, c.dy + 5.5), p);
  }

  @override
  bool shouldRepaint(_PlusIconPainter old) => old.color != color;
}
