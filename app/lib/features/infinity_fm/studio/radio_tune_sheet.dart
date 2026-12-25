import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../core/design/braun_primitives.dart';
import '../../../core/design/morandi_palettes.dart';
import '../../../core/design/player_symbol.dart';
import '../../../core/design/sheet_container.dart';
import '../../../core/l10n/app_strings.dart';
import '../player/music_radio_models.dart';
import 'braun_tactile_controls.dart';
import 'fm_station_sheets.dart';
import 'fm_station_store.dart';
import 'lyric_stationery_sheet.dart';
import 'lyrics_notebook.dart';

export 'braun_tactile_controls.dart' show FmStationReadiness;

/// Callback bundle connecting the Composer sheet to [MusicRadioController].
class RadioComposerHooks {
  const RadioComposerHooks({
    this.capabilities,
    this.stations = FmStation.defaultStations,
    this.stationReadiness,
    this.readinessListenable,
    this.liveStationReadiness,
    this.estimateDurationLabel,
    this.isDurationOverCapacity,
    this.liveAudioListenable,
    this.liveAudioHintBuilder,
    this.hasBuiltInOverride,
    this.lyricsNotebook = LyricDraft.builtInSamples,
    this.liveLyricsNotebook,
    this.probeRecords = const {},
    this.onCreateStation,
    this.onSaveStationEdit,
    this.onRestoreBuiltInStation,
    this.onDeleteCustomStation,
    this.onSaveLyricDraft,
    this.onManualApply,
    this.onDeleteLyricDraft,
    this.onProbeRenderMode,
    this.onImportPoster,
    this.onShareStation,
  });

  final MusicCapabilities? capabilities;
  final List<FmStation> stations;
  final Map<String, FmStationReadiness>? stationReadiness;
  final Listenable? readinessListenable;
  final Map<String, FmStationReadiness> Function()? liveStationReadiness;
  final String? Function(String rawLyrics, FmStation station, int bpm)?
  estimateDurationLabel;
  final bool Function(String rawLyrics, FmStation station, int bpm)?
  isDurationOverCapacity;
  final Listenable? liveAudioListenable;
  final String? Function(BuildContext context)? liveAudioHintBuilder;
  final bool Function(String id)? hasBuiltInOverride;
  final List<LyricDraft> lyricsNotebook;
  final List<LyricDraft> Function()? liveLyricsNotebook;
  final Map<MusicRenderMode, MusicQualityProbeRecord> probeRecords;
  final Future<FmStation?> Function(
    FmStationSaved data,
    int paletteIndex,
    String keyscale,
    String timesignature,
  )?
  onCreateStation;
  final Future<FmStation?> Function(String id, FmStationSaved data)?
  onSaveStationEdit;
  final Future<bool> Function(String id)? onRestoreBuiltInStation;
  final Future<bool> Function(String id)? onDeleteCustomStation;
  final Future<LyricDraft?> Function({
    String? id,
    required String title,
    required String rawLyrics,
  })?
  onSaveLyricDraft;
  final VoidCallback? onManualApply;
  final Future<bool> Function(String lyricId)? onDeleteLyricDraft;
  final Future<void> Function(MusicRenderMode mode, MusicTuneConfig draftTune)?
  onProbeRenderMode;
  final VoidCallback? onImportPoster;
  final ValueChanged<FmStation>? onShareStation;
}

/// Braun functionalist Composer drawer (`18 创作台`).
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

enum _PromptBudgetWarning { none, prompt, combined }

class _RadioComposerSheetContentState
    extends State<_RadioComposerSheetContent> {
  late List<FmStation> _stations;
  late String _presetId;
  late int? _bpm;
  late String? _customLyrics;
  late String? _activeLyricId;
  late String? _activeLyricTitle;
  late String? _keyscale;
  late MusicRenderMode _renderMode;
  String? _saveError;
  late final TextEditingController _captionCtrl;
  bool _hasCustomCaption = false;
  _PromptBudgetWarning _lastPromptWarning = _PromptBudgetWarning.none;
  bool _suppressCaptionListener = false;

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
    _renderMode = widget.initialTune.renderMode;
    _captionCtrl = TextEditingController(text: widget.initialTune.customCaption);
    _hasCustomCaption = widget.initialTune.customCaption.trim().isNotEmpty;
    _lastPromptWarning = _evaluatePromptBudgetWarning();
    _captionCtrl.addListener(_handleCaptionChanged);
  }

  @override
  void dispose() {
    _captionCtrl.removeListener(_handleCaptionChanged);
    _captionCtrl.dispose();
    super.dispose();
  }

  _PromptBudgetWarning _evaluatePromptBudgetWarning() {
    final active = _activeStation;
    final caption = _captionCtrl.text.trim();
    final effectiveCaption = caption.isNotEmpty ? caption : active.caption;
    final effectiveLyrics = (_customLyrics ?? active.defaultLyrics).trim();
    final plan = MusicPromptCompiler.compile(
      stationId: active.id,
      stationRevision: active.stationRevision,
      baseCaption: effectiveCaption,
      bpm: (_bpm ?? active.bpm).clamp(60, 160),
      keyscale: (_keyscale?.trim().isNotEmpty == true)
          ? _keyscale!.trim()
          : active.keyscale,
      timesignature: active.timesignature,
      seed: 0,
      renderMode: _renderMode,
      mode: MusicPlaybackMode.lockedOneShot,
      lyrics: effectiveLyrics,
      capabilities: widget.hooks.capabilities,
    );
    if (plan.exceedsPromptCapacity) return _PromptBudgetWarning.prompt;
    if (plan.exceedsTextBudget) return _PromptBudgetWarning.combined;
    return _PromptBudgetWarning.none;
  }

  void _handleCaptionChanged() {
    if (_suppressCaptionListener) return;
    final hasCustom = _captionCtrl.text.trim().isNotEmpty;
    final next = _evaluatePromptBudgetWarning();
    if ((next != _lastPromptWarning || hasCustom != _hasCustomCaption) &&
        mounted) {
      setState(() {
        _hasCustomCaption = hasCustom;
        _lastPromptWarning = next;
      });
    }
  }

  void _clearCaptionSilently() {
    _suppressCaptionListener = true;
    try {
      _captionCtrl.clear();
      _hasCustomCaption = false;
    } finally {
      _suppressCaptionListener = false;
    }
  }

  FmStation get _activeStation =>
      _stations.where((s) => s.id == _presetId).firstOrNull ??
      widget.initialTune.stationSnapshot ??
      _stations.first;

  MorandiPalette get _sheetPalette => widget.palette;

  bool get _atCustomStationLimit =>
      _stations.where((s) => !s.isBuiltIn).length >=
      FmStationStore.maxCustomStations;

  MusicTuneConfig _buildDraftTune() => MusicTuneConfig(
    presetId: _presetId,
    stationSnapshot: _activeStation,
    customCaption: _captionCtrl.text.trim(),
    customLyrics: _customLyrics,
    activeLyricId: _activeLyricId,
    bpm: _bpm,
    keyscale: _keyscale,
    durationSecs: widget.initialTune.durationSecs,
    rollingContinuation: false,
    renderMode: _renderMode,
  );

  void _apply({bool manual = true}) {
    if (manual) widget.hooks.onManualApply?.call();
    HapticFeedback.lightImpact();
    Navigator.of(context).pop(_buildDraftTune());
  }

  void _selectStation(FmStation st) {
    if (st.id == _presetId) return;
    setState(() {
      _presetId = st.id;
      _bpm = null;
      _keyscale = null;
      _clearCaptionSilently();
      if (_activeLyricId == null) _customLyrics = null;
    });
  }

  Future<void> _openStationEditor({FmStation? existing}) async {
    if (existing == null && _atCustomStationLimit) return;
    final active = _activeStation;
    final res = await showFmStationEditorSheet(
      context: context,
      palette: existing == null ? _sheetPalette : existing.palette,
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
        setState(
          () => _saveError = AppStrings.of(context).radioStudioSaveFailed,
        );
        return;
      }
      setState(() {
        _saveError = null;
        _stations = [..._stations, created]
          ..sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz));
        _presetId = created.id;
        _clearCaptionSilently();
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
        setState(
          () => _saveError = AppStrings.of(context).radioStudioSaveFailed,
        );
        return;
      }
      setState(() {
        _saveError = null;
        _stations = [
          for (final s in _stations) s.id == existing.id ? updated : s,
        ]..sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz));
      });
    } else if (existing != null && res is FmStationRestored) {
      if (widget.hooks.onRestoreBuiltInStation != null &&
          !await widget.hooks.onRestoreBuiltInStation!(existing.id)) {
        if (mounted) {
          setState(
            () => _saveError = AppStrings.of(context).radioStudioSaveFailed,
          );
        }
        return;
      }
      if (!mounted) return;
      setState(() {
        _saveError = null;
        _stations = [
          for (final s in _stations)
            s.id == existing.id ? FmStation.byId(existing.id) : s,
        ]..sort((a, b) => a.frequencyMhz.compareTo(b.frequencyMhz));
      });
    } else if (existing != null && res is FmStationDeleted) {
      if (widget.hooks.onDeleteCustomStation != null &&
          !await widget.hooks.onDeleteCustomStation!(existing.id)) {
        if (mounted) {
          setState(
            () => _saveError = AppStrings.of(context).radioStudioSaveFailed,
          );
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
          _keyscale = null;
          _clearCaptionSilently();
          if (_activeLyricId == null) _customLyrics = null;
        }
      });
    }
  }

  LyricDraft? _lookupLyric(String id) {
    final notebook =
        widget.hooks.liveLyricsNotebook?.call() ?? widget.hooks.lyricsNotebook;
    return notebook.where((d) => d.id == id).firstOrNull;
  }

  Future<void> _openStationery() async {
    final active = _activeStation;
    final activeBpm = (_bpm ?? active.bpm).clamp(60, 160);
    final draftCaption = _captionCtrl.text.trim();
    final effectiveStation = draftCaption.isNotEmpty
        ? active.copyWith(caption: draftCaption)
        : active;
    final existingDraft = _activeLyricId == null
        ? null
        : _lookupLyric(_activeLyricId!);
    final canDeleteExisting =
        _activeLyricId != null &&
        existingDraft != null &&
        !existingDraft.isBuiltIn &&
        widget.hooks.onDeleteLyricDraft != null;
    LyricDraft? persistedDraft;
    String? deletedDraftId;
    final res = await showLyricStationerySheet(
      context: context,
      palette: _sheetPalette,
      initialTitle: _activeLyricTitle ?? '',
      initialRawLyrics: _customLyrics ?? active.defaultLyrics,
      existingDraftId: _activeLyricId,
      liveAudioListenable: widget.hooks.liveAudioListenable,
      liveAudioHintBuilder: widget.hooks.liveAudioHintBuilder,
      estimateDurationLabel: widget.hooks.estimateDurationLabel == null
          ? null
          : (raw) => widget.hooks.estimateDurationLabel!(
              raw,
              effectiveStation,
              activeBpm,
            ),
      isDurationOverCapacity: widget.hooks.isDurationOverCapacity == null
          ? null
          : (raw) => widget.hooks.isDurationOverCapacity!(
              raw,
              effectiveStation,
              activeBpm,
            ),
      languageController: widget.languageController,
      onSaveDraft: widget.hooks.onSaveLyricDraft == null
          ? null
          : (draftResult) async {
              if (draftResult.rawLyrics.isEmpty) return true;
              final saveAsNewCopy =
                  existingDraft != null &&
                  (existingDraft.isBuiltIn ||
                      (!draftResult.saveAndSing &&
                          existingDraft.inRadioPool));
              final saved = await widget.hooks.onSaveLyricDraft!(
                id: saveAsNewCopy ? null : draftResult.existingDraftId,
                title: draftResult.title,
                rawLyrics: draftResult.rawLyrics,
              );
              if (saved == null) return false;
              persistedDraft = saved;
              return true;
            },
      onDeleteDraft: canDeleteExisting
          ? (id) async {
              final ok = await widget.hooks.onDeleteLyricDraft!(id);
              if (ok) deletedDraftId = id;
              return ok;
            }
          : null,
    );
    if (!mounted) return;
    if (deletedDraftId != null) {
      setState(() {
        _saveError = null;
        _customLyrics = '';
        _activeLyricId = null;
        _activeLyricTitle = null;
      });
      return;
    }
    if (res == null) return;
    if (!res.saveAndSing && res.rawLyrics.isNotEmpty) {
      // Save-only (`×` -> 「存为草稿」) keeps composer selection untouched so
      // tapping `生成` cannot accidentally promote a private draft.
      return;
    }
    if (res.rawLyrics.isEmpty) {
      setState(() {
        _saveError = null;
        _customLyrics = '';
        _activeLyricId = null;
        _activeLyricTitle = null;
      });
      return;
    }
    final savedId = persistedDraft?.id ?? res.existingDraftId;
    setState(() {
      _saveError = null;
      _customLyrics = res.rawLyrics;
      _activeLyricId = savedId;
      _activeLyricTitle = res.title;
    });
    _apply(manual: false);
  }

  String _formatLyricStatusTitle(BuildContext context, String rawTitle) {
    final code = Localizations.localeOf(context).languageCode;
    return switch (code) {
      'zh' => '《$rawTitle》',
      'es' => '«$rawTitle»',
      _ => '“$rawTitle”',
    };
  }

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final active = _activeStation;
    final pal = _sheetPalette;
    final activeBpm = (_bpm ?? active.bpm).clamp(60, 160);
    final effectiveLyrics = (_customLyrics ?? active.defaultLyrics).trim();
    final captionHint = active.caption.trim().isNotEmpty
        ? active.caption.trim()
        : s.radioTunePromptHint;
    final hasCustomCaption = _captionCtrl.text.trim().isNotEmpty;
    _hasCustomCaption = hasCustomCaption;
    final promptWarning = _evaluatePromptBudgetWarning();
    _lastPromptWarning = promptWarning;
    final danger = pal.danger;
    final glassSurface = pal.isLight
        ? Colors.white.withValues(alpha: 0.50)
        : Colors.white.withValues(alpha: 0.052);
    final insetDivider = pal.isLight
        ? pal.ink.withValues(alpha: 0.09)
        : Colors.white.withValues(alpha: 0.07);
    final fallbackLyricTitle = effectiveLyrics.isEmpty
        ? ''
        : stripLyricStructureTags(effectiveLyrics)
              .replaceAll(RegExp(r'\s+'), ' ')
              .trim();
    final resolvedLyricTitle =
        (_activeLyricTitle?.trim().isNotEmpty == true)
            ? _activeLyricTitle!.trim()
            : fallbackLyricTitle;

    return Padding(
      padding: EdgeInsets.only(bottom: MediaQuery.of(context).viewInsets.bottom),
      child: BraunSheetScaffold(
        key: const Key('radio_tune_sheet'),
        palette: pal,
        title: s.radioComposerTitle,
        maxHeightFactor: 0.90,
        showDividers: false,
        contentPadding: const EdgeInsets.symmetric(horizontal: 20, vertical: 8),
        headerExtra: widget.hooks.onImportPoster != null
            ? IconButton(
                key: const Key('radio_tune_import_poster_btn'),
                tooltip: s.radioImportPosterTooltip,
                onPressed: () {
                  HapticFeedback.selectionClick();
                  Navigator.of(context).pop();
                  widget.hooks.onImportPoster?.call();
                },
                padding: EdgeInsets.zero,
                constraints: const BoxConstraints.tightFor(
                  width: 44,
                  height: 44,
                ),
                icon: PlayerIcon(
                  PlayerSymbol.importPoster,
                  size: 19,
                  color: pal.iconMuted,
                ),
              )
            : null,
        primaryButtonLabel: s.radioComposerGenerate,
        primaryButtonKey: const Key('radio_tune_apply_btn'),
        onPrimaryPressed: _apply,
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
                  style: TextStyle(color: danger, fontSize: 12),
                ),
                const SizedBox(height: 6),
              ],
              // Zone 1 · Dual borderless vertical wheels (Station 67% | BPM 33%)
              Row(
                children: [
                  Expanded(
                    flex: 67,
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        Flexible(
                          child: Text(
                            s.radioFmFrequencyLabel,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: pal.iconMuted,
                              fontSize: 12,
                              fontWeight: FontWeight.w600,
                              letterSpacing: 0.3,
                            ),
                          ),
                        ),
                        if (!_atCustomStationLimit) ...[
                          const SizedBox(width: 8),
                          Flexible(
                            child: Semantics(
                              button: true,
                              label: s.radioStationCreateTitle,
                              child: InkWell(
                                key: const Key('radio_add_station_btn'),
                                onTap: () {
                                  HapticFeedback.selectionClick();
                                  _openStationEditor();
                                },
                                borderRadius: BorderRadius.circular(6),
                                child: Padding(
                                  padding: const EdgeInsets.fromLTRB(
                                    6,
                                    3,
                                    0,
                                    3,
                                  ),
                                  child: Text(
                                    '+ ${s.radioStationCreateShort} ›',
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    textAlign: TextAlign.end,
                                    style: TextStyle(
                                      color: pal.iconMuted,
                                      fontSize: 12.5,
                                      fontWeight: FontWeight.w500,
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          ),
                        ],
                      ],
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    flex: 33,
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        Flexible(
                          child: Text(
                            s.radioBpmShortLabel,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              color: pal.iconMuted,
                              fontSize: 12,
                              fontWeight: FontWeight.w600,
                              letterSpacing: 0.3,
                            ),
                          ),
                        ),
                        const SizedBox(width: 4),
                        Flexible(
                          child: InkWell(
                            key: const Key('radio_tune_bpm_auto'),
                            onTap: () {
                              HapticFeedback.selectionClick();
                              setState(
                                () => _bpm = _bpm == null ? active.bpm : null,
                              );
                            },
                            borderRadius: BorderRadius.circular(6),
                            child: Padding(
                              padding: const EdgeInsets.fromLTRB(4, 3, 0, 3),
                              child: Text(
                                _bpm == null
                                    ? s.radioBpmAutoTag
                                    : '${s.radioBpmResetShort} ›',
                                key: const Key('radio_tune_bpm_value'),
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                textAlign: TextAlign.end,
                                style: TextStyle(
                                  color: _bpm == null
                                      ? pal.iconMuted
                                      : pal.accent,
                                  fontSize: 12.5,
                                  fontWeight: _bpm == null
                                      ? FontWeight.w500
                                      : FontWeight.w600,
                                  fontFeatures: kTabularNums,
                                ),
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: [
                  Expanded(
                    flex: 67,
                    child: widget.hooks.readinessListenable != null &&
                            widget.hooks.liveStationReadiness != null
                        ? ListenableBuilder(
                            listenable: widget.hooks.readinessListenable!,
                            builder: (_, _) => BraunStationWheel(
                              key: const Key('radio_fm_ruler'),
                              palette: pal,
                              stations: _stations,
                              activeStationId: _presetId,
                              stationReadiness: widget
                                  .hooks
                                  .liveStationReadiness!(),
                              onSelectStation: _selectStation,
                              onTapActiveStation: () =>
                                  _openStationEditor(existing: active),
                            ),
                          )
                        : BraunStationWheel(
                            key: const Key('radio_fm_ruler'),
                            palette: pal,
                            stations: _stations,
                            activeStationId: _presetId,
                            stationReadiness: widget.hooks.stationReadiness,
                            onSelectStation: _selectStation,
                            onTapActiveStation: () =>
                                _openStationEditor(existing: active),
                          ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    flex: 33,
                    child: BraunBpmRuler(
                      key: const Key('radio_bpm_ruler'),
                      palette: pal,
                      bpm: activeBpm,
                      isCustomized: _bpm != null,
                      onChanged: (next) => setState(() => _bpm = next),
                    ),
                  ),
                ],
              ),
              // Zone 2 · Unified borderless glass creative panel
              BraunSectionLabel(
                palette: pal,
                label: s.radioComposerCreativeSection,
                padding: const EdgeInsets.only(top: 14, bottom: 6),
              ),
              Container(
                decoration: BoxDecoration(
                  color: glassSurface,
                  borderRadius: BorderRadius.circular(13),
                ),
                clipBehavior: Clip.antiAlias,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Padding(
                      padding: const EdgeInsets.fromLTRB(14, 10, 14, 10),
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Row(
                            mainAxisAlignment: MainAxisAlignment.spaceBetween,
                            children: [
                              Flexible(
                                child: Text(
                                  s.radioTunePromptLabel,
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: TextStyle(
                                    color: pal.iconMuted,
                                    fontSize: 11.5,
                                    fontWeight: FontWeight.w600,
                                    letterSpacing: 0.2,
                                  ),
                                ),
                              ),
                              if (hasCustomCaption) ...[
                                const SizedBox(width: 10),
                                Flexible(
                                  child: InkWell(
                                    key: const Key('radio_caption_reset_btn'),
                                    onTap: () {
                                      HapticFeedback.selectionClick();
                                      _captionCtrl.clear();
                                    },
                                    borderRadius: BorderRadius.circular(6),
                                    child: Padding(
                                      padding: const EdgeInsets.fromLTRB(
                                        6,
                                        1,
                                        0,
                                        1,
                                      ),
                                      child: Text(
                                        s.radioBpmResetDefault,
                                        maxLines: 1,
                                        overflow: TextOverflow.ellipsis,
                                        textAlign: TextAlign.end,
                                        style: TextStyle(
                                          color: pal.accent,
                                          fontSize: 11.5,
                                          fontWeight: FontWeight.w600,
                                        ),
                                      ),
                                    ),
                                  ),
                                ),
                              ],
                            ],
                          ),
                          const SizedBox(height: 5),
                          TextField(
                            key: const Key('radio_tune_caption_field'),
                            controller: _captionCtrl,
                            minLines: 1,
                            maxLines: 2,
                            cursorColor: pal.accent,
                            style: TextStyle(
                              color: pal.ink,
                              fontSize: 14,
                              height: 1.42,
                            ),
                            decoration: InputDecoration(
                              isDense: true,
                              contentPadding: EdgeInsets.zero,
                              border: InputBorder.none,
                              enabledBorder: InputBorder.none,
                              focusedBorder: InputBorder.none,
                              disabledBorder: InputBorder.none,
                              hintText: captionHint,
                              hintMaxLines: 2,
                              hintStyle: TextStyle(
                                color: pal.iconMuted,
                                fontSize: 13.5,
                                height: 1.42,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 14),
                      child: Container(height: 0.6, color: insetDivider),
                    ),
                    KeyedSubtree(
                      key: const Key('radio_open_stationery_btn'),
                      child: Semantics(
                        button: true,
                        label: s.radioComposerLyricsLabel,
                        child: InkWell(
                          key: const Key('radio_tune_write_lyric_btn'),
                          onTap: _openStationery,
                          splashColor: pal.ink.withValues(alpha: 0.08),
                          highlightColor: pal.ink.withValues(alpha: 0.05),
                          child: ConstrainedBox(
                            constraints: const BoxConstraints(minHeight: 50),
                            child: Padding(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 14,
                                vertical: 10,
                              ),
                              child: LayoutBuilder(
                                builder: (context, constraints) {
                                  final maxRight = constraints.maxWidth.isFinite
                                      ? constraints.maxWidth * 0.46
                                      : double.infinity;
                                  final hasLyrics = effectiveLyrics.isNotEmpty;
                                  final statusLabel = hasLyrics
                                      ? _formatLyricStatusTitle(
                                          context,
                                          resolvedLyricTitle,
                                        )
                                      : s.radioLyricWriteOneShort;
                                  return Row(
                                    children: [
                                      Expanded(
                                        child: Row(
                                          children: [
                                            PlayerIcon(
                                              PlayerSymbol.music,
                                              size: 15,
                                              color: pal.iconMuted,
                                            ),
                                            const SizedBox(width: 9),
                                            Expanded(
                                              child: Text(
                                                s.radioComposerLyricsLabel,
                                                maxLines: 1,
                                                overflow: TextOverflow.ellipsis,
                                                style: TextStyle(
                                                  color: pal.ink,
                                                  fontSize: 14.5,
                                                  fontWeight: FontWeight.w500,
                                                ),
                                              ),
                                            ),
                                          ],
                                        ),
                                      ),
                                      const SizedBox(width: 12),
                                      ConstrainedBox(
                                        constraints: BoxConstraints(
                                          maxWidth: maxRight,
                                        ),
                                        child: Row(
                                          mainAxisSize: MainAxisSize.min,
                                          children: [
                                            Flexible(
                                              child: Text(
                                                statusLabel,
                                                maxLines: 1,
                                                overflow: TextOverflow.ellipsis,
                                                textAlign: TextAlign.end,
                                                style: TextStyle(
                                                  color: hasLyrics
                                                      ? pal.accent
                                                      : pal.iconMuted,
                                                  fontSize: 13,
                                                  fontWeight: hasLyrics
                                                      ? FontWeight.w600
                                                      : FontWeight.w400,
                                                ),
                                              ),
                                            ),
                                            const SizedBox(width: 4),
                                            Text(
                                              '›',
                                              style: TextStyle(
                                                color: pal.iconMuted.withValues(
                                                  alpha: 0.85,
                                                ),
                                                fontSize: 17,
                                                height: 1.0,
                                              ),
                                            ),
                                          ],
                                        ),
                                      ),
                                    ],
                                  );
                                },
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              if (promptWarning != _PromptBudgetWarning.none) ...[
                const SizedBox(height: 6),
                Text(
                  promptWarning == _PromptBudgetWarning.prompt
                      ? s.radioPromptBudgetOverWarning
                      : s.radioCombinedTextBudgetWarning,
                  key: const Key('radio_tune_prompt_budget_warning'),
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(color: pal.warning, fontSize: 12),
                ),
              ],
              // Zone 3 · Borderless quality detent selector (Rolling retired)
              BraunSectionLabel(
                palette: pal,
                label: s.radioComposerPlaybackSection,
                padding: const EdgeInsets.only(top: 14, bottom: 6),
              ),
              BraunDetentBar<MusicRenderMode>(
                key: const Key('radio_render_mode_toggle'),
                palette: pal,
                borderless: true,
                selected: _renderMode,
                options: [
                  BraunDetentOption(
                    key: const Key('radio_tune_render_extreme'),
                    value: MusicRenderMode.extreme,
                    label: s.radioQualityI,
                  ),
                  BraunDetentOption(
                    key: const Key('radio_tune_render_turbo'),
                    value: MusicRenderMode.turbo,
                    label: s.radioQualityII,
                  ),
                  BraunDetentOption(
                    key: const Key('radio_tune_render_studio'),
                    value: MusicRenderMode.studio,
                    label: s.radioQualityIII,
                  ),
                ],
                onChanged: (m) {
                  HapticFeedback.selectionClick();
                  setState(() => _renderMode = m);
                },
              ),
              const SizedBox(height: 4),
            ],
          ),
        ),
      ),
    );
  }
}
