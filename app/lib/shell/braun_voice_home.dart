import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../features/tts_reading/home_playback_controller.dart';
import '../features/models/model_store_controller.dart';
import '../features/infinity_fm/music_radio_controller.dart';
import '../features/infinity_fm/music_radio_models.dart';
import '../core/l10n/app_strings.dart';
import '../core/capabilities/model_capabilities.dart';
import '../core/capabilities/terminal_workspace.dart';
import '../features/models/model_catalog.dart';
import '../features/models/model_guide_info.dart';
import '../features/tts_reading/reading_setup.dart';
import '../core/platform/voice_models.dart';
import '../features/voice_studio/role_api.dart';
import '../core/platform/bellbird_channels.dart';
import '../core/platform/tts_platform_channel.dart';
import '../core/design/morandi_palettes.dart';
import '../features/tts_reading/excerpt_editor_sheet.dart';
import '../features/infinity_fm/braun_punch_codec.dart';
import '../features/infinity_fm/braun_radio_import_sheet.dart';
import '../features/infinity_fm/braun_radio_share_sheet.dart';
import '../features/infinity_fm/fm_station_sheets.dart';
import '../features/infinity_fm/infinity_fm_workspace.dart';
import '../features/infinity_fm/lyric_stationery_sheet.dart';
import '../features/models/model_info_sheet.dart';
import '../features/infinity_fm/radio_library_sheet.dart';
import '../features/infinity_fm/radio_tune_sheet.dart';
import 'reading_settings_sheet.dart';
import 'terminal_boot_workspace.dart';
import '../features/tts_reading/tts_reading_workspace.dart';
import '../features/voice_studio/role_menu.dart';
import 'voice_header.dart';
import '../features/tts_reading/voice_list_sheet.dart';
import '../features/diagnostics/benchmark_page.dart';
import '../features/diagnostics/diagnostics_page.dart';
import '../features/models/model_selection_page.dart';
import '../features/voice_studio/role_editor.dart';

/// Single-page voice selection and audition controls.
class BraunVoiceHome extends StatefulWidget {
  const BraunVoiceHome({super.key, this.bridge, this.roleApi});
  final RoleApi? roleApi;
  final VoicePlatformBridge? bridge;

  @override
  State<BraunVoiceHome> createState() => _BraunVoiceHomeState();
}

class _BraunVoiceHomeState extends State<BraunVoiceHome>
    with WidgetsBindingObserver {
  late final VoicePlatformBridge _bridge;
  late final RoleApi? _roleApi =
      widget.roleApi ?? (widget.bridge == null ? RoleApi() : null);
  late final HomePlaybackController _ctrl;
  late final ModelStoreController _modelStore;
  late final MusicRadioController _musicCtrl;
  AppLanguageController? _ownedLanguageController;
  AppLanguageController? _languageController;
  bool _managingRole = false;
  bool _modelsOpenedDuringDeferral = false;
  bool _retryingCrashLoop = false;
  bool _drainingImportQueue = false;
  bool _importRecheckRequested = false;
  bool _pickingPoster = false;
  final List<
    ({
      bool ok,
      String code,
      int? tier,
      int? rotationDeg,
      Map<String, Object?>? payload,
    })
  >
  _localPosterImportQueue = [];
  static const MethodChannel _incomingChannel = MethodChannel(
    BellbirdChannels.tts,
  );

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    ModelCatalog.activeNotifier.addListener(_onCatalogChanged);
    unawaited(ModelCatalog.ensureBundledLoaded());
    _bridge = widget.bridge ?? AndroidVoicePlatformBridge();
    _ctrl = HomePlaybackController(
      bridge: _bridge,
      roleApi: _roleApi,
      isAppPaused: () =>
          WidgetsBinding.instance.lifecycleState == AppLifecycleState.paused,
      resolveSystemLanguageCode: () =>
          mounted ? AppStrings.of(context).languageCode : 'zh',
      resolveModelLabel: (status, locale) =>
          safeModelDisplayLabel(status, AppStrings.forLocale(locale)),
      onSelectionHaptic: HapticFeedback.selectionClick,
      onUnavailableHaptic: HapticFeedback.lightImpact,
    )..addListener(_onControllerChanged);
    _modelStore = ModelStoreController(
      bridge: _bridge,
      guide: _ctrl.modelGuideInfo,
      engineStatus: _ctrl.engineStatus,
      onEngineStateChanged: _ctrl.recheckModelPack,
    )..start();
    _musicCtrl = MusicRadioController(bridge: _bridge)
      ..addListener(_onControllerChanged);
    _incomingChannel.setMethodCallHandler(_handleNativeCall);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) unawaited(_drainPendingImportedPosters());
    });
  }

  Future<dynamic> _handleNativeCall(MethodCall call) async {
    if (!mounted) return null;
    if (call.method == 'musicPosterImported') {
      unawaited(_drainPendingImportedPosters());
    } else if (call.method == 'musicPosterImportBusy') {
      _showSnack(AppStrings.of(context).radioImportQueueBusySnack);
    }
    return null;
  }

  AppLanguageController get _effectiveLanguageController {
    final existing = _languageController;
    if (existing != null) return existing;
    final owned = _ownedLanguageController ??= AppLanguageController();
    _languageController = owned;
    _ctrl.attachLanguageController(owned);
    return owned;
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final scoped = AppLanguageScope.maybeOf(context);
    if (scoped != null && scoped != _languageController) {
      _languageController?.removeListener(_onLanguageChanged);
      _languageController = scoped;
      _ctrl.attachLanguageController(scoped);
      scoped.addListener(_onLanguageChanged);
    } else if (_languageController == null) {
      _effectiveLanguageController.addListener(_onLanguageChanged);
    }
    _ctrl.syncDefaultPassageForLocale(
      AppStrings.of(context).languageCode,
      stopIfChanged: true,
      notify: false,
    );
  }

  void _onControllerChanged() {
    final guide = _ctrl.modelGuideInfo;
    if (guide != null) {
      _modelStore.updateGuide(guide);
    }
    _modelStore.updateEngineStatus(_ctrl.engineStatus);
    final isMusic =
        _ctrl.engineStatus.ready &&
        _ctrl.capabilities.modality == ModelModality.music;
    if (isMusic && !_musicCtrl.active) {
      unawaited(
        _musicCtrl.activate(
          engineGeneration: _ctrl.engineStatus.engineGeneration,
        ),
      );
    } else if (isMusic && _musicCtrl.active) {
      _musicCtrl.onEngineGenerationChanged(
        _ctrl.engineStatus.engineGeneration,
      );
    } else if (!isMusic && _musicCtrl.active) {
      unawaited(_musicCtrl.deactivate());
    }
    if (isMusic) {
      _syncMusicAppearanceIfActive();
    }
    if (mounted) setState(() {});
  }

  void _syncMusicAppearanceIfActive() {
    if (!mounted ||
        !_ctrl.engineStatus.ready ||
        _ctrl.capabilities.modality != ModelModality.music) {
      return;
    }
    final s = AppStrings.of(context);
    final station = _musicCtrl.station;
    _ctrl.recordUiAppearance(
      paletteKey: station.palette.key,
      title: 'FM ${station.formattedFrequency} · ${station.displayName(s)}',
      modality: ModelModality.music,
      modelLabel: safeModelDisplayLabel(_ctrl.engineStatus, s),
    );
  }

  void _onCatalogChanged() {
    if (mounted) setState(() {});
  }

  void _onLanguageChanged() {
    if (!mounted) return;
    setState(() {
      _ctrl.syncDefaultPassageForLocale(
        AppStrings.of(context).languageCode,
        stopIfChanged: true,
        notify: false,
      );
    });
    _syncMusicAppearanceIfActive();
  }

  @override
  void dispose() {
    _localPosterImportQueue.clear();
    _incomingChannel.setMethodCallHandler(null);
    WidgetsBinding.instance.removeObserver(this);
    ModelCatalog.activeNotifier.removeListener(_onCatalogChanged);
    _languageController?.removeListener(_onLanguageChanged);
    _ownedLanguageController?.dispose();
    _ctrl.removeListener(_onControllerChanged);
    _ctrl.dispose();
    _modelStore.dispose();
    _musicCtrl.removeListener(_onControllerChanged);
    _musicCtrl.dispose();
    super.dispose();
  }

  @override
  void didChangeLocales(List<Locale>? locales) {
    if (!mounted) return;
    unawaited(_ctrl.refreshAppLanguage());
    if (_effectiveLanguageController.preference == AppLanguage.system) {
      setState(() {
        _ctrl.syncDefaultPassageForLocale(
          AppStrings.of(context).languageCode,
          stopIfChanged: true,
          notify: false,
        );
      });
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      unawaited(_ctrl.refreshAppLanguage());
      unawaited(_ctrl.refreshSystemTtsStatus());
      unawaited(_modelStore.syncActiveTransfer());
      unawaited(_drainPendingImportedPosters());
    } else if (state == AppLifecycleState.paused && _ctrl.phase.active) {
      unawaited(_ctrl.stopPreview());
    }
  }

  void _showSnack(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..clearSnackBars()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  Future<void> _selectVoice(VoiceItem voice, {bool fromSheet = false}) async {
    final outcome = await _ctrl.selectVoice(voice, fromSheet: fromSheet);
    if (outcome == VoiceSelectOutcome.failed && mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(AppStrings.of(context).switchVoiceFailedSnack)),
      );
    }
  }

  Future<void> _switchVoiceByDelta(int delta) async {
    final outcome = await _ctrl.switchVoiceByDelta(delta);
    if (outcome == VoiceSelectOutcome.failed && mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(AppStrings.of(context).switchVoiceFailedSnack)),
      );
    }
  }

  Future<void> _recheckModelPack() async {
    if (_ctrl.recheckingModel) return;
    HapticFeedback.selectionClick();
    final ready = await _ctrl.recheckModelPack();
    if (!ready && mounted) {
      _showSnack(AppStrings.of(context).modelGuideStillMissingSnack);
    }
  }

  Future<void> _openSettings() => _enableReading(openSheet: true);

  Future<void> _enableReading({bool openSheet = false}) async {
    if (!_ctrl.beginConfiguring()) return;
    try {
      if (_ctrl.phase.active) {
        await _ctrl.stopPreview();
        if (!mounted) return;
      } else {
        _ctrl.invalidatePendingRequests();
      }
      var showGuide = false;
      if (openSheet) {
        final action = await _showSettingsSheet();
        if (!mounted || action == null) return;
        showGuide = action == ReadingSettingsAction.guide;
      }
      if (!showGuide && _ctrl.reading.prompt == ReadingPrompt.unknown) {
        await _ctrl.refreshSystemTtsStatus();
        if (!mounted || _ctrl.reading.prompt != ReadingPrompt.unknown) return;
        showGuide = true;
      }
      final setup = _ctrl.reading.snapshot;
      if (showGuide || (!setup.opened && setup.enabled != true)) {
        final proceed = await showReadingGuide(
          context: context,
          palette: _ctrl.currentVoice.palette,
          languageController: _effectiveLanguageController,
        );
        if (!mounted || proceed != true) return;
      }
      var general = false;
      while (mounted) {
        final route = await _ctrl.launchSettings(general);
        if (!mounted ||
            route == SettingsDestination.tts ||
            route == SettingsDestination.general) {
          return;
        }
        final retry = await showReadingGuide(
          context: context,
          palette: _ctrl.currentVoice.palette,
          fallback: route,
          languageController: _effectiveLanguageController,
        );
        if (retry != true) return;
        general = route == SettingsDestination.manual;
      }
    } finally {
      _ctrl.endConfiguring();
    }
  }

  Future<void> _openVoiceSheet() async {
    await _ctrl.voiceLoad;
    if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
    final catalog = _ctrl.catalog;
    bool create = false;
    VoiceItem? manage;
    await showVoiceListSheet(
      context: context,
      voices: _ctrl.voices,
      playback: _ctrl.playback,
      onTap: (voice) => _selectVoice(voice, fromSheet: true),
      onCreate: catalog == null
          ? null
          : () {
              create = true;
              Navigator.pop(context);
            },
      onManage: (voice) {
        manage = voice;
        Navigator.pop(context);
      },
      languageController: _effectiveLanguageController,
    );
    if (!mounted || catalog == null || (!create && manage == null)) return;
    await _manageRole(manage);
  }

  Future<void> _manageRole(VoiceItem? voice) async {
    if (_managingRole ||
        !mounted ||
        ModalRoute.of(context)?.isCurrent != true) {
      return;
    }
    final api = _roleApi;
    final catalog = _ctrl.catalog;
    if (api == null || catalog == null) return;
    _managingRole = true;
    try {
      final langController = _effectiveLanguageController;
      final action = voice == null
          ? RoleAction.edit
          : await showRoleMenu(
              context,
              voice,
              languageController: langController,
            );
      if (!mounted || action == null) return;
      final deleting = action == RoleAction.delete;
      if (deleting &&
          !await confirmRoleDeletion(
            context,
            voice!,
            voice.voiceId == _ctrl.currentVoice.voiceId,
            languageController: langController,
          )) {
        return;
      }
      if (!mounted) return;
      if (_ctrl.phase.active) await _ctrl.stopPreview();
      if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
      try {
        if (action == RoleAction.exportAnchor) {
          await _exportRoleAnchor(api, voice!);
          return;
        }
        if (deleting) {
          await api.delete(voice!.voiceId);
        } else {
          final saved = await Navigator.push<bool>(
            context,
            MaterialPageRoute(
              builder: (_) => AppLanguageScope(
                controller: langController,
                child: RoleEditor(
                  api: api,
                  bridge: _bridge,
                  palette: voice?.palette ?? _ctrl.currentVoice.palette,
                  catalog: catalog,
                  initial: voice,
                  copy: action == RoleAction.duplicate,
                  sentence: _ctrl.passage.lines[_ctrl.activeLineIndex()],
                ),
              ),
            ),
          );
          if (saved != true) return;
        }
        final next = await api.load();
        if (!mounted) return;
        if (next == null || next.voices.isEmpty) {
          throw PlatformException(code: 'ROLE_UNAVAILABLE');
        }
        _ctrl.applyCatalogAfterRoleChange(next);
      } on PlatformException {
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              content: Text(AppStrings.of(context).updateRoleFailedSnack),
            ),
          );
        }
      } finally {
        await api.cleanup();
      }
    } finally {
      _managingRole = false;
    }
  }

  Future<void> _exportRoleAnchor(RoleApi api, VoiceItem voice) async {
    final s = AppStrings.of(context);
    try {
      final exported = await api.exportAnchorWav(
        voice.style!.source,
        s.voiceTitle(voice),
      );
      if (mounted && exported) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text(s.exportAnchorSuccessSnack)));
      }
    } on PlatformException {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text(s.exportAnchorFailedSnack)));
      }
    }
  }

  Future<void> _openRadioTuneSheet() async {
    if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
    final nextTune = await showRadioTuneSheet(
      context: context,
      palette: _musicCtrl.palette,
      currentTune: _musicCtrl.tune,
      languageController: _effectiveLanguageController,
      hooks: RadioComposerHooks(
        stations: _musicCtrl.stations,
        hasBuiltInOverride: _musicCtrl.studio.hasBuiltInOverride,
        lyricsNotebook: _musicCtrl.lyricsNotebook,
        probeRecords: _musicCtrl.probeRecords,
        onCreateStation: (data, paletteIndex, keyscale, timesignature) =>
            _musicCtrl.createCustomStation(
              frequencyMhz: data.frequencyMhz,
              name: data.name,
              caption: data.caption,
              bpm: data.bpm,
              paletteIndex: paletteIndex,
              keyscale: keyscale,
              timesignature: timesignature,
              select: false,
            ),
        onSaveStationEdit: (id, data) => _musicCtrl.saveStationEdit(
          id: id,
          frequencyMhz: data.frequencyMhz,
          customName: data.name,
          caption: data.caption,
          bpm: data.bpm,
          paletteIndex: data.paletteIndex,
        ),
        onRestoreBuiltInStation: _musicCtrl.restoreBuiltInStation,
        onDeleteCustomStation: _musicCtrl.deleteCustomStation,
        onSaveLyricDraft: ({id, required title, required rawLyrics}) =>
            _musicCtrl.saveLyricDraft(
              id: id,
              title: title,
              rawLyrics: rawLyrics,
            ),
        onProbeRenderMode: (mode, draftTune) =>
            _musicCtrl.probeRenderMode(mode, baseTune: draftTune),
        onImportPoster: () => unawaited(_pickAndImportPoster()),
        onShareStation: (st) => unawaited(_shareStationPoster(st)),
      ),
    );
    if (!mounted || nextTune == null) return;
    await _musicCtrl.applyTune(nextTune, startImmediately: true);
  }

  Future<void> _openFmBandDirectory() async {
    if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
    await showFmBandDirectorySheet(
      context: context,
      palette: _musicCtrl.palette,
      stations: _musicCtrl.stations,
      activeStationId: _musicCtrl.station.id,
      languageController: _effectiveLanguageController,
      onSelect: (st) => unawaited(_musicCtrl.selectPreset(st.id)),
      onEdit: (st) => unawaited(_editStationFromDirectory(st)),
    );
  }

  Future<void> _editStationFromDirectory(FmStation st) async {
    if (!mounted) return;
    final res = await showFmStationEditorSheet(
      context: context,
      palette: st.palette,
      allStations: _musicCtrl.stations,
      existingStation: st,
      hasBuiltInOverride: _musicCtrl.studio.hasBuiltInOverride(st.id),
      onShareStation: () => unawaited(_shareStationPoster(st)),
      languageController: _effectiveLanguageController,
    );
    if (!mounted || res == null) return;
    if (res is FmStationSaved) {
      final saved = await _musicCtrl.saveStationEdit(
        id: st.id,
        frequencyMhz: res.frequencyMhz,
        customName: res.name,
        caption: res.caption,
        bpm: res.bpm,
        paletteIndex: res.paletteIndex,
      );
      if (saved == null && mounted) {
        _showSnack(AppStrings.of(context).radioStudioSaveFailed);
      }
    } else if (res is FmStationRestored) {
      final ok = await _musicCtrl.restoreBuiltInStation(st.id);
      if (!ok && mounted) {
        _showSnack(AppStrings.of(context).radioStudioSaveFailed);
      }
    } else if (res is FmStationDeleted) {
      final ok = await _musicCtrl.deleteCustomStation(st.id);
      if (!ok && mounted) {
        _showSnack(AppStrings.of(context).radioStudioSaveFailed);
      }
    }
  }

  Future<void> _openRadioLibrarySheet({int initialTab = 0}) async {
    if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
    await Future.wait([
      _musicCtrl.loadFavorites(),
      _musicCtrl.loadSessionHistory(),
    ]);
    if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
    await showRadioStationLibrarySheet(
      context: context,
      palette: _musicCtrl.palette,
      listenable: _musicCtrl,
      favorites: _musicCtrl.favorites,
      recentTracks: _musicCtrl.recentTracks,
      lyrics: _musicCtrl.lyricsNotebook,
      stations: _musicCtrl.stations,
      stationStore: _musicCtrl.studio,
      playingFavoriteId: _musicCtrl.playingFavoriteId,
      playbackState: _musicCtrl.state,
      liveFavorites: () => _musicCtrl.favorites,
      liveRecentTracks: () => _musicCtrl.recentTracks,
      liveLyrics: () => _musicCtrl.lyricsNotebook,
      liveStations: () => _musicCtrl.stations,
      livePlayingFavoriteId: () => _musicCtrl.playingFavoriteId,
      livePlaybackState: () => _musicCtrl.state,
      initialTab: initialTab,
      languageController: _effectiveLanguageController,
      onPlayFavorite: (id) async {
        final ok = await _musicCtrl.playOrToggleFavorite(id);
        if (!ok && mounted && _musicCtrl.errorMessage != null) {
          _showSnack(AppStrings.of(context).radioFavoritePlayFailed);
        }
      },
      onDeleteFavorite: _musicCtrl.deleteFavorite,
      onShareFavorite: (fav) => unawaited(_shareFavoritePoster(fav)),
      onImportPoster: () => unawaited(_pickAndImportPoster()),
      onPlayCachedTrack: (id) => unawaited(_musicCtrl.playCachedTrack(id)),
      onPromoteCachedToFavorite: _musicCtrl.promoteCachedToFavorite,
      onSelectLyric: (draft) {
        final nextTune = _musicCtrl.tune.copyWith(
          customLyrics: draft.rawLyrics,
          activeLyricId: draft.id,
        );
        unawaited(_musicCtrl.applyTune(nextTune, startImmediately: true));
      },
      onSwitchToInstrumental: () {
        final nextTune = _musicCtrl.tune.copyWith(
          customLyrics: '',
          clearActiveLyricId: true,
        );
        unawaited(_musicCtrl.applyTune(nextTune));
      },
      onCreateLyric: () => unawaited(_createLyricFromLibrary()),
      onDeleteLyric: _musicCtrl.deleteLyricDraft,
    );
  }

  Future<void> _createLyricFromLibrary() async {
    if (!mounted) return;
    final res = await showLyricStationerySheet(
      context: context,
      palette: _musicCtrl.palette,
      initialTitle: '',
      initialRawLyrics: '',
      languageController: _effectiveLanguageController,
    );
    if (!mounted || res == null || res.rawLyrics.isEmpty) return;
    final draft = await _musicCtrl.saveLyricDraft(
      title: res.title,
      rawLyrics: res.rawLyrics,
    );
    if (!mounted) return;
    if (draft == null) {
      _showSnack(AppStrings.of(context).radioStudioSaveFailed);
      return;
    }
    if (!res.saveAndSing) return;
    await _musicCtrl.applyTune(
      _musicCtrl.tune.copyWith(
        customLyrics: draft.rawLyrics,
        activeLyricId: draft.id,
      ),
      startImmediately: true,
    );
  }

  Future<void> _saveCurrentRadioClip() async {
    final s = AppStrings.of(context);
    await _musicCtrl.saveCurrentClip(title: _musicCtrl.station.displayName(s));
  }

  Future<void> _shareCurrentRadioPoster() async {
    if (!mounted) return;
    final s = AppStrings.of(context);
    final favId = _musicCtrl.playingFavoriteId;
    if (favId != null && favId.isNotEmpty) {
      final fav = _musicCtrl.favorites.where((f) => f.id == favId).firstOrNull;
      if (fav == null) {
        _showSnack(s.radioShareFailedSnack);
        return;
      }
      await _shareFavoritePoster(fav);
      return;
    }
    final cachedId = _musicCtrl.playingCachedId;
    if (cachedId != null && cachedId.isNotEmpty) {
      final cached = _musicCtrl.recentTracks
          .where((t) => t.id == cachedId)
          .firstOrNull;
      final cachedStation = cached != null
          ? _musicCtrl.stations
                .where((st) => st.id == cached.presetId)
                .firstOrNull
          : null;
      final cachedLyric = cached?.lyricId != null
          ? _musicCtrl.lyricsNotebook
                .where((d) => d.id == cached!.lyricId)
                .firstOrNull
          : null;
      final payload = buildPunchPayloadForCachedTrack(
        cached,
        station: cachedStation,
        stationDisplayName: cachedStation?.displayName(s) ?? '',
        lyric: cachedLyric,
        fallbackTitle: s.radioPresetName(''),
      );
      await showBraunRadioShareSheet(
        context: context,
        palette: cachedStation?.palette ?? FmStation.defaultStations.first.palette,
        payload: payload,
        bridge: _bridge,
        isCustomStation: false,
        wavKind: 'cached',
        wavId: cachedId,
        languageController: _effectiveLanguageController,
      );
      return;
    }
    final station = _musicCtrl.station;
    final tune = _musicCtrl.tune;
      final payload = buildPunchPayloadForStation(
        station,
        displayName: station.displayName(s),
        seed: _musicCtrl.currentSeed,
        captionOverride: tune.effectiveCaption,
        bpmOverride: tune.effectiveBpm,
        lyricsOverride: tune.effectiveLyrics,
        isRolling: tune.rollingContinuation,
        // Preserve valid seed == 0 whenever an active track segment exists.
        isTrack: _musicCtrl.segmentId.isNotEmpty || _musicCtrl.currentSeed > 0,
        usesBuiltinCaption: !tune.hasCustomCaption,
      );
    await showBraunRadioShareSheet(
      context: context,
      palette: station.palette,
      payload: payload,
      bridge: _bridge,
      isCustomStation: !station.isBuiltIn,
      languageController: _effectiveLanguageController,
    );
  }

  Future<void> _shareStationPoster(FmStation station) async {
    if (!mounted) return;
    final s = AppStrings.of(context);
    final payload = buildPunchPayloadForStation(
      station,
      displayName: station.displayName(s),
      isTrack: false,
      usesBuiltinCaption:
          station.isBuiltIn && !_musicCtrl.studio.hasBuiltInOverride(station.id),
    );
    await showBraunRadioShareSheet(
      context: context,
      palette: station.palette,
      payload: payload,
      bridge: _bridge,
      isCustomStation: !station.isBuiltIn,
      languageController: _effectiveLanguageController,
    );
  }

  Future<void> _shareFavoritePoster(MusicFavorite fav) async {
    if (!mounted) return;
    final s = AppStrings.of(context);
    final station = _musicCtrl.stations
        .where((st) => st.id == fav.presetId)
        .firstOrNull;
    final lyric = fav.lyricId != null
        ? _musicCtrl.lyricsNotebook
              .where((d) => d.id == fav.lyricId)
              .firstOrNull
        : null;
    final payload = buildPunchPayloadForFavorite(
      fav,
      station: station,
      stationDisplayName: station?.displayName(s) ?? '',
      lyric: lyric,
      fallbackTitle: fav.formattedDuration,
    );
    await showBraunRadioShareSheet(
      context: context,
      palette: station?.palette ?? _musicCtrl.palette,
      payload: payload,
      bridge: _bridge,
      isCustomStation: false,
      wavKind: 'favorite',
      wavId: fav.id,
      languageController: _effectiveLanguageController,
    );
  }

  Future<void> _pickAndImportPoster() async {
    if (!mounted || _pickingPoster) return;
    _pickingPoster = true;
    try {
      final res = await _bridge.musicPickAndDecodePoster();
      if (!mounted) return;
      if (res.code == 'CANCELLED') {
        unawaited(_drainPendingImportedPosters());
        return;
      }
      _localPosterImportQueue.add(res);
      await _drainPendingImportedPosters();
    } finally {
      _pickingPoster = false;
    }
  }

  Future<void> _drainPendingImportedPosters() async {
    if (!mounted) return;
    if (_drainingImportQueue) {
      _importRecheckRequested = true;
      return;
    }
    // Acquire the single-consumer lock synchronously BEFORE the very first await.
    _drainingImportQueue = true;
    try {
      while (mounted) {
        _importRecheckRequested = false;
        ({
          bool ok,
          String code,
          int? tier,
          int? rotationDeg,
          Map<String, Object?>? payload,
        })?
        next;
        if (_localPosterImportQueue.isNotEmpty) {
          next = _localPosterImportQueue.removeAt(0);
        } else {
          next = await _bridge.musicConsumePendingImportedPoster();
        }
        if (!mounted) break;
        if (next == null) {
          if (_importRecheckRequested || _localPosterImportQueue.isNotEmpty) {
            continue;
          }
          break;
        }
        await _presentDecodedPosterResult(next);
      }
    } finally {
      _drainingImportQueue = false;
    }
  }

  Future<void> _presentDecodedPosterResult(
    ({bool ok, String code, int? tier, int? rotationDeg, Map<String, Object?>? payload}) res,
  ) async {
    if (!mounted || res.code == 'CANCELLED') return;
    final s = AppStrings.of(context);
    if (res.code == 'QUEUE_BUSY' || res.code == 'BUSY') {
      _showSnack(s.radioImportQueueBusySnack);
      return;
    }
    if (!res.ok) {
      _showSnack(s.radioImportFailedSnack);
      return;
    }
    final payload = parseDecodedPunchPayload(res.payload);
    if (payload == null) {
      _showSnack(s.radioImportFailedSnack);
      return;
    }
    await _musicCtrl.loadStudio();
    if (!mounted) return;
    final existingStations = _musicCtrl.stations;
    final builtinStation =
        (payload.builtinStationIdx >= 0 &&
            payload.builtinStationIdx <= BraunPunchCodec.maxBuiltinStationIdx)
        ? FmStation.defaultStations[payload.builtinStationIdx]
        : null;
    final reuseBuiltin =
        builtinStation != null &&
        payload.usesBuiltinCaption &&
        payload.caption.isEmpty;
    final resolved = reuseBuiltin
        ? (frequencyMhz: builtinStation.frequencyMhz, relocated: false)
        : resolveFreeFrequencyMhz(payload.frequencyMhz, existingStations);
    final action = await showBraunRadioImportSheet(
      context: context,
      payload: payload,
      tierId: res.tier ?? 0,
      resolvedFrequencyMhz: resolved.frequencyMhz,
      frequencyRelocated: resolved.relocated,
      languageController: _effectiveLanguageController,
    );
    if (!mounted || action == null) return;

    final displayTitle = payload.title.isNotEmpty
        ? payload.title
        : (payload.stationName.isNotEmpty
              ? payload.stationName
              : (builtinStation?.displayName(s) ??
                    'FM ${resolved.frequencyMhz.toStringAsFixed(1)}'));
    final effectiveCaption = payload.caption.isNotEmpty
        ? payload.caption
        : (builtinStation?.caption ?? _musicCtrl.station.caption);

    String targetStationId = _musicCtrl.station.id;
    FmStation? targetStation;
    if (reuseBuiltin) {
      targetStationId = builtinStation.id;
      targetStation = builtinStation;
    } else {
      // Always pass select: false so importAndPlay performs exactly ONE unified start with payload.seed.
      final created = await _musicCtrl.createCustomStation(
        frequencyMhz: resolved.frequencyMhz,
        name: (payload.stationName.isNotEmpty
                ? payload.stationName
                : displayTitle)
            .characters
            .take(12)
            .toString(),
        caption: effectiveCaption,
        bpm: payload.bpm,
        paletteIndex: payload.paletteIndex,
        keyscale: builtinStation?.keyscale ?? _musicCtrl.station.keyscale,
        timesignature:
            builtinStation?.timesignature ??
            _musicCtrl.station.timesignature,
        select: false,
      );
      if (!mounted) return;
      if (created == null) {
        _showSnack(s.radioStudioSaveFailed);
        return;
      }
      targetStationId = created.id;
      targetStation = created;
    }

    String? savedLyricId;
    var lyricSaveFailed = false;
    if (payload.lyrics.isNotEmpty) {
      final draft = await _musicCtrl.saveLyricDraft(
        title: displayTitle,
        rawLyrics: payload.lyrics,
      );
      if (!mounted) return;
      savedLyricId = draft?.id;
      lyricSaveFailed = draft == null;
    }

    if (action == BraunPosterImportAction.saveOnly) {
      if (reuseBuiltin && lyricSaveFailed) {
        _showSnack(s.radioStudioSaveFailed);
      } else if (lyricSaveFailed) {
        _showSnack(s.radioImportStationSavedLyricsFailedSnack);
      } else {
        _showSnack(s.radioImportSavedSnack);
      }
      return;
    }

    if (lyricSaveFailed) {
      _showSnack(s.radioImportStationSavedLyricsFailedSnack);
    }

    final nextTune = MusicTuneConfig(
      presetId: targetStationId,
      stationSnapshot: targetStation,
      customCaption: reuseBuiltin ? '' : effectiveCaption,
      customLyrics: payload.lyrics,
      activeLyricId: savedLyricId,
      bpm: payload.bpm,
      rollingContinuation: payload.isRolling,
      renderMode: _musicCtrl.tune.renderMode,
    );
    await _musicCtrl.applyTune(
      nextTune,
      startImmediately: true,
      // Honor explicit track seeds including valid seed == 0; pure station cards allocate fresh seed.
      seedOverride: payload.isTrack ? (payload.seed & 0xFFFFFFFF) : null,
    );
  }

  void _openExcerptSheet() {
    showExcerptEditorSheet(
      context: context,
      palette: _ctrl.currentVoice.palette,
      currentPassage: _ctrl.passage,
      languageController: _effectiveLanguageController,
      onSelectPassage: _ctrl.selectPassage,
    );
  }

  Future<void> _openModelSelectionPage() async {
    await Navigator.of(context).push<void>(
      MaterialPageRoute(
        builder: (_) => AppLanguageScope(
          controller: _effectiveLanguageController,
          child: ModelSelectionPage(
            bridge: _bridge,
            store: _modelStore,
            palette: _ctrl.currentVoice.palette,
            guide: _ctrl.modelGuideInfo ?? DeviceModelGuideInfo.fallback(),
            engineStatus: _ctrl.engineStatus,
            onboarding: false,
          ),
        ),
      ),
    );
    if (mounted) {
      await _ctrl.recheckModelPack();
    }
  }

  Future<void> _openModelInfoSheet() async {
    await _ctrl.voiceLoad;
    if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
    final switchModel = await showModelInfoSheet(
      context: context,
      palette: _ctrl.currentVoice.palette,
      voice: _ctrl.currentVoice,
      engineStatus: _ctrl.engineStatus,
      capabilities: _ctrl.capabilities,
      languageController: _effectiveLanguageController,
    );
    if (switchModel == true && mounted) {
      await _openModelSelectionPage();
    }
  }

  Future<ReadingSettingsAction?> _showSettingsSheet() async {
    final action = await showReadingSettings(
      context: context,
      palette: _ctrl.currentVoice.palette,
      setup: _ctrl.reading.snapshot,
      openBattery: _bridge.openHyperOsBatterySettings,
      openAutoStart: _bridge.openHyperOsAutoStartSettings,
      systemTtsEligible: _ctrl.capabilities.systemTtsEligible,
      engineStatus: _ctrl.engineStatus,
      languageController: _effectiveLanguageController,
      onSelectLanguage: _ctrl.selectAppLanguage,
    );
    if (!mounted || action == null) return null;
    if (action == ReadingSettingsAction.models) {
      await _openModelSelectionPage();
      return null;
    }
    if (action == ReadingSettingsAction.benchmark) {
      await Navigator.of(context).push<void>(
        MaterialPageRoute(
          builder: (_) => AppLanguageScope(
            controller: _effectiveLanguageController,
            child: BenchmarkPage(
              bridge: _bridge,
              palette: _ctrl.currentVoice.palette,
              engineStatus: _ctrl.engineStatus,
              guide: _ctrl.modelGuideInfo ?? DeviceModelGuideInfo.fallback(),
              onModelChanged: _ctrl.recheckModelPack,
            ),
          ),
        ),
      );
      if (mounted) {
        await _ctrl.recheckModelPack();
      }
      return null;
    }
    if (action == ReadingSettingsAction.diagnostics) {
      await Navigator.of(context).push<void>(
        MaterialPageRoute(
          builder: (_) => AppLanguageScope(
            controller: _effectiveLanguageController,
            child: DiagnosticsPage(
              bridge: _bridge,
              palette: _ctrl.currentVoice.palette,
            ),
          ),
        ),
      );
      return null;
    }
    return action;
  }

  void _jumpToLine(int lineIndex) {
    HapticFeedback.selectionClick();
    unawaited(_ctrl.jumpToLine(lineIndex));
  }

  TerminalWorkspace _resolveWorkspace({required bool showMissingModel}) {
    if (!showMissingModel && _ctrl.loading) {
      return TerminalBootWorkspace(
        knownModality: _ctrl.startupModality,
        palette: _ctrl.startupPalette,
        fromPalette: _ctrl.fromPalette,
        paletteEpoch: 'boot_${_ctrl.paletteEpoch}',
        initProgress: _ctrl.initProgress,
        showLoadingHint: _ctrl.showLoadingHint,
        onSwitchModel: _openModelSelectionPage,
      );
    }
    final capabilities = _ctrl.capabilities;
    if (!showMissingModel &&
        _ctrl.engineStatus.ready &&
        capabilities.modality == ModelModality.music) {
      return InfinityFmWorkspace(
        controller: _musicCtrl,
        onOpenTune: _openRadioTuneSheet,
        onOpenLibrary: _openRadioLibrarySheet,
        onOpenBandDirectory: _openFmBandDirectory,
        onSaveFavorite: () => unawaited(_saveCurrentRadioClip()),
        onSharePoster: () => unawaited(_shareCurrentRadioPoster()),
      );
    }
    return TtsReadingWorkspace(
      controller: _ctrl,
      capabilities: capabilities,
      requestId: _ctrl.requestId,
      isMounted: () => mounted,
      onOpenVoiceSheet: _openVoiceSheet,
      onCreateRole: () => _manageRole(null),
      onOpenExcerptSheet: _openExcerptSheet,
      onOpenSettings: _openSettings,
      onEnableReading: _enableReading,
      onSwitchVoiceByDelta: (delta) => unawaited(_switchVoiceByDelta(delta)),
      onOpenModelInfoSheet: _openModelInfoSheet,
      onJumpToLine: _jumpToLine,
    );
  }

  @override
  Widget build(BuildContext context) {
    final showMissingModel = _ctrl.missingModel;
    final workspace = _resolveWorkspace(showMissingModel: showMissingModel);
    final content = PaletteTransitionScope(
      fromPalette: workspace.fromPalette,
      targetPalette: workspace.targetPalette,
      epoch: workspace.paletteEpoch,
      builder: (context, pal) => _buildSurfaceScaffold(
        pal: pal,
        body: showMissingModel
            ? _buildMissingModelBranch(pal)
            : _buildReadyBranch(pal, workspace),
      ),
    );
    if (AppLanguageScope.maybeOf(context) != null) return content;
    return AppLanguageScope(
      controller: _effectiveLanguageController,
      child: content,
    );
  }

  Widget _buildSurfaceScaffold({
    required MorandiPalette pal,
    required Widget Function(bool compact, double maxHeight) body,
  }) {
    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: const SystemUiOverlayStyle(
        statusBarColor: Colors.transparent,
        statusBarIconBrightness: Brightness.light,
        systemNavigationBarColor: Colors.transparent,
        systemNavigationBarIconBrightness: Brightness.light,
      ),
      child: Scaffold(
        resizeToAvoidBottomInset: false,
        backgroundColor: pal.surfaceBottom,
        body: DecoratedBox(
          decoration: BoxDecoration(
            gradient: LinearGradient(
              begin: const Alignment(-0.4, -1),
              end: const Alignment(0.1, 1),
              colors: [pal.surfaceTop, pal.surfaceBottom],
            ),
          ),
          child: SafeArea(
            child: LayoutBuilder(
              builder: (context, bounds) =>
                  body(bounds.maxHeight < 640, bounds.maxHeight),
            ),
          ),
        ),
      ),
    );
  }

  Future<void> _openDiagnosticsPage() async {
    await Navigator.of(context).push<void>(
      MaterialPageRoute(
        builder: (_) => AppLanguageScope(
          controller: _effectiveLanguageController,
          child: DiagnosticsPage(
            bridge: _bridge,
            palette: _ctrl.currentVoice.palette,
          ),
        ),
      ),
    );
  }

  Future<void> _retryAfterCrashLoop() async {
    if (_retryingCrashLoop) return;
    setState(() => _retryingCrashLoop = true);
    try {
      final status = await _bridge.retryAfterCrashLoop();
      if (!mounted) return;
      if (status.ready) {
        _modelsOpenedDuringDeferral = false;
        await _ctrl.recheckModelPack();
      } else {
        _ctrl.applyEngineStatus(status);
      }
    } finally {
      if (mounted) {
        setState(() => _retryingCrashLoop = false);
      } else {
        _retryingCrashLoop = false;
      }
    }
  }

  Widget _buildCrashLoopBanner(MorandiPalette pal) {
    final s = AppStrings.of(context);
    return Container(
      key: const Key('crash_loop_recovery_banner'),
      margin: const EdgeInsets.fromLTRB(16, 12, 16, 4),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      decoration: BoxDecoration(
        color: pal.surfaceFlat.withValues(alpha: 0.92),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: pal.accent.withValues(alpha: 0.55)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: [
          Row(
            children: [
              Icon(Icons.shield_outlined, size: 18, color: pal.accent),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  s.crashLoopRecoveryTitle,
                  style: TextStyle(
                    color: pal.ink,
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Wrap(
            spacing: 8,
            runSpacing: 4,
            children: [
              FilledButton.icon(
                key: const Key('crash_loop_open_diagnostics'),
                onPressed: _openDiagnosticsPage,
                style: FilledButton.styleFrom(
                  backgroundColor: pal.accent,
                  foregroundColor: pal.surfaceBottom,
                  minimumSize: const Size(0, 36),
                ),
                icon: const Icon(Icons.bug_report_outlined, size: 16),
                label: Text(s.crashLoopCopyReport),
              ),
              OutlinedButton.icon(
                key: const Key('crash_loop_retry_init'),
                onPressed: _retryingCrashLoop ? null : _retryAfterCrashLoop,
                style: OutlinedButton.styleFrom(
                  foregroundColor: pal.ink,
                  side: BorderSide(color: pal.ink.withValues(alpha: 0.3)),
                  minimumSize: const Size(0, 36),
                ),
                icon: const Icon(Icons.refresh_rounded, size: 16),
                label: Text(s.crashLoopRetryInit),
              ),
            ],
          ),
        ],
      ),
    );
  }

  /// Full-screen missing-model onboarding branch (`!loading && !engineStatus.ready`).
  /// Keeps zero `VoiceHeader` and zero dead `PlayerControls` on screen.
  Widget Function(bool compact, double maxHeight) _buildMissingModelBranch(
    MorandiPalette pal,
  ) {
    final isDeferred = _ctrl.engineStatus.isCrashLoopDeferred;
    if (isDeferred && !_modelsOpenedDuringDeferral) {
      final s = AppStrings.of(context);
      return (compact, maxHeight) => Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _buildCrashLoopBanner(pal),
          Expanded(
            child: Center(
              child: TextButton.icon(
                key: const Key('crash_loop_open_models'),
                onPressed: () {
                  setState(() => _modelsOpenedDuringDeferral = true);
                },
                style: TextButton.styleFrom(foregroundColor: pal.ink),
                icon: const Icon(Icons.folder_open_outlined, size: 18),
                label: Text(s.modelSelectTitle),
              ),
            ),
          ),
        ],
      );
    }
    final page = ModelSelectionPage(
      bridge: _bridge,
      store: _modelStore,
      palette: pal,
      guide: _ctrl.modelGuideInfo ?? DeviceModelGuideInfo.fallback(),
      engineStatus: _ctrl.engineStatus,
      onboarding: true,
      rechecking: _ctrl.recheckingModel,
      onRecheck: _recheckModelPack,
      onOpenSettings: _openSettings,
    );
    if (!isDeferred) {
      return (compact, maxHeight) => page;
    }
    return (compact, maxHeight) => Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _buildCrashLoopBanner(pal),
        Expanded(child: page),
      ],
    );
  }

  Widget Function(bool compact, double maxHeight) _buildReadyBranch(
    MorandiPalette pal,
    TerminalWorkspace workspace,
  ) {
    final disableAnimations = MediaQuery.disableAnimationsOf(context);
    return (compact, maxHeight) => Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _buildHeaderSlot(pal, compact, workspace),
        Expanded(
          child: AnimatedSwitcher(
            duration: disableAnimations
                ? Duration.zero
                : const Duration(milliseconds: 260),
            switchInCurve: Curves.easeOutCubic,
            switchOutCurve: Curves.easeOutCubic,
            layoutBuilder: (Widget? currentChild, List<Widget> previousChildren) {
              return Stack(
                fit: StackFit.expand,
                alignment: Alignment.topCenter,
                children: <Widget>[
                  for (final child in previousChildren)
                    IgnorePointer(
                      ignoring: true,
                      child: ExcludeSemantics(
                        child: ExcludeFocus(child: child),
                      ),
                    ),
                  ?currentChild,
                ],
              );
            },
            child: KeyedSubtree(
              key: ValueKey('stage_${workspace.stageTransitionKey}'),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Expanded(child: workspace.buildCanvas(context, pal)),
                  if (workspace.showControls)
                    workspace.buildControls(context, pal, compact),
                  workspace.buildFooter(context, pal, compact, maxHeight),
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildHeaderSlot(
    MorandiPalette pal,
    bool compact,
    TerminalWorkspace workspace,
  ) {
    final s = AppStrings.of(context);
    final isBoot = workspace is TerminalBootWorkspace;
    final initTerminal = TerminalBootWorkspace.isTerminalStage(
      _ctrl.initProgress?.stage,
    );
    final showBootBadge = _ctrl.loading && _ctrl.showLoadingHint && !initTerminal;
    final modelLabel = isBoot
        ? (showBootBadge ? _ctrl.startupModelLabel : null)
        : (_ctrl.engineStatus.ready
              ? safeModelDisplayLabel(_ctrl.engineStatus, s)
              : null);
    final header = workspace.headerConfig(context);
    return VoiceHeader(
      palette: pal,
      voice: _ctrl.currentVoice,
      titleOverride: header.titleOverride,
      modelLabel: modelLabel,
      isMusic: header.isMusic,
      modalitySymbol: header.modalitySymbol,
      onSwitchModel: isBoot ? null : _openModelSelectionPage,
      htpActive: isBoot
          ? null
          : (_ctrl.engineStatus.ready ? _ctrl.engineStatus.htpActive : null),
      showLoadingBadge: showBootBadge,
      loadingBadgeLabel: isBoot ? s.engineCalibrationBadge : null,
      compact: compact,
      playing: header.playing,
      amplitude: header.amplitude,
      onSelect: header.onSelect,
      onCreate: header.onCreate,
      onShare: header.onShare,
      onSettings: _openSettings,
    );
  }
}

/// Animates Morandi palette transitions without ever assigning a changing
/// [ValueKey] above [Scaffold], [ModelSelectionPage], or reader subtrees.
@visibleForTesting
class PaletteTransitionScope extends StatefulWidget {
  const PaletteTransitionScope({
    super.key,
    required this.fromPalette,
    required this.targetPalette,
    required this.epoch,
    required this.builder,
  });

  final MorandiPalette fromPalette;
  final MorandiPalette targetPalette;
  final String epoch;
  final Widget Function(BuildContext context, MorandiPalette palette) builder;

  @override
  State<PaletteTransitionScope> createState() =>
      _PaletteTransitionScopeState();
}

class _PaletteTransitionScopeState extends State<PaletteTransitionScope>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;
  late final CurvedAnimation _animation;
  late MorandiPaletteTween _tween;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 450),
    );
    _animation = CurvedAnimation(
      parent: _controller,
      curve: Curves.easeOutCubic,
    );
    _tween = MorandiPaletteTween(
      begin: widget.fromPalette,
      end: widget.targetPalette,
    );
    if (widget.fromPalette != widget.targetPalette) {
      _controller.forward(from: 0.0);
    } else {
      _controller.value = 1.0;
    }
  }

  @override
  void didUpdateWidget(covariant PaletteTransitionScope oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.epoch != oldWidget.epoch ||
        widget.fromPalette != oldWidget.fromPalette ||
        widget.targetPalette != oldWidget.targetPalette) {
      _tween = MorandiPaletteTween(
        begin: widget.fromPalette,
        end: widget.targetPalette,
      );
      if (widget.fromPalette != widget.targetPalette) {
        _controller.forward(from: 0.0);
      } else {
        _controller.value = 1.0;
      }
    }
  }

  @override
  void dispose() {
    _animation.dispose();
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: _animation,
      builder: (context, _) =>
          widget.builder(context, _tween.evaluate(_animation)),
    );
  }
}
