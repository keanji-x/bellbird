import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../features/tts_reading/home_playback_controller.dart';
import '../features/models/model_store_controller.dart';
import '../features/infinity_fm/music_radio_controller.dart';
import '../core/l10n/app_strings.dart';
import '../core/capabilities/model_capabilities.dart';
import '../features/models/model_catalog.dart';
import '../features/models/model_guide_info.dart';
import '../features/tts_reading/reading_setup.dart';
import '../core/platform/voice_models.dart';
import '../features/voice_studio/role_api.dart';
import '../core/platform/tts_platform_channel.dart';
import '../core/design/morandi_palettes.dart';
import '../features/tts_reading/excerpt_editor_sheet.dart';
import '../features/infinity_fm/infinity_fm_canvas.dart';
import '../features/models/model_info_sheet.dart';
import '../features/tts_reading/player_controls.dart';
import '../features/infinity_fm/radio_library_sheet.dart';
import '../features/infinity_fm/radio_tune_sheet.dart';
import 'reading_settings_sheet.dart';
import '../features/tts_reading/reading_window.dart';
import '../features/voice_studio/role_menu.dart';
import '../features/tts_reading/vertical_glass_vernier.dart';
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
      unawaited(_musicCtrl.activate());
    } else if (!isMusic && _musicCtrl.active) {
      unawaited(_musicCtrl.deactivate());
    }
    if (mounted) setState(() {});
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
  }

  @override
  void dispose() {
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
      unawaited(_ctrl.refreshSystemTtsStatus());
      unawaited(_modelStore.syncActiveTransfer());
    } else if (state == AppLifecycleState.paused && _ctrl.phase.active) {
      unawaited(_ctrl.stopPreview());
    }
  }

  void _showSnack(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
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
    );
    if (!mounted || nextTune == null) return;
    await _musicCtrl.applyTune(nextTune);
  }

  Future<void> _openRadioLibrarySheet({int initialTab = 0}) async {
    if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
    await _musicCtrl.loadFavorites();
    if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
    await showRadioStationLibrarySheet(
      context: context,
      palette: _musicCtrl.palette,
      activePresetId: _musicCtrl.preset.id,
      favorites: _musicCtrl.favorites,
      playingFavoriteId: _musicCtrl.playingFavoriteId,
      playbackState: _musicCtrl.state,
      initialTab: initialTab,
      languageController: _effectiveLanguageController,
      onSelectPreset: (presetId) => unawaited(_musicCtrl.selectPreset(presetId)),
      onPlayFavorite: (id) async {
        final ok = await _musicCtrl.playOrToggleFavorite(id);
        if (!ok && mounted && _musicCtrl.errorMessage != null) {
          _showSnack(AppStrings.of(context).radioFavoritePlayFailed);
        }
      },
      onDeleteFavorite: _musicCtrl.deleteFavorite,
    );
  }

  Future<void> _saveCurrentRadioClip() async {
    final s = AppStrings.of(context);
    await _musicCtrl.saveCurrentClip(title: _musicCtrl.preset.localizedName(s));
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

  @override
  Widget build(BuildContext context) {
    final showMissingModel = _ctrl.missingModel;
    final isMusic =
        !showMissingModel &&
        _ctrl.engineStatus.ready &&
        _ctrl.capabilities.modality == ModelModality.music;
    final targetPalette = isMusic
        ? _musicCtrl.palette
        : _ctrl.currentVoice.palette;
    final fromPalette = isMusic ? _musicCtrl.fromPalette : _ctrl.fromPalette;
    final paletteEpoch = isMusic
        ? 'music_${_musicCtrl.paletteEpoch}'
        : 'tts_${_ctrl.paletteEpoch}';
    final content = PaletteTransitionScope(
      fromPalette: fromPalette,
      targetPalette: targetPalette,
      epoch: paletteEpoch,
      builder: (context, pal) => _buildSurfaceScaffold(
        pal: pal,
        body: showMissingModel
            ? _buildMissingModelBranch(pal)
            : _buildReadyBranch(pal),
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

  /// Full-screen missing-model onboarding branch (`!loading && !engineStatus.ready`).
  /// Keeps zero `VoiceHeader` and zero dead `PlayerControls` on screen.
  Widget Function(bool compact, double maxHeight) _buildMissingModelBranch(
    MorandiPalette pal,
  ) {
    return (compact, maxHeight) => ModelSelectionPage(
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
  }

  Widget Function(bool compact, double maxHeight) _buildReadyBranch(
    MorandiPalette pal,
  ) {
    return (compact, maxHeight) {
      final request = _ctrl.requestId;
      final capabilities = _ctrl.capabilities;
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _buildHeaderSlot(pal, compact, capabilities),
          if (_ctrl.voicesUnavailable &&
              capabilities.modality == ModelModality.tts)
            Expanded(child: _voiceLoadError(pal))
          else ...[
            Expanded(child: _buildCanvasSlot(pal, capabilities)),
            _buildControlsSlot(
              pal,
              compact,
              request,
              capabilities,
            ),
          ],
          SizedBox(height: compact ? 12 : maxHeight * 0.076),
        ],
      );
    };
  }

  Widget _buildHeaderSlot(
    MorandiPalette pal,
    bool compact,
    ModelCapabilities capabilities,
  ) {
    final s = AppStrings.of(context);
    final initTerminal = _ctrl.initProgress?.stage == EngineInitStage.missing ||
        _ctrl.initProgress?.stage == EngineInitStage.failed;
    final modelLabel = _ctrl.engineStatus.ready
        ? safeModelDisplayLabel(_ctrl.engineStatus, s)
        : null;
    final isMusic = capabilities.modality == ModelModality.music;
    return VoiceHeader(
      palette: pal,
      voice: _ctrl.currentVoice,
      titleOverride: isMusic ? _musicCtrl.preset.localizedName(s) : null,
      modelLabel: modelLabel,
      isMusic: isMusic,
      onSwitchModel: _openModelSelectionPage,
      htpActive: _ctrl.engineStatus.ready ? _ctrl.engineStatus.htpActive : null,
      showLoadingBadge: _ctrl.loading && _ctrl.showLoadingHint && !initTerminal,
      compact: compact,
      playing: isMusic
          ? _musicCtrl.isPlaying
          : _ctrl.phase == PreviewPhase.playing,
      amplitude: isMusic ? _musicCtrl.amplitude : _ctrl.amplitude,
      onSelect: isMusic
          ? _openRadioLibrarySheet
          : capabilities.hasVoiceListAction
          ? _openVoiceSheet
          : null,
      onCreate: capabilities.canCreateRole && _ctrl.catalog != null
          ? () => _manageRole(null)
          : null,
      onSettings: _openSettings,
    );
  }

  Widget _buildCanvasSlot(
    MorandiPalette pal,
    ModelCapabilities capabilities,
  ) {
    return switch (capabilities.modality) {
      ModelModality.tts => AnimatedOpacity(
        opacity: _ctrl.loading && _ctrl.showLoadingHint ? 0.45 : 1.0,
        duration: const Duration(milliseconds: 240),
        child: _buildReader(pal, capabilities),
      ),
      ModelModality.music => InfinityFmCanvas(
        palette: pal,
        preset: _musicCtrl.preset,
        tune: _musicCtrl.tune,
        state: _musicCtrl.state,
        stage: _musicCtrl.stage,
        stageCurrent: _musicCtrl.stageCurrent,
        stageTotal: _musicCtrl.stageTotal,
        waitingForLatePrebuffer: _musicCtrl.waitingForLatePrebuffer,
        prebufferStage: _musicCtrl.prebufferStage,
        prebufferStageCurrent: _musicCtrl.prebufferStageCurrent,
        prebufferStageTotal: _musicCtrl.prebufferStageTotal,
        positionMs: _musicCtrl.positionMs,
        durationMs: _musicCtrl.durationMs,
        bufferedNext: _musicCtrl.bufferedNext,
        bufferedMs: _musicCtrl.bufferedMs,
        amplitude: _musicCtrl.amplitude,
        playingFavoriteId: _musicCtrl.playingFavoriteId,
        savedBannerActive: _musicCtrl.savedBannerActive,
        saveFailedBanner: _musicCtrl.saveFailedBanner,
        segmentsPlayed: _musicCtrl.segmentsPlayed,
        errorMessage: _musicCtrl.errorMessage,
        thermalLevel: _musicCtrl.thermalLevel,
        rollingContinuation: _musicCtrl.tune.rollingContinuation,
        onOpenTune: _openRadioTuneSheet,
      ),
    };
  }

  Widget _buildControlsSlot(
    MorandiPalette pal,
    bool compact,
    int request,
    ModelCapabilities capabilities,
  ) {
    if (capabilities.modality == ModelModality.music) {
      return InfinityFmControls(
        palette: pal,
        compact: compact,
        state: _musicCtrl.state,
        waitingForLatePrebuffer: _musicCtrl.waitingForLatePrebuffer,
        isFavorited: _musicCtrl.isCurrentSegmentFavorited,
        savingFavorite: _musicCtrl.savingFavorite,
        onTune: _openRadioTuneSheet,
        onSkip: () => unawaited(_musicCtrl.skipNext()),
        onPlayPause: () => unawaited(_musicCtrl.togglePlayPause()),
        onFavorite: () => unawaited(_saveCurrentRadioClip()),
        onLibrary: _openRadioLibrarySheet,
      );
    }
    return PlayerControls(
      palette: pal,
      compact: compact,
      phase: _ctrl.phase,
      capabilities: capabilities,
      roleMode: _ctrl.catalog != null,
      showWaitHint: _ctrl.showWaitHint,
      initProgress: _ctrl.initProgress,
      showLoadingHint: _ctrl.showLoadingHint,
      engineStatus: _ctrl.engineStatus,
      prompt: _ctrl.reading.prompt,
      hideMissingModelNotice: false,
      onEdit: _openExcerptSheet,
      onSettings: _openSettings,
      onEnable: _enableReading,
      onSkip: _switchVoiceByDelta,
      onPlay: () {
        if (mounted && request == _ctrl.requestId) {
          unawaited(_ctrl.togglePlayPause());
        }
      },
      onVoices: _openVoiceSheet,
      onModelInfo: _openModelInfoSheet,
    );
  }

  Widget _voiceLoadError(MorandiPalette palette) {
    final strings = AppStrings.of(context);
    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(strings.voicesUnavailable, style: TextStyle(color: palette.ink)),
          TextButton(
            key: const Key('voice_error_settings_btn'),
            onPressed: _openSettings,
            child: Text(
              strings.voiceSettingsTitle,
              style: TextStyle(color: palette.ink),
            ),
          ),
          TextButton(
            key: const Key('retry_voice_load'),
            onPressed: _ctrl.reloadVoices,
            child: Text(strings.retry, style: TextStyle(color: palette.accent)),
          ),
        ],
      ),
    );
  }

  Widget _buildReader(MorandiPalette pal, ModelCapabilities capabilities) {
    final activeLine = _ctrl.activeLineIndex();
    final visualProgress =
        _ctrl.scrubProgress ??
        _ctrl.timeline.sliderAt(activeLine, _ctrl.progress);
    return GestureDetector(
      behavior: HitTestBehavior.translucent,
      onHorizontalDragEnd: !capabilities.supportsVoiceSwitching
          ? null
          : (details) {
              final v = details.primaryVelocity ?? 0;
              if (v.abs() > 260) {
                unawaited(_switchVoiceByDelta(v < 0 ? 1 : -1));
              }
            },
      child: Stack(
        fit: StackFit.expand,
        children: [
          ReadingWindow(
            key: ObjectKey(_ctrl.passage),
            lines: _ctrl.passage.lines,
            activeLine: activeLine,
            ink: pal.ink,
            onSelect: _jumpToLine,
          ),
          Positioned(
            top: 46,
            bottom: 28,
            right: 2,
            width: 48,
            child: VerticalGlassVernier(
              key: const Key('vertical_glass_vernier'),
              palette: pal,
              progress: visualProgress,
              totalSeconds: _ctrl.totalSeconds,
              lineCount: _ctrl.passage.lines.length,
              onScrubUpdate: _ctrl.updateScrub,
              onScrubCancel: _ctrl.cancelScrub,
              onScrubEnd: _ctrl.finishScrub,
            ),
          ),
        ],
      ),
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
