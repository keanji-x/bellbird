import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../features/tts_reading/home_playback_controller.dart';
import '../features/models/model_store_controller.dart';
import '../features/infinity_fm/player/infinity_fm_coordinator.dart';
import '../features/infinity_fm/player/infinity_fm_workspace.dart';
import '../features/infinity_fm/player/music_radio_controller.dart';
import '../features/infinity_fm/player/music_radio_models.dart';
import '../features/infinity_fm/studio/fm_station_onboarding_page.dart';
import '../core/l10n/app_strings.dart';
import '../core/capabilities/model_capabilities.dart';
import '../core/capabilities/terminal_workspace.dart';
import '../features/models/model_catalog.dart';
import '../core/platform/models/model_benchmark.dart';
import '../core/platform/models/model_guide_info.dart';
import '../core/platform/models/reading_setup.dart';
import '../features/voice_studio/role_api.dart';
import '../core/platform/tts_platform_channel.dart';
import '../core/platform/voice_models.dart';
import '../core/design/morandi_palettes.dart';
import '../features/models/model_display_label.dart';
import 'reading_settings_sheet.dart';
import 'terminal_boot_workspace.dart';
import '../features/tts_reading/tts_reading_coordinator.dart';
import '../features/tts_reading/tts_reading_workspace.dart';
import 'voice_header.dart';
import '../features/diagnostics/benchmark_page.dart';
import '../features/diagnostics/diagnostics_page.dart';
import '../features/models/model_selection_page.dart';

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
  late final InfinityFmFlowCoordinator _musicCoordinator;
  late final TtsReadingFlowCoordinator _ttsCoordinator;
  AppLanguageController? _ownedLanguageController;
  AppLanguageController? _languageController;
  bool _modelsOpenedDuringDeferral = false;
  bool _retryingCrashLoop = false;
  bool _dependenciesReady = false;
  bool _didInitialModelUpdateCheck = false;
  int _musicActivateSeq = 0;
  bool _musicActivationLoaded = false;
  bool _musicOnboardingDismissed = false;
  Completer<void>? _musicActivationCompleter;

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
    _musicCoordinator = InfinityFmFlowCoordinator(
      controller: _musicCtrl,
      bridge: _bridge,
      isMounted: () => mounted,
      getContext: () => context,
      getLanguageController: () => _effectiveLanguageController,
      showSnack: _showSnack,
      awaitActivationReady: _awaitMusicActivationReady,
    );
    _ttsCoordinator = TtsReadingFlowCoordinator(
      controller: _ctrl,
      bridge: _bridge,
      roleApi: _roleApi,
      isMounted: () => mounted,
      getContext: () => context,
      getLanguageController: () => _effectiveLanguageController,
      onSwitchModel: _openModelSelectionPage,
    );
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
    _dependenciesReady = true;
    _maybeCheckModelUpdates();
  }

  void _maybeCheckModelUpdates({bool fromSettings = false}) {
    if (!mounted || !_dependenciesReady) return;
    if (!_ctrl.engineStatus.ready || _ctrl.engineStatus.isCrashLoopDeferred) {
      return;
    }
    if (!fromSettings && _didInitialModelUpdateCheck) return;
    _didInitialModelUpdateCheck = true;
    final source = AppStrings.of(context).isZh ? 'cn' : 'intl';
    unawaited(_modelStore.checkForModelUpdates(source: source));
  }

  void _onControllerChanged() {
    final guide = _ctrl.modelGuideInfo;
    if (guide != null) {
      _modelStore.updateGuide(guide);
    }
    _modelStore.updateEngineStatus(_ctrl.engineStatus);
    final isMusic =
        !_ctrl.modelSwitching &&
        _ctrl.engineStatus.ready &&
        _ctrl.capabilities.modality == ModelModality.music;
    if (isMusic && !_musicCtrl.active) {
      unawaited(_activateMusicController(_ctrl.engineStatus.engineGeneration));
    } else if (isMusic && _musicCtrl.active) {
      _musicCtrl.onEngineGenerationChanged(
        _ctrl.engineStatus.engineGeneration,
      );
      final hasLibraryOrPlayback =
          _musicCtrl.favorites.isNotEmpty ||
          _musicCtrl.recentTracks.isNotEmpty ||
          _musicCtrl.isPlaying ||
          _musicCtrl.isPaused ||
          _musicCtrl.state == MusicPlaybackState.error;
      if (hasLibraryOrPlayback) {
        _musicOnboardingDismissed = true;
      }
    } else if (!isMusic && _musicCtrl.active) {
      _musicActivateSeq++;
      _musicActivationLoaded = false;
      final pending = _musicActivationCompleter;
      _musicActivationCompleter = null;
      if (pending != null && !pending.isCompleted) pending.complete();
      unawaited(_musicCtrl.deactivate());
    }
    if (isMusic) {
      _syncMusicAppearanceIfActive();
    }
    _maybeCheckModelUpdates();
    if (mounted) setState(() {});
  }

  Future<bool> _awaitMusicActivationReady() async {
    final startSeq = _musicActivateSeq;
    final startGen = _ctrl.engineStatus.engineGeneration;
    final startModelKey = _ctrl.engineStatus.modelSourceKey;
    final startModelName = _ctrl.engineStatus.modelName;
    while (!_musicActivationLoaded && mounted) {
      final pending = _musicActivationCompleter;
      if (pending == null || pending.isCompleted) break;
      await pending.future;
    }
    return mounted &&
        _musicActivationLoaded &&
        _musicActivateSeq == startSeq &&
        _ctrl.engineStatus.ready &&
        _ctrl.engineStatus.engineGeneration == startGen &&
        _ctrl.engineStatus.modelSourceKey == startModelKey &&
        _ctrl.engineStatus.modelName == startModelName &&
        _ctrl.capabilities.modality == ModelModality.music &&
        _musicCtrl.active;
  }

  Future<void> _activateMusicController(int engineGen) async {
    final seq = ++_musicActivateSeq;
    _musicActivationLoaded = false;
    final prev = _musicActivationCompleter;
    if (prev != null && !prev.isCompleted) prev.complete();
    final completer = Completer<void>();
    _musicActivationCompleter = completer;
    try {
      await _musicCtrl.activate(engineGeneration: engineGen);
      if (!mounted || seq != _musicActivateSeq || !_musicCtrl.active) return;
      _musicActivationLoaded = true;
      if (_musicCtrl.favorites.isNotEmpty ||
          _musicCtrl.recentTracks.isNotEmpty ||
          _musicCtrl.state != MusicPlaybackState.idle ||
          _musicCtrl.continuousRadioActive ||
          _musicCtrl.coldIntroState != ColdIntroJobState.idle ||
          _musicCtrl.stationReadinessMap.values.any(
            (r) => r != StationReadiness.cold,
          )) {
        _musicOnboardingDismissed = true;
      }
      setState(() {});
    } finally {
      if (!completer.isCompleted) completer.complete();
      if (identical(_musicActivationCompleter, completer)) {
        _musicActivationCompleter = null;
      }
    }
  }

  bool get _shouldShowMusicOnboarding =>
      !_ctrl.missingModel &&
      !_ctrl.loading &&
      _ctrl.engineStatus.ready &&
      _ctrl.capabilities.modality == ModelModality.music &&
      _musicCtrl.active &&
      _musicActivationLoaded &&
      !_musicOnboardingDismissed &&
      _musicCtrl.favorites.isEmpty &&
      _musicCtrl.recentTracks.isEmpty &&
      _musicCtrl.state == MusicPlaybackState.idle &&
      !_musicCtrl.continuousRadioActive &&
      _musicCtrl.coldIntroState == ColdIntroJobState.idle &&
      _musicCtrl.stationReadinessMap.values.every(
        (r) => r == StationReadiness.cold,
      );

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
      title: station.shortDisplayName(s),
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
    _musicCoordinator.dispose();
    _ttsCoordinator.dispose();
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

  Future<void> _recheckModelPack() async {
    if (_ctrl.recheckingModel) return;
    HapticFeedback.selectionClick();
    final ready = await _ctrl.recheckModelPack();
    if (!ready && mounted) {
      _showSnack(AppStrings.of(context).modelGuideStillMissingSnack);
    }
  }

  Future<void> _openSettings() {
    if (!mounted || _ctrl.modelSwitching || _modelStore.switching) {
      return Future<void>.value();
    }
    return _enableReading(openSheet: true);
  }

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

  Future<void> _openBenchmarkFromModels({
    required String modelName,
    required String modelSourceKey,
    required EngineStatus engineStatus,
    required DeviceModelGuideInfo guide,
    ModelBenchmarkRecord? initialRecord,
    String? initialTargetLocalFileStamp,
    Future<void> Function()? onModelChanged,
  }) async {
    if (!mounted || _ctrl.modelSwitching || _modelStore.switching) return;
    await Navigator.of(context).push<ModelBenchmarkRecord?>(
      MaterialPageRoute(
        builder: (_) => AppLanguageScope(
          controller: _effectiveLanguageController,
          child: BenchmarkPage(
            bridge: _bridge,
            palette: _ctrl.currentVoice.palette,
            engineStatus: engineStatus,
            guide: guide,
            initialModelName: modelName,
            initialModelSourceKey: modelSourceKey,
            initialRecord: initialRecord,
            initialTargetLocalFileStamp: initialTargetLocalFileStamp,
            onModelChanged: onModelChanged,
          ),
        ),
      ),
    );
  }

  Future<void> _openModelSelectionPage() async {
    var switchTriggered = false;
    await Navigator.of(context).push<void>(
      MaterialPageRoute(
        builder: (routeContext) => AppLanguageScope(
          controller: _effectiveLanguageController,
          child: ModelSelectionPage(
            bridge: _bridge,
            store: _modelStore,
            palette: _ctrl.currentVoice.palette,
            guide: _ctrl.modelGuideInfo ?? DeviceModelGuideInfo.fallback(),
            engineStatus: _ctrl.engineStatus,
            onboarding: false,
            onOpenBenchmark: _openBenchmarkFromModels,
            onRequestModelSwitch:
                ({
                  required String fileName,
                  required ModelModality? targetModality,
                  required String? targetModelLabel,
                }) {
                  if (switchTriggered ||
                      !mounted ||
                      _ctrl.modelSwitching ||
                      _modelStore.switching ||
                      _modelStore.hasActiveTransfer) {
                    return;
                  }
                  switchTriggered = true;
                  if (Navigator.of(routeContext).canPop()) {
                    Navigator.of(routeContext).pop();
                  }
                  unawaited(
                    _runModelSwitchFromHome(
                      fileName: fileName,
                      targetModality: targetModality,
                      targetModelLabel: targetModelLabel,
                    ),
                  );
                },
          ),
        ),
      ),
    );
    if (mounted && !switchTriggered) {
      await _ctrl.recheckModelPack();
    }
  }

  Future<void> _runModelSwitchFromHome({
    required String fileName,
    required ModelModality? targetModality,
    required String? targetModelLabel,
  }) async {
    if (!mounted ||
        _ctrl.modelSwitching ||
        _modelStore.switching ||
        _modelStore.hasActiveTransfer) {
      return;
    }
    final token = _ctrl.beginModelSwitch(
      targetModality: targetModality,
      targetModelLabel: targetModelLabel,
    );
    final origin = Object();
    void onFeedback(ModelFeedback feedback) {
      if (!mounted || !identical(feedback.origin, origin)) return;
      _showSnack(formatModelFeedbackMessage(feedback, AppStrings.of(context)));
    }

    _modelStore.addFeedbackListener(onFeedback);
    try {
      await _modelStore.selectInstalledModel(fileName, origin: origin);
    } on Object {
      if (mounted) {
        _showSnack(AppStrings.of(context).modelSelectFailedSnack);
      }
    } finally {
      _modelStore.removeFeedbackListener(onFeedback);
      _ctrl.endModelSwitch(token);
    }
  }

  Future<ReadingSettingsAction?> _showSettingsSheet() async {
    if (!mounted || _ctrl.modelSwitching || _modelStore.switching) return null;
    _maybeCheckModelUpdates(fromSettings: true);
    final action = await showReadingSettings(
      context: context,
      palette: _ctrl.currentVoice.palette,
      setup: _ctrl.reading.snapshot,
      openBattery: _bridge.openHyperOsBatterySettings,
      openAutoStart: _bridge.openHyperOsAutoStartSettings,
      systemTtsEligible: _ctrl.capabilities.systemTtsEligible,
      showImportPoster: _ctrl.capabilities.modality == ModelModality.music,
      engineStatus: _ctrl.engineStatus,
      hasModelUpdates: _modelStore.hasAvailableUpdates,
      modelUpdatesListenable: _modelStore,
      resolveHasModelUpdates: () => _modelStore.hasAvailableUpdates,
      languageController: _effectiveLanguageController,
      onSelectLanguage: _ctrl.selectAppLanguage,
    );
    if (!mounted || action == null) return null;
    if (action == ReadingSettingsAction.importPoster) {
      unawaited(_musicCoordinator.importPoster());
      return null;
    }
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
        showSwitchModelAction: !_ctrl.modelSwitching,
        onSwitchModel: _openModelSelectionPage,
        modelShortName: _ctrl.startupModelLabel,
      );
    }
    final capabilities = _ctrl.capabilities;
    if (!showMissingModel &&
        _ctrl.engineStatus.ready &&
        capabilities.modality == ModelModality.music) {
      return InfinityFmWorkspace(
        controller: _musicCtrl,
        onOpenTune: _musicCoordinator.openTuneSheet,
        onOpenLibrary: _musicCoordinator.openLibrarySheet,
        onOpenBandDirectory: _musicCoordinator.openBandDirectory,
        onSaveFavorite: () => unawaited(_musicCoordinator.saveCurrentClip()),
        onSharePoster: () => unawaited(_musicCoordinator.shareCurrentPoster()),
        controlsEnabled: _musicActivationLoaded,
      );
    }
    return TtsReadingWorkspace(
      controller: _ctrl,
      capabilities: capabilities,
      requestId: _ctrl.requestId,
      isMounted: () => mounted,
      onOpenVoiceSheet: _ttsCoordinator.openVoiceSheet,
      onCreateRole: () => _ttsCoordinator.manageRole(null),
      onOpenExcerptSheet: _ttsCoordinator.openExcerptSheet,
      onOpenReadingLanguageSheet: _ttsCoordinator.openReadingLanguageSheet,
      onOpenSettings: _openSettings,
      onEnableReading: _enableReading,
      onSwitchVoiceByDelta: (delta) =>
          unawaited(_ttsCoordinator.switchVoiceByDelta(delta)),
      onOpenModelInfoSheet: _ttsCoordinator.openModelInfoSheet,
      onJumpToLine: _jumpToLine,
    );
  }

  @override
  Widget build(BuildContext context) {
    if (_shouldShowMusicOnboarding) {
      final onboarding = FirstTimeStationOnboardingPage(
        stations: _musicCtrl.stations,
        initialStationId: _musicCtrl.station.id,
        onOpenSettings: _openSettings,
        languageController: _effectiveLanguageController,
        onLoadStation: (station) {
          setState(() {
            _musicOnboardingDismissed = true;
          });
          unawaited(
            _musicCtrl.selectStation(station.id, startImmediately: true),
          );
        },
      );
      if (AppLanguageScope.maybeOf(context) != null) return onboarding;
      return AppLanguageScope(
        controller: _effectiveLanguageController,
        child: onboarding,
      );
    }
    final showMissingModel = _ctrl.missingModel;
    final workspace = _resolveWorkspace(showMissingModel: showMissingModel);
    final instantPaletteTransition =
        MediaQuery.disableAnimationsOf(context) ||
        (_ctrl.engineStatus.ready &&
            _ctrl.capabilities.modality == ModelModality.music &&
            (_musicCtrl.isPlaying || _musicCtrl.isGenerating));
    final content = PaletteTransitionScope(
      fromPalette: workspace.fromPalette,
      targetPalette: workspace.targetPalette,
      epoch: workspace.paletteEpoch,
      instant: instantPaletteTransition,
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
    final overlayIconBrightness =
        pal.isLight ? Brightness.dark : Brightness.light;
    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: SystemUiOverlayStyle(
        statusBarColor: Colors.transparent,
        statusBarBrightness: pal.isLight ? Brightness.light : Brightness.dark,
        statusBarIconBrightness: overlayIconBrightness,
        systemNavigationBarColor: Colors.transparent,
        systemNavigationBarIconBrightness: overlayIconBrightness,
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
      onOpenBenchmark: _openBenchmarkFromModels,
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
    final modelLabel = isBoot
        ? null
        : (_ctrl.engineStatus.ready
              ? safeModelDisplayLabel(_ctrl.engineStatus, s)
              : null);
    final header = workspace.headerConfig(context);
    return VoiceHeader(
      palette: pal,
      voice: _ctrl.currentVoice,
      titleOverride: header.titleOverride,
      modelLabel: modelLabel,
      eyebrowSuffix: isBoot ? null : header.eyebrowSuffix,
      isMusic: header.isMusic,
      modalitySymbol: header.modalitySymbol,
      onSwitchModel: isBoot ? null : _openModelSelectionPage,
      htpActive: isBoot
          ? null
          : (_ctrl.engineStatus.ready ? _ctrl.engineStatus.htpActive : null),
      showLoadingBadge: false,
      loadingBadgeLabel: null,
      compact: compact,
      playing: header.playing,
      amplitude: header.amplitude,
      onSelect: header.onSelect,
      onCreate: header.onCreate,
      onShare: header.onShare,
      onFavorite: header.onFavorite,
      isFavorited: header.isFavorited,
      savingFavorite: header.savingFavorite,
      onSettings: _openSettings,
      settingsEnabled: !(_ctrl.modelSwitching || _modelStore.switching),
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
    this.instant = false,
    required this.builder,
  });

  final MorandiPalette fromPalette;
  final MorandiPalette targetPalette;
  final String epoch;
  final bool instant;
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
    if (!widget.instant && widget.fromPalette != widget.targetPalette) {
      _controller.forward(from: 0.0);
    } else {
      _controller.value = 1.0;
    }
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if ((widget.instant || MediaQuery.disableAnimationsOf(context)) &&
        _controller.isAnimating) {
      _controller.value = 1.0;
    }
  }

  @override
  void didUpdateWidget(covariant PaletteTransitionScope oldWidget) {
    super.didUpdateWidget(oldWidget);
    final skipAnimation =
        widget.instant || MediaQuery.disableAnimationsOf(context);
    if (widget.epoch != oldWidget.epoch ||
        widget.fromPalette != oldWidget.fromPalette ||
        widget.targetPalette != oldWidget.targetPalette) {
      _tween = MorandiPaletteTween(
        begin: widget.fromPalette,
        end: widget.targetPalette,
      );
      if (!skipAnimation && widget.fromPalette != widget.targetPalette) {
        _controller.forward(from: 0.0);
      } else {
        _controller.value = 1.0;
      }
    } else if (skipAnimation && _controller.isAnimating) {
      _controller.value = 1.0;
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
    final skipAnimation =
        widget.instant || MediaQuery.disableAnimationsOf(context);
    return AnimatedBuilder(
      animation: _animation,
      builder: (context, _) => widget.builder(
        context,
        skipAnimation ? widget.targetPalette : _tween.evaluate(_animation),
      ),
    );
  }
}
