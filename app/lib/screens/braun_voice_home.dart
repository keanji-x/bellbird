import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../controllers/home_playback_controller.dart';
import '../l10n/app_strings.dart';
import '../models/model_capabilities.dart';
import '../models/model_catalog.dart';
import '../models/model_guide_info.dart';
import '../models/reading_setup.dart';
import '../models/voice_models.dart';
import '../services/role_api.dart';
import '../services/tts_platform_channel.dart';
import '../theme/morandi_palettes.dart';
import '../widgets/excerpt_editor_sheet.dart';
import '../widgets/model_info_sheet.dart';
import '../widgets/player_controls.dart';
import '../widgets/player_symbol.dart';
import '../widgets/reading_settings_sheet.dart';
import '../widgets/reading_window.dart';
import '../widgets/role_menu.dart';
import '../widgets/vertical_glass_vernier.dart';
import '../widgets/voice_header.dart';
import '../widgets/voice_list_sheet.dart';
import 'benchmark_page.dart';
import 'diagnostics_page.dart';
import 'model_selection_page.dart';
import 'role_editor.dart';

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
            palette: _ctrl.currentVoice.palette,
            guide: _ctrl.modelGuideInfo ?? DeviceModelGuideInfo.fallback(),
            engineStatus: _ctrl.engineStatus,
            onboarding: false,
            onModelReady: _ctrl.recheckModelPack,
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
    final targetPalette = _ctrl.currentVoice.palette;
    final content = TweenAnimationBuilder<MorandiPalette>(
      key: ValueKey(_ctrl.paletteEpoch),
      tween: MorandiPaletteTween(begin: _ctrl.fromPalette, end: targetPalette),
      duration: const Duration(milliseconds: 450),
      curve: Curves.easeOutCubic,
      builder: (context, pal, _) => _buildSurfaceScaffold(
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
      palette: pal,
      guide: _ctrl.modelGuideInfo ?? DeviceModelGuideInfo.fallback(),
      engineStatus: _ctrl.engineStatus,
      onboarding: true,
      rechecking: _ctrl.recheckingModel,
      onRecheck: _recheckModelPack,
      onModelReady: _ctrl.recheckModelPack,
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
    return VoiceHeader(
      palette: pal,
      voice: _ctrl.currentVoice,
      modelLabel: modelLabel,
      isMusic: capabilities.modality == ModelModality.music,
      onSwitchModel: _openModelSelectionPage,
      htpActive: _ctrl.engineStatus.ready ? _ctrl.engineStatus.htpActive : null,
      showLoadingBadge: _ctrl.loading && _ctrl.showLoadingHint && !initTerminal,
      compact: compact,
      playing: _ctrl.phase == PreviewPhase.playing,
      amplitude: _ctrl.amplitude,
      onSelect: capabilities.hasVoiceListAction ? _openVoiceSheet : null,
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
      ModelModality.music => _buildMusicCanvasPlaceholder(pal),
    };
  }

  Widget _buildMusicCanvasPlaceholder(MorandiPalette pal) {
    final s = AppStrings.of(context);
    return Center(
      key: const Key('music_canvas_slot'),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 32),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            PlayerIcon(
              PlayerSymbol.waveform,
              size: 40,
              color: pal.accent.withValues(alpha: 0.85),
            ),
            const SizedBox(height: 16),
            Text(
              s.musicCanvasTitle,
              textAlign: TextAlign.center,
              style: TextStyle(
                color: pal.ink,
                fontSize: 18,
                fontWeight: FontWeight.w500,
                letterSpacing: -0.2,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              s.musicCanvasSubtitle,
              textAlign: TextAlign.center,
              style: TextStyle(
                color: pal.inkSecondary,
                fontSize: 13.5,
                height: 1.5,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildControlsSlot(
    MorandiPalette pal,
    bool compact,
    int request,
    ModelCapabilities capabilities,
  ) {
    if (capabilities.modality == ModelModality.music) {
      return _buildMusicControlsSlot(pal, compact);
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

  Widget _buildMusicControlsSlot(MorandiPalette pal, bool compact) {
    final s = AppStrings.of(context);
    return Padding(
      key: const Key('music_controls_slot'),
      padding: EdgeInsets.symmetric(
        horizontal: 24,
        vertical: compact ? 8 : 12,
      ),
      child: Center(
        child: SizedBox(
          height: 52,
          child: TextButton(
            key: const Key('model_info_btn'),
            onPressed: _openModelInfoSheet,
            style: TextButton.styleFrom(
              foregroundColor: pal.ink,
              padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 10),
              shape: StadiumBorder(
                side: BorderSide(
                  color: pal.ink.withValues(alpha: 0.16),
                  width: 0.8,
                ),
              ),
            ),
            child: FittedBox(
              fit: BoxFit.scaleDown,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(
                    Icons.layers_outlined,
                    size: 19,
                    color: pal.inkSecondary,
                  ),
                  const SizedBox(width: 8),
                  Text(
                    s.modelInfoTooltip,
                    maxLines: 1,
                    style: TextStyle(
                      color: pal.ink,
                      fontSize: 13.5,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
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
