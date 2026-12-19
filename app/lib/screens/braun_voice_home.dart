import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../l10n/app_strings.dart';
import '../models/model_guide_info.dart';
import '../models/passage_timeline.dart';
import '../models/voice_models.dart';
import '../models/reading_setup.dart';
import '../services/tts_platform_channel.dart';
import '../services/role_api.dart';
import '../widgets/role_menu.dart';
import 'diagnostics_page.dart';
import 'role_editor.dart';
import '../theme/morandi_palettes.dart';
import '../widgets/excerpt_editor_sheet.dart';
import '../widgets/model_pack_setup_card.dart';
import '../widgets/reading_settings_sheet.dart';
import '../widgets/voice_list_sheet.dart';
import '../widgets/player_controls.dart';
import '../widgets/voice_header.dart';
import '../widgets/vertical_glass_vernier.dart';
import '../widgets/reading_window.dart';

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
  AppLanguageController? _ownedLanguageController;
  AppLanguageController? _languageController;
  int _languageRevision = 0;
  String? _lastLanguageCode;
  RoleCatalog? _catalog;
  bool _initialCleanup = true;
  StreamSubscription<PreviewPlaybackEvent>? _playbackSub;

  List<VoiceItem> _voices = const [];
  late final _playback = ValueNotifier<VoicePlayback>((
    voice: VoiceItem.placeholder,
    phase: PreviewPhase.loading,
    amplitude: 0.0,
  ));
  VoiceItem get _currentVoice => _playback.value.voice;
  PreviewPhase get _phase => _playback.value.phase;
  int _requestId = 0;
  double _retryProgress = 0;
  bool _loading = true;
  bool _showWaitHint = false;
  Timer? _hintTimer;
  VoiceItem? _pendingVoice;
  int _selectionRevision = 0;
  late Future<void> _voiceLoad;
  final _reading = ReadingSetupState();
  Timer? _confirmationTimer;
  Future<SettingsDestination>? _launch;
  bool _configuring = false;
  bool _managingRole = false;
  int _refreshRevision = 0;
  EngineStatus _engineStatus = const EngineStatus(ready: false);
  DeviceModelGuideInfo? _modelGuideInfo;
  bool _recheckingModel = false;

  late PassageTimeline _timeline;
  SamplePassage get _passage => _timeline.passage;

  double? _scrubProgress;
  double _progress = 0.0;
  int _totalSeconds = 12;

  MorandiPalette _fromPalette = MorandiPalette.defaultSurface;
  int _paletteEpoch = 0;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _bridge = widget.bridge ?? AndroidVoicePlatformBridge();
    _timeline = PassageTimeline(SamplePassage.defaultForLanguage());
    _recomputeEstimatedSeconds();
    _subscribePlayback();
    _voiceLoad = _hydrateFromNative();
  }

  AppLanguageController get _effectiveLanguageController {
    final existing = _languageController;
    if (existing != null) return existing;
    final owned = _ownedLanguageController ??= AppLanguageController();
    _languageController = owned;
    return owned;
  }

  String _languageCodeForContext() {
    if (!mounted) return 'zh';
    final controller = _languageController;
    final pref = controller?.preference ?? AppLanguage.system;
    return switch (pref) {
      AppLanguage.en => 'en',
      AppLanguage.es => 'es',
      AppLanguage.zh => 'zh',
      AppLanguage.system => AppStrings.of(context).languageCode,
    };
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final scoped = AppLanguageScope.maybeOf(context);
    if (scoped != null && scoped != _languageController) {
      _languageController?.removeListener(_onLanguageChanged);
      _languageController = scoped;
      scoped.addListener(_onLanguageChanged);
    } else if (_languageController == null) {
      final owned = _effectiveLanguageController;
      owned.addListener(_onLanguageChanged);
    }
    _syncDefaultPassageForLocale(stopIfChanged: true);
  }

  void _onLanguageChanged() {
    if (!mounted) return;
    setState(() {
      _syncDefaultPassageForLocale(stopIfChanged: true);
    });
  }

  void _syncDefaultPassageForLocale({bool stopIfChanged = false}) {
    final languageCode = AppStrings.of(context).languageCode;
    final previous = _lastLanguageCode;
    _lastLanguageCode = languageCode;
    if (previous == null || previous == languageCode) return;
    if (!_passage.isCustom) {
      final expected = _defaultPassageFor(_currentVoice, languageCode);
      if (expected.id != _passage.id) {
        _timeline = PassageTimeline(expected);
        _progress = 0.0;
        _recomputeEstimatedSeconds();
        if (stopIfChanged && _phase.active) {
          unawaited(_stopPreview());
        }
      }
    }
  }

  SamplePassage _defaultPassageFor(VoiceItem voice, String languageCode) {
    final voiceLang = voice.style == null && !voice.isPlaceholder
        ? voice.languageTag
        : null;
    return SamplePassage.defaultForLanguage(
      languageCode: languageCode,
      voiceLanguageTag: voiceLang,
    );
  }

  void _saveUiAppearance(VoiceItem voice) {
    if (voice.isPlaceholder) return;
    final localizedTitle = AppStrings.forLocale(
      Locale(_languageCodeForContext()),
    ).voiceTitle(voice);
    unawaited(
      _bridge.saveUiAppearance(
        paletteKey: voice.palette.key,
        title: localizedTitle,
      ),
    );
  }

  Future<void> _selectAppLanguage(AppLanguage next) async {
    _languageRevision++;
    _effectiveLanguageController.setPreference(next);
    await _bridge.setAppLanguage(next.storageKey);
    if (mounted) _saveUiAppearance(_currentVoice);
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _languageController?.removeListener(_onLanguageChanged);
    _ownedLanguageController?.dispose();
    _confirmationTimer?.cancel();
    _hintTimer?.cancel();
    _playbackSub?.cancel();
    _playback.dispose();
    _bridge.stopPreview();
    super.dispose();
  }

  @override
  void didChangeLocales(List<Locale>? locales) {
    if (!mounted) return;
    if (_effectiveLanguageController.preference == AppLanguage.system) {
      setState(() {
        _syncDefaultPassageForLocale(stopIfChanged: true);
      });
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      _refreshSystemTtsStatus();
    } else if (state == AppLifecycleState.paused && _phase.active) {
      _stopPreview();
    }
  }

  void _setPreview(
    PreviewPhase phase, {
    double amplitude = 0,
    VoiceItem? voice,
  }) {
    if (!phase.waiting) {
      _hintTimer?.cancel();
      _showWaitHint = false;
    } else if (!_phase.waiting) {
      _hintTimer = Timer(const Duration(milliseconds: 500), () {
        if (mounted && _phase.waiting) setState(() => _showWaitHint = true);
      });
    }
    _playback.value = (
      voice: voice ?? _currentVoice,
      phase: phase,
      amplitude: amplitude,
    );
  }

  void _subscribePlayback() {
    _playbackSub = _bridge.playbackEvents.listen(
      (event) {
        if (!mounted || event.requestId != _requestId || !_phase.active) return;
        setState(() {
          _engineStatus = _engineStatus.withAcceleration(event.htpActive);
          if (event.failed) {
            _setPreview(PreviewPhase.failed);
            return;
          }
          if (event.progress >= 0.0) _progress = event.progress.clamp(0.0, 1.0);
          if (event.totalMs > 0) {
            _totalSeconds = (event.totalMs / 1000).round().clamp(1, 3599);
          }
          if (event.completed) _progress = 0;
          if (event.playing && !event.completed) {
            _setPreview(PreviewPhase.playing, amplitude: event.amplitude);
          } else {
            _setPreview(PreviewPhase.ready);
          }
        });
      },
      onError: (_) {
        if (mounted && _phase.active) {
          setState(() => _setPreview(PreviewPhase.failed));
        }
      },
    );
  }

  Future<void> _hydrateFromNative() async {
    final revision = _refreshRevision;
    final langRevision = _languageRevision;

    // Stage 1: restore language and last-known neutral
    // appearance without waiting on EngineBridge.ensureInitialized().
    final startup = await _bridge.getStartupSnapshot();
    if (!mounted) return;
    if (langRevision == _languageRevision) {
      _effectiveLanguageController.setPreference(
        AppLanguage.fromStorageKey(startup.appLanguage),
      );
    }
    final cachedPalette = MorandiPalette.byKey(startup.paletteKey);
    if (_loading && (cachedPalette != null || startup.title != null)) {
      final shellVoice = VoiceItem.shell(
        palette: cachedPalette ?? MorandiPalette.defaultSurface,
        title: startup.title ?? VoiceItem.placeholder.title,
      );
      setState(() {
        _fromPalette = shellVoice.palette;
        _paletteEpoch++;
        _playback.value = (voice: shellVoice, phase: _phase, amplitude: 0.0);
        if (!_passage.isCustom) {
          _timeline = PassageTimeline(
            _defaultPassageFor(shellVoice, _languageCodeForContext()),
          );
          _recomputeEstimatedSeconds();
        }
      });
    }

    // Stage 2 (authoritative): wait once on engine init, then load the catalog
    // strictly according to reported engine capabilities.
    final engineStatus = await _bridge.getEngineStatus();
    if (!mounted) return;

    if (!engineStatus.ready) {
      final modelGuide = await _bridge.getDeviceModelGuideInfo();
      if (!mounted) return;
      final languageCode = _languageCodeForContext();
      setState(() {
        if (revision == _refreshRevision) {
          _engineStatus = engineStatus;
          _modelGuideInfo = modelGuide;
          _reading.refresh(startup.readingSetup, modelReady: false);
        }
        _catalog = null;
        _voices = const [];
        _loading = false;
        _fromPalette = MorandiPalette.defaultSurface;
        _paletteEpoch++;
        _playback.value = (
          voice: VoiceItem.placeholder,
          phase: PreviewPhase.ready,
          amplitude: 0.0,
        );
        if (!_passage.isCustom) {
          _timeline = PassageTimeline(
            _defaultPassageFor(VoiceItem.placeholder, languageCode),
          );
        }
        _recomputeEstimatedSeconds();
      });
      return;
    }

    final (catalog, voices, activeId) = await _loadVoices(engineStatus);
    if (!mounted) return;
    final matchedIdx = voices.indexWhere((v) => v.voiceId == activeId);
    final activeVoice = voices.isEmpty
        ? VoiceItem.placeholder
        : voices[matchedIdx >= 0 ? matchedIdx : 0];
    final languageCode = _languageCodeForContext();
    _saveUiAppearance(activeVoice);

    setState(() {
      if (revision == _refreshRevision) {
        _engineStatus = engineStatus;
        _modelGuideInfo = null;
        _reading.refresh(startup.readingSetup, modelReady: true);
      }
      _catalog = catalog;
      _voices = voices;
      _loading = false;
      _fromPalette = activeVoice.palette;
      _playback.value = (
        voice: activeVoice,
        phase: _phase == PreviewPhase.queued
            ? PreviewPhase.queued
            : PreviewPhase.ready,
        amplitude: 0.0,
      );
      if (!_passage.isCustom) {
        _timeline = PassageTimeline(
          _defaultPassageFor(activeVoice, languageCode),
        );
      }
      _recomputeEstimatedSeconds();
    });
  }

  Future<(RoleCatalog?, List<VoiceItem>, String)> _loadVoices(
    EngineStatus status,
  ) async {
    if (status.supportsStyleControl && _roleApi != null) {
      final catalog = await _readRoles();
      if (catalog != null && catalog.voices.isNotEmpty) {
        return (catalog, catalog.voices, catalog.activeId);
      }
    }
    final (voices, defaultId) = await (
      _bridge.listVoices(),
      _bridge.getDefaultVoiceId(),
    ).wait;
    return (null, voices, defaultId);
  }

  bool get _voicesUnavailable =>
      !_loading && _engineStatus.ready && _voices.isEmpty;

  Future<void> _reloadVoices() async {
    if (_loading) return;
    ++_refreshRevision;
    setState(() {
      _loading = true;
      _setPreview(PreviewPhase.loading);
    });
    _voiceLoad = _hydrateFromNative();
    await _voiceLoad;
  }

  Future<void> _refreshSystemTtsStatus() async {
    // Avoid a resume racing first-load state and overwriting a queued request.
    if (_loading) {
      await _voiceLoad;
      if (!mounted) return;
    }
    final revision = ++_refreshRevision;
    // A rapid return can race the method-channel response.
    await _launch;
    if (!mounted || revision != _refreshRevision) return;
    final (setup, status) = await (
      _bridge.readingSetup(),
      _bridge.getEngineStatus(),
    ).wait;
    if (!mounted || revision != _refreshRevision) return;
    final guide = status.ready ? null : await _bridge.getDeviceModelGuideInfo();
    if (!mounted || revision != _refreshRevision) return;
    setState(() {
      _engineStatus = status;
      _modelGuideInfo = status.ready ? null : guide;
      _reading.refresh(setup, modelReady: status.ready);
      if (!status.ready) {
        _catalog = null;
        _voices = const [];
        _fromPalette = MorandiPalette.defaultSurface;
        _paletteEpoch++;
        _playback.value = (
          voice: VoiceItem.placeholder,
          phase: PreviewPhase.ready,
          amplitude: 0.0,
        );
      }
    });
    _confirmationTimer?.cancel();
    if (_reading.prompt == ReadingPrompt.confirmed) {
      _confirmationTimer = Timer(const Duration(seconds: 3), () {
        if (mounted) setState(_reading.dismissConfirmation);
      });
    }
    if (_voicesUnavailable) await _reloadVoices();
  }

  void _showGuideSnack(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  Future<void> _openModelGuideUrl() async {
    final url =
        _modelGuideInfo?.downloadUrl ?? DeviceModelGuideInfo.defaultDownloadUrl;
    final opened = await _bridge.openExternalUrl(url);
    if (!opened && mounted) {
      await Clipboard.setData(ClipboardData(text: url));
      if (!mounted) return;
      _showGuideSnack(AppStrings.of(context).modelGuideBrowserFallbackSnack);
    }
  }

  Future<void> _copyModelGuideUrl() async {
    final url =
        _modelGuideInfo?.downloadUrl ?? DeviceModelGuideInfo.defaultDownloadUrl;
    HapticFeedback.selectionClick();
    await Clipboard.setData(ClipboardData(text: url));
    if (!mounted) return;
    _showGuideSnack(AppStrings.of(context).modelGuideLinkCopiedSnack);
  }

  Future<void> _recheckModelPack() async {
    if (_recheckingModel) return;
    HapticFeedback.selectionClick();
    setState(() => _recheckingModel = true);
    try {
      await _refreshSystemTtsStatus();
      if (!mounted) return;
      if (!_engineStatus.ready) {
        _showGuideSnack(AppStrings.of(context).modelGuideStillMissingSnack);
      }
    } finally {
      if (mounted) {
        setState(() => _recheckingModel = false);
      }
    }
  }

  Future<SettingsDestination> _launchSettings(bool general) async {
    final route = await _bridge.openTtsSettings(general: general);
    if (route == SettingsDestination.tts ||
        route == SettingsDestination.general) {
      _reading.openedSettings();
    }
    return route;
  }

  Future<void> _openSettings() => _enableReading(openSheet: true);

  Future<void> _enableReading({bool openSheet = false}) async {
    if (_configuring) return;
    _configuring = true;
    try {
      // Invalidate queued starts and delayed voice selections before navigation.
      if (_phase.active) {
        await _stopPreview();
        if (!mounted) return;
      } else {
        setState(() => ++_requestId);
      }
      var showGuide = false;
      if (openSheet) {
        final action = await _showSettingsSheet();
        if (!mounted || action == null) return;
        showGuide = action == ReadingSettingsAction.guide;
      }
      if (!showGuide && _reading.prompt == ReadingPrompt.unknown) {
        await _refreshSystemTtsStatus();
        if (!mounted || _reading.prompt != ReadingPrompt.unknown) return;
        showGuide = true;
      }
      final setup = _reading.snapshot;
      if (showGuide || (!setup.opened && setup.enabled != true)) {
        final proceed = await showReadingGuide(
          context: context,
          palette: _currentVoice.palette,
          languageController: _effectiveLanguageController,
        );
        if (!mounted || proceed != true) return;
      }
      var general = false;
      while (mounted) {
        _launch = _launchSettings(general);
        final route = await _launch;
        if (!mounted ||
            route == SettingsDestination.tts ||
            route == SettingsDestination.general) {
          return;
        }
        final retry = await showReadingGuide(
          context: context,
          palette: _currentVoice.palette,
          fallback: route,
          languageController: _effectiveLanguageController,
        );
        if (retry != true) return;
        general = route == SettingsDestination.manual;
      }
    } finally {
      _launch = null;
      _configuring = false;
    }
  }

  void _recomputeEstimatedSeconds() {
    final chars = _timeline.text.replaceAll(RegExp(r'\s+'), '').length;
    final secs = (chars.clamp(1, 5000) * 0.18).round();
    _totalSeconds = secs.clamp(2, 120);
  }

  Future<void> _switchVoiceByDelta(int delta) async {
    // Resolve relative to the persisted selection, never to the fallback list.
    await _voiceLoad;
    if (!mounted || _voices.length <= 1) return;
    final index = _voices.indexOf(_pendingVoice ?? _currentVoice);
    await _selectVoice(_voices[(index + delta) % _voices.length]);
  }

  Future<void> _selectVoice(VoiceItem voice, {bool fromSheet = false}) async {
    if (_pendingVoice == null && voice == _currentVoice) {
      if (fromSheet) await _togglePlayPause();
      return;
    }
    if (!_engineStatus.ready) return;
    // MethodChannel writes are ordered. Only the latest tap should start audio.
    final requestAtSelection = _requestId;
    final revision = ++_selectionRevision;
    _pendingVoice = voice;
    try {
      if (voice.style != null) {
        await _roleApi!.select(voice.voiceId);
      } else {
        await _bridge.setDefaultVoiceId(voice.voiceId);
      }
    } on PlatformException {
      if (mounted && revision == _selectionRevision) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(AppStrings.of(context).switchVoiceFailedSnack),
          ),
        );
      }
      return;
    } finally {
      if (revision == _selectionRevision) _pendingVoice = null;
    }
    if (!mounted || revision != _selectionRevision) return;

    HapticFeedback.selectionClick();
    final keep =
        _passage.isCustom || voice.languageTag == _currentVoice.languageTag;
    final play =
        (_phase.active || (fromSheet && requestAtSelection == _requestId)) &&
        WidgetsBinding.instance.lifecycleState != AppLifecycleState.paused;
    // Before audio starts, the visual focus may be a placeholder line.
    final resume = switch (_phase) {
      _ when !play || !keep => 0.0,
      PreviewPhase.queued || PreviewPhase.generating => _retryProgress,
      _ => _timeline.startOf(_activeLineIndex()),
    };
    final languageCode = _languageCodeForContext();
    _saveUiAppearance(voice);
    setState(() {
      _fromPalette = _currentVoice.palette;
      if (_catalog case final catalog?) {
        _catalog = RoleCatalog(
          catalog.voices,
          voice.voiceId,
          catalog.canImport,
          canDesignAnchor: catalog.canDesignAnchor,
          baseSpeakerId: catalog.baseSpeakerId,
        );
      }
      _setPreview(PreviewPhase.ready, voice: voice);
      _progress = 0;
      if (!keep) {
        _timeline = PassageTimeline(_defaultPassageFor(voice, languageCode));
      }
      _recomputeEstimatedSeconds();
    });
    if (play) await _startPreview(startProgress: resume);
  }

  Future<void> _togglePlayPause() async {
    if (_phase.active) {
      await _stopPreview();
    } else {
      final start = _phase == PreviewPhase.failed
          ? _retryProgress
          : (_progress >= 0.96 ? 0.0 : _progress);
      await _startPreview(startProgress: start);
    }
  }

  Future<void> _startPreview({required double startProgress}) async {
    if (_configuring) return;
    final id = ++_requestId;
    _retryProgress = startProgress.clamp(0.0, 0.92);
    if (_loading) {
      setState(() => _setPreview(PreviewPhase.queued));
      await _voiceLoad;
      if (!mounted || id != _requestId) return;
    }
    if (!_engineStatus.ready || _currentVoice.isPlaceholder) {
      setState(() => _setPreview(PreviewPhase.ready));
      HapticFeedback.lightImpact();
      return;
    }
    setState(() {
      _progress = _retryProgress;
      _setPreview(PreviewPhase.generating);
    });
    try {
      final resolvedSpeaker = _currentVoice.speakerId.isNotEmpty
          ? _currentVoice.speakerId
          : (_catalog?.baseSpeakerId ?? '');
      final isSavedDesigned =
          _currentVoice.style?.designed == true &&
          resolvedSpeaker.startsWith('custom_');
      await _bridge.startPreview(
        requestId: id,
        voiceId: resolvedSpeaker,
        controlPrompt: isSavedDesigned ? '' : _currentVoice.style?.prompt,
        voiceDesign: false,
        text: _timeline.text,
        speechRate: 1.0,
        startProgress: _progress,
      );
    } on Exception {
      if (mounted && id == _requestId) {
        setState(() => _setPreview(PreviewPhase.failed));
      }
    }
  }

  Future<void> _stopPreview() async {
    ++_requestId;
    final queued = _phase == PreviewPhase.queued;
    setState(
      () => _setPreview(_loading ? PreviewPhase.loading : PreviewPhase.ready),
    );
    if (!queued) await _bridge.stopPreview();
  }

  Future<void> _jumpToLine(int lineIndex) async {
    HapticFeedback.selectionClick();
    await _startPreview(startProgress: _timeline.startOf(lineIndex));
  }

  Future<RoleCatalog?> _readRoles() async {
    try {
      final catalog = await _roleApi?.load();
      if (_initialCleanup && catalog != null && mounted) {
        _initialCleanup = false;
        await _roleApi!.cleanup();
      }
      return catalog;
    } on PlatformException {
      return null;
    }
  }

  Future<void> _openVoiceSheet() async {
    await _voiceLoad;
    if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
    final catalog = _catalog;
    bool create = false;
    VoiceItem? manage;
    await showVoiceListSheet(
      context: context,
      voices: _voices,
      playback: _playback,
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
    final catalog = _catalog;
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
            voice.voiceId == _currentVoice.voiceId,
            languageController: langController,
          )) {
        return;
      }
      if (!mounted) return;
      if (_phase.active) await _stopPreview();
      if (!mounted || ModalRoute.of(context)?.isCurrent != true) return;
      try {
        if (action == RoleAction.exportAnchor) {
          final s = AppStrings.of(context);
          try {
            final exported = await api.exportAnchorWav(
              voice!.style!.source,
              s.voiceTitle(voice),
            );
            if (mounted && exported) {
              ScaffoldMessenger.of(context).showSnackBar(
                SnackBar(content: Text(s.exportAnchorSuccessSnack)),
              );
            }
          } on PlatformException {
            if (mounted) {
              ScaffoldMessenger.of(context).showSnackBar(
                SnackBar(content: Text(s.exportAnchorFailedSnack)),
              );
            }
          }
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
                  palette: voice?.palette ?? _currentVoice.palette,
                  catalog: catalog,
                  initial: voice,
                  copy: action == RoleAction.duplicate,
                  sentence: _passage.lines[_activeLineIndex()],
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
        setState(() {
          _fromPalette = _currentVoice.palette;
          _catalog = next;
          _voices = next.voices;
          final selected = _voices.firstWhere(
            (v) => v.voiceId == next.activeId,
            orElse: () => _voices.first,
          );
          _saveUiAppearance(selected);
          _setPreview(PreviewPhase.ready, voice: selected);
        });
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

  void _openExcerptSheet() {
    showExcerptEditorSheet(
      context: context,
      palette: _currentVoice.palette,
      currentPassage: _passage,
      languageController: _effectiveLanguageController,
      onSelectPassage: (passage) {
        setState(() {
          _timeline = PassageTimeline(passage);
          _progress = 0.0;
          _recomputeEstimatedSeconds();
        });
        _startPreview(startProgress: 0.0);
      },
    );
  }

  Future<ReadingSettingsAction?> _showSettingsSheet() async {
    final action = await showReadingSettings(
      context: context,
      palette: _currentVoice.palette,
      setup: _reading.snapshot,
      openBattery: _bridge.openHyperOsBatterySettings,
      openAutoStart: _bridge.openHyperOsAutoStartSettings,
      languageController: _effectiveLanguageController,
      onSelectLanguage: _selectAppLanguage,
    );
    if (!mounted || action == null) return null;
    if (action == ReadingSettingsAction.diagnostics) {
      await Navigator.of(context).push<void>(
        MaterialPageRoute(
          builder: (_) => AppLanguageScope(
            controller: _effectiveLanguageController,
            child: DiagnosticsPage(
              bridge: _bridge,
              palette: _currentVoice.palette,
            ),
          ),
        ),
      );
      return null;
    }
    return action;
  }

  int _activeLineIndex() {
    if (_scrubProgress case final position?) {
      return _timeline.lineAtSlider(position);
    }
    // Show context above the focus line before the first playback.
    if (_phase != PreviewPhase.playing &&
        _progress == 0 &&
        _timeline.lastLine >= 2) {
      return 2;
    }
    return _timeline.lineAt(_progress);
  }

  void _finishScrub(double position) {
    setState(() => _scrubProgress = null);
    _startPreview(startProgress: _timeline.seekAtSlider(position));
  }

  @override
  Widget build(BuildContext context) {
    final targetPalette = _currentVoice.palette;
    final content = TweenAnimationBuilder<MorandiPalette>(
      key: ValueKey(_paletteEpoch),
      tween: MorandiPaletteTween(begin: _fromPalette, end: targetPalette),
      duration: const Duration(milliseconds: 450),
      curve: Curves.easeOutCubic,
      builder: (context, pal, _) {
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
                  builder: (context, bounds) {
                    final compact = bounds.maxHeight < 640;
                    final request = _requestId;
                    return Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        VoiceHeader(
                          palette: pal,
                          voice: _currentVoice,
                          htpActive: _engineStatus.ready
                              ? _engineStatus.htpActive
                              : null,
                          compact: compact,
                          playing: _phase == PreviewPhase.playing,
                          amplitude: _playback.value.amplitude,
                          onSelect: _voices.length > 1 ? _openVoiceSheet : null,
                          onCreate: _catalog != null
                              ? () => _manageRole(null)
                              : null,
                          onSettings: _openSettings,
                        ),
                        if (_voicesUnavailable)
                          Expanded(child: _voiceLoadError(pal))
                        else ...[
                          Expanded(
                            child: !_loading && !_engineStatus.ready
                                ? ModelPackSetupCard(
                                    palette: pal,
                                    compact: compact,
                                    engineStatus: _engineStatus,
                                    guide:
                                        _modelGuideInfo ??
                                        DeviceModelGuideInfo.fallback(),
                                    rechecking: _recheckingModel,
                                    onOpenDownload: _openModelGuideUrl,
                                    onCopyLink: _copyModelGuideUrl,
                                    onRecheck: _recheckModelPack,
                                  )
                                : _buildReader(pal),
                          ),
                          PlayerControls(
                            palette: pal,
                            compact: compact,
                            phase: _phase,
                            singleVoice: _voices.length <= 1,
                            roleMode: _catalog != null,
                            showWaitHint: _showWaitHint,
                            engineStatus: _engineStatus,
                            prompt: _reading.prompt,
                            hideMissingModelNotice:
                                !_loading && !_engineStatus.ready,
                            onEdit: _openExcerptSheet,
                            onSettings: _openSettings,
                            onEnable: _enableReading,
                            onSkip: _switchVoiceByDelta,
                            onPlay: () {
                              if (mounted && request == _requestId) {
                                _togglePlayPause();
                              }
                            },
                            onVoices: _openVoiceSheet,
                          ),
                        ],
                        SizedBox(
                          height: compact ? 12 : bounds.maxHeight * 0.076,
                        ),
                      ],
                    );
                  },
                ),
              ),
            ),
          ),
        );
      },
    );
    if (AppLanguageScope.maybeOf(context) != null) return content;
    return AppLanguageScope(
      controller: _effectiveLanguageController,
      child: content,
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
            key: const Key('system_settings_btn'),
            onPressed: _openSettings,
            child: Text(
              strings.voiceSettingsTitle,
              style: TextStyle(color: palette.ink),
            ),
          ),
          TextButton(
            key: const Key('retry_voice_load'),
            onPressed: _reloadVoices,
            child: Text(strings.retry, style: TextStyle(color: palette.accent)),
          ),
        ],
      ),
    );
  }

  Widget _buildReader(MorandiPalette pal) {
    final activeLine = _activeLineIndex();
    final visualProgress =
        _scrubProgress ?? _timeline.sliderAt(activeLine, _progress);
    return GestureDetector(
      behavior: HitTestBehavior.translucent,
      onHorizontalDragEnd: _voices.length == 1
          ? null
          : (details) {
              final v = details.primaryVelocity ?? 0;
              if (v.abs() > 260) {
                _switchVoiceByDelta(v < 0 ? 1 : -1);
              }
            },
      child: Stack(
        fit: StackFit.expand,
        children: [
          ReadingWindow(
            key: ObjectKey(_passage),
            lines: _passage.lines,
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
              totalSeconds: _totalSeconds,
              lineCount: _passage.lines.length,
              onScrubUpdate: (p) => setState(() => _scrubProgress = p),
              onScrubCancel: () => setState(() => _scrubProgress = null),
              onScrubEnd: _finishScrub,
            ),
          ),
        ],
      ),
    );
  }
}
